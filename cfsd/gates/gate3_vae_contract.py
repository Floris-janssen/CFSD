"""
Gate 3: Full Phase 1 + Phase 2 (after Gate 2 pass) -> Stage 3 Fisher-SVD VAE -> Visual Ceiling & Noisy-Latent Contract.
Blocks Phase 4 unless unseen Stage 3 reconstructions pass F@1% >= 75% and Val IoU >= 80%.
"""
import argparse
import json
import os
import numpy as np
import torch
from cfsd.io_utils import RegistryV4, get_device_and_amp, load_yaml_config, safe_json_save, safe_load
from cfsd.metrics import cd_f1_pair, extract_mesh_mc, surface_eikonal_mae
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.render import save_shaded_gallery
from cfsd.trainers.phase1_trainer import train_phase1_v4
from cfsd.trainers.phase2_fitter import run_full_phase2_v4
from cfsd.trainers.phase3_trainer import train_phase3_v4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v4_default.yaml")
    ap.add_argument("--drive_root", required=True)
    args = ap.parse_args()

    cfg = load_yaml_config(args.config)
    device, amp_dtype, _, _ = get_device_and_amp()
    v2_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v2_full")
    v4_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v4")
    reg = RegistryV4(os.path.join(v4_root, "v4_registry.json"))
    assert reg.is_gate_passed("gate2_pilot"), "Gate 2 has NOT passed! Do not scale Phase 2 or Stage 3 yet."

    idx_d = json.load(open(os.path.join(v2_root, "data_cache", "dataset_index.json")))

    # 1. Full 512-chair Phase 1 v4 base frame (resumable)
    p1_ckpt = os.path.join(v4_root, "phase1_v4", "phase1_v4_full_base.pt")
    if not reg.is_done("phase1_v4_full", req_paths=[p1_ckpt]):
        gts, sfs, uns = [], [], []
        for sh in idx_d["splits"]["train"]["shards"]:
            d = safe_load(sh["shard_pt"])
            gts.append(d["gt"][:8]); sfs.append(d["surf"][:8]); uns.append(d["unif"][:8])
        m1 = train_phase1_v4(torch.cat(gts), torch.cat(sfs), torch.cat(uns), cfg["phase1"], p1_ckpt, p1_ckpt + ".latest", device=device)
        reg.record("phase1_v4_full", "completed", "Phase1_Full", metrics=m1, artifacts={"ckpt": p1_ckpt})

    # 2. Full 5,422 + 677 Phase 2 v4 refit (shard-resumable)
    p2_dir = os.path.join(v4_root, "phase2_v4")
    p2_ds_path = os.path.join(p2_dir, "canonical_v4_dataset.pt")
    if not reg.is_done("phase2_v4_full", req_paths=[p2_ds_path]):
        run_full_phase2_v4(p1_ckpt, idx_d, p2_dir, cfg["phase2"], device=device)
        reg.record("phase2_v4_full", "completed", "Phase2_Full", artifacts={"dataset_pt": p2_ds_path})

    # 3. Train Stage 3 v4 VAE (with optional VA-VAE CLIP alignment from cached clean text)
    inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
    p2_ds = safe_load(p2_ds_path)
    text_v21_p = os.path.join(v2_root, "v21_autonomous", "text_v21", "cfsd_v21_clean_text_72t.pt")
    tr_clip = safe_load(text_v21_p)["tr_clip_nat"] if os.path.exists(text_v21_p) else None

    s3_dir = os.path.join(v4_root, "phase3_v4", "s3_v4_512d")
    s3_best, s3_lat, s3_m = train_phase3_v4(inr, p2_ds, cfg["phase3"], s3_dir, tr_clip_emb=tr_clip, device=device)

    # 4. Gate 3 Contract Audit (16 Unseen Val Reconstructions + 15% Noisy-Latent Decoding)
    vck, lck = safe_load(s3_best), safe_load(s3_lat)
    vae = SVDSkipFisherKLVAE(inr.code_dim, int(vck["latent_tokens"]), int(vck["latent_ch"]), int(vck["hidden_dim"])).to(device).eval()
    vae.load_state_dict(vck["model_state_dict"], strict=True)
    cm, cs = p2_ds["code_mean"].float().to(device), p2_ds["code_std"].float().clamp_min(1e-5).to(device)
    lm, ls = lck["latent_mean"].float().to(device), lck["latent_std"].float().clamp_min(1e-5).to(device)
    va_sh = safe_load(idx_d["splits"]["val"]["shards"][0]["shard_pt"])

    torch.manual_seed(42)
    z_val = lck["val_mu"][:16].float().to(device)
    z_noisy = ((z_val - lm) / ls + torch.randn_like(z_val) * 0.15) * ls + lm
    with torch.no_grad():
        th_rec = vae.decode(z_val) * cs + cm
        th_noi = vae.decode(z_noisy) * cs + cm

    f1s, cds, n1c, vis_m, vis_t = [], [], [], [], []
    for i in range(16):
        gt_np = va_sh["gt"][i].float().numpy()
        mr = extract_mesh_mc(inr, th_rec[i : i + 1], res=128, amp_dtype=amp_dtype)
        mn = extract_mesh_mc(inr, th_noi[i : i + 1], res=112, amp_dtype=amp_dtype)
        u, f1 = cd_f1_pair(mr, gt_np)
        f1s.append(f1 * 100.0); cds.append(u)
        ncn = len(mn.split(only_watertight=False)) if mn else 0
        n1c.append(int(ncn == 1))
        if i < 8:
            mp = extract_mesh_mc(inr, p2_ds["val_codes"][i : i + 1].float().to(device), res=128, amp_dtype=amp_dtype)
            vis_m.extend([mp, mr])
            vis_t.extend([f"P2 GT #{i}", f"S3 v4 F@1%={f1*100:.1f}%"])

    gcfg = cfg["gates"]
    passed = (
        float(np.mean(f1s)) >= gcfg["gate3_min_val16_f1"]
        and s3_m["val_iou_pct"] >= gcfg["gate3_min_val_iou"]
        and (100.0 * float(np.mean(n1c))) >= gcfg["gate3_min_noisy15_1comp"]
    )
    fig_p = os.path.join(v4_root, "figures", "gate3_stage3_visual_ceiling.png")
    save_shaded_gallery(vis_m, vis_t, fig_p, ncols=4, suptitle=f"Gate 3 ({'PASS' if passed else 'FAIL'}) | Unseen F@1%={np.mean(f1s):.1f}% IoU={s3_m['val_iou_pct']:.1f}% | Noisy15 1-Comp={100*np.mean(n1c):.1f}%")
    report = {
        "passed": bool(passed), **s3_m,
        "val16_ucd2": round(float(np.nanmean(cds)), 6),
        "val16_f1_pct": round(float(np.mean(f1s)), 2),
        "noisy15_1comp_pct": round(100.0 * float(np.mean(n1c)), 1),
    }
    out_j = os.path.join(v4_root, "benchmarks", "gate3_report.json")
    safe_json_save(report, out_j)
    reg.record("gate3_vae_contract", "completed", "Gate3", metrics=report, artifacts={"vae_path": s3_best, "lat_path": s3_lat, "fig": fig_p, "json": out_j})
    print(f"[Gate 3 {'PASSED' if passed else 'FAILED'}] {json.dumps(report)}", flush=True)


if __name__ == "__main__":
    main()
