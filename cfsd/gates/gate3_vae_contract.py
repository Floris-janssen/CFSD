"""
Gate 3: Full Phase 1 + Phase 2 (after Gate 2 pass) -> Stage 3 Fisher-SVD VAE -> Visual Ceiling,
Latent Gaussianity, Spectral Energy Ordering, CLIP Ridge Probe, and Noisy-Latent Contract.
Blocks Phase 4 unless unseen Stage 3 reconstructions pass F@1% >= 75%, Val IoU >= 80%, Noisy15 1-Comp >= 65%.
"""
import argparse
import json
import os
import shutil
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from cfsd.io_utils import RegistryV4, get_device_and_amp, load_yaml_config, safe_json_save, safe_load
from cfsd.metrics import cd_f1_pair, effective_rank, extract_mesh_mc, surface_eikonal_mae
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

    # 1. Reuse Gate 1's passed 1,024-chair Phase 1 base frame if already full-scale; else train full Phase 1
    p1_ckpt = os.path.join(v4_root, "phase1_v4", "phase1_v4_full_base.pt")
    g1_ckpt = reg.get("gate1_base_contract")["artifacts"]["ckpt"]
    if not reg.is_done("phase1_v4_full", req_paths=[p1_ckpt]):
        if os.path.exists(g1_ckpt):
            print(f"[Gate 3] Promoting Gate 1 passed base frame -> {p1_ckpt}", flush=True)
            shutil.copyfile(g1_ckpt, p1_ckpt)
            m1 = safe_load(p1_ckpt).get("final_metrics", {})
            reg.record("phase1_v4_full", "completed", "Phase1_Full", metrics=m1, artifacts={"ckpt": p1_ckpt})
        else:
            gts, sfs, uns = [], [], []
            for sh in idx_d["splits"]["train"]["shards"]:
                d = safe_load(sh["shard_pt"])
                gts.append(d["gt"][:16]); sfs.append(d["surf"][:16]); uns.append(d["unif"][:16])
            m1 = train_phase1_v4(torch.cat(gts), torch.cat(sfs), torch.cat(uns), cfg["phase1"], p1_ckpt, p1_ckpt + ".latest", device=device)
            reg.record("phase1_v4_full", "completed", "Phase1_Full", metrics=m1, artifacts={"ckpt": p1_ckpt})

    # 2. Full 5,422 + 677 Phase 2 v4 refit (shard-resumable)
    p2_dir = os.path.join(v4_root, "phase2_v4")
    p2_ds_path = os.path.join(p2_dir, "canonical_v4_dataset.pt")
    if not reg.is_done("phase2_v4_full", req_paths=[p2_ds_path]):
        run_full_phase2_v4(p1_ckpt, idx_d, p2_dir, cfg["phase2"], device=device)
        reg.record("phase2_v4_full", "completed", "Phase2_Full", artifacts={"dataset_pt": p2_ds_path})

    # 3. Train Stage 3 v4 VAE (with VA-VAE CLIP alignment from cached clean text)
    inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
    p2_ds = safe_load(p2_ds_path)
    text_v21_p = os.path.join(v2_root, "v21_autonomous", "text_v21", "cfsd_v21_clean_text_72t.pt")
    text_pack = safe_load(text_v21_p) if os.path.exists(text_v21_p) else None
    tr_clip = text_pack["tr_clip_nat"] if text_pack is not None else None

    s3_dir = os.path.join(v4_root, "phase3_v4", "s3_v4_512d")
    s3_best, s3_lat, s3_m = train_phase3_v4(inr, p2_ds, cfg["phase3"], s3_dir, tr_clip_emb=tr_clip, device=device)

    # 4. Gate 3 Contract & Mathematical Verification Audit
    vck, lck = safe_load(s3_best), safe_load(s3_lat)
    lt, lc = int(vck["latent_tokens"]), int(vck["latent_ch"])
    vae = SVDSkipFisherKLVAE(inr.code_dim, lt, lc, int(vck["hidden_dim"])).to(device).eval()
    vae.load_state_dict(vck["model_state_dict"], strict=True)
    cm, cs = p2_ds["code_mean"].float().to(device), p2_ds["code_std"].float().clamp_min(1e-5).to(device)
    lm, ls = lck["latent_mean"].float().to(device), lck["latent_std"].float().clamp_min(1e-5).to(device)
    va_sh = safe_load(idx_d["splits"]["val"]["shards"][0]["shard_pt"])

    # 4a. Latent Gaussianity & Spectral Energy Ordering Audit
    z_tr_std = ((lck["train_mu"].float() - lck["latent_mean"].float()) / lck["latent_std"].float().clamp_min(1e-5)).reshape(-1, lt * lc)
    z_va_std = ((lck["val_mu"].float() - lck["latent_mean"].float()) / lck["latent_std"].float().clamp_min(1e-5)).reshape(-1, lt * lc)
    mean_abs_skew = float(z_va_std.pow(3).mean(dim=0).abs().mean().item())
    mean_exc_kurt = float((z_va_std.pow(4).mean(dim=0) - 3.0).abs().mean().item())
    lat_eff_rank = float(effective_rank(z_va_std))

    sqrt_g = torch.sqrt(p2_ds["train_fisher"].float().mean(dim=0).clamp_min(0.1).to(device)).unsqueeze(1)
    with torch.no_grad():
        ch_e = ((vae.dec_lin.weight.detach().float().to(device) * sqrt_g).norm(dim=0) * ls.reshape(-1)).clamp_min(1e-6)
        tok16_e = ch_e.view(16, 32).mean(dim=1)
        tok16_e = (tok16_e / tok16_e.max()).cpu().tolist()

    # 4b. Closed-Form Coarse-Token (128-D) -> CLIP Linear Ridge Probe
    clip_r1 = clip_r3 = clip_cos = 0.0
    if text_pack is not None and "va_clip_nat" in text_pack:
        Xtr_c = z_tr_std[:, :128]
        Xva_c = z_va_std[:, :128]
        Ytr_c = F.normalize(text_pack["tr_clip_nat"].float(), dim=-1)
        Yva_c = F.normalize(text_pack["va_clip_nat"].float(), dim=-1)
        W_ridge = torch.linalg.solve(Xtr_c.T @ Xtr_c + 10.0 * torch.eye(128), Xtr_c.T @ Ytr_c)
        pred_c = F.normalize(Xva_c @ W_ridge, dim=-1)
        sim_m = pred_c @ Yva_c.T
        ranks = (sim_m > sim_m.diag().unsqueeze(1)).sum(dim=1)
        clip_r1 = 100.0 * float((ranks < 1).float().mean().item())
        clip_r3 = 100.0 * float((ranks < 3).float().mean().item())
        clip_cos = float(sim_m.diag().mean().item())

    # 4c. 16 Unseen Val Reconstructions + 15% Noisy-Latent Decoding
    torch.manual_seed(42)
    z_val = lck["val_mu"][:16].float().to(device)
    z_noisy = ((z_val - lm) / ls + torch.randn_like(z_val) * 0.15) * ls + lm
    with torch.no_grad():
        th_rec = vae.decode(z_val) * cs + cm
        th_noi = vae.decode(z_noisy) * cs + cm

    f1s, cds, c1_clean, eiks, n1c, nf1s, ncomps = [], [], [], [], [], [], []
    vis_m, vis_t, nvis_m, nvis_t = [], [], [], []
    for i in range(16):
        gt_np = va_sh["gt"][i].float().numpy()
        mr = extract_mesh_mc(inr, th_rec[i : i + 1], res=128, amp_dtype=amp_dtype)
        mn = extract_mesh_mc(inr, th_noi[i : i + 1], res=112, amp_dtype=amp_dtype)
        u, f1 = cd_f1_pair(mr, gt_np)
        _, fn15 = cd_f1_pair(mn, gt_np)
        f1s.append(f1 * 100.0); cds.append(u); nf1s.append(fn15 * 100.0)
        ncr = len(mr.split(only_watertight=False)) if mr else 0
        ncn = len(mn.split(only_watertight=False)) if mn else 0
        c1_clean.append(int(ncr == 1)); n1c.append(int(ncn == 1)); ncomps.append(ncn)
        if mr is not None:
            ps_r, _ = trimesh.sample.sample_surface(mr, 1024)
            eiks.append(surface_eikonal_mae(inr, th_rec[i : i + 1], ps_r))
        if i < 8:
            mp = extract_mesh_mc(inr, p2_ds["val_codes"][i : i + 1].float().to(device), res=128, amp_dtype=amp_dtype)
            vis_m.extend([mp, mr])
            vis_t.extend([f"P2 GT #{i}", f"S3 v4 F@1%={f1*100:.1f}% (c={ncr})"])
            nvis_m.extend([mr, mn])
            nvis_t.extend([f"S3 Clean #{i} (c={ncr})", f"+15% z-Noise F@1%={fn15*100:.1f}% (c={ncn})"])

    gcfg = cfg["gates"]
    passed = (
        float(np.mean(f1s)) >= gcfg["gate3_min_val16_f1"]
        and s3_m["val_iou_pct"] >= gcfg["gate3_min_val_iou"]
        and (100.0 * float(np.mean(n1c))) >= gcfg["gate3_min_noisy15_1comp"]
    )
    fig_p = os.path.join(v4_root, "figures", "gate3_stage3_visual_ceiling.png")
    nfig_p = os.path.join(v4_root, "figures", "gate3_noisy15_gallery.png")
    save_shaded_gallery(vis_m, vis_t, fig_p, ncols=4, suptitle=f"Gate 3 ({'PASS' if passed else 'FAIL'}) | Unseen F@1%={np.mean(f1s):.1f}% IoU={s3_m['val_iou_pct']:.1f}% | 1-Comp={100*np.mean(c1_clean):.1f}% | Noisy15={100*np.mean(n1c):.1f}%")
    save_shaded_gallery(nvis_m, nvis_t, nfig_p, ncols=4, suptitle=f"Gate 3 Noisy-Latent (+0.15 eps) | 1-Comp={100*np.mean(n1c):.1f}% | MeanComp={np.mean(ncomps):.2f} | F@1%={np.mean(nf1s):.1f}%")
    report = {
        "passed": bool(passed), **s3_m,
        "val16_ucd2": round(float(np.nanmean(cds)), 6),
        "val16_f1_pct": round(float(np.mean(f1s)), 2),
        "val16_1comp_pct": round(100.0 * float(np.mean(c1_clean)), 1),
        "val16_eikmae": round(float(np.nanmean(eiks)), 4),
        "noisy15_1comp_pct": round(100.0 * float(np.mean(n1c)), 1),
        "noisy15_f1_pct": round(float(np.mean(nf1s)), 2),
        "noisy15_mean_components": round(float(np.mean(ncomps)), 3),
        "latent_mean_abs_skew": round(mean_abs_skew, 4),
        "latent_mean_excess_kurtosis": round(mean_exc_kurt, 4),
        "latent_eff_rank": round(lat_eff_rank, 1),
        "clip_ridge_r1_pct": round(clip_r1, 2),
        "clip_ridge_r3_pct": round(clip_r3, 2),
        "clip_ridge_cos": round(clip_cos, 4),
        "token_energy_16": [round(float(x), 4) for x in tok16_e],
    }
    out_j = os.path.join(v4_root, "benchmarks", "gate3_report.json")
    safe_json_save(report, out_j)
    reg.record("gate3_vae_contract", "completed", "Gate3", metrics=report, artifacts={"vae_path": s3_best, "lat_path": s3_lat, "fig": fig_p, "noisy_fig": nfig_p, "json": out_j})
    print(f"[Gate 3 {'PASSED' if passed else 'FAILED'}] {json.dumps(report)}", flush=True)


if __name__ == "__main__":
    main()
