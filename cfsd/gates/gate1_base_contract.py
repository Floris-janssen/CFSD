"""
Gate 1: Phase 1 v4 Spatially-Localized Anchor Frame + Perturbation & Spatial-Locality Contracts.
Cost: ~5 minutes on T4. Must pass before Gate 2 runs.
"""
import argparse
import json
import os
import numpy as np
import torch
import trimesh
from cfsd.io_utils import RegistryV4, get_device_and_amp, get_git_commit, load_yaml_config, safe_json_save, safe_load
from cfsd.metrics import cd_f1_pair, extract_mesh_mc, surface_eikonal_mae
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.render import save_shaded_gallery
from cfsd.trainers.phase1_trainer import train_phase1_v4
from cfsd.trainers.phase2_fitter import fit_batch_cores_and_fp32_fisher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v4_default.yaml")
    ap.add_argument("--drive_root", required=True)
    ap.add_argument("--pilot_steps", type=int, default=4500)
    ap.add_argument("--force", action="store_true", help="Force retrain even if checkpoint matches git commit")
    args = ap.parse_args()

    cfg = load_yaml_config(args.config)
    device, amp_dtype, _, _ = get_device_and_amp()
    v2_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v2_full")
    v4_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v4")
    p1_dir = os.path.join(v4_root, "phase1_v4")
    os.makedirs(p1_dir, exist_ok=True)
    reg = RegistryV4(os.path.join(v4_root, "v4_registry.json"))

    p1_ckpt = os.path.join(p1_dir, "phase1_v4_pilot.pt")
    p1_latest = os.path.join(p1_dir, "phase1_v4_pilot_latest.pt")

    # Load 128 stratified train chairs + 16 unseen val chairs from cached shards
    idx_d = json.load(open(os.path.join(v2_root, "data_cache", "dataset_index.json")))
    gts, sfs, uns = [], [], []
    for sh in idx_d["splits"]["train"]["shards"][:16]:
        d = safe_load(sh["shard_pt"])
        gts.append(d["gt"][:8]); sfs.append(d["surf"][:8]); uns.append(d["unif"][:8])
    tr_gt, tr_sf, tr_un = torch.cat(gts), torch.cat(sfs), torch.cat(uns)

    va_sh = safe_load(idx_d["splits"]["val"]["shards"][0]["shard_pt"])
    va_gt, va_sf, va_un = va_sh["gt"][:16], va_sh["surf"][:16], va_sh["unif"][:16]

    cur_commit = get_git_commit()
    need_train = args.force or (not os.path.exists(p1_ckpt))
    if not need_train:
        old_ck = safe_load(p1_ckpt)
        if old_ck.get("git_commit") != cur_commit:
            print(f"[Gate 1] Existing pilot ckpt commit ({old_ck.get('git_commit')}) != HEAD ({cur_commit}); retraining fresh.", flush=True)
            need_train = True
    if need_train:
        if os.path.exists(p1_latest):
            os.remove(p1_latest)
        p1_m = train_phase1_v4(tr_gt, tr_sf, tr_un, cfg["phase1"], p1_ckpt, p1_latest, device=device, steps_override=args.pilot_steps)
    else:
        p1_m = safe_load(p1_ckpt).get("final_metrics", {})

    # Contract Checks on 16 Unseen Val Chairs
    inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
    init_mean = safe_load(p1_ckpt)["train_code_mean"].float().to(device)
    th_val, _, _, _, _ = fit_batch_cores_and_fp32_fisher(inr, va_gt, va_sf, va_un, init_mean, cfg["phase2"], steps_override=800, compute_fisher=False)
    th_val_d = th_val.to(device)
    code_rms = float((th_val_d - th_val_d.mean(0, keepdim=True)).pow(2).mean().sqrt().item())

    # 1. Noise Tolerance Test (+15% isotropic Gaussian noise)
    torch.manual_seed(42)
    th_noisy = th_val_d + torch.randn_like(th_val_d) * (0.15 * code_rms)
    clean_f1, clean_1comp, noisy_1comp, vis_m, vis_t = [], [], [], [], []
    for i in range(16):
        mc = extract_mesh_mc(inr, th_val_d[i : i + 1], res=112, amp_dtype=amp_dtype)
        mn = extract_mesh_mc(inr, th_noisy[i : i + 1], res=112, amp_dtype=amp_dtype)
        _, f1 = cd_f1_pair(mc, va_gt[i].float().numpy())
        clean_f1.append(f1 * 100.0)
        ncc = len(mc.split(only_watertight=False)) if mc else 0
        ncn = len(mn.split(only_watertight=False)) if mn else 0
        clean_1comp.append(int(ncc == 1))
        noisy_1comp.append(int(ncn == 1))
        if i < 4:
            vis_m.extend([mc, mn])
            vis_t.extend([f"Unseen #{i} F@1%={f1*100:.1f}% (c={ncc})", f"+15% Noise (c={ncn})"])

    # 2. Spatial Locality Isolation Test (perturb ONLY lower-half anchors 0..3 -> check upper vs lower SDF shift)
    parts = list(inr.unpack_codes(th_val_d[:4]))
    parts_p = [p.clone() for p in parts]
    parts_p[4][:, :, :4] = parts_p[4][:, :, :4] + torch.randn_like(parts_p[4][:, :, :4]) * 0.25  # R_local lower anchors
    th_loc_p = inr.pack_codes(parts_p)
    pts_probe = (torch.rand(4, 4096, 3, device=device) * 1.6) - 0.8
    with torch.no_grad():
        dsdf = (inr(pts_probe, th_loc_p) - inr(pts_probe, th_val_d[:4])).abs().squeeze(-1)
    upper_shift = float(dsdf[pts_probe[:, :, 1] > 0.25].mean().item())
    lower_shift = float(dsdf[pts_probe[:, :, 1] < -0.25].mean().item())
    locality_leak = upper_shift / max(1e-6, lower_shift)

    # 3. Linear Midpoint Convexity
    mid_wt, mid_eiks = 0, []
    for k in range(8):
        thm = 0.5 * (th_val_d[k : k + 1] + th_val_d[k + 8 : k + 9])
        mm = extract_mesh_mc(inr, thm, res=96, amp_dtype=amp_dtype)
        if mm is not None:
            mid_wt += int(mm.is_watertight)
            ps, _ = trimesh.sample.sample_surface(mm, 1024)
            mid_eiks.append(surface_eikonal_mae(inr, thm, ps))

    max_fro = max(p1_m.get("w_base_fro", [99.0]))
    gcfg = cfg["gates"]
    passed = (
        max_fro <= gcfg["gate1_max_wbase_fro"]
        and (100.0 * np.mean(noisy_1comp)) >= gcfg["gate1_min_noise15_1comp"]
        and locality_leak <= gcfg["gate1_max_locality_leak"]
        and float(np.nanmean(mid_eiks)) <= gcfg["gate1_max_midpoint_eik"]
    )

    fig_p = os.path.join(v4_root, "figures", "gate1_base_contract.png")
    save_shaded_gallery(vis_m, vis_t, fig_p, ncols=4, suptitle=f"Gate 1 ({'PASS' if passed else 'FAIL'}) | Noise15 1-Comp={100*np.mean(noisy_1comp):.1f}% | Leak={locality_leak:.3f} | FroMax={max_fro}")
    report = {
        "passed": bool(passed),
        "max_wbase_fro": max_fro,
        "unseen16_clean_f1_pct": round(float(np.mean(clean_f1)), 2),
        "clean_1comp_pct": round(100.0 * float(np.mean(clean_1comp)), 1),
        "noise15_1comp_pct": round(100.0 * float(np.mean(noisy_1comp)), 1),
        "locality_leak_ratio": round(locality_leak, 4),
        "midpoint_wt_pct": round(100.0 * mid_wt / 8.0, 1),
        "midpoint_eikmae": round(float(np.nanmean(mid_eiks)), 4),
    }
    out_j = os.path.join(v4_root, "benchmarks", "gate1_report.json")
    safe_json_save(report, out_j)
    reg.record("gate1_base_contract", "completed", "Gate1", metrics=report, artifacts={"ckpt": p1_ckpt, "fig": fig_p, "json": out_j})
    print(f"[Gate 1 {'PASSED' if passed else 'FAILED'}] {json.dumps(report)}", flush=True)


if __name__ == "__main__":
    main()
