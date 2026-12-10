"""
Gate 1: Phase 1 v4 Spatially-Localized Anchor Frame + Comprehensive Mathematical & Visual Contracts.
Cost: ~3-4 minutes on L4 (~5-6 minutes on T4). Must pass before Gate 2 runs.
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
    ap.add_argument("--pilot_steps", type=int, default=10000)
    ap.add_argument("--n_pilot_shards", type=int, default=64, help="64 shards x 16 = 1,024 stratified train chairs")
    ap.add_argument("--chairs_per_shard", type=int, default=16)
    ap.add_argument("--force", action="store_true", help="Force retrain even if checkpoint matches git commit")
    ap.add_argument("--reuse_p1", action="store_true", help="Reuse existing Phase 1 ckpt when only Phase 2 config changed")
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

    # Load stratified train chairs + 16 unseen val chairs from cached shards
    idx_d = json.load(open(os.path.join(v2_root, "data_cache", "dataset_index.json")))
    gts, sfs, uns = [], [], []
    for sh in idx_d["splits"]["train"]["shards"][: args.n_pilot_shards]:
        d = safe_load(sh["shard_pt"])
        k_s = args.chairs_per_shard
        gts.append(d["gt"][:k_s]); sfs.append(d["surf"][:k_s]); uns.append(d["unif"][:k_s])
    tr_gt, tr_sf, tr_un = torch.cat(gts), torch.cat(sfs), torch.cat(uns)

    va_sh = safe_load(idx_d["splits"]["val"]["shards"][0]["shard_pt"])
    va_gt, va_sf, va_un = va_sh["gt"][:16], va_sh["surf"][:16], va_sh["unif"][:16]

    cur_commit = get_git_commit()
    need_train = args.force or (not os.path.exists(p1_ckpt))
    if not need_train and not args.reuse_p1:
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

    # Load frozen evaluator & verify spectral/QR orthonormality invariants
    ck = safe_load(p1_ckpt)
    inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
    init_mean = ck["train_code_mean"].float().to(device)
    sd = ck["model_state_dict"]
    spec_norms = [round(float(torch.linalg.svdvals(sd[f"w_base_{l}"].float())[0].item()), 3) for l in range(inr.num_hidden)]
    w_fros = [round(float(sd[f"w_base_{l}"].float().norm().item()), 2) for l in range(inr.num_hidden)]
    ortho_errs = []
    U_in = sd["U_in_T"].float().T
    ortho_errs.append(float((U_in.T @ U_in - torch.eye(U_in.shape[1])).abs().max().item()))
    for l in range(inr.num_hidden):
        U = sd[f"U_T_{l}"].float().T
        V = sd[f"V_{l}"].float()
        ortho_errs.append(float((U.T @ U - torch.eye(U.shape[1])).abs().max().item()))
        ortho_errs.append(float((V.T @ V - torch.eye(V.shape[1])).abs().max().item()))
    frob_iso_err = 0.0
    if inr.core_mode == "weight_atoms":
        Qg = sd["Q_glob"].float()
        Ql = sd["Q_loc"].float()
        ortho_errs.append(float((Qg.T @ Qg - torch.eye(Qg.shape[1])).abs().max().item()))
        for m in range(Ql.shape[0]):
            ortho_errs.append(float((Ql[m].T @ Ql[m] - torch.eye(Ql.shape[2])).abs().max().item()))
        # Numerical verification of Lean 4 Theorem 1: ||Q_glob (a - b)||_2^2 == ||a - b||_2^2 & ||Q_loc (a - b)||_F^2 == ||a - b||_2^2
        a_t, b_t = torch.randn(2, inr.code_dim, device=device).chunk(2, dim=0)
        d_raw_g = torch.matmul((a_t[:, : inr.k_global] - b_t[:, : inr.k_global]), inr.Q_glob.T)
        e_g = abs(float(d_raw_g.pow(2).sum().item()) - float((a_t[:, : inr.k_global] - b_t[:, : inr.k_global]).pow(2).sum().item()))
        da_l = (a_t[:, inr.k_global :] - b_t[:, inr.k_global :]).view(1, inr.num_anchors, inr.k_local)
        d_raw_l = torch.einsum("bmk,mdk->bmd", da_l, inr.Q_loc)
        e_l = abs(float(d_raw_l.pow(2).sum().item()) - float(da_l.pow(2).sum().item()))
        frob_iso_err = max(e_g, e_l) / max(1.0, float((a_t - b_t).pow(2).sum().item()))
    max_qr_ortho_err = max(ortho_errs)

    # Fit 16 unseen validation chairs using Phase 2 fitter config
    th_val, _, _, _, clean_eik = fit_batch_cores_and_fp32_fisher(
        inr, va_gt, va_sf, va_un, init_mean, cfg["phase2"], compute_fisher=False
    )
    th_val_d = th_val.to(device)
    code_rms = float((th_val_d - th_val_d.mean(0, keepdim=True)).pow(2).mean().sqrt().item())

    # 1. Multi-level Perturbation / Noise Tolerance Curve (+5%, +15%, +25% isotropic Gaussian noise)
    torch.manual_seed(42)
    eps = torch.randn_like(th_val_d)
    th_n05 = th_val_d + eps * (0.05 * code_rms)
    th_n15 = th_val_d + eps * (0.15 * code_rms)
    th_n25 = th_val_d + eps * (0.25 * code_rms)

    clean_f1, clean_cd, clean_comps, clean_wt = [], [], [], []
    n05_1c, n15_1c, n15_f1, n15_comps, n25_1c = [], [], [], [], []
    vis_m, vis_t = [], []
    for i in range(16):
        gt_np = va_gt[i].float().numpy()
        mc = extract_mesh_mc(inr, th_val_d[i : i + 1], res=128, amp_dtype=amp_dtype)
        m05 = extract_mesh_mc(inr, th_n05[i : i + 1], res=112, amp_dtype=amp_dtype)
        m15 = extract_mesh_mc(inr, th_n15[i : i + 1], res=128, amp_dtype=amp_dtype)
        m25 = extract_mesh_mc(inr, th_n25[i : i + 1], res=112, amp_dtype=amp_dtype)
        uc, f1c = cd_f1_pair(mc, gt_np)
        _, f1n = cd_f1_pair(m15, gt_np)
        clean_f1.append(f1c * 100.0); clean_cd.append(uc)
        ncc = len(mc.split(only_watertight=False)) if mc else 0
        nc05 = len(m05.split(only_watertight=False)) if m05 else 0
        nc15 = len(m15.split(only_watertight=False)) if m15 else 0
        nc25 = len(m25.split(only_watertight=False)) if m25 else 0
        clean_comps.append(ncc); clean_wt.append(int(bool(mc and mc.is_watertight)))
        n05_1c.append(int(nc05 == 1)); n15_1c.append(int(nc15 == 1)); n15_f1.append(f1n * 100.0)
        n15_comps.append(nc15); n25_1c.append(int(nc25 == 1))
        if i < 4:
            vis_m.extend([mc, m15])
            vis_t.extend([f"Unseen #{i} F@1%={f1c*100:.1f}% (c={ncc})", f"+15% Noise F@1%={f1n*100:.1f}% (c={nc15})"])

    # 2. Bidirectional Spatial Locality Isolation Test (lower anchors 0..3 -> upper; upper 4..7 -> lower)
    parts = list(inr.unpack_codes(th_val_d[:4]))
    pts_probe = (torch.rand(4, 4096, 3, device=device) * 1.6) - 0.8
    with torch.no_grad():
        sdf_ref = inr(pts_probe, th_val_d[:4]).squeeze(-1)

        parts_lo = [p.clone() for p in parts]
        if inr.core_mode == "weight_atoms":
            parts_lo[1][:, :4, :] = parts_lo[1][:, :4, :] + torch.randn_like(parts_lo[1][:, :4, :]) * 0.25
        else:
            parts_lo[4][:, :, :4] = parts_lo[4][:, :, :4] + torch.randn_like(parts_lo[4][:, :, :4]) * 0.25
            parts_lo[5][:, :, :4] = parts_lo[5][:, :, :4] + torch.randn_like(parts_lo[5][:, :, :4]) * 0.25
        dsdf_lo = (inr(pts_probe, inr.pack_codes(parts_lo)).squeeze(-1) - sdf_ref).abs()
        locality_leak = float(dsdf_lo[pts_probe[:, :, 1] > 0.25].mean().item()) / max(1e-6, float(dsdf_lo[pts_probe[:, :, 1] < -0.25].mean().item()))

        parts_hi = [p.clone() for p in parts]
        if inr.core_mode == "weight_atoms":
            parts_hi[1][:, 4:, :] = parts_hi[1][:, 4:, :] + torch.randn_like(parts_hi[1][:, 4:, :]) * 0.25
        else:
            parts_hi[4][:, :, 4:] = parts_hi[4][:, :, 4:] + torch.randn_like(parts_hi[4][:, :, 4:]) * 0.25
            parts_hi[5][:, :, 4:] = parts_hi[5][:, :, 4:] + torch.randn_like(parts_hi[5][:, :, 4:]) * 0.25
        dsdf_hi = (inr(pts_probe, inr.pack_codes(parts_hi)).squeeze(-1) - sdf_ref).abs()
        rev_locality_leak = float(dsdf_hi[pts_probe[:, :, 1] < -0.25].mean().item()) / max(1e-6, float(dsdf_hi[pts_probe[:, :, 1] > 0.25].mean().item()))

    # 3. Linear Midpoint Convexity (8 unseen pairs + visual renders of first 4 midpoints)
    mid_wt, mid_1c, mid_eiks = 0, 0, []
    for k in range(8):
        thm = 0.5 * (th_val_d[k : k + 1] + th_val_d[k + 8 : k + 9])
        mm = extract_mesh_mc(inr, thm, res=96, amp_dtype=amp_dtype)
        if mm is not None:
            mid_wt += int(mm.is_watertight)
            ncm = len(mm.split(only_watertight=False))
            mid_1c += int(ncm == 1)
            ps, _ = trimesh.sample.sample_surface(mm, 1024)
            ekm = surface_eikonal_mae(inr, thm, ps)
            mid_eiks.append(ekm)
            if k < 4:
                vis_m.append(mm)
                vis_t.append(f"Midpoint ({k}+{k+8}) c={ncm} Eik={ekm:.3f}")

    max_fro = max(w_fros)
    gcfg = cfg["gates"]
    passed = (
        max_fro <= gcfg["gate1_max_wbase_fro"]
        and (100.0 * np.mean(n15_1c)) >= gcfg["gate1_min_noise15_1comp"]
        and locality_leak <= gcfg["gate1_max_locality_leak"]
        and float(np.nanmean(mid_eiks)) <= gcfg["gate1_max_midpoint_eik"]
    )

    fig_p = os.path.join(v4_root, "figures", "gate1_base_contract.png")
    save_shaded_gallery(
        vis_m, vis_t, fig_p, ncols=4,
        suptitle=(
            f"Gate 1 ({'PASS' if passed else 'FAIL'}) [{inr.core_mode}, {inr.code_dim}-D] | "
            f"Clean F@1%={np.mean(clean_f1):.1f}% | Noise15 1-Comp={100*np.mean(n15_1c):.1f}% | "
            f"Leak={locality_leak:.3f} | MidEik={np.nanmean(mid_eiks):.3f} | FroMax={max_fro}"
        ),
    )
    report = {
        "passed": bool(passed),
        "core_mode": inr.core_mode,
        "code_dim": inr.code_dim,
        "w_base_fro": w_fros,
        "max_wbase_fro": max_fro,
        "w_base_spectral_norms": spec_norms,
        "max_qr_ortho_err": round(max_qr_ortho_err, 7),
        "frob_isometry_rel_err": round(frob_iso_err, 7),
        "unseen16_clean_f1_pct": round(float(np.mean(clean_f1)), 2),
        "unseen16_ucd2": round(float(np.nanmean(clean_cd)), 6),
        "clean_1comp_pct": round(100.0 * float(np.mean([c == 1 for c in clean_comps])), 1),
        "clean_mean_components": round(float(np.mean(clean_comps)), 3),
        "clean_wt_pct": round(100.0 * float(np.mean(clean_wt)), 1),
        "clean_eikmae": round(float(clean_eik.mean().item()), 4),
        "noise05_1comp_pct": round(100.0 * float(np.mean(n05_1c)), 1),
        "noise15_1comp_pct": round(100.0 * float(np.mean(n15_1c)), 1),
        "noise15_f1_pct": round(float(np.mean(n15_f1)), 2),
        "noise15_mean_components": round(float(np.mean(n15_comps)), 3),
        "noise25_1comp_pct": round(100.0 * float(np.mean(n25_1c)), 1),
        "locality_leak_ratio": round(locality_leak, 4),
        "reverse_locality_leak_ratio": round(rev_locality_leak, 4),
        "midpoint_wt_pct": round(100.0 * mid_wt / 8.0, 1),
        "midpoint_1comp_pct": round(100.0 * mid_1c / 8.0, 1),
        "midpoint_eikmae": round(float(np.nanmean(mid_eiks)), 4),
    }
    out_j = os.path.join(v4_root, "benchmarks", "gate1_report.json")
    safe_json_save(report, out_j)
    reg.record("gate1_base_contract", "completed", "Gate1", metrics=report, artifacts={"ckpt": p1_ckpt, "fig": fig_p, "json": out_j})
    print(f"[Gate 1 {'PASSED' if passed else 'FAILED'}] {json.dumps(report)}", flush=True)


if __name__ == "__main__":
    main()
