"""
Workstream W1: Rigorous Full-Split Re-Evaluation & End-to-End Latency Audit (Zero Retraining).

Addresses Peer-Review Flaw #4 completely on existing Drive checkpoints:
  W1.1: Full 677-chair unseen evaluation separating:
          - Val[0:16]     (historical 16-chair tuning panel)
          - Test[16:677]  (N=661 completely untouched held-out test chairs)
          - All 677       (full official EPFL-IVRL/ShapeNetSDF validation split)
        Compares Phase 2 (1,792-D), Zero-VAE 512-D Fisher-SVD, Zero-VAE 512-D Plain Euclidean SVD (D_F=I),
        and Trained Stage 3 512-D VAE (+ 15% latent Gaussian noise stress test on N=128 held-out chairs).
  W1.2: Matched 3-Seed N=256 (128^3 MC) evaluation for BOTH 60-step Teacher samplers AND
        2-Rectified Flow (NFE=2, 4, 8, 16) against TRUE ShapeNetSDF GT point clouds on held-out Test[16:272]
        (zero overlap with Val[0:16]). Drops opaque composite score; reports |1-NNA - 50|.
  W1.3: Honest End-to-End Latency Breakdown (DiT ODE + VAE decode + 64^3/96^3/128^3 dense & coarse-to-fine
        narrow-band INR grid evaluation + Marching Cubes).
"""
import argparse
import json
import math
import os
import time
import numpy as np
import torch
import trimesh
from skimage import measure
from cfsd.io_utils import cleanup_gpu, get_device_and_amp, load_yaml_config, safe_json_save, safe_load
from cfsd.metrics import (
    cd_f1_pair, compute_mmd_cov_1nna, extract_mesh_mc,
    pairwise_chamfer_matrix, surface_eikonal_mae, voxel_jsd_28,
)
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.models.phase4_spectral_dit import TextCondLatentDiT1D_V4
from cfsd.models.sampler import sample_ode_v4
from cfsd.render import save_shaded_gallery


@torch.no_grad()
def extract_mesh_narrowband(
    inr_model,
    theta_1: torch.Tensor,
    res: int = 128,
    coarse_res: int = 32,
    bound: float = 1.02,
    band_thresh: float = 0.14,
    amp_dtype=torch.bfloat16,
):
    """Exact 2-level coarse-to-fine narrow-band grid evaluation + Marching Cubes."""
    device = theta_1.device
    use_amp = device.type == "cuda"

    # 1. Coarse 32^3 evaluation
    t0 = time.perf_counter()
    clin = torch.linspace(-bound, bound, coarse_res, device=device)
    cgx, cgy, cgz = torch.meshgrid(clin, clin, clin, indexing="ij")
    cgrid = torch.stack([cgx, cgy, cgz], dim=-1).reshape(-1, 3)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        cval = inr_model(cgrid.unsqueeze(0), theta_1).squeeze(0).squeeze(-1).reshape(1, 1, coarse_res, coarse_res, coarse_res).float()

    # 2. Upsample coarse SDF and identify narrow band around zero-level set
    fval_approx = torch.nn.functional.interpolate(cval, size=(res, res, res), mode="trilinear", align_corners=True).squeeze(0).squeeze(0)
    mask = (fval_approx.abs() < band_thresh)
    idx_flat = torch.nonzero(mask.reshape(-1), as_tuple=False).squeeze(-1)

    # 3. Evaluate fine INR only on narrow-band voxels
    flin = torch.linspace(-bound, bound, res, device=device)
    fgx, fgy, fgz = torch.meshgrid(flin, flin, flin, indexing="ij")
    fgrid = torch.stack([fgx, fgy, fgz], dim=-1).reshape(-1, 3)
    pts_nb = fgrid[idx_flat]
    out_nb = []
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        for i in range(0, pts_nb.shape[0], 65536):
            out_nb.append(inr_model(pts_nb[i : i + 65536].unsqueeze(0), theta_1).squeeze(0).squeeze(-1).float())
    if out_nb:
        vals_nb = torch.cat(out_nb, dim=0)
        vol_t = fval_approx.reshape(-1).clone()
        vol_t[idx_flat] = vals_nb
        vol = vol_t.reshape(res, res, res).cpu().numpy()
    else:
        vol = fval_approx.cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    grid_ms = (time.perf_counter() - t0) * 1000.0
    frac_eval = float(idx_flat.numel()) / float(res ** 3)

    t1 = time.perf_counter()
    mesh = None
    if np.isfinite(vol).all() and vol.min() < 0.0 < vol.max():
        try:
            verts, faces, _, _ = measure.marching_cubes(vol, level=0.0)
            verts = (verts / (res - 1.0)) * (2.0 * bound) - bound
            mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        except Exception:
            mesh = None
    mc_ms = (time.perf_counter() - t1) * 1000.0
    return mesh, grid_ms, mc_ms, frac_eval


def _load_all_val_gt_and_surf(idx_d):
    gts, sfs = [], []
    for sh in idx_d["splits"]["val"]["shards"]:
        d = safe_load(sh["shard_pt"])
        gts.append(d["gt"].float())
        sfs.append(d["surf"].float())
    return torch.cat(gts, dim=0), torch.cat(sfs, dim=0)


def _summarize_slice(f1s, cds, c1s, mcs, eiks, ious, lo, hi):
    sl = slice(lo, hi)
    return {
        "n": int(hi - lo),
        "f1_pct": round(float(np.nanmean(f1s[sl])), 3),
        "f1_std": round(float(np.nanstd(f1s[sl])), 3),
        "ucd2": round(float(np.nanmean(cds[sl])), 6),
        "iou_pct": round(float(np.nanmean(ious[sl])) * 100.0, 2),
        "single_comp_pct": round(float(np.nanmean(c1s[sl])) * 100.0, 2),
        "mean_components": round(float(np.nanmean(mcs[sl])), 3),
        "eikmae": round(float(np.nanmean(eiks[sl])), 4),
    }


def _eval_codes_all677(inr, codes_all, gt_all, sf_all, name, device="cuda", amp_dtype=torch.bfloat16, res=128):
    N = codes_all.shape[0]
    f1s, cds, c1s, mcs, eiks, ious = [], [], [], [], [], []
    t0 = time.time()
    for i in range(N):
        th = codes_all[i : i + 1].float().to(device)
        gt_np = gt_all[i].numpy()
        # Surface IoU on ShapeNetSDF near-surface points (exact GT SDF sign)
        pts_s = sf_all[i : i + 1, :2048, :3].to(device)
        sdf_s = sf_all[i : i + 1, :2048, 3:].to(device)
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
                pred_s = inr(pts_s, th).float()
            p_in, g_in = (pred_s < 0.0), (sdf_s < 0.0)
            iou = float(((p_in & g_in).float().sum() / (p_in | g_in).float().sum().clamp_min(1.0)).item())
        ious.append(iou)

        m = extract_mesh_mc(inr, th, res=res, amp_dtype=amp_dtype)
        u, f1 = cd_f1_pair(m, gt_np)
        f1s.append(f1 * 100.0)
        cds.append(u)
        nc = len(m.split(only_watertight=False)) if m is not None else 0
        c1s.append(1.0 if nc == 1 else 0.0)
        mcs.append(float(nc))
        if i % 4 == 0 and m is not None:
            ps_m, _ = trimesh.sample.sample_surface(m, 1024)
            eiks.append(surface_eikonal_mae(inr, th, ps_m))
        else:
            eiks.append(float("nan"))

        if (i + 1) % 100 == 0 or (i + 1) == N:
            print(f"  [{name}] {i+1}/{N} ({time.time()-t0:.1f}s) | F@1%={np.nanmean(f1s):.2f}% IoU={100*np.mean(ious):.2f}% 1C={100*np.mean(c1s):.1f}%", flush=True)

    return {
        "val_0_16": _summarize_slice(f1s, cds, c1s, mcs, eiks, ious, 0, 16),
        "heldout_16_677": _summarize_slice(f1s, cds, c1s, mcs, eiks, ious, 16, N),
        "all_677": _summarize_slice(f1s, cds, c1s, mcs, eiks, ious, 0, N),
    }


def run_w1(drive_root: str):
    device, amp_dtype, _, _ = get_device_and_amp()
    v2_root = os.path.join(drive_root, "cfsd_shapenetsdf_v2_full")
    v4_root = os.path.join(drive_root, "cfsd_shapenetsdf_v4")
    out_dir = os.path.join(v4_root, "rebuttal_v5", "w1_full_eval")
    os.makedirs(out_dir, exist_ok=True)
    report_p = os.path.join(out_dir, "w1_report.json")

    idx_d = json.load(open(os.path.join(v2_root, "data_cache", "dataset_index.json")))
    p1_ckpt = os.path.join(v4_root, "phase1_v4", "phase1_v4_full_base.pt")
    p2_ds = safe_load(os.path.join(v4_root, "phase2_v4", "canonical_v4_dataset.pt"))
    s3_best = os.path.join(v4_root, "phase3_v4", "s3_v4_512d", "best.pt")
    s3_lat = os.path.join(v4_root, "phase3_v4", "s3_v4_512d", "latents.pt")
    text_data = safe_load(os.path.join(v2_root, "v21_autonomous", "text_v21", "cfsd_v21_clean_text_72t.pt"))

    inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
    vck, lck = safe_load(s3_best), safe_load(s3_lat)
    lt, lc = int(vck["latent_tokens"]), int(vck["latent_ch"])
    vae = SVDSkipFisherKLVAE(inr.code_dim, lt, lc, int(vck["hidden_dim"])).to(device).eval()
    vae.load_state_dict(vck["model_state_dict"], strict=True)

    cm = p2_ds["code_mean"].float()
    cs = p2_ds["code_std"].float().clamp_min(1e-5)
    tr_norm = (p2_ds["train_codes"].float() - cm) / cs
    va_norm = (p2_ds["val_codes"].float() - cm) / cs
    tr_fish = p2_ds["train_fisher"].float().clamp(0.2, 10.0)
    lm, ls = lck["latent_mean"].float(), lck["latent_std"].float().clamp_min(1e-5)

    gt_all, sf_all = _load_all_val_gt_and_surf(idx_d)
    N_val = len(gt_all)
    print(f"[W1] Loaded all {N_val} unseen validation chairs from ShapeNetSDF.", flush=True)

    # =========================================================================
    # W1.1: Full 677-Chair Reconstruction Audit (P2, Fisher-SVD, Plain-SVD, S3 VAE)
    # =========================================================================
    w1_1_p = os.path.join(out_dir, "w1_1_all677.json")
    if os.path.exists(w1_1_p):
        w1_1 = json.load(open(w1_1_p))
        print("[W1.1] Loaded cached all-677 results.", flush=True)
    else:
        print("[W1.1] Computing Zero-VAE 512-D Fisher-SVD vs. Plain Euclidean SVD (D_F=I)...", flush=True)
        with torch.no_grad():
            X_tr = tr_norm.to(device)
            X_va = va_norm.to(device)
            # Fisher-weighted SVD
            sqrt_g = torch.sqrt(tr_fish.mean(dim=0).clamp_min(0.1).to(device))
            _, S_f, V_f = torch.svd_lowrank(X_tr * sqrt_g.unsqueeze(0), q=544, niter=8)
            Vf = V_f[:, :512]
            Xf_va = X_va * sqrt_g.unsqueeze(0)
            va_fish_svd_var = 100.0 * float(((Xf_va @ Vf) ** 2).sum().item()) / float((Xf_va ** 2).sum().item())
            codes_fish_svd = (((Xf_va @ Vf) @ Vf.T) / sqrt_g.unsqueeze(0)).cpu() * cs + cm

            # Unweighted Euclidean SVD (D_F = I)
            _, S_e, V_e = torch.svd_lowrank(X_tr, q=544, niter=8)
            Ve = V_e[:, :512]
            va_euc_svd_var_euc = 100.0 * float(((X_va @ Ve) ** 2).sum().item()) / float((X_va ** 2).sum().item())
            # Also Fisher-weighted variance explained by Euclidean SVD
            X_euc_rec = (X_va @ Ve) @ Ve.T
            va_euc_svd_var_fish = 100.0 * (1.0 - float((((X_va - X_euc_rec) * sqrt_g.unsqueeze(0)) ** 2).sum().item()) / float((Xf_va ** 2).sum().item()))
            codes_euc_svd = X_euc_rec.cpu() * cs + cm

            # Trained Stage 3 VAE deterministic reconstructions
            codes_s3_list = []
            for i in range(0, N_val, 64):
                z_b = lck["val_mu"][i : i + 64].float().to(device)
                codes_s3_list.append((vae.decode(z_b).cpu() * cs + cm))
            codes_s3 = torch.cat(codes_s3_list, dim=0)

            # +15% latent noise on N=128 untouched held-out test chairs [16:144]
            torch.manual_seed(42)
            z_ho = lck["val_mu"][16:144].float().to(device)
            z_ho_n15 = ((z_ho - lm.to(device)) / ls.to(device) + 0.15 * torch.randn_like(z_ho)) * ls.to(device) + lm.to(device)
            codes_s3_n15 = (vae.decode(z_ho_n15).cpu() * cs + cm)
            del X_tr, X_va, Xf_va, X_euc_rec
            cleanup_gpu()

        w1_1 = {
            "fisher_svd_512_val_var_pct": round(va_fish_svd_var, 2),
            "euclid_svd_512_val_var_euc_pct": round(va_euc_svd_var_euc, 2),
            "euclid_svd_512_val_var_fish_pct": round(va_euc_svd_var_fish, 2),
            "phase2_1792d": _eval_codes_all677(inr, p2_ds["val_codes"].float(), gt_all, sf_all, "P2-1792D", device, amp_dtype, res=128),
            "zero_vae_fisher_svd_512d": _eval_codes_all677(inr, codes_fish_svd, gt_all, sf_all, "FisherSVD-512D", device, amp_dtype, res=128),
            "zero_vae_euclid_svd_512d": _eval_codes_all677(inr, codes_euc_svd, gt_all, sf_all, "EuclidSVD-512D", device, amp_dtype, res=128),
            "stage3_vae_512d": _eval_codes_all677(inr, codes_s3, gt_all, sf_all, "Stage3-VAE", device, amp_dtype, res=128),
        }
        # Evaluate +15% z-noise on N=128 untouched held-out chairs
        n15_f1, n15_c1, n15_mc = [], [], []
        for k in range(128):
            mn = extract_mesh_mc(inr, codes_s3_n15[k : k + 1].to(device), res=112, amp_dtype=amp_dtype)
            _, fn = cd_f1_pair(mn, gt_all[16 + k].numpy())
            nc = len(mn.split(only_watertight=False)) if mn is not None else 0
            n15_f1.append(fn * 100.0); n15_c1.append(1.0 if nc == 1 else 0.0); n15_mc.append(float(nc))
        w1_1["stage3_noisy15_heldout128"] = {
            "n": 128,
            "f1_pct": round(float(np.mean(n15_f1)), 2),
            "single_comp_pct": round(float(np.mean(n15_c1)) * 100.0, 2),
            "mean_components": round(float(np.mean(n15_mc)), 3),
        }
        safe_json_save(w1_1, w1_1_p)
        print(f"[W1.1 DONE] {json.dumps(w1_1, indent=2)}", flush=True)

    # =========================================================================
    # W1.2: Matched 3-Seed N=256 (128^3 MC) on Held-Out Test[16:272] vs TRUE GT
    # =========================================================================
    w1_2_p = os.path.join(out_dir, "w1_2_n256_matched.json")
    if os.path.exists(w1_2_p):
        w1_2 = json.load(open(w1_2_p))
        print("[W1.2] Loaded cached matched 3-seed N=256 results.", flush=True)
    else:
        print("[W1.2] Building held-out N=256 reference sets (TRUE ShapeNetSDF GT + P2 meshes) on Test[16:272]...", flush=True)
        # True GT 2048-pt clouds from Test[16:272] (zero overlap with Val[0:16])
        rng = np.random.default_rng(42)
        gt_ref_pcs = []
        p2_ref_pcs = []
        for idx in range(16, 272):
            pts = gt_all[idx].numpy()
            sel = rng.choice(len(pts), 2048, replace=False)
            gt_ref_pcs.append(pts[sel].astype(np.float32) / 2.0)
            mr = extract_mesh_mc(inr, p2_ds["val_codes"][idx : idx + 1].float().to(device), res=128, amp_dtype=amp_dtype)
            pr, _ = trimesh.sample.sample_surface(mr, 2048)
            p2_ref_pcs.append(pr.astype(np.float32) / 2.0)
        R_gt = np.stack(gt_ref_pcs)
        R_p2 = np.stack(p2_ref_pcs)
        M_rr_gt = pairwise_chamfer_matrix(R_gt, R_gt, device)
        M_rr_p2 = pairwise_chamfer_matrix(R_p2, R_p2, device)

        # Load trained Stage 4B teacher + weak model + Reflow-2 student
        p4b_best = os.path.join(v4_root, "phase4_v4", "stage4b_warm_dual", "best_ema.pt")
        p4b_weak = os.path.join(v4_root, "phase4_v4", "stage4b_warm_dual", "weak_ema.pt")
        rf2_ckpt = os.path.join(v4_root, "phase4_v4", "reflow2", "reflow2_ema.pt")

        bck, wck, rck = safe_load(p4b_best, map_location=device), safe_load(p4b_weak, map_location=device), safe_load(rf2_ckpt, map_location=device)
        model = TextCondLatentDiT1D_V4(**bck["model_cfg"]).to(device).eval(); model.load_state_dict(bck["ema_state_dict"])
        weak_m = TextCondLatentDiT1D_V4(**wck["model_cfg"]).to(device).eval(); weak_m.load_state_dict(wck["ema_state_dict"])
        rf_m = TextCondLatentDiT1D_V4(**rck["model_cfg"]).to(device).eval(); rf_m.load_state_dict(rck["ema_state_dict"])

        sqrt_g = torch.sqrt(tr_fish.mean(dim=0).clamp_min(0.1).to(device)).unsqueeze(1)
        with torch.no_grad():
            ch_e = ((vae.dec_lin.weight.detach().float().to(device) * sqrt_g).norm(dim=0) * ls.reshape(-1).to(device)).clamp_min(1e-6).view(lt, lc)
            ch_e = (ch_e / ch_e.mean().clamp_min(1e-8)).cpu()
        s3_space = {"vae": vae, "latent_shape": (lt, lc), "lat_mean": lm, "lat_std": ls, "ch_energy": ch_e}

        c_ho = text_data["va_clip_nat"][16:272]
        t_ho = text_data["va_t5_nat"][16:272]
        m_ho = text_data["va_m_nat"][16:272]

        def _eval_3seed_n256(tag, sampler_model, steps, kw):
            seed_res = []
            for sd in (42, 43, 44):
                zg, ms_dit = sample_ode_v4(sampler_model, c_ho, t_ho, m_ho, s3_space, steps=steps, seed=sd, amp_dtype=amp_dtype, **kw)
                z_un = zg.reshape(-1, lt, lc).to(device) * ls.to(device) + lm.to(device)
                with torch.no_grad():
                    th_gen = vae.decode(z_un) * cs.to(device) + cm.to(device)
                gen_pcs, comps, eiks = [], [], []
                for i in range(256):
                    mg = extract_mesh_mc(inr, th_gen[i : i + 1], res=128, amp_dtype=amp_dtype)
                    if mg is not None:
                        nc = len(mg.split(only_watertight=False))
                        comps.append(nc)
                        pg, _ = trimesh.sample.sample_surface(mg, 2048)
                        gen_pcs.append(pg.astype(np.float32) / 2.0)
                        if i < 64:
                            eiks.append(surface_eikonal_mae(inr, th_gen[i : i + 1], pg))
                G = np.stack(gen_pcs)
                M_gg = pairwise_chamfer_matrix(G, G, device)
                mmd_gt, cov_gt, nna_gt = compute_mmd_cov_1nna(M_gg, M_rr_gt, pairwise_chamfer_matrix(G, R_gt, device))
                mmd_p2, cov_p2, nna_p2 = compute_mmd_cov_1nna(M_gg, M_rr_p2, pairwise_chamfer_matrix(G, R_p2, device))
                seed_res.append({
                    "ms_dit_vae": round(ms_dit, 2),
                    "valid": len(gen_pcs),
                    "gt_1nna_pct": round(nna_gt * 100.0, 2),
                    "gt_abs_nna_err": round(abs(nna_gt * 100.0 - 50.0), 2),
                    "gt_cov_pct": round(cov_gt * 100.0, 2),
                    "gt_mmd_x1e3": round(mmd_gt * 1e3, 4),
                    "gt_jsd_28": round(voxel_jsd_28(G, R_gt), 5),
                    "p2_1nna_pct": round(nna_p2 * 100.0, 2),
                    "p2_cov_pct": round(cov_p2 * 100.0, 2),
                    "p2_mmd_x1e3": round(mmd_p2 * 1e3, 4),
                    "p2_jsd_28": round(voxel_jsd_28(G, R_p2), 5),
                    "single_comp_pct": round(100.0 * sum(c == 1 for c in comps) / max(1, len(comps)), 2),
                    "mean_components": round(float(np.mean(comps)), 3),
                    "surface_eikmae": round(float(np.nanmean(eiks)), 4),
                })
            agg = {
                k: {"mean": round(float(np.mean([s[k] for s in seed_res])), 4), "std": round(float(np.std([s[k] for s in seed_res])), 4)}
                for k in seed_res[0].keys()
            }
            print(f"  [W1.2 {tag}] GT 1-NNA={agg['gt_1nna_pct']['mean']:.2f}±{agg['gt_1nna_pct']['std']:.2f}% (|err|={agg['gt_abs_nna_err']['mean']:.2f}) COV={agg['gt_cov_pct']['mean']:.2f}% MMD={agg['gt_mmd_x1e3']['mean']:.3f} JSD={agg['gt_jsd_28']['mean']:.5f} 1C={agg['single_comp_pct']['mean']:.2f}%", flush=True)
            return {"summary": agg, "seeds": seed_res}

        w1_2 = {
            "teacher_pure_vc_60st": _eval_3seed_n256("teacher_pure_vc_60st", model, 60, dict(mode="pure_vc", taper_gamma=0.10)),
            "teacher_autoguid_60st": _eval_3seed_n256("teacher_autoguid_60st", model, 60, dict(mode="autoguidance", weak_model=weak_m, w_auto=0.25, taper_gamma=0.10)),
            "teacher_int_apg_60st": _eval_3seed_n256("teacher_int_apg_60st", model, 60, dict(mode="interval_apg", w_cfg=1.8, taper_gamma=0.10)),
            "reflow2_nfe2": _eval_3seed_n256("reflow2_nfe2", rf_m, 2, dict(mode="pure_vc", taper_gamma=0.10)),
            "reflow2_nfe4": _eval_3seed_n256("reflow2_nfe4", rf_m, 4, dict(mode="pure_vc", taper_gamma=0.10)),
            "reflow2_nfe8": _eval_3seed_n256("reflow2_nfe8", rf_m, 8, dict(mode="pure_vc", taper_gamma=0.10)),
            "reflow2_nfe16": _eval_3seed_n256("reflow2_nfe16", rf_m, 16, dict(mode="pure_vc", taper_gamma=0.10)),
        }
        safe_json_save(w1_2, w1_2_p)

    # =========================================================================
    # W1.3: Honest End-to-End Latency Breakdown (DiT + VAE + Grid Eval + MC)
    # =========================================================================
    print("[W1.3] Profiling exact end-to-end latency breakdown (32-chair timed benchmark)...", flush=True)
    lat_res = {}
    th_bench = p2_ds["val_codes"][16:48].float().to(device)
    # Warmup
    _ = extract_mesh_mc(inr, th_bench[0:1], res=128, amp_dtype=amp_dtype)
    _ = extract_mesh_narrowband(inr, th_bench[0:1], res=128, amp_dtype=amp_dtype)

    # VAE decode latency (batch 32 -> per shape)
    z32 = lck["val_mu"][16:48].float().to(device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(10):
            _ = vae.decode(z32)
    torch.cuda.synchronize()
    vae_ms_per_shape = (time.perf_counter() - t0) * 1000.0 / (10 * 32)
    lat_res["vae_decode_ms_per_shape"] = round(vae_ms_per_shape, 4)

    for res in (64, 96, 128):
        dense_grid_ms, dense_mc_ms = [], []
        nb_grid_ms, nb_mc_ms, nb_fracs, nb_f1_diff = [], [], [], []
        lin = torch.linspace(-1.02, 1.02, res, device=device)
        gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
        grid = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3).contiguous()
        for k in range(16):
            th = th_bench[k : k + 1]
            torch.cuda.synchronize()
            tg0 = time.perf_counter()
            chunks = []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                for i in range(0, grid.shape[0], 65536):
                    chunks.append(inr(grid[i : i + 65536].unsqueeze(0), th).squeeze(0).squeeze(-1).cpu())
            vol = torch.cat(chunks, dim=0).reshape(res, res, res).float().numpy()
            torch.cuda.synchronize()
            dense_grid_ms.append((time.perf_counter() - tg0) * 1000.0)

            tm0 = time.perf_counter()
            verts, faces, _, _ = measure.marching_cubes(vol, level=0.0)
            verts = (verts / (res - 1.0)) * 2.04 - 1.02
            m_dense = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            dense_mc_ms.append((time.perf_counter() - tm0) * 1000.0)

            m_nb, ng_ms, nm_ms, frac = extract_mesh_narrowband(inr, th, res=res, coarse_res=32, band_thresh=0.14, amp_dtype=amp_dtype)
            nb_grid_ms.append(ng_ms); nb_mc_ms.append(nm_ms); nb_fracs.append(frac)
            if res == 128:
                _, fd = cd_f1_pair(m_dense, gt_all[16 + k].numpy())
                _, fn = cd_f1_pair(m_nb, gt_all[16 + k].numpy())
                nb_f1_diff.append(abs(fd - fn) * 100.0)

        lat_res[f"res_{res}"] = {
            "dense_grid_ms": round(float(np.mean(dense_grid_ms)), 2),
            "dense_mc_ms": round(float(np.mean(dense_mc_ms)), 2),
            "dense_mesh_total_ms": round(float(np.mean(dense_grid_ms) + np.mean(dense_mc_ms)), 2),
            "narrowband_grid_ms": round(float(np.mean(nb_grid_ms)), 2),
            "narrowband_mc_ms": round(float(np.mean(nb_mc_ms)), 2),
            "narrowband_mesh_total_ms": round(float(np.mean(nb_grid_ms) + np.mean(nb_mc_ms)), 2),
            "narrowband_voxel_frac_pct": round(float(np.mean(nb_fracs)) * 100.0, 2),
            "narrowband_vs_dense_f1_diff_pts": round(float(np.mean(nb_f1_diff)), 4) if nb_f1_diff else None,
        }

    full = {"w1_1_all677": w1_1, "w1_2_n256_matched": w1_2, "w1_3_latency": lat_res}
    safe_json_save(full, report_p)
    print(f"[W1 COMPLETE] Latency={json.dumps(lat_res, indent=2)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive_root", required=True)
    args = ap.parse_args()
    run_w1(args.drive_root)
