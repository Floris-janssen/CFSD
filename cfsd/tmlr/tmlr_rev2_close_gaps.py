"""TMLR Revision 2: Close all 5 remaining reviewer gaps cleanly on unit_cube_[-0.5,0.5].

100% UNCONDITIONAL (Zero Lean 4, Zero Flan-T5, Zero OpenCLIP, Zero APG, Zero Composite Quality Score).
Coordinate Scale: Strictly locked to unit_cube_[-0.5,0.5] (128^3 Narrowband MC, sym 16k F@1%).

Stages (selectable via --stage):
  1_gd_mystery_and_fig1 : GlobalDense-7441 meshes + TrainNN/ValNN memorization & detail audit across
                          all base DiTs; real v2 Fig. 1 meshes (val[0:8]); exact v2 Fig. 8 SVD curves
                          & unconditional 16-token functional energy; Phase 2 1,200 vs 1,600 step parity.
  2_matched_budgets     : p=0.00 DiT to 50k steps (matching p=0.50); Direct-WA-512 scaled to all
                          5,422 chairs (43/43 train shards) + 50k DiT + Reflow-2 (16,384 exact pairs,
                          15k pseudo-Huber steps, NFE in {2,4,8,16}).
  3_table3_512d_svd     : Matched 1,792-D -> 512-D SVD compression test on test[0:64] comparing
                          WA-1792 vs Spatial Feature-Concat vs Pretrained Bilinear mLoRA-Asym
                          (both unweighted D_F=I and GN-weighted gamma=0.50).
  4_multicat            : Airplanes & Tables zero-tuning transfer under locked unit_cube_[-0.5,0.5]
                          (loads saved Gate5/TMLR3 ckpts if present, else optional 512/64 pilot).
"""
import argparse
import glob
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh

from cfsd.io_utils import (
    cleanup_gpu,
    get_device_and_amp,
    load_yaml_config,
    make_grad_scaler,
    safe_load,
    safe_torch_save,
)
from cfsd.metrics import surface_eikonal_mae
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.option_a.kt1_cifar10_2d import UncondSpectralDiT1D, sample_euler_ode, sample_heun_ode
from cfsd.option_a.kt2_3d_conceptual_and_vram import (
    PretrainedBilinearMLoRA3DINR,
    SpatialFeatureConcat3DINR,
    fit_phase2_3d_generic,
    load_split_tensors,
    train_phase1_3d_baseline,
)
from cfsd.option_a.logger import peak_vram_gb, reset_vram, save_run_record
from cfsd.rebuttal.w1_full_eval_and_latency import extract_mesh_narrowband
from cfsd.tmlr.metrics_unitcube import (
    COORD_SCALE_TAG,
    cd_f1_unitcube,
    mesh_topology_stats,
    pairwise_chamfer_unitcube,
    to_unit_cube,
)
from cfsd.tmlr.tmlr1_full64_rep_and_vae import (
    GlobalDense7441INR,
    eval_all677_unitcube,
    fit_phase2_full,
    load_all_val_gt_surf,
    set_seed,
)
from cfsd.tmlr.tmlr2_full64_dit_reflow_edit import (
    build_spectral_transform,
    eval_3seed_256_unitcube,
    inverse_spectral_transform,
    train_uncond_dit,
)
from cfsd.trainers.phase1_trainer import _kmeans_3d_anchors, train_phase1_v4
from cfsd.trainers.phase2_fitter import fit_batch_cores_and_fp32_fisher


def find_first(paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None


def find_glob_latest(patterns):
    cands = []
    for pat in patterns:
        cands.extend(glob.glob(pat))
    cands = sorted(set(cands), key=os.path.getmtime, reverse=True)
    return cands[0] if cands else None


def load_train_gt_uc(idx_d: dict, max_n: int = None, n_pts: int = 2048, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pcs = []
    tot = 0
    for sh in idx_d["splits"]["train"]["shards"]:
        d = safe_load(sh["shard_pt"])
        gt = d["gt"].float().numpy()
        for i in range(gt.shape[0]):
            sel = rng.choice(gt.shape[1], min(n_pts, gt.shape[1]), replace=False)
            pcs.append(to_unit_cube(gt[i][sel]))
            tot += 1
            if max_n is not None and tot >= max_n:
                return np.stack(pcs, axis=0).astype(np.float32)
    return np.stack(pcs, axis=0).astype(np.float32)


def mesh_detail_stats(mesh) -> dict:
    """Geometric complexity & surface sharpness metrics to diagnose blobbiness/oversmoothing."""
    if mesh is None or len(mesh.faces) == 0:
        return {"faces": 0, "area": 0.0, "dihedral_p90": 0.0, "dihedral_mean": 0.0}
    area = float(mesh.area) / 4.0  # unit_cube [-0.5, 0.5]^3 scale factor (1/2)^2
    try:
        ang = np.asarray(mesh.face_adjacency_angles, dtype=np.float32)
        if ang.size > 0:
            d_mean = float(np.mean(ang))
            d_p90 = float(np.percentile(ang, 90))
        else:
            d_mean = d_p90 = 0.0
    except Exception:
        d_mean = d_p90 = 0.0
    return {"faces": int(len(mesh.faces)), "area": area, "dihedral_mean": d_mean, "dihedral_p90": d_p90}


@torch.no_grad()
def compute_nn_diagnostics(
    pcs_gen_uc: np.ndarray,
    train_own_uc: np.ndarray,
    train1024_uc: np.ndarray,
    val_uc: np.ndarray,
    device: str = "cuda",
    batch_r: int = 128,
):
    """Compute nearest-neighbor Chamfer-L2 to own training set, shared train[0:1024], and val[16:272]."""
    def _min_nn(A_np, B_np):
        # Asymmetric-friendly batched exact symmetric squared Chamfer min over B for each row of A
        B_t = torch.tensor(B_np, dtype=torch.float32, device=device)
        A_t = torch.tensor(A_np, dtype=torch.float32, device=device)
        # Subsample 1024 pts for fast exact 256 x 5422 pairwise CD matrix (same ranking)
        if A_t.shape[1] > 1024:
            A_t = A_t[:, :1024, :]
        if B_t.shape[1] > 1024:
            B_t = B_t[:, :1024, :]
        mins = np.full(A_t.shape[0], np.inf, dtype=np.float64)
        argmins = np.zeros(A_t.shape[0], dtype=np.int64)
        for i in range(A_t.shape[0]):
            ai = A_t[i : i + 1]
            for j in range(0, B_t.shape[0], batch_r):
                bj = B_t[j : j + batch_r]
                d2 = torch.cdist(ai.expand(bj.shape[0], -1, -1), bj).pow(2)
                cd = (d2.min(2).values.mean(1) + d2.min(1).values.mean(1)).cpu().numpy()
                k = int(np.argmin(cd))
                if cd[k] < mins[i]:
                    mins[i] = float(cd[k])
                    argmins[i] = j + k
        return mins, argmins

    d_own, idx_own = _min_nn(pcs_gen_uc, train_own_uc)
    d_t1k, _ = _min_nn(pcs_gen_uc, train1024_uc)
    d_val, _ = _min_nn(pcs_gen_uc, val_uc)
    val_med = float(np.median(d_val))
    ratio_mean = float(np.mean(d_own) / max(np.mean(d_val), 1e-12))
    ratio_med = float(np.median(d_own) / max(val_med, 1e-12))
    near_copy_pct = float(np.mean(d_own < 0.5 * val_med) * 100.0)
    closer_tr_pct = float(np.mean(d_own < d_val) * 100.0)
    return {
        "n_gen": int(pcs_gen_uc.shape[0]),
        "n_train_own": int(train_own_uc.shape[0]),
        "d_train_own_mean_x1e3": round(float(np.mean(d_own)) * 1000.0, 4),
        "d_train_own_med_x1e3": round(float(np.median(d_own)) * 1000.0, 4),
        "d_train1024_mean_x1e3": round(float(np.mean(d_t1k)) * 1000.0, 4),
        "d_val_mean_x1e3": round(float(np.mean(d_val)) * 1000.0, 4),
        "d_val_med_x1e3": round(val_med * 1000.0, 4),
        "ratio_own_over_val_mean": round(ratio_mean, 4),
        "ratio_own_over_val_med": round(ratio_med, 4),
        "near_copy_lt_0p5_valmed_pct": round(near_copy_pct, 2),
        "closer_to_train_than_val_pct": round(closer_tr_pct, 2),
        "first8_own_nn_idx": [int(x) for x in idx_own[:8]],
        "first8_own_nn_cd_x1e3": [round(float(x) * 1000.0, 4) for x in d_own[:8]],
    }


def sample_seed101_pcs_and_stats(
    ema_dit,
    spec: dict,
    decode_fn,
    inr,
    n_gen: int = 256,
    export_dir: str = None,
    device: str = "cuda",
    amp_dtype=torch.bfloat16,
    seed: int = 101,
):
    if export_dir:
        os.makedirs(export_dir, exist_ok=True)
    g = torch.Generator(device=device).manual_seed(seed)
    z0 = torch.randn(n_gen, 512, generator=g, device=device)
    with torch.no_grad():
        z_norm = sample_heun_ode(ema_dit, z0, steps=30, amp_dtype=amp_dtype)
        theta_gen = decode_fn(inverse_spectral_transform(z_norm, spec, device))
    pcs, details, c1s = [], [], []
    for i in range(n_gen):
        m, _, _, _ = extract_mesh_narrowband(inr, theta_gen[i : i + 1], res=128, coarse_res=32, amp_dtype=amp_dtype)
        if export_dir and i < 16 and m is not None:
            m.export(os.path.join(export_dir, f"sample_{i:02d}.ply"))
        if m is not None and len(m.faces) > 0:
            pts_raw, _ = trimesh.sample.sample_surface(m, 2048)
            pcs.append(to_unit_cube(pts_raw))
            _, c1, _ = mesh_topology_stats(m)
            c1s.append(c1)
            details.append(mesh_detail_stats(m))
        else:
            pcs.append(np.zeros((2048, 3), dtype=np.float32))
            c1s.append(0.0)
            details.append({"faces": 0, "area": 0.0, "dihedral_mean": 0.0, "dihedral_p90": 0.0})
    pcs = np.stack(pcs, axis=0)
    det_summary = {
        "mean_faces": round(float(np.mean([d["faces"] for d in details])), 1),
        "mean_area_uc": round(float(np.mean([d["area"] for d in details])), 4),
        "mean_dihedral_rad": round(float(np.mean([d["dihedral_mean"] for d in details])), 4),
        "mean_dihedral_p90_rad": round(float(np.mean([d["dihedral_p90"] for d in details])), 4),
        "seed101_1comp_pct": round(float(np.mean(c1s)) * 100.0, 2),
    }
    return pcs, det_summary


def svd_variance_curve(tr_codes: torch.Tensor, va_codes: torch.Tensor, gn_weights: torch.Tensor = None, ks=(64, 128, 256, 384, 512), device="cuda"):
    """Compute exact train & unseen validation variance explained across ranks k."""
    X_tr = tr_codes.float()
    X_va = va_codes.float()
    mu = X_tr.mean(dim=0, keepdim=True)
    std = X_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Z_tr = (X_tr - mu) / std
    Z_va = (X_va - mu) / std
    if gn_weights is not None:
        w = gn_weights.float().clamp(0.2, 10.0).sqrt().unsqueeze(0)
        Z_tr = Z_tr * w
        Z_va = Z_va * w
    _, S, Vh = torch.linalg.svd(Z_tr.to(device), full_matrices=False)
    S = S.cpu()
    Vh = Vh.cpu()
    tot_tr = float((Z_tr ** 2).sum().item())
    tot_va = float((Z_va ** 2).sum().item())
    out = {"train_var_pct": {}, "val_var_pct": {}}
    for k in ks:
        if k <= Vh.shape[0]:
            Vk = Vh[:k]
            out["train_var_pct"][str(k)] = round(100.0 * float((S[:k] ** 2).sum().item()) / max(tot_tr, 1e-12), 2)
            proj = (Z_va @ Vk.T) @ Vk
            out["val_var_pct"][str(k)] = round(100.0 * float((proj ** 2).sum().item()) / max(tot_va, 1e-12), 2)
    return out


def compute_exact_token_energy_16(vae_ckpt_path: str, p2_ds: dict, device="cuda"):
    """Exact 16-token functional energy E_j = sigma_{z,j} * ||D_F (W_dec)_{:,j}||_2 for unconditional VAE."""
    ck = safe_load(vae_ckpt_path, map_location="cpu")
    tr_z = ck["train_latents"].float()  # (N, 512)
    sd = ck["model_state_dict"]
    W_dec = sd["dec_lin.weight"].float()  # (D_in, 512)
    f_bar = p2_ds["train_fisher"].float().mean(dim=0).clamp(0.2, 10.0).sqrt()  # D_F^(1/2)
    z_std = tr_z.std(dim=0).clamp_min(1e-6)
    col_norms = (W_dec * f_bar.unsqueeze(1)).norm(dim=0)
    E_dim = (z_std * col_norms).numpy()  # (512,)
    # Group into 16 ordered tokens of 32 dims
    E_tok = E_dim.reshape(16, 32).mean(axis=1)
    E_tok_norm = E_tok / max(float(E_tok.max()), 1e-12)
    # Also compute actual latent variance fraction in tokens [0:4]
    var_dim = (z_std.numpy() ** 2)
    var_tok0_4_pct = round(100.0 * float(var_dim[:128].sum()) / max(float(var_dim.sum()), 1e-12), 2)
    return {
        "E_tok_norm_16": [round(float(x), 4) for x in E_tok_norm],
        "E_dim_top5": [round(float(x), 4) for x in (E_dim[:5] / max(float(E_dim.max()), 1e-12))],
        "E_dim_bot5": [round(float(x), 4) for x in (E_dim[-5:] / max(float(E_dim.max()), 1e-12))],
        "var_tokens_0_4_pct": var_tok0_4_pct,
    }


def eval_subset_unitcube(inr, codes: torch.Tensor, gt_t, sf_t, name: str, export_dir: str = None, export_prefix: str = "s", export_n: int = 8, device="cuda", amp_dtype=torch.bfloat16):
    N = codes.shape[0]
    f1s, cds, ious, c1s, g99s, mcs, eiks = [], [], [], [], [], [], []
    per_shape = []
    if export_dir:
        os.makedirs(export_dir, exist_ok=True)
    for i in range(N):
        th = codes[i : i + 1].float().to(device)
        pts_s = sf_t[i : i + 1, :2048, :3].to(device)
        sdf_s = sf_t[i : i + 1, :2048, 3:].to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            pred_s = inr(pts_s, th).float()
        p_in, g_in = (pred_s < 0.0), (sdf_s < 0.0)
        iou = float(((p_in & g_in).float().sum() / (p_in | g_in).float().sum().clamp_min(1.0)).item())
        ious.append(iou)
        m, _, _, _ = extract_mesh_narrowband(inr, th, res=128, coarse_res=32, amp_dtype=amp_dtype)
        if export_dir and i < export_n and m is not None:
            m.export(os.path.join(export_dir, f"{export_prefix}_{i:02d}.ply"))
        u, f1 = cd_f1_unitcube(m, gt_t[i].numpy())
        f1s.append(f1 * 100.0)
        cds.append(u)
        nc, c1, g99 = mesh_topology_stats(m)
        c1s.append(c1)
        g99s.append(g99)
        mcs.append(float(nc))
        eik_i = float("nan")
        if m is not None and len(m.faces) > 0 and (i < 16 or i % 2 == 0):
            ps_m, _ = trimesh.sample.sample_surface(m, 1024)
            eik_i = surface_eikonal_mae(inr, th, ps_m)
        eiks.append(eik_i)
        if i < 8:
            per_shape.append({"idx": i, "f1_pct": round(f1 * 100.0, 2), "iou_pct": round(iou * 100.0, 2), "nc": int(nc)})
    res = {
        "n": int(N),
        "f1_pct": round(float(np.nanmean(f1s)), 2),
        "f1_std": round(float(np.nanstd(f1s)), 2),
        "ucd2_x1e4": round(float(np.nanmean(cds)) * 1e4, 4),
        "iou_pct": round(float(np.mean(ious)) * 100.0, 2),
        "single_comp_pct": round(float(np.mean(c1s)) * 100.0, 2),
        "main_comp_ge99pct": round(float(np.mean(g99s)) * 100.0, 2),
        "mean_components": round(float(np.mean(mcs)), 3),
        "surface_eikmae": round(float(np.nanmean(eiks)), 4),
        "first8": per_shape,
    }
    print(f"  [{name} N={N}] F@1%={res['f1_pct']}% uCD2={res['ucd2_x1e4']} IoU={res['iou_pct']}% 1C={res['single_comp_pct']}% Eik={res['surface_eikmae']}", flush=True)
    return res


def run_stage1_gd_mystery_and_fig1(args, idx_d, device, amp_dtype):
    print("\n================ REV2 STAGE 1: GD MYSTERY, FIG 1 v2, FIG 8 v2, P2 STEP PARITY ================", flush=True)
    t0 = time.time()
    out_dir = os.path.join(args.out_dir, "stage1")
    os.makedirs(out_dir, exist_ok=True)
    gt_val, sf_val = load_all_val_gt_surf(idx_d)
    val_un_list = [safe_load(sh["shard_pt"])["unif"].float() for sh in idx_d["splits"]["val"]["shards"][:1]]
    un_val0 = torch.cat(val_un_list, dim=0)

    # Load full 5,422 and shared 1,024 train GT point clouds in unit_cube_[-0.5,0.5]
    train_all_uc = load_train_gt_uc(idx_d, max_n=None, n_pts=2048, seed=2026)
    train_1024_uc = train_all_uc[:1024]
    val_ref_uc = np.stack([
        to_unit_cube(gt_val[16 + i].numpy()[np.random.default_rng(2026 + i).choice(gt_val.shape[1], 2048, replace=False)])
        for i in range(256)
    ], axis=0).astype(np.float32)

    # Load core checkpoints
    p2_1792 = safe_load(os.path.join(args.p2_dir, "p2_wa1792", "p2_dataset_full_tr43sh_allval.pt"))
    inr_1792 = FastLocalizedINR_V4.from_checkpoint(args.wa1792_p1_ckpt, device=device)
    cm17, cs17 = p2_1792["code_mean"].float().to(device), p2_1792["code_std"].float().clamp_min(1e-5).to(device)

    p2_512_path = find_glob_latest([
        os.path.join(args.p2_dir, "p2_direct_wa512", "p2_dataset_full_tr43sh_allval.pt"),
        os.path.join(args.p2_dir, "p2_direct_wa512", "p2_dataset_full_tr*sh_allval.pt"),
    ])
    p2_512 = safe_load(p2_512_path)
    inr_512 = FastLocalizedINR_V4.from_checkpoint(args.wa512_p1_ckpt, device=device)

    gd_dir = os.path.join(args.tmlr1_dir, "global_dense_7441")
    gd_ck = safe_load(os.path.join(gd_dir, "phase1_global_dense_7441.pt"), map_location=device)
    gd_inr = GlobalDense7441INR().to(device)
    gd_inr.load_state_dict(gd_ck["state_dict"]); gd_inr.eval(); gd_inr.freeze_bases_()
    gd_ds_path = find_glob_latest([os.path.join(gd_dir, "p2_gd7441_tr*sh.pt")])
    gd_ds = safe_load(gd_ds_path)
    gd_cm, gd_cs = gd_ds["code_mean"].float().to(device), gd_ds["code_std"].float().clamp_min(1e-5).to(device)
    gd_vck = safe_load(os.path.join(gd_dir, "vae_gd7441", "best.pt"), map_location="cpu")
    gd_vae = SVDSkipFisherKLVAE(gd_inr.code_dim, 32, 16, 768, True, -7.0, 512).to(device).eval()
    gd_vae.load_state_dict(gd_vck["model_state_dict"])

    vck_p050 = safe_load(os.path.join(args.tmlr1_dir, "vae_gn_p050_l3d", "best.pt"), map_location="cpu")
    vae_p050 = SVDSkipFisherKLVAE(inr_1792.code_dim, 32, 16, 768, True, -7.0, 512).to(device).eval()
    vae_p050.load_state_dict(vck_p050["model_state_dict"])

    # 1. Global Dense Mystery: seed 101 N=256 meshes + TrainNN/ValNN memorization & detail stats
    print("\n--- [1.1] Table 5 Global Dense Mystery: TrainNN/ValNN & Geometric Detail Diagnostics ---", flush=True)
    nn_stats = {}
    detail_stats = {}

    def _run_diag(tag, ckpt_name, dim, heads, train_z, gn_w, wp, dec_fn, inr_m, own_uc, export_sub=None):
        ck_p = os.path.join(args.tmlr2_dir, ckpt_name)
        if not os.path.exists(ck_p):
            print(f"  [SKIP] missing {ck_p}", flush=True)
            return None
        spec = build_spectral_transform(train_z.float(), gn_weights=gn_w, whiten_p=wp, device=device)
        dit = UncondSpectralDiT1D(16, 32, dim, 12, heads).to(device)
        ck = safe_load(ck_p, map_location=device)
        dit.load_state_dict(ck["ema"]); dit.eval()
        exp_dir = os.path.join(args.out_dir, export_sub) if export_sub else None
        pcs, det = sample_seed101_pcs_and_stats(dit, spec, dec_fn, inr_m, 256, exp_dir, device, amp_dtype, seed=101)
        nns = compute_nn_diagnostics(pcs, own_uc, train_1024_uc, val_ref_uc, device=device)
        nn_stats[tag] = nns
        detail_stats[tag] = det
        print(
            f"  [{tag}] d_own={nns['d_train_own_mean_x1e3']:.3f} d_val={nns['d_val_mean_x1e3']:.3f} "
            f"ratio={nns['ratio_own_over_val_mean']:.3f} near_copy={nns['near_copy_lt_0p5_valmed_pct']:.1f}% "
            f"faces={det['mean_faces']:.0f} dih_p90={det['mean_dihedral_p90_rad']:.3f} 1C_s101={det['seed101_1comp_pct']:.1f}%",
            flush=True,
        )
        return nns

    gd_nns = _run_diag(
        "global_dense_7441", "dit_global_dense_7441.pt", 384, 6,
        gd_vck["train_latents"], None, 0.0,
        lambda z: gd_vae.decode(z) * gd_cs + gd_cm, gd_inr,
        train_1024_uc, export_sub="meshes_global_dense_7441",
    )
    if gd_nns is not None:
        nn_idx = gd_nns["first8_own_nn_idx"]
        np.savez_compressed(
            os.path.join(out_dir, "gd_train_nn_gt_first8.npz"),
            nn_indices=np.array(nn_idx, dtype=np.int64),
            nn_cds_x1e3=np.array(gd_nns["first8_own_nn_cd_x1e3"], dtype=np.float32),
            nn_pcs_uc=train_1024_uc[nn_idx],
        )

    gn_512 = p2_512["train_fisher"].float().mean(dim=0).clamp(0.2, 10.0)
    n_d512 = p2_512["train_codes"].shape[0]
    _run_diag(
        f"direct_wa512_n{n_d512}", "dit_direct_wa512.pt", 384, 6,
        p2_512["train_codes"], gn_512, 0.50,
        lambda z: z, inr_512,
        train_all_uc[:n_d512], export_sub=None,
    )
    vck_p000 = safe_load(os.path.join(args.tmlr1_dir, "vae_gn_p000_l3d", "best.pt"), map_location="cpu")
    vae_p000 = SVDSkipFisherKLVAE(inr_1792.code_dim, 32, 16, 768, True, -7.0, 512).to(device).eval()
    vae_p000.load_state_dict(vck_p000["model_state_dict"])
    _run_diag(
        "2stage_gn_p000_25k", "dit_2stage_gn_p000.pt", 384, 6,
        vck_p000["train_latents"], None, 0.0,
        lambda z: vae_p000.decode(z) * cs17 + cm17, inr_1792,
        train_all_uc, export_sub="meshes_2stage_gn_p000_25k",
    )
    _run_diag(
        "2stage_gn_p050_50k", "dit_2stage_gn_p050.pt", 384, 6,
        vck_p050["train_latents"], None, 0.0,
        lambda z: vae_p050.decode(z) * cs17 + cm17, inr_1792,
        train_all_uc, export_sub=None,
    )
    _run_diag(
        "2stage_gn_p050_H512_60k", "dit_2stage_gn_p050_H512_60k.pt", 512, 8,
        vck_p050["train_latents"], None, 0.0,
        lambda z: vae_p050.decode(z) * cs17 + cm17, inr_1792,
        train_all_uc, export_sub=None,
    )

    # 2. Real v2 Figure 1 Meshes on unseen val[0:8] (zero v3/v4 artifacts!)
    print("\n--- [1.2] Exporting Real v2 Figure 1 Meshes (val[0:8], 128^3 NB MC) ---", flush=True)
    fig1_dir = os.path.join(args.out_dir, "meshes_fig1_v2")
    fig1_metrics = {
        "gd_p2": eval_subset_unitcube(gd_inr, gd_ds["val_codes"][:8], gt_val[:8], sf_val[:8], "Fig1-GD-P2", fig1_dir, "gd_p2", 8, device, amp_dtype),
        "gd_vae": eval_subset_unitcube(gd_inr, gd_vck["val_rec_codes"][:8], gt_val[:8], sf_val[:8], "Fig1-GD-VAE", fig1_dir, "gd_vae", 8, device, amp_dtype),
        "wa_p2": eval_subset_unitcube(inr_1792, p2_1792["val_codes"][:8], gt_val[:8], sf_val[:8], "Fig1-WA-P2", fig1_dir, "wa_p2", 8, device, amp_dtype),
        "wa_vae": eval_subset_unitcube(inr_1792, vck_p050["val_rec_codes"][:8], gt_val[:8], sf_val[:8], "Fig1-WA-VAE", fig1_dir, "wa_vae", 8, device, amp_dtype),
        "direct_wa512": eval_subset_unitcube(inr_512, p2_512["val_codes"][:8], gt_val[:8], sf_val[:8], "Fig1-Direct512", fig1_dir, "d512", 8, device, amp_dtype),
    }

    # 3. Real v2 Figure 8 Data: SVD curves & exact unconditional 16-token functional energy
    print("\n--- [1.3] Exact v2 Figure 8 SVD Curves & Unconditional 16-Token Energy ---", flush=True)
    gn_1792_5422 = p2_1792["train_fisher"].float().mean(dim=0).clamp(0.2, 10.0)
    gn_1792_1024 = p2_1792["train_fisher"][:1024].float().mean(dim=0).clamp(0.2, 10.0)
    fig8_data = {
        "svd_curves": {
            "gd7441_n1024_unwt": svd_variance_curve(gd_ds["train_codes"][:1024], gd_ds["val_codes"], None, device=device),
            "wa1792_n1024_unwt": svd_variance_curve(p2_1792["train_codes"][:1024], p2_1792["val_codes"], None, device=device),
            "wa1792_n1024_gn": svd_variance_curve(p2_1792["train_codes"][:1024], p2_1792["val_codes"], gn_1792_1024, device=device),
            "wa1792_n5422_unwt": svd_variance_curve(p2_1792["train_codes"], p2_1792["val_codes"], None, device=device),
            "wa1792_n5422_gn": svd_variance_curve(p2_1792["train_codes"], p2_1792["val_codes"], gn_1792_5422, device=device),
            "direct512_gn": svd_variance_curve(p2_512["train_codes"], p2_512["val_codes"], gn_512, ks=(64, 128, 256, 384, 512), device=device),
        },
        "vae_p050_token_energy": compute_exact_token_energy_16(os.path.join(args.tmlr1_dir, "vae_gn_p050_l3d", "best.pt"), p2_1792, device=device),
        "vae_p000_token_energy": compute_exact_token_energy_16(os.path.join(args.tmlr1_dir, "vae_gn_p000_l3d", "best.pt"), p2_1792, device=device),
    }
    print(f"  [Fig8 SVD k=512 ValVar%] GD-1024={fig8_data['svd_curves']['gd7441_n1024_unwt']['val_var_pct']['512']} | WA-1024 unwt={fig8_data['svd_curves']['wa1792_n1024_unwt']['val_var_pct']['512']} GN={fig8_data['svd_curves']['wa1792_n1024_gn']['val_var_pct']['512']} | WA-5422 GN={fig8_data['svd_curves']['wa1792_n5422_gn']['val_var_pct']['512']}", flush=True)
    print(f"  [Fig8 Energy] p=0.50 tok0..15={fig8_data['vae_p050_token_energy']['E_tok_norm_16']} (var[0:4]={fig8_data['vae_p050_token_energy']['var_tokens_0_4_pct']}%)", flush=True)

    # 4. Phase 2 step-parity check: 1,200 vs 1,600 Adam steps on val[0:64]
    print("\n--- [1.4] Phase 2 Step-Parity Check (1,200 vs 1,600 Adam steps on val[0:64]) ---", flush=True)
    cfg = load_yaml_config(args.config)
    p1_ck = safe_load(args.wa1792_p1_ckpt)
    init_mean = p1_ck["train_code_mean"].float().to(device)
    cfg_1200 = dict(cfg["phase2"]); cfg_1200["steps"] = 1200; cfg_1200["lr"] = 2.5e-2
    c_1200, _, _, _, _ = fit_batch_cores_and_fp32_fisher(
        inr_1792, gt_val[:64], sf_val[:64], un_val0[:64], init_mean, cfg_1200, compute_fisher=False
    )
    res_1200 = eval_subset_unitcube(inr_1792, c_1200, gt_val[:64], sf_val[:64], "WA1792-Val64-1200st", None, "x", 0, device, amp_dtype)
    res_1600 = eval_subset_unitcube(inr_1792, p2_1792["val_codes"][:64], gt_val[:64], sf_val[:64], "WA1792-Val64-1600st", None, "x", 0, device, amp_dtype)
    p2_parity = {
        "steps_1200": res_1200,
        "steps_1600": res_1600,
        "delta_f1_1600_minus_1200": round(res_1600["f1_pct"] - res_1200["f1_pct"], 3),
        "delta_iou_1600_minus_1200": round(res_1600["iou_pct"] - res_1200["iou_pct"], 3),
        "delta_1comp_1600_minus_1200": round(res_1600["single_comp_pct"] - res_1200["single_comp_pct"], 3),
        "mean_code_l2_diff": round(float((p2_1792["val_codes"][:64].float() - c_1200.float()).norm(dim=1).mean().item()), 4),
    }

    summary = {
        "coord_scale": COORD_SCALE_TAG,
        "nn_memorization_diagnostics": nn_stats,
        "geometric_detail_stats": detail_stats,
        "fig1_v2_val0_8": fig1_metrics,
        "fig8_v2_data": fig8_data,
        "p2_step_parity_1200_vs_1600": p2_parity,
    }
    save_run_record(args.run_logs_dir, "TMLR_REV2", "stage1_gd_fig1_fig8", summary, " ".join(sys.argv), time.time() - t0, "shapenetsdf_chair_unitcube", 256)
    return summary


def run_stage2_matched_budgets(args, idx_d, device, amp_dtype):
    print("\n================ REV2 STAGE 2: MATCHED BUDGETS (p=0.00 50k & DIRECT-WA-512 5,422 + REFLOW-2) ================", flush=True)
    t0 = time.time()
    out_dir = os.path.join(args.out_dir, "stage2")
    os.makedirs(out_dir, exist_ok=True)
    gt_val, sf_val = load_all_val_gt_surf(idx_d)
    rng = np.random.default_rng(2026)
    gt_ref_256_uc = np.stack([
        to_unit_cube(gt_val[16 + i].numpy()[rng.choice(gt_val.shape[1], 2048, replace=False)])
        for i in range(256)
    ], axis=0).astype(np.float32)
    M_rr_uc = pairwise_chamfer_unitcube(gt_ref_256_uc, gt_ref_256_uc, device=device)
    train_all_uc = load_train_gt_uc(idx_d, max_n=None, n_pts=2048, seed=2026)
    train_1024_uc = train_all_uc[:1024]

    p2_1792 = safe_load(os.path.join(args.p2_dir, "p2_wa1792", "p2_dataset_full_tr43sh_allval.pt"))
    inr_1792 = FastLocalizedINR_V4.from_checkpoint(args.wa1792_p1_ckpt, device=device)
    cm17, cs17 = p2_1792["code_mean"].float().to(device), p2_1792["code_std"].float().clamp_min(1e-5).to(device)

    # 1. Step-matched p=0.00 DiT to 50,000 steps (matching p=0.50 50k steps!)
    print("\n--- [2.1] 2-Stage VAE p=0.00 DiT (50,000 steps, step-matched to p=0.50) ---", flush=True)
    vck_p000 = safe_load(os.path.join(args.tmlr1_dir, "vae_gn_p000_l3d", "best.pt"), map_location="cpu")
    vae_p000 = SVDSkipFisherKLVAE(inr_1792.code_dim, 32, 16, 768, True, -7.0, 512).to(device).eval()
    vae_p000.load_state_dict(vck_p000["model_state_dict"])
    spec_p000 = build_spectral_transform(vck_p000["train_latents"].float(), gn_weights=None, whiten_p=0.0, device=device)
    p000_50k_ckpt = os.path.join(out_dir, "dit_2stage_gn_p000_50k.pt")
    ema_p000_50k, w_p0, v_p0 = train_uncond_dit(
        spec_p000["Z_norm"], spec_p000["w_energy"], p000_50k_ckpt,
        "DiT-2stage_gn_p000_50k", steps=50000, device=device, amp_dtype=amp_dtype,
    )
    dec_p000 = lambda z: vae_p000.decode(z) * cs17 + cm17
    res_p000_50k = eval_3seed_256_unitcube(
        lambda m, z0: sample_heun_ode(m, z0, steps=30, amp_dtype=amp_dtype), ema_p000_50k, spec_p000, dec_p000, inr_1792,
        gt_ref_256_uc, M_rr_uc, "2stage_gn_p000_50k-59NFE",
        os.path.join(args.out_dir, "meshes_2stage_gn_p000_50k"), device, amp_dtype,
    )
    res_p000_50k["train_wall_sec"] = w_p0
    res_p000_50k["train_peak_vram_gb"] = v_p0
    pcs_p0, det_p0 = sample_seed101_pcs_and_stats(ema_p000_50k, spec_p000, dec_p000, inr_1792, 256, None, device, amp_dtype)
    res_p000_50k["nn_diagnostics"] = compute_nn_diagnostics(pcs_p0, train_all_uc, train_1024_uc, gt_ref_256_uc, device=device)
    res_p000_50k["detail_stats"] = det_p0

    # 2. Scale Direct-WA-512 to ALL 5,422 chairs (43/43 train shards, reusing cached shards 0..15 + val 0..5!)
    print("\n--- [2.2] Direct-WA-512 Phase 2 Fit: Full 43/43 Train Shards (5,422 chairs) ---", flush=True)
    cfg = load_yaml_config(args.config)
    p2_512_full = fit_phase2_full(
        args.wa512_p1_ckpt, idx_d, os.path.join(args.p2_dir, "p2_direct_wa512"),
        cfg["phase2"], compute_fisher_train=False, max_train_shards=None, device=device,
    )
    inr_512 = FastLocalizedINR_V4.from_checkpoint(args.wa512_p1_ckpt, device=device)
    gn_512_full = p2_512_full["train_fisher"].float().mean(dim=0).clamp(0.2, 10.0)
    spec_d512 = build_spectral_transform(p2_512_full["train_codes"].float(), gn_weights=gn_512_full, whiten_p=0.50, device=device)

    # Also train Direct-WA-512 (5,422) 50k DiT (H=384, depth=12, heads=6)
    print("\n--- [2.3] Direct-WA-512 (N_tr=5,422) Unconditional DiT (50k steps) ---", flush=True)
    d512_5422_ckpt = os.path.join(out_dir, "dit_direct_wa512_5422_50k.pt")
    ema_d512, w_d5, v_d5 = train_uncond_dit(
        spec_d512["Z_norm"], spec_d512["w_energy"], d512_5422_ckpt,
        "DiT-Direct-WA512-5422", steps=50000, device=device, amp_dtype=amp_dtype,
    )
    res_d512_5422 = eval_3seed_256_unitcube(
        lambda m, z0: sample_heun_ode(m, z0, steps=30, amp_dtype=amp_dtype), ema_d512, spec_d512, lambda z: z, inr_512,
        gt_ref_256_uc, M_rr_uc, "Direct-WA512-5422-59NFE",
        os.path.join(args.out_dir, "meshes_direct_wa512_5422"), device, amp_dtype,
    )
    res_d512_5422["train_wall_sec"] = w_d5
    res_d512_5422["train_peak_vram_gb"] = v_d5
    pcs_d5, det_d5 = sample_seed101_pcs_and_stats(ema_d512, spec_d512, lambda z: z, inr_512, 256, None, device, amp_dtype)
    res_d512_5422["nn_diagnostics"] = compute_nn_diagnostics(pcs_d5, train_all_uc, train_1024_uc, gt_ref_256_uc, device=device)
    res_d512_5422["detail_stats"] = det_d5

    # 3. Run 2-Rectified Flow directly on winning zero-VAE Direct-WA-512 (5,422)!
    print("\n--- [2.4] Reflow-2 on Direct-WA-512 (5,422, 16,384 exact pairs, 15k pseudo-Huber) ---", flush=True)
    rf_ckpt = os.path.join(out_dir, "reflow2_direct_wa512_5422.pt")
    rf2 = UncondSpectralDiT1D(16, 32, 384, 12, 6).to(device)
    rf2_ema = UncondSpectralDiT1D(16, 32, 384, 12, 6).to(device)
    rf_final_loss = None
    if os.path.exists(rf_ckpt):
        rck = safe_load(rf_ckpt, map_location=device)
        rf2_ema.load_state_dict(rck["ema"]); rf2_ema.eval()
        rf_final_loss = rck.get("final_loss")
        print(f"  Loaded cached {rf_ckpt}", flush=True)
    else:
        n_pairs = 16384
        z0_p = torch.randn(n_pairs, 512, device="cpu")
        z1_p = torch.empty_like(z0_p)
        with torch.no_grad():
            for s in range(0, n_pairs, 512):
                e = min(s + 512, n_pairs)
                z1_p[s:e] = sample_heun_ode(ema_d512, z0_p[s:e].to(device), steps=30, amp_dtype=amp_dtype).cpu()
        rf2.load_state_dict(ema_d512.state_dict())
        rf2_ema.load_state_dict(rf2.state_dict())
        opt_rf = torch.optim.AdamW(rf2.parameters(), lr=1.5e-4, weight_decay=1e-4)
        rf_steps = 15000
        sched_rf = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rf, T_max=rf_steps, eta_min=1e-5)
        scaler_rf = make_grad_scaler(enabled=(amp_dtype == torch.float16))
        z0_d, z1_d, w_dev = z0_p.to(device), z1_p.to(device), spec_d512["w_energy"].to(device)
        t_rf = time.time()
        for step in range(1, rf_steps + 1):
            idx = torch.randint(0, n_pairs, (128,), device=device)
            z0 = z0_d[idx]; z1 = z1_d[idx]
            t = torch.rand(128, device=device)
            zt = (1.0 - t[:, None]) * z0 + t[:, None] * z1
            v_tgt = z1 - z0
            opt_rf.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                v_pred = rf2(zt, t)
                diff = v_pred - v_tgt
                c_h = 0.05
                loss = ((torch.sqrt(diff ** 2 + c_h ** 2) - c_h) * w_dev[None, :]).mean()
            old_sc = scaler_rf.get_scale() if scaler_rf.is_enabled() else 1.0
            scaler_rf.scale(loss).backward()
            scaler_rf.unscale_(opt_rf)
            torch.nn.utils.clip_grad_norm_(rf2.parameters(), 1.0)
            scaler_rf.step(opt_rf)
            scaler_rf.update()
            if (not scaler_rf.is_enabled()) or (scaler_rf.get_scale() >= old_sc):
                sched_rf.step()
            with torch.no_grad():
                for pe, p in zip(rf2_ema.parameters(), rf2.parameters()):
                    pe.lerp_(p, 0.003)
            if step % 5000 == 0 or step == rf_steps:
                rf_final_loss = float(loss.item())
                print(f"  [Reflow2-Direct512] step {step:5d}/{rf_steps} | loss={rf_final_loss:.5f} | {time.time()-t_rf:.1f}s", flush=True)
        rf2_ema.eval()
        safe_torch_save({"ema": rf2_ema.state_dict(), "final_loss": rf_final_loss}, rf_ckpt)

    d512_rf_res = {"final_pseudo_huber_loss": rf_final_loss}
    for nfe in (2, 4, 8, 16):
        d512_rf_res[f"nfe_{nfe}"] = eval_3seed_256_unitcube(
            lambda m, z0, _s=nfe: sample_euler_ode(m, z0, steps=_s, amp_dtype=amp_dtype), rf2_ema, spec_d512, lambda z: z, inr_512,
            gt_ref_256_uc, M_rr_uc, f"Direct512-Reflow2-{nfe}NFE",
            os.path.join(args.out_dir, "meshes_direct_wa512_5422_rf2_4nfe") if nfe == 4 else None, device, amp_dtype,
        )

    summary = {
        "coord_scale": COORD_SCALE_TAG,
        "2stage_gn_p000_50k": res_p000_50k,
        "direct_wa512_5422_50k": res_d512_5422,
        "direct_wa512_5422_reflow2": d512_rf_res,
    }
    save_run_record(args.run_logs_dir, "TMLR_REV2", "stage2_matched_budgets", summary, " ".join(sys.argv), time.time() - t0, "shapenetsdf_chair_3seed_256_unitcube", 256)
    return summary


def fit_codes_and_gn_generic(model: nn.Module, gt_all, sf_all, un_all, init_mean, cfg_p2, is_bilinear=False, steps=1200, batch_size=64, compute_fisher=True, fisher_probes=6, fisher_pts=512, device="cuda", amp_dtype=torch.bfloat16):
    """Fit Phase 2 codes + strict FP32 Rademacher Gauss-Newton diagonal for any 3D INR."""
    codes_l, fish_l = [], []
    N = gt_all.shape[0]
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        cb = fit_phase2_3d_generic(
            model, gt_all[s:e], sf_all[s:e], un_all[s:e], init_mean, cfg_p2,
            is_bilinear=is_bilinear, steps=steps, device=device, amp_dtype=amp_dtype,
        ).float().cpu()
        codes_l.append(cb)
        if compute_fisher:
            th_d = cb.to(device).detach()
            gt_d = gt_all[s:e].to(device)
            sf_d = sf_all[s:e].to(device)
            f_acc = torch.zeros_like(th_d, dtype=torch.float32)
            for _ in range(fisher_probes):
                ig = torch.randint(0, gt_d.shape[1], (fisher_pts // 2,), device=device)
                is_ = torch.randint(0, sf_d.shape[1], (fisher_pts // 2,), device=device)
                pf = torch.cat([gt_d[:, ig, :].float(), sf_d[:, is_, :3].float()], dim=1)
                v = (torch.randint(0, 2, (th_d.shape[0], pf.shape[1]), device=device, dtype=torch.float32) * 2.0 - 1.0) / math.sqrt(float(pf.shape[1]))
                th_r = th_d.detach().clone().requires_grad_(True)
                sdf_f = model(pf, th_r).squeeze(-1).float()
                g_f = torch.autograd.grad((sdf_f * v).sum(), th_r, create_graph=False)[0].float()
                f_acc += g_f.pow(2)
            fish_l.append((f_acc / float(fisher_probes)).detach().cpu())
        print(f"    fit+GN {e}/{N}", flush=True)
    codes = torch.cat(codes_l, dim=0)
    fisher = torch.cat(fish_l, dim=0) if compute_fisher else None
    return codes, fisher


def eval_svd512_arm(model, tr_codes, te_codes, tr_fisher, te_gt, te_sf, name: str, device="cuda", amp_dtype=torch.bfloat16):
    """Evaluate uncompressed P2 + unweighted 512-D SVD (D_F=I) + GN-weighted 512-D SVD (gamma=0.50)."""
    cm = tr_codes.float().mean(dim=0, keepdim=True)
    cs = tr_codes.float().std(dim=0, keepdim=True).clamp_min(1e-5)
    tr_n = (tr_codes.float() - cm) / cs
    te_n = (te_codes.float() - cm) / cs

    # Compute raw normalized GN sensitivity f_raw
    cs_sq = cs ** 2
    tr_fn = (tr_fisher.float() * cs_sq).clamp_min(1e-12)
    med = float(tr_fn.median().item())
    f_raw = (tr_fn / med).mean(dim=0).clamp(0.04, 100.0)
    w_gn = f_raw.pow(0.50).clamp(0.2, 10.0).sqrt()  # D_F^(1/2)

    out = {}
    out["p2_1792"] = eval_subset_unitcube(model, te_codes, te_gt, te_sf, f"{name}-P2-1792", None, "x", 0, device, amp_dtype)

    for tag, w in [("svd512_unwt", torch.ones_like(w_gn)), ("svd512_gn_g050", w_gn)]:
        w_u = w.unsqueeze(0)
        X_tr_w = (tr_n * w_u).to(device)
        _, S, Vh = torch.linalg.svd(X_tr_w, full_matrices=False)
        V512 = Vh[:512].cpu()
        S = S.cpu()
        tr_var = round(100.0 * float((S[:512] ** 2).sum().item()) / max(float((X_tr_w.cpu() ** 2).sum().item()), 1e-12), 2)
        te_w = te_n * w_u
        te_proj_w = (te_w @ V512.T) @ V512
        te_var = round(100.0 * float((te_proj_w ** 2).sum().item()) / max(float((te_w ** 2).sum().item()), 1e-12), 2)
        te_hat = (te_proj_w / w_u) * cs + cm
        ev = eval_subset_unitcube(model, te_hat, te_gt, te_sf, f"{name}-{tag}", None, "x", 0, device, amp_dtype)
        ev["train_var_512_pct"] = tr_var
        ev["test_var_512_pct"] = te_var
        ev["train_minus_test_var_gap_pct"] = round(tr_var - te_var, 2)
        out[tag] = ev
        print(f"    [{name}-{tag}] TrainVar={tr_var}% TestVar={te_var}% (gap={tr_var-te_var:.2f}pt) F@1%={ev['f1_pct']}%", flush=True)
    return out


def run_stage3_table3_512d_svd(args, idx_d, device, amp_dtype):
    print("\n================ REV2 STAGE 3: MATCHED 1,792-D -> 512-D SVD COMPRESSION (TABLE 3) ================", flush=True)
    t0 = time.time()
    out_dir = os.path.join(args.out_dir, "stage3")
    os.makedirs(out_dir, exist_ok=True)
    cfg = load_yaml_config(args.config)
    tr_gt, tr_sf, tr_un = load_split_tensors(idx_d, "train", max_n=1024)
    te_gt, te_sf, te_un = load_split_tensors(idx_d, "test", max_n=64)
    surf_pool = tr_gt[:, ::16, :].reshape(-1, 3).float().cpu().numpy()
    init_mu = _kmeans_3d_anchors(surf_pool, k=int(cfg["phase1"]["num_anchors"]))

    results = {}

    # Arm 1: WA-1792 (reuse train[0:1024] codes + FP32 Fisher from p2_wa1792!)
    print("\n--- [3.1] WA-1792 (reusing train[0:1024] + test[0:64] @ 1,200 steps) ---", flush=True)
    wa_inr = FastLocalizedINR_V4.from_checkpoint(args.wa1792_p1_ckpt, device=device)
    wa_ck = safe_load(args.wa1792_p1_ckpt)
    wa_mean = wa_ck["train_code_mean"].float().to(device)
    wa_tr_codes_l, wa_tr_fish_l = [], []
    for si in range(8):
        sd = safe_load(os.path.join(args.p2_dir, "p2_wa1792", "train", f"codes_shard_{si:03d}.pt"))
        wa_tr_codes_l.append(sd["codes_fp16"].float())
        wa_tr_fish_l.append(sd["fisher_fp32"].float())
    wa_tr_c = torch.cat(wa_tr_codes_l, dim=0)[:1024]
    wa_tr_f = torch.cat(wa_tr_fish_l, dim=0)[:1024]
    cfg_1200 = dict(cfg["phase2"]); cfg_1200["steps"] = 1200; cfg_1200["lr"] = 2.5e-2
    wa_te_c, _, _, _, _ = fit_batch_cores_and_fp32_fisher(wa_inr, te_gt, te_sf, te_un, wa_mean, cfg_1200, compute_fisher=False)
    results["wa_1792"] = eval_svd512_arm(wa_inr, wa_tr_c, wa_te_c, wa_tr_f, te_gt, te_sf, "WA-1792", device, amp_dtype)

    # Arm 2: Spatial Feature-Concatenation 1,792-D
    print("\n--- [3.2] Spatial Feature-Concat 1,792-D -> 512-D SVD ---", flush=True)
    fc_ckpt = find_first([
        os.path.join(out_dir, "featconcat_1792_p1.pt"),
        "/content/drive/MyDrive/3d_diffusion_backups/cfsd_production/option_a_kt2/featconcat_1792_p1.pt",
        "/content/work/option_a_kt2/featconcat_1792_p1.pt",
    ])
    fc_model = SpatialFeatureConcat3DINR(
        hidden_dim=cfg["phase1"]["hidden_dim"], num_hidden=cfg["phase1"]["num_hidden"],
        num_anchors=cfg["phase1"]["num_anchors"], k_global=cfg["phase1"]["k_global"], k_local=cfg["phase1"]["k_local"],
        omega_global=cfg["phase1"]["omega_global"], omega_local=cfg["phase1"]["omega_local"],
        r_prior=cfg["phase1"]["r_prior"], init_anchors_mu=init_mu,
    ).to(device)
    if fc_ckpt:
        print(f"  Loaded cached FeatConcat P1: {fc_ckpt}", flush=True)
        d = safe_load(fc_ckpt, map_location=device)
        fc_model.load_state_dict(d["state_dict"]); fc_model.eval()
        fc_mean = d["train_code_mean"]
    else:
        fc_mean, fc_sec = train_phase1_3d_baseline(fc_model, tr_gt, tr_sf, tr_un, cfg["phase1"], "FeatConcat-1792", is_bilinear=False, steps=12000, device=device)
        fc_ckpt = os.path.join(out_dir, "featconcat_1792_p1.pt")
        safe_torch_save({"state_dict": fc_model.state_dict(), "train_code_mean": fc_mean, "p1_sec": fc_sec}, fc_ckpt)
    fc_cache = os.path.join(out_dir, "fc_tr1024_te64_gn.pt")
    if os.path.exists(fc_cache):
        fcd = safe_load(fc_cache)
        fc_tr_c, fc_tr_f, fc_te_c = fcd["tr_codes"], fcd["tr_fisher"], fcd["te_codes"]
    else:
        fc_tr_c, fc_tr_f = fit_codes_and_gn_generic(fc_model, tr_gt, tr_sf, tr_un, fc_mean, cfg_1200, False, 1200, 64, True, 6, 512, device, amp_dtype)
        fc_te_c, _ = fit_codes_and_gn_generic(fc_model, te_gt, te_sf, te_un, fc_mean, cfg_1200, False, 1200, 64, False, 6, 512, device, amp_dtype)
        safe_torch_save({"tr_codes": fc_tr_c.half(), "tr_fisher": fc_tr_f.float(), "te_codes": fc_te_c.half()}, fc_cache)
    results["feat_concat_1792"] = eval_svd512_arm(fc_model, fc_tr_c, fc_te_c, fc_tr_f, te_gt, te_sf, "FeatConcat-1792", device, amp_dtype)

    # Arm 3: Pretrained Bilinear mLoRA-Asym 1,792-D
    print("\n--- [3.3] Pretrained Bilinear mLoRA-Asym 1,792-D -> 512-D SVD ---", flush=True)
    ml_ckpt = find_first([
        os.path.join(out_dir, "mlora_asym_1792_p1.pt"),
        "/content/drive/MyDrive/3d_diffusion_backups/cfsd_production/option_a_kt2/mlora_asym_1792_p1.pt",
        "/content/work/option_a_kt2/mlora_asym_1792_p1.pt",
    ])
    ml_model = PretrainedBilinearMLoRA3DINR(
        hidden_dim=cfg["phase1"]["hidden_dim"], num_hidden=cfg["phase1"]["num_hidden"],
        r_in=cfg["phase1"]["r_in"], r_global=cfg["phase1"]["r_global"], num_anchors=cfg["phase1"]["num_anchors"],
        r_local=cfg["phase1"]["r_local"], k_global=cfg["phase1"]["k_global"], k_local=cfg["phase1"]["k_local"],
        omega_global=cfg["phase1"]["omega_global"], omega_local=cfg["phase1"]["omega_local"],
        r_prior=cfg["phase1"]["r_prior"], init_anchors_mu=init_mu,
    ).to(device)
    if ml_ckpt:
        print(f"  Loaded cached mLoRA-Asym P1: {ml_ckpt}", flush=True)
        d = safe_load(ml_ckpt, map_location=device)
        ml_model.load_state_dict(d["state_dict"]); ml_model.eval(); ml_model.freeze_bases_()
        ml_mean = d["train_code_mean"]
    else:
        ml_mean, ml_sec = train_phase1_3d_baseline(ml_model, tr_gt, tr_sf, tr_un, cfg["phase1"], "mLoRA-Asym-1792", is_bilinear=True, steps=12000, device=device)
        ml_ckpt = os.path.join(out_dir, "mlora_asym_1792_p1.pt")
        safe_torch_save({"state_dict": ml_model.state_dict(), "train_code_mean": ml_mean, "p1_sec": ml_sec}, ml_ckpt)
    ml_cache = os.path.join(out_dir, "ml_tr1024_te64_gn.pt")
    if os.path.exists(ml_cache):
        mld = safe_load(ml_cache)
        ml_tr_c, ml_tr_f, ml_te_c = mld["tr_codes"], mld["tr_fisher"], mld["te_codes"]
    else:
        ml_tr_c, ml_tr_f = fit_codes_and_gn_generic(ml_model, tr_gt, tr_sf, tr_un, ml_mean, cfg_1200, True, 1200, 64, True, 6, 512, device, amp_dtype)
        ml_te_c, _ = fit_codes_and_gn_generic(ml_model, te_gt, te_sf, te_un, ml_mean, cfg_1200, True, 1200, 64, False, 6, 512, device, amp_dtype)
        safe_torch_save({"tr_codes": ml_tr_c.half(), "tr_fisher": ml_tr_f.float(), "te_codes": ml_te_c.half()}, ml_cache)
    results["mlora_asym_1792"] = eval_svd512_arm(ml_model, ml_tr_c, ml_te_c, ml_tr_f, te_gt, te_sf, "mLoRA-Asym-1792", device, amp_dtype)

    summary = {"coord_scale": COORD_SCALE_TAG, "n_train": 1024, "n_test": 64, "p2_steps": 1200, "arms": results}
    save_run_record(args.run_logs_dir, "TMLR_REV2", "stage3_table3_svd512", summary, " ".join(sys.argv), time.time() - t0, "shapenetsdf_chair_test_0_64_svd512", 64)
    return summary


def run_stage4_multicat(args, device, amp_dtype):
    print("\n================ REV2 STAGE 4: MULTI-CATEGORY UNIT-CUBE CHECK (AIRPLANES & TABLES) ================", flush=True)
    t0 = time.time()
    out_dir = os.path.join(args.out_dir, "stage4")
    os.makedirs(out_dir, exist_ok=True)
    cfg = load_yaml_config(args.config)
    from cfsd.rebuttal.prepare_hf_dataset import cache_category_splits

    results = {}
    for cat in ("airplane", "table"):
        print(f"\n--- [4] Category: {cat.upper()} (unit_cube_[-0.5,0.5], zero tuning) ---", flush=True)
        # Check for existing saved checkpoints on Drive/work
        saved_p1 = find_first([
            os.path.join(out_dir, cat, f"phase1_{cat}_10k.pt"),
            f"/content/drive/MyDrive/3d_diffusion_backups/cfsd_production/tmlr_phase1/tmlr3/{cat}/phase1_{cat}_12k.pt",
            f"/content/drive/MyDrive/3d_diffusion_backups/cfsd_production/rebuttal_v5/multicat/{cat}/phase1_{cat}.pt",
            f"/content/drive/MyDrive/3d_diffusion_backups/cfsd_production/cfsd_shapenetsdf_v4/phase5_multicat/{cat}/phase1_{cat}.pt",
        ])
        cat_cache_root = os.path.dirname(args.data_dir)
        idx_c = cache_category_splits(cat, cat_cache_root, max_train=560, max_val=80, max_test=80)
        tr_gt, tr_sf, tr_un = load_split_tensors(idx_c, "train", max_n=512)
        va_sp = "val" if "val" in idx_c["splits"] and len(idx_c["splits"]["val"]["shards"]) > 0 else "test"
        va_gt, va_sf, va_un = load_split_tensors(idx_c, va_sp, max_n=64)

        cat_out = os.path.join(out_dir, cat)
        os.makedirs(cat_out, exist_ok=True)
        if saved_p1:
            print(f"  Using saved {cat} P1: {saved_p1}", flush=True)
            p1_ckpt = saved_p1
        else:
            p1_ckpt = os.path.join(cat_out, f"phase1_{cat}_10k.pt")
            c_p1 = dict(cfg["phase1"]); c_p1["steps"] = 10000
            train_phase1_v4(tr_gt, tr_sf, tr_un, c_p1, p1_ckpt, latest_path=os.path.join(cat_out, "p1_latest.pt"), device=device)

        inr_c = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
        init_mean = safe_load(p1_ckpt)["train_code_mean"].float().to(device)
        cfg_p2 = dict(cfg["phase2"]); cfg_p2["steps"] = 1200; cfg_p2["lr"] = 2.5e-2; cfg_p2["fisher_probes"] = 6
        tr_c_l, tr_f_l = [], []
        for s in range(0, tr_gt.shape[0], 64):
            e = min(tr_gt.shape[0], s + 64)
            cb, fb, _, _, _ = fit_batch_cores_and_fp32_fisher(inr_c, tr_gt[s:e], tr_sf[s:e], tr_un[s:e], init_mean, cfg_p2, compute_fisher=True)
            tr_c_l.append(cb.float().cpu()); tr_f_l.append(fb.float().cpu())
        va_c, _, _, _, _ = fit_batch_cores_and_fp32_fisher(inr_c, va_gt, va_sf, va_un, init_mean, cfg_p2, compute_fisher=False)
        tr_c, tr_f = torch.cat(tr_c_l), torch.cat(tr_f_l)
        results[cat] = eval_svd512_arm(inr_c, tr_c, va_c, tr_f, va_gt, va_sf, f"MultiCat-{cat}", device, amp_dtype)
        results[cat]["n_train"] = int(tr_gt.shape[0])
        results[cat]["n_val"] = int(va_gt.shape[0])
        results[cat]["p1_ckpt_used"] = p1_ckpt

    summary = {"coord_scale": COORD_SCALE_TAG, "categories": results}
    save_run_record(args.run_logs_dir, "TMLR_REV2", "stage4_multicat", summary, " ".join(sys.argv), time.time() - t0, "shapenetsdf_multicat_unitcube", 64)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, default="all", choices=["1_gd_mystery_and_fig1", "2_matched_budgets", "3_table3_512d_svd", "4_multicat", "all"])
    ap.add_argument("--data_dir", type=str, default="/content/work/data_cache/chair")
    ap.add_argument("--wa1792_p1_ckpt", type=str, default="/content/work/tmlr_phase1/ckpts/phase1_wa1792.pt")
    ap.add_argument("--wa512_p1_ckpt", type=str, default="/content/work/tmlr_phase1/ckpts/phase1_direct_wa512.pt")
    ap.add_argument("--p2_dir", type=str, default="/content/work/tmlr_phase1/p2_cache")
    ap.add_argument("--tmlr1_dir", type=str, default="/content/work/tmlr_phase1/tmlr1")
    ap.add_argument("--tmlr2_dir", type=str, default="/content/work/tmlr_phase1/tmlr2")
    ap.add_argument("--out_dir", type=str, default="/content/work/tmlr_rev2")
    ap.add_argument("--run_logs_dir", type=str, default="/content/work/run_logs")
    ap.add_argument("--config", type=str, default="configs/tmlr_uncond.yaml")
    args = ap.parse_args()

    set_seed(42)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.run_logs_dir, exist_ok=True)
    device, amp_dtype, _, _ = get_device_and_amp()
    print(f"[TMLR-REV2] device={device} amp_dtype={amp_dtype} stage={args.stage}", flush=True)

    idx_d = json.load(open(os.path.join(args.data_dir, "dataset_index.json")))
    if args.stage in ("1_gd_mystery_and_fig1", "all"):
        run_stage1_gd_mystery_and_fig1(args, idx_d, device, amp_dtype)
    if args.stage in ("2_matched_budgets", "all"):
        run_stage2_matched_budgets(args, idx_d, device, amp_dtype)
    if args.stage in ("3_table3_512d_svd", "all"):
        run_stage3_table3_512d_svd(args, idx_d, device, amp_dtype)
    if args.stage == "4_multicat":
        run_stage4_multicat(args, device, amp_dtype)
    print("\n================ TMLR-REV2 FINISHED CLEANLY ================", flush=True)


if __name__ == "__main__":
    main()
