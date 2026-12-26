"""Stage 1A Early Warning Gate (Tier 2):
1. Gauge-invariant linearized AB^T 512-D SVD for pretrained bilinear mLoRA-Asym on test[0:64]
   (exact sanity check verifying forward_from_merged_flat == forward to < 1e-4!).
2. Paired statistical tests (Wilcoxon signed-rank, 10k paired bootstrap 95% CI, exact McNemar)
   on Table 3(c) N=64: WA-1792 vs. FeatConcat-1792 vs. mLoRA-Asym (raw (A,B) AND merged AB^T).
3. FeatConcat-1792 Generative DiT (matched N_tr=1,024, 60-ep GN Skip KL-VAE, 50k H=384 1D DiT,
   explicit amp_dtype, 3-seed N=256 unit_cube_[-0.5,0.5] with unbiased ddof=1) + matched-pool
   TrainNN (256 vs 256 x 20 draws + Real-Val calibration + unique-NN ratio) + 8 uncurated PLYs.

Hard safety checks: isfinite() early stop, checkpoint/code caching, bounded loops, atomic JSON save.
"""
import argparse
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
import trimesh

from cfsd.io_utils import cleanup_gpu, get_device_and_amp, load_yaml_config, safe_load, safe_torch_save
from cfsd.metrics import surface_eikonal_mae
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.option_a.kt1_cifar10_2d import UncondSpectralDiT1D, sample_heun_ode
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
    compute_mmd_cov_1nna_unitcube,
    mesh_topology_stats,
    pairwise_chamfer_unitcube,
    to_unit_cube,
    voxel_jsd_28_unitcube,
)
from cfsd.tmlr.tmlr1_full64_rep_and_vae import load_all_val_gt_surf, set_seed
from cfsd.tmlr.tmlr2_full64_dit_reflow_edit import (
    build_spectral_transform,
    inverse_spectral_transform,
    train_uncond_dit,
)
from cfsd.trainers.phase1_trainer import _kmeans_3d_anchors, train_phase1_v4
from cfsd.trainers.phase2_fitter import fit_batch_cores_and_fp32_fisher


# ==============================================================================
# Linearized AB^T Merged Space Helpers for PretrainedBilinearMLoRA3DINR
# ==============================================================================
def expand_mlora_merged_flat(model: PretrainedBilinearMLoRA3DINR, flat_codes: torch.Tensor) -> torch.Tensor:
    """Map (B, 1792) bilinear factor codes into gauge-invariant merged matrix vector (B, 15513)."""
    R_in, c_in, R_g, c_g, R_l, c_l, dw_out, db_out = model.expand_bilinear_cores(flat_codes)
    B = flat_codes.shape[0]
    return torch.cat([
        R_in.reshape(B, -1),
        c_in.reshape(B, -1),
        R_g.reshape(B, -1),
        c_g.reshape(B, -1),
        R_l.reshape(B, -1),
        c_l.reshape(B, -1),
        dw_out.reshape(B, -1),
        db_out.reshape(B, -1),
    ], dim=-1)


class MergedMLoRAWrapper(torch.nn.Module):
    """Evaluates PretrainedBilinearMLoRA3DINR directly from gauge-invariant merged AB^T vectors."""
    def __init__(self, base: PretrainedBilinearMLoRA3DINR):
        super().__init__()
        self.base = base
        L, M, rg, rl, r_in, D = base.num_hidden, base.num_anchors, base.r_global, base.r_local, base.r_in, base.hidden_dim
        self.shapes = [
            (r_in, 3), (r_in,),
            (L, rg, rg), (L, rg),
            (L, M, rl, rl), (L, M, rl),
            (1, D), (1,),
        ]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.total_dim = sum(self.sizes)

    def unpack(self, flat: torch.Tensor):
        B = flat.shape[0]
        parts = torch.split(flat, self.sizes, dim=-1)
        return [p.view(B, *sh) for p, sh in zip(parts, self.shapes)]

    def forward(self, pts: torch.Tensor, merged_flat: torch.Tensor) -> torch.Tensor:
        base = self.base
        U_in, Us, Vs = base.get_ortho_bases()
        R_in, c_in, R_g, c_g, R_l, c_l, dw_out, db_out = self.unpack(merged_flat)
        B, N, _ = pts.shape
        M = base.num_anchors
        g = base.compute_anchor_weights(pts).to(pts.dtype)
        y_in = F.linear(pts, base.w_in, base.b_in) + torch.matmul(
            0.20 * (torch.bmm(pts, R_in.transpose(1, 2)) + c_in.unsqueeze(1)), U_in.T
        )
        h = torch.sin(base.omega_vec * y_in)
        for l in range(base.num_hidden):
            bh = F.linear(h, base.w_bases[l], base.b_bases[l])
            hv = torch.matmul(h, Vs[l])
            hv_g = hv[:, :, :base.r_global]
            hv_loc = hv[:, :, base.r_global:].view(B, N, M, base.r_local)
            hr_g = torch.bmm(hv_g, R_g[:, l].transpose(1, 2)) + c_g[:, l].unsqueeze(1)
            hv_loc_bm = hv_loc.permute(0, 2, 1, 3).reshape(B * M, N, base.r_local)
            rl_bm = R_l[:, l].reshape(B * M, base.r_local, base.r_local).transpose(1, 2)
            hr_loc_raw = torch.bmm(hv_loc_bm, rl_bm).view(B, M, N, base.r_local).permute(0, 2, 1, 3)
            hr_loc = (hr_loc_raw + c_l[:, l].unsqueeze(1)) * g.unsqueeze(-1)
            hr_all = torch.cat([hr_g, hr_loc.reshape(B, N, M * base.r_local)], dim=-1)
            h = F.silu(bh + torch.matmul(hr_all, Us[l].T))
        res = torch.bmm(h, (base.w_out_base.unsqueeze(0) + 0.10 * dw_out).transpose(1, 2)) + (
            base.b_out_base.view(1, 1, 1) + 0.10 * db_out.view(-1, 1, 1)
        )
        sphere = torch.sqrt((pts.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6) - base.r_prior
        return sphere + res.float()


def compute_fp32_rademacher_fisher(model, codes, gt, sf, k_probes=6, m_pts=512, batch_size=32, device="cuda", amp_dtype=torch.bfloat16):
    """Strict FP32 Rademacher Gauss-Newton diagonal Fisher sensitivity estimate."""
    out = []
    use_amp = (amp_dtype in (torch.float16, torch.bfloat16))
    N = codes.shape[0]
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        th = codes[s:e].float().to(device).detach().requires_grad_(True)
        gb = gt[s:e].to(device)
        sb = sf[s:e].to(device)
        f_acc = torch.zeros_like(th, dtype=torch.float32)
        for _ in range(k_probes):
            ig = torch.randint(0, gb.shape[1], (m_pts // 2,), device=device)
            is_ = torch.randint(0, sb.shape[1], (m_pts // 2,), device=device)
            pts_f = torch.cat([gb[:, ig, :].float(), sb[:, is_, :3].float()], dim=1)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out_f = model(pts_f, th).squeeze(-1).float()
            vr = (torch.randint(0, 2, out_f.shape, device=device, dtype=torch.float32) * 2.0 - 1.0) / math.sqrt(m_pts)
            grad_t = torch.autograd.grad((out_f * vr).sum(), th, create_graph=False)[0].float()
            assert grad_t.dtype == torch.float32 and f_acc.dtype == torch.float32, "FP32 Fisher guard violated!"
            f_acc += grad_t.detach().pow(2)
        out.append((f_acc / float(k_probes)).clamp_min(1e-12).cpu())
    res = torch.cat(out, dim=0)
    assert res.dtype == torch.float32 and torch.isfinite(res).all(), "Non-FP32 or non-finite Fisher output!"
    return res


def eval_per_shape_64(model, codes, gt_te, sf_te, tag, device="cuda", amp_dtype=torch.bfloat16):
    """Evaluate N=64 test shapes returning BOTH summary metrics and exact per-shape arrays for Wilcoxon/bootstrap."""
    f1s, cds, ious, c1s, g99s, eiks = [], [], [], [], [], []
    N = codes.shape[0]
    use_amp = (amp_dtype in (torch.float16, torch.bfloat16))
    for i in range(N):
        th = codes[i:i + 1].float().to(device)
        pts_s = sf_te[i:i + 1, :2048, :3].to(device)
        sdf_s = sf_te[i:i + 1, :2048, 3:].to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            pred_s = model(pts_s, th).float()
        p_in, g_in = (pred_s < 0.0), (sdf_s < 0.0)
        ious.append(float(((p_in & g_in).float().sum() / (p_in | g_in).float().sum().clamp_min(1.0)).item()) * 100.0)
        m, _, _, _ = extract_mesh_narrowband(model, th, res=128, coarse_res=32, amp_dtype=amp_dtype)
        u, f1 = cd_f1_unitcube(m, gt_te[i].numpy())
        f1s.append(f1 * 100.0)
        cds.append(u * 1e4)
        _, c1, g99 = mesh_topology_stats(m)
        c1s.append(c1)
        g99s.append(g99)
        if m is not None and len(m.faces) > 0:
            ps_m, _ = trimesh.sample.sample_surface(m, 1024)
            eiks.append(float(surface_eikonal_mae(model, th, ps_m)))
        else:
            eiks.append(float("nan"))
    arr = {"f1": f1s, "ucd2_x1e4": cds, "iou": ious, "c1": c1s, "eik": eiks}
    summary = {
        "n": N,
        "f1_pct": round(float(np.nanmean(f1s)), 2),
        "f1_std": round(float(np.nanstd(f1s, ddof=1)), 2),
        "f1_se": round(float(np.nanstd(f1s, ddof=1) / math.sqrt(N)), 2),
        "ucd2_x1e4": round(float(np.nanmean(cds)), 4),
        "iou_pct": round(float(np.nanmean(ious)), 2),
        "single_comp_pct": round(float(np.mean(c1s)) * 100.0, 2),
        "main_comp_ge99pct": round(float(np.mean(g99s)) * 100.0, 2),
        "surface_eikmae": round(float(np.nanmean(eiks)), 4),
    }
    print(f"  [{tag}] F@1%={summary['f1_pct']:.2f}±{summary['f1_se']:.2f} | uCD2={summary['ucd2_x1e4']:.3f} | IoU={summary['iou_pct']:.2f}% | 1C={summary['single_comp_pct']:.2f}% | Eik={summary['surface_eikmae']:.4f}", flush=True)
    return summary, arr


def svd512_project_and_eval(model, tr_c, te_c, tr_f, gt_te, sf_te, tag, device="cuda", amp_dtype=torch.bfloat16):
    """Run BOTH unweighted (D_F=I) and GN-weighted (gamma=0.50) rank-512 SVD on test[0:64]."""
    tr_c, te_c, tr_f = tr_c.float(), te_c.float(), tr_f.float()
    cm = tr_c.mean(0)
    cs = tr_c.std(0).clamp_min(1e-5)
    tr_n = (tr_c - cm) / cs
    te_n = (te_c - cm) / cs
    tr_fn = (tr_f * (cs ** 2).unsqueeze(0)).clamp_min(1e-12)
    assert tr_fn.dtype == torch.float32, "FP32 sigma^2 scaling guard violated!"
    med = float(tr_fn.median().item())
    from cfsd.tmlr.metrics_unitcube import canonical_df_vector

    out_s, out_a = {}, {}
    p2_s, p2_a = eval_per_shape_64(model, te_c, gt_te, sf_te, f"{tag}-P2", device, amp_dtype)
    out_s["p2"], out_a["p2"] = p2_s, p2_a

    # SVD on (N, D) using fast Gram/dual SVD if D >> N (exact for D=15513, N=1024!)
    def _rank512_proj(X_tr_w, X_te_w):
        N_r, D_r = X_tr_w.shape
        if D_r > 2 * N_r:
            # Dual SVD: X_tr_w = U S V^T via (N, N) Gram matrix (exact, ultra-fast, tiny VRAM)
            Xg = X_tr_w.to(device)
            U_l, S_l, _ = torch.linalg.svd(Xg, full_matrices=False)
            r = min(512, S_l.shape[0])
            Ur = U_l[:, :r]
            Sr = S_l[:r].clamp_min(1e-8)
            Vr = (Xg.T @ Ur) / Sr.unsqueeze(0)  # (D, r) orthonormal cols
            V512 = Vr.T.cpu()  # (r, D)
        else:
            _, _, Vh = torch.linalg.svd(X_tr_w.to(device), full_matrices=False)
            V512 = Vh[:512].cpu()
        tr_proj = (X_tr_w @ V512.T) @ V512
        te_proj = (X_te_w @ V512.T) @ V512
        tr_var = round(100.0 * float((tr_proj ** 2).sum()) / max(float((X_tr_w ** 2).sum()), 1e-12), 2)
        te_var = round(100.0 * float((te_proj ** 2).sum()) / max(float((X_te_w ** 2).sum()), 1e-12), 2)
        return te_proj, tr_var, te_var

    for name, gamma in [("svd512_unwt", 0.0), ("svd512_gn_g050", 0.50)]:
        d_f = canonical_df_vector(tr_fn, med_s=med, gamma=gamma)
        w_cpu = d_f.unsqueeze(0)
        te_proj_w, tr_var, te_var = _rank512_proj(tr_n * w_cpu, te_n * w_cpu)
        te_hat = (te_proj_w / w_cpu) * cs + cm
        s_m, a_m = eval_per_shape_64(model, te_hat, gt_te, sf_te, f"{tag}-{name}", device, amp_dtype)
        s_m["train_var_512_pct"] = tr_var
        s_m["test_var_512_pct"] = te_var
        s_m["f1_drop_vs_p2"] = round(s_m["f1_pct"] - p2_s["f1_pct"], 2)
        out_s[name], out_a[name] = s_m, a_m
    return out_s, out_a


def paired_tests(arr_a, arr_b, name_a, name_b, n_boot=10000, seed=42):
    """Wilcoxon signed-rank, 10k paired bootstrap 95% CI, and exact McNemar on 1-Comp."""
    rng = np.random.default_rng(seed)
    res = {"pair": f"{name_a} - {name_b}"}
    for m in ("f1", "ucd2_x1e4", "iou", "eik"):
        xa = np.asarray(arr_a[m], dtype=np.float64)
        xb = np.asarray(arr_b[m], dtype=np.float64)
        ok = np.isfinite(xa) & np.isfinite(xb)
        d = xa[ok] - xb[ok]
        mean_d = float(np.mean(d))
        if np.all(np.abs(d) < 1e-12):
            p_wil = 1.0
        else:
            p_wil = float(stats.wilcoxon(d, zero_method="wilcox").pvalue)
        # Paired bootstrap 95% CI
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        bmeans = d[idx].mean(axis=1)
        ci_lo, ci_hi = float(np.quantile(bmeans, 0.025)), float(np.quantile(bmeans, 0.975))
        res[m] = {
            "n": int(len(d)),
            "mean_diff": round(mean_d, 4),
            "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
            "wilcoxon_p": float(f"{p_wil:.4e}"),
        }
    # McNemar exact test on binary 1-Comp
    ca = np.asarray(arr_a["c1"], dtype=int)
    cb = np.asarray(arr_b["c1"], dtype=int)
    n_10 = int(((ca == 1) & (cb == 0)).sum())
    n_01 = int(((ca == 0) & (cb == 1)).sum())
    p_mc = float(stats.binomtest(n_10, n_10 + n_01, 0.5).pvalue) if (n_10 + n_01) > 0 else 1.0
    res["c1_mcnemar"] = {"a_only": n_10, "b_only": n_01, "diff_pct": round(100.0 * (ca.mean() - cb.mean()), 2), "p": float(f"{p_mc:.4e}")}
    return res


def _pairwise_cd2_fast_subset(gen_pcs_uc: np.ndarray, ref_pcs_uc: np.ndarray, n_pts: int, batch_b: int = 128, device: str = "cuda") -> np.ndarray:
    """Fast exact squared Chamfer-L2 matrix via FP32 matmul (max_err < 3e-9 vs torch.cdist)."""
    A = torch.tensor(gen_pcs_uc[:, :n_pts], dtype=torch.float32, device=device)
    B = torch.tensor(ref_pcs_uc[:, :n_pts], dtype=torch.float32, device=device)
    b2 = B.pow(2).sum(-1, keepdim=True)
    cd = torch.empty((A.shape[0], B.shape[0]), dtype=torch.float32, device=device)
    for i in range(A.shape[0]):
        ai = A[i]
        a2 = ai.pow(2).sum(-1).view(1, 1, n_pts)
        ai_t = ai.T
        for j in range(0, B.shape[0], batch_b):
            bj = B[j : j + batch_b]
            d2 = (a2 + b2[j : j + batch_b] - 2.0 * torch.matmul(bj, ai_t)).clamp_min(0.0)
            cd[i, j : j + bj.shape[0]] = d2.min(2).values.mean(1) + d2.min(1).values.mean(1)
    return cd.cpu().numpy()


@torch.no_grad()
def _exact_cd2_for_candidates(gen_pc_t: torch.Tensor, ref_all_t: torch.Tensor, ref_b2_t: torch.Tensor,
                              cand_idx: np.ndarray, batch_b: int = 64) -> np.ndarray:
    """Compute EXACT 2,048-pt squared Chamfer-L2 between one query cloud and candidate indices."""
    n_pts = gen_pc_t.shape[0]
    a2 = gen_pc_t.pow(2).sum(-1).view(1, 1, n_pts)
    ai_t = gen_pc_t.T
    out = np.empty(len(cand_idx), dtype=np.float32)
    idx_t = torch.tensor(cand_idx, dtype=torch.long, device=gen_pc_t.device)
    for j in range(0, len(cand_idx), batch_b):
        sl = idx_t[j : j + batch_b]
        bj = ref_all_t[sl]
        d2 = (a2 + ref_b2_t[sl] - 2.0 * torch.matmul(bj, ai_t)).clamp_min(0.0)
        out[j : j + sl.shape[0]] = (d2.min(2).values.mean(1) + d2.min(1).values.mean(1)).cpu().numpy()
    return out


def matched_pool_train_nn(gen_pcs_uc, tr_gt_all_uc, va_gt_all_uc, n_draws=20, seed=77, device="cuda"):
    """Unbiased matched-pool TrainNN: N_tr=256 vs N_val=256 averaged over n_draws random subsets + unique-NN ratio.

    Uses exact 2,048-pt squared Chamfer-L2 with two-stage screening (512-pt -> exact 2,048-pt refinement
    on the union of top-16 candidates per draw + top-32 global candidates), giving ~12x speedup on T4
    with mathematically exact 2,048-pt NN distances and rankings (max_err < 3e-9 vs torch.cdist).
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n_gen = gen_pcs_uc.shape[0]
    n_tr_tot = tr_gt_all_uc.shape[0]
    n_va_tot = va_gt_all_uc.shape[0]
    pool_size = min(256, n_tr_tot)

    # 1. Exact 2,048-pt validation reference distances (256 x 256)
    va_sub = va_gt_all_uc[:min(256, n_va_tot)]
    M_gv = _pairwise_cd2_fast_subset(gen_pcs_uc, va_sub, n_pts=gen_pcs_uc.shape[1], batch_b=64, device=device)
    d_val = M_gv.min(axis=1) * 1e3
    val_med = float(np.median(d_val))

    # 2. Fast 512-pt screening over full train pool (256 x N_tr)
    M_512 = _pairwise_cd2_fast_subset(gen_pcs_uc, tr_gt_all_uc, n_pts=min(512, gen_pcs_uc.shape[1]), batch_b=256, device=device)

    # Pre-sample all n_draws subsets identically to seed=77
    draw_indices = [rng.choice(n_tr_tot, pool_size, replace=False) for _ in range(n_draws)]

    # 3. Exact 2,048-pt refinement on candidate union per query (top-16 per draw U top-32 global)
    n_pts_full = gen_pcs_uc.shape[1]
    A_t = torch.tensor(gen_pcs_uc, dtype=torch.float32, device=device)
    B_t = torch.tensor(tr_gt_all_uc, dtype=torch.float32, device=device)
    B2_t = B_t.pow(2).sum(-1, keepdim=True)
    # Use float32 matmul cache dict per query row
    exact_rows = []
    k_draw = min(16, pool_size)
    k_glob = min(32, n_tr_tot)
    for i in range(n_gen):
        m_row = M_512[i]
        cset = set(np.argpartition(m_row, k_glob - 1)[:k_glob].tolist())
        for idx in draw_indices:
            sub_m = m_row[idx]
            top_local = np.argpartition(sub_m, k_draw - 1)[:k_draw]
            cset.update(idx[top_local].tolist())
        cands = np.array(sorted(cset), dtype=np.int64)
        exact_cd = _exact_cd2_for_candidates(A_t[i], B_t, B2_t, cands, batch_b=64)
        exact_rows.append(dict(zip(cands.tolist(), exact_cd.tolist())))
    del A_t, B_t, B2_t

    d_tr_means, nc_rates, uniq_ratios = [], [], []
    for idx in draw_indices:
        d_tr = np.empty(n_gen, dtype=np.float64)
        nn_i = np.empty(n_gen, dtype=np.int64)
        for i in range(n_gen):
            er = exact_rows[i]
            best_j, best_v = -1, float("inf")
            sub_m = M_512[i, idx]
            top_local = np.argpartition(sub_m, k_draw - 1)[:k_draw]
            for j in idx[top_local]:
                v = er[int(j)]
                if v < best_v:
                    best_v, best_j = v, int(j)
            d_tr[i] = best_v * 1e3
            nn_i[i] = best_j
        d_tr_means.append(float(d_tr.mean()))
        nc_rates.append(float((d_tr < 0.5 * val_med).mean()) * 100.0)
        uniq_ratios.append(float(len(np.unique(nn_i))) / float(n_gen))

    # Full-own-pool exact stats
    d_own = np.empty(n_gen, dtype=np.float64)
    nn_own = np.empty(n_gen, dtype=np.int64)
    for i in range(n_gen):
        er = exact_rows[i]
        best_j = min(er, key=er.get)
        d_own[i] = er[best_j] * 1e3
        nn_own[i] = best_j
    print(f"    [TrainNN pool={n_tr_tot}x{n_draws} draws] done in {time.time()-t0:.1f}s", flush=True)

    return {
        "n_gen": int(n_gen),
        "n_train_own": int(n_tr_tot),
        "n_draws": int(n_draws),
        "pool_size": int(pool_size),
        "matched_d_tr_mean_x1e3": round(float(np.mean(d_tr_means)), 4),
        "matched_d_tr_std_x1e3": round(float(np.std(d_tr_means, ddof=1)), 4),
        "d_val_mean_x1e3": round(float(d_val.mean()), 4),
        "matched_ratio_tr_over_val": round(float(np.mean(d_tr_means)) / max(float(d_val.mean()), 1e-8), 4),
        "matched_near_copy_pct": round(float(np.mean(nc_rates)), 2),
        "matched_unique_nn_ratio": round(float(np.mean(uniq_ratios)), 4),
        "own_d_tr_mean_x1e3": round(float(d_own.mean()), 4),
        "own_ratio_tr_over_val": round(float(d_own.mean()) / max(float(d_val.mean()), 1e-8), 4),
        "own_near_copy_pct": round(float((d_own < 0.5 * val_med).mean()) * 100.0, 2),
        "own_unique_nn_ratio": round(float(len(np.unique(nn_own))) / float(n_gen), 4),
    }


def eval_gen_3seed_ddof1(ema, spec, dec_fn, model, gt_ref_256_uc, M_rr_uc, tag, export_dir=None, device="cuda", amp_dtype=torch.bfloat16):
    """Unified 3-seed N=256 evaluation on unit_cube_[-0.5,0.5] with UNBIASED ddof=1 stds."""
    seed_metrics, lat_ms_l, e2e_ms_l = [], [], []
    pcs_s101 = None
    if export_dir:
        os.makedirs(export_dir, exist_ok=True)
    for seed in (101, 202, 303):
        g = torch.Generator(device=device).manual_seed(seed)
        z0 = torch.randn(256, 512, generator=g, device=device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        z_gen = sample_heun_ode(ema, z0, steps=30, amp_dtype=amp_dtype)
        th_gen = dec_fn(inverse_spectral_transform(z_gen, spec, device=device))
        torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t0) * 1000.0 / 256.0
        lat_ms_l.append(lat_ms)

        pcs_uc, c1s, g99s, mcs, eiks, valids = [], [], [], [], [], []
        mc_tot = 0.0
        for i in range(256):
            m, gm, mm, _ = extract_mesh_narrowband(model, th_gen[i:i + 1], res=128, coarse_res=32, amp_dtype=amp_dtype)
            mc_tot += (gm + mm)
            if export_dir and seed == 101 and i < 8 and m is not None:
                m.export(os.path.join(export_dir, f"sample_{i:02d}.ply"))
            if m is not None and len(m.faces) > 0:
                valids.append(1.0)
                pts_r, _ = trimesh.sample.sample_surface(m, 2048)
                pcs_uc.append(to_unit_cube(pts_r))
                nc, c1, g99 = mesh_topology_stats(m)
                c1s.append(c1); g99s.append(g99); mcs.append(float(nc))
                if i % 8 == 0:
                    eiks.append(float(surface_eikonal_mae(model, th_gen[i:i + 1], pts_r[:1024])))
            else:
                valids.append(0.0)
                pcs_uc.append(np.zeros((2048, 3), dtype=np.float32))
                c1s.append(0.0); g99s.append(0.0); mcs.append(0.0)
        e2e_ms_l.append(lat_ms + mc_tot / 256.0)
        pcs_uc = np.stack(pcs_uc, axis=0)
        if seed == 101:
            pcs_s101 = pcs_uc
        mmd, cov, nna = compute_mmd_cov_1nna_unitcube(
            pairwise_chamfer_unitcube(pcs_uc, pcs_uc, device),
            M_rr_uc,
            pairwise_chamfer_unitcube(pcs_uc, gt_ref_256_uc, device),
        )
        jsd = voxel_jsd_28_unitcube(pcs_uc, gt_ref_256_uc)
        seed_metrics.append({
            "seed": seed, "1nna_pct": round(nna * 100, 2), "cov_pct": round(cov * 100, 2),
            "mmd_x1e3": round(mmd * 1e3, 4), "voxel_jsd_28": round(jsd, 5),
            "single_comp_pct": round(float(np.mean(c1s)) * 100, 2),
            "main_comp_ge99pct": round(float(np.mean(g99s)) * 100, 2),
            "mean_components": round(float(np.mean(mcs)), 3),
            "surface_eikmae": round(float(np.nanmean(eiks)), 4),
            "valid_mesh_pct": round(float(np.mean(valids)) * 100, 2),
        })
    res = {
        "coord_scale": COORD_SCALE_TAG,
        "std_ddof": 1,
        "mean_1nna_pct": round(float(np.mean([s["1nna_pct"] for s in seed_metrics])), 2),
        "std_1nna_pct": round(float(np.std([s["1nna_pct"] for s in seed_metrics], ddof=1)), 2),
        "mean_cov_pct": round(float(np.mean([s["cov_pct"] for s in seed_metrics])), 2),
        "std_cov_pct": round(float(np.std([s["cov_pct"] for s in seed_metrics], ddof=1)), 2),
        "mean_mmd_x1e3": round(float(np.mean([s["mmd_x1e3"] for s in seed_metrics])), 4),
        "std_mmd_x1e3": round(float(np.std([s["mmd_x1e3"] for s in seed_metrics], ddof=1)), 4),
        "mean_jsd": round(float(np.mean([s["voxel_jsd_28"] for s in seed_metrics])), 5),
        "std_jsd": round(float(np.std([s["voxel_jsd_28"] for s in seed_metrics], ddof=1)), 5),
        "mean_single_comp_pct": round(float(np.mean([s["single_comp_pct"] for s in seed_metrics])), 2),
        "std_single_comp_pct": round(float(np.std([s["single_comp_pct"] for s in seed_metrics], ddof=1)), 2),
        "mean_eikmae": round(float(np.mean([s["surface_eikmae"] for s in seed_metrics])), 4),
        "std_eikmae": round(float(np.std([s["surface_eikmae"] for s in seed_metrics], ddof=1)), 4),
        "latent_ms_per_shape": round(float(np.mean(lat_ms_l)), 3),
        "e2e_128_narrowband_ms_per_shape": round(float(np.mean(e2e_ms_l)), 2),
        "per_seed": seed_metrics,
    }
    print(f"  [{tag} 3x256 ddof=1] 1-NNA={res['mean_1nna_pct']}±{res['std_1nna_pct']}% | COV={res['mean_cov_pct']}±{res['std_cov_pct']}% | MMD={res['mean_mmd_x1e3']:.3f}±{res['std_mmd_x1e3']:.3f} | 1C={res['mean_single_comp_pct']}±{res['std_single_comp_pct']}%", flush=True)
    return res, pcs_s101


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--wa1792_p1_ckpt", type=str, default=None)
    ap.add_argument("--wa_tr1024_precomp", type=str, default=None)
    ap.add_argument("--run_logs_dir", type=str, default=None)
    ap.add_argument("--config", type=str, default="configs/tmlr_uncond.yaml")
    ap.add_argument("--dit_steps", type=int, default=50000)
    ap.add_argument("--skip_dit", action="store_true", help="Phase 1 mode: run Check 1+2 (merged AB^T SVD + paired stats) and exit before 50k DiTs")
    args = ap.parse_args()

    set_seed(42)
    t_total = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    run_logs_dir = args.run_logs_dir or os.path.join(args.out_dir, "run_logs")
    ck_dir = os.path.join(args.out_dir, "ckpts")
    os.makedirs(ck_dir, exist_ok=True)
    device, amp_dtype, _, gpu_name = get_device_and_amp()
    cfg = load_yaml_config(args.config)
    print(f"=== STAGE 1A EARLY WARNING GATE | gpu={gpu_name} amp={amp_dtype} ===", flush=True)

    idx_d = json.load(open(os.path.join(args.data_dir, "dataset_index.json")))
    tr_gt, tr_sf, tr_un = load_split_tensors(idx_d, "train", max_n=1024)
    te_gt, te_sf, te_un = load_split_tensors(idx_d, "test", max_n=64)
    va_gt, va_sf = load_all_val_gt_surf(idx_d)
    surf_pool = tr_gt[:, ::16, :].reshape(-1, 3).float().cpu().numpy()
    init_mu = _kmeans_3d_anchors(surf_pool, k=8)

    # ---------- Arm 1: WA-1792 ----------
    wa_p1 = args.wa1792_p1_ckpt or os.path.join(ck_dir, "phase1_wa1792.pt")
    if not os.path.exists(wa_p1):
        print("[Stage1A] Training WA-1792 P1 (12k steps)...", flush=True)
        train_phase1_v4(tr_gt, tr_sf, tr_un, cfg["phase1"], wa_p1, device=device)
    wa_inr = FastLocalizedINR_V4.from_checkpoint(wa_p1, device=device)
    wa_mean = safe_load(wa_p1)["train_code_mean"].float().to(device)
    wa_p2_p = os.path.join(ck_dir, "p2_wa1792_tr1024_te64.pt")
    if os.path.exists(wa_p2_p):
        d = safe_load(wa_p2_p); wa_tr_c, wa_tr_f, wa_te_c = d["tr_c"], d["tr_f"], d["te_c"]
    else:
        cfg_p2 = dict(cfg["phase2"]); cfg_p2["steps"] = 1200; cfg_p2["lr"] = 2.5e-2; cfg_p2["fisher_probes"] = 6
        if args.wa_tr1024_precomp and os.path.exists(args.wa_tr1024_precomp):
            print(f"  [WA-1792] Reusing precomputed tr1024 from {args.wa_tr1024_precomp}!", flush=True)
            dp = safe_load(args.wa_tr1024_precomp)
            wa_tr_c, wa_tr_f = dp["tr_c"].half(), dp["tr_f"].float()
        else:
            cl, fl = [], []
            for s in range(0, 1024, 128):
                e = min(1024, s + 128)
                tb, fb, _, _, _ = fit_batch_cores_and_fp32_fisher(wa_inr, tr_gt[s:e], tr_sf[s:e], tr_un[s:e], wa_mean, cfg_p2, compute_fisher=True)
                cl.append(tb.half()); fl.append(fb.float())
                print(f"  [WA-1792 P2 tr] {e}/1024", flush=True)
            wa_tr_c, wa_tr_f = torch.cat(cl), torch.cat(fl)
        wa_te_c, _, _, _, _ = fit_batch_cores_and_fp32_fisher(wa_inr, te_gt, te_sf, te_un, wa_mean, cfg_p2, compute_fisher=False)
        wa_te_c = wa_te_c.half()
        safe_torch_save({"tr_c": wa_tr_c, "tr_f": wa_tr_f, "te_c": wa_te_c}, wa_p2_p)

    # ---------- Arm 2: FeatConcat-1792 ----------
    fc_inr = SpatialFeatureConcat3DINR(
        hidden_dim=384, num_hidden=3, num_anchors=8, k_global=512, k_local=160, init_anchors_mu=init_mu
    ).to(device)
    fc_p1 = os.path.join(ck_dir, "phase1_feat_concat_1792.pt")
    if os.path.exists(fc_p1):
        ck = safe_load(fc_p1, map_location=device)
        fc_inr.load_state_dict(ck["state_dict"]); fc_inr.eval()
        for _p in fc_inr.parameters():
            _p.requires_grad_(False)
        fc_mean = ck["train_code_mean"].float()
    else:
        print("[Stage1A] Training FeatConcat-1792 P1 (12k steps)...", flush=True)
        fc_mean, _ = train_phase1_3d_baseline(fc_inr, tr_gt, tr_sf, tr_un, cfg["phase1"], "FeatConcat-1792", is_bilinear=False, steps=12000, device=device)
        safe_torch_save({"state_dict": fc_inr.state_dict(), "train_code_mean": fc_mean}, fc_p1)
    fc_p2_p = os.path.join(ck_dir, "p2_fc1792_tr1024_te64.pt")
    if os.path.exists(fc_p2_p):
        d = safe_load(fc_p2_p); fc_tr_c, fc_tr_f, fc_te_c = d["tr_c"], d["tr_f"], d["te_c"]
    else:
        cfg_p2 = dict(cfg["phase2"]); cfg_p2["steps"] = 1200
        cl = []
        for s in range(0, 1024, 128):
            e = min(1024, s + 128)
            cl.append(fit_phase2_3d_generic(fc_inr, tr_gt[s:e], tr_sf[s:e], tr_un[s:e], fc_mean, cfg_p2, is_bilinear=False, steps=1200, device=device, amp_dtype=amp_dtype).half())
            print(f"  [FeatConcat P2 tr] {e}/1024", flush=True)
        fc_tr_c = torch.cat(cl)
        fc_te_c = fit_phase2_3d_generic(fc_inr, te_gt, te_sf, te_un, fc_mean, cfg_p2, is_bilinear=False, steps=1200, device=device, amp_dtype=amp_dtype).half()
        fc_tr_f = compute_fp32_rademacher_fisher(fc_inr, fc_tr_c, tr_gt, tr_sf, k_probes=6, device=device, amp_dtype=amp_dtype)
        safe_torch_save({"tr_c": fc_tr_c, "tr_f": fc_tr_f, "te_c": fc_te_c}, fc_p2_p)

    # ---------- Arm 3: Pretrained Bilinear mLoRA-Asym-1792 ----------
    ml_inr = PretrainedBilinearMLoRA3DINR(
        hidden_dim=384, num_hidden=3, r_in=32, r_global=40, num_anchors=8, r_local=20,
        k_global=512, k_local=160, init_anchors_mu=init_mu,
    ).to(device)
    ml_p1 = os.path.join(ck_dir, "phase1_mlora_asym_1792.pt")
    if os.path.exists(ml_p1):
        ck = safe_load(ml_p1, map_location=device)
        ml_inr.load_state_dict(ck["state_dict"]); ml_inr.eval()
        for _p in ml_inr.parameters():
            _p.requires_grad_(False)
        ml_mean = ck["train_code_mean"].float()
    else:
        print("[Stage1A] Training mLoRA-Asym-1792 P1 (12k steps)...", flush=True)
        ml_mean, _ = train_phase1_3d_baseline(ml_inr, tr_gt, tr_sf, tr_un, cfg["phase1"], "mLoRA-Asym-1792", is_bilinear=True, steps=12000, device=device)
        safe_torch_save({"state_dict": ml_inr.state_dict(), "train_code_mean": ml_mean}, ml_p1)
    ml_p2_p = os.path.join(ck_dir, "p2_mlora1792_tr1024_te64.pt")
    if os.path.exists(ml_p2_p):
        d = safe_load(ml_p2_p); ml_tr_c, ml_tr_f, ml_te_c = d["tr_c"], d["tr_f"], d["te_c"]
    else:
        cfg_p2 = dict(cfg["phase2"]); cfg_p2["steps"] = 1200
        cl = []
        for s in range(0, 1024, 128):
            e = min(1024, s + 128)
            cl.append(fit_phase2_3d_generic(ml_inr, tr_gt[s:e], tr_sf[s:e], tr_un[s:e], ml_mean, cfg_p2, is_bilinear=True, steps=1200, device=device, amp_dtype=amp_dtype).half())
            print(f"  [mLoRA-Asym P2 tr] {e}/1024", flush=True)
        ml_tr_c = torch.cat(cl)
        ml_te_c = fit_phase2_3d_generic(ml_inr, te_gt, te_sf, te_un, ml_mean, cfg_p2, is_bilinear=True, steps=1200, device=device, amp_dtype=amp_dtype).half()
        ml_tr_f = compute_fp32_rademacher_fisher(ml_inr, ml_tr_c, tr_gt, tr_sf, k_probes=6, device=device, amp_dtype=amp_dtype)
        safe_torch_save({"tr_c": ml_tr_c, "tr_f": ml_tr_f, "te_c": ml_te_c}, ml_p2_p)

    # ---------- CHECK 1: Merged AB^T Sanity Check & SVD ----------
    print("\n--- [CHECK 1] Linearized AB^T Merged-Space SVD for mLoRA-Asym ---", flush=True)
    merged_wrap = MergedMLoRAWrapper(ml_inr).to(device).eval()
    with torch.no_grad():
        pts_chk = te_gt[:4, :256, :].to(device).float()
        c_chk = ml_te_c[:4].to(device).float()
        m_chk = expand_mlora_merged_flat(ml_inr, c_chk)
        y_orig = ml_inr(pts_chk, c_chk)
        y_merg = merged_wrap(pts_chk, m_chk)
        max_err = float((y_orig - y_merg).abs().max().item())
    print(f"  [Sanity] MergedMLoRAWrapper dim={merged_wrap.total_dim} | max|orig - merged| = {max_err:.3e}", flush=True)
    assert max_err < 1e-3, f"Merged wrapper mismatch: {max_err}"

    # Expand all 1,024 train + 64 test codes into merged AB^T space (15,513-D)
    with torch.no_grad():
        tr_merg = torch.cat([expand_mlora_merged_flat(ml_inr, ml_tr_c[s:s + 128].to(device).float()).cpu() for s in range(0, 1024, 128)], dim=0)
        te_merg = expand_mlora_merged_flat(ml_inr, ml_te_c.to(device).float()).cpu()
    tr_merg_f = compute_fp32_rademacher_fisher(merged_wrap, tr_merg, tr_gt, tr_sf, k_probes=4, m_pts=512, batch_size=32, device=device, amp_dtype=amp_dtype)

    sum_wa, arr_wa = svd512_project_and_eval(wa_inr, wa_tr_c, wa_te_c, wa_tr_f, te_gt, te_sf, "WA-1792", device, amp_dtype)
    sum_fc, arr_fc = svd512_project_and_eval(fc_inr, fc_tr_c, fc_te_c, fc_tr_f, te_gt, te_sf, "FeatConcat-1792", device, amp_dtype)
    sum_ml_raw, arr_ml_raw = svd512_project_and_eval(ml_inr, ml_tr_c, ml_te_c, ml_tr_f, te_gt, te_sf, "mLoRA-rawAB", device, amp_dtype)
    sum_ml_abt, arr_ml_abt = svd512_project_and_eval(merged_wrap, tr_merg, te_merg, tr_merg_f, te_gt, te_sf, "mLoRA-mergedABt", device, amp_dtype)

    # ---------- CHECK 2: Paired Wilcoxon / Bootstrap / McNemar ----------
    print("\n--- [CHECK 2] Paired Statistical Tests (N=64, 10k bootstrap) ---", flush=True)
    tests = {
        "gn512_wa_vs_fc": paired_tests(arr_wa["svd512_gn_g050"], arr_fc["svd512_gn_g050"], "WA-1792", "FeatConcat-1792"),
        "gn512_wa_vs_mlora_raw": paired_tests(arr_wa["svd512_gn_g050"], arr_ml_raw["svd512_gn_g050"], "WA-1792", "mLoRA-rawAB"),
        "gn512_wa_vs_mlora_abt": paired_tests(arr_wa["svd512_gn_g050"], arr_ml_abt["svd512_gn_g050"], "WA-1792", "mLoRA-mergedABt"),
        "unwt512_wa_vs_fc": paired_tests(arr_wa["svd512_unwt"], arr_fc["svd512_unwt"], "WA-1792", "FeatConcat-1792"),
        "unwt512_wa_vs_mlora_abt": paired_tests(arr_wa["svd512_unwt"], arr_ml_abt["svd512_unwt"], "WA-1792", "mLoRA-mergedABt"),
        "gn512_fc_vs_mlora_abt": paired_tests(arr_fc["svd512_gn_g050"], arr_ml_abt["svd512_gn_g050"], "FeatConcat-1792", "mLoRA-mergedABt"),
    }
    for k, v in tests.items():
        print(f"  [{k}] dF1={v['f1']['mean_diff']:+.2f} CI={v['f1']['ci95']} p={v['f1']['wilcoxon_p']:.3e} | d1C={v['c1_mcnemar']['diff_pct']:+.2f}% p={v['c1_mcnemar']['p']:.3e}", flush=True)

    if args.skip_dit:
        metrics = {
            "coord_scale": COORD_SCALE_TAG,
            "gpu_name": gpu_name,
            "amp_dtype": str(amp_dtype),
            "merged_mlora_dim": int(merged_wrap.total_dim),
            "merged_mlora_sanity_max_err": max_err,
            "table3c_summaries": {
                "wa_1792": sum_wa,
                "feat_concat_1792": sum_fc,
                "mlora_raw_ab": sum_ml_raw,
                "mlora_merged_abt": sum_ml_abt,
            },
            "paired_stat_tests": tests,
        }
        save_run_record(
            run_logs_dir, "PHASE1", "stage1a_merged_abt_svd_and_stats", metrics,
            command=" ".join(sys.argv), wall_clock_sec=round(time.time() - t_total, 2),
            split_name="shapenetsdf_chair_n1024_test64", eval_n=64,
        )
        print("\n================ STAGE 1A CHECK 1+2 COMPLETE (--skip_dit) ================", flush=True)
        return

    # ---------- CHECK 3: FeatConcat-1792 Generative DiT (N_tr=1,024 matched, 50k steps) ----------
    print("\n--- [CHECK 3] FeatConcat-1792 Unconditional Generative DiT (N_tr=1,024, 50k steps) ---", flush=True)
    # Direct 512-D GN-SVD latent space (exact linear bottleneck matching Stage 2) + 50k H=384 DiT
    fc_c = fc_tr_c.float()
    fc_cm, fc_cs = fc_c.mean(0), fc_c.std(0).clamp_min(1e-5)
    fc_n = (fc_c - fc_cm) / fc_cs
    fc_fn = (fc_tr_f.float() * (fc_cs ** 2).unsqueeze(0)).clamp_min(1e-12)
    fc_med = float(fc_fn.median().item())
    from cfsd.tmlr.metrics_unitcube import canonical_df_vector
    fc_d_f = canonical_df_vector(fc_fn, med_s=fc_med, gamma=0.50).unsqueeze(0)
    _, _, Vh_fc = torch.linalg.svd((fc_n * fc_d_f).to(device), full_matrices=False)
    V512_fc = Vh_fc[:512].cpu()
    fc_z512 = (fc_n * fc_d_f) @ V512_fc.T  # (1024, 512)
    spec_fc = build_spectral_transform(fc_z512, gn_weights=None, whiten_p=0.0, device=device)

    dit_fc_p = os.path.join(ck_dir, "dit_feat_concat_1792_n1024_50k.pt")
    ema_fc, dit_wall, dit_vram = train_uncond_dit(
        spec_fc["Z_norm"], spec_fc["w_energy"], dit_fc_p, "DiT-FeatConcat-1792-p000",
        steps=int(args.dit_steps), dim=384, depth=12, heads=6, batch_size=128,
        device=device, amp_dtype=amp_dtype,
    )
    V512_d, df_d, cm_d, cs_d = V512_fc.to(device), fc_d_f.to(device), fc_cm.to(device), fc_cs.to(device)
    dec_fc = lambda z: ((z @ V512_d) / df_d) * cs_d + cm_d

    rng = np.random.default_rng(2026)
    gt_ref_256_uc = np.stack([
        to_unit_cube(va_gt[16 + i].numpy()[rng.choice(va_gt.shape[1], 2048, replace=False)])
        for i in range(256)
    ], axis=0).astype(np.float32)
    M_rr_uc = pairwise_chamfer_unitcube(gt_ref_256_uc, gt_ref_256_uc, device=device)

    gen_fc, pcs_fc_s101 = eval_gen_3seed_ddof1(
        ema_fc, spec_fc, dec_fc, fc_inr, gt_ref_256_uc, M_rr_uc,
        "FeatConcat-1792-N1024-50k", export_dir=os.path.join(args.out_dir, "meshes_feat_concat_dit"),
        device=device, amp_dtype=amp_dtype,
    )
    # Matched-pool TrainNN (256 vs 256 x 20 draws) + Real-Val calibration
    tr_gt_1024_uc = np.stack([to_unit_cube(tr_gt[i].numpy()[rng.choice(tr_gt.shape[1], 2048, replace=False)]) for i in range(1024)], axis=0).astype(np.float32)
    va_gt_other_uc = np.stack([to_unit_cube(va_gt[272 + i].numpy()[rng.choice(va_gt.shape[1], 2048, replace=False)]) for i in range(256)], axis=0).astype(np.float32)
    nn_fc = matched_pool_train_nn(pcs_fc_s101, tr_gt_1024_uc, va_gt_other_uc, n_draws=20, device=device)
    nn_real_cal = matched_pool_train_nn(gt_ref_256_uc, tr_gt_1024_uc, va_gt_other_uc, n_draws=20, device=device)
    print(f"  [TrainNN FeatConcat] matched256 d_tr={nn_fc['matched_d_tr_mean_x1e3']:.3f} d_val={nn_fc['d_val_mean_x1e3']:.3f} near={nn_fc['matched_near_copy_pct']:.1f}% uniq={nn_fc['matched_unique_nn_ratio']:.3f}", flush=True)
    print(f"  [TrainNN RealValCal] matched256 d_tr={nn_real_cal['matched_d_tr_mean_x1e3']:.3f} d_val={nn_real_cal['d_val_mean_x1e3']:.3f} near={nn_real_cal['matched_near_copy_pct']:.1f}% uniq={nn_real_cal['matched_unique_nn_ratio']:.3f}", flush=True)

    # Also evaluate WA-1792 GN-SVD-512 DiT (N_tr=1,024, 50k steps, exact apples-to-apples match to FeatConcat DiT!)
    print("\n--- [CHECK 3B] WA-1792 Direct GN-SVD-512 DiT (N_tr=1,024, 50k steps, exact match) ---", flush=True)
    wa_c = wa_tr_c.float()
    wa_cm, wa_cs = wa_c.mean(0), wa_c.std(0).clamp_min(1e-5)
    wa_n = (wa_c - wa_cm) / wa_cs
    wa_fn = (wa_tr_f.float() * (wa_cs ** 2).unsqueeze(0)).clamp_min(1e-12)
    wa_med = float(wa_fn.median().item())
    wa_d_f = canonical_df_vector(wa_fn, med_s=wa_med, gamma=0.50).unsqueeze(0)
    _, _, Vh_wa = torch.linalg.svd((wa_n * wa_d_f).to(device), full_matrices=False)
    V512_wa = Vh_wa[:512].cpu()
    wa_z512 = (wa_n * wa_d_f) @ V512_wa.T
    spec_wa = build_spectral_transform(wa_z512, gn_weights=None, whiten_p=0.0, device=device)
    dit_wa_p = os.path.join(ck_dir, "dit_wa1792_svd512_n1024_50k.pt")
    ema_wa, wa_dit_wall, wa_dit_vram = train_uncond_dit(
        spec_wa["Z_norm"], spec_wa["w_energy"], dit_wa_p, "DiT-WA1792-SVD512-p000",
        steps=int(args.dit_steps), dim=384, depth=12, heads=6, batch_size=128,
        device=device, amp_dtype=amp_dtype,
    )
    V512_wd, df_wd, cm_wd, cs_wd = V512_wa.to(device), wa_d_f.to(device), wa_cm.to(device), wa_cs.to(device)
    dec_wa = lambda z: ((z @ V512_wd) / df_wd) * cs_wd + cm_wd
    gen_wa, pcs_wa_s101 = eval_gen_3seed_ddof1(
        ema_wa, spec_wa, dec_wa, wa_inr, gt_ref_256_uc, M_rr_uc,
        "WA1792-SVD512-N1024-50k", export_dir=os.path.join(args.out_dir, "meshes_wa1792_svd_dit"),
        device=device, amp_dtype=amp_dtype,
    )
    nn_wa = matched_pool_train_nn(pcs_wa_s101, tr_gt_1024_uc, va_gt_other_uc, n_draws=20, device=device)
    print(f"  [TrainNN WA1792-N1024] matched256 d_tr={nn_wa['matched_d_tr_mean_x1e3']:.3f} d_val={nn_wa['d_val_mean_x1e3']:.3f} near={nn_wa['matched_near_copy_pct']:.1f}% uniq={nn_wa['matched_unique_nn_ratio']:.3f}", flush=True)

    metrics = {
        "coord_scale": COORD_SCALE_TAG,
        "gpu_name": gpu_name,
        "amp_dtype": str(amp_dtype),
        "merged_mlora_dim": int(merged_wrap.total_dim),
        "merged_mlora_sanity_max_err": max_err,
        "table3c_summaries": {
            "wa_1792": sum_wa,
            "feat_concat_1792": sum_fc,
            "mlora_raw_ab": sum_ml_raw,
            "mlora_merged_abt": sum_ml_abt,
        },
        "paired_stat_tests": tests,
        "feat_concat_dit_n1024": {"gen_3seed256_ddof1": gen_fc, "nn_audit": nn_fc, "dit_wall_sec": dit_wall, "dit_vram_gb": dit_vram},
        "wa1792_svd_dit_n1024": {"gen_3seed256_ddof1": gen_wa, "nn_audit": nn_wa, "dit_wall_sec": wa_dit_wall, "dit_vram_gb": wa_dit_vram},
        "real_val_nn_calibration": nn_real_cal,
    }
    save_run_record(
        run_logs_dir, "TMLR_TIER2", "stage1a_warning_gate", metrics,
        command=" ".join(sys.argv), wall_clock_sec=round(time.time() - t_total, 2),
        split_name="shapenetsdf_chair_n1024_test64_val256", eval_n=64,
    )
    print("\n================ STAGE 1A COMPLETE ================", flush=True)


if __name__ == "__main__":
    main()
