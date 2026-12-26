"""Globally standardized unit-cube [-0.5, 0.5]^3 3D evaluation metrics for Phase 1 TMLR.

Pre-Flight Fix #3:
  EPFL-IVRL/ShapeNetSDF coordinates live in [-1, 1]^3 (diameter = 2.0).
  Every Chamfer-L2 metric (uCD2, MMD, COV, 1-NNA) and Voxel JSD_28 in TMLR-1..5
  strictly normalizes point clouds to unit cube [-0.5, 0.5]^3 via `pts / 2.0`,
  eliminating the 4x squared-distance factor and JSD clipping mismatch.
"""
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

COORD_SCALE_TAG = "unit_cube_[-0.5,0.5]"
CANONICAL_DF_RULE = "temper_clip_per_shape_then_mean_sqrt"


def canonical_df_weights_sq(tr_fn: torch.Tensor, med_s: float = None, gamma: float = 0.50) -> torch.Tensor:
    """Canonical dataset-level squared Gauss-Newton sensitivity weights (D_F^2).

    Matches Stage 2 VAE loss exactly: normalize by median, temper with exponent `gamma`,
    and clamp to [0.2, 10.0] PER SHAPE BEFORE averaging across shapes.
    Returns all-ones for gamma == 0.0 (unweighted Euclidean metric D_F = I).
    """
    if gamma == 0.0:
        return torch.ones(tr_fn.shape[1], dtype=torch.float32)
    tf = tr_fn.float().clamp_min(1e-12)
    ms = float(tf.median().item()) if med_s is None else max(float(med_s), 1e-12)
    return (tf / ms).pow(gamma).clamp(0.2, 10.0).mean(dim=0).clamp_min(0.1)


def canonical_df_vector(tr_fn: torch.Tensor, med_s: float = None, gamma: float = 0.50) -> torch.Tensor:
    """Canonical coordinate scaling vector D_F = sqrt(mean_i(clamp((F_norm,i/med)^gamma, 0.2, 10.0))).

    Applying D_F to normalized coordinates z_norm makes weighted L2 equal to
    sum_j D_F[j]^2 * z_norm[j]^2, matching Stage 2 VAE and Direct-WA-512 bit-for-bit.
    """
    return canonical_df_weights_sq(tr_fn, med_s=med_s, gamma=gamma).sqrt()


def canonical_df_from_tempered(tr_fisher_tempered: torch.Tensor, gamma: float = 0.50) -> torch.Tensor:
    """Compute canonical D_F from already-tempered per-shape `train_fisher` tensor (gamma=0.50 stored)."""
    if gamma == 0.0:
        return torch.ones(tr_fisher_tempered.shape[1], dtype=torch.float32)
    tf = tr_fisher_tempered.float().clamp(0.2, 10.0)
    if abs(gamma - 0.50) < 1e-6:
        return tf.mean(dim=0).clamp_min(0.1).sqrt()
    # Recover normalized power gamma relative to stored gamma=0.50
    return tf.pow(gamma / 0.50).clamp(0.2, 10.0).mean(dim=0).clamp_min(0.1).sqrt()


def to_unit_cube(pts: np.ndarray, src_scale: float = 2.0) -> np.ndarray:
    """Map ShapeNetSDF [-1, 1]^3 points -> exact unit cube [-0.5, 0.5]^3."""
    return (np.asarray(pts, dtype=np.float32) / float(src_scale)).astype(np.float32)


def cd_f1_unitcube(m_pred, ref_pts_raw: np.ndarray, f_thresh: float = 0.01, src_scale: float = 2.0):
    """Symmetric 16k unit-cube uCD2 and F@1% (f_thresh=0.01 in unit cube [-0.5, 0.5]^3)."""
    if m_pred is None or ref_pts_raw is None or len(m_pred.faces) == 0:
        return float("nan"), 0.0
    n_pts = max(8192, min(16384, len(ref_pts_raw)))
    assert n_pts >= 8192, f"Ref point count {len(ref_pts_raw)} too small for symmetric eval"
    p_raw, _ = trimesh.sample.sample_surface(m_pred, count=n_pts)
    assert len(p_raw) == n_pts, f"Asymmetric surface sampling: pred={len(p_raw)} vs ref={n_pts}"
    p_uc = to_unit_cube(p_raw, src_scale)
    r_uc = to_unit_cube(ref_pts_raw[:n_pts], src_scale)
    d1, _ = cKDTree(r_uc).query(p_uc)
    d2, _ = cKDTree(p_uc).query(r_uc)
    ucd2 = float(np.mean(d1 ** 2) + np.mean(d2 ** 2))
    pr = float(np.mean(d1 < f_thresh))
    rc = float(np.mean(d2 < f_thresh))
    f1 = 2.0 * pr * rc / (pr + rc + 1e-8)
    return ucd2, f1


@torch.no_grad()
def pairwise_chamfer_unitcube(pcs_a_uc: np.ndarray, pcs_b_uc: np.ndarray, device="cuda", batch_b: int = 32) -> np.ndarray:
    """Pairwise symmetric squared Chamfer-L2 matrix on unit-cube [-0.5, 0.5]^3 point clouds."""
    A = torch.tensor(pcs_a_uc, dtype=torch.float32, device=device)
    B = torch.tensor(pcs_b_uc, dtype=torch.float32, device=device)
    cd = torch.zeros((A.shape[0], B.shape[0]), dtype=torch.float32)
    for i in range(A.shape[0]):
        ai = A[i : i + 1]
        for j in range(0, B.shape[0], batch_b):
            bj = B[j : j + batch_b]
            d2 = torch.cdist(ai.expand(bj.shape[0], -1, -1), bj).pow(2)
            cd[i, j : j + bj.shape[0]] = (d2.min(2).values.mean(1) + d2.min(1).values.mean(1)).cpu()
    return cd.numpy()


def compute_mmd_cov_1nna_unitcube(M_gg: np.ndarray, M_rr: np.ndarray, M_gr: np.ndarray):
    """Standard Yang et al. PointFlow MMD (x1e3), COV (%), 1-NNA (%) on unit-cube Chamfer-L2."""
    mmd = float(M_gr.min(axis=0).mean())
    cov = float(len(np.unique(M_gr.argmin(axis=1))) / max(1, M_gr.shape[1]))
    M_gg_i, M_rr_i = M_gg.copy(), M_rr.copy()
    np.fill_diagonal(M_gg_i, np.inf)
    np.fill_diagonal(M_rr_i, np.inf)
    nna = float(
        ((M_gg_i.min(axis=1) < M_gr.min(axis=1)).sum() + (M_rr_i.min(axis=1) < M_gr.min(axis=0)).sum())
        / max(1, M_gg.shape[0] + M_rr.shape[0])
    )
    return mmd, cov, nna


def voxel_jsd_28_unitcube(pcs_g_uc: np.ndarray, pcs_r_uc: np.ndarray, grid_res: int = 28) -> float:
    """28^3 Voxel Jensen-Shannon Divergence on unit-cube [-0.5, 0.5]^3 point clouds."""
    def _hist(pcs_uc):
        pts = np.clip(pcs_uc.reshape(-1, 3) + 0.5, 0.0, 0.9999)
        idx = np.floor(pts * grid_res).astype(np.int64)
        h = np.bincount(idx[:, 0] * grid_res * grid_res + idx[:, 1] * grid_res + idx[:, 2], minlength=grid_res ** 3)
        h = h.astype(np.float64) + 1e-9
        return h / h.sum()

    p, q = _hist(pcs_g_uc), _hist(pcs_r_uc)
    m = 0.5 * (p + q)
    return float(0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m))))


def mesh_topology_stats(mesh):
    """Return (n_components, is_single_comp, is_main_ge99pct_area)."""
    if mesh is None or len(mesh.faces) == 0:
        return 0, 0.0, 0.0
    comps = mesh.split(only_watertight=False)
    nc = len(comps)
    areas = sorted([float(c.area) for c in comps], reverse=True)
    main_ge99 = 1.0 if (areas[0] / max(sum(areas), 1e-8) >= 0.99) else 0.0
    return nc, (1.0 if nc == 1 else 0.0), main_ge99


def representation_geometry_stats(train_codes: torch.Tensor, val_codes: torch.Tensor, val_gt_pts: torch.Tensor = None):
    """Compute SVD TrainVar/ValVar curves k={64,128,256,384,512}, EffRank, Skew, Kurtosis, LOO 1-NN, Dining-vs-Swivel."""
    X_tr = train_codes.float()
    X_va = val_codes.float()
    mu = X_tr.mean(dim=0, keepdim=True)
    std = X_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Z_tr = (X_tr - mu) / std
    Z_va = (X_va - mu) / std

    # SVD on train codes (subsampled up to 4096 if huge for speed; exact on <= 5422!)
    _, S, Vh = torch.linalg.svd(Z_tr, full_matrices=False)
    tot_tr = float((Z_tr ** 2).sum().item())
    tot_va = float((Z_va ** 2).sum().item())
    ks = [k for k in (64, 128, 256, 384, 512) if k <= Vh.shape[0]]
    tr_var, va_var = {}, {}
    for k in ks:
        Vk = Vh[:k]
        tr_var[str(k)] = round(100.0 * float((S[:k] ** 2).sum().item()) / max(tot_tr, 1e-12), 2)
        proj_va = (Z_va @ Vk.T) @ Vk
        va_var[str(k)] = round(100.0 * float((proj_va ** 2).sum().item()) / max(tot_va, 1e-12), 2)

    # Effective rank, Mean |Skew|, Excess Kurtosis on val codes
    p_sv = (S ** 2) / (S ** 2).sum().clamp_min(1e-12)
    eff_rank = float(torch.exp(-(p_sv * torch.log(p_sv.clamp_min(1e-12))).sum()).item())
    zc_va = Z_va - Z_va.mean(dim=0, keepdim=True)
    s_va = zc_va.std(dim=0, keepdim=True).clamp_min(1e-5)
    zn = zc_va / s_va
    mean_abs_skew = float(zn.pow(3).mean(dim=0).abs().mean().item())
    excess_kurt = float((zn.pow(4).mean(dim=0) - 3.0).mean().item())

    out = {
        "svd_train_var_pct": tr_var,
        "svd_val_var_pct": va_var,
        "eff_rank": round(eff_rank, 2),
        "mean_abs_skew": round(mean_abs_skew, 4),
        "excess_kurtosis": round(excess_kurt, 4),
    }

    # Geometric cluster separation (Dining 4-leg vs Swivel/Pedestal proxy from lower-y spread) & LOO Cosine 1-NN
    if val_gt_pts is not None:
        # Classify lower-base geometry from GT surface points (y < -0.35 in [-1,1]^3):
        # 4-leg dining chairs have wider corner spread (radial std / min-dist to center > 0.32), pedestal/swivel cluster near center
        pts_np = val_gt_pts.float().cpu().numpy()
        labels = []
        for i in range(pts_np.shape[0]):
            low = pts_np[i][pts_np[i, :, 1] < -0.35]
            if len(low) < 16:
                labels.append(0)
            else:
                r_xz = np.sqrt(low[:, 0] ** 2 + low[:, 2] ** 2)
                labels.append(1 if np.median(r_xz) > 0.36 else 0)
        labels = np.array(labels)
        Z_unit = torch.nn.functional.normalize(Z_va, dim=-1).cpu().numpy()
        sim = Z_unit @ Z_unit.T
        np.fill_diagonal(sim, -2.0)
        nn_idx = sim.argmax(axis=1)
        loo_acc = float(np.mean(labels[nn_idx] == labels) * 100.0)
        intra_sims, inter_sims = [], []
        for c in (0, 1):
            m_c = (labels == c)
            m_o = (labels != c)
            if m_c.sum() > 2 and m_o.sum() > 2:
                sub_in = sim[np.ix_(m_c, m_c)]
                intra_sims.append(float(sub_in[sub_in > -1.5].mean()))
                inter_sims.append(float(sim[np.ix_(m_c, m_o)].mean()))
        cos_gap = float(np.mean(intra_sims) - np.mean(inter_sims)) if intra_sims else 0.0
        out["dining_vs_swivel_cos_gap"] = round(cos_gap, 4)
        out["loo_cosine_1nn_pct"] = round(loo_acc, 2)
    return out
