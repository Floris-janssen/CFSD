"""3D mesh extraction, unit-cube Chamfer / F-score, Eikonal MAE, MMD/COV/1-NNA, JSD, and EffRank."""
import os
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from skimage import measure

GRID_CACHE = {}


@torch.no_grad()
def extract_mesh_mc(
    inr_model,
    theta_1: torch.Tensor,
    res: int = 128,
    bound: float = 1.02,
    level: float = 0.0,
    amp_dtype=torch.float16,
    export_path: str = None,
):
    device = theta_1.device
    key = (int(res), float(bound), str(device))
    if key not in GRID_CACHE:
        lin = torch.linspace(-bound, bound, res, device=device)
        gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
        GRID_CACHE[key] = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3).contiguous()
    grid = GRID_CACHE[key]
    chunks = []
    use_amp = device.type == "cuda"
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        for i in range(0, grid.shape[0], 65536):
            chunks.append(inr_model(grid[i : i + 65536].unsqueeze(0), theta_1).squeeze(0).squeeze(-1).cpu())
    vol = torch.cat(chunks, dim=0).reshape(res, res, res).float().numpy()
    if (not np.isfinite(vol).all()) or vol.min() >= level or vol.max() <= level:
        return None
    try:
        verts, faces, _, _ = measure.marching_cubes(vol, level=level)
    except Exception:
        return None
    verts = (verts / (res - 1.0)) * (2.0 * bound) - bound
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return None
    if export_path:
        os.makedirs(os.path.dirname(os.path.abspath(export_path)), exist_ok=True)
        mesh.export(export_path)
    return mesh


def surface_eikonal_mae(inr_model, theta_1: torch.Tensor, pts_np: np.ndarray, max_pts: int = 1024) -> float:
    if pts_np is None or len(pts_np) < 32:
        return float("nan")
    idx = np.random.choice(len(pts_np), min(max_pts, len(pts_np)), replace=False)
    pts = torch.tensor(pts_np[idx], dtype=torch.float32, device=theta_1.device).unsqueeze(0).requires_grad_(True)
    sdf = inr_model(pts, theta_1.float())
    grad = torch.autograd.grad(sdf.sum(), pts, create_graph=False)[0]
    return float((torch.sqrt((grad ** 2).sum(dim=-1) + 1e-12) - 1.0).abs().mean().item())


def cd_f1_pair(m_pred, ref_pts: np.ndarray, unit_scale: float = 2.0, f_thresh: float = 0.01):
    if m_pred is None or ref_pts is None:
        return float("nan"), 0.0
    p_pts, _ = trimesh.sample.sample_surface(m_pred, count=max(6144, min(16384, len(ref_pts))))
    d1, _ = cKDTree(ref_pts).query(p_pts)
    d2, _ = cKDTree(p_pts).query(ref_pts)
    ucd2 = float((np.mean(d1 ** 2) + np.mean(d2 ** 2)) / (unit_scale ** 2))
    pr = float(np.mean(d1 < f_thresh * unit_scale))
    rc = float(np.mean(d2 < f_thresh * unit_scale))
    return ucd2, 2.0 * pr * rc / (pr + rc + 1e-8)


def effective_rank(X: torch.Tensor) -> float:
    Xc = X.float() - X.float().mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(Xc)
    p = (sv ** 2) / (sv ** 2).sum().clamp_min(1e-12)
    return float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())


@torch.no_grad()
def pairwise_chamfer_matrix(pcs_a: np.ndarray, pcs_b: np.ndarray, device="cuda", batch_b: int = 32) -> np.ndarray:
    A = torch.tensor(pcs_a, dtype=torch.float32, device=device)
    B = torch.tensor(pcs_b, dtype=torch.float32, device=device)
    cd = torch.zeros((A.shape[0], B.shape[0]), dtype=torch.float32)
    for i in range(A.shape[0]):
        ai = A[i : i + 1]
        for j in range(0, B.shape[0], batch_b):
            bj = B[j : j + batch_b]
            d2 = torch.cdist(ai.expand(bj.shape[0], -1, -1), bj).pow(2)
            cd[i, j : j + bj.shape[0]] = (d2.min(2).values.mean(1) + d2.min(1).values.mean(1)).cpu()
    return cd.numpy()


def compute_mmd_cov_1nna(M_gg: np.ndarray, M_rr: np.ndarray, M_gr: np.ndarray):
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


def voxel_jsd_28(pcs_g: np.ndarray, pcs_r: np.ndarray, grid_res: int = 28) -> float:
    def _hist(pcs):
        pts = np.clip(pcs.reshape(-1, 3) + 0.5, 0.0, 0.9999)
        idx = np.floor(pts * grid_res).astype(np.int64)
        h = np.bincount(idx[:, 0] * grid_res * grid_res + idx[:, 1] * grid_res + idx[:, 2], minlength=grid_res ** 3)
        h = h.astype(np.float64) + 1e-9
        return h / h.sum()

    p, q = _hist(pcs_g), _hist(pcs_r)
    m = 0.5 * (p + q)
    return float(0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m))))


def composite_score_v4(m: dict) -> float:
    return round(
        float(
            100.0
            - 1.30 * abs(m["cd_l2_1nna_pct"] - 50.0)
            + 0.45 * (m["cd_l2_cov_pct"] - 50.0)
            - 18.0 * (m["cd_l2_mmd_x1e3"] - 2.55)
            - 600.0 * (m["voxel_jsd_28"] - 0.025)
            + 0.65 * (m["single_comp_pct"] - 40.0)
            - 10.0 * (m["mean_components"] - 2.5)
            - 45.0 * (m["surface_eikmae"] - 0.25)
        ),
        2,
    )
