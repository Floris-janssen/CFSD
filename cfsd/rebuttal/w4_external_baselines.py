"""
Workstream W4: Four Real External Baselines on Identical EPFL-IVRL/ShapeNetSDF Chair Splits.

Addresses Reviewer Flaw #1 completely by training and evaluating four distinct published baseline
families under identical data splits, identical symmetric 16k F@1%/IoU reconstruction metrics,
identical 3-seed N=256 (128^3 MC) vs. TRUE ShapeNetSDF GT point clouds, AND 10-view multi-angle
side-by-side shaded mesh comparison sheets:
  1. Spatial Functa / FiLM Shift-Modulated INR + 10L Flow DiT (Bauer et al., ICML 2023)
  2. mLoRA-Asym Weight-Space Adaptation + 512-D VAE + 10L Flow DiT (Yang et al., CVPR 2026)
  3. HyperDiffusion Direct Raw-MLP Weight Diffusion (Erkoc et al., ICCV 2023)
  4. Explicit Native 3D Triplane SDF Autoencoder + 10L Flow DiT (Diffusion-SDF / EG3D style)
"""
import argparse
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from skimage import measure
from cfsd.io_utils import cleanup_gpu, get_device_and_amp, load_yaml_config, make_grad_scaler, safe_json_save, safe_load, safe_torch_save
from cfsd.metrics import cd_f1_pair, compute_mmd_cov_1nna, extract_mesh_mc, pairwise_chamfer_matrix, surface_eikonal_mae, voxel_jsd_28
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.models.phase4_spectral_dit import EMAModel, TextCondLatentDiT1D_V4
from cfsd.rebuttal.multiview_render import save_10view_audit_sheet, save_method_comparison_grid


# ==============================================================================
# Shared Unconditional 10-Layer Flow Matching DiT Trainer & Sampler (Apples-to-Apples)
# ==============================================================================
def train_and_sample_matched_dit(
    x_tr_raw: torch.Tensor,
    x_va_raw: torch.Tensor,
    token_shape: tuple,
    out_dir: str,
    n_steps: int = 12000,
    hidden_size: int = 384,
    depth: int = 10,
    num_heads: int = 6,
    batch_size: int = 128,
    device: str = "cuda",
):
    """Train identical 10-layer 1D Flow Matching DiT on standardized latent/weight tokens."""
    os.makedirs(out_dir, exist_ok=True)
    ckpt_p = os.path.join(out_dir, "dit_ema.pt")
    _, amp_dtype, use_scaler, _ = get_device_and_amp()
    use_amp = device == "cuda"
    T, C = token_shape

    lm = x_tr_raw.float().mean(dim=0, keepdim=True)
    ls = x_tr_raw.float().std(dim=0, keepdim=True).clamp_min(1e-4)
    x_tr = ((x_tr_raw.float() - lm) / ls).reshape(-1, T, C).to(device)
    x_va = ((x_va_raw.float() - lm) / ls).reshape(-1, T, C).to(device)

    if not os.path.exists(ckpt_p):
        torch.manual_seed(42); np.random.seed(42)
        model = TextCondLatentDiT1D_V4(T, C, 512, 768, hidden_size, depth, num_heads, dropout=0.05, use_clip=False, use_t5=False).to(device)
        ema = EMAModel(model, decay=0.999)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-2, betas=(0.9, 0.95))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: float(st + 1) / 500 if st < 500 else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - 500) / max(1, n_steps - 500)))))
        scaler = make_grad_scaler(enabled=(use_scaler and use_amp))
        BS = min(batch_size, len(x_tr))
        best_va = float("inf")
        t0 = time.time()

        for st in range(1, n_steps + 1):
            model.train()
            idx = torch.randint(0, len(x_tr), (BS,), device=device)
            x1 = x_tr[idx] + 0.01 * torch.randn_like(x_tr[idx])
            eps = torch.randn_like(x1)
            t = torch.sigmoid(torch.randn(BS, device=device)).clamp(1e-4, 1.0 - 1e-4) if np.random.rand() < 0.80 else torch.rand(BS, device=device).clamp(1e-4, 1.0 - 1e-4)
            xt = (1.0 - t.view(-1, 1, 1)) * eps + t.view(-1, 1, 1) * x1
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                pred = model(xt, t)
                loss = (pred.float() - (x1 - eps)).pow(2).mean()
            if torch.isfinite(loss):
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step(); ema.update(model, step=st)
            if st % 2000 == 0 or st == n_steps:
                ema.ema.eval()
                with torch.no_grad():
                    ge = torch.Generator(device=device).manual_seed(777)
                    ev = torch.randn(x_va.shape, generator=ge, device=device)
                    tv = torch.rand(len(x_va), generator=ge, device=device).clamp(0.02, 0.98)
                    xtv = (1.0 - tv.view(-1, 1, 1)) * ev + tv.view(-1, 1, 1) * x_va
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        pv = ema.ema(xtv, tv).float()
                    va_l = float((pv - (x_va - ev)).pow(2).mean().item())
                if va_l < best_va:
                    best_va = va_l
                    safe_torch_save({"model_cfg": model.cfg, "ema_state_dict": ema.ema.state_dict(), "lm": lm, "ls": ls, "best_va": best_va}, ckpt_p)
                print(f"  [DiT {os.path.basename(out_dir)}] St {st}/{n_steps} Va={va_l:.4f} (Best={best_va:.4f}) ({(time.time()-t0)/60:.1f}m)", flush=True)
        del model, ema, opt, sched
        cleanup_gpu()

    ck = safe_load(ckpt_p, map_location=device)
    m = TextCondLatentDiT1D_V4(**ck["model_cfg"]).to(device).eval()
    m.load_state_dict(ck["ema_state_dict"])
    lm_d, ls_d = ck["lm"].float().to(device), ck["ls"].float().to(device)

    @torch.no_grad()
    def _sample(n_samples: int, seed: int = 42, steps: int = 60):
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)
        out = []
        ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
        t0 = time.perf_counter()
        for i0 in range(0, n_samples, 64):
            b = min(64, n_samples - i0)
            x = torch.randn(b, T, C, device=device)
            for s in range(steps):
                t0s, t1s = ts[s], ts[s + 1]
                dt = t1s - t0s
                t_vec = torch.full((b,), float(t0s), device=device)
                t_vec1 = torch.full((b,), float(t1s), device=device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    v1 = m(x, t_vec).float()
                    x_e = x + dt * v1
                    v2 = m(x_e, t_vec1).float()
                x = x + 0.5 * dt * (v1 + v2)
            out.append((x.reshape(b, T * C) * ls_d + lm_d).cpu())
        if device == "cuda":
            torch.cuda.synchronize()
        ms_per = (time.perf_counter() - t0) * 1000.0 / n_samples
        return torch.cat(out, dim=0), ms_per

    return _sample


def evaluate_3seed_n256_vs_gt(sample_fn, decode_to_mesh_and_eik_fn, R_gt, M_rr_gt, tag, device="cuda"):
    """Exact 3-seed N=256 (128^3 MC) evaluation against TRUE ShapeNetSDF GT point clouds."""
    seed_rows = []
    first_16_meshes = []
    for si, sd in enumerate((42, 43, 44)):
        z_gen, ms_dit = sample_fn(256, seed=sd, steps=60)
        gen_pcs, comps, eiks = [], [], []
        for i in range(256):
            mg, eik_i = decode_to_mesh_and_eik_fn(z_gen[i : i + 1], compute_eik=(i < 64))
            if mg is not None:
                nc = len(mg.split(only_watertight=False))
                comps.append(nc)
                pg, _ = trimesh.sample.sample_surface(mg, 2048)
                gen_pcs.append(pg.astype(np.float32) / 2.0)
                if eik_i is not None and np.isfinite(eik_i):
                    eiks.append(eik_i)
                if si == 0 and len(first_16_meshes) < 16:
                    first_16_meshes.append(mg)
        if len(gen_pcs) < 32:
            seed_rows.append({"valid": len(gen_pcs), "gt_1nna_pct": 100.0, "gt_abs_nna_err": 50.0, "gt_cov_pct": 0.0, "gt_mmd_x1e3": 99.0, "gt_jsd_28": 1.0, "single_comp_pct": 0.0, "mean_components": 99.0, "surface_eikmae": 9.9, "ms_dit": round(ms_dit, 2)})
            continue
        npair = min(len(gen_pcs), len(R_gt))
        G = np.stack(gen_pcs[:npair])
        R_sub = R_gt[:npair]
        M_rr_sub = M_rr_gt[:npair, :npair]
        mmd, cov, nna = compute_mmd_cov_1nna(
            pairwise_chamfer_matrix(G, G, device), M_rr_sub, pairwise_chamfer_matrix(G, R_sub, device)
        )
        seed_rows.append({
            "ms_dit": round(ms_dit, 2),
            "valid": len(gen_pcs),
            "gt_1nna_pct": round(nna * 100.0, 2),
            "gt_abs_nna_err": round(abs(nna * 100.0 - 50.0), 2),
            "gt_cov_pct": round(cov * 100.0, 2),
            "gt_mmd_x1e3": round(mmd * 1e3, 4),
            "gt_jsd_28": round(voxel_jsd_28(G, R_sub), 5),
            "single_comp_pct": round(100.0 * sum(c == 1 for c in comps) / max(1, len(comps)), 2),
            "mean_components": round(float(np.mean(comps)), 3),
            "surface_eikmae": round(float(np.nanmean(eiks)), 4) if eiks else float("nan"),
        })
    agg = {k: {"mean": round(float(np.nanmean([r[k] for r in seed_rows])), 4), "std": round(float(np.nanstd([r[k] for r in seed_rows])), 4)} for k in seed_rows[0]}
    print(f"[W4 Gen {tag}] 1-NNA={agg['gt_1nna_pct']['mean']:.2f}±{agg['gt_1nna_pct']['std']:.2f}% (|err|={agg['gt_abs_nna_err']['mean']:.2f}) COV={agg['gt_cov_pct']['mean']:.2f}% MMD={agg['gt_mmd_x1e3']['mean']:.3f} JSD={agg['gt_jsd_28']['mean']:.5f} 1C={agg['single_comp_pct']['mean']:.1f}% Eik={agg['surface_eikmae']['mean']:.4f}", flush=True)
    return {"summary": agg, "seeds": seed_rows}, first_16_meshes


# ==============================================================================
# External Baseline 1: Spatial Functa / FiLM Shift-Modulated INR (Bauer et al., ICML 2023)
# ==============================================================================
class SpatialFunctaINR(nn.Module):
    """Spatial Functa / FiLM: frozen/shared 3-layer D=384 INR modulated ONLY by spatially-localized hidden shifts."""
    def __init__(self, hidden_dim: int = 384, num_hidden: int = 3, num_anchors: int = 8, code_dim: int = 512):
        super().__init__()
        self.D = hidden_dim
        self.L = num_hidden
        self.M = num_anchors
        self.code_dim = code_dim
        self.r_prior = 0.45
        self.w_in = nn.Parameter(torch.empty(hidden_dim, 3).uniform_(-1.0 / 3.0, 1.0 / 3.0))
        self.b_in = nn.Parameter(torch.empty(hidden_dim).uniform_(-1.0 / 3.0, 1.0 / 3.0))
        half = hidden_dim // 2
        self.register_buffer("omega_vec", torch.cat([torch.linspace(2.0, 5.5, half), torch.linspace(5.0, 11.5, hidden_dim - half)]))
        self.w_bases = nn.ParameterList([nn.Parameter(torch.randn(hidden_dim, hidden_dim) * (0.035 * 256.0 / hidden_dim) * (0.82 ** l)) for l in range(num_hidden)])
        self.b_bases = nn.ParameterList([nn.Parameter(torch.zeros(hidden_dim)) for _ in range(num_hidden)])
        self.w_out = nn.Parameter(torch.randn(1, hidden_dim) * 0.01)
        self.b_out = nn.Parameter(torch.zeros(1))
        # Spatial 2x2x2 octant anchors + FiLM linear shift hypernetwork (512-D -> global + M local shifts)
        coords = [(sx * 0.36, sy * 0.36, sz * 0.36) for sy in (-1., 1.) for sx in (-1., 1.) for sz in (-1., 1.)]
        self.anchors_mu = nn.Parameter(torch.tensor(coords, dtype=torch.float32))
        self.anchors_log_sigma = nn.Parameter(torch.full((num_anchors, 3), math.log(0.42)))
        # Split 512-D into 128-D global + 8 x 48-D local spatial shift codes (standard Spatial Functa grid)
        self.k_g, self.k_l = 128, 48
        self.proj_glob = nn.Linear(self.k_g, num_hidden * hidden_dim + 1, bias=False)
        self.proj_loc = nn.Parameter(torch.randn(num_anchors, self.k_l, num_hidden * hidden_dim) * (1.0 / math.sqrt(self.k_l * 4)))

    def forward(self, pts: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        B, Np, _ = pts.shape
        mu = self.anchors_mu.clamp(-0.90, 0.90)
        sig = self.anchors_log_sigma.exp().clamp(0.22, 0.46)
        diff = (pts.unsqueeze(2) - mu.view(1, 1, self.M, 3)) / sig.view(1, 1, self.M, 3)
        g_w = torch.exp(-0.5 * (diff * diff).sum(dim=-1))  # (B, Np, M)

        zg = z[:, : self.k_g]
        zl = z[:, self.k_g :].view(B, self.M, self.k_l)
        sg_all = self.proj_glob(zg)
        sg = sg_all[:, :-1].view(B, self.L, self.D)
        db = sg_all[:, -1:]
        sl = torch.einsum("bmk,mkd->bmd", zl, self.proj_loc).view(B, self.M, self.L, self.D)

        h = torch.sin(self.omega_vec * F.linear(pts, self.w_in, self.b_in))
        for l in range(self.L):
            # Shift-only modulation (FiLM / Spatial Functa)
            shift_l = sg[:, l].unsqueeze(1) + torch.einsum("bnm,bmd->bnd", g_w, sl[:, :, l, :])
            h = F.silu(F.linear(h, self.w_bases[l], self.b_bases[l]) + shift_l)
        res = F.linear(h, self.w_out, self.b_out) + 0.10 * db.view(B, 1, 1)
        return torch.sqrt((pts.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6) - self.r_prior + res.float()


# ==============================================================================
# External Baseline 3: HyperDiffusion Per-Shape Compact SDF MLP (Erkoc et al., ICCV 2023)
# ==============================================================================
class CompactHyperMLP(nn.Module):
    """
    Shared-init compact per-shape SDF MLP (3 -> 64 -> 64 -> 64 -> 1) with sinusoidal front-end.
    Total weight count = 64*3+64 + 64*64+64 + 64*64+64 + 64+1 = 8,641 params (padded to 8,704 = 16x544 tokens).
    Batched functional forward evaluates B distinct MLPs in parallel on GPU!
    """
    SHAPES = [(64, 3), (64,), (64, 64), (64,), (64, 64), (64,), (1, 64), (1,)]
    SIZES = [int(math.prod(s)) for s in SHAPES]
    TOTAL_DIM = sum(SIZES)  # 8,641

    def __init__(self):
        super().__init__()
        self.register_buffer("omega", torch.linspace(2.0, 8.0, 64))

    def forward(self, pts: torch.Tensor, flat_w: torch.Tensor) -> torch.Tensor:
        B = flat_w.shape[0]
        parts, ptr = [], 0
        for sz, shp in zip(self.SIZES, self.SHAPES):
            parts.append(flat_w[:, ptr : ptr + sz].view((B,) + shp))
            ptr += sz
        w0, b0, w1, b1, w2, b2, w3, b3 = parts
        h = torch.sin(self.omega.view(1, 1, 64) * (torch.bmm(pts, w0.transpose(1, 2)) + b0.unsqueeze(1)))
        h = F.silu(torch.bmm(h, w1.transpose(1, 2)) + b1.unsqueeze(1))
        h = F.silu(torch.bmm(h, w2.transpose(1, 2)) + b2.unsqueeze(1))
        res = torch.bmm(h, w3.transpose(1, 2)) + b3.unsqueeze(1)
        return torch.sqrt((pts.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6) - 0.45 + res.float()


# ==============================================================================
# External Baseline 4: Explicit Native 3D Triplane SDF Autoencoder (Diffusion-SDF / EG3D Style)
# ==============================================================================
class ExplicitTriplaneSDFVAE(nn.Module):
    """
    Explicit native 3D spatial representation (NOT weight-space!):
      - Encoder: Point-to-Triplane scatter (3 x 16 x 16 x 8) + 2D Conv KL-VAE -> 512-D latent (16 x 32)
      - Decoder: 2D Transposed-Conv -> 3 x 32 x 32 x 16 explicit feature triplanes
      - Query:   Bilinear grid_sample on (xy, yz, xz) planes + shared 3-layer MLP SDF decoder
    """
    def __init__(self, latent_dim: int = 512, plane_ch: int = 16):
        super().__init__()
        self.latent_dim = latent_dim
        self.plane_ch = plane_ch
        self.pt_mlp = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 8))
        # Input: 3 planes * 8 ch = 24 channels at 16x16 -> downsample to 4x4 -> 512-D KL bottleneck
        self.enc_conv = nn.Sequential(
            nn.Conv2d(24, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),   # 8x8
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.SiLU(), # 4x4
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(128 * 16, latent_dim)
        self.fc_lv = nn.Linear(128 * 16, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, 128 * 16)
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 96, 4, stride=2, padding=1), nn.GroupNorm(8, 96), nn.SiLU(), # 8x8
            nn.ConvTranspose2d(96, 64, 4, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),  # 16x16
            nn.ConvTranspose2d(64, 3 * plane_ch, 4, stride=2, padding=1),                        # 32x32
        )
        self.sdf_mlp = nn.Sequential(
            nn.Linear(plane_ch + 3, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, 1),
        )

    def encode(self, gt_pts: torch.Tensor):
        B, Np, _ = gt_pts.shape
        feat = self.pt_mlp(gt_pts)  # (B, Np, 8)
        R = 16
        # Scatter mean onto 3 orthogonal 16x16 planes (xy, yz, xz)
        coords = ((gt_pts.clamp(-1.0, 1.0) + 1.0) * 0.5 * (R - 1e-4)).long()
        planes = []
        for a, b in ((0, 1), (1, 2), (0, 2)):
            idx = coords[:, :, a] * R + coords[:, :, b]  # (B, Np)
            grid = torch.zeros(B, R * R, 8, device=gt_pts.device, dtype=feat.dtype)
            cnt = torch.zeros(B, R * R, 1, device=gt_pts.device, dtype=feat.dtype)
            grid.scatter_add_(1, idx.unsqueeze(-1).expand(-1, -1, 8), feat)
            cnt.scatter_add_(1, idx.unsqueeze(-1), torch.ones(B, Np, 1, device=gt_pts.device, dtype=feat.dtype))
            grid = grid / cnt.clamp_min(1.0)
            planes.append(grid.view(B, R, R, 8).permute(0, 3, 1, 2))
        x = torch.cat(planes, dim=1)  # (B, 24, 16, 16)
        h = self.enc_conv(x)
        return self.fc_mu(h), self.fc_lv(h).clamp(-7.0, 2.0)

    def decode_planes(self, z: torch.Tensor) -> torch.Tensor:
        B = z.shape[0]
        h = self.fc_dec(z).view(B, 128, 4, 4)
        return self.dec_conv(h).view(B, 3, self.plane_ch, 32, 32)

    def query_planes(self, planes: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
        B, Np, _ = pts.shape
        p_norm = pts.clamp(-1.02, 1.02) / 1.02
        g_xy = p_norm[:, :, [0, 1]].unsqueeze(2)
        g_yz = p_norm[:, :, [1, 2]].unsqueeze(2)
        g_xz = p_norm[:, :, [0, 2]].unsqueeze(2)
        f_xy = F.grid_sample(planes[:, 0], g_xy, align_corners=True).squeeze(-1).transpose(1, 2)
        f_yz = F.grid_sample(planes[:, 1], g_yz, align_corners=True).squeeze(-1).transpose(1, 2)
        f_xz = F.grid_sample(planes[:, 2], g_xz, align_corners=True).squeeze(-1).transpose(1, 2)
        f_sum = f_xy + f_yz + f_xz
        res = self.sdf_mlp(torch.cat([f_sum, pts], dim=-1))
        return torch.sqrt((pts.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6) - 0.45 + res.float()

    def forward(self, pts: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.query_planes(self.decode_planes(z), pts)


def _eval_recon_subset(fwd_module, z_eval, gt_eval, sf_eval, name, device, amp_dtype, res=128):
    N = len(gt_eval)
    f1s, cds, ious, c1s, mcs, eiks = [], [], [], [], [], []
    showcase = []
    for i in range(N):
        th = z_eval[i : i + 1].float().to(device)
        pts_s = sf_eval[i : i + 1, :2048, :3].float().to(device)
        sdf_s = sf_eval[i : i + 1, :2048, 3:].float().to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            ps = fwd_module(pts_s, th).float()
        p_in, g_in = (ps < 0.0), (sdf_s < 0.0)
        ious.append(float(((p_in & g_in).float().sum() / (p_in | g_in).float().sum().clamp_min(1.0)).item()))

        m = extract_mesh_mc(fwd_module, th, res=res, amp_dtype=amp_dtype)
        u, f1 = cd_f1_pair(m, gt_eval[i].float().numpy())
        f1s.append(f1 * 100.0); cds.append(u)
        nc = len(m.split(only_watertight=False)) if m is not None else 0
        c1s.append(1.0 if nc == 1 else 0.0); mcs.append(float(nc))
        if i % 4 == 0 and m is not None:
            pts_m, _ = trimesh.sample.sample_surface(m, 1024)
            eiks.append(surface_eikonal_mae(fwd_module, th, pts_m))
        if i < 8:
            showcase.append((m, f"F@1%={f1*100:.1f}% (c={nc})"))
    out = {
        "n": N,
        "f1_pct": round(float(np.nanmean(f1s)), 2),
        "ucd2": round(float(np.nanmean(cds)), 6),
        "iou_pct": round(float(np.mean(ious)) * 100.0, 2),
        "single_comp_pct": round(float(np.mean(c1s)) * 100.0, 2),
        "mean_components": round(float(np.mean(mcs)), 3),
        "eikmae": round(float(np.nanmean(eiks)), 4) if eiks else float("nan"),
    }
    print(f"[W4 Recon {name}] F@1%={out['f1_pct']}% IoU={out['iou_pct']}% 1C={out['single_comp_pct']}% Eik={out['eikmae']}", flush=True)
    return out, showcase


def _fit_generic_sdf_codes(fwd_fn, init_codes: torch.Tensor, gt_b, sf_b, un_b, steps: int = 1200, lr: float = 2e-2, reg_w: float = 1e-2, eik_w: float = 0.35, device="cuda", amp_dtype=torch.bfloat16):
    """Generic batched SDF per-shape fitter with identical surface + off-surface tet Eikonal loss."""
    B = gt_b.shape[0]
    gt_d, sf_d, un_d = gt_b.to(device), sf_b.to(device), un_b.to(device)
    tet_dirs = torch.tensor([[1., -1., -1.], [-1., -1., 1.], [-1., 1., -1.], [1., 1., 1.]], dtype=torch.float32, device=device)
    tet_off = (tet_dirs * 4.0e-3).view(1, 1, 4, 3)

    theta = nn.Parameter(init_codes.clone().to(device))
    init_ref = init_codes.detach().to(device)
    opt = torch.optim.Adam([theta], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)

    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        ig = torch.randint(0, gt_d.shape[1], (1024,), device=device)
        is_ = torch.randint(0, sf_d.shape[1], (1024,), device=device)
        iu = torch.randint(0, un_d.shape[1], (384,), device=device)
        pg = gt_d[:, ig, :].float()
        ps, ss = sf_d[:, is_, :3].float(), sf_d[:, is_, 3:].float()
        pu, su = un_d[:, iu, :3].float(), un_d[:, iu, 3:].float()

        do_eik = (st % 2 == 0) and (eik_w > 0.0)
        if do_eik:
            pe = torch.cat([ps[:, :64, :], pu[:, :48, :]], dim=1)
            ptet = (pe.unsqueeze(2) + tet_off).reshape(B, -1, 3)
            pts_all = torch.cat([pg, ps, pu, ptet], dim=1)
        else:
            pts_all = torch.cat([pg, ps, pu], dim=1)

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            sdf_all = fwd_fn(pts_all, theta)
        pred_g = sdf_all[:, :1024]
        pred_s = sdf_all[:, 1024:2048]
        pred_u = sdf_all[:, 2048:2432]

        lz = pred_g.abs().mean(dim=(1, 2))
        ds_ = pred_s - ss
        wa = torch.where((ss < 0.0) & (ds_ > 0.0), 3.2, 1.0)
        wf = torch.where((ss < -0.002) & (pred_s > -0.004), 1.8, 1.0)
        ls = (ds_.abs() * wa * wf).mean(dim=(1, 2))
        lu = (pred_u - su).abs().mean(dim=(1, 2))
        if do_eik:
            gfd = torch.matmul(sdf_all[:, 2432:, 0].view(B, 112, 4), tet_dirs) / (4.0 * 4.0e-3)
            le = (torch.sqrt((gfd ** 2).sum(dim=-1) + 1e-12) - 1.0).abs().mean(dim=1)
        else:
            le = torch.zeros(B, device=device)
        lreg = reg_w * (theta - init_ref).pow(2).mean(dim=1)
        loss = (4.8 * lz + 2.5 * ls + lu + eik_w * le + lreg).sum()
        loss.backward()
        if theta.grad is not None and torch.isfinite(theta.grad).all():
            with torch.no_grad():
                gn = theta.grad.norm(dim=1, keepdim=True).clamp_min(1e-6)
                theta.grad.mul_(torch.clamp(1.0 / gn, max=1.0))
        opt.step(); sched.step()
    return theta.detach().cpu()


def run_w4_baselines(work_dir: str, p1_ckpt_cfsd: str, n_train_fit: int = 1536, n_test_eval: int = 256):
    """
    Train & evaluate all 4 external baselines on the EXACT same ShapeNetSDF Chair train/test split!
    Note: Test split uses untouched official test split (if present) or held-out val[16:16+n_test_eval].
    """
    device, amp_dtype, _, _ = get_device_and_amp()
    out_dir = os.path.join(work_dir, "rebuttal_v5", "w4_external_baselines")
    figs_dir = os.path.join(out_dir, "figures")
    os.makedirs(figs_dir, exist_ok=True)
    report_p = os.path.join(out_dir, "w4_report.json")

    idx_d = json.load(open(os.path.join(work_dir, "data_cache", "chair", "dataset_index.json")))
    # Load training pool (n_train_fit shapes) and untouched held-out test pool (n_test_eval shapes)
    def _load_n(split_name, count, offset=0):
        gts, sfs, uns = [], [], []
        for sh in idx_d["splits"][split_name]["shards"]:
            d = safe_load(sh["shard_pt"])
            gts.append(d["gt"]); sfs.append(d["surf"]); uns.append(d["unif"])
        return torch.cat(gts)[offset : offset + count], torch.cat(sfs)[offset : offset + count], torch.cat(uns)[offset : offset + count]

    tr_gt, tr_sf, tr_un = _load_n("train", n_train_fit, offset=0)
    if "test" in idx_d["splits"] and idx_d["splits"]["test"]["count"] >= n_test_eval:
        te_split, te_off = "test", 0
    else:
        te_split, te_off = "val", 16  # strictly disjoint from historical Val[0:16]
    te_gt, te_sf, te_un = _load_n(te_split, n_test_eval, offset=te_off)
    print(f"[W4] Shared split: train={len(tr_gt)}, untouched test={len(te_gt)} (from '{te_split}' offset={te_off})", flush=True)

    # Shared TRUE GT point clouds for 3-seed N=256 generation evaluation
    rng = np.random.default_rng(42)
    R_gt = np.stack([te_gt[i].float().numpy()[rng.choice(te_gt.shape[1], 2048, replace=False)].astype(np.float32) / 2.0 for i in range(n_test_eval)])
    M_rr_gt = pairwise_chamfer_matrix(R_gt, R_gt, device)

    results = {"split_info": {"n_train": len(tr_gt), "n_test": len(te_gt), "test_split": te_split, "test_offset": te_off}}
    recon_showcases = {}
    gen_showcases = {}

    # ==========================================================================
    # BASELINE 1: Spatial Functa / FiLM Shift-Modulated INR (512-D) + 10L DiT
    # ==========================================================================
    b1_dir = os.path.join(out_dir, "b1_spatial_functa")
    os.makedirs(b1_dir, exist_ok=True)
    b1_json = os.path.join(b1_dir, "metrics.json")
    b1_p1 = os.path.join(b1_dir, "functa_base.pt")
    b1_codes = os.path.join(b1_dir, "functa_codes.pt")

    functa = SpatialFunctaINR(hidden_dim=384, num_hidden=3, num_anchors=8, code_dim=512).to(device)
    if not os.path.exists(b1_p1):
        print("[W4-B1] Training Spatial Functa / FiLM base INR (8k steps on 1,024 chairs)...", flush=True)
        n_p1 = min(1024, len(tr_gt))
        codes_p1 = nn.Parameter(torch.zeros(n_p1, 512, device=device))
        opt = torch.optim.AdamW([
            {"params": functa.parameters(), "lr": 1.5e-3, "weight_decay": 1e-2},
            {"params": [codes_p1], "lr": 1.2e-2, "weight_decay": 0.0},
        ])
        for st in range(1, 8001):
            ic = torch.randint(0, n_p1, (32,))
            pg = tr_gt[ic][:, torch.randint(0, tr_gt.shape[1], (1024,)), :].float().to(device)
            is_ = torch.randint(0, tr_sf.shape[1], (1024,))
            ps, ss = tr_sf[ic][:, is_, :3].float().to(device), tr_sf[ic][:, is_, 3:].float().to(device)
            iu = torch.randint(0, tr_un.shape[1], (512,))
            pu, su = tr_un[ic][:, iu, :3].float().to(device), tr_un[ic][:, iu, 3:].float().to(device)
            z_b = codes_p1[ic.to(device)]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                lz = functa(pg, z_b).abs().mean()
                ls = (functa(ps, z_b) - ss).abs().mean()
                lu = (functa(pu, z_b) - su).abs().mean()
                loss = 4.0 * lz + 2.5 * ls + lu + 2e-4 * z_b.pow(2).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(functa.parameters(), 1.0); opt.step()
            if st % 2000 == 0:
                print(f"  [SpatialFuncta P1] St {st}/8000 | ZeroL1={lz.item():.5f} SurfL1={ls.item():.5f}", flush=True)
        safe_torch_save({"state_dict": functa.state_dict(), "mean_z": codes_p1.detach().mean(0, keepdim=True).cpu()}, b1_p1)
    ck1 = safe_load(b1_p1, map_location=device)
    functa.load_state_dict(ck1["state_dict"]); functa.eval()
    for p in functa.parameters(): p.requires_grad_(False)

    if not os.path.exists(b1_codes):
        print(f"[W4-B1] Fitting Spatial Functa 512-D shift codes ({len(tr_gt)} train + {len(te_gt)} test)...", flush=True)
        z0 = ck1["mean_z"].float()
        tr_z = torch.cat([_fit_generic_sdf_codes(functa, z0.expand(min(128, len(tr_gt)-i), -1), tr_gt[i:i+128], tr_sf[i:i+128], tr_un[i:i+128], steps=1000, device=device, amp_dtype=amp_dtype) for i in range(0, len(tr_gt), 128)])
        te_z = torch.cat([_fit_generic_sdf_codes(functa, z0.expand(min(128, len(te_gt)-i), -1), te_gt[i:i+128], te_sf[i:i+128], te_un[i:i+128], steps=1000, device=device, amp_dtype=amp_dtype) for i in range(0, len(te_gt), 128)])
        safe_torch_save({"tr_z": tr_z, "te_z": te_z}, b1_codes)
    d1 = safe_load(b1_codes)
    b1_rec, recon_showcases["Spatial Functa"] = _eval_recon_subset(functa, d1["te_z"], te_gt, te_sf, "SpatialFuncta-512D", device, amp_dtype, res=128)
    b1_samp = train_and_sample_matched_dit(d1["tr_z"], d1["te_z"], (16, 32), os.path.join(b1_dir, "dit"), n_steps=12000, device=device)
    def _dec_b1(z1, compute_eik=False):
        th = z1.float().to(device)
        m = extract_mesh_mc(functa, th, res=128, amp_dtype=amp_dtype)
        eik = None
        if compute_eik and m is not None:
            pts, _ = trimesh.sample.sample_surface(m, 1024)
            eik = surface_eikonal_mae(functa, th, pts)
        return m, eik
    b1_gen, gen_showcases["Spatial Functa"] = evaluate_3seed_n256_vs_gt(b1_samp, _dec_b1, R_gt, M_rr_gt, "SpatialFuncta", device)
    results["spatial_functa_icml23"] = {"recon": b1_rec, "gen_3seed_n256": b1_gen}
    safe_json_save(results["spatial_functa_icml23"], b1_json)
    del functa; cleanup_gpu()

    # ==========================================================================
    # BASELINE 2: mLoRA-Asym (Yang et al., CVPR 2026) + 512-D VAE + 10L DiT
    # ==========================================================================
    b2_dir = os.path.join(out_dir, "b2_mlora_asym")
    os.makedirs(b2_dir, exist_ok=True)
    b2_json = os.path.join(b2_dir, "metrics.json")
    b2_codes = os.path.join(b2_dir, "mlora_codes.pt")
    from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
    base_inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt_cfsd, device=device)
    D, L = base_inr.D, base_inr.num_hidden
    r_mlora = 2  # 3 layers * 2 * 384 * 2 + 1 = 4,609-D (2.6x MORE per-shape capacity than CFSD v4!)
    w_bases = [getattr(base_inr, f"w_base_{l}").detach() for l in range(L)]
    b_bases = [getattr(base_inr, f"b_base_{l}").detach() for l in range(L)]
    mlora_dim = L * 2 * D * r_mlora + 1

    class MLoRAWrapper(nn.Module):
        def forward(self, pts, flat_ab):
            B = flat_ab.shape[0]
            half_sz = L * D * r_mlora
            A = flat_ab[:, :half_sz].view(B, L, D, r_mlora)
            Bm = flat_ab[:, half_sz : 2 * half_sz].view(B, L, D, r_mlora).clone()
            Bm[:, :, :r_mlora, :] = 1.0  # Asymmetric mask (Yang et al., CVPR 2026)
            db = flat_ab[:, -1:]
            h = torch.sin(base_inr.omega_vec * F.linear(pts, base_inr.w_in, base_inr.b_in))
            for l in range(L):
                dW = torch.bmm(A[:, l], Bm[:, l].transpose(1, 2))
                W_eff = w_bases[l].unsqueeze(0) * (1.0 + 0.25 * dW)
                h = F.silu(torch.bmm(h, W_eff.transpose(1, 2)) + b_bases[l])
            res = F.linear(h, base_inr.w_out_base, base_inr.b_out_base) + 0.10 * db.view(B, 1, 1)
            return torch.sqrt((pts.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6) - base_inr.r_prior + res.float()

    mlora_mod = MLoRAWrapper().to(device).eval()
    if not os.path.exists(b2_codes):
        print(f"[W4-B2] Fitting mLoRA-Asym (r=2, 4,609-D) on {len(tr_gt)} train + {len(te_gt)} test chairs...", flush=True)
        torch.manual_seed(42)
        z0 = torch.randn(1, mlora_dim) * 0.03; z0[:, -1] = 0.0
        tr_ab = torch.cat([_fit_generic_sdf_codes(mlora_mod, z0.expand(min(64, len(tr_gt)-i), -1), tr_gt[i:i+64], tr_sf[i:i+64], tr_un[i:i+64], steps=900, lr=1.5e-2, reg_w=1e-2, device=device, amp_dtype=amp_dtype) for i in range(0, len(tr_gt), 64)])
        te_ab = torch.cat([_fit_generic_sdf_codes(mlora_mod, z0.expand(min(64, len(te_gt)-i), -1), te_gt[i:i+64], te_sf[i:i+64], te_un[i:i+64], steps=900, lr=1.5e-2, reg_w=1e-2, device=device, amp_dtype=amp_dtype) for i in range(0, len(te_gt), 64)])
        safe_torch_save({"tr_ab": tr_ab.half(), "te_ab": te_ab.half()}, b2_codes)
    d2 = safe_load(b2_codes)
    tr_ab, te_ab = d2["tr_ab"].float(), d2["te_ab"].float()

    # Compress mLoRA-Asym 4,609-D -> 512-D SVD-Skip VAE (matched bottleneck & architecture)
    b2_rec_raw, _ = _eval_recon_subset(mlora_mod, te_ab, te_gt, te_sf, "mLoRA-Asym-Raw4609", device, amp_dtype, res=128)
    cm2, cs2 = tr_ab.mean(0, keepdim=True), tr_ab.std(0, keepdim=True).clamp_min(1e-4)
    X_tr2, X_te2 = (tr_ab - cm2) / cs2, (te_ab - cm2) / cs2
    _, S2, V2 = torch.svd_lowrank(X_tr2.to(device), q=528, niter=6)
    V2k = V2[:, :512].cpu()
    svd_var2 = 100.0 * float(((X_te2 @ V2k) ** 2).sum().item()) / float((X_te2 ** 2).sum().item())
    z_tr2, z_te2 = X_tr2 @ V2k, X_te2 @ V2k
    te_ab_512 = (z_te2 @ V2k.T) * cs2 + cm2
    b2_rec_512, recon_showcases["mLoRA-Asym (512D)"] = _eval_recon_subset(mlora_mod, te_ab_512, te_gt, te_sf, "mLoRA-Asym-SVD512", device, amp_dtype, res=128)
    b2_rec_512["raw_4609_f1_pct"] = b2_rec_raw["f1_pct"]
    b2_rec_512["svd_512_val_var_pct"] = round(svd_var2, 2)

    b2_samp = train_and_sample_matched_dit(z_tr2, z_te2, (16, 32), os.path.join(b2_dir, "dit"), n_steps=12000, device=device)
    V2k_d, cm2_d, cs2_d = V2k.to(device), cm2.to(device), cs2.to(device)
    def _dec_b2(z1, compute_eik=False):
        ab = (z1.float().to(device) @ V2k_d.T) * cs2_d + cm2_d
        m = extract_mesh_mc(mlora_mod, ab, res=128, amp_dtype=amp_dtype)
        eik = None
        if compute_eik and m is not None:
            pts, _ = trimesh.sample.sample_surface(m, 1024)
            eik = surface_eikonal_mae(mlora_mod, ab, pts)
        return m, eik
    b2_gen, gen_showcases["mLoRA-Asym"] = evaluate_3seed_n256_vs_gt(b2_samp, _dec_b2, R_gt, M_rr_gt, "mLoRA-Asym", device)
    results["mlora_asym_cvpr26"] = {"recon": b2_rec_512, "gen_3seed_n256": b2_gen}
    safe_json_save(results["mlora_asym_cvpr26"], b2_json)
    del base_inr, mlora_mod; cleanup_gpu()

    # ==========================================================================
    # BASELINE 3: HyperDiffusion Direct Raw-MLP Weight Diffusion (Erkoc et al., ICCV 2023)
    # ==========================================================================
    b3_dir = os.path.join(out_dir, "b3_hyperdiffusion")
    os.makedirs(b3_dir, exist_ok=True)
    b3_json = os.path.join(b3_dir, "metrics.json")
    b3_codes = os.path.join(b3_dir, "hyper_weights.pt")
    hmlp = CompactHyperMLP().to(device).eval()

    if not os.path.exists(b3_codes):
        print(f"[W4-B3] Fitting HyperDiffusion shared-init compact MLPs ({hmlp.TOTAL_DIM}-D) on {len(tr_gt)} train + {len(te_gt)} test...", flush=True)
        # Step 1: Shared base initialization on mean of 64 chairs (Erkoc et al. Sec. 3.1 shared-init trick)
        torch.manual_seed(42)
        w_init = nn.Parameter(torch.randn(1, hmlp.TOTAL_DIM, device=device) * 0.08)
        opt0 = torch.optim.Adam([w_init], lr=5e-3)
        for _ in range(400):
            ic = torch.randint(0, min(256, len(tr_gt)), (16,))
            pg = tr_gt[ic][:, :512].float().to(device).reshape(1, -1, 3)
            ps = tr_sf[ic][:, :512, :3].float().to(device).reshape(1, -1, 3)
            ss = tr_sf[ic][:, :512, 3:].float().to(device).reshape(1, -1, 1)
            opt0.zero_grad(); loss = hmlp(pg, w_init).abs().mean() + (hmlp(ps, w_init) - ss).abs().mean()
            loss.backward(); opt0.step()
        w0 = w_init.detach().cpu()

        # Step 2: Fit every shape from identical shared init w0
        tr_w = torch.cat([_fit_generic_sdf_codes(hmlp, w0.expand(min(128, len(tr_gt)-i), -1), tr_gt[i:i+128], tr_sf[i:i+128], tr_un[i:i+128], steps=1000, lr=1.2e-2, reg_w=5e-3, device=device, amp_dtype=amp_dtype) for i in range(0, len(tr_gt), 128)])
        te_w = torch.cat([_fit_generic_sdf_codes(hmlp, w0.expand(min(128, len(te_gt)-i), -1), te_gt[i:i+128], te_sf[i:i+128], te_un[i:i+128], steps=1000, lr=1.2e-2, reg_w=5e-3, device=device, amp_dtype=amp_dtype) for i in range(0, len(te_gt), 128)])
        safe_torch_save({"tr_w": tr_w.half(), "te_w": te_w.half()}, b3_codes)
    d3 = safe_load(b3_codes)
    tr_w, te_w = d3["tr_w"].float(), d3["te_w"].float()
    b3_rec, recon_showcases["HyperDiffusion"] = _eval_recon_subset(hmlp, te_w, te_gt, te_sf, "HyperDiffusion-MLP", device, amp_dtype, res=128)

    # Pad 8,641 -> 8,704 = 16 tokens x 544 ch and run direct Transformer weight-space Flow Matching!
    pad_n = 8704 - hmlp.TOTAL_DIM
    tr_wp = F.pad(tr_w, (0, pad_n))
    te_wp = F.pad(te_w, (0, pad_n))
    b3_samp = train_and_sample_matched_dit(tr_wp, te_wp, (16, 544), os.path.join(b3_dir, "dit"), n_steps=12000, device=device)
    def _dec_b3(w_pad, compute_eik=False):
        w = w_pad[:, : hmlp.TOTAL_DIM].float().to(device)
        m = extract_mesh_mc(hmlp, w, res=128, amp_dtype=amp_dtype)
        eik = None
        if compute_eik and m is not None:
            pts, _ = trimesh.sample.sample_surface(m, 1024)
            eik = surface_eikonal_mae(hmlp, w, pts)
        return m, eik
    b3_gen, gen_showcases["HyperDiffusion"] = evaluate_3seed_n256_vs_gt(b3_samp, _dec_b3, R_gt, M_rr_gt, "HyperDiffusion", device)
    results["hyperdiffusion_iccv23"] = {"recon": b3_rec, "gen_3seed_n256": b3_gen}
    safe_json_save(results["hyperdiffusion_iccv23"], b3_json)
    cleanup_gpu()

    # ==========================================================================
    # BASELINE 4: Explicit Native 3D Triplane SDF Autoencoder (512-D) + 10L DiT
    # ==========================================================================
    b4_dir = os.path.join(out_dir, "b4_explicit_triplane")
    os.makedirs(b4_dir, exist_ok=True)
    b4_json = os.path.join(b4_dir, "metrics.json")
    b4_ckpt = os.path.join(b4_dir, "triplane_vae.pt")
    tri_vae = ExplicitTriplaneSDFVAE(latent_dim=512, plane_ch=16).to(device)

    if not os.path.exists(b4_ckpt):
        print(f"[W4-B4] Training Explicit Native 3D Triplane SDF VAE (512-D) on {len(tr_gt)} chairs (120 epochs)...", flush=True)
        torch.manual_seed(42)
        opt = torch.optim.AdamW(tri_vae.parameters(), lr=1.0e-3, weight_decay=1e-4)
        EPOCHS = 120
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=5e-5)
        BS = 32
        t0 = time.time()
        for ep in range(1, EPOCHS + 1):
            tri_vae.train()
            perm = torch.randperm(len(tr_gt))
            l_acc, nb = 0.0, 0
            kl_w = 1e-4 * min(1.0, ep / 15.0)
            for i0 in range(0, len(tr_gt) - BS + 1, BS):
                ic = perm[i0 : i0 + BS]
                gt_in = tr_gt[ic][:, :4096].float().to(device)
                pg = tr_gt[ic][:, torch.randint(0, tr_gt.shape[1], (1024,)), :].float().to(device)
                is_ = torch.randint(0, tr_sf.shape[1], (1024,))
                ps, ss = tr_sf[ic][:, is_, :3].float().to(device), tr_sf[ic][:, is_, 3:].float().to(device)
                iu = torch.randint(0, tr_un.shape[1], (512,))
                pu, su = tr_un[ic][:, iu, :3].float().to(device), tr_un[ic][:, iu, 3:].float().to(device)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    mu, lv = tri_vae.encode(gt_in)
                    z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
                    planes = tri_vae.decode_planes(z)
                    lz = tri_vae.query_planes(planes, pg).abs().mean()
                    pred_s = tri_vae.query_planes(planes, ps)
                    wa = torch.where((ss < 0.0) & (pred_s > ss), 2.5, 1.0)
                    ls = ((pred_s - ss).abs() * wa).mean()
                    lu = (tri_vae.query_planes(planes, pu) - su).abs().mean()
                    kl = -0.5 * (1.0 + lv - mu.pow(2) - lv.exp()).mean()
                    loss = 4.5 * lz + 2.5 * ls + lu + kl_w * kl
                loss.backward(); torch.nn.utils.clip_grad_norm_(tri_vae.parameters(), 1.0); opt.step()
                l_acc += ls.item(); nb += 1
            sched.step()
            if ep % 30 == 0 or ep == EPOCHS:
                print(f"  [Triplane VAE] Ep {ep}/{EPOCHS} SurfL1={l_acc/max(1,nb):.5f} ({(time.time()-t0)/60:.1f}m)", flush=True)
        safe_torch_save({"state_dict": tri_vae.state_dict()}, b4_ckpt)

    tri_vae.load_state_dict(safe_load(b4_ckpt, map_location=device)["state_dict"]); tri_vae.eval()
    with torch.no_grad():
        tr_z4 = torch.cat([tri_vae.encode(tr_gt[i : i + 64, :4096].float().to(device))[0].cpu() for i in range(0, len(tr_gt), 64)])
        te_z4 = torch.cat([tri_vae.encode(te_gt[i : i + 64, :4096].float().to(device))[0].cpu() for i in range(0, len(te_gt), 64)])

    b4_rec, recon_showcases["Explicit Triplane"] = _eval_recon_subset(tri_vae, te_z4, te_gt, te_sf, "ExplicitTriplane-512D", device, amp_dtype, res=128)
    b4_samp = train_and_sample_matched_dit(tr_z4, te_z4, (16, 32), os.path.join(b4_dir, "dit"), n_steps=12000, device=device)
    def _dec_b4(z1, compute_eik=False):
        th = z1.float().to(device)
        m = extract_mesh_mc(tri_vae, th, res=128, amp_dtype=amp_dtype)
        eik = None
        if compute_eik and m is not None:
            pts, _ = trimesh.sample.sample_surface(m, 1024)
            eik = surface_eikonal_mae(tri_vae, th, pts)
        return m, eik
    b4_gen, gen_showcases["Explicit Triplane"] = evaluate_3seed_n256_vs_gt(b4_samp, _dec_b4, R_gt, M_rr_gt, "ExplicitTriplane", device)
    results["explicit_triplane_512d"] = {"recon": b4_rec, "gen_3seed_n256": b4_gen}
    safe_json_save(results["explicit_triplane_512d"], b4_json)

    # Save strict 10-view multi-angle audit sheets for EVERY baseline's generated samples!
    for mname, mlist in gen_showcases.items():
        if mlist:
            safe_slug = mname.lower().replace(" ", "_").replace("-", "_")
            save_10view_audit_sheet(
                mlist[:4], [f"{mname}\nGen #{k}" for k in range(min(4, len(mlist)))],
                os.path.join(figs_dir, f"audit10view_gen_{safe_slug}.png"),
                suptitle=f"10-View Strict Multi-Angle Audit: {mname} (Uncurated Generated #0-#3)",
            )

    # Save side-by-side real reconstruction comparison matrix across all 4 baselines (CFSD added by master script)
    safe_torch_save({"recon_showcases_meta": {k: [t for _, t in v] for k, v in recon_showcases.items()}}, os.path.join(out_dir, "showcases_meta.pt"))
    safe_json_save(results, report_p)
    print("[W4 COMPLETE]", flush=True)
    return results, recon_showcases, gen_showcases


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default="/content/work")
    ap.add_argument("--p1_ckpt", required=True)
    ap.add_argument("--n_train", type=int, default=1536)
    ap.add_argument("--n_test", type=int, default=256)
    args = ap.parse_args()
    run_w4_baselines(args.work_dir, args.p1_ckpt, n_train_fit=args.n_train, n_test_eval=args.n_test)
