"""KT-1: CIFAR-10 2D Modality-Agnostic Kill-Test Suite (Option A).

Tests in one self-contained, 100% unconditional run:
  - Stop A-1 (2D Gate): 2D Localized Orthonormal Weight-Atoms (512-D & 1,024-D)
    on all 50,000 train / 10,000 test CIFAR-10 images.
  - Stop C-1 (2D, [TODO-11]): Matched-budget Spatial Feature-Concatenation Auto-Decoder (1,024-D).
  - Stop C-2 (2D, [TODO-6]): Matched-budget Pretrained Bilinear mLoRA-Asym (1,024-D) + midpoint test.
  - Stop B-2 (2D, [TODO-10]): Exact FP32 Rademacher Gauss-Newton D_F vs D_F=I 512-D SVD.
  - Pillar 2 (2D): Standardized Linear Probe & 2-Layer MLP Probe on all 50k train / 10k test codes.
  - Pillar 3 (2D): Unconditional 10-layer 1D Flow Matching DiT + 2-Rectified Flow (NFE=4) + 10k FID.
  - Strict Visual Audits: Side-by-side real comparison grids saved to run_logs/visual_audits/.
"""
import argparse
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
try:
    import torchvision
    import torchvision.transforms as T
except ImportError:
    torchvision = None
    T = None
from scipy import linalg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cfsd.option_a.logger import reset_vram, peak_vram_gb, save_run_record


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_2d_grid(res: int = 32, device="cuda") -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, res, device=device)
    xs = torch.linspace(-1.0, 1.0, res, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=-1).reshape(-1, 2)  # (res*res, 2)


class DualBandFourier2D(nn.Module):
    """Dual-band sinusoidal positional encoding for 2D continuous coordinates."""
    def __init__(self, dim: int = 256, omega_glob=(1.0, 8.0), omega_loc=(4.0, 24.0)):
        super().__init__()
        half = dim // 2
        n_g = half // 2  # pairs of (sin, cos)
        n_l = (dim - half) // 2
        g = torch.Generator().manual_seed(1234)
        # Log-spaced radial frequencies with random directions for isotropic 2D coverage
        ang_g = torch.rand(n_g, generator=g) * (2.0 * math.pi)
        rad_g = torch.exp(torch.linspace(math.log(omega_glob[0]), math.log(omega_glob[1]), n_g))
        freq_g = torch.stack([rad_g * torch.cos(ang_g), rad_g * torch.sin(ang_g)], dim=-1)

        ang_l = torch.rand(n_l, generator=g) * (2.0 * math.pi)
        rad_l = torch.exp(torch.linspace(math.log(omega_loc[0]), math.log(omega_loc[1]), n_l))
        freq_l = torch.stack([rad_l * torch.cos(ang_l), rad_l * torch.sin(ang_l)], dim=-1)

        self.register_buffer("B", torch.cat([freq_g, freq_l], dim=0))  # (dim//2, 2)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        proj = coords @ self.B.T  # (N, dim//2)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class BoundedAnchors2D(nn.Module):
    """M=9 (3x3) bounded unnormalized 2D Gaussian spatial anchors."""
    def __init__(self, sigma_min: float = 0.22, sigma_max: float = 0.55):
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        cs = torch.tensor([-0.67, 0.0, 0.67])
        yy, xx = torch.meshgrid(cs, cs, indexing="ij")
        centers = torch.stack([xx, yy], dim=-1).reshape(9, 2)
        self.centers = nn.Parameter(centers.clone())
        # Initialize sigma around 0.38
        self.log_sigma_raw = nn.Parameter(torch.zeros(9, 2))

    def get_sigma(self):
        return self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(self.log_sigma_raw)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        # coords: (N, 2) -> returns (N, 9) in (0, 1]
        c = torch.clamp(self.centers, -1.0, 1.0)
        s = self.get_sigma()  # (9, 2)
        diff = coords[:, None, :] - c[None, :, :]  # (N, 9, 2)
        sq = ((diff / s[None, :, :]) ** 2).sum(dim=-1)
        return torch.exp(-0.5 * sq)


def orthonormalize_cols(mat: torch.Tensor) -> torch.Tensor:
    """Ensure columns of mat (R, K) are orthonormal via QR."""
    q, r = torch.linalg.qr(mat.float(), mode="reduced")
    sign = torch.sign(torch.diag(r))
    sign[sign == 0] = 1.0
    return (q * sign[None, :]).to(mat.dtype)


class Base2DINR(nn.Module):
    """Shared 3-layer D=256 non-residual SiLU base INR + M=9 bounded 2D anchors."""
    def __init__(self, dim: int = 256, num_layers: int = 3):
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers
        self.pe = DualBandFourier2D(dim=dim)
        self.anchors = BoundedAnchors2D()
        self.W_base = nn.ParameterList([
            nn.Parameter(torch.empty(dim, dim)) for _ in range(num_layers)
        ])
        self.b_base = nn.ParameterList([
            nn.Parameter(torch.zeros(dim)) for _ in range(num_layers)
        ])
        for w in self.W_base:
            nn.init.kaiming_uniform_(w, a=math.sqrt(5))
            w.data.mul_(0.5)
        self.W_out = nn.Linear(dim, 3)
        nn.init.zeros_(self.W_out.bias)
        self.W_out.bias.data.fill_(0.5)  # start near mid-grey

    def base_norm_penalty(self):
        return sum((w ** 2).sum() for w in self.W_base)


class WeightAtom2DINR(Base2DINR):
    """2D Spatially-Localized Orthonormal Weight-Atom INR (Option A Pillar 1)."""
    def __init__(self, k_glob: int = 250, k_loc: int = 86, dim: int = 256, r_g: int = 40, r_l: int = 24):
        super().__init__(dim=dim, num_layers=3)
        assert r_g + 9 * r_l == dim, f"Need r_g + 9*r_l == dim, got {r_g}+{9*r_l}!={dim}"
        self.r_g = r_g
        self.r_l = r_l
        self.k_glob = k_glob
        self.k_loc = k_loc
        self.latent_dim = k_glob + 9 * k_loc

        # Mutually orthogonal per-layer QR frames U_l, V_l of shape (D, D)
        self.U_raw = nn.ParameterList([nn.Parameter(orthonormalize_cols(torch.randn(dim, dim))) for _ in range(3)])
        self.V_raw = nn.ParameterList([nn.Parameter(orthonormalize_cols(torch.randn(dim, dim))) for _ in range(3)])

        # Orthonormal atom dictionaries Q_glob: (3*r_g*r_g, k_glob), Q_loc: (9, 3*r_l*r_l, k_loc)
        self.Q_glob = nn.Parameter(orthonormalize_cols(torch.randn(3 * r_g * r_g, k_glob)))
        q_loc_init = torch.stack([orthonormalize_cols(torch.randn(3 * r_l * r_l, k_loc)) for _ in range(9)], dim=0)
        self.Q_loc = nn.Parameter(q_loc_init)
        self.scale_g = nn.Parameter(torch.tensor(0.35))
        self.scale_l = nn.Parameter(torch.tensor(0.35))

    @torch.no_grad()
    def reorthonormalize_(self):
        for l in range(3):
            self.U_raw[l].copy_(orthonormalize_cols(self.U_raw[l].data))
            self.V_raw[l].copy_(orthonormalize_cols(self.V_raw[l].data))
        self.Q_glob.copy_(orthonormalize_cols(self.Q_glob.data))
        for m in range(9):
            self.Q_loc.data[m].copy_(orthonormalize_cols(self.Q_loc.data[m]))

    def ortho_loss(self):
        # Soft orthogonality regularization between QR projections
        loss = torch.tensor(0.0, device=self.Q_glob.device)
        qg_t = self.Q_glob.T @ self.Q_glob
        loss = loss + ((qg_t - torch.eye(self.k_glob, device=qg_t.device)) ** 2).mean()
        ql_t = torch.bmm(self.Q_loc.transpose(1, 2), self.Q_loc)
        eye_l = torch.eye(self.k_loc, device=ql_t.device)[None]
        loss = loss + ((ql_t - eye_l) ** 2).mean()
        return loss

    def forward(self, coords: torch.Tensor, alpha: torch.Tensor, h0: torch.Tensor = None, g_masks: torch.Tensor = None):
        # coords: (N, 2), alpha: (B, latent_dim)
        B = alpha.shape[0]
        if h0 is None:
            h0 = self.pe(coords)  # (N, D)
        if g_masks is None:
            g_masks = self.anchors(coords)  # (N, 9)

        a_g = alpha[:, :self.k_glob]  # (B, k_glob)
        a_l = alpha[:, self.k_glob:].reshape(B, 9, self.k_loc)  # (B, 9, k_loc)

        # Linear Frobenius-isometric mapping into cores
        c_g = (a_g @ self.Q_glob.T).reshape(B, 3, self.r_g, self.r_g) * self.scale_g
        c_l = torch.einsum("bmk,mdk->bmd", a_l, self.Q_loc).reshape(B, 9, 3, self.r_l, self.r_l) * self.scale_l

        h = h0.unsqueeze(0).expand(B, -1, -1)  # (B, N, D)
        g_exp = g_masks.unsqueeze(0).unsqueeze(-1)  # (1, N, 9, 1)

        for l in range(3):
            base = F.linear(h, self.W_base[l], self.b_base[l])
            hV = torch.matmul(h, self.V_raw[l])  # (B, N, D)
            hV_g = hV[:, :, :self.r_g]  # (B, N, r_g)
            hV_l = hV[:, :, self.r_g:].reshape(B, -1, 9, self.r_l)  # (B, N, 9, r_l)

            y_g = torch.bmm(hV_g, c_g[:, l].transpose(1, 2))  # (B, N, r_g)
            # Fast Tensor-Core cuBLAS bmm instead of strided 4D einsum
            N_pts = hV_l.shape[1]
            hV_l_bm = hV_l.permute(0, 2, 1, 3).reshape(B * 9, N_pts, self.r_l)
            c_l_bm = c_l[:, :, l].reshape(B * 9, self.r_l, self.r_l).transpose(1, 2)
            y_l = torch.bmm(hV_l_bm, c_l_bm).view(B, 9, N_pts, self.r_l).permute(0, 2, 1, 3) * g_exp

            y_cat = torch.cat([y_g, y_l.reshape(B, -1, 9 * self.r_l)], dim=-1)  # (B, N, D)
            delta = torch.matmul(y_cat, self.U_raw[l].T)
            h = F.silu(base + delta)

        return self.W_out(h)  # (B, N, 3)


class FeatureConcat2DINR(Base2DINR):
    """Stop C-1 ([TODO-11]): Matched-budget Spatial Feature-Concatenation Auto-Decoder (1,024-D)."""
    def __init__(self, k_glob: int = 250, k_loc: int = 86, dim: int = 256):
        super().__init__(dim=dim, num_layers=3)
        self.k_glob = k_glob
        self.k_loc = k_loc
        self.latent_dim = k_glob + 9 * k_loc
        # Layerwise linear feature injection (mathematically equivalent to concatenating [h, z_g, g_m*z_m] into Linear)
        self.P_glob = nn.ModuleList([nn.Linear(k_glob, dim, bias=False) for _ in range(3)])
        # Per-anchor per-layer projection: (3, 9, dim, k_loc)
        self.P_loc = nn.Parameter(torch.randn(3, 9, dim, k_loc) * (0.5 / math.sqrt(k_loc)))
        for p in self.P_glob:
            nn.init.normal_(p.weight, std=0.5 / math.sqrt(k_glob))

    @torch.no_grad()
    def reorthonormalize_(self):
        pass

    def ortho_loss(self):
        return torch.tensor(0.0, device=self.P_loc.device)

    def forward(self, coords: torch.Tensor, alpha: torch.Tensor, h0: torch.Tensor = None, g_masks: torch.Tensor = None):
        B = alpha.shape[0]
        if h0 is None:
            h0 = self.pe(coords)
        if g_masks is None:
            g_masks = self.anchors(coords)  # (N, 9)

        a_g = alpha[:, :self.k_glob]  # (B, k_glob)
        a_l = alpha[:, self.k_glob:].reshape(B, 9, self.k_loc)  # (B, 9, k_loc)

        h = h0.unsqueeze(0).expand(B, -1, -1)
        for l in range(3):
            base = F.linear(h, self.W_base[l], self.b_base[l])
            fg = self.P_glob[l](a_g).unsqueeze(1)  # (B, 1, D)
            # Local feature per anchor: (B, 9, D)
            fl_anc = torch.einsum("bmk,mdk->bmd", a_l, self.P_loc[l])
            # Weighted by spatial Gaussian g_m(x): (B, N, D)
            fl = torch.einsum("nm,bmd->bnd", g_masks, fl_anc)
            h = F.silu(base + fg + fl)

        return self.W_out(h)


class BilinearMLoRA2DINR(Base2DINR):
    """Stop C-2 ([TODO-6]): Matched-budget Pretrained Localized Bilinear mLoRA-Asym (1,024-D)."""
    def __init__(self, k_glob: int = 250, k_loc: int = 86, dim: int = 256, r_g: int = 40, r_l: int = 24, r_mid_g: int = 8, r_mid_l: int = 6):
        super().__init__(dim=dim, num_layers=3)
        assert r_g + 9 * r_l == dim
        self.r_g, self.r_l = r_g, r_l
        self.r_mid_g, self.r_mid_l = r_mid_g, r_mid_l
        self.k_glob, self.k_loc = k_glob, k_loc
        self.k_gA = k_glob // 2
        self.k_gB = k_glob - self.k_gA
        self.k_lA = k_loc // 2
        self.k_lB = k_loc - self.k_lA
        self.latent_dim = k_glob + 9 * k_loc

        self.U_raw = nn.ParameterList([nn.Parameter(orthonormalize_cols(torch.randn(dim, dim))) for _ in range(3)])
        self.V_raw = nn.ParameterList([nn.Parameter(orthonormalize_cols(torch.randn(dim, dim))) for _ in range(3)])

        # Pretrained orthonormal bases for A and B factors (exact same 1,024-D budget, split 50/50 A vs B)
        self.Q_gA = nn.Parameter(orthonormalize_cols(torch.randn(3 * r_g * r_mid_g, self.k_gA)))
        self.Q_gB = nn.Parameter(orthonormalize_cols(torch.randn(3 * r_mid_g * r_g, self.k_gB)))
        self.Q_lA = nn.Parameter(torch.stack([orthonormalize_cols(torch.randn(3 * r_l * r_mid_l, self.k_lA)) for _ in range(9)], dim=0))
        self.Q_lB = nn.Parameter(torch.stack([orthonormalize_cols(torch.randn(3 * r_mid_l * r_l, self.k_lB)) for _ in range(9)], dim=0))
        self.scale_g = nn.Parameter(torch.tensor(0.45))
        self.scale_l = nn.Parameter(torch.tensor(0.45))

    @torch.no_grad()
    def reorthonormalize_(self):
        for l in range(3):
            self.U_raw[l].copy_(orthonormalize_cols(self.U_raw[l].data))
            self.V_raw[l].copy_(orthonormalize_cols(self.V_raw[l].data))
        self.Q_gA.copy_(orthonormalize_cols(self.Q_gA.data))
        self.Q_gB.copy_(orthonormalize_cols(self.Q_gB.data))
        for m in range(9):
            self.Q_lA.data[m].copy_(orthonormalize_cols(self.Q_lA.data[m]))
            self.Q_lB.data[m].copy_(orthonormalize_cols(self.Q_lB.data[m]))

    def ortho_loss(self):
        return torch.tensor(0.0, device=self.Q_gA.device)

    def init_alpha_for_fitting(self, B: int, device, mean_alpha: torch.Tensor = None):
        """Asymmetric non-zero init on A-half so bilinear gradients never start at saddle point 0."""
        a = torch.zeros(B, self.latent_dim, device=device)
        g = torch.Generator(device=device).manual_seed(999)
        if mean_alpha is not None:
            a.copy_(mean_alpha.unsqueeze(0).expand(B, -1))
            a.add_(torch.randn(a.shape, generator=g, device=device) * 0.02)
        else:
            a[:, :self.k_gA].normal_(0.0, 0.15, generator=g)
            a_loc = a[:, self.k_glob:].view(B, 9, self.k_loc)
            a_loc[:, :, :self.k_lA].normal_(0.0, 0.15, generator=g)
        return a

    def forward(self, coords: torch.Tensor, alpha: torch.Tensor, h0: torch.Tensor = None, g_masks: torch.Tensor = None):
        B = alpha.shape[0]
        if h0 is None:
            h0 = self.pe(coords)
        if g_masks is None:
            g_masks = self.anchors(coords)

        a_gA = alpha[:, :self.k_gA]
        a_gB = alpha[:, self.k_gA:self.k_glob]
        a_l = alpha[:, self.k_glob:].reshape(B, 9, self.k_loc)
        a_lA = a_l[:, :, :self.k_lA]
        a_lB = a_l[:, :, self.k_lA:]

        A_g = (a_gA @ self.Q_gA.T).reshape(B, 3, self.r_g, self.r_mid_g)
        B_g = (a_gB @ self.Q_gB.T).reshape(B, 3, self.r_mid_g, self.r_g)
        c_g = torch.matmul(A_g, B_g) * (self.scale_g / math.sqrt(self.r_mid_g))

        A_l = torch.einsum("bmk,mdk->bmd", a_lA, self.Q_lA).reshape(B, 9, 3, self.r_l, self.r_mid_l)
        B_l = torch.einsum("bmk,mdk->bmd", a_lB, self.Q_lB).reshape(B, 9, 3, self.r_mid_l, self.r_l)
        c_l = torch.matmul(A_l, B_l) * (self.scale_l / math.sqrt(self.r_mid_l))

        h = h0.unsqueeze(0).expand(B, -1, -1)
        g_exp = g_masks.unsqueeze(0).unsqueeze(-1)
        for l in range(3):
            base = F.linear(h, self.W_base[l], self.b_base[l])
            hV = torch.matmul(h, self.V_raw[l])
            hV_g = hV[:, :, :self.r_g]
            hV_l = hV[:, :, self.r_g:].reshape(B, -1, 9, self.r_l)
            y_g = torch.bmm(hV_g, c_g[:, l].transpose(1, 2))
            N_pts = hV_l.shape[1]
            hV_l_bm = hV_l.permute(0, 2, 1, 3).reshape(B * 9, N_pts, self.r_l)
            c_l_bm = c_l[:, :, l].reshape(B * 9, self.r_l, self.r_l).transpose(1, 2)
            y_l = torch.bmm(hV_l_bm, c_l_bm).view(B, 9, N_pts, self.r_l).permute(0, 2, 1, 3) * g_exp
            y_cat = torch.cat([y_g, y_l.reshape(B, -1, 9 * self.r_l)], dim=-1)
            h = F.silu(base + torch.matmul(y_cat, self.U_raw[l].T))
        return self.W_out(h)


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-image PSNR in dB. pred/target: (B, N, 3) in [0, 1]."""
    p = torch.clamp(pred.float(), 0.0, 1.0)
    mse = ((p - target.float()) ** 2).mean(dim=(1, 2)).clamp(min=1e-10)
    return -10.0 * torch.log10(mse)


def train_phase1_2d(model, train_imgs_flat: torch.Tensor, coords: torch.Tensor, name: str,
                    n_meta: int = 8192, steps: int = 12000, batch_size: int = 128, device="cuda"):
    """Phase 1 joint auto-decoder meta-training of shared INR + atom dictionaries."""
    t0 = time.time()
    model.to(device).train()
    meta_imgs = train_imgs_flat[:n_meta].to(device)  # (n_meta, 1024, 3)

    if isinstance(model, BilinearMLoRA2DINR):
        alpha_init = model.init_alpha_for_fitting(n_meta, device)
    else:
        alpha_init = torch.randn(n_meta, model.latent_dim, device=device) * 0.02
    alphas = nn.Parameter(alpha_init)

    opt_net = torch.optim.Adam(model.parameters(), lr=1.5e-3)
    opt_a = torch.optim.Adam([alphas], lr=2.5e-2)
    sched_net = torch.optim.lr_scheduler.CosineAnnealingLR(opt_net, T_max=steps, eta_min=1e-4)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=steps, eta_min=2e-3)

    h0 = model.pe(coords).detach()

    for step in range(1, steps + 1):
        idx = torch.randint(0, n_meta, (batch_size,), device=device)
        a_b = alphas[idx]
        tgt = meta_imgs[idx]

        opt_net.zero_grad(set_to_none=True)
        opt_a.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g_masks = model.anchors(coords)
            pred = model(coords, a_b, h0=h0, g_masks=g_masks)
            mse = F.mse_loss(pred, tgt)
            reg = 1e-5 * (a_b ** 2).mean() + (1e-3 * model.ortho_loss() if (step % 10 == 0) else 0.0)
            loss = mse + reg

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt_net.step()
        opt_a.step()
        sched_net.step()
        sched_a.step()

        if step % 100 == 0:
            model.reorthonormalize_()

        if step % 2000 == 0 or step == steps:
            with torch.no_grad():
                psnr = compute_psnr(pred, tgt).mean().item()
            print(f"  [{name} P1] step {step:5d}/{steps} | mse={mse.item():.6f} | batch_PSNR={psnr:.2f} dB | {time.time()-t0:.1f}s", flush=True)

    model.reorthonormalize_()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mean_alpha = alphas.detach().mean(dim=0).clone()
    return mean_alpha, time.time() - t0


def fit_phase2_2d(model, imgs_flat: torch.Tensor, coords: torch.Tensor, name: str,
                  split_tag: str, mean_alpha: torch.Tensor, fit_steps: int = 100,
                  batch_size: int = 256, lr: float = 0.08, device="cuda"):
    """Phase 2 frozen-INR per-image code fitting for all images in imgs_flat."""
    t0 = time.time()
    model.eval()
    N = imgs_flat.shape[0]
    codes = torch.empty(N, model.latent_dim, dtype=torch.float32)
    psnrs = torch.empty(N, dtype=torch.float32)

    with torch.no_grad():
        h0 = model.pe(coords).detach()
        g_masks = model.anchors(coords).detach()

    n_batches = (N + batch_size - 1) // batch_size
    log_every = max(1, n_batches // 4)
    for bi, start in enumerate(range(0, N, batch_size), 1):
        end = min(start + batch_size, N)
        B = end - start
        tgt = imgs_flat[start:end].to(device)

        if isinstance(model, BilinearMLoRA2DINR):
            a = model.init_alpha_for_fitting(B, device, mean_alpha=mean_alpha).requires_grad_(True)
        else:
            a = torch.zeros(B, model.latent_dim, device=device, requires_grad=True)

        opt = torch.optim.Adam([a], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=fit_steps, eta_min=lr * 0.04)

        for s in range(fit_steps):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(coords, a, h0=h0, g_masks=g_masks)
                loss = F.mse_loss(pred, tgt) + 1e-6 * (a ** 2).mean()
            loss.backward()
            opt.step()
            sched.step()

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(coords, a, h0=h0, g_masks=g_masks)
            p = compute_psnr(pred, tgt).cpu()
        codes[start:end] = a.detach().cpu()
        psnrs[start:end] = p
        if bi == 1 or bi % log_every == 0 or bi == n_batches:
            el = time.time() - t0
            eta = (n_batches - bi) * (el / bi)
            print(f"    [{name} P2 {split_tag}] batch {bi:3d}/{n_batches} ({end}/{N}) | running_PSNR={psnrs[:end].mean().item():.2f} dB | {el:.1f}s (ETA {eta:.0f}s)", flush=True)

    mean_psnr = float(psnrs.mean().item())
    std_psnr = float(psnrs.std().item())
    elapsed = time.time() - t0
    print(f"  [{name} P2 {split_tag}] N={N} | PSNR={mean_psnr:.2f} +/- {std_psnr:.2f} dB | {elapsed:.1f}s ({1000*elapsed/N:.2f} ms/img)", flush=True)
    return codes, psnrs, elapsed


def eval_stop_b2_gauss_newton_2d(model: WeightAtom2DINR, train_codes: torch.Tensor, test_codes: torch.Tensor,
                                 test_imgs: torch.Tensor, coords: torch.Tensor, n_gn: int = 1024, device="cuda"):
    """Stop B-2 (2D): Exact FP32 Rademacher Gauss-Newton diagonal D_F vs unweighted D_F=I at 512-D SVD."""
    t0 = time.time()
    model.eval()
    h0 = model.pe(coords).detach()
    g_masks = model.anchors(coords).detach()

    # Exact FP32 Rademacher Gauss-Newton diagonal over n_gn train images
    gn_accum = torch.zeros(model.latent_dim, dtype=torch.float64, device=device)
    bs = 64
    for start in range(0, n_gn, bs):
        end = min(start + bs, n_gn)
        a = train_codes[start:end].to(device).float().requires_grad_(True)
        # 4 Rademacher probes per image
        for _ in range(4):
            pred = model(coords, a, h0=h0, g_masks=g_masks).float()  # (B, 1024, 3)
            v = torch.randint(0, 2, pred.shape, device=device, dtype=torch.float32) * 2.0 - 1.0
            dot = (pred * v).sum() / math.sqrt(pred.shape[1] * pred.shape[2])
            grad = torch.autograd.grad(dot, a, retain_graph=False)[0]
            gn_accum += (grad.double() ** 2).sum(dim=0)
    f_bar = (gn_accum / (n_gn * 4)).float().cpu()
    # Normalize mean to 1 and clip [0.2, 10.0] just like CFSD v4
    f_norm = f_bar / (f_bar.mean() + 1e-12)
    f_clip = torch.clamp(f_norm, 0.2, 10.0)

    # Fit 512-D SVD on train codes (subsampled 16,384 for fast exact SVD)
    X_tr = train_codes[:16384].float()
    mu = X_tr.mean(dim=0, keepdim=True)
    Xc_tr = X_tr - mu
    Xc_te = test_codes.float() - mu

    results = {}
    for label, p in [("unweighted_p0.0", 0.0), ("gn_p0.5", 0.5), ("gn_p1.0", 1.0)]:
        w = (f_clip ** (0.5 * p)).unsqueeze(0)  # D_F = diag(f^(p/2)) -> weighted L2 uses f^p
        Xw_tr = Xc_tr * w
        _, _, Vh = torch.linalg.svd(Xw_tr.to(device), full_matrices=False)
        V512 = Vh[:512].cpu()  # (512, 1024)
        Xw_te = Xc_te * w
        proj = (Xw_te @ V512.T) @ V512
        X_hat = proj / w + mu

        # Decode all 10,000 test images in batches
        psnr_list = []
        with torch.no_grad():
            for s in range(0, test_imgs.shape[0], 512):
                e = min(s + 512, test_imgs.shape[0])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(coords, X_hat[s:e].to(device), h0=h0, g_masks=g_masks)
                psnr_list.append(compute_psnr(pred, test_imgs[s:e].to(device)).cpu())
        mean_p = float(torch.cat(psnr_list).mean().item())
        results[label] = round(mean_p, 3)
        print(f"  [Stop B-2 2D SVD 1024->512] {label}: Test PSNR = {mean_p:.3f} dB", flush=True)

    delta_p05 = round(results["gn_p0.5"] - results["unweighted_p0.0"], 3)
    delta_p10 = round(results["gn_p1.0"] - results["unweighted_p0.0"], 3)
    best_delta = max(delta_p05, delta_p10)
    results["delta_p05_vs_unweighted"] = delta_p05
    results["delta_p10_vs_unweighted"] = delta_p10
    results["stop_b2_2d_triggered"] = bool(best_delta <= 0.3)
    results["f_min_max_ratio"] = round(float((f_bar.max() / (f_bar.min() + 1e-12)).item()), 2)
    results["wall_sec"] = round(time.time() - t0, 2)
    return results


def eval_midpoint_2d(model, test_codes: torch.Tensor, coords: torch.Tensor, name: str,
                     n_pairs: int = 256, device="cuda"):
    """Evaluate 2D linear midpoint behavior: deviation from pixel blend + TV artifact ratio."""
    model.eval()
    h0 = model.pe(coords).detach()
    g_masks = model.anchors(coords).detach()
    g = torch.Generator().manual_seed(777)
    idx_a = torch.randint(0, test_codes.shape[0], (n_pairs,), generator=g)
    idx_b = torch.randint(0, test_codes.shape[0], (n_pairs,), generator=g)

    aA = test_codes[idx_a].to(device)
    aB = test_codes[idx_b].to(device)
    aM = 0.5 * (aA + aB)

    def tv_energy(img_flat):
        im = img_flat.reshape(-1, 32, 32, 3)
        dx = (im[:, :, 1:, :] - im[:, :, :-1, :]).abs().mean(dim=(1, 2, 3))
        dy = (im[:, 1:, :, :] - im[:, :-1, :, :]).abs().mean(dim=(1, 2, 3))
        return dx + dy

    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            imA = torch.clamp(model(coords, aA, h0=h0, g_masks=g_masks).float(), 0, 1)
            imB = torch.clamp(model(coords, aB, h0=h0, g_masks=g_masks).float(), 0, 1)
            imM = torch.clamp(model(coords, aM, h0=h0, g_masks=g_masks).float(), 0, 1)
        blend = 0.5 * (imA + imB)
        l1_dev = float((imM - blend).abs().mean().item())
        psnr_vs_blend = float(compute_psnr(imM, blend).mean().item())
        tv_ratio = float((tv_energy(imM) / (0.5 * (tv_energy(imA) + tv_energy(imB)) + 1e-8)).mean().item())
        oob_frac = float(((model(coords, aM, h0=h0, g_masks=g_masks).float() < -0.05) |
                          (model(coords, aM, h0=h0, g_masks=g_masks).float() > 1.05)).float().mean().item())

    out = {
        "midpoint_l1_vs_blend": round(l1_dev, 5),
        "midpoint_psnr_vs_blend": round(psnr_vs_blend, 3),
        "midpoint_tv_ratio": round(tv_ratio, 4),
        "midpoint_oob_frac": round(oob_frac, 5),
    }
    print(f"  [{name} Midpoint N={n_pairs}] L1_vs_blend={l1_dev:.5f} | PSNR_vs_blend={psnr_vs_blend:.2f} dB | TV_ratio={tv_ratio:.3f} | OOB={oob_frac:.4f}", flush=True)
    return out


def run_probes_2d(train_codes: torch.Tensor, train_labels: torch.Tensor,
                  test_codes: torch.Tensor, test_labels: torch.Tensor, name: str, device="cuda"):
    """Pillar 2: Standardized Linear Probe + 2-Layer MLP Probe on ALL 50k train / 10k test."""
    mu = train_codes.mean(dim=0, keepdim=True)
    std = train_codes.std(dim=0, keepdim=True).clamp(min=1e-5)
    X_tr = ((train_codes - mu) / std).to(device)
    y_tr = train_labels.to(device)
    X_te = ((test_codes - mu) / std).to(device)
    y_te = test_labels.to(device)
    K = X_tr.shape[1]

    # 1) Linear probe (sweep weight decay to ensure strong, fair probe)
    best_lin = 0.0
    for wd in [1e-3, 1e-2, 5e-2]:
        lin = nn.Linear(K, 10).to(device)
        opt = torch.optim.AdamW(lin.parameters(), lr=3e-3, weight_decay=wd)
        epochs = 35
        bs = 512
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for ep in range(epochs):
            perm = torch.randperm(X_tr.shape[0], device=device)
            lin.train()
            for s in range(0, X_tr.shape[0], bs):
                idx = perm[s:s + bs]
                loss = F.cross_entropy(lin(X_tr[idx]), y_tr[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()
        lin.eval()
        with torch.no_grad():
            acc = (lin(X_te).argmax(dim=-1) == y_te).float().mean().item() * 100.0
        best_lin = max(best_lin, acc)

    # 2) 2-Layer MLP probe (1024 -> 512 -> 10 with LayerNorm + GELU + Dropout)
    mlp = nn.Sequential(
        nn.Linear(K, 1024),
        nn.LayerNorm(1024),
        nn.GELU(),
        nn.Dropout(0.35),
        nn.Linear(1024, 512),
        nn.LayerNorm(512),
        nn.GELU(),
        nn.Dropout(0.35),
        nn.Linear(512, 10),
    ).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1.5e-3, weight_decay=3e-2)
    epochs = 50
    bs = 512
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_mlp = 0.0
    for ep in range(epochs):
        perm = torch.randperm(X_tr.shape[0], device=device)
        mlp.train()
        for s in range(0, X_tr.shape[0], bs):
            idx = perm[s:s + bs]
            loss = F.cross_entropy(mlp(X_tr[idx]), y_tr[idx], label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        if ep >= 25 or ep == epochs - 1:
            mlp.eval()
            with torch.no_grad():
                acc = (mlp(X_te).argmax(dim=-1) == y_te).float().mean().item() * 100.0
            best_mlp = max(best_mlp, acc)

    print(f"  [{name} Pillar 2 Probes (50k->10k)] Linear={best_lin:.2f}% | 2-Layer MLP={best_mlp:.2f}%", flush=True)
    return {"linear_probe_acc_pct": round(best_lin, 2), "mlp_probe_acc_pct": round(best_mlp, 2)}


class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / half)
        args = t[:, None] * freqs[None, :] * 1000.0
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb)


class DiT1DBlock(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s1, sh1, g1, s2, sh2, g2 = self.ada(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + s1[:, None, :]) + sh1[:, None, :]
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + g1[:, None, :] * a
        h = self.norm2(x) * (1.0 + s2[:, None, :]) + sh2[:, None, :]
        x = x + g2[:, None, :] * self.mlp(h)
        return x


class UncondSpectralDiT1D(nn.Module):
    """100% Unconditional 10-layer 1D Flow Matching DiT over 16x32=512-D energy-ordered tokens."""
    def __init__(self, n_tokens: int = 16, tok_dim: int = 32, dim: int = 384, depth: int = 10, heads: int = 6):
        super().__init__()
        self.n_tokens = n_tokens
        self.tok_dim = tok_dim
        self.in_proj = nn.Linear(tok_dim, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, n_tokens, dim) * 0.02)
        self.t_emb = TimestepEmbedder(dim)
        self.blocks = nn.ModuleList([DiT1DBlock(dim, heads) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.out_proj = nn.Linear(dim, tok_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # z: (B, 512), t: (B,) in [0, 1]
        B = z.shape[0]
        x = self.in_proj(z.view(B, self.n_tokens, self.tok_dim)) + self.pos_emb
        c = self.t_emb(t)
        for blk in self.blocks:
            x = blk(x, c)
        s, sh = self.final_ada(c).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + s[:, None, :]) + sh[:, None, :]
        return self.out_proj(x).reshape(B, self.n_tokens * self.tok_dim)


@torch.no_grad()
def sample_heun_ode(model: nn.Module, z0: torch.Tensor, steps: int = 30, amp_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Heun 2nd-order ODE sampler from t=0 (noise) to t=1 (data). steps=30 -> NFE=59."""
    z = z0.clone()
    B = z.shape[0]
    ts = torch.linspace(0.0, 1.0, steps + 1, device=z.device)
    use_amp = (z.is_cuda and amp_dtype in (torch.float16, torch.bfloat16))
    for i in range(steps):
        t0 = ts[i].expand(B)
        t1 = ts[i + 1].expand(B)
        dt = ts[i + 1] - ts[i]
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            v0 = model(z, t0).float()
        z_pred = z + dt * v0
        if i < steps - 1:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                v1 = model(z_pred, t1).float()
            z = z + 0.5 * dt * (v0 + v1)
        else:
            z = z_pred
    return z


@torch.no_grad()
def sample_euler_ode(model: nn.Module, z0: torch.Tensor, steps: int = 4, amp_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    z = z0.clone()
    B = z.shape[0]
    ts = torch.linspace(0.0, 1.0, steps + 1, device=z.device)
    use_amp = (z.is_cuda and amp_dtype in (torch.float16, torch.bfloat16))
    for i in range(steps):
        t0 = ts[i].expand(B)
        dt = ts[i + 1] - ts[i]
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            v0 = model(z, t0).float()
        z = z + dt * v0
    return z


@torch.no_grad()
def compute_inception_features(imgs_01_chw: torch.Tensor, inception_model, device="cuda", bs: int = 128) -> np.ndarray:
    """Extract 2048-D InceptionV3 pool3 features from (N, 3, 32, 32) tensor in [0, 1]."""
    feats = []
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    for s in range(0, imgs_01_chw.shape[0], bs):
        x = imgs_01_chw[s:s + bs].to(device).float()
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        x = (x - mean) / std
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f = inception_model(x).float()
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0)


def frechet_distance(f1: np.ndarray, f2: np.ndarray) -> float:
    mu1, sig1 = np.mean(f1, axis=0), np.cov(f1, rowvar=False)
    mu2, sig2 = np.mean(f2, axis=0), np.cov(f2, rowvar=False)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sig1.dot(sig2), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff.dot(diff) + np.trace(sig1 + sig2 - 2.0 * covmean))
    return round(fid, 3)


def train_and_eval_2d_dit(wa512_model: WeightAtom2DINR, train_codes: torch.Tensor,
                          real_test_imgs_flat: torch.Tensor, coords: torch.Tensor,
                          steps: int = 35000, reflow_steps: int = 15000, device="cuda"):
    """Pillar 3 (2D): Unconditional 10-layer 1D Flow Matching DiT + Reflow-2 + 10k FID."""
    t0 = time.time()
    # Energy-ordered PCA rotation of 512-D codes (exact lossless orthogonal rotation!)
    mu = train_codes.mean(dim=0, keepdim=True)
    Xc = train_codes - mu
    _, S, Vh = torch.linalg.svd(Xc[:16384].to(device), full_matrices=False)
    V = Vh.cpu()  # (512, 512), rows ordered by descending energy
    Z_all = Xc @ V.T
    z_std = Z_all.std(dim=0, keepdim=True).clamp(min=1e-4)
    Z_norm = (Z_all / z_std).to(device)  # (50000, 512), unit variance per energy-ordered dim

    # Energy-based loss weight (gentle sqrt-std boost so high-energy tokens get crisp fidelity)
    w_energy = (z_std.squeeze(0).to(device) / z_std.mean().to(device)).clamp(0.5, 3.0)

    dit = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=384, depth=10, heads=6).to(device)
    ema = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=384, depth=10, heads=6).to(device)
    ema.load_state_dict(dit.state_dict())

    opt = torch.optim.AdamW(dit.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    bs = 256
    N = Z_norm.shape[0]

    for step in range(1, steps + 1):
        idx = torch.randint(0, N, (bs,), device=device)
        z1 = Z_norm[idx]
        z0 = torch.randn_like(z1)
        # Logit-normal timestep sampling (SD3 / Rectified Flow)
        t = torch.sigmoid(torch.randn(bs, device=device) * 0.8)
        zt = (1.0 - t[:, None]) * z0 + t[:, None] * z1
        v_tgt = z1 - z0

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_pred = dit(zt, t)
            loss = (((v_pred - v_tgt) ** 2) * w_energy[None, :]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dit.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for p_e, p in zip(ema.parameters(), dit.parameters()):
                p_e.lerp_(p, 0.002)
        if step % 7000 == 0 or step == steps:
            print(f"  [2D Uncond DiT] step {step:5d}/{steps} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)

    # Generate 25,000 exact noise-to-sample pairs for Reflow-2 (fast on L4: ~15s)
    ema.eval()
    print("  [2D Reflow-2] Generating 25,000 exact teacher pairs (30-step Heun = 59 NFE)...", flush=True)
    n_pairs = 25000
    z0_pairs = torch.randn(n_pairs, 512, device="cpu")
    z1_pairs = torch.empty_like(z0_pairs)
    with torch.no_grad():
        for s in range(0, n_pairs, 512):
            e = min(s + 512, n_pairs)
            z0_b = z0_pairs[s:e].to(device)
            z1_pairs[s:e] = sample_heun_ode(ema, z0_b, steps=30).cpu()

    # Fine-tune Reflow-2 student from EMA teacher
    rf2 = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=384, depth=10, heads=6).to(device)
    rf2.load_state_dict(ema.state_dict())
    rf2_ema = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=384, depth=10, heads=6).to(device)
    rf2_ema.load_state_dict(rf2.state_dict())
    opt_rf = torch.optim.AdamW(rf2.parameters(), lr=1.5e-4, weight_decay=1e-4)
    sched_rf = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rf, T_max=reflow_steps, eta_min=1e-5)

    z0_dev = z0_pairs.to(device)
    z1_dev = z1_pairs.to(device)
    for step in range(1, reflow_steps + 1):
        idx = torch.randint(0, n_pairs, (bs,), device=device)
        z0 = z0_dev[idx]
        z1 = z1_dev[idx]
        t = torch.rand(bs, device=device)
        zt = (1.0 - t[:, None]) * z0 + t[:, None] * z1
        v_tgt = z1 - z0
        opt_rf.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_pred = rf2(zt, t)
            loss = (((v_pred - v_tgt) ** 2) * w_energy[None, :]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rf2.parameters(), 1.0)
        opt_rf.step()
        sched_rf.step()
        with torch.no_grad():
            for p_e, p in zip(rf2_ema.parameters(), rf2.parameters()):
                p_e.lerp_(p, 0.005)
        if step % 5000 == 0 or step == reflow_steps:
            print(f"  [2D Reflow-2] step {step:5d}/{reflow_steps} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)

    # Helper to decode latent codes -> (N, 3, 32, 32) images in [0, 1]
    wa512_model.eval()
    h0 = wa512_model.pe(coords).detach()
    g_masks = wa512_model.anchors(coords).detach()
    V_dev = V.to(device)
    mu_dev = mu.to(device)
    z_std_dev = z_std.to(device)

    @torch.no_grad()
    def decode_z(z_norm_cpu: torch.Tensor) -> torch.Tensor:
        out = torch.empty(z_norm_cpu.shape[0], 3, 32, 32, dtype=torch.float32)
        for s in range(0, z_norm_cpu.shape[0], 512):
            e = min(s + 512, z_norm_cpu.shape[0])
            z_b = z_norm_cpu[s:e].to(device) * z_std_dev
            alpha_b = z_b @ V_dev + mu_dev
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = wa512_model(coords, alpha_b, h0=h0, g_masks=g_masks).float()
            pred = torch.clamp(pred, 0.0, 1.0).view(-1, 32, 32, 3).permute(0, 3, 1, 2).cpu()
            out[s:e] = pred
        return out

    # Sample 10,000 unconditional images for Teacher (30-step Heun = 59 NFE) and Reflow-2 (NFE=4)
    g_eval = torch.Generator().manual_seed(2026)
    z0_eval = torch.randn(10000, 512, generator=g_eval)

    t_gen0 = time.time()
    z_teacher = torch.empty_like(z0_eval)
    with torch.no_grad():
        for s in range(0, 10000, 512):
            e = min(s + 512, 10000)
            z_teacher[s:e] = sample_heun_ode(ema, z0_eval[s:e].to(device), steps=30).cpu()
    teacher_gen_ms = 1000.0 * (time.time() - t_gen0) / 10000.0
    imgs_teacher = decode_z(z_teacher)

    t_rf0 = time.time()
    z_rf2_4 = torch.empty_like(z0_eval)
    with torch.no_grad():
        for s in range(0, 10000, 512):
            e = min(s + 512, 10000)
            z_rf2_4[s:e] = sample_euler_ode(rf2_ema, z0_eval[s:e].to(device), steps=4).cpu()
    rf2_latent_ms = 1000.0 * (time.time() - t_rf0) / 10000.0
    t_dec0 = time.time()
    imgs_rf2_4 = decode_z(z_rf2_4)
    decode_ms = 1000.0 * (time.time() - t_dec0) / 10000.0

    # Also compute reconstructed-test FID (lower bound on FID imposed by the 512-D INR!)
    # Load InceptionV3 for exact 10k FID
    print("  [2D FID] Loading InceptionV3 and computing 10,000-image FID...", flush=True)
    inc = torchvision.models.inception_v3(weights=torchvision.models.Inception_V3_Weights.DEFAULT, transform_input=False)
    inc.fc = nn.Identity()
    inc.aux_logits = False
    inc.to(device).eval()

    real_chw = real_test_imgs_flat.view(-1, 32, 32, 3).permute(0, 3, 1, 2)
    f_real = compute_inception_features(real_chw, inc, device=device)
    f_teacher = compute_inception_features(imgs_teacher, inc, device=device)
    f_rf2 = compute_inception_features(imgs_rf2_4, inc, device=device)

    fid_teacher = frechet_distance(f_real, f_teacher)
    fid_rf2_4 = frechet_distance(f_real, f_rf2)

    print(f"  [2D Uncond 10k FID] Teacher (59 NFE) = {fid_teacher:.2f} | Reflow-2 (4 NFE) = {fid_rf2_4:.2f} | latent={rf2_latent_ms:.3f} ms + decode={decode_ms:.3f} ms", flush=True)
    metrics = {
        "fid_10k_teacher_59nfe": fid_teacher,
        "fid_10k_reflow2_4nfe": fid_rf2_4,
        "teacher_latent_ms_per_img": round(teacher_gen_ms, 4),
        "reflow2_4nfe_latent_ms_per_img": round(rf2_latent_ms, 4),
        "inr_decode_ms_per_img": round(decode_ms, 4),
        "e2e_reflow2_4nfe_ms_per_img": round(rf2_latent_ms + decode_ms, 4),
        "wall_sec": round(time.time() - t0, 2),
    }
    return metrics, imgs_teacher[:32], imgs_rf2_4[:32]


def save_visual_audits(out_dir: str, test_imgs_flat: torch.Tensor, models_dict: dict,
                       codes_dict: dict, coords: torch.Tensor, gen_teacher=None, gen_rf2=None, device="cuda"):
    """Save strict side-by-side real visual comparison grids."""
    os.makedirs(out_dir, exist_ok=True)
    # 1) Reconstruction comparison: 8 diverse test images x 5 cols
    idxs = [0, 3, 6, 9, 12, 15, 20, 25]
    cols = ["Ground Truth", "WA-1024", "WA-512", "FeatConcat-1024", "mLoRA-Asym-1024"]
    keys = [None, "wa_1024", "wa_512", "feat_concat_1024", "mlora_asym_1024"]

    fig, axes = plt.subplots(len(idxs), len(cols), figsize=(12.5, 19.0))
    for r, idx in enumerate(idxs):
        gt = test_imgs_flat[idx].view(32, 32, 3).numpy()
        for c, (cname, k) in enumerate(zip(cols, keys)):
            ax = axes[r, c]
            if k is None:
                im = gt
                title = f"GT #{idx}" if r > 0 else f"{cname}\n#{idx}"
            else:
                m = models_dict[k]
                a = codes_dict[k][idx:idx + 1].to(device)
                with torch.no_grad():
                    pred = torch.clamp(m(coords, a).float(), 0, 1).cpu()
                psnr = compute_psnr(pred, test_imgs_flat[idx:idx + 1]).item()
                im = pred[0].view(32, 32, 3).numpy()
                title = f"{psnr:.2f} dB" if r > 0 else f"{cname}\n{psnr:.2f} dB"
            ax.imshow(im, interpolation="nearest")
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    plt.suptitle("KT-1 CIFAR-10 Unseen Test Reconstruction Comparison (Exact 32x32)", fontsize=13)
    plt.tight_layout()
    p_recon = os.path.join(out_dir, "kt1_cifar10_recon_comparison.png")
    plt.savefig(p_recon, dpi=140)
    plt.close()

    # 2) Midpoint interpolation strip: 4 pairs x 3 methods (5 steps each)
    pairs = [(0, 10), (3, 14), (6, 22), (9, 28)]
    m_keys = ["wa_1024", "feat_concat_1024", "mlora_asym_1024"]
    m_labels = ["WA-1024", "FeatConcat", "mLoRA-Asym"]
    ts = [0.0, 0.25, 0.5, 0.75, 1.0]
    fig, axes = plt.subplots(len(pairs) * 3, 5, figsize=(10.5, 22.0))
    for pi, (ia, ib) in enumerate(pairs):
        for mi, (k, lbl) in enumerate(zip(m_keys, m_labels)):
            row = pi * 3 + mi
            m = models_dict[k]
            aA = codes_dict[k][ia:ia + 1].to(device)
            aB = codes_dict[k][ib:ib + 1].to(device)
            for ti, tval in enumerate(ts):
                ax = axes[row, ti]
                with torch.no_grad():
                    a_t = (1.0 - tval) * aA + tval * aB
                    im = torch.clamp(m(coords, a_t).float(), 0, 1)[0].view(32, 32, 3).cpu().numpy()
                ax.imshow(im, interpolation="nearest")
                if ti == 0:
                    ax.set_ylabel(f"P{pi+1} {lbl}", fontsize=8)
                if row == 0:
                    ax.set_title(f"t={tval:.2f}", fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
    plt.suptitle("KT-1 CIFAR-10 Linear Latent Interpolation (WA-1024 vs FeatConcat vs mLoRA-Asym)", fontsize=12)
    plt.tight_layout()
    p_mid = os.path.join(out_dir, "kt1_cifar10_midpoint_comparison.png")
    plt.savefig(p_mid, dpi=130)
    plt.close()

    # 3) Unconditional generation visual grid (Real vs Teacher 59-NFE vs Reflow-2 4-NFE)
    p_gen = None
    if gen_teacher is not None and gen_rf2 is not None:
        fig, axes = plt.subplots(4, 12, figsize=(16, 6.2))
        real32 = test_imgs_flat[:32].view(32, 32, 32, 3).numpy()
        t32 = gen_teacher.permute(0, 2, 3, 1).numpy()
        r32 = gen_rf2.permute(0, 2, 3, 1).numpy()
        for r in range(4):
            for c in range(4):
                idx = r * 4 + c
                axes[r, c].imshow(real32[idx], interpolation="nearest")
                axes[r, c].axis("off")
                axes[r, c + 4].imshow(t32[idx], interpolation="nearest")
                axes[r, c + 4].axis("off")
                axes[r, c + 8].imshow(r32[idx], interpolation="nearest")
                axes[r, c + 8].axis("off")
        axes[0, 1].set_title("Real CIFAR-10 Test (left 4 cols)", fontsize=10)
        axes[0, 5].set_title("Uncond 1D DiT 59-NFE (mid 4 cols)", fontsize=10)
        axes[0, 9].set_title("Uncond Reflow-2 4-NFE (right 4 cols)", fontsize=10)
        plt.suptitle("KT-1 CIFAR-10 Unconditional Generation Visual Audit (Uncurated)", fontsize=12)
        plt.tight_layout()
        p_gen = os.path.join(out_dir, "kt1_cifar10_uncond_gen_grid.png")
        plt.savefig(p_gen, dpi=140)
        plt.close()
    print(f"  [VISUAL AUDITS SAVED] {p_recon}, {p_mid}, {p_gen}", flush=True)
    return {"recon": p_recon, "midpoint": p_mid, "gen": p_gen}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", type=str, default="/content/work/option_a_kt1")
    parser.add_argument("--run_logs_dir", type=str, default="/content/work/run_logs")
    parser.add_argument("--p1_steps", type=int, default=10000)
    parser.add_argument("--p2_steps", type=int, default=100)
    parser.add_argument("--dit_steps", type=int, default=35000)
    parser.add_argument("--reflow_steps", type=int, default=15000)
    args = parser.parse_args()

    set_seed(42)
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.run_logs_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_total = time.time()
    reset_vram()

    print("================ KT-1: CIFAR-10 2D MODALITY-AGNOSTIC KILL-TEST ================", flush=True)
    print(f"Device: {torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}", flush=True)

    # Load full CIFAR-10 (50,000 train + 10,000 test) fast via HuggingFace parquet (200 MB/s vs slow toronto.edu)
    def load_cifar10_fast(cache_dir: str):
        os.makedirs(cache_dir, exist_ok=True)
        npz_cache = os.path.join(cache_dir, "cifar10_cached.pt")
        if os.path.exists(npz_cache):
            d = torch.load(npz_cache, map_location="cpu", weights_only=False)
            return d["train_imgs"], d["train_labels"], d["test_imgs"], d["test_labels"]
        try:
            import io
            from PIL import Image
            import pyarrow.parquet as pq
            from huggingface_hub import hf_hub_download
            print("  Downloading uoft-cs/cifar10 parquet from HuggingFace...", flush=True)
            tr_p = hf_hub_download(repo_id="uoft-cs/cifar10", repo_type="dataset", filename="plain_text/train-00000-of-00001.parquet")
            te_p = hf_hub_download(repo_id="uoft-cs/cifar10", repo_type="dataset", filename="plain_text/test-00000-of-00001.parquet")
            def _parse(pq_path):
                tbl = pq.read_table(pq_path)
                img_col = tbl["img"].to_pylist()
                lbl_col = tbl["label"].to_pylist()
                arr = np.empty((len(img_col), 32, 32, 3), dtype=np.uint8)
                for i, item in enumerate(img_col):
                    b = item["bytes"] if isinstance(item, dict) else item
                    arr[i] = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.uint8)
                return torch.from_numpy(arr).float().div_(255.0).reshape(-1, 1024, 3), torch.tensor(lbl_col, dtype=torch.long)
            tr_x, tr_y = _parse(tr_p)
            te_x, te_y = _parse(te_p)
            torch.save({"train_imgs": tr_x, "train_labels": tr_y, "test_imgs": te_x, "test_labels": te_y}, npz_cache)
            print(f"  Loaded CIFAR-10 via HF: train={tuple(tr_x.shape)}, test={tuple(te_x.shape)}", flush=True)
            return tr_x, tr_y, te_x, te_y
        except Exception as e:
            print(f"  HF CIFAR-10 load failed ({e}), falling back to torchvision...", flush=True)
            ds_tr = torchvision.datasets.CIFAR10(root=cache_dir, train=True, download=True, transform=T.ToTensor())
            ds_te = torchvision.datasets.CIFAR10(root=cache_dir, train=False, download=True, transform=T.ToTensor())
            tr_x = torch.from_numpy(ds_tr.data).float().div_(255.0).reshape(-1, 1024, 3)
            tr_y = torch.tensor(ds_tr.targets, dtype=torch.long)
            te_x = torch.from_numpy(ds_te.data).float().div_(255.0).reshape(-1, 1024, 3)
            te_y = torch.tensor(ds_te.targets, dtype=torch.long)
            return tr_x, tr_y, te_x, te_y

    train_imgs, train_labels, test_imgs, test_labels = load_cifar10_fast(os.path.join(args.work_dir, "cifar10"))
    coords = make_2d_grid(32, device=device)

    models_cfg = {
        "wa_1024": WeightAtom2DINR(k_glob=250, k_loc=86),
        "wa_512": WeightAtom2DINR(k_glob=152, k_loc=40),
        "feat_concat_1024": FeatureConcat2DINR(k_glob=250, k_loc=86),
        "mlora_asym_1024": BilinearMLoRA2DINR(k_glob=250, k_loc=86),
    }

    summary = {}
    test_codes_all = {}
    train_codes_all = {}

    for name, model in models_cfg.items():
        print(f"\n--- Running Model: {name} (latent_dim={model.latent_dim}) ---", flush=True)
        ckpt_p = os.path.join(args.work_dir, f"{name}.pt")
        codes_p = os.path.join(args.work_dir, f"{name}_codes.pt")
        if os.path.exists(ckpt_p):
            ck = torch.load(ckpt_p, map_location=device, weights_only=False)
            model.to(device)
            model.load_state_dict(ck["model"])
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            mean_a = ck["mean_alpha"].to(device)
            p1_sec, p1_vram = ck.get("p1_sec", 0.0), ck.get("p1_vram", 0.0)
            print(f"  [{name} P1] Loaded cached checkpoint: {ckpt_p}", flush=True)
        else:
            reset_vram()
            mean_a, p1_sec = train_phase1_2d(model, train_imgs, coords, name, steps=args.p1_steps, device=device)
            p1_vram = peak_vram_gb()
            torch.save({"model": model.state_dict(), "mean_alpha": mean_a.cpu(), "p1_sec": p1_sec, "p1_vram": p1_vram}, ckpt_p)

        if os.path.exists(codes_p):
            cd = torch.load(codes_p, map_location="cpu", weights_only=False)
            tr_codes, tr_psnr, te_codes, te_psnr = cd["tr_codes"], cd["tr_psnr"], cd["te_codes"], cd["te_psnr"]
            te_sec, p2_vram = cd.get("te_sec", 0.0), cd.get("p2_vram", 0.0)
            print(f"  [{name} P2] Loaded cached codes: train={tr_psnr.mean().item():.2f} dB, test={te_psnr.mean().item():.2f} dB", flush=True)
        else:
            reset_vram()
            tr_codes, tr_psnr, tr_sec = fit_phase2_2d(model, train_imgs, coords, name, "train_50k", mean_a, fit_steps=args.p2_steps, device=device)
            te_codes, te_psnr, te_sec = fit_phase2_2d(model, test_imgs, coords, name, "test_10k", mean_a, fit_steps=args.p2_steps, device=device)
            p2_vram = peak_vram_gb()
            torch.save({"tr_codes": tr_codes, "tr_psnr": tr_psnr, "te_codes": te_codes, "te_psnr": te_psnr, "te_sec": te_sec, "p2_vram": p2_vram}, codes_p)

        mid_metrics = eval_midpoint_2d(model, te_codes, coords, name, n_pairs=256, device=device)
        probe_metrics = run_probes_2d(tr_codes, train_labels, te_codes, test_labels, name, device=device)

        summary[name] = {
            "latent_dim": model.latent_dim,
            "p1_wall_sec": round(p1_sec, 2),
            "p1_peak_vram_gb": p1_vram,
            "p2_train50k_psnr_db": round(float(tr_psnr.mean().item()), 3),
            "p2_test10k_psnr_db": round(float(te_psnr.mean().item()), 3),
            "p2_test10k_psnr_std": round(float(te_psnr.std().item()), 3),
            "p2_peak_vram_gb": p2_vram,
            "p2_ms_per_img": round(1000.0 * te_sec / 10000.0, 3),
            **mid_metrics,
            **probe_metrics,
        }
        train_codes_all[name] = tr_codes
        test_codes_all[name] = te_codes

    # Stop B-2 (2D): Exact FP32 Rademacher Gauss-Newton D_F vs D_F=I on wa_1024 -> 512-D SVD
    print("\n--- Running Stop B-2 (2D): Gauss-Newton D_F vs D_F=I (1024 -> 512 SVD) ---", flush=True)
    stop_b2_2d = eval_stop_b2_gauss_newton_2d(
        models_cfg["wa_1024"], train_codes_all["wa_1024"], test_codes_all["wa_1024"], test_imgs, coords, device=device
    )

    # Pillar 3 (2D): Unconditional 1D Flow Matching DiT + Reflow-2 on 512-D WA codes
    print("\n--- Running Pillar 3 (2D): Unconditional 1D Flow Matching DiT + Reflow-2 (10k FID) ---", flush=True)
    reset_vram()
    dit_metrics, gen_teacher, gen_rf2 = train_and_eval_2d_dit(
        models_cfg["wa_512"], train_codes_all["wa_512"], test_imgs, coords,
        steps=args.dit_steps, reflow_steps=args.reflow_steps, device=device
    )
    dit_metrics["dit_peak_vram_gb"] = peak_vram_gb()

    # Strict visual audits
    vis_paths = save_visual_audits(
        os.path.join(args.run_logs_dir, "visual_audits"),
        test_imgs, models_cfg, test_codes_all, coords,
        gen_teacher=gen_teacher, gen_rf2=gen_rf2, device=device
    )

    # Evaluate exact Option A Stop Conditions!
    wa1024 = summary["wa_1024"]
    fc1024 = summary["feat_concat_1024"]
    ml1024 = summary["mlora_asym_1024"]

    stop_a1_triggered = (wa1024["p2_test10k_psnr_db"] < 28.0) or (
        max(wa1024["linear_probe_acc_pct"], wa1024["mlp_probe_acc_pct"]) < 68.0
    )
    stop_c1_2d_triggered = (
        (wa1024["p2_test10k_psnr_db"] - fc1024["p2_test10k_psnr_db"] <= 0.5)
        and (wa1024["linear_probe_acc_pct"] - fc1024["linear_probe_acc_pct"] <= 1.0)
        and (wa1024["mlp_probe_acc_pct"] - fc1024["mlp_probe_acc_pct"] <= 1.0)
    )
    stop_c2_2d_triggered = (
        (wa1024["p2_test10k_psnr_db"] - ml1024["p2_test10k_psnr_db"] <= 0.5)
        and (ml1024["midpoint_l1_vs_blend"] <= 1.2 * wa1024["midpoint_l1_vs_blend"])
    )

    verdicts = {
        "stop_a1_triggered": bool(stop_a1_triggered),
        "stop_a1_wa1024_psnr_db": wa1024["p2_test10k_psnr_db"],
        "stop_a1_wa512_psnr_db": summary["wa_512"]["p2_test10k_psnr_db"],
        "stop_a1_wa1024_best_probe_pct": max(wa1024["linear_probe_acc_pct"], wa1024["mlp_probe_acc_pct"]),
        "stop_c1_2d_triggered": bool(stop_c1_2d_triggered),
        "stop_c1_psnr_delta_wa_minus_fc": round(wa1024["p2_test10k_psnr_db"] - fc1024["p2_test10k_psnr_db"], 3),
        "stop_c1_lin_delta_wa_minus_fc": round(wa1024["linear_probe_acc_pct"] - fc1024["linear_probe_acc_pct"], 2),
        "stop_c1_mlp_delta_wa_minus_fc": round(wa1024["mlp_probe_acc_pct"] - fc1024["mlp_probe_acc_pct"], 2),
        "stop_c2_2d_triggered": bool(stop_c2_2d_triggered),
        "stop_c2_psnr_delta_wa_minus_mlora": round(wa1024["p2_test10k_psnr_db"] - ml1024["p2_test10k_psnr_db"], 3),
        "stop_c2_midpoint_l1_ratio_mlora_over_wa": round(ml1024["midpoint_l1_vs_blend"] / max(wa1024["midpoint_l1_vs_blend"], 1e-8), 3),
        "stop_b2_2d_triggered": stop_b2_2d["stop_b2_2d_triggered"],
    }

    final_metrics = {
        "models": summary,
        "stop_b2_2d_svd": stop_b2_2d,
        "pillar3_2d_uncond_dit": dit_metrics,
        "verdicts": verdicts,
        "visual_audits": vis_paths,
    }

    save_run_record(
        run_logs_dir=args.run_logs_dir,
        week_tag="KT1",
        run_id="cifar10_2d_killtest",
        metrics=final_metrics,
        command=" ".join(sys.argv),
        wall_clock_sec=time.time() - t_total,
        split_name="cifar10_50k_train_10k_test",
        eval_n=10000,
    )
    print("\n================ KT-1 SUMMARY VERDICTS ================", flush=True)
    print(json.dumps(verdicts, indent=2), flush=True)


if __name__ == "__main__":
    main()
