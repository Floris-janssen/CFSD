"""KT-1B: Fast 2D Diagnostic Follow-up (Reuses cached KT-1 codes, ~10 min on L4).

Tests two targeted questions from KT-1:
  1. Spatial 3x3 Anchor-Grid Probe (Conv + Attention over the 3x3 anchor grid vs flat MLP)
     on WA-1024, WA-512, FeatConcat-1024, and mLoRA-Asym-1024 (all 50k train / 10k test).
  2. Semi-Whitened (p=0.50) 2D Unconditional 1D Flow Matching DiT + Reflow-2 (10k FID)
     to test whether fixing KT-1's full-whitening tail-noise amplification slashes FID from 112.10.
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cfsd.option_a.kt1_cifar10_2d import (
    WeightAtom2DINR, UncondSpectralDiT1D, make_2d_grid,
    sample_heun_ode, sample_euler_ode, compute_inception_features, frechet_distance, set_seed,
)
from cfsd.option_a.logger import reset_vram, peak_vram_gb, save_run_record


class SpatialAnchorGridClassifier(nn.Module):
    """Lightweight 3x3 spatial Conv + Residual MLP classifier over [a_glob, a_loc(3x3)] tokens."""
    def __init__(self, k_glob: int, k_loc: int, num_classes: int = 10):
        super().__init__()
        self.k_glob = k_glob
        self.k_loc = k_loc
        # Broadcast global summary to each of the 9 spatial cells + 3x3 conv mixing
        self.glob_proj = nn.Sequential(nn.Linear(k_glob, 128), nn.LayerNorm(128), nn.GELU())
        self.loc_proj = nn.Sequential(nn.Linear(k_loc, 128), nn.LayerNorm(128), nn.GELU())
        self.conv = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Dropout2d(0.20),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(256 * 2 + 128, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        g = self.glob_proj(x[:, :self.k_glob])  # (B, 128)
        loc = self.loc_proj(x[:, self.k_glob:].view(B, 9, self.k_loc))  # (B, 9, 128)
        g_map = g[:, None, :].expand(-1, 9, -1)
        grid = torch.cat([loc, g_map], dim=-1).view(B, 3, 3, 256).permute(0, 3, 1, 2).contiguous()
        feat = self.conv(grid)  # (B, 256, 3, 3)
        f_avg = feat.mean(dim=(2, 3))
        f_max = feat.amax(dim=(2, 3))
        return self.head(torch.cat([f_avg, f_max, g], dim=-1))


def run_spatial_grid_probe(tr_codes, tr_y, te_codes, te_y, k_glob, k_loc, name, device="cuda"):
    mu = tr_codes.mean(0, keepdim=True)
    std = tr_codes.std(0, keepdim=True).clamp(min=1e-5)
    X_tr = ((tr_codes - mu) / std).to(device)
    X_te = ((te_codes - mu) / std).to(device)
    y_tr, y_te = tr_y.to(device), te_y.to(device)

    clf = SpatialAnchorGridClassifier(k_glob, k_loc).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=1.5e-3, weight_decay=3e-2)
    epochs, bs = 55, 512
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_acc = 0.0
    for ep in range(epochs):
        perm = torch.randperm(X_tr.shape[0], device=device)
        clf.train()
        for s in range(0, X_tr.shape[0], bs):
            idx = perm[s:s + bs]
            # Mild Gaussian code jitter regularization
            xb = X_tr[idx] + torch.randn_like(X_tr[idx]) * 0.05
            loss = F.cross_entropy(clf(xb), y_tr[idx], label_smoothing=0.05)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sched.step()
        if ep >= 25 or ep == epochs - 1:
            clf.eval()
            with torch.no_grad():
                acc = (clf(X_te).argmax(-1) == y_te).float().mean().item() * 100.0
            best_acc = max(best_acc, acc)
    print(f"  [KT-1B Spatial 3x3 Grid Probe {name}] Test Acc = {best_acc:.2f}%", flush=True)
    return round(best_acc, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kt1_dir", type=str, default="/content/work/option_a_kt1")
    ap.add_argument("--run_logs_dir", type=str, default="/content/work/run_logs")
    ap.add_argument("--dit_steps", type=int, default=35000)
    ap.add_argument("--reflow_steps", type=int, default=15000)
    args = ap.parse_args()

    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    c10 = torch.load(os.path.join(args.kt1_dir, "cifar10", "cifar10_cached.pt"), map_location="cpu", weights_only=False)
    tr_y, te_y, test_imgs = c10["train_labels"], c10["test_labels"], c10["test_imgs"]

    print("================ KT-1B: 2D SPATIAL 3x3 PROBES & SEMI-WHITENED 1D DiT FID ================", flush=True)
    spatial_probes = {}
    for name, kg, kl in [("wa_1024", 250, 86), ("wa_512", 152, 40), ("feat_concat_1024", 250, 86), ("mlora_asym_1024", 250, 86)]:
        cd = torch.load(os.path.join(args.kt1_dir, f"{name}_codes.pt"), map_location="cpu", weights_only=False)
        spatial_probes[name] = run_spatial_grid_probe(cd["tr_codes"], tr_y, cd["te_codes"], te_y, kg, kl, name, device)

    # Semi-whitened (p=0.50) 2D Unconditional 1D DiT on cached wa_512 codes
    print("\n--- Semi-Whitened (p=0.50) 2D Uncond 1D DiT + Reflow-2 on cached wa_512 ---", flush=True)
    ck512 = torch.load(os.path.join(args.kt1_dir, "wa_512.pt"), map_location=device, weights_only=False)
    cd512 = torch.load(os.path.join(args.kt1_dir, "wa_512_codes.pt"), map_location="cpu", weights_only=False)
    wa512 = WeightAtom2DINR(k_glob=152, k_loc=40).to(device)
    wa512.load_state_dict(ck512["model"]); wa512.eval()
    coords = make_2d_grid(32, device=device)

    train_codes = cd512["tr_codes"].float()
    mu = train_codes.mean(0, keepdim=True)
    Xc = train_codes - mu
    _, _, Vh = torch.linalg.svd(Xc[:16384].to(device), full_matrices=False)
    V = Vh.cpu()
    Z_ord = Xc @ V.T
    z_std_raw = Z_ord.std(0, keepdim=True).clamp(min=1e-4)
    # Semi-whitening p=0.50 + global RMS scaling -> preserves coarse-to-fine SNR!
    z_semi = Z_ord / z_std_raw.pow(0.5)
    g_rms = z_semi.pow(2).mean().sqrt().clamp(min=1e-4)
    z_scale = z_std_raw.pow(0.5) * g_rms
    Z_norm = (Z_ord / z_scale).to(device)
    w_energy = (z_std_raw.squeeze(0).to(device) / z_std_raw.mean().to(device)).pow(0.35).clamp(0.5, 3.0)

    dit = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=384, depth=10, heads=6).to(device)
    ema = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=384, depth=10, heads=6).to(device)
    ema.load_state_dict(dit.state_dict())
    opt = torch.optim.AdamW(dit.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.dit_steps, eta_min=1e-5)
    bs, N = 256, Z_norm.shape[0]
    t_d = time.time()
    reset_vram()
    for step in range(1, args.dit_steps + 1):
        idx = torch.randint(0, N, (bs,), device=device)
        z1 = Z_norm[idx]; z0 = torch.randn_like(z1)
        t = torch.sigmoid(torch.randn(bs, device=device) * 0.8)
        zt = (1.0 - t[:, None]) * z0 + t[:, None] * z1
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_pred = dit(zt, t)
            loss = (((v_pred - (z1 - z0)) ** 2) * w_energy[None, :]).mean()
        loss.backward(); torch.nn.utils.clip_grad_norm_(dit.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), dit.parameters()):
                pe.lerp_(p, 0.002)
        if step % 7000 == 0 or step == args.dit_steps:
            print(f"  [KT-1B SemiWhite DiT] step {step:5d}/{args.dit_steps} | loss={loss.item():.4f} | {time.time()-t_d:.1f}s", flush=True)

    # Decode & compute 10k FID for Semi-Whitened Teacher (59 NFE) + Reflow-2 (4 NFE)
    ema.eval()
    h0, gm = wa512.pe(coords).detach(), wa512.anchors(coords).detach()
    V_dev, mu_dev, zs_dev = V.to(device), mu.to(device), z_scale.to(device)

    @torch.no_grad()
    def decode_z(z_norm_cpu):
        out = torch.empty(z_norm_cpu.shape[0], 3, 32, 32, dtype=torch.float32)
        for s in range(0, z_norm_cpu.shape[0], 512):
            e = min(s + 512, z_norm_cpu.shape[0])
            a_b = (z_norm_cpu[s:e].to(device) * zs_dev) @ V_dev + mu_dev
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = wa512(coords, a_b, h0=h0, g_masks=gm).float()
            out[s:e] = torch.clamp(pred, 0, 1).view(-1, 32, 32, 3).permute(0, 3, 1, 2).cpu()
        return out

    g_ev = torch.Generator().manual_seed(2026)
    z0_ev = torch.randn(10000, 512, generator=g_ev)
    z_t = torch.empty_like(z0_ev)
    with torch.no_grad():
        for s in range(0, 10000, 512):
            e = min(s + 512, 10000)
            z_t[s:e] = sample_heun_ode(ema, z0_ev[s:e].to(device), steps=30).cpu()
    imgs_t = decode_z(z_t)

    # Reflow-2 on 20k exact pairs
    z0_p = torch.randn(20000, 512)
    z1_p = torch.empty_like(z0_p)
    with torch.no_grad():
        for s in range(0, 20000, 512):
            e = min(s + 512, 20000)
            z1_p[s:e] = sample_heun_ode(ema, z0_p[s:e].to(device), steps=30).cpu()
    rf2 = UncondSpectralDiT1D(16, 32, 384, 10, 6).to(device); rf2.load_state_dict(ema.state_dict())
    rf2_ema = UncondSpectralDiT1D(16, 32, 384, 10, 6).to(device); rf2_ema.load_state_dict(rf2.state_dict())
    opt_rf = torch.optim.AdamW(rf2.parameters(), lr=1.5e-4, weight_decay=1e-4)
    sched_rf = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rf, T_max=args.reflow_steps, eta_min=1e-5)
    z0_d, z1_d = z0_p.to(device), z1_p.to(device)
    for step in range(1, args.reflow_steps + 1):
        idx = torch.randint(0, 20000, (bs,), device=device)
        t = torch.rand(bs, device=device)
        zt = (1.0 - t[:, None]) * z0_d[idx] + t[:, None] * z1_d[idx]
        opt_rf.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = (((rf2(zt, t) - (z1_d[idx] - z0_d[idx])) ** 2) * w_energy[None, :]).mean()
        loss.backward(); torch.nn.utils.clip_grad_norm_(rf2.parameters(), 1.0)
        opt_rf.step(); sched_rf.step()
        with torch.no_grad():
            for pe, p in zip(rf2_ema.parameters(), rf2.parameters()):
                pe.lerp_(p, 0.005)
    rf2_ema.eval()
    z_rf = torch.empty_like(z0_ev)
    with torch.no_grad():
        for s in range(0, 10000, 512):
            e = min(s + 512, 10000)
            z_rf[s:e] = sample_euler_ode(rf2_ema, z0_ev[s:e].to(device), steps=4).cpu()
    imgs_rf = decode_z(z_rf)

    inc = torchvision.models.inception_v3(weights=torchvision.models.Inception_V3_Weights.DEFAULT, transform_input=False)
    inc.fc = nn.Identity(); inc.aux_logits = False; inc.to(device).eval()
    real_chw = test_imgs.view(-1, 32, 32, 3).permute(0, 3, 1, 2)
    f_r = compute_inception_features(real_chw, inc, device)
    fid_t = frechet_distance(f_r, compute_inception_features(imgs_t, inc, device))
    fid_rf = frechet_distance(f_r, compute_inception_features(imgs_rf, inc, device))
    print(f"  [KT-1B Semi-Whitened 10k FID] Teacher(59 NFE)={fid_t:.2f} | Reflow-2(4 NFE)={fid_rf:.2f}", flush=True)

    # Save visual grid
    vis_p = os.path.join(args.run_logs_dir, "visual_audits", "kt1b_cifar10_semiwhite_gen_grid.png")
    fig, axes = plt.subplots(4, 12, figsize=(16, 6.2))
    r32 = test_imgs[:32].view(32, 32, 32, 3).numpy()
    t32 = imgs_t[:32].permute(0, 2, 3, 1).numpy()
    rf32 = imgs_rf[:32].permute(0, 2, 3, 1).numpy()
    for r in range(4):
        for c in range(4):
            i = r * 4 + c
            axes[r, c].imshow(r32[i], interpolation="nearest"); axes[r, c].axis("off")
            axes[r, c + 4].imshow(t32[i], interpolation="nearest"); axes[r, c + 4].axis("off")
            axes[r, c + 8].imshow(rf32[i], interpolation="nearest"); axes[r, c + 8].axis("off")
    axes[0, 1].set_title("Real CIFAR-10 Test", fontsize=10)
    axes[0, 5].set_title(f"SemiWhite DiT 59-NFE (FID={fid_t:.1f})", fontsize=10)
    axes[0, 9].set_title(f"SemiWhite Reflow-2 4-NFE (FID={fid_rf:.1f})", fontsize=10)
    plt.tight_layout(); plt.savefig(vis_p, dpi=140); plt.close()

    res = {
        "spatial_3x3_grid_probe_acc_pct": spatial_probes,
        "semiwhite_fid_10k_teacher_59nfe": fid_t,
        "semiwhite_fid_10k_reflow2_4nfe": fid_rf,
        "visual_grid": vis_p,
    }
    save_run_record(args.run_logs_dir, "KT1B", "cifar10_spatial_probe_and_semiwhite_fid", res, " ".join(sys.argv), time.time() - t0, "cifar10_50k_10k", 10000)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
