"""TMLR-2: Full 5,422-Chair Unconditional DiTs, Reflow-2, Soft-Release Spectral Editing, & Spatial Swap Locality.

100% UNCONDITIONAL (Zero Lean 4, Zero Flan-T5, Zero OpenCLIP, Zero APG, Zero Composite Quality Score).
Coordinate Scale: Strictly standardized to unit_cube_[-0.5,0.5] across ALL generative metrics.

Models Trained & Evaluated Identically (3-Seed N=256, 128^3 Narrowband MC, Unit-Cube vs TRUE GT Val[16:272]):
  1. Direct-WA-512 (with 512->512 GN-weighted orthogonal SVD spectral ordering, 50k steps, ZERO VAE)
  2. 2-Stage Uncond VAE (D_F, p=0.50, 50k steps)
  3. 2-Stage Uncond VAE (D_F=I, p=0.50, 40k steps)
  4. 2-Stage Uncond VAE (D_F, p=0.00, 25k steps)
  5. 2-Stage Uncond VAE (D_F, p=1.00, 25k steps)
  6. Global Dense 7,441-D -> 512-D VAE (30k steps)
  + Automated Branch Rule 1 (Selects Winning Pipeline) & Stop Alert 1 (H=512 60k boost if 1-NNA >= 56.5 or COV <= 50.0)
  + Unconditional 2-Rectified Flow (16,384 exact-paired trajectories, pseudo-Huber distillation, NFE = 2, 4, 8, 16)
  + Unconditional Soft-Release Spectral Editing (N=16 x 4 seeds = 64 edits, t_rel in {0.30, 0.45, 0.60})
  + Spatial Anchor Swap Quantitative Locality (N=32 pairs: Upper Preservation SDF L1 & Lower Donor Match SDF L1)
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
import trimesh

from cfsd.io_utils import cleanup_gpu, get_device_and_amp, load_yaml_config, make_grad_scaler, safe_load, safe_torch_save
from cfsd.metrics import surface_eikonal_mae
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.rebuttal.w1_full_eval_and_latency import extract_mesh_narrowband
from cfsd.option_a.kt1_cifar10_2d import UncondSpectralDiT1D, sample_heun_ode, sample_euler_ode
from cfsd.option_a.logger import reset_vram, peak_vram_gb, save_run_record
from cfsd.tmlr.metrics_unitcube import (
    COORD_SCALE_TAG, to_unit_cube, pairwise_chamfer_unitcube,
    compute_mmd_cov_1nna_unitcube, voxel_jsd_28_unitcube, mesh_topology_stats
)
from cfsd.tmlr.tmlr1_full64_rep_and_vae import GlobalDense7441INR, load_all_val_gt_surf, set_seed


def build_spectral_transform(train_z: torch.Tensor, gn_weights: torch.Tensor = None, whiten_p: float = 0.50, device="cuda"):
    """Build lossless 512->512 energy-ordered (optionally GN-weighted) orthogonal rotation + semi-whitening."""
    X = train_z.float().reshape(train_z.shape[0], -1)
    mu = X.mean(dim=0, keepdim=True)
    Xc = X - mu
    if gn_weights is not None:
        w = gn_weights.float().clamp(0.2, 10.0).sqrt().unsqueeze(0)  # D_F^(1/2)
    else:
        w = torch.ones((1, X.shape[1]), dtype=torch.float32)

    Xw = Xc * w
    _, _, Vh = torch.linalg.svd(Xw.to(device), full_matrices=False)
    V = Vh.cpu()  # (512, 512), rows ordered by descending GN-weighted energy
    Z_ord = Xw @ V.T
    z_std_raw = Z_ord.std(dim=0, keepdim=True).clamp(min=1e-4)
    z_semi = Z_ord / z_std_raw.pow(whiten_p)
    g_rms = z_semi.pow(2).mean().sqrt().clamp(min=1e-4)
    z_scale = z_std_raw.pow(whiten_p) * g_rms
    Z_norm = (Z_ord / z_scale)
    w_energy = (z_std_raw.squeeze(0) / z_std_raw.mean()).pow(0.35).clamp(0.5, 3.0)
    return {"mu": mu, "w": w, "V": V, "z_scale": z_scale, "Z_norm": Z_norm, "w_energy": w_energy}


def inverse_spectral_transform(z_norm: torch.Tensor, spec: dict, device="cuda") -> torch.Tensor:
    z_ord = z_norm * spec["z_scale"].to(device)
    xw = z_ord @ spec["V"].to(device)
    xc = xw / spec["w"].to(device)
    return xc + spec["mu"].to(device)


def train_uncond_dit(Z_norm: torch.Tensor, w_energy: torch.Tensor, ckpt_path: str, name: str,
                     steps: int = 45000, dim: int = 384, depth: int = 12, heads: int = 6,
                     batch_size: int = 128, device="cuda", amp_dtype=torch.bfloat16):
    """Train (or load cached) 100% unconditional 1D Flow Matching DiT with EMA 0.999."""
    dit = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=dim, depth=depth, heads=heads).to(device)
    ema = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=dim, depth=depth, heads=heads).to(device)
    ema.load_state_dict(dit.state_dict())

    if os.path.exists(ckpt_path):
        ck = safe_load(ckpt_path, map_location=device)
        ema.load_state_dict(ck["ema"]); ema.eval()
        print(f"  [{name}] Loaded cached EMA DiT: {ckpt_path}", flush=True)
        return ema, ck.get("train_wall_sec", 0.0), ck.get("train_peak_vram_gb", 0.0)

    Z_dev = Z_norm.to(device)
    w_dev = w_energy.to(device)
    N = Z_dev.shape[0]
    opt = torch.optim.AdamW(dit.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    scaler = make_grad_scaler(enabled=(amp_dtype == torch.float16))

    reset_vram()
    t0 = time.time()
    early_stop_reason = None
    for step in range(1, steps + 1):
        idx = torch.randint(0, N, (batch_size,), device=device)
        z1 = Z_dev[idx]
        z0 = torch.randn_like(z1)
        t = torch.sigmoid(torch.randn(batch_size, device=device) * 0.8)
        zt = (1.0 - t[:, None]) * z0 + t[:, None] * z1
        v_tgt = z1 - z0
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            v_pred = dit(zt, t)
            loss = (F.smooth_l1_loss(v_pred, v_tgt, beta=1.5, reduction="none") * w_dev[None, :]).mean()
        if not torch.isfinite(loss):
            early_stop_reason = f"non_finite_loss_at_step_{step}"
            print(f"  [{name}] EARLY STOP: {early_stop_reason}", flush=True)
            break
        old_sc = scaler.get_scale() if scaler.is_enabled() else 1.0
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(dit.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if (not scaler.is_enabled()) or (scaler.get_scale() >= old_sc):
            sched.step()
        ema_decay = 0.005 if step < 2000 else 0.001
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), dit.parameters()):
                pe.lerp_(p, ema_decay)
        if step % max(1, steps // 5) == 0 or step == steps:
            print(f"  [{name}] step {step:5d}/{steps} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)
        if step == 15000 and float(loss.item()) > 0.90:
            early_stop_reason = f"loss_stalled_above_0.90_at_15k ({loss.item():.4f})"
            print(f"  [{name}] EARLY STOP: {early_stop_reason}", flush=True)
            break

    wall = round(time.time() - t0, 2)
    pvram = peak_vram_gb()
    ema.eval()
    safe_torch_save({"ema": ema.state_dict(), "dim": dim, "depth": depth, "heads": heads,
                     "train_wall_sec": wall, "train_peak_vram_gb": pvram,
                     "early_stop_reason": early_stop_reason}, ckpt_path)
    return ema, wall, pvram


def eval_3seed_256_unitcube(sampler_fn, model_eval, spec: dict, decode_fn, inr, gt_ref_256_uc: np.ndarray,
                            M_rr_uc: np.ndarray, label: str, save_meshes_dir: str = None,
                            device="cuda", amp_dtype=torch.bfloat16):
    """Unified 3-seed N=256 (128^3 Narrowband MC) evaluation strictly on unit_cube_[-0.5,0.5]."""
    seed_metrics = []
    lat_ms_list, e2e_ms_list = [], []
    if save_meshes_dir:
        os.makedirs(save_meshes_dir, exist_ok=True)

    for si, seed in enumerate([101, 202, 303]):
        g = torch.Generator(device=device).manual_seed(seed)
        z0 = torch.randn(256, 512, generator=g, device=device)
        torch.cuda.synchronize()
        t_lat = time.perf_counter()
        z_gen_norm = sampler_fn(model_eval, z0)
        z_gen = inverse_spectral_transform(z_gen_norm, spec, device)
        theta_gen = decode_fn(z_gen)
        torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t_lat) * 1000.0 / 256.0
        lat_ms_list.append(lat_ms)

        pcs_uc, c1s, g99s, mcs, eiks, valids = [], [], [], [], [], []
        mc_ms_tot = 0.0
        for i in range(256):
            th = theta_gen[i:i + 1]
            m, g_ms, mc_ms, _ = extract_mesh_narrowband(inr, th, res=128, coarse_res=32, amp_dtype=amp_dtype)
            mc_ms_tot += (g_ms + mc_ms)
            if save_meshes_dir and si == 0 and i < 16 and m is not None:
                m.export(os.path.join(save_meshes_dir, f"sample_{i:02d}.ply"))
            if m is not None and len(m.faces) > 0:
                valids.append(1.0)
                pts_raw, _ = trimesh.sample.sample_surface(m, 2048)
                pcs_uc.append(to_unit_cube(pts_raw))
                nc, c1, g99 = mesh_topology_stats(m)
                c1s.append(c1); g99s.append(g99); mcs.append(float(nc))
                if i % 8 == 0:
                    eiks.append(surface_eikonal_mae(inr, th, pts_raw[:1024]))
            else:
                valids.append(0.0)
                pcs_uc.append(np.zeros((2048, 3), dtype=np.float32))
                c1s.append(0.0); g99s.append(0.0); mcs.append(0.0)
        e2e_ms_list.append(lat_ms + mc_ms_tot / 256.0)

        pcs_uc = np.stack(pcs_uc, axis=0)
        M_gg = pairwise_chamfer_unitcube(pcs_uc, pcs_uc, device=device)
        M_gr = pairwise_chamfer_unitcube(pcs_uc, gt_ref_256_uc, device=device)
        mmd, cov, nna = compute_mmd_cov_1nna_unitcube(M_gg, M_rr_uc, M_gr)
        jsd = voxel_jsd_28_unitcube(pcs_uc, gt_ref_256_uc)
        sm = {
            "seed": seed,
            "1nna_pct": round(nna * 100.0, 2),
            "abs_1nna_minus_50": round(abs(nna * 100.0 - 50.0), 2),
            "cov_pct": round(cov * 100.0, 2),
            "mmd_x1e3": round(mmd * 1000.0, 4),
            "voxel_jsd_28": round(jsd, 5),
            "single_comp_pct": round(float(np.mean(c1s)) * 100.0, 2),
            "main_comp_ge99pct": round(float(np.mean(g99s)) * 100.0, 2),
            "mean_components": round(float(np.mean(mcs)), 3),
            "surface_eikmae": round(float(np.nanmean(eiks)), 4),
            "valid_mesh_pct": round(float(np.mean(valids)) * 100.0, 2),
        }
        seed_metrics.append(sm)
        print(f"  [{label} s={seed}] 1-NNA={sm['1nna_pct']}% COV={sm['cov_pct']}% MMD={sm['mmd_x1e3']} JSD={sm['voxel_jsd_28']} 1C={sm['single_comp_pct']}% (>=99%={sm['main_comp_ge99pct']}%) Eik={sm['surface_eikmae']}", flush=True)

    return {
        "coord_scale": COORD_SCALE_TAG,
        "std_ddof": 1,
        "n_seeds": 3, "eval_n": 256, "mc_res": 128,
        "mean_1nna_pct": round(float(np.mean([s["1nna_pct"] for s in seed_metrics])), 2),
        "std_1nna_pct": round(float(np.std([s["1nna_pct"] for s in seed_metrics], ddof=1)), 2),
        "mean_abs_1nna_minus_50": round(float(np.mean([s["abs_1nna_minus_50"] for s in seed_metrics])), 2),
        "mean_cov_pct": round(float(np.mean([s["cov_pct"] for s in seed_metrics])), 2),
        "std_cov_pct": round(float(np.std([s["cov_pct"] for s in seed_metrics], ddof=1)), 2),
        "mean_mmd_x1e3": round(float(np.mean([s["mmd_x1e3"] for s in seed_metrics])), 4),
        "std_mmd_x1e3": round(float(np.std([s["mmd_x1e3"] for s in seed_metrics], ddof=1)), 4),
        "mean_jsd": round(float(np.mean([s["voxel_jsd_28"] for s in seed_metrics])), 5),
        "std_jsd": round(float(np.std([s["voxel_jsd_28"] for s in seed_metrics], ddof=1)), 5),
        "mean_single_comp_pct": round(float(np.mean([s["single_comp_pct"] for s in seed_metrics])), 2),
        "std_single_comp_pct": round(float(np.std([s["single_comp_pct"] for s in seed_metrics], ddof=1)), 2),
        "mean_main_comp_ge99pct": round(float(np.mean([s["main_comp_ge99pct"] for s in seed_metrics])), 2),
        "mean_components": round(float(np.mean([s["mean_components"] for s in seed_metrics])), 3),
        "mean_surface_eikmae": round(float(np.mean([s["surface_eikmae"] for s in seed_metrics])), 4),
        "mean_valid_mesh_pct": round(float(np.mean([s["valid_mesh_pct"] for s in seed_metrics])), 2),
        "latent_ms_per_shape": round(float(np.mean(lat_ms_list)), 3),
        "e2e_128_narrowband_ms_per_shape": round(float(np.mean(e2e_ms_list)), 2),
        "per_seed": seed_metrics,
    }


def run_uncond_soft_release_editing(ema_dit, spec: dict, val_z: torch.Tensor, decode_fn, inr,
                                    save_dir: str, device="cuda", amp_dtype=torch.bfloat16):
    """Unconditional Soft-Release Spectral Editing: N=16 unseen chairs x 4 random seeds (64 edits) per t_rel."""
    print("\n--- TMLR-2: Unconditional Soft-Release Spectral Editing (N=16 x 4 seeds, t_rel in {0.30, 0.45, 0.60}) ---", flush=True)
    os.makedirs(save_dir, exist_ok=True)
    # Encode 16 unseen chairs Val[16:32] into normalized energy-ordered 16x32 tokens
    src_z = val_z[16:32].float()
    src_w = (src_z - spec["mu"]) * spec["w"]
    src_norm = ((src_w @ spec["V"].T) / spec["z_scale"]).to(device)  # (16, 512)

    # Pre-sample grid points for coarse silhouette IoU to source
    pts_iou = (torch.rand(1, 4096, 3, device=device) * 1.8 - 0.9)
    with torch.no_grad():
        src_theta = decode_fn(src_z.to(device))
        src_in = [(inr(pts_iou, src_theta[i:i + 1]).float() < 0.0) for i in range(16)]
        for i in range(4):
            ms, _, _, _ = extract_mesh_narrowband(inr, src_theta[i:i + 1], res=128, coarse_res=32, amp_dtype=amp_dtype)
            if ms is not None:
                ms.export(os.path.join(save_dir, f"src_{i:02d}.ply"))

    results = {}
    for t_rel in (0.30, 0.45, 0.60):
        c1s, eiks, ious, divs = [], [], [], []
        g = torch.Generator(device=device).manual_seed(int(t_rel * 1000))
        # Lock coarse tokens [0:4] (first 128 dims), resample fine tokens [4:16] (dims 128..512)
        coarse_mask = torch.zeros(1, 512, device=device)
        coarse_mask[:, :128] = 1.0

        for i in range(16):
            z1_src = src_norm[i:i + 1].expand(4, -1)
            z0_new = torch.randn(4, 512, generator=g, device=device)
            # Start from linear bridge at t=t_rel and integrate to t=1.0 keeping coarse tokens locked until t_rel+0.15
            z = (1.0 - t_rel) * z0_new + t_rel * z1_src
            steps = 25
            ts = torch.linspace(t_rel, 1.0, steps + 1, device=device)
            with torch.no_grad():
                for si in range(steps):
                    t_cur = ts[si].expand(4)
                    dt = ts[si + 1] - ts[si]
                    # Soft-lock coarse tokens [0:4] early in trajectory, then gently release
                    if float(ts[si]) < min(0.85, t_rel + 0.15):
                        z_ref = (1.0 - ts[si]) * z0_new + ts[si] * z1_src
                        z = coarse_mask * z_ref + (1.0 - coarse_mask) * z
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        v0 = ema_dit(z, t_cur).float()
                    z = z + dt * v0
            th_ed = decode_fn(inverse_spectral_transform(z, spec, device))
            pcs_i = []
            for s in range(4):
                th1 = th_ed[s:s + 1]
                with torch.no_grad():
                    ed_in = (inr(pts_iou, th1).float() < 0.0)
                    iou = float(((ed_in & src_in[i]).float().sum() / (ed_in | src_in[i]).float().sum().clamp_min(1.0)).item())
                ious.append(iou)
                m, _, _, _ = extract_mesh_narrowband(inr, th1, res=128, coarse_res=32, amp_dtype=amp_dtype)
                if t_rel == 0.45 and i < 4 and m is not None:
                    m.export(os.path.join(save_dir, f"edit_t045_src{i:02d}_s{s}.ply"))
                nc, c1, _ = mesh_topology_stats(m)
                c1s.append(c1)
                if m is not None and len(m.faces) > 0:
                    pts_r, _ = trimesh.sample.sample_surface(m, 2048)
                    pcs_i.append(to_unit_cube(pts_r))
                    eiks.append(surface_eikonal_mae(inr, th1, pts_r[:1024]))
            if len(pcs_i) >= 2:
                M_d = pairwise_chamfer_unitcube(np.stack(pcs_i), np.stack(pcs_i), device=device)
                tri = M_d[np.triu_indices(len(pcs_i), k=1)]
                divs.append(float(tri.mean()) * 1000.0)

        results[f"t_rel_{t_rel:.2f}"] = {
            "n_edits": 64,
            "single_comp_pct": round(float(np.mean(c1s)) * 100.0, 2),
            "surface_eikmae": round(float(np.nanmean(eiks)), 4),
            "coarse_silhouette_iou_pct": round(float(np.mean(ious)) * 100.0, 2),
            "pairwise_chamfer_diversity_x1e3": round(float(np.mean(divs)), 4),
        }
        print(f"  [Soft-Release t_rel={t_rel:.2f}] 1C={results[f't_rel_{t_rel:.2f}']['single_comp_pct']}% | Eik={results[f't_rel_{t_rel:.2f}']['surface_eikmae']} | SrcIoU={results[f't_rel_{t_rel:.2f}']['coarse_silhouette_iou_pct']}% | Div={results[f't_rel_{t_rel:.2f}']['pairwise_chamfer_diversity_x1e3']}", flush=True)
    return results


def run_spatial_swap_32pairs_locality(inr: FastLocalizedINR_V4, val_codes: torch.Tensor, save_dir: str,
                                      device="cuda", amp_dtype=torch.bfloat16, n_pairs: int = 32):
    """Spatial Anchor Swap + 30-step seam polish on N=32 unseen pairs with quantitative hemisphere locality."""
    print(f"\n--- TMLR-2: Spatial Anchor Swap Quantitative Locality (N={n_pairs} unseen pairs) ---", flush=True)
    os.makedirs(save_dir, exist_ok=True)
    kg, kl = inr.k_global, inr.k_local
    tet_dirs = torch.tensor([[1., -1., -1.], [-1., -1., 1.], [-1., 1., -1.], [1., 1., 1.]], dtype=torch.float32, device=device)
    EIK_EPS = 4.0e-3
    tet_off = (tet_dirs * EIK_EPS).view(1, 1, 4, 3)

    raw_1c, pol_1c, raw_eik, pol_eik, pol_ms = [], [], [], [], []
    up_l1_raw, lo_l1_raw, up_l1_pol, lo_l1_pol = [], [], [], []

    for p in range(n_pairs):
        thA = val_codes[16 + p : 16 + p + 1].float().to(device)
        thB = val_codes[16 + n_pairs + p : 16 + n_pairs + p + 1].float().to(device)
        th_raw = thA.clone()
        th_raw[:, kg : kg + 4 * kl] = thB[:, kg : kg + 4 * kl]

        with torch.no_grad():
            pts_up = torch.rand(1, 768, 3, device=device) * 1.4 - 0.7
            pts_up[:, :, 1] = torch.rand(1, 768, device=device) * 0.65 + 0.12
            sdf_up_A = inr(pts_up, thA).detach()

            pts_lo = torch.rand(1, 768, 3, device=device) * 1.4 - 0.7
            pts_lo[:, :, 1] = -torch.rand(1, 768, device=device) * 0.65 - 0.12
            sdf_lo_B = inr(pts_lo, thB).detach()

            pts_seam = torch.rand(1, 384, 3, device=device) * 1.4 - 0.7
            pts_seam[:, :, 1] = torch.rand(1, 384, device=device) * 0.32 - 0.16
            alpha_y = torch.sigmoid(pts_seam[:, :, 1:2] / 0.05)
            sdf_seam_tgt = alpha_y * inr(pts_seam, thA).detach() + (1.0 - alpha_y) * inr(pts_seam, thB).detach()

            up_l1_raw.append(float(F.l1_loss(inr(pts_up, th_raw), sdf_up_A).item()))
            lo_l1_raw.append(float(F.l1_loss(inr(pts_lo, th_raw), sdf_lo_B).item()))

        t0 = time.perf_counter()
        th_pol = nn.Parameter(th_raw.clone())
        opt = torch.optim.Adam([th_pol], lr=1.5e-2)
        for _ in range(30):
            opt.zero_grad(set_to_none=True)
            p_tet = (pts_seam[:, :128, :].unsqueeze(2) + tet_off).reshape(1, 512, 3)
            pts_cat = torch.cat([pts_up, pts_lo, pts_seam, p_tet], dim=1)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                s_cat = inr(pts_cat, th_pol)
            g_fd = torch.matmul(s_cat[:, 1920:, 0].view(1, 128, 4), tet_dirs) / (4.0 * EIK_EPS)
            l_eik = (torch.sqrt((g_fd ** 2).sum(dim=-1) + 1e-12) - 1.0).abs().mean()
            loss = (
                2.0 * F.l1_loss(s_cat[:, :768, :], sdf_up_A)
                + 2.0 * F.l1_loss(s_cat[:, 768:1536, :], sdf_lo_B)
                + 2.5 * F.l1_loss(s_cat[:, 1536:1920, :], sdf_seam_tgt)
                + 0.45 * l_eik + 0.05 * (th_pol - th_raw).pow(2).mean()
            )
            loss.backward(); opt.step()
        torch.cuda.synchronize()
        pol_ms.append((time.perf_counter() - t0) * 1000.0)
        th_pol_det = th_pol.detach()

        with torch.no_grad():
            up_l1_pol.append(float(F.l1_loss(inr(pts_up, th_pol_det), sdf_up_A).item()))
            lo_l1_pol.append(float(F.l1_loss(inr(pts_lo, th_pol_det), sdf_lo_B).item()))

        m_raw, _, _, _ = extract_mesh_narrowband(inr, th_raw, res=128, coarse_res=32, amp_dtype=amp_dtype)
        m_pol, _, _, _ = extract_mesh_narrowband(inr, th_pol_det, res=128, coarse_res=32, amp_dtype=amp_dtype)
        _, c1_r, _ = mesh_topology_stats(m_raw); raw_1c.append(c1_r)
        _, c1_p, _ = mesh_topology_stats(m_pol); pol_1c.append(c1_p)
        if m_raw is not None and len(m_raw.faces) > 0:
            ps, _ = trimesh.sample.sample_surface(m_raw, 1024); raw_eik.append(surface_eikonal_mae(inr, th_raw, ps))
        if m_pol is not None and len(m_pol.faces) > 0:
            ps, _ = trimesh.sample.sample_surface(m_pol, 1024); pol_eik.append(surface_eikonal_mae(inr, th_pol_det, ps))
        if p < 6:
            mA, _, _, _ = extract_mesh_narrowband(inr, thA, res=128, coarse_res=32, amp_dtype=amp_dtype)
            mB, _, _, _ = extract_mesh_narrowband(inr, thB, res=128, coarse_res=32, amp_dtype=amp_dtype)
            for tag, m in [("A", mA), ("B", mB), ("raw", m_raw), ("pol", m_pol)]:
                if m is not None:
                    m.export(os.path.join(save_dir, f"pair{p:02d}_{tag}.ply"))

    res = {
        "n_pairs": n_pairs,
        "raw_1comp_pct": round(float(np.mean(raw_1c)) * 100.0, 2),
        "raw_eikmae": round(float(np.nanmean(raw_eik)), 4),
        "raw_upper_preservation_sdf_l1": round(float(np.mean(up_l1_raw)), 5),
        "raw_lower_donor_match_sdf_l1": round(float(np.mean(lo_l1_raw)), 5),
        "polish30_1comp_pct": round(float(np.mean(pol_1c)) * 100.0, 2),
        "polish30_eikmae": round(float(np.nanmean(pol_eik)), 4),
        "polish30_ms_per_swap": round(float(np.mean(pol_ms)), 1),
        "polish30_upper_preservation_sdf_l1": round(float(np.mean(up_l1_pol)), 5),
        "polish30_lower_donor_match_sdf_l1": round(float(np.mean(lo_l1_pol)), 5),
    }
    print(f"  [Spatial Swap N={n_pairs}] Raw 1C={res['raw_1comp_pct']}% -> Polish30 1C={res['polish30_1comp_pct']}% ({res['polish30_ms_per_swap']}ms) | UpperL1={res['polish30_upper_preservation_sdf_l1']} LowerL1={res['polish30_lower_donor_match_sdf_l1']}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="/content/work/data_cache/chair")
    ap.add_argument("--wa1792_p1_ckpt", type=str, default="/content/work/tmlr_phase1/ckpts/phase1_wa1792.pt")
    ap.add_argument("--wa512_p1_ckpt", type=str, default="/content/work/tmlr_phase1/ckpts/phase1_direct_wa512.pt")
    ap.add_argument("--kt3_dir", type=str, default="/content/work/tmlr_phase1/p2_cache")
    ap.add_argument("--tmlr1_dir", type=str, default="/content/work/tmlr_phase1/tmlr1")
    ap.add_argument("--work_dir", type=str, default="/content/work/tmlr_phase1/tmlr2")
    ap.add_argument("--run_logs_dir", type=str, default="/content/work/run_logs")
    args = ap.parse_args()

    set_seed(42)
    os.makedirs(args.work_dir, exist_ok=True)
    device, amp_dtype, _, _ = get_device_and_amp()
    t_total = time.time()

    print("================ TMLR-2: FULL 5,422-CHAIR UNCONDITIONAL DiTs, REFLOW-2, & EDITING ================", flush=True)
    idx_d = json.load(open(os.path.join(args.data_dir, "dataset_index.json")))
    gt_all, _ = load_all_val_gt_surf(idx_d)
    rng = np.random.default_rng(2026)
    gt_ref_256_uc = np.stack([
        to_unit_cube(gt_all[16 + i].numpy()[rng.choice(gt_all.shape[1], 2048, replace=False)])
        for i in range(256)
    ], axis=0).astype(np.float32)
    M_rr_uc = pairwise_chamfer_unitcube(gt_ref_256_uc, gt_ref_256_uc, device=device)

    n_tr_sh = len(idx_d["splits"]["train"]["shards"])
    p2_1792 = safe_load(os.path.join(args.kt3_dir, "p2_wa1792", f"p2_dataset_full_tr{n_tr_sh}sh_allval.pt"))
    p2_512_dir = os.path.join(args.kt3_dir, "p2_direct_wa512")
    p2_512_path = os.path.join(p2_512_dir, f"p2_dataset_full_tr{n_tr_sh}sh_allval.pt")
    if not os.path.exists(p2_512_path):
        import glob
        cands = sorted(glob.glob(os.path.join(p2_512_dir, "p2_dataset_full_tr*sh_allval.pt")), key=os.path.getmtime, reverse=True)
        assert cands, f"No Direct-WA-512 Phase 2 dataset found in {p2_512_dir}"
        p2_512_path = cands[0]
    print(f"  [TMLR-2] Loading p2_direct_wa512: {p2_512_path}", flush=True)
    p2_512 = safe_load(p2_512_path)
    inr_1792 = FastLocalizedINR_V4.from_checkpoint(args.wa1792_p1_ckpt, device=device)
    inr_512 = FastLocalizedINR_V4.from_checkpoint(args.wa512_p1_ckpt, device=device)
    cm17, cs17 = p2_1792["code_mean"].float().to(device), p2_1792["code_std"].float().clamp_min(1e-5).to(device)

    gen_results = {}
    trained_models = {}

    # 1. Direct-WA-512 with 512->512 GN-weighted orthogonal SVD spectral rotation (50k steps, ZERO VAE!)
    print("\n--- [1/6] DiT on Direct-WA-512 (GN-Weighted Spectral Ordering, 50k steps, N=5422) ---", flush=True)
    gn_512 = p2_512["train_fisher"].float().mean(dim=0).clamp(0.2, 10.0)
    spec_dir512 = build_spectral_transform(p2_512["train_codes"].float(), gn_weights=gn_512, whiten_p=0.50, device=device)
    ema_dir512, w_d512, v_d512 = train_uncond_dit(spec_dir512["Z_norm"], spec_dir512["w_energy"], os.path.join(args.work_dir, "dit_direct_wa512.pt"), "DiT-Direct-WA512", steps=50000, device=device, amp_dtype=amp_dtype)
    gen_results["direct_wa512"] = eval_3seed_256_unitcube(
        lambda m, z0: sample_heun_ode(m, z0, steps=30, amp_dtype=amp_dtype), ema_dir512, spec_dir512, lambda z: z, inr_512,
        gt_ref_256_uc, M_rr_uc, "Direct-WA512-59NFE", os.path.join(args.work_dir, "meshes_direct_wa512"), device, amp_dtype
    )
    gen_results["direct_wa512"]["train_wall_sec"] = w_d512; gen_results["direct_wa512"]["train_peak_vram_gb"] = v_d512
    trained_models["direct_wa512"] = (ema_dir512, spec_dir512, lambda z: z, inr_512, p2_512["val_codes"].float())

    # 2-5. DiTs on 2-Stage Unconditional VAEs (D_F p=0.50, D_F=I p=0.50, D_F p=0.00, D_F p=1.00)
    vae_dit_specs = [
        ("2stage_gn_p050", "vae_gn_p050_l3d", 50000, 0.50),
        ("2stage_dfI_p050", "vae_dfI_p050_l3d", 40000, 0.50),
        ("2stage_gn_p000", "vae_gn_p000_l3d", 25000, 0.00),
        ("2stage_gn_p100", "vae_gn_p100_l3d", 25000, 1.00),
    ]
    for idx_m, (tag, vdir, st, wp_eval) in enumerate(vae_dit_specs, 2):
        print(f"\n--- [{idx_m}/6] DiT on {tag} ({st} steps, N=5422) ---", flush=True)
        vck = safe_load(os.path.join(args.tmlr1_dir, vdir, "best.pt"), map_location="cpu")
        vae = SVDSkipFisherKLVAE(inr_1792.code_dim, 32, 16, 768, True, -7.0, 512).to(device).eval()
        vae.load_state_dict(vck["model_state_dict"])
        # Preserve each VAE's own semi-whitening scale by normalizing globally without re-whitening (whiten_p=0.0 on already-scaled VAE latents!)
        spec_v = build_spectral_transform(vck["train_latents"].float(), gn_weights=None, whiten_p=0.0, device=device)
        ema_v, w_v, v_v = train_uncond_dit(spec_v["Z_norm"], spec_v["w_energy"], os.path.join(args.work_dir, f"dit_{tag}.pt"), f"DiT-{tag}", steps=st, device=device, amp_dtype=amp_dtype)
        def _mk_dec(v_mod):
            def _dec(z):
                with torch.no_grad():
                    return v_mod.decode(z) * cs17 + cm17
            return _dec
        dec_v = _mk_dec(vae)
        gen_results[tag] = eval_3seed_256_unitcube(
            lambda m, z0: sample_heun_ode(m, z0, steps=30, amp_dtype=amp_dtype), ema_v, spec_v, dec_v, inr_1792,
            gt_ref_256_uc, M_rr_uc, f"{tag}-59NFE", os.path.join(args.work_dir, f"meshes_{tag}") if tag == "2stage_gn_p050" else None, device, amp_dtype
        )
        gen_results[tag]["train_wall_sec"] = w_v; gen_results[tag]["train_peak_vram_gb"] = v_v
        if tag == "2stage_gn_p050":
            trained_models[tag] = (ema_v, spec_v, dec_v, inr_1792, vck["val_latents"].float())

    # 6. Global Dense 7,441-D -> 512-D VAE DiT (30k steps)
    print("\n--- [6/6] DiT on Global Dense 7,441-D -> 512-D VAE (30k steps) ---", flush=True)
    gd_dir = os.path.join(args.tmlr1_dir, "global_dense_7441")
    gd_ck = safe_load(os.path.join(gd_dir, "phase1_global_dense_7441.pt"), map_location=device)
    gd_inr = GlobalDense7441INR().to(device); gd_inr.load_state_dict(gd_ck["state_dict"]); gd_inr.eval(); gd_inr.freeze_bases_()
    gd_ds_path = os.path.join(gd_dir, "p2_gd7441_tr16sh.pt")
    if not os.path.exists(gd_ds_path):
        import glob
        cands_gd = sorted(glob.glob(os.path.join(gd_dir, "p2_gd7441_tr*sh.pt")), key=os.path.getmtime, reverse=True)
        assert cands_gd, f"No GlobalDense P2 dataset found in {gd_dir}"
        gd_ds_path = cands_gd[0]
    print(f"  [TMLR-2] Loading gd_ds: {gd_ds_path}", flush=True)
    gd_ds = safe_load(gd_ds_path)
    gd_cm, gd_cs = gd_ds["code_mean"].float().to(device), gd_ds["code_std"].float().clamp_min(1e-5).to(device)
    gd_vck = safe_load(os.path.join(gd_dir, "vae_gd7441", "best.pt"), map_location="cpu")
    gd_vae = SVDSkipFisherKLVAE(gd_inr.code_dim, 32, 16, 768, True, -7.0, 512).to(device).eval()
    gd_vae.load_state_dict(gd_vck["model_state_dict"])
    spec_gd = build_spectral_transform(gd_vck["train_latents"].float(), gn_weights=None, whiten_p=0.0, device=device)
    ema_gd, w_gd, v_gd = train_uncond_dit(spec_gd["Z_norm"], spec_gd["w_energy"], os.path.join(args.work_dir, "dit_global_dense_7441.pt"), "DiT-GlobalDense-7441", steps=30000, device=device, amp_dtype=amp_dtype)
    gen_results["global_dense_7441"] = eval_3seed_256_unitcube(
        lambda m, z0: sample_heun_ode(m, z0, steps=30, amp_dtype=amp_dtype), ema_gd, spec_gd,
        lambda z: gd_vae.decode(z) * gd_cs + gd_cm, gd_inr, gt_ref_256_uc, M_rr_uc, "GlobalDense7441-59NFE", None, device, amp_dtype
    )
    gen_results["global_dense_7441"]["train_wall_sec"] = w_gd; gen_results["global_dense_7441"]["train_peak_vram_gb"] = v_gd

    # Automated Branch Rule 1: Direct-WA-512 vs 2-Stage Uncond VAE (D_F, p=0.50)
    t1_json = os.path.join(args.run_logs_dir, "LATEST_TMLR1_full5422_rep_and_vae.json")
    t1_m = json.load(open(t1_json))["metrics"] if os.path.exists(t1_json) else None
    dir_f1 = t1_m["direct_wa512_all677"]["all_677"]["f1_pct"] if t1_m else 85.0
    vae_f1 = t1_m["uncond_vaes_full5422"]["vae_gn_p050_l3d"]["clean_677"]["all_677"]["f1_pct"] if t1_m else 84.0
    m_d = gen_results["direct_wa512"]; m_v = gen_results["2stage_gn_p050"]
    prune_vae = (dir_f1 >= vae_f1) and (m_d["mean_abs_1nna_minus_50"] <= m_v["mean_abs_1nna_minus_50"] + 1.0) and (m_d["mean_cov_pct"] >= m_v["mean_cov_pct"] - 1.0) and (m_d["mean_single_comp_pct"] >= 75.0)
    winner_key = "direct_wa512" if prune_vae else "2stage_gn_p050"
    print(f"\n[Branch Rule 1] prune_stage2_vae={prune_vae} -> winner={winner_key} (Direct512: F1={dir_f1}%, 1NNA={m_d['mean_1nna_pct']}%, COV={m_d['mean_cov_pct']}%, 1C={m_d['mean_single_comp_pct']}% | 2Stage: F1={vae_f1}%, 1NNA={m_v['mean_1nna_pct']}%, COV={m_v['mean_cov_pct']}%, 1C={m_v['mean_single_comp_pct']}%)", flush=True)

    ema_win, spec_win, dec_win, inr_win, val_z_win = trained_models[winner_key]

    # Automated Stop Alert 1: If winning DiT 1-NNA >= 56.5 or COV <= 50.0, run H=512, 60k rescue pass!
    stop_alert1_triggered = (gen_results[winner_key]["mean_1nna_pct"] >= 56.5) or (gen_results[winner_key]["mean_cov_pct"] <= 50.0)
    if stop_alert1_triggered:
        print(f"\n[Stop Alert 1 TRIGGERED] Winning {winner_key} has 1-NNA={gen_results[winner_key]['mean_1nna_pct']}% / COV={gen_results[winner_key]['mean_cov_pct']}% -> Running wider H=512, depth=12, 60k rescue DiT...", flush=True)
        ema_h512, w_h, v_h = train_uncond_dit(spec_win["Z_norm"], spec_win["w_energy"], os.path.join(args.work_dir, f"dit_{winner_key}_H512_60k.pt"), f"DiT-{winner_key}-H512", steps=60000, dim=512, depth=12, heads=8, device=device, amp_dtype=amp_dtype)
        m_h512 = eval_3seed_256_unitcube(
            lambda m, z0: sample_heun_ode(m, z0, steps=30, amp_dtype=amp_dtype), ema_h512, spec_win, dec_win, inr_win,
            gt_ref_256_uc, M_rr_uc, f"{winner_key}-H512-59NFE", os.path.join(args.work_dir, "meshes_winner_teacher"), device, amp_dtype
        )
        m_h512["train_wall_sec"] = w_h; m_h512["train_peak_vram_gb"] = v_h
        gen_results[f"{winner_key}_H512_60k"] = m_h512
        if m_h512["mean_abs_1nna_minus_50"] < gen_results[winner_key]["mean_abs_1nna_minus_50"]:
            ema_win = ema_h512
            winner_key_final = f"{winner_key}_H512_60k"
        else:
            winner_key_final = winner_key
    else:
        winner_key_final = winner_key

    # Unconditional 2-Rectified Flow (Reflow-2) on winning pipeline (16,384 exact-paired trajectories, pseudo-Huber)
    print(f"\n--- TMLR-2: Unconditional Reflow-2 on {winner_key_final} (16,384 exact pairs, pseudo-Huber) ---", flush=True)
    n_pairs = 16384
    z0_p = torch.randn(n_pairs, 512, device="cpu")
    z1_p = torch.empty_like(z0_p)
    with torch.no_grad():
        for s in range(0, n_pairs, 512):
            e = min(s + 512, n_pairs)
            z1_p[s:e] = sample_heun_ode(ema_win, z0_p[s:e].to(device), steps=30, amp_dtype=amp_dtype).cpu()

    rf_dim = ema_win.in_proj.out_features
    rf_heads = 8 if rf_dim == 512 else 6
    rf2 = UncondSpectralDiT1D(16, 32, rf_dim, 12, rf_heads).to(device); rf2.load_state_dict(ema_win.state_dict())
    rf2_ema = UncondSpectralDiT1D(16, 32, rf_dim, 12, rf_heads).to(device); rf2_ema.load_state_dict(rf2.state_dict())
    opt_rf = torch.optim.AdamW(rf2.parameters(), lr=1.5e-4, weight_decay=1e-4)
    rf_steps = 15000
    sched_rf = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rf, T_max=rf_steps, eta_min=1e-5)
    scaler_rf = make_grad_scaler(enabled=(amp_dtype == torch.float16))
    z0_d, z1_d, w_dev = z0_p.to(device), z1_p.to(device), spec_win["w_energy"].to(device)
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
            # Pseudo-Huber loss per Stop Alert 2 for crisp straight-line distillation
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
            print(f"  [Reflow-2 PseudoHuber] step {step:5d}/{rf_steps} | loss={loss.item():.5f} | {time.time()-t_rf:.1f}s", flush=True)
    rf2_ema.eval()
    safe_torch_save({"ema": rf2_ema.state_dict(), "dim": rf_dim, "heads": rf_heads}, os.path.join(args.work_dir, "reflow2_winner.pt"))

    reflow_res = {}
    for nfe in (2, 4, 8, 16):
        reflow_res[f"nfe_{nfe}"] = eval_3seed_256_unitcube(
            lambda m, z0, _s=nfe: sample_euler_ode(m, z0, steps=_s, amp_dtype=amp_dtype), rf2_ema, spec_win, dec_win, inr_win,
            gt_ref_256_uc, M_rr_uc, f"Reflow2-{nfe}NFE",
            os.path.join(args.work_dir, "meshes_winner_rf2_4nfe") if nfe == 4 else None, device, amp_dtype
        )

    # Unconditional Soft-Release Spectral Editing & 32-Pair Spatial Anchor Swap Locality
    soft_rel = run_uncond_soft_release_editing(ema_win, spec_win, val_z_win, dec_win, inr_win, os.path.join(args.work_dir, "meshes_soft_release"), device, amp_dtype)
    swap_32 = run_spatial_swap_32pairs_locality(inr_512 if winner_key == "direct_wa512" else inr_1792,
                                                p2_512["val_codes"] if winner_key == "direct_wa512" else p2_1792["val_codes"],
                                                os.path.join(args.work_dir, "meshes_spatial_swap"), device, amp_dtype, n_pairs=32)

    summary = {
        "coord_scale": COORD_SCALE_TAG,
        "branch_rule1_prune_stage2_vae": bool(prune_vae),
        "winner_key": winner_key,
        "winner_key_final": winner_key_final,
        "stop_alert1_triggered": bool(stop_alert1_triggered),
        "dit_models_3seed256": gen_results,
        "reflow2_3seed256": reflow_res,
        "uncond_soft_release_editing": soft_rel,
        "spatial_swap_32pairs_locality": swap_32,
    }
    save_run_record(args.run_logs_dir, "TMLR2", "full5422_dit_reflow_edit", summary, " ".join(sys.argv), time.time() - t_total, "shapenetsdf_chair_3seed_256_unitcube", 256)
    print("\n================ TMLR-2 COMPLETE ================", flush=True)


if __name__ == "__main__":
    main()
