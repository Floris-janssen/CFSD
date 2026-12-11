"""KT-4: 3D Unconditional Generation Push (Stop A-2) + Reflow-2 (3-Seed N=256, 128^3 MC) + 3D Spatial Swap Seam Polish.

100% UNCONDITIONAL (zero Flan-T5, zero OpenCLIP, zero CFG, zero APG, zero Composite Quality Score).

Executes:
  1. Reads KT-3 pruning verdict to select the winning 3D pipeline (Direct 512-D WA vs 2-Stage Uncond 512-D VAE).
  2. Expands Phase 2 training codes (up to 3,072 chairs = 24 shards, shard-resumable) so the unconditional
     12-layer 1D Flow Matching DiT learns a dense, clean thin-leg manifold.
  3. Trains unconditional 12-layer 1D Flow Matching DiT (45k steps, exact N(0,I) prior) + 2-Rectified Flow
     (20k exact stored (z0, z1) pairs -> zero RNG pairing bug!).
  4. Evaluates Teacher (59 NFE) AND Reflow-2 (NFE=2, 4, 8, 16) on 3-Seed N=256 (128^3 MC) against TRUE GT
     Val[16:272] with exact latent ms + E2E narrow-band 128^3 MC ms.
  5. Evaluates Zero-Shot 3D Spatial Anchor Swap (16 unseen pairs) BEFORE and AFTER 30-step seam-only Eikonal
     polish (verifying >= 50% 1-Comp while preserving upper-A / lower-B geometry).
  6. Saves strict 10-view multi-angle audit sheets + side-by-side swap comparison grids.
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

from cfsd.io_utils import cleanup_gpu, get_device_and_amp, load_yaml_config, safe_load, safe_torch_save
from cfsd.metrics import (
    cd_f1_pair, compute_mmd_cov_1nna, pairwise_chamfer_matrix,
    surface_eikonal_mae, voxel_jsd_28,
)
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.rebuttal.w1_full_eval_and_latency import extract_mesh_narrowband
from cfsd.rebuttal.multiview_render import save_10view_audit_sheet, save_method_comparison_grid
from cfsd.option_a.kt1_cifar10_2d import UncondSpectralDiT1D, sample_heun_ode, sample_euler_ode
from cfsd.option_a.kt3_3d_full677_and_pruning import fit_phase2_subset, load_all_val_gt_surf, train_uncond_vae_variant
from cfsd.option_a.logger import reset_vram, peak_vram_gb, save_run_record


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def eval_3seed_256(sampler_fn, model_eval, decode_fn, fast_inr, gt_ref_256, M_rr,
                   V_dev, mu_dev, z_std_dev, label: str, device="cuda", amp_dtype=torch.bfloat16):
    """Exact 3-seed N=256 (128^3 MC) unconditional evaluation against TRUE GT Val[16:272]."""
    seed_metrics = []
    seed0_meshes = []
    lat_ms_list, e2e_ms_list = [], []

    for si, seed in enumerate([101, 202, 303]):
        g = torch.Generator(device=device).manual_seed(seed)
        z0 = torch.randn(256, 512, generator=g, device=device)
        torch.cuda.synchronize()
        t_lat = time.perf_counter()
        z_gen_norm = sampler_fn(model_eval, z0)
        z_gen = (z_gen_norm * z_std_dev) @ V_dev + mu_dev
        theta_gen = decode_fn(z_gen)
        torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t_lat) * 1000.0 / 256.0
        lat_ms_list.append(lat_ms)

        pcs_g, c1s, mcs, eiks, micro_only = [], [], [], [], []
        mc_ms_tot = 0.0
        for i in range(256):
            th = theta_gen[i:i + 1]
            m, g_ms, mc_ms, _ = extract_mesh_narrowband(fast_inr, th, res=128, coarse_res=32, amp_dtype=amp_dtype)
            mc_ms_tot += (g_ms + mc_ms)
            if si == 0 and i < 8:
                seed0_meshes.append(m)
            if m is not None and len(m.faces) > 0:
                pts, _ = trimesh.sample.sample_surface(m, 2048)
                pcs_g.append(pts.astype(np.float32))
                comps = m.split(only_watertight=False)
                nc = len(comps)
                c1s.append(1.0 if nc == 1 else 0.0)
                mcs.append(float(nc))
                # Diagnostic: fraction where largest component holds >= 99% of surface area
                areas = sorted([float(c.area) for c in comps], reverse=True)
                micro_only.append(1.0 if (areas[0] / max(sum(areas), 1e-8) >= 0.99) else 0.0)
                if i % 8 == 0:
                    eiks.append(surface_eikonal_mae(fast_inr, th, pts[:1024]))
            else:
                pcs_g.append(np.zeros((2048, 3), dtype=np.float32))
                c1s.append(0.0); mcs.append(0.0); micro_only.append(0.0)
        e2e_ms_list.append(lat_ms + mc_ms_tot / 256.0)

        pcs_g = np.stack(pcs_g, axis=0)
        M_gg = pairwise_chamfer_matrix(pcs_g, pcs_g, device=device)
        M_gr = pairwise_chamfer_matrix(pcs_g, gt_ref_256, device=device)
        mmd, cov, nna = compute_mmd_cov_1nna(M_gg, M_rr, M_gr)
        jsd = voxel_jsd_28(pcs_g, gt_ref_256)
        sm = {
            "seed": seed,
            "cd_l2_1nna_pct": round(nna * 100.0, 2),
            "abs_1nna_minus_50": round(abs(nna * 100.0 - 50.0), 2),
            "cd_l2_cov_pct": round(cov * 100.0, 2),
            "cd_l2_mmd_x1e3": round(mmd * 1000.0, 4),
            "voxel_jsd_28": round(jsd, 5),
            "single_comp_pct": round(float(np.mean(c1s)) * 100.0, 2),
            "main_comp_ge99pct_area": round(float(np.mean(micro_only)) * 100.0, 2),
            "mean_components": round(float(np.mean(mcs)), 3),
            "surface_eikmae": round(float(np.nanmean(eiks)), 4),
        }
        seed_metrics.append(sm)
        print(f"  [{label} s={seed}] 1-NNA={sm['cd_l2_1nna_pct']}% COV={sm['cd_l2_cov_pct']}% MMD={sm['cd_l2_mmd_x1e3']} JSD={sm['voxel_jsd_28']} 1C={sm['single_comp_pct']}% (99%area={sm['main_comp_ge99pct_area']}%) Eik={sm['surface_eikmae']}", flush=True)

    return {
        "n_seeds": 3, "eval_n": 256, "mc_res": 128,
        "mean_1nna_pct": round(float(np.mean([s["cd_l2_1nna_pct"] for s in seed_metrics])), 2),
        "std_1nna_pct": round(float(np.std([s["cd_l2_1nna_pct"] for s in seed_metrics])), 2),
        "mean_abs_1nna_minus_50": round(float(np.mean([s["abs_1nna_minus_50"] for s in seed_metrics])), 2),
        "mean_cov_pct": round(float(np.mean([s["cd_l2_cov_pct"] for s in seed_metrics])), 2),
        "mean_mmd_x1e3": round(float(np.mean([s["cd_l2_mmd_x1e3"] for s in seed_metrics])), 4),
        "mean_jsd": round(float(np.mean([s["voxel_jsd_28"] for s in seed_metrics])), 5),
        "mean_single_comp_pct": round(float(np.mean([s["single_comp_pct"] for s in seed_metrics])), 2),
        "std_single_comp_pct": round(float(np.std([s["single_comp_pct"] for s in seed_metrics])), 2),
        "mean_main_comp_ge99pct": round(float(np.mean([s["main_comp_ge99pct_area"] for s in seed_metrics])), 2),
        "mean_components": round(float(np.mean([s["mean_components"] for s in seed_metrics])), 3),
        "mean_surface_eikmae": round(float(np.mean([s["surface_eikmae"] for s in seed_metrics])), 4),
        "latent_ms_per_shape": round(float(np.mean(lat_ms_list)), 3),
        "e2e_128_narrowband_ms_per_shape": round(float(np.mean(e2e_ms_list)), 2),
        "per_seed": seed_metrics,
    }, seed0_meshes


def run_spatial_swap_and_seam_polish(inr: FastLocalizedINR_V4, val_codes: torch.Tensor,
                                     device="cuda", amp_dtype=torch.bfloat16, n_pairs: int = 16):
    """Zero-shot 3D spatial anchor part-swap (lower-4 anchors from B -> A) + 30-step seam-only Eikonal polish."""
    print(f"\n--- 3D Spatial Anchor Swap + 30-Step Seam Polish (N={n_pairs} unseen pairs) ---", flush=True)
    kg = inr.k_global
    kl = inr.k_local
    # Anchors are lexsorted by Y in phase1_trainer -> indices 0..3 are lower half (legs/base), 4..7 are upper (seat/back)
    tet_dirs = torch.tensor([[1., -1., -1.], [-1., -1., 1.], [-1., 1., -1.], [1., 1., 1.]], dtype=torch.float32, device=device)
    EIK_EPS = 4.0e-3
    tet_off = (tet_dirs * EIK_EPS).view(1, 1, 4, 3)

    raw_1c, raw_mc, raw_eik = [], [], []
    pol_1c, pol_mc, pol_eik, pol_ms = [], [], [], []
    vis_rows = []
    vis_titles = []

    for p in range(n_pairs):
        thA = val_codes[16 + p : 16 + p + 1].float().to(device)
        thB = val_codes[16 + n_pairs + p : 16 + n_pairs + p + 1].float().to(device)

        # Zero-shot raw swap: keep A's global + upper anchors (4..7), replace lower anchors (0..3) with B's
        th_raw = thA.clone()
        th_raw[:, kg : kg + 4 * kl] = thB[:, kg : kg + 4 * kl]

        mA, _, _, _ = extract_mesh_narrowband(inr, thA, res=128, coarse_res=32, amp_dtype=amp_dtype)
        mB, _, _, _ = extract_mesh_narrowband(inr, thB, res=128, coarse_res=32, amp_dtype=amp_dtype)
        m_raw, _, _, _ = extract_mesh_narrowband(inr, th_raw, res=128, coarse_res=32, amp_dtype=amp_dtype)

        nc_r = len(m_raw.split(only_watertight=False)) if m_raw is not None else 0
        raw_1c.append(1.0 if nc_r == 1 else 0.0); raw_mc.append(float(nc_r))
        if m_raw is not None:
            ps, _ = trimesh.sample.sample_surface(m_raw, 1024)
            raw_eik.append(surface_eikonal_mae(inr, th_raw, ps))

        # 30-step seam-only polish: preserve upper-A (y > 0.12) and lower-B (y < -0.12), enforce smooth Eikonal in seam band |y| <= 0.16
        t0 = time.perf_counter()
        with torch.no_grad():
            pts_up = torch.rand(1, 768, 3, device=device) * 1.4 - 0.7
            pts_up[:, :, 1] = torch.rand(1, 768, device=device) * 0.65 + 0.12
            sdf_up_tgt = inr(pts_up, thA).detach()

            pts_lo = torch.rand(1, 768, 3, device=device) * 1.4 - 0.7
            pts_lo[:, :, 1] = -torch.rand(1, 768, device=device) * 0.65 - 0.12
            sdf_lo_tgt = inr(pts_lo, thB).detach()

            pts_seam = torch.rand(1, 384, 3, device=device) * 1.4 - 0.7
            pts_seam[:, :, 1] = torch.rand(1, 384, device=device) * 0.32 - 0.16
            # Blend target in seam band smoothly using sigmoid(y / 0.05)
            alpha_y = torch.sigmoid(pts_seam[:, :, 1:2] / 0.05)
            sdf_seam_tgt = alpha_y * inr(pts_seam, thA).detach() + (1.0 - alpha_y) * inr(pts_seam, thB).detach()

        th_pol = nn.Parameter(th_raw.clone())
        opt = torch.optim.Adam([th_pol], lr=1.5e-2)
        for _ in range(30):
            opt.zero_grad(set_to_none=True)
            p_tet = (pts_seam[:, :128, :].unsqueeze(2) + tet_off).reshape(1, 512, 3)
            pts_cat = torch.cat([pts_up, pts_lo, pts_seam, p_tet], dim=1)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                s_cat = inr(pts_cat, th_pol)
            s_up = s_cat[:, :768, :]
            s_lo = s_cat[:, 768:1536, :]
            s_sm = s_cat[:, 1536:1920, :]
            g_fd = torch.matmul(s_cat[:, 1920:, 0].view(1, 128, 4), tet_dirs) / (4.0 * EIK_EPS)
            l_eik = (torch.sqrt((g_fd ** 2).sum(dim=-1) + 1e-12) - 1.0).abs().mean()
            loss = (
                2.0 * F.l1_loss(s_up, sdf_up_tgt)
                + 2.0 * F.l1_loss(s_lo, sdf_lo_tgt)
                + 2.5 * F.l1_loss(s_sm, sdf_seam_tgt)
                + 0.45 * l_eik
                + 0.05 * (th_pol - th_raw).pow(2).mean()
            )
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        pol_ms.append((time.perf_counter() - t0) * 1000.0)

        th_pol_det = th_pol.detach()
        m_pol, _, _, _ = extract_mesh_narrowband(inr, th_pol_det, res=128, coarse_res=32, amp_dtype=amp_dtype)
        nc_p = len(m_pol.split(only_watertight=False)) if m_pol is not None else 0
        pol_1c.append(1.0 if nc_p == 1 else 0.0); pol_mc.append(float(nc_p))
        if m_pol is not None:
            ps, _ = trimesh.sample.sample_surface(m_pol, 1024)
            pol_eik.append(surface_eikonal_mae(inr, th_pol_det, ps))

        if p < 6:
            vis_rows.append([mA, mB, m_raw, m_pol])
            vis_titles.append([f"Donor A (Upper)", f"Donor B (Lower)", f"Raw Swap c={nc_r}", f"30-step Polish c={nc_p}"])

    res = {
        "n_pairs": n_pairs,
        "raw_swap_1comp_pct": round(float(np.mean(raw_1c)) * 100.0, 2),
        "raw_swap_mean_comps": round(float(np.mean(raw_mc)), 3),
        "raw_swap_eikmae": round(float(np.nanmean(raw_eik)), 4),
        "polish30_1comp_pct": round(float(np.mean(pol_1c)) * 100.0, 2),
        "polish30_mean_comps": round(float(np.mean(pol_mc)), 3),
        "polish30_eikmae": round(float(np.nanmean(pol_eik)), 4),
        "polish30_ms_per_swap": round(float(np.mean(pol_ms)), 1),
        "seam_polish_ge50_pass": bool(float(np.mean(pol_1c)) * 100.0 >= 50.0),
    }
    print(f"  [3D Spatial Swap] Raw 1C={res['raw_swap_1comp_pct']}% (mc={res['raw_swap_mean_comps']}) -> 30-step Polish 1C={res['polish30_1comp_pct']}% (mc={res['polish30_mean_comps']}, {res['polish30_ms_per_swap']}ms)", flush=True)
    return res, vis_rows, vis_titles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="/content/work/data_cache/chair")
    ap.add_argument("--kt3_dir", type=str, default="/content/work/option_a_kt3")
    ap.add_argument("--wa1792_p1_ckpt", type=str, default="/content/work/rebuttal_v5/stage0_cfsd_v4/phase1_cfsd_v4.pt")
    ap.add_argument("--work_dir", type=str, default="/content/work/option_a_kt4")
    ap.add_argument("--run_logs_dir", type=str, default="/content/work/run_logs")
    ap.add_argument("--config", type=str, default="configs/v4_default.yaml")
    ap.add_argument("--train_shards", type=int, default=16)  # 2,048 chairs (reuses KT-3's 8 cached shards + 8 new shards)
    ap.add_argument("--dit_steps", type=int, default=35000)
    ap.add_argument("--reflow_steps", type=int, default=15000)
    ap.add_argument("--pipeline_override", type=str, default="")
    args = ap.parse_args()

    set_seed(42)
    os.makedirs(args.work_dir, exist_ok=True)
    vis_dir = os.path.join(args.run_logs_dir, "visual_audits")
    os.makedirs(vis_dir, exist_ok=True)
    device, amp_dtype, _, _ = get_device_and_amp()
    cfg = load_yaml_config(args.config)
    t_total = time.time()

    print("================ KT-4: 3D UNCOND GEN PUSH (STOP A-2) + REFLOW-2 + SEAM POLISH ================", flush=True)
    idx_d = json.load(open(os.path.join(args.data_dir, "dataset_index.json")))
    gt_all_val, _ = load_all_val_gt_surf(idx_d)
    rng = np.random.default_rng(2026)
    gt_ref_256 = np.stack([
        gt_all_val[16 + i].numpy()[rng.choice(gt_all_val.shape[1], 2048, replace=False)]
        for i in range(256)
    ], axis=0).astype(np.float32)
    M_rr = pairwise_chamfer_matrix(gt_ref_256, gt_ref_256, device=device)

    # Read KT-3 verdict to automatically pick winning pruned pipeline
    kt3_json = os.path.join(args.run_logs_dir, "LATEST_KT3_3d_full677_and_pruning.json")
    winner = "2stage_vae_gn_3d"
    use_gn = True
    if args.pipeline_override:
        winner = args.pipeline_override
        print(f"Using pipeline_override: winner={winner}", flush=True)
    elif os.path.exists(kt3_json):
        v = json.load(open(kt3_json))["metrics"]["verdicts"]
        winner = v.get("winning_3d_pipeline", winner)
        use_gn = not v.get("stop_b2_3d_triggered", False)
        print(f"Loaded KT-3 verdict: winner={winner}, use_gn={use_gn}", flush=True)

    if winner == "direct_wa512_novae":
        p1_ckpt = os.path.join(args.kt3_dir, "phase1_direct_wa512.pt")
        p2_ds = fit_phase2_subset(p1_ckpt, idx_d, os.path.join(args.kt3_dir, "p2_direct_wa512"), cfg["phase2"], args.train_shards, device)
        fast_inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
        train_z_512 = p2_ds["train_codes"].float()
        decode_fn = lambda z: z
    else:
        p1_ckpt = args.wa1792_p1_ckpt
        p2_ds = fit_phase2_subset(p1_ckpt, idx_d, os.path.join(args.kt3_dir, "p2_wa1792"), cfg["phase2"], args.train_shards, device)
        fast_inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
        vae, _, train_z_512, _ = train_uncond_vae_variant(
            fast_inr, p2_ds, cfg["phase3"], os.path.join(args.work_dir, f"uncond_vae_tr{args.train_shards}"),
            use_gn=use_gn, use_3d_distill=True, whiten_p=0.5, epochs=75, device=device
        )
        cm_dev = p2_ds["code_mean"].float().to(device)
        cs_dev = p2_ds["code_std"].float().clamp_min(1e-5).to(device)
        def decode_fn(z):
            with torch.no_grad():
                return vae.decode(z) * cs_dev + cm_dev

    # Semi-whitened (p=0.50) energy-ordered orthogonal PCA basis (prevents tail noise blow-up)
    mu = train_z_512.mean(dim=0, keepdim=True)
    Xc = train_z_512 - mu
    _, _, Vh = torch.linalg.svd(Xc.to(device), full_matrices=False)
    V = Vh.cpu()
    Z_ord = Xc @ V.T
    z_std_raw = Z_ord.std(dim=0, keepdim=True).clamp(min=1e-4)
    z_semi = Z_ord / z_std_raw.pow(0.5)
    g_rms = z_semi.pow(2).mean().sqrt().clamp(min=1e-4)
    z_std = z_std_raw.pow(0.5) * g_rms
    Z_norm = (Z_ord / z_std).to(device)
    w_energy = (z_std_raw.squeeze(0).to(device) / z_std_raw.mean().to(device)).pow(0.35).clamp(0.5, 3.0)
    V_dev, mu_dev, z_std_dev = V.to(device), mu.to(device), z_std.to(device)

    dit = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=384, depth=12, heads=6).to(device)
    ema = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=384, depth=12, heads=6).to(device)
    ema.load_state_dict(dit.state_dict())

    opt = torch.optim.AdamW(dit.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.dit_steps, eta_min=1e-5)
    bs = 128
    N = Z_norm.shape[0]
    t0 = time.time()
    reset_vram()
    for step in range(1, args.dit_steps + 1):
        idx = torch.randint(0, N, (bs,), device=device)
        z1 = Z_norm[idx]
        z0 = torch.randn_like(z1)
        t = torch.sigmoid(torch.randn(bs, device=device) * 0.8)
        zt = (1.0 - t[:, None]) * z0 + t[:, None] * z1
        v_tgt = z1 - z0
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            v_pred = dit(zt, t)
            # Mild Huber + MSE velocity loss stabilizes tail outliers that cause floating debris
            diff = v_pred - v_tgt
            loss = (F.smooth_l1_loss(v_pred, v_tgt, beta=1.5, reduction="none") * w_energy[None, :]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dit.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), dit.parameters()):
                pe.lerp_(p, 0.0015)
        if step % 9000 == 0 or step == args.dit_steps:
            print(f"  [KT-4 Uncond 12L DiT ({winner})] step {step:5d}/{args.dit_steps} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)
    dit_vram = peak_vram_gb()
    ema.eval()

    # 2. Evaluate Teacher (30-step Heun = 59 NFE) on 3-Seed N=256 (128^3 MC)
    print("\n--- Evaluating Unconditional Teacher (59 NFE) on 3-Seed N=256 (128^3 MC) ---", flush=True)
    m_teacher, teacher_meshes = eval_3seed_256(
        lambda m, z0: sample_heun_ode(m, z0, steps=30), ema, decode_fn, fast_inr,
        gt_ref_256, M_rr, V_dev, mu_dev, z_std_dev, "Teacher-59NFE", device, amp_dtype
    )

    # 3. Exact-Paired 2-Rectified Flow (Reflow-2) -> zero Philox RNG bug!
    print("\n--- Training Unconditional 2-Rectified Flow (20,000 exact paired trajectories) ---", flush=True)
    n_pairs = 20000
    z0_pairs = torch.randn(n_pairs, 512, device="cpu")
    z1_pairs = torch.empty_like(z0_pairs)
    with torch.no_grad():
        for s in range(0, n_pairs, 512):
            e = min(s + 512, n_pairs)
            z1_pairs[s:e] = sample_heun_ode(ema, z0_pairs[s:e].to(device), steps=30).cpu()

    rf2 = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=384, depth=12, heads=6).to(device)
    rf2.load_state_dict(ema.state_dict())
    rf2_ema = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=384, depth=12, heads=6).to(device)
    rf2_ema.load_state_dict(rf2.state_dict())
    opt_rf = torch.optim.AdamW(rf2.parameters(), lr=1.5e-4, weight_decay=1e-4)
    sched_rf = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rf, T_max=args.reflow_steps, eta_min=1e-5)
    z0_dev, z1_dev = z0_pairs.to(device), z1_pairs.to(device)
    for step in range(1, args.reflow_steps + 1):
        idx = torch.randint(0, n_pairs, (bs,), device=device)
        z0 = z0_dev[idx]; z1 = z1_dev[idx]
        t = torch.rand(bs, device=device)
        zt = (1.0 - t[:, None]) * z0 + t[:, None] * z1
        v_tgt = z1 - z0
        opt_rf.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            v_pred = rf2(zt, t)
            loss = (((v_pred - v_tgt) ** 2) * w_energy[None, :]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rf2.parameters(), 1.0)
        opt_rf.step(); sched_rf.step()
        with torch.no_grad():
            for pe, p in zip(rf2_ema.parameters(), rf2.parameters()):
                pe.lerp_(p, 0.004)
        if step % 6000 == 0 or step == args.reflow_steps:
            print(f"  [KT-4 Reflow-2] step {step:5d}/{args.reflow_steps} | loss={loss.item():.4f}", flush=True)
    rf2_ema.eval()

    reflow_eval = {}
    rf2_4nfe_meshes = None
    for nfe in (2, 4, 8, 16):
        m_rf, meshes_rf = eval_3seed_256(
            lambda m, z0, _s=nfe: sample_euler_ode(m, z0, steps=_s), rf2_ema, decode_fn, fast_inr,
            gt_ref_256, M_rr, V_dev, mu_dev, z_std_dev, f"Reflow2-{nfe}NFE", device, amp_dtype
        )
        reflow_eval[f"nfe_{nfe}"] = m_rf
        if nfe == 4:
            rf2_4nfe_meshes = meshes_rf

    # 4. Zero-Shot 3D Spatial Swap + 30-Step Seam Polish
    swap_res, swap_rows, swap_titles = run_spatial_swap_and_seam_polish(fast_inr, p2_ds["val_codes"], device, amp_dtype, n_pairs=16)

    # 5. Strict 10-View & Side-by-Side Visual Audits
    p_t_10v = save_10view_audit_sheet(
        teacher_meshes[:4], [f"Teacher #{i}" for i in range(4)],
        os.path.join(vis_dir, "kt4_3d_uncond_teacher_10view.png"),
        suptitle=f"KT-4 Strict 10-View Audit: Unconditional 12L DiT Teacher (59 NFE, {winner})",
    )
    p_rf_10v = save_10view_audit_sheet(
        rf2_4nfe_meshes[:4], [f"RF2-4NFE #{i}" for i in range(4)],
        os.path.join(vis_dir, "kt4_3d_uncond_reflow2_4nfe_10view.png"),
        suptitle=f"KT-4 Strict 10-View Audit: Unconditional Reflow-2 (4 NFE, {winner})",
    )
    p_swap = save_method_comparison_grid(
        ["Donor A (Upper)", "Donor B (Lower)", "Zero-Shot Raw Swap", "30-Step Seam Polish"],
        swap_rows, swap_titles,
        os.path.join(vis_dir, "kt4_3d_spatial_swap_comparison.png"),
        suptitle="KT-4 3D Spatial Anchor Part-Swap: Raw Zero-Shot vs 30-Step Seam-Only Eikonal Polish",
    )

    stop_a2_triggered = (m_teacher["mean_single_comp_pct"] < 65.0) or (m_teacher["mean_1nna_pct"] > 60.0)
    iclr_a2_pass = (m_teacher["mean_single_comp_pct"] >= 70.0) and (47.0 <= m_teacher["mean_1nna_pct"] <= 55.0) and (m_teacher["mean_cov_pct"] >= 50.0)

    verdicts = {
        "winning_3d_pipeline": winner,
        "train_chairs_used": int(N),
        "teacher_1nna_pct": m_teacher["mean_1nna_pct"],
        "teacher_cov_pct": m_teacher["mean_cov_pct"],
        "teacher_1comp_pct": m_teacher["mean_single_comp_pct"],
        "reflow2_4nfe_1nna_pct": reflow_eval["nfe_4"]["mean_1nna_pct"],
        "reflow2_4nfe_1comp_pct": reflow_eval["nfe_4"]["mean_single_comp_pct"],
        "stop_a2_triggered": bool(stop_a2_triggered),
        "iclr_stop_a2_target_pass": bool(iclr_a2_pass),
        "seam_polish_1comp_pct": swap_res["polish30_1comp_pct"],
        "seam_polish_ge50_pass": swap_res["seam_polish_ge50_pass"],
    }

    final_metrics = {
        "teacher_59nfe_3seed256": m_teacher,
        "reflow2_3seed256": reflow_eval,
        "spatial_swap_seam_polish": swap_res,
        "dit_peak_vram_gb": dit_vram,
        "verdicts": verdicts,
        "visual_audits": {"teacher_10v": p_t_10v, "rf2_4nfe_10v": p_rf_10v, "swap_grid": p_swap},
    }
    save_run_record(
        run_logs_dir=args.run_logs_dir,
        week_tag="KT4",
        run_id="3d_uncond_gen_and_seam",
        metrics=final_metrics,
        command=" ".join(sys.argv),
        wall_clock_sec=time.time() - t_total,
        split_name="shapenetsdf_chair_3seed_256_128mc",
        eval_n=256,
    )
    print("\n================ KT-4 SUMMARY VERDICTS ================", flush=True)
    print(json.dumps(verdicts, indent=2), flush=True)


if __name__ == "__main__":
    main()
