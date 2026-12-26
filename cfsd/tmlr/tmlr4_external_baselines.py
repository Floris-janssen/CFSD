"""TMLR-4 (Stage 2C Upgraded): Four External 3D SDF Baselines on Exact 677-Chair Unseen Split & 3-Seed N=256 (Unit-Cube [-0.5, 0.5]^3).

Evaluates four published baseline families under the EXACT SAME EPFL-IVRL/ShapeNetSDF 677-chair unseen split,
unit_cube_[-0.5,0.5] normalization, symmetric 16k F@1%, 128^3 Narrowband MC, and 3-seed N=256 (ddof=1) protocol:
  1. Spatial Functa / FiLM Shift-Modulated INR (Bauer et al., ICML 2023) — 512-D + 1D DiT
  2. Explicit Native 3D Triplane SDF KL-VAE (Diffusion-SDF / Chou et al., ICCV 2023 style) — 512-D + 1D DiT
  3. HyperDiffusion Direct Raw-MLP Weight Diffusion (Erkoc et al., ICCV 2023) — 8,641-D + 1D DiT
  4. Pretrained Localized Bilinear mLoRA-Asym (Yang et al., CVPR 2026) — 1,792-D -> 512-D + 1D DiT (reuses Stage 1A P1 ckpt!)

Includes isfinite() early-stop guards, matched-pool TrainNN (256 vs 256 x 20 draws), unbiased ddof=1 stds,
exact training GPU-hours, peak VRAM, latent ms, E2E 128^3 NB MC ms, and 8 uncurated PLYs per baseline.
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
from torch.utils.data import DataLoader, TensorDataset
import trimesh

from cfsd.io_utils import cleanup_gpu, get_device_and_amp, load_yaml_config, make_grad_scaler, safe_load, safe_torch_save
from cfsd.metrics import surface_eikonal_mae
from cfsd.models.uncond_dit_1d import UncondSpectralDiT1D, sample_heun_ode
from cfsd.option_a.kt2_3d_conceptual_and_vram import (
    PretrainedBilinearMLoRA3DINR,
    fit_phase2_3d_generic,
    train_phase1_3d_baseline,
)
from cfsd.rebuttal.w1_full_eval_and_latency import extract_mesh_narrowband
from cfsd.rebuttal.w4_external_baselines import (
    CompactHyperMLP,
    ExplicitTriplaneSDFVAE,
    SpatialFunctaINR,
    _fit_generic_sdf_codes,
)
from cfsd.tmlr.metrics_unitcube import (
    COORD_SCALE_TAG,
    compute_mmd_cov_1nna_unitcube,
    mesh_topology_stats,
    pairwise_chamfer_unitcube,
    to_unit_cube,
    voxel_jsd_28_unitcube,
)
from cfsd.tmlr.run_logger import peak_vram_gb, reset_vram, save_run_record
from cfsd.tmlr.tmlr1_full64_rep_and_vae import eval_all677_unitcube, load_all_val_gt_surf, set_seed
from cfsd.tmlr.tmlr2_full64_dit_reflow_edit import build_spectral_transform, train_uncond_dit
from cfsd.tmlr.tmlr_tier2_stage1a_warning import matched_pool_train_nn
from cfsd.tmlr.tmlr_tier2_stage1b_calibrations import eval_seeds_ddof1
from cfsd.trainers.phase1_trainer import _kmeans_3d_anchors


def load_n_train_chairs(idx_d: dict, max_n: int = 2048):
    gts, sfs, uns = [], [], []
    tot = 0
    for sh in idx_d["splits"]["train"]["shards"]:
        d = safe_load(sh["shard_pt"])
        gts.append(d["gt"].float()); sfs.append(d["surf"].float()); uns.append(d["unif"].float())
        tot += d["gt"].shape[0]
        if tot >= max_n:
            break
    return torch.cat(gts)[:max_n], torch.cat(sfs)[:max_n], torch.cat(uns)[:max_n]


def measure_infer_vram_and_ms(inr_mod, sample_code_1: torch.Tensor, device="cuda", amp_dtype=torch.bfloat16):
    cleanup_gpu(); reset_vram()
    ms_list = []
    for _ in range(4):
        _, g_ms, mc_ms, _ = extract_mesh_narrowband(inr_mod, sample_code_1.to(device).float(), res=128, coarse_res=32, amp_dtype=amp_dtype)
        ms_list.append(g_ms + mc_ms)
    return peak_vram_gb(), round(float(np.mean(ms_list[1:])), 2)


def run_spatial_functa_baseline(tr_gt, tr_sf, tr_un, va_gt, va_sf, va_un, gt_ref_256_uc, va_other_uc, tr_gt_uc, M_rr_uc,
                                out_dir: str, device="cuda", amp_dtype=torch.bfloat16):
    os.makedirs(out_dir, exist_ok=True)
    rep_p = os.path.join(out_dir, "report.json")
    if os.path.exists(rep_p):
        print("  [TMLR-4 SpatialFuncta] Loaded cached report.", flush=True)
        return json.load(open(rep_p))
    print("\n--- [TMLR-4.1] Spatial Functa / FiLM 512-D (Bauer et al., ICML 2023) ---", flush=True)
    t_gpu0 = time.time()
    model = SpatialFunctaINR(hidden_dim=384, num_hidden=3, num_anchors=8, code_dim=512).to(device)
    p1_p = os.path.join(out_dir, "p1_functa.pt")
    if os.path.exists(p1_p):
        ck = safe_load(p1_p, map_location=device)
        model.load_state_dict(ck["sd"]); model.eval()
        z_mean = ck["z_mean"].to(device)
    else:
        N_p1 = 1024
        z_bank = nn.Parameter(torch.zeros(N_p1, 512, device=device))
        opt = torch.optim.AdamW([{"params": model.parameters(), "lr": 1.5e-3, "weight_decay": 1e-4},
                                 {"params": [z_bank], "lr": 1.5e-2, "weight_decay": 1e-3}])
        steps = 10000
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
        scaler = make_grad_scaler(enabled=(amp_dtype == torch.float16))
        use_amp = (amp_dtype in (torch.float16, torch.bfloat16))
        gt_d, sf_d, un_d = tr_gt[:N_p1].to(device), tr_sf[:N_p1].to(device), tr_un[:N_p1].to(device)
        model.train()
        for st in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            bi = torch.randint(0, N_p1, (32,), device=device)
            z = z_bank[bi]
            ig = torch.randint(0, gt_d.shape[1], (1024,), device=device)
            is_ = torch.randint(0, sf_d.shape[1], (1024,), device=device)
            iu = torch.randint(0, un_d.shape[1], (512,), device=device)
            pg, ps, ss, pu, su = gt_d[bi][:, ig], sf_d[bi][:, is_, :3], sf_d[bi][:, is_, 3:], un_d[bi][:, iu, :3], un_d[bi][:, iu, 3:]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                lz = model(pg, z).abs().mean()
                ds_ = model(ps, z) - ss
                ls = (ds_.abs() * torch.where((ss < 0) & (ds_ > 0), 2.8, 1.0)).mean()
                lu = F.l1_loss(model(pu, z), su)
                loss = 3.5 * lz + 2.5 * ls + lu + 3e-4 * z.pow(2).mean()
            if not torch.isfinite(loss):
                print(f"  [SpatialFuncta P1] EARLY STOP non-finite loss at {st}", flush=True)
                break
            old_sc = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            if (not scaler.is_enabled()) or (scaler.get_scale() >= old_sc):
                sched.step()
            if st % 2500 == 0 or st == steps:
                print(f"  [SpatialFuncta P1] step {st}/{steps} | ZeroL1={lz.item():.5f}", flush=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        z_mean = z_bank.detach().mean(0, keepdim=True)
        safe_torch_save({"sd": model.state_dict(), "z_mean": z_mean.cpu()}, p1_p)

    def _fit_split(gx, sx, ux, tag, steps_n):
        c_p = os.path.join(out_dir, f"codes_{tag}.pt")
        if os.path.exists(c_p):
            return safe_load(c_p)
        outs = []
        for s in range(0, gx.shape[0], 128):
            e = min(gx.shape[0], s + 128)
            th = _fit_generic_sdf_codes(model, z_mean.expand(e - s, -1), gx[s:e], sx[s:e], ux[s:e], steps=steps_n, device=device, amp_dtype=amp_dtype)
            outs.append(th.cpu())
            if (s // 128) % 4 == 0 or e == gx.shape[0]:
                print(f"  [SpatialFuncta P2 {tag}] {e}/{gx.shape[0]}", flush=True)
        res_t = torch.cat(outs, dim=0)
        safe_torch_save(res_t, c_p)
        return res_t

    tr_z = _fit_split(tr_gt, tr_sf, tr_un, f"tr{tr_gt.shape[0]}", 1200)
    va_z = _fit_split(va_gt, va_sf, va_un, "va677", 1200)
    recon = eval_all677_unitcube(model, va_z, va_gt, va_sf, "SpatialFuncta-677", device, amp_dtype)
    inf_vram, e2e_ms = measure_infer_vram_and_ms(model, va_z[:1], device, amp_dtype)

    spec = build_spectral_transform(tr_z, gn_weights=None, whiten_p=0.0, device=device)
    ema, _, dit_vram = train_uncond_dit(spec["Z_norm"], spec["w_energy"], os.path.join(out_dir, "dit_functa.pt"), "DiT-SpatialFuncta", steps=30000, device=device, amp_dtype=amp_dtype)
    gen, pcs_s101 = eval_seeds_ddof1(
        lambda m, z0: sample_heun_ode(m, z0, steps=30, amp_dtype=amp_dtype), ema, spec, lambda z: z,
        model, gt_ref_256_uc, M_rr_uc, (101, 202, 303), "SpatialFuncta-59NFE",
        export_dir=os.path.join(out_dir, "meshes"), device=device, amp_dtype=amp_dtype,
    )
    nn_m = matched_pool_train_nn(pcs_s101, tr_gt_uc, va_other_uc, n_draws=20, device=device)
    rep = {
        "method": "Spatial Functa / FiLM (ICML 2023)", "latent_dim": 512, "coord_scale": COORD_SCALE_TAG,
        "train_n": int(tr_gt.shape[0]), "train_gpu_hours": round((time.time() - t_gpu0) / 3600.0, 3),
        "dit_peak_vram_gb": dit_vram, "infer_peak_vram_gb": inf_vram, "e2e_128_nb_ms": e2e_ms,
        "recon_all677": recon, "gen_3seed256_ddof1": gen, "nn_audit": nn_m,
    }
    with open(rep_p, "w") as f:
        json.dump(rep, f, indent=2)
    return rep


def run_explicit_triplane_baseline(tr_gt, tr_sf, tr_un, va_gt, va_sf, va_un, gt_ref_256_uc, va_other_uc, tr_gt_uc, M_rr_uc,
                                   out_dir: str, device="cuda", amp_dtype=torch.bfloat16):
    os.makedirs(out_dir, exist_ok=True)
    rep_p = os.path.join(out_dir, "report.json")
    if os.path.exists(rep_p):
        print("  [TMLR-4 TriplaneSDF] Loaded cached report.", flush=True)
        return json.load(open(rep_p))
    print("\n--- [TMLR-4.2] Explicit 3D Triplane SDF KL-VAE 512-D (Diffusion-SDF style) ---", flush=True)
    t_gpu0 = time.time()
    tri = ExplicitTriplaneSDFVAE(latent_dim=512, plane_ch=16).to(device)
    ck_p = os.path.join(out_dir, "triplane_vae.pt")
    use_amp = (amp_dtype in (torch.float16, torch.bfloat16))
    if os.path.exists(ck_p):
        tri.load_state_dict(safe_load(ck_p, map_location=device)); tri.eval()
    else:
        opt = torch.optim.AdamW(tri.parameters(), lr=1e-3, weight_decay=1e-4)
        epochs = 60
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
        scaler = make_grad_scaler(enabled=(amp_dtype == torch.float16))
        dl = DataLoader(TensorDataset(tr_gt, tr_sf, tr_un), batch_size=32, shuffle=True, drop_last=True)
        tri.train()
        aborted = False
        for ep in range(1, epochs + 1):
            kl_w = 1e-4 * min(1.0, ep / 10.0)
            for gb, sb, ub in dl:
                gb, sb, ub = gb.to(device), sb.to(device), ub.to(device)
                ig = torch.randint(0, gb.shape[1], (1024,), device=device)
                is_ = torch.randint(0, sb.shape[1], (1024,), device=device)
                iu = torch.randint(0, ub.shape[1], (512,), device=device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    mu, lv = tri.encode(gb[:, ::4, :])
                    z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
                    planes = tri.decode_planes(z)
                    lz = tri.query_planes(planes, gb[:, ig]).abs().mean()
                    ls = (tri.query_planes(planes, sb[:, is_, :3]) - sb[:, is_, 3:]).abs().mean()
                    lu = (tri.query_planes(planes, ub[:, iu, :3]) - ub[:, iu, 3:]).abs().mean()
                    kl = -0.5 * torch.mean(1.0 + lv - mu.pow(2) - lv.exp())
                    loss = 3.5 * lz + 2.5 * ls + lu + kl_w * kl
                if not torch.isfinite(loss):
                    print(f"  [TriplaneSDF VAE] EARLY STOP non-finite loss at ep {ep}", flush=True)
                    aborted = True; break
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(tri.parameters(), 2.0)
                scaler.step(opt); scaler.update()
            if aborted:
                break
            sched.step()
            if ep % 15 == 0 or ep == epochs:
                print(f"  [TriplaneSDF VAE] ep {ep:02d}/{epochs} | ZeroL1={lz.item():.5f}", flush=True)
        tri.eval()
        safe_torch_save(tri.state_dict(), ck_p)

    with torch.no_grad():
        tr_z = torch.cat([tri.encode(tr_gt[s:s + 64, ::4, :].to(device))[0].reshape(-1, 512).cpu() for s in range(0, tr_gt.shape[0], 64)])
        va_z = torch.cat([tri.encode(va_gt[s:s + 64, ::4, :].to(device))[0].reshape(-1, 512).cpu() for s in range(0, va_gt.shape[0], 64)])

    recon = eval_all677_unitcube(tri, va_z, va_gt, va_sf, "TriplaneSDF-677", device, amp_dtype)
    inf_vram, e2e_ms = measure_infer_vram_and_ms(tri, va_z[:1], device, amp_dtype)

    spec = build_spectral_transform(tr_z, gn_weights=None, whiten_p=0.0, device=device)
    ema, _, dit_vram = train_uncond_dit(spec["Z_norm"], spec["w_energy"], os.path.join(out_dir, "dit_triplane.pt"), "DiT-TriplaneSDF", steps=30000, device=device, amp_dtype=amp_dtype)
    gen, pcs_s101 = eval_seeds_ddof1(
        lambda m, z0: sample_heun_ode(m, z0, steps=30, amp_dtype=amp_dtype), ema, spec, lambda z: z,
        tri, gt_ref_256_uc, M_rr_uc, (101, 202, 303), "TriplaneSDF-59NFE",
        export_dir=os.path.join(out_dir, "meshes"), device=device, amp_dtype=amp_dtype,
    )
    nn_m = matched_pool_train_nn(pcs_s101, tr_gt_uc, va_other_uc, n_draws=20, device=device)
    rep = {
        "method": "Explicit Triplane SDF VAE (Diffusion-SDF style)", "latent_dim": 512, "coord_scale": COORD_SCALE_TAG,
        "train_n": int(tr_gt.shape[0]), "train_gpu_hours": round((time.time() - t_gpu0) / 3600.0, 3),
        "dit_peak_vram_gb": dit_vram, "infer_peak_vram_gb": inf_vram, "e2e_128_nb_ms": e2e_ms,
        "recon_all677": recon, "gen_3seed256_ddof1": gen, "nn_audit": nn_m,
    }
    with open(rep_p, "w") as f:
        json.dump(rep, f, indent=2)
    return rep


def run_hyperdiffusion_baseline(tr_gt, tr_sf, tr_un, va_gt, va_sf, va_un, gt_ref_256_uc, va_other_uc, tr_gt_uc, M_rr_uc,
                                out_dir: str, device="cuda", amp_dtype=torch.bfloat16):
    os.makedirs(out_dir, exist_ok=True)
    rep_p = os.path.join(out_dir, "report.json")
    if os.path.exists(rep_p):
        print("  [TMLR-4 HyperDiffusion] Loaded cached report.", flush=True)
        return json.load(open(rep_p))
    print("\n--- [TMLR-4.3] HyperDiffusion Raw-MLP 8,641-D (Erkoc et al., ICCV 2023) ---", flush=True)
    t_gpu0 = time.time()
    hmlp = CompactHyperMLP().to(device).eval()
    g0 = torch.Generator(device=device).manual_seed(42)
    w_init = torch.randn(1, CompactHyperMLP.TOTAL_DIM, generator=g0, device=device) * 0.08

    def _fit_w(gx, sx, ux, tag, steps_n):
        c_p = os.path.join(out_dir, f"weights_{tag}.pt")
        if os.path.exists(c_p):
            return safe_load(c_p)
        outs = []
        for s in range(0, gx.shape[0], 128):
            e = min(gx.shape[0], s + 128)
            th = _fit_generic_sdf_codes(hmlp, w_init.expand(e - s, -1), gx[s:e], sx[s:e], ux[s:e], steps=steps_n, lr=1.5e-2, reg_w=5e-3, device=device, amp_dtype=amp_dtype)
            outs.append(th.cpu())
            if (s // 128) % 4 == 0 or e == gx.shape[0]:
                print(f"  [HyperDiffusion Fit {tag}] {e}/{gx.shape[0]}", flush=True)
        res_t = torch.cat(outs, dim=0)
        safe_torch_save(res_t, c_p)
        return res_t

    tr_w = _fit_w(tr_gt, tr_sf, tr_un, f"tr{tr_gt.shape[0]}", 1200)
    va_w = _fit_w(va_gt, va_sf, va_un, "va677", 1200)
    recon = eval_all677_unitcube(hmlp, va_w, va_gt, va_sf, "HyperDiffusion-677", device, amp_dtype)
    inf_vram, e2e_ms = measure_infer_vram_and_ms(hmlp, va_w[:1], device, amp_dtype)

    pad_n = 8704 - CompactHyperMLP.TOTAL_DIM
    tr_pad = F.pad(tr_w, (0, pad_n))
    mu = tr_pad.mean(0, keepdim=True)
    std = tr_pad.std(0, keepdim=True).clamp_min(1e-4)
    Z_norm = ((tr_pad - mu) / std).to(device)
    dit_p = os.path.join(out_dir, "dit_hyperdiff.pt")
    dit = UncondSpectralDiT1D(n_tokens=16, tok_dim=544, dim=384, depth=10, heads=6).to(device)
    ema = UncondSpectralDiT1D(n_tokens=16, tok_dim=544, dim=384, depth=10, heads=6).to(device)
    ema.load_state_dict(dit.state_dict())
    use_amp = (amp_dtype in (torch.float16, torch.bfloat16))
    reset_vram()
    if os.path.exists(dit_p):
        ema.load_state_dict(safe_load(dit_p, map_location=device)["ema"]); ema.eval()
    else:
        opt = torch.optim.AdamW(dit.parameters(), lr=3e-4, weight_decay=1e-4)
        steps = 30000
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
        scaler = make_grad_scaler(enabled=(amp_dtype == torch.float16))
        for st in range(1, steps + 1):
            idx = torch.randint(0, Z_norm.shape[0], (128,), device=device)
            z1 = Z_norm[idx]; z0 = torch.randn_like(z1)
            t = torch.sigmoid(torch.randn(128, device=device) * 0.8)
            zt = (1.0 - t[:, None]) * z0 + t[:, None] * z1
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                loss = F.mse_loss(dit(zt, t), z1 - z0)
            if not torch.isfinite(loss):
                print(f"  [HyperDiffusion DiT] EARLY STOP non-finite loss at {st}", flush=True)
                break
            old_sc = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(dit.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            if (not scaler.is_enabled()) or (scaler.get_scale() >= old_sc):
                sched.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), dit.parameters()):
                    pe.lerp_(p, 0.002)
            if st % 5000 == 0 or st == steps:
                print(f"  [HyperDiffusion DiT] step {st}/{steps} | loss={loss.item():.4f}", flush=True)
        ema.eval()
        safe_torch_save({"ema": ema.state_dict()}, dit_p)
    dit_vram = peak_vram_gb()

    mu_d, std_d = mu.to(device), std.to(device)
    mesh_dir = os.path.join(out_dir, "meshes"); os.makedirs(mesh_dir, exist_ok=True)
    seed_metrics, lat_ms_l, e2e_ms_l, pcs_s101 = [], [], [], None
    for seed in (101, 202, 303):
        g = torch.Generator(device=device).manual_seed(seed)
        z0 = torch.randn(256, 8704, generator=g, device=device)
        torch.cuda.synchronize(); t_l = time.perf_counter()
        z_gen = sample_heun_ode(ema, z0, steps=30, amp_dtype=amp_dtype) * std_d + mu_d
        w_gen = z_gen[:, :CompactHyperMLP.TOTAL_DIM]
        torch.cuda.synchronize(); lat_ms = (time.perf_counter() - t_l) * 1000.0 / 256.0
        lat_ms_l.append(lat_ms)
        pcs_uc, c1s, g99s, eiks, valids = [], [], [], [], []
        mc_tot = 0.0
        for i in range(256):
            m, gm, mm, _ = extract_mesh_narrowband(hmlp, w_gen[i:i + 1], res=128, coarse_res=32, amp_dtype=amp_dtype)
            mc_tot += (gm + mm)
            if seed == 101 and i < 8 and m is not None:
                m.export(os.path.join(mesh_dir, f"sample_{i:02d}.ply"))
            if m is not None and len(m.faces) > 0:
                valids.append(1.0)
                pts_r, _ = trimesh.sample.sample_surface(m, 2048); pcs_uc.append(to_unit_cube(pts_r))
                _, c1, g99 = mesh_topology_stats(m); c1s.append(c1); g99s.append(g99)
                if i % 8 == 0:
                    eiks.append(float(surface_eikonal_mae(hmlp, w_gen[i:i + 1], pts_r[:1024])))
            else:
                valids.append(0.0); pcs_uc.append(np.zeros((2048, 3), dtype=np.float32)); c1s.append(0.0); g99s.append(0.0)
        e2e_ms_l.append(lat_ms + mc_tot / 256.0)
        pcs_uc = np.stack(pcs_uc, axis=0)
        if seed == 101:
            pcs_s101 = pcs_uc
        mmd, cov, nna = compute_mmd_cov_1nna_unitcube(pairwise_chamfer_unitcube(pcs_uc, pcs_uc, device), M_rr_uc, pairwise_chamfer_unitcube(pcs_uc, gt_ref_256_uc, device))
        jsd = voxel_jsd_28_unitcube(pcs_uc, gt_ref_256_uc)
        seed_metrics.append({"seed": seed, "1nna_pct": round(nna * 100, 2), "cov_pct": round(cov * 100, 2), "mmd_x1e3": round(mmd * 1e3, 4),
                             "voxel_jsd_28": round(jsd, 5), "single_comp_pct": round(float(np.mean(c1s)) * 100, 2),
                             "main_comp_ge99pct": round(float(np.mean(g99s)) * 100, 2), "valid_mesh_pct": round(float(np.mean(valids)) * 100, 2),
                             "surface_eikmae": round(float(np.nanmean(eiks)), 4) if eiks else float("nan")})
    gen = {
        "coord_scale": COORD_SCALE_TAG, "std_ddof": 1,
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
        "mean_eikmae": round(float(np.nanmean([s["surface_eikmae"] for s in seed_metrics])), 4),
        "mean_valid_mesh_pct": round(float(np.mean([s["valid_mesh_pct"] for s in seed_metrics])), 2),
        "latent_ms_per_shape": round(float(np.mean(lat_ms_l)), 3),
        "e2e_128_narrowband_ms_per_shape": round(float(np.mean(e2e_ms_l)), 2),
        "per_seed": seed_metrics,
    }
    nn_m = matched_pool_train_nn(pcs_s101, tr_gt_uc, va_other_uc, n_draws=20, device=device)
    print(f"  [HyperDiffusion Gen] 1-NNA={gen['mean_1nna_pct']}±{gen['std_1nna_pct']}% COV={gen['mean_cov_pct']}% JSD={gen['mean_jsd']} 1C={gen['mean_single_comp_pct']}% Valid={gen['mean_valid_mesh_pct']}%", flush=True)
    rep = {
        "method": "HyperDiffusion Raw-MLP (ICCV 2023)", "latent_dim": CompactHyperMLP.TOTAL_DIM, "coord_scale": COORD_SCALE_TAG,
        "train_n": int(tr_gt.shape[0]), "train_gpu_hours": round((time.time() - t_gpu0) / 3600.0, 3),
        "dit_peak_vram_gb": dit_vram, "infer_peak_vram_gb": inf_vram, "e2e_128_nb_ms": e2e_ms,
        "recon_all677": recon, "gen_3seed256_ddof1": gen, "nn_audit": nn_m,
    }
    with open(rep_p, "w") as f:
        json.dump(rep, f, indent=2)
    return rep


def run_mlora_asym_677_baseline(tr_gt, tr_sf, tr_un, va_gt, va_sf, va_un, gt_ref_256_uc, va_other_uc, tr_gt_uc, M_rr_uc,
                                mlora_p1_ckpt: str, cfg: dict, out_dir: str, device="cuda", amp_dtype=torch.bfloat16):
    os.makedirs(out_dir, exist_ok=True)
    rep_p = os.path.join(out_dir, "report.json")
    if os.path.exists(rep_p):
        print("  [TMLR-4 mLoRA-Asym] Loaded cached report.", flush=True)
        return json.load(open(rep_p))
    print("\n--- [TMLR-4.4] Pretrained Localized Bilinear mLoRA-Asym (CVPR 2026) on ALL 677 + DiT ---", flush=True)
    t_gpu0 = time.time()
    surf_pool = tr_gt[:, ::16, :].reshape(-1, 3).float().cpu().numpy()
    init_mu = _kmeans_3d_anchors(surf_pool, k=8)
    ml_model = PretrainedBilinearMLoRA3DINR(
        hidden_dim=384, num_hidden=3, r_in=32, r_global=40, num_anchors=8, r_local=20,
        k_global=512, k_local=160, init_anchors_mu=init_mu,
    ).to(device)
    if os.path.exists(mlora_p1_ckpt):
        d_ck = safe_load(mlora_p1_ckpt, map_location=device)
        ml_model.load_state_dict(d_ck["state_dict"]); ml_model.eval()
        for _p in ml_model.parameters():
            _p.requires_grad_(False)
        ml_mean = d_ck["train_code_mean"].float()
        p1_sec = d_ck.get("p1_sec", 0.0)
        print(f"  [mLoRA-Asym] Reused cached P1: {mlora_p1_ckpt}", flush=True)
    else:
        print(f"  [mLoRA-Asym] Missing {mlora_p1_ckpt} -> training 12,000 Phase 1 steps...", flush=True)
        ml_mean, p1_sec = train_phase1_3d_baseline(ml_model, tr_gt, tr_sf, tr_un, cfg["phase1"], "mLoRA-Asym-1792", is_bilinear=True, steps=12000, device=device)
        safe_torch_save({"state_dict": ml_model.state_dict(), "train_code_mean": ml_mean, "p1_sec": p1_sec}, mlora_p1_ckpt)

    def _fit_ml(gx, sx, ux, tag, steps_n):
        c_p = os.path.join(out_dir, f"codes_{tag}.pt")
        if os.path.exists(c_p):
            return safe_load(c_p)
        outs = []
        for s in range(0, gx.shape[0], 128):
            e = min(gx.shape[0], s + 128)
            th = fit_phase2_3d_generic(ml_model, gx[s:e], sx[s:e], ux[s:e], ml_mean, cfg["phase2"], is_bilinear=True, steps=steps_n, device=device, amp_dtype=amp_dtype)
            outs.append(th.cpu())
            print(f"  [mLoRA-Asym P2 {tag}] {e}/{gx.shape[0]}", flush=True)
        res_t = torch.cat(outs, dim=0); safe_torch_save(res_t, c_p)
        return res_t

    tr_c = _fit_ml(tr_gt, tr_sf, tr_un, f"tr{tr_gt.shape[0]}", 1200)
    va_c = _fit_ml(va_gt, va_sf, va_un, "va677", 1200)
    recon = eval_all677_unitcube(ml_model, va_c, va_gt, va_sf, "mLoRA-Asym-677", device, amp_dtype)
    inf_vram, e2e_ms = measure_infer_vram_and_ms(ml_model, va_c[:1], device, amp_dtype)

    mu = tr_c.mean(0, keepdim=True); cs = tr_c.std(0, keepdim=True).clamp_min(1e-5)
    tr_n = (tr_c - mu) / cs
    _, _, Vh = torch.linalg.svd(tr_n.to(device), full_matrices=False)
    V512 = Vh[:512].cpu()
    tr_z512 = tr_n @ V512.T
    spec = build_spectral_transform(tr_z512, gn_weights=None, whiten_p=0.0, device=device)
    ema, _, dit_vram = train_uncond_dit(spec["Z_norm"], spec["w_energy"], os.path.join(out_dir, "dit_mlora.pt"), "DiT-mLoRA-Asym", steps=30000, device=device, amp_dtype=amp_dtype)
    V512_d, mu_d, cs_d = V512.to(device), mu.to(device), cs.to(device)
    gen, pcs_s101 = eval_seeds_ddof1(
        lambda m, z0: sample_heun_ode(m, z0, steps=30, amp_dtype=amp_dtype), ema, spec,
        lambda z: (z @ V512_d) * cs_d + mu_d, ml_model, gt_ref_256_uc, M_rr_uc, (101, 202, 303),
        "mLoRA-Asym-59NFE", export_dir=os.path.join(out_dir, "meshes"), device=device, amp_dtype=amp_dtype,
    )
    nn_m = matched_pool_train_nn(pcs_s101, tr_gt_uc, va_other_uc, n_draws=20, device=device)
    rep = {
        "method": "Pretrained Localized mLoRA-Asym (CVPR 2026)", "latent_dim": 1792, "coord_scale": COORD_SCALE_TAG,
        "train_n": int(tr_gt.shape[0]), "train_gpu_hours": round((time.time() - t_gpu0) / 3600.0 + p1_sec / 3600.0, 3),
        "dit_peak_vram_gb": dit_vram, "infer_peak_vram_gb": inf_vram, "e2e_128_nb_ms": e2e_ms,
        "recon_all677": recon, "gen_3seed256_ddof1": gen, "nn_audit": nn_m,
    }
    with open(rep_p, "w") as f:
        json.dump(rep, f, indent=2)
    return rep


def run_cfsd_parity_rows(tr_gt, tr_sf, tr_un, va_gt, va_sf, va_un, gt_ref_256_uc, va_other_uc, tr_gt_uc, M_rr_uc,
                         work_ckpts_dir: str, p2_cache_dir: str, cfg: dict, out_dir: str,
                         n_tr: int = 2048, dit_steps: int = 30000, device="cuda", amp_dtype=torch.bfloat16):
    """Option A matched-budget CFSD parity rows (Direct-WA-512 & 2-Stage WA-1792 VAE at identical N_tr & DiT steps)."""
    from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
    from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
    from cfsd.tmlr.metrics_unitcube import canonical_df_from_tempered
    from cfsd.tmlr.tmlr1_full64_rep_and_vae import train_and_eval_uncond_vae_full
    from cfsd.trainers.phase2_fitter import fit_batch_cores_and_fp32_fisher

    os.makedirs(out_dir, exist_ok=True)
    out = {}

    # Parity Row 1: Direct-WA-512 @ (n_tr, dit_steps)
    rep_d5 = os.path.join(out_dir, f"report_direct_wa512_n{n_tr}_s{dit_steps}.json")
    if os.path.exists(rep_d5):
        out["cfsd_direct_wa512_parity"] = json.load(open(rep_d5))
    else:
        p1_d5 = os.path.join(work_ckpts_dir, "phase1_direct_wa512.pt")
        d5_full_p = os.path.join(p2_cache_dir, "direct_wa512_full5422_full_fisher.pt")
        if os.path.exists(p1_d5) and os.path.exists(d5_full_p):
            t0 = time.time()
            inr5 = FastLocalizedINR_V4.from_checkpoint(p1_d5, device=device)
            ds5 = safe_load(d5_full_p)
            tr_c5 = ds5["train_codes"][:n_tr].float()
            tr_f5 = ds5["train_fisher"][:n_tr].float()
            gn_5 = tr_f5.mean(dim=0).clamp(0.2, 10.0)
            sp5 = build_spectral_transform(tr_c5, gn_weights=gn_5, whiten_p=0.0, device=device)
            ema5, _, vram5 = train_uncond_dit(sp5["Z_norm"], sp5["w_energy"], os.path.join(out_dir, f"dit_d512_n{n_tr}_{dit_steps}.pt"), f"Parity-D512-{n_tr}", steps=dit_steps, device=device, amp_dtype=amp_dtype)
            gen5, pcs5 = eval_seeds_ddof1(lambda m, z0: sample_heun_ode(m, z0, steps=30, amp_dtype=amp_dtype), ema5, sp5, lambda z: z, inr5, gt_ref_256_uc, M_rr_uc, (101, 202, 303), f"Parity-D512-n{n_tr}-s{dit_steps}", os.path.join(out_dir, "meshes_d512_parity"), device, amp_dtype)
            nn5 = matched_pool_train_nn(pcs5, tr_gt_uc, va_other_uc, n_draws=20, device=device)
            inf_v5, e2e_5 = measure_infer_vram_and_ms(inr5, tr_c5[:1], device, amp_dtype)
            r5 = {"method": f"CFSD Direct-WA-512 (Parity N={n_tr}, {dit_steps//1000}k)", "train_n": n_tr, "dit_steps": dit_steps, "coord_scale": COORD_SCALE_TAG, "train_gpu_hours": round((time.time() - t0) / 3600.0, 3), "dit_peak_vram_gb": vram5, "infer_peak_vram_gb": inf_v5, "e2e_128_nb_ms": e2e_5, "gen_3seed256_ddof1": gen5, "nn_audit": nn5}
            with open(rep_d5, "w") as f:
                json.dump(r5, f, indent=2)
            out["cfsd_direct_wa512_parity"] = r5
        else:
            print(f"  [Parity-D512] SKIP (missing {p1_d5} or {d5_full_p})", flush=True)

    # Parity Row 2: 2-Stage WA-1792 VAE @ (n_tr, dit_steps)
    rep_wa = os.path.join(out_dir, f"report_2stage_wa1792_n{n_tr}_s{dit_steps}.json")
    if os.path.exists(rep_wa):
        out["cfsd_2stage_wa1792_parity"] = json.load(open(rep_wa))
    else:
        p1_wa = os.path.join(work_ckpts_dir, "phase1_wa1792.pt")
        wa_full_p = os.path.join(p2_cache_dir, "p2_wa1792_dataset_full.pt")
        if os.path.exists(p1_wa) and os.path.exists(wa_full_p):
            t0 = time.time()
            inrw = FastLocalizedINR_V4.from_checkpoint(p1_wa, device=device)
            dsw = safe_load(wa_full_p)
            tr_cw = dsw["train_codes"][:n_tr].float()
            cmw, csw = tr_cw.mean(0), tr_cw.std(0).clamp_min(1e-5)
            p2_sub = {
                "code_mean": cmw, "code_std": csw,
                "train_codes": dsw["train_codes"][:n_tr], "val_codes": dsw["val_codes"],
                "train_fisher": dsw["train_fisher"][:n_tr], "val_fisher": dsw["val_fisher"],
            }
            cfg_p3 = dict(cfg["phase3"]); cfg_p3["latent_tokens"] = 32; cfg_p3["latent_ch"] = 16
            vdir = os.path.join(out_dir, f"vae_wa1792_n{n_tr}")
            v_res = train_and_eval_uncond_vae_full(inrw, p2_sub, cfg_p3, va_gt, va_sf, vdir, use_gn=True, use_3d_distill=True, whiten_p=0.50, epochs=60, device=device, amp_dtype=amp_dtype)
            vae = SVDSkipFisherKLVAE(inrw.code_dim, 32, 16, 768, True, -7.0, 512, torch.zeros(512, inrw.code_dim), torch.zeros(inrw.code_dim, 512)).to(device)
            vae.load_state_dict(safe_load(os.path.join(vdir, "best.pt"), map_location=device)["model_state_dict"]); vae.eval()
            tr_nw = ((tr_cw - cmw) / csw).to(device)
            with torch.no_grad():
                tr_zw = torch.cat([vae.encode(tr_nw[s:s + 256])[0].reshape(-1, 512).cpu() for s in range(0, tr_nw.shape[0], 256)])
            spw = build_spectral_transform(tr_zw, gn_weights=None, whiten_p=0.0, device=device)
            emaw, _, vramw = train_uncond_dit(spw["Z_norm"], spw["w_energy"], os.path.join(out_dir, f"dit_2stage_n{n_tr}_{dit_steps}.pt"), f"Parity-2Stage-{n_tr}", steps=dit_steps, device=device, amp_dtype=amp_dtype)
            cm_d, cs_d = cmw.to(device), csw.to(device)
            genw, pcsw = eval_seeds_ddof1(lambda m, z0: sample_heun_ode(m, z0, steps=30, amp_dtype=amp_dtype), emaw, spw, lambda z: vae.decode(z) * cs_d + cm_d, inrw, gt_ref_256_uc, M_rr_uc, (101, 202, 303), f"Parity-2Stage-n{n_tr}-s{dit_steps}", os.path.join(out_dir, "meshes_2stage_parity"), device, amp_dtype)
            nnw = matched_pool_train_nn(pcsw, tr_gt_uc, va_other_uc, n_draws=20, device=device)
            inf_vw, e2e_w = measure_infer_vram_and_ms(inrw, dsw["val_codes"][:1].float(), device, amp_dtype)
            rw = {"method": f"CFSD 2-Stage WA-1792 (Parity N={n_tr}, {dit_steps//1000}k)", "train_n": n_tr, "dit_steps": dit_steps, "coord_scale": COORD_SCALE_TAG, "train_gpu_hours": round((time.time() - t0) / 3600.0, 3), "dit_peak_vram_gb": vramw, "infer_peak_vram_gb": inf_vw, "e2e_128_nb_ms": e2e_w, "recon_all677": v_res, "gen_3seed256_ddof1": genw, "nn_audit": nnw}
            with open(rep_wa, "w") as f:
                json.dump(rw, f, indent=2)
            out["cfsd_2stage_wa1792_parity"] = rw
        else:
            print(f"  [Parity-2Stage] SKIP (missing {p1_wa} or {wa_full_p})", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--mlora_p1_ckpt", type=str, default="/content/work/ckpts/phase1_mlora_asym_1792.pt")
    ap.add_argument("--work_dir", type=str, required=True)
    ap.add_argument("--cfsd_ckpts_dir", type=str, default="/content/work/ckpts")
    ap.add_argument("--cfsd_p2_cache_dir", type=str, default="/content/work/p2_cache")
    ap.add_argument("--n_train", type=int, default=2048, help="Option A budget parity training count")
    ap.add_argument("--dit_steps", type=int, default=30000)
    ap.add_argument("--only", type=str, default="all", help="Comma-separated subset: functa,triplane,hyper,mlora,cfsd_parity or all")
    ap.add_argument("--run_logs_dir", type=str, default=None)
    ap.add_argument("--config", type=str, default="configs/tmlr_uncond.yaml")
    args = ap.parse_args()

    set_seed(42)
    os.makedirs(args.work_dir, exist_ok=True)
    run_logs_dir = args.run_logs_dir or os.path.join(args.work_dir, "run_logs")
    device, amp_dtype, _, _ = get_device_and_amp()
    cfg = load_yaml_config(args.config)
    t_total = time.time()
    n_tr = int(args.n_train)
    sel = set(x.strip() for x in args.only.split(",")) if args.only != "all" else {"functa", "triplane", "hyper", "mlora", "cfsd_parity"}

    idx_d = json.load(open(os.path.join(args.data_dir, "dataset_index.json")))
    tr_gt, tr_sf, tr_un = load_n_train_chairs(idx_d, max_n=n_tr)
    va_gt, va_sf = load_all_val_gt_surf(idx_d)
    va_un = torch.cat([safe_load(sh["shard_pt"])["unif"].float() for sh in idx_d["splits"]["val"]["shards"]], dim=0)

    rng = np.random.default_rng(2026)
    gt_ref_256_uc = np.stack([to_unit_cube(va_gt[16 + i].numpy()[rng.choice(va_gt.shape[1], 2048, replace=False)]) for i in range(256)], 0).astype(np.float32)
    va_other_uc = np.stack([to_unit_cube(va_gt[272 + i].numpy()[rng.choice(va_gt.shape[1], 2048, replace=False)]) for i in range(256)], 0).astype(np.float32)
    tr_gt_uc = np.stack([to_unit_cube(tr_gt[i].numpy()[rng.choice(tr_gt.shape[1], 2048, replace=False)]) for i in range(tr_gt.shape[0])], 0).astype(np.float32)
    M_rr_uc = pairwise_chamfer_unitcube(gt_ref_256_uc, gt_ref_256_uc, device=device)

    res = {"coord_scale": COORD_SCALE_TAG, "std_ddof": 1, "n_train_parity": n_tr, "dit_steps_parity": int(args.dit_steps)}
    if "functa" in sel:
        res["spatial_functa"] = run_spatial_functa_baseline(tr_gt, tr_sf, tr_un, va_gt, va_sf, va_un, gt_ref_256_uc, va_other_uc, tr_gt_uc, M_rr_uc, os.path.join(args.work_dir, "spatial_functa"), device, amp_dtype)
    if "triplane" in sel:
        res["explicit_triplane"] = run_explicit_triplane_baseline(tr_gt, tr_sf, tr_un, va_gt, va_sf, va_un, gt_ref_256_uc, va_other_uc, tr_gt_uc, M_rr_uc, os.path.join(args.work_dir, "explicit_triplane"), device, amp_dtype)
    if "hyper" in sel:
        res["hyperdiffusion"] = run_hyperdiffusion_baseline(tr_gt, tr_sf, tr_un, va_gt, va_sf, va_un, gt_ref_256_uc, va_other_uc, tr_gt_uc, M_rr_uc, os.path.join(args.work_dir, "hyperdiffusion"), device, amp_dtype)
    if "mlora" in sel:
        res["mlora_asym"] = run_mlora_asym_677_baseline(tr_gt, tr_sf, tr_un, va_gt, va_sf, va_un, gt_ref_256_uc, va_other_uc, tr_gt_uc, M_rr_uc, args.mlora_p1_ckpt, cfg, os.path.join(args.work_dir, "mlora_asym"), device, amp_dtype)
    if "cfsd_parity" in sel:
        res["cfsd_parity"] = run_cfsd_parity_rows(tr_gt, tr_sf, tr_un, va_gt, va_sf, va_un, gt_ref_256_uc, va_other_uc, tr_gt_uc, M_rr_uc, args.cfsd_ckpts_dir, args.cfsd_p2_cache_dir, cfg, os.path.join(args.work_dir, "cfsd_parity"), n_tr=n_tr, dit_steps=int(args.dit_steps), device=device, amp_dtype=amp_dtype)
    save_run_record(run_logs_dir, "TMLR4", f"external_3d_baselines_n{n_tr}_s{args.dit_steps}", res, " ".join(sys.argv), time.time() - t_total, "shapenetsdf_chair_677_and_3seed256_unitcube", 677)
    print("\n================ TMLR-4 COMPLETE ================", flush=True)


if __name__ == "__main__":
    main()
