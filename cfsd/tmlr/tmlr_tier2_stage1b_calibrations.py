"""Stage 1B (Tier 2A) Calibrations & Confound Closers (Checkpoint-Resumable, Crash-Safe):
  1. Unbiased matched-pool TrainNN audit (2,048-pt Chamfer, N_tr=256 vs N_val=256 averaged over
     20 random draws + Real-Val -> Train/Val calibration + unique-NN ratio) across all headline
     models, PLUS NN visual gallery bundles (first8 generated PLYs + nearest train GT point clouds)
     for p=0.00 (50k), p=0.50 (50k), and Direct-WA-512 (5,422).
  2. Direct-WA-512 confound removal: FP32 Rademacher Fisher-only pass on shards 8..42 (no Adam refit),
     50k unconditional DiT at whiten_p=0.00 (explicit amp_dtype), 5-seed N=256 (ddof=1), 4-NFE Reflow-2,
     and 8 uncurated PLYs.
  3. 50k step parity for p=1.00, D_F=I, and GlobalDense-7441 DiTs (explicit amp_dtype, 3-seed N=256 ddof=1),
     plus 2 extra seeds (404, 505) on headline p=0.00 (50k) and p=0.50 (50k) for 5-seed ddof=1 precision.
  4. Soft-Release check on p=0.00 (50k): fresh-noise bridge vs. 25-step Heun ODE inversion (Src IoU, 1-Comp, Div).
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
import trimesh

from cfsd.io_utils import cleanup_gpu, get_device_and_amp, load_yaml_config, make_grad_scaler, safe_load, safe_torch_save
from cfsd.metrics import surface_eikonal_mae
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.option_a.kt1_cifar10_2d import UncondSpectralDiT1D, sample_euler_ode, sample_heun_ode
from cfsd.option_a.logger import peak_vram_gb, reset_vram, save_run_record
from cfsd.rebuttal.w1_full_eval_and_latency import extract_mesh_narrowband
from cfsd.tmlr.metrics_unitcube import (
    COORD_SCALE_TAG,
    compute_mmd_cov_1nna_unitcube,
    mesh_topology_stats,
    pairwise_chamfer_unitcube,
    to_unit_cube,
    voxel_jsd_28_unitcube,
)
from cfsd.tmlr.tmlr1_full64_rep_and_vae import GlobalDense7441INR, load_all_val_gt_surf, set_seed
from cfsd.tmlr.tmlr2_full64_dit_reflow_edit import build_spectral_transform, inverse_spectral_transform, train_uncond_dit
from cfsd.tmlr.tmlr_tier2_stage1a_warning import compute_fp32_rademacher_fisher, matched_pool_train_nn


@torch.no_grad()
def heun_invert_ode(model, z1: torch.Tensor, steps: int = 25, amp_dtype=torch.bfloat16) -> torch.Tensor:
    """Invert 1D flow ODE from data z1 (t=1) back to noise z0 (t=0) via reverse Heun."""
    z = z1.clone()
    B = z.shape[0]
    ts = torch.linspace(1.0, 0.0, steps + 1, device=z.device)
    use_amp = (z.is_cuda and amp_dtype in (torch.float16, torch.bfloat16))
    for i in range(steps):
        t0, t1 = ts[i].expand(B), ts[i + 1].expand(B)
        dt = ts[i + 1] - ts[i]  # negative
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


def eval_seeds_ddof1(sampler_fn, ema, spec, dec_fn, model, gt_ref_256_uc, M_rr_uc, seeds, tag,
                     export_dir=None, device="cuda", amp_dtype=torch.bfloat16):
    """Unified multi-seed N=256 evaluation on unit_cube_[-0.5,0.5] with unbiased ddof=1 stds."""
    seed_metrics, lat_ms_l, e2e_ms_l = [], [], []
    pcs_s101 = None
    if export_dir:
        os.makedirs(export_dir, exist_ok=True)
    for seed in seeds:
        g = torch.Generator(device=device).manual_seed(int(seed))
        z0 = torch.randn(256, 512, generator=g, device=device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        z_gen = sampler_fn(ema, z0)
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
            "seed": int(seed), "1nna_pct": round(nna * 100, 2), "cov_pct": round(cov * 100, 2),
            "mmd_x1e3": round(mmd * 1e3, 4), "voxel_jsd_28": round(jsd, 5),
            "single_comp_pct": round(float(np.mean(c1s)) * 100, 2),
            "main_comp_ge99pct": round(float(np.mean(g99s)) * 100, 2),
            "mean_components": round(float(np.mean(mcs)), 3),
            "surface_eikmae": round(float(np.nanmean(eiks)), 4),
            "valid_mesh_pct": round(float(np.mean(valids)) * 100, 2),
        })
    ddof = 1 if len(seeds) > 1 else 0
    res = {
        "coord_scale": COORD_SCALE_TAG,
        "n_seeds": len(seeds),
        "std_ddof": ddof,
        "mean_1nna_pct": round(float(np.mean([s["1nna_pct"] for s in seed_metrics])), 2),
        "std_1nna_pct": round(float(np.std([s["1nna_pct"] for s in seed_metrics], ddof=ddof)), 2),
        "mean_cov_pct": round(float(np.mean([s["cov_pct"] for s in seed_metrics])), 2),
        "std_cov_pct": round(float(np.std([s["cov_pct"] for s in seed_metrics], ddof=ddof)), 2),
        "mean_mmd_x1e3": round(float(np.mean([s["mmd_x1e3"] for s in seed_metrics])), 4),
        "std_mmd_x1e3": round(float(np.std([s["mmd_x1e3"] for s in seed_metrics], ddof=ddof)), 4),
        "mean_jsd": round(float(np.mean([s["voxel_jsd_28"] for s in seed_metrics])), 5),
        "std_jsd": round(float(np.std([s["voxel_jsd_28"] for s in seed_metrics], ddof=ddof)), 5),
        "mean_single_comp_pct": round(float(np.mean([s["single_comp_pct"] for s in seed_metrics])), 2),
        "std_single_comp_pct": round(float(np.std([s["single_comp_pct"] for s in seed_metrics], ddof=ddof)), 2),
        "mean_eikmae": round(float(np.mean([s["surface_eikmae"] for s in seed_metrics])), 4),
        "std_eikmae": round(float(np.std([s["surface_eikmae"] for s in seed_metrics], ddof=ddof)), 4),
        "latent_ms_per_shape": round(float(np.mean(lat_ms_l)), 3),
        "e2e_128_narrowband_ms_per_shape": round(float(np.mean(e2e_ms_l)), 2),
        "per_seed": seed_metrics,
    }
    print(f"  [{tag} {len(seeds)}x256 ddof={ddof}] 1-NNA={res['mean_1nna_pct']}±{res['std_1nna_pct']}% | COV={res['mean_cov_pct']}±{res['std_cov_pct']}% | MMD={res['mean_mmd_x1e3']:.3f}±{res['std_mmd_x1e3']:.3f} | 1C={res['mean_single_comp_pct']}±{res['std_single_comp_pct']}%", flush=True)
    return res, pcs_s101


def save_nn_gallery_bundle(gen_pcs_uc, tr_gt_uc, out_npz_path, device="cuda"):
    """Save nearest training GT point clouds & CDs for first 8 Seed-101 generated shapes."""
    M = pairwise_chamfer_unitcube(gen_pcs_uc[:8], tr_gt_uc, device=device)
    nn_idx = M.argmin(axis=1)
    nn_cds = M.min(axis=1) * 1e3
    np.savez_compressed(
        out_npz_path,
        nn_pcs_uc=tr_gt_uc[nn_idx].astype(np.float32),
        nn_indices=nn_idx.astype(np.int32),
        nn_cds_x1e3=nn_cds.astype(np.float32),
    )


def train_reflow2_student(ema_teacher, spec, out_dir, name, n_pairs=16384, steps=15000,
                          device="cuda", amp_dtype=torch.bfloat16):
    os.makedirs(out_dir, exist_ok=True)
    rf_ckpt = os.path.join(out_dir, f"{name}_rf2.pt")
    rf = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=384, depth=12, heads=6).to(device)
    rf_ema = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=384, depth=12, heads=6).to(device)
    rf_ema.load_state_dict(ema_teacher.state_dict())
    if os.path.exists(rf_ckpt):
        rf_ema.load_state_dict(safe_load(rf_ckpt, map_location=device)["ema"])
        rf_ema.eval()
        print(f"  [{name}] Loaded cached Reflow-2: {rf_ckpt}", flush=True)
        return rf_ema, 0.0

    pairs_p = os.path.join(out_dir, f"{name}_pairs_{n_pairs}.pt")
    if os.path.exists(pairs_p):
        dp = safe_load(pairs_p)
        z0_p, z1_p = dp["z0"], dp["z1"]
    else:
        g = torch.Generator(device=device).manual_seed(777)
        z0_p = torch.randn(n_pairs, 512, generator=g, device=device).cpu()
        z1_p = torch.empty_like(z0_p)
        t0 = time.time()
        for s in range(0, n_pairs, 256):
            e = min(n_pairs, s + 256)
            z0_slice = z0_p[s:e].to(device)
            z1_out = sample_heun_ode(ema_teacher, z0_slice, steps=30, amp_dtype=amp_dtype)
            assert z1_out.shape == z0_slice.shape and torch.isfinite(z1_out).all(), "Reflow-2 pairing guard violated!"
            z1_p[s:e] = z1_out.cpu()
            if (s // 256) % 16 == 0 or e == n_pairs:
                print(f"  [{name} pairs] {e}/{n_pairs} ({time.time() - t0:.1f}s)", flush=True)
        assert z0_p.shape == z1_p.shape == (n_pairs, 512), "Explicit z0_p/z1_p pairing shape mismatch!"
        safe_torch_save({"z0": z0_p, "z1": z1_p}, pairs_p)

    rf.load_state_dict(ema_teacher.state_dict())
    w_dev = spec["w_energy"].to(device)
    z0_d, z1_d = z0_p.to(device), z1_p.to(device)
    opt = torch.optim.AdamW(rf.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    scaler = make_grad_scaler(enabled=(amp_dtype == torch.float16))
    c_sq = 0.05 ** 2
    t0 = time.time()
    last_loss = 0.0
    for st in range(1, steps + 1):
        idx = torch.randint(0, n_pairs, (128,), device=device)
        z0, z1 = z0_d[idx], z1_d[idx]
        t = torch.rand(128, device=device)
        zt = (1.0 - t[:, None]) * z0 + t[:, None] * z1
        vt = z1 - z0
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype in (torch.float16, torch.bfloat16))):
            vp = rf(zt, t)
            ph = torch.sqrt((vp - vt).pow(2) + c_sq) - 0.05
            loss = (ph * w_dev[None, :]).mean()
        if not torch.isfinite(loss):
            print(f"  [{name} RF2] EARLY STOP non-finite loss at {st}", flush=True)
            break
        old_sc = scaler.get_scale() if scaler.is_enabled() else 1.0
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(rf.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if (not scaler.is_enabled()) or (scaler.get_scale() >= old_sc):
            sched.step()
        with torch.no_grad():
            for pe, p in zip(rf_ema.parameters(), rf.parameters()):
                pe.lerp_(p, 0.003)
        last_loss = float(loss.item())
        if st % 5000 == 0 or st == steps:
            print(f"  [{name} RF2] step {st}/{steps} | loss={last_loss:.4f} | {time.time() - t0:.1f}s", flush=True)
    rf_ema.eval()
    safe_torch_save({"ema": rf_ema.state_dict(), "loss": last_loss}, rf_ckpt)
    return rf_ema, round(last_loss, 4)


def run_soft_release_check(ema, spec, dec_fn, inr, va_c, out_dir, device="cuda", amp_dtype=torch.bfloat16):
    """Compare fresh-noise bridge vs 25-step Heun ODE inversion on p=0.00 (50k) across t_rel in {0.30, 0.45, 0.60}."""
    os.makedirs(out_dir, exist_ok=True)
    src_z = va_c[:16].float()
    src_w = (src_z - spec["mu"]) * spec["w"]
    src_norm = ((src_w @ spec["V"].T) / spec["z_scale"]).to(device)
    pts_iou = (torch.rand(1, 4096, 3, device=device) * 1.8 - 0.9)
    with torch.no_grad():
        src_th = dec_fn(src_z.to(device))
        src_in = [(inr(pts_iou, src_th[i:i + 1]).float() < 0.0) for i in range(16)]
    out = {}
    coarse_mask = torch.zeros(1, 512, device=device)
    coarse_mask[:, :128] = 1.0
    for mode in ("fresh_noise", "heun_inversion"):
        mode_res = {}
        for t_rel in (0.30, 0.45, 0.60):
            c1s, ious, divs, eiks = [], [], [], []
            g = torch.Generator(device=device).manual_seed(int(t_rel * 1000))
            for i in range(16):
                z1_src = src_norm[i:i + 1].expand(4, -1)
                if mode == "heun_inversion":
                    z0_inv = heun_invert_ode(ema, z1_src[:1], steps=25, amp_dtype=amp_dtype).expand(4, -1)
                    eps_fine = torch.randn(4, 512, generator=g, device=device)
                    z0_new = coarse_mask * z0_inv + (1.0 - coarse_mask) * eps_fine
                else:
                    z0_new = torch.randn(4, 512, generator=g, device=device)
                z = (1.0 - t_rel) * z0_new + t_rel * z1_src
                steps = 25
                ts = torch.linspace(t_rel, 1.0, steps + 1, device=device)
                with torch.no_grad():
                    for si in range(steps):
                        t_cur, dt = ts[si].expand(4), ts[si + 1] - ts[si]
                        if float(ts[si]) < min(0.85, t_rel + 0.15):
                            z_ref = (1.0 - ts[si]) * z0_new + ts[si] * z1_src
                            z = coarse_mask * z_ref + (1.0 - coarse_mask) * z
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype in (torch.float16, torch.bfloat16))):
                            v0 = ema(z, t_cur).float()
                        z = z + dt * v0
                th_ed = dec_fn(inverse_spectral_transform(z, spec, device=device))
                pcs_i = []
                for s in range(4):
                    with torch.no_grad():
                        p_in = (inr(pts_iou, th_ed[s:s + 1]).float() < 0.0)
                    ious.append(float(((p_in & src_in[i]).float().sum() / (p_in | src_in[i]).float().sum().clamp_min(1.0)).item()) * 100.0)
                    m, _, _, _ = extract_mesh_narrowband(inr, th_ed[s:s + 1], res=128, coarse_res=32, amp_dtype=amp_dtype)
                    if m is not None and len(m.faces) > 0:
                        _, c1, _ = mesh_topology_stats(m); c1s.append(c1)
                        pr, _ = trimesh.sample.sample_surface(m, 1024); pcs_i.append(to_unit_cube(pr))
                        eiks.append(float(surface_eikonal_mae(inr, th_ed[s:s + 1], pr)))
                    else:
                        c1s.append(0.0); pcs_i.append(np.zeros((1024, 3), dtype=np.float32))
                M_d = pairwise_chamfer_unitcube(np.stack(pcs_i, 0), np.stack(pcs_i, 0), device=device)
                divs.append(float(M_d[np.triu_indices(4, 1)].mean()) * 1e3)
            mode_res[f"t_{t_rel:.2f}"] = {
                "1comp_pct": round(float(np.mean(c1s)) * 100.0, 2),
                "src_iou_pct": round(float(np.mean(ious)), 2),
                "div_cd_x1e3": round(float(np.mean(divs)), 4),
                "eikmae": round(float(np.nanmean(eiks)), 4),
            }
            print(f"  [SoftRel {mode} t={t_rel:.2f}] 1C={mode_res[f't_{t_rel:.2f}']['1comp_pct']}% SrcIoU={mode_res[f't_{t_rel:.2f}']['src_iou_pct']}% Div={mode_res[f't_{t_rel:.2f}']['div_cd_x1e3']}", flush=True)
        out[mode] = mode_res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--work_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--run_logs_dir", type=str, default=None)
    ap.add_argument("--config", type=str, default="configs/tmlr_uncond.yaml")
    args = ap.parse_args()

    set_seed(42)
    t_total = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    run_logs_dir = args.run_logs_dir or os.path.join(args.out_dir, "run_logs")
    device, amp_dtype, _, gpu_name = get_device_and_amp()
    _ = load_yaml_config(args.config)
    print(f"=== STAGE 1B CALIBRATIONS | gpu={gpu_name} amp={amp_dtype} ===", flush=True)

    idx_d = json.load(open(os.path.join(args.data_dir, "dataset_index.json")))
    n_tr_sh = len(idx_d["splits"]["train"]["shards"])
    va_gt, _ = load_all_val_gt_surf(idx_d)
    tr_gts = [safe_load(sh["shard_pt"])["gt"].float() for sh in idx_d["splits"]["train"]["shards"]]
    tr_gt_all = torch.cat(tr_gts, dim=0)
    tr_sfs = [safe_load(sh["shard_pt"])["surf"].float() for sh in idx_d["splits"]["train"]["shards"]]
    tr_sf_all = torch.cat(tr_sfs, dim=0)

    rng = np.random.default_rng(2026)
    gt_ref_256_uc = np.stack([to_unit_cube(va_gt[16 + i].numpy()[rng.choice(va_gt.shape[1], 2048, replace=False)]) for i in range(256)], 0).astype(np.float32)
    va_other_256_uc = np.stack([to_unit_cube(va_gt[272 + i].numpy()[rng.choice(va_gt.shape[1], 2048, replace=False)]) for i in range(256)], 0).astype(np.float32)
    tr_gt_all_uc = np.stack([to_unit_cube(tr_gt_all[i].numpy()[rng.choice(tr_gt_all.shape[1], 2048, replace=False)]) for i in range(tr_gt_all.shape[0])], 0).astype(np.float32)
    M_rr_uc = pairwise_chamfer_unitcube(gt_ref_256_uc, gt_ref_256_uc, device=device)

    results = {"coord_scale": COORD_SCALE_TAG, "gpu_name": gpu_name, "std_ddof": 1}
    # Calibration baseline: Real-Val -> Train_256 / Val_other_256
    results["real_val_nn_calibration"] = matched_pool_train_nn(gt_ref_256_uc, tr_gt_all_uc, va_other_256_uc, n_draws=20, device=device)
    print(f"  [RealValCal 5422] matched256 ratio={results['real_val_nn_calibration']['matched_ratio_tr_over_val']} near={results['real_val_nn_calibration']['matched_near_copy_pct']}%", flush=True)

    # Load base INRs & P2 datasets
    wa_p1 = os.path.join(args.work_dir, "ckpts", "phase1_wa1792.pt")
    d512_p1 = os.path.join(args.work_dir, "ckpts", "phase1_direct_wa512.pt")
    inr_1792 = FastLocalizedINR_V4.from_checkpoint(wa_p1, device=device)
    inr_512 = FastLocalizedINR_V4.from_checkpoint(d512_p1, device=device)
    ds_wa = safe_load(os.path.join(args.work_dir, "p2_cache", "p2_wa1792", f"p2_dataset_full_tr{n_tr_sh}sh_allval.pt"))
    d512_sh_dir = os.path.join(args.work_dir, "p2_cache", "p2_direct_wa512", "train")

    # 1) Direct-WA-512 Full FP32 Fisher on shards 8..42 (fitting any missing shards 16..42 at 1,200 steps)
    d512_full_p = os.path.join(args.out_dir, "direct_wa512_full5422_full_fisher.pt")
    if os.path.exists(d512_full_p):
        ds_d512 = safe_load(d512_full_p)
    else:
        print("\n--- [1B.1] Direct-WA-512 Full FP32 Rademacher Fisher (shards 8..42) ---", flush=True)
        from cfsd.trainers.phase2_fitter import fit_batch_cores_and_fp32_fisher
        os.makedirs(d512_sh_dir, exist_ok=True)
        d512_mean = safe_load(d512_p1)["train_code_mean"].float().to(device)
        cfg_p2_d = dict(load_yaml_config(args.config)["phase2"])
        cfg_p2_d["steps"] = 1200; cfg_p2_d["lr"] = 2.5e-2; cfg_p2_d["fisher_probes"] = 6
        c_list, f_list = [], []
        for si in range(n_tr_sh):
            sh_p = os.path.join(d512_sh_dir, f"codes_shard_{si:03d}.pt")
            if os.path.exists(sh_p):
                sd = safe_load(sh_p)
                cc = sd["codes_fp16"].float()
                ff = sd["fisher_fp32"].float()
                if si >= 8:
                    ff = compute_fp32_rademacher_fisher(inr_512, cc, tr_gts[si], tr_sfs[si], k_probes=6, m_pts=512, batch_size=32, device=device, amp_dtype=amp_dtype)
                    if si % 8 == 0 or si == n_tr_sh - 1:
                        print(f"  [Direct-WA-512 Fisher] shard {si+1}/{n_tr_sh}", flush=True)
            else:
                sh_data = safe_load(idx_d["splits"]["train"]["shards"][si]["shard_pt"])
                cl_s, fl_s = [], []
                for st in range(0, sh_data["gt"].shape[0], 128):
                    en = min(sh_data["gt"].shape[0], st + 128)
                    tb, fb, _, _, _ = fit_batch_cores_and_fp32_fisher(
                        inr_512, sh_data["gt"][st:en], sh_data["surf"][st:en], sh_data["unif"][st:en],
                        d512_mean, cfg_p2_d, compute_fisher=True,
                    )
                    cl_s.append(tb.half()); fl_s.append(fb.float())
                cc = torch.cat(cl_s).float(); ff = torch.cat(fl_s).float()
                assert ff.dtype == torch.float32, "FP32 Fisher guard violated!"
                safe_torch_save({"split": "train", "shard_idx": si, "model_ids": sh_data["model_ids"], "codes_fp16": cc.half(), "fisher_fp32": ff}, sh_p)
                print(f"  [Direct-WA-512 Fit+Fisher] fitted missing shard {si+1}/{n_tr_sh}", flush=True)
            c_list.append(cc.half()); f_list.append(ff.float())
        tr_c = torch.cat(c_list); tr_f = torch.cat(f_list)
        cm, cs = tr_c.float().mean(0), tr_c.float().std(0).clamp_min(1e-5)
        tr_fn = (tr_f * (cs ** 2).unsqueeze(0)).clamp_min(1e-12)
        med = float(tr_fn.median().item())
        ds_d512 = {"train_codes": tr_c, "train_fisher_raw": tr_fn.half(), "train_fisher": (tr_fn / med).pow(0.5).clamp(0.2, 10.0).half(), "code_mean": cm, "code_std": cs, "fisher_med_scale": med}
        safe_torch_save(ds_d512, d512_full_p)

    # 1b) Direct-WA-512 Reconstruction on all 677 val chairs (matched N_tr=5,422 Table 2 parity!)
    d512_va_p = os.path.join(args.out_dir, "direct_wa512_va677_eq1200.pt")
    if os.path.exists(d512_va_p):
        va_d512 = safe_load(d512_va_p)
    else:
        from cfsd.trainers.phase2_fitter import fit_batch_cores_and_fp32_fisher
        d512_mean = safe_load(d512_p1)["train_code_mean"].float().to(device)
        cfg_p2_v = dict(load_yaml_config(args.config)["phase2"])
        cfg_p2_v["steps"] = 1200; cfg_p2_v["lr"] = 2.5e-2
        va_un_all = torch.cat([safe_load(sh["shard_pt"])["unif"].float() for sh in idx_d["splits"]["val"]["shards"]], dim=0)
        vl_d = []
        for st in range(0, va_gt.shape[0], 128):
            en = min(va_gt.shape[0], st + 128)
            tb, _, _, _, _ = fit_batch_cores_and_fp32_fisher(
                inr_512, va_gt[st:en], va_sf[st:en], va_un_all[st:en],
                d512_mean, cfg_p2_v, compute_fisher=False,
            )
            vl_d.append(tb.half())
        va_d512 = torch.cat(vl_d)
        safe_torch_save(va_d512, d512_va_p)
    from cfsd.tmlr.tmlr1_full64_rep_and_vae import eval_all677_unitcube
    results["direct_wa512_5422_recon_all677"] = eval_all677_unitcube(inr_512, va_d512.float(), va_gt, va_sf, "DirectWA512-5422-Recon677", device, amp_dtype)

    # 2) Direct-WA-512 DiT at whiten_p=0.00 + full FP32 Fisher + 5-seed + Reflow-2 (4 NFE)
    print("\n--- [1B.2] Direct-WA-512 (5,422, FULL Fisher, whiten_p=0.00, 50k) ---", flush=True)
    gn_d5_mean = ds_d512["train_fisher"].float().mean(dim=0).clamp(0.2, 10.0)
    spec_d5_p0 = build_spectral_transform(ds_d512["train_codes"].float(), gn_d5_mean, whiten_p=0.0, device=device)
    ema_d5_p0, w_d5, v_d5 = train_uncond_dit(spec_d5_p0["Z_norm"], spec_d5_p0["w_energy"], os.path.join(args.out_dir, "dit_direct_wa512_5422_fullF_p000_50k.pt"), "DirectWA512-FullF-p000", steps=50000, device=device, amp_dtype=amp_dtype)
    gen_d5_p0, pcs_d5_p0 = eval_seeds_ddof1(lambda m, z0: sample_heun_ode(m, z0, steps=30, amp_dtype=amp_dtype), ema_d5_p0, spec_d5_p0, lambda z: z, inr_512, gt_ref_256_uc, M_rr_uc, (101, 202, 303, 404, 505), "DirectWA512-FullF-p000-50k", os.path.join(args.out_dir, "meshes_direct512_fullF_p000"), device, amp_dtype)
    nn_d5_p0 = matched_pool_train_nn(pcs_d5_p0, tr_gt_all_uc, va_other_256_uc, n_draws=20, device=device)
    rf2_d5_p0, rf2_loss = train_reflow2_student(ema_d5_p0, spec_d5_p0, os.path.join(args.out_dir, "rf2_d512_p000"), "d512_fullF_p000", n_pairs=16384, steps=15000, device=device, amp_dtype=amp_dtype)
    gen_d5_rf2, _ = eval_seeds_ddof1(lambda m, z0: sample_euler_ode(m, z0, steps=4, amp_dtype=amp_dtype), rf2_d5_p0, spec_d5_p0, lambda z: z, inr_512, gt_ref_256_uc, M_rr_uc, (101, 202, 303), "DirectWA512-FullF-p000-RF2-4NFE", os.path.join(args.out_dir, "meshes_direct512_fullF_p000_rf2"), device, amp_dtype)
    results["direct_wa512_fullF_p000_50k"] = {"gen_5seed256_ddof1": gen_d5_p0, "nn_audit": nn_d5_p0, "rf2_4nfe_3seed256_ddof1": gen_d5_rf2, "rf2_loss": rf2_loss}

    # Helper to encode 2-stage VAE latents
    def _load_vae_and_latents(vae_dir, use_gn):
        cm_w, cs_w = ds_wa["code_mean"].float(), ds_wa["code_std"].float().clamp_min(1e-5)
        tr_n = ((ds_wa["train_codes"].float() - cm_w) / cs_w).to(device)
        va_n = ((ds_wa["val_codes"].float() - cm_w) / cs_w).to(device)
        ck_v = safe_load(os.path.join(vae_dir, "best.pt"), map_location=device)
        vae = SVDSkipFisherKLVAE(inr_1792.code_dim, 32, 16, 768, True, -7.0, 512, torch.zeros(512, inr_1792.code_dim), torch.zeros(inr_1792.code_dim, 512)).to(device)
        vae.load_state_dict(ck_v["model_state_dict"]); vae.eval()
        with torch.no_grad():
            tr_z = torch.cat([vae.encode(tr_n[s:s + 256])[0].reshape(-1, 512).cpu() for s in range(0, tr_n.shape[0], 256)])
            va_z = torch.cat([vae.encode(va_n[s:s + 256])[0].reshape(-1, 512).cpu() for s in range(0, va_n.shape[0], 256)])
        cm_d, cs_d = cm_w.to(device), cs_w.to(device)
        dec_fn = lambda z: vae.decode(z) * cs_d + cm_d
        return tr_z, va_z, dec_fn

    # 3) 5-seed extension + NN galleries for TRUE 50k p=0.00 (trains cleanly if missing!) and 50k p=0.50 + Soft-Release check on p=0.00 (50k)
    nn_galleries = {}
    for lbl, vname, dit_p in [
        ("2stage_p000_50k", "vae_gn_p000_l3d", os.path.join(args.out_dir, "dit_2stage_gn_p000_50k.pt")),
        ("2stage_p050_50k", "vae_gn_p050_l3d", os.path.join(args.work_dir, "tmlr2", "dit_2stage_gn_p050.pt")),
    ]:
        alt_p = os.path.join(args.work_dir, "tmlr_rev2", "dit_2stage_gn_p000_50k.pt")
        use_dit_p = alt_p if (lbl == "2stage_p000_50k" and os.path.exists(alt_p)) else dit_p
        vdir = os.path.join(args.work_dir, "tmlr1", vname)
        if not os.path.exists(os.path.join(vdir, "best.pt")):
            print(f"  [SKIP] missing VAE {vdir}", flush=True); continue
        tr_z, va_z, dec_fn = _load_vae_and_latents(vdir, True)
        sp = build_spectral_transform(tr_z, gn_weights=None, whiten_p=0.0, device=device)
        if os.path.exists(use_dit_p):
            ema_m = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=384, depth=12, heads=6).to(device)
            ema_m.load_state_dict(safe_load(use_dit_p, map_location=device)["ema"]); ema_m.eval()
        else:
            print(f"  [{lbl}] Missing cached 50k DiT -> training clean 50k steps at {use_dit_p}...", flush=True)
            ema_m, _, _ = train_uncond_dit(sp["Z_norm"], sp["w_energy"], use_dit_p, lbl, steps=50000, device=device, amp_dtype=amp_dtype)
        gm, pcs_s = eval_seeds_ddof1(lambda m, z0: sample_heun_ode(m, z0, steps=30, amp_dtype=amp_dtype), ema_m, sp, dec_fn, inr_1792, gt_ref_256_uc, M_rr_uc, (101, 202, 303, 404, 505), f"{lbl}-5seed", os.path.join(args.out_dir, f"meshes_{lbl}"), device, amp_dtype)
        nm = matched_pool_train_nn(pcs_s, tr_gt_all_uc, va_other_256_uc, n_draws=20, device=device)
        save_nn_gallery_bundle(pcs_s, tr_gt_all_uc, os.path.join(args.out_dir, f"nn_gt_{lbl}.npz"), device=device)
        results[lbl] = {"gen_5seed256_ddof1": gm, "nn_audit": nm}
        if lbl == "2stage_p000_50k":
            print("\n--- [1B.4] Soft-Release Check on p=0.00 (50k): Fresh Noise vs Heun Inversion ---", flush=True)
            results["soft_release_p000_50k"] = run_soft_release_check(ema_m, sp, dec_fn, inr_1792, va_z, os.path.join(args.out_dir, "soft_rel_p000"), device, amp_dtype)

    # 4) 50k Step Parity: p=1.00 (50k), D_F=I (50k), GlobalDense-7441 (50k)
    print("\n--- [1B.3] 50k Step Parity: p=1.00, D_F=I, GlobalDense-7441 ---", flush=True)
    for lbl, vname in [("2stage_p100_50k", "vae_gn_p100_l3d"), ("2stage_dfI_p050_50k", "vae_dfI_p050_l3d")]:
        vdir = os.path.join(args.work_dir, "tmlr1", vname)
        if not os.path.exists(os.path.join(vdir, "best.pt")):
            continue
        tr_z, _, dec_fn = _load_vae_and_latents(vdir, lbl != "2stage_dfI_p050_50k")
        sp = build_spectral_transform(tr_z, gn_weights=None, whiten_p=0.0, device=device)
        ema_p, _, _ = train_uncond_dit(sp["Z_norm"], sp["w_energy"], os.path.join(args.out_dir, f"dit_{lbl}.pt"), lbl, steps=50000, device=device, amp_dtype=amp_dtype)
        gm, pcs_s = eval_seeds_ddof1(lambda m, z0: sample_heun_ode(m, z0, steps=30, amp_dtype=amp_dtype), ema_p, sp, dec_fn, inr_1792, gt_ref_256_uc, M_rr_uc, (101, 202, 303), lbl, None, device, amp_dtype)
        nm = matched_pool_train_nn(pcs_s, tr_gt_all_uc, va_other_256_uc, n_draws=20, device=device)
        results[lbl] = {"gen_3seed256_ddof1": gm, "nn_audit": nm}

    # GlobalDense-7441 50k parity
    gd_dir = os.path.join(args.work_dir, "tmlr1", "global_dense_7441")
    gd_p1 = os.path.join(gd_dir, "phase1_global_dense_7441.pt")
    gd_p2 = os.path.join(gd_dir, "p2_gd7441_tr8sh.pt")
    gd_v = os.path.join(gd_dir, "vae_gd7441", "best.pt")
    if all(os.path.exists(x) for x in (gd_p1, gd_p2, gd_v)):
        gd_ck = safe_load(gd_p1, map_location=device)
        gd_inr = GlobalDense7441INR().to(device)
        gd_inr.load_state_dict(gd_ck["state_dict"]); gd_inr.eval(); gd_inr.freeze_bases_()
        gd_ds = safe_load(gd_p2)
        cm_g, cs_g = gd_ds["code_mean"].float(), gd_ds["code_std"].float().clamp_min(1e-5)
        tr_gn = ((gd_ds["train_codes"].float() - cm_g) / cs_g).to(device)
        gd_vae = SVDSkipFisherKLVAE(7441, 32, 16, 768, True, -7.0, 512, torch.zeros(512, 7441), torch.zeros(7441, 512)).to(device)
        gd_vae.load_state_dict(safe_load(gd_v, map_location=device)["model_state_dict"]); gd_vae.eval()
        with torch.no_grad():
            tr_zg = torch.cat([gd_vae.encode(tr_gn[s:s + 256])[0].reshape(-1, 512).cpu() for s in range(0, tr_gn.shape[0], 256)])
        sp_g = build_spectral_transform(tr_zg, gn_weights=None, whiten_p=0.0, device=device)
        ema_g, _, _ = train_uncond_dit(sp_g["Z_norm"], sp_g["w_energy"], os.path.join(args.out_dir, "dit_gd7441_50k.pt"), "GD7441-50k", steps=50000, device=device, amp_dtype=amp_dtype)
        cm_gd, cs_gd = cm_g.to(device), cs_g.to(device)
        gm_g, pcs_g = eval_seeds_ddof1(lambda m, z0: sample_heun_ode(m, z0, steps=30, amp_dtype=amp_dtype), ema_g, sp_g, lambda z: gd_vae.decode(z) * cs_gd + cm_gd, gd_inr, gt_ref_256_uc, M_rr_uc, (101, 202, 303), "GD7441-50k", None, device, amp_dtype)
        nm_g = matched_pool_train_nn(pcs_g, tr_gt_all_uc[:1024], va_other_256_uc, n_draws=20, device=device)
        results["global_dense_7441_50k"] = {"gen_3seed256_ddof1": gm_g, "nn_audit": nm_g}

    save_run_record(
        run_logs_dir, "TMLR_TIER2", "stage1b_calibrations", results,
        command=" ".join(sys.argv), wall_clock_sec=round(time.time() - t_total, 2),
        split_name="shapenetsdf_chair_5422_val677_unitcube", eval_n=256,
    )
    print("\n================ STAGE 1B COMPLETE ================", flush=True)


if __name__ == "__main__":
    main()
