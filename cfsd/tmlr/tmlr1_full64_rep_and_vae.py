"""TMLR-1: Full 5,422-Chair (All 43 Train / 6 Val Shards) Representation, Compression, & Stage 2 Ablation Suite.

100% UNCONDITIONAL (Zero Lean 4, Zero Flan-T5, Zero OpenCLIP, Zero APG, Zero Composite Quality Score).
Coordinate Scale: Strictly standardized to unit_cube_[-0.5,0.5] across ALL Chamfer/F@1%/JSD metrics.

Executes all 9 TMLR-1 models/ablations (fully shard-resumable & model-resumable):
  1. Phase 2 WA-1792 (all 5,422 train + all 677 unseen val; reuses KT-3 cached shards 0..7 + val 0..5)
  2. Direct-WA-512 (all 5,422 train + all 677 unseen val, ZERO VAE; reuses KT-3 cached shards 0..7 + val 0..5)
  3. Zero-VAE SVD-512 tempering sweep: gn_gamma in {0.0 (D_F=I), 0.25, 0.50, 1.00}
     + Explicit math invariance check that semi-whitening whiten_p in {0.0, 0.5, 1.0} gives identical
       Zero-VAE SVD F@1% to 4 decimal places!
  4. Uncond VAE (D_F, whiten_p=0.50, with L_3D) — full 5,422 train chairs, 90 epochs, lambda_sem=0
  5. Uncond VAE (D_F, whiten_p=0.50, L_3D=0) — isolates thin-slab 3D distillation (Branch Rule 2)
  6. Uncond VAE (D_F=I, whiten_p=0.50, with L_3D) — isolates Gauss-Newton D_F on full 5,422 chairs
  7. Uncond VAE (D_F, whiten_p=0.0, with L_3D) & Uncond VAE (D_F, whiten_p=1.0, with L_3D) — isolates whiten_p
  8. Global Dense 7,441-D (D=256, L=3, r_in=32, r_global=48, no spatial anchors) -> 512-D VAE on all 677 val chairs
  9. Representation geometry (SVD TrainVar/ValVar k={64..512}, EffRank, Skew, Kurtosis, Dining-vs-Swivel Cos Gap,
     LOO 1-NN, MLP Residual-to-Skip Norm Ratio) + +15% latent Gaussian noise stress test on ALL 677 chairs.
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
import trimesh

from cfsd.io_utils import cleanup_gpu, get_device_and_amp, get_git_commit, load_yaml_config, safe_load, safe_torch_save
from cfsd.metrics import surface_eikonal_mae
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.trainers.phase1_trainer import train_phase1_v4
from cfsd.trainers.phase2_fitter import fit_batch_cores_and_fp32_fisher
from cfsd.trainers.phase3_trainer import curvature_adaptive_surface_distill
from cfsd.rebuttal.w1_full_eval_and_latency import extract_mesh_narrowband
from cfsd.option_a.logger import reset_vram, peak_vram_gb, save_run_record
from cfsd.tmlr.metrics_unitcube import (
    COORD_SCALE_TAG, cd_f1_unitcube, mesh_topology_stats, representation_geometry_stats
)


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_all_val_gt_surf(idx_d: dict):
    gts, sfs = [], []
    for sh in idx_d["splits"]["val"]["shards"]:
        d = safe_load(sh["shard_pt"])
        gts.append(d["gt"].float())
        sfs.append(d["surf"].float())
    return torch.cat(gts, dim=0), torch.cat(sfs, dim=0)


def _summarize_slice_tmlr(f1s, cds, ious, c1s, g99s, mcs, eiks, lo, hi):
    sl = slice(lo, hi)
    return {
        "n": int(hi - lo),
        "f1_pct": round(float(np.nanmean(f1s[sl])), 3),
        "f1_std": round(float(np.nanstd(f1s[sl])), 3),
        "ucd2_x1e4": round(float(np.nanmean(cds[sl])) * 1e4, 4),
        "ucd2": round(float(np.nanmean(cds[sl])), 7),
        "iou_pct": round(float(np.nanmean(ious[sl])) * 100.0, 2),
        "single_comp_pct": round(float(np.mean(c1s[sl])) * 100.0, 2),
        "main_comp_ge99pct": round(float(np.mean(g99s[sl])) * 100.0, 2),
        "mean_components": round(float(np.mean(mcs[sl])), 3),
        "surface_eikmae": round(float(np.nanmean(eiks[sl])), 4),
    }


def eval_all677_unitcube(inr, codes_all: torch.Tensor, gt_all, sf_all, name: str,
                         device="cuda", amp_dtype=torch.bfloat16, compute_eik_stride: int = 4):
    """Full N=677 unseen evaluation on unit_cube_[-0.5,0.5] at 128^3 narrowband MC."""
    N = codes_all.shape[0]
    f1s, cds, ious, c1s, g99s, mcs, eiks = [], [], [], [], [], [], []
    t0 = time.time()
    for i in range(N):
        th = codes_all[i:i + 1].float().to(device)
        gt_np = gt_all[i].numpy()
        pts_s = sf_all[i:i + 1, :2048, :3].to(device)
        sdf_s = sf_all[i:i + 1, :2048, 3:].to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            pred_s = inr(pts_s, th).float()
        p_in, g_in = (pred_s < 0.0), (sdf_s < 0.0)
        ious.append(float(((p_in & g_in).float().sum() / (p_in | g_in).float().sum().clamp_min(1.0)).item()))

        m, _, _, _ = extract_mesh_narrowband(inr, th, res=128, coarse_res=32, amp_dtype=amp_dtype)
        u, f1 = cd_f1_unitcube(m, gt_np)
        f1s.append(f1 * 100.0); cds.append(u)
        nc, c1, g99 = mesh_topology_stats(m)
        c1s.append(c1); g99s.append(g99); mcs.append(float(nc))
        if (i % compute_eik_stride == 0) and (m is not None) and (len(m.faces) > 0):
            ps_m, _ = trimesh.sample.sample_surface(m, 1024)
            eiks.append(surface_eikonal_mae(inr, th, ps_m))
        else:
            eiks.append(float("nan"))
        if (i + 1) % 200 == 0 or (i + 1) == N:
            print(f"  [{name}] {i+1}/{N} ({time.time()-t0:.1f}s) | F@1%={np.nanmean(f1s):.2f}% IoU={100*np.mean(ious):.2f}% 1C={100*np.mean(c1s):.1f}% (>=99%={100*np.mean(g99s):.1f}%)", flush=True)

    return {
        "coord_scale": COORD_SCALE_TAG,
        "val_0_16": _summarize_slice_tmlr(f1s, cds, ious, c1s, g99s, mcs, eiks, 0, 16),
        "heldout_16_677": _summarize_slice_tmlr(f1s, cds, ious, c1s, g99s, mcs, eiks, 16, N),
        "all_677": _summarize_slice_tmlr(f1s, cds, ious, c1s, g99s, mcs, eiks, 0, N),
    }


def fit_phase2_full(p1_ckpt_path: str, idx_d: dict, out_dir: str, cfg_p2: dict,
                    compute_fisher_train: bool = True, max_train_shards: int = None, device="cuda"):
    """Shard-resumable full Phase 2 fitter across ALL train shards (5,422 chairs) and ALL val shards (677 chairs)."""
    os.makedirs(out_dir, exist_ok=True)
    n_tr_sh = len(idx_d["splits"]["train"]["shards"]) if max_train_shards is None else min(max_train_shards, len(idx_d["splits"]["train"]["shards"]))
    ds_path = os.path.join(out_dir, f"p2_dataset_full_tr{n_tr_sh}sh_allval.pt")
    if os.path.exists(ds_path):
        print(f"  [Phase 2 Full] Loaded cached dataset: {ds_path}", flush=True)
        return safe_load(ds_path)

    fast_inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt_path, device=device)
    for p in fast_inr.parameters():
        p.requires_grad_(False)
    p1_ck = safe_load(p1_ckpt_path)
    init_mean_dev = p1_ck["train_code_mean"].float().to(device)
    BS_CH = 128

    split_packs = {}
    for sp in ("train", "val"):
        sp_dir = os.path.join(out_dir, sp)
        os.makedirs(sp_dir, exist_ok=True)
        shards = idx_d["splits"][sp]["shards"]
        if sp == "train":
            shards = shards[:n_tr_sh]
        cfg_sp = dict(cfg_p2)
        cfg_sp["steps"] = 1200 if sp == "train" else 1600
        cfg_sp["lr"] = 2.5e-2
        cfg_sp["fisher_probes"] = 6
        sp_mids, sp_codes, sp_fish = [], [], []
        t_acc, n_new = 0.0, 0

        for si, sh in enumerate(shards):
            out_sh = os.path.join(sp_dir, f"codes_shard_{si:03d}.pt")
            if os.path.exists(out_sh):
                sd = safe_load(out_sh)
                if sd["codes_fp16"].shape[1] == fast_inr.code_dim:
                    sp_mids.extend(sd["model_ids"])
                    sp_codes.append(sd["codes_fp16"])
                    sp_fish.append(sd["fisher_fp32"])
                    continue
            t0 = time.time()
            d = safe_load(sh["shard_pt"])
            cl, fl, el = [], [], []
            do_f = compute_fisher_train or (sp == "val") or (si < 8)
            for st in range(0, len(d["model_ids"]), BS_CH):
                en = min(len(d["model_ids"]), st + BS_CH)
                tb, fb, _, _, eb = fit_batch_cores_and_fp32_fisher(
                    fast_inr, d["gt"][st:en], d["surf"][st:en], d["unif"][st:en], init_mean_dev, cfg_sp, compute_fisher=do_f
                )
                cl.append(tb.half()); fl.append(fb.float()); el.append(eb)
            cc, fc = torch.cat(cl), torch.cat(fl)
            safe_torch_save({"split": sp, "shard_idx": si, "model_ids": d["model_ids"], "codes_fp16": cc, "fisher_fp32": fc}, out_sh)
            sp_mids.extend(d["model_ids"]); sp_codes.append(cc); sp_fish.append(fc)
            dt = time.time() - t0; t_acc += dt; n_new += 1
            eta = (len(shards) - si - 1) * (t_acc / n_new) / 60.0
            print(f"  [P2-Full {os.path.basename(out_dir)}:{sp}] shard {si+1:02d}/{len(shards):02d} | Eik={torch.cat(el).mean():.4f} | {dt:.1f}s (ETA {eta:.1f}m)", flush=True)
        split_packs[sp] = {"mids": sp_mids, "codes": torch.cat(sp_codes), "fisher": torch.cat(sp_fish)}

    tr_c, va_c = split_packs["train"]["codes"].float(), split_packs["val"]["codes"].float()
    cm, cs = tr_c.mean(dim=0), tr_c.std(dim=0).clamp_min(1e-5)
    cs_sq = (cs ** 2).unsqueeze(0)
    # Use raw FP32 Fisher on shards that computed it (first 8 if compute_fisher_train=False, all if True)
    tr_f_raw = split_packs["train"]["fisher"].float()
    if not compute_fisher_train:
        # Fill dataset-mean FP32 Fisher from first 8 shards (1,024 chairs) for Direct-WA-512 GN spectral ordering
        f_mean_1k = tr_f_raw[:1024].mean(dim=0, keepdim=True)
        tr_f_raw[1024:] = f_mean_1k
    tr_fn = (tr_f_raw * cs_sq).clamp_min(1e-12)
    va_fn = (split_packs["val"]["fisher"].float() * cs_sq).clamp_min(1e-12)
    med_s = float(tr_fn.median().item())

    ds = {
        "model_config": p1_ck["model_config"],
        "code_mean": cm,
        "code_std": cs,
        "fisher_med_scale": med_s,
        "train_mids": split_packs["train"]["mids"],
        "train_codes": split_packs["train"]["codes"],
        "train_fisher_raw": tr_fn.half(),  # unclipped normalized F_i * sigma_i^2
        "train_fisher": (tr_fn / med_s).pow(0.5).clamp(0.2, 10.0).half(),  # tempered gamma=0.5
        "val_mids": split_packs["val"]["mids"],
        "val_codes": split_packs["val"]["codes"],
        "val_fisher": (va_fn / med_s).pow(0.5).clamp(0.2, 10.0).half(),
    }
    safe_torch_save(ds, ds_path)
    del fast_inr
    cleanup_gpu()
    return ds


def run_zero_vae_svd_gn_gamma_sweep(inr, p2_ds: dict, gt_all, sf_all, device="cuda", amp_dtype=torch.bfloat16):
    """Pre-Flight Fix #2: Cleanly separates gn_gamma (GN tempering power) from whiten_p (semi-whitening exponent).
    Verifies mathematically that whiten_p in {0.0, 0.5, 1.0} produces identical Zero-VAE SVD reconstruction.
    """
    print("\n--- TMLR-1.3: Zero-VAE SVD-512 Tempering Sweep (gn_gamma) + whiten_p Invariance Sanity Check ---", flush=True)
    cm, cs = p2_ds["code_mean"].float(), p2_ds["code_std"].float().clamp_min(1e-5)
    tr_norm = (p2_ds["train_codes"].float() - cm) / cs
    va_norm = (p2_ds["val_codes"].float() - cm) / cs
    # Untempered dataset-mean normalized Gauss-Newton sensitivity f_bar_raw = mean(F_i * sigma_i^2) / med
    if "train_fisher_raw" in p2_ds:
        f_raw = (p2_ds["train_fisher_raw"].float() / max(float(p2_ds["fisher_med_scale"]), 1e-12)).mean(dim=0).clamp(0.04, 100.0)
    else:
        # Reverse the pow(0.5) tempering stored in train_fisher
        f_raw = p2_ds["train_fisher"].float().pow(2.0).mean(dim=0).clamp(0.04, 100.0)

    # 1) Exact math invariance check for whiten_p in {0.0, 0.5, 1.0} at fixed gn_gamma=0.50
    w_ref = f_raw.pow(0.50 * 0.5).clamp(0.2, 10.0)  # D_F = diag(f_bar^(gamma/2))
    X_tr_w = (tr_norm.to(device) * w_ref.unsqueeze(0).to(device))
    _, S_s, Vh = torch.linalg.svd(X_tr_w, full_matrices=False)
    V512 = Vh[:512].cpu()  # (512, D)
    sigma_k = (S_s[:512].cpu() / math.sqrt(max(1, tr_norm.shape[0] - 1))).clamp_min(1e-4)
    recs_by_p = {}
    for p_val in (0.0, 0.5, 1.0):
        W_enc = (V512 * w_ref.unsqueeze(0)) / sigma_k.pow(p_val).unsqueeze(1)
        W_dec = (V512.T * sigma_k.pow(p_val).unsqueeze(0)) / w_ref.unsqueeze(1)
        recs_by_p[p_val] = (va_norm @ W_enc.T) @ W_dec.T
    max_diff_05 = float((recs_by_p[0.5] - recs_by_p[0.0]).abs().max().item())
    max_diff_10 = float((recs_by_p[1.0] - recs_by_p[0.0]).abs().max().item())
    print(f"  [Math Sanity Check] Zero-VAE SVD invariance to whiten_p: max|rec(p=0.5)-rec(p=0.0)|={max_diff_05:.2e}, max|rec(p=1.0)-rec(p=0.0)|={max_diff_10:.2e}", flush=True)

    # 2) True Gauss-Newton tempering power sweep: gn_gamma in {0.0 (D_F=I), 0.25, 0.50, 1.00}
    sweep = {"whiten_p_invariance_max_abs_diff": {"p0.5_vs_p0.0": max_diff_05, "p1.0_vs_p0.0": max_diff_10}}
    for gamma in (0.0, 0.25, 0.50, 1.00):
        # D_F = diag(clamp(f_bar^gamma, 0.2, 10.0)^0.5) so weighted L2 uses f_bar^gamma
        d_f = torch.ones_like(f_raw) if gamma == 0.0 else f_raw.pow(gamma).clamp(0.2, 10.0).sqrt()
        d_f_dev = d_f.unsqueeze(0).to(device)
        _, S_g, Vh_g = torch.linalg.svd(tr_norm.to(device) * d_f_dev, full_matrices=False)
        V512_g = Vh_g[:512].cpu()
        w_cpu = d_f.unsqueeze(0)
        va_w = va_norm * w_cpu
        va_proj_w = (va_w @ V512_g.T) @ V512_g
        val_var_pct = round(100.0 * float((va_proj_w ** 2).sum().item()) / max(float((va_w ** 2).sum().item()), 1e-12), 2)
        va_hat_codes = (va_proj_w / w_cpu) * cs + cm
        tag = f"svd512_gn_gamma_{gamma:.2f}"
        m_res = eval_all677_unitcube(inr, va_hat_codes, gt_all, sf_all, tag, device, amp_dtype)
        m_res["weighted_val_var_512_pct"] = val_var_pct
        sweep[tag] = m_res
    return sweep


def train_and_eval_uncond_vae_full(fast_inr, p2_ds: dict, cfg_p3: dict, gt_all, sf_all,
                                   out_dir: str, use_gn: bool, use_3d_distill: bool, whiten_p: float,
                                   epochs: int = 90, device="cuda", amp_dtype=torch.bfloat16):
    """Full 5,422-chair 100% Unconditional 512-D Skip KL-VAE + All-677 eval + +15% noise stress test + Skip Ratio."""
    os.makedirs(out_dir, exist_ok=True)
    best_p = os.path.join(out_dir, "best.pt")
    report_p = os.path.join(out_dir, "eval_report.json")
    name = os.path.basename(out_dir)

    cm = p2_ds["code_mean"].float()
    cs = p2_ds["code_std"].float().clamp_min(1e-5)
    cm_dev, cs_dev = cm.to(device), cs.to(device)
    tr_norm = ((p2_ds["train_codes"].float() - cm) / cs).float()
    va_norm = ((p2_ds["val_codes"].float() - cm) / cs).float()
    if use_gn:
        tr_fish = p2_ds["train_fisher"].float().clamp(0.2, 10.0)
        va_fish = p2_ds["val_fisher"].float().clamp(0.2, 10.0)
    else:
        tr_fish = torch.ones_like(tr_norm)
        va_fish = torch.ones_like(va_norm)

    LT, LC, HDIM = int(cfg_p3["latent_tokens"]), int(cfg_p3["latent_ch"]), int(cfg_p3["hidden_dim"])
    LDIM, BS = LT * LC, int(cfg_p3["batch_size"])

    with torch.no_grad():
        X_tr = tr_norm.to(device)
        sqrt_g = torch.sqrt(tr_fish.mean(dim=0).clamp_min(0.1).to(device))
        _, S_s, V_s = torch.svd_lowrank(X_tr * sqrt_g.unsqueeze(0), q=min(LDIM + 32, min(X_tr.shape) - 1), niter=8)
        S_k, V_k = S_s[:LDIM], V_s[:, :LDIM]
        sigma_k = (S_k / math.sqrt(max(1, X_tr.shape[0] - 1))).clamp_min(1e-4)
        W_enc = ((V_k.T * sqrt_g.unsqueeze(0)) / sigma_k.pow(whiten_p).unsqueeze(1)).contiguous()
        W_dec = ((V_k * sigma_k.pow(whiten_p).unsqueeze(0)) / sqrt_g.unsqueeze(1)).contiguous()
        del X_tr, S_s, V_s
        cleanup_gpu()

    set_seed(42)
    vae = SVDSkipFisherKLVAE(fast_inr.code_dim, LT, LC, HDIM, True, -7.0, 512, W_enc, W_dec).to(device)

    if os.path.exists(best_p) and os.path.exists(report_p):
        print(f"  [{name}] Loaded cached checkpoint & report.", flush=True)
        return json.load(open(report_p))

    if os.path.exists(best_p):
        ck = safe_load(best_p, map_location=device)
        vae.load_state_dict(ck["model_state_dict"]); vae.eval()
        train_vram = ck.get("train_peak_vram_gb", 0.0)
        train_sec = ck.get("train_wall_sec", 0.0)
    else:
        lin_p = list(vae.enc_lin.parameters()) + list(vae.dec_lin.parameters())
        lin_ids = set(id(p) for p in lin_p)
        res_p = [p for p in vae.parameters() if id(p) not in lin_ids]
        opt = torch.optim.AdamW([
            {"params": lin_p, "lr": float(cfg_p3["lr_lin"]), "weight_decay": 1e-4},
            {"params": res_p, "lr": float(cfg_p3["lr_res"]), "weight_decay": 1e-4},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        tr_loader = DataLoader(TensorDataset(tr_norm, tr_fish), batch_size=BS, shuffle=True, drop_last=True)
        va_loader = DataLoader(TensorDataset(va_norm, va_fish), batch_size=BS, shuffle=False)

        reset_vram()
        t0 = time.time()
        best_iou, best_sd, ema_ratio, gstep = -1.0, None, None, 0
        no_improve_evals = 0
        early_stopped_epoch = None
        for ep in range(1, epochs + 1):
            vae.train()
            fa = 0.0 if (not use_3d_distill or ep < 4) else (0.90 * ((ep - 3) / 13.0) if ep <= 16 else 0.90)
            kl_w = float(cfg_p3["beta_kl"]) * min(1.0, ep / 10.0)
            for cn, fw in tr_loader:
                gstep += 1
                cn, fw = cn.to(device), fw.to(device)
                opt.zero_grad(set_to_none=True)
                rec, _, aux = vae(cn, deterministic=False, input_noise_std=float(cfg_p3["in_noise"]))
                l_rec = (fw * (rec - cn).pow(2)).mean()
                l_kl = aux["kl"]
                if fa > 0.0:
                    l_func, _, _ = curvature_adaptive_surface_distill(fast_inr, rec, cn, cm_dev, cs_dev, float(cfg_p3["asym_w"]), amp_dtype)
                    if (gstep % 20 == 0) or (ema_ratio is None):
                        g_fi = torch.autograd.grad(l_rec, rec, retain_graph=True)[0]
                        g_fu = torch.autograd.grad(l_func, rec, retain_graph=True)[0]
                        rr = (g_fi.norm() / (g_fu.norm() + 1e-8)).clamp(0.05, 40.0).item()
                        ema_ratio = rr if ema_ratio is None else (0.9 * ema_ratio + 0.1 * rr)
                    loss = l_rec + (fa * ema_ratio) * l_func + kl_w * l_kl
                else:
                    loss = l_rec + kl_w * l_kl
                if not torch.isfinite(loss):
                    print(f"  [{name}] EARLY STOP at ep {ep}: non-finite loss!", flush=True)
                    early_stopped_epoch = ep
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(vae.parameters(), 2.0)
                opt.step()
            if early_stopped_epoch is not None:
                break
            sched.step()
            if ep % 15 == 0 or ep == epochs:
                vae.eval()
                viou = vl1 = 0.0
                with torch.no_grad():
                    for cn, _ in va_loader:
                        cn = cn.to(device)
                        rec, _, _ = vae(cn, deterministic=True)
                        _, l1v, iouv = curvature_adaptive_surface_distill(fast_inr, rec, cn, cm_dev, cs_dev, float(cfg_p3["asym_w"]), amp_dtype)
                        vl1 += l1v; viou += iouv
                viou /= max(1, len(va_loader)); vl1 /= max(1, len(va_loader))
                if viou >= best_iou + 0.0005:
                    best_iou = viou
                    best_sd = {k: v.detach().cpu().clone() for k, v in vae.state_dict().items()}
                    no_improve_evals = 0
                else:
                    if best_sd is None:
                        best_iou = viou
                        best_sd = {k: v.detach().cpu().clone() for k, v in vae.state_dict().items()}
                    no_improve_evals += 1
                print(f"  [{name}] ep {ep:02d}/{epochs} | val_IoU={100*viou:.2f}% (best={100*best_iou:.2f}%, stall={no_improve_evals}) val_L1={vl1:.5f} | {time.time()-t0:.1f}s", flush=True)
                if ep >= 45 and no_improve_evals >= 2:
                    early_stopped_epoch = ep
                    print(f"  [{name}] EARLY STOPPED cleanly at ep {ep} (no >=0.05% val_IoU gain for 2 evals).", flush=True)
                    break
        train_vram = peak_vram_gb()
        train_sec = time.time() - t0
        vae.load_state_dict(best_sd); vae.eval()
        # Extract full train/val latents & val reconstructions
        with torch.no_grad():
            tr_lats = torch.cat([vae.encode(tr_norm[s:s + 128].to(device))[0].reshape(-1, LDIM).cpu() for s in range(0, tr_norm.shape[0], 128)])
            va_lats = torch.cat([vae.encode(va_norm[s:s + 128].to(device))[0].reshape(-1, LDIM).cpu() for s in range(0, va_norm.shape[0], 128)])
            va_recs = torch.cat([(vae.decode(va_lats[s:s + 128].to(device)).cpu() * cs) + cm for s in range(0, va_lats.shape[0], 128)])
        safe_torch_save({
            "model_state_dict": best_sd, "train_latents": tr_lats, "val_latents": va_lats,
            "val_rec_codes": va_recs, "train_peak_vram_gb": train_vram, "train_wall_sec": round(train_sec, 2),
            "early_stopped_epoch": early_stopped_epoch,
            "whiten_p": whiten_p, "use_gn": use_gn, "use_3d_distill": use_3d_distill,
        }, best_p)

    ck = safe_load(best_p, map_location="cpu")
    tr_lats, va_lats, va_recs = ck["train_latents"], ck["val_latents"], ck["val_rec_codes"]

    # MLP Residual-to-Skip Norm Ratio on val latents
    with torch.no_grad():
        zf = va_lats.to(device)
        lin_out = vae.dec_lin(zf)
        res_out = vae.dec_res_out(vae.dec_res_trunk(zf))
        res_to_skip_ratio = float((res_out.norm(dim=-1) / lin_out.norm(dim=-1).clamp_min(1e-6)).mean().item())

    # Clean All-677 eval
    clean_eval = eval_all677_unitcube(fast_inr, va_recs, gt_all, sf_all, f"{name}-Clean677", device, amp_dtype)

    # +15% Latent Gaussian Noise Stress Test on ALL 677 chairs
    g_n = torch.Generator().manual_seed(777)
    lat_std = tr_lats.std(dim=0, keepdim=True).clamp_min(1e-5)
    va_lats_noisy = va_lats + torch.randn(va_lats.shape, generator=g_n) * (0.15 * lat_std)
    with torch.no_grad():
        va_recs_noisy = torch.cat([(vae.decode(va_lats_noisy[s:s + 128].to(device)).cpu() * cs) + cm for s in range(0, va_lats_noisy.shape[0], 128)])
    noisy_eval = eval_all677_unitcube(fast_inr, va_recs_noisy, gt_all, sf_all, f"{name}-Noise15-677", device, amp_dtype, compute_eik_stride=16)

    geom_stats = representation_geometry_stats(tr_lats, va_lats, gt_all)
    geom_stats["mlp_residual_to_skip_norm_ratio"] = round(res_to_skip_ratio, 4)

    rep = {
        "name": name,
        "coord_scale": COORD_SCALE_TAG,
        "use_gn": use_gn,
        "use_3d_distill": use_3d_distill,
        "whiten_p": whiten_p,
        "train_n": int(tr_norm.shape[0]),
        "train_peak_vram_gb": train_vram,
        "train_wall_sec": round(train_sec, 2),
        "early_stopped_epoch": ck.get("early_stopped_epoch"),
        "clean_677": clean_eval,
        "noise15_677": noisy_eval,
        "latent_geometry": geom_stats,
    }
    with open(report_p, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    return rep


class GlobalDense7441INR(nn.Module):
    """Exact 7,441-D Global Dense baseline (D=256, L=3, r_in=32, r_global=48, zero spatial anchors)."""
    def __init__(self, hidden_dim=256, num_hidden=3, r_in=32, r_global=48,
                 omega_global=(2.0, 5.5), omega_local=(5.0, 11.5), r_prior=0.45):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_hidden = num_hidden
        self.r_in = r_in
        self.r_global = r_global
        self.r_prior = r_prior
        self.part_shapes = [
            (r_in, 3), (r_in,), (num_hidden, r_global, r_global), (num_hidden, r_global), (1, hidden_dim), (1,)
        ]
        self.part_sizes = [int(math.prod(s)) for s in self.part_shapes]
        self.code_dim = int(sum(self.part_sizes))  # 96 + 32 + 6912 + 144 + 256 + 1 = 7,441 EXACT!

        self.w_in = nn.Parameter(torch.empty(hidden_dim, 3).uniform_(-1.0 / 3.0, 1.0 / 3.0))
        self.b_in = nn.Parameter(torch.empty(hidden_dim).uniform_(-1.0 / 3.0, 1.0 / 3.0))
        half = hidden_dim // 2
        self.register_buffer("omega_vec", torch.cat([
            torch.linspace(omega_global[0], omega_global[1], half),
            torch.linspace(omega_local[0], omega_local[1], hidden_dim - half),
        ]))
        self.u_in_raw = nn.Parameter(torch.randn(hidden_dim, r_in) / math.sqrt(hidden_dim))
        self.w_bases, self.b_bases, self.u_raws, self.v_raws = nn.ParameterList(), nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
        for l in range(num_hidden):
            std_l = 0.035 * (0.82 ** l)
            self.w_bases.append(nn.Parameter(torch.randn(hidden_dim, hidden_dim) * std_l))
            self.b_bases.append(nn.Parameter(torch.zeros(hidden_dim)))
            self.u_raws.append(nn.Parameter(torch.randn(hidden_dim, r_global) / math.sqrt(hidden_dim)))
            self.v_raws.append(nn.Parameter(torch.randn(hidden_dim, r_global) / math.sqrt(hidden_dim)))
        self.w_out_base = nn.Parameter(torch.randn(1, hidden_dim) * 0.01)
        self.b_out_base = nn.Parameter(torch.zeros(1))
        self.frozen_bases = None

    def get_ortho_bases(self):
        if self.frozen_bases is not None:
            return self.frozen_bases
        U_in, _ = torch.linalg.qr(self.u_in_raw, mode="reduced")
        Us, Vs = [], []
        for l in range(self.num_hidden):
            U, _ = torch.linalg.qr(self.u_raws[l], mode="reduced")
            V, _ = torch.linalg.qr(self.v_raws[l], mode="reduced")
            Us.append(U); Vs.append(V)
        return U_in, Us, Vs

    @torch.no_grad()
    def freeze_bases_(self):
        self.frozen_bases = self.get_ortho_bases()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, pts: torch.Tensor, flat_codes: torch.Tensor, cached_bases=None):
        U_in, Us, Vs = self.get_ortho_bases() if cached_bases is None else cached_bases
        B, ptr, parts = flat_codes.shape[0], 0, []
        for sz, shp in zip(self.part_sizes, self.part_shapes):
            parts.append(flat_codes[:, ptr:ptr + sz].view((B,) + shp)); ptr += sz
        R_in, c_in, R_g, c_g, dw_out, db_out = parts

        y_in = F.linear(pts, self.w_in, self.b_in) + torch.matmul(
            0.20 * (torch.bmm(pts, R_in.transpose(1, 2)) + c_in.unsqueeze(1)), U_in.T
        )
        h = torch.sin(self.omega_vec * y_in)
        for l in range(self.num_hidden):
            base = F.linear(h, self.w_bases[l], self.b_bases[l])
            hv = torch.matmul(h, Vs[l])
            hr = torch.bmm(hv, R_g[:, l].transpose(1, 2)) + c_g[:, l].unsqueeze(1)
            h = F.silu(base + torch.matmul(hr, Us[l].T))
        res = torch.bmm(h, (self.w_out_base.unsqueeze(0) + 0.10 * dw_out).transpose(1, 2)) + (
            self.b_out_base.view(1, 1, 1) + 0.10 * db_out.view(-1, 1, 1)
        )
        sphere = torch.sqrt((pts.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6) - self.r_prior
        return sphere + res.float()


def run_global_dense_7441_baseline(idx_d: dict, cfg: dict, gt_all, sf_all, out_dir: str,
                                   train_shards: int = 16, device="cuda", amp_dtype=torch.bfloat16):
    """Ablation #8: Global Dense 7,441-D -> 512-D Uncond VAE evaluated on exact same ALL 677 val split."""
    print("\n--- TMLR-1.8: Global Dense 7,441-D -> 512-D Baseline (ALL 677 Val Chairs) ---", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    rep_p = os.path.join(out_dir, "global_dense_report.json")
    if os.path.exists(rep_p):
        print(f"  [GlobalDense-7441] Loaded cached report.", flush=True)
        return json.load(open(rep_p))

    p1_ckpt = os.path.join(out_dir, "phase1_global_dense_7441.pt")
    model = GlobalDense7441INR().to(device)
    if os.path.exists(p1_ckpt):
        ck = safe_load(p1_ckpt, map_location=device)
        model.load_state_dict(ck["state_dict"]); model.eval(); model.freeze_bases_()
        init_mean = ck["train_code_mean"].float().to(device)
    else:
        # Phase 1: 10,000 steps on exact same 1,024 chairs
        gts, sfs, uns = [], [], []
        for sh in idx_d["splits"]["train"]["shards"][:8]:
            d = safe_load(sh["shard_pt"])
            gts.append(d["gt"].float()); sfs.append(d["surf"].float()); uns.append(d["unif"].float())
        tr_gt, tr_sf, tr_un = torch.cat(gts)[:1024].to(device), torch.cat(sfs)[:1024].to(device), torch.cat(uns)[:1024].to(device)
        theta_bank = nn.Parameter(torch.zeros(1024, model.code_dim, device=device))
        opt = torch.optim.AdamW([
            {"params": list(model.w_bases.parameters()), "lr": 1.5e-3, "weight_decay": 0.10},
            {"params": [model.w_in], "lr": 1.5e-3, "weight_decay": 1e-2},
            {"params": [model.u_in_raw] + list(model.u_raws.parameters()) + list(model.v_raws.parameters()), "lr": 5e-3, "weight_decay": 0.0},
            {"params": [model.b_in, model.w_out_base, model.b_out_base] + list(model.b_bases.parameters()), "lr": 1.5e-3, "weight_decay": 1e-5},
            {"params": [theta_bank], "lr": 1e-2, "weight_decay": 1e-3},
        ])
        steps = 10000
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
        t0 = time.time()
        model.train()
        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            bi = torch.randint(0, 1024, (32,), device=device)
            th = theta_bank[bi]
            ig = torch.randint(0, tr_gt.shape[1], (1024,), device=device)
            is_ = torch.randint(0, tr_sf.shape[1], (1024,), device=device)
            iu = torch.randint(0, tr_un.shape[1], (512,), device=device)
            pg, ps, ss, pu, su = tr_gt[bi][:, ig], tr_sf[bi][:, is_, :3], tr_sf[bi][:, is_, 3:], tr_un[bi][:, iu, :3], tr_un[bi][:, iu, 3:]
            bases = model.get_ortho_bases()
            pred_g, pred_s, pred_u = model(pg, th, bases), model(ps, th, bases), model(pu, th, bases)
            l_z = pred_g.abs().mean()
            ds_ = pred_s - ss
            l_s = (ds_.abs() * torch.where((ss < 0) & (ds_ > 0), 2.8, 1.0)).mean()
            l_u = F.l1_loss(pred_u, su)
            if step % 2 == 0:
                pe = torch.cat([ps[:, :96], pu[:, :64]], dim=1).detach().requires_grad_(True)
                gr = torch.autograd.grad(model(pe, th, bases).sum(), pe, create_graph=True)[0]
                l_e = (torch.sqrt((gr ** 2).sum(-1) + 1e-12) - 1.0).abs().mean()
            else:
                l_e = torch.tensor(0.0, device=device)
            loss = 3.5 * l_z + 2.5 * l_s + l_u + 0.40 * l_e + 2e-4 * th.pow(2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_([theta_bank], 2.0)
            opt.step(); sched.step()
            if step % 2500 == 0 or step == steps:
                print(f"  [GlobalDense-7441 P1] step {step:5d}/{steps} | ZeroL1={l_z.item():.5f} | {(time.time()-t0)/60:.1f}m", flush=True)
        model.eval(); model.freeze_bases_()
        init_mean = theta_bank.detach().mean(dim=0, keepdim=True).cpu()
        safe_torch_save({"state_dict": model.state_dict(), "train_code_mean": init_mean}, p1_ckpt)
        init_mean = init_mean.to(device)

    # Phase 2 on train_shards (2,048 chairs) + ALL 677 val chairs (fast at D=256!)
    ds_p = os.path.join(out_dir, f"p2_gd7441_tr{train_shards}sh.pt")
    if os.path.exists(ds_p):
        gd_ds = safe_load(ds_p)
    else:
        cfg_gd = dict(cfg["phase2"])
        cfg_gd["steps"] = 1200
        cfg_gd["lr"] = 2.5e-2
        cfg_gd["fisher_probes"] = 4
        packs = {}
        for sp in ("train", "val"):
            shards = idx_d["splits"][sp]["shards"][:train_shards] if sp == "train" else idx_d["splits"][sp]["shards"]
            sp_c, sp_f = [], []
            for si, sh in enumerate(shards):
                sh_p = os.path.join(out_dir, f"{sp}_sh{si:03d}.pt")
                if os.path.exists(sh_p):
                    sd = safe_load(sh_p); sp_c.append(sd["c"]); sp_f.append(sd["f"]); continue
                d = safe_load(sh["shard_pt"])
                tb, fb, _, _, _ = fit_batch_cores_and_fp32_fisher(model, d["gt"], d["surf"], d["unif"], init_mean, cfg_gd)
                safe_torch_save({"c": tb.half(), "f": fb.float()}, sh_p)
                sp_c.append(tb.half()); sp_f.append(fb.float())
                if (si + 1) % 4 == 0 or (si + 1) == len(shards):
                    print(f"  [GlobalDense-7441 P2:{sp}] shard {si+1}/{len(shards)}", flush=True)
            packs[sp] = {"c": torch.cat(sp_c), "f": torch.cat(sp_f)}
        tr_c, va_c = packs["train"]["c"].float(), packs["val"]["c"].float()
        cm, cs = tr_c.mean(0), tr_c.std(0).clamp_min(1e-5)
        tr_fn = (packs["train"]["f"].float() * (cs ** 2).unsqueeze(0)).clamp_min(1e-12)
        va_fn = (packs["val"]["f"].float() * (cs ** 2).unsqueeze(0)).clamp_min(1e-12)
        med = float(tr_fn.median().item())
        gd_ds = {
            "code_mean": cm, "code_std": cs, "fisher_med_scale": med,
            "train_codes": packs["train"]["c"], "train_fisher": (tr_fn / med).pow(0.5).clamp(0.2, 10.0).half(),
            "val_codes": packs["val"]["c"], "val_fisher": (va_fn / med).pow(0.5).clamp(0.2, 10.0).half(),
        }
        safe_torch_save(gd_ds, ds_p)

    p2_m = eval_all677_unitcube(model, gd_ds["val_codes"].float(), gt_all, sf_all, "GlobalDense7441-P2-677", device, amp_dtype)
    geom_p2 = representation_geometry_stats(gd_ds["train_codes"].float(), gd_ds["val_codes"].float(), gt_all)
    vae_m = train_and_eval_uncond_vae_full(model, gd_ds, cfg["phase3"], gt_all, sf_all, os.path.join(out_dir, "vae_gd7441"), True, True, 0.50, epochs=75, device=device, amp_dtype=amp_dtype)
    rep = {"phase2_677": p2_m, "phase2_geometry": geom_p2, "vae_512_677": vae_m}
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="/content/work/data_cache/chair")
    ap.add_argument("--wa1792_p1_ckpt", type=str, default="/content/work/tmlr_phase1/ckpts/phase1_wa1792.pt")
    ap.add_argument("--wa512_p1_ckpt", type=str, default="/content/work/tmlr_phase1/ckpts/phase1_direct_wa512.pt")
    ap.add_argument("--kt3_dir", type=str, default="/content/work/tmlr_phase1/p2_cache")
    ap.add_argument("--work_dir", type=str, default="/content/work/tmlr_phase1/tmlr1")
    ap.add_argument("--run_logs_dir", type=str, default="/content/work/run_logs")
    ap.add_argument("--config", type=str, default="configs/tmlr_uncond.yaml")
    ap.add_argument("--vae_epochs", type=int, default=90)
    ap.add_argument("--direct512_train_shards", type=int, default=None)
    ap.add_argument("--gd_train_shards", type=int, default=16)
    args = ap.parse_args()

    set_seed(42)
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.run_logs_dir, exist_ok=True)
    device, amp_dtype, _, _ = get_device_and_amp()
    cfg = load_yaml_config(args.config)
    t_total = time.time()

    print("================ TMLR-1: FULL 5,422-CHAIR REPRESENTATION & STAGE 2 ABLATION SUITE ================", flush=True)
    print(f"Coordinate Scale Locked: {COORD_SCALE_TAG}", flush=True)
    idx_d = json.load(open(os.path.join(args.data_dir, "dataset_index.json")))
    gt_all, sf_all = load_all_val_gt_surf(idx_d)
    print(f"Official Chair split: train={sum(s['count'] for s in idx_d['splits']['train']['shards'])} ({len(idx_d['splits']['train']['shards'])} shards), val={gt_all.shape[0]} ({len(idx_d['splits']['val']['shards'])} shards)", flush=True)

    # Auto-train Phase 1 checkpoints if missing (fresh VM recovery)
    def _ensure_p1(ckpt_path: str, k_glob: int, k_loc: int, steps: int, tag: str):
        if os.path.exists(ckpt_path):
            print(f"  [Phase 1 {tag}] Using existing checkpoint: {ckpt_path}", flush=True)
            return ckpt_path
        os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)
        print(f"  [Phase 1 {tag}] Missing {ckpt_path} -> training {steps} steps on 1,024 train chairs...", flush=True)
        gts, sfs, uns = [], [], []
        for sh in idx_d["splits"]["train"]["shards"][:8]:
            d = safe_load(sh["shard_pt"])
            gts.append(d["gt"].float()); sfs.append(d["surf"].float()); uns.append(d["unif"].float())
        tr_gt1k, tr_sf1k, tr_un1k = torch.cat(gts)[:1024], torch.cat(sfs)[:1024], torch.cat(uns)[:1024]
        cfg_p1 = dict(cfg["phase1"])
        cfg_p1["k_global"] = k_glob
        cfg_p1["k_local"] = k_loc
        cfg_p1["steps"] = steps
        train_phase1_v4(tr_gt1k, tr_sf1k, tr_un1k, cfg_p1, ckpt_path, latest_path=ckpt_path + ".latest.pt", device=device)
        return ckpt_path

    wa1792_ckpt = _ensure_p1(args.wa1792_p1_ckpt, 512, 160, 12000, "WA-1792")
    wa512_ckpt = _ensure_p1(args.wa512_p1_ckpt, 160, 44, 10000, "Direct-WA-512")

    # 1. Full 5,422-chair Phase 2 for WA-1792 (reuses cached shards!)
    print("\n--- TMLR-1.1: Full 5,422-Chair Phase 2 (WA-1792) ---", flush=True)
    p2_1792 = fit_phase2_full(wa1792_ckpt, idx_d, os.path.join(args.kt3_dir, "p2_wa1792"), cfg["phase2"], compute_fisher_train=True, device=device)
    inr_1792 = FastLocalizedINR_V4.from_checkpoint(wa1792_ckpt, device=device)
    m_p2_1792 = eval_all677_unitcube(inr_1792, p2_1792["val_codes"].float(), gt_all, sf_all, "Full-P2-WA1792-677", device, amp_dtype)
    geom_1792 = representation_geometry_stats(p2_1792["train_codes"].float(), p2_1792["val_codes"].float(), gt_all)

    # 2. Full 5,422-chair Phase 2 for Direct-WA-512 (ZERO VAE; reuses cached shards!)
    print(f"\n--- TMLR-1.2: Phase 2 (Direct-WA-512, Zero VAE, train_shards={args.direct512_train_shards or 'ALL'}) ---", flush=True)
    p2_512 = fit_phase2_full(wa512_ckpt, idx_d, os.path.join(args.kt3_dir, "p2_direct_wa512"), cfg["phase2"], compute_fisher_train=False, max_train_shards=args.direct512_train_shards, device=device)
    inr_512 = FastLocalizedINR_V4.from_checkpoint(wa512_ckpt, device=device)
    m_p2_512 = eval_all677_unitcube(inr_512, p2_512["val_codes"].float(), gt_all, sf_all, "Full-Direct-WA512-677", device, amp_dtype)
    # +15% noise stress test on Direct-WA-512 (all 677)
    g_n = torch.Generator().manual_seed(777)
    va_512 = p2_512["val_codes"].float()
    std_512 = p2_512["code_std"].float().unsqueeze(0)
    m_p2_512_n15 = eval_all677_unitcube(inr_512, va_512 + torch.randn(va_512.shape, generator=g_n) * (0.15 * std_512), gt_all, sf_all, "Full-Direct-WA512-Noise15-677", device, amp_dtype, compute_eik_stride=16)
    geom_512 = representation_geometry_stats(p2_512["train_codes"].float(), p2_512["val_codes"].float(), gt_all)

    # 3. Zero-VAE SVD-512 gn_gamma sweep + whiten_p math invariance check
    svd_sweep = run_zero_vae_svd_gn_gamma_sweep(inr_1792, p2_1792, gt_all, sf_all, device, amp_dtype)

    # 4-7. Five Full-5,422-Chair Unconditional 512-D VAEs (90 epochs, lambda_sem=0)
    vae_specs = [
        ("vae_gn_p050_l3d", True, True, 0.50),
        ("vae_gn_p050_nol3d", True, False, 0.50),
        ("vae_dfI_p050_l3d", False, True, 0.50),
        ("vae_gn_p000_l3d", True, True, 0.00),
        ("vae_gn_p100_l3d", True, True, 1.00),
    ]
    vae_reports = {}
    for vname, u_gn, u_3d, wp in vae_specs:
        print(f"\n--- TMLR-1 VAE: {vname} (use_gn={u_gn}, use_3d={u_3d}, whiten_p={wp}, N_train=5422) ---", flush=True)
        vae_reports[vname] = train_and_eval_uncond_vae_full(
            inr_1792, p2_1792, cfg["phase3"], gt_all, sf_all,
            os.path.join(args.work_dir, vname), u_gn, u_3d, wp, epochs=args.vae_epochs, device=device, amp_dtype=amp_dtype
        )

    # 8. Global Dense 7,441-D -> 512-D Baseline on exact same N=677 split
    gd_report = run_global_dense_7441_baseline(idx_d, cfg, gt_all, sf_all, os.path.join(args.work_dir, "global_dense_7441"), train_shards=args.gd_train_shards, device=device, amp_dtype=amp_dtype)

    # Branch Rule 2 check (prune L_3D if gain < 0.5 pts on full 5,422 chairs)
    f1_with3d = vae_reports["vae_gn_p050_l3d"]["clean_677"]["all_677"]["f1_pct"]
    f1_no3d = vae_reports["vae_gn_p050_nol3d"]["clean_677"]["all_677"]["f1_pct"]
    f1_dfI = vae_reports["vae_dfI_p050_l3d"]["clean_677"]["all_677"]["f1_pct"]
    f1_dir512 = m_p2_512["all_677"]["f1_pct"]

    summary = {
        "coord_scale": COORD_SCALE_TAG,
        "phase2_wa1792_all677": m_p2_1792,
        "phase2_wa1792_geometry": geom_1792,
        "direct_wa512_all677": m_p2_512,
        "direct_wa512_noise15_677": m_p2_512_n15,
        "direct_wa512_geometry": geom_512,
        "zero_vae_svd512_gn_gamma_sweep": svd_sweep,
        "uncond_vaes_full5422": vae_reports,
        "global_dense_7441_baseline": gd_report,
        "branch_checks": {
            "branch_rule2_l3d_gain_pts": round(f1_with3d - f1_no3d, 3),
            "branch_rule2_prune_l3d": bool((f1_with3d - f1_no3d) < 0.5),
            "df_gain_over_dfI_full5422_pts": round(f1_with3d - f1_dfI, 3),
            "direct512_vs_vae_full5422_pts": round(f1_dir512 - f1_with3d, 3),
            "val16_vs_661_delta_wa1792": round(abs(m_p2_1792["val_0_16"]["f1_pct"] - m_p2_1792["heldout_16_677"]["f1_pct"]), 3),
            "val16_vs_661_delta_dir512": round(abs(m_p2_512["val_0_16"]["f1_pct"] - m_p2_512["heldout_16_677"]["f1_pct"]), 3),
        },
    }
    save_run_record(
        run_logs_dir=args.run_logs_dir,
        week_tag="TMLR1",
        run_id="full5422_rep_and_vae",
        metrics=summary,
        command=" ".join(sys.argv),
        wall_clock_sec=time.time() - t_total,
        split_name="shapenetsdf_chair_full5422_val677",
        eval_n=677,
    )
    print("\n================ TMLR-1 COMPLETE ================", flush=True)
    print(json.dumps(summary["branch_checks"], indent=2), flush=True)


if __name__ == "__main__":
    main()
