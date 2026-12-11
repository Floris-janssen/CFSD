"""KT-3: Full N=677 Unseen Validation (Phase 0) + Stop B-2 (D_F) + Stop B-1 (Direct 512-D WA vs 2-Stage VAE).

100% UNCONDITIONAL (zero Flan-T5, zero OpenCLIP, zero sem_head, zero APG, zero Composite Quality Score).

Executes:
  - KT-3A (Phase 0): Phase 2 fitting of WA-1792 on 1,536 train + ALL 677 unseen val chairs (shard-resumable),
    evaluating Val[0:16] vs Val[16:677] (N=661 non-tuning) vs All 677 at 128^3 MC.
  - KT-3B (Stop B-2 / [TODO-10]): Zero-VAE 512-D SVD (D_F=I vs p=0.5 vs p=1.0) AND 3 Unconditional 512-D VAEs
    (D_F + L_3D, D_F=I + L_3D, D_F + no L_3D), all evaluated on ALL 677 unseen chairs.
  - KT-3C (Stop B-1 / [TODO-5] & [TODO-9]): Direct 512-D Weight-Atoms (k_g=160, 8x44=512-D, NO Stage 2 VAE!)
    vs 2-Stage 1,792->512-D Unconditional VAE on BOTH:
      (1) Full N=677 unseen reconstruction (F@1%, IoU%, 1-Comp%, EikMAE), and
      (2) 3-Seed N=256 (128^3 MC) Unconditional 1D Flow Matching DiT generation against TRUE GT Val[16:272].
  - Strict 10-view multi-angle visual audits saved to run_logs/visual_audits/.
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
from cfsd.metrics import (
    cd_f1_pair, compute_mmd_cov_1nna, pairwise_chamfer_matrix,
    surface_eikonal_mae, voxel_jsd_28,
)
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.trainers.phase1_trainer import train_phase1_v4
from cfsd.trainers.phase2_fitter import fit_batch_cores_and_fp32_fisher
from cfsd.trainers.phase3_trainer import curvature_adaptive_surface_distill
from cfsd.rebuttal.w1_full_eval_and_latency import extract_mesh_narrowband, _summarize_slice
from cfsd.rebuttal.multiview_render import save_10view_audit_sheet, save_method_comparison_grid
from cfsd.option_a.kt1_cifar10_2d import UncondSpectralDiT1D, sample_heun_ode
from cfsd.option_a.logger import reset_vram, peak_vram_gb, save_run_record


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


def fit_phase2_subset(p1_ckpt_path: str, idx_d: dict, out_dir: str, cfg_p2: dict,
                      max_train_shards: int = 12, device="cuda"):
    """Shard-resumable Phase 2 fitting on max_train_shards train shards + ALL val shards (677 chairs)."""
    os.makedirs(out_dir, exist_ok=True)
    ds_path = os.path.join(out_dir, f"p2_dataset_tr{max_train_shards}sh_allval.pt")
    if os.path.exists(ds_path):
        print(f"  [Phase 2] Loaded cached dataset: {ds_path}", flush=True)
        return safe_load(ds_path)

    fast_inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt_path, device=device)
    for p in fast_inr.parameters():
        p.requires_grad_(False)
    p1_ck = safe_load(p1_ckpt_path)
    init_mean_dev = p1_ck["train_code_mean"].float().to(device)
    BS_CH = min(128, int(cfg_p2.get("batch_chairs_fast", 128)))

    split_packs = {}
    for sp in ("train", "val"):
        sp_dir = os.path.join(out_dir, sp)
        os.makedirs(sp_dir, exist_ok=True)
        shards = idx_d["splits"][sp]["shards"]
        if sp == "train":
            shards = shards[:max_train_shards]
        cfg_sp = dict(cfg_p2)
        cfg_sp["steps"] = int(cfg_p2.get("train_steps_fast", 1200)) if sp == "train" else int(cfg_p2.get("val_steps_fast", 1600))
        cfg_sp["lr"] = 2.5e-2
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
            for st in range(0, len(d["model_ids"]), BS_CH):
                en = min(len(d["model_ids"]), st + BS_CH)
                tb, fb, _, _, eb = fit_batch_cores_and_fp32_fisher(
                    fast_inr, d["gt"][st:en], d["surf"][st:en], d["unif"][st:en], init_mean_dev, cfg_sp
                )
                cl.append(tb.half()); fl.append(fb.float()); el.append(eb)
            cc, fc = torch.cat(cl), torch.cat(fl)
            safe_torch_save({"split": sp, "shard_idx": si, "model_ids": d["model_ids"], "codes_fp16": cc, "fisher_fp32": fc}, out_sh)
            sp_mids.extend(d["model_ids"]); sp_codes.append(cc); sp_fish.append(fc)
            dt = time.time() - t0; t_acc += dt; n_new += 1
            eta = (len(shards) - si - 1) * (t_acc / n_new) / 60.0
            print(f"  [P2 {os.path.basename(out_dir)}:{sp}] shard {si+1:02d}/{len(shards):02d} | Eik={torch.cat(el).mean():.4f} | {dt:.1f}s (ETA {eta:.1f}m)", flush=True)
        split_packs[sp] = {"mids": sp_mids, "codes": torch.cat(sp_codes), "fisher": torch.cat(sp_fish)}

    tr_c, va_c = split_packs["train"]["codes"].float(), split_packs["val"]["codes"].float()
    cm, cs = tr_c.mean(dim=0), tr_c.std(dim=0).clamp_min(1e-5)
    cs_sq = (cs ** 2).unsqueeze(0)
    tr_fn = (split_packs["train"]["fisher"].float() * cs_sq).clamp_min(1e-12)
    va_fn = (split_packs["val"]["fisher"].float() * cs_sq).clamp_min(1e-12)
    med_s = float(tr_fn.median().item())

    ds = {
        "model_config": p1_ck["model_config"],
        "code_mean": cm,
        "code_std": cs,
        "fisher_med_scale": med_s,
        "train_mids": split_packs["train"]["mids"],
        "train_codes": split_packs["train"]["codes"],
        "train_fisher": (tr_fn / med_s).pow(0.5).clamp(0.2, 10.0).half(),
        "val_mids": split_packs["val"]["mids"],
        "val_codes": split_packs["val"]["codes"],
        "val_fisher": (va_fn / med_s).pow(0.5).clamp(0.2, 10.0).half(),
    }
    safe_torch_save(ds, ds_path)
    del fast_inr
    cleanup_gpu()
    return ds


def eval_codes_all677_nb(inr, codes_all: torch.Tensor, gt_all, sf_all, name: str,
                         device="cuda", amp_dtype=torch.bfloat16, keep_meshes_n: int = 8):
    """Fast exact 128^3 narrow-band MC evaluation over ALL 677 unseen validation chairs."""
    N = codes_all.shape[0]
    f1s, cds, c1s, mcs, eiks, ious = [], [], [], [], [], []
    kept_meshes = []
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
        if i < keep_meshes_n:
            kept_meshes.append(m)
        u, f1 = cd_f1_pair(m, gt_np)
        f1s.append(f1 * 100.0); cds.append(u)
        nc = len(m.split(only_watertight=False)) if m is not None else 0
        c1s.append(1.0 if nc == 1 else 0.0); mcs.append(float(nc))
        if i % 8 == 0 and m is not None:
            ps_m, _ = trimesh.sample.sample_surface(m, 1024)
            eiks.append(surface_eikonal_mae(inr, th, ps_m))
        else:
            eiks.append(float("nan"))
        if (i + 1) % 200 == 0 or (i + 1) == N:
            print(f"  [{name}] {i+1}/{N} ({time.time()-t0:.1f}s) | F@1%={np.nanmean(f1s):.2f}% IoU={100*np.mean(ious):.2f}% 1C={100*np.mean(c1s):.1f}%", flush=True)

    return {
        "val_0_16": _summarize_slice(f1s, cds, c1s, mcs, eiks, ious, 0, 16),
        "heldout_16_677": _summarize_slice(f1s, cds, c1s, mcs, eiks, ious, 16, N),
        "all_677": _summarize_slice(f1s, cds, c1s, mcs, eiks, ious, 0, N),
    }, kept_meshes


def train_uncond_vae_variant(fast_inr, p2_ds: dict, cfg_p3: dict, out_dir: str,
                             use_gn: bool = True, use_3d_distill: bool = True, whiten_p: float = 0.5,
                             epochs: int = 65, device="cuda"):
    """100% Unconditional 512-D Skip KL-VAE (lambda_sem = 0, ZERO CLIP/T5)."""
    os.makedirs(out_dir, exist_ok=True)
    best_p = os.path.join(out_dir, "best.pt")
    _, amp_dtype, _, _ = get_device_and_amp()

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

    set_seed(42)
    vae = SVDSkipFisherKLVAE(fast_inr.code_dim, LT, LC, HDIM, True, -7.0, 512, W_enc, W_dec).to(device)

    if os.path.exists(best_p):
        ck = safe_load(best_p, map_location=device)
        vae.load_state_dict(ck["model_state_dict"])
        vae.eval()
        return vae, ck.get("val_rec_codes"), ck.get("train_latents"), ck.get("peak_vram_gb", 0.0)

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
    best_score = -1.0
    best_sd = None
    ema_ratio = None
    gstep = 0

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
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep % 15 == 0 or ep == epochs:
            vae.eval()
            viou = vl1 = 0.0
            with torch.no_grad():
                for cn, fw in va_loader:
                    cn = cn.to(device)
                    rec, _, _ = vae(cn, deterministic=True)
                    _, l1v, iouv = curvature_adaptive_surface_distill(fast_inr, rec, cn, cm_dev, cs_dev, float(cfg_p3["asym_w"]), amp_dtype)
                    vl1 += l1v; viou += iouv
            viou /= max(1, len(va_loader)); vl1 /= max(1, len(va_loader))
            if viou > best_score:
                best_score = viou
                best_sd = {k: v.detach().cpu().clone() for k, v in vae.state_dict().items()}
            print(f"  [UncondVAE {os.path.basename(out_dir)}] ep {ep:02d}/{epochs} | val_IoU={100*viou:.2f}% val_L1={vl1:.5f} | {time.time()-t0:.1f}s", flush=True)

    pvram = peak_vram_gb()
    vae.load_state_dict(best_sd)
    vae.eval()
    with torch.no_grad():
        val_recs = []
        for s in range(0, va_norm.shape[0], 128):
            rec, _, _ = vae(va_norm[s:s + 128].to(device), deterministic=True)
            val_recs.append((rec.cpu() * cs) + cm)
        val_rec_codes = torch.cat(val_recs, dim=0)
        tr_lats = []
        for s in range(0, tr_norm.shape[0], 128):
            mu, _ = vae.encode(tr_norm[s:s + 128].to(device))
            tr_lats.append(mu.reshape(mu.shape[0], -1).cpu())
        train_latents = torch.cat(tr_lats, dim=0)

    safe_torch_save({"model_state_dict": best_sd, "val_rec_codes": val_rec_codes, "train_latents": train_latents, "peak_vram_gb": pvram}, best_p)
    return vae, val_rec_codes, train_latents, pvram


def train_and_eval_uncond_3d_dit(train_z_512: torch.Tensor, decode_to_theta_fn, fast_inr,
                                 gt_ref_256: np.ndarray, name: str, out_dir: str,
                                 steps: int = 25000, device="cuda", amp_dtype=torch.bfloat16):
    """100% Unconditional 10-layer 1D Flow Matching DiT -> 3-Seed N=256 (128^3 MC) evaluation vs TRUE GT."""
    os.makedirs(out_dir, exist_ok=True)
    ckpt_p = os.path.join(out_dir, f"{name}_dit_ema.pt")
    t0 = time.time()

    # Semi-whitened (p=0.50) energy-ordered orthogonal PCA basis (avoids blowing up tail noise dims!)
    mu = train_z_512.mean(dim=0, keepdim=True)
    Xc = train_z_512 - mu
    _, _, Vh = torch.linalg.svd(Xc.to(device), full_matrices=False)
    V = Vh.cpu()  # (512, 512)
    Z_ord = Xc @ V.T
    z_std_raw = Z_ord.std(dim=0, keepdim=True).clamp(min=1e-4)
    z_semi = Z_ord / z_std_raw.pow(0.5)
    g_rms = z_semi.pow(2).mean().sqrt().clamp(min=1e-4)
    z_std = z_std_raw.pow(0.5) * g_rms
    Z_norm = (Z_ord / z_std).to(device)
    w_energy = (z_std_raw.squeeze(0).to(device) / z_std_raw.mean().to(device)).pow(0.35).clamp(0.5, 3.0)

    dit = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=384, depth=10, heads=6).to(device)
    ema = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=384, depth=10, heads=6).to(device)
    ema.load_state_dict(dit.state_dict())

    reset_vram()
    if os.path.exists(ckpt_p):
        ck = safe_load(ckpt_p, map_location=device)
        ema.load_state_dict(ck["ema"])
        dit_vram = ck.get("peak_vram_gb", 0.0)
        print(f"  [{name} Uncond DiT] Loaded cached EMA ckpt: {ckpt_p}", flush=True)
    else:
        opt = torch.optim.AdamW(dit.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
        bs = 128
        N = Z_norm.shape[0]
        for step in range(1, steps + 1):
            idx = torch.randint(0, N, (bs,), device=device)
            z1 = Z_norm[idx]
            z0 = torch.randn_like(z1)
            t = torch.sigmoid(torch.randn(bs, device=device) * 0.8)
            zt = (1.0 - t[:, None]) * z0 + t[:, None] * z1
            v_tgt = z1 - z0
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                v_pred = dit(zt, t)
                loss = (((v_pred - v_tgt) ** 2) * w_energy[None, :]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dit.parameters(), 1.0)
            opt.step(); sched.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), dit.parameters()):
                    pe.lerp_(p, 0.002)
            if step % 5000 == 0 or step == steps:
                print(f"  [{name} Uncond DiT] step {step:5d}/{steps} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)
        dit_vram = peak_vram_gb()
        safe_torch_save({"ema": ema.state_dict(), "mu": mu, "V": V, "z_std": z_std, "peak_vram_gb": dit_vram}, ckpt_p)

    # 3-Seed N=256 (128^3 MC) Unconditional Evaluation against TRUE ShapeNetSDF GT point clouds!
    ema.eval()
    V_dev, mu_dev, z_std_dev = V.to(device), mu.to(device), z_std.to(device)
    M_rr = pairwise_chamfer_matrix(gt_ref_256, gt_ref_256, device=device)

    seed_metrics = []
    sample_meshes_seed0 = []
    for si, seed in enumerate([101, 202, 303]):
        g = torch.Generator(device=device).manual_seed(seed)
        z0 = torch.randn(256, 512, generator=g, device=device)
        z_gen_norm = sample_heun_ode(ema, z0, steps=30)  # 59 NFE
        z_gen = (z_gen_norm * z_std_dev) @ V_dev + mu_dev
        theta_gen = decode_to_theta_fn(z_gen)

        pcs_g, c1s, mcs, eiks = [], [], [], []
        for i in range(256):
            th = theta_gen[i:i + 1]
            m, _, _, _ = extract_mesh_narrowband(fast_inr, th, res=128, coarse_res=32, amp_dtype=amp_dtype)
            if si == 0 and i < 8:
                sample_meshes_seed0.append(m)
            if m is not None and len(m.faces) > 0:
                pts, _ = trimesh.sample.sample_surface(m, 2048)
                pcs_g.append(pts.astype(np.float32))
                nc = len(m.split(only_watertight=False))
                c1s.append(1.0 if nc == 1 else 0.0); mcs.append(float(nc))
                if i % 8 == 0:
                    eiks.append(surface_eikonal_mae(fast_inr, th, pts[:1024]))
            else:
                pcs_g.append(np.zeros((2048, 3), dtype=np.float32))
                c1s.append(0.0); mcs.append(0.0)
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
            "mean_components": round(float(np.mean(mcs)), 3),
            "surface_eikmae": round(float(np.nanmean(eiks)), 4),
        }
        seed_metrics.append(sm)
        print(f"  [{name} Gen Seed {seed} N=256 128^3] 1-NNA={sm['cd_l2_1nna_pct']}% COV={sm['cd_l2_cov_pct']}% MMD={sm['cd_l2_mmd_x1e3']} JSD={sm['voxel_jsd_28']} 1C={sm['single_comp_pct']}%", flush=True)

    agg = {
        "n_seeds": 3,
        "eval_n": 256,
        "mc_res": 128,
        "dit_peak_vram_gb": dit_vram,
        "mean_1nna_pct": round(float(np.mean([s["cd_l2_1nna_pct"] for s in seed_metrics])), 2),
        "std_1nna_pct": round(float(np.std([s["cd_l2_1nna_pct"] for s in seed_metrics])), 2),
        "mean_abs_1nna_minus_50": round(float(np.mean([s["abs_1nna_minus_50"] for s in seed_metrics])), 2),
        "mean_cov_pct": round(float(np.mean([s["cd_l2_cov_pct"] for s in seed_metrics])), 2),
        "mean_mmd_x1e3": round(float(np.mean([s["cd_l2_mmd_x1e3"] for s in seed_metrics])), 4),
        "mean_jsd": round(float(np.mean([s["voxel_jsd_28"] for s in seed_metrics])), 5),
        "mean_single_comp_pct": round(float(np.mean([s["single_comp_pct"] for s in seed_metrics])), 2),
        "std_single_comp_pct": round(float(np.std([s["single_comp_pct"] for s in seed_metrics])), 2),
        "mean_surface_eikmae": round(float(np.mean([s["surface_eikmae"] for s in seed_metrics])), 4),
        "per_seed": seed_metrics,
        "wall_sec": round(time.time() - t0, 2),
    }
    return agg, sample_meshes_seed0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="/content/work/data_cache/chair")
    ap.add_argument("--wa1792_p1_ckpt", type=str, default="/content/work/rebuttal_v5/stage0_cfsd_v4/phase1_cfsd_v4.pt")
    ap.add_argument("--work_dir", type=str, default="/content/work/option_a_kt3")
    ap.add_argument("--run_logs_dir", type=str, default="/content/work/run_logs")
    ap.add_argument("--config", type=str, default="configs/v4_default.yaml")
    ap.add_argument("--max_train_shards", type=int, default=8)
    ap.add_argument("--vae_epochs", type=int, default=65)
    ap.add_argument("--dit_steps", type=int, default=25000)
    args = ap.parse_args()

    set_seed(42)
    os.makedirs(args.work_dir, exist_ok=True)
    vis_dir = os.path.join(args.run_logs_dir, "visual_audits")
    os.makedirs(vis_dir, exist_ok=True)
    device, amp_dtype, _, _ = get_device_and_amp()
    cfg = load_yaml_config(args.config)
    t_total = time.time()

    print("================ KT-3: FULL 677 AUDIT + STOP B-2 (D_F) + STOP B-1 (DIRECT 512-D WA) ================", flush=True)
    idx_d = json.load(open(os.path.join(args.data_dir, "dataset_index.json")))
    gt_all_val, sf_all_val = load_all_val_gt_surf(idx_d)
    print(f"Loaded ALL {gt_all_val.shape[0]} unseen official ShapeNetSDF validation chairs.", flush=True)

    # Fixed 256 true GT reference point clouds (2048 pts each) from Val[16:272] (disjoint from Val[0:16])
    rng = np.random.default_rng(2026)
    gt_ref_256 = np.stack([
        gt_all_val[16 + i].numpy()[rng.choice(gt_all_val.shape[1], 2048, replace=False)]
        for i in range(256)
    ], axis=0).astype(np.float32)

    # ------------------------------------------------------------------
    # KT-3A: WA-1792 Phase 2 on 1,536 train + ALL 677 unseen val chairs
    # ------------------------------------------------------------------
    print("\n--- KT-3A: Phase 2 Fitting (WA-1792) on Train + ALL 677 Val ---", flush=True)
    p2_1792 = fit_phase2_subset(args.wa1792_p1_ckpt, idx_d, os.path.join(args.work_dir, "p2_wa1792"), cfg["phase2"], args.max_train_shards, device)
    inr_1792 = FastLocalizedINR_V4.from_checkpoint(args.wa1792_p1_ckpt, device=device)

    p2_677_metrics, p2_meshes = eval_codes_all677_nb(inr_1792, p2_1792["val_codes"].float(), gt_all_val, sf_all_val, "P2-WA1792-677", device, amp_dtype)

    # Zero-VAE 512-D SVD comparison on ALL 677: D_F=I vs p=0.5 vs p=1.0
    print("\n--- KT-3B (Part 1): Zero-VAE 512-D SVD (D_F=I vs p=0.5 vs p=1.0) on ALL 677 ---", flush=True)
    cm, cs = p2_1792["code_mean"].float(), p2_1792["code_std"].float().clamp_min(1e-5)
    tr_norm = (p2_1792["train_codes"].float() - cm) / cs
    va_norm = (p2_1792["val_codes"].float() - cm) / cs
    tr_fish = p2_1792["train_fisher"].float().clamp(0.2, 10.0)
    f_mean = tr_fish.mean(dim=0).clamp_min(0.1)

    svd_677 = {}
    for lbl, pw in [("svd512_unweighted_DF_I", 0.0), ("svd512_gn_p0.5", 0.5), ("svd512_gn_p1.0", 1.0)]:
        w = (f_mean ** (0.5 * pw)).unsqueeze(0).to(device)
        _, _, Vh = torch.linalg.svd(tr_norm.to(device) * w, full_matrices=False)
        V512 = Vh[:512].cpu()
        w_cpu = w.cpu()
        va_hat_norm = (((va_norm * w_cpu) @ V512.T) @ V512) / w_cpu
        va_hat_codes = va_hat_norm * cs + cm
        svd_677[lbl], _ = eval_codes_all677_nb(inr_1792, va_hat_codes, gt_all_val, sf_all_val, lbl, device, amp_dtype, keep_meshes_n=0)

    # ------------------------------------------------------------------
    # KT-3B (Part 2): Stop B-2 ([TODO-10]) 3 Unconditional 512-D VAEs on ALL 677
    # ------------------------------------------------------------------
    print("\n--- KT-3B (Part 2): Stop B-2 ([TODO-10]) Unconditional 512-D VAE Ablations (ALL 677) ---", flush=True)
    vae_gn_3d, rec_gn3d, lat_gn3d, vram_gn3d = train_uncond_vae_variant(inr_1792, p2_1792, cfg["phase3"], os.path.join(args.work_dir, "vae_gn_3d"), True, True, 0.5, args.vae_epochs, device)
    vae_unw_3d, rec_unw3d, lat_unw3d, vram_unw3d = train_uncond_vae_variant(inr_1792, p2_1792, cfg["phase3"], os.path.join(args.work_dir, "vae_unweighted_3d"), False, True, 0.5, args.vae_epochs, device)
    vae_gn_no3d, rec_no3d, lat_no3d, vram_no3d = train_uncond_vae_variant(inr_1792, p2_1792, cfg["phase3"], os.path.join(args.work_dir, "vae_gn_no3d"), True, False, 0.5, args.vae_epochs, device)

    m_vae_gn3d, vae_meshes = eval_codes_all677_nb(inr_1792, rec_gn3d, gt_all_val, sf_all_val, "UncondVAE-GN-3D-677", device, amp_dtype)
    m_vae_unw3d, _ = eval_codes_all677_nb(inr_1792, rec_unw3d, gt_all_val, sf_all_val, "UncondVAE-Unweighted-3D-677", device, amp_dtype, keep_meshes_n=0)
    m_vae_no3d, _ = eval_codes_all677_nb(inr_1792, rec_no3d, gt_all_val, sf_all_val, "UncondVAE-GN-No3D-677", device, amp_dtype, keep_meshes_n=0)

    # Pick winning 2-Stage Unconditional VAE (D_F vs D_F=I) for generative comparison
    best_vae = vae_gn_3d if m_vae_gn3d["all_677"]["f1_pct"] >= m_vae_unw3d["all_677"]["f1_pct"] else vae_unw_3d
    best_vae_lat = lat_gn3d if m_vae_gn3d["all_677"]["f1_pct"] >= m_vae_unw3d["all_677"]["f1_pct"] else lat_unw3d
    best_vae_name = "vae_gn_3d" if best_vae is vae_gn_3d else "vae_unweighted_3d"
    best_vae_f1_677 = max(m_vae_gn3d["all_677"]["f1_pct"], m_vae_unw3d["all_677"]["f1_pct"])

    # ------------------------------------------------------------------
    # KT-3C: Stop B-1 ([TODO-5] & [TODO-9]) Direct 512-D Weight-Atoms (NO VAE!)
    # ------------------------------------------------------------------
    print("\n--- KT-3C: Stop B-1 ([TODO-5]/[TODO-9]): Direct 512-D Weight-Atoms (k_g=160, 8x44=512-D) ---", flush=True)
    wa512_p1_ckpt = os.path.join(args.work_dir, "phase1_direct_wa512.pt")
    if not os.path.exists(wa512_p1_ckpt):
        # Load 1,024 train chairs for Phase 1
        gts, sfs, uns = [], [], []
        for sh in idx_d["splits"]["train"]["shards"][:8]:
            d = safe_load(sh["shard_pt"])
            gts.append(d["gt"].float()); sfs.append(d["surf"].float()); uns.append(d["unif"].float())
        tr_gt1k, tr_sf1k, tr_un1k = torch.cat(gts)[:1024], torch.cat(sfs)[:1024], torch.cat(uns)[:1024]
        cfg_p1_512 = dict(cfg["phase1"])
        cfg_p1_512["k_global"] = 160
        cfg_p1_512["k_local"] = 44  # 160 + 8 * 44 = 512 EXACT!
        cfg_p1_512["steps"] = 10000
        train_phase1_v4(tr_gt1k, tr_sf1k, tr_un1k, cfg_p1_512, wa512_p1_ckpt, latest_path=os.path.join(args.work_dir, "p1_wa512_latest.pt"), device=device)

    p2_512 = fit_phase2_subset(wa512_p1_ckpt, idx_d, os.path.join(args.work_dir, "p2_direct_wa512"), cfg["phase2"], args.max_train_shards, device)
    inr_512 = FastLocalizedINR_V4.from_checkpoint(wa512_p1_ckpt, device=device)
    m_direct_wa512, wa512_meshes = eval_codes_all677_nb(inr_512, p2_512["val_codes"].float(), gt_all_val, sf_all_val, "Direct-WA512-NoVAE-677", device, amp_dtype)

    # Generative Stop B-1 ([TODO-9]): 100% Unconditional 1D DiT on BOTH (2-Stage VAE vs Direct 512-D WA)
    print("\n--- KT-3C (Gen): 3-Seed N=256 (128^3 MC) Uncond DiT: 2-Stage VAE vs Direct 512-D WA ---", flush=True)
    cm_dev, cs_dev = cm.to(device), cs.to(device)
    def decode_vae_to_theta(z512):
        with torch.no_grad():
            rec_norm = best_vae.decode(z512)
            return rec_norm * cs_dev + cm_dev

    gen_2stage, gen_2stage_meshes = train_and_eval_uncond_3d_dit(
        best_vae_lat, decode_vae_to_theta, inr_1792, gt_ref_256,
        f"2stage_{best_vae_name}", os.path.join(args.work_dir, "dit_2stage"),
        steps=args.dit_steps, device=device, amp_dtype=amp_dtype,
    )
    gen_direct512, gen_direct512_meshes = train_and_eval_uncond_3d_dit(
        p2_512["train_codes"].float(), lambda z512: z512, inr_512, gt_ref_256,
        "direct_wa512_novae", os.path.join(args.work_dir, "dit_direct_wa512"),
        steps=args.dit_steps, device=device, amp_dtype=amp_dtype,
    )

    # Strict 10-View & Side-by-Side Visual Audits
    p_recon_cmp = save_method_comparison_grid(
        ["P2 WA-1792", "Uncond 512-D VAE", "Direct 512-D WA (No VAE)"],
        [[p2_meshes[i], vae_meshes[i], wa512_meshes[i]] for i in range(8)],
        [[f"P2 #{i}", f"VAE #{i}", f"Dir512 #{i}"] for i in range(8)],
        os.path.join(vis_dir, "kt3_3d_recon_vae_vs_direct512.png"),
        suptitle="KT-3 Unseen Chairs (Val[0:8], 128^3 MC): P2 1792-D vs Uncond 512-D VAE vs Direct 512-D WA",
    )
    p_gen_2s_10v = save_10view_audit_sheet(
        gen_2stage_meshes[:4], [f"2Stage #{i}" for i in range(4)],
        os.path.join(vis_dir, "kt3_3d_gen_2stage_vae_10view.png"),
        suptitle="KT-3 Strict 10-View Audit: Unconditional 1D DiT (2-Stage 512-D VAE)",
    )
    p_gen_d512_10v = save_10view_audit_sheet(
        gen_direct512_meshes[:4], [f"Dir512 #{i}" for i in range(4)],
        os.path.join(vis_dir, "kt3_3d_gen_direct512_10view.png"),
        suptitle="KT-3 Strict 10-View Audit: Unconditional 1D DiT (Direct 512-D Weight-Atoms, Zero VAE)",
    )

    # Evaluate exact Option A Phase 0 + Stop B-2 + Stop B-1 + Stop A-2 Verdicts
    delta_val16_vs_661 = round(abs(p2_677_metrics["val_0_16"]["f1_pct"] - p2_677_metrics["heldout_16_677"]["f1_pct"]), 3)
    stop_b2_delta_vae = round(m_vae_gn3d["all_677"]["f1_pct"] - m_vae_unw3d["all_677"]["f1_pct"], 3)
    stop_b2_delta_svd = round(svd_677["svd512_gn_p0.5"]["all_677"]["f1_pct"] - svd_677["svd512_unweighted_DF_I"]["all_677"]["f1_pct"], 3)
    stop_b2_3d_triggered = (stop_b2_delta_vae <= 0.5)

    recon_gap_vae_minus_dir512 = round(best_vae_f1_677 - m_direct_wa512["all_677"]["f1_pct"], 3)
    nna_gap = round(abs(gen_direct512["mean_1nna_pct"] - 50.0) - abs(gen_2stage["mean_1nna_pct"] - 50.0), 2)
    c1_gap = round(gen_2stage["mean_single_comp_pct"] - gen_direct512["mean_single_comp_pct"], 2)
    stop_b1_triggered = (recon_gap_vae_minus_dir512 <= 1.0) and (nna_gap <= 2.0) and (c1_gap <= 2.0)

    best_gen = gen_direct512 if (stop_b1_triggered or gen_direct512["mean_single_comp_pct"] > gen_2stage["mean_single_comp_pct"]) else gen_2stage

    verdicts = {
        "phase0_p2_all677_f1_pct": p2_677_metrics["all_677"]["f1_pct"],
        "phase0_val16_vs_661_delta": delta_val16_vs_661,
        "phase0_uncond_vae_all677_f1_pct": best_vae_f1_677,
        "stop_b2_3d_triggered": bool(stop_b2_3d_triggered),
        "stop_b2_vae_f1_delta_gn_minus_unweighted": stop_b2_delta_vae,
        "stop_b2_svd_f1_delta_gn_minus_unweighted": stop_b2_delta_svd,
        "l3d_ablation_f1_delta_with3d_minus_no3d": round(m_vae_gn3d["all_677"]["f1_pct"] - m_vae_no3d["all_677"]["f1_pct"], 3),
        "stop_b1_triggered": bool(stop_b1_triggered),
        "stop_b1_recon_f1_vae_minus_direct512": recon_gap_vae_minus_dir512,
        "stop_b1_gen_nna_gap": nna_gap,
        "stop_b1_gen_1comp_gap": c1_gap,
        "winning_3d_pipeline": "direct_wa512_novae" if stop_b1_triggered else f"2stage_{best_vae_name}",
        "baseline_3d_uncond_gen_1nna": best_gen["mean_1nna_pct"],
        "baseline_3d_uncond_gen_1comp": best_gen["mean_single_comp_pct"],
    }

    final_metrics = {
        "phase2_wa1792_all677": p2_677_metrics,
        "zero_vae_svd512_all677": svd_677,
        "uncond_vae_gn_3d_all677": m_vae_gn3d,
        "uncond_vae_unweighted_3d_all677": m_vae_unw3d,
        "uncond_vae_gn_no3d_all677": m_vae_no3d,
        "direct_wa512_novae_all677": m_direct_wa512,
        "uncond_dit_2stage_vae_3seed256": gen_2stage,
        "uncond_dit_direct_wa512_3seed256": gen_direct512,
        "vae_peak_vram_gb": {"gn_3d": vram_gn3d, "unweighted_3d": vram_unw3d, "gn_no3d": vram_no3d},
        "verdicts": verdicts,
        "visual_audits": {"recon_cmp": p_recon_cmp, "gen_2stage_10v": p_gen_2s_10v, "gen_direct512_10v": p_gen_d512_10v},
    }
    save_run_record(
        run_logs_dir=args.run_logs_dir,
        week_tag="KT3",
        run_id="3d_full677_and_pruning",
        metrics=final_metrics,
        command=" ".join(sys.argv),
        wall_clock_sec=time.time() - t_total,
        split_name="shapenetsdf_chair_val_all677_and_3seed256",
        eval_n=677,
    )
    print("\n================ KT-3 SUMMARY VERDICTS ================", flush=True)
    print(json.dumps(verdicts, indent=2), flush=True)


if __name__ == "__main__":
    main()
