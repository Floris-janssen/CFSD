"""
Workstream W2: Controlled Pillar 2 & Pillar 3 Ablations on Full Held-Out Splits.

Directly answers Reviewer Flaw #4 (missing ablations):
  W2.1: Stage 3 VAE Ablations on ALL 677 chairs (reporting held-out Test[16:677] & All 677):
          (a) Unweighted Euclidean SVD + VAE (D_F = I, Fisher OFF, CLIP ON)
          (b) No VA-VAE CLIP Alignment (Fisher ON, sem_align_w = 0.0)
          [Compared directly against Full CFSD v4 Stage 3 from W1]
  W2.2: Direct 512-D Weight-Atom Space (NO Stage 3 VAE: k_g=160, 8x44=512-D, D=384, L=3, 12k steps)
        vs. Two-Stage 1,792-D -> 512-D Stage 3 VAE on identical held-out Test[16:144] (N=128).
  W2.3: Stage 4 DiT Ablations (N=256 128^3 MC vs. TRUE GT + Hero-48):
          (a) Unconditional Stage 4A (already trained!)
          (b) Uniform channel weights (energy_alpha=0.0 vs 0.35)
          (c) CLIP-only conditioning (no Perceiver-T5) vs Dual CLIP+Perceiver-T5
"""
import argparse
import copy
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from cfsd.io_utils import cleanup_gpu, get_device_and_amp, get_git_commit, load_yaml_config, make_grad_scaler, safe_json_save, safe_load, safe_torch_save
from cfsd.metrics import cd_f1_pair, compute_mmd_cov_1nna, effective_rank, extract_mesh_mc, pairwise_chamfer_matrix, surface_eikonal_mae, voxel_jsd_28
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.models.phase4_spectral_dit import EMAModel, TextCondLatentDiT1D_V4
from cfsd.models.sampler import sample_ode_v4
from cfsd.trainers.phase1_trainer import train_phase1_v4
from cfsd.trainers.phase2_fitter import fit_batch_cores_and_fp32_fisher
from cfsd.trainers.phase3_trainer import train_phase3_v4
from cfsd.trainers.phase4_trainer import train_stage4a_uncond
from cfsd.rebuttal.w1_full_eval_and_latency import _eval_codes_all677, _load_all_val_gt_and_surf


def _eval_stage3_variant(inr, p2_ds, s3_best, s3_lat, gt_all, sf_all, text_pack, name, device, amp_dtype):
    vck, lck = safe_load(s3_best), safe_load(s3_lat)
    lt, lc = int(vck["latent_tokens"]), int(vck["latent_ch"])
    vae = SVDSkipFisherKLVAE(inr.code_dim, lt, lc, int(vck["hidden_dim"])).to(device).eval()
    vae.load_state_dict(vck["model_state_dict"], strict=True)
    cm, cs = p2_ds["code_mean"].float(), p2_ds["code_std"].float().clamp_min(1e-5)
    lm, ls = lck["latent_mean"].float(), lck["latent_std"].float().clamp_min(1e-5)

    # Decode all 677 val chairs
    codes_rec = []
    with torch.no_grad():
        for i in range(0, len(gt_all), 64):
            zb = lck["val_mu"][i : i + 64].float().to(device)
            codes_rec.append(vae.decode(zb).cpu() * cs + cm)
    codes_rec = torch.cat(codes_rec, dim=0)

    # 677-way CLIP ridge probe on 128-D coarse tokens
    z_tr_std = ((lck["train_mu"].float() - lm) / ls).reshape(-1, lt * lc)
    z_va_std = ((lck["val_mu"].float() - lm) / ls).reshape(-1, lt * lc)
    Xtr_c, Xva_c = z_tr_std[:, :128], z_va_std[:, :128]
    Ytr_c = F.normalize(text_pack["tr_clip_nat"].float(), dim=-1)
    Yva_c = F.normalize(text_pack["va_clip_nat"].float(), dim=-1)
    W_r = torch.linalg.solve(Xtr_c.T @ Xtr_c + 10.0 * torch.eye(128), Xtr_c.T @ Ytr_c)
    sim = F.normalize(Xva_c @ W_r, dim=-1) @ Yva_c.T
    ranks = (sim > sim.diag().unsqueeze(1)).sum(dim=1)
    clip_r1 = round(100.0 * float((ranks < 1).float().mean().item()), 2)
    clip_r3 = round(100.0 * float((ranks < 3).float().mean().item()), 2)

    # +15% noise on N=128 held-out chairs [16:144]
    torch.manual_seed(42)
    z_ho = lck["val_mu"][16:144].float().to(device)
    z_ho_n15 = ((z_ho - lm.to(device)) / ls.to(device) + 0.15 * torch.randn_like(z_ho)) * ls.to(device) + lm.to(device)
    with torch.no_grad():
        codes_n15 = vae.decode(z_ho_n15).cpu() * cs + cm
    n15_f1, n15_c1 = [], []
    for k in range(128):
        mn = extract_mesh_mc(inr, codes_n15[k : k + 1].to(device), res=112, amp_dtype=amp_dtype)
        _, fn = cd_f1_pair(mn, gt_all[16 + k].numpy())
        nc = len(mn.split(only_watertight=False)) if mn is not None else 0
        n15_f1.append(fn * 100.0); n15_c1.append(1.0 if nc == 1 else 0.0)

    eval_677 = _eval_codes_all677(inr, codes_rec, gt_all, sf_all, name, device, amp_dtype, res=128)
    eval_677["clip_ridge_r1_pct"] = clip_r1
    eval_677["clip_ridge_r3_pct"] = clip_r3
    eval_677["noisy15_heldout128_f1_pct"] = round(float(np.mean(n15_f1)), 2)
    eval_677["noisy15_heldout128_1comp_pct"] = round(float(np.mean(n15_c1)) * 100.0, 2)
    eval_677["latent_eff_rank"] = round(float(effective_rank(z_va_std)), 1)
    del vae
    cleanup_gpu()
    return eval_677


def _train_stage4b_clip_only(s3_space, text_data, warm_ckpt_path, cfg_p4, out_dir, device="cuda"):
    """Train Stage 4B with CLIP-only (no Perceiver-T5) to ablate Perceiver-T5."""
    os.makedirs(out_dir, exist_ok=True)
    best_p = os.path.join(out_dir, "best_ema.pt")
    if os.path.exists(best_p):
        return best_p
    _, amp_dtype, use_scaler, _ = get_device_and_amp()
    use_amp = device == "cuda"
    torch.manual_seed(42); np.random.seed(42)
    T, C = tuple(cfg_p4["token_shape"])
    lm, ls = s3_space["lat_mean"].float(), s3_space["lat_std"].float().clamp_min(1e-5)
    x_tr = ((s3_space["tr_mu"].float() - lm) / ls).reshape(-1, T, C).to(device)
    x_va = ((s3_space["va_mu"].float() - lm) / ls).reshape(-1, T, C).to(device)
    post_std = (torch.exp(0.5 * s3_space["tr_lv"].float()) / ls).reshape(-1, T, C).clamp(0.0, 0.25).to(device)
    w_e = s3_space["ch_energy"].float().reshape(1, T, C).clamp_min(1e-4).pow(float(cfg_p4["energy_alpha"]))
    w_e = (w_e / w_e.mean().clamp_min(1e-8)).to(device)

    model = TextCondLatentDiT1D_V4(T, C, 512, 768, cfg_p4["hidden_size"], cfg_p4["depth"], cfg_p4["num_heads"], dropout=0.10, use_clip=True, use_t5=False).to(device)
    u_sd = safe_load(warm_ckpt_path)["ema_state_dict"]
    m_sd = model.state_dict()
    model.load_state_dict({k: v for k, v in u_sd.items() if k in m_sd and tuple(v.shape) == tuple(m_sd[k].shape)}, strict=False)
    with torch.no_grad():
        model.clip_proj[-1].weight.mul_(0.05); model.clip_proj[-1].bias.zero_(); model.null_clip.mul_(0.05)

    txt_p = [p for n, p in model.named_parameters() if ("clip_proj" in n or "null_clip" in n)]
    base_p = [p for n, p in model.named_parameters() if not ("clip_proj" in n or "null_clip" in n)]
    MAX_STEPS, BS = 10000, int(cfg_p4["batch_size"])
    ema = EMAModel(model, decay=0.999)
    opt = torch.optim.AdamW([{"params": base_p, "lr": 6e-5, "weight_decay": 2e-2}, {"params": txt_p, "lr": 3e-4, "weight_decay": 2e-2}], betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: float(st + 1) / 500 if st < 500 else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - 500) / max(1, MAX_STEPS - 500)))))
    scaler = make_grad_scaler(enabled=(use_scaler and use_amp))
    va_c = text_data["va_clip_nat"].to(device)
    tr_c = text_data["tr_clip_nat"]

    best_va, no_imp = float("inf"), 0
    for step in range(1, MAX_STEPS + 1):
        model.train()
        ic = torch.randint(0, len(x_tr), (BS,))
        idv = ic.to(device)
        x1 = x_tr[idv] + torch.randn_like(x_tr[idv]) * post_std[idv] + torch.randn_like(x_tr[idv]) * 0.01
        eps = torch.randn_like(x1)
        t = torch.sigmoid(torch.randn(BS, device=device)).clamp(1e-4, 1.0 - 1e-4) if np.random.rand() < 0.80 else torch.rand(BS, device=device).clamp(1e-4, 1.0 - 1e-4)
        xt = (1.0 - t.view(-1, 1, 1)) * eps + t.view(-1, 1, 1) * x1
        c_clip = F.normalize(tr_c[ic].to(device).float() + torch.randn(BS, 512, device=device) * 0.03, dim=-1)
        drop_mask = torch.rand(BS, device=device) < 0.20
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            pred = model(xt, t, clip_emb=c_clip, drop_mask=drop_mask)
            loss = ((pred.float() - (x1 - eps)).pow(2) * w_e).mean()
        if torch.isfinite(loss):
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); ema.update(model, step=step)
        if step % 1000 == 0 or step == MAX_STEPS:
            ema.ema.eval()
            with torch.no_grad():
                ge = torch.Generator(device=device).manual_seed(777)
                vc = nt = 0.0
                for i in range(0, len(x_va), 128):
                    xb = x_va[i : i + 128]; b = xb.shape[0]
                    ev = torch.randn(xb.shape, generator=ge, device=device)
                    tv = torch.rand(b, generator=ge, device=device).clamp(0.02, 0.98)
                    xtv = (1.0 - tv.view(b, 1, 1)) * ev + tv.view(b, 1, 1) * xb
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        pc = ema.ema(xtv, tv, va_c[i : i + 128]).float()
                    vc += ((pc - (xb - ev)).pow(2) * w_e).mean().item() * b; nt += b
            vc /= max(1, nt)
            if vc < best_va - 1e-4:
                best_va, no_imp = vc, 0
                safe_torch_save({"git_commit": get_git_commit(), "step": step, "best_va": best_va, "model_cfg": model.cfg, "ema_state_dict": ema.ema.state_dict()}, best_p)
            else:
                no_imp += 1
            print(f"[W2.3 CLIP-Only] St {step}/{MAX_STEPS} | VaC={vc:.4f} (Best={best_va:.4f})", flush=True)
            if no_imp >= 4:
                break
    cleanup_gpu()
    return best_p


def run_w2(drive_root: str, config_path: str = "configs/v4_default.yaml"):
    cfg = load_yaml_config(config_path)
    device, amp_dtype, _, _ = get_device_and_amp()
    v2_root = os.path.join(drive_root, "cfsd_shapenetsdf_v2_full")
    v4_root = os.path.join(drive_root, "cfsd_shapenetsdf_v4")
    out_dir = os.path.join(v4_root, "rebuttal_v5", "w2_ablations")
    os.makedirs(out_dir, exist_ok=True)
    report_p = os.path.join(out_dir, "w2_report.json")

    idx_d = json.load(open(os.path.join(v2_root, "data_cache", "dataset_index.json")))
    p1_ckpt = os.path.join(v4_root, "phase1_v4", "phase1_v4_full_base.pt")
    p2_ds = safe_load(os.path.join(v4_root, "phase2_v4", "canonical_v4_dataset.pt"))
    text_pack = safe_load(os.path.join(v2_root, "v21_autonomous", "text_v21", "cfsd_v21_clean_text_72t.pt"))
    inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
    gt_all, sf_all = _load_all_val_gt_and_surf(idx_d)

    results = {}

    # -------------------------------------------------------------------------
    # W2.1a: Stage 3 VAE WITHOUT Fisher weighting (D_F = I, plain Euclidean)
    # -------------------------------------------------------------------------
    w21a_p = os.path.join(out_dir, "w2_1a_no_fisher.json")
    if os.path.exists(w21a_p):
        results["stage3_no_fisher"] = json.load(open(w21a_p))
    else:
        print("[W2.1a] Training Stage 3 VAE with D_F = I (Unweighted Euclidean, no Fisher)...", flush=True)
        p2_nofish = {k: v for k, v in p2_ds.items()}
        p2_nofish["train_fisher"] = torch.ones_like(p2_ds["train_fisher"])
        p2_nofish["val_fisher"] = torch.ones_like(p2_ds["val_fisher"])
        s3_nf_dir = os.path.join(out_dir, "s3_no_fisher")
        s3_nf_best, s3_nf_lat, s3_nf_m = train_phase3_v4(inr, p2_nofish, cfg["phase3"], s3_nf_dir, tr_clip_emb=text_pack["tr_clip_nat"], device=device)
        ev_nf = _eval_stage3_variant(inr, p2_ds, s3_nf_best, s3_nf_lat, gt_all, sf_all, text_pack, "S3-NoFisher", device, amp_dtype)
        ev_nf["train_summary"] = s3_nf_m
        safe_json_save(ev_nf, w21a_p)
        results["stage3_no_fisher"] = ev_nf
        print(f"[W2.1a DONE] {json.dumps(ev_nf['heldout_16_677'])}", flush=True)

    # -------------------------------------------------------------------------
    # W2.1b: Stage 3 VAE WITHOUT VA-VAE CLIP Alignment (sem_align_w = 0.0)
    # -------------------------------------------------------------------------
    w21b_p = os.path.join(out_dir, "w2_1b_no_clip.json")
    if os.path.exists(w21b_p):
        results["stage3_no_clip"] = json.load(open(w21b_p))
    else:
        print("[W2.1b] Training Stage 3 VAE with sem_align_w = 0.0 (No VA-VAE CLIP)...", flush=True)
        cfg_nc = copy.deepcopy(cfg["phase3"])
        cfg_nc["sem_align_w"] = 0.0
        s3_nc_dir = os.path.join(out_dir, "s3_no_clip")
        s3_nc_best, s3_nc_lat, s3_nc_m = train_phase3_v4(inr, p2_ds, cfg_nc, s3_nc_dir, tr_clip_emb=None, device=device)
        ev_nc = _eval_stage3_variant(inr, p2_ds, s3_nc_best, s3_nc_lat, gt_all, sf_all, text_pack, "S3-NoCLIP", device, amp_dtype)
        ev_nc["train_summary"] = s3_nc_m
        safe_json_save(ev_nc, w21b_p)
        results["stage3_no_clip"] = ev_nc
        print(f"[W2.1b DONE] {json.dumps(ev_nc['heldout_16_677'])}", flush=True)

    # -------------------------------------------------------------------------
    # W2.2: Direct 512-D Weight-Atom Space (NO Stage 3 VAE!) vs. 2-Stage VAE
    # -------------------------------------------------------------------------
    w22_p = os.path.join(out_dir, "w2_2_direct512.json")
    if os.path.exists(w22_p):
        results["direct_512d_no_vae"] = json.load(open(w22_p))
    else:
        print("[W2.2] Training Direct 512-D Weight-Atom Base (k_g=160, 8x44=512-D, NO Stage 3 VAE)...", flush=True)
        d512_dir = os.path.join(out_dir, "direct_512d")
        os.makedirs(d512_dir, exist_ok=True)
        d512_ckpt = os.path.join(d512_dir, "phase1_direct512.pt")
        if not os.path.exists(d512_ckpt):
            gts_tr, sfs_tr, uns_tr = [], [], []
            for sh in idx_d["splits"]["train"]["shards"]:
                d = safe_load(sh["shard_pt"])
                gts_tr.append(d["gt"][:16]); sfs_tr.append(d["surf"][:16]); uns_tr.append(d["unif"][:16])
            cfg_p1_512 = copy.deepcopy(cfg["phase1"])
            cfg_p1_512["k_global"] = 160
            cfg_p1_512["k_local"] = 44  # 160 + 8 * 44 = 512-D exact!
            train_phase1_v4(torch.cat(gts_tr), torch.cat(sfs_tr), torch.cat(uns_tr), cfg_p1_512, d512_ckpt, d512_ckpt + ".latest", device=device)

        inr512 = FastLocalizedINR_V4.from_checkpoint(d512_ckpt, device=device)
        # Fit 128 untouched held-out test chairs [16:144]
        gt_ho = gt_all[16:144]
        sf_ho = sf_all[16:144]
        # Gather matching uniform points for [16:144]
        un_all = torch.cat([safe_load(sh["shard_pt"])["unif"].float() for sh in idx_d["splits"]["val"]["shards"]], dim=0)
        un_ho = un_all[16:144]
        p1_ck512 = safe_load(d512_ckpt)
        init_mean_512 = p1_ck512["train_code_mean"].float().to(device)
        codes_512_list = []
        for i0 in range(0, 128, 64):
            c_b, _, _, _, _ = fit_batch_cores_and_fp32_fisher(
                inr512, gt_ho[i0 : i0 + 64], sf_ho[i0 : i0 + 64], un_ho[i0 : i0 + 64],
                init_mean_512, cfg["phase2"], compute_fisher=False,
            )
            codes_512_list.append(c_b.cpu())
        codes_512 = torch.cat(codes_512_list, dim=0)
        safe_torch_save({"codes_16_144": codes_512}, os.path.join(d512_dir, "val_codes_16_144.pt"))

        # Evaluate Direct 512-D on held-out Test[16:144]
        ev_d512 = _eval_codes_all677(inr512, codes_512, gt_ho, sf_ho, "Direct-512D", device, amp_dtype, res=128)["all_677"]
        # +15% code noise on Direct 512-D
        torch.manual_seed(42)
        c_rms = codes_512.std(dim=0, keepdim=True).clamp_min(1e-5)
        codes_512_n15 = codes_512 + 0.15 * torch.randn_like(codes_512) * c_rms
        nf1, nc1 = [], []
        for k in range(128):
            mn = extract_mesh_mc(inr512, codes_512_n15[k : k + 1].to(device), res=112, amp_dtype=amp_dtype)
            _, fn = cd_f1_pair(mn, gt_ho[k].numpy())
            nc = len(mn.split(only_watertight=False)) if mn is not None else 0
            nf1.append(fn * 100.0); nc1.append(1.0 if nc == 1 else 0.0)
        ev_d512["noisy15_f1_pct"] = round(float(np.mean(nf1)), 2)
        ev_d512["noisy15_1comp_pct"] = round(float(np.mean(nc1)) * 100.0, 2)
        # Also evaluate our 2-Stage 1,792->512 VAE on the EXACT SAME Test[16:144] slice for 1-to-1 comparison!
        s3_best = os.path.join(v4_root, "phase3_v4", "s3_v4_512d", "best.pt")
        s3_lat = os.path.join(v4_root, "phase3_v4", "s3_v4_512d", "latents.pt")
        vck, lck = safe_load(s3_best), safe_load(s3_lat)
        vae = SVDSkipFisherKLVAE(inr.code_dim, int(vck["latent_tokens"]), int(vck["latent_ch"]), int(vck["hidden_dim"])).to(device).eval()
        vae.load_state_dict(vck["model_state_dict"], strict=True)
        cm, cs = p2_ds["code_mean"].float(), p2_ds["code_std"].float().clamp_min(1e-5)
        with torch.no_grad():
            codes_s3_ho = torch.cat([vae.decode(lck["val_mu"][16 + i : 16 + i + 64].float().to(device)).cpu() * cs + cm for i in range(0, 128, 64)], dim=0)
        ev_2stage = _eval_codes_all677(inr, codes_s3_ho, gt_ho, sf_ho, "TwoStage-512D-Test128", device, amp_dtype, res=128)["all_677"]
        out_22 = {"direct_512d_no_vae_test128": ev_d512, "two_stage_1792_to_512_vae_test128": ev_2stage}
        safe_json_save(out_22, w22_p)
        results["direct_512d_no_vae"] = out_22
        del inr512, vae
        cleanup_gpu()
        print(f"[W2.2 DONE] {json.dumps(out_22, indent=2)}", flush=True)

    # -------------------------------------------------------------------------
    # W2.3: Stage 4 DiT Ablations (Uncond 4A, Uniform Energy alpha=0, CLIP-Only)
    # -------------------------------------------------------------------------
    w23_p = os.path.join(out_dir, "w2_3_dit_ablations.json")
    if os.path.exists(w23_p):
        results["stage4_dit_ablations"] = json.load(open(w23_p))
    else:
        print("[W2.3] Running Stage 4 DiT ablations (Uncond 4A, Uniform Energy alpha=0, CLIP-Only)...", flush=True)
        s3_best = os.path.join(v4_root, "phase3_v4", "s3_v4_512d", "best.pt")
        s3_lat = os.path.join(v4_root, "phase3_v4", "s3_v4_512d", "latents.pt")
        vck, lck = safe_load(s3_best), safe_load(s3_lat)
        lt, lc = int(vck["latent_tokens"]), int(vck["latent_ch"])
        vae = SVDSkipFisherKLVAE(inr.code_dim, lt, lc, int(vck["hidden_dim"])).to(device).eval()
        vae.load_state_dict(vck["model_state_dict"], strict=True)
        cm, cs = p2_ds["code_mean"].float(), p2_ds["code_std"].float().clamp_min(1e-5)
        lm, ls = lck["latent_mean"].float(), lck["latent_std"].float().clamp_min(1e-5)
        sqrt_g = torch.sqrt(p2_ds["train_fisher"].float().mean(dim=0).clamp_min(0.1).to(device)).unsqueeze(1)
        with torch.no_grad():
            ch_e = ((vae.dec_lin.weight.detach().float().to(device) * sqrt_g).norm(dim=0) * ls.reshape(-1).to(device)).clamp_min(1e-6).view(lt, lc)
            ch_e = (ch_e / ch_e.mean().clamp_min(1e-8)).cpu()
        s3_space = {"vae": vae, "latent_shape": (lt, lc), "tr_mu": lck["train_mu"].float(), "tr_lv": lck["train_logvar"].float(), "va_mu": lck["val_mu"].float(), "lat_mean": lm, "lat_std": ls, "ch_energy": ch_e}

        # Reference true GT point clouds on Test[16:272]
        rng = np.random.default_rng(42)
        R_gt = np.stack([gt_all[i].numpy()[rng.choice(gt_all.shape[1], 2048, replace=False)].astype(np.float32) / 2.0 for i in range(16, 272)])
        M_rr_gt = pairwise_chamfer_matrix(R_gt, R_gt, device)

        def _eval_dit_n256(tag, ckpt_p, use_cond=True, clip_only=False):
            ck = safe_load(ckpt_p, map_location=device)
            m = TextCondLatentDiT1D_V4(**ck["model_cfg"]).to(device).eval()
            m.load_state_dict(ck["ema_state_dict"])
            c_in = text_pack["va_clip_nat"][16:272] if use_cond else None
            t_in = text_pack["va_t5_nat"][16:272] if (use_cond and not clip_only) else None
            m_in = text_pack["va_m_nat"][16:272] if (use_cond and not clip_only) else None
            if not use_cond:
                # Sample unconditionally using dummy zeros since use_clip=False, use_t5=False
                c_in = torch.zeros(256, 512)
                t_in = torch.zeros(256, 72, 768)
                m_in = torch.ones(256, 72, dtype=torch.bool)
            elif clip_only:
                t_in = torch.zeros(256, 72, 768)
                m_in = torch.ones(256, 72, dtype=torch.bool)
            zg, ms = sample_ode_v4(m, c_in, t_in, m_in, s3_space, mode="pure_vc", steps=60, taper_gamma=0.10, seed=42, amp_dtype=amp_dtype)
            z_un = zg.reshape(-1, lt, lc).to(device) * ls.to(device) + lm.to(device)
            with torch.no_grad():
                th_gen = vae.decode(z_un) * cs.to(device) + cm.to(device)
            gen_pcs, comps, eiks = [], [], []
            for i in range(256):
                mg = extract_mesh_mc(inr, th_gen[i : i + 1], res=128, amp_dtype=amp_dtype)
                if mg is not None:
                    comps.append(len(mg.split(only_watertight=False)))
                    pg, _ = trimesh.sample.sample_surface(mg, 2048)
                    gen_pcs.append(pg.astype(np.float32) / 2.0)
                    if i < 64:
                        eiks.append(surface_eikonal_mae(inr, th_gen[i : i + 1], pg))
            G = np.stack(gen_pcs)
            mmd, cov, nna = compute_mmd_cov_1nna(pairwise_chamfer_matrix(G, G, device), M_rr_gt, pairwise_chamfer_matrix(G, R_gt, device))
            out = {
                "gt_1nna_pct": round(nna * 100.0, 2),
                "gt_abs_nna_err": round(abs(nna * 100.0 - 50.0), 2),
                "gt_cov_pct": round(cov * 100.0, 2),
                "gt_mmd_x1e3": round(mmd * 1e3, 4),
                "gt_jsd_28": round(voxel_jsd_28(G, R_gt), 5),
                "single_comp_pct": round(100.0 * sum(c == 1 for c in comps) / max(1, len(comps)), 2),
                "mean_components": round(float(np.mean(comps)), 3),
                "surface_eikmae": round(float(np.nanmean(eiks)), 4),
            }
            print(f"  [W2.3 {tag}] {json.dumps(out)}", flush=True)
            del m; cleanup_gpu()
            return out

        p4a_best = os.path.join(v4_root, "phase4_v4", "stage4a_uncond", "best_ema.pt")
        # 1. Existing Stage 4A Unconditional (alpha=0.35)
        res_4a = _eval_dit_n256("stage4a_uncond_alpha035", p4a_best, use_cond=False)

        # 2. Train Stage 4A with Uniform Energy Weights (energy_alpha = 0.0)
        cfg_a0 = copy.deepcopy(cfg["phase4"])
        cfg_a0["energy_alpha"] = 0.0
        p4a_a0_best, _, _ = train_stage4a_uncond(s3_space, cfg_a0, os.path.join(out_dir, "stage4a_alpha0"), device=device, max_steps_override=12000)
        res_a0 = _eval_dit_n256("stage4a_uncond_alpha000", p4a_a0_best, use_cond=False)

        # 3. Train Stage 4B CLIP-Only (no Perceiver-T5)
        p4b_clip_best = _train_stage4b_clip_only(s3_space, text_pack, p4a_best, cfg["phase4"], os.path.join(out_dir, "stage4b_clip_only"), device=device)
        res_clip = _eval_dit_n256("stage4b_clip_only", p4b_clip_best, use_cond=True, clip_only=True)

        w23_out = {"stage4a_uncond_alpha035": res_4a, "stage4a_uncond_alpha000": res_a0, "stage4b_clip_only": res_clip}
        safe_json_save(w23_out, w23_p)
        results["stage4_dit_ablations"] = w23_out

    safe_json_save(results, report_p)
    print("[W2 COMPLETE]", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive_root", required=True)
    args = ap.parse_args()
    run_w2(args.drive_root)
