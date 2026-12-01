"""Phase 3 v4 Trainer: 512-D Semi-Whitened Fisher-SVD Skip VAE + Curvature-Adaptive 3D Distillation + VA-VAE CLIP Alignment."""
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from cfsd.io_utils import cleanup_gpu, get_device_and_amp, get_git_commit, safe_load, safe_torch_save
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE


def curvature_adaptive_surface_distill(
    fast_inr,
    recon_norm: torch.Tensor,
    target_norm: torch.Tensor,
    code_mean_dev: torch.Tensor,
    code_std_dev: torch.Tensor,
    asym_w: float = 0.20,
    amp_dtype=torch.float16,
    n_surf: int = 640,
    n_rand: int = 384,
):
    """Category-agnostic thin-slab surface distillation (zero axis-specific heuristics, shape-safe stack)."""
    B = target_norm.shape[0]
    device = target_norm.device
    use_amp = device.type == "cuda"
    theta_true = target_norm * code_std_dev + code_mean_dev
    theta_hat = recon_norm * code_std_dev + code_mean_dev

    with torch.no_grad():
        pts_cand = (torch.rand(B, 3072, 3, device=device) * 2.0) - 1.0
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            sdf_cand = fast_inr(pts_cand, theta_true).float()

        surf_idx = torch.topk(sdf_cand.squeeze(-1).abs(), k=n_surf, dim=1, largest=False).indices
        row_ids = torch.arange(B, device=device).unsqueeze(1)
        pts_surf, sdf_surf = pts_cand[row_ids, surf_idx], sdf_cand[row_ids, surf_idx]

        # Category-agnostic thin-structure detector (works on chair casters, slats, airplane wings, lamp stems)
        rand_dir = F.normalize(torch.randn_like(pts_surf), dim=-1) * 0.04
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            s_p = fast_inr(pts_surf + rand_dir, theta_true).float()
            s_m = fast_inr(pts_surf - rand_dir, theta_true).float()
        is_thin = (torch.minimum(s_p, s_m) > -0.004).float()

        pts_sel = torch.cat([pts_surf, pts_cand[:, :n_rand, :]], dim=1)
        sdf_true = torch.cat([sdf_surf, sdf_cand[:, :n_rand, :]], dim=1)

        w_base = torch.where(sdf_true.abs() < 0.030, 3.5, 1.0)
        w_thin = torch.cat([1.0 + 2.0 * is_thin, torch.ones((B, n_rand, 1), device=device)], dim=1)
        w_tot = w_base * w_thin
        w_tot = w_tot / w_tot.mean().clamp_min(1e-6)

    sdf_pred = fast_inr(pts_sel, theta_hat)
    l_abs = (torch.abs(sdf_pred - sdf_true) * w_tot).mean()
    if asym_w > 0.0:
        l_sign = ((sdf_true < -0.001).float() * F.relu(sdf_pred + 0.002) * w_tot).mean()
        l_distill = l_abs + asym_w * l_sign
    else:
        l_distill = l_abs

    with torch.no_grad():
        raw_l1 = F.l1_loss(sdf_pred, sdf_true).item()
        p_in, g_in = (sdf_pred < 0.0), (sdf_true < 0.0)
        iou = ((p_in & g_in).float().sum(dim=(1, 2)) / (p_in | g_in).float().sum(dim=(1, 2)).clamp_min(1.0)).mean().item()
    return l_distill, raw_l1, iou


def train_phase3_v4(
    fast_inr,
    p2_ds: dict,
    cfg_p3: dict,
    out_dir: str,
    tr_clip_emb: torch.Tensor = None,
    device: str = "cuda",
):
    os.makedirs(out_dir, exist_ok=True)
    latest_p, best_p, lat_p = (
        os.path.join(out_dir, "latest.pt"),
        os.path.join(out_dir, "best.pt"),
        os.path.join(out_dir, "latents.pt"),
    )
    _, amp_dtype, _, _ = get_device_and_amp()

    cm = p2_ds["code_mean"].float()
    cs = p2_ds["code_std"].float().clamp_min(1e-5)
    cm_dev, cs_dev = cm.to(device), cs.to(device)
    tr_norm = ((p2_ds["train_codes"].float() - cm) / cs).float()
    va_norm = ((p2_ds["val_codes"].float() - cm) / cs).float()
    tr_fish = p2_ds["train_fisher"].float().clamp(0.2, 10.0)
    va_fish = p2_ds["val_fisher"].float().clamp(0.2, 10.0)

    LT, LC, HDIM = int(cfg_p3["latent_tokens"]), int(cfg_p3["latent_ch"]), int(cfg_p3["hidden_dim"])
    LDIM, EPOCHS, BS = LT * LC, int(cfg_p3["epochs"]), int(cfg_p3["batch_size"])
    WHITEN_P = float(cfg_p3["whiten_p"])

    with torch.no_grad():
        X_tr = tr_norm.to(device)
        sqrt_g = torch.sqrt(tr_fish.mean(dim=0).clamp_min(0.1).to(device))
        _, S_s, V_s = torch.svd_lowrank(X_tr * sqrt_g.unsqueeze(0), q=min(LDIM + 32, min(X_tr.shape) - 1), niter=8)
        S_k, V_k = S_s[:LDIM], V_s[:, :LDIM]
        sigma_k = (S_k / math.sqrt(max(1, X_tr.shape[0] - 1))).clamp_min(1e-4)
        W_enc = ((V_k.T * sqrt_g.unsqueeze(0)) / sigma_k.pow(WHITEN_P).unsqueeze(1)).contiguous()
        W_dec = ((V_k * sigma_k.pow(WHITEN_P).unsqueeze(0)) / sqrt_g.unsqueeze(1)).contiguous()
        svd_var = 100.0 * float((S_k ** 2).sum().item()) / float(((X_tr * sqrt_g.unsqueeze(0)) ** 2).sum().item())
        del X_tr, S_s, V_s
        cleanup_gpu()

    torch.manual_seed(42)
    np.random.seed(42)
    vae = SVDSkipFisherKLVAE(fast_inr.code_dim, LT, LC, HDIM, True, -7.0, 512, W_enc, W_dec).to(device)
    del W_enc, W_dec

    lin_p = list(vae.enc_lin.parameters()) + list(vae.dec_lin.parameters())
    lin_ids = set(id(p) for p in lin_p)
    res_p = [p for p in vae.parameters() if id(p) not in lin_ids]
    opt = torch.optim.AdamW([
        {"params": lin_p, "lr": float(cfg_p3["lr_lin"]), "weight_decay": 1e-4},
        {"params": res_p, "lr": float(cfg_p3["lr_res"]), "weight_decay": 1e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)

    has_clip = tr_clip_emb is not None and float(cfg_p3.get("sem_align_w", 0.0)) > 0.0
    if has_clip:
        tr_ds = TensorDataset(tr_norm, tr_fish, tr_clip_emb.float())
    else:
        tr_ds = TensorDataset(tr_norm, tr_fish, torch.zeros((len(tr_norm), 1)))
    tr_loader = DataLoader(tr_ds, batch_size=BS, shuffle=True, drop_last=True)
    va_loader = DataLoader(TensorDataset(va_norm, va_fish), batch_size=BS, shuffle=False)

    start_ep, best_vf, best_iou, ema_ratio = 1, float("inf"), 0.0, None
    if os.path.exists(latest_p):
        ck = safe_load(latest_p, map_location=device)
        vae.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["opt_state_dict"])
        sched.load_state_dict(ck["sched_state_dict"])
        start_ep, best_vf, best_iou, ema_ratio = int(ck["epoch"]) + 1, float(ck["best_vf"]), float(ck["best_iou"]), ck.get("ema_ratio")

    @torch.no_grad()
    def _eval():
        vae.eval()
        torch.manual_seed(999)
        vf = vl1 = viou = 0.0
        for cn, fw in va_loader:
            cn, fw = cn.to(device), fw.to(device)
            rec, _, _ = vae(cn, deterministic=True)
            vf += (fw * (rec - cn).pow(2)).mean().item()
            _, l1v, iouv = curvature_adaptive_surface_distill(fast_inr, rec, cn, cm_dev, cs_dev, float(cfg_p3["asym_w"]), amp_dtype)
            vl1 += l1v
            viou += iouv
        nb = max(1, len(va_loader))
        return vf / nb, vl1 / nb, viou / nb

    gstep, t_save = (start_ep - 1) * len(tr_loader), time.time()
    for ep in range(start_ep, EPOCHS + 1):
        t_ep = time.time()
        vae.train()
        fa = 0.0 if ep < 4 else (0.90 * ((ep - 3) / 13.0) if ep <= 16 else 0.90)
        kl_w = float(cfg_p3["beta_kl"]) * min(1.0, ep / 10.0)
        sem_w = float(cfg_p3.get("sem_align_w", 0.0)) if has_clip else 0.0
        tf_acc = 0.0

        for cn, fw, cemb in tr_loader:
            gstep += 1
            cn, fw = cn.to(device), fw.to(device)
            opt.zero_grad(set_to_none=True)
            rec, _, aux = vae(cn, deterministic=False, input_noise_std=float(cfg_p3["in_noise"]))
            l_fish = (fw * (rec - cn).pow(2)).mean()
            l_kl = aux["kl"]
            if fa > 0.0:
                l_func, _, _ = curvature_adaptive_surface_distill(fast_inr, rec, cn, cm_dev, cs_dev, float(cfg_p3["asym_w"]), amp_dtype)
                if (gstep % 20 == 0) or (ema_ratio is None):
                    g_fi = torch.autograd.grad(l_fish, rec, retain_graph=True)[0]
                    g_fu = torch.autograd.grad(l_func, rec, retain_graph=True)[0]
                    rr = (g_fi.norm() / (g_fu.norm() + 1e-8)).clamp(0.05, 40.0).item()
                    ema_ratio = rr if ema_ratio is None else (0.9 * ema_ratio + 0.1 * rr)
                loss = l_fish + (fa * ema_ratio) * l_func + kl_w * l_kl
            else:
                loss = l_fish + kl_w * l_kl
            if sem_w > 0.0:
                pred_c = vae.predict_clip(aux["mu"])
                l_sem = (1.0 - (pred_c * F.normalize(cemb.to(device), dim=-1)).sum(dim=-1)).mean()
                loss = loss + sem_w * l_sem
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            opt.step()
            tf_acc += l_fish.item()
        sched.step()

        vf, vl1, viou = _eval()
        star = ""
        if vl1 < best_vf:
            best_vf, best_iou = vl1, viou
            safe_torch_save(
                {
                    "git_commit": get_git_commit(), "epoch": ep, "latent_tokens": LT, "latent_ch": LC, "hidden_dim": HDIM,
                    "use_svd_skip": True, "logvar_min": -7.0, "whiten_p": WHITEN_P, "best_val_func": best_vf, "val_iou": viou,
                    "model_state_dict": vae.state_dict(), "code_mean": cm, "code_std": cs, "model_config": p2_ds["model_config"],
                },
                best_p,
            )
            star = " *BEST*"
        if (ep % 5 == 0) or (ep == 1) or (ep == EPOCHS) or star:
            print(f"[Phase 3 v4] Ep {ep:02d}/{EPOCHS} | TrF={tf_acc/len(tr_loader):.4f} VaF={vf:.4f} | VaL1={vl1:.5f} | VaIoU={viou*100:.2f}% | {time.time()-t_ep:.1f}s{star}", flush=True)
        if (ep % 10 == 0) or (time.time() - t_save > 240.0) or (ep == EPOCHS):
            safe_torch_save({"epoch": ep, "best_vf": best_vf, "best_iou": best_iou, "ema_ratio": ema_ratio, "model_state_dict": vae.state_dict(), "opt_state_dict": opt.state_dict(), "sched_state_dict": sched.state_dict()}, latest_p)
            t_save = time.time()

    vae.load_state_dict(safe_load(best_p, map_location=device)["model_state_dict"])
    vae.eval()

    @torch.no_grad()
    def _enc(arr):
        ms, lvs = [], []
        for i in range(0, len(arr), 64):
            m_, l_ = vae.encode(arr[i : i + 64].to(device))
            ms.append(m_.cpu())
            lvs.append(l_.cpu())
        return torch.cat(ms), torch.cat(lvs)

    tr_mu, tr_lv = _enc(tr_norm)
    va_mu, va_lv = _enc(va_norm)
    safe_torch_save(
        {
            "git_commit": get_git_commit(), "train_mids": p2_ds["train_mids"], "val_mids": p2_ds["val_mids"],
            "train_mu": tr_mu, "train_logvar": tr_lv, "val_mu": va_mu, "val_logvar": va_lv,
            "latent_mean": tr_mu.mean(dim=0), "latent_std": tr_mu.std(dim=0).clamp_min(1e-5),
            "latent_shape": (LT, LC), "best_vae_path": best_p, "svd_512d_var_pct": round(svd_var, 2),
        },
        lat_p,
    )
    return best_p, lat_p, {"svd_512d_var_pct": round(svd_var, 2), "best_val_func_l1": round(best_vf, 5), "val_iou_pct": round(best_iou * 100.0, 2)}
