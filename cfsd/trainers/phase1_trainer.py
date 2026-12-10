"""Phase 1 v4 Trainer: Spatially-Localized Gabor/Anchor Canonical Frame with Low-Lipschitz Decay."""
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from cfsd.io_utils import cleanup_gpu, get_git_commit, safe_load, safe_torch_save
from cfsd.models.phase1_localized_inr import LocalizedCanonicalINR_V4


def _kmeans_3d_anchors(pts_np: np.ndarray, k: int = 8, iters: int = 25) -> torch.Tensor:
    """Unsupervised category-agnostic 3D k-means to place spatial anchors on geometry density."""
    rng = np.random.default_rng(42)
    idx = rng.choice(len(pts_np), k, replace=False)
    centers = pts_np[idx].copy()
    for _ in range(iters):
        d2 = ((pts_np[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
        lbl = d2.argmin(axis=1)
        for m in range(k):
            mask = lbl == m
            if mask.sum() > 0:
                centers[m] = pts_np[mask].mean(axis=0)
    # Sort deterministically by Y (height) then X so lower anchors are indices 0..3
    order = np.lexsort((centers[:, 2], centers[:, 0], centers[:, 1]))
    return torch.tensor(centers[order], dtype=torch.float32)


def train_phase1_v4(
    tr_gt: torch.Tensor,
    tr_sf: torch.Tensor,
    tr_un: torch.Tensor,
    cfg_p1: dict,
    out_ckpt_path: str,
    latest_path: str = None,
    device: str = "cuda",
    steps_override: int = None,
):
    torch.manual_seed(42)
    np.random.seed(42)
    N_TR = tr_gt.shape[0]
    steps = int(steps_override or cfg_p1["steps"])
    B = min(int(cfg_p1["batch_size"]), N_TR)

    # Category-agnostic 3D anchor initialization from training zero-level surfaces
    surf_pool = tr_gt[:, ::16, :].reshape(-1, 3).float().cpu().numpy()
    init_mu = _kmeans_3d_anchors(surf_pool, k=int(cfg_p1["num_anchors"]))

    model = LocalizedCanonicalINR_V4(
        hidden_dim=cfg_p1["hidden_dim"],
        num_hidden=cfg_p1["num_hidden"],
        r_in=cfg_p1["r_in"],
        r_global=cfg_p1["r_global"],
        num_anchors=cfg_p1["num_anchors"],
        r_local=cfg_p1["r_local"],
        omega_global=cfg_p1["omega_global"],
        omega_local=cfg_p1["omega_local"],
        r_prior=cfg_p1["r_prior"],
        init_anchors_mu=init_mu,
        core_mode=cfg_p1.get("core_mode", "weight_atoms"),
        k_global=int(cfg_p1.get("k_global", 256)),
        k_local=int(cfg_p1.get("k_local", 96)),
    ).to(device)
    theta_bank = nn.Parameter(torch.zeros(N_TR, model.code_dim, device=device))

    wbase_ids = set(id(p) for p in model.w_bases.parameters())
    win_ids = {id(model.w_in)}
    anchor_params = [model.anchors_mu, model.anchors_log_sigma]
    anchor_ids = set(id(p) for p in anchor_params)
    frame_params = [model.u_in_raw] + list(model.u_raws.parameters()) + list(model.v_raws.parameters())
    if hasattr(model, "q_glob_raw"):
        frame_params.extend([model.q_glob_raw, model.q_loc_raw])
    frame_ids = set(id(p) for p in frame_params)
    wbase_p = [p for p in model.parameters() if id(p) in wbase_ids]
    other_p = [p for p in model.parameters() if id(p) not in wbase_ids and id(p) not in frame_ids and id(p) not in win_ids and id(p) not in anchor_ids]
    lr_frames = float(cfg_p1.get("lr_frames", 5.0e-3))

    opt = torch.optim.AdamW([
        {"params": wbase_p, "lr": float(cfg_p1["lr_base"]), "weight_decay": float(cfg_p1["wbase_wd"])},
        {"params": [model.w_in], "lr": float(cfg_p1["lr_base"]), "weight_decay": 1.0e-2},
        {"params": anchor_params, "lr": 2.0e-4, "weight_decay": 0.0},
        {"params": frame_params, "lr": lr_frames, "weight_decay": 0.0},
        {"params": other_p, "lr": float(cfg_p1["lr_base"]), "weight_decay": 1.0e-5},
        {"params": [theta_bank], "lr": float(cfg_p1["lr_codes"]), "weight_decay": 1.0e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    start_step = 1
    if latest_path and os.path.exists(latest_path):
        ck = safe_load(latest_path, map_location=device)
        if ck["theta_bank"].shape == theta_bank.shape:
            model.load_state_dict(ck["model_state_dict"])
            with torch.no_grad():
                theta_bank.copy_(ck["theta_bank"])
            opt.load_state_dict(ck["opt_state_dict"])
            sched.load_state_dict(ck["sched_state_dict"])
            start_step = int(ck["step"]) + 1
            print(f"[Phase 1 v4] Resumed at step {start_step}/{steps}", flush=True)

    tr_gt_d, tr_sf_d, tr_un_d = tr_gt.to(device), tr_sf.to(device), tr_un.to(device)
    t0, acc = time.time(), {"z": 0.0, "s": 0.0, "u": 0.0, "e": 0.0, "n": 0}
    last_m = {}
    model.train()

    code_noise_rel = float(cfg_p1.get("code_noise_std", 0.0))

    for step in range(start_step, steps + 1):
        opt.zero_grad(set_to_none=True)
        bi = torch.randint(0, N_TR, (B,), device=device)
        th_raw = theta_bank[bi]
        if code_noise_rel > 0.0 and step > 500:
            c_rms = theta_bank.detach().pow(2).mean().sqrt().clamp_min(1e-4)
            th = th_raw + torch.randn_like(th_raw) * (code_noise_rel * c_rms)
        else:
            th = th_raw

        ig = torch.randint(0, tr_gt_d.shape[1], (1024,), device=device)
        is_ = torch.randint(0, tr_sf_d.shape[1], (1024,), device=device)
        iu = torch.randint(0, tr_un_d.shape[1], (512,), device=device)

        pg = tr_gt_d[bi][:, ig, :].float()
        ps, ss = tr_sf_d[bi][:, is_, :3].float(), tr_sf_d[bi][:, is_, 3:].float()
        pu, su = tr_un_d[bi][:, iu, :3].float(), tr_un_d[bi][:, iu, 3:].float()

        bases = model.get_ortho_bases()
        atoms = model.get_atom_bases()
        pred_g = model(pg, th, cached_bases=bases, cached_atoms=atoms)
        pred_s = model(ps, th, cached_bases=bases, cached_atoms=atoms)
        pred_u = model(pu, th, cached_bases=bases, cached_atoms=atoms)

        l_zero = pred_g.abs().mean()
        ds_ = pred_s - ss
        w_asym = torch.where((ss < 0.0) & (ds_ > 0.0), float(cfg_p1["asym_weight"]), 1.0)
        l_surf = (ds_.abs() * w_asym).mean()
        l_unif = F.l1_loss(pred_u, su)
        sign_w = float(cfg_p1.get("sign_weight", 4.0))
        if sign_w > 0.0:
            l_sign_s = (
                torch.where(ss < -0.001, F.relu(pred_s + 0.003), torch.zeros_like(pred_s))
                + torch.where(ss > 0.001, F.relu(-pred_s + 0.003), torch.zeros_like(pred_s))
            ).mean()
            l_sign_u = (
                torch.where(su > 0.004, F.relu(-pred_u + 0.006), torch.zeros_like(pred_u))
                + torch.where(su < -0.004, F.relu(pred_u + 0.006), torch.zeros_like(pred_u))
            ).mean()
            l_sign = sign_w * (l_sign_s + l_sign_u)
        else:
            l_sign = torch.tensor(0.0, device=device)

        if step % 2 == 0:
            pe = torch.cat([ps[:, :96, :], pu[:, :64, :]], dim=1).detach().requires_grad_(True)
            se = model(pe, th, cached_bases=bases, cached_atoms=atoms)
            gr = torch.autograd.grad(se.sum(), pe, create_graph=True)[0]
            l_eik = (torch.sqrt((gr ** 2).sum(dim=-1) + 1e-12) - 1.0).abs().mean()
        else:
            l_eik = torch.tensor(0.0, device=device)

        if model.core_mode == "weight_atoms":
            kg = model.k_global
            l_code = 2.0e-4 * th_raw[:, :kg].pow(2).mean() + 6.0e-4 * th_raw[:, kg:].pow(2).mean()
        else:
            l_code = 2.0e-4 * th_raw.pow(2).mean()
        loss = 3.5 * l_zero + 2.5 * l_surf + 1.0 * l_unif + l_sign + float(cfg_p1["eik_weight"]) * l_eik + l_code
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_([theta_bank], 2.0)
        opt.step()
        sched.step()

        acc["z"] += l_zero.item()
        acc["s"] += l_surf.item()
        acc["u"] += l_unif.item()
        if step % 2 == 0:
            acc["e"] += l_eik.item()
        acc["n"] += 1

        if step == 250 or (step % 1000 == 0) or (step == steps):
            n = max(1, acc["n"])
            em = acc["e"] / max(1, n // 2)
            crms = theta_bank.detach().pow(2).mean().sqrt().item()
            fros = [round(float(w.detach().norm().item()), 2) for w in model.w_bases]
            print(
                f"[Phase 1 v4] Step {step:04d}/{steps} | ZeroL1={acc['z']/n:.5f} SurfL1={acc['s']/n:.5f} "
                f"| Eik={em:.4f} | RMS={crms:.3f} | w_fro={fros} | {(time.time()-t0)/60:.2f}m",
                flush=True,
            )
            last_m = {"zero_l1": round(acc["z"] / n, 5), "surf_l1": round(acc["s"] / n, 5), "eik_mae": round(em, 4), "code_rms": round(crms, 4), "w_base_fro": fros}
            acc = {"z": 0.0, "s": 0.0, "u": 0.0, "e": 0.0, "n": 0}

        if latest_path and ((step % 2000 == 0) or (step == steps)):
            safe_torch_save(
                {"step": step, "model_state_dict": model.state_dict(), "theta_bank": theta_bank.detach().cpu(), "opt_state_dict": opt.state_dict(), "sched_state_dict": sched.state_dict()},
                latest_path,
            )

    ck_exp = model.export_frozen_checkpoint(
        extra={"train_code_mean": theta_bank.detach().mean(dim=0, keepdim=True).cpu(), "final_metrics": last_m, "git_commit": get_git_commit()}
    )
    safe_torch_save(ck_exp, out_ckpt_path)
    del tr_gt_d, tr_sf_d, tr_un_d, theta_bank, opt, sched, model
    cleanup_gpu()
    return last_m
