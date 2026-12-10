"""Phase 2 v4 Fitter: Fused AMP + Tetrahedral FD Eikonal + Exact FP32 Diagonal Fisher."""
import math
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from cfsd.io_utils import cleanup_gpu, get_device_and_amp, get_git_commit, make_grad_scaler, safe_load, safe_torch_save
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4


def fit_batch_cores_and_fp32_fisher(
    fast_inr: FastLocalizedINR_V4,
    gt_b: torch.Tensor,
    sf_b: torch.Tensor,
    un_b: torch.Tensor,
    init_mean_dev: torch.Tensor,
    cfg_p2: dict,
    steps_override: int = None,
    compute_fisher: bool = True,
):
    device = init_mean_dev.device
    _, amp_dtype, use_scaler, _ = get_device_and_amp()
    use_amp = device.type == "cuda"
    tet_dirs = torch.tensor([[1., -1., -1.], [-1., -1., 1.], [-1., 1., -1.], [1., 1., 1.]], dtype=torch.float32, device=device)

    B = gt_b.shape[0]
    gt_d, sf_d, un_d = gt_b.to(device), sf_b.to(device), un_b.to(device)
    N_G, N_S, N_U, EIK_EPS = min(1536, gt_d.shape[1]), min(1536, sf_d.shape[1]), min(512, un_d.shape[1]), 4.0e-3
    N_ES, N_EU = min(96, sf_d.shape[1]), min(64, un_d.shape[1])
    N_E = N_ES + N_EU
    tet_off = (tet_dirs * EIK_EPS).view(1, 1, 4, 3)

    theta = nn.Parameter(init_mean_dev.expand(B, -1).clone())
    steps = int(steps_override or cfg_p2["steps"])
    opt = torch.optim.Adam([theta], lr=float(cfg_p2["lr"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)
    scaler = make_grad_scaler(enabled=(use_scaler and use_amp))

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        ig = torch.randint(0, gt_d.shape[1], (N_G,), device=device)
        is_ = torch.randint(0, sf_d.shape[1], (N_S,), device=device)
        iu = torch.randint(0, un_d.shape[1], (N_U,), device=device)

        pg = gt_d[:, ig, :].float()
        ps, ss = sf_d[:, is_, :3].float(), sf_d[:, is_, 3:].float()
        pu, su = un_d[:, iu, :3].float(), un_d[:, iu, 3:].float()

        do_eik = (step % 2 == 0)
        if do_eik:
            p_eik = torch.cat([ps[:, :N_ES, :], pu[:, :N_EU, :]], dim=1)
            p_tet = (p_eik.unsqueeze(2) + tet_off).reshape(B, N_E * 4, 3)
            pts_all = torch.cat([pg, ps, pu, p_tet], dim=1)
        else:
            pts_all = torch.cat([pg, ps, pu], dim=1)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            sdf_all = fast_inr(pts_all, theta)

        pred_g = sdf_all[:, :N_G, :]
        pred_s = sdf_all[:, N_G : N_G + N_S, :]
        pred_u = sdf_all[:, N_G + N_S : N_G + N_S + N_U, :]

        l_z = pred_g.abs().mean(dim=(1, 2))
        ds_ = pred_s - ss
        w_a = torch.where((ss < 0.0) & (ds_ > 0.0), float(cfg_p2["asym_weight"]), 1.0)
        w_f = torch.where((ss < -0.002) & (pred_s > -0.004), float(cfg_p2["flip_weight"]), 1.0)
        l_s = (ds_.abs() * w_a * w_f).mean(dim=(1, 2))
        l_u = (pred_u - su).abs().mean(dim=(1, 2))
        sign_w = float(cfg_p2.get("sign_weight", 6.0))
        if sign_w > 0.0:
            l_sign_s = (
                torch.where(ss < -0.001, F.relu(pred_s + 0.003), torch.zeros_like(pred_s))
                + torch.where(ss > 0.001, F.relu(-pred_s + 0.003), torch.zeros_like(pred_s))
            ).mean(dim=(1, 2))
            l_sign_u = (
                torch.where(su > 0.004, F.relu(-pred_u + 0.006), torch.zeros_like(pred_u))
                + torch.where(su < -0.004, F.relu(pred_u + 0.006), torch.zeros_like(pred_u))
            ).mean(dim=(1, 2))
            l_sign = sign_w * (l_sign_s + l_sign_u)
        else:
            l_sign = torch.zeros(B, device=device)

        if do_eik:
            g_fd = torch.matmul(sdf_all[:, N_G + N_S + N_U :, 0].view(B, N_E, 4), tet_dirs) / (4.0 * EIK_EPS)
            l_e = (torch.sqrt((g_fd ** 2).sum(dim=-1) + 1e-12) - 1.0).abs().mean(dim=1)
        else:
            l_e = torch.zeros(B, device=device)

        l_reg = float(cfg_p2["reg_weight"]) * (theta - init_mean_dev).pow(2).mean(dim=1)
        lz_w = float(cfg_p2.get("zero_weight", 4.0))
        loss = (lz_w * l_z + 2.5 * l_s + 1.0 * l_u + l_sign + float(cfg_p2["eik_weight"]) * l_e + l_reg).sum()

        old_sc = scaler.get_scale() if (use_scaler and use_amp) else 1.0
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        if theta.grad is not None and torch.isfinite(theta.grad).all():
            with torch.no_grad():
                gn = theta.grad.norm(dim=1, keepdim=True).clamp_min(1e-6)
                theta.grad.mul_(torch.clamp(1.0 / gn, max=1.0))
        scaler.step(opt)
        scaler.update()
        if (not (use_scaler and use_amp)) or (scaler.get_scale() >= old_sc):
            sched.step()

    th_fit = theta.detach().clone().requires_grad_(True)
    pe = sf_d[:, : min(256, sf_d.shape[1]), :3].float().detach().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        se = fast_inr(pe, th_fit.detach())
    ge = torch.autograd.grad(se.sum(), pe, create_graph=False)[0]
    ek_ex = (torch.sqrt((ge ** 2).sum(dim=-1) + 1e-12) - 1.0).abs().mean(dim=1).detach().cpu()

    if compute_fisher:
        f_acc = torch.zeros_like(th_fit, dtype=torch.float32)
        K_PR = int(cfg_p2.get("fisher_probes", 8))
        M_P = min(int(cfg_p2.get("fisher_pts", 512)), gt_d.shape[1] * 2)
        for _ in range(K_PR):
            ig = torch.randint(0, gt_d.shape[1], (M_P // 2,), device=device)
            is_ = torch.randint(0, sf_d.shape[1], (M_P // 2,), device=device)
            pts_f = torch.cat([gt_d[:, ig, :].float(), sf_d[:, is_, :3].float()], dim=1)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                sf_f = fast_inr(pts_f, th_fit).squeeze(-1).float()
            v_r = (torch.randint(0, 2, sf_f.shape, device=device, dtype=torch.float32) * 2.0 - 1.0) / math.sqrt(M_P)
            g_t = torch.autograd.grad((sf_f * v_r).sum(), th_fit, create_graph=False)[0].float()
            f_acc += g_t.detach().pow(2)
        f_fp32 = (f_acc / float(K_PR)).clamp_min(1e-12).cpu()
    else:
        f_fp32 = torch.ones((B, fast_inr.code_dim), dtype=torch.float32)

    return th_fit.detach().cpu(), f_fp32, l_z.detach().cpu(), l_s.detach().cpu(), ek_ex


def run_full_phase2_v4(p1_ckpt_path: str, data_index: dict, out_dir: str, cfg_p2: dict, device: str = "cuda"):
    """Shard-resumable full Phase 2 fitter storing FP32 Fisher per shard and tempered normalized Fisher globally."""
    fast_inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt_path, device=device)
    for p in fast_inr.parameters():
        p.requires_grad_(False)
    p1_ck = safe_load(p1_ckpt_path)
    p1_commit = p1_ck.get("git_commit", "unknown")
    init_mean_dev = p1_ck["train_code_mean"].float().to(device)
    BS_CH = int(cfg_p2["batch_chairs"])

    split_packs = {}
    for sp in ("train", "val"):
        sp_dir = os.path.join(out_dir, sp)
        os.makedirs(sp_dir, exist_ok=True)
        shards = data_index["splits"][sp]["shards"]
        sp_mids, sp_codes, sp_fish = [], [], []
        done_new, t_acc = 0, 0.0

        for si, sh in enumerate(shards):
            out_sh = os.path.join(sp_dir, f"codes_shard_{si:03d}.pt")
            if os.path.exists(out_sh):
                sd = safe_load(out_sh)
                if sd.get("p1_commit") == p1_commit and sd["codes_fp16"].shape[1] == fast_inr.code_dim:
                    sp_mids.extend(sd["model_ids"])
                    sp_codes.append(sd["codes_fp16"])
                    sp_fish.append(sd["fisher_fp32"])
                    continue
            t0 = time.time()
            d = safe_load(sh["shard_pt"])
            cl, fl, zl, sl, el = [], [], [], [], []
            for st in range(0, len(d["model_ids"]), BS_CH):
                en = min(len(d["model_ids"]), st + BS_CH)
                tb, fb, zb, sb, eb = fit_batch_cores_and_fp32_fisher(
                    fast_inr, d["gt"][st:en], d["surf"][st:en], d["unif"][st:en], init_mean_dev, cfg_p2
                )
                cl.append(tb.half())
                fl.append(fb.float())
                zl.append(zb)
                sl.append(sb)
                el.append(eb)
            cc, fc = torch.cat(cl), torch.cat(fl)
            safe_torch_save(
                {"split": sp, "shard_idx": si, "p1_commit": p1_commit, "git_commit": get_git_commit(), "model_ids": d["model_ids"], "codes_fp16": cc, "fisher_fp32": fc, "zero_l1": torch.cat(zl), "surf_l1": torch.cat(sl), "eik_mae": torch.cat(el)},
                out_sh,
            )
            sp_mids.extend(d["model_ids"])
            sp_codes.append(cc)
            sp_fish.append(fc)
            dt = time.time() - t0
            done_new += 1
            t_acc += dt
            eta = ((len(shards) - si - 1) * (t_acc / done_new)) / 60.0
            print(f"  [Phase 2 v4:{sp}] Shard {si+1:02d}/{len(shards):02d} | Eik={torch.cat(el).mean():.4f} | {dt:.1f}s (ETA {eta:.1f}m)", flush=True)

        split_packs[sp] = {"mids": sp_mids, "codes": torch.cat(sp_codes), "fisher": torch.cat(sp_fish)}

    tr_c, va_c = split_packs["train"]["codes"].float(), split_packs["val"]["codes"].float()
    cm, cs = tr_c.mean(dim=0), tr_c.std(dim=0).clamp_min(1e-5)
    cs_sq = (cs ** 2).unsqueeze(0)
    tr_fn = (split_packs["train"]["fisher"].float() * cs_sq).clamp_min(1e-12)
    va_fn = (split_packs["val"]["fisher"].float() * cs_sq).clamp_min(1e-12)
    med_s = float(tr_fn.median().item())

    ds_path = os.path.join(out_dir, "canonical_v4_dataset.pt")
    safe_torch_save(
        {
            "git_commit": get_git_commit(),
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
        },
        ds_path,
    )
    del fast_inr
    cleanup_gpu()
    return ds_path
