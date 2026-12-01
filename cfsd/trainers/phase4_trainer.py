"""Phase 4 v4 Trainers: Stage 4A Unconditional Warmup + Stage 4B Warm-Started Dual Perceiver-T5 DiT."""
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from cfsd.io_utils import cleanup_gpu, get_device_and_amp, get_git_commit, make_grad_scaler, safe_json_save, safe_load, safe_torch_save
from cfsd.models.phase4_spectral_dit import EMAModel, TextCondLatentDiT1D_V4


def train_stage4a_uncond(s3_space: dict, cfg_p4: dict, out_dir: str, device: str = "cuda", max_steps_override: int = None):
    os.makedirs(out_dir, exist_ok=True)
    latest_p, best_p, weak_p = os.path.join(out_dir, "latest.pt"), os.path.join(out_dir, "best_ema.pt"), os.path.join(out_dir, "weak_ema.pt")
    _, amp_dtype, use_scaler, _ = get_device_and_amp()
    use_amp = device == "cuda"

    torch.manual_seed(42)
    np.random.seed(42)
    T, C = tuple(cfg_p4["token_shape"])
    lm, ls = s3_space["lat_mean"].float(), s3_space["lat_std"].float().clamp_min(1e-5)
    x_tr = ((s3_space["tr_mu"].float() - lm) / ls).reshape(-1, T, C).to(device)
    x_va = ((s3_space["va_mu"].float() - lm) / ls).reshape(-1, T, C).to(device)
    post_std = (torch.exp(0.5 * s3_space["tr_lv"].float()) / ls).reshape(-1, T, C).clamp(0.0, 0.25).to(device)
    w_e = s3_space["ch_energy"].float().reshape(1, T, C).clamp_min(1e-4).pow(float(cfg_p4["energy_alpha"]))
    w_e = (w_e / w_e.mean().clamp_min(1e-8)).to(device)

    MAX_STEPS = int(max_steps_override or cfg_p4["steps_4a_uncond"])
    BS = min(int(cfg_p4["batch_size"]), len(x_tr))
    model = TextCondLatentDiT1D_V4(T, C, 512, 768, cfg_p4["hidden_size"], cfg_p4["depth"], cfg_p4["num_heads"], dropout=0.05, use_clip=False, use_t5=False).to(device)
    ema = EMAModel(model, decay=0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-2, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: float(st + 1) / 600 if st < 600 else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - 600) / max(1, MAX_STEPS - 600)))))
    scaler = make_grad_scaler(enabled=(use_scaler and use_amp))

    start_step, best_va, no_imp = 1, float("inf"), 0
    if os.path.exists(latest_p):
        ck = safe_load(latest_p, map_location=device)
        model.load_state_dict(ck["model_state_dict"])
        ema.ema.load_state_dict(ck["ema_state_dict"])
        opt.load_state_dict(ck["opt_state_dict"])
        sched.load_state_dict(ck["sched_state_dict"])
        start_step, best_va, no_imp = int(ck["step"]) + 1, float(ck["best_va"]), int(ck.get("no_imp", 0))

    t0, t_save, tr_acc, tr_cnt = time.time(), time.time(), 0.0, 0
    for step in range(start_step, MAX_STEPS + 1):
        model.train()
        idx = torch.randint(0, len(x_tr), (BS,), device=device)
        x1 = x_tr[idx] + torch.randn_like(x_tr[idx]) * post_std[idx] + torch.randn_like(x_tr[idx]) * 0.01
        eps = torch.randn_like(x1)
        t = torch.sigmoid(torch.randn(BS, device=device)).clamp(1e-4, 1.0 - 1e-4) if np.random.rand() < 0.80 else torch.rand(BS, device=device).clamp(1e-4, 1.0 - 1e-4)
        xt = (1.0 - t.view(-1, 1, 1)) * eps + t.view(-1, 1, 1) * x1

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            pred = model(xt, t)
            loss = ((pred.float() - (x1 - eps)).pow(2) * w_e).mean()
        if torch.isfinite(loss):
            old_sc = scaler.get_scale() if (use_scaler and use_amp) else 1.0
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            if (not (use_scaler and use_amp)) or (scaler.get_scale() >= old_sc):
                sched.step()
                ema.update(model, step=step)
            tr_acc += loss.item()
            tr_cnt += 1

        if step == 3000:
            safe_torch_save({"step": step, "model_cfg": model.cfg, "ema_state_dict": ema.ema.state_dict()}, weak_p)

        if (step % 1500 == 0) or (step == MAX_STEPS):
            ema.ema.eval()
            with torch.no_grad():
                ge = torch.Generator(device=device).manual_seed(777)
                vu = nt = 0.0
                for i in range(0, len(x_va), 128):
                    xb = x_va[i : i + 128]
                    b = xb.shape[0]
                    ev = torch.randn(xb.shape, generator=ge, device=device)
                    tv = torch.rand(b, generator=ge, device=device).clamp(0.02, 0.98)
                    xtv = (1.0 - tv.view(b, 1, 1)) * ev + tv.view(b, 1, 1) * xb
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        pu = ema.ema(xtv, tv).float()
                    vu += ((pu - (xb - ev)).pow(2) * w_e).mean().item() * b
                    nt += b
            vu /= max(1, nt)
            star = ""
            if vu < best_va - 1e-4:
                best_va, no_imp = vu, 0
                safe_torch_save({"git_commit": get_git_commit(), "step": step, "best_va": best_va, "model_cfg": model.cfg, "ema_state_dict": ema.ema.state_dict()}, best_p)
                star = " *BEST*"
            else:
                no_imp += 1
            print(f"[Stage 4A Uncond] St {step:05d}/{MAX_STEPS} | Tr={tr_acc/max(1,tr_cnt):.4f} VaU={vu:.4f} (Best={best_va:.4f}) | {(time.time()-t0)/60:.1f}m{star}", flush=True)
            tr_acc, tr_cnt = 0.0, 0
            if no_imp >= 4:
                break

        if (step % 3000 == 0) or (time.time() - t_save > 240.0) or (step == MAX_STEPS):
            safe_torch_save({"step": step, "best_va": best_va, "no_imp": no_imp, "model_state_dict": model.state_dict(), "ema_state_dict": ema.ema.state_dict(), "opt_state_dict": opt.state_dict(), "sched_state_dict": sched.state_dict()}, latest_p)
            t_save = time.time()

    cleanup_gpu()
    return best_p, weak_p, best_va


def train_stage4b_warm_dual(s3_space: dict, text_data: dict, warm_ckpt_path: str, cfg_p4: dict, out_dir: str, device: str = "cuda"):
    os.makedirs(out_dir, exist_ok=True)
    latest_p, best_p, weak_p, hist_p = (
        os.path.join(out_dir, "latest.pt"),
        os.path.join(out_dir, "best_ema.pt"),
        os.path.join(out_dir, "weak_ema.pt"),
        os.path.join(out_dir, "history.json"),
    )
    _, amp_dtype, use_scaler, _ = get_device_and_amp()
    use_amp = device == "cuda"

    torch.manual_seed(42)
    np.random.seed(42)
    T, C = tuple(cfg_p4["token_shape"])
    lm, ls = s3_space["lat_mean"].float(), s3_space["lat_std"].float().clamp_min(1e-5)
    x_tr = ((s3_space["tr_mu"].float() - lm) / ls).reshape(-1, T, C).to(device)
    x_va = ((s3_space["va_mu"].float() - lm) / ls).reshape(-1, T, C).to(device)
    post_std = (torch.exp(0.5 * s3_space["tr_lv"].float()) / ls).reshape(-1, T, C).clamp(0.0, 0.25).to(device)
    w_e = s3_space["ch_energy"].float().reshape(1, T, C).clamp_min(1e-4).pow(float(cfg_p4["energy_alpha"]))
    w_e = (w_e / w_e.mean().clamp_min(1e-8)).to(device)

    sw = torch.tensor([1.25 if b else 1.0 for b in text_data["tr_backless"]], dtype=torch.float32)
    sw = sw / sw.sum()
    va_c, va_t, va_m = text_data["va_clip_nat"].to(device), text_data["va_t5_nat"].to(device), text_data["va_m_nat"].to(device)

    model = TextCondLatentDiT1D_V4(T, C, 512, 768, cfg_p4["hidden_size"], cfg_p4["depth"], cfg_p4["num_heads"], dropout=0.10, use_clip=True, use_t5=True, perceiver_queries=cfg_p4["perceiver_queries"], ca_gate_init=0.05).to(device)
    u_sd = safe_load(warm_ckpt_path)["ema_state_dict"]
    m_sd = model.state_dict()
    model.load_state_dict({k: v for k, v in u_sd.items() if k in m_sd and tuple(v.shape) == tuple(m_sd[k].shape)}, strict=False)
    with torch.no_grad():
        model.clip_proj[-1].weight.mul_(0.05)
        model.clip_proj[-1].bias.zero_()
        model.null_clip.mul_(0.05)
        for blk in model.blocks:
            blk.ca_gate.fill_(0.05)
            blk.ca_proj.weight.mul_(0.10)
            blk.ca_proj.bias.zero_()

    text_keys = ("clip_proj", "null_clip", "perceiver", "null_t5", "norm_ca_", "ca_q", "ca_kv", "ca_proj", "ca_gate")
    txt_p, base_p = [], []
    for nm, p in model.named_parameters():
        (txt_p if any(k in nm for k in text_keys) else base_p).append(p)

    MAX_STEPS, BS = int(cfg_p4["steps_4b_dual"]), int(cfg_p4["batch_size"])
    ema = EMAModel(model, decay=0.999)
    opt = torch.optim.AdamW([{"params": base_p, "lr": 6.0e-5, "weight_decay": 2e-2}, {"params": txt_p, "lr": 3.0e-4, "weight_decay": 2e-2}], betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: float(st + 1) / 500 if st < 500 else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - 500) / max(1, MAX_STEPS - 500)))))
    scaler = make_grad_scaler(enabled=(use_scaler and use_amp))

    start_step, best_va, no_imp = 1, float("inf"), 0
    hist = {"step": [], "tr": [], "va_cap": [], "va_u": [], "gain": [], "ca": []}
    if os.path.exists(latest_p):
        ck = safe_load(latest_p, map_location=device)
        model.load_state_dict(ck["model_state_dict"])
        ema.ema.load_state_dict(ck["ema_state_dict"])
        opt.load_state_dict(ck["opt_state_dict"])
        sched.load_state_dict(ck["sched_state_dict"])
        start_step, best_va, no_imp, hist = int(ck["step"]) + 1, float(ck["best_va"]), int(ck.get("no_imp", 0)), ck.get("history", hist)

    t0, t_save, tr_acc, tr_cnt = time.time(), time.time(), 0.0, 0
    tr_c_b = [text_data["tr_clip_nat"], text_data["tr_clip_short"]]
    tr_t_b = [text_data["tr_t5_nat"], text_data["tr_t5_short"]]
    tr_m_b = [text_data["tr_m_nat"], text_data["tr_m_short"]]

    for step in range(start_step, MAX_STEPS + 1):
        model.train()
        ic = torch.multinomial(sw, BS, replacement=True)
        idv = ic.to(device)
        x1 = x_tr[idv] + torch.randn_like(x_tr[idv]) * post_std[idv] + torch.randn_like(x_tr[idv]) * 0.01
        eps = torch.randn_like(x1)
        t = torch.sigmoid(torch.randn(BS, device=device)).clamp(1e-4, 1.0 - 1e-4) if np.random.rand() < 0.80 else torch.rand(BS, device=device).clamp(1e-4, 1.0 - 1e-4)
        xt = (1.0 - t.view(-1, 1, 1)) * eps + t.view(-1, 1, 1) * x1

        bsel = 0 if np.random.rand() < 0.80 else 1
        c_clip = F.normalize(tr_c_b[bsel][ic].to(device).float() + torch.randn(BS, 512, device=device) * 0.03, dim=-1)
        c_t5 = tr_t_b[bsel][ic].to(device).float() + torch.randn(BS, int(cfg_p4["t5_max_len"]), 768, device=device) * 0.03
        c_mask = tr_m_b[bsel][ic].to(device).bool()
        c_mask = c_mask & (torch.rand_like(c_mask.float()) >= 0.15)
        c_mask[:, 0] = True
        drop_mask = torch.rand(BS, device=device) < 0.20
        cd = (~drop_mask) & (torch.rand(BS, device=device) < 0.25)
        if cd.any():
            c_clip[cd] = 0.0

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            pred = model(xt, t, clip_emb=c_clip, t5_seq=c_t5, t5_mask=c_mask, drop_mask=drop_mask)
            loss = ((pred.float() - (x1 - eps)).pow(2) * w_e).mean()
        if torch.isfinite(loss):
            old_sc = scaler.get_scale() if (use_scaler and use_amp) else 1.0
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            if (not (use_scaler and use_amp)) or (scaler.get_scale() >= old_sc):
                sched.step()
                ema.update(model, step=step)
            tr_acc += loss.item()
            tr_cnt += 1

        if step == 1500:
            safe_torch_save({"step": step, "model_cfg": model.cfg, "ema_state_dict": ema.ema.state_dict()}, weak_p)

        if (step % 1000 == 0) or (step == MAX_STEPS):
            ema.ema.eval()
            with torch.no_grad():
                ge = torch.Generator(device=device).manual_seed(777)
                vc = vu = nt = 0.0
                for i in range(0, len(x_va), 128):
                    xb = x_va[i : i + 128]
                    b = xb.shape[0]
                    ev = torch.randn(xb.shape, generator=ge, device=device)
                    tv = torch.rand(b, generator=ge, device=device).clamp(0.02, 0.98)
                    xtv = (1.0 - tv.view(b, 1, 1)) * ev + tv.view(b, 1, 1) * xb
                    tgt = xb - ev
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        pc = ema.ema(xtv, tv, va_c[i : i + 128], va_t[i : i + 128], va_m[i : i + 128]).float()
                        pu = ema.ema(xtv, tv, None, None, None).float()
                    vc += ((pc - tgt).pow(2) * w_e).mean().item() * b
                    vu += ((pu - tgt).pow(2) * w_e).mean().item() * b
                    nt += b
            vc, vu = vc / max(1, nt), vu / max(1, nt)
            gain = vu - vc
            ca_m = float(np.mean([torch.tanh(blk.ca_gate).abs().mean().item() for blk in ema.ema.blocks]))
            tr_m = tr_acc / max(1, tr_cnt)
            tr_acc, tr_cnt = 0.0, 0
            star = ""
            if vc < best_va - 1e-4:
                best_va, no_imp = vc, 0
                safe_torch_save({"git_commit": get_git_commit(), "step": step, "best_va": best_va, "va_uncond": vu, "gain": gain, "model_cfg": model.cfg, "ema_state_dict": ema.ema.state_dict()}, best_p)
                star = " *BEST*"
            else:
                no_imp += 1
            hist["step"].append(step); hist["tr"].append(round(tr_m, 4)); hist["va_cap"].append(round(vc, 4))
            hist["va_u"].append(round(vu, 4)); hist["gain"].append(round(gain, 4)); hist["ca"].append(round(ca_m, 4))
            print(f"[Stage 4B WarmDual] St {step:05d}/{MAX_STEPS} | Tr={tr_m:.4f} VaC={vc:.4f} VaU={vu:.4f} Gain={gain:+.4f} CA={ca_m:.3f} | {(time.time()-t0)/60:.1f}m{star}", flush=True)
            if no_imp >= 5 or (vc - best_va) > 0.12:
                break

        if (step % 2500 == 0) or (time.time() - t_save > 240.0) or (step == MAX_STEPS):
            safe_torch_save({"step": step, "best_va": best_va, "no_imp": no_imp, "model_cfg": model.cfg, "model_state_dict": model.state_dict(), "ema_state_dict": ema.ema.state_dict(), "opt_state_dict": opt.state_dict(), "sched_state_dict": sched.state_dict(), "history": hist}, latest_p)
            safe_json_save(hist, hist_p)
            t_save = time.time()

    cleanup_gpu()
    return best_p, weak_p, hist_p
