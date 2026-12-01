"""Unified Second-Order Heun ODE Sampler: uncond, pure_vc, autoguidance, interval_apg, hybrid_apg_ag."""
import math
import time
import torch


@torch.no_grad()
def sample_ode_v4(
    model,
    clip_embs,
    t5_seqs,
    t5_masks,
    s3_space: dict,
    mode: str = "autoguidance",
    steps: int = 60,
    w_cfg: float = 1.8,
    eta_par: float = 0.15,
    t_lo: float = 0.05,
    t_hi: float = 0.65,
    ramp: float = 0.12,
    taper_gamma: float = 0.10,
    weak_model=None,
    w_auto: float = 0.30,
    seed: int = 42,
    batch_size: int = 32,
    n_uncond: int = None,
    amp_dtype=torch.float16,
):
    model.eval()
    if weak_model is not None:
        weak_model.eval()
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    N = int(n_uncond) if n_uncond is not None else len(t5_seqs)
    T, C = model.num_tokens, model.token_dim
    g = torch.Generator(device=device).manual_seed(int(seed))

    lm, ls = s3_space["lat_mean"].float(), s3_space["lat_std"].float().clamp_min(1e-5)
    target_rms = float(((s3_space["va_mu"].float() - lm) / ls).reshape(-1, T, C).pow(2).mean().sqrt().item())
    e_raw = s3_space["ch_energy"].float().reshape(1, T, C).to(device)
    taper = (e_raw / e_raw.max()).pow(taper_gamma).clamp(0.80, 1.0) if taper_gamma > 0.0 else 1.0

    def _call(m, xc, tv, ce, ts, tm):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            return m(xc, tv, clip_emb=ce, t5_seq=ts, t5_mask=tm).float()

    def _w_int(tv, wb):
        if tv < t_lo:
            return 1.0
        if tv <= t_hi - ramp:
            return wb
        if tv < t_hi:
            return 1.0 + (wb - 1.0) * 0.5 * (1.0 + math.cos(math.pi * (tv - (t_hi - ramp)) / max(1e-6, ramp)))
        return 1.0

    def _apg(vc, vu):
        d = vc - vu
        B_ = vc.shape[0]
        vf, df = vc.reshape(B_, -1), d.reshape(B_, -1)
        u = vf / vf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        dp = (df * u).sum(dim=-1, keepdim=True) * u
        return (eta_par * dp + (df - dp)).reshape(B_, T, C)

    outs, t0_all = [], time.time()
    for st in range(0, N, batch_size):
        en = min(N, st + batch_size)
        B = en - st
        ce = clip_embs[st:en].to(device) if clip_embs is not None else None
        ts = t5_seqs[st:en].to(device) if t5_seqs is not None else None
        tm = t5_masks[st:en].to(device) if t5_masks is not None else None

        def _v(xc, tv):
            t_v = torch.full((B,), tv, device=device)
            if mode == "uncond":
                return _call(model, xc, t_v, None, None, None)
            vc = _call(model, xc, t_v, ce, ts, tm)
            if mode == "pure_vc":
                return vc
            if mode == "autoguidance" and weak_model is not None:
                return vc + w_auto * (vc - _call(weak_model, xc, t_v, ce, ts, tm))
            if mode == "interval_apg":
                wt = _w_int(tv, float(w_cfg))
                if abs(wt - 1.0) < 1e-4:
                    return vc
                vu = _call(model, xc, t_v, None, None, None)
                return vu + wt * _apg(vc, vu)
            if mode == "hybrid_apg_ag":
                if tv < t_hi:
                    wt = _w_int(tv, float(w_cfg))
                    if abs(wt - 1.0) < 1e-4:
                        return vc
                    vu = _call(model, xc, t_v, None, None, None)
                    return vu + wt * _apg(vc, vu)
                elif weak_model is not None:
                    return vc + w_auto * (vc - _call(weak_model, xc, t_v, ce, ts, tm))
            return vc

        x = torch.randn((B, T, C), generator=g, device=device)
        dt = 1.0 / float(steps)
        for i in range(steps):
            t0, t1 = i * dt, min(1.0, (i + 1) * dt)
            v0 = _v(x, t0)
            x = x + dt * v0 if i == steps - 1 else x + 0.5 * dt * (v0 + _v(x + dt * v0, t1))
        if taper_gamma > 0.0:
            x = x * taper
        cur_rms = x.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6)
        outs.append(x * torch.clamp(target_rms * 1.03 / cur_rms, max=1.0))

    if device.type == "cuda":
        torch.cuda.synchronize()
    return torch.cat(outs, dim=0), 1000.0 * (time.time() - t0_all) / float(N)
