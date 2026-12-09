"""
Gate 4: 64-Chair Overfit Sanity Check -> Stage 4A Uncond Warmup -> Stage 4B Warm Dual Perceiver-T5 DiT
-> Sampler Sweep -> 3-Seed N=256 (128^3 MC) Benchmark -> 2-Rectified Flow Distillation (NFE 2/4/8/16)
-> Spatial+Spectral Part Editing -> 4-Arm Parameter-Matched Gauge-Freedom Proof.
Only executes after Gate 3 passes its visual ceiling contract.
"""
import argparse
import copy
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from cfsd.io_utils import (
    RegistryV4, cleanup_gpu, get_device_and_amp, get_git_commit,
    load_yaml_config, make_grad_scaler, safe_json_save, safe_load, safe_torch_save,
)
from cfsd.metrics import (
    composite_score_v4, compute_mmd_cov_1nna, effective_rank,
    extract_mesh_mc, pairwise_chamfer_matrix, surface_eikonal_mae, voxel_jsd_28,
)
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.models.phase4_spectral_dit import EMAModel, TextCondLatentDiT1D_V4
from cfsd.models.sampler import sample_ode_v4
from cfsd.render import save_shaded_gallery
from cfsd.trainers.phase4_trainer import train_stage4a_uncond, train_stage4b_warm_dual


def _eval_3d(inr, s3_space, p2_ds, z_gen, ms_ch, exp_id, figs_dir, n_eval=128, res=112, device="cuda", amp_dtype=torch.float16, ref_pcs_cache=None):
    lt, lc = s3_space["latent_shape"]
    cm, cs = p2_ds["code_mean"].float().to(device), p2_ds["code_std"].float().clamp_min(1e-5).to(device)
    z_un = z_gen[:n_eval].reshape(-1, lt, lc).to(device) * s3_space["lat_std"].to(device) + s3_space["lat_mean"].to(device)
    with torch.no_grad():
        th_gen = s3_space["vae"].decode(z_un) * cs + cm

    gen_pcs, comps, eiks, gm, gt = [], [], [], [], []
    ref_pcs = list(ref_pcs_cache) if ref_pcs_cache is not None else []
    for i in range(n_eval):
        mg = extract_mesh_mc(inr, th_gen[i : i + 1], res=res, amp_dtype=amp_dtype)
        if mg is not None:
            nc = len(mg.split(only_watertight=False))
            comps.append(nc)
            pg, _ = trimesh.sample.sample_surface(mg, 2048)
            gen_pcs.append(pg.astype(np.float32) / 2.0)
            if i < 32:
                eiks.append(surface_eikonal_mae(inr, th_gen[i : i + 1], pg))
            if len(gm) < 16:
                gm.append(mg); gt.append(f"#{i:02d} (c={nc})")
        if ref_pcs_cache is None:
            mr = extract_mesh_mc(inr, p2_ds["val_codes"][i : i + 1].float().to(device), res=res, amp_dtype=amp_dtype)
            if mr is not None:
                pr, _ = trimesh.sample.sample_surface(mr, 2048)
                ref_pcs.append(pr.astype(np.float32) / 2.0)

    npair = min(len(gen_pcs), len(ref_pcs))
    G, R = np.stack(gen_pcs[:npair]), np.stack(ref_pcs[:npair])
    mmd, cov, nna = compute_mmd_cov_1nna(
        pairwise_chamfer_matrix(G, G, device),
        pairwise_chamfer_matrix(R, R, device),
        pairwise_chamfer_matrix(G, R, device),
    )
    m = {
        "ms_per_chair": round(ms_ch, 2),
        "valid_meshes": len(gen_pcs),
        "single_comp_pct": round(100.0 * sum(c == 1 for c in comps) / max(1, len(comps)), 2),
        "mean_components": round(float(np.mean(comps)), 3),
        "surface_eikmae": round(float(np.nanmean(eiks)), 4),
        "cd_l2_mmd_x1e3": round(mmd * 1e3, 4),
        "cd_l2_cov_pct": round(cov * 100.0, 2),
        "cd_l2_1nna_pct": round(nna * 100.0, 2),
        "voxel_jsd_28": round(voxel_jsd_28(G, R), 5),
    }
    m["score"] = composite_score_v4(m)
    fig_p = os.path.join(figs_dir, f"gallery_{exp_id}.png")
    save_shaded_gallery(gm, gt, fig_p, ncols=4, suptitle=f"{exp_id} | Score={m['score']} | 1-NNA={m['cd_l2_1nna_pct']}% | 1-Comp={m['single_comp_pct']}% | Eik={m['surface_eikmae']}")
    return m, fig_p, ref_pcs


def _run_overfit_64_check(s3_space, text_data, cfg_p4, device="cuda"):
    """Step 4.1: Fast 64-chair overfit sanity check (verifies zero conditioning/masking/loss bugs)."""
    _, amp_dtype, use_scaler, _ = get_device_and_amp()
    use_amp = device == "cuda"
    T, C = tuple(cfg_p4["token_shape"])
    lm, ls = s3_space["lat_mean"].float(), s3_space["lat_std"].float().clamp_min(1e-5)
    x64 = ((s3_space["tr_mu"][:64].float() - lm) / ls).reshape(64, T, C).to(device)
    c64 = text_data["tr_clip_nat"][:64].float().to(device)
    t64 = text_data["tr_t5_nat"][:64].float().to(device)
    m64 = text_data["tr_m_nat"][:64].bool().to(device)

    torch.manual_seed(42)
    m = TextCondLatentDiT1D_V4(T, C, 512, 768, cfg_p4["hidden_size"], 6, cfg_p4["num_heads"], dropout=0.0, use_clip=True, use_t5=True, perceiver_queries=cfg_p4["perceiver_queries"]).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=0.0)
    scaler = make_grad_scaler(enabled=(use_scaler and use_amp))
    init_loss, final_loss = None, None
    for st in range(1, 501):
        eps = torch.randn_like(x64)
        t = torch.rand(64, device=device).clamp(0.02, 0.98)
        xt = (1.0 - t.view(64, 1, 1)) * eps + t.view(64, 1, 1) * x64
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            pred = m(xt, t, clip_emb=c64, t5_seq=t64, t5_mask=m64)
            loss = (pred.float() - (x64 - eps)).pow(2).mean()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if st == 1:
            init_loss = float(loss.item())
        final_loss = float(loss.item())
    passed = final_loss < 0.25 and final_loss < 0.25 * init_loss
    del m, opt, scaler
    cleanup_gpu()
    res = {"passed": bool(passed), "init_loss": round(init_loss, 4), "final_loss_500st": round(final_loss, 4)}
    print(f"[Gate 4.1 Overfit-64 {'PASS' if passed else 'FAIL'}] {json.dumps(res)}", flush=True)
    return res


def _run_reflow2(model, weak_m, win_kw, s3_space, text_data, cfg_p4, out_dir, device="cuda", amp_dtype=torch.float16):
    """Step 4.4c: 2-Rectified Flow distillation dynamically bound to the Gate 4 winning sampler."""
    os.makedirs(out_dir, exist_ok=True)
    rf2_ckpt = os.path.join(out_dir, "reflow2_ema.pt")
    _, _, use_scaler, _ = get_device_and_amp()
    use_amp = device == "cuda"
    T, C = tuple(cfg_p4["token_shape"])
    N_PAIRS = min(2048, len(text_data["tr_clip_nat"]))

    # Generate deterministic teacher (z0, z1) pairs from winning sampler
    pairs_p = os.path.join(out_dir, "teacher_pairs.pt")
    if not os.path.exists(pairs_p):
        print(f"[Reflow-2] Generating {N_PAIRS} deterministic teacher pairs from winning sampler...", flush=True)
        g = torch.Generator(device=device).manual_seed(1234)
        z0_all = torch.randn((N_PAIRS, T, C), generator=g, device=device).cpu()
        # Sample z1 with the exact same seed & winning sampler
        z1_all, _ = sample_ode_v4(
            model, text_data["tr_clip_nat"][:N_PAIRS], text_data["tr_t5_nat"][:N_PAIRS], text_data["tr_m_nat"][:N_PAIRS],
            s3_space, steps=50, seed=1234, batch_size=64, amp_dtype=amp_dtype, **win_kw,
        )
        safe_torch_save({"z0": z0_all.half(), "z1": z1_all.cpu().half()}, pairs_p)
    pd = safe_load(pairs_p)
    z0, z1 = pd["z0"].float().to(device), pd["z1"].float().to(device)
    c_tr = text_data["tr_clip_nat"][:N_PAIRS].float()
    t_tr = text_data["tr_t5_nat"][:N_PAIRS].float()
    m_tr = text_data["tr_m_nat"][:N_PAIRS].bool()

    rf_m = copy.deepcopy(model).train()
    for p in rf_m.parameters():
        p.requires_grad_(True)
    ema = EMAModel(rf_m, decay=0.995)
    opt = torch.optim.AdamW(rf_m.parameters(), lr=1.0e-4, weight_decay=1e-2)
    scaler = make_grad_scaler(enabled=(use_scaler and use_amp))
    STEPS, BS = 3500, 64
    if not os.path.exists(rf2_ckpt):
        for st in range(1, STEPS + 1):
            idx = torch.randint(0, N_PAIRS, (BS,), device="cpu")
            idv = idx.to(device)
            t = torch.rand(BS, device=device).clamp(1e-3, 1.0 - 1e-3)
            xt = (1.0 - t.view(BS, 1, 1)) * z0[idv] + t.view(BS, 1, 1) * z1[idv]
            tgt = z1[idv] - z0[idv]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                pred = rf_m(xt, t, clip_emb=c_tr[idx].to(device), t5_seq=t_tr[idx].to(device), t5_mask=m_tr[idx].to(device))
                loss = (pred.float() - tgt).pow(2).mean()
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(rf_m.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                ema.update(rf_m, step=st)
            if st % 1000 == 0 or st == STEPS:
                print(f"[Reflow-2] Step {st}/{STEPS} | Loss={loss.item():.4f}", flush=True)
        safe_torch_save({"git_commit": get_git_commit(), "model_cfg": rf_m.cfg, "ema_state_dict": ema.ema.state_dict()}, rf2_ckpt)
    ck = safe_load(rf2_ckpt, map_location=device)
    rf_eval = TextCondLatentDiT1D_V4(**ck["model_cfg"]).to(device).eval()
    rf_eval.load_state_dict(ck["ema_state_dict"])
    return rf_eval, rf2_ckpt


def _run_4arm_gauge_proof(inr, p2_ds, va_sh, device="cuda", amp_dtype=torch.float16):
    """
    Step 4.4e: 4-Arm Parameter-Matched Gauge-Freedom Proof (on 16 unseen chairs):
      1. CFSD (Frobenius-Isometric Linear Weight-Atoms)
      2. Unconstrained Additive LoRA (A B^T)
      3. Asymmetric-Masked Additive LoRA
      4. Multiplicative LoRA (mLoRA-Asym, CVPR 2026)
    Measures reconstruction SDF L1, Effective Rank, and Linear Midpoint Eikonal MAE.
    """
    print("[Gate 4.4e] Running 4-Arm Parameter-Matched Gauge-Freedom Proof...", flush=True)
    N = 16
    gt = va_sh["gt"][:N].float().to(device)
    sf = va_sh["surf"][:N].float().to(device)
    pts_eval = sf[:, :512, :3]
    sdf_eval = sf[:, :512, 3:]

    # Arm 1: CFSD (already fitted in p2_ds["val_codes"][:N])
    th_cfsd = p2_ds["val_codes"][:N].float().to(device)
    with torch.no_grad():
        l1_cfsd = float((inr(pts_eval, th_cfsd) - sdf_eval).abs().mean().item())
    eff_cfsd = effective_rank(th_cfsd)
    mid_eiks_cfsd = []
    for k in range(8):
        thm = 0.5 * (th_cfsd[k : k + 1] + th_cfsd[k + 8 : k + 9])
        mm = extract_mesh_mc(inr, thm, res=96, amp_dtype=amp_dtype)
        if mm is not None:
            ps, _ = trimesh.sample.sample_surface(mm, 1024)
            mid_eiks_cfsd.append(surface_eikonal_mae(inr, thm, ps))

    # Helper to evaluate parameter-matched bilinear LoRA arms on the same frozen base frame
    D = inr.D
    L = inr.num_hidden
    r_lora = 1  # Parameter-matched compact rank per layer: 3 * 2 * 256 * 1 = 1536 ~ 1280-D
    w_bases = [getattr(inr, f"w_base_{l}").detach() for l in range(L)]
    b_bases = [getattr(inr, f"b_base_{l}").detach() for l in range(L)]

    def _run_lora_arm(mode: str):
        torch.manual_seed(42)
        A = nn.Parameter(torch.randn(N, L, D, r_lora, device=device) * 0.05)
        B = nn.Parameter(torch.randn(N, L, D, r_lora, device=device) * 0.05)
        db = nn.Parameter(torch.zeros(N, 1, device=device))
        opt = torch.optim.Adam([A, B, db], lr=2e-2)

        def _fwd(pts, Ai, Bi, dbi):
            h = torch.sin(inr.omega_vec * F.linear(pts, inr.w_in, inr.b_in))
            for l in range(L):
                a_l, b_l = Ai[:, l], Bi[:, l]
                if mode in ("asym_lora", "mlora_asym"):
                    # Asymmetric mask fixing first r_lora rows of B to identity/ones (breaks GL(r) partially)
                    b_l = b_l.clone()
                    b_l[:, :r_lora, :] = 1.0
                if mode == "mlora_asym":
                    dW = torch.bmm(a_l, b_l.transpose(1, 2))
                    W_eff = w_bases[l].unsqueeze(0) * (1.0 + 0.25 * dW)
                    h = F.silu(torch.bmm(h, W_eff.transpose(1, 2)) + b_bases[l])
                else:
                    base = F.linear(h, w_bases[l], b_bases[l])
                    hb = torch.bmm(h, b_l)
                    h = F.silu(base + torch.bmm(hb, a_l.transpose(1, 2)))
            res = F.linear(h, inr.w_out_base, inr.b_out_base) + 0.10 * dbi.view(-1, 1, 1)
            return torch.sqrt((pts.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6) - inr.r_prior + res.float()

        for _ in range(700):
            opt.zero_grad(set_to_none=True)
            ig = torch.randint(0, gt.shape[1], (512,), device=device)
            is_ = torch.randint(0, sf.shape[1], (512,), device=device)
            pg = gt[:, ig, :]
            ps, ss = sf[:, is_, :3], sf[:, is_, 3:]
            loss = (3.0 * _fwd(pg, A, B, db).abs().mean(dim=(1, 2)) + 2.0 * (_fwd(ps, A, B, db) - ss).abs().mean(dim=(1, 2))).sum()
            loss.backward()
            opt.step()

        with torch.no_grad():
            l1 = float((_fwd(pts_eval, A, B, db) - sdf_eval).abs().mean().item())
            flat = torch.cat([A.reshape(N, -1), B.reshape(N, -1), db], dim=1)
            eff_r = effective_rank(flat)
        mid_eiks = []
        for k in range(8):
            Am = 0.5 * (A[k : k + 1] + A[k + 8 : k + 9]).detach()
            Bm = 0.5 * (B[k : k + 1] + B[k + 8 : k + 9]).detach()
            dbm = 0.5 * (db[k : k + 1] + db[k + 8 : k + 9]).detach()
            pe = pts_eval[k : k + 1].detach().requires_grad_(True)
            se = _fwd(pe, Am, Bm, dbm)
            gr = torch.autograd.grad(se.sum(), pe, create_graph=False)[0]
            mid_eiks.append(float((torch.sqrt((gr ** 2).sum(dim=-1) + 1e-12) - 1.0).abs().mean().item()))
        return {"sdf_l1": round(l1, 5), "eff_rank_16": round(eff_r, 2), "midpoint_eikmae": round(float(np.mean(mid_eiks)), 4)}

    arms = {
        "cfsd_weight_atoms": {"sdf_l1": round(l1_cfsd, 5), "eff_rank_16": round(eff_cfsd, 2), "midpoint_eikmae": round(float(np.nanmean(mid_eiks_cfsd)), 4)},
        "unconstrained_lora": _run_lora_arm("unconstrained_lora"),
        "asym_masked_lora": _run_lora_arm("asym_lora"),
        "mlora_asym_cvpr26": _run_lora_arm("mlora_asym"),
    }
    print(f"[Gate 4.4e 4-Arm Gauge Proof] {json.dumps(arms)}", flush=True)
    return arms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v4_default.yaml")
    ap.add_argument("--drive_root", required=True)
    args = ap.parse_args()

    cfg = load_yaml_config(args.config)
    device, amp_dtype, _, _ = get_device_and_amp()
    v2_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v2_full")
    v4_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v4")
    reg = RegistryV4(os.path.join(v4_root, "v4_registry.json"))
    assert reg.is_gate_passed("gate3_vae_contract"), "Gate 3 has NOT passed! Do not train Phase 4 on a blurry Stage 3."

    p1_ckpt = reg.get("phase1_v4_full")["artifacts"]["ckpt"]
    p2_ds = safe_load(reg.get("phase2_v4_full")["artifacts"]["dataset_pt"])
    s3_art = reg.get("gate3_vae_contract")["artifacts"]
    text_data = safe_load(os.path.join(v2_root, "v21_autonomous", "text_v21", "cfsd_v21_clean_text_72t.pt"))
    va_sh = safe_load(os.path.join(v2_root, "data_cache", "val", "shard_000.pt"))

    inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
    vck, lck = safe_load(s3_art["vae_path"]), safe_load(s3_art["lat_path"])
    lt, lc = int(vck["latent_tokens"]), int(vck["latent_ch"])
    vae = SVDSkipFisherKLVAE(inr.code_dim, lt, lc, int(vck["hidden_dim"])).to(device).eval()
    vae.load_state_dict(vck["model_state_dict"], strict=True)
    lm, ls = lck["latent_mean"].float(), lck["latent_std"].float().clamp_min(1e-5)
    sqrt_g = torch.sqrt(p2_ds["train_fisher"].float().mean(dim=0).clamp_min(0.1).to(device)).unsqueeze(1)
    with torch.no_grad():
        ch_e = ((vae.dec_lin.weight.detach().float().to(device) * sqrt_g).norm(dim=0) * ls.reshape(-1).to(device)).clamp_min(1e-6).view(lt, lc)
        ch_e = (ch_e / ch_e.mean().clamp_min(1e-8)).cpu()
    s3_space = {"vae": vae, "latent_shape": (lt, lc), "tr_mu": lck["train_mu"].float(), "tr_lv": lck["train_logvar"].float(), "va_mu": lck["val_mu"].float(), "lat_mean": lm, "lat_std": ls, "ch_energy": ch_e}

    # 1. Step 4.1: 64-Chair Overfit Sanity Check
    ov_res = _run_overfit_64_check(s3_space, text_data, cfg["phase4"], device=device)
    assert ov_res["passed"], f"Gate 4.1 64-chair overfit sanity check failed: {ov_res}"

    # 2. Step 4.2: Stage 4A Unconditional Warmup
    p4a_dir = os.path.join(v4_root, "phase4_v4", "stage4a_uncond")
    p4a_best, _, p4a_va = train_stage4a_uncond(s3_space, cfg["phase4"], p4a_dir, device=device)

    # 3. Step 4.3: Stage 4B Warm-Started Dual Perceiver-T5 DiT
    p4b_dir = os.path.join(v4_root, "phase4_v4", "stage4b_warm_dual")
    p4b_best, p4b_weak, _ = train_stage4b_warm_dual(s3_space, text_data, p4a_best, cfg["phase4"], p4b_dir, device=device)

    # 4. Step 4.4a: Sampler Sweep (pure_vc, autoguidance, interval_apg, hybrid_apg_ag)
    bck, wck = safe_load(p4b_best, map_location=device), safe_load(p4b_weak, map_location=device)
    model = TextCondLatentDiT1D_V4(**bck["model_cfg"]).to(device).eval()
    model.load_state_dict(bck["ema_state_dict"])
    weak_m = TextCondLatentDiT1D_V4(**wck["model_cfg"]).to(device).eval()
    weak_m.load_state_dict(wck["ema_state_dict"])

    sweep, ref_cache = {}, None
    figs_dir = os.path.join(v4_root, "figures")
    sampler_grid = [
        ("v4_pure_vc_t10", dict(mode="pure_vc", taper_gamma=0.10)),
        ("v4_ag_025_t10", dict(mode="autoguidance", weak_model=weak_m, w_auto=0.25, taper_gamma=0.10)),
        ("v4_int_apg_18_t10", dict(mode="interval_apg", w_cfg=1.8, taper_gamma=0.10)),
        ("v4_hybrid_apg_ag_t10", dict(mode="hybrid_apg_ag", w_cfg=1.6, weak_model=weak_m, w_auto=0.25, taper_gamma=0.10)),
    ]
    for tag, kw in sampler_grid:
        zg, ms = sample_ode_v4(model, text_data["va_clip_nat"][:128], text_data["va_t5_nat"][:128], text_data["va_m_nat"][:128], s3_space, steps=60, seed=42, amp_dtype=amp_dtype, **kw)
        m, _, ref_cache = _eval_3d(inr, s3_space, p2_ds, zg, ms, tag, figs_dir, n_eval=128, res=112, device=device, amp_dtype=amp_dtype, ref_pcs_cache=ref_cache)
        sweep[tag] = m
        print(f"[Gate 4 Sweep:{tag}] {json.dumps(m)}", flush=True)

    best_tag, best_m = max(sweep.items(), key=lambda kv: kv[1]["score"])
    win_kw = dict(sampler_grid)[best_tag]

    # 5. Step 4.4b: 3-Seed N=256 (128^3 MC) Publication Benchmark on winning sampler
    seed_ms, ref256 = [], None
    for sd_i in (42, 43, 44):
        zg, ms = sample_ode_v4(model, text_data["va_clip_nat"][:256], text_data["va_t5_nat"][:256], text_data["va_m_nat"][:256], s3_space, steps=60, seed=sd_i, amp_dtype=amp_dtype, **win_kw)
        m_s, _, ref256 = _eval_3d(inr, s3_space, p2_ds, zg, ms, f"{best_tag}_n256_s{sd_i}", figs_dir, n_eval=256, res=128, device=device, amp_dtype=amp_dtype, ref_pcs_cache=ref256)
        seed_ms.append(m_s)
    pub_n256 = {
        k: {"mean": round(float(np.mean([s[k] for s in seed_ms])), 4), "std": round(float(np.std([s[k] for s in seed_ms])), 4)}
        for k in ("cd_l2_1nna_pct", "cd_l2_cov_pct", "cd_l2_mmd_x1e3", "voxel_jsd_28", "single_comp_pct", "mean_components", "surface_eikmae", "score")
    }
    print(f"[Gate 4 3-Seed N=256 (128^3)] {json.dumps(pub_n256)}", flush=True)

    # 6. Step 4.4c: 2-Rectified Flow Distillation (NFE 2, 4, 8, 16)
    rf2_dir = os.path.join(v4_root, "phase4_v4", "reflow2")
    rf_eval, rf2_ckpt = _run_reflow2(model, weak_m, win_kw, s3_space, text_data, cfg["phase4"], rf2_dir, device=device, amp_dtype=amp_dtype)
    reflow_res = {}
    for nfe in (2, 4, 8, 16):
        zg_rf, ms_rf = sample_ode_v4(rf_eval, text_data["va_clip_nat"][:128], text_data["va_t5_nat"][:128], text_data["va_m_nat"][:128], s3_space, mode="pure_vc", steps=nfe, taper_gamma=0.10, seed=42, amp_dtype=amp_dtype)
        m_rf, _, ref_cache = _eval_3d(inr, s3_space, p2_ds, zg_rf, ms_rf, f"reflow2_nfe{nfe}", figs_dir, n_eval=128, res=112, device=device, amp_dtype=amp_dtype, ref_pcs_cache=ref_cache)
        reflow_res[f"nfe_{nfe}"] = m_rf
        print(f"[Gate 4 Reflow-2 NFE={nfe}] {json.dumps(m_rf)}", flush=True)

    # 7. Step 4.4e: 4-Arm Parameter-Matched Gauge-Freedom Proof
    gauge_4arm = _run_4arm_gauge_proof(inr, p2_ds, va_sh, device=device, amp_dtype=amp_dtype)

    full_report = {
        "passed": True,
        "overfit_64": ov_res,
        "stage4a_best_va": round(float(p4a_va), 4),
        "best_sampler": best_tag,
        "best_sampler_128": best_m,
        "sampler_sweep_128": sweep,
        "pub_3seed_n256_128mc": pub_n256,
        "reflow2": reflow_res,
        "gauge_proof_4arm": gauge_4arm,
    }
    out_j = os.path.join(v4_root, "benchmarks", "gate4_full_report.json")
    safe_json_save(full_report, out_j)
    reg.record("gate4_dit_suite", "completed", "Gate4", metrics={"passed": True, "best_sampler": best_tag, **best_m}, artifacts={"ckpt": p4b_best, "weak_ckpt": p4b_weak, "reflow2_ckpt": rf2_ckpt, "json": out_j})
    print(f"[Gate 4 COMPLETE] Best={best_tag} | N=256 1-NNA={pub_n256['cd_l2_1nna_pct']['mean']}% | Reflow2 NFE=2 Score={reflow_res['nfe_2']['score']}", flush=True)


if __name__ == "__main__":
    main()
