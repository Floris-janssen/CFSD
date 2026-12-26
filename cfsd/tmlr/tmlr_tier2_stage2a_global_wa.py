"""Stage 2A: True Anchor-Control Global-WA-1792 (D=384, L=3, M=0 zero anchors, r_g=200, K_0=1792).

Isolates the EXACT causal effect of M=8 bounded 3D Gaussian spatial anchors by keeping:
  - Identical width D=384, depth L=3 non-residual SiLU, dual-band omega <= 11.5, sphere prior r0=0.45
  - Identical total QR frame rank per layer (r_g=200 vs 40 + 8*20 = 200)
  - Identical orthonormal weight-atom dictionary dimension (K_0=1,792 vs 512 + 8*160 = 1,792)
  - Identical 1,024-chair Phase 1 (12k steps) and EQUAL 1,200/1,200-step train/val Phase 2 fit
  - 512-D SVD (D_F=I & GN gamma=0.50), 60-ep GN Skip KL-VAE, 50k unconditional 1D DiT (p=0.00),
    3-seed N=256 (unit_cube_[-0.5,0.5], ddof=1), matched-pool TrainNN, and 8 uncurated PLYs.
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

from cfsd.io_utils import cleanup_gpu, get_device_and_amp, load_yaml_config, make_grad_scaler, safe_load, safe_torch_save
from cfsd.option_a.kt1_cifar10_2d import sample_heun_ode
from cfsd.option_a.kt2_3d_conceptual_and_vram import load_split_tensors
from cfsd.option_a.logger import peak_vram_gb, reset_vram, save_run_record
from cfsd.tmlr.metrics_unitcube import COORD_SCALE_TAG, pairwise_chamfer_unitcube, to_unit_cube
from cfsd.tmlr.tmlr1_full64_rep_and_vae import eval_all677_unitcube, load_all_val_gt_surf, set_seed, train_and_eval_uncond_vae_full
from cfsd.tmlr.tmlr2_full64_dit_reflow_edit import build_spectral_transform, train_uncond_dit
from cfsd.tmlr.tmlr_tier2_stage1a_warning import compute_fp32_rademacher_fisher, matched_pool_train_nn
from cfsd.tmlr.tmlr_tier2_stage1b_calibrations import eval_seeds_ddof1


class GlobalWA1792INR(nn.Module):
    """D=384, L=3, M=0 zero anchors, r_g=200 QR frames, K_0=1,792 orthonormal weight-atom dictionary."""
    def __init__(self, hidden_dim=384, num_hidden=3, r_in=32, r_g=200, k_global=1792,
                 omega_global=(2.0, 5.5), omega_local=(5.0, 11.5), r_prior=0.45):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_hidden = num_hidden
        self.r_in = r_in
        self.r_g = r_g
        self.code_dim = k_global
        self.r_prior = r_prior

        self.w_in = nn.Parameter(torch.empty(hidden_dim, 3).uniform_(-1.0 / 3.0, 1.0 / 3.0))
        self.b_in = nn.Parameter(torch.empty(hidden_dim).uniform_(-1.0 / 3.0, 1.0 / 3.0))
        half = hidden_dim // 2
        self.register_buffer("omega_vec", torch.cat([
            torch.linspace(omega_global[0], omega_global[1], half),
            torch.linspace(omega_local[0], omega_local[1], hidden_dim - half),
        ], dim=0))
        self.u_in_raw = nn.Parameter(torch.randn(hidden_dim, r_in) / math.sqrt(hidden_dim))

        self.w_bases = nn.ParameterList()
        self.b_bases = nn.ParameterList()
        self.u_raws = nn.ParameterList()
        self.v_raws = nn.ParameterList()
        for l in range(num_hidden):
            std_l = (0.035 * 256.0 / float(hidden_dim)) * (0.82 ** l)
            self.w_bases.append(nn.Parameter(torch.randn(hidden_dim, hidden_dim) * std_l))
            self.b_bases.append(nn.Parameter(torch.zeros(hidden_dim)))
            self.u_raws.append(nn.Parameter(torch.randn(hidden_dim, r_g) / math.sqrt(hidden_dim)))
            self.v_raws.append(nn.Parameter(torch.randn(hidden_dim, r_g) / math.sqrt(hidden_dim)))

        self.w_out_base = nn.Parameter(torch.randn(1, hidden_dim) * 0.01)
        self.b_out_base = nn.Parameter(torch.zeros(1))

        # Raw global linear core vector mapped orthogonally from K_0=1,792 atoms
        self.d_raw = r_in * 3 + r_in + num_hidden * r_g * r_g + num_hidden * r_g + hidden_dim + 1
        self.q_raw = nn.Parameter(torch.randn(self.d_raw, k_global) / math.sqrt(self.d_raw))
        self.frozen_bases = None
        self.frozen_q = None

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

    def get_q(self):
        if self.frozen_q is not None:
            return self.frozen_q
        Q, _ = torch.linalg.qr(self.q_raw, mode="reduced")
        return Q

    @torch.no_grad()
    def freeze_bases_(self):
        self.frozen_bases = self.get_ortho_bases()
        self.frozen_q = self.get_q()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, pts: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        U_in, Us, Vs = self.get_ortho_bases()
        Q = self.get_q()
        B, N, _ = pts.shape
        raw = torch.matmul(alpha, Q.T)
        ptr = 0
        R_in = raw[:, ptr:ptr + self.r_in * 3].view(B, self.r_in, 3); ptr += self.r_in * 3
        c_in = raw[:, ptr:ptr + self.r_in]; ptr += self.r_in
        Rg = raw[:, ptr:ptr + self.num_hidden * self.r_g * self.r_g].view(B, self.num_hidden, self.r_g, self.r_g); ptr += self.num_hidden * self.r_g * self.r_g
        cg = raw[:, ptr:ptr + self.num_hidden * self.r_g].view(B, self.num_hidden, self.r_g); ptr += self.num_hidden * self.r_g
        dw_out = raw[:, ptr:ptr + self.hidden_dim].view(B, 1, self.hidden_dim); ptr += self.hidden_dim
        db_out = raw[:, ptr:ptr + 1]

        y_in = F.linear(pts, self.w_in, self.b_in) + torch.matmul(
            0.20 * (torch.bmm(pts, R_in.transpose(1, 2)) + c_in.unsqueeze(1)), U_in.T
        )
        h = torch.sin(self.omega_vec * y_in)
        for l in range(self.num_hidden):
            base = F.linear(h, self.w_bases[l], self.b_bases[l])
            hv = torch.matmul(h, Vs[l])
            hr = torch.bmm(hv, Rg[:, l].transpose(1, 2)) + cg[:, l].unsqueeze(1)
            h = F.silu(base + torch.matmul(hr, Us[l].T))
        res = torch.bmm(h, (self.w_out_base.unsqueeze(0) + 0.10 * dw_out).transpose(1, 2)) + (
            self.b_out_base.view(1, 1, 1) + 0.10 * db_out.view(-1, 1, 1)
        )
        sphere = torch.sqrt((pts.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6) - self.r_prior
        return sphere + res.float()


def fit_global_wa_batch(model, gx, sx, ux, init_mean, cfg_p2, steps=1200, device="cuda", amp_dtype=torch.bfloat16):
    B = gx.shape[0]
    gt_d, sf_d, un_d = gx.to(device), sx.to(device), ux.to(device)
    th = init_mean.unsqueeze(0).expand(B, -1).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([th], lr=float(cfg_p2.get("lr", 2.5e-2)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-3)
    use_amp = (amp_dtype in (torch.float16, torch.bfloat16))
    scaler = make_grad_scaler(enabled=(amp_dtype == torch.float16))
    eps = 4e-3
    tet = torch.tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], device=device, dtype=torch.float32) * eps / math.sqrt(3.0)
    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        ig = torch.randint(0, gt_d.shape[1], (512,), device=device)
        is_ = torch.randint(0, sf_d.shape[1], (512,), device=device)
        iu = torch.randint(0, un_d.shape[1], (256,), device=device)
        pg, ps, ss, pu, su = gt_d[:, ig], sf_d[:, is_, :3], sf_d[:, is_, 3:], un_d[:, iu, :3], un_d[:, iu, 3:]
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            lz = model(pg, th).abs().mean()
            pr = model(ps, th)
            ds_ = pr - ss
            w = torch.where((ss < 0) & (ds_ > 0), 3.6, 1.0) * torch.where((ss < -0.002) & (pr > -0.004), 2.1, 1.0)
            ls = (ds_.abs() * w).mean()
            lu = F.l1_loss(model(pu, th), su)
            leik = 0.0
            if st % 2 == 0:
                pe = torch.cat([ps[:, :96], pu[:, :64]], dim=1)
                p4 = (pe.unsqueeze(2) + tet.view(1, 1, 4, 3)).reshape(B, -1, 3)
                s4 = model(p4, th).view(B, pe.shape[1], 4)
                gn = torch.stack([
                    (s4[..., 0] + s4[..., 1] - s4[..., 2] - s4[..., 3]) / (4.0 * eps / math.sqrt(3.0)),
                    (s4[..., 0] - s4[..., 1] + s4[..., 2] - s4[..., 3]) / (4.0 * eps / math.sqrt(3.0)),
                    (s4[..., 0] - s4[..., 1] - s4[..., 2] + s4[..., 3]) / (4.0 * eps / math.sqrt(3.0)),
                ], dim=-1).norm(dim=-1)
                leik = (gn - 1.0).abs().mean()
            lreg = float(cfg_p2.get("reg_weight", 2.1e-2)) * (th - init_mean.unsqueeze(0)).pow(2).mean()
            loss = 5.2 * lz + 2.5 * ls + lu + 0.44 * leik + lreg
        if not torch.isfinite(loss):
            break
        old_sc = scaler.get_scale() if scaler.is_enabled() else 1.0
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([th], 5.0)
        scaler.step(opt)
        scaler.update()
        if (not scaler.is_enabled()) or (scaler.get_scale() >= old_sc):
            sched.step()
    return th.detach().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--run_logs_dir", type=str, default=None)
    ap.add_argument("--config", type=str, default="configs/tmlr_uncond.yaml")
    ap.add_argument("--p1_steps", type=int, default=12000)
    ap.add_argument("--dit_steps", type=int, default=50000)
    args = ap.parse_args()

    set_seed(42)
    t_total = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    run_logs_dir = args.run_logs_dir or os.path.join(args.out_dir, "run_logs")
    device, amp_dtype, _, gpu_name = get_device_and_amp()
    cfg = load_yaml_config(args.config)
    print(f"=== STAGE 2A: GLOBAL-WA-1792 (M=0 ANCHOR CONTROL) | gpu={gpu_name} amp={amp_dtype} ===", flush=True)

    idx_d = json.load(open(os.path.join(args.data_dir, "dataset_index.json")))
    tr_gt, tr_sf, tr_un = load_split_tensors(idx_d, "train", max_n=1024)
    va_gt, va_sf = load_all_val_gt_surf(idx_d)
    va_un = torch.cat([safe_load(sh["shard_pt"])["unif"].float() for sh in idx_d["splits"]["val"]["shards"]], dim=0)

    model = GlobalWA1792INR().to(device)
    p1_p = os.path.join(args.out_dir, "phase1_global_wa1792.pt")
    reset_vram()
    if os.path.exists(p1_p):
        ck = safe_load(p1_p, map_location=device)
        model.load_state_dict(ck["state_dict"]); model.eval(); model.freeze_bases_()
        th_mean = ck["train_code_mean"].float().to(device)
    else:
        tb = nn.Parameter(torch.zeros(1024, 1792, device=device))
        opt = torch.optim.AdamW([
            {"params": [p for n, p in model.named_parameters() if "w_bases" in n], "lr": 1.5e-3, "weight_decay": 0.10},
            {"params": [p for n, p in model.named_parameters() if "w_bases" not in n and ("raw" in n)], "lr": 5.0e-3, "weight_decay": 0.0},
            {"params": [p for n, p in model.named_parameters() if "w_bases" not in n and ("raw" not in n)], "lr": 1.5e-3, "weight_decay": 1e-4},
            {"params": [tb], "lr": 1.0e-2, "weight_decay": 0.0},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.p1_steps, eta_min=1e-4)
        scaler = make_grad_scaler(enabled=(amp_dtype == torch.float16))
        gt_d, sf_d, un_d = tr_gt.to(device), tr_sf.to(device), tr_un.to(device)
        t0 = time.time()
        model.train()
        for st in range(1, args.p1_steps + 1):
            bi = torch.randint(0, 1024, (32,), device=device)
            ig = torch.randint(0, gt_d.shape[1], (512,), device=device)
            is_ = torch.randint(0, sf_d.shape[1], (512,), device=device)
            iu = torch.randint(0, un_d.shape[1], (256,), device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype in (torch.float16, torch.bfloat16))):
                lz = model(gt_d[bi][:, ig], tb[bi]).abs().mean()
                ds_ = model(sf_d[bi][:, is_, :3], tb[bi]) - sf_d[bi][:, is_, 3:]
                ls = (ds_.abs() * torch.where((sf_d[bi][:, is_, 3:] < 0) & (ds_ > 0), 2.8, 1.0)).mean()
                lu = F.l1_loss(model(un_d[bi][:, iu, :3], tb[bi]), un_d[bi][:, iu, 3:])
                loss = 3.5 * lz + 2.5 * ls + lu + 3e-4 * tb[bi].pow(2).mean()
            if not torch.isfinite(loss):
                print(f"[GlobalWA P1] EARLY STOP non-finite loss at {st}", flush=True); break
            old_sc = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            if (not scaler.is_enabled()) or (scaler.get_scale() >= old_sc):
                sched.step()
            if st % 3000 == 0 or st == args.p1_steps:
                print(f"  [GlobalWA-1792 P1] {st}/{args.p1_steps} | ZeroL1={lz.item():.5f} | {time.time() - t0:.1f}s", flush=True)
        model.eval(); model.freeze_bases_()
        th_mean = tb.detach().mean(0)
        safe_torch_save({"state_dict": model.state_dict(), "train_code_mean": th_mean.cpu()}, p1_p)
    p1_vram = peak_vram_gb()

    # Equal 1,200/1,200 Phase 2 fitting on 1,024 train + 677 val
    p2_p = os.path.join(args.out_dir, "p2_global_wa1792_tr1024_va677.pt")
    if os.path.exists(p2_p):
        d = safe_load(p2_p); tr_c, tr_f, va_c = d["tr_c"], d["tr_f"], d["va_c"]
    else:
        cfg_p2 = dict(cfg["phase2"])
        cl = []
        for s in range(0, 1024, 64):
            e = min(1024, s + 64)
            cl.append(fit_global_wa_batch(model, tr_gt[s:e], tr_sf[s:e], tr_un[s:e], th_mean, cfg_p2, steps=1200, device=device, amp_dtype=amp_dtype).half())
            print(f"  [GlobalWA P2 tr] {e}/1024", flush=True)
        tr_c = torch.cat(cl)
        tr_f = compute_fp32_rademacher_fisher(model, tr_c, tr_gt, tr_sf, k_probes=6, m_pts=512, batch_size=32, device=device, amp_dtype=amp_dtype)
        vl = []
        for s in range(0, va_gt.shape[0], 64):
            e = min(va_gt.shape[0], s + 64)
            vl.append(fit_global_wa_batch(model, va_gt[s:e], va_sf[s:e], va_un[s:e], th_mean, cfg_p2, steps=1200, device=device, amp_dtype=amp_dtype).half())
            print(f"  [GlobalWA P2 va] {e}/{va_gt.shape[0]}", flush=True)
        va_c = torch.cat(vl)
        safe_torch_save({"tr_c": tr_c, "tr_f": tr_f, "va_c": va_c}, p2_p)

    # Evaluate P2 + 512-D SVD (D_F=I & GN gamma=0.50) on all 677 val
    p2_res = eval_all677_unitcube(model, va_c.float(), va_gt, va_sf, "GlobalWA1792-P2-677", device, amp_dtype)
    cm, cs = tr_c.float().mean(0), tr_c.float().std(0).clamp_min(1e-5)
    tr_n, va_n = (tr_c.float() - cm) / cs, (va_c.float() - cm) / cs
    tr_fn = (tr_f.float() * (cs ** 2).unsqueeze(0)).clamp_min(1e-12)
    med = float(tr_fn.median().item())
    f_raw = (tr_fn / max(med, 1e-12)).mean(0).clamp(0.04, 100.0)
    svd_res = {}
    for nm, gm in [("unwt", 0.0), ("gn_g050", 0.50)]:
        df = torch.ones_like(f_raw) if gm == 0.0 else f_raw.pow(gm).clamp(0.2, 10.0).sqrt()
        w = df.unsqueeze(0)
        _, _, Vh = torch.linalg.svd((tr_n * w).to(device), full_matrices=False)
        V512 = Vh[:512].cpu()
        vp = ((va_n * w) @ V512.T) @ V512
        vv = round(100.0 * float((vp ** 2).sum()) / max(float(((va_n * w) ** 2).sum()), 1e-12), 2)
        mr = eval_all677_unitcube(model, (vp / w) * cs + cm, va_gt, va_sf, f"GlobalWA1792-SVD-{nm}", device, amp_dtype)
        mr["val_var_512_pct"] = vv
        svd_res[nm] = mr

    # 60-ep GN Skip KL-VAE + 50k DiT (p=0.00)
    p2_ds = {
        "code_mean": cm, "code_std": cs, "train_codes": tr_c, "val_codes": va_c,
        "train_fisher": (tr_fn / max(med, 1e-12)).pow(0.5).clamp(0.2, 10.0).half(),
        "val_fisher": torch.ones(va_c.shape[0], 1792).half(),
    }
    cfg_p3 = dict(cfg["phase3"]); cfg_p3["latent_tokens"] = 32; cfg_p3["latent_ch"] = 16
    vae_dir = os.path.join(args.out_dir, "vae_global_wa1792")
    vae_res = train_and_eval_uncond_vae_full(model, p2_ds, cfg_p3, va_gt, va_sf, vae_dir, use_gn=True, use_3d_distill=True, whiten_p=0.50, epochs=60, device=device, amp_dtype=amp_dtype)

    from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
    vae = SVDSkipFisherKLVAE(1792, 32, 16, 768, True, -7.0, 512, torch.zeros(512, 1792), torch.zeros(1792, 512)).to(device)
    vae.load_state_dict(safe_load(os.path.join(vae_dir, "best.pt"), map_location=device)["model_state_dict"]); vae.eval()
    with torch.no_grad():
        tr_z = torch.cat([vae.encode(tr_n[s:s + 256].to(device))[0].cpu() for s in range(0, 1024, 256)])
    spec = build_spectral_transform(tr_z, gn_weights=None, whiten_p=0.0, device=device)
    ema, dw, dv = train_uncond_dit(spec["Z_norm"], spec["w_energy"], os.path.join(args.out_dir, "dit_global_wa1792_50k.pt"), "GlobalWA1792-50k", steps=args.dit_steps, device=device, amp_dtype=amp_dtype)
    cm_d, cs_d = cm.to(device), cs.to(device)
    rng = np.random.default_rng(2026)
    gt_ref_256_uc = np.stack([to_unit_cube(va_gt[16 + i].numpy()[rng.choice(va_gt.shape[1], 2048, replace=False)]) for i in range(256)], 0).astype(np.float32)
    va_other_uc = np.stack([to_unit_cube(va_gt[272 + i].numpy()[rng.choice(va_gt.shape[1], 2048, replace=False)]) for i in range(256)], 0).astype(np.float32)
    tr_gt_uc = np.stack([to_unit_cube(tr_gt[i].numpy()[rng.choice(tr_gt.shape[1], 2048, replace=False)]) for i in range(1024)], 0).astype(np.float32)
    M_rr = pairwise_chamfer_unitcube(gt_ref_256_uc, gt_ref_256_uc, device=device)
    gen, pcs_s101 = eval_seeds_ddof1(lambda m, z0: sample_heun_ode(m, z0, steps=30, amp_dtype=amp_dtype), ema, spec, lambda z: vae.decode(z) * cs_d + cm_d, model, gt_ref_256_uc, M_rr, (101, 202, 303), "GlobalWA1792-50k", os.path.join(args.out_dir, "meshes_global_wa1792"), device, amp_dtype)
    nn_m = matched_pool_train_nn(pcs_s101, tr_gt_uc, va_other_uc, n_draws=20, device=device)

    metrics = {
        "coord_scale": COORD_SCALE_TAG, "p1_vram_gb": p1_vram, "dit_vram_gb": dv,
        "phase2_677": p2_res, "svd512_677": svd_res, "vae_60ep_677": vae_res,
        "gen_3seed256_ddof1": gen, "nn_audit": nn_m,
    }
    save_run_record(run_logs_dir, "TMLR_TIER2", "stage2a_global_wa1792", metrics, " ".join(sys.argv), time.time() - t_total, "shapenetsdf_chair_n1024_val677_unitcube", 677)
    print("\n================ STAGE 2A COMPLETE ================", flush=True)


if __name__ == "__main__":
    main()
