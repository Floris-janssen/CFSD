"""
Master Self-Contained Rebuttal Execution Orchestrator (Zero Google Drive Dependency).

Runs Stage 0 (CFSD v4 Reference on unified split) -> W1 (Full-split eval, Fisher vs Plain SVD,
matched 3-seed N=256 Reflow-2 vs TRUE GT, honest E2E latency) -> W2 (No-Fisher, No-CLIP,
Direct 512-D Weight-Atoms + Direct 512-D DiT, DiT energy & conditioning ablations) ->
W3 (Unconfounded matched-rank & matched-anchor 4-arm gauge proof: From-Scratch W3-A +
1,024-chair Pretrained Localized Bilinear LoRA W3-B) -> W4 (4 Real External Baselines:
Spatial Functa, mLoRA-Asym, HyperDiffusion, Explicit 3D Triplane Autoencoder + 6-column
side-by-side real visual comparison + 10-view multi-angle audit sheets) -> W5 (Spatial Swap
30-step seam polish, Hero-48 audit, and End-to-End Airplanes Stage 3 + DiT generation).

Every stage checkpoints to /content/work/rebuttal_v5/ so any step can be resumed cleanly,
and copies all final JSON reports & PNG galleries to /content/work/rebuttal_bundle/ for
one-shot download via `colab download`.
"""
import argparse
import copy
import json
import math
import os
import shutil
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from skimage import measure

from cfsd.io_utils import cleanup_gpu, get_device_and_amp, get_git_commit, load_yaml_config, make_grad_scaler, safe_json_save, safe_load, safe_torch_save
from cfsd.metrics import cd_f1_pair, compute_mmd_cov_1nna, effective_rank, extract_mesh_mc, pairwise_chamfer_matrix, surface_eikonal_mae, voxel_jsd_28
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4, LocalizedCanonicalINR_V4
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.models.phase4_spectral_dit import EMAModel, TextCondLatentDiT1D_V4
from cfsd.models.sampler import sample_ode_v4
from cfsd.render import save_shaded_gallery
from cfsd.trainers.phase1_trainer import train_phase1_v4
from cfsd.trainers.phase2_fitter import fit_batch_cores_and_fp32_fisher
from cfsd.trainers.phase3_trainer import train_phase3_v4
from cfsd.trainers.phase4_trainer import train_stage4a_uncond, train_stage4b_warm_dual

from cfsd.gates.gate4_dit_suite import _run_hero48_clip_audit
from cfsd.rebuttal.multiview_render import save_10view_audit_sheet, save_method_comparison_grid
from cfsd.rebuttal.w1_full_eval_and_latency import _eval_codes_all677, extract_mesh_narrowband
from cfsd.rebuttal.w2_pillar23_ablations import _eval_stage3_variant, _train_stage4b_clip_only
from cfsd.rebuttal.w3_unconfounded_gauge_proof import _eval_arm_meshes_and_midpoints, run_w3a_from_scratch_matched
from cfsd.rebuttal.w4_external_baselines import evaluate_3seed_n256_vs_gt, run_w4_baselines, train_and_sample_matched_dit
from cfsd.rebuttal.w5_visual_and_multicat import run_w5_1_spatial_seam_polish, run_w5_2_airplanes_e2e_generation


def _load_split_tensors(idx_d, split_name, max_n=None, offset=0):
    gts, sfs, uns = [], [], []
    for sh in idx_d["splits"][split_name]["shards"]:
        d = safe_load(sh["shard_pt"])
        gts.append(d["gt"]); sfs.append(d["surf"]); uns.append(d["unif"])
    gt = torch.cat(gts, dim=0)
    sf = torch.cat(sfs, dim=0)
    un = torch.cat(uns, dim=0)
    if max_n is not None:
        return gt[offset : offset + max_n], sf[offset : offset + max_n], un[offset : offset + max_n]
    return gt[offset:], sf[offset:], un[offset:]


def _build_p2_dataset(inr, p1_ck, tr_gt, tr_sf, tr_un, te_gt, te_sf, te_un, cfg_p2, out_pt, batch_chairs=128, steps=1500, device="cuda"):
    if os.path.exists(out_pt):
        print(f"[P2] Reusing cached {out_pt}", flush=True)
        return safe_load(out_pt)
    init_mean = p1_ck["train_code_mean"].float().to(device)
    cfg_run = copy.deepcopy(cfg_p2)
    cfg_run["steps"] = steps
    t0 = time.time()

    def _fit_all(gt, sf, un, label):
        cs_l, fs_l = [], []
        for i in range(0, len(gt), batch_chairs):
            tb, fb, zl, sl, el = fit_batch_cores_and_fp32_fisher(
                inr, gt[i : i + batch_chairs], sf[i : i + batch_chairs], un[i : i + batch_chairs],
                init_mean, cfg_run, compute_fisher=True,
            )
            cs_l.append(tb.half()); fs_l.append(fb.float())
            print(f"  [P2 {label}] {min(i+batch_chairs, len(gt))}/{len(gt)} | ZeroL1={zl.mean():.5f} Eik={el.mean():.4f} ({(time.time()-t0)/60:.1f}m)", flush=True)
        return torch.cat(cs_l).float(), torch.cat(fs_l).float()

    tr_c, tr_f = _fit_all(tr_gt, tr_sf, tr_un, "train")
    te_c, te_f = _fit_all(te_gt, te_sf, te_un, "test")

    cm = tr_c.mean(dim=0, keepdim=True)
    cs = tr_c.std(dim=0, keepdim=True).clamp_min(1e-5)
    f_tr_n = tr_f * (cs ** 2)
    f_te_n = te_f * (cs ** 2)
    med = float(torch.median(f_tr_n).clamp_min(1e-12).item())
    f_tr_t = (f_tr_n / med).pow(0.5).clamp(0.2, 10.0)
    f_te_t = (f_te_n / med).pow(0.5).clamp(0.2, 10.0)

    pack = {
        "train_codes": tr_c.half(), "val_codes": te_c.half(),
        "train_fisher": f_tr_t.float(), "val_fisher": f_te_t.float(),
        "code_mean": cm.float(), "code_std": cs.float(),
        "model_config": p1_ck["model_config"],
    }
    safe_torch_save(pack, out_pt)
    return pack


def _run_w3b_pretrained_bilinear_vs_linear(tr_gt, tr_sf, tr_un, te_gt_64, te_sf_64, te_un_64, out_dir, device="cuda", amp_dtype=torch.bfloat16):
    """
    W3-B: 1,024-chair Pretrained Localized Bilinear LoRA Frame (exact same D=384, L=3, M=8 anchors,
    1,792-D per-shape code budget) vs. CFSD v4 Linear Weight-Atoms on N=64 untouched test chairs!
    Eliminates the pretrained-prior confound completely.
    """
    os.makedirs(out_dir, exist_ok=True)
    res_p = os.path.join(out_dir, "w3b_pretrained_bilinear.json")
    if os.path.exists(res_p):
        return json.load(open(res_p))

    print("[W3-B] Training 1,024-chair Pretrained Localized Bilinear LoRA Frame (1,792-D, M=8 anchors, 8k steps)...", flush=True)
    D, L, M = 384, 3, 8
    # Matched 1,792-D code budget split evenly into A-coefficients (896-D) and B-coefficients (896-D):
    #   Global: a_gA (256-D) -> A_g (L x rg x r_bi), a_gB (256-D) -> B_g (L x rg x r_bi)
    #   Local:  a_lA (8 x 80-D) -> A_l, a_lB (8 x 80-D) -> B_l
    #   Total per-shape params = 256 + 256 + 8*(80+80) = 1,792-D EXACT!
    rg, rl = 40, 20
    r_bi_g, r_bi_l = 8, 4
    kg_half, kl_half = 256, 80

    class PretrainedLocalizedBilinearINR(nn.Module):
        def __init__(self):
            super().__init__()
            self.w_in = nn.Parameter(torch.empty(D, 3).uniform_(-1.0 / 3.0, 1.0 / 3.0))
            self.b_in = nn.Parameter(torch.empty(D).uniform_(-1.0 / 3.0, 1.0 / 3.0))
            self.register_buffer("omega_vec", torch.cat([torch.linspace(2.0, 5.5, D // 2), torch.linspace(5.0, 11.5, D - D // 2)]))
            coords = [(sx * 0.36, sy * 0.36, sz * 0.36) for sy in (-1., 1.) for sx in (-1., 1.) for sz in (-1., 1.)]
            self.anchors_mu = nn.Parameter(torch.tensor(coords, dtype=torch.float32))
            self.anchors_log_sigma = nn.Parameter(torch.full((M, 3), math.log(0.42)))
            self.w_bases = nn.ParameterList([nn.Parameter(torch.randn(D, D) * (0.035 * 256.0 / D) * (0.82 ** l)) for l in range(L)])
            self.b_bases = nn.ParameterList([nn.Parameter(torch.zeros(D)) for _ in range(L)])
            self.u_raws = nn.ParameterList([nn.Parameter(torch.randn(D, rg + M * rl) / math.sqrt(D)) for _ in range(L)])
            self.v_raws = nn.ParameterList([nn.Parameter(torch.randn(D, rg + M * rl) / math.sqrt(D)) for _ in range(L)])
            self.w_out = nn.Parameter(torch.randn(1, D) * 0.01)
            self.b_out = nn.Parameter(torch.zeros(1))
            # Shared pretrained QR-orthonormal atom dictionaries mapping (a_A, a_B) -> (A, B) factors!
            self.d_g_fac = L * rg * r_bi_g
            self.d_l_fac = L * rl * r_bi_l
            self.q_gA = nn.Parameter(torch.randn(self.d_g_fac, kg_half) / math.sqrt(self.d_g_fac))
            self.q_gB = nn.Parameter(torch.randn(self.d_g_fac, kg_half) / math.sqrt(self.d_g_fac))
            self.q_lA = nn.Parameter(torch.randn(M, self.d_l_fac, kl_half) / math.sqrt(self.d_l_fac))
            self.q_lB = nn.Parameter(torch.randn(M, self.d_l_fac, kl_half) / math.sqrt(self.d_l_fac))

        def get_bases(self):
            Us = [torch.linalg.qr(u, mode="reduced")[0] for u in self.u_raws]
            Vs = [torch.linalg.qr(v, mode="reduced")[0] for v in self.v_raws]
            qgA = torch.linalg.qr(self.q_gA, mode="reduced")[0]
            qgB = torch.linalg.qr(self.q_gB, mode="reduced")[0]
            qlA = torch.linalg.qr(self.q_lA, mode="reduced")[0]
            qlB = torch.linalg.qr(self.q_lB, mode="reduced")[0]
            return Us, Vs, qgA, qgB, qlA, qlB

        def forward_with_bases(self, pts, alpha, bases):
            Us, Vs, qgA, qgB, qlA, qlB = bases
            B = alpha.shape[0]
            mu = self.anchors_mu.clamp(-0.90, 0.90)
            sig = self.anchors_log_sigma.exp().clamp(0.22, 0.46)
            diff = (pts.unsqueeze(2) - mu.view(1, 1, M, 3)) / sig.view(1, 1, M, 3)
            g_w = torch.exp(-0.5 * (diff * diff).sum(dim=-1))

            agA, agB = alpha[:, :kg_half], alpha[:, kg_half : 2 * kg_half]
            al = alpha[:, 2 * kg_half :].view(B, M, 2 * kl_half)
            alA, alB = al[:, :, :kl_half], al[:, :, kl_half:]

            Ag = (agA @ qgA.T).view(B, L, rg, r_bi_g)
            Bg = (agB @ qgB.T).view(B, L, rg, r_bi_g)
            Rg = torch.matmul(Ag, Bg.transpose(-1, -2))  # Bilinear product!

            Al = torch.einsum("bmk,mdk->bmd", alA, qlA).view(B, M, L, rl, r_bi_l).permute(0, 2, 1, 3, 4)
            Bl = torch.einsum("bmk,mdk->bmd", alB, qlB).view(B, M, L, rl, r_bi_l).permute(0, 2, 1, 3, 4)
            Rl = torch.matmul(Al, Bl.transpose(-1, -2))  # Bilinear product!

            h = torch.sin(self.omega_vec * F.linear(pts, self.w_in, self.b_in))
            for l in range(L):
                Ug, Vg = Us[l][:, :rg], Vs[l][:, :rg]
                Ul = Us[l][:, rg:].view(D, M, rl)
                Vl = Vs[l][:, rg:].view(D, M, rl)
                base = F.linear(h, self.w_bases[l], self.b_bases[l])
                h_g = torch.matmul(torch.bmm(torch.matmul(h, Vg), Rg[:, l].transpose(1, 2)), Ug.T)
                hv_l = torch.einsum("bnp,pmr->bnmr", h, Vl)
                hr_l = torch.einsum("bnmr,bmqr->bnmq", hv_l, Rl[:, l])
                h_l = torch.einsum("bnmq,bnm,dmq->bnd", hr_l, g_w, Ul)
                h = F.silu(base + h_g + h_l)
            res = F.linear(h, self.w_out, self.b_out)
            return torch.sqrt((pts.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6) - 0.45 + res.float()

    bi_inr = PretrainedLocalizedBilinearINR().to(device)
    n_p1 = min(1024, len(tr_gt))
    torch.manual_seed(42)
    codes_p1 = nn.Parameter(torch.randn(n_p1, 1792, device=device) * 0.08)
    opt = torch.optim.AdamW([
        {"params": [p for n, p in bi_inr.named_parameters() if "q_" not in n and "u_raw" not in n and "v_raw" not in n and "anchors" not in n], "lr": 1.5e-3, "weight_decay": 0.10},
        {"params": [p for n, p in bi_inr.named_parameters() if "q_" in n or "u_raw" in n or "v_raw" in n], "lr": 5.0e-3, "weight_decay": 0.0},
        {"params": [bi_inr.anchors_mu, bi_inr.anchors_log_sigma], "lr": 2.0e-4, "weight_decay": 0.0},
        {"params": [codes_p1], "lr": 1.0e-2, "weight_decay": 0.0},
    ])
    for st in range(1, 8001):
        ic = torch.randint(0, n_p1, (32,))
        pg = tr_gt[ic][:, torch.randint(0, tr_gt.shape[1], (1024,)), :].float().to(device)
        is_ = torch.randint(0, tr_sf.shape[1], (1024,))
        ps, ss = tr_sf[ic][:, is_, :3].float().to(device), tr_sf[ic][:, is_, 3:].float().to(device)
        iu = torch.randint(0, tr_un.shape[1], (512,))
        pu, su = tr_un[ic][:, iu, :3].float().to(device), tr_un[ic][:, iu, 3:].float().to(device)
        a_b = codes_p1[ic.to(device)]
        opt.zero_grad(set_to_none=True)
        bases = bi_inr.get_bases()
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            lz = bi_inr.forward_with_bases(pg, a_b, bases).abs().mean()
            pred_s = bi_inr.forward_with_bases(ps, a_b, bases)
            wa = torch.where((ss < 0.0) & (pred_s > ss), 2.8, 1.0)
            ls = ((pred_s - ss).abs() * wa).mean()
            lu = (bi_inr.forward_with_bases(pu, a_b, bases) - su).abs().mean()
            loss = 4.0 * lz + 2.5 * ls + lu + 3e-4 * a_b.pow(2).mean()
        loss.backward(); torch.nn.utils.clip_grad_norm_(bi_inr.parameters(), 1.0); opt.step()
        if st % 2000 == 0:
            print(f"  [W3-B Bilinear P1] St {st}/8000 ZeroL1={lz.item():.5f} SurfL1={ls.item():.5f}", flush=True)

    # Freeze bases and fit N=64 untouched test chairs with identical Phase 2 objective!
    bi_inr.eval()
    for p in bi_inr.parameters(): p.requires_grad_(False)
    frozen_bases = [b.detach() if isinstance(b, torch.Tensor) else [x.detach() for x in b] for b in bi_inr.get_bases()]

    def _fwd_bi(pts, alpha):
        return bi_inr.forward_with_bases(pts, alpha, frozen_bases)

    N = len(te_gt_64)
    init_m = codes_p1.detach().mean(0, keepdim=True)
    theta = nn.Parameter(init_m.expand(N, -1).clone() + 0.02 * torch.randn(N, 1792, device=device))
    opt2 = torch.optim.Adam([theta], lr=2.0e-2)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=1500, eta_min=5e-4)
    tet_dirs = torch.tensor([[1., -1., -1.], [-1., -1., 1.], [-1., 1., -1.], [1., 1., 1.]], dtype=torch.float32, device=device)
    tet_off = (tet_dirs * 4.0e-3).view(1, 1, 4, 3)
    gt_d, sf_d, un_d = te_gt_64.to(device), te_sf_64.to(device), te_un_64.to(device)
    for st in range(1, 1501):
        opt2.zero_grad(set_to_none=True)
        ig = torch.randint(0, gt_d.shape[1], (1024,), device=device)
        is_ = torch.randint(0, sf_d.shape[1], (1024,), device=device)
        iu = torch.randint(0, un_d.shape[1], (384,), device=device)
        pg = gt_d[:, ig].float()
        ps, ss = sf_d[:, is_, :3].float(), sf_d[:, is_, 3:].float()
        pu, su = un_d[:, iu, :3].float(), un_d[:, iu, 3:].float()
        do_eik = (st % 2 == 0)
        if do_eik:
            pe = torch.cat([ps[:, :64], pu[:, :48]], dim=1)
            pts_all = torch.cat([pg, ps, pu, (pe.unsqueeze(2) + tet_off).reshape(N, -1, 3)], dim=1)
        else:
            pts_all = torch.cat([pg, ps, pu], dim=1)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            sa = _fwd_bi(pts_all, theta)
        lz = sa[:, :1024].abs().mean(dim=(1, 2))
        pr_s = sa[:, 1024:2048]
        wa = torch.where((ss < 0.0) & (pr_s > ss), 3.6, 1.0)
        wf = torch.where((ss < -0.002) & (pr_s > -0.004), 2.1, 1.0)
        ls = ((pr_s - ss).abs() * wa * wf).mean(dim=(1, 2))
        lu = (sa[:, 2048:2432] - su).abs().mean(dim=(1, 2))
        if do_eik:
            gfd = torch.matmul(sa[:, 2432:, 0].view(N, 112, 4), tet_dirs) / (4.0 * 4.0e-3)
            le = (torch.sqrt((gfd ** 2).sum(dim=-1) + 1e-12) - 1.0).abs().mean(dim=1)
        else:
            le = torch.zeros(N, device=device)
        loss = (5.2 * lz + 2.5 * ls + lu + 0.44 * le + 2.1e-2 * (theta - init_m).pow(2).mean(dim=1)).sum()
        loss.backward(); opt2.step(); sched2.step()

    # Exact weight-space bilinear midpoint defect on global block
    qgA, qgB = frozen_bases[2], frozen_bases[3]
    with torch.no_grad():
        td = theta.detach()
        defects = []
        for k in range(N // 2):
            def _to_Rg(a):
                Ag = (a[:, :kg_half] @ qgA.T).view(L, rg, r_bi_g)
                Bg = (a[:, kg_half : 2 * kg_half] @ qgB.T).view(L, rg, r_bi_g)
                return torch.matmul(Ag, Bg.transpose(-1, -2))
            R1, R2 = _to_Rg(td[k:k+1]), _to_Rg(td[k+N//2:k+N//2+1])
            Rm = _to_Rg(0.5 * (td[k:k+1] + td[k+N//2:k+N//2+1]))
            Ravg = 0.5 * (R1 + R2)
            defects.append(float((Rm - Ravg).norm() / Ravg.norm().clamp_min(1e-6)))

    gt_np = [te_gt_64[i].float().numpy() for i in range(N)]
    res = _eval_arm_meshes_and_midpoints(_fwd_bi, theta.detach(), gt_np, sf_d[:, :1024, :3].float(), sf_d[:, :1024, 3:].float(), "W3B-Pretrained-Bilinear-1792D", device, amp_dtype, res=112)
    res["weight_midpoint_rel_defect"] = round(float(np.mean(defects)), 4)
    safe_json_save(res, res_p)
    del bi_inr; cleanup_gpu()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default="/content/work")
    ap.add_argument("--config", default="configs/v4_default.yaml")
    ap.add_argument("--n_train", type=int, default=1536)
    args = ap.parse_args()

    cfg = load_yaml_config(args.config)
    device, amp_dtype, _, _ = get_device_and_amp()
    reb_dir = os.path.join(args.work_dir, "rebuttal_v5")
    bundle_dir = os.path.join(args.work_dir, "rebuttal_bundle")
    os.makedirs(reb_dir, exist_ok=True)
    os.makedirs(bundle_dir, exist_ok=True)

    idx_d = json.load(open(os.path.join(args.work_dir, "data_cache", "chair", "dataset_index.json")))
    text_pack = safe_load(os.path.join(args.work_dir, "data_cache", "chair", "cap3d_text_pack.pt"))

    # Determine untouched test split (prefer official 'test' split if present, else 'val' split)
    has_test = ("test" in idx_d["splits"]) and (idx_d["splits"]["test"]["count"] >= 256)
    te_split = "test" if has_test else "val"
    te_prefix = "te" if has_test else "va"
    tr_gt, tr_sf, tr_un = _load_split_tensors(idx_d, "train", max_n=args.n_train, offset=0)
    te_gt, te_sf, te_un = _load_split_tensors(idx_d, te_split, max_n=None, offset=0)
    N_te = len(te_gt)
    print(f"[MASTER] Unified Chair Split: train={len(tr_gt)}, untouched '{te_split}'={N_te} (text prefix='{te_prefix}')", flush=True)

    # Slice aligned text embeddings to exact unified train / test splits
    text_sub = {
        "tr_clip_nat": text_pack["tr_clip_nat"][: args.n_train],
        "tr_t5_nat": text_pack["tr_t5_nat"][: args.n_train],
        "tr_m_nat": text_pack["tr_m_nat"][: args.n_train],
        "tr_clip_short": text_pack["tr_clip_short"][: args.n_train],
        "tr_t5_short": text_pack["tr_t5_short"][: args.n_train],
        "tr_m_short": text_pack["tr_m_short"][: args.n_train],
        "tr_backless": text_pack["tr_backless"][: args.n_train],
        "va_clip_nat": text_pack[f"{te_prefix}_clip_nat"][:N_te],
        "va_t5_nat": text_pack[f"{te_prefix}_t5_nat"][:N_te],
        "va_m_nat": text_pack[f"{te_prefix}_m_nat"][:N_te],
    }

    # =========================================================================
    # STAGE 0: CFSD v4 Reference on Unified Split (1,536 train + ALL test chairs)
    # =========================================================================
    s0_dir = os.path.join(reb_dir, "stage0_cfsd_v4")
    os.makedirs(s0_dir, exist_ok=True)
    p1_ckpt = os.path.join(s0_dir, "phase1_cfsd_v4.pt")
    if not os.path.exists(p1_ckpt):
        print("[STAGE 0.1] Training CFSD v4 Phase 1 (12,000 steps on 1,024 stratified chairs)...", flush=True)
        train_phase1_v4(tr_gt[:1024], tr_sf[:1024], tr_un[:1024], cfg["phase1"], p1_ckpt, p1_ckpt + ".latest", device=device)
    p1_ck = safe_load(p1_ckpt)
    inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)

    p2_pt = os.path.join(s0_dir, "p2_unified_dataset.pt")
    p2_ds = _build_p2_dataset(inr, p1_ck, tr_gt, tr_sf, tr_un, te_gt, te_sf, te_un, cfg["phase2"], p2_pt, batch_chairs=128, steps=1500, device=device)

    s3_dir = os.path.join(s0_dir, "s3_fisher_vae")
    s3_best, s3_lat, s3_m = train_phase3_v4(inr, p2_ds, cfg["phase3"], s3_dir, tr_clip_emb=text_sub["tr_clip_nat"], device=device)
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

    # Stage 4A Uncond + Stage 4B Warm Dual + Reflow-2
    p4a_best, _, _ = train_stage4a_uncond(s3_space, cfg["phase4"], os.path.join(s0_dir, "stage4a"), device=device, max_steps_override=15000)
    p4b_best, p4b_weak, _ = train_stage4b_warm_dual(s3_space, text_sub, p4a_best, cfg["phase4"], os.path.join(s0_dir, "stage4b"), device=device)

    # Train 2-Rectified Flow on exact-matched (z0, z1) pairs from Stage 4B
    bck = safe_load(p4b_best, map_location=device)
    model_4b = TextCondLatentDiT1D_V4(**bck["model_cfg"]).to(device).eval()
    model_4b.load_state_dict(bck["ema_state_dict"])
    rf2_ckpt = os.path.join(s0_dir, "reflow2_ema.pt")
    if not os.path.exists(rf2_ckpt):
        print("[STAGE 0.4] Training 2-Rectified Flow on 1,536 exact-matched (z0, z1) pairs...", flush=True)
        z1_all, _, z0_all = sample_ode_v4(model_4b, text_sub["tr_clip_nat"], text_sub["tr_t5_nat"], text_sub["tr_m_nat"], s3_space, mode="pure_vc", steps=50, taper_gamma=0.10, seed=1234, batch_size=64, amp_dtype=amp_dtype, return_z0=True)
        rf_m = copy.deepcopy(model_4b).train()
        for p in rf_m.parameters(): p.requires_grad_(True)
        ema_rf = EMAModel(rf_m, decay=0.995)
        opt_rf = torch.optim.AdamW(rf_m.parameters(), lr=1e-4, weight_decay=1e-2)
        z0_d, z1_d = z0_all.float().to(device), z1_all.float().to(device)
        for st in range(1, 3501):
            ic = torch.randint(0, len(z0_d), (64,))
            idv = ic.to(device)
            t = torch.rand(64, device=device).clamp(1e-3, 1.0 - 1e-3)
            xt = (1.0 - t.view(64, 1, 1)) * z0_d[idv] + t.view(64, 1, 1) * z1_d[idv]
            opt_rf.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                pred = rf_m(xt, t, clip_emb=text_sub["tr_clip_nat"][ic].float().to(device), t5_seq=text_sub["tr_t5_nat"][ic].float().to(device), t5_mask=text_sub["tr_m_nat"][ic].bool().to(device))
                loss = (pred.float() - (z1_d[idv] - z0_d[idv])).pow(2).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(rf_m.parameters(), 1.0); opt_rf.step(); ema_rf.update(rf_m, step=st)
            if st % 1000 == 0 or st == 3500:
                print(f"  [Reflow-2] St {st}/3500 Loss={loss.item():.4f}", flush=True)
        safe_torch_save({"model_cfg": rf_m.cfg, "ema_state_dict": ema_rf.ema.state_dict()}, rf2_ckpt)
        del rf_m, ema_rf, opt_rf, z0_d, z1_d; cleanup_gpu()
    rck = safe_load(rf2_ckpt, map_location=device)
    rf_model = TextCondLatentDiT1D_V4(**rck["model_cfg"]).to(device).eval()
    rf_model.load_state_dict(rck["ema_state_dict"])

    # =========================================================================
    # WORKSTREAM W1: Full-Test Reconstruction (All N_te), Fisher vs Plain SVD,
    #                Matched 3-Seed N=256 vs TRUE GT (Teacher + RF2), E2E Latency
    # =========================================================================
    w1_p = os.path.join(bundle_dir, "w1_report.json")
    te_off_256 = 0 if has_test else 16
    rng = np.random.default_rng(42)
    R_gt_256 = np.stack([te_gt[te_off_256 + i].float().numpy()[rng.choice(te_gt.shape[1], 2048, replace=False)].astype(np.float32) / 2.0 for i in range(256)])
    M_rr_gt_256 = pairwise_chamfer_matrix(R_gt_256, R_gt_256, device)

    if not os.path.exists(w1_p):
        print(f"[W1] Evaluating ALL {N_te} unseen '{te_split}' chairs (P2, Fisher-SVD, Plain-SVD, Stage3 VAE)...", flush=True)
        tr_norm = (p2_ds["train_codes"].float() - cm) / cs
        va_norm = (p2_ds["val_codes"].float() - cm) / cs
        tr_fish = p2_ds["train_fisher"].float().clamp(0.2, 10.0)
        with torch.no_grad():
            X_tr, X_va = tr_norm.to(device), va_norm.to(device)
            sg = torch.sqrt(tr_fish.mean(0).clamp_min(0.1).to(device))
            _, _, Vf = torch.svd_lowrank(X_tr * sg.unsqueeze(0), q=544, niter=8); Vf = Vf[:, :512]
            Xf_va = X_va * sg.unsqueeze(0)
            fish_var = 100.0 * float(((Xf_va @ Vf) ** 2).sum().item()) / float((Xf_va ** 2).sum().item())
            c_fsvd = (((Xf_va @ Vf) @ Vf.T) / sg.unsqueeze(0)).cpu() * cs + cm

            _, _, Ve = torch.svd_lowrank(X_tr, q=544, niter=8); Ve = Ve[:, :512]
            euc_var = 100.0 * float(((X_va @ Ve) ** 2).sum().item()) / float((X_va ** 2).sum().item())
            c_esvd = ((X_va @ Ve) @ Ve.T).cpu() * cs + cm

            c_s3 = torch.cat([vae.decode(lck["val_mu"][i:i+64].float().to(device)).cpu() * cs + cm for i in range(0, N_te, 64)])
            del X_tr, X_va, Xf_va; cleanup_gpu()

        w1_1 = {
            "test_split": te_split, "n_test_total": N_te,
            "fisher_svd_512_var_pct": round(fish_var, 2),
            "euclid_svd_512_var_pct": round(euc_var, 2),
            "phase2_1792d": _eval_codes_all677(inr, p2_ds["val_codes"].float(), te_gt.float(), te_sf.float(), "P2-1792D", device, amp_dtype, res=128),
            "zero_vae_fisher_svd": _eval_codes_all677(inr, c_fsvd, te_gt.float(), te_sf.float(), "FisherSVD-512D", device, amp_dtype, res=128),
            "zero_vae_euclid_svd": _eval_codes_all677(inr, c_esvd, te_gt.float(), te_sf.float(), "EuclidSVD-512D", device, amp_dtype, res=128),
            "stage3_vae_512d": _eval_codes_all677(inr, c_s3, te_gt.float(), te_sf.float(), "Stage3-VAE", device, amp_dtype, res=128),
        }

        # Matched 3-seed N=256 (128^3 MC) vs TRUE GT for Teacher & Reflow-2 (NFE=2, 4, 8, 16)
        wck_4b = safe_load(p4b_weak, map_location=device)
        weak_4b = TextCondLatentDiT1D_V4(**wck_4b["model_cfg"]).to(device).eval(); weak_4b.load_state_dict(wck_4b["ema_state_dict"])
        c_256 = text_sub["va_clip_nat"][te_off_256 : te_off_256 + 256]
        t_256 = text_sub["va_t5_nat"][te_off_256 : te_off_256 + 256]
        m_256 = text_sub["va_m_nat"][te_off_256 : te_off_256 + 256]
        cm_d, cs_d, lm_d, ls_d = cm.to(device), cs.to(device), lm.to(device), ls.to(device)

        def _make_sampler_and_dec(mod_s, steps_s, kw_s):
            def _sfn(n_samp, seed=42, steps=steps_s):
                zg, ms_d = sample_ode_v4(mod_s, c_256[:n_samp], t_256[:n_samp], m_256[:n_samp], s3_space, steps=steps_s, seed=seed, amp_dtype=amp_dtype, **kw_s)
                return zg.reshape(n_samp, lt * lc), ms_d
            def _dfn(z1, compute_eik=False):
                with torch.no_grad():
                    th = vae.decode(z1.reshape(1, lt, lc).float().to(device) * ls_d + lm_d) * cs_d + cm_d
                m = extract_mesh_mc(inr, th, res=128, amp_dtype=amp_dtype)
                eik = None
                if compute_eik and m is not None:
                    pts, _ = trimesh.sample.sample_surface(m, 1024)
                    eik = surface_eikonal_mae(inr, th, pts)
                return m, eik
            return _sfn, _dfn

        w1_2 = {}
        cfsd_gen_16 = []
        for tag, mod_s, st_s, kw_s in [
            ("teacher_pure_vc_60st", model_4b, 60, dict(mode="pure_vc", taper_gamma=0.10)),
            ("teacher_autoguid_60st", model_4b, 60, dict(mode="autoguidance", weak_model=weak_4b, w_auto=0.25, taper_gamma=0.10)),
            ("teacher_int_apg_60st", model_4b, 60, dict(mode="interval_apg", w_cfg=1.8, taper_gamma=0.10)),
            ("reflow2_nfe2", rf_model, 2, dict(mode="pure_vc", taper_gamma=0.10)),
            ("reflow2_nfe4", rf_model, 4, dict(mode="pure_vc", taper_gamma=0.10)),
            ("reflow2_nfe8", rf_model, 8, dict(mode="pure_vc", taper_gamma=0.10)),
            ("reflow2_nfe16", rf_model, 16, dict(mode="pure_vc", taper_gamma=0.10)),
        ]:
            sfn, dfn = _make_sampler_and_dec(mod_s, st_s, kw_s)
            res_g, g16 = evaluate_3seed_n256_vs_gt(sfn, dfn, R_gt_256, M_rr_gt_256, tag, device)
            w1_2[tag] = res_g
            if tag == "teacher_pure_vc_60st":
                cfsd_gen_16 = g16
                save_10view_audit_sheet(g16[:4], [f"CFSD v4\nTeacher #{k}" for k in range(4)], os.path.join(bundle_dir, "audit10view_cfsd_teacher.png"), suptitle="10-View Strict Audit: CFSD v4 60-Step Teacher (Uncurated #0-#3)")
            elif tag == "reflow2_nfe4":
                save_10view_audit_sheet(g16[:4], [f"CFSD v4\nRF2-NFE4 #{k}" for k in range(4)], os.path.join(bundle_dir, "audit10view_cfsd_rf2_nfe4.png"), suptitle="10-View Strict Audit: CFSD v4 Reflow-2 NFE=4 (Uncurated #0-#3)")

        # Honest End-to-End Latency Breakdown (DiT + VAE + Dense & Narrow-Band Grid + MC)
        lat_res = {}
        th_b = p2_ds["val_codes"][:32].float().to(device)
        _ = extract_mesh_mc(inr, th_b[0:1], res=128, amp_dtype=amp_dtype)
        _ = extract_mesh_narrowband(inr, th_b[0:1], res=128, amp_dtype=amp_dtype)
        z32 = lck["val_mu"][:32].float().to(device)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(10): _ = vae.decode(z32)
        torch.cuda.synchronize()
        lat_res["vae_decode_ms_per_shape"] = round((time.perf_counter() - t0) * 1000.0 / 320.0, 4)
        for res in (64, 96, 128):
            dg, dm, ng, nm, nf, fdiff = [], [], [], [], [], []
            lin = torch.linspace(-1.02, 1.02, res, device=device)
            gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
            grid = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3).contiguous()
            for k in range(16):
                th = th_b[k:k+1]
                torch.cuda.synchronize(); tg0 = time.perf_counter()
                ch = []
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                    for i in range(0, grid.shape[0], 65536):
                        ch.append(inr(grid[i:i+65536].unsqueeze(0), th).squeeze(0).squeeze(-1).cpu())
                vol = torch.cat(ch).reshape(res, res, res).float().numpy()
                torch.cuda.synchronize(); dg.append((time.perf_counter() - tg0) * 1000.0)
                tm0 = time.perf_counter()
                verts, faces, _, _ = measure.marching_cubes(vol, level=0.0)
                verts = (verts / (res - 1.0)) * 2.04 - 1.02
                m_d = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
                dm.append((time.perf_counter() - tm0) * 1000.0)
                m_n, ng_ms, nm_ms, frac = extract_mesh_narrowband(inr, th, res=res, amp_dtype=amp_dtype)
                ng.append(ng_ms); nm.append(nm_ms); nf.append(frac)
                if res == 128:
                    _, fd = cd_f1_pair(m_d, te_gt[k].float().numpy()); _, fn = cd_f1_pair(m_n, te_gt[k].float().numpy())
                    fdiff.append(abs(fd - fn) * 100.0)
            lat_res[f"res_{res}"] = {
                "dense_grid_ms": round(float(np.mean(dg)), 2), "dense_mc_ms": round(float(np.mean(dm)), 2),
                "dense_total_ms": round(float(np.mean(dg) + np.mean(dm)), 2),
                "narrowband_grid_ms": round(float(np.mean(ng)), 2), "narrowband_mc_ms": round(float(np.mean(nm)), 2),
                "narrowband_total_ms": round(float(np.mean(ng) + np.mean(nm)), 2),
                "narrowband_voxel_pct": round(float(np.mean(nf)) * 100.0, 2),
                "narrowband_vs_dense_f1_diff_pts": round(float(np.mean(fdiff)), 4) if fdiff else None,
            }
        safe_json_save({"w1_1_recon_all": w1_1, "w1_2_n256_matched_vs_gt": w1_2, "w1_3_latency": lat_res}, w1_p)
        print("[W1 COMPLETE & SAVED TO BUNDLE]", flush=True)

    # =========================================================================
    # WORKSTREAM W2: Pillar 2 & 3 Ablations (No-Fisher, No-CLIP, Direct 512-D + DiT, Energy alpha=0, CLIP-Only)
    # =========================================================================
    w2_p = os.path.join(bundle_dir, "w2_report.json")
    if not os.path.exists(w2_p):
        print("[W2] Running Pillar 2 & 3 Controlled Ablations...", flush=True)
        w2_dir = os.path.join(reb_dir, "w2_ablations")
        os.makedirs(w2_dir, exist_ok=True)
        w2_res = {}

        # W2.1a: Stage 3 VAE WITHOUT Fisher (D_F = I)
        p2_nf = {k: v for k, v in p2_ds.items()}
        p2_nf["train_fisher"] = torch.ones_like(p2_ds["train_fisher"])
        p2_nf["val_fisher"] = torch.ones_like(p2_ds["val_fisher"])
        s3_nf_b, s3_nf_l, _ = train_phase3_v4(inr, p2_nf, cfg["phase3"], os.path.join(w2_dir, "s3_no_fisher"), tr_clip_emb=text_sub["tr_clip_nat"], device=device)
        w2_res["stage3_no_fisher"] = _eval_stage3_variant(inr, p2_ds, s3_nf_b, s3_nf_l, te_gt.float(), te_sf.float(), text_sub, "S3-NoFisher", device, amp_dtype)

        # W2.1b: Stage 3 VAE WITHOUT VA-VAE CLIP (sem_align_w = 0)
        cfg_nc = copy.deepcopy(cfg["phase3"]); cfg_nc["sem_align_w"] = 0.0
        s3_nc_b, s3_nc_l, _ = train_phase3_v4(inr, p2_ds, cfg_nc, os.path.join(w2_dir, "s3_no_clip"), tr_clip_emb=None, device=device)
        w2_res["stage3_no_clip"] = _eval_stage3_variant(inr, p2_ds, s3_nc_b, s3_nc_l, te_gt.float(), te_sf.float(), text_sub, "S3-NoCLIP", device, amp_dtype)

        # W2.2: Direct 512-D Weight-Atom Space (NO Stage 3 VAE!) + Direct 512-D DiT!
        d512_dir = os.path.join(w2_dir, "direct_512d")
        os.makedirs(d512_dir, exist_ok=True)
        d512_p1 = os.path.join(d512_dir, "p1_direct512.pt")
        if not os.path.exists(d512_p1):
            cfg_512 = copy.deepcopy(cfg["phase1"]); cfg_512["k_global"] = 160; cfg_512["k_local"] = 44  # 512-D exact!
            train_phase1_v4(tr_gt[:1024], tr_sf[:1024], tr_un[:1024], cfg_512, d512_p1, d512_p1 + ".latest", device=device, steps_override=10000)
        ck512 = safe_load(d512_p1)
        inr512 = FastLocalizedINR_V4.from_checkpoint(d512_p1, device=device)
        p2_512 = _build_p2_dataset(inr512, ck512, tr_gt, tr_sf, tr_un, te_gt[te_off_256:te_off_256+256], te_sf[te_off_256:te_off_256+256], te_un[te_off_256:te_off_256+256], cfg["phase2"], os.path.join(d512_dir, "p2_direct512.pt"), batch_chairs=128, steps=1200, device=device)
        rec_512 = _eval_codes_all677(inr512, p2_512["val_codes"].float(), te_gt[te_off_256:te_off_256+256].float(), te_sf[te_off_256:te_off_256+256].float(), "Direct-512D", device, amp_dtype, res=128)["all_677"]
        # Train Direct 512-D 10L Flow DiT directly on 512-D weight-atom codes (NO Stage 3 VAE!)
        d512_samp = train_and_sample_matched_dit(p2_512["train_codes"].float(), p2_512["val_codes"].float(), (16, 32), os.path.join(d512_dir, "dit_direct512"), n_steps=12000, device=device)
        def _dec_d512(th1, compute_eik=False):
            th = th1.float().to(device)
            m = extract_mesh_mc(inr512, th, res=128, amp_dtype=amp_dtype)
            eik = None
            if compute_eik and m is not None:
                pts, _ = trimesh.sample.sample_surface(m, 1024)
                eik = surface_eikonal_mae(inr512, th, pts)
            return m, eik
        gen_512, g512_m = evaluate_3seed_n256_vs_gt(d512_samp, _dec_d512, R_gt_256, M_rr_gt_256, "Direct-512D-NoVAE", device)
        save_10view_audit_sheet(g512_m[:4], [f"Direct-512D\nGen #{k}" for k in range(4)], os.path.join(bundle_dir, "audit10view_direct512.png"), suptitle="10-View Strict Audit: Direct 512-D Weight-Atoms (No Stage 3 VAE)")
        w2_res["direct_512d_no_vae"] = {"recon_256": rec_512, "gen_3seed_n256": gen_512}
        del inr512; cleanup_gpu()

        # W2.3: Stage 4 DiT Energy Weighting (alpha=0.0 vs 0.35) & CLIP-Only vs Dual
        cfg_a0 = copy.deepcopy(cfg["phase4"]); cfg_a0["energy_alpha"] = 0.0
        p4a_a0, _, _ = train_stage4a_uncond(s3_space, cfg_a0, os.path.join(w2_dir, "stage4a_alpha0"), device=device, max_steps_override=12000)
        p4b_clip = _train_stage4b_clip_only(s3_space, text_sub, p4a_best, cfg["phase4"], os.path.join(w2_dir, "stage4b_clip_only"), device=device)
        cm_d, cs_d, lm_d, ls_d = cm.to(device), cs.to(device), lm.to(device), ls.to(device)
        c_256 = text_sub["va_clip_nat"][te_off_256 : te_off_256 + 256]

        def _eval_dit_ckpt(tag, ck_p, mode_c="uncond"):
            ck = safe_load(ck_p, map_location=device)
            md = TextCondLatentDiT1D_V4(**ck["model_cfg"]).to(device).eval(); md.load_state_dict(ck["ema_state_dict"])
            def _sfn(n_samp, seed=42, steps=60):
                ci = c_256[:n_samp] if mode_c == "clip" else torch.zeros(n_samp, 512)
                ti = torch.zeros(n_samp, 72, 768); mi = torch.ones(n_samp, 72, dtype=torch.bool)
                zg, ms_d = sample_ode_v4(md, ci, ti, mi, s3_space, mode="pure_vc", steps=60, taper_gamma=0.10, seed=seed, amp_dtype=amp_dtype)
                return zg.reshape(n_samp, lt * lc), ms_d
            def _dfn(z1, compute_eik=False):
                with torch.no_grad():
                    th = vae.decode(z1.reshape(1, lt, lc).float().to(device) * ls_d + lm_d) * cs_d + cm_d
                m = extract_mesh_mc(inr, th, res=128, amp_dtype=amp_dtype)
                eik = None
                if compute_eik and m is not None:
                    pts, _ = trimesh.sample.sample_surface(m, 1024)
                    eik = surface_eikonal_mae(inr, th, pts)
                return m, eik
            res_g, _ = evaluate_3seed_n256_vs_gt(_sfn, _dfn, R_gt_256, M_rr_gt_256, tag, device)
            del md; cleanup_gpu()
            return res_g

        w2_res["stage4_dit_ablations"] = {
            "stage4a_uncond_alpha035": _eval_dit_ckpt("4A-Uncond-a035", p4a_best, "uncond"),
            "stage4a_uncond_alpha000": _eval_dit_ckpt("4A-Uncond-a000", p4a_a0, "uncond"),
            "stage4b_clip_only": _eval_dit_ckpt("4B-CLIP-Only", p4b_clip, "clip"),
        }
        safe_json_save(w2_res, w2_p)
        print("[W2 COMPLETE & SAVED TO BUNDLE]", flush=True)

    # =========================================================================
    # WORKSTREAM W3: Unconfounded Matched-Rank & Matched-Prior 4-Arm Gauge Proof (N=64)
    # =========================================================================
    w3_p = os.path.join(bundle_dir, "w3_report.json")
    if not os.path.exists(w3_p):
        print("[W3] Running Unconfounded Gauge Proof (W3-A From-Scratch + W3-B Pretrained Bilinear, N=64)...", flush=True)
        w3_dir = os.path.join(reb_dir, "w3_gauge")
        os.makedirs(w3_dir, exist_ok=True)
        gt64 = te_gt[te_off_256 : te_off_256 + 64].float()
        sf64 = te_sf[te_off_256 : te_off_256 + 64].float()
        un64 = te_un[te_off_256 : te_off_256 + 64].float()
        w3a = run_w3a_from_scratch_matched(inr, gt64, sf64, un64, device=device, amp_dtype=amp_dtype)
        w3b = _run_w3b_pretrained_bilinear_vs_linear(tr_gt, tr_sf, tr_un, gt64, sf64, un64, w3_dir, device=device, amp_dtype=amp_dtype)
        th_v4_64 = p2_ds["val_codes"][te_off_256 : te_off_256 + 64].float().to(device)
        ref_v4 = _eval_arm_meshes_and_midpoints(
            lambda pts, th: inr(pts, th), th_v4_64, [gt64[i].numpy() for i in range(64)],
            sf64[:, :1024, :3].to(device), sf64[:, :1024, 3:].to(device),
            "CFSDv4-Pretrained-Linear-1792D", device, amp_dtype, res=112,
        )
        ref_v4["weight_midpoint_rel_defect"] = 0.0
        safe_json_save({"w3a_from_scratch_matched_64": w3a, "w3b_pretrained_bilinear_1792d_64": w3b, "w3b_pretrained_linear_cfsdv4_64": ref_v4}, w3_p)
        print("[W3 COMPLETE & SAVED TO BUNDLE]", flush=True)

    # =========================================================================
    # WORKSTREAM W4: 4 Real External Baselines + Real 6-Column Visual Comparison
    # =========================================================================
    w4_p = os.path.join(bundle_dir, "w4_report.json")
    if not os.path.exists(w4_p):
        print("[W4] Running ALL 4 Real External Baselines on identical unified split...", flush=True)
        w4_res, w4_rec_sc, w4_gen_sc = run_w4_baselines(args.work_dir, p1_ckpt, n_train_fit=args.n_train, n_test_eval=256)
        safe_json_save(w4_res, w4_p)

        # Build the flagship 5-column Side-by-Side REAL Reconstruction Comparison Grid:
        #   CFSD v4 (S3 512-D) | Spatial Functa | mLoRA-Asym (512-D) | HyperDiffusion | Explicit Triplane
        cfsd_sc = []
        for i in range(8):
            with torch.no_grad():
                th = vae.decode(lck["val_mu"][te_off_256 + i : te_off_256 + i + 1].float().to(device)) * cs.to(device) + cm.to(device)
            mc = extract_mesh_mc(inr, th, res=128, amp_dtype=amp_dtype)
            _, f1 = cd_f1_pair(mc, te_gt[te_off_256 + i].float().numpy())
            nc = len(mc.split(only_watertight=False)) if mc is not None else 0
            cfsd_sc.append((mc, f"F@1%={f1*100:.1f}% (c={nc})"))

        method_cols = ["CFSD v4 (Ours)", "Spatial Functa", "mLoRA-Asym (512D)", "HyperDiffusion", "Explicit Triplane"]
        meshes_rows, titles_rows = [], []
        for r in range(6):
            row_m = [cfsd_sc[r][0]] + [w4_rec_sc[k][r][0] for k in method_cols[1:]]
            row_t = [cfsd_sc[r][1]] + [w4_rec_sc[k][r][1] for k in method_cols[1:]]
            meshes_rows.append(row_m); titles_rows.append(row_t)

        save_method_comparison_grid(
            method_cols, meshes_rows, titles_rows,
            os.path.join(bundle_dir, "comparison_real_recon_5methods.png"),
            suptitle="Side-by-Side Unseen Held-Out Chair Reconstructions (Identical ShapeNetSDF Split, 128^3 MC)",
        )
        # Also 10-view strict audit comparing ALL 5 methods on Test Chair #0 & #1!
        for sh_idx in (0, 1):
            mv_m = [cfsd_sc[sh_idx][0]] + [w4_rec_sc[k][sh_idx][0] for k in method_cols[1:]]
            mv_l = [f"{m}\n{t}" for m, t in zip(method_cols, [cfsd_sc[sh_idx][1]] + [w4_rec_sc[k][sh_idx][1] for k in method_cols[1:]])]
            save_10view_audit_sheet(mv_m, mv_l, os.path.join(bundle_dir, f"audit10view_5methods_chair{sh_idx}.png"), suptitle=f"10-View Strict Multi-Angle Real Comparison: Untouched Test Chair #{sh_idx}")

        # Copy baseline 10-view generated sheets into bundle
        w4_figs = os.path.join(args.work_dir, "rebuttal_v5", "w4_external_baselines", "figures")
        if os.path.exists(w4_figs):
            for fn in os.listdir(w4_figs):
                if fn.endswith(".png"):
                    shutil.copyfile(os.path.join(w4_figs, fn), os.path.join(bundle_dir, fn))
        print("[W4 COMPLETE & SAVED TO BUNDLE]", flush=True)

    # =========================================================================
    # WORKSTREAM W5: Spatial Seam Polish + Hero-48 Audit + Airplanes E2E Generation
    # =========================================================================
    w5_1_p = os.path.join(bundle_dir, "w5_1_seam_polish.json")
    if not os.path.exists(w5_1_p):
        r51 = run_w5_1_spatial_seam_polish(inr, p2_ds["val_codes"][te_off_256 : te_off_256 + 32], os.path.join(reb_dir, "w5_seam"), device=device, amp_dtype=amp_dtype)
        safe_json_save(r51, w5_1_p)
        shutil.copyfile(r51["gallery_fig"], os.path.join(bundle_dir, "gallery_spatial_seam_polish.png"))
        shutil.copyfile(r51["audit10view_fig"], os.path.join(bundle_dir, "audit10view_spatial_seam_polish.png"))

    # Hero-48 OpenCLIP Audit (pure_vc vs interval_apg)
    w5_h48_p = os.path.join(bundle_dir, "w5_hero48.json")
    if not os.path.exists(w5_h48_p):
        h48_dir = os.path.join(reb_dir, "w5_hero48")
        os.makedirs(h48_dir, exist_ok=True)
        h48_vc = _run_hero48_clip_audit(inr, model_4b, dict(mode="pure_vc", taper_gamma=0.10), s3_space, p2_ds, h48_dir, device=device, amp_dtype=amp_dtype)
        if os.path.exists(h48_vc.get("fig", "")):
            shutil.copyfile(h48_vc["fig"], os.path.join(bundle_dir, "gallery_hero48_pure_vc.png"))
        h48_apg = _run_hero48_clip_audit(inr, model_4b, dict(mode="interval_apg", w_cfg=1.8, taper_gamma=0.10), s3_space, p2_ds, h48_dir, device=device, amp_dtype=amp_dtype)
        if os.path.exists(h48_apg.get("fig", "")):
            shutil.copyfile(h48_apg["fig"], os.path.join(bundle_dir, "gallery_hero48_apg.png"))
        safe_json_save({"pure_vc": h48_vc, "interval_apg_18": h48_apg}, w5_h48_p)

    w5_2_p = os.path.join(bundle_dir, "w5_2_airplanes_e2e.json")
    if not os.path.exists(w5_2_p):
        r52 = run_w5_2_airplanes_e2e_generation(args.work_dir, cfg, device=device, amp_dtype=amp_dtype)
        safe_json_save(r52, w5_2_p)
        shutil.copyfile(r52["gallery_fig"], os.path.join(bundle_dir, "gallery_airplanes_generated.png"))
        shutil.copyfile(r52["audit10view_fig"], os.path.join(bundle_dir, "audit10view_airplanes_generated.png"))

    print("================ ALL REBUTTAL WORKSTREAMS W1-W5 COMPLETE ================", flush=True)
    print("Bundle contents:", sorted(os.listdir(bundle_dir)), flush=True)


if __name__ == "__main__":
    main()
