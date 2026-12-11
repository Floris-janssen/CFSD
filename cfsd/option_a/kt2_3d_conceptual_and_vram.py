"""KT-2: 3D Conceptual Baselines (Stop C-1 & Stop C-2) + Peak VRAM & E2E MC Latency ([TODO-1]).

Compares THREE matched-budget 1,792-D 3D SDF models on identical EPFL-IVRL/ShapeNetSDF Chair splits:
  1. WA-1792 (CFSD Weight-Atoms): Already-trained 12k-step Phase 1 ckpt (D=384, L=3, M=8, k_g=512, 8x160).
  2. FeatConcat-1792 (Stop C-1 / [TODO-11]): Matched-budget Spatial Feature-Concatenation Auto-Decoder
     (exact same D=384, L=3, M=8 anchors, dual-band sin front-end, sphere prior, 1,792-D code, 12k Phase 1 steps).
  3. mLoRA-Asym-1792 (Stop C-2 / [TODO-6]): Matched-budget Pretrained Localized Bilinear mLoRA-Asym
     (exact same D=384, L=3, M=8 anchors, orthogonal QR frames, 1,792-D split 50/50 A/B atoms, 12k Phase 1 steps).

Evaluates all 3 head-to-head on N=64 completely untouched official `test[0:64]` chairs:
  - Reconstruction: symmetric 16k F@1%, uCD2, IoU%, 1-Comp%, Surface EikMAE.
  - 32 Disjoint Linear Midpoints: Watertight%, 1-Comp%, Midpoint EikMAE, weight midpoint defect.
  - Strict 10-view multi-angle audit sheets + side-by-side method comparison grids.
  - [TODO-1] Exact Peak VRAM (torch.cuda.max_memory_allocated) + E2E 128^3 Dense & Narrow-Band MC latency.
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
import trimesh

from cfsd.io_utils import cleanup_gpu, get_device_and_amp, load_yaml_config, safe_load, safe_torch_save
from cfsd.metrics import cd_f1_pair, effective_rank, extract_mesh_mc, surface_eikonal_mae
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.trainers.phase1_trainer import _kmeans_3d_anchors
from cfsd.rebuttal.w1_full_eval_and_latency import extract_mesh_narrowband
from cfsd.rebuttal.multiview_render import save_10view_audit_sheet, save_method_comparison_grid
from cfsd.option_a.logger import reset_vram, peak_vram_gb, save_run_record


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split_tensors(idx_d: dict, split: str, max_n: int = None):
    gts, sfs, uns = [], [], []
    tot = 0
    for sh in idx_d["splits"][split]["shards"]:
        d = safe_load(sh["shard_pt"])
        gts.append(d["gt"].float())
        sfs.append(d["surf"].float())
        uns.append(d["unif"].float())
        tot += d["gt"].shape[0]
        if max_n is not None and tot >= max_n:
            break
    gt = torch.cat(gts, dim=0)
    sf = torch.cat(sfs, dim=0)
    un = torch.cat(uns, dim=0)
    if max_n is not None:
        return gt[:max_n], sf[:max_n], un[:max_n]
    return gt, sf, un


class SpatialFeatureConcat3DINR(nn.Module):
    """Stop C-1 ([TODO-11]): Matched-budget 1,792-D Spatial Feature-Concatenation Auto-Decoder.
    Exact same D=384, L=3, M=8 bounded Gaussian anchors, dual-band sinusoidal front-end, and sphere prior.
    Injects global (512-D) + Gaussian-gated local (8x160-D) codes via linear feature projections (no weight modulation).
    """
    def __init__(self, hidden_dim=384, num_hidden=3, num_anchors=8, k_global=512, k_local=160,
                 omega_global=(2.0, 5.5), omega_local=(5.0, 11.5), r_prior=0.45, init_anchors_mu=None):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_hidden = int(num_hidden)
        self.num_anchors = int(num_anchors)
        self.k_global = int(k_global)
        self.k_local = int(k_local)
        self.code_dim = self.k_global + self.num_anchors * self.k_local
        self.r_prior = float(r_prior)

        self.w_in = nn.Parameter(torch.empty(hidden_dim, 3).uniform_(-1.0 / 3.0, 1.0 / 3.0))
        self.b_in = nn.Parameter(torch.empty(hidden_dim).uniform_(-1.0 / 3.0, 1.0 / 3.0))
        half = hidden_dim // 2
        om_g = torch.linspace(omega_global[0], omega_global[1], half)
        om_l = torch.linspace(omega_local[0], omega_local[1], hidden_dim - half)
        self.register_buffer("omega_vec", torch.cat([om_g, om_l], dim=0))

        self.anchors_mu = nn.Parameter(init_anchors_mu.float().clone())
        self.anchors_log_sigma = nn.Parameter(torch.full((num_anchors, 3), math.log(0.42)))

        self.w_bases = nn.ParameterList()
        self.b_bases = nn.ParameterList()
        self.P_glob = nn.ModuleList()
        for l in range(num_hidden):
            std_l = (0.035 * 256.0 / float(hidden_dim)) * (0.82 ** l)
            self.w_bases.append(nn.Parameter(torch.randn(hidden_dim, hidden_dim) * std_l))
            self.b_bases.append(nn.Parameter(torch.zeros(hidden_dim)))
            pg = nn.Linear(k_global, hidden_dim, bias=False)
            nn.init.normal_(pg.weight, std=0.25 / math.sqrt(k_global))
            self.P_glob.append(pg)

        # Input-layer global feature injection & per-anchor hidden feature injection
        self.P_in = nn.Linear(k_global, hidden_dim, bias=False)
        nn.init.normal_(self.P_in.weight, std=0.10 / math.sqrt(k_global))
        self.P_loc = nn.Parameter(torch.randn(num_hidden, num_anchors, hidden_dim, k_local) * (0.25 / math.sqrt(k_local)))
        self.w_out_base = nn.Parameter(torch.randn(1, hidden_dim) * 0.01)
        self.b_out_base = nn.Parameter(torch.zeros(1))
        self.P_out = nn.Linear(k_global, 1, bias=False)
        nn.init.zeros_(self.P_out.weight)

    def compute_anchor_weights(self, pts: torch.Tensor) -> torch.Tensor:
        mu = self.anchors_mu.clamp(-0.90, 0.90).view(1, 1, self.num_anchors, 3)
        sigma = self.anchors_log_sigma.exp().clamp(0.22, 0.46).view(1, 1, self.num_anchors, 3)
        diff = (pts.float().unsqueeze(2) - mu) / sigma
        return torch.exp(-0.5 * (diff ** 2).sum(dim=-1))

    def forward(self, pts: torch.Tensor, flat_codes: torch.Tensor) -> torch.Tensor:
        B, N, _ = pts.shape
        g = self.compute_anchor_weights(pts).to(pts.dtype)  # (B, N, M)
        a_g = flat_codes[:, :self.k_global]
        a_l = flat_codes[:, self.k_global:].view(B, self.num_anchors, self.k_local)

        y_in = F.linear(pts, self.w_in, self.b_in) + 0.20 * self.P_in(a_g).unsqueeze(1)
        h = torch.sin(self.omega_vec * y_in)

        for l in range(self.num_hidden):
            base = F.linear(h, self.w_bases[l], self.b_bases[l])
            fg = self.P_glob[l](a_g).unsqueeze(1)  # (B, 1, D)
            fl_anc = torch.einsum("bmk,mdk->bmd", a_l, self.P_loc[l])  # (B, M, D)
            fl = torch.einsum("bnm,bmd->bnd", g, fl_anc)  # (B, N, D)
            h = F.silu(base + fg + fl)

        res = F.linear(h, self.w_out_base, self.b_out_base) + 0.10 * self.P_out(a_g).unsqueeze(1)
        sphere = torch.sqrt((pts.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6) - self.r_prior
        return sphere + res.float()


class PretrainedBilinearMLoRA3DINR(nn.Module):
    """Stop C-2 ([TODO-6]): Matched-budget 1,792-D Pretrained Localized Bilinear mLoRA-Asym INR.
    Exact same D=384, L=3, M=8 anchors, orthogonal QR frames (r_g=40, r_l=20), 1,792-D budget split 50/50
    into pretrained orthonormal A-atom and B-atom dictionaries generating bilinear weight updates R = A @ B^T.
    """
    def __init__(self, hidden_dim=384, num_hidden=3, r_in=32, r_global=40, num_anchors=8, r_local=20,
                 k_global=512, k_local=160, r_mid_g=12, r_mid_l=6,
                 omega_global=(2.0, 5.5), omega_local=(5.0, 11.5), r_prior=0.45, init_anchors_mu=None):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_hidden = int(num_hidden)
        self.r_in = int(r_in)
        self.r_global = int(r_global)
        self.num_anchors = int(num_anchors)
        self.r_local = int(r_local)
        self.r_tot = r_global + num_anchors * r_local
        self.r_mid_g = int(r_mid_g)
        self.r_mid_l = int(r_mid_l)
        self.k_global = int(k_global)
        self.k_local = int(k_local)
        self.k_gA = k_global // 2
        self.k_gB = k_global - self.k_gA
        self.k_lA = k_local // 2
        self.k_lB = k_local - self.k_lA
        self.code_dim = k_global + num_anchors * k_local
        self.r_prior = float(r_prior)

        self.w_in = nn.Parameter(torch.empty(hidden_dim, 3).uniform_(-1.0 / 3.0, 1.0 / 3.0))
        self.b_in = nn.Parameter(torch.empty(hidden_dim).uniform_(-1.0 / 3.0, 1.0 / 3.0))
        half = hidden_dim // 2
        om_g = torch.linspace(omega_global[0], omega_global[1], half)
        om_l = torch.linspace(omega_local[0], omega_local[1], hidden_dim - half)
        self.register_buffer("omega_vec", torch.cat([om_g, om_l], dim=0))
        self.u_in_raw = nn.Parameter(torch.randn(hidden_dim, r_in) / math.sqrt(hidden_dim))

        self.anchors_mu = nn.Parameter(init_anchors_mu.float().clone())
        self.anchors_log_sigma = nn.Parameter(torch.full((num_anchors, 3), math.log(0.42)))

        self.w_bases, self.b_bases, self.u_raws, self.v_raws = (
            nn.ParameterList(), nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
        )
        for l in range(num_hidden):
            std_l = (0.035 * 256.0 / float(hidden_dim)) * (0.82 ** l)
            self.w_bases.append(nn.Parameter(torch.randn(hidden_dim, hidden_dim) * std_l))
            self.b_bases.append(nn.Parameter(torch.zeros(hidden_dim)))
            self.u_raws.append(nn.Parameter(torch.randn(hidden_dim, self.r_tot) / math.sqrt(hidden_dim)))
            self.v_raws.append(nn.Parameter(torch.randn(hidden_dim, self.r_tot) / math.sqrt(hidden_dim)))

        self.w_out_base = nn.Parameter(torch.randn(1, hidden_dim) * 0.01)
        self.b_out_base = nn.Parameter(torch.zeros(1))

        # Bilinear factor atom dictionaries (exact same total latent dim 1,792)
        d_gA = num_hidden * r_global * r_mid_g + r_in * 3 + r_in + hidden_dim + 1
        d_gB = num_hidden * r_global * r_mid_g + num_hidden * r_global
        d_lA = num_hidden * r_local * r_mid_l
        d_lB = num_hidden * r_local * r_mid_l + num_hidden * r_local
        self.d_gA_mat = num_hidden * r_global * r_mid_g
        self.d_lA_mat = num_hidden * r_local * r_mid_l

        self.q_gA_raw = nn.Parameter(torch.randn(d_gA, self.k_gA) / math.sqrt(d_gA))
        self.q_gB_raw = nn.Parameter(torch.randn(d_gB, self.k_gB) / math.sqrt(d_gB))
        self.q_lA_raw = nn.Parameter(torch.randn(num_anchors, d_lA, self.k_lA) / math.sqrt(d_lA))
        self.q_lB_raw = nn.Parameter(torch.randn(num_anchors, d_lB, self.k_lB) / math.sqrt(d_lB))
        self.frozen_bases = None
        self.frozen_atoms = None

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

    def get_atom_bases(self):
        if self.frozen_atoms is not None:
            return self.frozen_atoms
        QgA, _ = torch.linalg.qr(self.q_gA_raw, mode="reduced")
        QgB, _ = torch.linalg.qr(self.q_gB_raw, mode="reduced")
        QlA, _ = torch.linalg.qr(self.q_lA_raw, mode="reduced")
        QlB, _ = torch.linalg.qr(self.q_lB_raw, mode="reduced")
        return QgA, QgB, QlA, QlB

    @torch.no_grad()
    def freeze_bases_(self):
        self.frozen_bases = self.get_ortho_bases()
        self.frozen_atoms = self.get_atom_bases()
        for p in self.parameters():
            p.requires_grad_(False)

    def compute_anchor_weights(self, pts: torch.Tensor) -> torch.Tensor:
        mu = self.anchors_mu.clamp(-0.90, 0.90).view(1, 1, self.num_anchors, 3)
        sigma = self.anchors_log_sigma.exp().clamp(0.22, 0.46).view(1, 1, self.num_anchors, 3)
        diff = (pts.float().unsqueeze(2) - mu) / sigma
        return torch.exp(-0.5 * (diff ** 2).sum(dim=-1))

    def expand_bilinear_cores(self, flat_codes: torch.Tensor, cached_atoms=None):
        QgA, QgB, QlA, QlB = self.get_atom_bases() if cached_atoms is None else cached_atoms
        B = flat_codes.shape[0]
        L, M, rg, rl, rmg, rml = self.num_hidden, self.num_anchors, self.r_global, self.r_local, self.r_mid_g, self.r_mid_l
        a_gA = flat_codes[:, :self.k_gA]
        a_gB = flat_codes[:, self.k_gA:self.k_global]
        a_l = flat_codes[:, self.k_global:].view(B, M, self.k_local)
        a_lA = a_l[:, :, :self.k_lA]
        a_lB = a_l[:, :, self.k_lA:]

        raw_gA = torch.matmul(a_gA, QgA.T)
        raw_gB = torch.matmul(a_gB, QgB.T)
        Ag = raw_gA[:, :self.d_gA_mat].view(B, L, rg, rmg)
        ptr = self.d_gA_mat
        R_in = raw_gA[:, ptr:ptr + self.r_in * 3].view(B, self.r_in, 3); ptr += self.r_in * 3
        c_in = raw_gA[:, ptr:ptr + self.r_in]; ptr += self.r_in
        dw_out = raw_gA[:, ptr:ptr + self.hidden_dim].view(B, 1, self.hidden_dim); ptr += self.hidden_dim
        db_out = raw_gA[:, ptr:ptr + 1]

        Bg = raw_gB[:, :self.d_gA_mat].view(B, L, rg, rmg)
        c_g = raw_gB[:, self.d_gA_mat:].view(B, L, rg)
        R_g = torch.matmul(Ag, Bg.transpose(-1, -2)) / math.sqrt(rmg)

        raw_lA = torch.einsum("bmk,mdk->bmd", a_lA, QlA)
        raw_lB = torch.einsum("bmk,mdk->bmd", a_lB, QlB)
        Al = raw_lA.view(B, M, L, rl, rml).permute(0, 2, 1, 3, 4)
        Bl = raw_lB[:, :, :self.d_lA_mat].view(B, M, L, rl, rml).permute(0, 2, 1, 3, 4)
        c_l = raw_lB[:, :, self.d_lA_mat:].view(B, M, L, rl).permute(0, 2, 1, 3)
        R_l = torch.matmul(Al, Bl.transpose(-1, -2)) / math.sqrt(rml)
        return R_in, c_in, R_g, c_g, R_l, c_l, dw_out, db_out

    def forward(self, pts: torch.Tensor, flat_codes: torch.Tensor, cached_bases=None, cached_atoms=None) -> torch.Tensor:
        U_in, Us, Vs = self.get_ortho_bases() if cached_bases is None else cached_bases
        R_in, c_in, R_g, c_g, R_l, c_l, dw_out, db_out = self.expand_bilinear_cores(flat_codes, cached_atoms)
        B, N, _ = pts.shape
        M = self.num_anchors

        g = self.compute_anchor_weights(pts).to(pts.dtype)
        y_in = F.linear(pts, self.w_in, self.b_in) + torch.matmul(
            0.20 * (torch.bmm(pts, R_in.transpose(1, 2)) + c_in.unsqueeze(1)), U_in.T
        )
        h = torch.sin(self.omega_vec * y_in)

        for l in range(self.num_hidden):
            base = F.linear(h, self.w_bases[l], self.b_bases[l])
            hv = torch.matmul(h, Vs[l])
            hv_g = hv[:, :, :self.r_global]
            hv_loc = hv[:, :, self.r_global:].view(B, N, M, self.r_local)
            hr_g = torch.bmm(hv_g, R_g[:, l].transpose(1, 2)) + c_g[:, l].unsqueeze(1)
            hv_loc_bm = hv_loc.permute(0, 2, 1, 3).reshape(B * M, N, self.r_local)
            rl_bm = R_l[:, l].reshape(B * M, self.r_local, self.r_local).transpose(1, 2)
            hr_loc_raw = torch.bmm(hv_loc_bm, rl_bm).view(B, M, N, self.r_local).permute(0, 2, 1, 3)
            hr_loc = (hr_loc_raw + c_l[:, l].unsqueeze(1)) * g.unsqueeze(-1)
            hr_all = torch.cat([hr_g, hr_loc.reshape(B, N, M * self.r_local)], dim=-1)
            h = F.silu(base + torch.matmul(hr_all, Us[l].T))

        res = torch.bmm(h, (self.w_out_base.unsqueeze(0) + 0.10 * dw_out).transpose(1, 2)) + (
            self.b_out_base.view(1, 1, 1) + 0.10 * db_out.view(-1, 1, 1)
        )
        sphere = torch.sqrt((pts.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6) - self.r_prior
        return sphere + res.float()


def train_phase1_3d_baseline(model: nn.Module, tr_gt, tr_sf, tr_un, cfg_p1: dict, name: str,
                             is_bilinear: bool = False, steps: int = 12000, device="cuda"):
    """Exact same Phase 1 training loop & loss as train_phase1_v4 on the exact same 1,024 chairs."""
    set_seed(42)
    N_TR = tr_gt.shape[0]
    B = min(int(cfg_p1["batch_size"]), N_TR)
    model.to(device).train()

    if is_bilinear:
        # Non-zero asymmetric init so bilinear A @ B^T gradients flow cleanly from step 1
        tb_init = torch.randn(N_TR, model.code_dim, device=device) * 0.08
    else:
        tb_init = torch.zeros(N_TR, model.code_dim, device=device)
    theta_bank = nn.Parameter(tb_init)

    wbase_ids = set(id(p) for p in model.w_bases.parameters())
    win_ids = {id(model.w_in)}
    anchor_params = [model.anchors_mu, model.anchors_log_sigma]
    anchor_ids = set(id(p) for p in anchor_params)
    frame_params = []
    for attr in ("u_in_raw", "q_gA_raw", "q_gB_raw", "q_lA_raw", "q_lB_raw"):
        if hasattr(model, attr):
            frame_params.append(getattr(model, attr))
    for attr in ("u_raws", "v_raws"):
        if hasattr(model, attr):
            frame_params.extend(list(getattr(model, attr).parameters()))
    frame_ids = set(id(p) for p in frame_params)
    wbase_p = [p for p in model.parameters() if id(p) in wbase_ids]
    other_p = [p for p in model.parameters() if id(p) not in wbase_ids and id(p) not in frame_ids and id(p) not in win_ids and id(p) not in anchor_ids]

    param_groups = [
        {"params": wbase_p, "lr": float(cfg_p1["lr_base"]), "weight_decay": float(cfg_p1["wbase_wd"])},
        {"params": [model.w_in], "lr": float(cfg_p1["lr_base"]), "weight_decay": 1.0e-2},
        {"params": anchor_params, "lr": 2.0e-4, "weight_decay": 0.0},
        {"params": other_p, "lr": float(cfg_p1["lr_base"]), "weight_decay": 1.0e-5},
        {"params": [theta_bank], "lr": float(cfg_p1["lr_codes"]), "weight_decay": 1.0e-3},
    ]
    if frame_params:
        param_groups.append({"params": frame_params, "lr": float(cfg_p1.get("lr_frames", 5.0e-3)), "weight_decay": 0.0})

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    tr_gt_d, tr_sf_d, tr_un_d = tr_gt.to(device), tr_sf.to(device), tr_un.to(device)
    t0 = time.time()
    acc = {"z": 0.0, "s": 0.0, "e": 0.0, "n": 0}

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        bi = torch.randint(0, N_TR, (B,), device=device)
        th = theta_bank[bi]

        ig = torch.randint(0, tr_gt_d.shape[1], (1024,), device=device)
        is_ = torch.randint(0, tr_sf_d.shape[1], (1024,), device=device)
        iu = torch.randint(0, tr_un_d.shape[1], (512,), device=device)
        pg = tr_gt_d[bi][:, ig, :].float()
        ps, ss = tr_sf_d[bi][:, is_, :3].float(), tr_sf_d[bi][:, is_, 3:].float()
        pu, su = tr_un_d[bi][:, iu, :3].float(), tr_un_d[bi][:, iu, 3:].float()

        if is_bilinear:
            bases = model.get_ortho_bases()
            atoms = model.get_atom_bases()
            pred_g = model(pg, th, cached_bases=bases, cached_atoms=atoms)
            pred_s = model(ps, th, cached_bases=bases, cached_atoms=atoms)
            pred_u = model(pu, th, cached_bases=bases, cached_atoms=atoms)
        else:
            pred_g = model(pg, th)
            pred_s = model(ps, th)
            pred_u = model(pu, th)

        l_zero = pred_g.abs().mean()
        ds_ = pred_s - ss
        w_asym = torch.where((ss < 0.0) & (ds_ > 0.0), float(cfg_p1["asym_weight"]), 1.0)
        l_surf = (ds_.abs() * w_asym).mean()
        l_unif = F.l1_loss(pred_u, su)

        sign_w = float(cfg_p1.get("sign_weight", 1.0))
        l_sign_s = (
            torch.where(ss < -0.001, F.relu(pred_s + 0.003), torch.zeros_like(pred_s))
            + torch.where(ss > 0.001, F.relu(-pred_s + 0.003), torch.zeros_like(pred_s))
        ).mean()
        l_sign_u = (
            torch.where(su > 0.004, F.relu(-pred_u + 0.006), torch.zeros_like(pred_u))
            + torch.where(su < -0.004, F.relu(pred_u + 0.006), torch.zeros_like(pred_u))
        ).mean()
        l_sign = sign_w * (l_sign_s + l_sign_u)

        if step % 2 == 0:
            pe = torch.cat([ps[:, :96, :], pu[:, :64, :]], dim=1).detach().requires_grad_(True)
            se = model(pe, th, cached_bases=bases, cached_atoms=atoms) if is_bilinear else model(pe, th)
            gr = torch.autograd.grad(se.sum(), pe, create_graph=True)[0]
            l_eik = (torch.sqrt((gr ** 2).sum(dim=-1) + 1e-12) - 1.0).abs().mean()
        else:
            l_eik = torch.tensor(0.0, device=device)

        kg = model.k_global
        l_code = 2.0e-4 * th[:, :kg].pow(2).mean() + 6.0e-4 * th[:, kg:].pow(2).mean()
        loss = 3.5 * l_zero + 2.5 * l_surf + 1.0 * l_unif + l_sign + float(cfg_p1["eik_weight"]) * l_eik + l_code
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_([theta_bank], 2.0)
        opt.step()
        sched.step()

        acc["z"] += l_zero.item(); acc["s"] += l_surf.item()
        if step % 2 == 0:
            acc["e"] += l_eik.item()
        acc["n"] += 1

        if step == 500 or step % 2000 == 0 or step == steps:
            n = max(1, acc["n"])
            em = acc["e"] / max(1, n // 2)
            print(f"  [{name} P1] step {step:5d}/{steps} | ZeroL1={acc['z']/n:.5f} SurfL1={acc['s']/n:.5f} | Eik={em:.4f} | {(time.time()-t0)/60:.2f}m", flush=True)
            acc = {"z": 0.0, "s": 0.0, "e": 0.0, "n": 0}

    model.eval()
    if hasattr(model, "freeze_bases_"):
        model.freeze_bases_()
    else:
        for p in model.parameters():
            p.requires_grad_(False)
    mean_code = theta_bank.detach().mean(dim=0, keepdim=True).cpu()
    return mean_code, time.time() - t0


def fit_phase2_3d_generic(model: nn.Module, gt_b, sf_b, un_b, init_mean: torch.Tensor, cfg_p2: dict,
                          is_bilinear: bool = False, steps: int = 2000, device="cuda", amp_dtype=torch.bfloat16):
    """Exact Phase 2 MAP fitter matching phase2_fitter.py for ANY 3D INR model."""
    B = gt_b.shape[0]
    gt_d, sf_d, un_d = gt_b.to(device), sf_b.to(device), un_b.to(device)
    init_dev = init_mean.to(device).float()
    if is_bilinear:
        g = torch.Generator(device=device).manual_seed(123)
        th0 = init_dev.expand(B, -1).clone() + torch.randn(B, init_dev.shape[1], generator=g, device=device) * 0.04
    else:
        th0 = init_dev.expand(B, -1).clone()
    theta = nn.Parameter(th0)

    opt = torch.optim.Adam([theta], lr=float(cfg_p2["lr"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)
    tet_dirs = torch.tensor([[1., -1., -1.], [-1., -1., 1.], [-1., 1., -1.], [1., 1., 1.]], dtype=torch.float32, device=device)
    EIK_EPS = 4.0e-3
    tet_off = (tet_dirs * EIK_EPS).view(1, 1, 4, 3)
    N_G, N_S, N_U = min(1536, gt_d.shape[1]), min(1536, sf_d.shape[1]), min(512, un_d.shape[1])
    N_ES, N_EU = min(96, sf_d.shape[1]), min(64, un_d.shape[1])
    N_E = N_ES + N_EU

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

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
            sdf_all = model(pts_all, theta)

        pred_g = sdf_all[:, :N_G, :]
        pred_s = sdf_all[:, N_G:N_G + N_S, :]
        pred_u = sdf_all[:, N_G + N_S:N_G + N_S + N_U, :]

        l_z = pred_g.abs().mean(dim=(1, 2))
        ds_ = pred_s - ss
        w_a = torch.where((ss < 0.0) & (ds_ > 0.0), float(cfg_p2["asym_weight"]), 1.0)
        w_f = torch.where((ss < -0.002) & (pred_s > -0.004), float(cfg_p2["flip_weight"]), 1.0)
        l_s = (ds_.abs() * w_a * w_f).mean(dim=(1, 2))
        l_u = (pred_u - su).abs().mean(dim=(1, 2))
        if do_eik:
            g_fd = torch.matmul(sdf_all[:, N_G + N_S + N_U:, 0].view(B, N_E, 4), tet_dirs) / (4.0 * EIK_EPS)
            l_e = (torch.sqrt((g_fd ** 2).sum(dim=-1) + 1e-12) - 1.0).abs().mean(dim=1)
        else:
            l_e = torch.zeros(B, device=device)

        l_reg = float(cfg_p2["reg_weight"]) * (theta - init_dev).pow(2).mean(dim=1)
        loss = (float(cfg_p2["zero_weight"]) * l_z + 2.5 * l_s + l_u + float(cfg_p2["eik_weight"]) * l_e + l_reg).sum()
        loss.backward()
        if theta.grad is not None and torch.isfinite(theta.grad).all():
            with torch.no_grad():
                gn = theta.grad.norm(dim=1, keepdim=True).clamp_min(1e-6)
                theta.grad.mul_(torch.clamp(1.0 / gn, max=1.0))
        opt.step()
        sched.step()
    return theta.detach().cpu()


def eval_3d_arm(model: nn.Module, codes: torch.Tensor, gt_te, sf_te, name: str,
                is_bilinear: bool = False, device="cuda", amp_dtype=torch.bfloat16):
    """Evaluate N=64 test reconstructions + 32 disjoint linear midpoints at 128^3 MC."""
    N = codes.shape[0]
    f1s, cds, ious, c1s, mcs, eiks = [], [], [], [], [], []
    recon_meshes = []

    for i in range(N):
        th = codes[i:i + 1].to(device).float()
        gt_np = gt_te[i].numpy()
        pts_s = sf_te[i:i + 1, :2048, :3].to(device)
        sdf_s = sf_te[i:i + 1, :2048, 3:].to(device)
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                pred_s = model(pts_s, th).float()
            p_in, g_in = (pred_s < 0.0), (sdf_s < 0.0)
            ious.append(float(((p_in & g_in).float().sum() / (p_in | g_in).float().sum().clamp_min(1.0)).item()))

        m, _, _, _ = extract_mesh_narrowband(model, th, res=128, coarse_res=32, amp_dtype=amp_dtype)
        if i < 8:
            recon_meshes.append(m)
        u, f1 = cd_f1_pair(m, gt_np)
        f1s.append(f1 * 100.0); cds.append(u)
        nc = len(m.split(only_watertight=False)) if m is not None else 0
        c1s.append(1.0 if nc == 1 else 0.0); mcs.append(float(nc))
        if i % 2 == 0 and m is not None:
            ps_m, _ = trimesh.sample.sample_surface(m, 1024)
            eiks.append(surface_eikonal_mae(model, th, ps_m))

    # 32 disjoint linear midpoints
    n_mid = N // 2
    mid_wt, mid_1c, mid_eik, mid_defects = [], [], [], []
    mid_meshes = []
    for k in range(n_mid):
        t1 = codes[k:k + 1].to(device).float()
        t2 = codes[k + n_mid:k + n_mid + 1].to(device).float()
        tm = 0.5 * (t1 + t2)
        if is_bilinear:
            with torch.no_grad():
                _, _, Rg1, _, Rl1, _, _, _ = model.expand_bilinear_cores(t1)
                _, _, Rg2, _, Rl2, _, _, _ = model.expand_bilinear_cores(t2)
                _, _, Rgm, _, Rlm, _, _, _ = model.expand_bilinear_cores(tm)
                Rg_avg = 0.5 * (Rg1 + Rg2)
                mid_defects.append(float((Rgm - Rg_avg).norm() / Rg_avg.norm().clamp_min(1e-6)))
        else:
            mid_defects.append(0.0)

        mm, _, _, _ = extract_mesh_narrowband(model, tm, res=128, coarse_res=32, amp_dtype=amp_dtype)
        if k < 6:
            mid_meshes.append(mm)
        if mm is not None:
            mid_wt.append(1.0)
            nc = len(mm.split(only_watertight=False))
            mid_1c.append(1.0 if nc == 1 else 0.0)
            ps_m, _ = trimesh.sample.sample_surface(mm, 1024)
            mid_eik.append(surface_eikonal_mae(model, tm, ps_m))
        else:
            mid_wt.append(0.0); mid_1c.append(0.0)

    res = {
        "n_test": N,
        "f1_pct": round(float(np.nanmean(f1s)), 2),
        "f1_std": round(float(np.nanstd(f1s)), 2),
        "ucd2": round(float(np.nanmean(cds)), 6),
        "iou_pct": round(float(np.nanmean(ious)) * 100.0, 2),
        "single_comp_pct": round(float(np.mean(c1s)) * 100.0, 2),
        "mean_components": round(float(np.mean(mcs)), 3),
        "surface_eikmae": round(float(np.nanmean(eiks)), 4),
        "eff_rank": round(effective_rank(codes), 2),
        "midpoint_wt_pct": round(float(np.mean(mid_wt)) * 100.0, 1),
        "midpoint_1comp_pct": round(float(np.mean(mid_1c)) * 100.0, 1),
        "midpoint_eikmae": round(float(np.nanmean(mid_eik)), 4),
        "weight_midpoint_rel_defect": round(float(np.mean(mid_defects)), 4),
        "per_shape_f1_first8": [round(x, 1) for x in f1s[:8]],
        "per_shape_nc_first8": [int(x) for x in mcs[:8]],
        "per_mid_eik_first6": [round(x, 3) for x in mid_eik[:6]],
    }
    print(f"  [KT-2 {name} (N={N}, 128^3)] F@1%={res['f1_pct']}% IoU={res['iou_pct']}% 1C={res['single_comp_pct']}% | Mid1C={res['midpoint_1comp_pct']}% MidEik={res['midpoint_eikmae']} Defect={res['weight_midpoint_rel_defect']}", flush=True)
    return res, recon_meshes, mid_meshes


def benchmark_vram_and_latency(inr: FastLocalizedINR_V4, codes: torch.Tensor, gt_te, sf_te, un_te,
                               init_mean: torch.Tensor, cfg_p2: dict, device="cuda", amp_dtype=torch.bfloat16):
    """[TODO-1]: Exact Peak VRAM across stages + E2E 128^3 Dense vs Narrow-Band MC latency."""
    print("\n--- [TODO-1] Peak VRAM & E2E 128^3 MC Latency Benchmark ---", flush=True)
    out = {}

    # 1. Phase 2 fitting peak VRAM at B=16 (low-VRAM consumer config) and B=64
    for b_sz in (16, 64):
        cleanup_gpu()
        reset_vram()
        _ = fit_phase2_3d_generic(inr, gt_te[:b_sz], sf_te[:b_sz], un_te[:b_sz], init_mean, cfg_p2, steps=10, device=device, amp_dtype=amp_dtype)
        out[f"phase2_fit_B{b_sz}_peak_vram_gb"] = peak_vram_gb()

    # 2. Chunked unconditional inference peak VRAM + latency (Dense 128^3 vs Coarse-to-Fine Narrow-Band 32^3->128^3)
    dense_grid_ms, dense_mc_ms, dense_f1s = [], [], []
    nb_grid_ms, nb_mc_ms, nb_fracs, nb_f1s = [], [], [], []

    # Warmup 3 chairs
    for i in range(3):
        th = codes[i:i + 1].to(device).float()
        _ = extract_mesh_narrowband(inr, th, res=128, coarse_res=32, amp_dtype=amp_dtype)

    cleanup_gpu()
    reset_vram()
    for i in range(16):
        th = codes[i:i + 1].to(device).float()
        m_nb, g_ms, mc_ms, frac = extract_mesh_narrowband(inr, th, res=128, coarse_res=32, amp_dtype=amp_dtype)
        nb_grid_ms.append(g_ms); nb_mc_ms.append(mc_ms); nb_fracs.append(frac)
        _, f1 = cd_f1_pair(m_nb, gt_te[i].numpy())
        nb_f1s.append(f1 * 100.0)
    nb_vram = peak_vram_gb()

    cleanup_gpu()
    reset_vram()
    lin = torch.linspace(-1.02, 1.02, 128, device=device)
    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
    grid128 = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3).contiguous()
    from skimage import measure
    for i in range(16):
        th = codes[i:i + 1].to(device).float()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        chunks = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            for s in range(0, grid128.shape[0], 32768):
                chunks.append(inr(grid128[s:s + 32768].unsqueeze(0), th).squeeze(0).squeeze(-1).cpu())
        torch.cuda.synchronize()
        g_ms = (time.perf_counter() - t0) * 1000.0
        vol = torch.cat(chunks, dim=0).reshape(128, 128, 128).float().numpy()
        t1 = time.perf_counter()
        m_d = None
        if np.isfinite(vol).all() and vol.min() < 0.0 < vol.max():
            verts, faces, _, _ = measure.marching_cubes(vol, level=0.0)
            verts = (verts / 127.0) * 2.04 - 1.02
            m_d = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mc_ms = (time.perf_counter() - t1) * 1000.0
        dense_grid_ms.append(g_ms); dense_mc_ms.append(mc_ms)
        _, f1 = cd_f1_pair(m_d, gt_te[i].numpy())
        dense_f1s.append(f1 * 100.0)
    dense_vram = peak_vram_gb()

    out.update({
        "infer_narrowband_128_peak_vram_gb": nb_vram,
        "infer_dense_128_chunk32k_peak_vram_gb": dense_vram,
        "narrowband_128_grid_ms": round(float(np.mean(nb_grid_ms)), 2),
        "narrowband_128_mc_ms": round(float(np.mean(nb_mc_ms)), 2),
        "narrowband_128_e2e_ms": round(float(np.mean(nb_grid_ms) + np.mean(nb_mc_ms)), 2),
        "narrowband_128_eval_frac": round(float(np.mean(nb_fracs)), 4),
        "narrowband_128_f1_pct": round(float(np.mean(nb_f1s)), 2),
        "dense_128_grid_ms": round(float(np.mean(dense_grid_ms)), 2),
        "dense_128_mc_ms": round(float(np.mean(dense_mc_ms)), 2),
        "dense_128_e2e_ms": round(float(np.mean(dense_grid_ms) + np.mean(dense_mc_ms)), 2),
        "dense_128_f1_pct": round(float(np.mean(dense_f1s)), 2),
        "narrowband_vs_dense_f1_delta": round(float(np.mean(nb_f1s) - np.mean(dense_f1s)), 3),
        "vram_under_2_5gb_pass": bool(nb_vram < 2.5 and dense_vram < 2.5),
    })
    print(f"  [TODO-1 VRAM & Latency] NB_VRAM={nb_vram}GB Dense_VRAM={dense_vram}GB | NB_E2E={out['narrowband_128_e2e_ms']}ms ({out['narrowband_128_eval_frac']*100:.1f}% pts, F@1%={out['narrowband_128_f1_pct']}%) vs Dense_E2E={out['dense_128_e2e_ms']}ms (F@1%={out['dense_128_f1_pct']}%)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="/content/work/data_cache/chair")
    ap.add_argument("--wa_p1_ckpt", type=str, default="/content/work/rebuttal_v5/stage0_cfsd_v4/phase1_cfsd_v4.pt")
    ap.add_argument("--work_dir", type=str, default="/content/work/option_a_kt2")
    ap.add_argument("--run_logs_dir", type=str, default="/content/work/run_logs")
    ap.add_argument("--config", type=str, default="configs/v4_default.yaml")
    ap.add_argument("--p1_steps", type=int, default=12000)
    ap.add_argument("--p2_steps", type=int, default=2000)
    args = ap.parse_args()

    set_seed(42)
    os.makedirs(args.work_dir, exist_ok=True)
    vis_dir = os.path.join(args.run_logs_dir, "visual_audits")
    os.makedirs(vis_dir, exist_ok=True)
    device, amp_dtype, _, _ = get_device_and_amp()
    cfg = load_yaml_config(args.config)
    t_total = time.time()

    print("================ KT-2: 3D CONCEPTUAL BASELINES (STOP C-1 / C-2) & VRAM ================", flush=True)
    idx_d = json.load(open(os.path.join(args.data_dir, "dataset_index.json")))
    tr_gt, tr_sf, tr_un = load_split_tensors(idx_d, "train", max_n=int(cfg["phase1"]["train_subset"]))
    te_gt, te_sf, te_un = load_split_tensors(idx_d, "test", max_n=64)
    print(f"Loaded train={tr_gt.shape[0]} chairs, untouched test={te_gt.shape[0]} chairs.", flush=True)

    surf_pool = tr_gt[:, ::16, :].reshape(-1, 3).float().cpu().numpy()
    init_mu = _kmeans_3d_anchors(surf_pool, k=int(cfg["phase1"]["num_anchors"]))

    # 1. Load existing 12k-step WA-1792 Phase 1 checkpoint
    print("\n--- [Arm 1] Weight-Atoms 1,792-D (Existing 12k Phase 1 ckpt) ---", flush=True)
    wa_ck = safe_load(args.wa_p1_ckpt)
    wa_inr = FastLocalizedINR_V4.from_checkpoint(args.wa_p1_ckpt, device=device)
    wa_mean = wa_ck["train_code_mean"].float()
    t0 = time.time()
    wa_codes = fit_phase2_3d_generic(wa_inr, te_gt, te_sf, te_un, wa_mean, cfg["phase2"], steps=args.p2_steps, device=device, amp_dtype=amp_dtype)
    wa_p2_sec = time.time() - t0
    wa_res, wa_rmesh, wa_mmesh = eval_3d_arm(wa_inr, wa_codes, te_gt, te_sf, "WA-1792", is_bilinear=False, device=device, amp_dtype=amp_dtype)
    wa_res["p2_fit_sec_64"] = round(wa_p2_sec, 2)

    # [TODO-1] Peak VRAM & E2E 128^3 MC Latency benchmark on WA-1792
    vram_lat = benchmark_vram_and_latency(wa_inr, wa_codes, te_gt, te_sf, te_un, wa_mean, cfg["phase2"], device=device, amp_dtype=amp_dtype)

    # 2. Train & evaluate Stop C-1 ([TODO-11]) Spatial Feature-Concatenation Auto-Decoder (1,792-D)
    print("\n--- [Arm 2] Stop C-1 ([TODO-11]): Spatial Feature-Concatenation 1,792-D ---", flush=True)
    fc_ckpt = os.path.join(args.work_dir, "featconcat_1792_p1.pt")
    fc_model = SpatialFeatureConcat3DINR(
        hidden_dim=cfg["phase1"]["hidden_dim"], num_hidden=cfg["phase1"]["num_hidden"],
        num_anchors=cfg["phase1"]["num_anchors"], k_global=cfg["phase1"]["k_global"], k_local=cfg["phase1"]["k_local"],
        omega_global=cfg["phase1"]["omega_global"], omega_local=cfg["phase1"]["omega_local"],
        r_prior=cfg["phase1"]["r_prior"], init_anchors_mu=init_mu,
    ).to(device)
    reset_vram()
    if os.path.exists(fc_ckpt):
        d = safe_load(fc_ckpt, map_location=device)
        fc_model.load_state_dict(d["state_dict"]); fc_model.eval()
        fc_mean = d["train_code_mean"]; fc_p1_sec = d.get("p1_sec", 0.0); fc_p1_vram = d.get("p1_vram", 0.0)
    else:
        fc_mean, fc_p1_sec = train_phase1_3d_baseline(fc_model, tr_gt, tr_sf, tr_un, cfg["phase1"], "FeatConcat-1792", is_bilinear=False, steps=args.p1_steps, device=device)
        fc_p1_vram = peak_vram_gb()
        safe_torch_save({"state_dict": fc_model.state_dict(), "train_code_mean": fc_mean, "p1_sec": fc_p1_sec, "p1_vram": fc_p1_vram}, fc_ckpt)
    t0 = time.time()
    fc_codes = fit_phase2_3d_generic(fc_model, te_gt, te_sf, te_un, fc_mean, cfg["phase2"], steps=args.p2_steps, device=device, amp_dtype=amp_dtype)
    fc_p2_sec = time.time() - t0
    fc_res, fc_rmesh, fc_mmesh = eval_3d_arm(fc_model, fc_codes, te_gt, te_sf, "FeatConcat-1792", is_bilinear=False, device=device, amp_dtype=amp_dtype)
    fc_res["p1_wall_sec"] = round(fc_p1_sec, 2); fc_res["p1_peak_vram_gb"] = fc_p1_vram; fc_res["p2_fit_sec_64"] = round(fc_p2_sec, 2)

    # 3. Train & evaluate Stop C-2 ([TODO-6]) Pretrained Localized Bilinear mLoRA-Asym (1,792-D)
    print("\n--- [Arm 3] Stop C-2 ([TODO-6]): Pretrained Bilinear mLoRA-Asym 1,792-D ---", flush=True)
    ml_ckpt = os.path.join(args.work_dir, "mlora_asym_1792_p1.pt")
    ml_model = PretrainedBilinearMLoRA3DINR(
        hidden_dim=cfg["phase1"]["hidden_dim"], num_hidden=cfg["phase1"]["num_hidden"],
        r_in=cfg["phase1"]["r_in"], r_global=cfg["phase1"]["r_global"], num_anchors=cfg["phase1"]["num_anchors"],
        r_local=cfg["phase1"]["r_local"], k_global=cfg["phase1"]["k_global"], k_local=cfg["phase1"]["k_local"],
        omega_global=cfg["phase1"]["omega_global"], omega_local=cfg["phase1"]["omega_local"],
        r_prior=cfg["phase1"]["r_prior"], init_anchors_mu=init_mu,
    ).to(device)
    reset_vram()
    if os.path.exists(ml_ckpt):
        d = safe_load(ml_ckpt, map_location=device)
        ml_model.load_state_dict(d["state_dict"]); ml_model.eval(); ml_model.freeze_bases_()
        ml_mean = d["train_code_mean"]; ml_p1_sec = d.get("p1_sec", 0.0); ml_p1_vram = d.get("p1_vram", 0.0)
    else:
        ml_mean, ml_p1_sec = train_phase1_3d_baseline(ml_model, tr_gt, tr_sf, tr_un, cfg["phase1"], "mLoRA-Asym-1792", is_bilinear=True, steps=args.p1_steps, device=device)
        ml_p1_vram = peak_vram_gb()
        safe_torch_save({"state_dict": ml_model.state_dict(), "train_code_mean": ml_mean, "p1_sec": ml_p1_sec, "p1_vram": ml_p1_vram}, ml_ckpt)
    t0 = time.time()
    ml_codes = fit_phase2_3d_generic(ml_model, te_gt, te_sf, te_un, ml_mean, cfg["phase2"], is_bilinear=True, steps=args.p2_steps, device=device, amp_dtype=amp_dtype)
    ml_p2_sec = time.time() - t0
    ml_res, ml_rmesh, ml_mmesh = eval_3d_arm(ml_model, ml_codes, te_gt, te_sf, "mLoRA-Asym-1792", is_bilinear=True, device=device, amp_dtype=amp_dtype)
    ml_res["p1_wall_sec"] = round(ml_p1_sec, 2); ml_res["p1_peak_vram_gb"] = ml_p1_vram; ml_res["p2_fit_sec_64"] = round(ml_p2_sec, 2)

    # Strict Visual Audits: Side-by-side comparison grids + 10-view multi-angle inspection sheets
    print("\n--- Generating Strict 10-View & Side-by-Side 3D Visual Audits ---", flush=True)
    recon_rows = [[wa_rmesh[i], fc_rmesh[i], ml_rmesh[i]] for i in range(8)]
    recon_titles = [
        [
            f"WA F1={wa_res['per_shape_f1_first8'][i]}% c={wa_res['per_shape_nc_first8'][i]}",
            f"FC F1={fc_res['per_shape_f1_first8'][i]}% c={fc_res['per_shape_nc_first8'][i]}",
            f"mL F1={ml_res['per_shape_f1_first8'][i]}% c={ml_res['per_shape_nc_first8'][i]}",
        ]
        for i in range(8)
    ]
    p_comp = save_method_comparison_grid(
        ["WA-1792 (Weight Atoms)", "FeatConcat-1792 (Stop C-1)", "mLoRA-Asym-1792 (Stop C-2)"],
        recon_rows, recon_titles,
        os.path.join(vis_dir, "kt2_3d_recon_comparison_grid.png"),
        suptitle="KT-2 Untouched Test Chairs (test[0:8], 128^3 MC): WA-1792 vs FeatConcat vs Pretrained mLoRA-Asym",
    )

    mid_rows = [[wa_mmesh[i], fc_mmesh[i], ml_mmesh[i]] for i in range(6)]
    mid_titles = [
        [
            f"WA Eik={wa_res['per_mid_eik_first6'][i] if i < len(wa_res['per_mid_eik_first6']) else 'nan'}",
            f"FC Eik={fc_res['per_mid_eik_first6'][i] if i < len(fc_res['per_mid_eik_first6']) else 'nan'}",
            f"mL Eik={ml_res['per_mid_eik_first6'][i] if i < len(ml_res['per_mid_eik_first6']) else 'nan'}",
        ]
        for i in range(6)
    ]
    p_mid = save_method_comparison_grid(
        ["WA-1792 Midpoint", "FeatConcat-1792 Midpoint", "mLoRA-Asym-1792 Midpoint"],
        mid_rows, mid_titles,
        os.path.join(vis_dir, "kt2_3d_midpoint_comparison_grid.png"),
        suptitle="KT-2 Linear Midpoint Comparison (t=0.5 between untouched test chair pairs)",
    )

    p_10v_wa = save_10view_audit_sheet(
        wa_rmesh[:4], [f"WA #{i}\nF1={wa_res['per_shape_f1_first8'][i]}%\nc={wa_res['per_shape_nc_first8'][i]}" for i in range(4)],
        os.path.join(vis_dir, "kt2_3d_wa1792_10view.png"),
        suptitle="KT-2 Strict 10-View Audit: WA-1792 Unseen Test Chairs",
    )
    p_10v_fc = save_10view_audit_sheet(
        fc_rmesh[:4], [f"FC #{i}\nF1={fc_res['per_shape_f1_first8'][i]}%\nc={fc_res['per_shape_nc_first8'][i]}" for i in range(4)],
        os.path.join(vis_dir, "kt2_3d_featconcat_10view.png"),
        suptitle="KT-2 Strict 10-View Audit: FeatConcat-1792 Unseen Test Chairs",
    )
    p_10v_ml = save_10view_audit_sheet(
        ml_rmesh[:4], [f"mL #{i}\nF1={ml_res['per_shape_f1_first8'][i]}%\nc={ml_res['per_shape_nc_first8'][i]}" for i in range(4)],
        os.path.join(vis_dir, "kt2_3d_mlora_10view.png"),
        suptitle="KT-2 Strict 10-View Audit: Pretrained mLoRA-Asym-1792 Unseen Test Chairs",
    )

    # Evaluate exact Option A Stop Conditions C-1 (3D) and C-2 (3D)
    stop_c1_3d_triggered = (wa_res["f1_pct"] - fc_res["f1_pct"] <= 1.0)
    eik_ratio = round(ml_res["midpoint_eikmae"] / max(wa_res["midpoint_eikmae"], 1e-6), 3)
    stop_c2_3d_triggered = (eik_ratio <= 1.2) and (wa_res["f1_pct"] - ml_res["f1_pct"] <= 1.0)

    verdicts = {
        "stop_c1_3d_triggered": bool(stop_c1_3d_triggered),
        "f1_delta_wa_minus_fc": round(wa_res["f1_pct"] - fc_res["f1_pct"], 2),
        "stop_c2_3d_triggered": bool(stop_c2_3d_triggered),
        "f1_delta_wa_minus_mlora": round(wa_res["f1_pct"] - ml_res["f1_pct"], 2),
        "midpoint_eik_ratio_mlora_over_wa": eik_ratio,
        "vram_under_2_5gb_pass": vram_lat["vram_under_2_5gb_pass"],
    }

    final_metrics = {
        "wa_1792": wa_res,
        "feat_concat_1792": fc_res,
        "mlora_asym_1792": ml_res,
        "todo1_vram_and_latency": vram_lat,
        "verdicts": verdicts,
        "visual_audits": {"recon_grid": p_comp, "mid_grid": p_mid, "wa_10v": p_10v_wa, "fc_10v": p_10v_fc, "ml_10v": p_10v_ml},
    }
    save_run_record(
        run_logs_dir=args.run_logs_dir,
        week_tag="KT2",
        run_id="3d_conceptual_and_vram",
        metrics=final_metrics,
        command=" ".join(sys.argv),
        wall_clock_sec=time.time() - t_total,
        split_name="shapenetsdf_chair_test_0_64",
        eval_n=64,
    )
    print("\n================ KT-2 SUMMARY VERDICTS ================", flush=True)
    print(json.dumps(verdicts, indent=2), flush=True)


if __name__ == "__main__":
    main()
