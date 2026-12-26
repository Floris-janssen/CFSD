"""Comprehensive CPU unit & CLI smoke tests for the unconditional TMLR pipeline."""
import math
import subprocess
import sys
import numpy as np
import pytest
import torch
import yaml

from cfsd.models.uncond_dit_1d import UncondSpectralDiT1D, sample_euler_ode, sample_heun_ode
from cfsd.option_a.kt2_3d_conceptual_and_vram import PretrainedBilinearMLoRA3DINR
from cfsd.tmlr.metrics_unitcube import (
    compute_mmd_cov_1nna_unitcube,
    pairwise_chamfer_unitcube,
    to_unit_cube,
    voxel_jsd_28_unitcube,
)
from cfsd.tmlr.tmlr_tier2_stage1a_warning import MergedMLoRAWrapper, expand_mlora_merged_flat
from cfsd.tmlr.tmlr_tier2_stage2a_global_wa import GlobalWA1792INR


def test_metrics_unitcube_properties():
    rng = np.random.default_rng(0)
    pts_nat = rng.uniform(-1.0, 1.0, size=(12, 256, 3)).astype(np.float32)
    pts_uc = to_unit_cube(pts_nat)
    assert np.all(np.abs(pts_uc) <= 0.5001)
    assert np.allclose(pts_uc, 0.5 * pts_nat)

    jsd_self = voxel_jsd_28_unitcube(pts_uc, pts_uc)
    assert 0.0 <= jsd_self < 1e-6

    pts_other = to_unit_cube(rng.uniform(-1.0, 1.0, size=(12, 256, 3)).astype(np.float32))
    jsd_diff = voxel_jsd_28_unitcube(pts_uc, pts_other)
    assert 0.0 <= jsd_diff <= math.log(2.0) + 1e-6

    M_gg = pairwise_chamfer_unitcube(pts_uc, pts_uc, device="cpu")
    mmd, cov, nna = compute_mmd_cov_1nna_unitcube(M_gg, M_gg, M_gg)
    assert mmd < 1e-6
    assert abs(cov - 1.0) < 1e-6
    assert 0.0 <= nna <= 1.0


def test_uncond_dit_and_ode_samplers_cpu():
    torch.manual_seed(0)
    dit = UncondSpectralDiT1D(n_tokens=8, tok_dim=4, dim=32, depth=2, heads=4)
    z0 = torch.randn(3, 32)
    out_h = sample_heun_ode(dit, z0, steps=4, amp_dtype=torch.float32)
    out_e = sample_euler_ode(dit, z0, steps=4, amp_dtype=torch.float32)
    assert out_h.shape == z0.shape and torch.isfinite(out_h).all()
    assert out_e.shape == z0.shape and torch.isfinite(out_e).all()


def test_whiten_p_invariance_zero_vae_svd():
    torch.manual_seed(1)
    X_tr = torch.randn(80, 32)
    X_va = torch.randn(20, 32)
    w_ref = torch.linspace(0.5, 2.0, 32)
    _, S_s, Vh = torch.linalg.svd(X_tr * w_ref.unsqueeze(0), full_matrices=False)
    V_k = Vh[:12]
    sigma_k = (S_s[:12] / math.sqrt(79)).clamp_min(1e-4)
    recs = {}
    for p in (0.0, 0.5, 1.0):
        W_enc = (V_k * w_ref.unsqueeze(0)) / sigma_k.pow(p).unsqueeze(1)
        W_dec = (V_k.T * sigma_k.pow(p).unsqueeze(0)) / w_ref.unsqueeze(1)
        recs[p] = (X_va @ W_enc.T) @ W_dec.T
    assert (recs[0.5] - recs[0.0]).abs().max().item() < 1e-5
    assert (recs[1.0] - recs[0.0]).abs().max().item() < 1e-5


def test_global_wa1792_forward_cpu():
    torch.manual_seed(2)
    m = GlobalWA1792INR(hidden_dim=64, num_hidden=2, r_in=8, r_g=16, k_global=32)
    pts = torch.randn(2, 16, 3) * 0.4
    alpha = torch.randn(2, 32) * 0.1
    y = m(pts, alpha)
    assert y.shape == (2, 16, 1) and torch.isfinite(y).all()


def test_merged_mlora_wrapper_exact_equivalence():
    torch.manual_seed(3)
    mu = torch.randn(4, 3) * 0.3
    ml = PretrainedBilinearMLoRA3DINR(
        hidden_dim=64, num_hidden=2, r_in=8, r_global=8, num_anchors=4, r_local=4,
        k_global=32, k_local=16, init_anchors_mu=mu,
    )
    ml.eval()
    wrap = MergedMLoRAWrapper(ml).eval()
    pts = torch.randn(2, 24, 3) * 0.4
    codes = torch.randn(2, ml.code_dim) * 0.1
    with torch.no_grad():
        y_orig = ml(pts, codes)
        merged = expand_mlora_merged_flat(ml, codes)
        y_wrap = wrap(pts, merged)
    err = (y_orig - y_wrap).abs().max().item()
    assert err < 1e-5, f"MergedMLoRAWrapper mismatch: {err}"


def test_tmlr_uncond_yaml_and_cli_help():
    cfg = yaml.safe_load(open("configs/tmlr_uncond.yaml", encoding="utf-8"))
    for k in ("dataset", "phase1", "phase1_direct_wa512", "phase2", "phase3", "phase4", "evaluation"):
        assert k in cfg
    mods = [
        "cfsd.tmlr.tmlr1_full64_rep_and_vae",
        "cfsd.tmlr.tmlr1b_matched_n1024_control",
        "cfsd.tmlr.tmlr2_full64_dit_reflow_edit",
        "cfsd.tmlr.tmlr3_multicat_1000_100",
        "cfsd.tmlr.tmlr4_external_baselines",
        "cfsd.tmlr.tmlr_rev2_close_gaps",
        "cfsd.tmlr.tmlr_tier2_stage1a_warning",
        "cfsd.tmlr.tmlr_tier2_stage1b_calibrations",
        "cfsd.tmlr.tmlr_tier2_stage2a_global_wa",
    ]
    for mod in mods:
        rc = subprocess.call([sys.executable, "-m", mod, "--help"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert rc == 0, f"{mod} --help failed with rc={rc}"
