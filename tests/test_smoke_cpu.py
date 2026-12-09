"""Fast CPU unit tests (run locally in Antigravity before pushing to GitHub/Colab)."""
import numpy as np
import torch
import trimesh
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4, LocalizedCanonicalINR_V4
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.models.phase4_spectral_dit import TextCondLatentDiT1D_V4
from cfsd.models.sampler import sample_ode_v4
from cfsd.render import render_shaded_mesh_pil


def test_localized_inr_orthonormality_and_linearity():
    for core_mode, r_g, r_l in [("svd_diag", 16, 12), ("dense", 8, 6)]:
        inr = LocalizedCanonicalINR_V4(
            hidden_dim=64, num_hidden=2, r_in=8, r_global=r_g, num_anchors=4, r_local=r_l, core_mode=core_mode
        )
        r_tot = r_g + 4 * r_l
        U_in, Us, Vs = inr.get_ortho_bases()
        assert torch.allclose(U_in.T @ U_in, torch.eye(8), atol=1e-4)
        for U, V in zip(Us, Vs):
            assert torch.allclose(U.T @ U, torch.eye(r_tot), atol=1e-4)
            assert torch.allclose(V.T @ V, torch.eye(r_tot), atol=1e-4)

        pts = torch.randn(2, 16, 3)
        codes = torch.randn(2, inr.code_dim, requires_grad=True)
        out = inr(pts, codes)
        assert out.shape == (2, 16, 1) and torch.isfinite(out).all()
        out.sum().backward()
        assert codes.grad is not None and torch.isfinite(codes.grad).all()

        # Export frozen evaluator and verify exact numerical match
        ck = inr.export_frozen_checkpoint()
        fast = FastLocalizedINR_V4(ck["model_state_dict"], ck["model_config"])
        with torch.no_grad():
            diff = (inr(pts, codes.detach()) - fast(pts, codes.detach())).abs().max().item()
        assert diff < 1e-5


def test_vae_and_dit_and_sampler_shapes():
    vae = SVDSkipFisherKLVAE(input_dim=256, latent_tokens=32, latent_ch=16, hidden_dim=128)
    x = torch.randn(4, 256)
    rec, z, aux = vae(x)
    assert rec.shape == (4, 256) and z.shape == (4, 32, 16)
    c_pred = vae.predict_clip(aux["mu"])
    assert c_pred.shape == (4, 512)

    dit = TextCondLatentDiT1D_V4(num_tokens=16, token_dim=32, hidden_size=96, depth=2, num_heads=4, perceiver_queries=4)
    s3_mock = {
        "lat_mean": torch.zeros(32, 16),
        "lat_std": torch.ones(32, 16),
        "va_mu": torch.randn(4, 32, 16),
        "ch_energy": torch.ones(32, 16),
    }
    zg, ms = sample_ode_v4(
        dit, torch.randn(2, 512), torch.randn(2, 12, 768), torch.ones(2, 12, dtype=torch.uint8),
        s3_mock, mode="interval_apg", steps=3, batch_size=2,
    )
    assert zg.shape == (2, 16, 32) and torch.isfinite(zg).all() and ms >= 0.0


def test_shaded_triangle_renderer():
    box = trimesh.creation.box(extents=(0.8, 0.8, 0.8))
    img = render_shaded_mesh_pil(box, img_size=96, ssaa=1)
    assert img.size == (96, 96)
    arr = np.asarray(img)
    assert arr.std() > 5.0  # Non-blank shaded mesh rendered
