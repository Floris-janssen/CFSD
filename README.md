# CFSD: Canonical Frame Spectral Diffusion

**Spatially-Localized, Gauge-Free 3D Weight-Space Diffusion with a Fisher-Riemannian Spectral Bottleneck.**

CFSD is a 3D generative modeling framework for continuous Signed Distance Functions (SDFs) on `EPFL-IVRL/ShapeNetSDF`. Instead of diffusing unaligned neural network weights (which suffer from permutation and scaling symmetries) or flat auto-decoder latents, CFSD decomposes 3D shape generation into three structured stages:

1. **Spatially-Localized Gauge-Free Canonical Weight Space (Phases 1–2):**
   A shared frozen Implicit Neural Representation (INR) base frame with QR-orthonormal projections $(U_l, V_l)$ and $M = 8$ unsupervised 3D Gaussian spatial anchor envelopes $\{g_m(x)\}_{m=1}^M$. Fixing $(U_l, V_l)$ eliminates neuron permutation ($S_D$) and bilinear ($GL(r)$) gauge symmetries, while spatial anchors isolate fine local geometry (e.g., caster wheels, thin legs, armrests, airplane wings) without category-specific heuristics.
2. **Fisher-Riemannian 512-D Spectral VAE (Phase 3):**
   Raw neural-field weight space is non-Euclidean with respect to 3D surface geometry. A semi-whitened ($p = 0.50$) Fisher-SVD skip KL-VAE—trained with curvature/thin-slab adaptive 3D SDF supervision and CLIP semantic alignment on coarse tokens—compresses canonical weight cores into a geometry-aligned, coarse-to-fine ordered `512-D` (`32×16`) spectral latent space.
3. **Spectral Flow Matching DiT (Phase 4):**
   A `16×32` Diffusion Transformer trained with spectral energy-weighted Rectified Flow in two stages: unconditional prior warmup (Stage 4A) followed by warm-started dual text conditioning (Stage 4B, combining pooled OpenCLIP via adaLN-Zero with an 8-query Perceiver Resampler over Flan-T5 tokens). Supports second-order Heun ODE sampling with Autoguidance, Limited-Interval APG, and soft-release coarse-to-fine part editing.

For the complete mathematical derivation, 36-item ablation/failure postmortem (v0–v3), and literature review, see [docs/CFSD_V4_RESEARCH_ROADMAP_AND_POSTMORTEM.md](docs/CFSD_V4_RESEARCH_ROADMAP_AND_POSTMORTEM.md).

---

## Repository Layout

```text
CFSD/
├── pyproject.toml                       # Package definition (cfsd==4.0.0)
├── configs/
│   └── v4_default.yaml                  # Hyperparameters and evaluation gate thresholds
├── docs/
│   └── CFSD_V4_RESEARCH_ROADMAP_AND_POSTMORTEM.md
├── cfsd/
│   ├── io_utils.py                      # Atomic checkpoint I/O, AMP helpers, experiment registry
│   ├── metrics.py                       # Marching Cubes, uCD2, F@1%, Eikonal MAE, MMD/COV/1-NNA, JSD
│   ├── render.py                        # Pure-NumPy/Pillow anti-aliased solid-triangle mesh renderer
│   ├── models/
│   │   ├── phase1_localized_inr.py      # LocalizedCanonicalINR_V4 & FastLocalizedINR_V4
│   │   ├── phase3_spectral_vae.py       # SVDSkipFisherKLVAE with CLIP semantic alignment head
│   │   ├── phase4_spectral_dit.py       # TextCondLatentDiT1D_V4 (Perceiver-T5) & EMAModel
│   │   └── sampler.py                   # Heun ODE sampler (uncond, pure_vc, autoguidance, interval_apg)
│   ├── trainers/
│   │   ├── phase1_trainer.py            # Phase 1 localized base frame trainer
│   │   ├── phase2_fitter.py             # Fused AMP + tetrahedral FD Eikonal + FP32 diagonal Fisher
│   │   ├── phase3_trainer.py            # Fisher-SVD VAE + thin-slab 3D surface distillation
│   │   └── phase4_trainer.py            # Stage 4A unconditional & Stage 4B warm-started text DiT
│   └── gates/
│       ├── gate0_render_audit.py        # Gate 0: Shaded triangle-mesh visual audit
│       ├── gate1_base_contract.py       # Gate 1: Base INR noise tolerance, locality & convexity tests
│       ├── gate2_pilot.py               # Gate 2: ~600-shape pilot & zero-VAE 512-D Fisher-SVD floor
│       ├── gate3_vae_contract.py        # Gate 3: Full Phase 1+2 -> Stage 3 VAE evaluation
│       └── gate4_dit_suite.py           # Gate 4: Stage 4A -> 4B -> sampler sweep & 3D benchmarks
├── tests/
│   └── test_smoke_cpu.py                # Fast CPU unit tests
└── notebooks/
    └── colab_runner.ipynb               # Lightweight Google Colab GPU runner
```

---

## Installation

Requires Python 3.10+ and PyTorch.

```bash
git clone https://github.com/Floris-janssen/CFSD.git
cd CFSD
pip install -e .
```

For optional text-conditioning utilities (`open-clip-torch`, `transformers`, `sentencepiece`, `huggingface-hub`, `pyarrow`):

```bash
pip install -e ".[text]"
```

### Verify Installation (CPU Smoke Tests)

```bash
python -m pytest -q tests/test_smoke_cpu.py
```

This verifies QR basis orthonormality, exact numerical parity between `LocalizedCanonicalINR_V4` and `FastLocalizedINR_V4`, VAE/DiT/sampler forward shapes, and the solid-triangle mesh renderer.

---

## Reproducing the Pipeline

CFSD v4 is organized into five sequential, contract-gated stages (`cfsd/gates/`). Each stage writes its metrics to `<drive_root>/cfsd_shapenetsdf_v4/benchmarks/*.json`, shaded mesh galleries to `figures/*.png`, and logs completion status in `v4_registry.json`. Downstream stages verify that the preceding gate passed before starting.

### Expected Data Layout

Pass `--drive_root <DATA_ROOT>` pointing to a directory containing cached `EPFL-IVRL/ShapeNetSDF` shards and Cap3D text embeddings:

```text
<DATA_ROOT>/
├── cfsd_shapenetsdf_v2_full/
│   ├── data_cache/{dataset_index.json, train/shard_*.pt, val/shard_*.pt}
│   ├── text_embeddings/cfsd_v2_captions_and_tags.json
│   └── v21_autonomous/text_v21/cfsd_v21_clean_text_72t.pt
└── cfsd_shapenetsdf_v4/                 # Created automatically during execution
```

### Running Each Stage

```bash
# Gate 0: Shaded triangle-mesh visual yardstick (optional, audits prior v3 checkpoints if present)
python -m cfsd.gates.gate0_render_audit --drive_root <DATA_ROOT>

# Gate 1: Phase 1 localized anchor base frame pilot (~5 min on T4)
python -m cfsd.gates.gate1_base_contract --drive_root <DATA_ROOT>

# Gate 2: ~600-shape Phase 2 pilot & zero-VAE 512-D Fisher-SVD projection floor (~10–15 min)
python -m cfsd.gates.gate2_pilot --drive_root <DATA_ROOT>

# Gate 3: Full Phase 1 + Phase 2 refit (shard-resumable) -> Stage 3 512-D Spectral VAE (~80 min)
python -m cfsd.gates.gate3_vae_contract --drive_root <DATA_ROOT>

# Gate 4: Stage 4A Uncond -> Stage 4B Warm Dual DiT -> Sampler Sweep & 3D Benchmark (~60–90 min)
python -m cfsd.gates.gate4_dit_suite --drive_root <DATA_ROOT>
```

You can also run the same stages on a Google Colab GPU using [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb).

---

## Stage Contracts & Target Benchmarks

| Stage | Verification Criteria (`configs/v4_default.yaml`) |
| :--- | :--- |
| **Gate 1 (Base Frame)** | `max(w_base_fro) <= 13.0`, `+15%` code-noise `1-Comp >= 70%`, spatial locality leak ratio `<= 0.12`, linear midpoint `EikMAE <= 0.24` |
| **Gate 2 (Pilot Cores)** | Unseen `F@1% >= 85%`, zero-VAE `512-D` Fisher-SVD unseen `F@1% >= 70%` & `ValVar >= 72%`, archetype cosine gap `>= +0.10` |
| **Gate 3 (Spectral VAE)** | Unseen 16-shape `F@1% >= 75%`, `Val IoU >= 80%`, `+15%` noisy-latent `1-Comp >= 65%` |
| **Gate 4 (Spectral DiT)** | 3D distributional evaluation (`1-NNA`, `COV`, `MMD`, `JSD_28`, `1-Comp`, `EikMAE`) across `pure_vc`, `autoguidance`, and `interval_apg` |

### Target Performance vs. Earlier Iterations

| Metric | v1 | v2.0 ($D=384$) | v3 ($D=256$ Global) | **v4 Target** |
| :--- | :---: | :---: | :---: | :---: |
| Phase 2 Unseen `F@1%` / `uCD2` | ~80% / `3.0e-4` | 85.9% / `1.78e-4` | 89.9% / `0.99e-4` | **$\ge 90\%$ / $\le 1.0\times 10^{-4}$** |
| Phase 2 `512-D` Unseen SVD Var | 64.8% | 58.6% | 51.3% | **$\ge 75\%$** |
| Stage 3 Unseen `F@1%` / `Val IoU` | 65.0% / 85% | 54.1% / 66.9% | 50.0% / 63.6% | **$\ge 78\%$ / $\ge 84\%$** |
| Phase 4 $N=256$ `1-NNA` ($128^3$) | 59.4% | 64.2% | 61.5% | **$\le 55.0\%$** |
| Phase 4 $N=256$ `1-Comp` (`mc`) | 48.2% (2.14) | 31.1% (3.20) | 46.7% (2.40) | **$\ge 60\%$ ($\le 1.90$)** |
| Hero 48 CLIP `R@1` / `R@3` | 25.0% / 56.3% | 20.8% / 43.8% | 37.5% / 62.5% | **$\ge 42\%$ / $\ge 68\%$** |

---

## Key References

- **HyperDiffusion** — Erkoç et al., *ICCV 2023*
- **Weight Space Representation Learning via Neural Field Adaptation (`mLoRA-Asym`, `ShapeNetSDF`)** — Yang, Salzmann, & Süsstrunk, *CVPR 2026*
- **Spatial Functa** — Bauer et al., *ICML 2023*
- **VA-VAE (Reconstruction vs. Generation in Latent Diffusion)** — Yao, Yang, & Wang, *CVPR 2025*
- **Rectified Flow** — Liu, Gong, & Liu, *ICLR 2023*
- **Autoguidance** — Karras et al., *NeurIPS 2024*
- **Limited-Interval Guidance** — Kynkäänniemi et al., *NeurIPS 2024*
- **Adaptive Projected Guidance (APG)** — Sadat, Hilliges, & Weber, *ICLR 2025*
