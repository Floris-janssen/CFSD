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
│   ├── CFSD_V4_RESEARCH_ROADMAP_AND_POSTMORTEM.md
│   └── EXPERIMENT_AND_FAILURE_LEDGER.md # Permanent ledger of every Gate 0–5 run (pass & fail)
├── formal/                              # Machine-checked Lean 4 proofs (5 core theorems, zero sorrys)
│   └── CFSD/{LinAlg,GaugeIsometry,LinearConvexity,FisherCompression}.lean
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
│       ├── gate2_pilot.py               # Gate 2: Pilot & zero-VAE 512-D Fisher-SVD projection floor
│       ├── gate3_vae_contract.py        # Gate 3: Full Phase 1+2 -> Stage 3 512-D Spectral VAE
│       ├── gate4_dit_suite.py           # Gate 4: Stage 4A/4B DiT, 3-seed N=256, Reflow-2, Hero-48, 4-Arm Gauge
│       └── gate5_multicategory.py       # Gate 5: Zero-tuning Airplanes & Tables generalization proof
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

# Gate 4: Stage 4A Uncond -> Stage 4B Warm Dual DiT -> 3-Seed N=256, Reflow-2, Editing, Hero-48 & 4-Arm Gauge
python -m cfsd.gates.gate4_dit_suite --drive_root <DATA_ROOT>

# Gate 5: Zero-tuning multi-category generalization proof (Airplanes + Tables)
python -m cfsd.gates.gate5_multicategory --drive_root <DATA_ROOT> --categories airplane table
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

### Verified Results vs. Earlier Iterations (`ShapeNetSDF` Chairs)

| Metric | v1 | v2.0 ($D=384$) | v3 ($D=256$ Global) | **v4 Verified (`1,792-D` Weight Atoms)** |
| :--- | :---: | :---: | :---: | :---: |
| Phase 2 Unseen `F@1%` / `uCD2` | ~80% / `3.0e-4` | 85.9% / `1.78e-4` | 89.9% / `0.99e-4` | **90.38% / `1.25e-4`** (`N=170`, `4.2×` fewer dims) |
| Phase 2 `512-D` Unseen SVD Var | 64.8% | 58.6% | 51.3% | **79.37%** (`90.43%` full train) |
| Zero-VAE `512-D` SVD Unseen `F@1%` | — | — | — | **80.78%** (`Eik = 0.123`) |
| Stage 3 Unseen `F@1%` / `Val IoU` | 65.0% / 85% | 54.1% / 66.9% | 50.7% / 63.6% | **85.59% / 87.82%** (`+34.9 pts` vs. v3!) |
| Phase 4 $N=256$ `1-NNA` ($128^3$, 3-seed) | 59.4% | 64.2% | 61.5% | **56.70% ± 1.06%** (`JSD_28 = 0.0158`) |
| Phase 4 Reflow-2 `NFE=2` / `NFE=4` (`N=128`) | — | — | — | **51.17% / 51.95% `1-NNA`**, **61.7% / 63.3% `1-Comp`** (`2.22 / 4.90 ms/chair`) |
| 4-Arm Gauge Proof: `SDF L1` / `MidEik` | — | — | — | **CFSD `0.00468 / 0.171`** vs. mLoRA-Asym `0.00976 / 0.485`, LoRA `0.00918 / 0.565` |
| Zero-Tuning Airplanes / Tables `P2 F@1%` (`1-Comp`) | — | — | — | **91.78% (`87.5%`)** / **81.00% (`81.2%`)** |

All 5 core linear-algebraic and compression theorems (Frobenius isometry, exact convexity vs. bilinear LoRA cross-terms, anchor spatial leakage, Fisher-Riemannian SVD optimality, and Lipschitz/APG bounds) are machine-checked in Lean 4 under `formal/` (`lake build`, zero `sorry`s). Full run-by-run history and ablations are logged in [docs/EXPERIMENT_AND_FAILURE_LEDGER.md](docs/EXPERIMENT_AND_FAILURE_LEDGER.md).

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
