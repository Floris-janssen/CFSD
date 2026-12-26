# Resolving Compression Collapse in Spatially-Localized Weight-Space 3D Signed Distance Functions

Code, raw experiment logs, figure generators, and the full LaTeX manuscript ([`paper_tmlr/main.pdf`](paper_tmlr/main.pdf)) for our empirical design-space and low-VRAM efficiency study on **unconditional weight-space 3D SDF representation, compression, and flow-matching generation**.

Global sinusoidal implicit neural representations (INRs) suffer severe *compression collapse* when projected into compact latent spaces (e.g., 512-D). On `EPFL-IVRL/ShapeNetSDF` Chairs (**5,422 train / 677 unseen validation**, locked `unit_cube_[-0.5,0.5]` evaluation at $128^3$ narrowband Marching Cubes), we diagnose three coupled causes—cross-layer Fourier phase interference, nullspace/bilinear cross-term drift, and isotropic weight-vs-surface sensitivity mismatch—and evaluate two low-VRAM unconditional weight-atom paradigms built on a frozen 3-layer base INR ($D{=}384$, $\omega \le 11.5$) with QR-orthonormal atom dictionaries and $M{=}8$ bounded, unnormalized 3D Gaussian spatial anchors:

1. **Two-Stage `WA-1792 -> 512-D Skip KL-VAE`** — 1,792-D linear orthonormal weight-atom codes compressed with dataset-averaged diagonal Gauss-Newton sensitivity scaling ($D_F$) and thin-slab 3D SDF distillation ($\mathcal{L}_{\mathrm{3D}}$).
2. **Zero-VAE `Direct-WA-512`** — a direct 512-D orthonormal weight-atom dictionary feeding the 1D Flow Matching DiT without any Stage 2 VAE.

---

## Key Verified Results (`unit_cube_[-0.5,0.5]`, $128^3$ NB MC)

### Unseen 677-Chair Reconstruction & 512-D Compression (Table 2)

| Method / Ablation | Dim | $N_{\mathrm{tr}}$ | Clean F@1% ($\uparrow$) | uCD$_2{\times}10^4$ ($\downarrow$) | IoU ($\uparrow$) | 1-Comp ($\uparrow$) | Noise15 F@1% ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Global Dense ($D{=}256$, no anchors) $\to$ VAE | 512 | 1,024 | 63.70% | 5.638 | 54.25% | 66.32% | 54.38% |
| `WA-1792` $\to$ VAE (matched $N_{\mathrm{tr}}{=}1{,}024$ ctrl) | 512 | 1,024 | **81.29%** | **2.650** | **67.58%** | **67.80%** | **66.36%** |
| Zero-VAE Linear SVD-512 ($D_F{=}I$, $\gamma{=}0.00$) | 512 | 5,422 | 72.47% | 3.569 | 59.78% | 67.21% | — |
| Zero-VAE Linear SVD-512 (GN, $\gamma{=}0.50$) | 512 | 5,422 | **84.85%** | **1.936** | **71.36%** | **73.86%** | — |
| `WA-1792` $\to$ VAE ($D_F{=}I$, $p{=}0.50$, $\mathcal{L}_{\mathrm{3D}}$) | 512 | 5,422 | 80.69% | 2.410 | 67.00% | 70.46% | 66.76% |
| `WA-1792` $\to$ VAE ($D_F$, $p{=}0.50$, $\mathcal{L}_{\mathrm{3D}}{=}0$) | 512 | 5,422 | 84.52% | 1.950 | 71.03% | 72.97% | 68.71% |
| **`WA-1792` $\to$ VAE ($D_F$, $p{=}0.50$, $\mathcal{L}_{\mathrm{3D}}$)** | 512 | 5,422 | **85.71%** | **1.793** | 72.51% | 74.00% | 69.94% |
| **`Direct-WA-512` (Zero VAE)** | 512 | 2,048 | 85.29% | 1.973 | **75.59%** | **86.56%** | **81.74%** |

At matched $N_{\mathrm{tr}}{=}1{,}024$, `WA-1792` lifts unseen 512-D SVD variance from **38.62%** (Global Dense) to **70.11%** unweighted / **80.43%** GN-weighted.

### Matched 1,792-D $\to$ 512-D SVD Compression (`test[0:64]`, Same Anchors & $\omega \le 11.5$, Table 3c)

| Method (Raw $(A,B)$ for `mLoRA-Asym`) | P2 1,792-D F@1% | Unwt 512-D F@1% | GN 512-D F@1% ($\pm$SE) | GN uCD$_2$/IoU | GN 1C / Eik | Drop |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pretrained `mLoRA-Asym` (1,792-D) | 87.41% | 58.41% | 67.51% ($\pm$1.92) | 5.79 / 57.18% | 71.88% / 0.1619 | **-19.90 pt** |
| Feature Concatenation (1,792-D) | 86.37% | **77.63%** | 80.50% ($\pm$1.60) | 2.61 / 68.39% | **81.25% / 0.1216** | -5.87 pt |
| **`WA-1792` (Ours, Linear)** | **89.69%** | 71.30% | **83.17% ($\pm$1.33)** | **2.21 / 68.82%** | 71.88% / 0.1308 | -6.52 pt |

### Unconditional 1D Flow Matching & 2-Rectified Flow (3-Seed $N{=}256$, Table 5 & Table 6)

| Representation / Sampler | $N_{\mathrm{tr}}$ | Steps | Lat. ms | E2E ms | 1-NNA ($\to 50\%$) | COV ($\uparrow$) | MMD$\times 10^3$ | 1-Comp ($\uparrow$) | Near-Copy (Table 6) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GlobalDense-7441` $\to$ VAE | 1,024 | 30k | 21.08 | 115.98 | 59.31 $\pm$ 4.52% | 50.91 $\pm$ 0.18% | 2.559 $\pm$ 0.024 | 80.99 $\pm$ 0.37% | 82.0% ($d_{\mathrm{tr1024}}{=}0.786$) |
| 2-Stage VAE ($D_F, p{=}1.00$) | 5,422 | 25k | 21.25 | 191.87 | 63.41 $\pm$ 1.85% | 45.57 $\pm$ 1.02% | 2.961 $\pm$ 0.089 | 54.95 $\pm$ 3.70% | — |
| 2-Stage VAE ($D_F, p{=}0.50$) | 5,422 | 50k | 21.48 | 189.49 | 59.24 $\pm$ 1.13% | 47.01 $\pm$ 2.08% | 2.397 $\pm$ 0.026 | 80.47 $\pm$ 1.77% | **55.5%** ($d_{\mathrm{tr1024}}{=}1.607$) |
| **2-Stage VAE ($D_F, p{=}0.00$)** | 5,422 | 50k | 22.51 | 193.96 | **54.69 $\pm$ 1.37%** | **50.91 $\pm$ 2.39%** | **2.374 $\pm$ 0.026** | 82.55 $\pm$ 2.26% | 81.6% ($d_{\mathrm{tr1024}}{=}1.756$) |
| **`Direct-WA-512` (Zero VAE)** | 5,422 | 50k | 22.23 | 191.64 | 56.12 $\pm$ 1.86% | 48.31 $\pm$ 1.12% | 2.447 $\pm$ 0.074 | **86.33 $\pm$ 0.84%** | 69.5% ($d_{\mathrm{tr1024}}{=}1.685$) |
| `Direct-WA-512` RF2 (NFE=2) | 5,422 | 15k | **0.73** | 167.00 | 62.57 $\pm$ 2.25% | 43.10 $\pm$ 2.12% | 2.516 $\pm$ 0.067 | 89.59 $\pm$ 3.50% | — |
| **`Direct-WA-512` RF2 (NFE=4)** | 5,422 | 15k | **1.48** | 167.82 | 61.39 $\pm$ 1.70% | 42.97 $\pm$ 1.39% | 2.509 $\pm$ 0.070 | **89.97 $\pm$ 1.58%** | — |

### Measured VRAM Profile (Table 1)
- Individual core stages: **$\le 2.70$ GB** (`Phase 1`: 1.76 GB, `Phase 2 B=16`: 0.71 GB / `B=64`: 2.70 GB, `Stage 2 Skip VAE`: 1.36 GB, `H=384 1D DiT`: 1.08–1.60 GB).
- Multi-arm evaluation scripts: 2.88–2.92 GB; wide `H=512` DiT teacher: 3.58 GB max; auxiliary 2D CIFAR-10 conceptual testbed: 4.47 GB.
- Narrowband $32^3{\to}128^3$ Marching Cubes inference: **0.47 GB**, **133.9 ms/shape** (L4 BF16).

---

## Installation

```bash
git clone https://github.com/Floris-janssen/CFSD.git
cd CFSD
python -m pip install -e .
```

## Reproducing the TMLR Paper

All hyperparameters are documented in [`configs/tmlr_uncond.yaml`](configs/tmlr_uncond.yaml).

```bash
# 1. Prepare EPFL-IVRL/ShapeNetSDF Chairs (5,422 train / 677 val shards)
#    Writes <WORK>/data_cache/chair/dataset_index.json
python -m cfsd.rebuttal.prepare_hf_dataset --category chair --work_dir /path/to/work

# 2. TMLR-1: Phase 1/2 (WA-1792 & Direct-WA-512), zero-VAE SVD gamma sweep,
#    unconditional 512-D Skip KL-VAE ablations, and GlobalDense-7441 baseline (all 677 val)
python -m cfsd.tmlr.tmlr1_full64_rep_and_vae \
  --data_dir /path/to/work/data_cache/chair \
  --work_dir /path/to/work/tmlr1 \
  --wa1792_p1_ckpt /path/to/work/ckpts/phase1_wa1792.pt \
  --wa512_p1_ckpt /path/to/work/ckpts/phase1_direct_wa512.pt \
  --kt3_dir /path/to/work/p2_cache \
  --run_logs_dir /path/to/work/run_logs \
  --config configs/tmlr_uncond.yaml

# 3. TMLR-1B: Matched N_tr=1,024 control for WA-1792 vs. GlobalDense-7441
python -m cfsd.tmlr.tmlr1b_matched_n1024_control \
  --data_dir /path/to/work/data_cache/chair \
  --work_dir /path/to/work \
  --config configs/tmlr_uncond.yaml

# 4. TMLR-2: Unconditional 12-layer 1D Flow Matching DiTs, Reflow-2, and zero-shot editing
python -m cfsd.tmlr.tmlr2_full64_dit_reflow_edit \
  --data_dir /path/to/work/data_cache/chair \
  --wa1792_p1_ckpt /path/to/work/ckpts/phase1_wa1792.pt \
  --wa512_p1_ckpt /path/to/work/ckpts/phase1_direct_wa512.pt \
  --kt3_dir /path/to/work/p2_cache \
  --tmlr1_dir /path/to/work/tmlr1 \
  --work_dir /path/to/work/tmlr2 \
  --run_logs_dir /path/to/work/run_logs

# 5. Rev2 Gap Closers: GlobalDense memorization audit, step/data-matched 50k runs,
#    Direct-WA-512 Reflow-2, and matched 1,792-D -> 512-D SVD baseline comparison
python -m cfsd.tmlr.tmlr_rev2_close_gaps \
  --data_dir /path/to/work/data_cache/chair \
  --wa1792_p1_ckpt /path/to/work/ckpts/phase1_wa1792.pt \
  --wa512_p1_ckpt /path/to/work/ckpts/phase1_direct_wa512.pt \
  --p2_dir /path/to/work/p2_cache \
  --tmlr1_dir /path/to/work/tmlr1 \
  --tmlr2_dir /path/to/work/tmlr2 \
  --out_dir /path/to/work/tmlr_rev2 \
  --run_logs_dir /path/to/work/run_logs \
  --stage all

# 6. Regenerate figures and compile PDF (requires local exported PLY meshes under local_ckpts/tmlr_rev2/)
python paper_tmlr/render_rev2_stage1_figs.py
python paper_tmlr/render_rev2_all_figs.py
cd paper_tmlr && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Every metric reported in the manuscript traces directly to the raw JSON logs under [`run_logs/`](run_logs/):
- `LATEST_TMLR1_full5422_rep_and_vae.json`
- `LATEST_TMLR1B_matched_n1024_control.json`
- `LATEST_TMLR2_full5422_dit_reflow_edit.json`
- `LATEST_TMLR_REV2_stage1_gd_fig1_fig8.json`
- `LATEST_TMLR_REV2_stage2_matched_budgets.json`
- `LATEST_TMLR_REV2_stage3_table3_svd512.json`
- `LATEST_KT1_cifar10_2d_killtest.json`, `LATEST_KT2_3d_conceptual_and_vram.json`

---

## Repository Structure

```text
CFSD/
├── cfsd/
│   ├── models/        # Localized INR (weight atoms), SVDSkipFisherKLVAE, 1D DiT
│   ├── trainers/      # Phase 1 frame, Phase 2 MAP + FP32 Rademacher GN, Stage 2 VAE
│   ├── tmlr/          # Unconditional TMLR experiment suite & unit-cube metrics
│   ├── rebuttal/      # Dataset prep, narrowband Marching Cubes, latency profiling
│   ├── option_a/      # 2D CIFAR-10 & 3D conceptual baseline scripts + JSON logger
│   └── gates/         # Archived legacy v4 gate scripts
├── configs/
│   ├── tmlr_uncond.yaml   # Final unconditional TMLR hyperparameters
│   └── v4_default.yaml    # Archived legacy v4 config
├── paper_tmlr/        # Final unconditional TMLR LaTeX source, figures, main.pdf
├── run_logs/          # Raw JSON metrics & execution logs for every reported table
├── progress_tracking/ # Experiment status dashboard
├── tests/             # Unit tests
├── LICENSE            # MIT License
└── pyproject.toml
```

---

## Citation

```bibtex
@article{janssen2026cfsd,
  title   = {Resolving Compression Collapse in Spatially-Localized Weight-Space 3D Signed Distance Functions},
  author  = {Janssen, Floris},
  year    = {2026},
  url     = {https://github.com/Floris-janssen/CFSD}
}
```

## License

Released under the [MIT License](LICENSE).

---

*Legacy note:* An earlier exploratory conditional prototype (archived `paper/` and `cfsd/gates/`, with `configs/v4_default.yaml`) is retained in the repository history for completeness; the finalized, peer-review-ready unconditional study lives in [`paper_tmlr/`](paper_tmlr/) and [`cfsd/tmlr/`](cfsd/tmlr/).
