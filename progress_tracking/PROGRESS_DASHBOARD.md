# Phase 1 TMLR Progress Dashboard (Final Verified Status)

**Publication Plan:** `two_phase_publication_plan_tmlr_to_main_track.md`
**Last Updated:** `2026-12-25T09:50:00+01:00`
**Status:** **COMPLETE — All GPU runs finished (`rc=0`), Colab VM terminated (`0` active assignments, `0.00 CU/hr`), `paper_tmlr/main.pdf` compiled cleanly after Audit #4 Minor Revision pass.**
**Compute Budget:** Started `175.17 CU` → Spent `51.95 CU` → Final Balance **`123.22 CU`** (`Active assignments: 0`).
**Coordinate Scale (Locked):** `unit_cube_[-0.5,0.5]` ($128^3$ narrowband Marching Cubes, symmetric 16k F@1%).
**Purity Rule:** 100% Unconditional (Zero Lean 4, Zero Hero-48, Zero Flan-T5, Zero OpenCLIP/Cap3D, Zero APG, Zero Composite Quality Score).
**Adversarial Review:** 4 independent checks complete; Final Audit #4 verdict = **Accept after Minor Revision** (all 5 minor cross-section text fixes applied).

---

## 1. Completed Phase 1 TMLR Experiments (All Verified on `Tesla T4 --high-mem`)

| Run Tag | Scope | Peak VRAM | Key Verified Result (`unit_cube_[-0.5,0.5]`) | Log Ref |
|---|---|---|---|---|
| **TMLR-1** | Full 5,422-chair Phase 2, GN $\gamma$-sweep, `whiten_p` invariance, 5× 75-ep VAEs, `Direct-WA-512` (`N_tr=2,048`), `GlobalDense-7441` (`N_tr=1,024`) | `1.76 GB` | P2 `89.94%` F@1%; GN $\gamma=0.50$ SVD `84.85%` (`+12.38 pts` vs `D_F=I`); VAE `D_F+L_3D p=0.50` = **`85.71%`** (`+5.01` vs `D_F=I`, `+1.19` vs `L_3D=0`); `Direct-WA-512` = `85.29%` F@1% / **`75.59%` IoU** / **`86.56%` 1-Comp** / **`81.74%` Noise15** | `LATEST_TMLR1_full5422_rep_and_vae.json` |
| **TMLR-1B** | Matched `N_tr=1,024` control: `WA-1792` vs `GlobalDense-7441` on all `N=677` unseen chairs | `1.37 GB` | Unseen 512-D SVD var: **`70.11%` unwt / `80.43%` GN** vs `38.62%` GD; Zero-VAE SVD `81.48%` F@1%; 60-ep VAE **`81.29%` F@1% (`+17.59 pts` vs `63.70%` GD)**, Noise15 **`66.36%`** (`+11.98 pts`) | `LATEST_TMLR1B_matched_n1024_control.json` |
| **TMLR-2** | 7 unconditional 12-layer 1D DiTs (3-seed `N=256`, `128^3` NB MC), `Reflow-2` (16,384 pairs, pseudo-Huber), Soft-Release (`N=64`), Spatial Anchor Swap (`N=32`) | `3.58 GB` | `p=0.00` (25k): **`55.14%` 1-NNA, `50.39%` COV, `2.359` MMD** vs `p=1.00` collapse (`63.41%`, `54.95%` 1C); `Direct-WA-512`: **`91.02%` 1C, `0.01501` JSD, `57.94%` 1-NNA**; `H=512/60k` teacher: `58.27%` 1-NNA, `85.42%` 1C, `2.439` MMD; `Reflow-2` (4 NFE): `2.28 ms` lat (`163.6 ms` E2E), `86.33%` 1C, `65.04%` 1-NNA, `36.46%` COV (mode-seeking) | `LATEST_TMLR2_full5422_dit_reflow_edit.json` |

---

## 2. Reconstruction & 512-D Compression Summary (`N=677` Unseen Chairs)

| Model | Dim | $N_{\mathrm{tr}}$ | Clean F@1% | uCD$_2$ ($\times 10^4$) | IoU | 1-Comp | EikMAE | Noise15 F@1% |
|---|---|---|---|---|---|---|---|---|
| Global Dense P2 | 7,441 | 1,024 | 92.72% | 0.980 | 83.64% | 85.82% | 0.1097 | — |
| `WA-1792` P2 | 1,792 | 5,422 | 89.94% | 1.238 | 80.34% | 85.67% | 0.1199 | — |
| Global Dense $\to$ 512-D VAE | 512 | 1,024 | 63.70% | 5.638 | 54.25% | 66.32% | 0.1858 | 54.38% |
| `WA-1792` $\to$ SVD-512 (ctrl) | 512 | 1,024 | 81.48% | 2.592 | 67.74% | 69.72% | 0.1422 | — |
| `WA-1792` $\to$ 512-D VAE (ctrl) | 512 | 1,024 | **81.29%** | 2.650 | 67.58% | 67.80% | 0.1428 | **66.36%** |
| `WA-1792` SVD-512 ($\gamma=0.00 \to 0.50$) | 512 | 5,422 | `72.47% -> 84.85%` | `3.569 -> 1.936` | `59.78% -> 71.36%` | `67.21% -> 73.86%` | `0.1508 -> 0.1360` | — |
| `WA-1792` $\to$ VAE ($D_F=I$) | 512 | 5,422 | 80.69% | 2.410 | 67.00% | 70.46% | 0.1474 | 66.76% |
| `WA-1792` $\to$ VAE ($D_F$, $\mathcal{L}_{3D}=0$) | 512 | 5,422 | 84.52% | 1.950 | 71.03% | 72.97% | 0.1355 | 68.71% |
| `WA-1792` $\to$ VAE ($D_F$, $p=0.50$, $\mathcal{L}_{3D}$) | 512 | 5,422 | **85.71%** | **1.793** | 72.51% | 74.00% | 0.1347 | 69.94% |
| **`Direct-WA-512` (Zero VAE)** | 512 | 2,048 | 85.29% | 1.973 | **75.59%** | **86.56%** | 0.1466 | **81.74%** |

---

## 3. Unconditional Generation Summary (3-Seed `N=256`, `128^3` NB MC)

| Model | $N_{\mathrm{tr}}$ / Steps | 1-NNA ($\to 50\%$) | COV | MMD$\times 10^3$ | JSD$_{28}$ | 1-Comp | Lat / E2E ms |
|---|---|---|---|---|---|---|---|
| `GlobalDense-7441` | 1,024 / 30k | `59.31 ± 4.52%` | **50.91%** | 2.559 | 0.01576 | 80.99% | 21.08 / 115.98 |
| `2stage_dfI_p050` | 5,422 / 40k | `60.94 ± 1.78%` | 44.01% | 2.384 | 0.01736 | 82.55% | 21.29 / 184.69 |
| `2stage_gn_p100` | 5,422 / 25k | `63.41 ± 1.85%` | 45.57% | 2.961 | 0.02239 | 54.95% | 21.25 / 191.87 |
| `2stage_gn_p050` | 5,422 / 50k | `59.24 ± 1.13%` | 47.01% | 2.397 | 0.01676 | 80.47% | 21.48 / 189.49 |
| **`2stage_gn_p000`** | 5,422 / 25k | **`55.14 ± 1.12%`** | **50.39%** | **2.359** | 0.01656 | 76.95% | 21.19 / 185.71 |
| **`Direct-WA-512`** | 2,048 / 50k | `57.94 ± 0.72%` | 48.18% | 2.473 | **0.01501** | **91.02%** | 21.26 / 183.47 |
| `2stage_gn_p050_H512_60k` | 5,422 / 60k | `58.27 ± 0.49%` | 45.44% | 2.439 | 0.01652 | 85.42% | 34.11 / 200.01 |
| `Reflow-2` (NFE=2 / 4 / 8 / 16) | 5,422 / 15k | `64.91 / 65.04 / 64.91 / 64.45%` | `35.94 / 36.46 / 38.54 / 39.45%` | `2.519 / 2.499 / 2.501 / 2.497` | `0.0320 / 0.0309 / 0.0284 / 0.0268` | `83.85 / 86.33 / 87.50 / 88.41%` | `1.14–9.16 / 163.2–169.2` |

---

## 4. Deliverable & Prior Pilot Archive

- **Final Manuscript:** `paper_tmlr/main.pdf` (18 pages, clean MiKTeX compile, zero undefined refs/citations, zero `\todo`s).
- **10-View Visual Audits & Figures:** `paper_tmlr/figures/` (all 100% solid Z-sorted `PolyCollection` triangle renders, verified visually).
- **Prior Option A / Kill-Test Archive:** `LATEST_KT1_cifar10_2d_killtest.json`, `LATEST_KT1B_cifar10_spatial_probe_and_semiwhite_fid.json`, `LATEST_KT2_3d_conceptual_and_vram.json`, `LATEST_KT3_3d_full677_and_pruning.json`, `LATEST_KT4_3d_uncond_gen_and_seam.json`.
