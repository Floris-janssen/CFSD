# Phase 1 TMLR Progress Dashboard (Final Rev2 Verified Status)

**Publication Plan:** `two_phase_publication_plan_tmlr_to_main_track.md`
**Last Updated:** `2026-12-26T13:10:00+01:00`
**Status:** **COMPLETE — TMLR-1, TMLR-1B, TMLR-2, and REV2 Stages 1–3 all complete (`rc=0`); Colab VM terminated (`0` active assignments, `0.00 CU/hr`); 19-page `paper_tmlr/main.pdf` compiled cleanly (`RC=0`, zero errors/undefined refs/citations).**
**Compute Budget:** Final Balance **`80.08 CU`** (`Active assignments: 0`, `0.00 CU/hr`).
**Coordinate Scale (Locked):** `unit_cube_[-0.5,0.5]` ($128^3$ narrowband Marching Cubes, symmetric 16k F@1%).
**Purity Rule:** 100% Unconditional (Zero Lean 4, Zero Hero-48, Zero Flan-T5, Zero OpenCLIP/Cap3D, Zero APG, Zero Composite Quality Score, Zero unfair `r=1` LoRA panel).

---

## 1. Completed Experiment Suites (All Verified on `Tesla T4 --high-mem`)

| Run Tag | Scope | Peak VRAM | Key Verified Result (`unit_cube_[-0.5,0.5]`) | Log Ref |
|---|---|---|---|---|
| **TMLR-1** | Full 5,422-chair Phase 2, GN $\gamma$-sweep, `whiten_p` invariance, 5× 75-ep VAEs, `Direct-WA-512` (`N_tr=2,048`), `GlobalDense-7441` (`N_tr=1,024`) | `1.76 GB` | P2 `89.94%` F@1%; GN $\gamma=0.50$ SVD **`84.85%`** (`+12.38 pts` vs `D_F=I`); VAE `D_F+L_3D p=0.50` = **`85.71%`** (`+5.01` vs `D_F=I`, `+1.19` vs `L_3D=0`); `Direct-WA-512` (`N_tr=2,048`) = `85.29%` F@1% / `75.59%` IoU / `86.56%` 1C / `81.74%` Noise15 | `LATEST_TMLR1_full5422_rep_and_vae.json` |
| **TMLR-1B** | Matched `N_tr=1,024` control: `WA-1792` vs `GlobalDense-7441` on all `N=677` unseen chairs | `1.37 GB` | Unseen 512-D SVD var: **`70.11%` unwt / `80.43%` GN** vs `38.62%` GD; Zero-VAE SVD `81.48%` F@1%; 60-ep VAE **`81.29%` F@1% (`+17.59 pts` vs `63.70%` GD)**, Noise15 **`66.36%`** (`+11.98 pts`) | `LATEST_TMLR1B_matched_n1024_control.json` |
| **TMLR-2** | 7 unconditional 12-layer 1D DiTs (3-seed `N=256`, `128^3` NB MC), 2-Stage `Reflow-2`, Soft-Release (`N=64`), Spatial Anchor Swap (`N=32`) | `3.58 GB` | `p=1.00` (25k) collapse (`63.41%` 1-NNA, `54.95%` 1C); `p=0.50` (50k) `59.24%` 1-NNA, `47.01%` COV, `80.47%` 1C; `H=512/60k` teacher `58.27%` 1-NNA, `85.42%` 1C; 2-Stage RF2 (4 NFE) `2.28 ms` lat, `86.33%` 1C, `36.46%` COV, `65.04%` 1-NNA | `LATEST_TMLR2_full5422_dit_reflow_edit.json` |
| **REV2 Stage 1** | Global Dense Table 5 memorization/fragmentation audit (`TrainNN`/`ValNN`), real v2 Fig. 1 (`val[0:8]`), exact v2 Fig. 8 SVD & 16-token energy, Phase 2 `1,200` vs `1,600` step parity | `2.88 GB` | `GlobalDense-7441`: **`82.0%` near-copies** (`ratio=0.337`, `6/8` first seeds fragmented `c=2..13`, `s03↔tr#186` CD=`0.47`); Fig. 1 `val[0:8]`: GD `91.84%→65.19%` vs WA `88.61%→84.19%` (`100%` 1C); P2 parity `1,200 vs 1,600` = **`+0.71 pt` F@1%, `+0.60 pt` IoU, `0.00 pt` 1C** | `LATEST_TMLR_REV2_stage1_gd_fig1_fig8.json` |
| **REV2 Stage 2** | Step-matched `p=0.00` **50k** DiT; `Direct-WA-512` scaled to **all 5,422 chairs** (43/43 shards) + 50k DiT + **Reflow-2** (16,384 exact pairs, 15k pseudo-Huber) | `2.53 GB` | `p=0.00` (50k) **beats `p=0.50` (50k) on 5/5 metrics**: **`54.69%` 1-NNA, `50.91%` COV, `2.374` MMD, `0.01653` JSD, `82.55%` 1C**; `Direct-WA-512` (5,422): **`56.12%` 1-NNA, `48.31%` COV, `86.33%` 1C**; `Direct-WA-512` RF2 (4 NFE): **`1.48 ms` lat, `89.97%` 1C, `42.97%` COV, `61.39%` 1-NNA, `0.02277` JSD** | `LATEST_TMLR_REV2_stage2_matched_budgets.json` |
| **REV2 Stage 3** | Matched 1,792-D → 512-D SVD compression test on `test[0:64]` (identical `M=8` anchors, `ω≤11.5`, `N_tr=1,024`, `1,200` P2 steps) | `2.92 GB` | `mLoRA-Asym`: `87.41%` → `58.41%` unwt / **`67.51%` GN (`−19.90 pts`, `uCD2` triples `1.68→5.79`)**; `FeatConcat`: `86.37%` → `77.63%` unwt / `80.50%` GN (`uCD2=2.61`); **`WA-1792`**: **`89.69%`** → `71.30%` unwt / **`83.17%` GN (`−6.52 pts`, `uCD2=2.21`, `IoU=68.82%`)** | `LATEST_TMLR_REV2_stage3_table3_svd512.json` |

---

## 2. Final Deliverables

- **Compiled Manuscript:** `paper_tmlr/main.pdf` (**19 pages, 5,988,259 bytes**, clean MiKTeX compile `RC=0`, zero errors, zero undefined refs/citations, zero banned/stale terms in `.tex` and `.bib`).
- **Updated & Fresh Figures (`paper_tmlr/figures/`):**
  - `fig_compression_collapse.png` (fresh v2 `val[0:8]` solid renders, zero `v3`/`v4` headers)
  - `fig_whiten_p_and_gn_gamma.{pdf,png}` (step-matched 50k `p=0.00` vs `p=0.50`)
  - `fig_ablation_and_svd_compression_tmlr.{pdf,png}` (unfair `r=1` LoRA removed; replaced by Stage 3 matched 1,792-D → 512-D SVD)
  - `fig_reflow2_standard_tmlr.{pdf,png}` (both `Direct-WA-512` and 2-Stage VAE Reflow-2)
  - `fig_gen_gallery_comparison.png` (4 uncurated 8-seed rows)
  - `fig_svd_and_energy_tmlr.{pdf,png}` (exact v2 SVD curves & unconditional token energy)
  - 10-view & memorization audits: `fig_10view_audit_global_dense.png`, `fig_gd_memorization_nn.png`, `fig_10view_audit_direct512_5422.png`, `fig_10view_audit_p000_50k.png`
