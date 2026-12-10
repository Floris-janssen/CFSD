# Option A Actual Progress vs. Master Plan Dashboard

> **Reference Plan:** `option_a_master_plan_iclr_neurips_main_track.md`  
> **Target Venues:** ICLR / NeurIPS (Main Track) | **Fallback:** TMLR / 3DV  
> **Rule:** Every `Actual` cell below must link directly to a raw log file in `run_logs/`. Never copy `N=16` or `N=170` numbers into `N=677` rows.

---

## 1. Phase 0: Week-1 Cleanup & Kill-Test Gate (Chairs, Full $N=677$ Unseen)

| Metric / Test | TMLR Floor | ICLR / NeurIPS Target | Week 1 Prior (Caveat) | Actual Option A | Status | Log Ref |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Full $N{=}677$ Unseen Phase 2 F@1% (sym 16k) | $\ge 88.0\%$ | $\ge 90.0\%$ | `90.38%` ($N{=}170$ only) | `PENDING` | NOT RUN | — |
| Non-tuning $N{=}661$ Phase 2 F@1% delta vs. $N{=}16$ | $\le 1.0$\,pt | $\le 1.0$\,pt | Not measured | `PENDING` | NOT RUN | — |
| Full $N{=}677$ Unseen 512-D VAE F@1% ($\lambda_{\text{sem}}{=}0$) | $\ge 82.0\%$ | $\ge 85.0\%$ | `85.59%` ($N{=}16$, $\lambda_{\text{sem}}{=}0.05$) | `PENDING` | NOT RUN | — |
| Stage 2 Necessity Gain (2-Stage VAE vs. Direct 512-D WA) | $\ge +1.5$\,pt F@1% or $\ge 3.0$\,pt 1-NNA | $\ge +2.5$\,pt F@1% and/or $\ge 5.0$\,pt 1-Comp | Not measured | `PENDING` | NOT RUN | — |
| Sensitivity Metric Gain ($D_F$ vs. $D_F{=}I$) | $\ge +1.0$\,pt F@1% | $\ge +2.0$\,pt F@1% | Not measured | `PENDING` | NOT RUN | — |
| Unconditional Chunked Inference Peak VRAM | $< 4.0$\,GB | $< 2.5$\,GB | Not profiled | `PENDING` | NOT RUN | — |

---

## 2. Pillar 1: Reconstruction & Linear Compressibility (2D + 3D)

| Benchmark | Metric | ICLR / NeurIPS Target | Target Baseline | Actual Option A | Status | Log Ref |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **CIFAR-10 (2D)** | Test PSNR (512-D / 1,024-D) | $\ge 30.0$ / $\ge 33.0$\,dB | Functa (~25–28 dB), Spatial Functa, mLoRA | `PENDING` | NOT RUN | — |
| **CelebA-64 (2D)** | Test PSNR ($\le 1{,}024$-D) | $\ge 29.0$\,dB | Functa (~26 dB) | `PENDING` | NOT RUN | — |
| **ShapeNetSDF Chairs (3D)** | Full $N{=}677$ F@1% / IoU / 1-Comp | $\ge 85\%$ / $\ge 87\%$ / $\ge 80\%$ | Global Dense (50.7%), mLoRA-Asym | `PENDING` | NOT RUN | — |
| **ShapeNetSDF Multi-Cat (3D)** | 5-Class Mean Unseen F@1% (P2 / 512-D) | $\ge 85.0\%$ / $\ge 80.0\%$ | mLoRA-Asym | `PENDING` | NOT RUN | — |
| **Linearity / Interpolation** | 3D Midpoint EikMAE vs. Matched mLoRA | $\le 0.18$ ($\ge 2.0{\times}$ lower) | Matched-budget pretrained mLoRA-Asym | `PENDING` | NOT RUN | — |

---

## 3. Pillar 2: Discriminative Representation Learning (2D + 3D)

| Benchmark | Probe | ICLR / NeurIPS Target | Target Baseline | Actual Option A | Status | Log Ref |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **CIFAR-10 Classification** | Linear / 2-Layer MLP on $\alpha$ (or $z$) | $\ge 72.0\%$ / $\ge 78.0\%$ | Functa (68.3%), DWSNet (~65%), Spatial Functa | `PENDING` | NOT RUN | — |
| **CelebA-64 Attributes** | Linear Probe (40 binary attributes) | $\ge 88.0\%$ | Functa / Spatial Functa | `PENDING` | NOT RUN | — |
| **ShapeNet 3D Classification** | Linear / 2-Layer MLP (5 / 10 classes) | $\ge 90.0\%$ / $\ge 85.0\%$ | mLoRA-Asym, HyperDiffusion | `PENDING` | NOT RUN | — |

---

## 4. Pillar 3: Unconditional Flow Generation & Zero-Shot Editing

| Benchmark | Metric | ICLR / NeurIPS Target | Week 1 Prior | Actual Option A | Status | Log Ref |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **CIFAR-10 Generation** | Uncond FID (60-step / RF2 NFE=4) | $\le 25.0$ / $\le 28.0$ | — | `PENDING` | NOT RUN | — |
| **ShapeNet Chairs (3D)** | 3-Seed $N{=}256$ ($128^3$ MC, Uncond) | 1-NNA $\in [47, 55]\%$, COV $\ge 50\%$, **1-Comp $\ge 70\%$** | 56.7% 1-NNA, 49.5% COV, **54.3% 1-Comp** (cond.) | `PENDING` | NOT RUN | — |
| **Reflow-2 Distillation** | NFE=2–4 Speedup & Quality + E2E MC ms | $\ge 15{\times}$ latent, $\le 2$\,pt 1-NNA drop, E2E MC ms | $N{=}128, 112^3$ only (no E2E MC ms) | `PENDING` | NOT RUN | — |
| **Zero-Shot Spatial Editing** | 2D Face Swap + 3D Chair Swap 1-Comp | 2D seamless; 3D **1-Comp $\ge 50\%$** | 0% raw 3D 1-Comp | `PENDING` | NOT RUN | — |

---

## 5. Mandatory Kill-Test Ablations & Hard Stop / Prune / Pivot Conditions

| Kill-Test / Condition | Trigger Threshold | Current Verdict | Action Taken | Log Ref |
| :--- | :--- | :---: | :--- | :--- |
| **Stop B-1 (Stage 2 VAE Necessity)** | Direct 512-D WA within $\le 1.0$\,pt F@1% AND $\le 2.0$\,pt 1-NNA/1-Comp | `PENDING` | Delete Stage 2 VAE if triggered | — |
| **Stop B-2 (Gauss-Newton $D_F$ Relevance)** | $D_F{=}I$ within $\le 0.5$\,pt F@1% and $\le 0.3$\,dB PSNR | `PENDING` | Delete $D_F$ sensitivity weighting if triggered | — |
| **Stop C-1 (Feature-Concat Auto-Decoder, `[TODO-11]`)** | Matched feature-concat within $\le 1.0$\,pt F@1%, $\le 0.5$\,dB PSNR, $\le 1.0\%$ acc | `PENDING` | Pivot framing if triggered | — |
| **Stop C-2 (Matched Pretrained mLoRA-Asym, `[TODO-6]`)** | Matched mLoRA within $1.2{\times}$ Midpoint EikMAE and same F@1%/PSNR | `PENDING` | Drop bilinear midpoint headline if triggered | — |
| **Stop A-1 (2D CIFAR-10 Gate)** | 1,024-D WA $< 28.0$\,dB PSNR or $< 68.0\%$ acc | `PENDING` | Stop Option A (3D-only) if triggered | — |
| **Stop A-2 (3D Generative Gate)** | Uncond $N{=}256$ 1-Comp $< 65.0\%$ or 1-NNA $> 60.0\%$ | `PENDING` | Pivot target from ICLR/NeurIPS to TMLR | — |
