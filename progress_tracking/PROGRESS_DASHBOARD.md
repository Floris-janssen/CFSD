# Option A Progress Dashboard (Live Target vs. Actual Tracker)

**Master Plan:** `option_a_master_plan_iclr_neurips_main_track.md`
**Last Updated:** `2026-12-11T12:13:46+01:00`
**Status:** `Completed: KT-1 (CIFAR-10 2D), KT-2 (3D Stop C-1/C-2 & VRAM), KT-3 (Full 677 & Stop B-1/B-2), KT-4 (3D Uncond Gen & Seam Polish)`
**Lean 4 Status:** PERMANENTLY EXCLUDED
**Purity Rule:** 100% Unconditional (Zero Flan-T5, Zero OpenCLIP, Zero APG, Zero Composite Quality Score)

---

## 1. Stop Conditions & Architectural Pruning Verdicts

| Stop ID | Trigger Criterion | Status / Verdict |
|---|---|---|
| **Stop A-1 (2D Gate)** | CIFAR-10 1,024-D WA `< 28.0 dB` PSNR OR `< 68.0%` acc | **TRIGGERED** |
| **Stop A-2 (3D Gen Gate)** | Chairs 3-seed `N=256` `128^3` `< 65.0%` 1-Comp OR `> 60.0%` 1-NNA | **BORDERLINE (65-70%)** |
| **Stop B-1 (Prune VAE)** | Direct 512-D WA within `<= 1.0 pt` F@1% & `<= 2.0 pts` gen | **PASS (KEEP VAE)** |
| **Stop B-2 (Prune D_F)** | Unweighted `D_F=I` within `<= 0.5 pt` F@1% & `<= 0.3 dB` PSNR | **2D:PASS | 3D:PASS (KEEP D_F)** |
| **Stop C-1 (Feature Concat)** | Spatial Feature-Concat within `<= 1.0 pt` 3D / `<= 0.5 dB` 2D / `<= 1.0%` acc | **2D:PASS | 3D:PASS** |
| **Stop C-2 (Matched mLoRA)** | Pretrained Bilinear `mLoRA-Asym` within `1.2x` Midpoint & equal recon | **2D:PASS | 3D:PASS** |

---

## 2. Phase 0: Mandatory 3D Kill-Tests & Hygiene

| Metric | TMLR Floor | ICLR Target | Actual Measured | Log Ref |
|---|---|---|---|---|
| Full `N=677` Phase 2 F@1% | >= 88.0% | >= 90.0% | **89.815%** | `LATEST_KT3_3d_full677_and_pruning.json` |
| `Val[0:16]` vs `Val[16:677]` (`N=661`) delta | <= 1.0 pt | <= 1.0 pt | **0.775 pts** | `LATEST_KT3_3d_full677_and_pruning.json` |
| Full `N=677` Uncond Stage 2 VAE F@1% | >= 82.0% | >= 85.0% | **81.26%** | `LATEST_KT3_3d_full677_and_pruning.json` |
| Stage 2 VAE vs Direct 512-D WA gain | Prune if <= 1.0 pt | >= +2.5 pts | **-3.656 pts** | `LATEST_KT3_3d_full677_and_pruning.json` |
| Gauss-Newton `D_F` vs `D_F=I` F@1% gain | Prune if <= 0.5 pt | >= +2.0 pts | **10.841 pts** | `LATEST_KT3_3d_full677_and_pruning.json` |
| Chunked Uncond Inference Peak VRAM | < 4.0 GB | < 2.5 GB | **0.4666 GB** | `LATEST_KT2_3d_conceptual_and_vram.json` |

---

## 3. Pillar 1 (Reconstruction & Interpolation), Pillar 2 (Classification), Pillar 3 (Generation & Editing)

| Pillar | Benchmark & Metric | Target | Actual Measured | Log Ref |
|---|---|---|---|---|
| **Pillar 1 (2D)** | CIFAR-10 Test PSNR (512-D WA) | >= 30.0 dB | **29.073 dB** | `LATEST_KT1_cifar10_2d_killtest.json` |
| **Pillar 1 (2D)** | CIFAR-10 Test PSNR (1,024-D WA) | >= 33.0 dB (Stop < 28) | **31.365 dB** | `LATEST_KT1_cifar10_2d_killtest.json` |
| **Pillar 1 (2D)** | CelebA-64 Test PSNR (1,024-D WA) | >= 29.0 dB | — | `None` |
| **Pillar 1 (3D)** | ShapeNet Chairs `N=677` F@1% | >= 85.0% | **81.26%** | `LATEST_KT3_3d_full677_and_pruning.json` |
| **Pillar 1 (3D)** | ShapeNet 5-Class Mean P2 F@1% | >= 85.0% | — | `None` |
| **Pillar 1 (3D)** | Midpoint EikMAE (`test[0:64]`, vs matched mLoRA) | <= 0.18 | **0.1852** | `LATEST_KT2_3d_conceptual_and_vram.json` |
| **Pillar 2 (2D)** | CIFAR-10 Linear Probe (50k -> 10k) | >= 72.0% (Stop < 68) | **46.28%** | `LATEST_KT1_cifar10_2d_killtest.json` |
| **Pillar 2 (2D)** | CIFAR-10 2-Layer MLP Probe (50k -> 10k) | >= 78.0% | **59.92%** | `LATEST_KT1_cifar10_2d_killtest.json` |
| **Pillar 2 (2D)** | CelebA-64 40-Attribute Linear Probe | >= 88.0% | — | `None` |
| **Pillar 2 (3D)** | ShapeNet 5-Class Linear/MLP Probe | >= 90.0% | — | `None` |
| **Pillar 3 (2D)** | CIFAR-10 Uncond 10k FID (Teacher 59 NFE) | <= 25.0 | **112.103** | `LATEST_KT1_cifar10_2d_killtest.json` |
| **Pillar 3 (2D)** | CIFAR-10 Uncond 10k FID (Reflow-2 4 NFE) | <= 28.0 | **117.217** | `LATEST_KT1_cifar10_2d_killtest.json` |
| **Pillar 3 (3D)** | Chairs 3-Seed `N=256` `128^3` 1-NNA | 47.0 - 55.0% | **58.46%** | `LATEST_KT4_3d_uncond_gen_and_seam.json` |
| **Pillar 3 (3D)** | Chairs 3-Seed `N=256` `128^3` COV | >= 50.0% | **48.31%** | `LATEST_KT4_3d_uncond_gen_and_seam.json` |
| **Pillar 3 (3D)** | Chairs 3-Seed `N=256` `128^3` 1-Comp% | >= 70.0% (Stop < 65) | **79.43%** | `LATEST_KT4_3d_uncond_gen_and_seam.json` |
| **Pillar 3 (3D)** | Chairs 3D Anchor Swap + 30-Step Seam Polish 1-Comp% | >= 50.0% | **62.5%** | `LATEST_KT4_3d_uncond_gen_and_seam.json` |
