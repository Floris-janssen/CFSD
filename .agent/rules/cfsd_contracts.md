# CFSD v4 Contract-Gated Development Rules

1. **Zero-Backtrack Gate Lock:**
   - Never modify or launch Phase $k+1$ training unless Gate $k$'s JSON artifact in `benchmarks/` reports `"passed": true`.
   - Gate 0: True shaded triangle-mesh renders on the fixed 16-chair probe panel.
   - Gate 1: `max(w_base_fro) <= 13.0`, 15% code-noise `1-Comp >= 70%`, anchor locality upper/lower displacement ratio `< 0.10`, linear midpoints `100%` watertight with `EikMAE < 0.22`.
   - Gate 2: Pilot unseen `F@1% >= 85%`, zero-VAE `512-D` Fisher-SVD projection unseen `F@1% >= 70%` and `UnseenValVar >= 72%`, semantic cluster separation `Gap >= +0.12`.
   - Gate 3: Stage 3 unseen 16-chair `F@1% >= 75%`, `Val IoU >= 80%`, noisy-latent (`+0.15 eps`) `1-Comp >= 65%`.
   - Gate 4: 64-chair overfit passes before full Uncond (4A) -> Warm Dual (4B) -> Reflow-2 -> 4-Arm Gauge Proof.

2. **Code Hygiene & Local Testing:**
   - Never put model definitions or training loops inside `.ipynb` notebooks. Notebooks are strictly thin 3-cell runners that `git pull` and call `python -m cfsd...`.
   - Always run `pytest -q tests/test_smoke_cpu.py` locally after any edit to `cfsd/` before committing or pushing to GitHub.
   - Stamp `git rev-parse --short HEAD` into every checkpoint and `v4_registry.json` entry.

3. **Category-Agnostic Novelty Mandate ($\ge 70\%$ Publishable Novelty):**
   - Never hardcode chair-specific heuristics (e.g., $y < 0.05$ axis masks or text labels inside Phases 1–2). Use unsupervised 3D Gaussian spatial anchors and curvature/thin-slab sampling that generalize to any 3D category (verified on Chairs + Airplanes + Tables).
   - Keep Stage 3 (Fisher-Riemannian Spectral VAE) as Pillar 2 to distinguish CFSD from direct weight-space diffusion (HyperDiffusion, mLoRA-Asym).
   - Keep genuine cross-channel linear weight-matrix modulation ($U_l R_l V_l^\top$ / Frobenius-isometric weight atoms) — never collapse Pillar 1 into shift-only or diagonal-only FiLM/Spatial Functa modulation.

4. **Mandatory Experiment & Failure Ledger (`docs/EXPERIMENT_AND_FAILURE_LEDGER.md`):**
   - After EVERY Gate 0–4 run (PASS or FAIL), append a permanent entry to `docs/EXPERIMENT_AND_FAILURE_LEDGER.md` containing: git commit, hardware, config diff, full JSON metrics, mathematical root-cause analysis, and visual audit notes. Never delete failed runs.

5. **Formal Verification Lock (`formal/` Lean 4):**
   - Core linear-algebraic and compression theorems (Frobenius isometry, gauge-free linearity vs. bilinear LoRA cross-terms, spatial anchor leakage bound, Fisher-Riemannian SVD compression optimality, Lipschitz distortion & APG contraction) are formally proved in Lean 4 under `formal/`.
   - Whenever a core mathematical formulation in `cfsd/models/` changes, update the corresponding Lean proof and verify `lake build` passes with zero `sorry`s.
