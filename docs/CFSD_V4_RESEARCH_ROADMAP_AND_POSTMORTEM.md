# CFSD v4: Master Research Roadmap, Full Mathematical Specification, Literature Review, and Historical Failure Postmortem

## 1. Executive Thesis & Publishable Novelty

### 1.1 Why We Keep Stage 3 (and How CFSD Differentiates from Prior Work)

Removing Stage 3 and diffusing directly in weight space collapses CFSD into the crowded paradigm of direct weight-space diffusion—most notably **HyperDiffusion** (Erkoç et al., ICCV 2023) and **Weight Space Representation Learning via mLoRA-Asym** (Yang, Salzmann, & Süsstrunk, CVPR 2026). Conversely, removing explicit weight cores altogether collapses CFSD into a standard auto-decoder latent diffusion model such as **Diffusion-SDF** (Chou et al., ICCV 2023) or **3DShape2VecSet** (Zhang et al., SIGGRAPH 2023).

CFSD achieves maximum publishability at CVPR, ICCV, ECCV, or NeurIPS through a **three-pillar thesis** in which every stage plays a mathematically distinct, non-redundant role:

1. **Pillar 1 — Gauge-Free, Spatially-Localized Canonical Weight Space (Phases 1–2):**
   Rather than diffusing unaligned standalone MLP weights (HyperDiffusion, permutation ambiguity $S_{n_l}$) or bilinear LoRA adapters $A_i B_i^\top$ (mLoRA-Asym, $GL(r)$ gauge ambiguity and quadratic interpolation cross-terms), CFSD fixes shared orthonormal projections $(U_l, V_l)$ augmented with **unsupervised 3D spatial anchor envelopes** $\{g_m(x)\}_{m=1}^M$. Every shape lives in an exact, gauge-free Euclidean vector space whose coordinates decompose naturally into a global coarse core plus locally-routed part cores.

2. **Pillar 2 — Fisher-Riemannian Spectral Bottleneck (Phase 3):**
   Raw neural-field weight space is non-Euclidean with respect to 3D surface geometry: small perturbations along high-curvature directions shatter thin geometry, while large perturbations along nullspace directions barely move the zero-level set. Stage 3 applies a **Fisher-metric semi-whitened spectral VAE** with direct 3D SDF function distillation and semantic latent regularization (following the VA-VAE principle, Yao et al., CVPR 2025). This aligns the weight metric with 3D surface geometry and strictly orders the $512$-D latent into a coarse-to-fine spectral hierarchy.

3. **Pillar 3 — Spectral Flow Matching, Zero-Shot Part Editing, and 2-Step Generation (Phase 4):**
   Operating over ordered spectral tokens enables native capabilities absent from flat auto-decoders or unaligned weight-space diffusion: spectral energy-weighted flow matching, Autoguidance / Adaptive Projected Guidance, zero-shot soft-release coarse-to-fine part editing, and 2-Rectified Flow distillation achieving sub-$2\text{ ms}$ latent synthesis in $2$–$4$ ODE steps.

### 1.2 Category-Agnostic Part Isolation (Solving Wheels Without Hacks)

Hardcoding chair-specific heuristics (e.g., weighting $y < 0.05$ for legs or injecting text labels into Phase 1–2) is a major reviewer red flag because it fails to generalize to airplanes, lamps, tables, or cars. Instead, CFSD v4 isolates fine local geometry **unsupervised and category-agnostically** using two mechanisms:

* **Spatially-Routed Gabor/Anchor Canonical Frames:** Partition the hidden modulation channels into $1$ low-frequency global core ($\omega \in [2, 6]$, full bounding-box support) and $M$ higher-frequency local cores ($\omega \in [8, 16]$) modulated by smooth 3D Gaussian anchor envelopes $g_m(x) = \exp(-\frac{1}{2}(x - \mu_m)^\top \Sigma_m^{-1}(x - \mu_m))$ initialized via $k$-means on training surface points. On chairs, lower anchors naturally isolate 5-star caster wheels and thin legs; on airplanes, the exact same mechanism isolates wings, engines, and tail fins.

* **Curvature / Thin-Slab Adaptive Point Sampling:** Replace $y$-axis heuristics with geometry-driven sampling that upweights surface points where local thickness is small (both $x \pm \delta n$ lie outside the shape) or mean curvature $|\nabla^2 f(x)|$ is high.

## 2. Pipeline Architecture & Software Structure (v4)

### 2.1 Recommended Repository / Notebook Layout

To prevent monolithic drift, organize v4 into **one shared core module (or Cell 1)** plus **five strictly gated execution stages** backed by Drive-FUSE-safe persistence (`/tmp` write $\to$ `shutil.copyfile` with retry) and an artifact-verifying JSON registry:

```
cfsd_v4_workspace/
|-- configs/v4_master_config.json            # Frozen hyperparameters & gate thresholds
|-- data_cache/                              # Reused EPFL-IVRL/ShapeNetSDF FP16 shards (read-only)
|-- gate0_probe_panel/                       # Fixed 16-chair unseen visual panel + Blender/trimesh renderer
|-- phase1_anchor_frame/                     # Gate 1: Base INR + Noise-Tolerance & Spatial-Locality proofs
|-- phase2_canonical_cores/                  # Gate 2: 200-chair pilot -> Full 5,422+677 FP32-Fisher dataset
|-- phase3_spectral_vae/                     # Gate 3: Block/Anchor Fisher-SVD VAE + Semantic Alignment
|-- phase4_spectral_dit/                     # Gate 4: 64-overfit -> Uncond -> Warm Dual -> Reflow-2
|-- benchmarks/                              # JSON/CSV metrics, 3-seed N=256, Hero 48, 4-Arm Gauge Proof
|-- figures/                                 # Shaded mesh renders (NOT speckled point splats) + LaTeX tables
|-- v4_registry.json                         # Self-verifying stage status (checks file existence on disk)

```

### 2.2 The Golden Rule Against Backtracking: Interface Contracts

Never graduate Phase $k$ based on Phase $k$'s training loss. Every phase is gated by a **fast mock consumer of Phase** $k+1$ on a small pilot before scaling to the full dataset.

## 3. Zero-Backtrack Contract-Gated Roadmap (Gates 0 to 4)

### Gate 0: Visual Yardstick & Fixed Probe Panel ($< 2\text{ min}$)

* **Action:** Replace 14k-point splat previews with a deterministic **shaded triangle-mesh renderer** (flat or Gouraud face-normal shading on Marching Cubes meshes using `pyrender`, `matplotlib` `Poly3DCollection` with z-sorting, or headless Blender) at a fixed camera rig (front-3/4, side profile, and bottom-up wheel view).

* **Fixed 16-Chair Unseen Validation Panel:** Lock 16 specific unseen validation chairs stratified by geometry: 4 standard 4-leg dining chairs, 4 rolling swivel chairs with 5-star caster wheels, 4 armchairs, 2 verified backless stools, and 2 boxy club chairs.

* **Pass Criteria:** Visual inspection clearly resolves thin caster wheels, armrest brackets, and surface ripples on Ground Truth and Phase 2 meshes with zero point-cloud speckling artifacts.

### Gate 1: Phase 1 Spatially-Localized Base Frame (Pilot: 64 chairs, $\sim 5\text{ min}$)

* **Action:** Train the `D=256` Spatially-Localized Anchor Canonical INR (1 global core + $M=8$ Gaussian-routed local cores, $\omega_{\text{global}} \in [2, 6]$, $\omega_{\text{local}} \in [8, 16]$, low-Lipschitz weight decay on `w_bases`).

* **Hard Interface Contracts (Mock Phase 2 & 3 Consumer):**

  1. **Bounded Base Gain:** Frozen `w_base` Frobenius norms stay smooth and tapering across depth ($\|W_{\text{base}}^{(l)}\|_F \le 13.0$ for all $l$).

  2. **Perturbation / Noise-Tolerance Test:** Fit the 16 unseen probe chairs, then inject synthetic isotropic Gaussian noise at $5\%$, $15\%$, and $25\%$ of code RMS directly into the fitted codes. At $15\%$ code noise, decoded meshes must retain `1-Comp` $\ge 70\%$ and recognizable silhouettes without shattering into floating fragments.

  3. **Spatial Locality Isolation Test:** Perturb *only* the bottom-anchor cores of a fitted chair and measure surface displacement above vs. below the seat plane. Upper backrest displacement must remain $< 5\%$ of lower base displacement.

  4. **Linear Convexity:** $100\%$ of linear midpoints ($\alpha = 0.5$) between unseen chair pairs must be watertight with surface Eikonal MAE $< 0.22$.

### Gate 2: Phase 2 Canonical Cores (Pilot: 200 Train + 16 Val Chairs, $\sim 8\text{ min}$, BEFORE Full 5,422 Refit)

* **Action:** Fit 200 diverse training chairs + the 16 unseen probe chairs using the fused Tensor-Core fitter with curvature/thin-slab sampling and exact FP32 Rademacher Gauss-Newton diagonal Fisher estimation.

* **Hard Interface Contracts (Mock Phase 3 Consumer — Stops 90% of Backtracking):**

  1. **Single-Shape Reconstruction Floor:** Unseen 16-chair `F@1%` $\ge 86\%$, `uCD2` $\le 1.5 \times 10^{-4}$, `EikMAE` $\le 0.20$, `1-Comp` $\ge 80\%$, and intact 5-star wheels on all 4 swivel probes.

  2. **Zero-Training** $512$**-D Projection Floor:** Compute the top-$512$ Fisher-SVD basis on the 200 pilot train chairs (or top-$128$ on 200 chairs as a scaled proxy, and top-$512$ on a 600-chair micro-pilot), linearly project the 16 unseen val chairs **with zero VAE training**, extract $128^3$ meshes, and inspect them visually. Must achieve **unseen `F@1%`** $\ge 70\%$ and **unseen variance explained** $\ge 72\%$ (up from v3's failed $51.3\%$).

  3. **Semantic Locality / Anti-Orthogonality Check:** Compute centered cosine similarity across the 16 probe chairs. Intra-archetype cosine (e.g., Dining–Dining, Swivel–Swivel) must exceed cross-archetype cosine (Dining–Backless, Dining–Boxy) by at least $+0.15$ (eliminating the `Sim = -0.01` phase-orthogonality collapse).

* **Scale-Up Trigger:** ONLY after Gate 2 passes on the pilot do we run the 60-minute full 5,422 train + 677 val Phase 2 fit.

### Gate 3: Phase 3 Fisher-Riemannian Spectral VAE ($\sim 20\text{ min}$)

* **Action:** Train the $512$-D ($32 \times 16$) Semi-Whitened ($p = 0.50$) Anchor-Structured Fisher-SVD Skip VAE using: (a) exact tempered FP32 Fisher weight loss, (b) **direct 3D ShapeNetSDF ground-truth point supervision** (removing Phase 2 distillation drift), and (c) lightweight **VA-VAE-style CLIP semantic alignment** on the coarse spectral tokens (tokens $0\dots 3$).

* **Hard Interface Contracts (Mock Phase 4 Consumer — Visual Ceiling Lock):**

  1. **Human-Eyes Visual Ceiling:** Visually inspect all 16 unseen validation chairs reconstructed through Stage 3 next to Phase 2 GT. **Hard stop if unseen `F@1%`** $< 75\%$ **or `Val IoU`** $< 80\%$ (v3 was $50.0\%$ / $63.6\%$). Never train Phase 4 on a blurry Stage 3.

  2. **Noisy-Latent Robustness:** Decode $z_{\text{val}} + 0.15\epsilon$ ($\epsilon \sim \mathcal{N}(0, I)$). Must maintain `1-Comp` $\ge 65\%$ and clean geometry without melting stems.

  3. **Gaussianity & Semantic Readability:** Latent channel skewness/kurtosis close to $\mathcal{N}(0, I)$, and a closed-form linear ridge probe from coarse tokens ($0\dots 3$) to CLIP text embeddings achieves strong retrieval (`R@3` $> 50\%$ on validation).

### Gate 4: Phase 4 Spectral Flow Matching DiT & Publication Suite ($\sim 90\text{ min}$)

Because Gates 1–3 guarantee crisp, noise-tolerant, semantically aligned $512$-D latents, Phase 4 failures are 100% isolated to the generative model:

* **Step 4.1 — 64-Chair Overfit Sanity Check (**$2\text{ min}$**):** Overfit the $16 \times 32$ DiT on 64 chairs + captions. Must reproduce sharp target chairs cleanly, verifying zero masking, tokenization, or conditioning bugs.

* **Step 4.2 — Stage 4A Unconditional** $16 \times 32$ **DiT Warmup (**$20\text{ min}$**):** Train unconditional prior until validation RF loss plateaus. Must match Gate 3's visual crispness (`1-NNA` $\le 54\%$, `1-Comp` $\ge 55\%$).

* **Step 4.3 — Stage 4B Warm-Started Dual (CLIP + 8-Query Perceiver-T5) DiT (**$22\text{ min}$**):** Warm-start from Stage 4A with differential LR ($6 \times 10^{-5}$ backbone / $3 \times 10^{-4}$ text), `25%` CLIP-only drop, pure Cap3D + selective backless tag, `energy_alpha = 0.35`, and warn-only `NEG_GAIN`.

* **Step 4.4 — Calibrated Inference & Publication Suite (**$45\text{ min}$**):**

  * Sampler sweep (`pure_vc`, `autoguidance`, `interval_apg`, `hybrid_apg_ag` with light `taper` $\gamma \in \{0.06, 0.10\}$).

  * 3-Seed $N=256$ ($128^3$ MC) benchmark (`1-NNA`, `COV`, `MMD`, `JSD`, `1-Comp`, `EikMAE`).

  * 12-Archetype Hero 48 CLIP audit + anti-memorization (`IntraCos`, `TrainNN`).

  * Zero-shot soft-release spectral part editing + anchor-localized spatial editing.

  * 2-Rectified Flow distillation (`NFE` $\in \{2, 4, 8, 16\}$) from the winning sampler.

  * 4-Arm Parameter-Matched Gauge-Freedom Proof (CFSD vs. Unconstrained LoRA vs. Asym-Masked LoRA vs. CVPR 2026 `mLoRA-Asym`).

  * **Multi-Category Generalization Bonus (High Reviewer Impact):** Run the exact same v4 pipeline with zero hyperparameter changes on a second `EPFL-IVRL/ShapeNetSDF` category (e.g., **Airplanes** or **Tables**) to prove category-agnosticity.

### 3.1 Expected v4 Target Results (vs. Historical v1–v3)

| Metric | v1 (Old Data) | v2.0 ($D=384$) | v3 ($D=256$ Global) | **v4 Target (Spatially-Localized)** | 
| ----- | ----- | ----- | ----- | ----- | 
| **Phase 2 Unseen `F@1%` / `uCD2`** | $\sim 80\%$ / $3.0 \times 10^{-4}$ | $85.9\%$ / $1.78 \times 10^{-4}$ | $89.9\%$ / $0.99 \times 10^{-4}$ | $\ge 90\%$ **/** $\le 1.0 \times 10^{-4}$ | 
| **Phase 2 `512-D` Unseen SVD Var** | $64.8\%$ | $58.6\%$ | $51.3\%$ | $\ge 75\%$ | 
| **Stage 3 Unseen `F@1%` / `Val IoU`** | $65.0\%$ / $85\%$ | $54.1\%$ / $66.9\%$ | $50.0\%$ / $63.6\%$ | $\ge 78\%$ **/** $\ge 84\%$ | 
| **Stage 3 `uCD2` / `MeanComp`** | $6.4 \times 10^{-4}$ / $2.00$ | $5.7 \times 10^{-4}$ / $2.19$ | $7.0 \times 10^{-4}$ / $1.69$ | $\le 2.5 \times 10^{-4}$ **/** $\le 1.45$ | 
| **Phase 4** $N=256$ **`1-NNA` (**$128^3$**)** | $59.4\%$ | $64.2\%$ | $61.5\%$ | $\le 55.0\%$ | 
| **Phase 4** $N=256$ **`1-Comp` (`mc`)** | $48.2\%$ ($2.14$) | $31.1\%$ ($3.20$) | $46.7\%$ ($2.40$) | $\ge 60\%$ **(**$\le 1.90$**)** | 
| **Hero 48 CLIP `R@1` / `R@3`** | $25.0\%$ / $56.3\%$ | $20.8\%$ / $43.8\%$ | $37.5\%$ / $62.5\%$ | $\ge 42\%$ **/** $\ge 68\%$ | 
| **2-Step Reflow (`NFE=2`,** $1.8\text{ ms}$**)** | $58.6\%$ 1-NNA | $57.4\%$ 1-NNA | $56.3\%$ / $47.7\%$ 1-Comp | $\le 55\%$ **/** $\ge 58\%$ **1-Comp** | 

## 4. Complete Mathematical Reference by Phase

### 4.1 Phase 0: Geometry Conventions & 3D Evaluation Metrics

* **Coordinate Normalization:** Raw `ShapeNetSDF` points lie in $[-1, 1]^3$. Marching Cubes evaluates on a grid spanning $[-B, B]^3$ with $B = 1.02$. For unit-cube metrics (CD, F-Score, JSD), points are scaled by $s = 2.0$ into $[-0.5, 0.5]^3$.

* **Unit-Cube Squared Chamfer Distance (**$\text{uCD}_2$**):** Given surface point clouds $P, Q \subset [-1, 1]^3$,
  

  $$
  \text{uCD}_2(P, Q) = \frac{1}{s^2}\left(\frac{1}{|P|}\sum_{p \in P}\min_{q \in Q}\|p - q\|_2^2 + \frac{1}{|Q|}\sum_{q \in Q}\min_{p \in P}\|q - p\|_2^2\right).
  $$

* **F-Score at Threshold** $\tau$ **(e.g.,** $\tau = 0.01$ **of unit cube):**
  

  $$
  \text{Prec}_\tau = \frac{1}{|P|}\sum_{p \in P}\mathbb{I}\!\left(\min_{q \in Q}\|p - q\|_2 < \tau s\right), \quad \text{Rec}_\tau = \frac{1}{|Q|}\sum_{q \in Q}\mathbb{I}\!\left(\min_{p \in P}\|q - p\|_2 < \tau s\right), \quad F@\tau = \frac{2\,\text{Prec}_\tau\,\text{Rec}_\tau}{\text{Prec}_\tau + \text{Rec}_\tau}.
  $$

* **Distributional Metrics (**$N$ **generated sets** $S_g$**,** $N$ **reference sets** $S_r$**, distance** $D = \text{uCD}_2$**):**
  

  $$
  \text{MMD}(S_g, S_r) = \frac{1}{|S_r|}\sum_{Y \in S_r}\min_{X \in S_g} D(X, Y), \qquad \text{COV}(S_g, S_r) = \frac{\left|\left\{\arg\min_{Y \in S_r} D(X, Y) \mid X \in S_g\right\}\right|}{|S_r|},
  $$

  $$
  \text{1-NNA}(S_g, S_r) = \frac{\sum_{X \in S_g}\mathbb{I}(N_X \in S_g) + \sum_{Y \in S_r}\mathbb{I}(N_Y \in S_r)}{|S_g| + |S_r|},
  $$

  
  where $N_Z = \arg\min_{W \in (S_g \cup S_r) \setminus \{Z\}} D(Z, W)$ (ideal $\text{1-NNA} = 50\%$).

* **Voxel Jensen–Shannon Divergence (**$\text{JSD}_{28}$**):** Discretizing point clouds into $28^3$ voxel occupancy distributions $P_g, P_r$ with $M = \frac{1}{2}(P_g + P_r)$,
  

  $$
  \text{JSD}(P_g \| P_r) = \frac{1}{2} D_{\text{KL}}(P_g \| M) + \frac{1}{2} D_{\text{KL}}(P_r \| M).
  $$

* **Surface Eikonal MAE & Spectral Effective Rank:**
  

  $$
  \text{EikMAE} = \mathbb{E}_{x \in \mathcal{S}}\Big[\big|\|\nabla_x f_\theta(x)\|_2 - 1\big|\Big], \qquad \text{EffRank}(Z) = \exp\!\left(-\sum_k p_k \log p_k\right), \quad p_k = \frac{\sigma_k^2}{\sum_j \sigma_j^2}.
  $$

### 4.2 Phase 1: Spatially-Localized Orthonormal Base Frame

* **Orthonormal Frame Parameterization (QR Gauge Fixing):** For raw trainable matrices $\tilde{U}_l, \tilde{V}_l \in \mathbb{R}^{D \times r}$, reduced QR decomposition enforces exact column orthonormality:
  

  $$
  U_l, \_ = \text{QR}(\tilde{U}_l), \qquad V_l, \_ = \text{QR}(\tilde{V}_l), \qquad U_l^\top U_l = I_r, \quad V_l^\top V_l = I_r.
  $$

  
  This eliminates both neuron permutation symmetry ($S_D$) and bilinear $GL(r)$ scaling/rotation ambiguity, guaranteeing exact linearity of weight-space convex combinations:
  

  $$
  W_{\text{base}} + U_l \big((1-\alpha)R_l^{(a)} + \alpha R_l^{(b)}\big) V_l^\top = (1-\alpha) W_l^{(a)} + \alpha W_l^{(b)}.
  $$

* **Spatial Anchor Routing Map (v4 Addition):** Given $M$ learned 3D Gaussian anchors $\{(\mu_m, \sigma_m)\}_{m=1}^M$ (with $\mu_m \in \mathbb{R}^3$, $\sigma_m \in \mathbb{R}_+^3$), define smooth unnormalized or softmax-bounded spatial envelopes:
  

  $$
  g_m(x) = \exp\!\left(-\frac{1}{2}\left\|\frac{x - \mu_m}{\sigma_m}\right\|_2^2\right), \qquad m = 1, \dots, M.
  $$

* **Block-Structured Canonical Forward Pass:** A shape code $\theta_i = (R_{\text{in}}, c_{\text{in}}, \{R_l^{(0)}, \{R_l^{(m)}\}_{m=1}^M, c_l\}_{l=0}^{L-1}, \Delta w_{\text{out}}, \Delta b_{\text{out}})$ modulates the frozen base frame as:
  

  $$
  y_{\text{in}}(x) = W_{\text{in}} x + b_{\text{in}} + 0.25\,U_{\text{in}}\big(R_{\text{in}} x + c_{\text{in}}\big), \qquad h^{(0)}(x) = \sin\!\big(\omega \odot y_{\text{in}}(x)\big),
  $$

  $$
  h^{(l+1)}(x) = \text{SiLU}\!\left(W_{\text{base}}^{(l)} h^{(l)} + b_{\text{base}}^{(l)} + U_{l,0}\!\left(R_l^{(0)} V_{l,0}^\top h^{(l)}\right) + \sum_{m=1}^{M} g_m(x)\,U_{l,m}\!\left(R_l^{(m)} V_{l,m}^\top h^{(l)}\right) + U_l c_l\right),
  $$

  $$
  f_{\theta_i}(x) = \sqrt{\|x\|_2^2 + \epsilon} - r_{\text{prior}} + \big(w_{\text{out}} + \Delta w_{\text{out}}\big)^\top h^{(L)}(x) + \big(b_{\text{out}} + \Delta b_{\text{out}}\big).
  $$

  
  *(Note: When* $M = 0$*, this reduces identically to the global Canonical INR used in v1–v3.)*

* **Exact & Tetrahedral Finite-Difference Eikonal Regularizer (Neuralangelo-style):** For regular tetrahedron unit directions $v_1 = (1,-1,-1)$, $v_2 = (-1,-1,1)$, $v_3 = (-1,1,-1)$, $v_4 = (1,1,1)$ satisfying $\sum_{k=1}^4 v_k v_k^\top = 4 I_3$:
  

  $$
  \hat{\nabla}_x f_\theta(x) = \frac{1}{4\delta}\sum_{k=1}^{4} f_\theta(x + \delta v_k)\,v_k, \qquad \mathcal{L}_{\text{eik}} = \mathbb{E}_{x}\Big[\big|\|\hat{\nabla}_x f_\theta(x)\|_2 - 1\big|\Big].
  $$

* **Phase 1 Composite Objective:**
  

  $$
  \mathcal{L}_{\text{P1}} = \lambda_0 \mathbb{E}_{x \in \mathcal{S}_{\text{gt}}}\big[|f_\theta(x)|\big] + \lambda_s \mathbb{E}_{(x,s) \in \mathcal{S}_{\text{surf}}}\big[w_{\text{asym}}(x,s)\,w_{\text{curv}}(x)\,|f_\theta(x) - s|\big] + \lambda_u \mathbb{E}_{(x,s) \in \mathcal{S}_{\text{unif}}}\big[|f_\theta(x) - s|\big] + \lambda_e \mathcal{L}_{\text{eik}} + \lambda_w \sum_l \|W_{\text{base}}^{(l)}\|_F^2 + \lambda_\theta \|\theta\|_2^2,
  $$

  
  where the asymmetric interior guard is $w_{\text{asym}} = 4.0$ if $(s < 0 \text{ and } f_\theta(x) > s)$ else $1.0$, and thin-structure weight $w_{\text{curv}}(x) = 1 + \alpha_{\text{thin}}\,\mathbb{I}(\min(f_{\text{gt}}(x+\delta n), f_{\text{gt}}(x-\delta n)) > -\tau_{\text{thin}})$.

### 4.3 Phase 2: Canonical Core Fitting, Harmonic Orthogonality & FP32 Fisher Metric

* **Per-Shape MAP Core Fitting:** With Phase 1 parameters frozen, each shape $i$ minimizes $\mathcal{L}_{\text{P2}}(\theta_i)$ independently starting from $\bar{\theta}$ (the Phase 1 mean code):
  

  $$
  \theta_i^* = \arg\min_{\theta_i}\;\; 4.0\,\mathcal{L}_{\text{zero}}(\theta_i) + 2.5\,\mathcal{L}_{\text{surf,asym}}(\theta_i) + 1.0\,\mathcal{L}_{\text{unif}}(\theta_i) + 0.08\,\mathcal{L}_{\text{eik}}(\theta_i) + \lambda_{\text{reg}}\|\theta_i - \bar{\theta}\|_2^2.
  $$

* **Why High-**$\omega$ **Global Sinusoids Orthogonalize Similar Shapes:** For a neuron $h_k(x) = \sin(\omega_k w_k^\top x + \phi_k)$, a geometric shift $\Delta x$ between two similar chairs produces a phase shift $\Delta \phi_k = \omega_k w_k^\top \Delta x$:
  

  $$
  \sin(\theta_k + \Delta\phi_k) = \cos(\Delta\phi_k)\sin(\theta_k) + \sin(\Delta\phi_k)\cos(\theta_k).
  $$

  
  Because $\langle \sin\theta_k, \cos\theta_k \rangle_{L^2} = 0$, when $\omega_k \in [20, 36]$ and $\|\Delta x\| \approx 0.04$, $\Delta\phi_k \approx \pi/2 \implies \cos(\Delta\phi_k) \approx 0$. In multi-layer multiplicative compositions, product-to-sum identities $\sin(\alpha)\sin(\beta) = \frac{1}{2}[\cos(\alpha-\beta) - \cos(\alpha+\beta)]$ expand this decorrelation exponentially across beat frequencies, driving inter-instance weight cosine to $\approx 0$. Spatial Gaussian envelopes $g_m(x)$ plus bounded $\omega \le 16$ localize phase shifts so unaltered parts remain aligned.

* **Exact FP32 Gauss-Newton Diagonal Fisher Metric (Rademacher Estimator):** The local pullback of the $L^2$ surface function metric onto weight space is the Gauss-Newton Fisher matrix $F(\theta_i) = \frac{1}{M}\sum_{j=1}^{M} J_j^\top J_j$, where $J_j = \nabla_{\theta} f_{\theta_i}(x_j) \in \mathbb{R}^{1 \times P}$. Using $K$ independent Rademacher probe vectors $v^{(k)} \in \{-1, +1\}^M$:
  

  $$
  \hat{F}_{\text{diag}}(\theta_i) = \frac{1}{K}\sum_{k=1}^{K}\left(\nabla_{\theta}\left[\frac{1}{\sqrt{M}}\sum_{j=1}^{M} v_j^{(k)} f_{\theta_i}(x_j)\right]\right)^{\odot 2} \in \mathbb{R}^P, \qquad \mathbb{E}_v\big[\hat{F}_{\text{diag}}(\theta_i)\big] = \text{diag}\big(F(\theta_i)\big).
  $$

* **Normalized-Coordinate Fisher Transformation & Tempering (Prevents FP16 Underflow):** Under z-score normalization $\tilde{\theta}_i = (\theta_i - \mu_\theta) \oslash \sigma_\theta$, the chain rule transforms the diagonal Fisher metric as:
  

  $$
  F_{\text{norm}, i} = \hat{F}_{\text{diag}}(\theta_i) \odot \sigma_\theta^{\odot 2}, \qquad \tilde{F}_i = \text{clip}\!\left(\left(\frac{F_{\text{norm}, i}}{\text{median}(F_{\text{norm}})}\right)^{0.5},\; 0.2,\; 10.0\right).
  $$

  
  All accumulation and median scaling **must** occur in FP32 before storing $\tilde{F}_i \in [0.2, 10.0]$ in FP16.

### 4.4 Phase 3: Fisher-Riemannian Semi-Whitened Spectral VAE

* **Semi-Whitened Fisher-SVD Skip Initialization:** Let $\bar{f} = \frac{1}{N}\sum_{i=1}^N \tilde{F}_i \in \mathbb{R}^P$ and $D_F = \text{diag}(\bar{f}^{1/2})$. Compute the rank-$d$ ($d = 512$) SVD of the Fisher-weighted normalized code matrix $\tilde{\Theta} D_F = U_d \Sigma_d V_d^\top$, with singular standard deviations $s_k = \Sigma_{d,kk}/\sqrt{N-1}$ and semi-whitening exponent $p = 0.50$:
  

  $$
  W_{\text{enc}}^{\text{init}} = \text{diag}(s_k^{-p})\,V_d^\top D_F, \qquad W_{\text{dec}}^{\text{init}} = D_F^{-1}\,V_d\,\text{diag}(s_k^{p}).
  $$

  
  Verify exact linear reconstruction on the top-$d$ subspace: $W_{\text{dec}}^{\text{init}} W_{\text{enc}}^{\text{init}} = D_F^{-1} V_d V_d^\top D_F$, which is the exact orthogonal projection under the Riemannian inner product $\langle a, b \rangle_F = a^\top D_F^2 b$.

* **Residual SVD-Skip KL-VAE:**
  

  $$
  \mu_z = W_{\text{enc}} \tilde{\theta} + \Delta\mu_\phi(\tilde{\theta}), \qquad \log\sigma_z^2 = \text{clip}\big(h_\phi(\tilde{\theta}), -7.0, 2.0\big), \qquad z = \mu_z + \sigma_z \odot \epsilon,
  $$

  $$
  \hat{\tilde{\theta}} = W_{\text{dec}} z + \Delta\theta_\psi(z), \qquad \hat{\theta} = \hat{\tilde{\theta}} \odot \sigma_\theta + \mu_\theta.
  $$

* **Gradient-Balanced Function-Space + Semantic-Aligned Objective (v4):**
  

  $$
  \mathcal{L}_{\text{fish}} = \mathbb{E}\Big[\big\|\tilde{F}_i^{1/2} \odot (\hat{\tilde{\theta}}_i - \tilde{\theta}_i)\big\|_2^2\Big], \qquad \mathcal{L}_{\text{KL}} = -\frac{1}{2}\mathbb{E}\big[1 + \log\sigma_z^2 - \mu_z^2 - \sigma_z^2\big],
  $$

  $$
  \mathcal{L}_{\text{3D-GT}} = \mathbb{E}_{(x, s_{\text{gt}})}\Big[w(x, s_{\text{gt}})\,\big|f_{\hat{\theta}_i}(x) - s_{\text{gt}}\big|\Big], \qquad \mathcal{L}_{\text{sem}} = 1 - \cos\!\Big(P_{\text{sem}}\big(z_{\text{coarse}}\big),\; e_{\text{CLIP}}(i)\Big),
  $$

  $$
  \mathcal{L}_{\text{S3}} = \mathcal{L}_{\text{fish}} + \alpha_{\text{fn}}\,\underbrace{\text{sg}\!\left(\frac{\|\nabla_{\hat{\tilde{\theta}}}\mathcal{L}_{\text{fish}}\|_2}{\|\nabla_{\hat{\tilde{\theta}}}\mathcal{L}_{\text{3D-GT}}\|_2 + \epsilon}\right)}_{\text{EMA gradient-norm balance}}\,\mathcal{L}_{\text{3D-GT}} + \beta_{\text{KL}}\mathcal{L}_{\text{KL}} + \lambda_{\text{sem}}\mathcal{L}_{\text{sem}}.
  $$

* **Spectral Channel Energy Ordering:** For each latent channel $j \in \{1, \dots, 512\}$ with empirical latent std $\sigma_{z,j}$, its 3D functional energy is:
  

  $$
  E_j = \sigma_{z,j}\,\big\|D_F (W_{\text{dec}})_{:, j}\big\|_2.
  $$

  
  Reshaping $z \in \mathbb{R}^{512}$ into $T = 16$ ordered tokens of dimension $C = 32$ preserves descending spectral energy from Token $0$ (global silhouette/base) to Token $15$ (fine surface residuals).

### 4.5 Phase 4: Spectral Flow Matching, Guidance, Editing & 2-Rectified Flow

* **Linear Conditional Flow Matching (Rectified Flow):** Given standardized latent $x_1 = (z - \mu_z)/\sigma_z \in \mathbb{R}^{16 \times 32}$ and prior noise $x_0 = \epsilon \sim \mathcal{N}(0, I)$, the linear probability path and constant target velocity are:
  

  $$
  x_t = (1 - t)\,x_0 + t\,x_1, \qquad u_t(x_t \mid x_0, x_1) = x_1 - x_0, \qquad t \in [0, 1].
  $$

* **Mixed Logit-Normal + Uniform Timestep Schedule & Energy-Weighted Loss:** With probability $0.80$, $t = \text{sigmoid}(\xi)$ where $\xi \sim \mathcal{N}(0, 1)$; with probability $0.20$, $t \sim \mathcal{U}(0, 1)$. Weighting token channels by $w_E = (E / \bar{E})^\alpha / \overline{(E/\bar{E})^\alpha}$ ($\alpha = 0.35$):
  

  $$
  \mathcal{L}_{\text{FM}}(\Phi) = \mathbb{E}_{x_0, x_1, t, y}\Big[\big\|w_E^{1/2} \odot \big(v_\Phi(x_t, t, y) - (x_1 - x_0)\big)\big\|_2^2\Big].
  $$

* **Perceiver Resampler Conditioning:** Compresses $S = 72$ Flan-T5 token states $H_{\text{T5}} \in \mathbb{R}^{72 \times 768}$ into $K = 8$ learnable part-centric queries $Q \in \mathbb{R}^{8 \times D}$ via QK-normalized cross-attention, preventing exact training-caption memorization, while pooled OpenCLIP injects global class semantics via adaLN-Zero.

* **Second-Order Heun ODE Solver (**$K$ **steps,** $\Delta t = 1/K$**):**
  

  $$
  \tilde{x}_{k+1} = x_k + \Delta t\,\hat{v}(x_k, t_k), \qquad x_{k+1} = x_k + \frac{\Delta t}{2}\Big(\hat{v}(x_k, t_k) + \hat{v}(\tilde{x}_{k+1}, t_{k+1})\Big).
  $$

* **Guidance Formulations:** Let $v_c = v_\Phi(x_t, t, y)$, $v_u = v_\Phi(x_t, t, \varnothing)$, and $v_{\text{weak}} = v_{\Phi_{\text{weak}}}(x_t, t, y)$:

  * *Standard CFG:* $\hat{v} = v_u + w(v_c - v_u)$.

  * *Adaptive Projected Guidance (APG, Sadat et al., ICLR 2025):* Decompose $\Delta = v_c - v_u$ parallel and orthogonal to $v_c$:
    

    $$
    \Delta_\parallel = \frac{\langle \Delta, v_c \rangle}{\|v_c\|_2^2 + \epsilon}v_c, \qquad \Delta_\perp = \Delta - \Delta_\parallel, \qquad \hat{v}_{\text{APG}} = v_u + w\big(\eta_\parallel \Delta_\parallel + \Delta_\perp\big).
    $$

  * *Limited-Interval Guidance (Kynkäänniemi et al., NeurIPS 2024):* Apply $w(t) > 1$ only on $t \in [t_{\text{lo}}, t_{\text{hi}}]$ with cosine ramp-down to $w(t) = 1.0$ (pure $v_c$) for $t \ge t_{\text{hi}}$ to heal thin geometry on-manifold.

  * *Autoguidance (Karras et al., NeurIPS 2024):* $\hat{v}_{\text{AG}} = v_c + w_{\text{auto}}(v_c - v_{\text{weak}})$.

  * *Spectral Fine-Token Tapering:* Multiply final latent by $\tau_j = \text{clip}\big((E_j / E_{\max})^\gamma, 0.80, 1.0\big)$ with light $\gamma \in [0.06, 0.12]$.

* **Zero-Shot Soft-Release Spectral Part Editing:** Lock coarse tokens $0 \dots k-1$ along the source interpolation path $x_t^{[:k]} = (1-t)\epsilon^{[:k]} + t\,x_{1,\text{src}}^{[:k]}$ for $t < t_{\text{rel}} = 0.45$, then release all tokens for $t \ge t_{\text{rel}}$ so target-prompt parts (e.g., 5-star wheels) blend seamlessly into the source silhouette.

* **2-Rectified Flow Straightening (Liu et al., ICLR 2023):** Generate deterministic teacher pairs $(z_0, z_1)$ from the winning sampler and fine-tune $v_{\Phi_2}$ on straight chords:
  

  $$
  \mathcal{L}_{\text{RF2}}(\Phi_2) = \mathbb{E}_{(z_0, z_1, y), t \sim \mathcal{U}(0,1)}\Big[\big\|v_{\Phi_2}\big((1-t)z_0 + t z_1,\, t,\, y\big) - (z_1 - z_0)\big\|_2^2\Big].
  $$

## 5. Comprehensive Failure & Postmortem Registry (36 Approaches Tried Across v0–v3)

Every mathematical formula, architecture variant, loss term, training schedule, and engineering hack tried across the entire project history—grouped by subsystem—with exact evidence of why it failed or underperformed.

### A. Dataset, Geometry & Captioning Failures (1–6)

1. **Pre-Watertighted Old ShapeNet Chair Dataset (**$[-0.85, 0.85]^3$**)**

   * *Approach:* Train Phases 1–4 on an older externally watertighted ShapeNet chair SDF dataset.

   * *Failure:* Even Phase 2 GT melted 5-star rolling casters into amorphous blobs (`sid=1475`, `sid=1645`) and dropped thin armrest brackets (`MeanComp` $= 2.00$ on rolling chairs).

   * *Root Cause:* Aggressive voxel/flood-fill watertighting destroyed sub-centimeter geometry before the neural field ever saw it.

   * *Resolution:* Switched to native `EPFL-IVRL/ShapeNetSDF` ($[-1, 1]^3$, exact $262\text{k}$ zero-level surface + near-surface + uniform SDFs).

2. **PyArrow `.as_py()` Row-by-Row Parquet Extraction**

   * *Approach:* Convert nested Parquet columns via `tbl.column(...)[ri].as_py()` into Python lists before NumPy conversion.

   * *Failure:* Took $\sim 45\text{–}60\text{ s}$ CPU parse time *per shard* (nearly $1\text{ h}$ just deserializing 80 shards).

   * *Root Cause:* Materializing millions of Python `float` objects per chair.

   * *Resolution:* Zero-copy Arrow C++ `slice().combine_chunks().flatten().to_numpy()` ($\sim 100\times$ faster).

3. **VLM / OpenCLIP Zero-Shot Synthetic Captioning Pipeline**

   * *Approach:* Render every training chair and auto-caption via OpenCLIP attribute matching or VLM prompting.

   * *Failure:* Slow ($25+\text{ min}$), hallucinated parts (e.g., mislabeling legs vs. swivel bases), and poor linguistic diversity.

   * *Root Cause:* Noisy 2D rendered views lacked 3D structural fidelity and misaligned with natural text queries.

   * *Resolution:* Replaced with exact 1-to-1 MD5 hash join against official `tiange/Cap3D` ShapeNet (`03001627`, $100\%$ verified match).

4. **32-Token Flan-T5 Truncation (`T5_MAX_LEN = 32`)**

   * *Approach:* Encode Cap3D captions truncated to 32 tokens to save memory.

   * *Failure:* Second-sentence base/leg descriptions ("supported by a five-star wheeled swivel base") were silently chopped off, causing poor base adherence.

   * *Root Cause:* Multi-sentence Cap3D captions average $\sim 45\text{–}65$ T5 tokens.

   * *Resolution:* Increased `T5_MAX_LEN` to $72$ tokens.

5. **Global `"3D structure: ..."` Heuristic Caption Prefix on All Chairs (v2.0)**

   * *Approach:* Prepend heuristic 3D-tag prefixes (`"3D structure: dining chair, high backrest, open leg frame..."`) to every single training caption.

   * *Failure:* Hero 48 CLIP `R@1` / `R@3` dropped ($25.0\% \to 20.8\%$, $56.3\% \to 43.8\%$).

   * *Root Cause:* Heuristic seat-plane bounding-box classifiers mislabeled many chairs (e.g., tagging curved armchairs or stools inaccurately), injecting noisy label contradictions into clean Cap3D prose.

   * *Resolution:* Removed global prefix; kept pure color-stripped Cap3D and applied an explicit tag *exclusively* on strictly verified backless stools (`back_frac < 0.14`, fixing `BacklessH` from $1.05 \to 0.496$).

6. **Aggressive** $4.5\times$ **Inverse-Frequency Archetype Oversampling (v2.0)**

   * *Approach:* Sample batches using $w_a \propto 1/\sqrt{N_a}$ capped at $4.5\times$ to boost rare classes (cantilever, rocking, backless).

   * *Failure:* Distorted the learned unconditional/marginal chair prior, degrading $N=256$ `1-NNA` to $64.2\%$ and `COV` to $46.9\%$.

   * *Root Cause:* Oversampling rare classes shifted the generated distribution away from the natural validation distribution evaluated by `1-NNA` and `JSD`.

   * *Resolution:* Reverted to uniform training sampling with only a tiny $1.25\times$ bump on verified backless stools ($< 0.5\%$ prior shift).

### B. Phase 1 Base-Frame INR Failures (7–11)

 7. **Widening Base INR to** $D = 384$ **with High-Frequency Log-Spaced** $\omega \in [6, 36]$ **and** $\omega \in [6, 45]$ **(v2.0–v2.2)**

    * *Approach:* Increase hidden width $256 \to 384$ and triple max frequency $12 \to 36$ (and $45$ in pilot) to capture sharper wheels.

    * *Failure:* Triggered severe $\sin/\cos$ quadrature phase decorrelation across instances: 256-chair `EffRank` rose $164.3 \to 182.5$, `Mean|Cos|` dropped $25\%$ ($0.0662 \to 0.0495$), `512-D` unseen val variance dropped $64.8\% \to 58.6\%$, Stage 3 IoU crashed $85\% \to 66\%$, and Phase 4 `1-Comp` collapsed $57\% \to 29\%$.

    * *Root Cause:* At $\omega = 36$, a $4\text{ cm}$ part offset rotates phase by $\approx 90^\circ$ ($\sin \to \cos$), orthogonalizing similar chairs in weight space and shrinking NTK spatial overlap.

    * *Resolution:* Reverted to $D = 256$ and $\omega_{\max} \le 14\text{–}16$; v4 adds spatial Gaussian anchor envelopes to isolate local high frequencies without global phase interference.

 8. **Standard Kaiming-Normal Init + Tiny Weight Decay (**$10^{-5}$**) on Frozen `w_bases` (v2.0)**

    * *Approach:* Initialize `w_bases` with `kaiming_normal_(nonlinearity="relu")` and `weight_decay = 1e-5`.

    * *Failure:* Frozen hidden layer Frobenius norms exploded to `[34.37, 27.23, 21.43]` (vs. v1's `[10.72, 8.17, 4.72]`)—a $\sim 48\times$ larger product across 3 layers. Phase 2 codes had to grow $2.1\times$ wider (`raw_RMS = 0.392`), and every Stage 3/4 approximation error was amplified $\sim 15\times$, shattering meshes.

    * *Root Cause:* High Lipschitz constant of the frozen base decoder destroyed error tolerance for downstream generative stages.

    * *Resolution:* Gentle depth-tapering init ($\sigma_l = 0.04 \times 0.82^l$) + explicit `weight_decay = 5e-3` on `w_bases` restored `[11.99, 7.21, 5.27]` and jumped Phase 4 `1-Comp` from $29\% \to 50.0\%$ in v3.

 9. **Global-Support Sinusoidal Layers Without Spatial Localization (v1–v3)**

    * *Approach:* Use global dense $48 \times 48$ hidden cores $R_l$ acting uniformly over $[-1, 1]^3$.

    * *Failure:* Even with $D = 256$ and smooth `w_bases` in v3, changing one part (e.g., 4 legs $\to$ 5-star wheels) perturbed all $7,441$ weights globally, leaving `512-D` unseen variance at $51.3\%$ and causing Stage 3 `F@1%` to drop from $89.9\% \to 50.0\%$.

    * *Root Cause:* Global Fourier features lack spatial support; local part swaps require global wave cancellations across all hidden cores.

    * *Resolution:* v4 Spatially-Localized Gabor/Anchor Canonical Frames ($1$ global coarse core + $M$ Gaussian-gated local cores).

10. **Unconstrained LoRA (**$A_i B_i^\top$**) & Asymmetric-Masked Additive LoRA**

    * *Approach:* Replace canonical core $R_i$ with parameter-matched low-rank factors $A_i B_i^\top$ ($k = 24$), with or without a fixed $I_k$ block mask.

    * *Failure:* Higher effective rank ($30.87$ vs. $29.78$), worse reconstruction SDF L1 ($0.0023$ vs. $0.0$), and significantly worse linear midpoint Eikonal error ($0.3529$ vs. $0.2996$).

    * *Root Cause:* Bilinear $GL(r)$ gauge redundancy plus quadratic midpoint cross-terms $\frac{1}{4}(A_1 B_2^\top + A_2 B_1^\top)$ corrupt interpolations and diffusion trajectories.

    * *Resolution:* Retained exact linear gauge-free canonical cores $U R_i V^\top$ as CFSD's foundational Section 3.1 theorem.

11. **Multiplicative LoRA (`mLoRA-Asym`, Yang et al., CVPR 2026) at Matched Budget**

    * *Approach:* Parameter-matched multiplicative modulation $W_{\text{eff}} = W_{\text{base}} \odot (1 + A_i B_i^\top)$ with disjoint column zero-masks.

    * *Failure:* Worst reconstruction L1 ($0.00384$), higher effective rank ($30.64$), and degraded midpoint Eikonal ($0.3437$ vs. CFSD's $0.2996$).

    * *Root Cause:* Multiplicative modulation scales base weights directly (cannot easily shift zero-crossings) and still inherits bilinear cross-term distortion on linear midpoints.

    * *Resolution:* Kept as our flagship CVPR 2026 baseline in the 4-Arm Gauge-Freedom Proof table.

### C. Phase 2 Fitting, Regularization & Fisher Failures (12–17)

12. **Pure FP32 Double-Backprop Analytical Eikonal During Phase 2 Fitting (v2.0 Cell 3 Initial)**

    * *Approach:* Compute exact `torch.autograd.grad(..., create_graph=True)` in FP32 across 1,600 steps for all 5,422 chairs.

    * *Failure:* Took $\sim 508\text{ s}$ per 85-chair shard ($\sim 10+\text{ h}$ on Tesla T4), risking repeated Colab disconnects.

    * *Root Cause:* Double-backprop graph overhead plus zero Tensor-Core utilization on T4 (`sm_75`).

    * *Resolution:* Replaced with fused FP16 Tensor-Core forward/backward + Neuralangelo-style $4$-point tetrahedral finite-difference Eikonal ($\sim 5\times$ faster, $112\text{ s}$/shard at $D=256$, cleaner Eikonal `0.188`).

13. **Casting Raw Gauss-Newton Diagonal Fisher to FP16 Before Global Normalization (v2.0–v2.1)**

    * *Approach:* Save `fi_b.half()` per shard before dividing by global scale.

    * *Failure:* $60.74\%$ of raw Fisher values underflowed to exact $0.0$; $95.78\%$ of `train_fisher` crushed at the $0.10$ clamp; $100.0\%$ **of `R_hid` (**$6,912$ **params) was flat** $0.100$ while `db_out` sat $200\times$ higher at $20.0$.

    * *Root Cause:* Squared per-weight gradients sit around $10^{-9}$ to $10^{-6}$, below FP16's subnormal underflow threshold ($6 \times 10^{-8}$).

    * *Resolution:* Accumulate and store per-shard Fisher in FP32, apply $F_{\text{norm}} = F_{\text{raw}} \odot \sigma_\theta^2$, median-normalize, and sqrt-temper *before* optional FP16 storage.

14. **Raw Un-Tempered Linear Fisher Weighting (**$F / \text{mean}(F)$**) Without** $\sigma_\theta^2$ **Jacobian**

    * *Approach:* Weight normalized-code MSE by raw $\hat{F}_{\text{diag}}(\theta)$ without multiplying by $\sigma_\theta^2$ or tempering.

    * *Failure:* Output bias `db_out` ($1$ scalar) and `c_in` dominated the Fisher norm by $20\times$–$200\times$, starving `R_hid` of SVD and VAE capacity.

    * *Root Cause:* Missing coordinate-change Jacobian $\partial\theta/\partial\tilde{\theta} = \sigma_\theta$ plus heavy-tailed dynamic range across layers.

    * *Resolution:* Exact normalized-space Fisher $F_{\text{norm}} = F_\theta \odot \sigma_\theta^2$ with square-root tempering $\text{clip}((F_{\text{norm}}/\text{med})^{0.5}, 0.2, 10.0)$.

15. **Mean-Normalized L2 Weight Penalty (`8e-5 * delta.pow(2).mean()`) Under Adam (v2.0–v2.2)**

    * *Approach:* Regularize Phase 2 codes with `.pow(2).mean()` multiplied by $8 \times 10^{-5}$.

    * *Failure:* Effectively zero regularization; `R_hid` expanded to `code_std = 0.429`.

    * *Root Cause:* Dividing by $P = 7,569$ shrunk per-weight gradient to $2.1 \times 10^{-8}$, negligible next to Adam's $\epsilon = 10^{-8}$ and adaptive denominator.

    * *Resolution:* Recognized the scaling bug; tested decoupled `AdamW` weight decay in the structured probe diagnostic.

16. **Heavy Decoupled `AdamW` Weight Decay (**$\text{wd} \in \{0.40, 0.80\}$**) on Phase 2 Codes**

    * *Approach:* Sweep strong `AdamW` decay on $\delta = \theta - \bar{\theta}$ to collapse per-chair nullspace drift.

    * *Failure:* Barely moved effective rank ($28.5 \to 27.8$ out of 32) or Dining–Dining cosine ($-0.01 \to +0.01$), worsened unseen SVD ratio ($3.12\times \to 3.26\times$), degraded Eikonal ($0.294 \to 0.392$), dropped `F@1%` ($58.4\% \to 50.6\%$), and broke thin swivel stems (`c=1` $\to$ `c=2`).

    * *Root Cause:* Identical-twin audit proved Phase 2 had *no* random optimization nullspace (`TWIN Cos = +0.987`); inter-chair orthogonality was structural (global sinusoidal phase shift), so shrinking the radius couldn't align different chairs.

    * *Resolution:* Abandoned heavy Phase 2 weight decay in favor of architectural localization (v4 spatial anchors).

17. **Over-Long Independent Adam Optimization (1,600–1,800 Steps in Unconstrained 7,569-D)**

    * *Approach:* Fit each chair independently for 1,600–1,800 Adam steps in unconstrained `7,569-D` space to chase peak single-chair `F@1%`.

    * *Failure:* Classic *Reconstruction vs. Generation* trade-off (Yao et al., CVPR 2025): Phase 2 `F@1%` rose to $89.9\%$, but each chair drifted deeper into nonlinear multi-layer harmonic interference, dropping unseen `512-D` variance to $51.3\%$.

    * *Root Cause:* Long independent optimization leaves the shared first-order NTK tangent space (Yüce et al., CVPR 2022; Dupont et al., ICML 2022).

    * *Resolution:* Gate 2 enforces the zero-training `512-D` projection floor *before* scaling Phase 2, pairing localized anchor frames with controlled fitting horizons.

### D. Phase 3 Stage-3 Compression Failures (18–23)

18. **Heavy One-Sided Asymmetric Sign Penalty in Stage 3 (`s3_asym_sign_w = 5.0`, v2.0)**

    * *Approach:* Add $5.0 \times \mathbb{I}(s_{\text{true}} < -0.001)\,\text{ReLU}(\hat{s} + 0.005)$ to prevent Stage 3 from erasing thin stems.

    * *Failure:* Biased the entire SDF negative (outward surface bloat), capping Stage 3 at `66.9% Val IoU` and `54.1% F@1%`.

    * *Root Cause:* Strong one-sided penalty rewards pushing *every* near-surface point slightly negative, shifting the zero-isosurface outward.

    * *Resolution:* Reduced `s3_asym_sign_w` to $0.0$–$0.25$ with tight $0.002$ margin, and shifted focus to fixing upstream `512-D` compressibility.

19. **Post-Hoc Compression of Low-Variance Global Weight Space (`512-D` VAE on** $51\%$**–**$58\%$ **SVD Manifold, v2–v3)**

    * *Approach:* Train a `7,441` $\to$ `768` $\to$ `512` residual MLP VAE on independently fitted global Phase 2 codes.

    * *Failure:* Validation Fisher loss increased monotonically from Epoch 1 to Epoch 85 (`0.574` $\to$ `0.619` in v3) while train loss fell (`0.443` $\to$ `0.320`); unseen `F@1%` collapsed from $89.9\%$ (Phase 2) to $50.0\%$ (Stage 3), making all downstream chairs look visibly worse than v1.

    * *Root Cause:* Unstructured dense MLP overfitted training codes while unable to recover the $49\%$ unseen variance missing from the global `512-D` span.

    * *Resolution:* Gate 2 spatial-anchor localization (lifts unseen `512-D` variance to $\ge 75\%$) + Gate 3 anchor-structured VAE trained with direct 3D GT SDF supervision.

20. **Widening Stage 3 Latent Bottleneck to `768-D` (`24 x 32` Tokens, v2.2)**

    * *Approach:* Expand Stage 3 from `512-D` to `768-D` (`hidden_dim = 1024`) hoping to fix the `54%` `F@1%` ceiling.

    * *Failure:* Stage 3 `F@1%` barely moved ($54.1\% \to 54.6\%$, `Val IoU` $66.1\% \to 66.4\%$), while Phase 4 unconditional `1-Comp` **plummeted to** $17.2\%$ (`N=256` `1-Comp` $= 25.2\%$, `EikMAE` $= 0.310$).

    * *Root Cause:* Confirmed Yao et al. (CVPR 2025) directly: expanding latent dimensionality injected 256 extra dimensions of unpredictable fine-band noise (Phase 4 fine band stuck at `1.300`) that broke diffusion convergence without fixing unseen generalization.

    * *Resolution:* Locked latent budget at compact `512-D` (`16 x 32` spectral tokens).

21. **Non-Whitened (**$p = 0$**) vs. Over-Whitened (**$p = 1.0$**) SVD-Skip Latents (v1 Ablations)**

    * *Approach:* Compare raw PCA scaling ($p = 0$) and full unit-variance whitening ($p = 1.0$) against semi-whitening ($p = 0.50$).

    * *Failure:* At $p = 0$, top singular modes had $100\times$ larger variance than fine modes, starving fine geometry in MSE flow matching; at $p = 1.0$, noisy trailing modes were amplified to equal amplitude as global silhouette modes, degrading `1-Comp`.

    * *Root Cause:* Extreme eigenvalue dynamic range in weight-space SVD.

    * *Resolution:* Semi-whitening ($p = 0.50$) proved optimal across every benchmark.

22. **Unweighted Surface Distillation Without Thin-Rod Detection (v1 Early Stage 3)**

    * *Approach:* Distill Stage 3 using uniform surface L1 over $[-0.85, 0.85]^3$.

    * *Failure:* Deleted central swivel stems (`sid=1645` had $15/40$ stem slices with $\min \text{SDF} = +0.0241 > 0$, permanently disconnecting seats from caster bases).

    * *Root Cause:* Thin cylindrical stems occupy $< 2\%$ of total chair surface area, so uniform L1 ignores them.

    * *Resolution:* Added local thin-slab detection ($\min(s(x+\delta d), s(x-\delta d)) > -0.004$) and curvature-weighted sampling.

23. **Stage 3 Distillation Only Against Phase 2 Surrogate SDFs (Compounding Drift)**

    * *Approach:* Supervise Stage 3 solely by querying `fast_inr(pts, theta_p2)` rather than true `ShapeNetSDF` ground-truth SDFs.

    * *Failure:* Stage 3 inherited every Phase 2 approximation error and compounded it with its own projection error.

    * *Root Cause:* Cascaded teacher-student error accumulation.

    * *Resolution:* v4 Stage 3 supervises `fast_inr(pts, theta_hat)` directly against cached ground-truth `ShapeNetSDF` zero-level and near-surface samples.

### E. Phase 4 DiT Architecture & Training Failures (24–29)

24. **Zero-Label Coarse-SVD `Cluster-CFG` Baseline (v1 Cell 3)**

    * *Approach:* Cluster top-4 coarse tokens into $K = 24$ $k$-means clusters and train a class-conditional DiT with CFG.

    * *Failure:* Underperformed text-conditioned models (`1-Comp` $= 42.2\%\text{–}43.0\%$, `MeanComp` $= 2.77\text{–}2.91$, zero semantic user control).

    * *Root Cause:* Unsupervised $k$-means clusters mixed distinct topologies (e.g., rolling bases and 4-leg frames sharing similar seats).

    * *Resolution:* Cut from v2–v4 pipelines.

25. **Raw 72-Token Flan-T5 Cross-Attention Without Perceiver Bottleneck + Long Scratch Training (v1 Early Cell 4)**

    * *Approach:* Feed all 72 Flan-T5 tokens directly into 10 cross-attention blocks for 35k steps with zero dropout or text noise.

    * *Failure:* Rapid text memorization (val loss rebounded sharply after $\sim 6\text{k}$ steps) and brittle out-of-distribution prompt adherence.

    * *Root Cause:* High-capacity cross-attention over 72 unique prose tokens easily memorized the 5,422 training caption-latent pairs.

    * *Resolution:* Introduced the **8-Query Perceiver Resampler** + text Gaussian noise ($\sigma = 0.025$) + $12\text{–}15\%$ T5 token dropout.

26. **Unregularized Dual CLIP + T5 Conditioning (CLIP Modality Dominance, v1 Test B)**

    * *Approach:* Inject both pooled OpenCLIP (via adaLN) and Flan-T5 (via cross-attention) simultaneously on every batch with zero independent modality dropout.

    * *Failure:* Test B decomposition revealed CLIP-only gain was $+0.0009$ while hurting late-timestep fine velocity (`-0.0045`), and cross-attention gates stayed starved (`CA` $< 0.02$) when initialized at $0.0$.

    * *Root Cause:* Pooled adaLN provides a lower-resistance shortcut early in training, starving token-level cross-attention.

    * *Resolution:* Non-zero `ca_gate_init = 0.05`, independent `25%` CLIP-only dropout, and differential learning rates.

27. **2-Stage Coarse-to-Fine Spectral Cascade DiT (`abl_2e_spectral_cascade`, v1 Overnight)**

    * *Approach:* Train separate Stage 4a (`Text` $\to$ tokens $0\dots 3$) and Stage 4b (`Clean tokens 0..3 + Text` $\to$ tokens $4\dots 15$).

    * *Failure:* Slower inference ($2\times$ ODE loops) and lower overall score than single-stage joint `16 x 32` DiT due to exposure bias between Stage 4a's sampled coarse tokens and Stage 4b's ground-truth training inputs.

    * *Root Cause:* Train/test distribution shift on the conditioning coarse tokens.

    * *Resolution:* Kept single-stage joint `16 x 32` DiT with spectral energy loss weighting (`energy_alpha = 0.35`).

28. **Closed-Form Auxiliary CLIP Ridge Probe Loss on Noisy** $x_1$ **Predictions (`abl_2d`, v1 Overnight)**

    * *Approach:* Regress coarse tokens ($128$-D) to CLIP embeddings via frozen Ridge matrix $W_{\text{probe}}$ and penalize cosine error during DiT training.

    * *Failure:* Marginal or negative impact on 3D realism (`1-NNA`, `1-Comp`) while adding training overhead.

    * *Root Cause:* Linear `128 -> 512` probe on raw unaligned latents had weak semantic accuracy, injecting noisy gradients into velocity prediction.

    * *Resolution:* Moved semantic alignment upstream into **Stage 3 (VA-VAE principle)** rather than imposing noisy proxy losses on Phase 4 velocity.

29. **Training Text DiT From Scratch With Hard `NEG_GAIN` Early Stopping (v2.1)**

    * *Approach:* Train `p4_v21a/b/c` from random init and hard-stop if `VaU - VaC <= 0` for 2 consecutive evaluations.

    * *Failure:* Killed all three models prematurely at Step 6,000 (`best_st = 4,000`, `VStd = 0.49` vs. converged `0.59`), starving the 3D backbone (`1-Comp = 29%`, `TrainNN = 0.185`).

    * *Root Cause:* Text branches overfit faster than a randomly initialized 3D diffusion backbone converges; stopping on text gain aborted 3D prior learning halfway.

    * *Resolution:* Two-stage warm-start (Stage 4A Unconditional warmup $\to$ Stage 4B Warm-Started Dual with differential LR `6e-5 / 3e-4` and warn-only `NEG_GAIN`), which drove `VaC` down to `1.2556` and `Gain` up to `+0.0282` in v3.

### F. Phase 4 Inference, Guidance, Editing & Meshing Failures (30–34)

30. **High Uniform Classifier-Free Guidance (`w_cfg = 3.0`–`4.0`, v1 Cell 4/6)**

    * *Approach:* Standard CFG $\hat{v} = v_u + w(v_c - v_u)$ at $w \in [3.0, 4.0]$ across all timesteps and tokens.

    * *Failure:* Catastrophically shattered topology (`1-Comp` dropped $51.6\% \to 36.7\%$, Hero 48 `1-Comp` $= 33.3\%$, `EikMAE` degraded $0.257 \to 0.327$).

    * *Root Cause:* Unbounded parallel extrapolation pushes latents radially off the Stage 3 manifold, exciting high-frequency SDF oscillations.

    * *Resolution:* Replaced with **Autoguidance** ($w_{\text{auto}} = 0.25\text{–}0.35$) for distributional realism and **Limited-Interval APG** ($w = 1.8$, $\eta_\parallel = 0.15$, $t \in [0.05, 0.65]$) for prompt adherence.

31. **Global Velocity Scaling (**$\gamma = 1.06$**) to Cure** $0.86\times$ **Latent RMS Contraction (v1 Debug Test C)**

    * *Approach:* Multiply predicted ODE velocity $\hat{v}$ by $1.06$ at every step to match real validation RMS.

    * *Failure:* Worsened fragmentation (`1-Comp` dropped to $31.2\%$, `MeanComp` rose to $3.62$).

    * *Root Cause:* Uniformly amplifying velocity also amplified noisy fine-token velocities, pushing trailing spectral channels off-manifold.

    * *Resolution:* Dropped velocity scaling; used soft RMS ceiling clamping ($\le 1.03 \times \text{target RMS}$) + light spectral taper.

32. **Over-Tapering Fine Spectral Tokens (**$\gamma \in \{0.18, 0.22\}$**, v2.1 Bonus Sweep)**

    * *Approach:* Strongly damp trailing fine tokens via $(E/E_{\max})^\gamma$ to force single-component meshes.

    * *Failure:* Degraded `1-NNA` by $+9.0\%$ ($52.73\% \to 61.72\%$) and `Score` by $-12.5$ points ($65.8 \to 53.3$) with no real topology gain.

    * *Root Cause:* Over-damping erased legitimate fine geometric structures (legs, armrests, thin slats), collapsing chairs toward smooth blobs.

    * *Resolution:* Calibrated light tapering at $\gamma \in [0.08, 0.10]$ (won both v2.1 and v3 sweeps).

33. **Hard-Locking Coarse Tokens** $0\dots 1$ **Through** $t = 1.0$ **During Part Editing (v1 Cell 5) & Hardcoding `hybrid_apg_ag` in Reflow-2 (v2.0)**

    * *Approach:* (a) Clamp $x_t^{[:2]}$ to the source chair for the entire ODE during editing; (b) distill 2-Rectified Flow from a hardcoded `hybrid_apg_ag` teacher even when it scored worst in the sweep.

    * *Failure:* (a) Source legs remained frozen, colliding with newly generated swivel bases; (b) Reflow-2 inherited the weakest sampler's artifacts (`Score = 48.6` teacher).

    * *Root Cause:* (a) Coarse tokens $0\dots 1$ carry base/leg layout; (b) Reflow teacher was not dynamically linked to the sweep winner.

    * *Resolution:* Soft-release editing (lock Token $0$ only until $t_{\text{rel}} = 0.45$) and dynamic teacher binding from `WIN_SAMPLER` (v3 2-step Reflow jumped to `Score = 85.4` at $1.8\text{ ms/chair}$).

34. **FlexiCubes / Dual Marching Cubes & Iso-Level Shifting (**$\text{level} = +0.008$**) to Fix Missing Stems (v1 Diagnostics)**

    * *Approach:* Replace Marching Cubes with FlexiCubes+QEF or shift extraction isosurface to $+0.008$ to reconnect broken stems.

    * *Failure:* FlexiCubes produced identical component counts (`sid=1475`: `c=3` vs `c=3`; `sid=1645`: `c=3` vs `c=2`), and `level = +0.008` left `1-Comp` flat at $37.5\%$ while visibly bloating surfaces.

    * *Root Cause:* Audit 2 proved the SDF had suffered true sign disappearance ($\min \text{SDF} = +0.0241$ across 15 stem slices); meshing algorithms cannot recover a zero-crossing that no longer exists in the field.

    * *Resolution:* Stopped post-hoc meshing workarounds; fixed SDF sign preservation upstream in Phases 1–3.

### G. Systems, Precision & Infrastructure Failures (35–36)

35. **Direct `os.replace(*.tmp, dst)` on Google Drive FUSE & Software BF16 on Tesla T4 (`sm_75`)**

    * *Approach:* (a) Atomic rename temp files directly inside `/content/drive/MyDrive/`; (b) enable `torch.bfloat16` unconditionally.

    * *Failure:* (a) Crashed `s3_v21b` at Epoch 37 with `FileNotFoundError` when Drive FUSE sync moved/locked the temp file; (b) software-emulated BF16 stalled T4 throughput and caused NaN/step-skip bursts without a `GradScaler` step-skip guard.

    * *Root Cause:* Google Drive FUSE is not POSIX-atomic for rapid renames, and Turing GPUs (`sm_75`) lack native BF16 Tensor Cores.

    * *Resolution:* Write checkpoints to local `/tmp/` first then `shutil.copyfile` with retry loops; auto-select `FP16 + GradScaler` on `sm < 80` and `BF16` on `sm >= 80`, skipping `sched.step()` / `ema.update()` on overflowed steps.

36. **In-Place Tensor Slice Broadcast Bug & Duplicate `v_u` ODE Calls (v2.1/v2.2)**

    * *Approach:* (a) In-place assignment `p_low[:, :, 1] = torch.rand(...)` during Stage 3 sampling; (b) calling `_call(model, ..., None)` twice inside `interval_apg` in v2.1.

    * *Failure:* (a) Crashed v2.2 Stage 3 Epoch 1 with `RuntimeError: expand([64, 1536, 3], size=[64, 1536])`; (b) wasted $33\%$ extra FLOPs on every `interval_apg` ODE step.

    * *Root Cause:* Shape/view edge case in autograd/broadcast assignment and uncached `v_u` reference.

    * *Resolution:* Construct `p_low` cleanly via `torch.stack([...], dim=-1)` and cache `v_u` once per step.

## 6. Extensive Categorized Literature Review (38 Key Papers, 2019–2026)

### Pillar 1: Weight-Space Learning, Gauge Symmetry & Neural Field Diffusion

 1. **Yang, Z., Salzmann, M., & Süsstrunk, S. (CVPR 2026).** *Weight Space Representation Learning via Neural Field Adaptation.* (arXiv:2512.01759, EPFL-IVRL). Introduces multiplicative LoRA (`mLoRA`) and asymmetric masking (`mLoRA-Asym`) to break neuron permutation and $GL(r)$ symmetries on 2D/3D neural fields, and releases `EPFL-IVRL/ShapeNetSDF`. **Direct competitor to CFSD Section 3.1.**

 2. **Erkoç, Z., Ma, F., Shan, Q., Nießner, M., & Dai, A. (ICCV 2023).** *HyperDiffusion: Generating Implicit Neural Fields with Weight-Space Diffusion.* Fits standalone MLPs per 3D/4D shape and diffuses directly over MLP weights. Motivated CFSD's gauge-fixing and Fisher-Riemannian metric fixes.

 3. **Dupont, E., Kim, H., Eslami, S. M. A., Rezende, D. J., & Rosenbaum, D. (ICML 2022).** *From Data to Functa: Your Data Point is a Function and You Can Treat It Like One.* Meta-learns shared SIREN base + low-dimensional shift modulations via 3 inner steps; proves shift-only matches shift+scale and drops $\omega_0 = 5$ on 3D shapes to stabilize generation.

 4. **Bauer, M., Dupont, E., Brock, A., Rosenbaum, D., Schwarz, J. R., & Kim, H. (ICML 2023).** *Spatial Functa: Scaling Functa to ImageNet Classification and Generation.* Proves global INR modulations collapse on complex distributions and solves it via spatially arranged local modulation grids. **Primary motivation for CFSD v4's spatially-routed anchor frames.**

 5. **Zhou, A., Yang, K., Jiang, Y., Burns, K., Xu, W., Sokota, S., Kolter, J. Z., & Finn, C. (NeurIPS 2023).** *Neural Functional Transformers.* Constructs $S_{\text{NP}}$-equivariant Transformer layers over raw neural-network weight spaces and maps INRs to spatial latent arrays (`INR2ARRAY`).

 6. **De Luigi, L., Cardace, A., Spezialetti, R., Ramirez, P. Z., Salti, S., & Di Stefano, L. (ICLR 2023).** *Deep Learning on Implicit Neural Representations of Shapes (`inr2vec`).* Compresses per-shape INR weights into compact latent vectors for classification, segmentation, and generation.

 7. **Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (ICLR 2022).** *LoRA: Low-Rank Adaptation of Large Language Models.* Establishes additive low-rank weight updates $W + AB^\top$, whose $GL(r)$ symmetry and bilinear interpolation distortion CFSD formally eliminates.

 8. **Ainsworth, S. K., Hayase, J., & Srinivasa, S. (ICLR 2023).** *Git Re-Basin: Merging Models Modulo Permutation Symmetries.* Formalizes linear mode connectivity barriers in weight space caused by hidden-unit permutations.

 9. **Navon, A., Shamsian, A., Achituve, I., Fetaya, E., Chechik, G., & Maron, H. (ICML 2023).** *Equivariant Architectures for Learning in Deep Weight Spaces.* Characterizes maximal linear equivariant layers for weight spaces.

10. **Ren, et al. (2025).** *HyPoGen: Optimization-Biased Hypernetworks for Implicit Neural Representation Generation.* Investigates iterative weight-update hypernetworks for INR parameter synthesis.

### Pillar 2: Implicit Neural Representations, Harmonic Analysis & Spatial Locality

11. **Park, J. J., Florence, P., Straub, J., Newcombe, R., & Lovegrove, S. (CVPR 2019).** *DeepSDF: Learning Continuous Signed Distance Functions for Shape Representation.* Foundational auto-decoder formulation for continuous 3D SDFs with Gaussian latent prior.

12. **Sitzmann, V., Martel, J., Bergman, A., Lindell, D., & Wetzstein, G. (NeurIPS 2020).** *Implicit Neural Representations with Periodic Activation Functions (SIREN).* Introduces sinusoidal activations $\sin(\omega_0 W x + b)$ and analyzes derivative/Eikonal properties.

13. **Tancik, M., Srinivasan, P., Mildenhall, B., Fridovich-Keil, S., Raghavan, N., Singhal, U., Ramamoorthi, R., Barron, J., & Ng, R. (NeurIPS 2020).** *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains.* Proves high-$\omega$ Fourier embeddings shrink the NTK spatial bandwidth as $1/\omega$—explaining both sharp single-shape fitting and inter-instance orthogonality.

14. **Yüce, G., Ortiz-Jiménez, G., Besbinar, B., & Frossard, P. (CVPR 2022).** *A Structured Dictionary Perspective on Implicit Neural Representations.* Proves INRs act as structured harmonic dictionaries whose spectrum expands exponentially with depth and that short-horizon fitting stays within the linear NTK dictionary.

15. **Fathony, R., Sahu, A. K., Willmott, D., & Kolter, J. Z. (ICLR 2021).** *Multiplicative Filter Networks (MFN).* Proves multiplicative sinusoidal/Gabor layers expand into exponentially many Fourier/Gabor beat-frequency atoms; introduces Gabor-windowed spatial localization.

16. **Lindell, D. B., Van Veen, D., Park, J. J., & Wetzstein, G. (CVPR 2022).** *BACON: Band-Limited Coordinate Networks for Multiscale Scene Representation.* Analytically bounds frequency spectra of multiplicative coordinate networks for controllable coarse-to-fine geometry.

17. **Saragadam, V., LeJeune, D., Tan, J., Balakrishnan, G., Veeraraghavan, A., & Baraniuk, R. G. (CVPR 2023).** *WIRE: Wavelet Implicit Neural Representations.* Replaces global sinusoids with continuous complex Gabor wavelets $\exp(i\omega x - |s x|^2)$, achieving simultaneous frequency and spatial localization.

18. **Mehta, I., Gharbi, M., Barnes, C., Shechtman, E., Ramamoorthi, R., & Chandraker, M. (ICCV 2021).** *Modulated Periodic Activations for Generalizable Local Functional Representations.* Uses localized latent grids modulating periodic activations for part-level generalization.

19. **Gropp, A., Yariv, L., Haim, N., Atzmon, M., & Lipman, Y. (ICML 2020).** *Implicit Geometric Regularization for Learning Shapes (IGR).* Introduces the Eikonal gradient-norm penalty $\big(\|\nabla_x f(x)\|_2 - 1\big)^2$ and geometric sphere initialization.

20. **Li, Z., Müller, T., Evans, A., Taylor, R. H., Unberath, M., Liu, M.-Y., & Lin, C.-H. (CVPR 2023).** *Neuralangelo: High-Fidelity Neural Surface Reconstruction.* Introduces finite-difference numerical gradients and curvature regularization for fast, accurate neural SDF optimization.

### Pillar 3: 3D Latent / SDF Generative Diffusion & Differentiable Meshing

21. **Chou, G., Bahat, Y., & Heide, F. (ICCV 2023).** *Diffusion-SDF: Conditional Generative Modeling of Signed Distance Functions.* Two-stage modulation-based SDF VAE + latent diffusion; demonstrates why diffusing raw SDF weights fails without a smooth compressed latent manifold.

22. **Shim, J., Kang, C., & Joo, K. (CVPR 2023).** *Diffusion-Based Signed Distance Fields for 3D Shape Generation (SDF-Diffusion).* Two-stage 3D voxel SDF latent diffusion for shape synthesis and completion.

23. **Zhang, B., Tang, J., Nießner, M., & Wonka, P. (SIGGRAPH 2023).** *3DShape2VecSet: A 3D Shape Representation for Neural Fields and Generative Diffusion Models.* Encodes 3D shapes into unordered latent vector sets via cross-attention for high-fidelity 3D latent diffusion.

24. **Shen, T., Munkberg, J., Hasselgren, J., Yin, K., Wang, Z., Chen, W., Gojcic, Z., Fidler, S., Sharp, N., & Gao, J. (SIGGRAPH 2023).** *Flexible Isosurface Extraction for Gradient-Based Mesh Optimization (FlexiCubes).* Dual Marching Cubes with learnable deformation/QEF weights (audited in our v1 diagnostics).

### Pillar 4: Latent Space Optimization Dilemma & Semantic Alignment

25. **Yao, J., Yang, B., & Wang, X. (CVPR 2025).** *Reconstruction vs. Generation: Taming Optimization Dilemma in Latent Diffusion Models (VA-VAE).* Proves higher-dimensional unconstrained tokenizers hurt downstream DiT generation (exactly matching our v2.2 `768-D` failure!) and resolves it by aligning VAE latents with pretrained foundation features.

26. **Yu, S., Kwak, S., Jang, H., Jeong, J., Huang, J., Shin, J., & Xie, S. (ICLR 2025).** *Representation Alignment for Generation: Training Diffusion Transformers is Easier Than You Think (REPA).* Aligns intermediate DiT hidden states with pretrained semantic encoders, accelerating convergence by up to $17.5\times$.

27. **Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (CVPR 2022).** *High-Resolution Image Synthesis with Latent Diffusion Models (LDM).* Establishes the two-stage KL-VAE + latent diffusion paradigm.

28. **Kingma, D. P., & Welling, M. (ICLR 2014).** *Auto-Encoding Variational Bayes.* Foundational KL-regularized variational autoencoder formulation.

### Pillar 5: Flow Matching, Diffusion Transformers & Step Distillation

29. **Peebles, W., & Xie, S. (ICCV 2023).** *Scalable Diffusion Models with Transformers (DiT).* Introduces adaLN-Zero Transformer blocks for latent diffusion.

30. **Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (ICLR 2023).** *Flow Matching for Generative Modeling.* Establishes simulation-free conditional flow matching over continuous normalizing flows.

31. **Liu, X., Gong, C., & Liu, Q. (ICLR 2023).** *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* Introduces linear paths $x_t = (1-t)x_0 + t x_1$ and Reflow trajectory straightening for 1–4 step ODE sampling.

32. **Esser, P., Kulal, S., Blattmann, A., Entezari, R., Müller, J., Saini, H., Levi, Y., Lorenz, D., Sauer, A., Boesel, F., Podell, D., Dockhorn, T., English, Z., & Rombach, R. (ICML 2024).** *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (SD3).* Introduces logit-normal timestep sampling and QK-normalized multi-modal Transformer conditioning.

33. **Ma, N., Goldstein, M., Albergo, M. S., Boffi, N. M., Vanden-Eijnden, E., & Xie, S. (ECCV 2024).** *SiT: Exploring Flow and Diffusion-based Generative Models with Scalable Interpolant Transformers.* Unifies stochastic interpolants and flow matching inside DiT backbones.

34. **Alayrac, J.-B., Donahue, J., Luc, P., Miech, A., Barr, I., Hasson, Y., Lenc, K., Mensch, A., Millican, K., Reynolds, M., Ring, R., Rutherford, E., Cabi, S., Han, T., Gong, Z., Samangooei, S., Monteiro, M., Menick, J., Borgeaud, S., Brock, A., Nematzadeh, A., Sharifzadeh, S., Binkowski, M., Barreira, R., Vinyals, O., Zisserman, A., & Simonyan, K. (NeurIPS 2022).** *Flamingo: A Visual Language Model for Few-Shot Learning.* Introduces the Perceiver Resampler used in CFSD to compress variable-length 72-token T5 sequences into $K=8$ fixed semantic queries.

### Pillar 6: Guidance Theory & Inference-Time Stabilization

35. **Ho, J., & Salimans, T. (NeurIPS Workshop 2021 / arXiv 2022).** *Classifier-Free Diffusion Guidance (CFG).* Standard conditional-unconditional velocity extrapolation.

36. **Karras, T., Aittala, M., Kynkäänniemi, T., Lehtinen, J., Aila, T., & Laine, S. (NeurIPS 2024).** *Guiding a Diffusion Model with a Bad Version of Itself (Autoguidance).* Guides a converged model using an under-trained checkpoint of itself—our #1 realism sampler in v2 and v3.

37. **Kynkäänniemi, T., Aittala, M., Karras, T., Laine, S., Aila, T., & Lehtinen, J. (NeurIPS 2024).** *Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models.* Proves restricting CFG to intermediate noise levels eliminates fine-detail degradation.

38. **Sadat, S., Hilliges, O., & Weber, R. M. (ICLR 2025).** *Eliminating Oversaturation and Artifacts of High Guidance Scales in Diffusion Models (APG).* Decomposes CFG updates into parallel (norm-inflating) and orthogonal (semantic) components, enabling crisp prompt adherence without manifold blow-up.

### Pillar 7: Datasets, Text Encoders & Evaluation Standards (Reference Citations)

* **Chang, A. X., et al. (2015).** *ShapeNet: An Information-Rich 3D Model Repository.*

* **Luo, T., Rockwell, C., Lee, H., & Johnson, J. (NeurIPS 2023).** *Scalable 3D Captioning with Pretrained Models (Cap3D).*

* **Yang, G., Huang, X., Hao, Z., Liu, M.-Y., Belongie, S., & Hariharan, B. (ICCV 2019).** *PointFlow: 3D Point Cloud Generation with Continuous Normalizing Flows.* (Standardizes `1-NNA`, `COV`, `MMD`, and `JSD` benchmarks).

* **Chung, H. W., et al. (JMLR 2024).** *Scaling Instruction-Finetuned Language Models (Flan-T5).*

* **Cherti, M., et al. (CVPR 2023).** *Reproducible Scaling Laws for Contrastive Language-Image Learning (OpenCLIP).*

## 7. Immediate Next Execution Sequence (Strict Gate Order)

1. **Execute Gate 0 (**$< 2\text{ min}$**):** Render our fixed 16-chair unseen panel with true triangle-mesh shading across existing v3 Phase 2, Stage 3, and Phase 4 to visually confirm the exact defect before changing a single line of architecture.

2. **Execute Gate 1 + Gate 2 Pilot (**$\sim 13\text{ min}$ **total):** Train the `D = 256` **Spatially-Localized Gabor/Anchor Canonical Frame** ($1$ global + $8$ learned 3D Gaussian anchors) on 64 chairs, verify noise tolerance & spatial locality (Gate 1), then fit 200 train + 16 unseen val chairs and verify the **zero-training `512-D` SVD projection floor** hits `F@1%` $\ge 70\%$ and `UnseenValVar` $\ge 72\%$ (Gate 2).

3. **Lock Full Phase 2 + Gate 3 (**$\sim 80\text{ min}$**):** Scale Phase 2 to all 5,422 + 677 chairs only after Gate 2 passes, then train the direct-3D-GT + VA-VAE-aligned Stage 3 VAE and verify unseen reconstructions hit `F@1%` $\ge 75\%$ visually (Gate 3).

4. **Lock Gate 4 & Publication Package (**$\sim 90\text{ min}$**):** Run 64-chair overfit sanity check $\to$ Stage 4A Uncond $\to$ Stage 4B Warm Dual $\to$ full benchmark, Hero 48, spatial+spectral editing, 2-step Reflow, and 4-arm Gauge Proof, followed by a second ShapeNetSDF category (Airplanes) for multi-category publication proof.