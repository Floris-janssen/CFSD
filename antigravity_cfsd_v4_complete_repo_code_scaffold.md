# Antigravity Master Build Specification: CFSD v4 Repository Scaffold

> **Instructions for Google Antigravity Agent:**
> Execute this specification end-to-end in the current workspace to bootstrap the **CFSD v4** repository.
> 1. Create the exact directory tree defined in **Section 1**.
> 2. Write every file in **Sections 2–9** verbatim to disk (do not omit functions or leave placeholders).
> 3. Copy `CFSD_V4_RESEARCH_ROADMAP_AND_POSTMORTEM.md` into `docs/` if present in the workspace.
> 4. Install the package locally in editable mode (`pip install -e . --no-deps`) and run `pytest -q tests/test_smoke_cpu.py`.
> 5. Fix any environment/import issue until `pytest` passes 100% locally on CPU.
> 6. Initialize git (if not already a repo), create an initial commit (`git commit -m "init: cfsd v4 contract-gated scaffold"`), and report the test summary.

---

## 1. Repository Layout

~~~~text
cfsd-v4/
├── .gitignore
├── pyproject.toml
├── .agent/
│   └── rules/
│       ├── cfsd_contracts.md
│       └── known_pitfalls.md
├── docs/
│   └── CFSD_V4_RESEARCH_ROADMAP_AND_POSTMORTEM.md
├── configs/
│   └── v4_default.yaml
├── cfsd/
│   ├── __init__.py
│   ├── io_utils.py
│   ├── metrics.py
│   ├── render.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── phase1_localized_inr.py
│   │   ├── phase3_spectral_vae.py
│   │   ├── phase4_spectral_dit.py
│   │   └── sampler.py
│   ├── trainers/
│   │   ├── __init__.py
│   │   ├── phase1_trainer.py
│   │   ├── phase2_fitter.py
│   │   ├── phase3_trainer.py
│   │   └── phase4_trainer.py
│   └── gates/
│       ├── __init__.py
│       ├── gate0_render_audit.py
│       ├── gate1_base_contract.py
│       ├── gate2_pilot.py
│       ├── gate3_vae_contract.py
│       └── gate4_dit_suite.py
├── tests/
│   └── test_smoke_cpu.py
└── notebooks/
    └── colab_runner.ipynb
~~~~

---

## 2. Antigravity Workspace Rules

### File: `.agent/rules/cfsd_contracts.md`

~~~~markdown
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

3. **Category-Agnostic Novelty Mandate:**
   - Never hardcode chair-specific heuristics (e.g., $y < 0.05$ axis masks or text labels inside Phases 1–2). Use unsupervised 3D Gaussian spatial anchors and curvature/thin-slab sampling that generalize to any 3D category.
   - Keep Stage 3 (Fisher-Riemannian Spectral VAE) as Pillar 2 to distinguish CFSD from direct weight-space diffusion (HyperDiffusion, mLoRA-Asym).
~~~~

### File: `.agent/rules/known_pitfalls.md`

~~~~markdown
# Banned Anti-Patterns (Lessons from CFSD v0–v3)

Do NOT reintroduce any of the following bugs:
1. **FP16 Fisher Underflow:** Never cast raw squared gradients to `.half()` before multiplying by `code_std**2`, median-normalizing, and sqrt-tempering in FP32.
2. **Drive FUSE `os.replace()` Crashes:** Never call `os.replace(tmp, dst)` directly on `/content/drive/MyDrive/...`. Always use `cfsd.io_utils.safe_torch_save` (`/tmp` -> `shutil.copyfile` with retries).
3. **High-Frequency Global Sinusoids:** Never use global unwindowed $\omega > 16$ or Kaiming-normal `w_bases` with tiny weight decay ($10^{-5}$). Global $\omega = 36$ triggers $\sin/\cos$ quadrature phase orthogonality; large `w_bases` amplify downstream errors.
4. **In-Place Broadcast Slice Bugs:** Never assign `p_low[:, :, 1] = ...` in-place during surface distillation; construct coordinates cleanly via `torch.stack([...], dim=-1)`.
5. **Tesla T4 Software BF16:** Never force `torch.bfloat16` on `sm < 80`. Auto-select `FP16 + GradScaler` on T4 and skip `sched.step()` / `ema.update()` on overflowed steps.
6. **Hard `NEG_GAIN` Early-Stop:** Keep `NEG_GAIN` warn-only during Stage 4B warm-started text fine-tuning so text overfitting never aborts 3D backbone convergence prematurely.
7. **Speckled Point-Splat Audits:** Always render meshes with `cfsd.render.render_shaded_mesh_pil` (solid z-sorted anti-aliased triangles), never sparse point splats.
8. **Widening Stage 3 to 768-D:** Keep the diffusion bottleneck at `512-D` (`32x16` VAE -> `16x32` DiT tokens). Fix upstream compressibility instead of inflating latent noise.
~~~~

---

## 3. Packaging & Configuration

### File: `.gitignore`

~~~~text
__pycache__/
*.py[cod]
*.egg-info/
.pytest_cache/
dist/
build/
*.pt
*.pth
*.obj
*.ply
*.png
*.jpg
!docs/*.png
.ipynb_checkpoints/
.env
~~~~

### File: `pyproject.toml`

~~~~toml
[build-system]
requires = ["setuptools>=65.0"]
build-backend = "setuptools.build_meta"

[project]
name = "cfsd"
version = "4.0.0"
description = "Canonical Frame Spectral Diffusion (CFSD v4) — Spatially-Localized Gauge-Free 3D Weight-Space Diffusion"
requires-python = ">=3.10"
dependencies = [
    "numpy",
    "scipy",
    "pandas",
    "pyyaml",
    "Pillow",
    "matplotlib",
    "trimesh",
    "scikit-image",
    "torch",
]

[project.optional-dependencies]
dev = ["pytest"]
text = ["open-clip-torch", "transformers", "sentencepiece", "huggingface-hub", "pyarrow"]

[tool.setuptools.packages.find]
include = ["cfsd*"]
~~~~

### File: `configs/v4_default.yaml`

~~~~yaml
dataset:
  repo_id: "EPFL-IVRL/ShapeNetSDF"
  category: "chair"
  coord_bound: 1.02
  unit_scale: 2.0

phase1:
  hidden_dim: 256
  num_hidden: 3
  r_in: 32
  r_global: 24
  num_anchors: 8
  r_local: 12
  omega_global: [2.0, 6.0]
  omega_local: [8.0, 16.0]
  r_prior: 0.45
  train_subset: 512
  steps: 8000
  batch_size: 16
  lr_base: 1.5e-3
  lr_codes: 1.0e-2
  wbase_wd: 5.0e-3
  eik_weight: 0.10
  asym_weight: 4.0

phase2:
  steps: 1200
  batch_chairs: 43
  lr: 1.5e-2
  asym_weight: 4.0
  flip_weight: 2.5
  eik_weight: 0.08
  reg_weight: 1.0e-4
  fisher_probes: 8
  fisher_pts: 512

phase3:
  latent_tokens: 32
  latent_ch: 16
  hidden_dim: 768
  whiten_p: 0.50
  epochs: 90
  batch_size: 64
  beta_kl: 1.0e-4
  in_noise: 0.02
  asym_w: 0.20
  sem_align_w: 0.05
  lr_lin: 1.2e-4
  lr_res: 4.0e-4

phase4:
  token_shape: [16, 32]
  t5_max_len: 72
  hidden_size: 384
  depth: 10
  num_heads: 6
  perceiver_queries: 8
  energy_alpha: 0.35
  steps_4a_uncond: 18000
  steps_4b_dual: 14000
  batch_size: 128
  default_taper: 0.10

gates:
  gate1_max_wbase_fro: 13.0
  gate1_min_noise15_1comp: 70.0
  gate1_max_locality_leak: 0.12
  gate1_max_midpoint_eik: 0.24
  gate2_min_p2_f1: 85.0
  gate2_min_svd512_f1: 70.0
  gate2_min_svd512_valvar: 72.0
  gate2_min_cluster_gap: 0.10
  gate3_min_val16_f1: 75.0
  gate3_min_val_iou: 80.0
  gate3_min_noisy15_1comp: 65.0
~~~~

---

## 4. Core Infrastructure (`cfsd/`)

### File: `cfsd/__init__.py`

~~~~python
"""CFSD v4: Canonical Frame Spectral Diffusion."""
__version__ = "4.0.0"
~~~~

### File: `cfsd/io_utils.py`

~~~~python
"""Drive-FUSE-safe atomic I/O, hardware-safe AMP, git provenance, and self-verifying registry."""
import gc
import json
import math
import os
import shutil
import subprocess
import time
from datetime import datetime

import numpy as np
import torch
import yaml


def get_device_and_amp():
    if not torch.cuda.is_available():
        return "cpu", torch.float32, False, "CPU"
    major, minor = torch.cuda.get_device_capability(0)
    use_bf16 = major >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = not use_bf16
    name = f"{torch.cuda.get_device_name(0)} (sm_{major}{minor})"
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    return "cuda", amp_dtype, use_scaler, name


def make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def cleanup_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "nogit"


def load_yaml_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def json_sanitize(obj):
    if isinstance(obj, dict):
        return {str(k): json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return json_sanitize(obj.tolist())
    if isinstance(obj, torch.Tensor):
        return json_sanitize(obj.detach().cpu().tolist())
    return obj if isinstance(obj, (bool, str)) or obj is None else str(obj)


def safe_torch_save(obj, dst_path: str, retries: int = 4):
    """Writes to local /tmp first then copies to Drive with retries (prevents FUSE FileNotFoundError)."""
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    tmp_dir = "/tmp" if os.path.isdir("/tmp") else os.path.dirname(os.path.abspath(dst_path))
    local_tmp = os.path.join(tmp_dir, f"cfsd_v4_{os.getpid()}_{int(time.time()*1000)%100000}.pt")
    torch.save(obj, local_tmp)
    last_err = None
    for attempt in range(retries):
        try:
            shutil.copyfile(local_tmp, dst_path)
            break
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    else:
        raise last_err
    try:
        os.remove(local_tmp)
    except Exception:
        pass


def safe_json_save(obj, dst_path: str, retries: int = 4):
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    txt = json.dumps(json_sanitize(obj), indent=2)
    last_err = None
    for attempt in range(retries):
        try:
            with open(dst_path, "w", encoding="utf-8") as f:
                f.write(txt)
            return
        except Exception as e:
            last_err = e
            time.sleep(1.0 * (attempt + 1))
    raise last_err


def safe_load(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


class RegistryV4:
    """Self-verifying experiment registry that checks disk artifacts and stamps git commits."""
    def __init__(self, path: str):
        self.path = path
        if os.path.exists(path):
            try:
                self.data = json.load(open(path, "r", encoding="utf-8"))
            except Exception:
                self.data = {"experiments": {}}
        else:
            self.data = {"experiments": {}}
        self.data.setdefault("experiments", {})

    def is_done(self, eid: str, req_paths=None) -> bool:
        rec = self.data["experiments"].get(eid, {})
        if rec.get("status") != "completed":
            return False
        if req_paths:
            for p in req_paths:
                if not (p and os.path.exists(p)):
                    return False
        return True

    def is_gate_passed(self, gate_id: str) -> bool:
        rec = self.data["experiments"].get(gate_id, {})
        return rec.get("status") == "completed" and bool(rec.get("metrics", {}).get("passed", False))

    def get(self, eid: str, default=None):
        return self.data["experiments"].get(eid, default)

    def record(self, eid: str, status: str, stage: str, metrics=None, artifacts=None, dur=0.0, notes=""):
        self.data["experiments"][eid] = {
            "exp_id": eid,
            "stage": stage,
            "status": status,
            "git_commit": get_git_commit(),
            "timestamp": datetime.now().isoformat(),
            "duration_sec": round(float(dur), 1),
            "metrics": json_sanitize(metrics or {}),
            "artifacts": json_sanitize(artifacts or {}),
            "notes": notes,
        }
        safe_json_save(self.data, self.path)
~~~~

### File: `cfsd/metrics.py`

~~~~python
"""3D mesh extraction, unit-cube Chamfer / F-score, Eikonal MAE, MMD/COV/1-NNA, JSD, and EffRank."""
import os
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from skimage import measure

GRID_CACHE = {}


@torch.no_grad()
def extract_mesh_mc(
    inr_model,
    theta_1: torch.Tensor,
    res: int = 128,
    bound: float = 1.02,
    level: float = 0.0,
    amp_dtype=torch.float16,
    export_path: str = None,
):
    device = theta_1.device
    key = (int(res), float(bound), str(device))
    if key not in GRID_CACHE:
        lin = torch.linspace(-bound, bound, res, device=device)
        gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
        GRID_CACHE[key] = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3).contiguous()
    grid = GRID_CACHE[key]
    chunks = []
    use_amp = device.type == "cuda"
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        for i in range(0, grid.shape[0], 65536):
            chunks.append(inr_model(grid[i : i + 65536].unsqueeze(0), theta_1).squeeze(0).squeeze(-1).cpu())
    vol = torch.cat(chunks, dim=0).reshape(res, res, res).float().numpy()
    if (not np.isfinite(vol).all()) or vol.min() >= level or vol.max() <= level:
        return None
    try:
        verts, faces, _, _ = measure.marching_cubes(vol, level=level)
    except Exception:
        return None
    verts = (verts / (res - 1.0)) * (2.0 * bound) - bound
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return None
    if export_path:
        os.makedirs(os.path.dirname(os.path.abspath(export_path)), exist_ok=True)
        mesh.export(export_path)
    return mesh


def surface_eikonal_mae(inr_model, theta_1: torch.Tensor, pts_np: np.ndarray, max_pts: int = 1024) -> float:
    if pts_np is None or len(pts_np) < 32:
        return float("nan")
    idx = np.random.choice(len(pts_np), min(max_pts, len(pts_np)), replace=False)
    pts = torch.tensor(pts_np[idx], dtype=torch.float32, device=theta_1.device).unsqueeze(0).requires_grad_(True)
    sdf = inr_model(pts, theta_1.float())
    grad = torch.autograd.grad(sdf.sum(), pts, create_graph=False)[0]
    return float((torch.sqrt((grad ** 2).sum(dim=-1) + 1e-12) - 1.0).abs().mean().item())


def cd_f1_pair(m_pred, ref_pts: np.ndarray, unit_scale: float = 2.0, f_thresh: float = 0.01):
    if m_pred is None or ref_pts is None:
        return float("nan"), 0.0
    p_pts, _ = trimesh.sample.sample_surface(m_pred, count=max(6144, min(8192, len(ref_pts))))
    d1, _ = cKDTree(ref_pts).query(p_pts)
    d2, _ = cKDTree(p_pts).query(ref_pts)
    ucd2 = float((np.mean(d1 ** 2) + np.mean(d2 ** 2)) / (unit_scale ** 2))
    pr = float(np.mean(d1 < f_thresh * unit_scale))
    rc = float(np.mean(d2 < f_thresh * unit_scale))
    return ucd2, 2.0 * pr * rc / (pr + rc + 1e-8)


def effective_rank(X: torch.Tensor) -> float:
    Xc = X.float() - X.float().mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(Xc)
    p = (sv ** 2) / (sv ** 2).sum().clamp_min(1e-12)
    return float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())


@torch.no_grad()
def pairwise_chamfer_matrix(pcs_a: np.ndarray, pcs_b: np.ndarray, device="cuda", batch_b: int = 32) -> np.ndarray:
    A = torch.tensor(pcs_a, dtype=torch.float32, device=device)
    B = torch.tensor(pcs_b, dtype=torch.float32, device=device)
    cd = torch.zeros((A.shape[0], B.shape[0]), dtype=torch.float32)
    for i in range(A.shape[0]):
        ai = A[i : i + 1]
        for j in range(0, B.shape[0], batch_b):
            bj = B[j : j + batch_b]
            d2 = torch.cdist(ai.expand(bj.shape[0], -1, -1), bj).pow(2)
            cd[i, j : j + bj.shape[0]] = (d2.min(2).values.mean(1) + d2.min(1).values.mean(1)).cpu()
    return cd.numpy()


def compute_mmd_cov_1nna(M_gg: np.ndarray, M_rr: np.ndarray, M_gr: np.ndarray):
    mmd = float(M_gr.min(axis=0).mean())
    cov = float(len(np.unique(M_gr.argmin(axis=1))) / max(1, M_gr.shape[1]))
    M_gg_i, M_rr_i = M_gg.copy(), M_rr.copy()
    np.fill_diagonal(M_gg_i, np.inf)
    np.fill_diagonal(M_rr_i, np.inf)
    nna = float(
        ((M_gg_i.min(axis=1) < M_gr.min(axis=1)).sum() + (M_rr_i.min(axis=1) < M_gr.min(axis=0)).sum())
        / max(1, M_gg.shape[0] + M_rr.shape[0])
    )
    return mmd, cov, nna


def voxel_jsd_28(pcs_g: np.ndarray, pcs_r: np.ndarray, grid_res: int = 28) -> float:
    def _hist(pcs):
        pts = np.clip(pcs.reshape(-1, 3) + 0.5, 0.0, 0.9999)
        idx = np.floor(pts * grid_res).astype(np.int64)
        h = np.bincount(idx[:, 0] * grid_res * grid_res + idx[:, 1] * grid_res + idx[:, 2], minlength=grid_res ** 3)
        h = h.astype(np.float64) + 1e-9
        return h / h.sum()

    p, q = _hist(pcs_g), _hist(pcs_r)
    m = 0.5 * (p + q)
    return float(0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m))))


def composite_score_v4(m: dict) -> float:
    return round(
        float(
            100.0
            - 1.30 * abs(m["cd_l2_1nna_pct"] - 50.0)
            + 0.45 * (m["cd_l2_cov_pct"] - 50.0)
            - 18.0 * (m["cd_l2_mmd_x1e3"] - 2.55)
            - 600.0 * (m["voxel_jsd_28"] - 0.025)
            + 0.65 * (m["single_comp_pct"] - 40.0)
            - 10.0 * (m["mean_components"] - 2.5)
            - 45.0 * (m["surface_eikmae"] - 0.25)
        ),
        2,
    )
~~~~

### File: `cfsd/render.py`

~~~~python
"""Gate 0: True solid-triangle shaded mesh software renderer (zero OpenGL / zero point-splat speckling)."""
import math
import os
import numpy as np
from PIL import Image, ImageDraw
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render_shaded_mesh_pil(
    mesh,
    img_size: int = 256,
    azim_deg: float = 35.0,
    elev_deg: float = 20.0,
    coord_bound: float = 1.02,
    ssaa: int = 2,
    base_rgb=(176, 192, 214),
    bg_rgb=(246, 247, 249),
) -> Image.Image:
    """
    Pure-NumPy + Pillow anti-aliased solid triangle-mesh renderer using back-to-front
    painter's sorting and 3-point studio Lambertian + specular lighting.
    Eliminates speckled point-cloud previews while requiring zero headless OpenGL/EGL setup.
    """
    if mesh is None or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return Image.new("RGB", (img_size, img_size), bg_rgb)

    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    fnorms = np.asarray(mesh.face_normals, dtype=np.float32)

    az, el = math.radians(azim_deg), math.radians(elev_deg)
    ca, sa, ce, se = math.cos(az), math.sin(az), math.cos(el), math.sin(el)
    R = (
        np.array([[1.0, 0.0, 0.0], [0.0, ce, -se], [0.0, se, ce]], dtype=np.float32)
        @ np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float32)
    )

    v_rot = verts @ R.T
    n_rot = fnorms @ R.T

    # Cull strict back-facing triangles (camera looks along -Z from +Z)
    keep = n_rot[:, 2] > -0.05
    if not np.any(keep):
        keep = np.ones(len(faces), dtype=bool)
    f_vis = faces[keep]
    n_vis = n_rot[keep]
    tri_v = v_rot[f_vis]  # (Nf, 3, 3)

    # Sort back-to-front by triangle mean depth
    order = np.argsort(tri_v[:, :, 2].mean(axis=1))
    tri_v = tri_v[order]
    n_vis = n_vis[order]

    # 3-point studio lighting: key + fill + subtle rim/specular
    l_key = np.array([0.42, 0.68, 0.60], dtype=np.float32)
    l_fill = np.array([-0.62, 0.28, 0.73], dtype=np.float32)
    l_key /= np.linalg.norm(l_key)
    l_fill /= np.linalg.norm(l_fill)
    view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    half_v = l_key + view_dir
    half_v /= np.linalg.norm(half_v)

    diff = 0.24 + 0.56 * np.clip(n_vis @ l_key, 0.0, 1.0) + 0.22 * np.clip(n_vis @ l_fill, 0.0, 1.0)
    spec = 0.14 * np.power(np.clip(n_vis @ half_v, 0.0, 1.0), 18.0)
    shade = np.clip(diff + spec, 0.14, 1.05)

    W = img_size * ssaa
    scale = (W * 0.44) / coord_bound
    u = tri_v[:, :, 0] * scale + W * 0.5
    v = -tri_v[:, :, 1] * scale + W * 0.5

    img = Image.new("RGB", (W, W), bg_rgb)
    draw = ImageDraw.Draw(img)
    br, bg, bb = base_rgb

    r_col = np.clip(shade * br, 0, 255).astype(np.uint8)
    g_col = np.clip(shade * bg, 0, 255).astype(np.uint8)
    b_col = np.clip(shade * bb, 0, 255).astype(np.uint8)

    for k in range(len(tri_v)):
        poly = [(float(u[k, 0]), float(v[k, 0])), (float(u[k, 1]), float(v[k, 1])), (float(u[k, 2]), float(v[k, 2]))]
        draw.polygon(poly, fill=(int(r_col[k]), int(g_col[k]), int(b_col[k])))

    if ssaa > 1:
        img = img.resize((img_size, img_size), Image.Resampling.LANCZOS)
    return img


def save_shaded_gallery(
    meshes,
    titles,
    save_path: str,
    ncols: int = 4,
    suptitle: str = "CFSD v4 Shaded Mesh Gallery",
    azim_deg: float = 35.0,
    elev_deg: float = 20.0,
    img_size: int = 256,
    dpi: int = 200,
):
    if not meshes:
        return
    nrows = math.ceil(len(meshes) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.0, nrows * 3.15))
    axes = np.atleast_2d(axes)
    for i in range(nrows * ncols):
        ax = axes[i // ncols, i % ncols]
        ax.axis("off")
        if i < len(meshes):
            ax.imshow(render_shaded_mesh_pil(meshes[i], img_size=img_size, azim_deg=azim_deg, elev_deg=elev_deg))
            ax.set_title(titles[i], fontsize=7.5, wrap=True)
    plt.suptitle(suptitle, fontsize=11.0, y=0.995)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
~~~~

---

## 5. Model Architectures (`cfsd/models/`)

### File: `cfsd/models/__init__.py`

~~~~python
from .phase1_localized_inr import (
    LocalizedCanonicalINR_V4,
    FastLocalizedINR_V4,
    FastFrozenCanonicalINR_V3,
)
from .phase3_spectral_vae import SVDSkipFisherKLVAE
from .phase4_spectral_dit import TextCondLatentDiT1D_V4, EMAModel
from .sampler import sample_ode_v4
~~~~

### File: `cfsd/models/phase1_localized_inr.py`

~~~~python
"""
Phase 1 v4: Spatially-Localized Gabor/Anchor Canonical INR (Gauge-Free + Part-Localized).
Also includes FastFrozenCanonicalINR_V3 for Gate 0 audits of saved v3 checkpoints.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from cfsd.io_utils import safe_load


def _default_octant_anchors(num_anchors: int = 8, spread: float = 0.36) -> torch.Tensor:
    """Category-agnostic 3D octant initialization (automatically spans lower/upper/left/right parts)."""
    if num_anchors == 8:
        coords = [
            (sx * spread, sy * spread, sz * spread)
            for sy in (-1.0, 1.0)
            for sx in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ]
        return torch.tensor(coords, dtype=torch.float32)
    g = torch.Generator().manual_seed(42)
    return (torch.rand(num_anchors, 3, generator=g) * 2.0 - 1.0) * spread


class LocalizedCanonicalINR_V4(nn.Module):
    """
    Spatially-Localized Canonical Frame INR:
      - Shared mutually-orthogonal reduced-QR basis (U_l, V_l) of rank r_global + M * r_local <= D
      - Global coarse core R_global (low-frequency global silhouette)
      - M learned 3D Gaussian anchor envelopes g_m(x) gating local cores R_local (parts/wheels/slats)
      - Strictly linear in per-shape core parameters -> exact convex midpoints, zero gauge freedom.
    """
    def __init__(
        self,
        hidden_dim: int = 256,
        num_hidden: int = 3,
        r_in: int = 32,
        r_global: int = 24,
        num_anchors: int = 8,
        r_local: int = 12,
        omega_global=(2.0, 6.0),
        omega_local=(8.0, 16.0),
        r_prior: float = 0.45,
        init_anchors_mu: torch.Tensor = None,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_hidden = int(num_hidden)
        self.r_in = int(r_in)
        self.r_global = int(r_global)
        self.num_anchors = int(num_anchors)
        self.r_local = int(r_local)
        self.r_tot = self.r_global + self.num_anchors * self.r_local
        assert self.r_tot <= self.hidden_dim, f"r_global + M*r_local ({self.r_tot}) must be <= hidden_dim ({self.hidden_dim})"
        self.r_prior = float(r_prior)
        self.omega_global = [float(x) for x in omega_global]
        self.omega_local = [float(x) for x in omega_local]

        self.part_shapes = [
            (self.r_in, 3),                                          # R_in
            (self.r_in,),                                            # c_in
            (self.num_hidden, self.r_global, self.r_global),         # R_global
            (self.num_hidden, self.r_global),                        # c_global
            (self.num_hidden, self.num_anchors, self.r_local, self.r_local),  # R_local
            (self.num_hidden, self.num_anchors, self.r_local),       # c_local
            (1, self.hidden_dim),                                    # dw_out
            (1,),                                                    # db_out
        ]
        self.part_sizes = [int(math.prod(s)) for s in self.part_shapes]
        self.code_dim = int(sum(self.part_sizes))

        # Dual-band smooth sinusoidal input layer (first half global low-freq, second half local detail)
        self.w_in = nn.Parameter(torch.empty(self.hidden_dim, 3).uniform_(-1.0 / 3.0, 1.0 / 3.0))
        self.b_in = nn.Parameter(torch.empty(self.hidden_dim).uniform_(-1.0 / 3.0, 1.0 / 3.0))
        half = self.hidden_dim // 2
        om_g = torch.linspace(self.omega_global[0], self.omega_global[1], half)
        om_l = torch.linspace(self.omega_local[0], self.omega_local[1], self.hidden_dim - half)
        self.register_buffer("omega_vec", torch.cat([om_g, om_l], dim=0))
        self.u_in_raw = nn.Parameter(torch.randn(self.hidden_dim, self.r_in) * 0.1)

        # Learned 3D spatial anchor envelopes (shared across dataset; frozen after Phase 1)
        mu0 = init_anchors_mu.float().clone() if init_anchors_mu is not None else _default_octant_anchors(self.num_anchors)
        self.anchors_mu = nn.Parameter(mu0)
        self.anchors_log_sigma = nn.Parameter(torch.full((self.num_anchors, 3), math.log(0.42)))

        # Low-Lipschitz tapering hidden bases + mutually orthogonal (U_l, V_l) raw frames
        self.w_bases, self.b_bases, self.u_raws, self.v_raws = (
            nn.ParameterList(), nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
        )
        for l in range(self.num_hidden):
            std_l = 0.040 * (0.82 ** l)
            self.w_bases.append(nn.Parameter(torch.randn(self.hidden_dim, self.hidden_dim) * std_l))
            self.b_bases.append(nn.Parameter(torch.zeros(self.hidden_dim)))
            self.u_raws.append(nn.Parameter(torch.randn(self.hidden_dim, self.r_tot) * 0.1))
            self.v_raws.append(nn.Parameter(torch.randn(self.hidden_dim, self.r_tot) * 0.1))

        self.w_out_base = nn.Parameter(torch.randn(1, self.hidden_dim) * 0.01)
        self.b_out_base = nn.Parameter(torch.zeros(1))

    def unpack_codes(self, flat_codes: torch.Tensor):
        B, parts, ptr = flat_codes.shape[0], [], 0
        for sz, shp in zip(self.part_sizes, self.part_shapes):
            parts.append(flat_codes[:, ptr : ptr + sz].view((B,) + shp))
            ptr += sz
        return parts

    def get_ortho_bases(self):
        U_in, _ = torch.linalg.qr(self.u_in_raw, mode="reduced")
        Us, Vs = [], []
        for l in range(self.num_hidden):
            U, _ = torch.linalg.qr(self.u_raws[l], mode="reduced")
            V, _ = torch.linalg.qr(self.v_raws[l], mode="reduced")
            Us.append(U)
            Vs.append(V)
        return U_in, Us, Vs

    def compute_anchor_weights(self, pts: torch.Tensor) -> torch.Tensor:
        """Computes smooth Gaussian spatial routing weights g(x) in (0, 1] of shape (B, N, M)."""
        mu = self.anchors_mu.clamp(-0.90, 0.90).view(1, 1, self.num_anchors, 3)
        sigma = self.anchors_log_sigma.exp().clamp(0.14, 0.85).view(1, 1, self.num_anchors, 3)
        diff = (pts.float().unsqueeze(2) - mu) / sigma
        return torch.exp(-0.5 * (diff ** 2).sum(dim=-1))

    def forward(self, pts: torch.Tensor, flat_codes: torch.Tensor, cached_bases=None) -> torch.Tensor:
        U_in, Us, Vs = self.get_ortho_bases() if cached_bases is None else cached_bases
        R_in, c_in, R_g, c_g, R_loc, c_loc, dw_out, db_out = self.unpack_codes(flat_codes)
        B, N, _ = pts.shape
        M = self.num_anchors

        g = self.compute_anchor_weights(pts).to(pts.dtype)  # (B, N, M)
        y_in = F.linear(pts, self.w_in, self.b_in) + torch.matmul(
            0.25 * (torch.bmm(pts, R_in.transpose(1, 2)) + c_in.unsqueeze(1)), U_in.T
        )
        h = torch.sin(self.omega_vec * y_in)

        for l in range(self.num_hidden):
            base = F.linear(h, self.w_bases[l], self.b_bases[l])
            hv = torch.matmul(h, Vs[l])  # (B, N, r_tot)
            hv_g = hv[:, :, : self.r_global]
            hv_loc = hv[:, :, self.r_global :].view(B, N, M, self.r_local)

            hr_g = torch.bmm(hv_g, R_g[:, l].transpose(1, 2)) + c_g[:, l].unsqueeze(1)
            hr_loc = torch.einsum("bnmi,bmji->bnmj", hv_loc, R_loc[:, l]) + c_loc[:, l].unsqueeze(1)
            hr_loc = (hr_loc * g.unsqueeze(-1)).reshape(B, N, M * self.r_local)

            hr_all = torch.cat([hr_g, hr_loc], dim=-1)
            h = F.silu(base + torch.matmul(hr_all, Us[l].T))

        res = torch.bmm(h, (self.w_out_base.unsqueeze(0) + dw_out).transpose(1, 2)) + (
            self.b_out_base.view(1, 1, 1) + db_out.view(-1, 1, 1)
        )
        sphere = torch.sqrt((pts.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6) - self.r_prior
        return sphere + res.float()

    @torch.no_grad()
    def export_frozen_checkpoint(self, extra=None) -> dict:
        U_in, Us, Vs = self.get_ortho_bases()
        sd = {
            "w_in": self.w_in.detach().cpu(),
            "b_in": self.b_in.detach().cpu(),
            "omega_vec": self.omega_vec.detach().cpu(),
            "U_in_T": U_in.T.contiguous().detach().cpu(),
            "anchors_mu": self.anchors_mu.detach().clamp(-0.90, 0.90).cpu(),
            "anchors_sigma": self.anchors_log_sigma.detach().exp().clamp(0.14, 0.85).cpu(),
            "w_out_base": self.w_out_base.detach().cpu(),
            "b_out_base": self.b_out_base.detach().cpu(),
        }
        for l in range(self.num_hidden):
            sd[f"w_base_{l}"] = self.w_bases[l].detach().cpu()
            sd[f"b_base_{l}"] = self.b_bases[l].detach().cpu()
            sd[f"U_T_{l}"] = Us[l].T.contiguous().detach().cpu()
            sd[f"V_{l}"] = Vs[l].contiguous().detach().cpu()
        out = {
            "model_state_dict": sd,
            "trainable_state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "model_config": {
                "arch": "LocalizedCanonicalINR_V4",
                "hidden_dim": self.hidden_dim,
                "num_hidden": self.num_hidden,
                "r_in": self.r_in,
                "r_global": self.r_global,
                "num_anchors": self.num_anchors,
                "r_local": self.r_local,
                "omega_global": self.omega_global,
                "omega_local": self.omega_local,
                "r_prior": self.r_prior,
                "code_dim": self.code_dim,
            },
        }
        if extra:
            out.update(extra)
        return out


class FastLocalizedINR_V4(nn.Module):
    """Frozen buffer-only evaluator for Phase 2 fitting, Stage 3 distillation, and Phase 4 decoding."""
    def __init__(self, state_d: dict, cfg: dict):
        super().__init__()
        self.D = int(cfg["hidden_dim"])
        self.num_hidden = int(cfg["num_hidden"])
        self.r_in = int(cfg["r_in"])
        self.r_global = int(cfg["r_global"])
        self.num_anchors = int(cfg["num_anchors"])
        self.r_local = int(cfg["r_local"])
        self.r_prior = float(cfg.get("r_prior", 0.45))

        self.part_shapes = [
            (self.r_in, 3),
            (self.r_in,),
            (self.num_hidden, self.r_global, self.r_global),
            (self.num_hidden, self.r_global),
            (self.num_hidden, self.num_anchors, self.r_local, self.r_local),
            (self.num_hidden, self.num_anchors, self.r_local),
            (1, self.D),
            (1,),
        ]
        self.part_sizes = [int(math.prod(s)) for s in self.part_shapes]
        self.code_dim = int(sum(self.part_sizes))
        for k, v in state_d.items():
            self.register_buffer(k, v.float().contiguous())

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, device="cuda"):
        ck = safe_load(ckpt_path, map_location="cpu")
        return cls(ck["model_state_dict"], ck["model_config"]).to(device).eval()

    def unpack_codes(self, flat_codes: torch.Tensor):
        B, parts, ptr = flat_codes.shape[0], [], 0
        for sz, shp in zip(self.part_sizes, self.part_shapes):
            parts.append(flat_codes[:, ptr : ptr + sz].view((B,) + shp))
            ptr += sz
        return parts

    def pack_codes(self, parts) -> torch.Tensor:
        B = parts[0].shape[0]
        return torch.cat([p.reshape(B, -1) for p in parts], dim=1)

    def forward(self, pts: torch.Tensor, flat_codes: torch.Tensor) -> torch.Tensor:
        R_in, c_in, R_g, c_g, R_loc, c_loc, dw_out, db_out = self.unpack_codes(flat_codes)
        B, N, _ = pts.shape
        M = self.num_anchors

        diff = (pts.float().unsqueeze(2) - self.anchors_mu.view(1, 1, M, 3)) / self.anchors_sigma.view(1, 1, M, 3)
        g = torch.exp(-0.5 * (diff ** 2).sum(dim=-1)).to(pts.dtype)

        y_in = F.linear(pts, self.w_in, self.b_in) + torch.matmul(
            0.25 * (torch.bmm(pts, R_in.transpose(1, 2)) + c_in.unsqueeze(1)), self.U_in_T
        )
        h = torch.sin(self.omega_vec * y_in)

        for l in range(self.num_hidden):
            base = F.linear(h, getattr(self, f"w_base_{l}"), getattr(self, f"b_base_{l}"))
            hv = torch.matmul(h, getattr(self, f"V_{l}"))
            hv_g = hv[:, :, : self.r_global]
            hv_loc = hv[:, :, self.r_global :].view(B, N, M, self.r_local)

            hr_g = torch.bmm(hv_g, R_g[:, l].transpose(1, 2)) + c_g[:, l].unsqueeze(1)
            hr_loc = torch.einsum("bnmi,bmji->bnmj", hv_loc, R_loc[:, l]) + c_loc[:, l].unsqueeze(1)
            hr_loc = (hr_loc * g.unsqueeze(-1)).reshape(B, N, M * self.r_local)

            h = F.silu(base + torch.matmul(torch.cat([hr_g, hr_loc], dim=-1), getattr(self, f"U_T_{l}")))

        res = torch.bmm(h, (self.w_out_base.unsqueeze(0) + dw_out).transpose(1, 2)) + (
            self.b_out_base.view(1, 1, 1) + db_out.view(-1, 1, 1)
        )
        sphere = torch.sqrt((pts.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6) - self.r_prior
        return sphere + res.float()


class FastFrozenCanonicalINR_V3(nn.Module):
    """Legacy v3 global INR loader (used strictly by Gate 0 to render/audit saved v3 checkpoints)."""
    def __init__(self, state_d: dict, cfg: dict):
        super().__init__()
        self.r_prior = float(cfg.get("r_prior", 0.45))
        self.D = int(state_d["w_in"].shape[0])
        self.r_in = int(state_d["U_in_T"].shape[0])
        self.num_hidden = sum(1 for k in state_d if k.startswith("w_base_"))
        self.r_hid = int(state_d["V_0"].shape[1])
        self.part_shapes = [(self.r_in, 3), (self.r_in,), (self.num_hidden, self.r_hid, self.r_hid), (self.num_hidden, self.r_hid), (1, self.D), (1,)]
        self.part_sizes = [int(math.prod(s)) for s in self.part_shapes]
        self.code_dim = int(sum(self.part_sizes))
        for k, v in state_d.items():
            self.register_buffer(k, v.float().contiguous())

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, device="cuda"):
        ck = safe_load(ckpt_path, map_location="cpu")
        return cls(ck["model_state_dict"], ck.get("model_config", {})).to(device).eval()

    def forward(self, pts: torch.Tensor, fc: torch.Tensor) -> torch.Tensor:
        B, parts, ptr = fc.shape[0], [], 0
        for sz, shp in zip(self.part_sizes, self.part_shapes):
            parts.append(fc[:, ptr : ptr + sz].view((B,) + shp))
            ptr += sz
        R_in, c_in, R, c, dwo, dbo = parts
        y = F.linear(pts, self.w_in, self.b_in) + torch.matmul(0.25 * (torch.bmm(pts, R_in.transpose(1, 2)) + c_in.unsqueeze(1)), self.U_in_T)
        h = torch.sin(self.omega_vec * y)
        for l in range(self.num_hidden):
            base = F.linear(h, getattr(self, f"w_base_{l}"), getattr(self, f"b_base_{l}"))
            hr = torch.bmm(torch.matmul(h, getattr(self, f"V_{l}")), R[:, l].transpose(1, 2)) + c[:, l].unsqueeze(1)
            h = F.silu(base + torch.matmul(hr, getattr(self, f"U_T_{l}")))
        res = torch.bmm(h, (self.w_out_base.unsqueeze(0) + dwo).transpose(1, 2)) + (self.b_out_base.view(1, 1, 1) + dbo.view(-1, 1, 1))
        return torch.sqrt((pts.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6) - self.r_prior + res.float()
~~~~

### File: `cfsd/models/phase3_spectral_vae.py`

~~~~python
"""Phase 3 v4: Semi-Whitened Fisher-SVD Skip KL-VAE with VA-VAE Semantic Alignment Head."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.06):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, dim),
            nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SVDSkipFisherKLVAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_tokens: int = 32,
        latent_ch: int = 16,
        hidden_dim: int = 768,
        use_svd_skip: bool = True,
        logvar_min: float = -7.0,
        clip_dim: int = 512,
        W_enc_init: torch.Tensor = None,
        W_dec_init: torch.Tensor = None,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_tokens = int(latent_tokens)
        self.latent_ch = int(latent_ch)
        self.latent_dim = self.latent_tokens * self.latent_ch
        self.use_svd_skip = bool(use_svd_skip)
        self.logvar_min = float(logvar_min)

        self.enc_lin = nn.Linear(self.input_dim, self.latent_dim, bias=True)
        self.dec_lin = nn.Linear(self.latent_dim, self.input_dim, bias=True)
        with torch.no_grad():
            if W_enc_init is not None:
                self.enc_lin.weight.copy_(W_enc_init)
            if W_dec_init is not None:
                self.dec_lin.weight.copy_(W_dec_init)
            self.enc_lin.bias.zero_()
            self.dec_lin.bias.zero_()

        self.enc_res_trunk = nn.Sequential(
            nn.Dropout(0.06),
            nn.Linear(self.input_dim, hidden_dim),
            ResidualMLPBlock(hidden_dim, dropout=0.06),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.enc_dmu = nn.Linear(hidden_dim, self.latent_dim)
        self.enc_logvar = nn.Linear(hidden_dim, self.latent_dim)
        nn.init.zeros_(self.enc_dmu.weight)
        nn.init.zeros_(self.enc_dmu.bias)
        nn.init.zeros_(self.enc_logvar.weight)
        nn.init.constant_(self.enc_logvar.bias, -4.0)

        self.dec_res_trunk = nn.Sequential(
            nn.Linear(self.latent_dim, hidden_dim),
            ResidualMLPBlock(hidden_dim, dropout=0.05),
            ResidualMLPBlock(hidden_dim, dropout=0.05),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.dec_res_out = nn.Linear(hidden_dim, self.input_dim)
        nn.init.zeros_(self.dec_res_out.weight)
        nn.init.zeros_(self.dec_res_out.bias)

        # VA-VAE Semantic Alignment Head: maps coarse 128-D spectral tokens (first 8 VAE tokens) -> CLIP
        self.coarse_dim = min(128, self.latent_dim)
        self.sem_head = nn.Sequential(
            nn.LayerNorm(self.coarse_dim),
            nn.Linear(self.coarse_dim, 256),
            nn.SiLU(),
            nn.Linear(256, clip_dim),
        )

    def encode(self, flat_norm: torch.Tensor):
        B = flat_norm.shape[0]
        h = self.enc_res_trunk(flat_norm)
        mu = (self.enc_lin(flat_norm) if self.use_svd_skip else 0.0) + self.enc_dmu(h)
        lv = torch.clamp(self.enc_logvar(h), min=self.logvar_min, max=2.0)
        return mu.view(B, self.latent_tokens, self.latent_ch), lv.view(B, self.latent_tokens, self.latent_ch)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        zf = z.reshape(z.shape[0], self.latent_dim)
        res = self.dec_res_out(self.dec_res_trunk(zf))
        return (self.dec_lin(zf) + res) if self.use_svd_skip else res

    def predict_clip(self, mu: torch.Tensor) -> torch.Tensor:
        coarse = mu.reshape(mu.shape[0], self.latent_dim)[:, : self.coarse_dim]
        return F.normalize(self.sem_head(coarse), dim=-1)

    def forward(self, flat_norm: torch.Tensor, deterministic: bool = False, input_noise_std: float = 0.0):
        x_in = (
            flat_norm + torch.randn_like(flat_norm) * input_noise_std
            if (self.training and input_noise_std > 0.0)
            else flat_norm
        )
        mu, lv = self.encode(x_in)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if (self.training and not deterministic) else mu
        rec = self.decode(z)
        kl = -0.5 * torch.mean(1.0 + lv - mu.pow(2) - lv.exp())
        return rec, z, {"kl": kl, "mu": mu, "logvar": lv}
~~~~

### File: `cfsd/models/phase4_spectral_dit.py`

~~~~python
"""Phase 4 v4: 16x32 Spectral Flow Matching DiT with 8-Query Perceiver Resampler and EMA."""
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = int(freq_dim)
        self.mlp = nn.Sequential(nn.Linear(self.freq_dim, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class PerceiverResampler(nn.Module):
    def __init__(self, in_dim: int = 768, hidden_size: int = 384, num_queries: int = 8, num_heads: int = 6, dropout: float = 0.10):
        super().__init__()
        self.num_queries, self.num_heads, self.head_dim = int(num_queries), int(num_heads), hidden_size // num_heads
        norm_cls = nn.RMSNorm if hasattr(nn, "RMSNorm") else nn.LayerNorm
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
        self.queries = nn.Parameter(torch.randn(1, self.num_queries, hidden_size) * 0.02)
        self.norm_q, self.norm_kv = nn.LayerNorm(hidden_size, eps=1e-6), nn.LayerNorm(hidden_size, eps=1e-6)
        self.to_q, self.to_kv = nn.Linear(hidden_size, hidden_size), nn.Linear(hidden_size, hidden_size * 2)
        self.q_norm, self.k_norm = norm_cls(self.head_dim, eps=1e-6), norm_cls(self.head_dim, eps=1e-6)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden_size, eps=1e-6), nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(approximate="tanh"), nn.Dropout(dropout), nn.Linear(hidden_size * 2, hidden_size),
        )

    def forward(self, t5_seq: torch.Tensor, t5_mask: torch.Tensor = None) -> torch.Tensor:
        B, S, _ = t5_seq.shape
        kv_in = self.norm_kv(self.in_proj(t5_seq.float()))
        q_in = self.norm_q(self.queries.expand(B, -1, -1))
        q = self.to_q(q_in).reshape(B, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.to_kv(kv_in).reshape(B, S, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attn_mask = None
        if t5_mask is not None:
            m = t5_mask.bool().clone()
            m[:, 0] = True
            attn_mask = m.view(B, 1, 1, S)
        out = F.scaled_dot_product_attention(self.q_norm(q), self.k_norm(kv[0]), kv[1], attn_mask=attn_mask)
        h = self.queries.expand(B, -1, -1) + self.out_proj(out.transpose(1, 2).reshape(B, self.num_queries, -1))
        return h + self.ffn(h)


class CondDiTBlock1D(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.10, use_cross_attn: bool = True, ca_gate_init: float = 0.05):
        super().__init__()
        self.num_heads, self.head_dim, self.use_cross_attn = int(num_heads), hidden_size // num_heads, bool(use_cross_attn)
        norm_cls = nn.RMSNorm if hasattr(nn, "RMSNorm") else nn.LayerNorm
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.q_norm, self.k_norm = norm_cls(self.head_dim, eps=1e-6), norm_cls(self.head_dim, eps=1e-6)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)
        if self.use_cross_attn:
            self.norm_ca_q, self.norm_ca_kv = nn.LayerNorm(hidden_size, eps=1e-6), nn.LayerNorm(hidden_size, eps=1e-6)
            self.ca_q, self.ca_kv = nn.Linear(hidden_size, hidden_size, bias=True), nn.Linear(hidden_size, hidden_size * 2, bias=True)
            self.ca_q_norm, self.ca_k_norm = norm_cls(self.head_dim, eps=1e-6), norm_cls(self.head_dim, eps=1e-6)
            self.ca_proj = nn.Linear(hidden_size, hidden_size, bias=True)
            self.ca_gate = nn.Parameter(torch.full((1, 1, hidden_size), float(ca_gate_init)))
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_dim), nn.GELU(approximate="tanh"),
            nn.Dropout(dropout), nn.Linear(mlp_dim, hidden_size), nn.Dropout(dropout),
        )
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor, ctx: torch.Tensor = None) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.adaLN(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        B, T, D = h.shape
        qkv = self.qkv(h).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        sa = F.scaled_dot_product_attention(self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2])
        x = x + g1.unsqueeze(1) * self.proj(sa.transpose(1, 2).reshape(B, T, D))
        if self.use_cross_attn and ctx is not None:
            hq, hkv = self.norm_ca_q(x), self.norm_ca_kv(ctx)
            S = hkv.shape[1]
            q = self.ca_q(hq).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            kv = self.ca_kv(hkv).reshape(B, S, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            ca = F.scaled_dot_product_attention(self.ca_q_norm(q), self.ca_k_norm(kv[0]), kv[1])
            x = x + torch.tanh(self.ca_gate) * self.ca_proj(ca.transpose(1, 2).reshape(B, T, D))
        h2 = self.norm2(x) * (1.0 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        return x + g2.unsqueeze(1) * self.mlp(h2)


class TextCondLatentDiT1D_V4(nn.Module):
    def __init__(
        self,
        num_tokens: int = 16,
        token_dim: int = 32,
        clip_dim: int = 512,
        t5_dim: int = 768,
        hidden_size: int = 384,
        depth: int = 10,
        num_heads: int = 6,
        dropout: float = 0.10,
        use_clip: bool = True,
        use_t5: bool = True,
        perceiver_queries: int = 8,
        ca_gate_init: float = 0.05,
    ):
        super().__init__()
        self.cfg = dict(
            num_tokens=num_tokens, token_dim=token_dim, clip_dim=clip_dim, t5_dim=t5_dim,
            hidden_size=hidden_size, depth=depth, num_heads=num_heads, dropout=dropout,
            use_clip=use_clip, use_t5=use_t5, perceiver_queries=perceiver_queries, ca_gate_init=ca_gate_init,
        )
        self.num_tokens, self.token_dim = int(num_tokens), int(token_dim)
        self.use_clip, self.use_t5 = bool(use_clip), bool(use_t5)
        self.in_proj = nn.Linear(self.token_dim, hidden_size)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_tokens, hidden_size) * 0.02)
        self.t_embedder = SinusoidalTimeEmbedder(hidden_size)
        if self.use_clip:
            self.clip_proj = nn.Sequential(nn.LayerNorm(clip_dim), nn.Linear(clip_dim, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
            self.null_clip = nn.Parameter(torch.randn(1, hidden_size) * 0.02)
        if self.use_t5:
            self.perceiver = PerceiverResampler(t5_dim, hidden_size, num_queries=perceiver_queries, num_heads=num_heads, dropout=dropout)
            self.null_t5 = nn.Parameter(torch.randn(1, perceiver_queries, hidden_size) * 0.02)
        self.blocks = nn.ModuleList([
            CondDiTBlock1D(hidden_size, num_heads, dropout=dropout, use_cross_attn=self.use_t5, ca_gate_init=ca_gate_init)
            for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))
        self.out_proj = nn.Linear(hidden_size, self.token_dim)
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, t, clip_emb=None, t5_seq=None, t5_mask=None, drop_mask=None):
        B = x.shape[0]
        h = self.in_proj(x) + self.pos_embed
        c = self.t_embedder(t)
        if self.use_clip:
            c_txt = self.null_clip.expand(B, -1) if clip_emb is None else self.clip_proj(clip_emb.float())
            if clip_emb is not None and drop_mask is not None and drop_mask.any():
                c_txt = torch.where(drop_mask.view(B, 1), self.null_clip.expand(B, -1), c_txt)
            c = c + c_txt
        ctx = None
        if self.use_t5:
            ctx = self.null_t5.expand(B, -1, -1) if t5_seq is None else self.perceiver(t5_seq, t5_mask)
            if t5_seq is not None and drop_mask is not None and drop_mask.any():
                ctx = torch.where(drop_mask.view(B, 1, 1), self.null_t5.expand(B, -1, -1), ctx)
        for blk in self.blocks:
            h = blk(h, c, ctx=ctx)
        sh, sc = self.final_adaLN(c).chunk(2, dim=-1)
        return self.out_proj(self.final_norm(h) * (1.0 + sc.unsqueeze(1)) + sh.unsqueeze(1))


class EMAModel:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int = None):
        d = min(self.decay, (1.0 + step) / (10.0 + step)) if step is not None else self.decay
        for pe, ps in zip(self.ema.parameters(), model.parameters()):
            pe.data.mul_(d).add_(ps.data, alpha=1.0 - d)
        for be, bs in zip(self.ema.buffers(), model.buffers()):
            be.data.copy_(bs.data)
~~~~

### File: `cfsd/models/sampler.py`

~~~~python
"""Unified Second-Order Heun ODE Sampler: uncond, pure_vc, autoguidance, interval_apg, hybrid_apg_ag."""
import math
import time
import torch


@torch.no_grad()
def sample_ode_v4(
    model,
    clip_embs,
    t5_seqs,
    t5_masks,
    s3_space: dict,
    mode: str = "autoguidance",
    steps: int = 60,
    w_cfg: float = 1.8,
    eta_par: float = 0.15,
    t_lo: float = 0.05,
    t_hi: float = 0.65,
    ramp: float = 0.12,
    taper_gamma: float = 0.10,
    weak_model=None,
    w_auto: float = 0.30,
    seed: int = 42,
    batch_size: int = 32,
    n_uncond: int = None,
    amp_dtype=torch.float16,
):
    model.eval()
    if weak_model is not None:
        weak_model.eval()
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    N = int(n_uncond) if n_uncond is not None else len(t5_seqs)
    T, C = model.num_tokens, model.token_dim
    g = torch.Generator(device=device).manual_seed(int(seed))

    lm, ls = s3_space["lat_mean"].float(), s3_space["lat_std"].float().clamp_min(1e-5)
    target_rms = float(((s3_space["va_mu"].float() - lm) / ls).reshape(-1, T, C).pow(2).mean().sqrt().item())
    e_raw = s3_space["ch_energy"].float().reshape(1, T, C).to(device)
    taper = (e_raw / e_raw.max()).pow(taper_gamma).clamp(0.80, 1.0) if taper_gamma > 0.0 else 1.0

    def _call(m, xc, tv, ce, ts, tm):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            return m(xc, tv, clip_emb=ce, t5_seq=ts, t5_mask=tm).float()

    def _w_int(tv, wb):
        if tv < t_lo:
            return 1.0
        if tv <= t_hi - ramp:
            return wb
        if tv < t_hi:
            return 1.0 + (wb - 1.0) * 0.5 * (1.0 + math.cos(math.pi * (tv - (t_hi - ramp)) / max(1e-6, ramp)))
        return 1.0

    def _apg(vc, vu):
        d = vc - vu
        B_ = vc.shape[0]
        vf, df = vc.reshape(B_, -1), d.reshape(B_, -1)
        u = vf / vf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        dp = (df * u).sum(dim=-1, keepdim=True) * u
        return (eta_par * dp + (df - dp)).reshape(B_, T, C)

    outs, t0_all = [], time.time()
    for st in range(0, N, batch_size):
        en = min(N, st + batch_size)
        B = en - st
        ce = clip_embs[st:en].to(device) if clip_embs is not None else None
        ts = t5_seqs[st:en].to(device) if t5_seqs is not None else None
        tm = t5_masks[st:en].to(device) if t5_masks is not None else None

        def _v(xc, tv):
            t_v = torch.full((B,), tv, device=device)
            if mode == "uncond":
                return _call(model, xc, t_v, None, None, None)
            vc = _call(model, xc, t_v, ce, ts, tm)
            if mode == "pure_vc":
                return vc
            if mode == "autoguidance" and weak_model is not None:
                return vc + w_auto * (vc - _call(weak_model, xc, t_v, ce, ts, tm))
            if mode == "interval_apg":
                wt = _w_int(tv, float(w_cfg))
                if abs(wt - 1.0) < 1e-4:
                    return vc
                vu = _call(model, xc, t_v, None, None, None)
                return vu + wt * _apg(vc, vu)
            if mode == "hybrid_apg_ag":
                if tv < t_hi:
                    wt = _w_int(tv, float(w_cfg))
                    if abs(wt - 1.0) < 1e-4:
                        return vc
                    vu = _call(model, xc, t_v, None, None, None)
                    return vu + wt * _apg(vc, vu)
                elif weak_model is not None:
                    return vc + w_auto * (vc - _call(weak_model, xc, t_v, ce, ts, tm))
            return vc

        x = torch.randn((B, T, C), generator=g, device=device)
        dt = 1.0 / float(steps)
        for i in range(steps):
            t0, t1 = i * dt, min(1.0, (i + 1) * dt)
            v0 = _v(x, t0)
            x = x + dt * v0 if i == steps - 1 else x + 0.5 * dt * (v0 + _v(x + dt * v0, t1))
        if taper_gamma > 0.0:
            x = x * taper
        cur_rms = x.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6)
        outs.append(x * torch.clamp(target_rms * 1.03 / cur_rms, max=1.0))

    if device.type == "cuda":
        torch.cuda.synchronize()
    return torch.cat(outs, dim=0), 1000.0 * (time.time() - t0_all) / float(N)
~~~~

---

## 6. Training Engines (`cfsd/trainers/`)

### File: `cfsd/trainers/__init__.py`

~~~~python
from .phase1_trainer import train_phase1_v4
from .phase2_fitter import fit_batch_cores_and_fp32_fisher, run_full_phase2_v4
from .phase3_trainer import train_phase3_v4
from .phase4_trainer import train_stage4a_uncond, train_stage4b_warm_dual
~~~~

### File: `cfsd/trainers/phase1_trainer.py`

~~~~python
"""Phase 1 v4 Trainer: Spatially-Localized Gabor/Anchor Canonical Frame with Low-Lipschitz Decay."""
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from cfsd.io_utils import cleanup_gpu, get_git_commit, safe_load, safe_torch_save
from cfsd.models.phase1_localized_inr import LocalizedCanonicalINR_V4


def _kmeans_3d_anchors(pts_np: np.ndarray, k: int = 8, iters: int = 25) -> torch.Tensor:
    """Unsupervised category-agnostic 3D k-means to place spatial anchors on geometry density."""
    rng = np.random.default_rng(42)
    idx = rng.choice(len(pts_np), k, replace=False)
    centers = pts_np[idx].copy()
    for _ in range(iters):
        d2 = ((pts_np[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
        lbl = d2.argmin(axis=1)
        for m in range(k):
            mask = lbl == m
            if mask.sum() > 0:
                centers[m] = pts_np[mask].mean(axis=0)
    # Sort deterministically by Y (height) then X so lower anchors are indices 0..3
    order = np.lexsort((centers[:, 2], centers[:, 0], centers[:, 1]))
    return torch.tensor(centers[order], dtype=torch.float32)


def train_phase1_v4(
    tr_gt: torch.Tensor,
    tr_sf: torch.Tensor,
    tr_un: torch.Tensor,
    cfg_p1: dict,
    out_ckpt_path: str,
    latest_path: str = None,
    device: str = "cuda",
    steps_override: int = None,
):
    torch.manual_seed(42)
    np.random.seed(42)
    N_TR = tr_gt.shape[0]
    steps = int(steps_override or cfg_p1["steps"])
    B = min(int(cfg_p1["batch_size"]), N_TR)

    # Category-agnostic 3D anchor initialization from training zero-level surfaces
    surf_pool = tr_gt[:, ::16, :].reshape(-1, 3).float().cpu().numpy()
    init_mu = _kmeans_3d_anchors(surf_pool, k=int(cfg_p1["num_anchors"]))

    model = LocalizedCanonicalINR_V4(
        hidden_dim=cfg_p1["hidden_dim"],
        num_hidden=cfg_p1["num_hidden"],
        r_in=cfg_p1["r_in"],
        r_global=cfg_p1["r_global"],
        num_anchors=cfg_p1["num_anchors"],
        r_local=cfg_p1["r_local"],
        omega_global=cfg_p1["omega_global"],
        omega_local=cfg_p1["omega_local"],
        r_prior=cfg_p1["r_prior"],
        init_anchors_mu=init_mu,
    ).to(device)
    theta_bank = nn.Parameter(torch.zeros(N_TR, model.code_dim, device=device))

    wbase_ids = set(id(p) for p in model.w_bases.parameters())
    wbase_p = [p for p in model.parameters() if id(p) in wbase_ids]
    other_p = [p for p in model.parameters() if id(p) not in wbase_ids]

    opt = torch.optim.AdamW([
        {"params": wbase_p, "lr": float(cfg_p1["lr_base"]), "weight_decay": float(cfg_p1["wbase_wd"])},
        {"params": other_p, "lr": float(cfg_p1["lr_base"]), "weight_decay": 1.0e-5},
        {"params": [theta_bank], "lr": float(cfg_p1["lr_codes"]), "weight_decay": 1.0e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    start_step = 1
    if latest_path and os.path.exists(latest_path):
        ck = safe_load(latest_path, map_location=device)
        if ck["theta_bank"].shape == theta_bank.shape:
            model.load_state_dict(ck["model_state_dict"])
            with torch.no_grad():
                theta_bank.copy_(ck["theta_bank"])
            opt.load_state_dict(ck["opt_state_dict"])
            sched.load_state_dict(ck["sched_state_dict"])
            start_step = int(ck["step"]) + 1
            print(f"[Phase 1 v4] Resumed at step {start_step}/{steps}", flush=True)

    tr_gt_d, tr_sf_d, tr_un_d = tr_gt.to(device), tr_sf.to(device), tr_un.to(device)
    t0, acc = time.time(), {"z": 0.0, "s": 0.0, "u": 0.0, "e": 0.0, "n": 0}
    last_m = {}
    model.train()

    for step in range(start_step, steps + 1):
        opt.zero_grad(set_to_none=True)
        bi = torch.randint(0, N_TR, (B,), device=device)
        th = theta_bank[bi]

        ig = torch.randint(0, tr_gt_d.shape[1], (512,), device=device)
        is_ = torch.randint(0, tr_sf_d.shape[1], (512,), device=device)
        iu = torch.randint(0, tr_un_d.shape[1], (384,), device=device)

        pg = tr_gt_d[bi][:, ig, :].float()
        ps, ss = tr_sf_d[bi][:, is_, :3].float(), tr_sf_d[bi][:, is_, 3:].float()
        pu, su = tr_un_d[bi][:, iu, :3].float(), tr_un_d[bi][:, iu, 3:].float()

        bases = model.get_ortho_bases()
        pred_g = model(pg, th, cached_bases=bases)
        pred_s = model(ps, th, cached_bases=bases)
        pred_u = model(pu, th, cached_bases=bases)

        l_zero = pred_g.abs().mean()
        ds_ = pred_s - ss
        w_asym = torch.where((ss < 0.0) & (ds_ > 0.0), float(cfg_p1["asym_weight"]), 1.0)
        l_surf = (ds_.abs() * w_asym).mean()
        l_unif = F.l1_loss(pred_u, su)

        if step % 2 == 0:
            pe = ps[:, :128, :].detach().requires_grad_(True)
            se = model(pe, th, cached_bases=bases)
            gr = torch.autograd.grad(se.sum(), pe, create_graph=True)[0]
            l_eik = (torch.sqrt((gr ** 2).sum(dim=-1) + 1e-12) - 1.0).abs().mean()
        else:
            l_eik = torch.tensor(0.0, device=device)

        loss = 3.5 * l_zero + 2.5 * l_surf + 1.0 * l_unif + float(cfg_p1["eik_weight"]) * l_eik + 2.0e-4 * th.pow(2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_([theta_bank], 2.0)
        opt.step()
        sched.step()

        acc["z"] += l_zero.item()
        acc["s"] += l_surf.item()
        acc["u"] += l_unif.item()
        if step % 2 == 0:
            acc["e"] += l_eik.item()
        acc["n"] += 1

        if step == 250 or (step % 1000 == 0) or (step == steps):
            n = max(1, acc["n"])
            em = acc["e"] / max(1, n // 2)
            crms = theta_bank.detach().pow(2).mean().sqrt().item()
            fros = [round(float(w.detach().norm().item()), 2) for w in model.w_bases]
            print(
                f"[Phase 1 v4] Step {step:04d}/{steps} | ZeroL1={acc['z']/n:.5f} SurfL1={acc['s']/n:.5f} "
                f"| Eik={em:.4f} | RMS={crms:.3f} | w_fro={fros} | {(time.time()-t0)/60:.2f}m",
                flush=True,
            )
            last_m = {"zero_l1": round(acc["z"] / n, 5), "surf_l1": round(acc["s"] / n, 5), "eik_mae": round(em, 4), "code_rms": round(crms, 4), "w_base_fro": fros}
            acc = {"z": 0.0, "s": 0.0, "u": 0.0, "e": 0.0, "n": 0}

        if latest_path and ((step % 2000 == 0) or (step == steps)):
            safe_torch_save(
                {"step": step, "model_state_dict": model.state_dict(), "theta_bank": theta_bank.detach().cpu(), "opt_state_dict": opt.state_dict(), "sched_state_dict": sched.state_dict()},
                latest_path,
            )

    ck_exp = model.export_frozen_checkpoint(
        extra={"train_code_mean": theta_bank.detach().mean(dim=0, keepdim=True).cpu(), "final_metrics": last_m, "git_commit": get_git_commit()}
    )
    safe_torch_save(ck_exp, out_ckpt_path)
    del tr_gt_d, tr_sf_d, tr_un_d, theta_bank, opt, sched, model
    cleanup_gpu()
    return last_m
~~~~

### File: `cfsd/trainers/phase2_fitter.py`

~~~~python
"""Phase 2 v4 Fitter: Fused AMP + Tetrahedral FD Eikonal + Exact FP32 Diagonal Fisher."""
import math
import os
import time
import torch
import torch.nn as nn
from cfsd.io_utils import cleanup_gpu, get_device_and_amp, get_git_commit, make_grad_scaler, safe_load, safe_torch_save
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4


def fit_batch_cores_and_fp32_fisher(
    fast_inr: FastLocalizedINR_V4,
    gt_b: torch.Tensor,
    sf_b: torch.Tensor,
    un_b: torch.Tensor,
    init_mean_dev: torch.Tensor,
    cfg_p2: dict,
    steps_override: int = None,
    compute_fisher: bool = True,
):
    device = init_mean_dev.device
    _, amp_dtype, use_scaler, _ = get_device_and_amp()
    use_amp = device.type == "cuda"
    tet_dirs = torch.tensor([[1., -1., -1.], [-1., -1., 1.], [-1., 1., -1.], [1., 1., 1.]], dtype=torch.float32, device=device)

    B = gt_b.shape[0]
    gt_d, sf_d, un_d = gt_b.to(device), sf_b.to(device), un_b.to(device)
    N_G, N_S, N_U, N_E, EIK_EPS = min(1024, gt_d.shape[1]), min(1024, sf_d.shape[1]), min(512, un_d.shape[1]), min(128, sf_d.shape[1]), 4.0e-3
    tet_off = (tet_dirs * EIK_EPS).view(1, 1, 4, 3)

    theta = nn.Parameter(init_mean_dev.expand(B, -1).clone())
    steps = int(steps_override or cfg_p2["steps"])
    opt = torch.optim.Adam([theta], lr=float(cfg_p2["lr"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)
    scaler = make_grad_scaler(enabled=(use_scaler and use_amp))

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        ig = torch.randint(0, gt_d.shape[1], (N_G,), device=device)
        is_ = torch.randint(0, sf_d.shape[1], (N_S,), device=device)
        iu = torch.randint(0, un_d.shape[1], (N_U,), device=device)

        pg = gt_d[:, ig, :].float()
        ps, ss = sf_d[:, is_, :3].float(), sf_d[:, is_, 3:].float()
        pu, su = un_d[:, iu, :3].float(), un_d[:, iu, 3:].float()

        do_eik = (step % 2 == 0)
        if do_eik:
            p_tet = (ps[:, :N_E, :].unsqueeze(2) + tet_off).reshape(B, N_E * 4, 3)
            pts_all = torch.cat([pg, ps, pu, p_tet], dim=1)
        else:
            pts_all = torch.cat([pg, ps, pu], dim=1)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            sdf_all = fast_inr(pts_all, theta)

        pred_g = sdf_all[:, :N_G, :]
        pred_s = sdf_all[:, N_G : N_G + N_S, :]
        pred_u = sdf_all[:, N_G + N_S : N_G + N_S + N_U, :]

        l_z = pred_g.abs().mean(dim=(1, 2))
        ds_ = pred_s - ss
        w_a = torch.where((ss < 0.0) & (ds_ > 0.0), float(cfg_p2["asym_weight"]), 1.0)
        w_f = torch.where((ss < -0.002) & (pred_s > -0.004), float(cfg_p2["flip_weight"]), 1.0)
        l_s = (ds_.abs() * w_a * w_f).mean(dim=(1, 2))
        l_u = (pred_u - su).abs().mean(dim=(1, 2))

        if do_eik:
            g_fd = torch.matmul(sdf_all[:, N_G + N_S + N_U :, 0].view(B, N_E, 4), tet_dirs) / (4.0 * EIK_EPS)
            l_e = (torch.sqrt((g_fd ** 2).sum(dim=-1) + 1e-12) - 1.0).abs().mean(dim=1)
        else:
            l_e = torch.zeros(B, device=device)

        l_reg = float(cfg_p2["reg_weight"]) * (theta - init_mean_dev).pow(2).mean(dim=1)
        loss = (4.0 * l_z + 2.5 * l_s + 1.0 * l_u + float(cfg_p2["eik_weight"]) * l_e + l_reg).sum()

        old_sc = scaler.get_scale() if (use_scaler and use_amp) else 1.0
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        if theta.grad is not None and torch.isfinite(theta.grad).all():
            with torch.no_grad():
                gn = theta.grad.norm(dim=1, keepdim=True).clamp_min(1e-6)
                theta.grad.mul_(torch.clamp(1.0 / gn, max=1.0))
        scaler.step(opt)
        scaler.update()
        if (not (use_scaler and use_amp)) or (scaler.get_scale() >= old_sc):
            sched.step()

    th_fit = theta.detach().clone().requires_grad_(True)
    pe = sf_d[:, : min(256, sf_d.shape[1]), :3].float().detach().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        se = fast_inr(pe, th_fit.detach())
    ge = torch.autograd.grad(se.sum(), pe, create_graph=False)[0]
    ek_ex = (torch.sqrt((ge ** 2).sum(dim=-1) + 1e-12) - 1.0).abs().mean(dim=1).detach().cpu()

    if compute_fisher:
        f_acc = torch.zeros_like(th_fit, dtype=torch.float32)
        K_PR = int(cfg_p2.get("fisher_probes", 8))
        M_P = min(int(cfg_p2.get("fisher_pts", 512)), gt_d.shape[1] * 2)
        for _ in range(K_PR):
            ig = torch.randint(0, gt_d.shape[1], (M_P // 2,), device=device)
            is_ = torch.randint(0, sf_d.shape[1], (M_P // 2,), device=device)
            pts_f = torch.cat([gt_d[:, ig, :].float(), sf_d[:, is_, :3].float()], dim=1)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                sf_f = fast_inr(pts_f, th_fit).squeeze(-1).float()
            v_r = (torch.randint(0, 2, sf_f.shape, device=device, dtype=torch.float32) * 2.0 - 1.0) / math.sqrt(M_P)
            g_t = torch.autograd.grad((sf_f * v_r).sum(), th_fit, create_graph=False)[0].float()
            f_acc += g_t.detach().pow(2)
        f_fp32 = (f_acc / float(K_PR)).clamp_min(1e-12).cpu()
    else:
        f_fp32 = torch.ones((B, fast_inr.code_dim), dtype=torch.float32)

    return th_fit.detach().cpu(), f_fp32, l_z.detach().cpu(), l_s.detach().cpu(), ek_ex


def run_full_phase2_v4(p1_ckpt_path: str, data_index: dict, out_dir: str, cfg_p2: dict, device: str = "cuda"):
    """Shard-resumable full Phase 2 fitter storing FP32 Fisher per shard and tempered normalized Fisher globally."""
    fast_inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt_path, device=device)
    for p in fast_inr.parameters():
        p.requires_grad_(False)
    p1_ck = safe_load(p1_ckpt_path)
    init_mean_dev = p1_ck["train_code_mean"].float().to(device)
    BS_CH = int(cfg_p2["batch_chairs"])

    split_packs = {}
    for sp in ("train", "val"):
        sp_dir = os.path.join(out_dir, sp)
        os.makedirs(sp_dir, exist_ok=True)
        shards = data_index["splits"][sp]["shards"]
        sp_mids, sp_codes, sp_fish = [], [], []
        done_new, t_acc = 0, 0.0

        for si, sh in enumerate(shards):
            out_sh = os.path.join(sp_dir, f"codes_shard_{si:03d}.pt")
            if os.path.exists(out_sh):
                sd = safe_load(out_sh)
                sp_mids.extend(sd["model_ids"])
                sp_codes.append(sd["codes_fp16"])
                sp_fish.append(sd["fisher_fp32"])
                continue
            t0 = time.time()
            d = safe_load(sh["shard_pt"])
            cl, fl, zl, sl, el = [], [], [], [], []
            for st in range(0, len(d["model_ids"]), BS_CH):
                en = min(len(d["model_ids"]), st + BS_CH)
                tb, fb, zb, sb, eb = fit_batch_cores_and_fp32_fisher(
                    fast_inr, d["gt"][st:en], d["surf"][st:en], d["unif"][st:en], init_mean_dev, cfg_p2
                )
                cl.append(tb.half())
                fl.append(fb.float())
                zl.append(zb)
                sl.append(sb)
                el.append(eb)
            cc, fc = torch.cat(cl), torch.cat(fl)
            safe_torch_save(
                {"split": sp, "shard_idx": si, "model_ids": d["model_ids"], "codes_fp16": cc, "fisher_fp32": fc, "zero_l1": torch.cat(zl), "surf_l1": torch.cat(sl), "eik_mae": torch.cat(el)},
                out_sh,
            )
            sp_mids.extend(d["model_ids"])
            sp_codes.append(cc)
            sp_fish.append(fc)
            dt = time.time() - t0
            done_new += 1
            t_acc += dt
            eta = ((len(shards) - si - 1) * (t_acc / done_new)) / 60.0
            print(f"  [Phase 2 v4:{sp}] Shard {si+1:02d}/{len(shards):02d} | Eik={torch.cat(el).mean():.4f} | {dt:.1f}s (ETA {eta:.1f}m)", flush=True)

        split_packs[sp] = {"mids": sp_mids, "codes": torch.cat(sp_codes), "fisher": torch.cat(sp_fish)}

    tr_c, va_c = split_packs["train"]["codes"].float(), split_packs["val"]["codes"].float()
    cm, cs = tr_c.mean(dim=0), tr_c.std(dim=0).clamp_min(1e-5)
    cs_sq = (cs ** 2).unsqueeze(0)
    tr_fn = (split_packs["train"]["fisher"].float() * cs_sq).clamp_min(1e-12)
    va_fn = (split_packs["val"]["fisher"].float() * cs_sq).clamp_min(1e-12)
    med_s = float(tr_fn.median().item())

    ds_path = os.path.join(out_dir, "canonical_v4_dataset.pt")
    safe_torch_save(
        {
            "git_commit": get_git_commit(),
            "model_config": p1_ck["model_config"],
            "code_mean": cm,
            "code_std": cs,
            "fisher_med_scale": med_s,
            "train_mids": split_packs["train"]["mids"],
            "train_codes": split_packs["train"]["codes"],
            "train_fisher": (tr_fn / med_s).pow(0.5).clamp(0.2, 10.0).half(),
            "val_mids": split_packs["val"]["mids"],
            "val_codes": split_packs["val"]["codes"],
            "val_fisher": (va_fn / med_s).pow(0.5).clamp(0.2, 10.0).half(),
        },
        ds_path,
    )
    del fast_inr
    cleanup_gpu()
    return ds_path
~~~~

### File: `cfsd/trainers/phase3_trainer.py`

~~~~python
"""Phase 3 v4 Trainer: 512-D Semi-Whitened Fisher-SVD Skip VAE + Curvature-Adaptive 3D Distillation + VA-VAE CLIP Alignment."""
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from cfsd.io_utils import cleanup_gpu, get_device_and_amp, get_git_commit, safe_load, safe_torch_save
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE


def curvature_adaptive_surface_distill(
    fast_inr,
    recon_norm: torch.Tensor,
    target_norm: torch.Tensor,
    code_mean_dev: torch.Tensor,
    code_std_dev: torch.Tensor,
    asym_w: float = 0.20,
    amp_dtype=torch.float16,
    n_surf: int = 640,
    n_rand: int = 384,
):
    """Category-agnostic thin-slab surface distillation (zero axis-specific heuristics, shape-safe stack)."""
    B = target_norm.shape[0]
    device = target_norm.device
    use_amp = device.type == "cuda"
    theta_true = target_norm * code_std_dev + code_mean_dev
    theta_hat = recon_norm * code_std_dev + code_mean_dev

    with torch.no_grad():
        pts_cand = (torch.rand(B, 3072, 3, device=device) * 2.0) - 1.0
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            sdf_cand = fast_inr(pts_cand, theta_true).float()

        surf_idx = torch.topk(sdf_cand.squeeze(-1).abs(), k=n_surf, dim=1, largest=False).indices
        row_ids = torch.arange(B, device=device).unsqueeze(1)
        pts_surf, sdf_surf = pts_cand[row_ids, surf_idx], sdf_cand[row_ids, surf_idx]

        # Category-agnostic thin-structure detector (works on chair casters, slats, airplane wings, lamp stems)
        rand_dir = F.normalize(torch.randn_like(pts_surf), dim=-1) * 0.04
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            s_p = fast_inr(pts_surf + rand_dir, theta_true).float()
            s_m = fast_inr(pts_surf - rand_dir, theta_true).float()
        is_thin = (torch.minimum(s_p, s_m) > -0.004).float()

        pts_sel = torch.cat([pts_surf, pts_cand[:, :n_rand, :]], dim=1)
        sdf_true = torch.cat([sdf_surf, sdf_cand[:, :n_rand, :]], dim=1)

        w_base = torch.where(sdf_true.abs() < 0.030, 3.5, 1.0)
        w_thin = torch.cat([1.0 + 2.0 * is_thin, torch.ones((B, n_rand, 1), device=device)], dim=1)
        w_tot = w_base * w_thin
        w_tot = w_tot / w_tot.mean().clamp_min(1e-6)

    sdf_pred = fast_inr(pts_sel, theta_hat)
    l_abs = (torch.abs(sdf_pred - sdf_true) * w_tot).mean()
    if asym_w > 0.0:
        l_sign = ((sdf_true < -0.001).float() * F.relu(sdf_pred + 0.002) * w_tot).mean()
        l_distill = l_abs + asym_w * l_sign
    else:
        l_distill = l_abs

    with torch.no_grad():
        raw_l1 = F.l1_loss(sdf_pred, sdf_true).item()
        p_in, g_in = (sdf_pred < 0.0), (sdf_true < 0.0)
        iou = ((p_in & g_in).float().sum(dim=(1, 2)) / (p_in | g_in).float().sum(dim=(1, 2)).clamp_min(1.0)).mean().item()
    return l_distill, raw_l1, iou


def train_phase3_v4(
    fast_inr,
    p2_ds: dict,
    cfg_p3: dict,
    out_dir: str,
    tr_clip_emb: torch.Tensor = None,
    device: str = "cuda",
):
    os.makedirs(out_dir, exist_ok=True)
    latest_p, best_p, lat_p = (
        os.path.join(out_dir, "latest.pt"),
        os.path.join(out_dir, "best.pt"),
        os.path.join(out_dir, "latents.pt"),
    )
    _, amp_dtype, _, _ = get_device_and_amp()

    cm = p2_ds["code_mean"].float()
    cs = p2_ds["code_std"].float().clamp_min(1e-5)
    cm_dev, cs_dev = cm.to(device), cs.to(device)
    tr_norm = ((p2_ds["train_codes"].float() - cm) / cs).float()
    va_norm = ((p2_ds["val_codes"].float() - cm) / cs).float()
    tr_fish = p2_ds["train_fisher"].float().clamp(0.2, 10.0)
    va_fish = p2_ds["val_fisher"].float().clamp(0.2, 10.0)

    LT, LC, HDIM = int(cfg_p3["latent_tokens"]), int(cfg_p3["latent_ch"]), int(cfg_p3["hidden_dim"])
    LDIM, EPOCHS, BS = LT * LC, int(cfg_p3["epochs"]), int(cfg_p3["batch_size"])
    WHITEN_P = float(cfg_p3["whiten_p"])

    with torch.no_grad():
        X_tr = tr_norm.to(device)
        sqrt_g = torch.sqrt(tr_fish.mean(dim=0).clamp_min(0.1).to(device))
        _, S_s, V_s = torch.svd_lowrank(X_tr * sqrt_g.unsqueeze(0), q=min(LDIM + 32, min(X_tr.shape) - 1), niter=8)
        S_k, V_k = S_s[:LDIM], V_s[:, :LDIM]
        sigma_k = (S_k / math.sqrt(max(1, X_tr.shape[0] - 1))).clamp_min(1e-4)
        W_enc = ((V_k.T * sqrt_g.unsqueeze(0)) / sigma_k.pow(WHITEN_P).unsqueeze(1)).contiguous()
        W_dec = ((V_k * sigma_k.pow(WHITEN_P).unsqueeze(0)) / sqrt_g.unsqueeze(1)).contiguous()
        svd_var = 100.0 * float((S_k ** 2).sum().item()) / float(((X_tr * sqrt_g.unsqueeze(0)) ** 2).sum().item())
        del X_tr, S_s, V_s
        cleanup_gpu()

    torch.manual_seed(42)
    np.random.seed(42)
    vae = SVDSkipFisherKLVAE(fast_inr.code_dim, LT, LC, HDIM, True, -7.0, 512, W_enc, W_dec).to(device)
    del W_enc, W_dec

    lin_p = list(vae.enc_lin.parameters()) + list(vae.dec_lin.parameters())
    lin_ids = set(id(p) for p in lin_p)
    res_p = [p for p in vae.parameters() if id(p) not in lin_ids]
    opt = torch.optim.AdamW([
        {"params": lin_p, "lr": float(cfg_p3["lr_lin"]), "weight_decay": 1e-4},
        {"params": res_p, "lr": float(cfg_p3["lr_res"]), "weight_decay": 1e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)

    has_clip = tr_clip_emb is not None and float(cfg_p3.get("sem_align_w", 0.0)) > 0.0
    if has_clip:
        tr_ds = TensorDataset(tr_norm, tr_fish, tr_clip_emb.float())
    else:
        tr_ds = TensorDataset(tr_norm, tr_fish, torch.zeros((len(tr_norm), 1)))
    tr_loader = DataLoader(tr_ds, batch_size=BS, shuffle=True, drop_last=True)
    va_loader = DataLoader(TensorDataset(va_norm, va_fish), batch_size=BS, shuffle=False)

    start_ep, best_vf, best_iou, ema_ratio = 1, float("inf"), 0.0, None
    if os.path.exists(latest_p):
        ck = safe_load(latest_p, map_location=device)
        vae.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["opt_state_dict"])
        sched.load_state_dict(ck["sched_state_dict"])
        start_ep, best_vf, best_iou, ema_ratio = int(ck["epoch"]) + 1, float(ck["best_vf"]), float(ck["best_iou"]), ck.get("ema_ratio")

    @torch.no_grad()
    def _eval():
        vae.eval()
        torch.manual_seed(999)
        vf = vl1 = viou = 0.0
        for cn, fw in va_loader:
            cn, fw = cn.to(device), fw.to(device)
            rec, _, _ = vae(cn, deterministic=True)
            vf += (fw * (rec - cn).pow(2)).mean().item()
            _, l1v, iouv = curvature_adaptive_surface_distill(fast_inr, rec, cn, cm_dev, cs_dev, float(cfg_p3["asym_w"]), amp_dtype)
            vl1 += l1v
            viou += iouv
        nb = max(1, len(va_loader))
        return vf / nb, vl1 / nb, viou / nb

    gstep, t_save = (start_ep - 1) * len(tr_loader), time.time()
    for ep in range(start_ep, EPOCHS + 1):
        t_ep = time.time()
        vae.train()
        fa = 0.0 if ep < 4 else (0.90 * ((ep - 3) / 13.0) if ep <= 16 else 0.90)
        kl_w = float(cfg_p3["beta_kl"]) * min(1.0, ep / 10.0)
        sem_w = float(cfg_p3.get("sem_align_w", 0.0)) if has_clip else 0.0
        tf_acc = 0.0

        for cn, fw, cemb in tr_loader:
            gstep += 1
            cn, fw = cn.to(device), fw.to(device)
            opt.zero_grad(set_to_none=True)
            rec, _, aux = vae(cn, deterministic=False, input_noise_std=float(cfg_p3["in_noise"]))
            l_fish = (fw * (rec - cn).pow(2)).mean()
            l_kl = aux["kl"]
            if fa > 0.0:
                l_func, _, _ = curvature_adaptive_surface_distill(fast_inr, rec, cn, cm_dev, cs_dev, float(cfg_p3["asym_w"]), amp_dtype)
                if (gstep % 20 == 0) or (ema_ratio is None):
                    g_fi = torch.autograd.grad(l_fish, rec, retain_graph=True)[0]
                    g_fu = torch.autograd.grad(l_func, rec, retain_graph=True)[0]
                    rr = (g_fi.norm() / (g_fu.norm() + 1e-8)).clamp(0.05, 40.0).item()
                    ema_ratio = rr if ema_ratio is None else (0.9 * ema_ratio + 0.1 * rr)
                loss = l_fish + (fa * ema_ratio) * l_func + kl_w * l_kl
            else:
                loss = l_fish + kl_w * l_kl
            if sem_w > 0.0:
                pred_c = vae.predict_clip(aux["mu"])
                l_sem = (1.0 - (pred_c * F.normalize(cemb.to(device), dim=-1)).sum(dim=-1)).mean()
                loss = loss + sem_w * l_sem
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            opt.step()
            tf_acc += l_fish.item()
        sched.step()

        vf, vl1, viou = _eval()
        star = ""
        if vl1 < best_vf:
            best_vf, best_iou = vl1, viou
            safe_torch_save(
                {
                    "git_commit": get_git_commit(), "epoch": ep, "latent_tokens": LT, "latent_ch": LC, "hidden_dim": HDIM,
                    "use_svd_skip": True, "logvar_min": -7.0, "whiten_p": WHITEN_P, "best_val_func": best_vf, "val_iou": viou,
                    "model_state_dict": vae.state_dict(), "code_mean": cm, "code_std": cs, "model_config": p2_ds["model_config"],
                },
                best_p,
            )
            star = " *BEST*"
        if (ep % 5 == 0) or (ep == 1) or (ep == EPOCHS) or star:
            print(f"[Phase 3 v4] Ep {ep:02d}/{EPOCHS} | TrF={tf_acc/len(tr_loader):.4f} VaF={vf:.4f} | VaL1={vl1:.5f} | VaIoU={viou*100:.2f}% | {time.time()-t_ep:.1f}s{star}", flush=True)
        if (ep % 10 == 0) or (time.time() - t_save > 240.0) or (ep == EPOCHS):
            safe_torch_save({"epoch": ep, "best_vf": best_vf, "best_iou": best_iou, "ema_ratio": ema_ratio, "model_state_dict": vae.state_dict(), "opt_state_dict": opt.state_dict(), "sched_state_dict": sched.state_dict()}, latest_p)
            t_save = time.time()

    vae.load_state_dict(safe_load(best_p, map_location=device)["model_state_dict"])
    vae.eval()

    @torch.no_grad()
    def _enc(arr):
        ms, lvs = [], []
        for i in range(0, len(arr), 64):
            m_, l_ = vae.encode(arr[i : i + 64].to(device))
            ms.append(m_.cpu())
            lvs.append(l_.cpu())
        return torch.cat(ms), torch.cat(lvs)

    tr_mu, tr_lv = _enc(tr_norm)
    va_mu, va_lv = _enc(va_norm)
    safe_torch_save(
        {
            "git_commit": get_git_commit(), "train_mids": p2_ds["train_mids"], "val_mids": p2_ds["val_mids"],
            "train_mu": tr_mu, "train_logvar": tr_lv, "val_mu": va_mu, "val_logvar": va_lv,
            "latent_mean": tr_mu.mean(dim=0), "latent_std": tr_mu.std(dim=0).clamp_min(1e-5),
            "latent_shape": (LT, LC), "best_vae_path": best_p, "svd_512d_var_pct": round(svd_var, 2),
        },
        lat_p,
    )
    return best_p, lat_p, {"svd_512d_var_pct": round(svd_var, 2), "best_val_func_l1": round(best_vf, 5), "val_iou_pct": round(best_iou * 100.0, 2)}
~~~~

### File: `cfsd/trainers/phase4_trainer.py`

~~~~python
"""Phase 4 v4 Trainers: Stage 4A Unconditional Warmup + Stage 4B Warm-Started Dual Perceiver-T5 DiT."""
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from cfsd.io_utils import cleanup_gpu, get_device_and_amp, get_git_commit, make_grad_scaler, safe_json_save, safe_load, safe_torch_save
from cfsd.models.phase4_spectral_dit import EMAModel, TextCondLatentDiT1D_V4


def train_stage4a_uncond(s3_space: dict, cfg_p4: dict, out_dir: str, device: str = "cuda", max_steps_override: int = None):
    os.makedirs(out_dir, exist_ok=True)
    latest_p, best_p, weak_p = os.path.join(out_dir, "latest.pt"), os.path.join(out_dir, "best_ema.pt"), os.path.join(out_dir, "weak_ema.pt")
    _, amp_dtype, use_scaler, _ = get_device_and_amp()
    use_amp = device == "cuda"

    torch.manual_seed(42)
    np.random.seed(42)
    T, C = tuple(cfg_p4["token_shape"])
    lm, ls = s3_space["lat_mean"].float(), s3_space["lat_std"].float().clamp_min(1e-5)
    x_tr = ((s3_space["tr_mu"].float() - lm) / ls).reshape(-1, T, C).to(device)
    x_va = ((s3_space["va_mu"].float() - lm) / ls).reshape(-1, T, C).to(device)
    post_std = (torch.exp(0.5 * s3_space["tr_lv"].float()) / ls).reshape(-1, T, C).clamp(0.0, 0.25).to(device)
    w_e = s3_space["ch_energy"].float().reshape(1, T, C).clamp_min(1e-4).pow(float(cfg_p4["energy_alpha"]))
    w_e = (w_e / w_e.mean().clamp_min(1e-8)).to(device)

    MAX_STEPS = int(max_steps_override or cfg_p4["steps_4a_uncond"])
    BS = min(int(cfg_p4["batch_size"]), len(x_tr))
    model = TextCondLatentDiT1D_V4(T, C, 512, 768, cfg_p4["hidden_size"], cfg_p4["depth"], cfg_p4["num_heads"], dropout=0.05, use_clip=False, use_t5=False).to(device)
    ema = EMAModel(model, decay=0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-2, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: float(st + 1) / 600 if st < 600 else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - 600) / max(1, MAX_STEPS - 600)))))
    scaler = make_grad_scaler(enabled=(use_scaler and use_amp))

    start_step, best_va, no_imp = 1, float("inf"), 0
    if os.path.exists(latest_p):
        ck = safe_load(latest_p, map_location=device)
        model.load_state_dict(ck["model_state_dict"])
        ema.ema.load_state_dict(ck["ema_state_dict"])
        opt.load_state_dict(ck["opt_state_dict"])
        sched.load_state_dict(ck["sched_state_dict"])
        start_step, best_va, no_imp = int(ck["step"]) + 1, float(ck["best_va"]), int(ck.get("no_imp", 0))

    t0, t_save, tr_acc, tr_cnt = time.time(), time.time(), 0.0, 0
    for step in range(start_step, MAX_STEPS + 1):
        model.train()
        idx = torch.randint(0, len(x_tr), (BS,), device=device)
        x1 = x_tr[idx] + torch.randn_like(x_tr[idx]) * post_std[idx] + torch.randn_like(x_tr[idx]) * 0.01
        eps = torch.randn_like(x1)
        t = torch.sigmoid(torch.randn(BS, device=device)).clamp(1e-4, 1.0 - 1e-4) if np.random.rand() < 0.80 else torch.rand(BS, device=device).clamp(1e-4, 1.0 - 1e-4)
        xt = (1.0 - t.view(-1, 1, 1)) * eps + t.view(-1, 1, 1) * x1

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            pred = model(xt, t)
            loss = ((pred.float() - (x1 - eps)).pow(2) * w_e).mean()
        if torch.isfinite(loss):
            old_sc = scaler.get_scale() if (use_scaler and use_amp) else 1.0
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            if (not (use_scaler and use_amp)) or (scaler.get_scale() >= old_sc):
                sched.step()
                ema.update(model, step=step)
            tr_acc += loss.item()
            tr_cnt += 1

        if step == 3000:
            safe_torch_save({"step": step, "model_cfg": model.cfg, "ema_state_dict": ema.ema.state_dict()}, weak_p)

        if (step % 1500 == 0) or (step == MAX_STEPS):
            ema.ema.eval()
            with torch.no_grad():
                ge = torch.Generator(device=device).manual_seed(777)
                vu = nt = 0.0
                for i in range(0, len(x_va), 128):
                    xb = x_va[i : i + 128]
                    b = xb.shape[0]
                    ev = torch.randn(xb.shape, generator=ge, device=device)
                    tv = torch.rand(b, generator=ge, device=device).clamp(0.02, 0.98)
                    xtv = (1.0 - tv.view(b, 1, 1)) * ev + tv.view(b, 1, 1) * xb
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        pu = ema.ema(xtv, tv).float()
                    vu += ((pu - (xb - ev)).pow(2) * w_e).mean().item() * b
                    nt += b
            vu /= max(1, nt)
            star = ""
            if vu < best_va - 1e-4:
                best_va, no_imp = vu, 0
                safe_torch_save({"git_commit": get_git_commit(), "step": step, "best_va": best_va, "model_cfg": model.cfg, "ema_state_dict": ema.ema.state_dict()}, best_p)
                star = " *BEST*"
            else:
                no_imp += 1
            print(f"[Stage 4A Uncond] St {step:05d}/{MAX_STEPS} | Tr={tr_acc/max(1,tr_cnt):.4f} VaU={vu:.4f} (Best={best_va:.4f}) | {(time.time()-t0)/60:.1f}m{star}", flush=True)
            tr_acc, tr_cnt = 0.0, 0
            if no_imp >= 4:
                break

        if (step % 3000 == 0) or (time.time() - t_save > 240.0) or (step == MAX_STEPS):
            safe_torch_save({"step": step, "best_va": best_va, "no_imp": no_imp, "model_state_dict": model.state_dict(), "ema_state_dict": ema.ema.state_dict(), "opt_state_dict": opt.state_dict(), "sched_state_dict": sched.state_dict()}, latest_p)
            t_save = time.time()

    cleanup_gpu()
    return best_p, weak_p, best_va


def train_stage4b_warm_dual(s3_space: dict, text_data: dict, warm_ckpt_path: str, cfg_p4: dict, out_dir: str, device: str = "cuda"):
    os.makedirs(out_dir, exist_ok=True)
    latest_p, best_p, weak_p, hist_p = (
        os.path.join(out_dir, "latest.pt"),
        os.path.join(out_dir, "best_ema.pt"),
        os.path.join(out_dir, "weak_ema.pt"),
        os.path.join(out_dir, "history.json"),
    )
    _, amp_dtype, use_scaler, _ = get_device_and_amp()
    use_amp = device == "cuda"

    torch.manual_seed(42)
    np.random.seed(42)
    T, C = tuple(cfg_p4["token_shape"])
    lm, ls = s3_space["lat_mean"].float(), s3_space["lat_std"].float().clamp_min(1e-5)
    x_tr = ((s3_space["tr_mu"].float() - lm) / ls).reshape(-1, T, C).to(device)
    x_va = ((s3_space["va_mu"].float() - lm) / ls).reshape(-1, T, C).to(device)
    post_std = (torch.exp(0.5 * s3_space["tr_lv"].float()) / ls).reshape(-1, T, C).clamp(0.0, 0.25).to(device)
    w_e = s3_space["ch_energy"].float().reshape(1, T, C).clamp_min(1e-4).pow(float(cfg_p4["energy_alpha"]))
    w_e = (w_e / w_e.mean().clamp_min(1e-8)).to(device)

    sw = torch.tensor([1.25 if b else 1.0 for b in text_data["tr_backless"]], dtype=torch.float32)
    sw = sw / sw.sum()
    va_c, va_t, va_m = text_data["va_clip_nat"].to(device), text_data["va_t5_nat"].to(device), text_data["va_m_nat"].to(device)

    model = TextCondLatentDiT1D_V4(T, C, 512, 768, cfg_p4["hidden_size"], cfg_p4["depth"], cfg_p4["num_heads"], dropout=0.10, use_clip=True, use_t5=True, perceiver_queries=cfg_p4["perceiver_queries"], ca_gate_init=0.05).to(device)
    u_sd = safe_load(warm_ckpt_path)["ema_state_dict"]
    m_sd = model.state_dict()
    model.load_state_dict({k: v for k, v in u_sd.items() if k in m_sd and tuple(v.shape) == tuple(m_sd[k].shape)}, strict=False)
    with torch.no_grad():
        model.clip_proj[-1].weight.mul_(0.05)
        model.clip_proj[-1].bias.zero_()
        model.null_clip.mul_(0.05)
        for blk in model.blocks:
            blk.ca_gate.fill_(0.05)
            blk.ca_proj.weight.mul_(0.10)
            blk.ca_proj.bias.zero_()

    text_keys = ("clip_proj", "null_clip", "perceiver", "null_t5", "norm_ca_", "ca_q", "ca_kv", "ca_proj", "ca_gate")
    txt_p, base_p = [], []
    for nm, p in model.named_parameters():
        (txt_p if any(k in nm for k in text_keys) else base_p).append(p)

    MAX_STEPS, BS = int(cfg_p4["steps_4b_dual"]), int(cfg_p4["batch_size"])
    ema = EMAModel(model, decay=0.999)
    opt = torch.optim.AdamW([{"params": base_p, "lr": 6.0e-5, "weight_decay": 2e-2}, {"params": txt_p, "lr": 3.0e-4, "weight_decay": 2e-2}], betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: float(st + 1) / 500 if st < 500 else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - 500) / max(1, MAX_STEPS - 500)))))
    scaler = make_grad_scaler(enabled=(use_scaler and use_amp))

    start_step, best_va, no_imp = 1, float("inf"), 0
    hist = {"step": [], "tr": [], "va_cap": [], "va_u": [], "gain": [], "ca": []}
    if os.path.exists(latest_p):
        ck = safe_load(latest_p, map_location=device)
        model.load_state_dict(ck["model_state_dict"])
        ema.ema.load_state_dict(ck["ema_state_dict"])
        opt.load_state_dict(ck["opt_state_dict"])
        sched.load_state_dict(ck["sched_state_dict"])
        start_step, best_va, no_imp, hist = int(ck["step"]) + 1, float(ck["best_va"]), int(ck.get("no_imp", 0)), ck.get("history", hist)

    t0, t_save, tr_acc, tr_cnt = time.time(), time.time(), 0.0, 0
    tr_c_b = [text_data["tr_clip_nat"], text_data["tr_clip_short"]]
    tr_t_b = [text_data["tr_t5_nat"], text_data["tr_t5_short"]]
    tr_m_b = [text_data["tr_m_nat"], text_data["tr_m_short"]]

    for step in range(start_step, MAX_STEPS + 1):
        model.train()
        ic = torch.multinomial(sw, BS, replacement=True)
        idv = ic.to(device)
        x1 = x_tr[idv] + torch.randn_like(x_tr[idv]) * post_std[idv] + torch.randn_like(x_tr[idv]) * 0.01
        eps = torch.randn_like(x1)
        t = torch.sigmoid(torch.randn(BS, device=device)).clamp(1e-4, 1.0 - 1e-4) if np.random.rand() < 0.80 else torch.rand(BS, device=device).clamp(1e-4, 1.0 - 1e-4)
        xt = (1.0 - t.view(-1, 1, 1)) * eps + t.view(-1, 1, 1) * x1

        bsel = 0 if np.random.rand() < 0.80 else 1
        c_clip = F.normalize(tr_c_b[bsel][ic].to(device).float() + torch.randn(BS, 512, device=device) * 0.03, dim=-1)
        c_t5 = tr_t_b[bsel][ic].to(device).float() + torch.randn(BS, int(cfg_p4["t5_max_len"]), 768, device=device) * 0.03
        c_mask = tr_m_b[bsel][ic].to(device).bool()
        c_mask = c_mask & (torch.rand_like(c_mask.float()) >= 0.15)
        c_mask[:, 0] = True
        drop_mask = torch.rand(BS, device=device) < 0.20
        cd = (~drop_mask) & (torch.rand(BS, device=device) < 0.25)
        if cd.any():
            c_clip[cd] = 0.0

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            pred = model(xt, t, clip_emb=c_clip, t5_seq=c_t5, t5_mask=c_mask, drop_mask=drop_mask)
            loss = ((pred.float() - (x1 - eps)).pow(2) * w_e).mean()
        if torch.isfinite(loss):
            old_sc = scaler.get_scale() if (use_scaler and use_amp) else 1.0
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            if (not (use_scaler and use_amp)) or (scaler.get_scale() >= old_sc):
                sched.step()
                ema.update(model, step=step)
            tr_acc += loss.item()
            tr_cnt += 1

        if step == 1500:
            safe_torch_save({"step": step, "model_cfg": model.cfg, "ema_state_dict": ema.ema.state_dict()}, weak_p)

        if (step % 1000 == 0) or (step == MAX_STEPS):
            ema.ema.eval()
            with torch.no_grad():
                ge = torch.Generator(device=device).manual_seed(777)
                vc = vu = nt = 0.0
                for i in range(0, len(x_va), 128):
                    xb = x_va[i : i + 128]
                    b = xb.shape[0]
                    ev = torch.randn(xb.shape, generator=ge, device=device)
                    tv = torch.rand(b, generator=ge, device=device).clamp(0.02, 0.98)
                    xtv = (1.0 - tv.view(b, 1, 1)) * ev + tv.view(b, 1, 1) * xb
                    tgt = xb - ev
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        pc = ema.ema(xtv, tv, va_c[i : i + 128], va_t[i : i + 128], va_m[i : i + 128]).float()
                        pu = ema.ema(xtv, tv, None, None, None).float()
                    vc += ((pc - tgt).pow(2) * w_e).mean().item() * b
                    vu += ((pu - tgt).pow(2) * w_e).mean().item() * b
                    nt += b
            vc, vu = vc / max(1, nt), vu / max(1, nt)
            gain = vu - vc
            ca_m = float(np.mean([torch.tanh(blk.ca_gate).abs().mean().item() for blk in ema.ema.blocks]))
            tr_m = tr_acc / max(1, tr_cnt)
            tr_acc, tr_cnt = 0.0, 0
            star = ""
            if vc < best_va - 1e-4:
                best_va, no_imp = vc, 0
                safe_torch_save({"git_commit": get_git_commit(), "step": step, "best_va": best_va, "va_uncond": vu, "gain": gain, "model_cfg": model.cfg, "ema_state_dict": ema.ema.state_dict()}, best_p)
                star = " *BEST*"
            else:
                no_imp += 1
            hist["step"].append(step); hist["tr"].append(round(tr_m, 4)); hist["va_cap"].append(round(vc, 4))
            hist["va_u"].append(round(vu, 4)); hist["gain"].append(round(gain, 4)); hist["ca"].append(round(ca_m, 4))
            print(f"[Stage 4B WarmDual] St {step:05d}/{MAX_STEPS} | Tr={tr_m:.4f} VaC={vc:.4f} VaU={vu:.4f} Gain={gain:+.4f} CA={ca_m:.3f} | {(time.time()-t0)/60:.1f}m{star}", flush=True)
            if no_imp >= 5 or (vc - best_va) > 0.12:
                break

        if (step % 2500 == 0) or (time.time() - t_save > 240.0) or (step == MAX_STEPS):
            safe_torch_save({"step": step, "best_va": best_va, "no_imp": no_imp, "model_cfg": model.cfg, "model_state_dict": model.state_dict(), "ema_state_dict": ema.ema.state_dict(), "opt_state_dict": opt.state_dict(), "sched_state_dict": sched.state_dict(), "history": hist}, latest_p)
            safe_json_save(hist, hist_p)
            t_save = time.time()

    cleanup_gpu()
    return best_p, weak_p, hist_p
~~~~

---

## 7. Contract-Gated Verification Scripts (`cfsd/gates/`)

### File: `cfsd/gates/__init__.py`

~~~~python
"""Contract-gated verification entrypoints (Gates 0 through 4)."""
~~~~

### File: `cfsd/gates/gate0_render_audit.py`

~~~~python
"""
Gate 0: True shaded triangle-mesh visual audit on a fixed 16-chair unseen panel.
Compares existing v3 Phase 2 vs Stage 3 side-by-side to establish a clean visual yardstick.
"""
import argparse
import os
import numpy as np
import torch
from cfsd.io_utils import RegistryV4, get_device_and_amp, safe_json_save, safe_load
from cfsd.metrics import cd_f1_pair, extract_mesh_mc
from cfsd.models.phase1_localized_inr import FastFrozenCanonicalINR_V3
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.render import save_shaded_gallery


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive_root", required=True)
    ap.add_argument("--n_chairs", type=int, default=8)
    args = ap.parse_args()

    device, amp_dtype, _, gpu_name = get_device_and_amp()
    v2_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v2_full")
    v3_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v3_final")
    v4_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v4")
    os.makedirs(os.path.join(v4_root, "figures"), exist_ok=True)
    os.makedirs(os.path.join(v4_root, "benchmarks"), exist_ok=True)
    reg = RegistryV4(os.path.join(v4_root, "v4_registry.json"))

    p1_p = os.path.join(v3_root, "phase1_v3", "phase1_v3_base_frame.pt")
    p2_p = os.path.join(v3_root, "phase2_v3", "canonical_v3_dataset.pt")
    s3_p = os.path.join(v3_root, "phase3_v3", "s3_v3_semi_p050_512d", "best.pt")
    s3_l = os.path.join(v3_root, "phase3_v3", "s3_v3_semi_p050_512d", "latents.pt")
    va_sh = safe_load(os.path.join(v2_root, "data_cache", "val", "shard_000.pt"))

    inr = FastFrozenCanonicalINR_V3.from_checkpoint(p1_p, device=device)
    ds = safe_load(p2_p)
    vck, lck = safe_load(s3_p), safe_load(s3_l)

    vae = SVDSkipFisherKLVAE(inr.code_dim, int(vck["latent_tokens"]), int(vck["latent_ch"]), int(vck["hidden_dim"])).to(device).eval()
    vae.load_state_dict({k: v for k, v in vck["model_state_dict"].items() if not k.startswith("sem_head")}, strict=False)

    cm, cs = ds["code_mean"].float().to(device), ds["code_std"].float().clamp_min(1e-5).to(device)
    N = min(args.n_chairs, len(ds["val_codes"]))
    th_p2 = ds["val_codes"][:N].float().to(device)
    with torch.no_grad():
        th_s3 = vae.decode(lck["val_mu"][:N].float().to(device)) * cs + cm

    meshes, titles, f1_p2, f1_s3 = [], [], [], []
    for i in range(N):
        gt_np = va_sh["gt"][i].float().numpy()
        mp = extract_mesh_mc(inr, th_p2[i : i + 1], res=128, amp_dtype=amp_dtype)
        ms = extract_mesh_mc(inr, th_s3[i : i + 1], res=128, amp_dtype=amp_dtype)
        _, fp = cd_f1_pair(mp, gt_np)
        _, fs = cd_f1_pair(ms, gt_np)
        f1_p2.append(fp * 100.0)
        f1_s3.append(fs * 100.0)
        ncp = len(mp.split(only_watertight=False)) if mp else 0
        ncs = len(ms.split(only_watertight=False)) if ms else 0
        meshes.extend([mp, ms])
        titles.extend([f"v3 P2 #{i} F@1%={fp*100:.1f}% c={ncp}", f"v3 S3 #{i} F@1%={fs*100:.1f}% c={ncs}"])

    fig_p = os.path.join(v4_root, "figures", "gate0_v3_shaded_mesh_audit.png")
    save_shaded_gallery(meshes, titles, fig_p, ncols=4, suptitle=f"Gate 0 Shaded Mesh Yardstick ({gpu_name}) | v3 P2 F@1%={np.mean(f1_p2):.1f}% -> S3 F@1%={np.mean(f1_s3):.1f}%")
    report = {"passed": True, "v3_p2_f1_pct": round(float(np.mean(f1_p2)), 2), "v3_s3_f1_pct": round(float(np.mean(f1_s3)), 2), "fig": fig_p}
    out_j = os.path.join(v4_root, "benchmarks", "gate0_report.json")
    safe_json_save(report, out_j)
    reg.record("gate0_render_audit", "completed", "Gate0", metrics=report, artifacts={"fig": fig_p, "json": out_j})
    print(f"[Gate 0 PASSED] Report -> {out_j} | Shaded Gallery -> {fig_p}", flush=True)


if __name__ == "__main__":
    main()
~~~~

### File: `cfsd/gates/gate1_base_contract.py`

~~~~python
"""
Gate 1: Phase 1 v4 Spatially-Localized Anchor Frame + Perturbation & Spatial-Locality Contracts.
Cost: ~5 minutes on T4. Must pass before Gate 2 runs.
"""
import argparse
import json
import os
import numpy as np
import torch
import trimesh
from cfsd.io_utils import RegistryV4, get_device_and_amp, load_yaml_config, safe_json_save, safe_load
from cfsd.metrics import cd_f1_pair, extract_mesh_mc, surface_eikonal_mae
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.render import save_shaded_gallery
from cfsd.trainers.phase1_trainer import train_phase1_v4
from cfsd.trainers.phase2_fitter import fit_batch_cores_and_fp32_fisher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v4_default.yaml")
    ap.add_argument("--drive_root", required=True)
    ap.add_argument("--pilot_steps", type=int, default=4500)
    args = ap.parse_args()

    cfg = load_yaml_config(args.config)
    device, amp_dtype, _, _ = get_device_and_amp()
    v2_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v2_full")
    v4_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v4")
    p1_dir = os.path.join(v4_root, "phase1_v4")
    os.makedirs(p1_dir, exist_ok=True)
    reg = RegistryV4(os.path.join(v4_root, "v4_registry.json"))

    p1_ckpt = os.path.join(p1_dir, "phase1_v4_pilot.pt")
    p1_latest = os.path.join(p1_dir, "phase1_v4_pilot_latest.pt")

    # Load 128 stratified train chairs + 16 unseen val chairs from cached shards
    idx_d = json.load(open(os.path.join(v2_root, "data_cache", "dataset_index.json")))
    gts, sfs, uns = [], [], []
    for sh in idx_d["splits"]["train"]["shards"][:16]:
        d = safe_load(sh["shard_pt"])
        gts.append(d["gt"][:8]); sfs.append(d["surf"][:8]); uns.append(d["unif"][:8])
    tr_gt, tr_sf, tr_un = torch.cat(gts), torch.cat(sfs), torch.cat(uns)

    va_sh = safe_load(idx_d["splits"]["val"]["shards"][0]["shard_pt"])
    va_gt, va_sf, va_un = va_sh["gt"][:16], va_sh["surf"][:16], va_sh["unif"][:16]

    if not os.path.exists(p1_ckpt):
        p1_m = train_phase1_v4(tr_gt, tr_sf, tr_un, cfg["phase1"], p1_ckpt, p1_latest, device=device, steps_override=args.pilot_steps)
    else:
        p1_m = safe_load(p1_ckpt).get("final_metrics", {})

    # Contract Checks on 16 Unseen Val Chairs
    inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
    init_mean = safe_load(p1_ckpt)["train_code_mean"].float().to(device)
    th_val, _, _, _, _ = fit_batch_cores_and_fp32_fisher(inr, va_gt, va_sf, va_un, init_mean, cfg["phase2"], steps_override=800, compute_fisher=False)
    th_val_d = th_val.to(device)
    code_rms = float((th_val_d - th_val_d.mean(0, keepdim=True)).pow(2).mean().sqrt().item())

    # 1. Noise Tolerance Test (+15% isotropic Gaussian noise)
    torch.manual_seed(42)
    th_noisy = th_val_d + torch.randn_like(th_val_d) * (0.15 * code_rms)
    clean_f1, noisy_1comp, vis_m, vis_t = [], [], [], []
    for i in range(16):
        mc = extract_mesh_mc(inr, th_val_d[i : i + 1], res=112, amp_dtype=amp_dtype)
        mn = extract_mesh_mc(inr, th_noisy[i : i + 1], res=112, amp_dtype=amp_dtype)
        _, f1 = cd_f1_pair(mc, va_gt[i].float().numpy())
        clean_f1.append(f1 * 100.0)
        ncn = len(mn.split(only_watertight=False)) if mn else 0
        noisy_1comp.append(int(ncn == 1))
        if i < 4:
            vis_m.extend([mc, mn])
            vis_t.extend([f"Unseen #{i} F@1%={f1*100:.1f}%", f"+15% Noise (c={ncn})"])

    # 2. Spatial Locality Isolation Test (perturb ONLY lower-half anchors 0..3 -> check upper vs lower SDF shift)
    parts = list(inr.unpack_codes(th_val_d[:4]))
    parts_p = [p.clone() for p in parts]
    parts_p[4][:, :, :4] = parts_p[4][:, :, :4] + torch.randn_like(parts_p[4][:, :, :4]) * 0.25  # R_local lower anchors
    th_loc_p = inr.pack_codes(parts_p)
    pts_probe = (torch.rand(4, 4096, 3, device=device) * 1.6) - 0.8
    with torch.no_grad():
        dsdf = (inr(pts_probe, th_loc_p) - inr(pts_probe, th_val_d[:4])).abs().squeeze(-1)
    upper_shift = float(dsdf[pts_probe[:, :, 1] > 0.25].mean().item())
    lower_shift = float(dsdf[pts_probe[:, :, 1] < -0.25].mean().item())
    locality_leak = upper_shift / max(1e-6, lower_shift)

    # 3. Linear Midpoint Convexity
    mid_wt, mid_eiks = 0, []
    for k in range(8):
        thm = 0.5 * (th_val_d[k : k + 1] + th_val_d[k + 8 : k + 9])
        mm = extract_mesh_mc(inr, thm, res=96, amp_dtype=amp_dtype)
        if mm is not None:
            mid_wt += int(mm.is_watertight)
            ps, _ = trimesh.sample.sample_surface(mm, 1024)
            mid_eiks.append(surface_eikonal_mae(inr, thm, ps))

    max_fro = max(p1_m.get("w_base_fro", [99.0]))
    gcfg = cfg["gates"]
    passed = (
        max_fro <= gcfg["gate1_max_wbase_fro"]
        and (100.0 * np.mean(noisy_1comp)) >= gcfg["gate1_min_noise15_1comp"]
        and locality_leak <= gcfg["gate1_max_locality_leak"]
        and float(np.nanmean(mid_eiks)) <= gcfg["gate1_max_midpoint_eik"]
    )

    fig_p = os.path.join(v4_root, "figures", "gate1_base_contract.png")
    save_shaded_gallery(vis_m, vis_t, fig_p, ncols=4, suptitle=f"Gate 1 ({'PASS' if passed else 'FAIL'}) | Noise15 1-Comp={100*np.mean(noisy_1comp):.1f}% | Leak={locality_leak:.3f} | FroMax={max_fro}")
    report = {
        "passed": bool(passed),
        "max_wbase_fro": max_fro,
        "unseen16_clean_f1_pct": round(float(np.mean(clean_f1)), 2),
        "noise15_1comp_pct": round(100.0 * float(np.mean(noisy_1comp)), 1),
        "locality_leak_ratio": round(locality_leak, 4),
        "midpoint_wt_pct": round(100.0 * mid_wt / 8.0, 1),
        "midpoint_eikmae": round(float(np.nanmean(mid_eiks)), 4),
    }
    out_j = os.path.join(v4_root, "benchmarks", "gate1_report.json")
    safe_json_save(report, out_j)
    reg.record("gate1_base_contract", "completed", "Gate1", metrics=report, artifacts={"ckpt": p1_ckpt, "fig": fig_p, "json": out_j})
    print(f"[Gate 1 {'PASSED' if passed else 'FAILED'}] {json.dumps(report)}", flush=True)


if __name__ == "__main__":
    main()
~~~~

### File: `cfsd/gates/gate2_pilot.py`

~~~~python
"""
Gate 2: 600-Chair Pilot Fit -> Zero-Training 512-D Fisher-SVD Projection Floor & Semantic Clustering.
Prevents spending 60+ min fitting 5,422 chairs on a manifold that fails 512-D compression.
"""
import argparse
import json
import os
import numpy as np
import torch
import torch.nn.functional as F
from cfsd.io_utils import RegistryV4, get_device_and_amp, load_yaml_config, safe_json_save, safe_load
from cfsd.metrics import cd_f1_pair, extract_mesh_mc
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.render import save_shaded_gallery
from cfsd.trainers.phase2_fitter import fit_batch_cores_and_fp32_fisher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v4_default.yaml")
    ap.add_argument("--drive_root", required=True)
    ap.add_argument("--n_train_shards", type=int, default=7, help="7 shards ~ 595 chairs (> 512 for exact 512-D SVD)")
    args = ap.parse_args()

    cfg = load_yaml_config(args.config)
    device, amp_dtype, _, _ = get_device_and_amp()
    v2_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v2_full")
    v4_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v4")
    reg = RegistryV4(os.path.join(v4_root, "v4_registry.json"))
    assert reg.is_gate_passed("gate1_base_contract"), "Gate 1 has NOT passed yet! Fix Phase 1 before running Gate 2."

    p1_ckpt = reg.get("gate1_base_contract")["artifacts"]["ckpt"]
    inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
    init_mean = safe_load(p1_ckpt)["train_code_mean"].float().to(device)

    idx_d = json.load(open(os.path.join(v2_root, "data_cache", "dataset_index.json")))
    caps = json.load(open(os.path.join(v2_root, "text_embeddings", "cfsd_v2_captions_and_tags.json")))

    # Fit n_train_shards (~595 train chairs) + 16 unseen val chairs
    tr_codes, tr_fish, tr_archs = [], [], []
    BS = int(cfg["phase2"]["batch_chairs"])
    for si in range(args.n_train_shards):
        d = safe_load(idx_d["splits"]["train"]["shards"][si]["shard_pt"])
        for st in range(0, len(d["model_ids"]), BS):
            en = min(len(d["model_ids"]), st + BS)
            tb, fb, _, _, _ = fit_batch_cores_and_fp32_fisher(inr, d["gt"][st:en], d["surf"][st:en], d["unif"][st:en], init_mean, cfg["phase2"], steps_override=900)
            tr_codes.append(tb); tr_fish.append(fb)
        tr_archs.extend([caps["train"].get(m, {}).get("archetype", "other") for m in d["model_ids"]])
        print(f"[Gate 2 Pilot] Fitted train shard {si+1}/{args.n_train_shards}", flush=True)

    va_sh = safe_load(idx_d["splits"]["val"]["shards"][0]["shard_pt"])
    va_c, _, _, _, _ = fit_batch_cores_and_fp32_fisher(inr, va_sh["gt"][:16], va_sh["surf"][:16], va_sh["unif"][:16], init_mean, cfg["phase2"], steps_override=900, compute_fisher=False)

    tr_c = torch.cat(tr_codes).float()
    tr_f = torch.cat(tr_fish).float()
    cm, cs = tr_c.mean(dim=0), tr_c.std(dim=0).clamp_min(1e-5)

    # Exact FP32 Tempered Fisher-SVD (512-D) -> Zero-VAE Unseen Projection Floor
    tr_fn = (tr_f * (cs ** 2).unsqueeze(0)).clamp_min(1e-12)
    f_sqrt = (tr_fn / tr_fn.median()).pow(0.5).clamp(0.2, 10.0)
    w_vec = torch.sqrt(f_sqrt.mean(dim=0).clamp_min(0.1)).to(device)

    X_tr = ((tr_c - cm) / cs).to(device) * w_vec.unsqueeze(0)
    X_va = ((va_c - cm) / cs).to(device) * w_vec.unsqueeze(0)
    k_dim = min(512, X_tr.shape[0] - 16)
    _, _, V_a = torch.svd_lowrank(X_tr, q=k_dim + 16, niter=6)
    Vk = V_a[:, :k_dim]
    X_va_proj = (X_va @ Vk) @ Vk.T
    val_var_pct = 100.0 * (1.0 - float((X_va - X_va_proj).pow(2).mean()) / float(X_va.pow(2).mean()))
    th_va_proj = (X_va_proj / w_vec.unsqueeze(0)) * cs.to(device) + cm.to(device)

    # 3D F@1% on Phase 2 GT vs Zero-VAE 512-D Projection
    f1_p2, f1_proj, vis_m, vis_t = [], [], [], []
    for i in range(16):
        gt_np = va_sh["gt"][i].float().numpy()
        m_gt = extract_mesh_mc(inr, va_c[i : i + 1].to(device), res=112, amp_dtype=amp_dtype)
        m_pr = extract_mesh_mc(inr, th_va_proj[i : i + 1], res=112, amp_dtype=amp_dtype)
        _, fp2 = cd_f1_pair(m_gt, gt_np)
        _, fpr = cd_f1_pair(m_pr, gt_np)
        f1_p2.append(fp2 * 100.0)
        f1_proj.append(fpr * 100.0)
        if i < 8:
            vis_m.extend([m_gt, m_pr])
            vis_t.extend([f"P2 #{i} F@1%={fp2*100:.1f}%", f"SVD-{k_dim}D F@1%={fpr*100:.1f}%"])

    # Semantic Cluster Separation (Dining vs Non-Dining)
    Zn = F.normalize(tr_c - cm, dim=-1)
    din_i = [i for i, a in enumerate(tr_archs) if a == "dining_chair"][:64]
    swv_i = [i for i, a in enumerate(tr_archs) if a == "rolling_swivel_chair"][:64]
    if len(din_i) >= 8 and len(swv_i) >= 8:
        sd = (Zn[din_i] @ Zn[din_i].T).numpy()
        sim_dd = float(sd[~np.eye(len(din_i), dtype=bool)].mean())
        sim_ds = float((Zn[din_i] @ Zn[swv_i].T).mean().item())
        cluster_gap = sim_dd - sim_ds
    else:
        sim_dd, sim_ds, cluster_gap = 0.0, 0.0, 0.0

    gcfg = cfg["gates"]
    passed = (
        float(np.mean(f1_p2)) >= gcfg["gate2_min_p2_f1"]
        and float(np.mean(f1_proj)) >= gcfg["gate2_min_svd512_f1"]
        and val_var_pct >= gcfg["gate2_min_svd512_valvar"]
        and cluster_gap >= gcfg["gate2_min_cluster_gap"]
    )
    fig_p = os.path.join(v4_root, "figures", "gate2_svd512_projection_floor.png")
    save_shaded_gallery(vis_m, vis_t, fig_p, ncols=4, suptitle=f"Gate 2 ({'PASS' if passed else 'FAIL'}) | P2={np.mean(f1_p2):.1f}% -> Zero-VAE SVD-{k_dim}D={np.mean(f1_proj):.1f}% (ValVar={val_var_pct:.1f}%)")
    report = {
        "passed": bool(passed),
        "k_dim": k_dim,
        "p2_unseen16_f1_pct": round(float(np.mean(f1_p2)), 2),
        "svd_unseen16_f1_pct": round(float(np.mean(f1_proj)), 2),
        "svd_unseen_val_var_pct": round(val_var_pct, 2),
        "sim_dining_dining": round(sim_dd, 4),
        "sim_dining_swivel": round(sim_ds, 4),
        "semantic_cluster_gap": round(cluster_gap, 4),
    }
    out_j = os.path.join(v4_root, "benchmarks", "gate2_report.json")
    safe_json_save(report, out_j)
    reg.record("gate2_pilot", "completed", "Gate2", metrics=report, artifacts={"fig": fig_p, "json": out_j})
    print(f"[Gate 2 {'PASSED' if passed else 'FAILED'}] {json.dumps(report)}", flush=True)


if __name__ == "__main__":
    main()
~~~~

### File: `cfsd/gates/gate3_vae_contract.py`

~~~~python
"""
Gate 3: Full Phase 1 + Phase 2 (after Gate 2 pass) -> Stage 3 Fisher-SVD VAE -> Visual Ceiling & Noisy-Latent Contract.
Blocks Phase 4 unless unseen Stage 3 reconstructions pass F@1% >= 75% and Val IoU >= 80%.
"""
import argparse
import json
import os
import numpy as np
import torch
from cfsd.io_utils import RegistryV4, get_device_and_amp, load_yaml_config, safe_json_save, safe_load
from cfsd.metrics import cd_f1_pair, extract_mesh_mc, surface_eikonal_mae
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.render import save_shaded_gallery
from cfsd.trainers.phase1_trainer import train_phase1_v4
from cfsd.trainers.phase2_fitter import run_full_phase2_v4
from cfsd.trainers.phase3_trainer import train_phase3_v4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v4_default.yaml")
    ap.add_argument("--drive_root", required=True)
    args = ap.parse_args()

    cfg = load_yaml_config(args.config)
    device, amp_dtype, _, _ = get_device_and_amp()
    v2_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v2_full")
    v4_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v4")
    reg = RegistryV4(os.path.join(v4_root, "v4_registry.json"))
    assert reg.is_gate_passed("gate2_pilot"), "Gate 2 has NOT passed! Do not scale Phase 2 or Stage 3 yet."

    idx_d = json.load(open(os.path.join(v2_root, "data_cache", "dataset_index.json")))

    # 1. Full 512-chair Phase 1 v4 base frame (resumable)
    p1_ckpt = os.path.join(v4_root, "phase1_v4", "phase1_v4_full_base.pt")
    if not reg.is_done("phase1_v4_full", req_paths=[p1_ckpt]):
        gts, sfs, uns = [], [], []
        for sh in idx_d["splits"]["train"]["shards"]:
            d = safe_load(sh["shard_pt"])
            gts.append(d["gt"][:8]); sfs.append(d["surf"][:8]); uns.append(d["unif"][:8])
        m1 = train_phase1_v4(torch.cat(gts), torch.cat(sfs), torch.cat(uns), cfg["phase1"], p1_ckpt, p1_ckpt + ".latest", device=device)
        reg.record("phase1_v4_full", "completed", "Phase1_Full", metrics=m1, artifacts={"ckpt": p1_ckpt})

    # 2. Full 5,422 + 677 Phase 2 v4 refit (shard-resumable)
    p2_dir = os.path.join(v4_root, "phase2_v4")
    p2_ds_path = os.path.join(p2_dir, "canonical_v4_dataset.pt")
    if not reg.is_done("phase2_v4_full", req_paths=[p2_ds_path]):
        run_full_phase2_v4(p1_ckpt, idx_d, p2_dir, cfg["phase2"], device=device)
        reg.record("phase2_v4_full", "completed", "Phase2_Full", artifacts={"dataset_pt": p2_ds_path})

    # 3. Train Stage 3 v4 VAE (with optional VA-VAE CLIP alignment from cached clean text)
    inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
    p2_ds = safe_load(p2_ds_path)
    text_v21_p = os.path.join(v2_root, "v21_autonomous", "text_v21", "cfsd_v21_clean_text_72t.pt")
    tr_clip = safe_load(text_v21_p)["tr_clip_nat"] if os.path.exists(text_v21_p) else None

    s3_dir = os.path.join(v4_root, "phase3_v4", "s3_v4_512d")
    s3_best, s3_lat, s3_m = train_phase3_v4(inr, p2_ds, cfg["phase3"], s3_dir, tr_clip_emb=tr_clip, device=device)

    # 4. Gate 3 Contract Audit (16 Unseen Val Reconstructions + 15% Noisy-Latent Decoding)
    vck, lck = safe_load(s3_best), safe_load(s3_lat)
    vae = SVDSkipFisherKLVAE(inr.code_dim, int(vck["latent_tokens"]), int(vck["latent_ch"]), int(vck["hidden_dim"])).to(device).eval()
    vae.load_state_dict(vck["model_state_dict"], strict=True)
    cm, cs = p2_ds["code_mean"].float().to(device), p2_ds["code_std"].float().clamp_min(1e-5).to(device)
    lm, ls = lck["latent_mean"].float().to(device), lck["latent_std"].float().clamp_min(1e-5).to(device)
    va_sh = safe_load(idx_d["splits"]["val"]["shards"][0]["shard_pt"])

    torch.manual_seed(42)
    z_val = lck["val_mu"][:16].float().to(device)
    z_noisy = ((z_val - lm) / ls + torch.randn_like(z_val) * 0.15) * ls + lm
    with torch.no_grad():
        th_rec = vae.decode(z_val) * cs + cm
        th_noi = vae.decode(z_noisy) * cs + cm

    f1s, cds, n1c, vis_m, vis_t = [], [], [], [], []
    for i in range(16):
        gt_np = va_sh["gt"][i].float().numpy()
        mr = extract_mesh_mc(inr, th_rec[i : i + 1], res=128, amp_dtype=amp_dtype)
        mn = extract_mesh_mc(inr, th_noi[i : i + 1], res=112, amp_dtype=amp_dtype)
        u, f1 = cd_f1_pair(mr, gt_np)
        f1s.append(f1 * 100.0); cds.append(u)
        ncn = len(mn.split(only_watertight=False)) if mn else 0
        n1c.append(int(ncn == 1))
        if i < 8:
            mp = extract_mesh_mc(inr, p2_ds["val_codes"][i : i + 1].float().to(device), res=128, amp_dtype=amp_dtype)
            vis_m.extend([mp, mr])
            vis_t.extend([f"P2 GT #{i}", f"S3 v4 F@1%={f1*100:.1f}%"])

    gcfg = cfg["gates"]
    passed = (
        float(np.mean(f1s)) >= gcfg["gate3_min_val16_f1"]
        and s3_m["val_iou_pct"] >= gcfg["gate3_min_val_iou"]
        and (100.0 * float(np.mean(n1c))) >= gcfg["gate3_min_noisy15_1comp"]
    )
    fig_p = os.path.join(v4_root, "figures", "gate3_stage3_visual_ceiling.png")
    save_shaded_gallery(vis_m, vis_t, fig_p, ncols=4, suptitle=f"Gate 3 ({'PASS' if passed else 'FAIL'}) | Unseen F@1%={np.mean(f1s):.1f}% IoU={s3_m['val_iou_pct']:.1f}% | Noisy15 1-Comp={100*np.mean(n1c):.1f}%")
    report = {
        "passed": bool(passed), **s3_m,
        "val16_ucd2": round(float(np.nanmean(cds)), 6),
        "val16_f1_pct": round(float(np.mean(f1s)), 2),
        "noisy15_1comp_pct": round(100.0 * float(np.mean(n1c)), 1),
    }
    out_j = os.path.join(v4_root, "benchmarks", "gate3_report.json")
    safe_json_save(report, out_j)
    reg.record("gate3_vae_contract", "completed", "Gate3", metrics=report, artifacts={"vae_path": s3_best, "lat_path": s3_lat, "fig": fig_p, "json": out_j})
    print(f"[Gate 3 {'PASSED' if passed else 'FAILED'}] {json.dumps(report)}", flush=True)


if __name__ == "__main__":
    main()
~~~~

### File: `cfsd/gates/gate4_dit_suite.py`

~~~~python
"""
Gate 4: Stage 4A Uncond Warmup -> Stage 4B Warm Dual Perceiver-T5 DiT -> Sampler Sweep -> Publication Eval.
Only executes after Gate 3 passes its visual ceiling contract.
"""
import argparse
import json
import os
import numpy as np
import torch
import trimesh
from cfsd.io_utils import RegistryV4, get_device_and_amp, load_yaml_config, safe_json_save, safe_load
from cfsd.metrics import composite_score_v4, compute_mmd_cov_1nna, extract_mesh_mc, pairwise_chamfer_matrix, surface_eikonal_mae, voxel_jsd_28
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.models.phase4_spectral_dit import TextCondLatentDiT1D_V4
from cfsd.models.sampler import sample_ode_v4
from cfsd.render import save_shaded_gallery
from cfsd.trainers.phase4_trainer import train_stage4a_uncond, train_stage4b_warm_dual


def _eval_3d(inr, s3_space, p2_ds, z_gen, ms_ch, exp_id, figs_dir, n_eval=128, res=112, device="cuda", amp_dtype=torch.float16):
    lt, lc = s3_space["latent_shape"]
    cm, cs = p2_ds["code_mean"].float().to(device), p2_ds["code_std"].float().clamp_min(1e-5).to(device)
    z_un = z_gen[:n_eval].reshape(-1, lt, lc).to(device) * s3_space["lat_std"].to(device) + s3_space["lat_mean"].to(device)
    with torch.no_grad():
        th_gen = s3_space["vae"].decode(z_un) * cs + cm

    gen_pcs, ref_pcs, comps, eiks, gm, gt = [], [], [], [], [], []
    for i in range(n_eval):
        mg = extract_mesh_mc(inr, th_gen[i : i + 1], res=res, amp_dtype=amp_dtype)
        mr = extract_mesh_mc(inr, p2_ds["val_codes"][i : i + 1].float().to(device), res=res, amp_dtype=amp_dtype)
        if mg is not None:
            nc = len(mg.split(only_watertight=False))
            comps.append(nc)
            pg, _ = trimesh.sample.sample_surface(mg, 2048)
            gen_pcs.append(pg.astype(np.float32) / 2.0)
            if i < 32:
                eiks.append(surface_eikonal_mae(inr, th_gen[i : i + 1], pg))
            if len(gm) < 16:
                gm.append(mg); gt.append(f"#{i:02d} (c={nc})")
        if mr is not None:
            pr, _ = trimesh.sample.sample_surface(mr, 2048)
            ref_pcs.append(pr.astype(np.float32) / 2.0)

    npair = min(len(gen_pcs), len(ref_pcs))
    G, R = np.stack(gen_pcs[:npair]), np.stack(ref_pcs[:npair])
    mmd, cov, nna = compute_mmd_cov_1nna(pairwise_chamfer_matrix(G, G, device), pairwise_chamfer_matrix(R, R, device), pairwise_chamfer_matrix(G, R, device))
    m = {
        "ms_per_chair": round(ms_ch, 2),
        "single_comp_pct": round(100.0 * sum(c == 1 for c in comps) / max(1, len(comps)), 2),
        "mean_components": round(float(np.mean(comps)), 3),
        "surface_eikmae": round(float(np.nanmean(eiks)), 4),
        "cd_l2_mmd_x1e3": round(mmd * 1e3, 4),
        "cd_l2_cov_pct": round(cov * 100.0, 2),
        "cd_l2_1nna_pct": round(nna * 100.0, 2),
        "voxel_jsd_28": round(voxel_jsd_28(G, R), 5),
    }
    m["score"] = composite_score_v4(m)
    fig_p = os.path.join(figs_dir, f"gallery_{exp_id}.png")
    save_shaded_gallery(gm, gt, fig_p, ncols=4, suptitle=f"{exp_id} | Score={m['score']} | 1-NNA={m['cd_l2_1nna_pct']}% | 1-Comp={m['single_comp_pct']}%")
    return m, fig_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v4_default.yaml")
    ap.add_argument("--drive_root", required=True)
    args = ap.parse_args()

    cfg = load_yaml_config(args.config)
    device, amp_dtype, _, _ = get_device_and_amp()
    v2_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v2_full")
    v4_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v4")
    reg = RegistryV4(os.path.join(v4_root, "v4_registry.json"))
    assert reg.is_gate_passed("gate3_vae_contract"), "Gate 3 has NOT passed! Do not train Phase 4 on a blurry Stage 3."

    p1_ckpt = reg.get("phase1_v4_full")["artifacts"]["ckpt"]
    p2_ds = safe_load(reg.get("phase2_v4_full")["artifacts"]["dataset_pt"])
    s3_art = reg.get("gate3_vae_contract")["artifacts"]
    text_data = safe_load(os.path.join(v2_root, "v21_autonomous", "text_v21", "cfsd_v21_clean_text_72t.pt"))

    inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
    vck, lck = safe_load(s3_art["vae_path"]), safe_load(s3_art["lat_path"])
    lt, lc = int(vck["latent_tokens"]), int(vck["latent_ch"])
    vae = SVDSkipFisherKLVAE(inr.code_dim, lt, lc, int(vck["hidden_dim"])).to(device).eval()
    vae.load_state_dict(vck["model_state_dict"], strict=True)
    lm, ls = lck["latent_mean"].float(), lck["latent_std"].float().clamp_min(1e-5)
    sqrt_g = torch.sqrt(p2_ds["train_fisher"].float().mean(dim=0).clamp_min(0.1).to(device)).unsqueeze(1)
    with torch.no_grad():
        ch_e = ((vae.dec_lin.weight.detach().float().to(device) * sqrt_g).norm(dim=0) * ls.reshape(-1).to(device)).clamp_min(1e-6).view(lt, lc)
        ch_e = (ch_e / ch_e.mean().clamp_min(1e-8)).cpu()
    s3_space = {"vae": vae, "latent_shape": (lt, lc), "tr_mu": lck["train_mu"].float(), "tr_lv": lck["train_logvar"].float(), "va_mu": lck["val_mu"].float(), "lat_mean": lm, "lat_std": ls, "ch_energy": ch_e}

    # 1. Stage 4A Unconditional Warmup
    p4a_dir = os.path.join(v4_root, "phase4_v4", "stage4a_uncond")
    p4a_best, _, _ = train_stage4a_uncond(s3_space, cfg["phase4"], p4a_dir, device=device)

    # 2. Stage 4B Warm-Started Dual Perceiver-T5 DiT
    p4b_dir = os.path.join(v4_root, "phase4_v4", "stage4b_warm_dual")
    p4b_best, p4b_weak, _ = train_stage4b_warm_dual(s3_space, text_data, p4a_best, cfg["phase4"], p4b_dir, device=device)

    # 3. Sampler Sweep (pure_vc vs autoguidance vs interval_apg)
    bck, wck = safe_load(p4b_best, map_location=device), safe_load(p4b_weak, map_location=device)
    model = TextCondLatentDiT1D_V4(**bck["model_cfg"]).to(device).eval()
    model.load_state_dict(bck["ema_state_dict"])
    weak_m = TextCondLatentDiT1D_V4(**wck["model_cfg"]).to(device).eval()
    weak_m.load_state_dict(wck["ema_state_dict"])

    sweep = {}
    figs_dir = os.path.join(v4_root, "figures")
    for tag, kw in [
        ("v4_pure_vc_t10", dict(mode="pure_vc", taper_gamma=0.10)),
        ("v4_ag_025_t10", dict(mode="autoguidance", weak_model=weak_m, w_auto=0.25, taper_gamma=0.10)),
        ("v4_int_apg_18_t10", dict(mode="interval_apg", w_cfg=1.8, taper_gamma=0.10)),
    ]:
        zg, ms = sample_ode_v4(model, text_data["va_clip_nat"][:128], text_data["va_t5_nat"][:128], text_data["va_m_nat"][:128], s3_space, steps=60, seed=42, amp_dtype=amp_dtype, **kw)
        m, _ = _eval_3d(inr, s3_space, p2_ds, zg, ms, tag, figs_dir, n_eval=128, res=112, device=device, amp_dtype=amp_dtype)
        sweep[tag] = m

    out_j = os.path.join(v4_root, "benchmarks", "gate4_sweep.json")
    safe_json_save(sweep, out_j)
    best_tag, best_m = max(sweep.items(), key=lambda kv: kv[1]["score"])
    reg.record("gate4_dit_suite", "completed", "Gate4", metrics={"passed": True, "best_sampler": best_tag, **best_m}, artifacts={"ckpt": p4b_best, "weak_ckpt": p4b_weak, "json": out_j})
    print(f"[Gate 4 COMPLETE] Best={best_tag} | {json.dumps(best_m)}", flush=True)


if __name__ == "__main__":
    main()
~~~~

---

## 8. Local CPU Smoke Tests (`tests/test_smoke_cpu.py`)

### File: `tests/test_smoke_cpu.py`

~~~~python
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
    inr = LocalizedCanonicalINR_V4(hidden_dim=64, num_hidden=2, r_in=8, r_global=8, num_anchors=4, r_local=6)
    U_in, Us, Vs = inr.get_ortho_bases()
    assert torch.allclose(U_in.T @ U_in, torch.eye(8), atol=1e-4)
    for U, V in zip(Us, Vs):
        assert torch.allclose(U.T @ U, torch.eye(32), atol=1e-4)
        assert torch.allclose(V.T @ V, torch.eye(32), atol=1e-4)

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
~~~~

---

## 9. Thin 3-Cell Colab Runner (`notebooks/colab_runner.ipynb`)

### File: `notebooks/colab_runner.ipynb`

~~~~json
{
  "nbformat": 4,
  "nbformat_minor": 0,
  "metadata": {
    "colab": {"gpuType": "T4", "provenance": []},
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "accelerator": "GPU"
  },
  "cells": [
    {
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "outputs": [],
      "source": [
        "# CELL 1: MOUNT DRIVE & SYNC CFSD v4 CODE FROM GITHUB\n",
        "import os, subprocess, sys\n",
        "from google.colab import drive\n",
        "if not os.path.exists('/content/drive/MyDrive'):\n",
        "    drive.mount('/content/drive')\n",
        "\n",
        "REPO_URL = 'https://github.com/<YOUR_USER>/cfsd-v4.git'  # <-- Replace with your GitHub repo URL\n",
        "REPO_DIR = '/content/cfsd-v4'\n",
        "DRIVE_ROOT = '/content/drive/MyDrive/3d_diffusion_backups/cfsd_production'\n",
        "\n",
        "if not os.path.exists(REPO_DIR):\n",
        "    subprocess.check_call(['git', 'clone', REPO_URL, REPO_DIR])\n",
        "else:\n",
        "    subprocess.check_call(['git', '-C', REPO_DIR, 'pull', '--ff-only'])\n",
        "\n",
        "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'trimesh', 'scikit-image', 'pyyaml', 'open-clip-torch', 'transformers', 'sentencepiece'])\n",
        "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-e', REPO_DIR, '--no-deps'])\n",
        "os.chdir(REPO_DIR)\n",
        "print('Synced commit:', subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD']).decode().strip())"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "outputs": [],
      "source": [
        "# CELL 2: RUN ONE CONTRACT-GATED STAGE AT A TIME (CHANGE GATE_MODULE BELOW)\n",
        "# Options in strict order:\n",
        "#   cfsd.gates.gate0_render_audit\n",
        "#   cfsd.gates.gate1_base_contract\n",
        "#   cfsd.gates.gate2_pilot\n",
        "#   cfsd.gates.gate3_vae_contract\n",
        "#   cfsd.gates.gate4_dit_suite\n",
        "GATE_MODULE = 'cfsd.gates.gate0_render_audit'\n",
        "!python -m {GATE_MODULE} --drive_root {DRIVE_ROOT}"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "outputs": [],
      "source": [
        "# CELL 3: INSPECT LATEST GATE JSON REPORT & SHADED MESH FIGURE\n",
        "import glob, json\n",
        "from IPython.display import Image, display\n",
        "v4_root = f'{DRIVE_ROOT}/cfsd_shapenetsdf_v4'\n",
        "for jp in sorted(glob.glob(f'{v4_root}/benchmarks/*.json')):\n",
        "    print('===', os.path.basename(jp), '===')\n",
        "    print(json.dumps(json.load(open(jp)), indent=2))\n",
        "for fp in sorted(glob.glob(f'{v4_root}/figures/*.png'))[-2:]:\n",
        "    print('Showing:', fp)\n",
        "    display(Image(filename=fp))"
      ]
    }
  ]
}
~~~~