"""Generate camera-ready publication figures and curate shaded galleries for the CFSD v4 LaTeX paper."""
import os
import shutil
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

PAPER_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(PAPER_DIR, "figures")
SCRATCH_DIR = r"C:\Users\janss\.gemini\antigravity\brain\39ece6c4-5526-4904-bf52-64e57a58b610\scratch"
GATE0_IMG = r"C:\Users\janss\.gemini\antigravity\brain\39ece6c4-5526-4904-bf52-64e57a58b610\.user_uploaded\media_1796742344745_88c54ada.jpg"
os.makedirs(FIG_DIR, exist_ok=True)

# Clean CVPR/NeurIPS publication typography
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Colorblind-safe academic palette
C_BLUE = "#1f5aa6"
C_TEAL = "#1b9e77"
C_ORANGE = "#d95f02"
C_PURPLE = "#7570b3"
C_RED = "#c0392b"
C_GRAY = "#5c6670"
C_GOLD = "#d4a017"


def curate_galleries():
    mapping = {
        "gate1_pass.png": os.path.join(SCRATCH_DIR, "gate1_6091f7a.png"),
        "gate2_svd_floor.png": os.path.join(SCRATCH_DIR, "gate2_4394aa8.png"),
        "gate3_visual_ceiling.png": os.path.join(SCRATCH_DIR, "gate3_stage3_visual_ceiling.png"),
        "gate3_noisy15.png": os.path.join(SCRATCH_DIR, "gate3_noisy15_gallery.png"),
        "gate4_pure_vc.png": os.path.join(SCRATCH_DIR, "gallery_v4_pure_vc_t10.png"),
        "gate4_reflow2_nfe4.png": os.path.join(SCRATCH_DIR, "gallery_reflow2_nfe4.png"),
        "gate4_spatial_edit.png": os.path.join(SCRATCH_DIR, "gallery_spatial_anchor_edit.png"),
        "gate4_spectral_edit.png": os.path.join(SCRATCH_DIR, "gallery_spectral_soft_release_edit.png"),
        "gate4_hero48.png": os.path.join(SCRATCH_DIR, "gallery_hero48_archetypes.png"),
        "gate5_airplane.png": os.path.join(SCRATCH_DIR, "multicat_airplane.png"),
        "gate5_table.png": os.path.join(SCRATCH_DIR, "multicat_table.png"),
        "gate0_v3_collapse.jpg": GATE0_IMG,
    }
    for dst_name, src in mapping.items():
        if not os.path.exists(src):
            raise FileNotFoundError(f"Missing source gallery: {src}")
        shutil.copyfile(src, os.path.join(FIG_DIR, dst_name))
    print(f"Curated {len(mapping)} shaded mesh galleries into {FIG_DIR}")


def make_v3_vs_v4_composite():
    """Create side-by-side visual comparison of Gate 0 (v3 S3 = 50.7%) vs Gate 3 (v4 S3 = 85.6%)."""
    im_v3 = Image.open(os.path.join(FIG_DIR, "gate0_v3_collapse.jpg")).convert("RGB")
    im_v4 = Image.open(os.path.join(FIG_DIR, "gate3_visual_ceiling.png")).convert("RGB")
    # Crop out the matplotlib suptitles slightly from the top for a cleaner unified paper figure
    w3, h3 = im_v3.size
    w4, h4 = im_v4.size
    im_v3 = im_v3.crop((0, int(0.032 * h3), w3, h3))
    im_v4 = im_v4.crop((0, int(0.030 * h4), w4, h4))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.8))
    ax1.imshow(im_v3)
    ax1.axis("off")
    ax1.set_title("(a) CFSD v3 Global Dense (7,441-D) $\\rightarrow$ Stage 3 VAE\nUnseen F@1% = 50.7%, IoU = 63.6% (melting legs, holes)", fontsize=9.0, fontweight="bold", color=C_RED, pad=6)
    ax2.imshow(im_v4)
    ax2.axis("off")
    ax2.set_title("(b) CFSD v4 Weight-Atoms (1,792-D) $\\rightarrow$ Stage 3 VAE\nUnseen F@1% = 85.6% (+34.9 pts), IoU = 87.8%, 1-Comp = 81.2%", fontsize=9.0, fontweight="bold", color=C_BLUE, pad=6)
    plt.subplots_adjust(wspace=0.08)
    out_p = os.path.join(FIG_DIR, "fig_v3_vs_v4_sidebyside.png")
    fig.savefig(out_p, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_p)


def make_pipeline_overview():
    """Clean architectural schematic of CFSD v4's 3 Pillars + Lean 4 Verification + Gate 0-5 Locks."""
    fig, ax = plt.subplots(figsize=(13.2, 4.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c="#111111", bfs=7.6):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.1", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=9.0, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + (h - 3.6) / 2, body, ha="center", va="center", fontsize=bfs, color="#222222", linespacing=1.38)

    def arrow(x1, y1, x2, y2, lbl=None, dy=1.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", color="#333333", lw=1.5))
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, lbl, ha="center", va="bottom", fontsize=7.6, color="#222222")

    # Pillar 1
    box(1.0, 14.5, 29.5, 22.0,
        "Pillar 1: Canonical Weight-Atom Frame",
        "Frozen INR ($D{=}384$, 3 layers, smooth $\\omega$)\n"
        "QR frames $(U_l,V_l)$ + $M{=}8$ Gaussian anchors $g_m(x)$\n"
        "Orthonormal atoms $(Q_{\\mathrm{glob}}, Q_{\\mathrm{loc}})$:\n"
        "$\\Delta W_l(x;\\alpha)=U_{l,0}\\sum_k \\alpha_k^{(0)}B_{l,k}^{(0)}V_{l,0}^\\top + \\sum_m g_m\\Delta W_{l,m}$\n"
        "Exact isometry: $\\|\\Delta W(\\alpha)-\\Delta W(\\beta)\\|_F = \\|\\alpha-\\beta\\|_2$\n"
        "$\\alpha \\in \\mathbb{R}^{1792}$ + FP32 Rademacher Fisher $\\tilde{F}_i$",
        "#eef4fc", C_BLUE, C_BLUE, bfs=7.3)

    # Pillar 2
    box(35.0, 14.5, 29.0, 22.0,
        "Pillar 2: Fisher-Riemannian Spectral VAE",
        "Semi-whitened ($p{=}0.50$) Fisher-SVD skip:\n"
        "$W_{\\mathrm{enc}}=S^{-p}V_d^\\top D_F,\\;\\; W_{\\mathrm{dec}}=D_F^{-1}V_d S^p$\n"
        "Exact Fisher projector $P_F = D_F^{-1}V_d V_d^\\top D_F$\n"
        "Thin-slab 3D SDF distillation (EMA grad-bal.)\n"
        "+ VA-VAE CLIP alignment on coarse tokens\n"
        "Ordered latent $z \\in \\mathbb{R}^{16\\times 32}$ ($E_0 \\geq \\cdots \\geq E_{15}$)",
        "#edf8f4", C_TEAL, C_TEAL, bfs=7.3)

    # Pillar 3
    box(70.0, 14.5, 29.0, 22.0,
        "Pillar 3: Spectral Flow DiT & Reflow-2",
        "10-layer 1D DiT ($16{\\times}32$ ordered tokens)\n"
        "Stage 4A Uncond $\\rightarrow$ 4B Warm Dual:\n"
        "OpenCLIP (adaLN-Zero) + 8-Query Perceiver-T5\n"
        "Energy-weighted Rectified Flow + Heun ODE\n"
        "2-Rectified Flow: 2\u20134 steps (2.2\u20134.9 ms/shape)\n"
        "Zero-shot Anchor Swap & Soft-Release Editing",
        "#fdf3eb", C_ORANGE, C_ORANGE, bfs=7.3)

    arrow(31.2, 25.5, 34.4, 25.5, "$\\alpha,\\tilde{F}$", dy=0.8)
    arrow(64.6, 25.5, 69.3, 25.5, "$z\\in\\mathbb{R}^{512}$", dy=0.8)

    # Bottom bar: Lean 4 + Contract Gates
    box(1.0, 1.2, 47.0, 10.2,
        "Machine-Checked Formal Verification (Lean 4, Zero sorrys)",
        "Thm 1: Frobenius Isometry & Injectivity   |   Thm 2: Exact Convexity vs. LoRA Defect\n"
        "Thm 3: Fisher-SVD $p$-Invariance & Optimality   |   Thm 4: Locality   |   Thm 5: APG",
        "#f5f2fa", C_PURPLE, C_PURPLE, bfs=7.3)

    box(52.0, 1.2, 47.0, 10.2,
        "Zero-Backtrack Contract-Gated Protocol (Gates 0\u20135)",
        "G0: Shaded Yardstick $\\rightarrow$ G1: Noise/Leak/MidEik $\\rightarrow$ G2: Zero-VAE SVD (80.8%)\n"
        "G3: Stage 3 (85.6% F@1%, 87.8% IoU) $\\rightarrow$ G4: N=256, RF2, 4-Arm $\\rightarrow$ G5: Planes & Tables",
        "#f4f5f6", C_GRAY, "#222222", bfs=7.3)

    for cx in (15.8, 50.0, 84.2):
        ax.plot([cx, cx], [11.9, 13.9], linestyle=":", color="#666666", lw=1.3)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_pipeline_overview.{ext}"))
    plt.close(fig)
    print("Saved fig_pipeline_overview.{pdf,png}")


def make_svd_and_energy_fig():
    """Panel (a): Multi-rank Fisher-SVD variance across architectures. Panel (b): 16-token spectral energy decay."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.85))

    # Panel (a): Compression vs. Unseen 512-D Fisher-SVD Variance + Multi-rank curves
    ks = [64, 128, 256, 384, 512]
    v_wa1024 = [54.1, 64.4, 76.6, 84.3, 89.38]   # Try 10
    v_wa1280 = [52.54, 62.36, 73.93, 80.80, 85.61] # Try 22
    v_wa1792 = [48.72, 57.43, 68.08, 74.66, 79.37] # Try 28 (Final Gate 2 PASS)
    ax1.plot(ks, v_wa1024, "-o", color=C_TEAL, lw=2.0, ms=5.5, label="v4 Weight-Atoms 1,024-D (Try 10: 89.4%)")
    ax1.plot(ks, v_wa1280, "-s", color=C_PURPLE, lw=2.0, ms=5.5, label="v4 Weight-Atoms 1,280-D (Try 22: 85.6%)")
    ax1.plot(ks, v_wa1792, "-D", color=C_BLUE, lw=2.3, ms=6.0, label="v4 Weight-Atoms 1,792-D (Final: 79.4%)")

    # Single 512-D points for older baselines & dense ablations
    ax1.scatter([512], [71.10], color=C_GOLD, marker="^", s=70, zorder=5, label="v4 Compact Dense 2,897-D (Try 6: 71.1%)")
    ax1.scatter([512], [62.73], color=C_ORANGE, marker="v", s=70, zorder=5, label="v4 Local Dense 5,929-D (Try 5: 62.7%)")
    ax1.scatter([512], [51.30], color=C_RED, marker="X", s=85, zorder=5, label="v3 Global Dense 7,441-D (Baseline: 51.3%)")

    ax1.axhline(72.0, color="#333333", linestyle="--", lw=1.2, alpha=0.8)
    ax1.text(285, 72.8, "Gate 2 Contract ($\\geq 72\\%$)", fontsize=7.8, color="#333333")
    ax1.set_xlabel("Fisher-SVD Subspace Rank $k$")
    ax1.set_ylabel("Unseen Val Variance Explained (%)")
    ax1.set_title("(a) Zero-VAE Fisher-SVD Variance Spectrum")
    ax1.set_xticks(ks)
    ax1.set_xlim(42, 540)
    ax1.set_ylim(44, 102)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.1)

    # Panel (b): Stage 3 16-token Spectral Energy Decay
    toks = np.arange(16)
    energy = [1.0, 0.5068, 0.4131, 0.3603, 0.3238, 0.2962, 0.2732, 0.254,
              0.2377, 0.2236, 0.2113, 0.2, 0.19, 0.181, 0.1726, 0.1647]
    colors = [C_BLUE if t < 4 else C_TEAL for t in toks]
    ax2.bar(toks, energy, color=colors, edgecolor="#222222", linewidth=0.5, width=0.72, alpha=0.9)
    ax2.plot(toks, energy, "-o", color="#111111", lw=1.3, ms=3.5)
    ax2.axvspan(-0.5, 3.5, color=C_BLUE, alpha=0.09, label="Coarse Silhouette Tokens $[0:4]$ (CLIP-aligned & locked in editing)")
    ax2.axvspan(3.5, 15.5, color=C_TEAL, alpha=0.07, label="Mid/Fine Detail Tokens $[4:16]$ (soft-released parts & taper)")
    ax2.set_xlabel("Spectral Latent Token Index $j \\in \\{0, \\dots, 15\\}$ ($32$ ch/token)")
    ax2.set_ylabel("Normalized 3D Functional Energy $E_j / E_{\\max}$")
    ax2.set_title("(b) Stage 3 Strictly Monotonic Spectral Energy Ordering")
    ax2.set_xticks(toks)
    ax2.set_ylim(0, 1.12)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_svd_and_spectral_energy.{ext}"))
    plt.close(fig)
    print("Saved fig_svd_and_spectral_energy.{pdf,png}")


def make_ablation_and_gauge_fig():
    """Panel (a): 28-Iteration Pareto Trajectory (8k parity). Panel (b): 4-Arm Gauge-Freedom Proof."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.95))

    # Panel (a): Unseen16 F@1% (8k parity for uniform comparison across Tries 1-27) vs +15% Noise 1-Comp%
    # Pass region
    ax1.axhspan(70.0, 92.0, color=C_TEAL, alpha=0.09)
    ax1.axhline(70.0, color=C_TEAL, linestyle="--", lw=1.2)
    ax1.text(68.7, 71.3, "Gate 1 Pass ($\\geq 70\\%$)", fontsize=7.6, color=C_TEAL, fontweight="bold")

    # Failure clusters
    fails = [
        (75.38, 56.2, "T1: $\\omega{=}16$", (-12, -13), C_GRAY),
        (75.75, 37.5, "T2: IsoNoise", (5, -4), C_RED),
        (69.34, 37.5, "T7: svd_diag", (5, 3), C_RED),
        (76.19, 62.5, "T14: Softmax", (-28, 6), C_ORANGE),
        (82.45, 56.2, "T15: 0.71-Skip", (-34, -12), C_ORANGE),
        (80.82, 62.5, "T17: 4L-Skip", (-4, 7), C_ORANGE),
        (80.33, 43.8, "T18: 4L-Lip71", (-28, -11), C_RED),
    ]
    for fx, fy, lbl, off, col in fails:
        ax1.scatter([fx], [fy], color=col, marker="x", s=55, lw=1.8, zorder=4)
        ax1.annotate(lbl, (fx, fy), xytext=off, textcoords="offset points", fontsize=7.2, color=col)

    # Passing / frontier progression (8k parity, 4 clean distinct architectural milestones)
    prog_x = [78.58, 78.90, 80.38, 82.80]
    prog_y = [81.2, 75.0, 75.0, 75.0]
    prog_lbl = ["T5 Dense\n5,929-D", "T10/11 WA\n1,024-D", "T22 WA\n1,280-D", "T27 Final\n1,792-D*"]
    ax1.plot(prog_x, prog_y, "-o", color=C_BLUE, lw=2.1, ms=6.5, zorder=5, label="Gate 1 Passing Scaling Frontier")
    offs = [(-18, 7), (0, -37), (0, 8), (0, 8)]
    for x, y, l, off in zip(prog_x, prog_y, prog_lbl, offs):
        ax1.annotate(l, (x, y), xytext=off, textcoords="offset points", ha="center", fontsize=7.3, color=C_BLUE, fontweight="bold")
    ax1.scatter([82.80], [75.0], color=C_BLUE, edgecolor="#111111", s=95, zorder=6)

    ax1.set_xlabel("Unseen 16-Chair Clean F@1% (8k-pt Parity; *89.8% at 16k)")
    ax1.set_ylabel("+15% Code-Noise Single-Component (%)")
    ax1.set_title("(a) 28-Iteration Ablation & Scaling Trajectory")
    ax1.set_xlim(68.2, 85.2)
    ax1.set_ylim(30, 91)

    # Panel (b): 4-Arm Parameter-Matched Gauge-Freedom Proof
    arms = ["CFSD\nWeight-Atoms\n(Ours)", "mLoRA-Asym\n(CVPR 2026)", "Unconstrained\nLoRA", "Asym-Masked\nLoRA"]
    sdf_l1_e3 = [4.68, 9.76, 9.18, 9.18]
    mid_eik = [0.1711, 0.4845, 0.5649, 0.5719]
    x = np.arange(len(arms))
    w = 0.36

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    b1 = ax2.bar(x - w / 2, sdf_l1_e3, width=w, color=C_BLUE, edgecolor="#222222", lw=0.6, label="Surface SDF L1 ($\\times 10^{-3}$, $\\downarrow$)")
    b2 = ax2_r.bar(x + w / 2, mid_eik, width=w, color=C_ORANGE, edgecolor="#222222", lw=0.6, label="Linear Midpoint EikMAE ($\\downarrow$)")

    for bar, v in zip(b1, sdf_l1_e3):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_BLUE)
    for bar, v in zip(b2, mid_eik):
        ax2_r.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_ORANGE)

    ax2.set_xticks(x)
    ax2.set_xticklabels(arms, fontsize=8.0)
    ax2.set_ylabel("Surface SDF L1 ($\\times 10^{-3}$)", color=C_BLUE)
    ax2_r.set_ylabel("Midpoint Eikonal MAE", color=C_ORANGE)
    ax2.set_ylim(0, 12.2)
    ax2_r.set_ylim(0, 0.72)
    ax2_r.grid(False)
    ax2.set_title("(b) 4-Arm Gauge-Freedom Proof (16 Unseen Chairs)")
    lines = [b1, b2]
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_ablation_and_gauge.{ext}"))
    plt.close(fig)
    print("Saved fig_ablation_and_gauge.{pdf,png}")


def make_reflow2_fig():
    """Speed vs. Quality trade-off across 60-step samplers and 2-Rectified Flow (NFE 2,4,8,16)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.65))

    # Data from Gate 4 (N=128, 112^3 MC)
    rf_ms = [2.22, 4.90, 10.39, 21.42]
    rf_score = [112.75, 116.41, 111.28, 113.39]
    rf_1c = [61.72, 63.28, 60.16, 63.28]
    rf_nna = [51.17, 51.95, 53.12, 53.91]
    rf_lbl = ["RF2\nNFE=2", "RF2\nNFE=4", "RF2\nNFE=8", "RF2\nNFE=16"]

    teach_ms = [78.11, 126.18, 152.53, 157.32]
    teach_score = [112.52, 103.41, 102.05, 111.31]
    teach_1c = [58.59, 51.56, 47.66, 57.03]
    teach_nna = [48.44, 47.66, 48.05, 48.44]
    teach_lbl = ["Pure $v_c$\n(60st)", "Int-APG\n(60st)", "Hybrid\n(60st)", "Autoguid.\n(60st)"]

    # Panel (a): Composite Score vs Latency
    ax1.plot(rf_ms, rf_score, "-o", color=C_BLUE, lw=2.2, ms=6.5, label="2-Rectified Flow (Distilled)")
    ax1.scatter(teach_ms, teach_score, color=C_ORANGE, marker="D", s=65, zorder=5, label="60-Step Heun Samplers")
    for x, y, l, dy in zip(rf_ms, rf_score, rf_lbl, [-17, 7, -18, 7]):
        ax1.annotate(l, (x, y), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7.4, color=C_BLUE, fontweight="bold")
    for x, y, l, dx, dy in zip(teach_ms, teach_score, teach_lbl, [-6, -20, 4, 2], [7, -17, -18, 7]):
        ax1.annotate(l, (x, y), xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=7.2, color=C_ORANGE)
    ax1.set_xscale("log")
    ax1.set_xlabel("Generation Latency (ms / chair, log scale)")
    ax1.set_ylabel("Composite Quality Score ($\\uparrow$)")
    ax1.set_title("(a) 2-Rectified Flow Speed vs. Composite Score")
    ax1.set_xlim(1.5, 280)
    ax1.set_ylim(98, 121)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Panel (b): 1-Comp% and 1-NNA% vs Latency
    ax2.plot(rf_ms, rf_1c, "-s", color=C_TEAL, lw=2.2, ms=6.0, label="RF2 Single-Comp % ($\\uparrow$)")
    ax2.plot(rf_ms, rf_nna, "--^", color=C_PURPLE, lw=2.0, ms=6.0, label="RF2 CD 1-NNA % ($\\rightarrow 50\\%$)")
    ax2.scatter(teach_ms, teach_1c, color=C_TEAL, marker="s", facecolors="none", s=70, lw=1.6, label="60-Step Samplers 1-Comp %")
    ax2.scatter(teach_ms, teach_nna, color=C_PURPLE, marker="^", facecolors="none", s=70, lw=1.6, label="60-Step Samplers 1-NNA %")
    ax2.axhline(50.0, color="#444444", linestyle=":", lw=1.2)
    ax2.text(2.1, 47.7, "Ideal 1-NNA (50%)", fontsize=7.5, color="#444444")
    ax2.set_xscale("log")
    ax2.set_xlabel("Generation Latency (ms / chair, log scale)")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(b) Topological Watertightness & Distribution Parity")
    ax2.set_xlim(1.5, 280)
    ax2.set_ylim(37, 68)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.4)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_reflow2_tradeoff.{ext}"))
    plt.close(fig)
    print("Saved fig_reflow2_tradeoff.{pdf,png}")


if __name__ == "__main__":
    curate_galleries()
    make_v3_vs_v4_composite()
    make_pipeline_overview()
    make_svd_and_energy_fig()
    make_ablation_and_gauge_fig()
    make_reflow2_fig()
    print("ALL_PAPER_FIGURES_GENERATED_OK")
