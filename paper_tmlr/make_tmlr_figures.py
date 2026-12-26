"""Generate clean, sober TMLR/3DV publication figures (zero Lean 4, zero Composite Score, zero diary labels)."""
import os
import shutil
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PAPER_DIR = os.path.dirname(os.path.abspath(__file__))
ORIG_FIG_DIR = os.path.join(os.path.dirname(PAPER_DIR), "paper", "figures")
FIG_DIR = os.path.join(PAPER_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_BLUE = "#1f5aa6"
C_TEAL = "#1b9e77"
C_ORANGE = "#d95f02"
C_PURPLE = "#7570b3"
C_RED = "#b83227"
C_GRAY = "#5c6670"
C_GOLD = "#c79200"


def copy_galleries():
    names = [
        "gate0_v3_collapse.jpg", "gate1_pass.png", "gate2_svd_floor.png",
        "gate3_visual_ceiling.png", "gate3_noisy15.png",
        "gate4_pure_vc.png", "gate4_reflow2_nfe4.png",
        "gate4_spatial_edit.png", "gate4_spectral_edit.png",
        "gate4_hero48.png", "gate5_airplane.png", "gate5_table.png",
    ]
    for fn in names:
        src = os.path.join(ORIG_FIG_DIR, fn)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(FIG_DIR, fn))
    print(f"Copied {len(names)} galleries into {FIG_DIR}")


def make_compression_sidebyside():
    im_g = Image.open(os.path.join(FIG_DIR, "gate0_v3_collapse.jpg")).convert("RGB")
    im_l = Image.open(os.path.join(FIG_DIR, "gate3_visual_ceiling.png")).convert("RGB")
    w1, h1 = im_g.size
    w2, h2 = im_l.size
    im_g = im_g.crop((0, int(0.032 * h1), w1, h1))
    im_l = im_l.crop((0, int(0.030 * h2), w2, h2))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.6))
    ax1.imshow(im_g); ax1.axis("off")
    ax1.set_title("(a) Global Dense Baseline (7,441-D) $\\rightarrow$ 512-D VAE\nUnseen N=16 F@1% = 50.7%, IoU = 63.6%", fontsize=9.0, fontweight="bold", color=C_RED, pad=6)
    ax2.imshow(im_l); ax2.axis("off")
    ax2.set_title("(b) Localized Weight-Atoms (1,792-D) $\\rightarrow$ 512-D VAE\nUnseen N=16 F@1% = 85.6%, IoU = 87.8%, 1-Comp = 81.2%", fontsize=9.0, fontweight="bold", color=C_BLUE, pad=6)
    plt.subplots_adjust(wspace=0.07)
    fig.savefig(os.path.join(FIG_DIR, "fig_compression_collapse.png"), dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_pipeline_tmlr():
    """Clean 3-stage schematic with zero Lean 4 or project-diary boxes."""
    fig, ax = plt.subplots(figsize=(12.8, 3.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 26)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, tc):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.0", facecolor=fc, edgecolor=ec, linewidth=1.5)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.5, title, ha="center", va="top", fontsize=8.8, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + (h - 3.6) / 2, body, ha="center", va="center", fontsize=7.3, color="#222222", linespacing=1.40)

    def arrow(x1, y1, x2, y2, lbl):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.34", color="#333333", lw=1.4))
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.9, lbl, ha="center", va="bottom", fontsize=7.5, color="#222222")

    box(1.0, 2.0, 29.5, 22.0,
        "Stage 1: Localized Weight-Atom Frame",
        "Frozen 3-layer INR ($D{=}384$, $\\omega \\leq 11.5$)\n"
        "QR frames $(U_l, V_l)$ + $M{=}8$ Gaussian anchors $g_m(x)$\n"
        "Orthonormal atom bases $(Q_{\\mathrm{glob}}, Q_{\\mathrm{loc}})$:\n"
        "$\\Delta W_l(x;\\alpha) = \\Delta W_{l,0}(\\alpha^{(0)}) + \\sum_m g_m(x)\\Delta W_{l,m}(\\alpha^{(m)})$\n"
        "Linear in $\\alpha \\in \\mathbb{R}^{1792}$ (or $\\mathbb{R}^{512}$ zero-VAE); block iso.\n"
        "Phase 2 MAP fit + FP32 diagonal Gauss-Newton $\\tilde{F}_i$",
        "#eef4fc", C_BLUE, C_BLUE)

    box(35.2, 2.0, 29.2, 22.0,
        "Stage 2: Sensitivity-Weighted Skip VAE",
        "Dataset-averaged diagonal scaling $D_F = \\mathrm{diag}(\\bar{f}^{1/2})$\n"
        "Whitening sweep $p \\in \\{0.00, 0.50, 1.00\\}$ SVD skip:\n"
        "$W_{\\mathrm{enc}} = S^{-p}V_d^\\top D_F,\\;\\; W_{\\mathrm{dec}} = D_F^{-1}V_d S^p$\n"
        "Optional (compare vs. Direct-WA-512, zero VAE)\n"
        "Thin-slab 3D SDF distillation (EMA grad balancing)\n"
        "Energy-ordered latent $z \\in \\mathbb{R}^{16\\times 32}$ ($E_0 \\geq \\cdots \\geq E_{15}$)",
        "#edf8f4", C_TEAL, C_TEAL)

    box(69.8, 2.0, 29.2, 22.0,
        "Stage 3: Spectral Flow DiT & Reflow-2",
        "12-layer 1D DiT ($16{\\times}32$ ordered tokens, $H{=}384/512$)\n"
        "Std-weighted Smooth-L1 Flow ($w \\propto \\sigma^{0.35}$, $\\beta{=}1.5$)\n"
        "Heun ODE solver (30 steps, 59 NFE, 21\u201334 ms lat.)\n"
        "Exact-paired 2-Rectified Flow distillation (16k pairs):\n"
        "2\u20134 steps (0.73\u20132.28 ms lat.; 164\u2013168 ms E2E MC)\n"
        "Zero-shot Anchor Swap & Soft-Release Editing",
        "#fdf3eb", C_ORANGE, C_ORANGE)

    arrow(31.1, 13.0, 34.6, 13.0, "$\\alpha,\\tilde{F}$")
    arrow(65.0, 13.0, 69.2, 13.0, "$z\\in\\mathbb{R}^{512}$")

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_pipeline_tmlr.{ext}"))
    plt.close(fig)


def make_svd_and_energy_tmlr():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8))
    ks = [64, 128, 256, 384, 512]
    ax1.plot(ks, [54.1, 64.4, 76.6, 84.3, 89.38], "-o", color=C_TEAL, lw=2.0, ms=5.2, label="Weight-Atoms 1,024-D (512-D: 89.4%)")
    ax1.plot(ks, [52.54, 62.36, 73.93, 80.80, 85.61], "-s", color=C_PURPLE, lw=2.0, ms=5.2, label="Weight-Atoms 1,280-D (512-D: 85.6%)")
    ax1.plot(ks, [48.72, 57.43, 68.08, 74.66, 79.37], "-D", color=C_BLUE, lw=2.2, ms=5.8, label="Weight-Atoms 1,792-D (512-D: 79.4%)")
    ax1.scatter([512], [71.10], color=C_GOLD, marker="^", s=68, zorder=5, label="Compact Localized Dense 2,897-D (71.1%)")
    ax1.scatter([512], [62.73], color=C_ORANGE, marker="v", s=68, zorder=5, label="Localized Dense 5,929-D (62.7%)")
    ax1.scatter([512], [51.30], color=C_RED, marker="X", s=82, zorder=5, label="Global Dense Baseline 7,441-D (51.3%)")

    ax1.set_xlabel("Sensitivity-Weighted SVD Subspace Rank $k$")
    ax1.set_ylabel("Unseen Validation Variance Explained (%)")
    ax1.set_title("(a) Zero-VAE Sensitivity-Weighted SVD Variance")
    ax1.set_xticks(ks)
    ax1.set_xlim(42, 540); ax1.set_ylim(44, 102)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.0)

    toks = np.arange(16)
    energy = [1.0, 0.5068, 0.4131, 0.3603, 0.3238, 0.2962, 0.2732, 0.254,
              0.2377, 0.2236, 0.2113, 0.2, 0.19, 0.181, 0.1726, 0.1647]
    colors = [C_BLUE if t < 4 else C_TEAL for t in toks]
    ax2.bar(toks, energy, color=colors, edgecolor="#222222", linewidth=0.5, width=0.72, alpha=0.9)
    ax2.plot(toks, energy, "-o", color="#111111", lw=1.3, ms=3.5)
    ax2.axvspan(-0.5, 3.5, color=C_BLUE, alpha=0.09, label="Coarse Tokens $[0:4]$ (locked in spectral editing)")
    ax2.axvspan(3.5, 15.5, color=C_TEAL, alpha=0.07, label="Mid/Fine Tokens $[4:16]$ (soft-released / tapered)")
    ax2.set_xlabel("Ordered Spectral Token Index $j \\in \\{0, \\dots, 15\\}$ ($32$ ch/token)")
    ax2.set_ylabel("Normalized 3D Functional Energy $E_j / E_{\\max}$")
    ax2.set_title("(b) Trained VAE Token Energy Spectrum")
    ax2.set_xticks(toks); ax2.set_ylim(0, 1.12)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.4)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_svd_and_energy_tmlr.{ext}"))
    plt.close(fig)


def make_ablation_and_lora_tmlr():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9))

    ax1.axhline(70.0, color=C_TEAL, linestyle="--", lw=1.1, alpha=0.8)
    ax1.text(68.7, 71.2, "Stability threshold (70%)", fontsize=7.4, color=C_TEAL)

    fails = [
        (75.38, 56.2, "High-$\\omega$ ($\\leq 16$)", (-16, -13), C_GRAY),
        (75.75, 37.5, "Isotropic noise", (5, -4), C_RED),
        (69.34, 37.5, "Diagonal-only", (5, 3), C_RED),
        (76.19, 62.5, "Softmax routing", (-32, 6), C_ORANGE),
        (82.45, 56.2, "0.71 Sine-skip", (-34, -12), C_ORANGE),
        (80.82, 62.5, "4L 0.35-skip", (-4, 7), C_ORANGE),
        (80.33, 43.8, "4L non-res ($\\prod\\sigma{=}71$)", (-42, -12), C_RED),
    ]
    for fx, fy, lbl, off, col in fails:
        ax1.scatter([fx], [fy], color=col, marker="x", s=55, lw=1.8, zorder=4)
        ax1.annotate(lbl, (fx, fy), xytext=off, textcoords="offset points", fontsize=7.1, color=col)

    prog_x = [78.58, 78.90, 80.38, 82.80]
    prog_y = [81.2, 75.0, 75.0, 75.0]
    prog_lbl = ["Loc. Dense\n5,929-D", "Weight-Atoms\n1,024-D", "WA\n1,280-D", "WA\n1,792-D*"]
    ax1.plot(prog_x, prog_y, "-o", color=C_BLUE, lw=2.0, ms=6.2, zorder=5)
    offs = [(-18, 7), (0, -36), (-4, 8), (6, 8)]
    for x, y, l, off in zip(prog_x, prog_y, prog_lbl, offs):
        ax1.annotate(l, (x, y), xytext=off, textcoords="offset points", ha="center", fontsize=7.1, color=C_BLUE, fontweight="bold")
    ax1.scatter([82.80], [75.0], color=C_BLUE, edgecolor="#111111", s=90, zorder=6)

    ax1.set_xlabel("Unseen N=16 Clean F@1% (8k-pt Parity; *89.8% at 16k)")
    ax1.set_ylabel("+15% Code-Noise Single-Component (%)")
    ax1.set_title("(a) Design-Space Ablation Trajectory")
    ax1.set_xlim(68.2, 85.4); ax1.set_ylim(30, 91)

    arms = ["Weight-Atoms\n(Pretrained Loc.)", "mLoRA-Asym\n(r=1, Unloc.)", "Unconstrained\nLoRA (r=1)", "Asym-Masked\nLoRA (r=1)"]
    sdf_l1 = [4.68, 9.76, 9.18, 9.18]
    mid_eik = [0.1711, 0.4845, 0.5649, 0.5719]
    x = np.arange(len(arms)); w = 0.36
    ax2_r = ax2.twinx(); ax2_r.spines["top"].set_visible(False)
    b1 = ax2.bar(x - w / 2, sdf_l1, width=w, color=C_BLUE, edgecolor="#222222", lw=0.6, label="Surface SDF L1 ($\\times 10^{-3}$, $\\downarrow$)")
    b2 = ax2_r.bar(x + w / 2, mid_eik, width=w, color=C_ORANGE, edgecolor="#222222", lw=0.6, label="Linear Midpoint EikMAE ($\\downarrow$)")
    for bar, v in zip(b1, sdf_l1):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.22, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_BLUE)
    for bar, v in zip(b2, mid_eik):
        ax2_r.text(bar.get_x() + bar.get_width() / 2, v + 0.014, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_ORANGE)
    ax2.set_xticks(x); ax2.set_xticklabels(arms, fontsize=7.6)
    ax2.set_ylabel("Surface SDF L1 ($\\times 10^{-3}$)", color=C_BLUE)
    ax2_r.set_ylabel("Midpoint Eikonal MAE", color=C_ORANGE)
    ax2.set_ylim(0, 12.2); ax2_r.set_ylim(0, 0.72); ax2_r.grid(False)
    ax2.set_title("(b) Exploratory Frozen-Base LoRA Comparison (N=16)")
    ax2.legend([b1, b2], [b1.get_label(), b2.get_label()], loc="upper left", frameon=True, framealpha=0.92, fontsize=7.3)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_ablation_and_lora_tmlr.{ext}"))
    plt.close(fig)


def make_reflow2_standard_tmlr():
    """Speed vs. Standard Metrics ONLY (zero opaque Composite Quality Score!)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.65))

    rf_ms = [2.22, 4.90, 10.39, 21.42]
    rf_1c = [61.72, 63.28, 60.16, 63.28]
    rf_nna = [51.17, 51.95, 53.12, 53.91]
    rf_jsd = [0.0277, 0.0278, 0.0274, 0.0273]
    rf_lbl = ["NFE=2", "NFE=4", "NFE=8", "NFE=16"]

    t_ms = [78.11, 126.18, 152.53, 157.32]
    t_1c = [58.59, 51.56, 47.66, 57.03]
    t_nna = [48.44, 47.66, 48.05, 48.44]
    t_jsd = [0.0249, 0.0250, 0.0247, 0.0250]

    # Panel (a): 1-Comp% and 1-NNA% vs Latent Latency (N=128, 112^3 MC)
    ax1.plot(rf_ms, rf_1c, "-s", color=C_TEAL, lw=2.1, ms=5.8, label="Reflow-2 Single-Comp % ($\\uparrow$)")
    ax1.plot(rf_ms, rf_nna, "--^", color=C_PURPLE, lw=1.9, ms=5.8, label="Reflow-2 CD 1-NNA % ($\\rightarrow 50\\%$)")
    ax1.scatter(t_ms, t_1c, color=C_TEAL, marker="s", facecolors="none", s=68, lw=1.6, label="60-Step Samplers 1-Comp %")
    ax1.scatter(t_ms, t_nna, color=C_PURPLE, marker="^", facecolors="none", s=68, lw=1.6, label="60-Step Samplers 1-NNA %")
    ax1.axhline(50.0, color="#444444", linestyle=":", lw=1.1)
    ax1.text(2.1, 47.6, "Ideal 1-NNA (50%)", fontsize=7.3, color="#444444")
    for x, y, l, dy in zip(rf_ms, rf_1c, rf_lbl, [7, 7, -14, 7]):
        ax1.annotate(l, (x, y), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7.0, color=C_TEAL)
    ax1.set_xscale("log")
    ax1.set_xlabel("Latent Generation Latency (ms/shape, DiT+VAE only)")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) Watertightness & Distribution Parity (N=128, $112^3$)")
    ax1.set_xlim(1.5, 280); ax1.set_ylim(36, 70)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.1)

    # Panel (b): Honest Voxel JSD_28 vs Latent Latency Trade-Off (shows Reflow-2 JSD drift transparently!)
    ax2.plot(rf_ms, [j * 100 for j in rf_jsd], "-o", color=C_BLUE, lw=2.1, ms=5.8, label="2-Rectified Flow (NFE=2..16)")
    ax2.scatter(t_ms, [j * 100 for j in t_jsd], color=C_ORANGE, marker="D", s=65, zorder=5, label="60-Step Heun Samplers")
    for x, y, l, dy in zip(rf_ms, [j * 100 for j in rf_jsd], rf_lbl, [7, 7, -14, -14]):
        ax2.annotate(l, (x, y), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7.1, color=C_BLUE)
    ax2.annotate("Pure $v_c$ (60st)", (t_ms[0], t_jsd[0] * 100), xytext=(-10, 8), textcoords="offset points", ha="center", fontsize=7.1, color=C_ORANGE)
    ax2.set_xscale("log")
    ax2.set_xlabel("Latent Generation Latency (ms/shape, DiT+VAE only)")
    ax2.set_ylabel("Voxel $\\mathrm{JSD}_{28}$ ($\\times 10^{-2}$, $\\downarrow$)")
    ax2.set_title("(b) Spatial Occupancy JSD Trade-Off (N=128, $112^3$)")
    ax2.set_xlim(1.5, 280); ax2.set_ylim(2.2, 3.1)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.3)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_reflow2_standard_tmlr.{ext}"))
    plt.close(fig)


if __name__ == "__main__":
    copy_galleries()
    make_compression_sidebyside()
    make_pipeline_tmlr()
    make_svd_and_energy_tmlr()
    make_ablation_and_lora_tmlr()
    make_reflow2_standard_tmlr()
    print("TMLR_FIGURES_OK")
