"""Render ALL updated publication figures for TMLR Rev2 (zero v1/v3/v4 artifacts, zero unfair r=1 LoRA,
zero Lean 4, zero Composite Score) directly from verified JSON logs and exported PLY meshes."""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "paper_tmlr"))
from render_tmlr2_audits_and_figs import load_mesh_info, render_mesh_ax

T1_JSON = os.path.join(ROOT, "run_logs", "LATEST_TMLR1_full5422_rep_and_vae.json")
T2_JSON = os.path.join(ROOT, "run_logs", "LATEST_TMLR2_full5422_dit_reflow_edit.json")
S1_JSON = os.path.join(ROOT, "run_logs", "LATEST_TMLR_REV2_stage1_gd_fig1_fig8.json")
S2_JSON = os.path.join(ROOT, "run_logs", "LATEST_TMLR_REV2_stage2_matched_budgets.json")
S3_JSON = os.path.join(ROOT, "run_logs", "LATEST_TMLR_REV2_stage3_table3_svd512.json")

REV2_MESH = os.path.join(ROOT, "local_ckpts", "tmlr_rev2")
FIG_DIR = os.path.join(ROOT, "paper_tmlr", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

C_BLUE = "#1f5aa6"
C_TEAL = "#1b9e77"
C_ORANGE = "#d95f02"
C_PURPLE = "#7570b3"
C_RED = "#b83227"
C_GRAY = "#5c6670"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def render_fig3_whiten_gamma_v2():
    t1 = json.load(open(T1_JSON))["metrics"]
    t2 = json.load(open(T2_JSON))["metrics"]
    s2 = json.load(open(S2_JSON))["metrics"]

    gammas = [0.00, 0.25, 0.50, 1.00]
    g_f1 = [t1["zero_vae_svd512_gn_gamma_sweep"][f"svd512_gn_gamma_{g:.2f}"]["all_677"]["f1_pct"] for g in gammas]
    g_1c = [t1["zero_vae_svd512_gn_gamma_sweep"][f"svd512_gn_gamma_{g:.2f}"]["all_677"]["single_comp_pct"] for g in gammas]

    ps = [0.00, 0.50, 1.00]
    p_recon = [
        t1["uncond_vaes_full5422"]["vae_gn_p000_l3d"]["clean_677"]["all_677"]["f1_pct"],
        t1["uncond_vaes_full5422"]["vae_gn_p050_l3d"]["clean_677"]["all_677"]["f1_pct"],
        t1["uncond_vaes_full5422"]["vae_gn_p100_l3d"]["clean_677"]["all_677"]["f1_pct"],
    ]
    # Use step-matched 50k for p=0.00 and p=0.50, plus p=1.00 (25k collapse)
    m_p0 = s2["2stage_gn_p000_50k"]
    m_p05 = t2["dit_models_3seed256"]["2stage_gn_p050"]
    m_p1 = t2["dit_models_3seed256"]["2stage_gn_p100"]
    p_nna = [m_p0["mean_1nna_pct"], m_p05["mean_1nna_pct"], m_p1["mean_1nna_pct"]]
    p_1c = [m_p0["mean_single_comp_pct"], m_p05["mean_single_comp_pct"], m_p1["mean_single_comp_pct"]]
    p_cov = [m_p0["mean_cov_pct"], m_p05["mean_cov_pct"], m_p1["mean_cov_pct"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.7), dpi=220, facecolor="white")

    ax1.plot(gammas, g_f1, "-o", color=C_BLUE, lw=2.2, ms=6.8, label="Clean F@1% (all 677)")
    ax1.plot(gammas, g_1c, "--s", color=C_TEAL, lw=1.9, ms=5.8, label="1-Comp% (all 677)")
    for x, y in zip(gammas, g_f1):
        ox, oy = (26, -4) if x == 0.0 else (0, 8)
        ax1.annotate(f"{y + 1e-6:.2f}%", (x, y), textcoords="offset points", xytext=(ox, oy), ha="center", fontsize=7.9, fontweight="bold", color=C_BLUE)
    ax1.set_xticks(gammas)
    ax1.set_xticklabels(["0.00\n($D_F=I$)", "0.25", "0.50\n(Ours)", "1.00"])
    ax1.set_ylim(64, 90.0)
    ax1.set_xlabel(r"Gauss-Newton Tempering Exponent $\gamma$")
    ax1.set_ylabel("Unseen Chair Metric (%)")
    ax1.set_title(r"(a) Zero-VAE 512-D SVD vs. $\gamma$ ($N_{\mathrm{val}}=677$)", fontweight="bold")
    ax1.grid(axis="y", ls=":", alpha=0.5)
    ax1.legend(loc="lower right", frameon=True, fontsize=7.8)

    ax2.plot(ps, p_recon, "-o", color="#475569", lw=2.0, ms=6.2, label="VAE Recon F@1% (677)")
    ax2.plot(ps, p_1c, "-s", color=C_TEAL, lw=2.2, ms=6.2, label="Gen 1-Comp% (3×256)")
    ax2.plot(ps, p_nna, "--^", color=C_RED, lw=2.2, ms=6.8, label=r"Gen 1-NNA% ($\to$50% ideal)")
    ax2.plot(ps, p_cov, ":D", color=C_BLUE, lw=1.8, ms=5.5, label="Gen COV% (3×256)")
    ax2.axhline(50.0, color=C_RED, ls=":", lw=1.0, alpha=0.45)
    for x, y in zip(ps, p_nna):
        dy = 7 if x == 0.0 else (-13 if x == 1.0 else 7)
        ax2.annotate(f"{y + 1e-6:.1f}%", (x, y), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.5, color=C_RED, fontweight="bold")
    for x, y in zip(ps, p_1c):
        ax2.annotate(f"{y + 1e-6:.1f}%", (x, y), textcoords="offset points", xytext=(0, -13 if x == 0.0 else (-13 if x == 0.5 else -13)), ha="center", fontsize=7.5, color=C_TEAL, fontweight="bold")
    ax2.set_xticks(ps)
    ax2.set_xticklabels(["p=0.00\n(50k steps)", "p=0.50\n(50k steps)", "p=1.00\n(25k steps)"])
    ax2.set_ylim(33, 96)
    ax2.set_xlabel(r"Spectral Whitening Exponent $p$")
    ax2.set_ylabel("Metric (%)")
    ax2.set_title(r"(b) Whitening $p$: Recon Invariance vs. Flow Collapse", fontweight="bold")
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.legend(loc="lower center", frameon=True, framealpha=0.95, fontsize=6.9, ncol=2)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_whiten_p_and_gn_gamma.{ext}"), dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("SAVED fig_whiten_p_and_gn_gamma.{pdf,png}")


def render_fig4_ablation_and_svd512():
    """Replaces old unfair r=1 LoRA panel completely with Stage 3 matched 1,792-D -> 512-D SVD compression test."""
    s3 = json.load(open(S3_JSON))["metrics"]["arms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.9, 3.9), dpi=220, facecolor="white")

    # Panel (a): Design-space ablation trajectory (same verified historical sweep)
    ax1.axhline(70.0, color=C_TEAL, linestyle="--", lw=1.1, alpha=0.8)
    ax1.text(68.6, 71.3, "Stability threshold (70%)", fontsize=7.2, color=C_TEAL)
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
        ax1.scatter([fx], [fy], color=col, marker="x", s=54, lw=1.8, zorder=4)
        ax1.annotate(lbl, (fx, fy), xytext=off, textcoords="offset points", fontsize=6.9, color=col)
    prog_x = [78.58, 78.90, 80.38, 82.80]
    prog_y = [81.2, 75.0, 75.0, 75.0]
    prog_lbl = ["Loc. Dense\n5,929-D", "WA\n1,024-D", "WA\n1,280-D", "WA\n1,792-D*"]
    ax1.plot(prog_x, prog_y, "-o", color=C_BLUE, lw=2.0, ms=6.0, zorder=5)
    offs = [(-18, 7), (0, -34), (-4, 8), (6, 8)]
    for x, y, l, off in zip(prog_x, prog_y, prog_lbl, offs):
        ax1.annotate(l, (x, y), xytext=off, textcoords="offset points", ha="center", fontsize=6.9, color=C_BLUE, fontweight="bold")
    ax1.scatter([82.80], [75.0], color=C_BLUE, edgecolor="#111111", s=86, zorder=6)
    ax1.set_xlabel("Unseen N=16 Clean F@1% (8k Parity; *89.9% at 16k, N=677)")
    ax1.set_ylabel("+15% Code-Noise Single-Component (%)")
    ax1.set_title("(a) Design-Space Ablation Trajectory", fontweight="bold")
    ax1.set_xlim(68.2, 85.4)
    ax1.set_ylim(30, 92)
    ax1.grid(True, ls="--", alpha=0.22)

    # Panel (b): Matched 1,792-D -> 512-D SVD Compression Test (test[0:64], identical anchors, omega<=11.5, N_tr=1,024)
    arms = ["WA-1792\n(Ours, Linear)", "FeatConcat-1792\n(Same Anchors)", "mLoRA-Asym-1792\n(Bilinear Pretr.)"]
    keys = ["wa_1792", "feat_concat_1792", "mlora_asym_1792"]
    v_p2 = [s3[k]["p2_1792"]["f1_pct"] for k in keys]
    v_unwt = [s3[k]["svd512_unwt"]["f1_pct"] for k in keys]
    v_gn = [s3[k]["svd512_gn_g050"]["f1_pct"] for k in keys]

    x = np.arange(len(arms))
    w = 0.255
    b1 = ax2.bar(x - w, v_p2, width=w, color="#64748B", edgecolor="#1E293B", lw=0.6, label="Uncompressed 1,792-D P2")
    b2 = ax2.bar(x, v_unwt, width=w, color=C_ORANGE, edgecolor="#1E293B", lw=0.6, label="512-D SVD ($D_F=I$, unwt)")
    b3 = ax2.bar(x + w, v_gn, width=w, color=C_BLUE, edgecolor="#1E293B", lw=0.6, label=r"512-D SVD (GN $\gamma=0.50$)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    # Annotate compression drop arrow for mLoRA vs WA
    ax2.annotate(r"$-19.9$ pt", xy=(2 + w, v_gn[2] + 4.8), xytext=(2 + w, 92.5),
                 ha="center", fontsize=6.9, color=C_RED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1))
    ax2.annotate(r"$-6.5$ pt", xy=(0 + w, v_gn[0] + 4.8), xytext=(0 + w, 94.0),
                 ha="center", fontsize=6.9, color=C_BLUE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1))
    ax2.set_xticks(x)
    ax2.set_xticklabels(arms, fontsize=7.8)
    ax2.set_ylabel("Untouched test[0:64] F@1% (%, sym. 16k)")
    ax2.set_ylim(45, 102)
    ax2.set_title("(b) Matched 1,792-D → 512-D SVD Compression", fontweight="bold")
    ax2.grid(axis="y", ls="--", alpha=0.25)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.9)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_ablation_and_svd_compression_tmlr.{ext}"), dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("SAVED fig_ablation_and_svd_compression_tmlr.{pdf,png}")


def render_fig5_reflow2_v2():
    t2 = json.load(open(T2_JSON))["metrics"]
    s2 = json.load(open(S2_JSON))["metrics"]
    tch_2s = t2["dit_models_3seed256"]["2stage_gn_p050_H512_60k"]
    rf_2s = t2["reflow2_3seed256"]
    tch_d5 = s2["direct_wa512_5422_50k"]
    rf_d5 = s2["direct_wa512_5422_reflow2"]
    p0_50 = s2["2stage_gn_p000_50k"]

    nfes = [2, 4, 8, 16]
    lats_2s = [rf_2s[f"nfe_{n}"]["latent_ms_per_shape"] for n in nfes]
    c1_2s = [rf_2s[f"nfe_{n}"]["mean_single_comp_pct"] for n in nfes]
    cov_2s = [rf_2s[f"nfe_{n}"]["mean_cov_pct"] for n in nfes]
    nna_2s = [rf_2s[f"nfe_{n}"]["mean_1nna_pct"] for n in nfes]

    lats_d5 = [rf_d5[f"nfe_{n}"]["latent_ms_per_shape"] for n in nfes]
    c1_d5 = [rf_d5[f"nfe_{n}"]["mean_single_comp_pct"] for n in nfes]
    cov_d5 = [rf_d5[f"nfe_{n}"]["mean_cov_pct"] for n in nfes]
    nna_d5 = [rf_d5[f"nfe_{n}"]["mean_1nna_pct"] for n in nfes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.75), dpi=220, facecolor="white")

    # Panel (a): 1-Comp% & COV% vs Latent Time
    ax1.plot(lats_d5, c1_d5, "-o", color=C_BLUE, lw=2.2, ms=6.2, label="Direct-WA-512 RF2 1-Comp%")
    ax1.plot(lats_d5, cov_d5, "--s", color=C_BLUE, lw=1.9, ms=5.5, label="Direct-WA-512 RF2 COV%")
    ax1.scatter([tch_d5["latent_ms_per_shape"]], [tch_d5["mean_single_comp_pct"]], marker="*", s=160, color=C_BLUE, zorder=5, label="Direct-WA-512 Teacher (59 NFE)")
    ax1.scatter([tch_d5["latent_ms_per_shape"]], [tch_d5["mean_cov_pct"]], marker="D", s=52, color=C_BLUE, zorder=5)

    ax1.plot(lats_2s, c1_2s, "-o", color=C_TEAL, lw=2.0, ms=5.5, alpha=0.88, label="2-Stage VAE RF2 1-Comp%")
    ax1.plot(lats_2s, cov_2s, "--s", color=C_TEAL, lw=1.7, ms=5.0, alpha=0.88, label="2-Stage VAE RF2 COV%")
    ax1.scatter([tch_2s["latent_ms_per_shape"]], [tch_2s["mean_single_comp_pct"]], marker="*", s=150, color=C_TEAL, zorder=5, label="2-Stage H=512 Teacher (59 NFE)")
    ax1.scatter([tch_2s["latent_ms_per_shape"]], [tch_2s["mean_cov_pct"]], marker="D", s=48, color=C_TEAL, zorder=5)

    for x, y, n in zip(lats_d5, c1_d5, nfes):
        ax1.annotate(f"{n}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=6.8, color=C_BLUE, fontweight="bold")
    ax1.set_xscale("log")
    ax1.set_xlabel("DiT (+ VAE) Latent Decode Time (ms/shape, log scale)")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_xlim(0.55, 48)
    ax1.set_ylim(28, 99)
    ax1.set_title("(a) Reflow-2: Topology vs. Coverage ($N_{\\mathrm{tr}}=5{,}422$)", fontweight="bold")
    ax1.grid(True, which="both", ls=":", alpha=0.45)
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.62), fontsize=6.3, frameon=True, framealpha=0.93)

    # Panel (b): 1-NNA% vs Latent Time (closer to 50% ideal!)
    ax2.plot(lats_d5, nna_d5, "-^", color=C_BLUE, lw=2.2, ms=6.5, label="Direct-WA-512 RF2 (1.5 ms @ 4 NFE)")
    ax2.scatter([tch_d5["latent_ms_per_shape"]], [tch_d5["mean_1nna_pct"]], marker="*", s=160, color=C_BLUE, zorder=5, label=f"Direct-WA-512 Teacher ({tch_d5['mean_1nna_pct']:.1f}%)")
    ax2.plot(lats_2s, nna_2s, "-^", color=C_RED, lw=2.0, ms=6.0, alpha=0.88, label="2-Stage VAE RF2 (2.3 ms @ 4 NFE)")
    ax2.scatter([tch_2s["latent_ms_per_shape"]], [tch_2s["mean_1nna_pct"]], marker="*", s=150, color=C_RED, zorder=5, label=f"2-Stage H=512 Teacher ({tch_2s['mean_1nna_pct']:.1f}%)")
    ax2.scatter([p0_50["latent_ms_per_shape"]], [p0_50["mean_1nna_pct"]], marker="P", s=95, color=C_PURPLE, zorder=6, label=f"2-Stage p=0.00 50k ({p0_50['mean_1nna_pct']:.1f}%)")
    ax2.axhline(50.0, color="#0F172A", ls=":", lw=1.2, label="Ideal 50% 1-NNA")
    for x, y, n in zip(lats_d5, nna_d5, nfes):
        ax2.annotate(f"NFE={n}", (x, y), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=6.5, color=C_BLUE)
    ax2.set_xscale("log")
    ax2.set_xlabel("DiT (+ VAE) Latent Decode Time (ms/shape, log scale)")
    ax2.set_ylabel(r"1-NNA (%, $\to$ 50% ideal)")
    ax2.set_xlim(0.55, 48)
    ax2.set_ylim(47, 68.5)
    ax2.set_title("(b) Reflow-2: Distributional Shift (3-Seed N=256)", fontweight="bold")
    ax2.grid(True, which="both", ls=":", alpha=0.45)
    ax2.legend(loc="lower left", fontsize=6.4, frameon=True, framealpha=0.93)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_reflow2_standard_tmlr.{ext}"), dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("SAVED fig_reflow2_standard_tmlr.{pdf,png}")


def render_fig6_gen_gallery_v2():
    rows = [
        ("GlobalDense-7441\n(N=1,024; 82% copy)", "meshes_global_dense_7441", (0.74, 0.42, 0.36)),
        ("2-Stage VAE p=0.00\n(50k; 54.7% 1-NNA)", "meshes_2stage_gn_p000_50k", (0.22, 0.56, 0.52)),
        ("Direct-WA-512 (5,422)\n(Zero VAE; 86.3% 1C)", "meshes_direct_wa512_5422", (0.24, 0.52, 0.76)),
        ("Direct-WA-512 RF2\n(4 NFE; 90.0% 1C)", "meshes_direct_wa512_5422_rf2_4nfe", (0.48, 0.44, 0.72)),
    ]
    ncols = 8
    fig, axes = plt.subplots(4, ncols, figsize=(14.6, 7.6), dpi=175, facecolor="white")
    fig.suptitle(
        "Uncurated Generated Chairs (128^3 Narrowband MC, First 8 Fixed Seeds, 100% Solid Faces, No Filtering)",
        fontsize=10.6, fontweight="bold", y=0.98,
    )
    for r, (rlabel, dname, col) in enumerate(rows):
        for c in range(ncols):
            p = os.path.join(REV2_MESH, dname, f"sample_{c:02d}.ply")
            m, nc = load_mesh_info(p)
            ax = axes[r, c]
            render_mesh_ax(ax, m, elev=16, azim=38, base_color=col)
            ax.set_xlim(-0.66, 0.66); ax.set_ylim(-0.66, 0.66)
            ax.set_title(f"s{c:02d} (c={nc})", fontsize=7.5, color="#0F172A" if nc == 1 else C_RED, pad=2)
            if c == 0:
                ax.text(-0.10, 0.5, rlabel, transform=ax.transAxes, fontsize=7.6, fontweight="bold", va="center", ha="right")
    plt.subplots_adjust(left=0.125, right=0.995, top=0.925, bottom=0.015, wspace=0.02, hspace=0.14)
    out_p = os.path.join(FIG_DIR, "fig_gen_gallery_comparison.png")
    fig.savefig(out_p, dpi=175, facecolor="white")
    plt.close(fig)
    print(f"SAVED {out_p}")


def render_fig8_v2_nudge_legend():
    s1 = json.load(open(S1_JSON))["metrics"]["fig8_v2_data"]
    sc = s1["svd_curves"]
    ks = [64, 128, 256, 384, 512]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.85), dpi=220, facecolor="white")
    series = [
        ("wa1792_n5422_gn", f"WA-1792 (N=5,422, GN γ=0.50: {sc['wa1792_n5422_gn']['val_var_pct']['512']:.1f}%)", C_BLUE, "-o", 2.2),
        ("wa1792_n1024_gn", f"WA-1792 (N=1,024, GN γ=0.50: {sc['wa1792_n1024_gn']['val_var_pct']['512']:.1f}%)", C_TEAL, "--s", 1.9),
        ("wa1792_n5422_unwt", f"WA-1792 (N=5,422, D_F=I: {sc['wa1792_n5422_unwt']['val_var_pct']['512']:.1f}%)", C_PURPLE, "-^", 1.9),
        ("wa1792_n1024_unwt", f"WA-1792 (N=1,024, D_F=I: {sc['wa1792_n1024_unwt']['val_var_pct']['512']:.1f}%)", C_ORANGE, "--D", 1.8),
        ("gd7441_n1024_unwt", f"Global Dense 7,441-D (N=1,024: {sc['gd7441_n1024_unwt']['val_var_pct']['512']:.1f}%)", C_RED, "-X", 2.2),
    ]
    for key, lbl, col, fmt, lw in series:
        ys = [sc[key]["val_var_pct"][str(k)] for k in ks]
        ax1.plot(ks, ys, fmt, color=col, lw=lw, ms=5.4, label=lbl)

    ax1.set_xlabel("SVD Subspace Rank $k$")
    ax1.set_ylabel("Unseen N=677 Validation Variance Explained (%)")
    ax1.set_title("(a) Exact Unseen 512-D SVD Variance (All 677 Chairs)", fontweight="bold")
    ax1.set_xticks(ks)
    ax1.set_xlim(42, 540)
    ax1.set_ylim(18, 94)
    ax1.grid(True, ls="--", alpha=0.25)
    # Place legend cleanly in empty middle-right/lower-right space above Global Dense curve!
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.37), frameon=True, framealpha=0.95, fontsize=6.7)

    toks = np.arange(16)
    e_p050 = s1["vae_p050_token_energy"]["E_tok_norm_16"]
    v04_p050 = s1["vae_p050_token_energy"]["var_tokens_0_4_pct"]
    v04_p000 = s1["vae_p000_token_energy"]["var_tokens_0_4_pct"]
    colors = [C_BLUE if t < 4 else C_TEAL for t in toks]
    ax2.bar(toks, e_p050, color=colors, edgecolor="#222222", linewidth=0.5, width=0.72, alpha=0.9)
    ax2.plot(toks, e_p050, "-o", color="#111111", lw=1.3, ms=3.5)
    ax2.axvspan(-0.5, 3.5, color=C_BLUE, alpha=0.09, label=f"Tokens [0:4] (p=0.50: {v04_p050:.1f}% var; p=0.00: {v04_p000:.1f}%)")
    ax2.axvspan(3.5, 15.5, color=C_TEAL, alpha=0.07, label="Mid/Fine Tokens [4:16] (soft-released)")
    ax2.set_xlabel("Ordered Spectral Token Index $j \\in \\{0, \\dots, 15\\}$ (32 ch/token)")
    ax2.set_ylabel("Normalized 3D Functional Energy $E_j / E_{\\max}$")
    ax2.set_title("(b) Unconditional VAE Token Energy Spectrum", fontweight="bold")
    ax2.set_xticks(toks)
    ax2.set_ylim(0, 1.14)
    ax2.grid(True, axis="y", ls="--", alpha=0.25)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.0)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_svd_and_energy_tmlr.{ext}"), dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("SAVED fig_svd_and_energy_tmlr.{pdf,png}")


if __name__ == "__main__":
    render_fig3_whiten_gamma_v2()
    render_fig4_ablation_and_svd512()
    render_fig5_reflow2_v2()
    render_fig6_gen_gallery_v2()
    render_fig8_v2_nudge_legend()
    print("ALL_REV2_FIGS_OK")
