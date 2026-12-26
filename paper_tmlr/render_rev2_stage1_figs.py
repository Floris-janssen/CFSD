"""Render verified v2 Stage 1 figures (Fig 1, Fig 8, GlobalDense 10-view + NN audit) using exact 100%-solid Z-sorted faces."""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "paper_tmlr"))
from render_tmlr2_audits_and_figs import load_mesh_info, render_mesh_ax, render_10view_sheet

S1_JSON = os.path.join(ROOT, "run_logs", "LATEST_TMLR_REV2_stage1_gd_fig1_fig8.json")
T1_JSON = os.path.join(ROOT, "run_logs", "LATEST_TMLR1_full5422_rep_and_vae.json")
T1B_JSON = os.path.join(ROOT, "run_logs", "LATEST_TMLR1B_matched_n1024_control.json")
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
    "font.size": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def render_fig1_v2():
    s1 = json.load(open(S1_JSON))["metrics"]
    t1 = json.load(open(T1_JSON))["metrics"]
    f1m = s1["fig1_v2_val0_8"]
    gd_vae_all = t1["global_dense_7441_baseline"]["vae_512_677"]["clean_677"]["all_677"]
    wa_vae_all = t1["uncond_vaes_full5422"]["vae_gn_p050_l3d"]["clean_677"]["all_677"]
    d = os.path.join(REV2_MESH, "meshes_fig1_v2")

    fig = plt.figure(figsize=(14.2, 6.2), dpi=190, facecolor="white")
    gs = fig.add_gridspec(4, 9, width_ratios=[1, 1, 1, 1, 0.22, 1, 1, 1, 1], wspace=0.04, hspace=0.18,
                          left=0.02, right=0.985, top=0.84, bottom=0.02)

    # Panel titles spanning each 4-col block
    fig.text(
        0.245, 0.925,
        f"(a) Global Dense Baseline (7,441-D) → 512-D VAE\n"
        f"All N=677 unseen: F@1% = {gd_vae_all['f1_pct']:.2f}%, IoU = {gd_vae_all['iou_pct']:.2f}%, 1-Comp = {gd_vae_all['single_comp_pct']:.2f}%",
        ha="center", va="center", fontsize=10.2, fontweight="bold", color=C_RED,
    )
    fig.text(
        0.755, 0.925,
        f"(b) Localized Weight-Atoms WA-1792 → 512-D VAE (Ours)\n"
        f"All N=677 unseen: F@1% = {wa_vae_all['f1_pct']:.2f}%, IoU = {wa_vae_all['iou_pct']:.2f}%, 1-Comp = {wa_vae_all['single_comp_pct']:.2f}%",
        ha="center", va="center", fontsize=10.2, fontweight="bold", color=C_BLUE,
    )

    # Show all 8 uncurated unseen validation chairs val[0:8] in 4 rows x 2 pairs per panel
    for i in range(8):
        r = i // 2
        pair_col = (i % 2) * 2
        # Left panel: GD P2 vs GD VAE
        for sub, (pref, key, col, lbl) in enumerate([
            ("gd_p2", "gd_p2", (0.56, 0.60, 0.66), "P2"),
            ("gd_vae", "gd_vae", (0.76, 0.34, 0.30), "VAE"),
        ]):
            ax = fig.add_subplot(gs[r, pair_col + sub])
            m, nc = load_mesh_info(os.path.join(d, f"{pref}_{i:02d}.ply"))
            render_mesh_ax(ax, m, elev=16, azim=38, base_color=col)
            st = f1m[key]["first8"][i]
            ax.set_title(f"#{i} {lbl}: {st['f1_pct']:.1f}% (c={st['nc']})", fontsize=7.2,
                         color="#0F172A" if st["nc"] == 1 else C_RED, pad=2)
        # Right panel: WA P2 vs WA VAE
        for sub, (pref, key, col, lbl) in enumerate([
            ("wa_p2", "wa_p2", (0.46, 0.56, 0.68), "P2"),
            ("wa_vae", "wa_vae", (0.18, 0.45, 0.72), "VAE"),
        ]):
            ax = fig.add_subplot(gs[r, 5 + pair_col + sub])
            m, nc = load_mesh_info(os.path.join(d, f"{pref}_{i:02d}.ply"))
            render_mesh_ax(ax, m, elev=16, azim=38, base_color=col)
            st = f1m[key]["first8"][i]
            ax.set_title(f"#{i} {lbl}: {st['f1_pct']:.1f}% (c={st['nc']})", fontsize=7.2,
                         color="#0F172A" if st["nc"] == 1 else C_RED, pad=2)

    out_p = os.path.join(FIG_DIR, "fig_compression_collapse.png")
    fig.savefig(out_p, dpi=190, facecolor="white")
    plt.close(fig)
    print(f"SAVED {out_p}")


def render_fig8_v2():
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
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.9)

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
        out_p = os.path.join(FIG_DIR, f"fig_svd_and_energy_tmlr.{ext}")
        fig.savefig(out_p, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("SAVED fig_svd_and_energy_tmlr.{pdf,png}")


def render_gd_10view_and_nn():
    gd_dir = os.path.join(REV2_MESH, "meshes_global_dense_7441")
    render_10view_sheet(
        [(f"GD7441 s{i:02d}", os.path.join(gd_dir, f"sample_{i:02d}.ply")) for i in range(4)],
        "10-View Multi-Angle Audit: GlobalDense-7441 Generated Chairs (N_tr=1,024; 82.0% Near-Copies of Train)",
        os.path.join(FIG_DIR, "fig_10view_audit_global_dense.png"),
        base_color=(0.74, 0.42, 0.36),
    )

    # Also render GlobalDense s00..s07 side-by-side with their nearest training GT point cloud (3D scatter)
    s1 = json.load(open(S1_JSON))["metrics"]["nn_memorization_diagnostics"]["global_dense_7441"]
    npz = np.load(os.path.join(REV2_MESH, "stage1", "gd_train_nn_gt_first8.npz"))
    nn_pcs = npz["nn_pcs_uc"]
    nn_idx = npz["nn_indices"]
    nn_cds = npz["nn_cds_x1e3"]

    fig = plt.figure(figsize=(14.5, 4.2), dpi=170, facecolor="white")
    fig.suptitle(
        f"GlobalDense-7441 Memorization Audit (N_tr=1,024): Generated Seed 101 (Top) vs. Nearest Training Chair GT (Bottom) — "
        f"{s1['near_copy_lt_0p5_valmed_pct']:.1f}% Near-Copies (d_train/d_val = {s1['ratio_own_over_val_mean']:.3f})",
        fontsize=9.6, fontweight="bold", y=0.98,
    )
    for c in range(8):
        ax_t = fig.add_subplot(2, 8, c + 1)
        m, nc = load_mesh_info(os.path.join(gd_dir, f"sample_{c:02d}.ply"))
        render_mesh_ax(ax_t, m, elev=16, azim=38, base_color=(0.74, 0.42, 0.36))
        ax_t.set_title(f"Gen s{c:02d} (c={nc})", fontsize=7.4, color="#0F172A" if nc == 1 else C_RED, pad=2)
        if c == 0:
            ax_t.text(-0.10, 0.5, "Generated\nGD-7441", transform=ax_t.transAxes, fontsize=7.4, fontweight="bold", va="center", ha="right")

        ax_b = fig.add_subplot(2, 8, 8 + c + 1)
        pts = nn_pcs[c]
        # ShapeNetSDF Y-up -> (x, z, y) rotated matching azim=38, elev=16
        v = np.stack([pts[:, 0], pts[:, 2], pts[:, 1]], axis=1)
        th = np.deg2rad(38.0 - 90.0); ph = np.deg2rad(16.0)
        xs = v[:, 0] * np.cos(th) - v[:, 1] * np.sin(th)
        yr = v[:, 0] * np.sin(th) + v[:, 1] * np.cos(th)
        ys = yr * (-np.sin(ph)) + v[:, 2] * np.cos(ph)
        zs = yr * np.cos(ph) + v[:, 2] * np.sin(ph)
        ord_ = np.argsort(zs)
        ax_b.set_facecolor("#F8FAFC")
        ax_b.scatter(xs[ord_], ys[ord_], c=zs[ord_], cmap="Blues", s=0.9, alpha=0.85, vmin=-0.5, vmax=0.5, linewidths=0)
        ax_b.set_xlim(-0.56, 0.56); ax_b.set_ylim(-0.56, 0.56); ax_b.set_aspect("equal")
        ax_b.set_xticks([]); ax_b.set_yticks([])
        for sp in ax_b.spines.values():
            sp.set_visible(False)
        ax_b.set_title(f"tr#{nn_idx[c]} (CD={nn_cds[c]:.2f})", fontsize=7.0, color="#334155", pad=2)
        if c == 0:
            ax_b.text(-0.10, 0.5, "Nearest\nTrain GT", transform=ax_b.transAxes, fontsize=7.4, fontweight="bold", va="center", ha="right")

    plt.subplots_adjust(left=0.075, right=0.995, top=0.87, bottom=0.02, wspace=0.03, hspace=0.14)
    out_p = os.path.join(FIG_DIR, "fig_gd_memorization_nn.png")
    fig.savefig(out_p, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"SAVED {out_p}")


if __name__ == "__main__":
    render_fig1_v2()
    render_fig8_v2()
    render_gd_10view_and_nn()
    print("STAGE1_FIGS_OK")
