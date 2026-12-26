"""Render clean publication figures and strict 10-view multi-angle shaded mesh audit sheets
for TMLR-1 & TMLR-2 directly from verified local JSON logs and exported PLY meshes.

Zero internal diary labels, zero Lean 4, zero Composite Quality Score.
"""
import json
import os
import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MESH_ROOT = os.path.join(ROOT, "local_ckpts", "tmlr2", "meshes")
FIG_DIR = os.path.join(ROOT, "paper_tmlr", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# 10 distinct camera angles aligned to canonical chair front (azim=270 = Front): (elev, azim, label)
VIEWS_10 = [
    (12, 270, "Front"),
    (12, 315, "Front-L"),
    (12, 0, "Left"),
    (12, 45, "Back-L"),
    (12, 90, "Back"),
    (12, 135, "Back-R"),
    (12, 180, "Right"),
    (12, 225, "Front-R"),
    (68, 30, "High-Top"),
    (-58, 30, "Underside"),
]


def load_mesh_info(path: str):
    if not os.path.exists(path):
        return None, 0
    m = trimesh.load(path, force="mesh", process=False)
    if m is None or len(m.faces) == 0:
        return None, 0
    try:
        nc = len(m.split(only_watertight=False))
    except Exception:
        nc = 1
    return m, nc


def render_mesh_ax(ax, mesh, elev=16, azim=35, base_color=(0.45, 0.56, 0.69), max_faces=None):
    """Exact 2D depth-sorted flat-shaded mesh rasterizer rendering 100% of faces (ZERO holes!)."""
    ax.set_facecolor("#F8FAFC")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if mesh is None or len(mesh.faces) == 0:
        ax.text(0.5, 0.5, "EMPTY", ha="center", va="center", transform=ax.transAxes, color="red")
        return

    verts = mesh.vertices.astype(np.float32)
    # ShapeNetSDF convention: Y-up -> (x, z, y) upright
    v = np.stack([verts[:, 0], verts[:, 2], verts[:, 1]], axis=1)
    center = 0.5 * (v.max(0) + v.min(0))
    span = float((v.max(0) - v.min(0)).max())
    v = (v - center) / max(span, 1e-6)

    # Rotate around Z by azim, then tilt by elev (matching matplotlib view_init)
    th = np.deg2rad(azim - 90.0)
    ph = np.deg2rad(elev)
    cz, sz = np.cos(th), np.sin(th)
    cx, sx = np.cos(ph), np.sin(ph)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, sx, -cx], [0.0, cx, sx]], dtype=np.float32)
    # Screen coords: X right, Y up, Z toward camera
    vr = (v @ Rz.T)
    x_s = vr[:, 0]
    y_s = vr[:, 1] * (-sx) + vr[:, 2] * cx
    z_s = vr[:, 1] * cx + vr[:, 2] * sx
    v_cam = np.stack([x_s, y_s, z_s], axis=1)

    faces = mesh.faces
    tris = v_cam[faces]
    # Back-to-front depth sort (painter's algorithm) using ALL triangles
    depths = tris[:, :, 2].mean(axis=1)
    order = np.argsort(depths)
    tris = tris[order]

    # Face normals in camera space for crisp two-light + specular studio shading
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    nrm = np.cross(e1, e2)
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = nrm / np.clip(ln, 1e-8, None)
    # Flip normals consistently toward camera for double-sided shading
    flip = np.where(nrm[:, 2:3] < 0, -1.0, 1.0)
    nrm = nrm * flip

    l1 = np.array([0.38, 0.52, 0.76], dtype=np.float32); l1 /= np.linalg.norm(l1)
    l2 = np.array([-0.55, 0.25, 0.50], dtype=np.float32); l2 /= np.linalg.norm(l2)
    h1 = l1 + np.array([0.0, 0.0, 1.0], dtype=np.float32); h1 /= np.linalg.norm(h1)
    diff = 0.24 + 0.62 * np.clip(nrm @ l1, 0, 1) + 0.20 * np.clip(nrm @ l2, 0, 1)
    spec = 0.14 * (np.clip(nrm @ h1, 0, 1) ** 18)
    fc = np.clip(np.array(base_color, dtype=np.float32)[None, :] * diff[:, None] + spec[:, None], 0.0, 1.0)

    poly = PolyCollection(tris[:, :, :2], facecolors=fc, edgecolors=fc, linewidths=0.18, antialiased=False)
    ax.add_collection(poly)
    lim = 0.56
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")


def render_10view_sheet(entries, title, out_path, base_color=(0.43, 0.56, 0.71)):
    """entries: list of (row_label, ply_path)"""
    nrows = len(entries)
    fig, axes = plt.subplots(nrows, 10, figsize=(16, 1.75 * nrows + 0.65), dpi=160, facecolor="white")
    if nrows == 1:
        axes = axes[None, :]
    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.985)
    for r, (rlabel, p) in enumerate(entries):
        m, nc = load_mesh_info(p)
        for c, (ev, az, vname) in enumerate(VIEWS_10):
            ax = axes[r, c]
            render_mesh_ax(ax, m, elev=ev, azim=az, base_color=base_color)
            if r == 0:
                ax.set_title(vname, fontsize=7.8, fontweight="bold", pad=3)
            if c == 0:
                ax.text(-0.08, 0.5, f"{rlabel}\nc={nc}", transform=ax.transAxes,
                        fontsize=7.4, fontweight="bold", va="center", ha="right",
                        color="#1E293B" if nc == 1 else "#B91C1C")
    plt.subplots_adjust(left=0.085, right=0.995, top=0.90 if nrows <= 3 else 0.92, bottom=0.02, wspace=0.02, hspace=0.03)
    fig.savefig(out_path, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"SAVED {out_path}")


def render_gen_gallery(out_path):
    rows = [
        ("Direct-WA-512\n(Zero VAE, 91.0% 1C)", "meshes_direct_wa512", (0.28, 0.54, 0.76)),
        ("2-Stage VAE H=512\n(Teacher, 85.4% 1C)", "meshes_winner_teacher", (0.36, 0.59, 0.60)),
        ("Reflow-2 4-NFE\n(2.3ms lat, 86.3% 1C)", "meshes_winner_rf2_4nfe", (0.52, 0.48, 0.70)),
    ]
    ncols = 8
    fig, axes = plt.subplots(3, ncols, figsize=(14.5, 5.9), dpi=170, facecolor="white")
    fig.suptitle("Uncurated Generated Chairs (128^3 Narrowband MC, First 8 Fixed Seeds, 100% Solid Faces, No Filtering)", fontsize=10.5, fontweight="bold", y=0.975)
    for r, (rlabel, dname, col) in enumerate(rows):
        for c in range(ncols):
            p = os.path.join(MESH_ROOT, dname, f"sample_{c:02d}.ply")
            m, nc = load_mesh_info(p)
            ax = axes[r, c]
            render_mesh_ax(ax, m, elev=16, azim=38, base_color=col)
            ax.set_title(f"s{c:02d} (c={nc})", fontsize=7.6, color="#0F172A" if nc == 1 else "#B91C1C", pad=2)
            if c == 0:
                ax.text(-0.10, 0.5, rlabel, transform=ax.transAxes, fontsize=7.8, fontweight="bold", va="center", ha="right")
    plt.subplots_adjust(left=0.115, right=0.995, top=0.905, bottom=0.02, wspace=0.02, hspace=0.12)
    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"SAVED {out_path}")


def render_editing_audit(out_path):
    fig, axes = plt.subplots(4, 5, figsize=(13.6, 8.2), dpi=170, facecolor="white")
    fig.suptitle("Uncurated Training-Free Editing Audits: Soft-Release Spectral Editing & Spatial Anchor Swap", fontsize=10.5, fontweight="bold", y=0.98)

    for rr, si in enumerate([0, 1]):
        m_s, nc_s = load_mesh_info(os.path.join(MESH_ROOT, "meshes_soft_release", f"src_{si:02d}.ply"))
        ax = axes[rr, 0]
        render_mesh_ax(ax, m_s, elev=16, azim=38, base_color=(0.35, 0.45, 0.58))
        ax.set_title(f"Src {si:02d} (c={nc_s})", fontsize=7.8, fontweight="bold", pad=2)
        ax.text(-0.14, 0.5, f"Soft-Release\nsrc {si:02d} (t=0.45)", transform=ax.transAxes, fontsize=7.6, fontweight="bold", va="center", ha="right")
        for sd in range(4):
            m_e, nc_e = load_mesh_info(os.path.join(MESH_ROOT, "meshes_soft_release", f"edit_t045_src{si:02d}_s{sd}.ply"))
            ax = axes[rr, 1 + sd]
            render_mesh_ax(ax, m_e, elev=16, azim=38, base_color=(0.26, 0.59, 0.54))
            ax.set_title(f"Edit s{sd} (c={nc_e})", fontsize=7.8, color="#0F172A" if nc_e == 1 else "#B91C1C", pad=2)

    for rr, pi in enumerate([0, 1]):
        cols = [
            (f"pair{pi:02d}_A.ply", "Upper A", (0.35, 0.45, 0.58), 35),
            (f"pair{pi:02d}_B.ply", "Lower B", (0.66, 0.45, 0.34), 35),
            (f"pair{pi:02d}_raw.ply", "Swap Raw", (0.58, 0.48, 0.68), 35),
            (f"pair{pi:02d}_pol.ply", "Polish-30", (0.42, 0.60, 0.40), 35),
            (f"pair{pi:02d}_pol.ply", "Polish-30 Rear", (0.42, 0.60, 0.40), 215),
        ]
        for cc, (fn, lbl, clr, az) in enumerate(cols):
            m_p, nc_p = load_mesh_info(os.path.join(MESH_ROOT, "meshes_spatial_swap", fn))
            ax = axes[rr + 2, cc]
            render_mesh_ax(ax, m_p, elev=16, azim=az, base_color=clr)
            t_lbl = lbl if cc == 4 else f"{lbl} (c={nc_p})"
            ax.set_title(t_lbl, fontsize=7.8, color="#0F172A" if nc_p == 1 else "#B91C1C", pad=2)
            if cc == 0:
                ax.text(-0.14, 0.5, f"Anchor Swap\nPair {pi:02d}", transform=ax.transAxes, fontsize=7.6, fontweight="bold", va="center", ha="right")

    plt.subplots_adjust(left=0.11, right=0.995, top=0.935, bottom=0.02, wspace=0.025, hspace=0.14)
    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"SAVED {out_path}")


def render_whiten_and_gamma_fig():
    t1 = json.load(open(os.path.join(ROOT, "run_logs", "LATEST_TMLR1_full5422_rep_and_vae.json")))["metrics"]
    t2 = json.load(open(os.path.join(ROOT, "run_logs", "LATEST_TMLR2_full5422_dit_reflow_edit.json")))["metrics"]

    gammas = [0.00, 0.25, 0.50, 1.00]
    g_f1 = [t1["zero_vae_svd512_gn_gamma_sweep"][f"svd512_gn_gamma_{g:.2f}"]["all_677"]["f1_pct"] for g in gammas]
    g_1c = [t1["zero_vae_svd512_gn_gamma_sweep"][f"svd512_gn_gamma_{g:.2f}"]["all_677"]["single_comp_pct"] for g in gammas]

    ps = [0.00, 0.50, 1.00]
    p_recon = [
        t1["uncond_vaes_full5422"]["vae_gn_p000_l3d"]["clean_677"]["all_677"]["f1_pct"],
        t1["uncond_vaes_full5422"]["vae_gn_p050_l3d"]["clean_677"]["all_677"]["f1_pct"],
        t1["uncond_vaes_full5422"]["vae_gn_p100_l3d"]["clean_677"]["all_677"]["f1_pct"],
    ]
    p_nna = [t2["dit_models_3seed256"][k]["mean_1nna_pct"] for k in ("2stage_gn_p000", "2stage_gn_p050", "2stage_gn_p100")]
    p_1c = [t2["dit_models_3seed256"][k]["mean_single_comp_pct"] for k in ("2stage_gn_p000", "2stage_gn_p050", "2stage_gn_p100")]

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.65), dpi=200)

    # Panel A: Zero-VAE SVD gn_gamma inverted-U
    ax1.plot(gammas, g_f1, "-o", color="#1D4ED8", lw=2.2, ms=7, label="Clean F@1% (all 677)")
    ax1.plot(gammas, g_1c, "--s", color="#0F766E", lw=1.8, ms=6, label="1-Comp% (all 677)")
    for x, y in zip(gammas, g_f1):
        ax1.annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, fontweight="bold", color="#1D4ED8")
    ax1.set_xticks(gammas); ax1.set_xticklabels(["0.00\n($D_F=I$)", "0.25", "0.50\n(Ours)", "1.00"])
    ax1.set_ylim(64, 89.5)
    ax1.set_xlabel(r"Gauss-Newton Tempering Exponent $\gamma$")
    ax1.set_ylabel("Unseen Chair Metric (%)")
    ax1.set_title(r"(a) Zero-VAE 512-D SVD vs. $\gamma$ ($N_{\mathrm{val}}=677$)", fontweight="bold")
    ax1.grid(axis="y", ls=":", alpha=0.5)
    ax1.legend(loc="lower right", frameon=True, fontsize=8)

    # Panel B: whiten_p recon no-op vs dramatic generation split
    ax2.plot(ps, p_recon, "-o", color="#475569", lw=2.0, ms=6.5, label="VAE Recon F@1% (677)")
    ax2.plot(ps, p_1c, "-s", color="#0F766E", lw=2.2, ms=6.5, label="Gen 1-Comp% (3x256)")
    ax2.plot(ps, p_nna, "--^", color="#DC2626", lw=2.2, ms=7, label=r"Gen 1-NNA% ($\to$50% ideal)")
    ax2.axhline(50.0, color="#DC2626", ls=":", lw=1.0, alpha=0.5)
    for x, y in zip(ps, p_nna):
        ax2.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 8 if x == 0.0 else -13), ha="center", fontsize=7.8, color="#DC2626", fontweight="bold")
    for x, y in zip(ps, p_1c):
        ax2.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.8, color="#0F766E", fontweight="bold")
    ax2.set_xticks(ps); ax2.set_xticklabels(["p=0.00\n(25k steps)", "p=0.50\n(50k steps)", "p=1.00\n(25k steps)"])
    ax2.set_ylim(40, 92)
    ax2.set_xlabel(r"Spectral Whitening Exponent $p$")
    ax2.set_ylabel("Metric (%)")
    ax2.set_title(r"(b) Whitening $p$: Recon Invariance vs. Flow Collapse", fontweight="bold")
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.legend(loc="lower center", frameon=True, fontsize=7.6, ncol=2)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        p = os.path.join(FIG_DIR, f"fig_whiten_p_and_gn_gamma.{ext}")
        fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("SAVED fig_whiten_p_and_gn_gamma.{pdf,png}")


def render_reflow2_fig():
    t2 = json.load(open(os.path.join(ROOT, "run_logs", "LATEST_TMLR2_full5422_dit_reflow_edit.json")))["metrics"]
    tch = t2["dit_models_3seed256"]["2stage_gn_p050_H512_60k"]
    d512 = t2["dit_models_3seed256"]["direct_wa512"]
    p000 = t2["dit_models_3seed256"]["2stage_gn_p000"]
    rf = t2["reflow2_3seed256"]

    nfes = [2, 4, 8, 16]
    lats = [rf[f"nfe_{n}"]["latent_ms_per_shape"] for n in nfes]
    c1s = [rf[f"nfe_{n}"]["mean_single_comp_pct"] for n in nfes]
    covs = [rf[f"nfe_{n}"]["mean_cov_pct"] for n in nfes]
    nnas = [rf[f"nfe_{n}"]["mean_1nna_pct"] for n in nfes]
    jsds = [rf[f"nfe_{n}"]["mean_jsd"] for n in nfes]

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.65), dpi=200)

    ax1.plot(lats, c1s, "-o", color="#0F766E", lw=2.2, ms=7, label="Reflow-2 1-Comp% (↑)")
    ax1.plot(lats, covs, "-s", color="#1D4ED8", lw=2.2, ms=6.5, label="Reflow-2 COV% (↑)")
    ax1.scatter([tch["latent_ms_per_shape"]], [tch["mean_single_comp_pct"]], marker="*", s=160, color="#0F766E", zorder=5, label="H=512 Teacher 1-Comp")
    ax1.scatter([tch["latent_ms_per_shape"]], [tch["mean_cov_pct"]], marker="D", s=65, color="#1D4ED8", zorder=5, label="H=512 Teacher COV")
    ax1.axhline(d512["mean_single_comp_pct"], color="#64748B", ls=":", lw=1.3, label=f"Direct-WA-512 1C ({d512['mean_single_comp_pct']:.1f}%)")
    for x, y, n in zip(lats, c1s, nfes):
        ax1.annotate(f"NFE={n}", (x, y), textcoords="offset points", xytext=(0, -13 if n != 2 else -14), ha="center", fontsize=7.3)
    ax1.set_xscale("log")
    ax1.set_xlabel("DiT + VAE Latent Decode Time (ms/shape, log scale)")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(28, 97)
    ax1.set_title("(a) Reflow-2: Topology vs. Coverage Trade-Off", fontweight="bold")
    ax1.grid(True, which="both", ls=":", alpha=0.45)
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.49), fontsize=7.1, frameon=True)

    ax2.plot(lats, nnas, "-^", color="#DC2626", lw=2.2, ms=7, label=r"Reflow-2 1-NNA% ($\to$50%)")
    ax2.scatter([tch["latent_ms_per_shape"]], [tch["mean_1nna_pct"]], marker="*", s=160, color="#DC2626", zorder=5, label="H=512 Teacher 1-NNA")
    ax2.scatter([p000["latent_ms_per_shape"]], [p000["mean_1nna_pct"]], marker="P", s=95, color="#7C3AED", zorder=5, label=f"p=0.00 25k ({p000['mean_1nna_pct']:.1f}%)")
    ax2.axhline(50.0, color="#0F172A", ls=":", lw=1.2, label="Ideal 50% 1-NNA")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(lats, jsds, "--o", color="#D97706", lw=1.9, ms=6, label=r"Voxel JSD$_{28}$ ($\downarrow$)")
    ax2_r.set_ylabel(r"Voxel JSD$_{28}$ ($\downarrow$)", color="#D97706")
    ax2_r.tick_params(axis="y", labelcolor="#D97706")
    ax2.set_xscale("log")
    ax2.set_xlabel("DiT + VAE Latent Decode Time (ms/shape, log scale)")
    ax2.set_ylabel("1-NNA (%)")
    ax2.set_ylim(47, 69)
    ax2.set_title("(b) Reflow-2: Distributional Drift (3-Seed N=256)", fontweight="bold")
    ax2.grid(True, which="both", ls=":", alpha=0.45)
    l1, lb1 = ax2.get_legend_handles_labels(); l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=7.0, frameon=True)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        p = os.path.join(FIG_DIR, f"fig_reflow2_standard_tmlr.{ext}")
        fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("SAVED fig_reflow2_standard_tmlr.{pdf,png}")


if __name__ == "__main__":
    render_whiten_and_gamma_fig()
    render_reflow2_fig()
    render_gen_gallery(os.path.join(FIG_DIR, "fig_gen_gallery_comparison.png"))
    render_editing_audit(os.path.join(FIG_DIR, "fig_editing_audit.png"))
    render_10view_sheet([
        ("Direct512 s00", os.path.join(MESH_ROOT, "meshes_direct_wa512", "sample_00.ply")),
        ("Direct512 s01", os.path.join(MESH_ROOT, "meshes_direct_wa512", "sample_01.ply")),
        ("Direct512 s02", os.path.join(MESH_ROOT, "meshes_direct_wa512", "sample_02.ply")),
    ], "10-View Multi-Angle Audit: Direct-WA-512 (Zero VAE, Uncurated First 3 Seeds)", os.path.join(FIG_DIR, "fig_10view_audit_direct512.png"), (0.28, 0.54, 0.75))
    render_10view_sheet([
        ("Teacher s00", os.path.join(MESH_ROOT, "meshes_winner_teacher", "sample_00.ply")),
        ("Teacher s01", os.path.join(MESH_ROOT, "meshes_winner_teacher", "sample_01.ply")),
        ("RF2-4NFE s00", os.path.join(MESH_ROOT, "meshes_winner_rf2_4nfe", "sample_00.ply")),
        ("RF2-4NFE s01", os.path.join(MESH_ROOT, "meshes_winner_rf2_4nfe", "sample_01.ply")),
    ], "10-View Multi-Angle Audit: 2-Stage VAE H=512 Teacher vs. Reflow-2 (4 NFE)", os.path.join(FIG_DIR, "fig_10view_audit_2stage_vs_rf2.png"), (0.40, 0.58, 0.62))
    print("ALL TMLR-5 FIGURES & 10-VIEW AUDITS DONE!")
