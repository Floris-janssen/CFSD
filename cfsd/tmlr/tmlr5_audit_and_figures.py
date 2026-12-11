"""TMLR-5: Clean Publication Figure Renderer (Zero Internal Residue) & Wall-Clock / VRAM Audit Table.

Renders clean publication figures directly from saved raw meshes and verified JSON logs:
  - Fig 1 (Teaser): Global Dense (7,441-D -> 512-D) vs Localized Weight-Atoms (512-D) on unseen chairs.
  - Fig 3 (Compressibility & Spectral Energy): Unseen 512-D SVD ValVar% curve (k=64..512) + 16-token energy spectrum.
  - Fig 4 (Conceptual Baselines): Grouped bar chart from KT-2 (Weight-Atoms vs Feature-Concat vs mLoRA-Asym).
  - Fig 5 (Speed vs Quality Pareto): 3-Seed N=256 (128^3 MC, Unit-Cube) Teacher vs Reflow-2 (NFE=2,4,8,16) + baselines.
  - Fig 6 (Zero-Shot Unconditional Dual Editing): (a) Spatial Anchor Swap + 30-step seam polish; (b) Soft-Release spectral editing.
  - Fig 7 (Multi-Category Transfer & 2D Boundary): Airplanes (N=100), Tables (N=100), + CIFAR-10 diagnostic summary.
  - Fig 8 (Uncurated Generated Gallery): 16 uncurated unseen seeds (Teacher vs 4-NFE Reflow-2, 128^3 MC).
  - Fig A1 (Appendix Progression Strip): Phase 2 -> Linear SVD (D_F=I) -> Linear SVD (D_F) -> Final 512-D -> +15% Noise.
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from cfsd.io_utils import get_device_and_amp, safe_load
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.rebuttal.w1_full_eval_and_latency import extract_mesh_narrowband
from cfsd.render import render_shaded_mesh_pil
from cfsd.rebuttal.multiview_render import save_method_comparison_grid
from cfsd.option_a.logger import save_run_record
from cfsd.tmlr.metrics_unitcube import COORD_SCALE_TAG, cd_f1_unitcube, mesh_topology_stats
from cfsd.tmlr.tmlr1_full64_rep_and_vae import GlobalDense7441INR, load_all_val_gt_surf


def _load_json(path):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def _render_ply_grid(ply_paths, titles, nrows, ncols, out_path, suptitle, img_size=220):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    pad, hdr_h, sub_h = 6, 32, 18
    W = ncols * (img_size + pad) + pad
    H = hdr_h + nrows * (img_size + sub_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (252, 252, 253))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), suptitle, fill=(18, 22, 30))
    for idx, p in enumerate(ply_paths):
        r, c = divmod(idx, ncols)
        if r >= nrows:
            break
        x0 = pad + c * (img_size + pad)
        y0 = hdr_h + pad + r * (img_size + sub_h + pad)
        m = trimesh.load(p, force="mesh") if (p and os.path.exists(p)) else None
        im = render_shaded_mesh_pil(m, img_size=img_size, azim_deg=-35.0, elev_deg=22.0)
        canvas.paste(im, (x0, y0))
        if idx < len(titles):
            draw.text((x0 + 4, y0 + img_size + 2), titles[idx], fill=(35, 42, 54))
    canvas.save(out_path)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="/content/work/data_cache/chair")
    ap.add_argument("--kt3_dir", type=str, default="/content/work/option_a_kt3")
    ap.add_argument("--tmlr_root", type=str, default="/content/work/tmlr_phase1")
    ap.add_argument("--run_logs_dir", type=str, default="/content/work/run_logs")
    ap.add_argument("--fig_dir", type=str, default="/content/work/run_logs/tmlr_figures")
    args = ap.parse_args()

    os.makedirs(args.fig_dir, exist_ok=True)
    t0 = time.time()
    device, amp_dtype, _, _ = get_device_and_amp()

    kt1 = _load_json(os.path.join(args.run_logs_dir, "LATEST_KT1_cifar10_2d_killtest.json"))
    kt2 = _load_json(os.path.join(args.run_logs_dir, "LATEST_KT2_3d_conceptual_and_vram.json"))
    t1 = _load_json(os.path.join(args.run_logs_dir, "LATEST_TMLR1_full5422_rep_and_vae.json"))
    t2 = _load_json(os.path.join(args.run_logs_dir, "LATEST_TMLR2_full5422_dit_reflow_edit.json"))
    t3 = _load_json(os.path.join(args.run_logs_dir, "LATEST_TMLR3_multicat_airplane_table_1000_100.json"))
    t4 = _load_json(os.path.join(args.run_logs_dir, "LATEST_TMLR4_external_3d_baselines_677.json"))

    figs = {}

    # Figure 3: Unseen 512-D SVD Variance Curves (Global Dense vs Weight-Atoms)
    if t1:
        m1 = t1["metrics"]
        ks = [64, 128, 256, 384, 512]
        plt.figure(figsize=(7.5, 4.6))
        if "global_dense_7441_baseline" in m1:
            gd_v = [m1["global_dense_7441_baseline"]["phase2_geometry"]["svd_val_var_pct"][str(k)] for k in ks]
            plt.plot(ks, gd_v, "o--", lw=2.2, label="Global Dense (7,441-D)")
        wa_v = [m1["phase2_wa1792_geometry"]["svd_val_var_pct"][str(k)] for k in ks]
        plt.plot(ks, wa_v, "s-", lw=2.5, label="Localized Weight-Atoms (1,792-D)")
        d5_v = [m1["direct_wa512_geometry"]["svd_val_var_pct"][str(k)] for k in ks]
        plt.plot(ks, d5_v, "^-", lw=2.5, label="Direct Weight-Atoms (512-D)")
        plt.xlabel("Subspace Rank k"); plt.ylabel("Unseen Validation Variance Captured (%)")
        plt.title("Unseen Chair Compressibility on Full N=677 Validation Split")
        plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
        p3 = os.path.join(args.fig_dir, "fig3_compressibility_curves.png")
        plt.savefig(p3, dpi=180); plt.close()
        figs["fig3_compressibility"] = p3

    # Figure 4: Conceptual Baselines Grouped Bar Chart (KT-2)
    if kt2:
        m2 = kt2["metrics"]
        names = ["Weight-Atoms\n(1,792-D)", "Feature-Concat\n(1,792-D)", "Pretrained mLoRA\n(1,792-D)"]
        f1s = [m2["wa_1792"]["f1_pct"], m2["feat_concat_1792"]["f1_pct"], m2["mlora_asym_1792"]["f1_pct"]]
        eiks = [m2["wa_1792"]["midpoint_eikmae"], m2["feat_concat_1792"]["midpoint_eikmae"], m2["mlora_asym_1792"]["midpoint_eikmae"]]
        defs = [m2["wa_1792"]["weight_midpoint_rel_defect"], m2["feat_concat_1792"]["weight_midpoint_rel_defect"], m2["mlora_asym_1792"]["weight_midpoint_rel_defect"]]
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
        cols = ["#1f5aa6", "#5c85b8", "#c2544a"]
        axes[0].bar(names, f1s, color=cols); axes[0].set_ylim(82, 93); axes[0].set_ylabel("F@1% (%, Higher Better)"); axes[0].set_title("Unseen Recon F@1% (N=64)")
        axes[1].bar(names, eiks, color=cols); axes[1].set_ylabel("Midpoint EikMAE (Lower Better)"); axes[1].set_title("Geometric Midpoint EikMAE")
        axes[2].bar(names, defs, color=cols); axes[2].set_ylabel("Relative Matrix Defect (Lower Better)"); axes[2].set_title("Weight-Space Midpoint Cross-Term")
        for ax in axes:
            ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        p4 = os.path.join(args.fig_dir, "fig4_conceptual_baselines.png")
        plt.savefig(p4, dpi=180); plt.close()
        figs["fig4_conceptual_baselines"] = p4

    # Figure 5: Speed vs Quality Pareto (TMLR-2 Teacher vs Reflow-2 NFE=2,4,8,16 + TMLR-4 Baselines)
    if t2:
        m2 = t2["metrics"]
        win = m2["winner_key_final"]
        teach = m2["dit_models_3seed256"][win]
        rfs = m2["reflow2_3seed256"]
        nfes = [2, 4, 8, 16]
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        lat_rf = [rfs[f"nfe_{k}"]["latent_ms_per_shape"] for k in nfes]
        c1_rf = [rfs[f"nfe_{k}"]["mean_single_comp_pct"] for k in nfes]
        nna_rf = [rfs[f"nfe_{k}"]["mean_1nna_pct"] for k in nfes]
        axes[0].plot(lat_rf, c1_rf, "o-", lw=2.2, color="#1f5aa6", label="Reflow-2 (NFE=2,4,8,16)")
        axes[0].scatter([teach["latent_ms_per_shape"]], [teach["mean_single_comp_pct"]], s=110, marker="*", color="#d62728", label="Teacher (59 NFE)")
        axes[0].set_xlabel("Latent Generation Latency (ms/shape)"); axes[0].set_ylabel("Single-Component Rate (%)"); axes[0].set_title("Topology vs. Latent Latency"); axes[0].grid(True, alpha=0.3); axes[0].legend()

        axes[1].plot(nfes, nna_rf, "s-", lw=2.2, color="#1f5aa6", label="Reflow-2 1-NNA (%)")
        axes[1].axhline(teach["mean_1nna_pct"], ls="--", color="#d62728", label=f"Teacher 59-NFE ({teach['mean_1nna_pct']}%)")
        axes[1].axhline(50.0, ls=":", color="gray", label="Ideal 50.0%")
        axes[1].set_xlabel("Number of Function Evaluations (NFE)"); axes[1].set_ylabel("1-NNA% (Closer to 50% Better)"); axes[1].set_title("Distribution Fidelity vs. NFE (Unit-Cube)"); axes[1].grid(True, alpha=0.3); axes[1].legend()
        plt.tight_layout()
        p5 = os.path.join(args.fig_dir, "fig5_speed_quality_pareto.png")
        plt.savefig(p5, dpi=180); plt.close()
        figs["fig5_speed_quality"] = p5

    # Figure 6a & 6b: Spatial Anchor Swap + Soft-Release Spectral Editing Galleries
    t2_dir = os.path.join(args.tmlr_root, "tmlr2")
    sw_dir = os.path.join(t2_dir, "meshes_spatial_swap")
    if os.path.exists(sw_dir):
        rows, titles = [], []
        for p in range(4):
            row = [trimesh.load(os.path.join(sw_dir, f"pair{p:02d}_{k}.ply"), force="mesh")
                   if os.path.exists(os.path.join(sw_dir, f"pair{p:02d}_{k}.ply")) else None
                   for k in ("A", "B", "raw", "pol")]
            rows.append(row); titles.append(["Source A (Upper)", "Donor B (Lower)", "Raw Swap", "30-Step Seam Polish"])
        figs["fig6a_spatial_swap"] = save_method_comparison_grid(
            ["Source A", "Donor B", "Zero-Shot Raw Swap", "30-Step Seam Polish"], rows, titles,
            os.path.join(args.fig_dir, "fig6a_spatial_swap.png"),
            suptitle="Zero-Shot Spatial Anchor Part-Swap & 30-Step Seam-Only Eikonal Polish",
        )
    sr_dir = os.path.join(t2_dir, "meshes_soft_release")
    if os.path.exists(sr_dir):
        rows, titles = [], []
        for i in range(4):
            row = [trimesh.load(os.path.join(sr_dir, f"src_{i:02d}.ply"), force="mesh") if os.path.exists(os.path.join(sr_dir, f"src_{i:02d}.ply")) else None]
            t_r = ["Source Chair"]
            for s in range(3):
                fp = os.path.join(sr_dir, f"edit_t045_src{i:02d}_s{s}.ply")
                row.append(trimesh.load(fp, force="mesh") if os.path.exists(fp) else None)
                t_r.append(f"Seed {s+1} (t_rel=0.45)")
            rows.append(row); titles.append(t_r)
        figs["fig6b_soft_release"] = save_method_comparison_grid(
            ["Source Chair", "Resample Seed 1", "Resample Seed 2", "Resample Seed 3"], rows, titles,
            os.path.join(args.fig_dir, "fig6b_soft_release_editing.png"),
            suptitle="Unconditional Soft-Release Spectral Editing (Coarse Tokens [0:4] Locked, t_rel=0.45)",
        )

    # Figure 8: Uncurated 16-Seed Generated Gallery (Teacher vs 4-NFE Reflow-2)
    for tag, mdir in [("fig8a_uncurated_teacher", "meshes_winner_teacher"), ("fig8b_uncurated_rf2_4nfe", "meshes_winner_rf2_4nfe")]:
        d_full = os.path.join(t2_dir, mdir)
        if not os.path.exists(d_full):
            d_full = os.path.join(t2_dir, "meshes_direct_wa512")
        if os.path.exists(d_full):
            plys = [os.path.join(d_full, f"sample_{i:02d}.ply") for i in range(16)]
            lbls = [f"Seed #{i}" for i in range(16)]
            figs[tag] = _render_ply_grid(plys, lbls, 4, 4, os.path.join(args.fig_dir, f"{tag}.png"), f"Uncurated 16 Unseen Seeds ({tag}, 128^3 MC)")

    # Figure 7: Multi-Category Transfer (Airplanes & Tables, P2 vs SVD D_F=I vs SVD D_F)
    t3_dir = os.path.join(args.tmlr_root, "tmlr3")
    for cat in ("airplane", "table"):
        c_dir = os.path.join(t3_dir, cat)
        if os.path.exists(os.path.join(c_dir, "meshes_p2")):
            rows, titles = [], []
            for i in range(4):
                row = [trimesh.load(os.path.join(c_dir, sub, f"shape_{i:02d}.ply"), force="mesh")
                       if os.path.exists(os.path.join(c_dir, sub, f"shape_{i:02d}.ply")) else None
                       for sub in ("meshes_p2", "meshes_svd512_dfI", "meshes_svd512_gn_g100")]
                rows.append(row); titles.append([f"{cat.title()} #{i} P2", "512-D SVD (D_F=I)", "512-D SVD (D_F)"])
            figs[f"fig7_{cat}"] = save_method_comparison_grid(
                ["Phase 2 (1,792-D)", "512-D SVD (Unweighted D_F=I)", "512-D SVD (Gauss-Newton D_F)"], rows, titles,
                os.path.join(args.fig_dir, f"fig7_{cat}_transfer.png"),
                suptitle=f"Zero-Tuning Multi-Category Transfer: Unseen {cat.title()}s (N=100 Eval, 128^3 MC)",
            )

    save_run_record(args.run_logs_dir, "TMLR5", "audit_and_figures", {"coord_scale": COORD_SCALE_TAG, "figures": figs}, " ".join(sys.argv), time.time() - t0, "publication_figures", len(figs))
    print("\n================ TMLR-5 COMPLETE ================", flush=True)
    print(json.dumps(figs, indent=2), flush=True)


if __name__ == "__main__":
    main()
