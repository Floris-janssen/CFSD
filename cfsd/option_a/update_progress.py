"""Sync run_logs/LATEST_*.json into progress_tracking/progress_metrics.json and PROGRESS_DASHBOARD.md."""
import datetime
import json
import os


def _fmt(v, suffix=""):
    return "—" if v is None else f"**{v}{suffix}**"


def sync_progress(repo_root: str = "."):
    logs_dir = os.path.join(repo_root, "run_logs")
    prog_dir = os.path.join(repo_root, "progress_tracking")
    pm_path = os.path.join(prog_dir, "progress_metrics.json")
    dash_path = os.path.join(prog_dir, "PROGRESS_DASHBOARD.md")

    pm = json.load(open(pm_path, encoding="utf-8"))
    pm["last_updated"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")

    def _load(fname):
        p = os.path.join(logs_dir, fname)
        return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None

    kt1 = _load("LATEST_KT1_cifar10_2d_killtest.json")
    kt2 = _load("LATEST_KT2_3d_conceptual_and_vram.json")
    kt3 = _load("LATEST_KT3_3d_full677_and_pruning.json")
    kt4 = _load("LATEST_KT4_3d_uncond_gen_and_seam.json")
    kt5 = _load("LATEST_KT5_multiclass_3d_and_celeba64_2d.json")

    completed = []
    if kt1:
        completed.append("KT-1 (CIFAR-10 2D)")
        m = kt1["metrics"]
        wa1024 = m["models"]["wa_1024"]
        wa512 = m["models"]["wa_512"]
        dit = m["pillar3_2d_uncond_dit"]
        v = m["verdicts"]
        pm["pillar1_reconstruction"]["cifar10_psnr_512d"]["actual"] = wa512["p2_test10k_psnr_db"]
        pm["pillar1_reconstruction"]["cifar10_psnr_512d"]["log_ref"] = "LATEST_KT1_cifar10_2d_killtest.json"
        pm["pillar1_reconstruction"]["cifar10_psnr_1024d"]["actual"] = wa1024["p2_test10k_psnr_db"]
        pm["pillar1_reconstruction"]["cifar10_psnr_1024d"]["log_ref"] = "LATEST_KT1_cifar10_2d_killtest.json"
        pm["pillar2_discriminative"]["cifar10_linear_acc_pct"]["actual"] = wa1024["linear_probe_acc_pct"]
        pm["pillar2_discriminative"]["cifar10_linear_acc_pct"]["log_ref"] = "LATEST_KT1_cifar10_2d_killtest.json"
        pm["pillar2_discriminative"]["cifar10_mlp_acc_pct"]["actual"] = wa1024["mlp_probe_acc_pct"]
        pm["pillar2_discriminative"]["cifar10_mlp_acc_pct"]["log_ref"] = "LATEST_KT1_cifar10_2d_killtest.json"
        pm["pillar3_generation_editing"]["cifar10_uncond_fid_60st"]["actual"] = dit["fid_10k_teacher_59nfe"]
        pm["pillar3_generation_editing"]["cifar10_uncond_fid_60st"]["log_ref"] = "LATEST_KT1_cifar10_2d_killtest.json"
        pm["pillar3_generation_editing"]["cifar10_rf2_nfe4_fid"]["actual"] = dit["fid_10k_reflow2_4nfe"]
        pm["pillar3_generation_editing"]["cifar10_rf2_nfe4_fid"]["log_ref"] = "LATEST_KT1_cifar10_2d_killtest.json"
        pm["stop_conditions"]["stop_a1_2d_failure"] = "TRIGGERED" if v["stop_a1_triggered"] else "PASS"
        pm["stop_conditions"]["stop_c1_feature_concat_parity"] = f"2D:{'TRIGGERED' if v['stop_c1_2d_triggered'] else 'PASS'}"
        pm["stop_conditions"]["stop_c2_matched_mlora_parity"] = f"2D:{'TRIGGERED' if v['stop_c2_2d_triggered'] else 'PASS'}"
        pm["stop_conditions"]["stop_b2_prune_fisher_df"] = f"2D:{'TRIGGERED' if v['stop_b2_2d_triggered'] else 'PASS'}"

    if kt2:
        completed.append("KT-2 (3D Stop C-1/C-2 & VRAM)")
        m = kt2["metrics"]
        v = m["verdicts"]
        pm["phase0_kill_tests"]["chunked_inference_peak_vram_gb"]["actual"] = m["todo1_vram_and_latency"]["infer_narrowband_128_peak_vram_gb"]
        pm["phase0_kill_tests"]["chunked_inference_peak_vram_gb"]["log_ref"] = "LATEST_KT2_3d_conceptual_and_vram.json"
        pm["pillar1_reconstruction"]["midpoint_eikmae_vs_matched_mlora"]["actual"] = m["wa_1792"]["midpoint_eikmae"]
        pm["pillar1_reconstruction"]["midpoint_eikmae_vs_matched_mlora"]["log_ref"] = "LATEST_KT2_3d_conceptual_and_vram.json"
        prev_c1 = pm["stop_conditions"]["stop_c1_feature_concat_parity"]
        prev_c2 = pm["stop_conditions"]["stop_c2_matched_mlora_parity"]
        pm["stop_conditions"]["stop_c1_feature_concat_parity"] = (f"{prev_c1} | " if "2D:" in prev_c1 else "") + f"3D:{'TRIGGERED' if v['stop_c1_3d_triggered'] else 'PASS'}"
        pm["stop_conditions"]["stop_c2_matched_mlora_parity"] = (f"{prev_c2} | " if "2D:" in prev_c2 else "") + f"3D:{'TRIGGERED' if v['stop_c2_3d_triggered'] else 'PASS'}"

    if kt3:
        completed.append("KT-3 (Full 677 & Stop B-1/B-2)")
        m = kt3["metrics"]
        v = m["verdicts"]
        pm["phase0_kill_tests"]["full_677_p2_f1_pct"]["actual"] = v["phase0_p2_all677_f1_pct"]
        pm["phase0_kill_tests"]["full_677_p2_f1_pct"]["log_ref"] = "LATEST_KT3_3d_full677_and_pruning.json"
        pm["phase0_kill_tests"]["non_tuning_661_delta_pts"]["actual"] = v["phase0_val16_vs_661_delta"]
        pm["phase0_kill_tests"]["non_tuning_661_delta_pts"]["log_ref"] = "LATEST_KT3_3d_full677_and_pruning.json"
        pm["phase0_kill_tests"]["full_677_vae_f1_uncond_pct"]["actual"] = v["phase0_uncond_vae_all677_f1_pct"]
        pm["phase0_kill_tests"]["full_677_vae_f1_uncond_pct"]["log_ref"] = "LATEST_KT3_3d_full677_and_pruning.json"
        pm["pillar1_reconstruction"]["chairs_677_f1_pct"]["actual"] = v["phase0_uncond_vae_all677_f1_pct"]
        pm["pillar1_reconstruction"]["chairs_677_f1_pct"]["log_ref"] = "LATEST_KT3_3d_full677_and_pruning.json"
        pm["phase0_kill_tests"]["stage2_vs_direct512_f1_gain_pts"]["actual"] = v["stop_b1_recon_f1_vae_minus_direct512"]
        pm["phase0_kill_tests"]["stage2_vs_direct512_f1_gain_pts"]["log_ref"] = "LATEST_KT3_3d_full677_and_pruning.json"
        pm["phase0_kill_tests"]["fisher_vs_euclid_f1_gain_pts"]["actual"] = v["stop_b2_vae_f1_delta_gn_minus_unweighted"]
        pm["phase0_kill_tests"]["fisher_vs_euclid_f1_gain_pts"]["log_ref"] = "LATEST_KT3_3d_full677_and_pruning.json"
        pm["stop_conditions"]["stop_b1_prune_stage2_vae"] = "TRIGGERED (DELETE VAE)" if v["stop_b1_triggered"] else "PASS (KEEP VAE)"
        prev_b2 = pm["stop_conditions"]["stop_b2_prune_fisher_df"]
        pm["stop_conditions"]["stop_b2_prune_fisher_df"] = (f"{prev_b2} | " if "2D:" in prev_b2 else "") + f"3D:{'TRIGGERED (DELETE D_F)' if v['stop_b2_3d_triggered'] else 'PASS (KEEP D_F)'}"

    if kt4:
        completed.append("KT-4 (3D Uncond Gen & Seam Polish)")
        m = kt4["metrics"]
        v = m["verdicts"]
        pm["pillar3_generation_editing"]["chairs_n256_1nna_pct"]["actual"] = v["teacher_1nna_pct"]
        pm["pillar3_generation_editing"]["chairs_n256_1nna_pct"]["log_ref"] = "LATEST_KT4_3d_uncond_gen_and_seam.json"
        pm["pillar3_generation_editing"]["chairs_n256_cov_pct"]["actual"] = v["teacher_cov_pct"]
        pm["pillar3_generation_editing"]["chairs_n256_cov_pct"]["log_ref"] = "LATEST_KT4_3d_uncond_gen_and_seam.json"
        pm["pillar3_generation_editing"]["chairs_n256_1comp_pct"]["actual"] = v["teacher_1comp_pct"]
        pm["pillar3_generation_editing"]["chairs_n256_1comp_pct"]["log_ref"] = "LATEST_KT4_3d_uncond_gen_and_seam.json"
        pm["pillar3_generation_editing"]["chairs_3d_swap_1comp_pct"]["actual"] = v["seam_polish_1comp_pct"]
        pm["pillar3_generation_editing"]["chairs_3d_swap_1comp_pct"]["log_ref"] = "LATEST_KT4_3d_uncond_gen_and_seam.json"
        pm["stop_conditions"]["stop_a2_3d_gen_ceiling"] = "TRIGGERED" if v["stop_a2_triggered"] else ("PASS (ICLR)" if v["iclr_stop_a2_target_pass"] else "BORDERLINE (65-70%)")

    if kt5:
        completed.append("KT-5 (5-Class 3D & CelebA-64 2D)")
        m = kt5["metrics"]
        if "shapenet_5class_3d" in m:
            s5 = m["shapenet_5class_3d"]
            pm["pillar1_reconstruction"]["multicat_5class_p2_f1_pct"]["actual"] = s5["mean_5class_f1_pct"]
            pm["pillar1_reconstruction"]["multicat_5class_p2_f1_pct"]["log_ref"] = "LATEST_KT5_multiclass_3d_and_celeba64_2d.json"
            pm["pillar2_discriminative"]["shapenet_5class_acc_pct"]["actual"] = max(s5["linear_probe_acc_pct"], s5["mlp_probe_acc_pct"])
            pm["pillar2_discriminative"]["shapenet_5class_acc_pct"]["log_ref"] = "LATEST_KT5_multiclass_3d_and_celeba64_2d.json"
        if "celeba64_2d" in m and "test_psnr_db" in m["celeba64_2d"]:
            c64 = m["celeba64_2d"]
            pm["pillar1_reconstruction"]["celeba64_psnr_1024d"]["actual"] = c64["test_psnr_db"]
            pm["pillar1_reconstruction"]["celeba64_psnr_1024d"]["log_ref"] = "LATEST_KT5_multiclass_3d_and_celeba64_2d.json"
            pm["pillar2_discriminative"]["celeba64_attr_acc_pct"]["actual"] = c64["attr_linear_probe_acc_pct"]
            pm["pillar2_discriminative"]["celeba64_attr_acc_pct"]["log_ref"] = "LATEST_KT5_multiclass_3d_and_celeba64_2d.json"

    pm["current_week"] = "Completed: " + (", ".join(completed) if completed else "Initializing")
    with open(pm_path, "w", encoding="utf-8") as f:
        json.dump(pm, f, indent=2)

    p0 = pm["phase0_kill_tests"]
    p1 = pm["pillar1_reconstruction"]
    p2 = pm["pillar2_discriminative"]
    p3 = pm["pillar3_generation_editing"]
    sc = pm["stop_conditions"]

    md = f"""# Option A Progress Dashboard (Live Target vs. Actual Tracker)

**Master Plan:** `option_a_master_plan_iclr_neurips_main_track.md`
**Last Updated:** `{pm['last_updated']}`
**Status:** `{pm['current_week']}`
**Lean 4 Status:** PERMANENTLY EXCLUDED
**Purity Rule:** 100% Unconditional (Zero Flan-T5, Zero OpenCLIP, Zero APG, Zero Composite Quality Score)

---

## 1. Stop Conditions & Architectural Pruning Verdicts

| Stop ID | Trigger Criterion | Status / Verdict |
|---|---|---|
| **Stop A-1 (2D Gate)** | CIFAR-10 1,024-D WA `< 28.0 dB` PSNR OR `< 68.0%` acc | **{sc['stop_a1_2d_failure']}** |
| **Stop A-2 (3D Gen Gate)** | Chairs 3-seed `N=256` `128^3` `< 65.0%` 1-Comp OR `> 60.0%` 1-NNA | **{sc['stop_a2_3d_gen_ceiling']}** |
| **Stop B-1 (Prune VAE)** | Direct 512-D WA within `<= 1.0 pt` F@1% & `<= 2.0 pts` gen | **{sc['stop_b1_prune_stage2_vae']}** |
| **Stop B-2 (Prune D_F)** | Unweighted `D_F=I` within `<= 0.5 pt` F@1% & `<= 0.3 dB` PSNR | **{sc['stop_b2_prune_fisher_df']}** |
| **Stop C-1 (Feature Concat)** | Spatial Feature-Concat within `<= 1.0 pt` 3D / `<= 0.5 dB` 2D / `<= 1.0%` acc | **{sc['stop_c1_feature_concat_parity']}** |
| **Stop C-2 (Matched mLoRA)** | Pretrained Bilinear `mLoRA-Asym` within `1.2x` Midpoint & equal recon | **{sc['stop_c2_matched_mlora_parity']}** |

---

## 2. Phase 0: Mandatory 3D Kill-Tests & Hygiene

| Metric | TMLR Floor | ICLR Target | Actual Measured | Log Ref |
|---|---|---|---|---|
| Full `N=677` Phase 2 F@1% | >= 88.0% | >= 90.0% | {_fmt(p0['full_677_p2_f1_pct']['actual'], '%')} | `{p0['full_677_p2_f1_pct']['log_ref']}` |
| `Val[0:16]` vs `Val[16:677]` (`N=661`) delta | <= 1.0 pt | <= 1.0 pt | {_fmt(p0['non_tuning_661_delta_pts']['actual'], ' pts')} | `{p0['non_tuning_661_delta_pts']['log_ref']}` |
| Full `N=677` Uncond Stage 2 VAE F@1% | >= 82.0% | >= 85.0% | {_fmt(p0['full_677_vae_f1_uncond_pct']['actual'], '%')} | `{p0['full_677_vae_f1_uncond_pct']['log_ref']}` |
| Stage 2 VAE vs Direct 512-D WA gain | Prune if <= 1.0 pt | >= +2.5 pts | {_fmt(p0['stage2_vs_direct512_f1_gain_pts']['actual'], ' pts')} | `{p0['stage2_vs_direct512_f1_gain_pts']['log_ref']}` |
| Gauss-Newton `D_F` vs `D_F=I` F@1% gain | Prune if <= 0.5 pt | >= +2.0 pts | {_fmt(p0['fisher_vs_euclid_f1_gain_pts']['actual'], ' pts')} | `{p0['fisher_vs_euclid_f1_gain_pts']['log_ref']}` |
| Chunked Uncond Inference Peak VRAM | < 4.0 GB | < 2.5 GB | {_fmt(p0['chunked_inference_peak_vram_gb']['actual'], ' GB')} | `{p0['chunked_inference_peak_vram_gb']['log_ref']}` |

---

## 3. Pillar 1 (Reconstruction & Interpolation), Pillar 2 (Classification), Pillar 3 (Generation & Editing)

| Pillar | Benchmark & Metric | Target | Actual Measured | Log Ref |
|---|---|---|---|---|
| **Pillar 1 (2D)** | CIFAR-10 Test PSNR (512-D WA) | >= 30.0 dB | {_fmt(p1['cifar10_psnr_512d']['actual'], ' dB')} | `{p1['cifar10_psnr_512d']['log_ref']}` |
| **Pillar 1 (2D)** | CIFAR-10 Test PSNR (1,024-D WA) | >= 33.0 dB (Stop < 28) | {_fmt(p1['cifar10_psnr_1024d']['actual'], ' dB')} | `{p1['cifar10_psnr_1024d']['log_ref']}` |
| **Pillar 1 (2D)** | CelebA-64 Test PSNR (1,024-D WA) | >= 29.0 dB | {_fmt(p1['celeba64_psnr_1024d']['actual'], ' dB')} | `{p1['celeba64_psnr_1024d']['log_ref']}` |
| **Pillar 1 (3D)** | ShapeNet Chairs `N=677` F@1% | >= 85.0% | {_fmt(p1['chairs_677_f1_pct']['actual'], '%')} | `{p1['chairs_677_f1_pct']['log_ref']}` |
| **Pillar 1 (3D)** | ShapeNet 5-Class Mean P2 F@1% | >= 85.0% | {_fmt(p1['multicat_5class_p2_f1_pct']['actual'], '%')} | `{p1['multicat_5class_p2_f1_pct']['log_ref']}` |
| **Pillar 1 (3D)** | Midpoint EikMAE (`test[0:64]`, vs matched mLoRA) | <= 0.18 | {_fmt(p1['midpoint_eikmae_vs_matched_mlora']['actual'])} | `{p1['midpoint_eikmae_vs_matched_mlora']['log_ref']}` |
| **Pillar 2 (2D)** | CIFAR-10 Linear Probe (50k -> 10k) | >= 72.0% (Stop < 68) | {_fmt(p2['cifar10_linear_acc_pct']['actual'], '%')} | `{p2['cifar10_linear_acc_pct']['log_ref']}` |
| **Pillar 2 (2D)** | CIFAR-10 2-Layer MLP Probe (50k -> 10k) | >= 78.0% | {_fmt(p2['cifar10_mlp_acc_pct']['actual'], '%')} | `{p2['cifar10_mlp_acc_pct']['log_ref']}` |
| **Pillar 2 (2D)** | CelebA-64 40-Attribute Linear Probe | >= 88.0% | {_fmt(p2['celeba64_attr_acc_pct']['actual'], '%')} | `{p2['celeba64_attr_acc_pct']['log_ref']}` |
| **Pillar 2 (3D)** | ShapeNet 5-Class Linear/MLP Probe | >= 90.0% | {_fmt(p2['shapenet_5class_acc_pct']['actual'], '%')} | `{p2['shapenet_5class_acc_pct']['log_ref']}` |
| **Pillar 3 (2D)** | CIFAR-10 Uncond 10k FID (Teacher 59 NFE) | <= 25.0 | {_fmt(p3['cifar10_uncond_fid_60st']['actual'])} | `{p3['cifar10_uncond_fid_60st']['log_ref']}` |
| **Pillar 3 (2D)** | CIFAR-10 Uncond 10k FID (Reflow-2 4 NFE) | <= 28.0 | {_fmt(p3['cifar10_rf2_nfe4_fid']['actual'])} | `{p3['cifar10_rf2_nfe4_fid']['log_ref']}` |
| **Pillar 3 (3D)** | Chairs 3-Seed `N=256` `128^3` 1-NNA | 47.0 - 55.0% | {_fmt(p3['chairs_n256_1nna_pct']['actual'], '%')} | `{p3['chairs_n256_1nna_pct']['log_ref']}` |
| **Pillar 3 (3D)** | Chairs 3-Seed `N=256` `128^3` COV | >= 50.0% | {_fmt(p3['chairs_n256_cov_pct']['actual'], '%')} | `{p3['chairs_n256_cov_pct']['log_ref']}` |
| **Pillar 3 (3D)** | Chairs 3-Seed `N=256` `128^3` 1-Comp% | >= 70.0% (Stop < 65) | {_fmt(p3['chairs_n256_1comp_pct']['actual'], '%')} | `{p3['chairs_n256_1comp_pct']['log_ref']}` |
| **Pillar 3 (3D)** | Chairs 3D Anchor Swap + 30-Step Seam Polish 1-Comp% | >= 50.0% | {_fmt(p3['chairs_3d_swap_1comp_pct']['actual'], '%')} | `{p3['chairs_3d_swap_1comp_pct']['log_ref']}` |
"""
    with open(dash_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"[PROGRESS SYNCED] Updated {pm_path} and {dash_path}")


if __name__ == "__main__":
    sync_progress(".")
