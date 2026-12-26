"""Phase 1 Post-Hoc Audits (Zero Training on Existing Checkpoints + Bounded 1,200-step Val Audit):
  1. Unbiased 20-draw matched-pool TrainNN audit (N_tr=256 vs N_val=256, 2,048-pt CD2)
     + Real-Val calibration (val[16:272]) + Unique-NN ratio across:
       - GlobalDense-7441 (dit_global_dense_7441.pt)
       - 2-Stage p=0.50 (50k) (dit_2stage_gn_p050.pt)
       - 2-Stage p=0.00 (50k) (dit_2stage_gn_p000_50k.pt)
       - Direct-WA-512 (dit_direct_wa512.pt)
     Saves 8-shape NN visual gallery bundles (.npz + Seed-101 PLYs) for p=0.00, p=0.50, Direct-WA-512.
  2. Bounded 1,200-step Chair Phase 2 validation step-parity audit (val[0:128] on WA-1792)
     comparing matched 1,200-step vs existing 1,600-step validation codes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import trimesh

from cfsd.io_utils import get_device_and_amp, load_yaml_config, safe_load
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.models.uncond_dit_1d import UncondSpectralDiT1D, sample_heun_ode
from cfsd.rebuttal.w1_full_eval_and_latency import extract_mesh_narrowband
from cfsd.tmlr.metrics_unitcube import (
    COORD_SCALE_TAG,
    cd_f1_unitcube,
    mesh_topology_stats,
    pairwise_chamfer_unitcube,
    to_unit_cube,
)
from cfsd.tmlr.run_logger import save_run_record
from cfsd.tmlr.tmlr1_full64_rep_and_vae import GlobalDense7441INR, load_all_val_gt_surf, set_seed
from cfsd.tmlr.tmlr2_full64_dit_reflow_edit import build_spectral_transform, inverse_spectral_transform
from cfsd.tmlr.tmlr_tier2_stage1a_warning import matched_pool_train_nn
from cfsd.tmlr.tmlr_tier2_stage1b_calibrations import save_nn_gallery_bundle
from cfsd.trainers.phase2_fitter import fit_batch_cores_and_fp32_fisher


def _sample_seed101_pcs(ema, spec, dec_fn, inr, device="cuda", amp_dtype=torch.bfloat16, export_dir=None):
    if export_dir:
        os.makedirs(export_dir, exist_ok=True)
    g = torch.Generator(device=device).manual_seed(101)
    z0 = torch.randn(256, 512, generator=g, device=device)
    with torch.no_grad():
        z_gen = sample_heun_ode(ema, z0, steps=30, amp_dtype=amp_dtype)
        th_gen = dec_fn(inverse_spectral_transform(z_gen, spec, device=device))
    pcs_uc = []
    for i in range(256):
        m, _, _, _ = extract_mesh_narrowband(inr, th_gen[i:i + 1], res=128, coarse_res=32, amp_dtype=amp_dtype)
        if export_dir and i < 8 and m is not None:
            m.export(os.path.join(export_dir, f"sample_{i:02d}.ply"))
        if m is not None and len(m.faces) > 0:
            pr, _ = trimesh.sample.sample_surface(m, 2048)
            pcs_uc.append(to_unit_cube(pr))
        else:
            pcs_uc.append(np.zeros((2048, 3), dtype=np.float32))
    return np.stack(pcs_uc, axis=0).astype(np.float32)


def _eval_subset_recon(inr, codes, gt, sf, n, device, amp_dtype):
    f1s, cds, c1s, ious = [], [], [], []
    use_amp = (amp_dtype in (torch.float16, torch.bfloat16))
    for i in range(n):
        th = codes[i:i + 1].float().to(device)
        pts_s = sf[i:i + 1, :2048, :3].to(device)
        sdf_s = sf[i:i + 1, :2048, 3:].to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            pr = inr(pts_s, th).float()
        p_in, g_in = (pr < 0.0), (sdf_s < 0.0)
        ious.append(float(((p_in & g_in).float().sum() / (p_in | g_in).float().sum().clamp_min(1.0)).item()) * 100.0)
        m, _, _, _ = extract_mesh_narrowband(inr, th, res=128, coarse_res=32, amp_dtype=amp_dtype)
        u, f1 = cd_f1_unitcube(m, gt[i].numpy())
        f1s.append(f1 * 100.0); cds.append(u * 1e4)
        _, c1, _ = mesh_topology_stats(m); c1s.append(c1 * 100.0)
    return {
        "n": int(n),
        "f1_pct": round(float(np.nanmean(f1s)), 2),
        "ucd2_x1e4": round(float(np.nanmean(cds)), 4),
        "iou_pct": round(float(np.nanmean(ious)), 2),
        "single_comp_pct": round(float(np.mean(c1s)), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--work_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--run_logs_dir", type=str, default=None)
    ap.add_argument("--config", type=str, default="configs/tmlr_uncond.yaml")
    ap.add_argument("--audit_val1200_n", type=int, default=128)
    args = ap.parse_args()

    set_seed(42)
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    run_logs_dir = args.run_logs_dir or os.path.join(args.out_dir, "run_logs")
    device, amp_dtype, _, gpu_name = get_device_and_amp()
    cfg = load_yaml_config(args.config)
    print(f"=== PHASE 1 POST-HOC AUDITS | gpu={gpu_name} amp={amp_dtype} ===", flush=True)

    idx_d = json.load(open(os.path.join(args.data_dir, "dataset_index.json")))
    va_gt, va_sf = load_all_val_gt_surf(idx_d)
    va_un = torch.cat([safe_load(sh["shard_pt"])["unif"].float() for sh in idx_d["splits"]["val"]["shards"]], dim=0)
    tr_gt_all = torch.cat([safe_load(sh["shard_pt"])["gt"].float() for sh in idx_d["splits"]["train"]["shards"]], dim=0)

    rng = np.random.default_rng(2026)
    gt_ref_256_uc = np.stack([to_unit_cube(va_gt[16 + i].numpy()[rng.choice(va_gt.shape[1], 2048, replace=False)]) for i in range(256)], 0).astype(np.float32)
    va_other_256_uc = np.stack([to_unit_cube(va_gt[272 + i].numpy()[rng.choice(va_gt.shape[1], 2048, replace=False)]) for i in range(256)], 0).astype(np.float32)
    tr_gt_all_uc = np.stack([to_unit_cube(tr_gt_all[i].numpy()[rng.choice(tr_gt_all.shape[1], 2048, replace=False)]) for i in range(tr_gt_all.shape[0])], 0).astype(np.float32)

    partial_p = os.path.join(args.out_dir, "partial_results.json")
    if os.path.exists(partial_p):
        results = json.load(open(partial_p))
        results.setdefault("nn_audits_20draw_matched256", {})
        print(f"  [Resume] Loaded partial_results.json keys={list(results.keys())}", flush=True)
    else:
        results = {"coord_scale": COORD_SCALE_TAG, "gpu_name": gpu_name, "nn_audits_20draw_matched256": {}}

    def _save_partial():
        with open(partial_p, "w") as _f:
            json.dump(results, _f, indent=2)

    # Real-Val calibration baseline against both 5,422 and 1,024 train pools
    if "real_val_calibration_5422" not in results:
        results["real_val_calibration_5422"] = matched_pool_train_nn(gt_ref_256_uc, tr_gt_all_uc, va_other_256_uc, n_draws=20, device=device)
        _save_partial()
    if "real_val_calibration_1024" not in results:
        results["real_val_calibration_1024"] = matched_pool_train_nn(gt_ref_256_uc, tr_gt_all_uc[:1024], va_other_256_uc, n_draws=20, device=device)
        _save_partial()
    cal_5422 = results["real_val_calibration_5422"]
    print(f"  [RealValCal 5422] ratio={cal_5422['matched_ratio_tr_over_val']} near={cal_5422['matched_near_copy_pct']}% uniq={cal_5422['matched_unique_nn_ratio']}", flush=True)

    wa_p1 = os.path.join(args.work_dir, "ckpts", "phase1_wa1792.pt")
    d512_p1 = os.path.join(args.work_dir, "ckpts", "phase1_direct_wa512.pt")
    inr_1792 = FastLocalizedINR_V4.from_checkpoint(wa_p1, device=device)
    inr_512 = FastLocalizedINR_V4.from_checkpoint(d512_p1, device=device)
    wa_cands = [
        os.path.join(args.work_dir, "p2_cache", "p2_wa1792", "p2_wa1792_dataset_full.pt"),
        os.path.join(args.work_dir, "p2_cache", "p2_wa1792", "p2_dataset_full_tr43sh_allval.pt"),
        os.path.join(args.work_dir, "p2_cache", "p2_wa1792_dataset_full.pt"),
    ]
    wa_ds_p = next((p for p in wa_cands if os.path.exists(p)), None)
    assert wa_ds_p is not None, f"Missing WA-1792 P2 dataset in {wa_cands}"
    ds_wa = safe_load(wa_ds_p)

    def _load_vae_dec(vae_dir):
        cm_w, cs_w = ds_wa["code_mean"].float(), ds_wa["code_std"].float().clamp_min(1e-5)
        tr_n = ((ds_wa["train_codes"].float() - cm_w) / cs_w).to(device)
        ck_v = safe_load(os.path.join(vae_dir, "best.pt"), map_location=device)
        vae = SVDSkipFisherKLVAE(inr_1792.code_dim, 32, 16, 768, True, -7.0, 512, torch.zeros(512, inr_1792.code_dim), torch.zeros(inr_1792.code_dim, 512)).to(device)
        vae.load_state_dict(ck_v["model_state_dict"]); vae.eval()
        with torch.no_grad():
            tr_z = torch.cat([vae.encode(tr_n[s:s + 256])[0].reshape(-1, 512).cpu() for s in range(0, tr_n.shape[0], 256)])
        cm_d, cs_d = cm_w.to(device), cs_w.to(device)
        return tr_z, (lambda z: vae.decode(z) * cs_d + cm_d)

    # 1a. 2-Stage p=0.50 (50k) & 2-Stage p=0.00 (50k)
    for lbl, vname, dit_candidates in [
        ("2stage_p050_50k", "vae_gn_p050_l3d", [os.path.join(args.work_dir, "tmlr2", "dit_2stage_gn_p050.pt")]),
        ("2stage_p000_50k", "vae_gn_p000_l3d", [
            os.path.join(args.work_dir, "tmlr_rev2", "dit_2stage_gn_p000_50k.pt"),
            os.path.join(args.work_dir, "tmlr2", "dit_2stage_gn_p000.pt"),
        ]),
    ]:
        if lbl in results["nn_audits_20draw_matched256"]:
            print(f"  [Resume] Skipping cached {lbl}", flush=True); continue
        dit_p = next((p for p in dit_candidates if os.path.exists(p)), None)
        vdir = os.path.join(args.work_dir, "tmlr1", vname)
        if not dit_p or not os.path.exists(os.path.join(vdir, "best.pt")):
            print(f"  [SKIP] {lbl}: missing dit or vae", flush=True); continue
        tr_z, dec_fn = _load_vae_dec(vdir)
        sp = build_spectral_transform(tr_z, gn_weights=None, whiten_p=0.0, device=device)
        ck = safe_load(dit_p, map_location=device)
        ema = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=int(ck.get("dim", 384)), depth=int(ck.get("depth", 12)), heads=int(ck.get("heads", 6))).to(device)
        ema.load_state_dict(ck["ema"]); ema.eval()
        pcs = _sample_seed101_pcs(ema, sp, dec_fn, inr_1792, device, amp_dtype, os.path.join(args.out_dir, f"meshes_{lbl}"))
        nm = matched_pool_train_nn(pcs, tr_gt_all_uc, va_other_256_uc, n_draws=20, device=device)
        save_nn_gallery_bundle(pcs, tr_gt_all_uc, os.path.join(args.out_dir, f"nn_gt_{lbl}.npz"), device=device)
        results["nn_audits_20draw_matched256"][lbl] = nm
        _save_partial()
        print(f"  [TrainNN {lbl}] ratio={nm['matched_ratio_tr_over_val']} d_tr={nm['matched_d_tr_mean_x1e3']} near={nm['matched_near_copy_pct']}% uniq={nm['matched_unique_nn_ratio']}", flush=True)

    # 1b. Direct-WA-512 (2,048 ckpt)
    d5_dit_p = os.path.join(args.work_dir, "tmlr2", "dit_direct_wa512.pt")
    d5_sh_dir = os.path.join(args.work_dir, "p2_cache", "p2_direct_wa512", "train")
    if "direct_wa512" not in results["nn_audits_20draw_matched256"] and os.path.exists(d5_dit_p) and os.path.exists(os.path.join(d5_sh_dir, "codes_shard_000.pt")):
        sh_files = sorted(f for f in os.listdir(d5_sh_dir) if f.startswith("codes_shard_") and f.endswith(".pt"))[:16]
        cs_l, fs_l = [], []
        for fn in sh_files:
            sd = safe_load(os.path.join(d5_sh_dir, fn))
            cs_l.append(sd["codes_fp16"].float())
            fs_l.append(sd["fisher_fp32"].float())
        tr_c5 = torch.cat(cs_l, 0); tr_f5 = torch.cat(fs_l, 0)
        cm5, cs5 = tr_c5.mean(0), tr_c5.std(0).clamp_min(1e-5)
        fn5 = (tr_f5 * (cs5 ** 2).unsqueeze(0)).clamp_min(1e-12)
        gn5 = (fn5 / float(fn5.median().item())).pow(0.5).clamp(0.2, 10.0).mean(0)
        sp5 = build_spectral_transform(tr_c5, gn_weights=gn5, whiten_p=0.50, device=device)
        ck5 = safe_load(d5_dit_p, map_location=device)
        ema5 = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=int(ck5.get("dim", 384)), depth=int(ck5.get("depth", 12)), heads=int(ck5.get("heads", 6))).to(device)
        ema5.load_state_dict(ck5["ema"]); ema5.eval()
        pcs5 = _sample_seed101_pcs(ema5, sp5, lambda z: z, inr_512, device, amp_dtype, os.path.join(args.out_dir, "meshes_direct_wa512"))
        nm5 = matched_pool_train_nn(pcs5, tr_gt_all_uc[:tr_c5.shape[0]], va_other_256_uc, n_draws=20, device=device)
        save_nn_gallery_bundle(pcs5, tr_gt_all_uc[:tr_c5.shape[0]], os.path.join(args.out_dir, "nn_gt_direct_wa512.npz"), device=device)
        results["nn_audits_20draw_matched256"]["direct_wa512"] = nm5
        _save_partial()
        print(f"  [TrainNN direct_wa512] ratio={nm5['matched_ratio_tr_over_val']} d_tr={nm5['matched_d_tr_mean_x1e3']} near={nm5['matched_near_copy_pct']}% uniq={nm5['matched_unique_nn_ratio']}", flush=True)

    # 1c. GlobalDense-7441 (N_tr=1,024)
    gd_dir = os.path.join(args.work_dir, "tmlr1", "global_dense_7441")
    gd_dit_p = os.path.join(args.work_dir, "tmlr2", "dit_global_dense_7441.pt")
    if "global_dense_7441" not in results["nn_audits_20draw_matched256"] and os.path.exists(gd_dit_p) and os.path.exists(os.path.join(gd_dir, "vae_gd7441", "best.pt")):
        gd_ck = safe_load(os.path.join(gd_dir, "phase1_global_dense_7441.pt"), map_location=device)
        gd_inr = GlobalDense7441INR().to(device)
        gd_inr.load_state_dict(gd_ck["state_dict"]); gd_inr.eval(); gd_inr.freeze_bases_()
        gd_ds = safe_load(os.path.join(gd_dir, "p2_gd7441_tr8sh.pt"))
        cm_g, cs_g = gd_ds["code_mean"].float(), gd_ds["code_std"].float().clamp_min(1e-5)
        tr_gn = ((gd_ds["train_codes"].float() - cm_g) / cs_g).to(device)
        gd_vae = SVDSkipFisherKLVAE(7441, 32, 16, 768, True, -7.0, 512, torch.zeros(512, 7441), torch.zeros(7441, 512)).to(device)
        gd_vae.load_state_dict(safe_load(os.path.join(gd_dir, "vae_gd7441", "best.pt"), map_location=device)["model_state_dict"]); gd_vae.eval()
        with torch.no_grad():
            tr_zg = torch.cat([gd_vae.encode(tr_gn[s:s + 256])[0].reshape(-1, 512).cpu() for s in range(0, tr_gn.shape[0], 256)])
        sp_g = build_spectral_transform(tr_zg, gn_weights=None, whiten_p=0.0, device=device)
        ckg = safe_load(gd_dit_p, map_location=device)
        emag = UncondSpectralDiT1D(n_tokens=16, tok_dim=32, dim=int(ckg.get("dim", 384)), depth=int(ckg.get("depth", 12)), heads=int(ckg.get("heads", 6))).to(device)
        emag.load_state_dict(ckg["ema"]); emag.eval()
        cm_gd, cs_gd = cm_g.to(device), cs_g.to(device)
        pcsg = _sample_seed101_pcs(emag, sp_g, lambda z: gd_vae.decode(z) * cs_gd + cm_gd, gd_inr, device, amp_dtype, os.path.join(args.out_dir, "meshes_global_dense_7441"))
        nmg = matched_pool_train_nn(pcsg, tr_gt_all_uc[:1024], va_other_256_uc, n_draws=20, device=device)
        results["nn_audits_20draw_matched256"]["global_dense_7441"] = nmg
        _save_partial()
        print(f"  [TrainNN global_dense_7441] ratio={nmg['matched_ratio_tr_over_val']} d_tr={nmg['matched_d_tr_mean_x1e3']} near={nmg['matched_near_copy_pct']}% uniq={nmg['matched_unique_nn_ratio']}", flush=True)

    # Flag p=0.00 vs p=0.50 memorization trade-off explicitly
    auds = results["nn_audits_20draw_matched256"]
    if "2stage_p000_50k" in auds and "2stage_p050_50k" in auds:
        d_near = round(auds["2stage_p000_50k"]["matched_near_copy_pct"] - auds["2stage_p050_50k"]["matched_near_copy_pct"], 2)
        d_ratio = round(auds["2stage_p000_50k"]["matched_ratio_tr_over_val"] - auds["2stage_p050_50k"]["matched_ratio_tr_over_val"], 4)
        results["p000_vs_p050_memorization_delta"] = {"delta_near_copy_pct": d_near, "delta_ratio_tr_over_val": d_ratio, "flag_quality_memorization_tradeoff": bool(d_near >= 3.0 or d_ratio <= -0.03)}

    # 2. Bounded 1,200-step Chair Phase 2 validation step-parity audit (val[0:128] on WA-1792)
    n_aud = int(args.audit_val1200_n)
    if n_aud > 0 and "chair_val_step_parity_audit" not in results:
        print(f"\n--- [Phase 1.2] Chair WA-1792 Val Step-Parity Audit (1,200 vs 1,600 on val[0:{n_aud}]) ---", flush=True)
        wa_mean = safe_load(wa_p1)["train_code_mean"].float().to(device)
        cfg_p2 = dict(cfg["phase2"]); cfg_p2["steps"] = 1200; cfg_p2["lr"] = 2.5e-2
        va_1200, _, _, _, _ = fit_batch_cores_and_fp32_fisher(inr_1792, va_gt[:n_aud], va_sf[:n_aud], va_un[:n_aud], wa_mean, cfg_p2, compute_fisher=False)
        res_1200 = _eval_subset_recon(inr_1792, va_1200, va_gt[:n_aud], va_sf[:n_aud], n_aud, device, amp_dtype)
        res_1600 = _eval_subset_recon(inr_1792, ds_wa["val_codes"][:n_aud], va_gt[:n_aud], va_sf[:n_aud], n_aud, device, amp_dtype)
        results["chair_val_step_parity_audit"] = {
            "n_val": n_aud,
            "val_1200_steps": res_1200,
            "val_1600_steps": res_1600,
            "delta_f1_1200_minus_1600": round(res_1200["f1_pct"] - res_1600["f1_pct"], 2),
            "delta_iou_1200_minus_1600": round(res_1200["iou_pct"] - res_1600["iou_pct"], 2),
        }
        print(f"  [StepParity val[0:{n_aud}]] 1200={res_1200['f1_pct']}% vs 1600={res_1600['f1_pct']}% (delta={results['chair_val_step_parity_audit']['delta_f1_1200_minus_1600']:+.2f} pts)", flush=True)

    save_run_record(run_logs_dir, "PHASE1", "posthoc_audits", results, " ".join(sys.argv), round(time.time() - t0, 2), "shapenetsdf_chair_unitcube", 256)
    print("\n================ PHASE 1 POST-HOC AUDITS COMPLETE ================", flush=True)


if __name__ == "__main__":
    main()
