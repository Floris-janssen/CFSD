"""TMLR-3 (Stage 2B Upgraded): Zero-Tuning Multi-Category Transfer (Airplanes & Tables, 1,000 train / 100 unseen val each).

Runs the EXACT Chair Phase 1 / Phase 2 / DiT config (zero hyperparameter changes, zero category-specific heuristics)
on Airplanes and Tables from EPFL-IVRL/ShapeNetSDF, standardized to unit_cube_[-0.5,0.5]:
  - 12,000 Phase 1 steps on 1,000 train shapes per category.
  - EQUAL 1,200/1,200-step Phase 2 fitting on 1,000 train + 100 unseen val shapes (exact FP32 Rademacher GN).
  - Logs N=100 unseen val: Phase 2 F@1% (sym 16k), uCD2, IoU%, 1-Comp%, Main-Comp >=99%,
    Midpoint EikMAE (32 disjoint pairs), geometric octant locality leak, max ||W_base||_F,
    and Zero-VAE 512-D SVD ValVar% & F@1% for BOTH D_F=I and GN gamma=0.50 & 1.00.
  - Trains a 50k unconditional 1D Flow Matching DiT (p=0.00 over 512-D GN-SVD latent, explicit amp_dtype)
    and evaluates 3-seed N=100 (ddof=1) + matched-pool TrainNN + exports 8 uncurated generated PLYs!
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import trimesh

from cfsd.io_utils import cleanup_gpu, get_device_and_amp, load_yaml_config, safe_load, safe_torch_save
from cfsd.metrics import surface_eikonal_mae
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.option_a.kt1_cifar10_2d import sample_heun_ode
from cfsd.option_a.logger import peak_vram_gb, reset_vram, save_run_record
from cfsd.rebuttal.prepare_hf_dataset import cache_category_splits
from cfsd.rebuttal.w1_full_eval_and_latency import extract_mesh_narrowband
from cfsd.tmlr.metrics_unitcube import (
    COORD_SCALE_TAG,
    cd_f1_unitcube,
    compute_mmd_cov_1nna_unitcube,
    mesh_topology_stats,
    pairwise_chamfer_unitcube,
    to_unit_cube,
    voxel_jsd_28_unitcube,
)
from cfsd.tmlr.tmlr2_full64_dit_reflow_edit import build_spectral_transform, inverse_spectral_transform, train_uncond_dit
from cfsd.tmlr.tmlr_tier2_stage1a_warning import matched_pool_train_nn
from cfsd.trainers.phase1_trainer import train_phase1_v4
from cfsd.trainers.phase2_fitter import fit_batch_cores_and_fp32_fisher


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_n_from_split(idx_d: dict, split: str, n_need: int):
    gts, sfs, uns = [], [], []
    tot = 0
    for sh in idx_d["splits"][split]["shards"]:
        d = safe_load(sh["shard_pt"])
        gts.append(d["gt"].float()); sfs.append(d["surf"].float()); uns.append(d["unif"].float())
        tot += d["gt"].shape[0]
        if tot >= n_need:
            break
    return torch.cat(gts)[:n_need], torch.cat(sfs)[:n_need], torch.cat(uns)[:n_need]


def eval_100_unitcube(inr, codes: torch.Tensor, gt_v, sf_v, tag: str, export_dir: str = None,
                      device="cuda", amp_dtype=torch.bfloat16):
    N = codes.shape[0]
    f1s, cds, ious, c1s, g99s, mcs, eiks = [], [], [], [], [], [], []
    use_amp = (amp_dtype in (torch.float16, torch.bfloat16))
    if export_dir:
        os.makedirs(export_dir, exist_ok=True)
    for i in range(N):
        th = codes[i:i + 1].float().to(device)
        pts_s = sf_v[i:i + 1, :2048, :3].to(device)
        sdf_s = sf_v[i:i + 1, :2048, 3:].to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            pred_s = inr(pts_s, th).float()
        p_in, g_in = (pred_s < 0.0), (sdf_s < 0.0)
        ious.append(float(((p_in & g_in).float().sum() / (p_in | g_in).float().sum().clamp_min(1.0)).item()))

        m, _, _, _ = extract_mesh_narrowband(inr, th, res=128, coarse_res=32, amp_dtype=amp_dtype)
        if export_dir and i < 8 and m is not None:
            m.export(os.path.join(export_dir, f"shape_{i:02d}.ply"))
        u, f1 = cd_f1_unitcube(m, gt_v[i].numpy())
        f1s.append(f1 * 100.0); cds.append(u)
        nc, c1, g99 = mesh_topology_stats(m)
        c1s.append(c1); g99s.append(g99); mcs.append(float(nc))
        if i % 2 == 0 and m is not None and len(m.faces) > 0:
            ps_m, _ = trimesh.sample.sample_surface(m, 1024)
            eiks.append(float(surface_eikonal_mae(inr, th, ps_m)))
    res = {
        "n": N,
        "f1_pct": round(float(np.nanmean(f1s)), 2),
        "f1_std": round(float(np.nanstd(f1s, ddof=1)), 2),
        "ucd2_x1e4": round(float(np.nanmean(cds)) * 1e4, 4),
        "iou_pct": round(float(np.nanmean(ious)) * 100.0, 2),
        "single_comp_pct": round(float(np.mean(c1s)) * 100.0, 2),
        "main_comp_ge99pct": round(float(np.mean(g99s)) * 100.0, 2),
        "mean_components": round(float(np.mean(mcs)), 3),
        "surface_eikmae": round(float(np.nanmean(eiks)), 4),
    }
    print(f"  [{tag} N={N}] F@1%={res['f1_pct']}% IoU={res['iou_pct']}% 1C={res['single_comp_pct']}% Eik={res['surface_eikmae']}", flush=True)
    return res


def geometric_octant_locality_leak(inr, va_c, gt_v, device="cuda", amp_dtype=torch.bfloat16):
    """Category-agnostic locality leak: perturb anchor m=0 only, measure |dSDF| far (>0.65) vs near (<0.25) mu_0."""
    with torch.no_grad():
        mu0 = inr.anchors_mu[0].clamp(-0.90, 0.90).detach().view(1, 1, 3)
        th_a = va_c[:16].float().to(device)
        th_b = th_a.clone()
        kg = inr.k_global
        kl = inr.k_local
        th_b[:, kg:kg + kl] = th_b[:, kg:kg + kl] + 0.5 * torch.randn_like(th_b[:, kg:kg + kl])
        pts = gt_v[:16, ::8, :].to(device)
        dist = (pts - mu0).norm(dim=-1)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype in (torch.float16, torch.bfloat16))):
            diff = (inr(pts, th_b).float() - inr(pts, th_a).float()).abs().squeeze(-1)
        near = diff[dist < 0.25].mean().item() if (dist < 0.25).any() else 1e-6
        far = diff[dist > 0.65].mean().item() if (dist > 0.65).any() else 0.0
    return round(float(far / max(near, 1e-6)), 4)


def run_category(cat: str, work_root: str, out_root: str, cfg: dict, dit_steps: int = 50000,
                 device="cuda", amp_dtype=torch.bfloat16):
    t0 = time.time()
    cat_out = os.path.join(out_root, cat)
    os.makedirs(cat_out, exist_ok=True)
    rep_p = os.path.join(cat_out, f"{cat}_report.json")
    if os.path.exists(rep_p):
        print(f"  [TMLR-3:{cat}] Loaded cached report.", flush=True)
        return json.load(open(rep_p))

    print(f"\n================ TMLR-3 Zero-Tuning Transfer: {cat.upper()} (1,000 train / 100 val) ================", flush=True)
    idx_d = cache_category_splits(cat, work_root, max_train=1100, max_val=150, max_test=150)
    tr_gt, tr_sf, tr_un = load_n_from_split(idx_d, "train", 1000)
    va_sp = "val" if "val" in idx_d["splits"] and len(idx_d["splits"]["val"]["shards"]) > 0 else "test"
    va_gt, va_sf, va_un = load_n_from_split(idx_d, va_sp, 100)
    print(f"  Loaded {cat}: train={tr_gt.shape[0]}, unseen {va_sp}={va_gt.shape[0]}", flush=True)

    # Exact Chair Phase 1 config (zero hyperparameter changes, 12,000 steps)
    p1_ckpt = os.path.join(cat_out, f"phase1_{cat}_12k.pt")
    reset_vram()
    if not os.path.exists(p1_ckpt):
        train_phase1_v4(tr_gt, tr_sf, tr_un, cfg["phase1"], p1_ckpt, latest_path=os.path.join(cat_out, "p1_latest.pt"), device=device)
    p1_vram = peak_vram_gb()
    p1_ck = safe_load(p1_ckpt)
    max_wbase_fro = max(p1_ck.get("final_metrics", {}).get("w_base_fro", [0.0]))
    fast_inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
    init_mean = p1_ck["train_code_mean"].float().to(device)

    # Equal 1,200/1,200 Phase 2 fitting (eliminating train/val step asymmetry!)
    p2_cache = os.path.join(cat_out, f"p2_{cat}_1000tr_100va_eq1200.pt")
    if os.path.exists(p2_cache):
        p2 = safe_load(p2_cache)
    else:
        cfg_p2 = dict(cfg["phase2"])
        cfg_p2["steps"] = 1200; cfg_p2["lr"] = 2.5e-2; cfg_p2["fisher_probes"] = 6
        def _fit_all(g_x, s_x, u_x, tag):
            cs_l, fs_l = [], []
            for st in range(0, g_x.shape[0], 100):
                en = min(g_x.shape[0], st + 100)
                tb, fb, _, _, _ = fit_batch_cores_and_fp32_fisher(fast_inr, g_x[st:en], s_x[st:en], u_x[st:en], init_mean, cfg_p2, compute_fisher=True)
                cs_l.append(tb.half()); fs_l.append(fb.float())
                print(f"  [TMLR-3:{cat} P2 {tag}] {en}/{g_x.shape[0]}", flush=True)
            return torch.cat(cs_l), torch.cat(fs_l)
        tr_c, tr_f = _fit_all(tr_gt, tr_sf, tr_un, "train")
        va_c, va_f = _fit_all(va_gt, va_sf, va_un, "val")
        p2 = {"tr_c": tr_c, "tr_f": tr_f, "va_c": va_c, "va_f": va_f}
        safe_torch_save(p2, p2_cache)

    tr_c, va_c = p2["tr_c"].float(), p2["va_c"].float()
    cm, cs = tr_c.mean(0), tr_c.std(0).clamp_min(1e-5)
    tr_norm, va_norm = (tr_c - cm) / cs, (va_c - cm) / cs
    tr_fn = (p2["tr_f"].float() * (cs ** 2).unsqueeze(0)).clamp_min(1e-12)
    med = float(tr_fn.median().item())
    f_raw = (tr_fn / max(med, 1e-12)).mean(dim=0).clamp(0.04, 100.0)

    # 1. Phase 2 eval + geometric locality leak
    p2_res = eval_100_unitcube(fast_inr, va_c, va_gt, va_sf, f"{cat}-P2-1792", os.path.join(cat_out, "meshes_p2"), device, amp_dtype)
    leak_ratio = geometric_octant_locality_leak(fast_inr, va_c, va_gt, device, amp_dtype)

    # 2. 32 disjoint linear midpoints
    mid_wt, mid_1c, mid_eik = [], [], []
    for k in range(32):
        tm = 0.5 * (va_c[k:k + 1] + va_c[k + 32:k + 33]).to(device)
        mm, _, _, _ = extract_mesh_narrowband(fast_inr, tm, res=128, coarse_res=32, amp_dtype=amp_dtype)
        if mm is not None and len(mm.faces) > 0:
            mid_wt.append(1.0)
            _, c1, _ = mesh_topology_stats(mm); mid_1c.append(c1)
            ps_m, _ = trimesh.sample.sample_surface(mm, 1024)
            mid_eik.append(float(surface_eikonal_mae(fast_inr, tm, ps_m)))
        else:
            mid_wt.append(0.0); mid_1c.append(0.0)

    # 3. Zero-VAE 512-D SVD: D_F=I vs gn_gamma=0.50 vs gn_gamma=1.00
    svd_res = {}
    V512_gn, df_gn = None, None
    for g_lbl, gamma in [("svd512_dfI", 0.0), ("svd512_gn_g050", 0.50), ("svd512_gn_g100", 1.00)]:
        d_f = torch.ones_like(f_raw) if gamma == 0.0 else f_raw.pow(gamma).clamp(0.2, 10.0).sqrt()
        _, _, Vh = torch.linalg.svd(tr_norm.to(device) * d_f.unsqueeze(0).to(device), full_matrices=False)
        V512 = Vh[:512].cpu()
        if gamma == 0.50:
            V512_gn, df_gn = V512, d_f.unsqueeze(0)
        w_cpu = d_f.unsqueeze(0)
        va_w = va_norm * w_cpu
        va_proj_w = (va_w @ V512.T) @ V512
        val_var = round(100.0 * float((va_proj_w ** 2).sum().item()) / max(float((va_w ** 2).sum().item()), 1e-12), 2)
        va_hat = (va_proj_w / w_cpu) * cs + cm
        exp_d = os.path.join(cat_out, f"meshes_{g_lbl}") if gamma in (0.0, 0.50) else None
        mr = eval_100_unitcube(fast_inr, va_hat, va_gt, va_sf, f"{cat}-{g_lbl}", exp_d, device, amp_dtype)
        mr["val_var_512_pct"] = val_var
        svd_res[g_lbl] = mr

    # 4. Unconditional 50k 1D DiT (p=0.00 over 512-D GN-SVD latent) + 3-seed N=100 (ddof=1)
    tr_z512 = (tr_norm * df_gn) @ V512_gn.T
    spec = build_spectral_transform(tr_z512, gn_weights=None, whiten_p=0.0, device=device)
    ema, dit_wall, dit_vram = train_uncond_dit(
        spec["Z_norm"], spec["w_energy"], os.path.join(cat_out, f"dit_{cat}_50k.pt"),
        f"DiT-{cat}-50k", steps=dit_steps, dim=384, depth=12, heads=6, batch_size=128,
        device=device, amp_dtype=amp_dtype,
    )
    V512_d, df_d, cm_d, cs_d = V512_gn.to(device), df_gn.to(device), cm.to(device), cs.to(device)
    dec_fn = lambda z: ((z @ V512_d) / df_d) * cs_d + cm_d
    rng = np.random.default_rng(2026)
    gt_ref_100_uc = np.stack([to_unit_cube(va_gt[i].numpy()[rng.choice(va_gt.shape[1], 2048, replace=False)]) for i in range(100)], 0).astype(np.float32)
    tr_gt_uc = np.stack([to_unit_cube(tr_gt[i].numpy()[rng.choice(tr_gt.shape[1], 2048, replace=False)]) for i in range(1000)], 0).astype(np.float32)
    M_rr = pairwise_chamfer_unitcube(gt_ref_100_uc, gt_ref_100_uc, device=device)
    gen_dir = os.path.join(cat_out, "meshes_gen")
    os.makedirs(gen_dir, exist_ok=True)
    seed_m, pcs_s101 = [], None
    for seed in (101, 202, 303):
        g = torch.Generator(device=device).manual_seed(seed)
        z0 = torch.randn(100, 512, generator=g, device=device)
        z_gen = sample_heun_ode(ema, z0, steps=30, amp_dtype=amp_dtype)
        th_gen = dec_fn(inverse_spectral_transform(z_gen, spec, device=device))
        pcs_uc, c1s, g99s, eiks = [], [], [], []
        for i in range(100):
            m, _, _, _ = extract_mesh_narrowband(fast_inr, th_gen[i:i + 1], res=128, coarse_res=32, amp_dtype=amp_dtype)
            if seed == 101 and i < 8 and m is not None:
                m.export(os.path.join(gen_dir, f"sample_{i:02d}.ply"))
            if m is not None and len(m.faces) > 0:
                pr, _ = trimesh.sample.sample_surface(m, 2048)
                pcs_uc.append(to_unit_cube(pr))
                _, c1, g99 = mesh_topology_stats(m); c1s.append(c1); g99s.append(g99)
                if i % 4 == 0:
                    eiks.append(float(surface_eikonal_mae(fast_inr, th_gen[i:i + 1], pr[:1024])))
            else:
                pcs_uc.append(np.zeros((2048, 3), dtype=np.float32)); c1s.append(0.0); g99s.append(0.0)
        pcs_uc = np.stack(pcs_uc, 0)
        if seed == 101:
            pcs_s101 = pcs_uc
        mmd, cov, nna = compute_mmd_cov_1nna_unitcube(pairwise_chamfer_unitcube(pcs_uc, pcs_uc, device), M_rr, pairwise_chamfer_unitcube(pcs_uc, gt_ref_100_uc, device))
        jsd = voxel_jsd_28_unitcube(pcs_uc, gt_ref_100_uc)
        seed_m.append({"seed": seed, "1nna_pct": round(nna * 100, 2), "cov_pct": round(cov * 100, 2), "mmd_x1e3": round(mmd * 1e3, 4),
                       "voxel_jsd_28": round(jsd, 5), "single_comp_pct": round(float(np.mean(c1s)) * 100, 2),
                       "surface_eikmae": round(float(np.nanmean(eiks)), 4)})
    gen_res = {
        "eval_n": 100, "std_ddof": 1, "dit_steps": dit_steps, "dit_vram_gb": dit_vram,
        "mean_1nna_pct": round(float(np.mean([s["1nna_pct"] for s in seed_m])), 2),
        "std_1nna_pct": round(float(np.std([s["1nna_pct"] for s in seed_m], ddof=1)), 2),
        "mean_cov_pct": round(float(np.mean([s["cov_pct"] for s in seed_m])), 2),
        "std_cov_pct": round(float(np.std([s["cov_pct"] for s in seed_m], ddof=1)), 2),
        "mean_mmd_x1e3": round(float(np.mean([s["mmd_x1e3"] for s in seed_m])), 4),
        "mean_jsd": round(float(np.mean([s["voxel_jsd_28"] for s in seed_m])), 5),
        "mean_single_comp_pct": round(float(np.mean([s["single_comp_pct"] for s in seed_m])), 2),
        "std_single_comp_pct": round(float(np.std([s["single_comp_pct"] for s in seed_m], ddof=1)), 2),
        "mean_eikmae": round(float(np.mean([s["surface_eikmae"] for s in seed_m])), 4),
        "per_seed": seed_m,
    }
    nn_m = matched_pool_train_nn(pcs_s101, tr_gt_uc, gt_ref_100_uc, n_draws=20, device=device)
    print(f"  [{cat} GEN 3x100] 1-NNA={gen_res['mean_1nna_pct']}±{gen_res['std_1nna_pct']}% COV={gen_res['mean_cov_pct']}% 1C={gen_res['mean_single_comp_pct']}% | leak={leak_ratio}", flush=True)

    rep = {
        "category": cat, "coord_scale": COORD_SCALE_TAG, "train_n": int(tr_gt.shape[0]), "eval_n": int(va_gt.shape[0]),
        "equal_p2_steps": 1200, "max_wbase_fro": round(float(max_wbase_fro), 3), "p1_peak_vram_gb": p1_vram,
        "geometric_octant_leak": leak_ratio, "phase2_100": p2_res,
        "midpoints_32": {"wt_pct": round(float(np.mean(mid_wt)) * 100.0, 1), "1comp_pct": round(float(np.mean(mid_1c)) * 100.0, 1), "eikmae": round(float(np.nanmean(mid_eik)), 4)},
        "zero_vae_svd512": svd_res, "gen_3seed100_ddof1": gen_res, "nn_audit": nn_m,
        "wall_sec": round(time.time() - t0, 2),
    }
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    del fast_inr
    cleanup_gpu()
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_root", type=str, default="/content/work")
    ap.add_argument("--out_dir", type=str, default="/content/work/tmlr_phase1/tmlr3")
    ap.add_argument("--run_logs_dir", type=str, default="/content/work/run_logs")
    ap.add_argument("--config", type=str, default="configs/tmlr_uncond.yaml")
    ap.add_argument("--dit_steps", type=int, default=50000)
    args = ap.parse_args()

    set_seed(42)
    os.makedirs(args.out_dir, exist_ok=True)
    device, amp_dtype, _, _ = get_device_and_amp()
    cfg = load_yaml_config(args.config)
    t_total = time.time()

    res = {}
    for cat in ("airplane", "table"):
        res[cat] = run_category(cat, args.work_root, args.out_dir, cfg, args.dit_steps, device, amp_dtype)

    save_run_record(args.run_logs_dir, "TMLR3", "multicat_airplane_table_1000_100", res, " ".join(sys.argv), time.time() - t_total, "shapenetsdf_airplane_table_100", 100)
    print("\n================ TMLR-3 COMPLETE ================", flush=True)


if __name__ == "__main__":
    main()
