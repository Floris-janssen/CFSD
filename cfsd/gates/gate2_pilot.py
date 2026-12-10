"""
Gate 2: Pilot Fit (~850 chairs) -> Zero-Training 512-D Fisher-SVD Projection Floor,
Multi-Rank Spectrum, Fisher Health Audit, and Semantic Clustering Diagnostics.
Prevents scaling Phase 2 to 5,422 chairs on a manifold that fails 512-D compression.
"""
import argparse
import json
import os
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from cfsd.io_utils import RegistryV4, get_device_and_amp, get_git_commit, load_yaml_config, safe_json_save, safe_load, safe_torch_save
from cfsd.metrics import cd_f1_pair, effective_rank, extract_mesh_mc, surface_eikonal_mae
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.render import save_shaded_gallery
from cfsd.trainers.phase2_fitter import fit_batch_cores_and_fp32_fisher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v4_default.yaml")
    ap.add_argument("--drive_root", required=True)
    ap.add_argument("--n_train_shards", type=int, default=10, help="10 shards ~ 850 chairs for low-variance 512-D SVD")
    ap.add_argument("--n_val_shards", type=int, default=2, help="2 val shards ~ 170 unseen val chairs for low-variance Gate 2 eval")
    args = ap.parse_args()

    cfg = load_yaml_config(args.config)
    device, amp_dtype, _, _ = get_device_and_amp()
    v2_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v2_full")
    v4_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v4")
    reg = RegistryV4(os.path.join(v4_root, "v4_registry.json"))
    assert reg.is_gate_passed("gate1_base_contract"), "Gate 1 has NOT passed yet! Fix Phase 1 before running Gate 2."

    p1_ckpt = reg.get("gate1_base_contract")["artifacts"]["ckpt"]
    p1_ck = safe_load(p1_ckpt)
    p1_commit = p1_ck.get("git_commit", "unknown")
    inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
    init_mean = p1_ck["train_code_mean"].float().to(device)

    idx_d = json.load(open(os.path.join(v2_root, "data_cache", "dataset_index.json")))
    caps = json.load(open(os.path.join(v2_root, "text_embeddings", "cfsd_v2_captions_and_tags.json")))

    # Fit n_train_shards (~850 train chairs) + cache commit-stamped shards for Gate 3 reuse
    tr_codes, tr_fish, tr_archs = [], [], []
    BS = int(cfg["phase2"]["batch_chairs"])
    p2_tr_dir = os.path.join(v4_root, "phase2_v4", "train")
    os.makedirs(p2_tr_dir, exist_ok=True)
    cur_commit = get_git_commit()
    for si in range(args.n_train_shards):
        d = safe_load(idx_d["splits"]["train"]["shards"][si]["shard_pt"])
        out_sh = os.path.join(p2_tr_dir, f"codes_shard_{si:03d}.pt")
        if os.path.exists(out_sh):
            sd = safe_load(out_sh)
            if sd.get("p1_commit") == p1_commit and sd["codes_fp16"].shape[1] == inr.code_dim:
                tr_codes.append(sd["codes_fp16"].float()); tr_fish.append(sd["fisher_fp32"].float())
                tr_archs.extend([caps["train"].get(m, {}).get("archetype", "other") for m in d["model_ids"]])
                print(f"[Gate 2 Pilot] Reused cached train shard {si+1}/{args.n_train_shards} (N={len(tr_archs)})", flush=True)
                continue
        cl, fl, zl, sl, el = [], [], [], [], []
        for st in range(0, len(d["model_ids"]), BS):
            en = min(len(d["model_ids"]), st + BS)
            tb, fb, zb, sb, eb = fit_batch_cores_and_fp32_fisher(inr, d["gt"][st:en], d["surf"][st:en], d["unif"][st:en], init_mean, cfg["phase2"])
            cl.append(tb); fl.append(fb); zl.append(zb); sl.append(sb); el.append(eb)
        cc, fc = torch.cat(cl), torch.cat(fl)
        safe_torch_save(
            {"split": "train", "shard_idx": si, "p1_commit": p1_commit, "git_commit": cur_commit, "model_ids": d["model_ids"], "codes_fp16": cc.half(), "fisher_fp32": fc.float(), "zero_l1": torch.cat(zl), "surf_l1": torch.cat(sl), "eik_mae": torch.cat(el)},
            out_sh,
        )
        tr_codes.append(cc); tr_fish.append(fc)
        tr_archs.extend([caps["train"].get(m, {}).get("archetype", "other") for m in d["model_ids"]])
        print(f"[Gate 2 Pilot] Fitted train shard {si+1}/{args.n_train_shards} (N={len(tr_archs)})", flush=True)

    p2_va_dir = os.path.join(v4_root, "phase2_v4", "val")
    os.makedirs(p2_va_dir, exist_ok=True)
    va_c_l, va_eik_l, va_gt_l = [], [], []
    n_va_sh = min(args.n_val_shards, len(idx_d["splits"]["val"]["shards"]))
    for si in range(n_va_sh):
        va_sh = safe_load(idx_d["splits"]["val"]["shards"][si]["shard_pt"])
        va_gt_l.append(va_sh["gt"])
        out_v = os.path.join(p2_va_dir, f"codes_shard_{si:03d}.pt")
        if os.path.exists(out_v):
            sd = safe_load(out_v)
            if sd.get("p1_commit") == p1_commit and sd["codes_fp16"].shape[1] == inr.code_dim:
                va_c_l.append(sd["codes_fp16"].float()); va_eik_l.append(sd["eik_mae"].float())
                print(f"[Gate 2 Pilot] Reused cached val shard {si+1}/{n_va_sh} (N={sum(len(x) for x in va_c_l)})", flush=True)
                continue
        cl, fl, zl, sl, el = [], [], [], [], []
        for st in range(0, len(va_sh["gt"]), BS):
            en = min(len(va_sh["gt"]), st + BS)
            vc_b, fb_b, zb_b, sb_b, ve_b = fit_batch_cores_and_fp32_fisher(inr, va_sh["gt"][st:en], va_sh["surf"][st:en], va_sh["unif"][st:en], init_mean, cfg["phase2"], compute_fisher=True)
            cl.append(vc_b); fl.append(fb_b); zl.append(zb_b); sl.append(sb_b); el.append(ve_b)
        cc, fc, ee = torch.cat(cl), torch.cat(fl), torch.cat(el)
        safe_torch_save(
            {"split": "val", "shard_idx": si, "p1_commit": p1_commit, "git_commit": cur_commit, "model_ids": va_sh["model_ids"], "codes_fp16": cc.half(), "fisher_fp32": fc.float(), "zero_l1": torch.cat(zl), "surf_l1": torch.cat(sl), "eik_mae": ee},
            out_v,
        )
        va_c_l.append(cc); va_eik_l.append(ee)
        print(f"[Gate 2 Pilot] Fitted val shard {si+1}/{n_va_sh} (N={sum(len(x) for x in va_c_l)})", flush=True)
    va_c, va_eik, va_gt_all = torch.cat(va_c_l), torch.cat(va_eik_l), torch.cat(va_gt_l)
    n_val = len(va_c)

    tr_c = torch.cat(tr_codes).float()
    tr_f = torch.cat(tr_fish).float()
    cm, cs = tr_c.mean(dim=0), tr_c.std(dim=0).clamp_min(1e-5)

    # Exact FP32 Tempered Fisher-SVD + Health Diagnostics
    tr_fn = (tr_f * (cs ** 2).unsqueeze(0)).clamp_min(1e-12)
    f_med = float(tr_fn.median().item())
    f_sqrt = (tr_fn / f_med).pow(0.5).clamp(0.2, 10.0)
    fisher_health = {
        "raw_median_scaled": round(f_med, 10),
        "tempered_min": round(float(f_sqrt.min().item()), 4),
        "tempered_median": round(float(f_sqrt.median().item()), 4),
        "tempered_max": round(float(f_sqrt.max().item()), 4),
        "pct_clamped_low": round(100.0 * float((f_sqrt <= 0.2001).float().mean().item()), 2),
        "pct_clamped_high": round(100.0 * float((f_sqrt >= 9.9999).float().mean().item()), 2),
    }
    w_vec = torch.sqrt(f_sqrt.mean(dim=0).clamp_min(0.1)).to(device)

    X_tr = ((tr_c - cm) / cs).to(device) * w_vec.unsqueeze(0)
    X_va = ((va_c - cm) / cs).to(device) * w_vec.unsqueeze(0)
    k_dim = min(512, X_tr.shape[0] - 16)
    _, _, V_a = torch.svd_lowrank(X_tr, q=k_dim + 16, niter=6)

    # Multi-rank unseen variance spectrum
    svd_val_var_by_k = {}
    x_va_energy = float(X_va.pow(2).mean().item())
    for k_probe in (64, 128, 256, 384, k_dim):
        if k_probe <= V_a.shape[1]:
            Vp = V_a[:, :k_probe]
            Xp = (X_va @ Vp) @ Vp.T
            svd_val_var_by_k[str(k_probe)] = round(100.0 * (1.0 - float((X_va - Xp).pow(2).mean().item()) / x_va_energy), 2)

    Vk = V_a[:, :k_dim]
    X_va_proj = (X_va @ Vk) @ Vk.T
    val_var_pct = svd_val_var_by_k[str(k_dim)]
    th_va_proj = (X_va_proj / w_vec.unsqueeze(0)) * cs.to(device) + cm.to(device)

    # 3D F@1%, uCD2, 1-Comp, EikMAE on Phase 2 GT vs Zero-VAE 512-D Projection (32 unseen val chairs)
    f1_p2, cd_p2, c1_p2, f1_proj, cd_proj, c1_proj, eik_proj = [], [], [], [], [], [], []
    vis_m, vis_t = [], []
    for i in range(n_val):
        gt_np = va_gt_all[i].float().numpy()
        m_gt = extract_mesh_mc(inr, va_c[i : i + 1].to(device), res=128, amp_dtype=amp_dtype)
        m_pr = extract_mesh_mc(inr, th_va_proj[i : i + 1], res=128, amp_dtype=amp_dtype)
        up2, fp2 = cd_f1_pair(m_gt, gt_np)
        upr, fpr = cd_f1_pair(m_pr, gt_np)
        f1_p2.append(fp2 * 100.0); cd_p2.append(up2)
        f1_proj.append(fpr * 100.0); cd_proj.append(upr)
        nc_gt = len(m_gt.split(only_watertight=False)) if m_gt else 0
        nc_pr = len(m_pr.split(only_watertight=False)) if m_pr else 0
        c1_p2.append(int(nc_gt == 1)); c1_proj.append(int(nc_pr == 1))
        if m_pr is not None and i < 16:
            ps_pr, _ = trimesh.sample.sample_surface(m_pr, 1024)
            eik_proj.append(surface_eikonal_mae(inr, th_va_proj[i : i + 1], ps_pr))
        if i < 8:
            vis_m.extend([m_gt, m_pr])
            vis_t.extend([f"P2 #{i} F@1%={fp2*100:.1f}% (c={nc_gt})", f"SVD-{k_dim}D F@1%={fpr*100:.1f}% (c={nc_pr})"])

    # Semantic Cluster Separation (Dining vs Swivel) + 1-NN Leave-One-Out Cosine Accuracy + Per-Block Breakdown
    Zn = F.normalize(tr_c - cm, dim=-1)
    din_i = [i for i, a in enumerate(tr_archs) if a == "dining_chair"][:64]
    swv_i = [i for i, a in enumerate(tr_archs) if a == "rolling_swivel_chair"][:64]
    if len(din_i) >= 8 and len(swv_i) >= 8:
        sd = (Zn[din_i] @ Zn[din_i].T).numpy()
        ss_m = (Zn[swv_i] @ Zn[swv_i].T).numpy()
        sim_dd = float(sd[~np.eye(len(din_i), dtype=bool)].mean())
        sim_ss = float(ss_m[~np.eye(len(swv_i), dtype=bool)].mean())
        sim_ds = float((Zn[din_i] @ Zn[swv_i].T).mean().item())
        dining_gap = sim_dd - sim_ds
        swivel_gap = sim_ss - sim_ds
        cluster_gap = 0.5 * (sim_dd + sim_ss) - sim_ds
        # Leave-one-out cosine 1-NN archetype accuracy (dining vs swivel)
        comb_idx = din_i + swv_i
        comb_lbl = np.array([0] * len(din_i) + [1] * len(swv_i))
        sim_all = (Zn[comb_idx] @ Zn[comb_idx].T).numpy()
        np.fill_diagonal(sim_all, -1e9)
        nn_pred = comb_lbl[sim_all.argmax(axis=1)]
        archetype_1nn_acc = 100.0 * float((nn_pred == comb_lbl).mean())
    else:
        sim_dd, sim_ss, sim_ds, dining_gap, swivel_gap, cluster_gap, archetype_1nn_acc = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    per_block = {}
    ptr = 0
    for nm, sz in zip(inr.part_names, inr.part_sizes):
        blk = tr_c[:, ptr : ptr + sz]; ptr += sz
        bc = blk - blk.mean(0, keepdim=True)
        zn_b = F.normalize(bc, dim=-1)
        if len(din_i) >= 8 and len(swv_i) >= 8:
            sdb = (zn_b[din_i] @ zn_b[din_i].T).numpy()
            b_dd = float(sdb[~np.eye(len(din_i), dtype=bool)].mean())
            b_ds = float((zn_b[din_i] @ zn_b[swv_i].T).mean().item())
        else:
            b_dd, b_ds = 0.0, 0.0
        per_block[nm] = {
            "dim": sz,
            "rms": round(float(bc.pow(2).mean().sqrt().item()), 4),
            "eff_rank": round(effective_rank(bc), 1),
            "gap": round(b_dd - b_ds, 4),
        }

    gcfg = cfg["gates"]
    passed = (
        float(np.mean(f1_p2)) >= gcfg["gate2_min_p2_f1"]
        and float(np.mean(f1_proj)) >= gcfg["gate2_min_svd512_f1"]
        and val_var_pct >= gcfg["gate2_min_svd512_valvar"]
        and cluster_gap >= gcfg["gate2_min_cluster_gap"]
    )
    fig_p = os.path.join(v4_root, "figures", "gate2_svd512_projection_floor.png")
    save_shaded_gallery(
        vis_m, vis_t, fig_p, ncols=4,
        suptitle=(
            f"Gate 2 ({'PASS' if passed else 'FAIL'}) [{inr.core_mode}, {inr.code_dim}-D] | "
            f"P2={np.mean(f1_p2):.1f}% -> SVD-{k_dim}D={np.mean(f1_proj):.1f}% (ValVar={val_var_pct:.1f}% | Gap={cluster_gap:+.3f} | 1NN={archetype_1nn_acc:.1f}%)"
        ),
    )
    report = {
        "passed": bool(passed),
        "core_mode": inr.core_mode,
        "code_dim": inr.code_dim,
        "n_train_pilot": len(tr_c),
        "k_dim": k_dim,
        "n_val_eval": n_val,
        "p2_unseen16_f1_pct": round(float(np.mean(f1_p2[:16])), 2),
        "p2_unseen32_f1_pct": round(float(np.mean(f1_p2[:32])), 2),
        "p2_unseen64_f1_pct": round(float(np.mean(f1_p2[:64])), 2),
        "p2_unseen_all_f1_pct": round(float(np.mean(f1_p2)), 2),
        "p2_unseen_ucd2": round(float(np.nanmean(cd_p2)), 6),
        "p2_unseen_1comp_pct": round(100.0 * float(np.mean(c1_p2)), 1),
        "p2_unseen_eikmae": round(float(va_eik.mean().item()), 4),
        "svd_unseen16_f1_pct": round(float(np.mean(f1_proj[:16])), 2),
        "svd_unseen32_f1_pct": round(float(np.mean(f1_proj[:32])), 2),
        "svd_unseen64_f1_pct": round(float(np.mean(f1_proj[:64])), 2),
        "svd_unseen_all_f1_pct": round(float(np.mean(f1_proj)), 2),
        "svd_unseen_ucd2": round(float(np.nanmean(cd_proj)), 6),
        "svd_unseen_1comp_pct": round(100.0 * float(np.mean(c1_proj)), 1),
        "svd_unseen_eikmae": round(float(np.nanmean(eik_proj)), 4),
        "svd_unseen_val_var_pct": val_var_pct,
        "svd_val_var_by_k": svd_val_var_by_k,
        "global_eff_rank": round(effective_rank(tr_c), 1),
        "sim_dining_dining": round(sim_dd, 4),
        "sim_swivel_swivel": round(sim_ss, 4),
        "sim_dining_swivel": round(sim_ds, 4),
        "dining_cluster_gap": round(dining_gap, 4),
        "swivel_cluster_gap": round(swivel_gap, 4),
        "semantic_cluster_gap": round(cluster_gap, 4),
        "archetype_1nn_acc_pct": round(archetype_1nn_acc, 2),
        "fisher_health": fisher_health,
        "per_block_stats": per_block,
    }
    out_j = os.path.join(v4_root, "benchmarks", "gate2_report.json")
    safe_json_save(report, out_j)
    reg.record("gate2_pilot", "completed", "Gate2", metrics=report, artifacts={"fig": fig_p, "json": out_j})
    print(f"[Gate 2 {'PASSED' if passed else 'FAILED'}] {json.dumps(report)}", flush=True)


if __name__ == "__main__":
    main()
