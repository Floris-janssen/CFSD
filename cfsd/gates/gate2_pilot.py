"""
Gate 2: 600-Chair Pilot Fit -> Zero-Training 512-D Fisher-SVD Projection Floor & Semantic Clustering.
Prevents spending 60+ min fitting 5,422 chairs on a manifold that fails 512-D compression.
"""
import argparse
import json
import os
import numpy as np
import torch
import torch.nn.functional as F
from cfsd.io_utils import RegistryV4, get_device_and_amp, load_yaml_config, safe_json_save, safe_load
from cfsd.metrics import cd_f1_pair, extract_mesh_mc
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.render import save_shaded_gallery
from cfsd.trainers.phase2_fitter import fit_batch_cores_and_fp32_fisher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v4_default.yaml")
    ap.add_argument("--drive_root", required=True)
    ap.add_argument("--n_train_shards", type=int, default=7, help="7 shards ~ 595 chairs (> 512 for exact 512-D SVD)")
    args = ap.parse_args()

    cfg = load_yaml_config(args.config)
    device, amp_dtype, _, _ = get_device_and_amp()
    v2_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v2_full")
    v4_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v4")
    reg = RegistryV4(os.path.join(v4_root, "v4_registry.json"))
    assert reg.is_gate_passed("gate1_base_contract"), "Gate 1 has NOT passed yet! Fix Phase 1 before running Gate 2."

    p1_ckpt = reg.get("gate1_base_contract")["artifacts"]["ckpt"]
    inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
    init_mean = safe_load(p1_ckpt)["train_code_mean"].float().to(device)

    idx_d = json.load(open(os.path.join(v2_root, "data_cache", "dataset_index.json")))
    caps = json.load(open(os.path.join(v2_root, "text_embeddings", "cfsd_v2_captions_and_tags.json")))

    # Fit n_train_shards (~595 train chairs) + 16 unseen val chairs
    tr_codes, tr_fish, tr_archs = [], [], []
    BS = int(cfg["phase2"]["batch_chairs"])
    for si in range(args.n_train_shards):
        d = safe_load(idx_d["splits"]["train"]["shards"][si]["shard_pt"])
        for st in range(0, len(d["model_ids"]), BS):
            en = min(len(d["model_ids"]), st + BS)
            tb, fb, _, _, _ = fit_batch_cores_and_fp32_fisher(inr, d["gt"][st:en], d["surf"][st:en], d["unif"][st:en], init_mean, cfg["phase2"], steps_override=900)
            tr_codes.append(tb); tr_fish.append(fb)
        tr_archs.extend([caps["train"].get(m, {}).get("archetype", "other") for m in d["model_ids"]])
        print(f"[Gate 2 Pilot] Fitted train shard {si+1}/{args.n_train_shards}", flush=True)

    va_sh = safe_load(idx_d["splits"]["val"]["shards"][0]["shard_pt"])
    va_c, _, _, _, _ = fit_batch_cores_and_fp32_fisher(inr, va_sh["gt"][:16], va_sh["surf"][:16], va_sh["unif"][:16], init_mean, cfg["phase2"], steps_override=900, compute_fisher=False)

    tr_c = torch.cat(tr_codes).float()
    tr_f = torch.cat(tr_fish).float()
    cm, cs = tr_c.mean(dim=0), tr_c.std(dim=0).clamp_min(1e-5)

    # Exact FP32 Tempered Fisher-SVD (512-D) -> Zero-VAE Unseen Projection Floor
    tr_fn = (tr_f * (cs ** 2).unsqueeze(0)).clamp_min(1e-12)
    f_sqrt = (tr_fn / tr_fn.median()).pow(0.5).clamp(0.2, 10.0)
    w_vec = torch.sqrt(f_sqrt.mean(dim=0).clamp_min(0.1)).to(device)

    X_tr = ((tr_c - cm) / cs).to(device) * w_vec.unsqueeze(0)
    X_va = ((va_c - cm) / cs).to(device) * w_vec.unsqueeze(0)
    k_dim = min(512, X_tr.shape[0] - 16)
    _, _, V_a = torch.svd_lowrank(X_tr, q=k_dim + 16, niter=6)
    Vk = V_a[:, :k_dim]
    X_va_proj = (X_va @ Vk) @ Vk.T
    val_var_pct = 100.0 * (1.0 - float((X_va - X_va_proj).pow(2).mean()) / float(X_va.pow(2).mean()))
    th_va_proj = (X_va_proj / w_vec.unsqueeze(0)) * cs.to(device) + cm.to(device)

    # 3D F@1% on Phase 2 GT vs Zero-VAE 512-D Projection
    f1_p2, f1_proj, vis_m, vis_t = [], [], [], []
    for i in range(16):
        gt_np = va_sh["gt"][i].float().numpy()
        m_gt = extract_mesh_mc(inr, va_c[i : i + 1].to(device), res=112, amp_dtype=amp_dtype)
        m_pr = extract_mesh_mc(inr, th_va_proj[i : i + 1], res=112, amp_dtype=amp_dtype)
        _, fp2 = cd_f1_pair(m_gt, gt_np)
        _, fpr = cd_f1_pair(m_pr, gt_np)
        f1_p2.append(fp2 * 100.0)
        f1_proj.append(fpr * 100.0)
        if i < 8:
            vis_m.extend([m_gt, m_pr])
            vis_t.extend([f"P2 #{i} F@1%={fp2*100:.1f}%", f"SVD-{k_dim}D F@1%={fpr*100:.1f}%"])

    # Semantic Cluster Separation (Dining vs Non-Dining)
    Zn = F.normalize(tr_c - cm, dim=-1)
    din_i = [i for i, a in enumerate(tr_archs) if a == "dining_chair"][:64]
    swv_i = [i for i, a in enumerate(tr_archs) if a == "rolling_swivel_chair"][:64]
    if len(din_i) >= 8 and len(swv_i) >= 8:
        sd = (Zn[din_i] @ Zn[din_i].T).numpy()
        sim_dd = float(sd[~np.eye(len(din_i), dtype=bool)].mean())
        sim_ds = float((Zn[din_i] @ Zn[swv_i].T).mean().item())
        cluster_gap = sim_dd - sim_ds
    else:
        sim_dd, sim_ds, cluster_gap = 0.0, 0.0, 0.0

    gcfg = cfg["gates"]
    passed = (
        float(np.mean(f1_p2)) >= gcfg["gate2_min_p2_f1"]
        and float(np.mean(f1_proj)) >= gcfg["gate2_min_svd512_f1"]
        and val_var_pct >= gcfg["gate2_min_svd512_valvar"]
        and cluster_gap >= gcfg["gate2_min_cluster_gap"]
    )
    fig_p = os.path.join(v4_root, "figures", "gate2_svd512_projection_floor.png")
    save_shaded_gallery(vis_m, vis_t, fig_p, ncols=4, suptitle=f"Gate 2 ({'PASS' if passed else 'FAIL'}) | P2={np.mean(f1_p2):.1f}% -> Zero-VAE SVD-{k_dim}D={np.mean(f1_proj):.1f}% (ValVar={val_var_pct:.1f}%)")
    report = {
        "passed": bool(passed),
        "k_dim": k_dim,
        "p2_unseen16_f1_pct": round(float(np.mean(f1_p2)), 2),
        "svd_unseen16_f1_pct": round(float(np.mean(f1_proj)), 2),
        "svd_unseen_val_var_pct": round(val_var_pct, 2),
        "sim_dining_dining": round(sim_dd, 4),
        "sim_dining_swivel": round(sim_ds, 4),
        "semantic_cluster_gap": round(cluster_gap, 4),
    }
    out_j = os.path.join(v4_root, "benchmarks", "gate2_report.json")
    safe_json_save(report, out_j)
    reg.record("gate2_pilot", "completed", "Gate2", metrics=report, artifacts={"fig": fig_p, "json": out_j})
    print(f"[Gate 2 {'PASSED' if passed else 'FAILED'}] {json.dumps(report)}", flush=True)


if __name__ == "__main__":
    main()
