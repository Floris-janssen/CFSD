"""
Gate 4: Stage 4A Uncond Warmup -> Stage 4B Warm Dual Perceiver-T5 DiT -> Sampler Sweep -> Publication Eval.
Only executes after Gate 3 passes its visual ceiling contract.
"""
import argparse
import json
import os
import numpy as np
import torch
import trimesh
from cfsd.io_utils import RegistryV4, get_device_and_amp, load_yaml_config, safe_json_save, safe_load
from cfsd.metrics import composite_score_v4, compute_mmd_cov_1nna, extract_mesh_mc, pairwise_chamfer_matrix, surface_eikonal_mae, voxel_jsd_28
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.models.phase4_spectral_dit import TextCondLatentDiT1D_V4
from cfsd.models.sampler import sample_ode_v4
from cfsd.render import save_shaded_gallery
from cfsd.trainers.phase4_trainer import train_stage4a_uncond, train_stage4b_warm_dual


def _eval_3d(inr, s3_space, p2_ds, z_gen, ms_ch, exp_id, figs_dir, n_eval=128, res=112, device="cuda", amp_dtype=torch.float16):
    lt, lc = s3_space["latent_shape"]
    cm, cs = p2_ds["code_mean"].float().to(device), p2_ds["code_std"].float().clamp_min(1e-5).to(device)
    z_un = z_gen[:n_eval].reshape(-1, lt, lc).to(device) * s3_space["lat_std"].to(device) + s3_space["lat_mean"].to(device)
    with torch.no_grad():
        th_gen = s3_space["vae"].decode(z_un) * cs + cm

    gen_pcs, ref_pcs, comps, eiks, gm, gt = [], [], [], [], [], []
    for i in range(n_eval):
        mg = extract_mesh_mc(inr, th_gen[i : i + 1], res=res, amp_dtype=amp_dtype)
        mr = extract_mesh_mc(inr, p2_ds["val_codes"][i : i + 1].float().to(device), res=res, amp_dtype=amp_dtype)
        if mg is not None:
            nc = len(mg.split(only_watertight=False))
            comps.append(nc)
            pg, _ = trimesh.sample.sample_surface(mg, 2048)
            gen_pcs.append(pg.astype(np.float32) / 2.0)
            if i < 32:
                eiks.append(surface_eikonal_mae(inr, th_gen[i : i + 1], pg))
            if len(gm) < 16:
                gm.append(mg); gt.append(f"#{i:02d} (c={nc})")
        if mr is not None:
            pr, _ = trimesh.sample.sample_surface(mr, 2048)
            ref_pcs.append(pr.astype(np.float32) / 2.0)

    npair = min(len(gen_pcs), len(ref_pcs))
    G, R = np.stack(gen_pcs[:npair]), np.stack(ref_pcs[:npair])
    mmd, cov, nna = compute_mmd_cov_1nna(pairwise_chamfer_matrix(G, G, device), pairwise_chamfer_matrix(R, R, device), pairwise_chamfer_matrix(G, R, device))
    m = {
        "ms_per_chair": round(ms_ch, 2),
        "single_comp_pct": round(100.0 * sum(c == 1 for c in comps) / max(1, len(comps)), 2),
        "mean_components": round(float(np.mean(comps)), 3),
        "surface_eikmae": round(float(np.nanmean(eiks)), 4),
        "cd_l2_mmd_x1e3": round(mmd * 1e3, 4),
        "cd_l2_cov_pct": round(cov * 100.0, 2),
        "cd_l2_1nna_pct": round(nna * 100.0, 2),
        "voxel_jsd_28": round(voxel_jsd_28(G, R), 5),
    }
    m["score"] = composite_score_v4(m)
    fig_p = os.path.join(figs_dir, f"gallery_{exp_id}.png")
    save_shaded_gallery(gm, gt, fig_p, ncols=4, suptitle=f"{exp_id} | Score={m['score']} | 1-NNA={m['cd_l2_1nna_pct']}% | 1-Comp={m['single_comp_pct']}%")
    return m, fig_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v4_default.yaml")
    ap.add_argument("--drive_root", required=True)
    args = ap.parse_args()

    cfg = load_yaml_config(args.config)
    device, amp_dtype, _, _ = get_device_and_amp()
    v2_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v2_full")
    v4_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v4")
    reg = RegistryV4(os.path.join(v4_root, "v4_registry.json"))
    assert reg.is_gate_passed("gate3_vae_contract"), "Gate 3 has NOT passed! Do not train Phase 4 on a blurry Stage 3."

    p1_ckpt = reg.get("phase1_v4_full")["artifacts"]["ckpt"]
    p2_ds = safe_load(reg.get("phase2_v4_full")["artifacts"]["dataset_pt"])
    s3_art = reg.get("gate3_vae_contract")["artifacts"]
    text_data = safe_load(os.path.join(v2_root, "v21_autonomous", "text_v21", "cfsd_v21_clean_text_72t.pt"))

    inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
    vck, lck = safe_load(s3_art["vae_path"]), safe_load(s3_art["lat_path"])
    lt, lc = int(vck["latent_tokens"]), int(vck["latent_ch"])
    vae = SVDSkipFisherKLVAE(inr.code_dim, lt, lc, int(vck["hidden_dim"])).to(device).eval()
    vae.load_state_dict(vck["model_state_dict"], strict=True)
    lm, ls = lck["latent_mean"].float(), lck["latent_std"].float().clamp_min(1e-5)
    sqrt_g = torch.sqrt(p2_ds["train_fisher"].float().mean(dim=0).clamp_min(0.1).to(device)).unsqueeze(1)
    with torch.no_grad():
        ch_e = ((vae.dec_lin.weight.detach().float().to(device) * sqrt_g).norm(dim=0) * ls.reshape(-1).to(device)).clamp_min(1e-6).view(lt, lc)
        ch_e = (ch_e / ch_e.mean().clamp_min(1e-8)).cpu()
    s3_space = {"vae": vae, "latent_shape": (lt, lc), "tr_mu": lck["train_mu"].float(), "tr_lv": lck["train_logvar"].float(), "va_mu": lck["val_mu"].float(), "lat_mean": lm, "lat_std": ls, "ch_energy": ch_e}

    # 1. Stage 4A Unconditional Warmup
    p4a_dir = os.path.join(v4_root, "phase4_v4", "stage4a_uncond")
    p4a_best, _, _ = train_stage4a_uncond(s3_space, cfg["phase4"], p4a_dir, device=device)

    # 2. Stage 4B Warm-Started Dual Perceiver-T5 DiT
    p4b_dir = os.path.join(v4_root, "phase4_v4", "stage4b_warm_dual")
    p4b_best, p4b_weak, _ = train_stage4b_warm_dual(s3_space, text_data, p4a_best, cfg["phase4"], p4b_dir, device=device)

    # 3. Sampler Sweep (pure_vc vs autoguidance vs interval_apg)
    bck, wck = safe_load(p4b_best, map_location=device), safe_load(p4b_weak, map_location=device)
    model = TextCondLatentDiT1D_V4(**bck["model_cfg"]).to(device).eval()
    model.load_state_dict(bck["ema_state_dict"])
    weak_m = TextCondLatentDiT1D_V4(**wck["model_cfg"]).to(device).eval()
    weak_m.load_state_dict(wck["ema_state_dict"])

    sweep = {}
    figs_dir = os.path.join(v4_root, "figures")
    for tag, kw in [
        ("v4_pure_vc_t10", dict(mode="pure_vc", taper_gamma=0.10)),
        ("v4_ag_025_t10", dict(mode="autoguidance", weak_model=weak_m, w_auto=0.25, taper_gamma=0.10)),
        ("v4_int_apg_18_t10", dict(mode="interval_apg", w_cfg=1.8, taper_gamma=0.10)),
    ]:
        zg, ms = sample_ode_v4(model, text_data["va_clip_nat"][:128], text_data["va_t5_nat"][:128], text_data["va_m_nat"][:128], s3_space, steps=60, seed=42, amp_dtype=amp_dtype, **kw)
        m, _ = _eval_3d(inr, s3_space, p2_ds, zg, ms, tag, figs_dir, n_eval=128, res=112, device=device, amp_dtype=amp_dtype)
        sweep[tag] = m

    out_j = os.path.join(v4_root, "benchmarks", "gate4_sweep.json")
    safe_json_save(sweep, out_j)
    best_tag, best_m = max(sweep.items(), key=lambda kv: kv[1]["score"])
    reg.record("gate4_dit_suite", "completed", "Gate4", metrics={"passed": True, "best_sampler": best_tag, **best_m}, artifacts={"ckpt": p4b_best, "weak_ckpt": p4b_weak, "json": out_j})
    print(f"[Gate 4 COMPLETE] Best={best_tag} | {json.dumps(best_m)}", flush=True)


if __name__ == "__main__":
    main()
