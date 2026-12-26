"""TMLR-1B: Standalone matched N_tr=1,024 control for WA-1792 vs. GlobalDense-7441.

Reproduces run_logs/LATEST_TMLR1B_matched_n1024_control.json on locked unit_cube_[-0.5,0.5]
coordinates (128^3 narrowband Marching Cubes, symmetric 16k F@1% across all N=677 unseen chairs):
  1. Computes unweighted and GN-weighted 512-D SVD train/val variance explained using ONLY
     the first 1,024 training chairs (matching GlobalDense-7441's N_tr=1,024 split).
  2. Evaluates zero-VAE GN SVD-512 reconstruction on all 677 unseen validation chairs.
  3. Trains an unconditional 60-epoch SVDSkipFisherKLVAE (whiten_p=0.50, L_3D) on N_tr=1,024
     and evaluates clean + +15% latent noise reconstruction on all 677 unseen validation chairs.
"""
import argparse
import json
import os
import sys
import time
import torch

from cfsd.io_utils import get_device_and_amp, load_yaml_config, safe_load
from cfsd.models.phase1_localized_inr import FastLocalizedINR_V4
from cfsd.option_a.logger import peak_vram_gb, reset_vram, save_run_record
from cfsd.tmlr.metrics_unitcube import COORD_SCALE_TAG
from cfsd.tmlr.tmlr1_full64_rep_and_vae import (
    eval_all677_unitcube,
    load_all_val_gt_surf,
    set_seed,
    train_and_eval_uncond_vae_full,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--work_dir", type=str, required=True)
    ap.add_argument("--wa1792_p1_ckpt", type=str, default=None)
    ap.add_argument("--p2_dataset", type=str, default=None)
    ap.add_argument("--run_logs_dir", type=str, default=None)
    ap.add_argument("--config", type=str, default="configs/tmlr_uncond.yaml")
    ap.add_argument("--n_train", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()

    set_seed(42)
    t_start = time.time()
    device, amp_dtype, _, _ = get_device_and_amp()
    cfg = load_yaml_config(args.config)
    idx_d = json.load(open(os.path.join(args.data_dir, "dataset_index.json")))
    n_tr_sh = len(idx_d["splits"]["train"]["shards"])
    gt_all, sf_all = load_all_val_gt_surf(idx_d)

    p1_ckpt = args.wa1792_p1_ckpt or os.path.join(args.work_dir, "ckpts", "phase1_wa1792.pt")
    p2_path = args.p2_dataset or os.path.join(args.work_dir, "p2_cache", "p2_wa1792", f"p2_dataset_full_tr{n_tr_sh}sh_allval.pt")
    run_logs_dir = args.run_logs_dir or os.path.join(args.work_dir, "run_logs")
    if not os.path.exists(p1_ckpt) or not os.path.exists(p2_path):
        raise FileNotFoundError(
            f"Expected WA-1792 Phase 1/2 artifacts at p1={p1_ckpt} and p2={p2_path}. "
            "Run cfsd.tmlr.tmlr1_full64_rep_and_vae first or pass --wa1792_p1_ckpt / --p2_dataset."
        )

    inr = FastLocalizedINR_V4.from_checkpoint(p1_ckpt, device=device)
    for p in inr.parameters():
        p.requires_grad_(False)
    ds_full = safe_load(p2_path)

    N_TR = int(args.n_train)
    tr_c = ds_full["train_codes"][:N_TR].float()
    va_c = ds_full["val_codes"].float()
    cm = tr_c.mean(dim=0)
    cs = tr_c.std(dim=0).clamp_min(1e-5)
    cs_sq = (cs ** 2).unsqueeze(0)

    if "train_fisher_raw" in ds_full:
        orig_cs_sq = (ds_full["code_std"].float().clamp_min(1e-5) ** 2).unsqueeze(0)
        tr_f_unscaled = ds_full["train_fisher_raw"][:N_TR].float() / orig_cs_sq
        tr_fn = (tr_f_unscaled * cs_sq).clamp_min(1e-12)
        if "val_fisher_raw" in ds_full:
            va_fn = (ds_full["val_fisher_raw"].float() / orig_cs_sq * cs_sq).clamp_min(1e-12)
        else:
            va_f_unscaled = (ds_full["val_fisher"].float() ** 2) * float(ds_full["fisher_med_scale"]) / orig_cs_sq
            va_fn = (va_f_unscaled * cs_sq).clamp_min(1e-12)
    else:
        tr_fn = ds_full["train_fisher"][:N_TR].float()
        va_fn = ds_full["val_fisher"].float()
    med_s = float(tr_fn.median().item())

    p2_sub = {
        "model_config": ds_full["model_config"],
        "code_mean": cm,
        "code_std": cs,
        "fisher_med_scale": med_s,
        "train_mids": ds_full["train_mids"][:N_TR],
        "train_codes": ds_full["train_codes"][:N_TR],
        "train_fisher_raw": tr_fn.half(),
        "train_fisher": (tr_fn / max(med_s, 1e-12)).pow(0.5).clamp(0.2, 10.0).half(),
        "val_mids": ds_full["val_mids"],
        "val_codes": ds_full["val_codes"],
        "val_fisher": (va_fn / max(med_s, 1e-12)).pow(0.5).clamp(0.2, 10.0).half(),
    }

    tr_norm = (tr_c - cm) / cs
    va_norm = (va_c - cm) / cs
    reset_vram()

    # 1) Unweighted 512-D SVD train/val variance explained
    _, _, Vh_u = torch.linalg.svd(tr_norm.to(device), full_matrices=False)
    Vu = Vh_u[:512].cpu()
    tr_var_unwt = round(100.0 * float(((tr_norm @ Vu.T) ** 2).sum().item()) / max(float((tr_norm ** 2).sum().item()), 1e-12), 2)
    va_var_unwt = round(100.0 * float(((va_norm @ Vu.T) ** 2).sum().item()) / max(float((va_norm ** 2).sum().item()), 1e-12), 2)

    # 2) GN-weighted 512-D SVD train/val variance (raw average before temper/clamp, matching tmlr1:222)
    f_raw = (tr_fn / max(med_s, 1e-12)).mean(dim=0).clamp(0.04, 100.0)
    d_f = f_raw.pow(0.50).clamp(0.2, 10.0).sqrt().unsqueeze(0)
    tr_w = tr_norm * d_f
    va_w = va_norm * d_f
    _, _, Vh_g = torch.linalg.svd(tr_w.to(device), full_matrices=False)
    Vg = Vh_g[:512].cpu()
    tr_proj = (tr_w @ Vg.T) @ Vg
    va_proj = (va_w @ Vg.T) @ Vg
    tr_var_gn = round(100.0 * float((tr_proj ** 2).sum().item()) / max(float((tr_w ** 2).sum().item()), 1e-12), 2)
    va_var_gn = round(100.0 * float((va_proj ** 2).sum().item()) / max(float((va_w ** 2).sum().item()), 1e-12), 2)

    va_hat_svd = (va_proj / d_f) * cs + cm
    zero_vae_res = eval_all677_unitcube(inr, va_hat_svd, gt_all, sf_all, "wa1792_n1024_svd512_gn", device, amp_dtype)

    # 3) 60-epoch unconditional 512-D Skip KL-VAE (matched to GlobalDense-7441's N_tr=1,024 / 60 ep)
    cfg_p3 = dict(cfg["phase3"])
    cfg_p3["latent_tokens"] = 32
    cfg_p3["latent_ch"] = 16
    out_vae = os.path.join(args.work_dir, "tmlr1b_control", f"vae_wa1792_n{N_TR}")
    vae_res = train_and_eval_uncond_vae_full(
        inr, p2_sub, cfg_p3, gt_all, sf_all, out_vae,
        use_gn=True, use_3d_distill=True, whiten_p=0.50,
        epochs=int(args.epochs), device=device, amp_dtype=amp_dtype,
    )

    metrics = {
        "coord_scale": COORD_SCALE_TAG,
        "n_train": N_TR,
        "n_val": int(va_c.shape[0]),
        "svd512_unweighted_train_var_pct": tr_var_unwt,
        "svd512_unweighted_val_var_pct": va_var_unwt,
        "svd512_gn_train_var_pct": tr_var_gn,
        "svd512_gn_val_var_pct": va_var_gn,
        "zero_vae_gn_svd512_all677": zero_vae_res,
        "vae_60ep_all677": vae_res,
    }
    save_run_record(
        run_logs_dir,
        "TMLR1B",
        "matched_n1024_control",
        metrics,
        command=" ".join(sys.argv),
        wall_clock_sec=round(time.time() - t_start, 2),
        split_name=f"shapenetsdf_chair_n{N_TR}_val{va_c.shape[0]}",
        eval_n=int(va_c.shape[0]),
    )
    print(f"[TMLR-1B] Done in {time.time() - t_start:.1f}s | PeakVRAM={peak_vram_gb()} GB | Unwt ValVar={va_var_unwt:.2f}% | GN ValVar={va_var_gn:.2f}% | VAE F@1%={vae_res['clean_677']['all_677']['f1_pct']:.2f}%")


if __name__ == "__main__":
    main()
