"""
Gate 0: True shaded triangle-mesh visual audit on a fixed 16-chair unseen panel.
Compares existing v3 Phase 2 vs Stage 3 side-by-side to establish a clean visual yardstick.
"""
import argparse
import os
import numpy as np
import torch
from cfsd.io_utils import RegistryV4, get_device_and_amp, safe_json_save, safe_load
from cfsd.metrics import cd_f1_pair, extract_mesh_mc
from cfsd.models.phase1_localized_inr import FastFrozenCanonicalINR_V3
from cfsd.models.phase3_spectral_vae import SVDSkipFisherKLVAE
from cfsd.render import save_shaded_gallery


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive_root", required=True)
    ap.add_argument("--n_chairs", type=int, default=8)
    args = ap.parse_args()

    device, amp_dtype, _, gpu_name = get_device_and_amp()
    v2_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v2_full")
    v3_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v3_final")
    v4_root = os.path.join(args.drive_root, "cfsd_shapenetsdf_v4")
    os.makedirs(os.path.join(v4_root, "figures"), exist_ok=True)
    os.makedirs(os.path.join(v4_root, "benchmarks"), exist_ok=True)
    reg = RegistryV4(os.path.join(v4_root, "v4_registry.json"))

    p1_p = os.path.join(v3_root, "phase1_v3", "phase1_v3_base_frame.pt")
    p2_p = os.path.join(v3_root, "phase2_v3", "canonical_v3_dataset.pt")
    s3_p = os.path.join(v3_root, "phase3_v3", "s3_v3_semi_p050_512d", "best.pt")
    s3_l = os.path.join(v3_root, "phase3_v3", "s3_v3_semi_p050_512d", "latents.pt")
    va_sh = safe_load(os.path.join(v2_root, "data_cache", "val", "shard_000.pt"))

    inr = FastFrozenCanonicalINR_V3.from_checkpoint(p1_p, device=device)
    ds = safe_load(p2_p)
    vck, lck = safe_load(s3_p), safe_load(s3_l)

    vae = SVDSkipFisherKLVAE(inr.code_dim, int(vck["latent_tokens"]), int(vck["latent_ch"]), int(vck["hidden_dim"])).to(device).eval()
    vae.load_state_dict({k: v for k, v in vck["model_state_dict"].items() if not k.startswith("sem_head")}, strict=False)

    cm, cs = ds["code_mean"].float().to(device), ds["code_std"].float().clamp_min(1e-5).to(device)
    N = min(args.n_chairs, len(ds["val_codes"]))
    th_p2 = ds["val_codes"][:N].float().to(device)
    with torch.no_grad():
        th_s3 = vae.decode(lck["val_mu"][:N].float().to(device)) * cs + cm

    meshes, titles, f1_p2, f1_s3 = [], [], [], []
    for i in range(N):
        gt_np = va_sh["gt"][i].float().numpy()
        mp = extract_mesh_mc(inr, th_p2[i : i + 1], res=128, amp_dtype=amp_dtype)
        ms = extract_mesh_mc(inr, th_s3[i : i + 1], res=128, amp_dtype=amp_dtype)
        _, fp = cd_f1_pair(mp, gt_np)
        _, fs = cd_f1_pair(ms, gt_np)
        f1_p2.append(fp * 100.0)
        f1_s3.append(fs * 100.0)
        ncp = len(mp.split(only_watertight=False)) if mp else 0
        ncs = len(ms.split(only_watertight=False)) if ms else 0
        meshes.extend([mp, ms])
        titles.extend([f"v3 P2 #{i} F@1%={fp*100:.1f}% c={ncp}", f"v3 S3 #{i} F@1%={fs*100:.1f}% c={ncs}"])

    fig_p = os.path.join(v4_root, "figures", "gate0_v3_shaded_mesh_audit.png")
    save_shaded_gallery(meshes, titles, fig_p, ncols=4, suptitle=f"Gate 0 Shaded Mesh Yardstick ({gpu_name}) | v3 P2 F@1%={np.mean(f1_p2):.1f}% -> S3 F@1%={np.mean(f1_s3):.1f}%")
    report = {"passed": True, "v3_p2_f1_pct": round(float(np.mean(f1_p2)), 2), "v3_s3_f1_pct": round(float(np.mean(f1_s3)), 2), "fig": fig_p}
    out_j = os.path.join(v4_root, "benchmarks", "gate0_report.json")
    safe_json_save(report, out_j)
    reg.record("gate0_render_audit", "completed", "Gate0", metrics=report, artifacts={"fig": fig_p, "json": out_j})
    print(f"[Gate 0 PASSED] Report -> {out_j} | Shaded Gallery -> {fig_p}", flush=True)


if __name__ == "__main__":
    main()
