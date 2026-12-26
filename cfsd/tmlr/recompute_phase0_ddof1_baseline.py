"""Phase 0: Recompute unified unbiased ddof=1 standard deviations on all existing TMLR JSON baselines.

Reads saved `per_seed` arrays from:
  - run_logs/LATEST_TMLR2_full5422_dit_reflow_edit.json
  - run_logs/LATEST_TMLR_REV2_stage2_matched_budgets.json
  - run_logs/LATEST_TMLR_REV2_stage1_gd_fig1_fig8.json

Writes:
  - run_logs/LATEST_PHASE0_ddof1_baseline.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RUN_LOGS = REPO_ROOT / "run_logs"


def _recompute_block(blk: dict) -> dict:
    ps = blk["per_seed"]
    n = len(ps)
    ddof = 1 if n > 1 else 0
    out = dict(blk)
    out["n_seeds"] = n
    out["std_ddof"] = ddof
    mapping = [
        ("1nna_pct", "mean_1nna_pct", "std_1nna_pct", 2),
        ("cov_pct", "mean_cov_pct", "std_cov_pct", 2),
        ("mmd_x1e3", "mean_mmd_x1e3", "std_mmd_x1e3", 4),
        ("voxel_jsd_28", "mean_jsd", "std_jsd", 5),
        ("single_comp_pct", "mean_single_comp_pct", "std_single_comp_pct", 2),
        ("surface_eikmae", "mean_surface_eikmae", "std_surface_eikmae", 4),
    ]
    for src_k, mk, sk, rnd in mapping:
        vals = [float(s[src_k]) for s in ps if src_k in s and s[src_k] is not None]
        if len(vals) == n:
            out[mk] = round(float(np.mean(vals)), rnd)
            out[sk] = round(float(np.std(vals, ddof=ddof)), rnd)
    return out


def _walk_recompute(obj):
    if isinstance(obj, dict):
        if "per_seed" in obj and isinstance(obj["per_seed"], list) and len(obj["per_seed"]) > 0:
            return _recompute_block(obj)
        return {k: _walk_recompute(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_walk_recompute(x) for x in obj]
    return obj


def main():
    sources = {
        "tmlr2_full5422": RUN_LOGS / "LATEST_TMLR2_full5422_dit_reflow_edit.json",
        "rev2_stage2_matched": RUN_LOGS / "LATEST_TMLR_REV2_stage2_matched_budgets.json",
        "rev2_stage1_gd": RUN_LOGS / "LATEST_TMLR_REV2_stage1_gd_fig1_fig8.json",
    }
    locked = {
        "protocol": "Phase0_ddof1_lock",
        "coord_scale": "unit_cube_[-0.5,0.5]",
        "std_ddof": 1,
        "canonical_df_rule": "temper_clip_per_shape_then_mean_sqrt",
        "sources": {},
    }
    for name, path in sources.items():
        if not path.exists():
            print(f"[SKIP] Missing {path}")
            continue
        raw = json.load(path.open("r", encoding="utf-8"))
        locked["sources"][name] = _walk_recompute(raw.get("metrics", raw))

    # Print summary table of old ddof=0 vs new ddof=1 for sanity verification
    print("=== PHASE 0 UNBIASED ddof=1 BASELINE SUMMARY ===")
    for src_name, sec in locked["sources"].items():
        def _show(node, prefix=""):
            if isinstance(node, dict):
                if "per_seed" in node and "std_1nna_pct" in node:
                    print(
                        f"  {src_name}.{prefix}: "
                        f"1-NNA={node['mean_1nna_pct']}±{node['std_1nna_pct']}% | "
                        f"COV={node['mean_cov_pct']}±{node['std_cov_pct']}% | "
                        f"MMD={node['mean_mmd_x1e3']:.4f}±{node.get('std_mmd_x1e3', 0):.4f} | "
                        f"JSD={node['mean_jsd']:.5f}±{node.get('std_jsd', 0):.5f} | "
                        f"1C={node['mean_single_comp_pct']}±{node['std_single_comp_pct']}% "
                        f"(ddof={node['std_ddof']}, n={node['n_seeds']})"
                    )
                else:
                    for k, v in node.items():
                        _show(v, f"{prefix}.{k}" if prefix else k)
        _show(sec)

    out_p = RUN_LOGS / "LATEST_PHASE0_ddof1_baseline.json"
    with out_p.open("w", encoding="utf-8") as f:
        json.dump(locked, f, indent=2)
    print(f"Wrote {out_p}")


if __name__ == "__main__":
    main()
