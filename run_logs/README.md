# Option A Exact Execution Logs (`run_logs/`)

Every single script, training run, evaluation, ablation, and baseline executed under `option_a_master_plan_iclr_neurips_main_track.md` must write its exact, unedited logs here before any metrics are entered into `progress_tracking/`.

## Naming Convention
- Raw stdout/stderr log: `YYYYMMDD_HHMMSS_<week>_<run_id>.log`
- Exact machine-readable metrics + config + commit + VRAM + runtime: `YYYYMMDD_HHMMSS_<week>_<run_id>.json`
- Multi-angle visual audit sheets (10-view & side-by-side comparisons): `visual_audits/<week>_<run_id>_*.png`

## Rules
1. Never overwrite or delete prior logs — failed runs and triggered Stop Conditions are permanently archived.
2. Every `.json` record must include `git_commit`, `timestamp`, `gpu_name`, `peak_vram_gb`, `wall_clock_sec`, `split_name`, `eval_n`, and `command`.
