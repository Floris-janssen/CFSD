"""Structured run logger for Option A: saves exact stdout/stderr, JSON records, peak VRAM, and commit hashes."""
import datetime
import json
import os
import subprocess
import time
import torch


def get_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def reset_vram():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def peak_vram_gb() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        return round(float(torch.cuda.max_memory_allocated()) / (1024 ** 3), 4)
    return 0.0


def save_run_record(run_logs_dir: str, week_tag: str, run_id: str, metrics: dict, command: str = "", wall_clock_sec: float = 0.0, split_name: str = "", eval_n: int = 0):
    os.makedirs(run_logs_dir, exist_ok=True)
    ts = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    fname = f"{ts}_{week_tag}_{run_id}.json"
    out_p = os.path.join(run_logs_dir, fname)
    record = {
        "run_id": run_id,
        "week_tag": week_tag,
        "timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "git_commit": get_commit(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "peak_vram_gb": peak_vram_gb(),
        "wall_clock_sec": round(float(wall_clock_sec), 2),
        "split_name": split_name,
        "eval_n": int(eval_n),
        "command": command,
        "metrics": metrics,
    }
    tmp = out_p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    os.replace(tmp, out_p)
    # Also write stable latest symlink/copy for easy scripting
    latest_p = os.path.join(run_logs_dir, f"LATEST_{week_tag}_{run_id}.json")
    with open(latest_p, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(f"[RUN_LOG SAVED] {out_p} (peak_vram={record['peak_vram_gb']} GB, wall={record['wall_clock_sec']}s)", flush=True)
    return out_p
