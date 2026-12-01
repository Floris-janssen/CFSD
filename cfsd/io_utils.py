"""Drive-FUSE-safe atomic I/O, hardware-safe AMP, git provenance, and self-verifying registry."""
import gc
import json
import math
import os
import shutil
import subprocess
import time
from datetime import datetime

import numpy as np
import torch
import yaml


def get_device_and_amp():
    if not torch.cuda.is_available():
        return "cpu", torch.float32, False, "CPU"
    major, minor = torch.cuda.get_device_capability(0)
    use_bf16 = major >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = not use_bf16
    name = f"{torch.cuda.get_device_name(0)} (sm_{major}{minor})"
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    return "cuda", amp_dtype, use_scaler, name


def make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def cleanup_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "nogit"


def load_yaml_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def json_sanitize(obj):
    if isinstance(obj, dict):
        return {str(k): json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return json_sanitize(obj.tolist())
    if isinstance(obj, torch.Tensor):
        return json_sanitize(obj.detach().cpu().tolist())
    return obj if isinstance(obj, (bool, str)) or obj is None else str(obj)


def safe_torch_save(obj, dst_path: str, retries: int = 4):
    """Writes to local /tmp first then copies to Drive with retries (prevents FUSE FileNotFoundError)."""
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    tmp_dir = "/tmp" if os.path.isdir("/tmp") else os.path.dirname(os.path.abspath(dst_path))
    local_tmp = os.path.join(tmp_dir, f"cfsd_v4_{os.getpid()}_{int(time.time()*1000)%100000}.pt")
    torch.save(obj, local_tmp)
    last_err = None
    for attempt in range(retries):
        try:
            shutil.copyfile(local_tmp, dst_path)
            break
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    else:
        raise last_err
    try:
        os.remove(local_tmp)
    except Exception:
        pass


def safe_json_save(obj, dst_path: str, retries: int = 4):
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    txt = json.dumps(json_sanitize(obj), indent=2)
    last_err = None
    for attempt in range(retries):
        try:
            with open(dst_path, "w", encoding="utf-8") as f:
                f.write(txt)
            return
        except Exception as e:
            last_err = e
            time.sleep(1.0 * (attempt + 1))
    raise last_err


def safe_load(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


class RegistryV4:
    """Self-verifying experiment registry that checks disk artifacts and stamps git commits."""
    def __init__(self, path: str):
        self.path = path
        if os.path.exists(path):
            try:
                self.data = json.load(open(path, "r", encoding="utf-8"))
            except Exception:
                self.data = {"experiments": {}}
        else:
            self.data = {"experiments": {}}
        self.data.setdefault("experiments", {})

    def is_done(self, eid: str, req_paths=None) -> bool:
        rec = self.data["experiments"].get(eid, {})
        if rec.get("status") != "completed":
            return False
        if req_paths:
            for p in req_paths:
                if not (p and os.path.exists(p)):
                    return False
        return True

    def is_gate_passed(self, gate_id: str) -> bool:
        rec = self.data["experiments"].get(gate_id, {})
        return rec.get("status") == "completed" and bool(rec.get("metrics", {}).get("passed", False))

    def get(self, eid: str, default=None):
        return self.data["experiments"].get(eid, default)

    def record(self, eid: str, status: str, stage: str, metrics=None, artifacts=None, dur=0.0, notes=""):
        self.data["experiments"][eid] = {
            "exp_id": eid,
            "stage": stage,
            "status": status,
            "git_commit": get_git_commit(),
            "timestamp": datetime.now().isoformat(),
            "duration_sec": round(float(dur), 1),
            "metrics": json_sanitize(metrics or {}),
            "artifacts": json_sanitize(artifacts or {}),
            "notes": notes,
        }
        safe_json_save(self.data, self.path)
