#!/usr/bin/env python3
"""Read-only live HTML progress & T4 ETA tracker for the Full TMLR campaign.

Reads (never mutates):
  1. Parent conversation transcript JSONL (latest update_steps + timestamps + recent replies)
  2. Local run_logs/LATEST_*.json completed experiment records
  3. Colab CLI status (`wsl -d Ubuntu -- bash -lc "colab usage; colab sessions"`, 60s TTL cache)

Usage:
  Live auto-refresh server (http://localhost:8765):
      python progress_tracking/live_dashboard.py

  One-shot static HTML snapshot (progress_tracking/live_tracker.html):
      python progress_tracking/live_dashboard.py --snapshot
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import http.server
import json
import os
import re
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_LOGS_DIR = REPO_ROOT / "run_logs"
PROGRESS_DIR = Path(__file__).resolve().parent
DEFAULT_SNAPSHOT = PROGRESS_DIR / "live_tracker.html"
DEFAULT_TRANSCRIPT = Path(
    r"C:\Users\janss\.gemini\antigravity\brain\39ece6c4-5526-4904-bf52-64e57a58b610"
    r"\.system_generated\logs\transcript.jsonl"
)

# Calibrated T4 --high-mem estimates: (substring, est_hours, uses_gpu)
STAGE_ESTIMATES: list[tuple[str, float, bool]] = [
    ("phase 0", 0.2, False),
    ("phase 1", 0.8, True),
    ("phase 2", 8.5, True),
    ("phase 3a", 12.5, True),
    ("phase 3b", 5.0, True),
    ("phase 4", 1.5, False),
]
DEFAULT_T4_CU_RATE = 2.17
SAFETY_CU_FLOOR = 8.0

_COLAB_CACHE_LOCK = threading.Lock()
_COLAB_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
COLAB_CACHE_TTL = 60.0


def _match_stage_estimate(title: str) -> tuple[float, bool]:
    tl = title.lower()
    for key, hours, gpu in STAGE_ESTIMATES:
        if key in tl:
            return hours, gpu
    return 1.0, False


def _parse_iso(ts_str: str | None) -> dt.datetime | None:
    if not ts_str:
        return None
    s = ts_str.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(s)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed
    except ValueError:
        return None


def _fmt_duration(hours: float) -> str:
    total_min = max(0, int(round(hours * 60)))
    h, m = divmod(total_min, 60)
    if h == 0:
        return f"{m}m"
    if m == 0:
        return f"{h}h"
    return f"{h}h {m:02d}m"


def _fmt_local_hm(d: dt.datetime | None) -> str:
    if d is None:
        return "—"
    return d.astimezone().strftime("%Y-%m-%d %H:%M")


def _fmt_short_time(d: dt.datetime | None) -> str:
    if d is None:
        return "—"
    local = d.astimezone()
    now_local = dt.datetime.now().astimezone()
    if local.date() == now_local.date():
        return local.strftime("%H:%M")
    return local.strftime("%b %d %H:%M")


def _parse_steps_arg(raw_steps: Any) -> list[dict[str, str]]:
    if isinstance(raw_steps, str):
        try:
            data = json.loads(raw_steps)
        except json.JSONDecodeError:
            return []
    elif isinstance(raw_steps, list):
        data = raw_steps
    else:
        return []
    out: list[dict[str, str]] = []
    for item in data:
        if isinstance(item, dict) and "title" in item and "status" in item:
            out.append({"title": str(item["title"]), "status": str(item["status"])})
    return out


def _strip_markdown(text: str, max_len: int = 260) -> str:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_len:
        return text[: max_len - 1].rstrip() + "…"
    return text


def read_transcript(transcript_path: Path) -> dict[str, Any]:
    """Read parent transcript JSONL safely without ever modifying it."""
    if not transcript_path.exists():
        return {
            "found": False,
            "path": str(transcript_path),
            "steps": [],
            "step_started": {},
            "step_done": {},
            "recent_updates": [],
            "last_event_ts": None,
        }

    latest_steps: list[dict[str, str]] = []
    step_started: dict[str, str] = {}
    step_done: dict[str, str] = {}
    recent_updates: list[dict[str, str]] = []
    last_event_ts: dt.datetime | None = None

    with transcript_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            ts = _parse_iso(rec.get("created_at"))
            if ts is not None:
                last_event_ts = ts
            ts_iso = ts.isoformat() if ts else None

            tool_calls = rec.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    if tc.get("name") == "update_steps":
                        args = tc.get("args") or {}
                        parsed = _parse_steps_arg(args.get("steps"))
                        if parsed:
                            latest_steps = parsed
                            for st in parsed:
                                title = st["title"]
                                status = st["status"]
                                if status == "in_progress" and title not in step_started and ts_iso:
                                    step_started[title] = ts_iso
                                elif status == "done" and title not in step_done and ts_iso:
                                    step_done[title] = ts_iso

            if rec.get("source") == "MODEL" and rec.get("type") == "PLANNER_RESPONSE":
                content = rec.get("content")
                if isinstance(content, str) and content.strip():
                    snippet = _strip_markdown(content, max_len=280)
                    if snippet:
                        recent_updates.append(
                            {
                                "ts": ts_iso or "",
                                "time_label": _fmt_short_time(ts),
                                "text": snippet,
                            }
                        )

    return {
        "found": True,
        "path": str(transcript_path),
        "steps": latest_steps,
        "step_started": step_started,
        "step_done": step_done,
        "recent_updates": list(reversed(recent_updates[-8:])),
        "last_event_ts": last_event_ts.isoformat() if last_event_ts else None,
    }


def read_run_logs(run_logs_dir: Path) -> list[dict[str, Any]]:
    if not run_logs_dir.exists():
        return []
    items: list[dict[str, Any]] = []
    for p in run_logs_dir.glob("LATEST_*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        wall_sec = float(d.get("wall_clock_sec") or 0.0)
        items.append(
            {
                "file": p.name,
                "week_tag": str(d.get("week_tag") or ""),
                "run_id": str(d.get("run_id") or p.stem),
                "gpu_name": str(d.get("gpu_name") or "—"),
                "wall_min": round(wall_sec / 60.0, 1),
                "peak_vram_gb": d.get("peak_vram_gb"),
                "eval_n": d.get("eval_n"),
                "timestamp_utc": str(d.get("timestamp_utc") or ""),
            }
        )
    items.sort(key=lambda x: x["timestamp_utc"], reverse=True)
    return items


def read_colab_status(force: bool = False) -> dict[str, Any]:
    now = time.time()
    with _COLAB_CACHE_LOCK:
        if not force and _COLAB_CACHE["data"] is not None and (now - _COLAB_CACHE["ts"]) < COLAB_CACHE_TTL:
            return _COLAB_CACHE["data"]

    result: dict[str, Any] = {
        "ok": False,
        "checked_at": _fmt_short_time(dt.datetime.now(dt.timezone.utc)),
        "current_balance_cu": None,
        "usage_rate_hr": None,
        "active_assignments": None,
        "active_session": None,
        "raw": "",
        "error": None,
    }
    try:
        proc = subprocess.run(
            ["wsl", "-d", "Ubuntu", "--", "bash", "-lc", "colab usage; echo '---SESSIONS---'; colab sessions"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        result["raw"] = out[:2000]
        if proc.returncode == 0 or "Current balance:" in out:
            m_bal = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", out)
            m_rate = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)", out)
            m_cnt = re.search(r"Active assignments:\s*([0-9]+)", out)
            if m_bal:
                result["current_balance_cu"] = float(m_bal.group(1))
            if m_rate:
                result["usage_rate_hr"] = float(m_rate.group(1))
            if m_cnt:
                result["active_assignments"] = int(m_cnt.group(1))
            if "---SESSIONS---" in out:
                sess_part = out.split("---SESSIONS---", 1)[1]
                m_sess = re.search(r"\b(cfsd_[a-zA-Z0-9_-]+)\b", sess_part)
                if m_sess:
                    result["active_session"] = m_sess.group(1)
            result["ok"] = result["current_balance_cu"] is not None
            if not result["ok"] and not out:
                result["error"] = "Empty output from colab CLI"
        else:
            result["error"] = (proc.stderr or out or f"exit {proc.returncode}").strip()[:300]
    except subprocess.TimeoutExpired:
        result["error"] = "Timed out after 15s waiting for WSL/Colab CLI"
    except FileNotFoundError:
        result["error"] = "WSL executable not found"
    except Exception as exc:
        result["error"] = str(exc)[:300]

    with _COLAB_CACHE_LOCK:
        _COLAB_CACHE["ts"] = now
        _COLAB_CACHE["data"] = result
    return result


def fetch_active_colab_log(session_name: str | None = None) -> dict[str, Any]:
    """On-demand read-only tail of the newest /content/work/*.log on the active Colab VM."""
    if not session_name:
        st = read_colab_status()
        session_name = st.get("active_session")
    if not session_name:
        return {"ok": False, "session": None, "log": "", "error": "No active cfsd_* Colab session found."}
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", session_name):
        return {"ok": False, "session": session_name, "log": "", "error": "Invalid session name."}

    py_code = (
        "import glob, os, subprocess\n"
        "logs = sorted(glob.glob('/content/work/*.log'), key=os.path.getmtime, reverse=True)\n"
        "pids = sorted(glob.glob('/content/work/*.pid'), key=os.path.getmtime, reverse=True)\n"
        "if pids:\n"
        "    pf = pids[0]; p = open(pf).read().strip()\n"
        "    alive = (p.isdigit() and subprocess.call(['kill','-0',p], stderr=subprocess.DEVNULL) == 0)\n"
        "    print(f'[PID] {os.path.basename(pf)}={p} ALIVE={alive}')\n"
        "if not logs:\n"
        "    print('No /content/work/*.log files found.')\n"
        "else:\n"
        "    lf = logs[0]\n"
        "    lines = open(lf, errors='replace').readlines()\n"
        "    print(f'[LOG] {lf} ({len(lines)} lines)')\n"
        "    print(''.join(lines[-25:]))\n"
    )
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(py_code)
            tmp_path = Path(tf.name)
        drive = tmp_path.drive.rstrip(":").lower()
        rel = tmp_path.as_posix().split(":/", 1)[1]
        wsl_path = f"/mnt/{drive}/{rel}"
        proc = subprocess.run(
            ["wsl", "-d", "Ubuntu", "--", "bash", "-lc", f"colab exec -s {session_name} --timeout 25 -f '{wsl_path}'"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if proc.returncode == 0:
            return {"ok": True, "session": session_name, "log": out or "(empty output)", "error": None}
        return {"ok": False, "session": session_name, "log": out, "error": err[:300] or f"exit {proc.returncode}"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "session": session_name, "log": "", "error": "Timed out after 30s fetching Colab log."}
    except Exception as exc:
        return {"ok": False, "session": session_name, "log": "", "error": str(exc)[:300]}
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def build_status(transcript_path: Path, run_logs_dir: Path, force_colab: bool = False) -> dict[str, Any]:
    now_utc = dt.datetime.now(dt.timezone.utc)
    tx = read_transcript(transcript_path)
    run_logs = read_run_logs(run_logs_dir)
    colab = read_colab_status(force=force_colab)

    cu_rate = float(colab["usage_rate_hr"]) if colab.get("usage_rate_hr") else DEFAULT_T4_CU_RATE
    if cu_rate <= 0:
        cu_rate = DEFAULT_T4_CU_RATE

    stages_out: list[dict[str, Any]] = []
    total_est_h = 0.0
    completed_weighted_h = 0.0
    remaining_total_h = 0.0
    remaining_gpu_h = 0.0
    active_stage: dict[str, Any] | None = None
    done_count = 0

    for st in tx["steps"]:
        title = st["title"]
        status = st["status"]
        est_h, uses_gpu = _match_stage_estimate(title)
        started_dt = _parse_iso(tx["step_started"].get(title))
        done_dt = _parse_iso(tx["step_done"].get(title))

        elapsed_h = 0.0
        remaining_h = est_h
        pct = 0.0

        if status == "done":
            done_count += 1
            if started_dt and done_dt and done_dt >= started_dt:
                elapsed_h = (done_dt - started_dt).total_seconds() / 3600.0
            remaining_h = 0.0
            pct = 100.0
            completed_weighted_h += est_h
        elif status == "skipped":
            done_count += 1
            remaining_h = 0.0
            pct = 100.0
            completed_weighted_h += est_h
        elif status == "in_progress":
            if started_dt:
                elapsed_h = max(0.0, (now_utc - started_dt).total_seconds() / 3600.0)
            remaining_h = max(0.15, est_h - elapsed_h) if est_h > 0 else 0.0
            if est_h > 0:
                pct = min(98.0, (elapsed_h / est_h) * 100.0)
                completed_weighted_h += min(est_h * 0.98, elapsed_h)
            remaining_total_h += remaining_h
            if uses_gpu:
                remaining_gpu_h += remaining_h
        else:
            remaining_total_h += est_h
            if uses_gpu:
                remaining_gpu_h += est_h

        total_est_h += est_h
        row = {
            "title": title,
            "status": status,
            "est_h": round(est_h, 2),
            "est_label": _fmt_duration(est_h) if est_h > 0 else "0m",
            "uses_gpu": uses_gpu,
            "started_at": _fmt_short_time(started_dt),
            "elapsed_h": round(elapsed_h, 2),
            "elapsed_label": _fmt_duration(elapsed_h) if elapsed_h > 0 or status == "in_progress" else "—",
            "remaining_h": round(remaining_h, 2),
            "remaining_label": _fmt_duration(remaining_h) if remaining_h > 0 else ("Done" if status == "done" else "—"),
            "pct": round(pct, 1),
            "est_cu": round((est_h * cu_rate) if uses_gpu else 0.0, 1),
            "rem_cu": round((remaining_h * cu_rate) if uses_gpu else 0.0, 1),
        }
        stages_out.append(row)
        if status == "in_progress" and active_stage is None:
            active_stage = row

    overall_pct = round((completed_weighted_h / total_est_h) * 100.0, 1) if total_est_h > 0 else 0.0
    remaining_cu = round(remaining_gpu_h * cu_rate, 1)
    finish_dt = now_utc + dt.timedelta(hours=remaining_total_h) if remaining_total_h > 0 else now_utc

    balance = colab.get("current_balance_cu")
    projected_left = round(balance - remaining_cu, 1) if balance is not None else None
    margin_ok = (projected_left is not None and projected_left >= SAFETY_CU_FLOOR)

    return {
        "generated_at": now_utc.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
        "transcript_found": tx["found"],
        "transcript_path": tx["path"],
        "last_event_label": _fmt_short_time(_parse_iso(tx["last_event_ts"])),
        "cu_rate_assumed": round(cu_rate, 2),
        "safety_cu_floor": SAFETY_CU_FLOOR,
        "summary": {
            "overall_pct": overall_pct,
            "done_stages": done_count,
            "total_stages": len(stages_out),
            "total_est_label": _fmt_duration(total_est_h),
            "remaining_total_h": round(remaining_total_h, 2),
            "remaining_total_label": _fmt_duration(remaining_total_h),
            "remaining_gpu_label": _fmt_duration(remaining_gpu_h),
            "eta_finish_local": _fmt_local_hm(finish_dt),
            "remaining_cu": remaining_cu,
            "projected_cu_left": projected_left,
            "margin_ok": margin_ok,
            "active_stage": active_stage,
        },
        "colab": colab,
        "stages": stages_out,
        "recent_updates": tx["recent_updates"],
        "run_logs": run_logs,
    }


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>CFSD TMLR — Live T4 ETA & Progress Tracker</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --panel-2: #162033;
    --border: #243044;
    --text: #e5edf8;
    --muted: #93a4be;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --bad: #ef4444;
    --run: #60a5fa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 24px 20px 44px; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 18px;
  }
  h1 { margin: 0; font-size: 22px; font-weight: 700; letter-spacing: -0.01em; }
  .sub { color: var(--muted); font-size: 13px; margin-top: 3px; }
  .pill {
    display: inline-flex; align-items: center; gap: 7px;
    padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 600;
    background: var(--panel); border: 1px solid var(--border); color: var(--muted);
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--ok); display: inline-block; }
  .dot.static { background: var(--warn); }
  .kpis {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px;
    margin-bottom: 16px;
  }
  @media (max-width: 900px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 520px) { .kpis { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 16px;
  }
  .kpi-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .kpi-val { font-size: 22px; font-weight: 700; margin: 6px 0 3px; }
  .kpi-sub { font-size: 12px; color: var(--muted); }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600;
  }
  .b-done { background: rgba(34,197,94,.16); color: #86efac; }
  .b-run { background: rgba(96,165,250,.18); color: #93c5fd; }
  .b-pend { background: rgba(148,163,184,.14); color: #cbd5e1; }
  .b-fail { background: rgba(239,68,68,.18); color: #fca5a5; }
  .b-ok { background: rgba(34,197,94,.16); color: #86efac; }
  .b-warn { background: rgba(245,158,11,.18); color: #fcd34d; }
  .bar-bg {
    height: 12px; background: #1e293b; border-radius: 999px; overflow: hidden; margin-top: 8px;
  }
  .bar-fill {
    height: 100%; background: linear-gradient(90deg, #38bdf8, #22c55e); border-radius: 999px;
    transition: width 0.35s ease;
  }
  .bar-sm { height: 7px; margin-top: 5px; }
  h2 { margin: 0 0 10px; font-size: 14px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: middle; }
  th { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600; }
  tr:last-child td { border-bottom: none; }
  .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .grid2 { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 14px; margin-top: 14px; }
  @media (max-width: 900px) { .grid2 { grid-template-columns: 1fr; } }
  .feed-item { padding: 9px 0; border-bottom: 1px solid var(--border); font-size: 12.5px; }
  .feed-item:last-child { border-bottom: none; }
  .feed-ts { color: var(--accent); font-weight: 600; font-size: 11.5px; margin-right: 6px; }
  .btn {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    padding: 6px 12px; border-radius: 8px; cursor: pointer; font-size: 12px; font-weight: 600;
  }
  .btn:hover { border-color: var(--accent); color: var(--accent); }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  pre {
    background: #060b14; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 12px; font-size: 11.5px; overflow-x: auto; max-height: 280px;
    color: #cbd5e1; margin: 10px 0 0; white-space: pre-wrap;
  }
  .note {
    margin-top: 14px; font-size: 12px; color: var(--muted);
    background: rgba(56,189,248,.07); border: 1px solid rgba(56,189,248,.22);
    border-radius: 10px; padding: 10px 13px;
  }
  code { background: #1e293b; padding: 1px 5px; border-radius: 4px; font-size: 11.5px; color: #e2e8f0; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>CFSD TMLR — Live T4 Progress &amp; ETA Tracker</h1>
      <div class="sub" id="subline">Loading status…</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <span class="pill" id="mode-pill"><span class="dot" id="mode-dot"></span><span id="mode-text">Live</span></span>
      <button class="btn" id="refresh-btn" onclick="refreshStatus(true)">Refresh Now</button>
    </div>
  </header>

  <div class="kpis">
    <div class="card">
      <div class="kpi-label">Active Stage &amp; Stage ETA</div>
      <div class="kpi-val" id="kpi-active">—</div>
      <div class="kpi-sub" id="kpi-active-sub">—</div>
    </div>
    <div class="card">
      <div class="kpi-label">Total Remaining (T4)</div>
      <div class="kpi-val" id="kpi-rem">—</div>
      <div class="kpi-sub" id="kpi-eta-sub">—</div>
    </div>
    <div class="card">
      <div class="kpi-label">Colab CU Balance</div>
      <div class="kpi-val" id="kpi-cu">—</div>
      <div class="kpi-sub" id="kpi-cu-sub">—</div>
    </div>
    <div class="card">
      <div class="kpi-label">Stages &amp; Run Logs</div>
      <div class="kpi-val" id="kpi-stages">—</div>
      <div class="kpi-sub" id="kpi-logs-sub">—</div>
    </div>
  </div>

  <div class="card" style="margin-bottom:14px;">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <h2 style="margin:0;">Overall Time-Weighted Progress (T4 --high-mem)</h2>
      <strong id="overall-pct" style="font-variant-numeric:tabular-nums;">0%</strong>
    </div>
    <div class="bar-bg"><div class="bar-fill" id="overall-bar" style="width:0%"></div></div>
  </div>

  <div class="card">
    <h2>Stage Timeline &amp; Calibrated T4 Estimates</h2>
    <table>
      <thead>
        <tr>
          <th style="width:110px;">Status</th>
          <th>Stage</th>
          <th class="num">Est. T4</th>
          <th class="num">Elapsed</th>
          <th class="num">Remaining</th>
          <th class="num">Est. CU</th>
          <th style="width:120px;">Progress</th>
        </tr>
      </thead>
      <tbody id="stage-rows"></tbody>
    </table>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>Recent Chat Updates (Parent Transcript)</h2>
      <div id="chat-feed"></div>
    </div>
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
        <h2 style="margin:0;">Active Colab Log (On-Demand)</h2>
        <button class="btn" id="colab-log-btn" onclick="fetchColabLog()">Fetch Active Colab Log</button>
      </div>
      <div class="kpi-sub" id="colab-session-info" style="margin-top:6px;">—</div>
      <pre id="colab-log-out">Click "Fetch Active Colab Log" to inspect the latest 25 lines of /content/work/*.log.</pre>
    </div>
  </div>

  <div class="card" style="margin-top:14px;">
    <h2>Completed run_logs/LATEST_*.json Artifacts</h2>
    <table>
      <thead>
        <tr>
          <th>Tag</th>
          <th>Run ID</th>
          <th>GPU</th>
          <th class="num">Wall (min)</th>
          <th class="num">Peak VRAM</th>
          <th class="num">Eval N</th>
          <th>Timestamp (UTC)</th>
        </tr>
      </thead>
      <tbody id="runlog-rows"></tbody>
    </table>
  </div>

  <div class="note" id="mode-note"></div>
</div>

<script>
const EMBEDDED_DATA = __EMBEDDED_DATA__;
const IS_LIVE_SERVER = window.location.protocol === "http:" || window.location.protocol === "https:";

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function badgeClass(status) {
  if (status === "done" || status === "skipped") return "b-done";
  if (status === "in_progress") return "b-run";
  if (status === "failed") return "b-fail";
  return "b-pend";
}

function render(d) {
  const s = d.summary || {};
  const c = d.colab || {};
  document.getElementById("subline").textContent =
    `Updated ${d.generated_at} · Last chat event: ${d.last_event_label} · T4 rate: ${d.cu_rate_assumed} CU/hr`;

  const act = s.active_stage;
  document.getElementById("kpi-active").textContent = act ? act.remaining_label + " left" : (s.done_stages === s.total_stages && s.total_stages > 0 ? "Complete" : "Idle");
  document.getElementById("kpi-active-sub").textContent = act
    ? `${act.title} (elapsed ${act.elapsed_label} / est ${act.est_label})`
    : "No stage marked in_progress";

  document.getElementById("kpi-rem").textContent = s.remaining_total_label || "—";
  document.getElementById("kpi-eta-sub").textContent =
    `GPU left: ${s.remaining_gpu_label || "—"} · ETA: ${s.eta_finish_local || "—"}`;

  if (c.current_balance_cu !== null && c.current_balance_cu !== undefined) {
    document.getElementById("kpi-cu").textContent = `${c.current_balance_cu.toFixed(2)} CU`;
    const cls = s.margin_ok ? "b-ok" : "b-warn";
    const lbl = s.margin_ok ? "Safe margin" : "Tight margin";
    document.getElementById("kpi-cu-sub").innerHTML =
      `Need ~${s.remaining_cu} CU · Left: ${s.projected_cu_left} CU <span class="badge ${cls}">${lbl}</span>`;
  } else {
    document.getElementById("kpi-cu").textContent = "Unavailable";
    document.getElementById("kpi-cu-sub").textContent = c.error || "Colab CLI not reachable";
  }

  document.getElementById("kpi-stages").textContent = `${s.done_stages} / ${s.total_stages}`;
  document.getElementById("kpi-logs-sub").textContent =
    `${(d.run_logs || []).length} LATEST_*.json logs · ${c.active_assignments ?? "?"} active VM(s)`;

  document.getElementById("overall-pct").textContent = `${s.overall_pct}%`;
  document.getElementById("overall-bar").style.width = `${Math.max(0, Math.min(100, s.overall_pct))}%`;

  const tbody = document.getElementById("stage-rows");
  tbody.innerHTML = (d.stages || []).map(r => `
    <tr>
      <td><span class="badge ${badgeClass(r.status)}">${esc(r.status)}</span></td>
      <td><strong>${esc(r.title)}</strong>${r.uses_gpu ? '' : ' <span style="color:var(--muted);font-size:11px;">(CPU)</span>'}</td>
      <td class="num">${esc(r.est_label)}</td>
      <td class="num">${esc(r.elapsed_label)}</td>
      <td class="num">${esc(r.remaining_label)}</td>
      <td class="num">${r.uses_gpu ? r.rem_cu.toFixed(1) + ' / ' + r.est_cu.toFixed(1) : '0'}</td>
      <td>
        <div class="bar-bg bar-sm"><div class="bar-fill" style="width:${r.pct}%"></div></div>
      </td>
    </tr>
  `).join("") || `<tr><td colspan="7" style="color:var(--muted);">No stages found in transcript.</td></tr>`;

  const feed = document.getElementById("chat-feed");
  feed.innerHTML = (d.recent_updates || []).map(u => `
    <div class="feed-item"><span class="feed-ts">${esc(u.time_label)}</span>${esc(u.text)}</div>
  `).join("") || `<div class="feed-item" style="color:var(--muted);">No recent model updates found.</div>`;

  const sessInfo = c.active_session
    ? `Active session: <code>${esc(c.active_session)}</code> · Rate: ${c.usage_rate_hr ?? 0} CU/hr (checked ${esc(c.checked_at)})`
    : (c.ok ? `No active cfsd_* session found (checked ${esc(c.checked_at)})` : `Colab status unavailable: ${esc(c.error || "unknown")}`);
  document.getElementById("colab-session-info").innerHTML = sessInfo;

  const rtbody = document.getElementById("runlog-rows");
  rtbody.innerHTML = (d.run_logs || []).map(l => `
    <tr>
      <td><span class="badge b-pend">${esc(l.week_tag)}</span></td>
      <td><code>${esc(l.run_id)}</code></td>
      <td>${esc(l.gpu_name)}</td>
      <td class="num">${l.wall_min}</td>
      <td class="num">${l.peak_vram_gb !== null && l.peak_vram_gb !== undefined ? Number(l.peak_vram_gb).toFixed(2) + ' GB' : '—'}</td>
      <td class="num">${l.eval_n ?? '—'}</td>
      <td style="color:var(--muted);font-size:12px;">${esc((l.timestamp_utc || '').replace('T',' ').slice(0,19))}</td>
    </tr>
  `).join("") || `<tr><td colspan="7" style="color:var(--muted);">No LATEST_*.json files found.</td></tr>`;
}

async function refreshStatus(force = false) {
  if (!IS_LIVE_SERVER) return;
  try {
    const resp = await fetch(`/api/status${force ? "?force=1" : ""}`, { cache: "no-store" });
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    const data = await resp.json();
    render(data);
  } catch (err) {
    document.getElementById("subline").textContent = "Refresh error: " + err.message;
  }
}

async function fetchColabLog() {
  const pre = document.getElementById("colab-log-out");
  const btn = document.getElementById("colab-log-btn");
  if (!IS_LIVE_SERVER) {
    pre.textContent = "Start the live server to fetch active Colab logs:\n  python progress_tracking/live_dashboard.py";
    return;
  }
  btn.disabled = true;
  pre.textContent = "Fetching last 25 lines from active Colab VM…";
  try {
    const resp = await fetch("/api/colab_log", { cache: "no-store" });
    const data = await resp.json();
    if (data.ok) {
      pre.textContent = `[Session: ${data.session}]\n${data.log}`;
    } else {
      pre.textContent = `Could not fetch log (${data.session || "no session"}): ${data.error}\n${data.log || ""}`;
    }
  } catch (err) {
    pre.textContent = "Error fetching Colab log: " + err.message;
  } finally {
    btn.disabled = false;
  }
}

if (IS_LIVE_SERVER) {
  document.getElementById("mode-text").textContent = "Live (15s auto-refresh)";
  document.getElementById("mode-note").innerHTML =
    "Read-only live server reading parent chat <code>transcript.jsonl</code>, <code>run_logs/LATEST_*.json</code>, and cached <code>colab usage</code> (60s TTL).";
  try {
    render(EMBEDDED_DATA);
  } catch (err) {
    document.getElementById("subline").textContent = "Render error: " + err.message;
  }
  setInterval(() => refreshStatus(false), 15000);
} else {
  document.getElementById("mode-dot").classList.add("static");
  document.getElementById("mode-text").textContent = "Static Snapshot";
  document.getElementById("refresh-btn").disabled = true;
  document.getElementById("mode-note").innerHTML =
    "Viewing a static snapshot (<code>file://</code>). For 15-second auto-refresh and on-demand Colab log fetching, run: <code>python progress_tracking/live_dashboard.py</code> and open <code>http://localhost:8765</code>.";
  try {
    render(EMBEDDED_DATA);
  } catch (err) {
    document.getElementById("subline").textContent = "Render error: " + err.message;
  }
}
</script>
</body>
</html>
"""


def render_html(status_data: dict[str, Any]) -> str:
    payload = (
        json.dumps(status_data, ensure_ascii=False)
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    return HTML_TEMPLATE.replace("__EMBEDDED_DATA__", payload)


def make_handler(transcript_path: Path, run_logs_dir: Path):
    class DashboardHandler(http.server.BaseHTTPRequestHandler):
        def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path_only, _, query = self.path.partition("?")
            if path_only in ("/", "/index.html"):
                data = build_status(transcript_path, run_logs_dir, force_colab=False)
                self._send_bytes(200, render_html(data).encode("utf-8"), "text/html; charset=utf-8")
            elif path_only == "/api/status":
                force = "force=1" in query
                data = build_status(transcript_path, run_logs_dir, force_colab=force)
                self._send_bytes(200, json.dumps(data).encode("utf-8"), "application/json; charset=utf-8")
            elif path_only == "/api/colab_log":
                data = fetch_active_colab_log()
                self._send_bytes(200, json.dumps(data).encode("utf-8"), "application/json; charset=utf-8")
            else:
                self._send_bytes(404, b"Not found", "text/plain; charset=utf-8")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return DashboardHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="Live HTML progress & T4 ETA tracker (read-only)")
    ap.add_argument("--transcript", type=Path, default=DEFAULT_TRANSCRIPT)
    ap.add_argument("--run_logs", type=Path, default=RUN_LOGS_DIR)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--snapshot", action="store_true", help="Write static HTML snapshot and exit")
    ap.add_argument("--out", type=Path, default=DEFAULT_SNAPSHOT)
    args = ap.parse_args()

    if args.snapshot:
        data = build_status(args.transcript, args.run_logs, force_colab=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(render_html(data), encoding="utf-8")
        print(f"WROTE_SNAPSHOT={args.out}")
        print(json.dumps({"summary": data["summary"], "colab": {k: data["colab"][k] for k in ("ok", "current_balance_cu", "usage_rate_hr", "active_assignments", "active_session", "error")}, "n_stages": len(data["stages"]), "n_updates": len(data["recent_updates"]), "n_run_logs": len(data["run_logs"])}, indent=2))
        return

    handler = make_handler(args.transcript, args.run_logs)
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer((args.host, args.port), handler) as httpd:
        print(f"Serving CFSD live tracker at http://{args.host}:{args.port} (Ctrl+C to stop)", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
