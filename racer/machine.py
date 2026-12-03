"""Hardware settings for training - separate for every computer.

Order (later overrides earlier):
  1. automatic, from the computer (CPU thread count)
  2. machine.toml in the project root (not in git - every computer has its own;
     template: machine.example.toml); another file via the RACER_MACHINE environment variable
  3. train.py switches (--envs, --machine)

Must not import torch or stable_baselines3 (simulation processes import it too).
"""
import os
import tomllib
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FILE = ROOT / "machine.toml"
PRIORITIES = ("normal", "below_normal", "idle")
KEYS = ("n_envs", "device", "torch_threads", "priority", "cpu_cores")


def auto_resources() -> dict:
    """Estimate from the CPU thread count. Measured on 16 threads (bench_speed.py): fastest was
    28 simulations + 8 network threads. Simulations are light processes (~70 MB RAM); the main cost
    is the overhead of network calls, so there are more simulations than threads."""
    n = psutil.cpu_count() or 4
    return {
        "n_envs": max(4, min(64, round(n * 1.75))),
        "device": "cpu",                       # small network - the GPU was not faster
        "torch_threads": max(1, min(8, n // 2)),
        "priority": "normal",
        "cpu_cores": None,                     # None = all threads
    }


def load_resources(path: str | Path | None = None) -> tuple[dict, str]:
    """-> (settings, where they came from). Unknown keys and bad values fail right at the start."""
    res = auto_resources()
    source = "auto"
    path = Path(path or os.environ.get("RACER_MACHINE") or DEFAULT_FILE)
    if path.exists():
        with open(path, "rb") as f:
            data = tomllib.load(f).get("resources", {})
        unknown = set(data) - set(KEYS)
        if unknown:
            raise SystemExit(f"{path}: unknown keys {sorted(unknown)} (allowed: {', '.join(KEYS)})")
        if data.get("cpu_cores") == 0:
            data["cpu_cores"] = None
        res.update(data)
        source = str(path)
    elif path != DEFAULT_FILE:
        raise SystemExit(f"Machine settings file does not exist: {path}")
    if res["priority"] not in PRIORITIES:
        raise SystemExit(f"priority must be one of {PRIORITIES}, not {res['priority']!r}")
    if res["device"] not in ("cpu", "cuda", "auto"):
        raise SystemExit(f"device must be cpu, cuda or auto, not {res['device']!r}")
    n_cpu = psutil.cpu_count() or 1
    if res["cpu_cores"] is not None and not 1 <= res["cpu_cores"] <= n_cpu:
        raise SystemExit(f"cpu_cores must be 1..{n_cpu} (or 0 = all)")
    return res, source


def machine_summary() -> str:
    """Short description of the computer for the log."""
    ram = psutil.virtual_memory().total / 1024 ** 3
    return f"{psutil.cpu_count(logical=False)} cores / {psutil.cpu_count()} threads, {ram:.0f} GB RAM"
