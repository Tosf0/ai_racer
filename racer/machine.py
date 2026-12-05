"""Hardware settings for training - separate for every computer.

Order (later overrides earlier):
  1. automatic, from the computer (CPU thread count)
  2. machine.toml in the project root (not in git - every computer has its own;
     template: machine.example.toml); another file via the RACER_MACHINE environment variable
  3. train.py switches (--envs, --machine)

Must not import torch or stable_baselines3 (simulation processes import it too).
"""
import ctypes
import os
import sys
import tomllib
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FILE = ROOT / "machine.toml"
PRIORITIES = ("normal", "below_normal", "idle")
KEYS = ("n_envs", "device", "torch_threads", "priority", "cpu_cores", "keep_awake")


# Memory per process, measured on Windows (RSS = physical RAM, commit = what counts against RAM + paging file).
# A simulation process (OpenBLAS threads limited to 1, see parallel.py) is small; the process that imports torch is not.
SIM_RAM_MB, SIM_COMMIT_MB = 70, 40
TORCH_RAM_MB, TORCH_COMMIT_MB = 700, 1500   # training main process (torch + stable_baselines3 + buffers), with margin


class _MemStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong) for n in ("tot_phys", "avail_phys", "tot_commit", "avail_commit", "tot_virt",
                                         "avail_virt", "avail_ext")]


def free_memory() -> tuple[float, float | None]:
    """-> (free physical RAM in MB, free commit in MB or None). Commit = RAM + paging file that can still be promised
    to processes; when it runs out, Windows fails with WinError 1455 ("paging file is too small") although RAM looks free."""
    ram = psutil.virtual_memory().available / 1024 ** 2
    if sys.platform != "win32":
        return ram, None
    st = _MemStatus()
    st.length = ctypes.sizeof(st)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return ram, None
    return ram, st.avail_commit / 1024 ** 2


def fit_n_envs(wanted: int, reserve_ram_mb: float = TORCH_RAM_MB, reserve_commit_mb: float = TORCH_COMMIT_MB,
               minimum: int = 4) -> tuple[int, str | None]:
    """Reduce the number of simulations so that they fit into the memory that is free right now.
    -> (n_envs, explanation or None when nothing was reduced). Never goes below `minimum`."""
    ram, commit = free_memory()
    fit = int(max(0.0, ram - reserve_ram_mb) // SIM_RAM_MB)
    limit = "free RAM"
    if commit is not None:
        by_commit = int(max(0.0, commit - reserve_commit_mb) // SIM_COMMIT_MB)
        if by_commit < fit:
            fit, limit = by_commit, "free paging file"
    n = max(minimum, min(wanted, fit))
    if n >= wanted:
        return wanted, None
    return n, (f"n_envs {wanted} -> {n}: only {ram:.0f} MB RAM"
               + (f" / {commit:.0f} MB commit" if commit is not None else "") + f" free ({limit} is the limit)")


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
        "keep_awake": True,                    # the computer must not go to sleep while training runs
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
    if not isinstance(res["keep_awake"], bool):
        raise SystemExit(f"keep_awake must be true or false, not {res['keep_awake']!r}")
    res["n_envs"], note = fit_n_envs(res["n_envs"])
    if note:
        source += f" ({note})"
    return res, source


def keep_awake() -> bool:
    """Windows: the computer does not go to sleep while this process runs (the display may still turn off).
    Nothing changes in the system settings - the request belongs to the calling thread and ends with the process.
    Call it from the main thread. -> True when it was applied."""
    if sys.platform != "win32":
        return False
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))


def machine_summary() -> str:
    """Short description of the computer for the log."""
    ram = psutil.virtual_memory().total / 1024 ** 3
    return f"{psutil.cpu_count(logical=False)} cores / {psutil.cpu_count()} threads, {ram:.0f} GB RAM"
