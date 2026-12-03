"""Computer load and training processes."""
import subprocess
import time

import psutil

_gpu_cache = {"t": 0.0, "v": None}
_proc_cache: dict[int, psutil.Process] = {}


def gpu_stats():
    if time.time() - _gpu_cache["t"] < 3:
        return _gpu_cache["v"]
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip().split(", ")
        v = {"name": out[0], "util": int(out[1]), "mem_used": int(out[2]), "mem_total": int(out[3])}
    except Exception:
        v = None
    _gpu_cache.update(t=time.time(), v=v)
    return v


def training_processes():
    """train.py processes (main + simulations). cpu_percent needs the same process object between calls."""
    found = {}
    for p in psutil.process_iter(["name", "cmdline"]):
        try:
            cl = p.info["cmdline"] or []
            if "python" in (p.info["name"] or "").lower() and any(c.endswith("train.py") for c in cl):
                for q in [p, *p.children(recursive=True)]:
                    found[q.pid] = _proc_cache.get(q.pid, q)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    _proc_cache.clear()
    _proc_cache.update(found)
    cpu, ram = 0.0, 0
    for p in found.values():
        try:
            cpu += p.cpu_percent(None)
            ram += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return len(found), cpu / 100, ram / 1e9


def system_stats() -> dict:
    vm = psutil.virtual_memory()
    n_proc, threads, train_ram = training_processes()
    return {
        "cpu": psutil.cpu_percent(None), "cpu_count": psutil.cpu_count(),
        "ram_used": vm.used / 1e9, "ram_total": vm.total / 1e9, "gpu": gpu_stats(),
        "train_procs": n_proc, "train_threads": threads, "train_ram": train_ram,
    }
