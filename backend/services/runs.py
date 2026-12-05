"""Training runs - reads models/<run>/events.jsonl incrementally (only newly appended lines).

Older runs without events.jsonl convert themselves on first load (migrate_logs.py), unless they are still running.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from ..paths import MODELS
from racer.runlog import EVENTS_FILE, RunState, parse_ts, read_events


@dataclass
class _Entry:
    state: RunState
    offset: int = 0
    size: int = 0


class RunStore:
    MIN_REFRESH_S = 1.0

    def __init__(self, models_dir: Path = MODELS):
        self.dir = models_dir
        self.lock = threading.Lock()
        self.entries: dict[str, _Entry] = {}
        self.legacy: dict[str, dict] = {}  # old format, still running -> basic info only
        self.version = 0
        self._last = 0.0

    def refresh(self, force: bool = False) -> int:
        """Read new events of all runs. Returns a version (it increases when anything changed)."""
        with self.lock:
            if not force and time.time() - self._last < self.MIN_REFRESH_S:
                return self.version
            self._last = time.time()
            changed = False
            seen = set()
            for d in sorted(self.dir.iterdir()) if self.dir.exists() else []:
                if not d.is_dir() or d.name.startswith("_"):
                    continue
                f = d / EVENTS_FILE
                if not f.exists():
                    changed |= self._legacy(d)
                    if not f.exists():
                        continue
                seen.add(d.name)
                self.legacy.pop(d.name, None)
                size = f.stat().st_size
                e = self.entries.get(d.name)
                if e is None or size < e.offset:  # new run / file rewritten (--overwrite, migration)
                    e = self.entries[d.name] = _Entry(RunState(d.name))
                    changed = True
                if size != e.size:
                    events, e.offset = read_events(f, e.offset)
                    for ev in events:
                        e.state.apply(ev)
                    e.size = size
                    changed = True
            for name in set(self.entries) - seen:
                del self.entries[name]
                changed = True
            # the status "running" -> "stopped" changes even without new events (timeout)
            statuses = tuple((n, e.state.status()) for n, e in self.entries.items())
            if changed or statuses != getattr(self, "_statuses", None):
                self._statuses = statuses
                self.version += 1
            return self.version

    def _legacy(self, d: Path) -> bool:
        """Old run: convert it if it has finished. Returns True when something changed."""
        if not (d / "run_info.json").exists():
            return False
        import migrate_logs
        tb = migrate_logs.latest_tb_dir(d.name)
        if migrate_logs.is_running_legacy(d, tb):
            if d.name not in self.legacy:
                self.legacy[d.name] = json.loads((d / "run_info.json").read_text())
                return True
            return False
        try:
            migrate_logs.migrate(d)
        except Exception as ex:  # a broken old run must not bring the server down
            print(f"Converting run {d.name} failed: {ex}")
        return True

    def get(self, name: str) -> RunState:
        self.refresh()
        e = self.entries.get(name)
        if e is None:
            raise ValueError(f"Unknown run: {name}")
        return e.state

    def states(self) -> list[RunState]:
        self.refresh()
        return [e.state for e in self.entries.values()]

    def summaries(self) -> list[dict]:
        self.refresh()
        out = [summary(e.state) for e in self.entries.values()]
        out += [legacy_summary(n, info) for n, info in self.legacy.items()]
        return sorted(out, key=lambda r: r["name"])


def _last(series: list | None, default=None):
    return series[-1][1] if series else default


def summary(st: RunState) -> dict:
    cfg = st.config
    tr = cfg.get("tracks", {})
    heldout = tr.get("heldout", [])
    tracks = tr.get("eval", []) + tr.get("info", []) + heldout  # info = trained, tested for information (v7+)
    status = st.status()
    total = cfg.get("training", {}).get("total_steps") or 0
    # speed: running -> over the last minute; finished -> steps / active time. stable_baselines3's time/fps (average
    # since the start, pauses included) only as a fallback for runs without timestamps.
    sb3_fps = _last(st.metrics.get("time/fps"), 0) or 0
    fps = (st.current_fps() if status == "running" else (st.step / st.active_s if st.active_s > 60 else None)) or sb3_fps
    started = parse_ts(st.started) if st.started else None
    last = parse_ts(st.last_ts) if st.last_ts else None
    elapsed = st.finished.get("elapsed_s") if st.finished and st.finished.get("elapsed_s") else (
        (last - started) if started and last else None)
    if st.paused_s and elapsed:
        elapsed = st.active_s  # without the pauses (computer asleep) - "Took" = how long the training really ran
    last_eval = st.evals[-1] if st.evals else None
    return {
        "name": st.name,
        "status": status,
        "step": st.step,
        "total_steps": total,
        "fps": fps,
        "eta_s": (total - st.step) / fps if status == "running" and fps > 0 else None,
        "elapsed_s": elapsed,
        "paused_s": round(st.paused_s) if st.paused_s else None,
        "started": st.started,
        "updated": st.last_ts,
        "corner_markers": cfg.get("env", {}).get("corner_markers", True),
        "grip": cfg.get("env", {}).get("grip", 1.0),
        "steer_mode": cfg.get("env", {}).get("steer_mode", "fixed"),
        "n_envs": cfg.get("training", {}).get("n_envs"),
        "train_tracks": tr.get("train", []),
        "tracks": tracks,
        "heldout": heldout,
        "validation": tr.get("validation", []),  # untrained tracks that pick best_model (since v4)
        "best": st.best_laps(),
        "last_eval": {"step": last_eval["step"], "tracks": last_eval["tracks"]} if last_eval else None,
        "n_evals": len(st.evals),
        "models": [m for m in ("best_model", "final_model") if (MODELS / st.name / f"{m}.zip").exists()],
        "error": (st.finished or {}).get("error"),
        "migrated": st.migrated,
        "legacy": False,
    }


def legacy_summary(name: str, info: dict) -> dict:
    """A run in the old format that is still running - details only after it is converted."""
    heldout = info.get("heldout_tracks", [])
    return {
        "name": name, "status": "running", "step": 0, "total_steps": info.get("total_steps", 0), "fps": 0,
        "eta_s": None, "elapsed_s": None, "paused_s": None, "started": None, "updated": None,
        "corner_markers": info.get("corner_markers", True), "grip": info.get("grip", 1.0),
        "steer_mode": "fixed", "n_envs": info.get("n_envs"), "train_tracks": info.get("tracks", []),
        "tracks": info.get("eval_tracks", []) + heldout, "heldout": heldout, "validation": [], "best": {}, "last_eval": None,
        "n_evals": 0, "models": [], "error": None, "migrated": False, "legacy": True,
    }


def downsample(points: list, n: int = 400) -> list:
    if len(points) <= n:
        return points
    step = (len(points) - 1) / (n - 1)
    return [points[round(i * step)] for i in range(n)]
