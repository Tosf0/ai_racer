"""Training run log: one event file per run, models/<run>/events.jsonl (JSON Lines).

Every line is one event (a JSON object). The file is append-only, nothing is rewritten, so:
  - it can be read while training runs (the reader remembers how far it got - read_events(offset)),
  - after a crash everything up to the last moment stays in it,
  - the run status (running / done / interrupted / error) need not be guessed - it is in the events.

Fields common to every event:
  v      format version (SCHEMA_VERSION) - raised on an incompatible change
  ts     UTC time, ISO-8601 (e.g. "2026-12-03T14:02:11.123Z")
  type   event type:

  run_started   run, config{...all settings...}, env{library versions, computer}, pid, tb_dir
  metrics       step, values{"time/fps": 11400, "rollout/ep_rew_mean": 3.2, "train/entropy_loss": ...}
                (after every learning batch, ~ every 1-2 s -> also serves as "training is alive")
  eval          step, best (bool), tracks{<track>: {finished, lap_time, progress, reason, heldout, traj}}
  checkpoint    step, path
  run_finished  status ("done" | "interrupted" | "error"), step, elapsed_s, error (only on error), models[]

Extra fields are allowed (readers ignore them), so adding a new value needs no new version.
This module must not import torch / stable_baselines3 (every simulation process imports it).
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
EVENTS_FILE = "events.jsonl"
STALE_AFTER_S = 180  # no new event for this long and no run_finished -> training is no longer running (crash / kill)

RUN_STATUSES = ("running", "done", "interrupted", "error", "stopped")
# running      running (the last event is fresh)
# done         finished completely
# interrupted  interrupted by hand (Ctrl+C), final_model saved
# error        crashed with an error (the error text is in run_finished.error)
# stopped      vanished without a goodbye (killed process, computer switched off...)


# End-of-lap reasons ("reason" in eval events). Runs from before 2026-12-04 stored them in Czech.
LEGACY_REASONS = {"cíl": "finished", "vyjel z trati": "went off track", "jel pozpátku": "drove backwards",
                  "zastavil": "stopped", "časový limit": "time limit", "nedojel": "did not finish"}


def normalize_reason(reason: str | None) -> str | None:
    """Czech reason from an old run -> English; anything else unchanged."""
    return LEGACY_REASONS.get(reason, reason) if reason else reason


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_ts(ts: str) -> float:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def _clean(v):
    """numpy numbers and the like -> plain JSON values."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if hasattr(v, "item") and callable(v.item):  # numpy scalar
        v = v.item()
    if isinstance(v, float) and v != v:  # NaN is not valid JSON
        return None
    return v


# ----------------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------------
class RunLog:
    """Event writer of one run. Every event is written to disk immediately (flush)."""

    def __init__(self, run_dir: Path):
        self.path = Path(run_dir) / EVENTS_FILE
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8", newline="\n")

    def write(self, type_: str, **data) -> dict:
        ev = {"v": SCHEMA_VERSION, "ts": utc_now(), "type": type_, **_clean(data)}
        self._f.write(json.dumps(ev, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._f.flush()
        return ev

    def close(self):
        if not self._f.closed:
            self._f.close()


def make_metrics_writer(run_log: RunLog, skip_prefixes=("eval/",)):
    """Output for the stable_baselines3 logger: every logger.dump() -> a "metrics" event.
    (The class is created only here, so this module does not import stable_baselines3 at start.)"""
    from stable_baselines3.common.logger import KVWriter

    class JsonlMetricsWriter(KVWriter):
        def write(self, key_values, key_excluded, step=0):
            values = {k: v for k, v in key_values.items()
                      if not k.startswith(skip_prefixes) and isinstance(_clean(v), (int, float))}
            if values:
                run_log.write("metrics", step=int(step), values=values)

        def close(self):
            pass

    return JsonlMetricsWriter()


def eval_score(tracks: dict) -> tuple:
    """Ranking of test laps for picking best_model (held-out tracks don't count):
    1) more tracks finished, 2) lower sum of times on the finished ones, 3) further on the unfinished."""
    n_done, total_time, total_prog = 0, 0.0, 0.0
    for r in tracks.values():
        if r.get("heldout"):
            continue
        if r["finished"]:
            n_done += 1
            total_time += r["lap_time"]
        else:
            total_prog += r["progress"]
    return (n_done, -total_time, total_prog)


def format_eval(tracks: dict) -> str:
    """One line for humans: 'Spa 2:03.200 | Monza went off track at 16 % | RedBullRing* 1:20.250'."""
    parts = []
    for t, r in tracks.items():
        tag = "*" if r.get("heldout") else ""
        if r["finished"]:
            m, s = divmod(r["lap_time"], 60)
            parts.append(f"{t}{tag} {int(m)}:{s:06.3f}")
        else:
            parts.append(f"{t}{tag} {normalize_reason(r.get('reason')) or 'did not finish'} at {r['progress'] * 100:.0f} %")
    return " | ".join(parts)


# ----------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------
def read_events(path: Path, offset: int = 0) -> tuple[list[dict], int]:
    """Read events from byte `offset`. Returns (events, new offset).
    An unfinished last line (training is writing right now) is skipped and read next time."""
    path = Path(path)
    if not path.exists():
        return [], offset
    with open(path, "rb") as f:
        f.seek(offset)
        chunk = f.read()
    end = chunk.rfind(b"\n") + 1
    events = []
    for line in chunk[:end].splitlines():
        if line.strip():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a damaged line must not break reading the whole run
    return events, offset + end


class RunState:
    """Run summary built from events. It can be updated incrementally (apply) - a reader keeps one
    RunState per run and only adds new events, it doesn't have to read the whole file again."""

    def __init__(self, name: str):
        self.name = name
        self.config: dict = {}
        self.env: dict = {}
        self.started: str | None = None
        self.last_ts: str | None = None
        self.finished: dict | None = None       # run_finished event
        self.step = 0
        self.metrics: dict[str, list] = {}      # key -> [[step, value], ...]
        self.evals: list[dict] = []             # eval events
        self.checkpoints: list[dict] = []
        self.migrated = False

    def apply(self, ev: dict):
        t = ev.get("type")
        self.last_ts = ev.get("ts", self.last_ts)
        if "step" in ev and isinstance(ev["step"], int):
            self.step = max(self.step, ev["step"])
        if t == "run_started":
            self.config, self.env = ev.get("config", {}), ev.get("env", {})
            self.started, self.finished = ev.get("ts"), None
            self.migrated = bool(ev.get("migrated"))
        elif t == "metrics":
            for k, v in ev.get("values", {}).items():
                self.metrics.setdefault(k, []).append([ev["step"], v])
        elif t == "eval":
            for r in ev.get("tracks", {}).values():  # old runs stored the reason in Czech
                r["reason"] = normalize_reason(r.get("reason"))
            self.evals.append(ev)
        elif t == "checkpoint":
            self.checkpoints.append(ev)
        elif t == "run_finished":
            self.finished = ev

    def status(self, now: float | None = None) -> str:
        if self.finished:
            return self.finished.get("status", "done")
        if not self.last_ts:
            return "stopped"
        return "running" if (now or time.time()) - parse_ts(self.last_ts) < STALE_AFTER_S else "stopped"

    def best_laps(self) -> dict[str, float | None]:
        best: dict[str, float | None] = {}
        for ev in self.evals:
            for t, r in ev["tracks"].items():
                lap = r.get("lap_time") if r.get("finished") else None
                if lap is not None and (best.get(t) is None or lap < best[t]):
                    best[t] = lap
                best.setdefault(t, None)
        return best


def load_run(run_dir: Path) -> RunState | None:
    """The whole run at once (for one-off reading). A run without events.jsonl -> None."""
    run_dir = Path(run_dir)
    events, _ = read_events(run_dir / EVENTS_FILE)
    if not events:
        return None
    st = RunState(run_dir.name)
    for ev in events:
        st.apply(ev)
    return st


def env_info() -> dict:
    """Library versions and the computer - so it can be found out later what the run was made with."""
    import platform
    import sys
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count()}
    for mod in ("torch", "stable_baselines3", "gymnasium", "numpy"):
        m = sys.modules.get(mod)
        if m is not None:
            info[mod] = getattr(m, "__version__", None)
    return info
