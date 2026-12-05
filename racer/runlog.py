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
  eval          step, best (bool), score, tracks{<track>: {finished, lap_time, progress, reason, heldout, traj,
                selects, ref, gap, runs, finish_rate}}
                  (top-level fields = the lap from the start line)
                  heldout  untrained track
                  selects  counts for picking best_model (trained tracks + validation tracks; since v4)
                  ref      Autopilot Pro time of the same lap [s]; gap = lap_time / ref - 1 (since v4)
                  runs     [{start, finished, lap_time, progress, reason, ref, gap}] one lap from every start
                           point (since v7); finish_rate = share of them finished
  checkpoint    step, path
  run_finished  status ("done" | "interrupted" | "error"), step, elapsed_s, error (only on error), models[]

Extra fields are allowed (readers ignore them), so adding a new value needs no new version.
This module must not import torch / stable_baselines3 (every simulation process imports it).
"""
from __future__ import annotations

import json
import os
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
EVENTS_FILE = "events.jsonl"
STALE_AFTER_S = 180  # no new event for this long and no run_finished -> training is no longer running (crash / kill)
PAUSE_GAP_S = 120    # a gap between two events longer than this = training was paused (computer asleep, process
                     # suspended) - it doesn't count into the active training time
FPS_WINDOW_S = 60    # current speed = steps per second over the last minute of training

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


def counts_for_selection(r: dict) -> bool:
    """Does this test lap take part in picking best_model? Runs since v4 store it ("selects");
    before, only the trained tracks counted (heldout = untrained = information only)."""
    return r.get("selects", not r.get("heldout"))


def _laps(r: dict) -> list[dict]:
    """All test laps of one track: since v7 "runs" (one per start point), before only the lap itself."""
    return r.get("runs") or [r]


def n_laps(tracks: dict) -> int:
    """How many test laps count for picking best_model."""
    return sum(len(_laps(r)) for r in tracks.values() if counts_for_selection(r))


def eval_score(tracks: dict) -> tuple:
    """Ranking of test laps for picking best_model (only tracks with counts_for_selection):
    1) more laps finished (since v7 every track is driven from several start points - one lap per track made the
       choice a lottery),
    2) smaller mean gap to Autopilot Pro on the finished ones ("gap", fraction: 0.05 = 5 % slower) - every
       lap weighs the same however long the track is; runs before v4 have no gap -> mean lap time instead,
    3) further on the unfinished ones."""
    n_done, gaps, total_prog = 0, [], 0.0
    for r in tracks.values():
        if not counts_for_selection(r):
            continue
        for x in _laps(r):
            if x["finished"]:
                n_done += 1
                gaps.append(x["gap"] if x.get("gap") is not None else x["lap_time"])
            else:
                total_prog += x["progress"]
    return (n_done, -(sum(gaps) / len(gaps)) if gaps else 0.0, total_prog)


def format_eval(tracks: dict) -> str:
    """One line for humans: 'Spa 2:03.200 (+9.6 %) 3/3 | Monza went off track at 16 % 2/3 | RedBullRing* 1:20.250'.
    * = untrained track; (test) / (info) = untrained / trained track that doesn't count for best_model;
    k/n = laps finished from all start points (v7+).
    The time / reason is the lap from the start line."""
    parts = []
    for t, r in tracks.items():
        tag = ("*" if r.get("heldout") else "") + (
            "" if counts_for_selection(r) else " (test)" if r.get("heldout") else " (info)")
        runs = f" {sum(x['finished'] for x in r['runs'])}/{len(r['runs'])}" if r.get("runs") else ""
        if r["finished"]:
            m, s = divmod(r["lap_time"], 60)
            gap = f" ({r['gap'] * 100:+.1f} %)" if r.get("gap") is not None else ""
            parts.append(f"{t}{tag} {int(m)}:{s:06.3f}{gap}{runs}")
        else:
            parts.append(f"{t}{tag} {normalize_reason(r.get('reason')) or 'did not finish'} at {r['progress'] * 100:.0f} %"
                         f"{runs}")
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
        self.active_s = 0.0                     # training time without pauses
        self.paused_s = 0.0                     # time the training stood (computer asleep...)
        self._prev_t: float | None = None
        self._pace: deque = deque(maxlen=400)   # (time, step) of recent "metrics" events -> current_fps()

    def apply(self, ev: dict):
        t = ev.get("type")
        self.last_ts = ev.get("ts", self.last_ts)
        now = self._time(ev, reset=t == "run_started")
        if "step" in ev and isinstance(ev["step"], int):
            self.step = max(self.step, ev["step"])
        if t == "run_started":
            self.config, self.env = ev.get("config", {}), ev.get("env", {})
            self.started, self.finished = ev.get("ts"), None
            self.migrated = bool(ev.get("migrated"))
        elif t == "metrics":
            for k, v in ev.get("values", {}).items():
                self.metrics.setdefault(k, []).append([ev["step"], v])
            if now is not None:
                self._pace.append((now, ev["step"]))
        elif t == "eval":
            for r in ev.get("tracks", {}).values():  # old runs stored the reason in Czech
                r["reason"] = normalize_reason(r.get("reason"))
            self.evals.append(ev)
        elif t == "checkpoint":
            self.checkpoints.append(ev)
        elif t == "run_finished":
            self.finished = ev

    def _time(self, ev: dict, reset: bool) -> float | None:
        """Add the time since the previous event to the active (or paused) training time."""
        try:
            now = parse_ts(ev["ts"])
        except (KeyError, TypeError, ValueError):
            return None
        if reset:
            self.active_s = self.paused_s = 0.0
            self._pace.clear()
        elif self._prev_t is not None and now > self._prev_t:
            dt = now - self._prev_t
            if dt <= PAUSE_GAP_S:
                self.active_s += dt
            else:
                self.paused_s += dt
        self._prev_t = now
        return now

    def current_fps(self) -> float | None:
        """Steps per second over the last FPS_WINDOW_S of training. (stable_baselines3's time/fps is the average
        since the start - one pause, e.g. the computer asleep, drags it down for the rest of the run.)"""
        if len(self._pace) < 2:
            return None
        t1, s1 = self._pace[-1]
        t0, s0 = t1, s1
        for t, s in reversed(self._pace):
            if t1 - t > FPS_WINDOW_S or t0 - t > PAUSE_GAP_S:
                break
            t0, s0 = t, s
        return (s1 - s0) / (t1 - t0) if t1 > t0 else None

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
