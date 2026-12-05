"""Autopilot Pro as the yardstick: time profile of its flying lap (used by the "pro_time" reward since v7).

profile = (s, T): T[i] = seconds Autopilot Pro needs on a flying lap from the start line to distance s[i]
(along the centre line). Time Pro needs between two points a -> b = T(b) - T(a), so the reward
"time gained on Pro" for one step is (T(s_new) - T(s_old)) - dt. Over a full lap it sums to T_pro - T_agent.

Computed once per track and grip (~2 s) and cached on disk (models/_cache/pro_profiles/), so the 28 simulation
processes don't drive the autopilot themselves. The cache key contains a hash of the simulation code (SIM_FILES)
and the track file - any change to them recomputes it.
"""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "models" / "_cache" / "pro_profiles"
GRID_M = 2.0  # profile resolution [m]


SIM_FILES = ("car.py", "track.py", "env.py", "autopilot.py", "racing_line.py", "reference.py")  # affect Pro's lap


@lru_cache(maxsize=1)
def _code_hash() -> str:
    h = hashlib.sha1()
    for f in sorted(ROOT / "racer" / n for n in SIM_FILES):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def _compute(track: str, grip: float) -> tuple[np.ndarray, np.ndarray]:
    from .autopilot import AutopilotPro
    from .env import EnvConfig, RacingEnv

    # 2 laps from a standing start; lap 2 (flying) is the profile. Grass instead of termination: always finishes.
    cfg = EnvConfig(tracks=(track,), laps=2, grip=grip, random_start=False, offtrack="grass", max_time=1200)
    env = RacingEnv(cfg)
    env.reset(options={"track": track, "start_s": 0.0})
    pilot = AutopilotPro(env.track, cfg.car, grip=grip)
    ts, ps = [0.0], [0.0]
    done = False
    while not done:
        _, _, term, trunc, _ = env.step(pilot.act(env.car, env.pos))
        done = term or trunc
        ts.append(env.time)
        ps.append(env.progress)
    L = env.track.length
    p = np.maximum.accumulate(np.array(ps))
    if p[-1] < 2 * L:
        raise RuntimeError(f"Autopilot Pro did not finish 2 laps of {track} (grip {grip})")
    s = np.append(np.arange(0.0, L, GRID_M), L)
    t_lap2 = np.interp(L + s, p, np.array(ts))
    return s, t_lap2 - t_lap2[0]


@lru_cache(maxsize=64)
def pro_time_profile(track: str, grip: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """-> (s, T) for the track: distances [m] from the start line and Autopilot Pro's flying-lap time to them [s]."""
    from .track import TRACKS_DIR

    key = _code_hash() + hashlib.sha1((TRACKS_DIR / f"{track}.csv").read_bytes()).hexdigest()[:8]
    path = CACHE_DIR / f"{track}_g{grip:.2f}_{key}.npz"
    if path.exists():
        try:
            with np.load(path) as d:
                return d["s"], d["t"]
        except (OSError, ValueError, KeyError):
            pass  # damaged file -> compute again
    s, t = _compute(track, grip)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, s=s, t=t)
    os.replace(tmp, path)  # atomic: other processes never read a half-written file
    return s, t


def pro_time_between(profile: tuple[np.ndarray, np.ndarray], s_old: float, s_new: float, ds: float) -> float:
    """Seconds Autopilot Pro needs from s_old to s_new (one simulation step, |ds| < half a lap).
    Negative when driving backwards. Handles crossing the start line in both directions."""
    s, t = profile
    d = float(np.interp(s_new, s, t) - np.interp(s_old, s, t))
    if ds > 0 and d < 0:
        d += t[-1]
    elif ds < 0 and d > 0:
        d -= t[-1]
    return d
