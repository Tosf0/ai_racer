"""Reference times of the autopilots (standing-start lap, the same as the evaluation during training).

Computed once after the server starts, in a worker process (compute_all), then passed to tasks
via TaskContext.shared["refs"].
"""
import hashlib
import json

from ..paths import ROOT
from racer import Autopilot, AutopilotPro, EnvConfig, RacingEnv, available_tracks

CACHE = ROOT / "models" / "_cache" / "autopilot_refs.json"

BOTS = {"autopilot": ("Autopilot", Autopilot), "autopilot_pro": ("Autopilot Pro", AutopilotPro)}
PRIORITY = ("Spa", "Monza", "RedBullRing", "Silverstone")  # training tracks first


def bot_lap(track: str, cls) -> float | None:
    cfg = EnvConfig(tracks=(track,), laps=1, random_start=False, offtrack="grass", max_time=600)
    env = RacingEnv(cfg)
    env.reset(options={"track": track, "start_s": 0.0})
    pilot = cls(env.track, cfg.car)
    done, info = False, {}
    while not done:
        _, _, term, trunc, info = env.step(pilot.act(env.car, env.pos))
        done = term or trunc
    return round(info["last_lap"], 3) if info.get("laps_done", 0) >= 1 else None


def compute_all() -> dict[str, dict[str, float]]:
    """{"autopilot": {track: time}, "autopilot_pro": {...}}"""
    tracks = [t for t in PRIORITY if t in available_tracks()]
    tracks += [t for t in available_tracks() if t not in tracks]
    out: dict[str, dict[str, float]] = {k: {} for k in BOTS}
    for t in tracks:
        for key, (_, cls) in BOTS.items():
            lap = bot_lap(t, cls)
            if lap is not None:
                out[key][t] = lap
    return out


def _key() -> str:
    """Fingerprint of the simulation code and tracks - changes when anything that affects the lap time changes."""
    h = hashlib.sha1()
    for f in sorted([*(ROOT / "racer").glob("*.py"), *(ROOT / "tracks").glob("*")]):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def load() -> dict | None:
    try:
        data = json.loads(CACHE.read_text())
        return data["refs"] if data.get("key") == _key() else None
    except (OSError, ValueError, KeyError):
        return None


def save(refs: dict):
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({"key": _key(), "refs": refs}))
