"""Reference times of the autopilots (standing-start lap, the same as the evaluation during training).

Computed once after the server starts, in a worker process (compute_all), then passed to tasks
via TaskContext.shared["refs"].
"""
import hashlib
import json

from ..paths import ROOT
from racer import Autopilot, AutopilotPro, autopilot_lap, available_tracks

CACHE = ROOT / "models" / "_cache" / "autopilot_refs.json"

BOTS = {"autopilot": ("Autopilot", Autopilot), "autopilot_pro": ("Autopilot Pro", AutopilotPro)}
PRIORITY = ("Spa", "Monza", "RedBullRing", "Budapest", "Sakhir", "BrandsHatch", "Silverstone",
            "Montreal")  # test tracks first, so the dashboard has their references soonest


def bot_lap(track: str, cls) -> float | None:
    return autopilot_lap(track, cls)  # the same lap train.py uses as the reference for scoring test laps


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
