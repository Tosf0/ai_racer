"""Tracks - geometry for drawing in the frontend."""
from functools import lru_cache

import numpy as np

from racer import CarParams, RacingLine, available_tracks, load_track, track_info

CORNER_RADIUS = 150.0  # the same as the braking boards in the environment


def track_list() -> dict:
    return {"tracks": available_tracks(), "info": track_info()}


@lru_cache(maxsize=32)
def track_data(name: str) -> dict:
    if name not in available_tracks():
        raise ValueError(f"Unknown track: {name}")
    t = load_track(name)
    r = lambda a: np.round(a, 1).tolist()
    return {
        "name": t.name, "length": t.length,
        "center": r(t.center), "left": r(t.left), "right": r(t.right),
        "boards": [[round(x, 1), round(y, 1), txt] for x, y, txt in t.boards(CORNER_RADIUS)],
        "corners": corners(name),
        "racing_line": r(RacingLine(t, CarParams()).points),  # racing line (Autopilot Pro)
    }


@lru_cache(maxsize=64)
def corners(name: str) -> list[dict]:
    t = load_track(name)
    return [{"n": k + 1, "entry_s": c.entry_s, "length": c.length, "dir": c.direction, "r": round(c.min_radius)}
            for k, c in enumerate(t.find_corners(CORNER_RADIUS))]


def segment_geometry(name: str, a: float, b: float, label: str) -> dict:
    """Segment of the track between distances a < b [m] from the start, for drawing a map: the centre line
    ("path") and the line across the track at its start ("start" = left and right edge point)."""
    t = load_track(name)
    mid = [(float(x), float(y)) for s, (x, y) in zip(t.s, t.center) if a < s < b]
    path = [t.point_at(a), *mid, t.point_at(min(b, t.length - 1e-6))]
    i = int(np.searchsorted(t.s, a, side="right") - 1) % t.n
    r = lambda p: [round(float(p[0]), 1), round(float(p[1]), 1)]
    return {"label": label, "from": round(a, 1), "to": round(b, 1), "path": [r(p) for p in path],
            "start": [r(t.left[i]), r(t.right[i])]}


def corner_at(name: str, length: float, s: float) -> dict | None:
    """Which corner (or the braking zone before it) point s is in. None = straight."""
    best, best_d = None, float("inf")
    for c in corners(name):
        rel = (s - c["entry_s"]) % length  # how far past the corner entry
        if rel <= c["length"] + 40:
            d = 0.0  # in the corner or just after it
        elif length - rel <= 120:
            d = length - rel  # braking zone before the corner
        else:
            continue
        if d < best_d:
            best, best_d = c, d
    return best


def corner_name(c: dict | None) -> str:
    return f"corner {c['n']} ({'left' if c['dir'] > 0 else 'right'}, r {c['r']} m)" if c else "straight"
