"""Tratě - geometrie pro kreslení ve frontendu."""
from functools import lru_cache

import numpy as np

from racer import CarParams, RacingLine, available_tracks, load_track, track_info

CORNER_RADIUS = 150.0  # stejné jako brzdné tabule v prostředí


def track_list() -> dict:
    return {"tracks": available_tracks(), "info": track_info()}


@lru_cache(maxsize=32)
def track_data(name: str) -> dict:
    if name not in available_tracks():
        raise ValueError(f"Neznámá trať: {name}")
    t = load_track(name)
    r = lambda a: np.round(a, 1).tolist()
    return {
        "name": t.name, "length": t.length,
        "center": r(t.center), "left": r(t.left), "right": r(t.right),
        "boards": [[round(x, 1), round(y, 1), txt] for x, y, txt in t.boards(CORNER_RADIUS)],
        "corners": corners(name),
        "racing_line": r(RacingLine(t, CarParams()).points),  # ideální stopa (Autopilot Pro)
    }


@lru_cache(maxsize=64)
def corners(name: str) -> list[dict]:
    t = load_track(name)
    return [{"n": k + 1, "entry_s": c.entry_s, "length": c.length, "dir": c.direction, "r": round(c.min_radius)}
            for k, c in enumerate(t.find_corners(CORNER_RADIUS))]


def corner_at(name: str, length: float, s: float) -> dict | None:
    """Ve které zatáčce (nebo v brzdné zóně před ní) je místo s. None = rovinka."""
    best, best_d = None, float("inf")
    for c in corners(name):
        rel = (s - c["entry_s"]) % length  # jak daleko za začátkem zatáčky
        if rel <= c["length"] + 40:
            d = 0.0  # v zatáčce nebo těsně za ní
        elif length - rel <= 120:
            d = length - rel  # brzdná zóna před zatáčkou
        else:
            continue
        if d < best_d:
            best, best_d = c, d
    return best


def corner_name(c: dict | None) -> str:
    return f"zatáčka {c['n']} ({'vlevo' if c['dir'] > 0 else 'vpravo'}, r {c['r']} m)" if c else "rovinka"
