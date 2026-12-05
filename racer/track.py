"""Race track from the TUMFTM database (centre line + width left/right, a point roughly every 5 m).

Data source: https://github.com/TUMFTM/racetrack-database (LGPL-3.0, see tracks/LICENSE_TUMFTM.txt)
To add a new track, copy its CSV into the tracks/ folder.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TRACKS_DIR = Path(__file__).resolve().parent.parent / "tracks"


def available_tracks() -> list[str]:
    return sorted(p.stem for p in TRACKS_DIR.glob("*.csv"))


def track_info(name: str | None = None) -> dict:
    """Track labels from tracks/tracks.json: {"name": full name, "location": location, "f1": in the F1 calendar}.
    Without an argument, returns the labels of all available tracks. A missing track is named after its file."""
    meta_file = TRACKS_DIR / "tracks.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    get = lambda n: {"name": n, "location": "", "f1": False, **meta.get(n, {})}
    return get(name) if name else {n: get(n) for n in available_tracks()}


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


@dataclass
class Corner:
    """A corner found automatically from the track curvature."""
    entry_s: float      # where the corner starts [m from the start]
    length: float       # corner length [m]
    apex_s: float       # sharpest point (apex)
    min_radius: float   # smallest radius [m] - the smaller, the sharper
    direction: int      # +1 = left, -1 = right
    gap_before: float   # length of the straight before the corner (from the end of the previous one) [m]


BOARD_DISTANCES = (300, 200, 100)  # braking boards before a corner [m]


@dataclass
class TrackPos:
    """Where on the track something is."""
    idx: int          # index of the centre line segment
    s: float          # distance from the start along the centre line [m]
    lateral: float    # lateral offset from the centre [m], + = left
    w_left: float     # track width left of the centre at this point [m]
    w_right: float    # track width right of the centre [m]
    heading: float    # track direction at this point [rad]


class Track:
    def __init__(self, name: str):
        data = np.loadtxt(TRACKS_DIR / f"{name}.csv", delimiter=",", comments="#")
        self.name = name
        self.center = data[:, :2].copy()
        self.w_right = data[:, 2].copy()
        self.w_left = data[:, 3].copy()
        self.n = len(self.center)

        seg = np.roll(self.center, -1, axis=0) - self.center
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.tangent = seg / self.seg_len[:, None]
        self.heading = np.arctan2(self.tangent[:, 1], self.tangent[:, 0])
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len)[:-1]])
        self.length = float(self.seg_len.sum())

        # track edges: the normal at a point = average of the neighbouring segments (smoother edges)
        t_pt = self.tangent + np.roll(self.tangent, 1, axis=0)
        t_pt /= np.linalg.norm(t_pt, axis=1, keepdims=True)
        normal = np.stack([-t_pt[:, 1], t_pt[:, 0]], axis=1)  # points to the left
        self.left = self.center + normal * self.w_left[:, None]
        self.right = self.center - normal * self.w_right[:, None]

        # curvature [1/m] (+ = left-hand), smoothed over ~25 m
        dh = wrap_angle(self.heading - np.roll(self.heading, 1))
        k = dh / (0.5 * (self.seg_len + np.roll(self.seg_len, 1)))
        win = 5
        padded = np.concatenate([k[-win:], k, k[:win]])
        self.curvature = np.convolve(padded, np.ones(win) / win, mode="same")[win:-win]

    # ------------------------------------------------------------------
    def find_corners(self, radius: float = 150.0, merge_gap: float = 20.0, min_length: float = 15.0):
        """Find corners = continuous sections with a radius < `radius` and the same direction.
        Same-direction sections less than `merge_gap` m apart are merged, ones shorter than `min_length` m dropped."""
        k = self.curvature
        sharp = np.abs(k) > 1.0 / radius
        if sharp.all() or not sharp.any():
            return []
        start = int(np.argmin(sharp))  # start at a straight point, so no corner is split across the start
        order = (start + np.arange(self.n)) % self.n
        runs = []  # [first index, last index, direction] in order from `start`
        for i in order:
            if not sharp[i]:
                continue
            d = 1 if k[i] > 0 else -1
            prev = runs[-1] if runs else None
            if prev and prev[2] == d and (self.s[i] - self.s[prev[1]]) % self.length <= merge_gap + 5.5:
                prev[1] = i
            else:
                runs.append([i, i, d])
        corners = []
        for a, b, d in runs:
            entry = float(self.s[a])
            length = float((self.s[b] + self.seg_len[b] - entry) % self.length)
            if length < min_length:
                continue
            idx = (a + np.arange((b - a) % self.n + 1)) % self.n
            apex = int(idx[np.argmax(np.abs(k[idx]))])
            corners.append(Corner(entry, length, float(self.s[apex]), float(1 / abs(k[apex])), d, 0.0))
        corners.sort(key=lambda c: c.entry_s)
        for i, c in enumerate(corners):
            prev = corners[i - 1]
            c.gap_before = float((c.entry_s - (prev.entry_s + prev.length)) % self.length)
        return corners

    def corner_arrays(self, radius: float = 150.0):
        """Corners as numpy arrays (fast lookup of the next corners while driving), cached."""
        cache = self.__dict__.setdefault("_corner_cache", {})
        if radius not in cache:
            cs = self.find_corners(radius)
            cache[radius] = (cs, {
                "entry": np.array([c.entry_s for c in cs]),
                "length": np.array([c.length for c in cs]),
                "dir": np.array([c.direction for c in cs], dtype=float),
                "rmin": np.array([c.min_radius for c in cs]),
            })
        return cache[radius]

    def next_corners(self, s: float, count: int = 2, radius: float = 150.0):
        """Return the `count` nearest corners ahead of the car: list of (distance to the start [m], Corner).
        When the car is inside a corner, its distance is 0."""
        cs, a = self.corner_arrays(radius)
        if not cs:
            return []
        inside = ((s - a["entry"]) % self.length) < a["length"]
        d = np.where(inside, 0.0, (a["entry"] - s) % self.length)
        order = np.argsort(d)[:count]
        return [(float(d[i]), cs[i]) for i in order]

    CURV_GRID_M = 2.0  # resolution of the curvature lookahead [m]

    def curvature_ahead(self, s: float, edges: tuple[float, ...]) -> np.ndarray:
        """Track shape ahead of distance s: the track ahead is cut into bins 0-edges[0], edges[0]-edges[1], ... [m]
        and for each bin the sharpest curvature in it is returned [1/m, + = left]. The sharpest, not a sample:
        a short hairpin between two sample points must not disappear."""
        key = tuple(edges)
        cache = self.__dict__.setdefault("_ahead_cache", {})
        if key not in cache:
            if any(b - a < self.CURV_GRID_M for a, b in zip((0.0, *key), key)):
                raise ValueError(f"lookahead bins must be at least {self.CURV_GRID_M} m long: {key}")
            grid = np.arange(0.0, self.length, self.CURV_GRID_M)
            k_grid = np.interp(grid, self.s, self.curvature, period=self.length)
            steps = np.arange(1, int(key[-1] / self.CURV_GRID_M) + 1)  # grid points ahead of s
            bins = np.searchsorted(np.array(key), steps * self.CURV_GRID_M, side="left")
            starts = np.searchsorted(bins, np.arange(len(key)))       # first grid point of every bin
            cache[key] = (k_grid, steps, starts)
        k_grid, steps, starts = cache[key]
        k = k_grid[(int(s % self.length / self.CURV_GRID_M) + steps) % len(k_grid)]
        kmax, kmin = np.maximum.reduceat(k, starts), np.minimum.reduceat(k, starts)
        return np.where(kmax >= -kmin, kmax, kmin)

    def boards(self, radius: float = 150.0, offset: float = 3.0):
        """Braking boards 300/200/100 m before corners, on the outside of the track.
        A board is placed only where the straight before the corner is long enough. Returns [(x, y, text)]."""
        out = []
        for c in self.corner_arrays(radius)[0]:
            for dist in BOARD_DISTANCES:
                if dist >= c.gap_before:
                    continue
                s = (c.entry_s - dist) % self.length
                i = int(np.searchsorted(self.s, s, side="right") - 1)
                normal = np.array([-self.tangent[i, 1], self.tangent[i, 0]])  # to the left
                side = -c.direction  # outside of the corner
                w = self.w_left[i] if side > 0 else self.w_right[i]
                p = self.point_at(s) + normal * side * (w + offset)
                out.append((float(p[0]), float(p[1]), str(dist // 100)))
        return out

    def project(self, p, hint: int | None = None, back: int = 10, ahead: int = 40) -> TrackPos:
        """Find the nearest point on the centre line. `hint` = last known segment (fast local search)."""
        idx = np.arange(self.n) if hint is None else (hint + np.arange(-back, ahead)) % self.n
        a, d, L = self.center[idx], self.tangent[idx], self.seg_len[idx]
        rel = p - a
        t = np.clip(np.einsum("ij,ij->i", rel, d), 0.0, L)
        diff = rel - d * t[:, None]
        k = int(np.argmin(np.einsum("ij,ij->i", diff, diff)))
        i, j = int(idx[k]), int((idx[k] + 1) % self.n)
        frac = t[k] / L[k]
        return TrackPos(
            idx=i,
            s=float(self.s[i] + t[k]),
            lateral=float(_cross(d[k], rel[k])),
            w_left=float(self.w_left[i] * (1 - frac) + self.w_left[j] * frac),
            w_right=float(self.w_right[i] * (1 - frac) + self.w_right[j] * frac),
            heading=float(self.heading[i]),
        )

    def point_at(self, s: float) -> np.ndarray:
        """Point on the centre line at distance s from the start."""
        s %= self.length
        i = int(np.searchsorted(self.s, s, side="right") - 1)
        return self.center[i] + self.tangent[i] * (s - self.s[i])

    def raycast(self, origin, angles, max_range: float, hint: int, back: int = 30, ahead: int = 110):
        """Distance from `origin` to the track edge in the directions `angles` (sensor rays).
        Checks only the edges around the car (~150 m behind it, ~550 m ahead)."""
        idx = (hint + np.arange(-back, ahead)) % self.n
        nxt = (idx + 1) % self.n
        A = np.concatenate([self.left[idx], self.right[idx]])
        E = np.concatenate([self.left[nxt], self.right[nxt]]) - A
        R = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        AO = A - origin
        # intersection of the ray o + t*r with the segment a + u*e
        denom = R[:, None, 0] * E[None, :, 1] - R[:, None, 1] * E[None, :, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (AO[None, :, 0] * E[None, :, 1] - AO[None, :, 1] * E[None, :, 0]) / denom
            u = (AO[None, :, 0] * R[:, None, 1] - AO[None, :, 1] * R[:, None, 0]) / denom
        hit = (np.abs(denom) > 1e-9) & (t > 0) & (u >= 0) & (u <= 1)
        t = np.where(hit, t, np.inf)
        return np.minimum(t.min(axis=1), max_range)
