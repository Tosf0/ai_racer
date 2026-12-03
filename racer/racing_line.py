"""Racing line and speed profile from the car physics (for Autopilot Pro).

1. Racing line = the line with the least curvature within the track limits ("minimum curvature").
   Every centre line point may move sideways by alpha_i (within the track width minus a margin
   from the edge). We look for offsets that minimise the sum of second differences of the points (~ curvature^2).
   It is a quadratic problem with bounds - solved with an accelerated projected gradient (FISTA).

2. Speed profile with the friction circle (the g-g-v diagram):
   - tyre grip grows with downforce: a_max(v) = mu * grip * (g + downforce * v^2 / m)
   - in a corner part of the grip is used by the lateral acceleration v^2 * k, for braking / accelerating
     only sqrt(a_max^2 - (v^2 k)^2) is left
   - acceleration is also limited by the engine (power, drive force), braking is helped by air drag
   Forward pass = how fast the car can accelerate, backward pass = where it has to start braking.
"""
from functools import lru_cache

import numpy as np

from .car import G, CarParams
from .track import Track, wrap_angle

V_TOP = 110.0  # speed cap [m/s]


def _d2(a):
    """Second difference on a closed loop."""
    return np.roll(a, -1) - 2 * a + np.roll(a, 1)


def _point_normals(track: Track) -> np.ndarray:
    t_pt = track.tangent + np.roll(track.tangent, 1, axis=0)
    t_pt /= np.linalg.norm(t_pt, axis=1, keepdims=True)
    return np.stack([-t_pt[:, 1], t_pt[:, 0]], axis=1)  # to the left (same as the edges in Track)


@lru_cache(maxsize=64)
def min_curvature_offsets(track_name: str, edge_margin: float, iters: int = 30000) -> np.ndarray:
    """Lateral offset of the racing line from the centre line for every point [m] (+ = left)."""
    from .env import load_track
    t = load_track(track_name)
    C, N = t.center, _point_normals(t)
    lo = np.minimum(-(t.w_right - edge_margin), 0.0)
    hi = np.maximum(t.w_left - edge_margin, 0.0)
    bx, by = _d2(C[:, 0]), _d2(C[:, 1])
    step = 1.0 / 32.0  # 1/L, L = 2 * max eigenvalue of (D2 * D2) = 2 * 16
    alpha = np.zeros(t.n)
    y = alpha.copy()
    tk = 1.0
    for k in range(iters):
        rx = bx + _d2(N[:, 0] * y)
        ry = by + _d2(N[:, 1] * y)
        grad = 2.0 * (N[:, 0] * _d2(rx) + N[:, 1] * _d2(ry))
        a_new = np.clip(y - step * grad, lo, hi)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tk * tk))
        y = a_new + ((tk - 1.0) / t_new) * (a_new - alpha)
        if k % 1000 == 999 and np.max(np.abs(a_new - alpha)) < 1e-5:
            alpha = a_new
            break
        alpha, tk = a_new, t_new
    return alpha


def ggv_speed_profile(kappa: np.ndarray, ds: np.ndarray, p: CarParams, grip: float = 1.0,
                      margin: float = 0.97) -> np.ndarray:
    """Max. speed at every point [m/s] using `margin` of the grip (friction circle + engine)."""
    n = len(kappa)
    mu = p.mu * grip * margin
    k = np.abs(kappa)
    a_max = lambda v: mu * (G + p.downforce * v * v / p.mass)
    crit = mu * p.downforce / p.mass  # corners gentler than this are flat out
    v = np.full(n, V_TOP)
    m = k > crit
    v[m] = np.minimum(V_TOP, np.sqrt(mu * G / (k[m] - crit)))
    brake_max = p.max_brake_force / p.mass
    for _ in range(2):  # a loop -> twice, so the limits carry over the start/finish line
        for i in range(n):  # accelerating
            j = (i + 1) % n
            vi = v[i]
            rem = np.sqrt(max(a_max(vi) ** 2 - (vi * vi * k[i]) ** 2, 0.0))
            drive = min(p.max_drive_force, p.power_kw * 1000 / max(vi, 1.0)) / p.mass
            a = min(drive, rem) - (p.drag * vi * vi + p.rolling) / p.mass
            v[j] = min(v[j], np.sqrt(max(vi * vi + 2 * a * ds[i], 0.0)))
        for i in range(n - 1, -1, -1):  # braking (backwards)
            j = (i + 1) % n
            vj = v[j]
            rem = np.sqrt(max(a_max(vj) ** 2 - (vj * vj * k[j]) ** 2, 0.0))
            a = min(rem, brake_max) + (p.drag * vj * vj + p.rolling) / p.mass
            v[i] = min(v[i], np.sqrt(vj * vj + 2 * a * ds[i]))
    return v


class RacingLine:
    """The racing line of a track + the speed at every point of it."""

    def __init__(self, track: Track, params: CarParams, grip: float = 1.0, margin: float = 0.97,
                 edge_margin: float | None = None):
        self.track = track
        edge = params.width / 2 + 0.5 if edge_margin is None else edge_margin
        alpha = min_curvature_offsets(track.name, round(edge, 2))
        self.offsets = alpha
        self.points = track.center + _point_normals(track) * alpha[:, None]
        self.n = len(self.points)
        seg = np.roll(self.points, -1, axis=0) - self.points
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.tangent = seg / self.seg_len[:, None]
        self.heading = np.arctan2(self.tangent[:, 1], self.tangent[:, 0])
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len)[:-1]])
        self.length = float(self.seg_len.sum())
        dh = wrap_angle(self.heading - np.roll(self.heading, 1))
        k = dh / (0.5 * (self.seg_len + np.roll(self.seg_len, 1)))
        self.curvature = (np.roll(k, 1) + k + np.roll(k, -1)) / 3  # light smoothing
        self.speed = ggv_speed_profile(self.curvature, self.seg_len, params, grip, margin)

    def lap_time(self) -> float:
        """Theoretical flying lap time on the racing line [s]."""
        v_mid = 0.5 * (self.speed + np.roll(self.speed, -1))
        return float(np.sum(self.seg_len / np.maximum(v_mid, 0.5)))

    def project(self, p, hint: int | None = None) -> tuple[int, float]:
        """Nearest point of the racing line -> (segment index, distance along the line)."""
        idx = np.arange(self.n) if hint is None else (hint + np.arange(-10, 40)) % self.n
        a, d, L = self.points[idx], self.tangent[idx], self.seg_len[idx]
        rel = p - a
        t = np.clip(np.einsum("ij,ij->i", rel, d), 0.0, L)
        diff = rel - d * t[:, None]
        dist2 = np.einsum("ij,ij->i", diff, diff)
        k = int(np.argmin(dist2))
        if hint is not None and dist2[k] > 30.0 ** 2:  # the car is somewhere else (restart) -> search everywhere
            return self.project(p, None)
        i = int(idx[k])
        return i, float(self.s[i] + t[k])

    def point_at(self, s: float) -> np.ndarray:
        s %= self.length
        i = int(np.searchsorted(self.s, s, side="right") - 1)
        return self.points[i] + self.tangent[i] * (s - self.s[i])

    def speed_at(self, s: float) -> float:
        s %= self.length
        return float(np.interp(s, self.s, self.speed, period=self.length))
