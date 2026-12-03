"""A simple hand-written driver (no AI) - the reference opponent for the agents.

It follows the centre line (not the racing line) and picks its speed from the track curvature:
  1. from the corner radius it computes the max. speed the tyres can hold
  2. working backwards it finds where it has to start braking
It steers with "pure pursuit" (aims at a point a bit ahead on the centre line).
"""
import numpy as np

from .car import G, Car, CarParams
from .track import Track, TrackPos, wrap_angle

V_TOP = 110.0  # cap of the speed profile [m/s]


def speed_profile(track: Track, p: CarParams, grip: float = 1.0, margin: float = 0.9) -> np.ndarray:
    """Max. speed at every point of the track [m/s] using `margin` of the grip."""
    mu = p.mu * grip * margin
    k = np.abs(track.curvature)
    crit = mu * p.downforce / p.mass  # corners gentler than this are flat out
    v = np.full(track.n, V_TOP)
    m = k > crit
    v[m] = np.minimum(V_TOP, np.sqrt(mu * G / (k[m] - crit)))
    ds = track.seg_len
    for _ in range(2):  # the track is a loop -> two laps so braking points carry over the start line
        for i in range(track.n - 1, -1, -1):  # braking (backwards)
            j = (i + 1) % track.n
            a = mu * (G + p.downforce * v[j] ** 2 / p.mass) + p.drag * v[j] ** 2 / p.mass
            v[i] = min(v[i], np.sqrt(v[j] ** 2 + 2 * a * ds[i]))
    return v


def estimate_lap_time(track: Track, p: CarParams, grip: float = 1.0, margin: float = 0.9) -> float:
    """Theoretical flying lap time on the centre line (acceleration limited by power and grip)."""
    v = speed_profile(track, p, grip, margin)
    mu = p.mu * grip * margin
    for _ in range(2):
        for i in range(track.n):
            j = (i + 1) % track.n
            a = min(p.power_kw * 1000 / max(v[i], 1.0), p.max_drive_force,
                    mu * (p.mass * G + p.downforce * v[i] ** 2)) / p.mass
            a -= (p.drag * v[i] ** 2 + p.rolling) / p.mass
            v[j] = min(v[j], np.sqrt(v[i] ** 2 + 2 * max(a, 0.0) * track.seg_len[i]))
    v_mid = 0.5 * (v + np.roll(v, -1))
    return float(np.sum(track.seg_len / np.maximum(v_mid, 0.5)))


class AutopilotPro:
    """Stronger reference driver: follows the racing line (minimum curvature) and plans its speed
    from the real car physics (friction circle, downforce, engine). Also reacts to sliding."""

    def __init__(self, track: Track, params: CarParams, grip: float = 1.0, margin: float = 0.98):
        # margin 0.98 = plans with 98 % of the grip; verified on all 25 tracks, also in the wet, without crashing
        from .racing_line import RacingLine
        self.track, self.p, self.grip = track, params, grip
        self.line = RacingLine(track, params, grip=grip, margin=margin)
        self.hint = None

    def act(self, car: Car, pos: TrackPos = None) -> np.ndarray:
        line, p = self.line, self.p
        self.hint, s = line.project(car.pos, self.hint)
        u = max(car.u, 0.0)
        # steering: pure pursuit to a point of the racing line a bit ahead of the car
        look = 6.0 + 0.22 * u
        tx, ty = line.point_at(s + look)
        alpha = wrap_angle(np.arctan2(ty - car.y, tx - car.x) - car.yaw)
        delta = np.arctan2(2 * p.wheelbase * np.sin(alpha), look)
        steer = delta / car.steer_limit(self.grip)  # requested wheel angle -> fraction of full lock
        # throttle/brake: target speed a bit ahead of the car (brake / steering reaction delay)
        v_t = line.speed_at(s + 0.15 * u + 2.0)
        pedal = float(np.clip((v_t - u) * 0.8, -1.0, 1.0))
        # feedback: when the tyres slide, lift off the throttle
        if car.grip_usage > 1.0 and pedal > 0:
            pedal *= 0.3
        return np.array([np.clip(steer, -1, 1), pedal], dtype=np.float32)


class Autopilot:
    def __init__(self, track: Track, params: CarParams, grip: float = 1.0, margin: float = 0.9):
        self.track, self.p, self.grip = track, params, grip
        self.v_target = speed_profile(track, params, grip, margin)

    def act(self, car: Car, pos: TrackPos) -> np.ndarray:
        t, p = self.track, self.p
        # steering: pure pursuit to a point ahead of the car
        look = 12.0 + 0.35 * car.u
        tx, ty = t.point_at(pos.s + look)
        alpha = wrap_angle(np.arctan2(ty - car.y, tx - car.x) - car.yaw)
        delta = np.arctan2(2 * p.wheelbase * np.sin(alpha), look)
        steer = delta / car.steer_limit(self.grip)  # requested wheel angle -> fraction of full lock
        # throttle/brake: target speed a bit ahead of the car (reaction delay)
        s_ahead = (pos.s + 0.3 * car.u + 5.0) % t.length
        v_t = np.interp(s_ahead, t.s, self.v_target)
        pedal = np.clip((v_t - car.u) * 0.4, -1.0, 1.0)
        return np.array([np.clip(steer, -1, 1), pedal], dtype=np.float32)
