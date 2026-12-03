"""Jednoduchý ručně naprogramovaný řidič (bez AI) - referenční soupeř pro agenty.

Jede po středové čáře (ne po ideální stopě) a rychlost volí podle zakřivení trati:
  1. z poloměru zatáčky spočítá max. rychlost, kterou pneumatiky udrží
  2. zpětně dopočítá, kde musí začít brzdit
Volant řídí metodou "pure pursuit" (míří na bod kus před sebou na středové čáře).
"""
import numpy as np

from .car import G, Car, CarParams
from .track import Track, TrackPos, wrap_angle

V_TOP = 110.0  # strop rychlostního profilu [m/s]


def speed_profile(track: Track, p: CarParams, grip: float = 1.0, margin: float = 0.9) -> np.ndarray:
    """Max. rychlost v každém bodě trati [m/s] při využití `margin` přilnavosti."""
    mu = p.mu * grip * margin
    k = np.abs(track.curvature)
    crit = mu * p.downforce / p.mass  # zatáčky mírnější než tohle jdou na plný plyn
    v = np.full(track.n, V_TOP)
    m = k > crit
    v[m] = np.minimum(V_TOP, np.sqrt(mu * G / (k[m] - crit)))
    ds = track.seg_len
    for _ in range(2):  # trať je smyčka -> dvě kola, ať se brzdné body propíšou přes start
        for i in range(track.n - 1, -1, -1):  # brzdění (zpětně)
            j = (i + 1) % track.n
            a = mu * (G + p.downforce * v[j] ** 2 / p.mass) + p.drag * v[j] ** 2 / p.mass
            v[i] = min(v[i], np.sqrt(v[j] ** 2 + 2 * a * ds[i]))
    return v


def estimate_lap_time(track: Track, p: CarParams, grip: float = 1.0, margin: float = 0.9) -> float:
    """Teoretický čas letmého kola po středové čáře (zrychlení omezené výkonem i přilnavostí)."""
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
    """Silnější referenční řidič: jede po ideální stopě (minimální zakřivení) a rychlost plánuje
    podle skutečné fyziky auta (kruh přilnavosti, přítlak, motor). Má i zpětnou vazbu na smyk."""

    def __init__(self, track: Track, params: CarParams, grip: float = 1.0, margin: float = 0.98):
        # margin 0.98 = plánuje s 98 % přilnavosti; ověřeno na všech 25 tratích i za mokra bez vyjetí
        from .racing_line import RacingLine
        self.track, self.p = track, params
        self.line = RacingLine(track, params, grip=grip, margin=margin)
        self.hint = None

    def act(self, car: Car, pos: TrackPos = None) -> np.ndarray:
        line, p = self.line, self.p
        self.hint, s = line.project(car.pos, self.hint)
        u = max(car.u, 0.0)
        # volant: pure pursuit na bod ideální stopy kus před autem
        look = 6.0 + 0.22 * u
        tx, ty = line.point_at(s + look)
        alpha = wrap_angle(np.arctan2(ty - car.y, tx - car.x) - car.yaw)
        delta = np.arctan2(2 * p.wheelbase * np.sin(alpha), look)
        steer = delta / np.radians(p.max_steer_deg)
        # plyn/brzda: cílová rychlost kousek před autem (zpoždění reakce brzd / volantu)
        v_t = line.speed_at(s + 0.15 * u + 2.0)
        pedal = float(np.clip((v_t - u) * 0.8, -1.0, 1.0))
        # zpětná vazba: když pneumatiky kloužou, uber plyn
        if car.grip_usage > 1.0 and pedal > 0:
            pedal *= 0.3
        return np.array([np.clip(steer, -1, 1), pedal], dtype=np.float32)


class Autopilot:
    def __init__(self, track: Track, params: CarParams, grip: float = 1.0, margin: float = 0.9):
        self.track, self.p = track, params
        self.v_target = speed_profile(track, params, grip, margin)

    def act(self, car: Car, pos: TrackPos) -> np.ndarray:
        t, p = self.track, self.p
        # volant: pure pursuit na bod před autem
        look = 12.0 + 0.35 * car.u
        tx, ty = t.point_at(pos.s + look)
        alpha = wrap_angle(np.arctan2(ty - car.y, tx - car.x) - car.yaw)
        delta = np.arctan2(2 * p.wheelbase * np.sin(alpha), look)
        steer = delta / np.radians(p.max_steer_deg)
        # plyn/brzda: cílová rychlost kousek před autem (reakční zpoždění)
        s_ahead = (pos.s + 0.3 * car.u + 5.0) % t.length
        v_t = np.interp(s_ahead, t.s, self.v_target)
        pedal = np.clip((v_t - car.u) * 0.4, -1.0, 1.0)
        return np.array([np.clip(steer, -1, 1), pedal], dtype=np.float32)
