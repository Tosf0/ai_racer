"""Fyzika auta - zjednodušený model "jízdního kola" s přilnavostí pneumatik.

Co model umí:
  - pneumatiky mají omezenou přilnavost (kruh přilnavosti): brzdění, zrychlení i zatáčení
    berou ze stejného "rozpočtu" -> brzdit v zatáčce = méně zatáčení
  - přítlak (downforce): čím rychleji, tím víc přilnavosti
  - když auto chce víc, než pneumatiky zvládnou -> nedotáčí / klouže ven z zatáčky
  - odpor vzduchu, valivý odpor, omezený výkon motoru
  - `grip` = násobič přilnavosti trati (1.0 = sucho; pro počasí např. 0.7 = mokro)

Co (zatím) neumí: přenos hmotnosti, opotřebení pneumatik, palivo, smyk do hodin.
"""
from dataclasses import dataclass
from math import atan2, cos, hypot, radians, sin, tan

import numpy as np

G = 9.81


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass
class CarParams:
    """Parametry auta. Výchozí hodnoty jsou zhruba jako vůz F1."""
    name: str = "F1"
    mass: float = 798.0             # kg
    length: float = 5.6             # m
    width: float = 2.0              # m
    wheelbase: float = 3.6          # rozvor [m]
    max_steer_deg: float = 18.0     # max. natočení kol
    steer_rate_deg: float = 180.0   # jak rychle jde natočit volant [°/s]
    power_kw: float = 750.0         # výkon motoru
    max_drive_force: float = 14000  # max. tažná síla [N] (omezuje zrychlení v nízké rychlosti)
    max_brake_force: float = 60000  # max. brzdná síla [N] (navíc omezená pneumatikami)
    mu: float = 1.7                 # součinitel tření pneumatik (slicky na suchu)
    downforce: float = 3.0          # přítlak [N/(m/s)^2]  -> při 250 km/h ~ 2,3x hmotnost auta
    drag: float = 0.9               # odpor vzduchu [N/(m/s)^2] -> max. rychlost ~340 km/h
    rolling: float = 120.0          # valivý odpor [N]
    yaw_overshoot: float = 1.15     # o kolik se auto smí natočit rychleji, než pneumatiky udrží -> smyk


class Car:
    def __init__(self, params: CarParams | None = None):
        self.p = params or CarParams()
        self.reset(0.0, 0.0, 0.0)

    def reset(self, x: float, y: float, yaw: float, speed: float = 0.0):
        self.x, self.y, self.yaw = x, y, yaw
        self.vx, self.vy = speed * cos(yaw), speed * sin(yaw)
        self.steer = 0.0           # skutečné natočení kol [rad]
        self.yaw_rate = 0.0        # [rad/s]
        self.a_long = 0.0          # podélné zrychlení [m/s^2] (+ zrychluje, - brzdí)
        self.a_lat = 0.0           # boční zrychlení [m/s^2]
        self.grip_usage = 0.0      # kolik % přilnavosti pneumatik je využito (>1 = klouže)
        self.steer_cmd = 0.0
        self.pedal = 0.0

    # --- odvozené veličiny ---
    @property
    def speed(self) -> float:
        return hypot(self.vx, self.vy)

    @property
    def u(self) -> float:
        """Rychlost ve směru auta [m/s]."""
        return self.vx * cos(self.yaw) + self.vy * sin(self.yaw)

    @property
    def w(self) -> float:
        """Boční rychlost (smyk) [m/s], + = doleva."""
        return -self.vx * sin(self.yaw) + self.vy * cos(self.yaw)

    @property
    def slip_angle(self) -> float:
        return atan2(self.w, max(self.u, 1.0))

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y])

    def max_grip_accel(self, grip: float = 1.0, speed: float | None = None) -> float:
        """Kolik zrychlení [m/s^2] pneumatiky celkem přenesou (vč. přítlaku)."""
        v = self.speed if speed is None else speed
        return self.p.mu * grip * (G + self.p.downforce * v * v / self.p.mass)

    # --- simulace ---
    def step(self, steer_cmd: float, pedal: float, dt: float, grip: float = 1.0, extra_drag: float = 0.0):
        """steer_cmd: -1 (plně doprava) až +1 (plně doleva), pedal: -1 (plná brzda) až +1 (plný plyn)."""
        p = self.p
        self.steer_cmd = steer_cmd = float(np.clip(steer_cmd, -1.0, 1.0))
        self.pedal = pedal = float(np.clip(pedal, -1.0, 1.0))

        # volant se natáčí omezenou rychlostí
        target = steer_cmd * radians(p.max_steer_deg)
        d_max = radians(p.steer_rate_deg) * dt
        self.steer += float(np.clip(target - self.steer, -d_max, d_max))

        a_max = self.max_grip_accel(grip)

        # otáčení auta (geometrie řízení), omezené tím, co pneumatiky unesou
        u = self.u
        r = u * tan(self.steer) / p.wheelbase
        r_lim = p.yaw_overshoot * a_max / max(abs(u), 3.0)
        r = float(np.clip(r, -r_lim, r_lim))
        self.yaw = float(_wrap(self.yaw + r * dt))
        self.yaw_rate = r

        c, s = cos(self.yaw), sin(self.yaw)
        u = self.vx * c + self.vy * s
        w = -self.vx * s + self.vy * c

        # síla, kterou by auto chtělo od pneumatik
        if pedal >= 0:
            a_long = pedal * min(p.max_drive_force, p.power_kw * 1000 / max(u, 1.0)) / p.mass
        else:
            a_long = max(pedal * p.max_brake_force / p.mass, -max(u, 0.0) / dt)  # brzda necouvá
        a_long = float(np.clip(a_long, -a_max, a_max))  # ABS / trakční kontrola: podélně max. limit pneu
        a_lat = -w / dt  # pneumatiky se snaží zrušit boční skluz

        # kruh přilnavosti: víc než a_max pneumatiky nepřenesou
        need = hypot(a_long, a_lat)
        self.grip_usage = need / a_max if a_max > 0 else 0.0
        if need > a_max:
            k = a_max / need
            a_long *= k
            a_lat *= k
        u += a_long * dt
        w += a_lat * dt

        # odpor vzduchu + valivý odpor (+ např. tráva), působí proti směru pohybu
        v = hypot(u, w)
        if v > 1e-6:
            dv = min((p.drag * v * v + p.rolling + extra_drag * v) / p.mass * dt, v)
            u -= dv * u / v
            w -= dv * w / v
        u = max(u, 0.0)  # bez zpátečky

        self.a_long, self.a_lat = a_long, u * r
        self.vx, self.vy = u * c - w * s, u * s + w * c
        self.x += self.vx * dt
        self.y += self.vy * dt
