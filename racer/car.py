"""Car physics - a simplified "bicycle" model with tyre grip.

What the model does:
  - tyres have limited grip (friction circle): braking, accelerating and cornering
    share the same "budget" -> braking in a corner = less cornering
  - downforce: the faster, the more grip
  - when the car asks for more than the tyres can give -> it understeers / slides out of the corner
  - air drag, rolling resistance, limited engine power
  - `grip` = track grip multiplier (1.0 = dry; for weather e.g. 0.7 = wet)

Not modelled (yet): weight transfer, tyre wear, fuel, spinning.
"""
from dataclasses import dataclass
from math import atan, atan2, cos, hypot, radians, sin, tan

import numpy as np

G = 9.81


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass
class CarParams:
    """Car parameters. The defaults are roughly an F1 car."""
    name: str = "F1"
    mass: float = 798.0             # kg
    length: float = 5.6             # m
    width: float = 2.0              # m
    wheelbase: float = 3.6          # [m]
    max_steer_deg: float = 18.0     # max. wheel angle
    steer_rate_deg: float = 180.0   # how fast the steering can turn [°/s]
    power_kw: float = 750.0         # engine power
    max_drive_force: float = 14000  # max. drive force [N] (limits acceleration at low speed)
    max_brake_force: float = 60000  # max. brake force [N] (further limited by the tyres)
    mu: float = 1.7                 # tyre friction coefficient (slicks in the dry)
    downforce: float = 3.0          # [N/(m/s)^2]  -> at 250 km/h ~ 2.3x the car's weight
    drag: float = 0.9               # air drag [N/(m/s)^2] -> top speed ~340 km/h
    rolling: float = 120.0          # rolling resistance [N]
    yaw_overshoot: float = 1.15     # how much faster than the tyres can hold the car may rotate -> slide
    # Steering: "fixed" = full lock is always max_steer_deg (at 300 km/h that asks for ~10x more than the
    # tyres can hold -> the AI has to hit hundredths of the range and "saws" at the wheel);
    # "grip" = the range shrinks with speed so that full lock equals steer_grip_margin times the grip
    # -> the network output = "how much of the available grip to use for cornering" (slow corners
    # keep max_steer_deg). Like power steering in real cars.
    steer_mode: str = "fixed"
    steer_grip_margin: float = 1.5


class Car:
    def __init__(self, params: CarParams | None = None):
        self.p = params or CarParams()
        self.reset(0.0, 0.0, 0.0)

    def reset(self, x: float, y: float, yaw: float, speed: float = 0.0):
        self.x, self.y, self.yaw = x, y, yaw
        self.vx, self.vy = speed * cos(yaw), speed * sin(yaw)
        self.steer = 0.0           # actual wheel angle [rad]
        self.yaw_rate = 0.0        # [rad/s]
        self.a_long = 0.0          # longitudinal acceleration [m/s^2] (+ accelerating, - braking)
        self.a_lat = 0.0           # lateral acceleration [m/s^2]
        self.grip_usage = 0.0      # fraction of the tyre grip in use (>1 = sliding)
        self.steer_cmd = 0.0
        self.pedal = 0.0

    # --- derived quantities ---
    @property
    def speed(self) -> float:
        return hypot(self.vx, self.vy)

    @property
    def u(self) -> float:
        """Speed along the car's heading [m/s]."""
        return self.vx * cos(self.yaw) + self.vy * sin(self.yaw)

    @property
    def w(self) -> float:
        """Lateral speed (slide) [m/s], + = to the left."""
        return -self.vx * sin(self.yaw) + self.vy * cos(self.yaw)

    @property
    def slip_angle(self) -> float:
        return atan2(self.w, max(self.u, 1.0))

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y])

    def max_grip_accel(self, grip: float = 1.0, speed: float | None = None) -> float:
        """Total acceleration [m/s^2] the tyres can transmit (incl. downforce)."""
        v = self.speed if speed is None else speed
        return self.p.mu * grip * (G + self.p.downforce * v * v / self.p.mass)

    def steer_limit(self, grip: float = 1.0) -> float:
        """Wheel angle [rad] at full lock (steer_cmd = ±1) at the current speed."""
        p = self.p
        fixed = radians(p.max_steer_deg)
        if p.steer_mode != "grip":
            return fixed
        u = max(self.u, 1.0)
        # lateral acceleration at wheel angle d: u^2 * tan(d) / wheelbase  ->  = margin * grip
        return min(fixed, atan(p.steer_grip_margin * self.max_grip_accel(grip) * p.wheelbase / (u * u)))

    # --- simulation ---
    def step(self, steer_cmd: float, pedal: float, dt: float, grip: float = 1.0, extra_drag: float = 0.0):
        """steer_cmd: -1 (full right) to +1 (full left), pedal: -1 (full brake) to +1 (full throttle)."""
        p = self.p
        self.steer_cmd = steer_cmd = float(np.clip(steer_cmd, -1.0, 1.0))
        self.pedal = pedal = float(np.clip(pedal, -1.0, 1.0))

        # the steering turns at a limited rate
        target = steer_cmd * self.steer_limit(grip)
        d_max = radians(p.steer_rate_deg) * dt
        self.steer += float(np.clip(target - self.steer, -d_max, d_max))

        a_max = self.max_grip_accel(grip)

        # rotation of the car (steering geometry), limited by what the tyres can hold
        u = self.u
        r = u * tan(self.steer) / p.wheelbase
        r_lim = p.yaw_overshoot * a_max / max(abs(u), 3.0)
        r = float(np.clip(r, -r_lim, r_lim))
        self.yaw = float(_wrap(self.yaw + r * dt))
        self.yaw_rate = r

        c, s = cos(self.yaw), sin(self.yaw)
        u = self.vx * c + self.vy * s
        w = -self.vx * s + self.vy * c

        # force the car would like from the tyres
        if pedal >= 0:
            a_long = pedal * min(p.max_drive_force, p.power_kw * 1000 / max(u, 1.0)) / p.mass
        else:
            a_long = max(pedal * p.max_brake_force / p.mass, -max(u, 0.0) / dt)  # brakes don't reverse
        a_long = float(np.clip(a_long, -a_max, a_max))  # ABS / traction control: longitudinal tyre limit
        a_lat = -w / dt  # the tyres try to cancel the lateral slip

        # friction circle: the tyres cannot transmit more than a_max
        need = hypot(a_long, a_lat)
        self.grip_usage = need / a_max if a_max > 0 else 0.0
        if need > a_max:
            k = a_max / need
            a_long *= k
            a_lat *= k
        u += a_long * dt
        w += a_lat * dt

        # air drag + rolling resistance (+ e.g. grass), acting against the motion
        v = hypot(u, w)
        if v > 1e-6:
            dv = min((p.drag * v * v + p.rolling + extra_drag * v) / p.mass * dt, v)
            u -= dv * u / v
            w -= dv * w / v
        u = max(u, 0.0)  # no reverse gear

        self.a_long, self.a_lat = a_long, u * r
        self.vx, self.vy = u * c - w * s, u * s + w * c
        self.x += self.vx * dt
        self.y += self.vy * dt
