"""Racing environment for Gymnasium: a car with sensors on a real track.

Observation (what the car "sees") - a vector of numbers:
  - distances to the track edge in several directions (rays), 0 = at the edge, 1 = far away
  - speed, lateral slip, yaw rate, wheel angle,
    angle to the track direction, grip usage, track grip (weather)
  - (switch corner_markers) "braking boards": distance, direction and sharpness of the next corners
  - (lookahead, since v8) track shape ahead: the sharpest curvature in each distance bin ahead of the car
    (+ left / - right) - shows how corners follow each other (e.g. a fast corner straight into a hairpin)

Action: [steering (-1 right .. +1 left), pedal (-1 brake .. +1 throttle)]

Reward per step (RewardConfig.mode):
  "progress" (up to v6):  per_meter * metres driven along the track  -  per_second * elapsed time
     -> sum over a lap = per_meter * track length - per_second * lap time
     -> maximising the reward = driving the fastest possible lap. But per step it is proportional to the speed:
        a slow hairpin "pays" little either way, so time lost there hurts the agent less than on a straight.
  "pro_time" (since v7):  per_pro_second * (time Autopilot Pro needs for the metres just driven - dt)
     -> 0 at Pro's pace, + when faster, - when slower; every second counts the same in a hairpin and on a straight
     -> sum over a lap = per_pro_second * (Pro's lap time - own lap time). Time, not Pro's line, is rewarded,
        so the agent may find a faster way than Pro. (racer/reference.py)
  + penalty for leaving the track (otherwise ending the run by crashing could "pay off")
  + penalty for stopping (otherwise stopping before a hard corner would pay off)
"""
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .car import Car, CarParams
from .reference import pro_time_between
from .track import Track, available_tracks, wrap_angle

_TRACK_CACHE: dict[str, Track] = {}


def load_track(name: str) -> Track:
    if name not in _TRACK_CACHE:
        _TRACK_CACHE[name] = Track(name)
    return _TRACK_CACHE[name]


@dataclass
class RewardConfig:
    mode: str = "progress"      # "progress" (per_meter / per_second, up to v6) | "pro_time" (since v7, see top)
    per_pro_second: float = 1.0 # pro_time: reward per second gained on Autopilot Pro (- per second lost)
    per_meter: float = 0.01     # reward for every metre driven along the track
    per_second: float = 0.1     # penalty for every second (pushes for speed)
    crash: float = 20.0         # penalty for leaving the track / driving the wrong way
    stuck: float = 20.0         # penalty for stopping (car stands still longer than stuck_time) - otherwise
                                # stopping before a hard corner would beat risking a crash (-crash)
    # MIND the ratio per_second / per_meter (= 10 m/s = 36 km/h): below this speed the reward per step
    # is negative. If the threshold were high (e.g. 180 km/h), a slow beginner car would find out
    # that the best it can do is leave the track quickly and "cut off" the negative points.


@dataclass
class EnvConfig:
    tracks: tuple[str, ...] = ("Spa", "Monza")  # tracks to pick from at random
    laps: int = 1                   # how many laps one run (episode) lasts
    random_start: bool = True       # start at a random point of the track (better for learning)
    max_time: float = 300.0         # episode time limit [s]
    stuck_time: float = 5.0         # end when the car stands still (< 2 m/s) longer than this [s]
    offtrack: str = "terminate"     # "terminate" = leaving the track ends the run, "grass" = drive on over grass
    grip: float = 1.0               # track grip (1 = dry; weather: ~0.75 wet, ~0.55 rain)
    ray_angles_deg: tuple[float, ...] = (-90, -50, -25, -12, -5, 0, 5, 12, 25, 50, 90)
    ray_range: float = 250.0        # sensor range [m]
    # --- braking boards / corner information ---
    corner_markers: bool = True     # SWITCH: does the car know about the upcoming corners?
    corner_count: int = 2           # how many corners ahead it knows about
    corner_range: float = 500.0     # distance from which it "sees" a corner [m] (further = 1.0)
    corner_radius: float = 150.0    # what a corner is: a section with a radius smaller than this [m]
    corner_sharpness: str = "log"   # how the corner radius is encoded, see corner_sharpness():
                                    # "log" (since v6) or "linear25" (up to v5.1 - all hairpins r<=25 m look the same)
    lookahead: tuple[float, ...] = ()  # track shape ahead: bin edges [m] (e.g. 10, 20, ... 300), per bin the
                                    # sharpest curvature (see curvature_obs); () = off (runs up to v7)
    dt: float = 0.05                # how often the agent decides [s] (20x per second)
    substeps: int = 3               # physics steps between decisions
    reward: RewardConfig = field(default_factory=RewardConfig)
    car: CarParams = field(default_factory=CarParams)


def run_env_kwargs(run_env: dict | None) -> dict:
    """Environment settings the model was trained with (config["env"] from run_started) -> EnvConfig args.
    A model must drive with the same boards, steering and corner encoding, otherwise it gets different observations.
    Older runs have no steer_mode key = "fixed", no corner_sharpness key = "linear25", no lookahead key = off."""
    run_env = run_env or {}
    return {"corner_markers": run_env.get("corner_markers", True),
            "corner_sharpness": run_env.get("corner_sharpness", "linear25"),
            "lookahead": tuple(run_env.get("lookahead", ())),
            "car": CarParams(steer_mode=run_env.get("steer_mode", "fixed"))}


SHARP_R_MIN, SHARP_R_MAX = 10.0, 150.0  # "log" sharpness: r 10 m -> 1, r 150 m (= corner_radius) -> 0


def corner_sharpness(radius: float, mode: str = "log") -> float:
    """Corner radius -> 0..1 for the observation (1 = tightest).
    log       log scale between 10 and 150 m: r 14 -> 0.88, 25 -> 0.66, 50 -> 0.41, 100 -> 0.15. The possible
              corner speed goes with sqrt(r), so equal ratios of radius get equal steps - hairpins stay distinct.
    linear25  25 / r, at most 1 (runs up to v5.1): every corner tighter than 25 m reads as 1.0 (97 of 374 corners)."""
    if mode == "linear25":
        return min(25.0 / radius, 1.0)
    if mode == "log":
        x = np.log(SHARP_R_MAX / max(radius, 1e-3)) / np.log(SHARP_R_MAX / SHARP_R_MIN)
        return float(np.clip(x, 0.0, 1.0))
    raise ValueError(f"unknown corner_sharpness {mode!r}")


CURV_R_MIN, CURV_R_MAX = 10.0, 500.0  # lookahead: r 10 m -> ±1, r >= 500 m (straight) -> 0


def curvature_obs(k: np.ndarray) -> np.ndarray:
    """Curvature [1/m] -> -1..1 for the lookahead (+ left, - right), log scale of the radius like the boards:
    r 500 -> 0, 150 -> 0.31, 50 -> 0.59, 25 -> 0.77, 14 -> 0.91, 10 -> 1. Straight and nearly straight = 0."""
    x = np.log(np.maximum(np.abs(k), 1e-9) * CURV_R_MAX) / np.log(CURV_R_MAX / CURV_R_MIN)
    return np.sign(k) * np.clip(x, 0.0, 1.0)


GRASS_GRIP = 0.5     # grass grip relative to asphalt
GRASS_DRAG = 400.0   # braking by grass [N/(m/s)]


class RacingEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(self, config: EnvConfig | None = None, render_mode: str | None = None):
        self.cfg = config or EnvConfig()
        for t in self.cfg.tracks:
            if t not in available_tracks():
                raise ValueError(f"Track '{t}' does not exist. Available: {available_tracks()}")
        self.render_mode = render_mode
        self.ray_angles = np.radians(self.cfg.ray_angles_deg)
        n_obs = (len(self.ray_angles) + 7 + (3 * self.cfg.corner_count if self.cfg.corner_markers else 0)
                 + len(self.cfg.lookahead))
        self.observation_space = spaces.Box(-2.0, 2.0, shape=(n_obs,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.car = Car(self.cfg.car)
        self.track: Track = load_track(self.cfg.tracks[0])
        self.best_laps: dict[str, float] = {}
        self.renderer = None
        self.overlay_lines: list[str] = []
        self.overlay_message: str | None = None
        self.last_rays = np.zeros(len(self.ray_angles))

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        name = options.get("track") or self.cfg.tracks[self.np_random.integers(len(self.cfg.tracks))]
        self.track = load_track(name)
        t = self.track
        if "start_s" in options:
            s0 = float(options["start_s"])
        else:
            s0 = float(self.np_random.uniform(0, t.length)) if self.cfg.random_start else 0.0
        p0 = t.point_at(s0)
        pos0 = t.project(p0)
        self.car.reset(p0[0], p0[1], pos0.heading, speed=float(options.get("start_speed", 0.0)))
        self.pos = pos0
        self._pro = None
        if self.cfg.reward.mode == "pro_time":
            from .reference import pro_time_profile
            self._pro = pro_time_profile(name, self.cfg.grip)
        elif self.cfg.reward.mode != "progress":
            raise ValueError(f"unknown reward mode {self.cfg.reward.mode!r}")
        self.time = 0.0
        self.progress = 0.0          # distance along the track since the start [m] (backwards = negative)
        self.lap_start_time = 0.0
        self.laps_done = 0
        self.lap_valid = True
        self.last_lap: float | None = None
        self.last_lap_valid = True
        self.offtrack = False
        self.stuck = 0.0
        return self._obs(), self._info()

    def step(self, action):
        cfg, car, t = self.cfg, self.car, self.track
        steer, pedal = float(action[0]), float(action[1])
        grass = self.offtrack and cfg.offtrack == "grass"
        grip = cfg.grip * (GRASS_GRIP if grass else 1.0)
        sub_dt = cfg.dt / cfg.substeps
        for _ in range(cfg.substeps):
            car.step(steer, pedal, sub_dt, grip=grip, extra_drag=GRASS_DRAG if grass else 0.0)

        new_pos = t.project(car.pos, hint=self.pos.idx)
        old_s = self.pos.s
        ds = new_pos.s - self.pos.s
        if ds < -t.length / 2:
            ds += t.length
        elif ds > t.length / 2:
            ds -= t.length
        self.pos = new_pos
        self.progress += ds
        self.time += cfg.dt

        # off track = all wheels over the line (car centre further than half the car width past the edge)
        half_w = cfg.car.width / 2
        self.offtrack = new_pos.lateral > new_pos.w_left + half_w or new_pos.lateral < -(new_pos.w_right + half_w)

        r = cfg.reward
        if self._pro is not None:  # time gained (+) or lost (-) on Autopilot Pro in this step
            reward = r.per_pro_second * (pro_time_between(self._pro, old_s, new_pos.s, ds) - cfg.dt)
        else:
            reward = r.per_meter * ds - r.per_second * cfg.dt
        terminated = truncated = False
        lap_completed = False

        if self.offtrack:
            self.lap_valid = False
            if cfg.offtrack == "terminate":
                reward -= r.crash
                terminated = True
        if cfg.offtrack == "terminate" and self.progress < -30:  # driving backwards
            reward -= r.crash
            terminated = True

        # lap completed
        if self.progress >= t.length * (self.laps_done + 1):
            lap_completed = True
            self.last_lap = self.time - self.lap_start_time
            self.last_lap_valid = self.lap_valid
            if self.lap_valid and self.last_lap < self.best_laps.get(t.name, np.inf):
                self.best_laps[t.name] = self.last_lap
            self.lap_start_time = self.time
            self.laps_done += 1
            self.lap_valid = not self.offtrack
            if self.laps_done >= cfg.laps:
                terminated = True

        self.stuck = self.stuck + cfg.dt if car.speed < 2.0 else 0.0
        if self.stuck > cfg.stuck_time and not terminated:
            # stopping = a failure like leaving the track (run ends with a penalty, not just "time ran out")
            reward -= r.stuck
            terminated = True
        elif self.time >= cfg.max_time:
            truncated = True

        info = self._info()
        info["lap_completed"] = lap_completed
        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------
    def _obs(self):
        car, cfg = self.car, self.cfg
        d = self.track.raycast(car.pos, car.yaw + self.ray_angles, cfg.ray_range, self.pos.idx)
        self.last_rays = d
        extra = [
            car.u / 100.0,
            car.w / 10.0,
            car.yaw_rate / 2.0,
            float(np.clip(car.steer / car.steer_limit(cfg.grip), -2.0, 2.0)),  # fraction of full lock
            wrap_angle(car.yaw - self.pos.heading) / np.pi,
            min(car.grip_usage, 2.0) / 2.0,
            cfg.grip,
        ]
        if cfg.corner_markers:
            extra += self._corner_obs()
        if cfg.lookahead:
            extra += curvature_obs(self.track.curvature_ahead(self.pos.s, cfg.lookahead)).tolist()
        obs = np.concatenate([d / cfg.ray_range, extra]).astype(np.float32)
        return np.clip(obs, -2.0, 2.0)

    def _corner_obs(self) -> list[float]:
        """For each of the next corners: [distance (0 = in it, 1 = far), direction (+1 left / -1 right),
        sharpness (see corner_sharpness)]. The AI has to work out the speed itself (incl. grip)."""
        cfg = self.cfg
        out = []
        nxt = self.track.next_corners(self.pos.s, cfg.corner_count, cfg.corner_radius)
        for k in range(cfg.corner_count):
            if k < len(nxt):
                dist, c = nxt[k]
                out += [min(dist / cfg.corner_range, 1.0), float(c.direction),
                        corner_sharpness(c.min_radius, cfg.corner_sharpness)]
            else:
                out += [1.0, 0.0, 0.0]
        return out

    def _info(self):
        return {
            "track": self.track.name,
            "time": self.time,
            "lap_time": self.time - self.lap_start_time,
            "laps_done": self.laps_done,
            "last_lap": self.last_lap,
            "last_lap_valid": self.last_lap_valid,
            "best_lap": self.best_laps.get(self.track.name),
            "progress": self.progress,
            "lap_progress": (self.progress / self.track.length) % 1.0 if self.progress >= 0 else 0.0,
            "speed_kmh": self.car.speed * 3.6,
            "offtrack": self.offtrack,
        }

    # ------------------------------------------------------------------
    def car_view(self, color=(230, 40, 40), name="", rays=True):
        """Data for drawing this car (the renderer can draw several cars at once)."""
        car = self.car
        ends = None
        if rays:
            ang = car.yaw + self.ray_angles
            ends = car.pos + np.stack([np.cos(ang), np.sin(ang)], 1) * self.last_rays[:, None]
        return {"x": car.x, "y": car.y, "yaw": car.yaw, "color": color, "name": name,
                "length": self.cfg.car.length, "width": self.cfg.car.width,
                "rays": ends, "ray_range": self.cfg.ray_range, "ray_dist": self.last_rays}

    def hud(self, extra_lines=None):
        car, info = self.car, self._info()
        return {
            **info,
            "grip_usage": car.grip_usage,
            "steer": car.steer / car.steer_limit(self.cfg.grip),
            "pedal": car.pedal,
            "g_lat": car.a_lat / 9.81,
            "g_long": car.a_long / 9.81,
            "grip": self.cfg.grip,
            "next_corners": self.track.next_corners(self.pos.s, 2, self.cfg.corner_radius)
            if self.cfg.corner_markers else [],
            "extra_lines": extra_lines or [],
        }

    def render(self):
        """In "human" mode it is called on every step. Extra text on screen:
        set `env.overlay_lines` (dashboard lines) and `env.overlay_message` (message in the middle)."""
        if self.render_mode is None:
            return None
        if self.renderer is None:
            from .render import Renderer
            self.renderer = Renderer(human=self.render_mode == "human")
        msg = self.overlay_message or ("OFF TRACK - lap invalid" if self.offtrack else None)
        boards = self.track.boards(self.cfg.corner_radius) if self.cfg.corner_markers else None
        return self.renderer.draw(self.track, [self.car_view()], hud=self.hud(self.overlay_lines), message=msg,
                                  boards=boards,
                                  fps=self.metadata["render_fps"] if self.render_mode == "human" else None)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
