"""Závodní prostředí pro Gymnasium: auto se senzory na skutečné trati.

Pozorování (co auto "vidí") - vektor čísel:
  - vzdálenosti k okraji trati v několika směrech (paprsky), 0 = u okraje, 1 = daleko
  - rychlost, boční skluz, rychlost otáčení, natočení kol,
    úhel vůči směru trati, využití přilnavosti, přilnavost trati (počasí)
  - (přepínač corner_markers) "brzdné tabule": vzdálenost, směr a ostrost dalších zatáček

Akce: [volant (-1 vpravo .. +1 vlevo), pedál (-1 brzda .. +1 plyn)]

Odměna za krok:  per_meter * ujeté metry po trati  -  per_second * uplynulý čas
  -> součet za kolo = per_meter * délka trati - per_second * čas kola
  -> maximalizovat odměnu = zajet co nejrychlejší kolo
  + penalizace za vyjetí z trati (jinak by se mohlo "vyplatit" jízdu ukončit nárazem)
  + penalizace za zastavení (jinak by se vyplatilo zastavit před těžkou zatáčkou)
"""
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .car import Car, CarParams
from .track import Track, available_tracks, wrap_angle

_TRACK_CACHE: dict[str, Track] = {}


def load_track(name: str) -> Track:
    if name not in _TRACK_CACHE:
        _TRACK_CACHE[name] = Track(name)
    return _TRACK_CACHE[name]


@dataclass
class RewardConfig:
    per_meter: float = 0.01     # odměna za každý metr ujetý po trati
    per_second: float = 0.1     # penalizace za každou sekundu (tlačí na rychlost)
    crash: float = 20.0         # penalizace za vyjetí z trati / jízdu v protisměru
    stuck: float = 20.0         # penalizace za zastavení (auto stojí déle než stuck_time) - jinak by se
                                # vyplatilo zastavit před těžkou zatáčkou místo rizika vyjetí (-crash)
    # POZOR na poměr per_second / per_meter (= 10 m/s = 36 km/h): pod touto rychlostí je odměna
    # za krok záporná. Kdyby byla hranice vysoko (např. 180 km/h), začínající pomalé auto by
    # zjistilo, že se mu nejvíc vyplatí rychle vyjet z trati a "utnout" záporné body.


@dataclass
class EnvConfig:
    tracks: tuple[str, ...] = ("Spa", "Monza")  # z kterých tratí se náhodně vybírá
    laps: int = 1                   # kolik kol jedna jízda (epizoda) trvá
    random_start: bool = True       # start na náhodném místě trati (lepší pro učení)
    max_time: float = 300.0         # časový limit epizody [s]
    stuck_time: float = 5.0         # konec, když auto stojí (< 2 m/s) déle než tohle [s]
    offtrack: str = "terminate"     # "terminate" = vyjetí končí jízdu, "grass" = jede se dál trávou
    grip: float = 1.0               # přilnavost trati (1 = sucho; počasí: ~0.75 mokro, ~0.55 déšť)
    ray_angles_deg: tuple[float, ...] = (-90, -50, -25, -12, -5, 0, 5, 12, 25, 50, 90)
    ray_range: float = 250.0        # dosah senzorů [m]
    # --- brzdné tabule / informace o zatáčkách ---
    corner_markers: bool = True     # PŘEPÍNAČ: má auto vědět o nadcházejících zatáčkách?
    corner_count: int = 2           # o kolika zatáčkách dopředu ví
    corner_range: float = 500.0     # od jaké vzdálenosti zatáčku "vidí" [m] (dál = 1.0)
    corner_radius: float = 150.0    # co je zatáčka: úsek s poloměrem menším než tohle [m]
    dt: float = 0.05                # jak často agent rozhoduje [s] (20x za sekundu)
    substeps: int = 3               # kroky fyziky mezi rozhodnutími
    reward: RewardConfig = field(default_factory=RewardConfig)
    car: CarParams = field(default_factory=CarParams)


GRASS_GRIP = 0.5     # přilnavost trávy vůči asfaltu
GRASS_DRAG = 400.0   # brzdění trávou [N/(m/s)]


class RacingEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(self, config: EnvConfig | None = None, render_mode: str | None = None):
        self.cfg = config or EnvConfig()
        for t in self.cfg.tracks:
            if t not in available_tracks():
                raise ValueError(f"Trať '{t}' neexistuje. Dostupné: {available_tracks()}")
        self.render_mode = render_mode
        self.ray_angles = np.radians(self.cfg.ray_angles_deg)
        n_obs = len(self.ray_angles) + 7 + (3 * self.cfg.corner_count if self.cfg.corner_markers else 0)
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
        self.time = 0.0
        self.progress = 0.0          # ujeto po trati od startu [m] (dozadu = záporně)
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
        ds = new_pos.s - self.pos.s
        if ds < -t.length / 2:
            ds += t.length
        elif ds > t.length / 2:
            ds -= t.length
        self.pos = new_pos
        self.progress += ds
        self.time += cfg.dt

        # mimo trať = všechna kola za čárou (střed auta dál než půl šířky auta za okrajem)
        half_w = cfg.car.width / 2
        self.offtrack = new_pos.lateral > new_pos.w_left + half_w or new_pos.lateral < -(new_pos.w_right + half_w)

        r = cfg.reward
        reward = r.per_meter * ds - r.per_second * cfg.dt
        terminated = truncated = False
        lap_completed = False

        if self.offtrack:
            self.lap_valid = False
            if cfg.offtrack == "terminate":
                reward -= r.crash
                terminated = True
        if cfg.offtrack == "terminate" and self.progress < -30:  # jede pozpátku
            reward -= r.crash
            terminated = True

        # dokončené kolo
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
            # zastavení = selhání jako vyjetí z trati (konec jízdy s penalizací, ne jen "došel čas")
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
            car.steer / np.radians(cfg.car.max_steer_deg),
            wrap_angle(car.yaw - self.pos.heading) / np.pi,
            min(car.grip_usage, 2.0) / 2.0,
            cfg.grip,
        ]
        if cfg.corner_markers:
            extra += self._corner_obs()
        obs = np.concatenate([d / cfg.ray_range, extra]).astype(np.float32)
        return np.clip(obs, -2.0, 2.0)

    def _corner_obs(self) -> list[float]:
        """Pro každou z dalších zatáček: [vzdálenost (0 = jsem v ní, 1 = daleko), směr (+1 vlevo / -1 vpravo),
        ostrost (1 = vlásenka r<=25 m, 0.25 = r 100 m)]. Rychlost si AI musí odvodit sama (i podle přilnavosti)."""
        cfg = self.cfg
        out = []
        nxt = self.track.next_corners(self.pos.s, cfg.corner_count, cfg.corner_radius)
        for k in range(cfg.corner_count):
            if k < len(nxt):
                dist, c = nxt[k]
                out += [min(dist / cfg.corner_range, 1.0), float(c.direction), min(25.0 / c.min_radius, 1.0)]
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
        """Data pro vykreslení tohoto auta (renderer umí vykreslit víc aut najednou)."""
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
            "steer": car.steer / np.radians(self.cfg.car.max_steer_deg),
            "pedal": car.pedal,
            "g_lat": car.a_lat / 9.81,
            "g_long": car.a_long / 9.81,
            "grip": self.cfg.grip,
            "next_corners": self.track.next_corners(self.pos.s, 2, self.cfg.corner_radius)
            if self.cfg.corner_markers else [],
            "extra_lines": extra_lines or [],
        }

    def render(self):
        """V režimu "human" se volá sám při každém kroku. Doplňkový text na obrazovce:
        nastav `env.overlay_lines` (řádky na palubní desce) a `env.overlay_message` (hláška uprostřed)."""
        if self.render_mode is None:
            return None
        if self.renderer is None:
            from .render import Renderer
            self.renderer = Renderer(human=self.render_mode == "human")
        msg = self.overlay_message or ("MIMO TRAŤ - kolo neplatné" if self.offtrack else None)
        boards = self.track.boards(self.cfg.corner_radius) if self.cfg.corner_markers else None
        return self.renderer.draw(self.track, [self.car_view()], hud=self.hud(self.overlay_lines), message=msg,
                                  boards=boards,
                                  fps=self.metadata["render_fps"] if self.render_mode == "human" else None)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
