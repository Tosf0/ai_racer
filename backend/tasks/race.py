"""Race: autopilots and models on one track (the cars drive as ghosts - they don't collide)."""
import numpy as np
from pydantic import BaseModel, Field

from .. import blocks as B
from ..jobs import TaskContext, task
from ..services.models import load_model, model_path, run_config
from ..services.references import BOTS
from racer import EnvConfig, RacingEnv, available_tracks, run_env_kwargs, track_info

# Race rules
OFFTRACK_DNF_AFTER = 5.0      # s continuously off track -> DNF; a short excursion is fine (the lap is just invalid)
STUCK_DNF_AFTER = 5.0         # s standing (< 2 m/s) -> DNF
TIME_LIMIT_PER_LAP = 300.0    # s per lap, then DNF (time limit)

GRIP_OPTIONS = [{"value": 1.0, "label": "Dry"}, {"value": 0.85, "label": "Damp"}, {"value": 0.7, "label": "Wet"}]


class Params(BaseModel):
    track: str = Field("Spa", title="Track", json_schema_extra={"x-source": "tracks"})
    laps: int = Field(1, ge=1, le=10, title="Laps")
    grip: float = Field(1.0, ge=0.3, le=1.5, title="Weather", json_schema_extra={"x-options": GRIP_OPTIONS})
    entrants: list[str] = Field(min_length=1, title="Drivers",
                                description='"autopilot", "autopilot_pro" or "<run>/best_model" | "<run>/final_model"',
                                json_schema_extra={"x-source": "race_entrants"})


def _make_car(e: str, track: str, laps: int, grip: float) -> dict:
    base = dict(tracks=(track,), laps=laps, random_start=False, offtrack="grass", max_time=1e9, stuck_time=1e9,
                grip=grip)
    if e in BOTS:
        label, cls = BOTS[e]
        env = RacingEnv(EnvConfig(**base))
        env.reset(options={"track": track, "start_s": 0.0})
        return {"id": e, "label": label, "color_key": e, "env": env, "pilot": cls(env.track, env.cfg.car, grip=grip)}
    run, _, model = e.partition("/")
    path = model_path(run, model)
    env = RacingEnv(EnvConfig(**base, **run_env_kwargs(run_config(run).get("env"))))
    obs, _ = env.reset(options={"track": track, "start_s": 0.0})
    return {"id": e, "label": run + ("" if model == "best_model" else " (final)"), "color_key": run, "env": env,
            "model": load_model(path), "obs": obs}


@task("race", kind="race", title="Race",
      description="Race of the autopilots and trained models. The whole race is computed, then the frontend replays it.",
      params=Params)
def race(p: Params, ctx: TaskContext) -> dict:
    if p.track not in available_tracks():
        raise ValueError(f"Unknown track: {p.track}")
    ctx.progress(0, "loading models")
    cars = [_make_car(e, p.track, p.laps, p.grip) for e in p.entrants]
    dt = cars[0]["env"].cfg.dt
    max_steps = int(p.laps * TIME_LIMIT_PER_LAP / dt)
    race_len = cars[0]["env"].track.length * p.laps
    for c in cars:
        c.update(x=[], y=[], yaw=[], v=[], p=[], off=[], laps=[], finish=None, dnf=None, dnf_time=None,
                 slow=0.0, off_time=0.0)
    for step in range(max_steps):
        active = [c for c in cars if c["finish"] is None and c["dnf"] is None]
        if not active:
            break  # everybody finished or retired
        if step % 200 == 0:
            lead = max(c["env"].progress for c in cars) / race_len
            ctx.progress(lead, f"simulating · {step * dt:.0f} s of the race")
        for c in cars:
            env = c["env"]
            if c in active:
                if "model" in c:
                    action, _ = c["model"].predict(c["obs"], deterministic=True)
                else:
                    action = c["pilot"].act(env.car, env.pos)
                c["obs"], _, _, _, info = env.step(action)
                if info["lap_completed"]:
                    c["laps"].append({"time": round(info["last_lap"], 3), "valid": bool(info["last_lap_valid"])})
                    if len(c["laps"]) >= p.laps:
                        c["finish"] = round(env.time, 3)
                c["off_time"] = c["off_time"] + dt if env.offtrack else 0.0
                c["slow"] = c["slow"] + dt if env.car.speed < 2.0 else 0.0
                if c["finish"] is None:
                    if env.offtrack and c["off_time"] >= OFFTRACK_DNF_AFTER:
                        c["dnf"] = f"off track for more than {OFFTRACK_DNF_AFTER:.0f} s"
                    elif c["slow"] >= STUCK_DNF_AFTER:
                        c["dnf"] = f"stood still for more than {STUCK_DNF_AFTER:.0f} s"
                    if c["dnf"]:
                        c["dnf_time"] = round(env.time, 3)
            # record for the replay (cars that finished / retired stand still until the end)
            stopped = c["dnf"] is not None and c not in active
            c["x"].append(round(env.car.x, 2))
            c["y"].append(round(env.car.y, 2))
            c["yaw"].append(round(env.car.yaw, 3))
            c["v"].append(0.0 if stopped else round(env.car.speed * 3.6, 1))
            c["p"].append(round(env.progress, 2))
            c["off"].append(1 if env.offtrack else 0)
    for c in cars:
        if c["finish"] is None and c["dnf"] is None:
            c["dnf"], c["dnf_time"] = "time limit", round(c["env"].time, 3)

    refs = ctx.shared.get("refs", {})
    replay = {
        "type": "race_replay", "track": p.track, "laps": p.laps, "grip": p.grip, "dt": dt, "steps": len(cars[0]["x"]),
        "autopilot_ref": refs.get("autopilot", {}).get(p.track),
        "autopilot_pro_ref": refs.get("autopilot_pro", {}).get(p.track),
        "cars": [{k: c[k] for k in ("id", "label", "color_key", "x", "y", "yaw", "v", "p", "off", "laps", "finish",
                                    "dnf", "dnf_time")} for c in cars],
    }
    weather = "dry" if p.grip >= 1 else "damp" if p.grip >= 0.85 else "wet"
    laps = "lap" if p.laps == 1 else "laps"
    name = track_info(p.track)["name"]
    return B.result(f"{name} · {p.laps} {laps}", [replay], f"{weather} · {len(cars)} drivers · grid start")
