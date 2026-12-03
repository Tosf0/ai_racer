"""Závod: autopiloti a modely na jedné trati (auta jedou jako duchové - nesrazí se)."""
import numpy as np
from pydantic import BaseModel, Field

from .. import blocks as B
from ..jobs import TaskContext, task
from ..services.models import load_model, model_path, run_config
from ..services.references import BOTS
from racer import EnvConfig, RacingEnv, available_tracks, track_info

# Pravidla závodu
OFFTRACK_DNF_AFTER = 5.0      # s nepřetržitě mimo trať -> DNF; krátký výlet nevadí (kolo je jen neplatné)
STUCK_DNF_AFTER = 5.0         # s stání (< 2 m/s) -> DNF
TIME_LIMIT_PER_LAP = 300.0    # s na kolo, pak DNF (časový limit)

GRIP_OPTIONS = [{"value": 1.0, "label": "Sucho"}, {"value": 0.85, "label": "Vlhko"}, {"value": 0.7, "label": "Mokro"}]


class Params(BaseModel):
    track: str = Field("Spa", title="Trať", json_schema_extra={"x-source": "tracks"})
    laps: int = Field(1, ge=1, le=10, title="Počet kol")
    grip: float = Field(1.0, ge=0.3, le=1.5, title="Počasí", json_schema_extra={"x-options": GRIP_OPTIONS})
    entrants: list[str] = Field(min_length=1, title="Jezdci",
                                description='"autopilot", "autopilot_pro" nebo "<běh>/best_model" | "<běh>/final_model"',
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
    markers = run_config(run).get("env", {}).get("corner_markers", True)
    env = RacingEnv(EnvConfig(**base, corner_markers=markers))
    obs, _ = env.reset(options={"track": track, "start_s": 0.0})
    return {"id": e, "label": run + ("" if model == "best_model" else " (konečný)"), "color_key": run, "env": env,
            "model": load_model(path), "obs": obs}


@task("race", kind="race", title="Závod",
      description="Závod autopilotů a natrénovaných modelů. Závod se celý spočítá a frontend ho pak přehraje.",
      params=Params)
def race(p: Params, ctx: TaskContext) -> dict:
    if p.track not in available_tracks():
        raise ValueError(f"Neznámá trať: {p.track}")
    ctx.progress(0, "načítám modely")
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
            break  # všichni v cíli nebo odstoupili
        if step % 200 == 0:
            lead = max(c["env"].progress for c in cars) / race_len
            ctx.progress(lead, f"simuluji · {step * dt:.0f} s závodu")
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
                        c["dnf"] = f"mimo trať déle než {OFFTRACK_DNF_AFTER:.0f} s"
                    elif c["slow"] >= STUCK_DNF_AFTER:
                        c["dnf"] = f"stál déle než {STUCK_DNF_AFTER:.0f} s"
                    if c["dnf"]:
                        c["dnf_time"] = round(env.time, 3)
            # záznam pro přehrávání (auta v cíli / mimo závod stojí na místě až do konce)
            stopped = c["dnf"] is not None and c not in active
            c["x"].append(round(env.car.x, 2))
            c["y"].append(round(env.car.y, 2))
            c["yaw"].append(round(env.car.yaw, 3))
            c["v"].append(0.0 if stopped else round(env.car.speed * 3.6, 1))
            c["p"].append(round(env.progress, 2))
            c["off"].append(1 if env.offtrack else 0)
    for c in cars:
        if c["finish"] is None and c["dnf"] is None:
            c["dnf"], c["dnf_time"] = "časový limit", round(c["env"].time, 3)

    refs = ctx.shared.get("refs", {})
    replay = {
        "type": "race_replay", "track": p.track, "laps": p.laps, "grip": p.grip, "dt": dt, "steps": len(cars[0]["x"]),
        "autopilot_ref": refs.get("autopilot", {}).get(p.track),
        "autopilot_pro_ref": refs.get("autopilot_pro", {}).get(p.track),
        "cars": [{k: c[k] for k in ("id", "label", "color_key", "x", "y", "yaw", "v", "p", "off", "laps", "finish",
                                    "dnf", "dnf_time")} for c in cars],
    }
    weather = "sucho" if p.grip >= 1 else "vlhko" if p.grip >= 0.85 else "mokro"
    kol = "kolo" if p.laps == 1 else "kola" if p.laps < 5 else "kol"
    name = track_info(p.track)["name"]
    return B.result(f"{name} · {p.laps} {kol}", [replay], f"{weather} · {len(cars)} jezdců · start z roštu")
