"""Test laps - the same laps as the evaluation during training (standing start, deterministic).

drive_laps()    many laps at once, in lockstep: one batched network call per step for all of them (since v7 the
                evaluation drives every test track from several start points - one at a time would be slow).
record_lap()    one lap from the start line with its trajectory - the dashboard replays old model checkpoints with it.
autopilot_lap() the same lap driven by an autopilot - the reference time; train.py scores test laps as the gap to
                Autopilot Pro in %.
A lap = one full lap distance from the start point (racer/env counts laps by distance), so it can start anywhere.
"""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .autopilot import AutopilotPro
from .env import EnvConfig, RacingEnv, RewardConfig


def _end_reason(env: RacingEnv, finished: bool) -> str:
    # runs before 2026-12-04 stored it in Czech - see runlog.normalize_reason
    if finished:
        return "finished"
    if env.offtrack:
        return "went off track"
    if env.progress < -30:
        return "drove backwards"
    if env.stuck > env.cfg.stuck_time:
        return "stopped"
    return "time limit"


def drive_laps(base: EnvConfig, jobs: list[tuple[str, float]], model=None, pilot_cls=None,
               trajectory: bool = True) -> list[dict]:
    """Drive one standing-start lap for every job (track, start distance [m]), all at once.
    Driver: `model` (anything with predict(obs, deterministic=True), e.g. PPO - called once per step for all laps)
    or `pilot_cls` (an autopilot class). `base` gives the car / sensors / grip / off-track rule; the reward is
    irrelevant here (the default one is used, so no Pro profile is loaded). Results in the order of `jobs`."""
    envs, obs, pilots = [], [], []
    for track, s0 in jobs:
        cfg = replace(base, tracks=(track,), laps=1, random_start=False, reward=RewardConfig())
        env = RacingEnv(cfg)
        o, _ = env.reset(options={"track": track, "start_s": float(s0)})
        envs.append(env)
        obs.append(o)
        pilots.append(pilot_cls(env.track, cfg.car, grip=cfg.grip) if pilot_cls else None)
    traj = [{"x": [], "y": [], "v": [], "p": []} for _ in jobs]
    infos: list[dict] = [{} for _ in jobs]
    active = list(range(len(jobs)))
    while active:
        if model is not None:
            actions, _ = model.predict(np.stack([obs[i] for i in active]), deterministic=True)
        else:
            actions = [pilots[i].act(envs[i].car, envs[i].pos) for i in active]
        still = []
        for a, i in zip(actions, active):
            env = envs[i]
            obs[i], _, term, trunc, infos[i] = env.step(a)
            if trajectory:
                tr = traj[i]
                tr["x"].append(round(env.car.x, 1))
                tr["y"].append(round(env.car.y, 1))
                tr["v"].append(round(env.car.speed * 3.6))
                tr["p"].append(round(env.progress, 1))
            if not (term or trunc):
                still.append(i)
        active = still

    out = []
    for (track, s0), env, info, tr in zip(jobs, envs, infos, traj):
        finished = info.get("laps_done", 0) >= 1
        res = {
            "track": track, "start_s": round(float(s0), 1), "dt": env.cfg.dt,
            "finished": finished,
            "lap_time": round(info["last_lap"], 3) if finished else None,
            "progress": float(np.clip(env.progress / env.track.length, 0, 1)),
            "end_reason": _end_reason(env, finished),
        }
        if trajectory:
            res.update(tr)
            res["end"] = {"x": tr["x"][-1], "y": tr["y"][-1], "s": round(env.pos.s, 1)}
        out.append(res)
    return out


def record_lap(model, cfg: EnvConfig, track: str, start_s: float = 0.0) -> dict:
    """One lap from a standing start (default: the start line) with the trajectory + result."""
    return drive_laps(cfg, [(track, start_s)], model=model)[0]


def autopilot_lap(track: str, pilot_cls=AutopilotPro, grip: float = 1.0, start_s: float = 0.0) -> float | None:
    """Standing-start lap of an autopilot (default Autopilot Pro) -> lap time [s], None = did not finish.
    Off-track is not fatal here (grass) - the reference should always exist."""
    return autopilot_laps([(track, start_s)], pilot_cls, grip)[0]


def autopilot_laps(jobs: list[tuple[str, float]], pilot_cls=AutopilotPro, grip: float = 1.0) -> list[float | None]:
    """autopilot_lap for many (track, start distance) at once."""
    base = EnvConfig(grip=grip, offtrack="grass", max_time=600)
    return [r["lap_time"] for r in drive_laps(base, jobs, pilot_cls=pilot_cls, trajectory=False)]


def save_lap(path: Path, lap: dict, **meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**meta, **lap}, separators=(",", ":")))
