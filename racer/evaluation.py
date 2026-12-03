"""Záznam testovacího kola - stejné kolo jako vyhodnocení při tréninku (start z roštu, deterministicky).

Používá ho train.py (ukládá trasu každého vyhodnocení) i dashboard (přehrává staré zálohy modelů).
"""
import json
from pathlib import Path

import numpy as np

from .env import EnvConfig, RacingEnv


def record_lap(model, cfg: EnvConfig, track: str) -> dict:
    """Odjede jedno kolo z místa a vrátí trasu + výsledek.
    `model` stačí cokoli s metodou predict(obs, deterministic=True) (např. PPO)."""
    env = RacingEnv(cfg)
    obs, _ = env.reset(options={"track": track, "start_s": 0.0})
    xs, ys, vs, ps = [], [], [], []
    done, term, trunc, info = False, False, False, {}
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(action)
        xs.append(round(env.car.x, 1))
        ys.append(round(env.car.y, 1))
        vs.append(round(env.car.speed * 3.6))
        ps.append(round(env.progress, 1))
        done = term or trunc
    finished = info["laps_done"] >= 1
    if finished:
        reason = "cíl"
    elif env.offtrack:
        reason = "vyjel z trati"
    elif env.progress < -30:
        reason = "jel pozpátku"
    elif env.stuck > cfg.stuck_time:
        reason = "zastavil"
    else:
        reason = "časový limit"
    res = {
        "track": track, "dt": cfg.dt, "x": xs, "y": ys, "v": vs, "p": ps,
        "finished": finished,
        "lap_time": round(info["last_lap"], 3) if finished else None,
        "progress": float(np.clip(env.progress / env.track.length, 0, 1)),
        "end_reason": reason,
        "end": {"x": xs[-1], "y": ys[-1], "s": round(env.pos.s, 1)},
    }
    return res


def save_lap(path: Path, lap: dict, **meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**meta, **lap}, separators=(",", ":")))
