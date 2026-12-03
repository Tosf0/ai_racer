"""Analysis: training evolution - all test laps of one run at once (from the first attempts to best_model)."""
import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from .. import blocks as B
from ..jobs import TaskContext, task
from ..paths import MODELS
from ..services.models import load_model, run_config
from ..services.tracks import corner_at, corner_name
from racer import EnvConfig, available_tracks, load_track, record_lap, run_env_kwargs, save_lap
from racer.runlog import normalize_reason

CKPT_RE = re.compile(r"ppo_(\d+)_steps\.zip$")


class Params(BaseModel):
    run: str = Field(title="Run", json_schema_extra={"x-source": "runs"})
    track: str = Field("Spa", title="Track", json_schema_extra={"x-source": "tracks"})


def _cached_lap(cache: Path, model_path: Path, cfg: EnvConfig, track: str, **meta) -> dict:
    """Lap trajectory of a model from the cache, or the model drives it again (deterministic = as in training)."""
    if cache.exists() and cache.stat().st_mtime >= model_path.stat().st_mtime:
        return json.loads(cache.read_text())
    lap = record_lap(load_model(model_path), cfg, track)
    save_lap(cache, lap, **meta)
    return {**meta, **lap}


@task("evolution", kind="analysis", title="Training evolution",
      description="All test laps of one run on one track at once – where the cars used to go off "
                  "and how they got faster. Older runs without saved trajectories are re-driven from model checkpoints.",
      params=Params)
def evolution(p: Params, ctx: TaskContext) -> dict:
    d = MODELS / p.run
    if p.track not in available_tracks():
        raise ValueError(f"Unknown track: {p.track}")
    cfg_run = run_config(p.run)
    env_cfg = cfg_run.get("env", {})
    cfg = EnvConfig(tracks=(p.track,), laps=1, random_start=False, offtrack="terminate",
                    grip=env_cfg.get("grip", 1.0), **run_env_kwargs(env_cfg))
    traj = d / "eval_traj"
    gens = []
    eval_files = sorted(traj.glob(f"eval_*_{p.track}.json"))
    if eval_files:  # training saved the trajectory of every evaluation
        source = "eval"
        for i, f in enumerate(eval_files):
            gens.append(json.loads(f.read_text()))
            if i % 10 == 0:
                ctx.progress(0.8 * i / len(eval_files), "loading test laps")
    else:  # older run -> replay the saved checkpoints
        source = "checkpoint"
        ckpts = sorted((int(CKPT_RE.search(f.name).group(1)), f) for f in (d / "checkpoints").glob("ppo_*_steps.zip")
                       if CKPT_RE.search(f.name))
        for i, (steps, f) in enumerate(ckpts):
            ctx.progress(0.8 * i / max(1, len(ckpts)), f"driving checkpoint {i + 1}/{len(ckpts)}")
            gens.append(_cached_lap(traj / f"ckpt_{steps:010d}_{p.track}.json", f, cfg, p.track,
                                    step=steps, source="checkpoint"))
        if not gens:
            raise ValueError("The run has neither saved test laps nor model checkpoints.")
    for g in gens:
        g["kind"] = "gen"
    best_path = d / "best_model.zip"
    if best_path.exists():
        ctx.progress(0.85, "driving best_model")
        best = _cached_lap(traj / f"best_{p.track}.json", best_path, cfg, p.track, step=None, source="best")
        best["kind"] = "best"
        gens.append(best)

    # where the runs ended + slimming down for transfer
    stride = 2 if len(gens) > 30 else 1  # many generations -> every 2nd frame (the animation won't tell)
    length = load_track(p.track).length
    for g in gens:
        c = None if g["finished"] else corner_at(p.track, length, g["end"]["s"])
        g["corner"] = corner_name(c) if c else ("straight" if not g["finished"] else None)
        g["corner_n"] = c["n"] if c else None
        g["end_reason"] = normalize_reason(g.get("end_reason"))  # old runs stored it in Czech
        for k in ("x", "y", "v"):
            g[k] = g[k][::stride]
        g.pop("p", None)
        g.pop("dt", None)

    runs_gens = [g for g in gens if g["kind"] == "gen"]
    fin = [g for g in runs_gens if g["finished"]]
    fastest = min(fin, key=lambda g: g["lap_time"]) if fin else None
    first = fin[0] if fin else None
    ref = ctx.shared.get("refs", {}).get("autopilot", {}).get(p.track)
    crash: dict[str, int] = {}
    for g in runs_gens:
        if not g["finished"]:
            crash[g["corner"]] = crash.get(g["corner"], 0) + 1

    blocks = [
        B.metrics([
            B.metric("Finished the lap", f"{len(fin)} / {len(runs_gens)}"),
            B.metric("Fastest lap", fastest["lap_time"] if fastest else None, "lap",
                     f"after {fastest['step'] / 1e6:.2f} M steps" if fastest else None),
            B.metric("First finish", first["step"] if first else None, "steps", None if first else "not yet"),
            B.metric("Improvement since 1st finish", round(fastest["lap_time"] - first["lap_time"], 3) if fastest else None, "delta"),
            B.metric("Autopilot", ref, "lap"),
        ]),
        {"type": "lap_replay", "run": p.run, "track": p.track, "source": source, "dt": cfg.dt * stride,
         "total_steps": cfg_run.get("training", {}).get("total_steps"), "autopilot_ref": ref, "generations": gens},
        B.bar_list("Where the runs ended", [{"label": k, "value": v} for k, v in
                                          sorted(crash.items(), key=lambda kv: -kv[1])],
                   empty="All generations reached the finish."),
    ]
    src = "test laps from training" if source == "eval" else "saved model checkpoints"
    return B.result(f"Training evolution – {p.run}", blocks,
                    f"{len(runs_gens)} generations ({src}) + best model · all start at the same time")
