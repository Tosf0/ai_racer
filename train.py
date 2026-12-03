"""Training of the AI driver (PPO, Stable-Baselines3) in our own environment.

    .venv\\Scripts\\python.exe train.py
    .venv\\Scripts\\python.exe train.py --name no_boards --no-markers   # one-off override

Run record (models/<name>/):
  events.jsonl   all training events, machine-readable - read by the dashboard (format: racer/runlog.py)
  train.log      the same for humans (console output without the progress bar)
Dashboard (progress, analyses, races):  .venv\\Scripts\\python.exe -m backend
Progress:  .venv\\Scripts\\tensorboard.exe --logdir logs   (charts eval/<track>_lap_time, eval/<track>_progress)
Driving:   .venv\\Scripts\\python.exe watch.py models\\<name>\\best_model.zip
"""
import argparse
import logging
import os
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil

from racer import CarParams, EnvConfig, RewardConfig, available_tracks, record_lap, save_lap
from racer.machine import load_resources, machine_summary
from racer.runlog import RunLog, env_info, eval_score, format_eval, make_metrics_writer

# NOTE: torch and stable_baselines3 are imported only inside functions. On Windows every simulation process
# loads this file again at start - if it imported PyTorch, each one would take ~0.5 GB of extra RAM.

# =====================================================================
#  SETTINGS - edit before running
# =====================================================================

# --- Training ---
RUN_NAME = "ppo_boards"         # run name -> models/<name>, logs/<name>_N
TOTAL_STEPS = 20_000_000        # total steps (1 step = 0.05 s of driving; 20 M ≈ 280 hours of driving, ~30 min)
EVAL_EVERY = 250_000            # how often (in steps) to time a lap on every track
CHECKPOINT_EVERY = 2_000_000    # how often (in steps) to save a checkpoint

# --- Tracks ---
TRACKS = ("Spa", "Monza")       # tracks to train on (alternating at random)
                                # "all" = all tracks in the tracks/ folder except RACE_ONLY_TRACKS (23 tracks)
RACE_ONLY_TRACKS = ("RedBullRing", "Silverstone")  # NEVER trained on - only races and tests
EVAL_TRACKS = ("Spa", "Monza")  # test lap every EVAL_EVERY steps -> best_model is picked by these
EVAL_RACE_ONLY = True           # test lap on RACE_ONLY_TRACKS too - for information only (affects neither training
                                # nor best_model) -> shows whether the AI can drive an unknown track

# --- Environment (what the car learns) ---
CORNER_MARKERS = True          # braking boards - information about the next corners (False = rays only)
GRIP = 1.0                      # track grip (1 = dry, 0.7 = wet)
STEER_MODE = "grip"             # "grip" = the steering range shrinks with speed according to grip (full lock
                                # = 1.5x what the tyres can hold); "fixed" = always ±18° (runs up to v2)
RANDOM_START = True             # start at a random point of the track -> the car tries all corners equally often
OFFTRACK = "terminate"          # leaving the track ends the run (better for training than "grass")

# --- Reward ---
REWARD_PER_METER = 0.01         # + for every metre driven along the track
REWARD_PER_SECOND = 0.1         # - for every second (ratio to per_meter = speed below which driving loses reward)
REWARD_CRASH = 20.0             # - for leaving the track
REWARD_STUCK = 20.0             # - for stopping (car stands > 5 s) - otherwise stopping before a corner pays off

# --- Resources (hardware) ---
# Set per computer in machine.toml (template: machine.example.toml, not in git).
# Without it they are estimated from the CPU - see racer/machine.py. bench_speed.py measures the best values.

# --- Learning parameters (PPO) ---
LEARNING_RATE = 3e-4            # learning rate (decays linearly to zero)
N_STEPS = 512                   # steps per simulation before every update (batch = N_STEPS * n_envs, 28 -> 14 336)
BATCH_SIZE = 2048               # minibatch (the batch should be a multiple of it)
N_EPOCHS = 10                   # how many times it learns on every batch
GAMMA = 0.99                    # look-ahead: ~1/(1-0.99) = 100 steps = 5 s of driving
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2                # max. change of behaviour in one learning step
ENT_COEF = 0.0                  # bonus for trying new things
NET_ARCH = [256, 256]           # hidden layers of the neural network

# =====================================================================

PRIORITY_CLASSES = {"normal": psutil.NORMAL_PRIORITY_CLASS,
                    "below_normal": psutil.BELOW_NORMAL_PRIORITY_CLASS,
                    "idle": psutil.IDLE_PRIORITY_CLASS}


def resolve_tracks(spec) -> tuple[str, ...]:
    """TRACKS / --tracks -> list of training tracks. Race-only tracks are never used."""
    if spec == "all":
        return tuple(t for t in available_tracks() if t not in RACE_ONLY_TRACKS)
    tracks = tuple(spec.split(",")) if isinstance(spec, str) else tuple(spec)
    unknown = [t for t in tracks if t not in available_tracks()]
    if unknown:
        raise SystemExit(f"Unknown tracks: {unknown}. Available: {available_tracks()}")
    forbidden = [t for t in tracks if t in RACE_ONLY_TRACKS]
    if forbidden:
        raise SystemExit(f"Tracks {forbidden} are race-only (RACE_ONLY_TRACKS) - no training on them.")
    return tracks


def env_config(markers: bool, train_tracks: tuple[str, ...] = (), eval_track: str | None = None,
               steer_mode: str = STEER_MODE) -> EnvConfig:
    return EnvConfig(
        tracks=(eval_track,) if eval_track else train_tracks,
        corner_markers=markers,
        car=CarParams(steer_mode=steer_mode),
        grip=GRIP,
        random_start=RANDOM_START if eval_track is None else False,
        offtrack=OFFTRACK,
        reward=RewardConfig(per_meter=REWARD_PER_METER, per_second=REWARD_PER_SECOND,
                            crash=REWARD_CRASH, stuck=REWARD_STUCK),
    )


SAVE_EVAL_TRACES = True  # save the trajectory of every test lap (models/<run>/eval_traj/, ~40 kB/lap)
                         # -> the dashboard (Training evolution) then shows all test laps as an animation


log = logging.getLogger("train")


def drive_lap(model, cfg: EnvConfig, track: str, save_to: Path | None = None, step: int = 0) -> dict:
    """One lap from a standing start (grid start), deterministic. Returns the result for the "eval" event."""
    lap = record_lap(model, cfg, track)
    traj = None
    if save_to is not None:
        traj = save_to / f"eval_{step:010d}_{track}.json"
        save_lap(traj, lap, step=step, source="eval")
        traj = traj.relative_to(save_to.parent).as_posix()  # path relative to the run folder
    return {"finished": lap["finished"], "lap_time": lap["lap_time"], "progress": round(lap["progress"], 4),
            "reason": lap["end_reason"], "traj": traj}


def make_lap_time_eval(every: int, markers: bool, steer_mode: str, out_dir: Path, run_log: RunLog, eval_tracks,
                       heldout_tracks=()):
    """Callback: every `every` steps drives a lap on every test track and saves the best model.
    (The class is created only here, so this file does not import stable_baselines3 at start.)"""
    from stable_baselines3.common.callbacks import BaseCallback

    class LapTimeEval(BaseCallback):
        def __init__(self):
            super().__init__()
            self.every, self.markers, self.out_dir = every, markers, out_dir
            self.eval_tracks, self.heldout = tuple(eval_tracks), tuple(heldout_tracks)
            self.next_eval = every
            self.best = (-1, -np.inf, -np.inf)

        def _on_step(self) -> bool:
            if self.num_timesteps < self.next_eval:
                return True
            self.next_eval += self.every
            tracks = {}
            for t in self.eval_tracks + self.heldout:
                r = drive_lap(self.model, env_config(self.markers, eval_track=t, steer_mode=steer_mode), t,
                              save_to=self.out_dir / "eval_traj" if SAVE_EVAL_TRACES else None,
                              step=self.num_timesteps)
                r["heldout"] = t in self.heldout  # untrained track - information only, doesn't affect best_model
                tracks[t] = r
                self.logger.record(f"eval/{t}_progress", r["progress"])  # TensorBoard
                if r["finished"]:
                    self.logger.record(f"eval/{t}_lap_time", r["lap_time"])
            # Picking best_model: 1) more tracks finished, 2) lower sum of times on the finished tracks,
            # 3) only then further progress on unfinished tracks (see eval_score).
            score = eval_score(tracks)
            best = score > self.best
            if best:
                self.best = score
                self.model.save(self.out_dir / "best_model")
            run_log.write("eval", step=self.num_timesteps, best=best, tracks=tracks)
            log.info(f"[{self.num_timesteps / 1e6:5.2f} M] {format_eval(tracks)}{'   <- best' if best else ''}")
            return True

    return LapTimeEval()


def make_checkpoint_callback(every: int, n_envs: int, out_dir: Path, run_log: RunLog):
    """Model checkpoint every `every` steps + a "checkpoint" event."""
    from stable_baselines3.common.callbacks import CheckpointCallback

    class LoggedCheckpoint(CheckpointCallback):
        def _on_step(self) -> bool:
            if self.n_calls % self.save_freq == 0:
                super()._on_step()
                path = Path(self._checkpoint_path(extension="zip"))
                run_log.write("checkpoint", step=self.num_timesteps, path=path.relative_to(out_dir).as_posix())
            return True

    return LoggedCheckpoint(max(every // n_envs, 1), str(out_dir / "checkpoints"), name_prefix="ppo")


def build_config(args, markers: bool, train_tracks, heldout, res: dict, res_source: str) -> dict:
    """All run settings in one dict -> the run_started event. The run can be repeated from it at any time
    (and in the future the dashboard can launch it this way)."""
    return {
        "run": args.name,
        "training": {"total_steps": args.steps, "n_envs": res["n_envs"], "eval_every": args.eval_every,
                     "checkpoint_every": CHECKPOINT_EVERY, "save_eval_traces": SAVE_EVAL_TRACES},
        "tracks": {"train": list(train_tracks), "eval": list(EVAL_TRACKS), "heldout": list(heldout),
                   "race_only": list(RACE_ONLY_TRACKS)},
        "env": {"corner_markers": markers, "steer_mode": args.steer_mode, "grip": GRIP,
                "random_start": RANDOM_START, "offtrack": OFFTRACK},
        "reward": {"per_meter": REWARD_PER_METER, "per_second": REWARD_PER_SECOND,
                   "crash": REWARD_CRASH, "stuck": REWARD_STUCK},
        "ppo": {"learning_rate": LEARNING_RATE, "lr_schedule": "linear", "n_steps": N_STEPS,
                "batch_size": BATCH_SIZE, "n_epochs": N_EPOCHS, "gamma": GAMMA, "gae_lambda": GAE_LAMBDA,
                "clip_range": CLIP_RANGE, "ent_coef": ENT_COEF, "net_arch": NET_ARCH},
        "resources": {"device": res["device"], "torch_threads": res["torch_threads"],
                      "priority": res["priority"], "cpu_cores": res["cpu_cores"], "source": res_source,
                      "machine": machine_summary()},
    }


def prepare_run_dir(out: Path, overwrite: bool):
    """The same run name twice would mix two trainings in one record -> either another name,
    or --overwrite (the old run is moved to models/_archive/, nothing is deleted)."""
    if (out / "events.jsonl").exists() or (out / "run_info.json").exists():
        if not overwrite:
            raise SystemExit(f"Run '{out.name}' already exists. Pick another --name, or add --overwrite "
                             f"(the old run is moved to models/_archive/).")
        archive = out.parent / "_archive" / f"{out.name}_{datetime.now():%Y%m%d-%H%M%S}"
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(out), str(archive))
        print(f"Old run moved to {archive}")
    out.mkdir(parents=True, exist_ok=True)


def setup_text_log(out: Path):
    """Output to the console + to models/<run>/train.log (UTF-8, with time, without the progress bar)."""
    log.setLevel(logging.INFO)
    log.handlers.clear()
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(message)s"))
    file = logging.FileHandler(out / "train.log", encoding="utf-8")
    file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"))
    log.addHandler(console)
    log.addHandler(file)


def apply_resource_limits(res: dict):
    n_cpu = psutil.cpu_count()
    cores = list(range(n_cpu - res["cpu_cores"], n_cpu)) if res["cpu_cores"] else None
    me = psutil.Process()
    for p in [me, *me.children(recursive=True)]:
        try:
            p.nice(PRIORITY_CLASSES[res["priority"]])
            if cores:
                p.cpu_affinity(cores)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


def main():
    for stream in (sys.stdout, sys.stderr):  # UTF-8 output even when redirected to a file
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=TOTAL_STEPS)
    ap.add_argument("--name", default=RUN_NAME)
    ap.add_argument("--envs", type=int, default=None, help="parallel simulations (overrides machine.toml)")
    ap.add_argument("--machine", default=None, help="hardware settings file (default machine.toml)")
    ap.add_argument("--steer-mode", choices=("grip", "fixed"), default=STEER_MODE)
    ap.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    ap.add_argument("--no-markers", action="store_true", help="turn off the braking boards")
    ap.add_argument("--tracks", default=None, help='training tracks: "all" or a list, e.g. "Spa,Monza"')
    ap.add_argument("--overwrite", action="store_true", help="move a run with the same name to models/_archive/")
    args = ap.parse_args()
    res, res_source = load_resources(args.machine)
    if args.envs:
        res["n_envs"], res_source = args.envs, f"{res_source} + --envs"
    markers = CORNER_MARKERS and not args.no_markers
    train_tracks = resolve_tracks(args.tracks if args.tracks else TRACKS)
    heldout = tuple(t for t in RACE_ONLY_TRACKS if t in available_tracks()) if EVAL_RACE_ONLY else ()

    out = Path("models") / args.name
    prepare_run_dir(out, args.overwrite)
    setup_text_log(out)
    run_log = RunLog(out)

    # heavy libraries only here (main process only, not the simulation processes)
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.utils import configure_logger
    from stable_baselines3.common.vec_env import VecNormalize

    from racer.parallel import make_parallel_env

    torch.set_num_threads(res["torch_threads"])
    config = build_config(args, markers, train_tracks, heldout, res, res_source)

    # stable_baselines3 logger: TensorBoard (logs/<name>_N) + "metrics" events into events.jsonl
    sb3_logger = configure_logger(0, "logs", args.name, reset_num_timesteps=True)
    sb3_logger.output_formats.append(make_metrics_writer(run_log))
    run_log.write("run_started", run=args.name, config=config, env=env_info(), pid=os.getpid(),
                  tb_dir=Path(sb3_logger.get_dir()).as_posix())

    steps_txt = f"{args.steps:,}".replace(",", " ")
    log.info(f"Training '{args.name}': {steps_txt} steps, boards {'ON' if markers else 'OFF'}, "
             f"steering {args.steer_mode}")
    log.info(f"  hardware ({res_source}): {res['n_envs']} simulations, {res['device']}, {res['torch_threads']} network "
             f"threads, priority {res['priority']}, CPU {res['cpu_cores'] or 'all'} | {machine_summary()}")
    log.info(f"  training on {len(train_tracks)} tracks: {', '.join(train_tracks)}")
    log.info(f"  test laps: {', '.join(EVAL_TRACKS)}"
             + (f" + untrained (*): {', '.join(heldout)}" if heldout else ""))

    t0 = time.time()
    status, error, model = "done", None, None
    try:
        env = make_parallel_env(env_config(markers, train_tracks, steer_mode=args.steer_mode), res["n_envs"], seed=0)  # light simulation processes
        env = VecNormalize(env, norm_obs=False, norm_reward=True)  # observations are already in the ~0..1 range
        apply_resource_limits(res)

        model = PPO(
            "MlpPolicy", env,
            learning_rate=lambda progress_remaining: progress_remaining * LEARNING_RATE,
            n_steps=N_STEPS, batch_size=BATCH_SIZE, n_epochs=N_EPOCHS,
            gamma=GAMMA, gae_lambda=GAE_LAMBDA, clip_range=CLIP_RANGE, ent_coef=ENT_COEF,
            policy_kwargs=dict(net_arch=dict(pi=NET_ARCH, vf=NET_ARCH)),
            device=res["device"], verbose=0,
        )
        model.set_logger(sb3_logger)
        callbacks = [
            make_lap_time_eval(args.eval_every, markers, args.steer_mode, out, run_log, EVAL_TRACKS, heldout),
            make_checkpoint_callback(CHECKPOINT_EVERY, res["n_envs"], out, run_log),
        ]
        model.learn(args.steps, callback=callbacks, tb_log_name=args.name, progress_bar=True)
    except KeyboardInterrupt:
        status = "interrupted"
        log.info("Interrupted - saving the current model.")
    except Exception:
        status, error = "error", traceback.format_exc()
        log.error(f"Training crashed:\n{error}")
    finally:
        if model is not None and status != "error":
            model.save(out / "final_model")
        run_log.write("run_finished", status=status, step=int(model.num_timesteps) if model else 0,
                      elapsed_s=round(time.time() - t0, 1), error=error,
                      models=[m for m in ("best_model", "final_model") if (out / f"{m}.zip").exists()])
        run_log.close()
    if status == "error":
        sys.exit(1)
    log.info(f"Done. Models: {out.resolve()}")


if __name__ == "__main__":  # required on Windows because of SubprocVecEnv
    main()
