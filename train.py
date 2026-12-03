"""Trénink AI řidiče (PPO, Stable-Baselines3) na vlastním prostředí.

    .venv\\Scripts\\python.exe train.py
    .venv\\Scripts\\python.exe train.py --name bez_tabuli --no-markers   # jednorázové přepsání

Záznam běhu (models/<název>/):
  events.jsonl   všechny události tréninku, strojově čitelné - čte ho dashboard (formát: racer/runlog.py)
  train.log      totéž pro člověka (výpis konzole bez ukazatele průběhu)
Dashboard (průběh, analýzy, závody):  .venv\\Scripts\\python.exe -m backend
Průběh:  .venv\\Scripts\\tensorboard.exe --logdir logs   (grafy eval/<trať>_lap_time, eval/<trať>_progress)
Jízda:   .venv\\Scripts\\python.exe watch.py models\\<název>\\best_model.zip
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

from racer import EnvConfig, RewardConfig, available_tracks, record_lap, save_lap
from racer.runlog import RunLog, env_info, eval_score, format_eval, make_metrics_writer

# POZOR: torch a stable_baselines3 se importují až uvnitř funkcí. Na Windows každý proces simulace
# při startu znovu načte tenhle soubor - kdyby importoval PyTorch, vzal by si každý ~0,5 GB RAM navíc.

# =====================================================================
#  NASTAVENÍ - uprav před spuštěním
# =====================================================================

# --- Trénink ---
RUN_NAME = "ppo_tabule"         # název běhu -> models/<název>, logs/<název>_N
TOTAL_STEPS = 20_000_000        # celkový počet kroků (1 krok = 0,05 s jízdy; 20 mil. ≈ 280 hodin jízdy, ~30 min)
EVAL_EVERY = 250_000            # po kolika krocích změřit čas kola na každé trati
CHECKPOINT_EVERY = 2_000_000    # po kolika krocích uložit zálohu

# --- Tratě ---
TRACKS = ("Spa", "Monza")       # na kterých tratích se trénuje (náhodně se střídají)
                                # "all" = všechny tratě ze složky tracks/ kromě RACE_ONLY_TRACKS (23 tratí)
RACE_ONLY_TRACKS = ("RedBullRing", "Silverstone")  # na těch se NIKDY netrénuje - jen závody a test
EVAL_TRACKS = ("Spa", "Monza")  # testovací kolo každých EVAL_EVERY kroků -> podle nich se vybírá best_model
EVAL_RACE_ONLY = True           # testovací kolo i na RACE_ONLY_TRACKS - jen pro informaci (neovlivní trénink
                                # ani best_model) -> je vidět, jestli AI umí jezdit i na neznámé trati

# --- Prostředí (co se auto učí) ---
CORNER_MARKERS = True          # brzdné tabule - informace o dalších zatáčkách (False = jen paprsky)
GRIP = 1.0                      # přilnavost trati (1 = sucho, 0.7 = mokro)
RANDOM_START = True             # start na náhodném místě trati -> auto zkouší všechny zatáčky stejně často
OFFTRACK = "terminate"          # vyjetí z trati ukončí jízdu (pro trénink lepší než "grass")

# --- Odměna ---
REWARD_PER_METER = 0.01         # + za každý metr ujetý po trati
REWARD_PER_SECOND = 0.1         # - za každou sekundu (poměr k per_meter = rychlost, pod kterou je jízda ztrátová)
REWARD_CRASH = 20.0             # - za vyjetí z trati
REWARD_STUCK = 20.0             # - za zastavení (auto stojí > 5 s) - jinak se vyplatí zastavit před zatáčkou

# --- Prostředky ---
N_ENVS = 28                     # paralelních simulací (každá = 1 lehký proces, ~70 MB RAM -> 28 ≈ 2 GB).
                                # Simulace je levná - brzdí režie volání sítě, a ta se s víc simulacemi
                                # rozloží (změřeno bench_speed.py: 8 -> 7 800, 14 -> 9 800, 28 -> 11 500 kroků/s)
DEVICE = "cpu"                  # změřeno: GPU není rychlejší (malá síť, data se musí přenášet)
TORCH_THREADS = 8               # vláken pro výpočet sítě (změřeno: 8 nejlepší, 12 už pomalejší)
PRIORITY = "normal"             # "normal", "below_normal" nebo "idle"
CPU_CORES = None                # None = všechna vlákna, číslo = omezit

# --- Parametry učení (PPO) ---
LEARNING_RATE = 3e-4            # rychlost učení (lineárně klesá k nule)
N_STEPS = 512                   # kroků na simulaci před každým učením (dávka = N_STEPS * N_ENVS = 14 336)
BATCH_SIZE = 2048               # minidávka (dávka by měla být jejím násobkem)
N_EPOCHS = 10                   # kolikrát se na každé dávce učí
GAMMA = 0.99                    # dohled do budoucnosti: ~1/(1-0.99) = 100 kroků = 5 s jízdy
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2                # max. změna chování v jednom kroku učení
ENT_COEF = 0.0                  # bonus za zkoušení nového
NET_ARCH = [256, 256]           # skryté vrstvy neuronové sítě

# =====================================================================

PRIORITY_CLASSES = {"normal": psutil.NORMAL_PRIORITY_CLASS,
                    "below_normal": psutil.BELOW_NORMAL_PRIORITY_CLASS,
                    "idle": psutil.IDLE_PRIORITY_CLASS}


def resolve_tracks(spec) -> tuple[str, ...]:
    """TRACKS / --tracks -> seznam tratí pro trénink. Tratě jen pro závody se nikdy nepoužijí."""
    if spec == "all":
        return tuple(t for t in available_tracks() if t not in RACE_ONLY_TRACKS)
    tracks = tuple(spec.split(",")) if isinstance(spec, str) else tuple(spec)
    unknown = [t for t in tracks if t not in available_tracks()]
    if unknown:
        raise SystemExit(f"Neznámé tratě: {unknown}. Dostupné: {available_tracks()}")
    forbidden = [t for t in tracks if t in RACE_ONLY_TRACKS]
    if forbidden:
        raise SystemExit(f"Tratě {forbidden} jsou jen pro závody (RACE_ONLY_TRACKS) - na nich se netrénuje.")
    return tracks


def env_config(markers: bool, train_tracks: tuple[str, ...] = (), eval_track: str | None = None) -> EnvConfig:
    return EnvConfig(
        tracks=(eval_track,) if eval_track else train_tracks,
        corner_markers=markers,
        grip=GRIP,
        random_start=RANDOM_START if eval_track is None else False,
        offtrack=OFFTRACK,
        reward=RewardConfig(per_meter=REWARD_PER_METER, per_second=REWARD_PER_SECOND,
                            crash=REWARD_CRASH, stuck=REWARD_STUCK),
    )


SAVE_EVAL_TRACES = True  # ukládat trasu každého testovacího kola (models/<běh>/eval_traj/, ~40 kB/kolo)
                         # -> dashboard (záložka Vývoj) pak ukáže všechna testovací kola jako animaci


log = logging.getLogger("train")


def drive_lap(model, cfg: EnvConfig, track: str, save_to: Path | None = None, step: int = 0) -> dict:
    """Jedno kolo z místa (start z roštu), deterministicky. Vrací výsledek pro událost "eval"."""
    lap = record_lap(model, cfg, track)
    traj = None
    if save_to is not None:
        traj = save_to / f"eval_{step:010d}_{track}.json"
        save_lap(traj, lap, step=step, source="eval")
        traj = traj.relative_to(save_to.parent).as_posix()  # cesta relativně ke složce běhu
    return {"finished": lap["finished"], "lap_time": lap["lap_time"], "progress": round(lap["progress"], 4),
            "reason": lap["end_reason"], "traj": traj}


def make_lap_time_eval(every: int, markers: bool, out_dir: Path, run_log: RunLog, eval_tracks, heldout_tracks=()):
    """Callback: každých `every` kroků odjede kolo na každé testovací trati a uloží nejlepší model.
    (Třída se vytváří až tady, ať tenhle soubor na začátku neimportuje stable_baselines3.)"""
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
                r = drive_lap(self.model, env_config(self.markers, eval_track=t), t,
                              save_to=self.out_dir / "eval_traj" if SAVE_EVAL_TRACES else None,
                              step=self.num_timesteps)
                r["heldout"] = t in self.heldout  # netrénovaná trať - jen pro informaci, neovlivní best_model
                tracks[t] = r
                self.logger.record(f"eval/{t}_progress", r["progress"])  # TensorBoard
                if r["finished"]:
                    self.logger.record(f"eval/{t}_lap_time", r["lap_time"])
            # Výběr best_model: 1) víc dokončených tratí, 2) menší součet časů na dokončených tratích,
            # 3) až pak dál dojeté nedokončené tratě (viz eval_score).
            score = eval_score(tracks)
            best = score > self.best
            if best:
                self.best = score
                self.model.save(self.out_dir / "best_model")
            run_log.write("eval", step=self.num_timesteps, best=best, tracks=tracks)
            log.info(f"[{self.num_timesteps / 1e6:5.2f} M] {format_eval(tracks)}{'   <- nejlepší' if best else ''}")
            return True

    return LapTimeEval()


def make_checkpoint_callback(every: int, n_envs: int, out_dir: Path, run_log: RunLog):
    """Záloha modelu každých `every` kroků + událost "checkpoint"."""
    from stable_baselines3.common.callbacks import CheckpointCallback

    class LoggedCheckpoint(CheckpointCallback):
        def _on_step(self) -> bool:
            if self.n_calls % self.save_freq == 0:
                super()._on_step()
                path = Path(self._checkpoint_path(extension="zip"))
                run_log.write("checkpoint", step=self.num_timesteps, path=path.relative_to(out_dir).as_posix())
            return True

    return LoggedCheckpoint(max(every // n_envs, 1), str(out_dir / "checkpoints"), name_prefix="ppo")


def build_config(args, markers: bool, train_tracks, heldout) -> dict:
    """Celé nastavení běhu v jednom slovníku -> událost run_started. Z něj jde běh kdykoli zopakovat
    (a v budoucnu ho tak může spouštět i dashboard)."""
    return {
        "run": args.name,
        "training": {"total_steps": args.steps, "n_envs": args.envs, "eval_every": args.eval_every,
                     "checkpoint_every": CHECKPOINT_EVERY, "save_eval_traces": SAVE_EVAL_TRACES},
        "tracks": {"train": list(train_tracks), "eval": list(EVAL_TRACKS), "heldout": list(heldout),
                   "race_only": list(RACE_ONLY_TRACKS)},
        "env": {"corner_markers": markers, "grip": GRIP, "random_start": RANDOM_START, "offtrack": OFFTRACK},
        "reward": {"per_meter": REWARD_PER_METER, "per_second": REWARD_PER_SECOND,
                   "crash": REWARD_CRASH, "stuck": REWARD_STUCK},
        "ppo": {"learning_rate": LEARNING_RATE, "lr_schedule": "linear", "n_steps": N_STEPS,
                "batch_size": BATCH_SIZE, "n_epochs": N_EPOCHS, "gamma": GAMMA, "gae_lambda": GAE_LAMBDA,
                "clip_range": CLIP_RANGE, "ent_coef": ENT_COEF, "net_arch": NET_ARCH},
        "resources": {"device": DEVICE, "torch_threads": TORCH_THREADS, "priority": PRIORITY,
                      "cpu_cores": CPU_CORES},
    }


def prepare_run_dir(out: Path, overwrite: bool):
    """Stejný název běhu dvakrát by smíchal dva tréninky v jednom záznamu -> buď jiný název,
    nebo --overwrite (starý běh se přesune do models/_archive/, nic se nemaže)."""
    if (out / "events.jsonl").exists() or (out / "run_info.json").exists():
        if not overwrite:
            raise SystemExit(f"Běh '{out.name}' už existuje. Zvol jiný --name, nebo přidej --overwrite "
                             f"(starý běh se přesune do models/_archive/).")
        archive = out.parent / "_archive" / f"{out.name}_{datetime.now():%Y%m%d-%H%M%S}"
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(out), str(archive))
        print(f"Starý běh přesunut do {archive}")
    out.mkdir(parents=True, exist_ok=True)


def setup_text_log(out: Path):
    """Výpis do konzole + do models/<běh>/train.log (UTF-8, s časem, bez ukazatele průběhu)."""
    log.setLevel(logging.INFO)
    log.handlers.clear()
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(message)s"))
    file = logging.FileHandler(out / "train.log", encoding="utf-8")
    file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"))
    log.addHandler(console)
    log.addHandler(file)


def apply_resource_limits():
    n_cpu = psutil.cpu_count()
    cores = list(range(n_cpu - CPU_CORES, n_cpu)) if CPU_CORES else None
    me = psutil.Process()
    for p in [me, *me.children(recursive=True)]:
        try:
            p.nice(PRIORITY_CLASSES[PRIORITY])
            if cores:
                p.cpu_affinity(cores)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


def main():
    for stream in (sys.stdout, sys.stderr):  # čeština i při přesměrování výstupu do souboru
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=TOTAL_STEPS)
    ap.add_argument("--name", default=RUN_NAME)
    ap.add_argument("--envs", type=int, default=N_ENVS)
    ap.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    ap.add_argument("--no-markers", action="store_true", help="vypnout brzdné tabule")
    ap.add_argument("--tracks", default=None, help='tratě pro trénink: "all" nebo seznam, např. "Spa,Monza"')
    ap.add_argument("--overwrite", action="store_true", help="běh se stejným názvem přesunout do models/_archive/")
    args = ap.parse_args()
    markers = CORNER_MARKERS and not args.no_markers
    train_tracks = resolve_tracks(args.tracks if args.tracks else TRACKS)
    heldout = tuple(t for t in RACE_ONLY_TRACKS if t in available_tracks()) if EVAL_RACE_ONLY else ()

    out = Path("models") / args.name
    prepare_run_dir(out, args.overwrite)
    setup_text_log(out)
    run_log = RunLog(out)

    # těžké knihovny až tady (jen hlavní proces, ne procesy simulací)
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.utils import configure_logger
    from stable_baselines3.common.vec_env import VecNormalize

    from racer.parallel import make_parallel_env

    torch.set_num_threads(TORCH_THREADS)
    config = build_config(args, markers, train_tracks, heldout)

    # logger stable_baselines3: TensorBoard (logs/<název>_N) + události "metrics" do events.jsonl
    sb3_logger = configure_logger(0, "logs", args.name, reset_num_timesteps=True)
    sb3_logger.output_formats.append(make_metrics_writer(run_log))
    run_log.write("run_started", run=args.name, config=config, env=env_info(), pid=os.getpid(),
                  tb_dir=Path(sb3_logger.get_dir()).as_posix())

    steps_txt = f"{args.steps:,}".replace(",", " ")
    log.info(f"Trénink '{args.name}': {steps_txt} kroků, {args.envs} simulací, tabule {'ZAP' if markers else 'VYP'}")
    log.info(f"  trénink na {len(train_tracks)} tratích: {', '.join(train_tracks)}")
    log.info(f"  testovací kola: {', '.join(EVAL_TRACKS)}"
             + (f" + netrénované (*): {', '.join(heldout)}" if heldout else ""))

    t0 = time.time()
    status, error, model = "done", None, None
    try:
        env = make_parallel_env(env_config(markers, train_tracks), args.envs, seed=0)  # lehké procesy simulací
        env = VecNormalize(env, norm_obs=False, norm_reward=True)  # pozorování už jsou v rozsahu ~0..1
        apply_resource_limits()

        model = PPO(
            "MlpPolicy", env,
            learning_rate=lambda progress_remaining: progress_remaining * LEARNING_RATE,
            n_steps=N_STEPS, batch_size=BATCH_SIZE, n_epochs=N_EPOCHS,
            gamma=GAMMA, gae_lambda=GAE_LAMBDA, clip_range=CLIP_RANGE, ent_coef=ENT_COEF,
            policy_kwargs=dict(net_arch=dict(pi=NET_ARCH, vf=NET_ARCH)),
            device=DEVICE, verbose=0,
        )
        model.set_logger(sb3_logger)
        callbacks = [
            make_lap_time_eval(args.eval_every, markers, out, run_log, EVAL_TRACKS, heldout),
            make_checkpoint_callback(CHECKPOINT_EVERY, args.envs, out, run_log),
        ]
        model.learn(args.steps, callback=callbacks, tb_log_name=args.name, progress_bar=True)
    except KeyboardInterrupt:
        status = "interrupted"
        log.info("Přerušeno - ukládám aktuální model.")
    except Exception:
        status, error = "error", traceback.format_exc()
        log.error(f"Trénink spadl:\n{error}")
    finally:
        if model is not None and status != "error":
            model.save(out / "final_model")
        run_log.write("run_finished", status=status, step=int(model.num_timesteps) if model else 0,
                      elapsed_s=round(time.time() - t0, 1), error=error,
                      models=[m for m in ("best_model", "final_model") if (out / f"{m}.zip").exists()])
        run_log.close()
    if status == "error":
        sys.exit(1)
    log.info(f"Hotovo. Modely: {out.resolve()}")


if __name__ == "__main__":  # nutné na Windows kvůli SubprocVecEnv
    main()
