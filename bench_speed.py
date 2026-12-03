"""Změří rychlost tréninku (kroků/s) pro různé kombinace: CPU/GPU, vlákna sítě, počet simulací.

    .venv\\Scripts\\python.exe bench_speed.py

Používá nastavení z train.py, mění jen DEVICE, TORCH_THREADS a N_ENVS.
Během měření nic jiného náročného nespouštěj.
"""
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from racer.parallel import make_parallel_env

import train as cfg
from racer import RacingEnv

CONFIGS = [  # (zařízení, vlákna sítě, simulací, simulace v samostatných procesech?)
    ("cpu", 4, 14, True),
    ("cpu", 8, 14, True),
    ("cpu", 12, 14, True),
    ("cpu", 8, 8, True),
    ("cuda", 2, 14, True),
    ("cpu", 8, 20, True),
    ("cpu", 8, 28, True),
    ("cpu", 8, 14, False),
    ("cpu", 8, 28, False),
]
MEASURED_ROLLOUTS = 3


def bench(device: str, threads: int, n_envs: int, subproc: bool) -> float:
    torch.set_num_threads(threads)
    env_cfg = cfg.env_config(cfg.CORNER_MARKERS, cfg.resolve_tracks(cfg.TRACKS))
    if subproc:  # stejné lehké procesy jako při tréninku
        env = make_parallel_env(env_cfg, n_envs, seed=0)
    else:
        env = make_vec_env(RacingEnv, n_envs=n_envs, seed=0, vec_env_cls=DummyVecEnv, env_kwargs={"config": env_cfg})
    env = VecNormalize(env, norm_obs=False, norm_reward=True)
    model = PPO("MlpPolicy", env, n_steps=cfg.N_STEPS, batch_size=cfg.BATCH_SIZE, n_epochs=cfg.N_EPOCHS,
                policy_kwargs=dict(net_arch=dict(pi=cfg.NET_ARCH, vf=cfg.NET_ARCH)), device=device, verbose=0)
    per_rollout = cfg.N_STEPS * n_envs
    model.learn(per_rollout)  # zahřátí
    t = time.perf_counter()
    model.learn(per_rollout * MEASURED_ROLLOUTS, reset_num_timesteps=False)
    fps = per_rollout * MEASURED_ROLLOUTS / (time.perf_counter() - t)
    env.close()
    return fps


if __name__ == "__main__":
    results = []
    for device, threads, n_envs, subproc in CONFIGS:
        fps = bench(device, threads, n_envs, subproc)
        label = f"{device:4s} {threads:2d} vláken, {n_envs:2d} simulací {'(procesy)' if subproc else '(v hlavním)'}"
        results.append((label, fps))
        print(f"{label}: {fps:6.0f} kroků/s", flush=True)
    base = results[0][1]
    print("\nPořadí:")
    for label, fps in sorted(results, key=lambda r: -r[1]):
        print(f"  {label}: {fps:6.0f} kroků/s ({fps / base:.2f}x)  -> 20 mil. kroků za {20e6 / fps / 60:.0f} min")
