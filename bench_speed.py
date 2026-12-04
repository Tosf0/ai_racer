"""Measures the training speed (steps/s) for different combinations: CPU/GPU, network threads, number of simulations.

    .venv\\Scripts\\python.exe bench_speed.py

Uses the settings from train.py, changes only the device, network threads and number of simulations. The variants
are derived from the CPU thread count; at the end it prints the fastest setting as the content of machine.toml.
Don't run anything else heavy during the measurement (not even training).
"""
import time

import psutil

import train as cfg
from racer import RacingEnv
from racer.machine import fit_n_envs

# torch / stable_baselines3 are imported only inside functions: simulation processes (spawn) re-import this file
# as __mp_main__, and importing torch (CUDA DLLs, GBs of memory) in every one of them exhausts the Windows paging file.


def make_configs() -> list[tuple[str, int, int]]:
    """(device, network threads, simulations) from the CPU thread count. On 16 threads 8 threads + 28 simulations won."""
    import torch

    n = psutil.cpu_count() or 4
    th = max(1, min(8, n // 2))
    out = [("cpu", t, round(n * 1.75)) for t in sorted({max(1, th // 2), th, min(n, th + 4)})]
    out += [("cpu", th, e) for e in sorted({n // 2, n, round(n * 2.5)}) if e >= 2]
    if torch.cuda.is_available():
        out.append(("cuda", 2, round(n * 1.75)))
    out = [(d, t, fit_n_envs(e)[0]) for d, t, e in out]  # not more simulations than the free memory allows
    return list(dict.fromkeys(out))


MEASURED_ROLLOUTS = 3


def bench(device: str, threads: int, n_envs: int, subproc: bool = True) -> float:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from racer.parallel import make_parallel_env

    torch.set_num_threads(threads)
    env_cfg = cfg.env_config(cfg.CORNER_MARKERS, cfg.resolve_tracks(cfg.TRACKS))
    if subproc:  # the same light processes as in training
        env = make_parallel_env(env_cfg, n_envs, seed=0)
    else:
        env = make_vec_env(RacingEnv, n_envs=n_envs, seed=0, vec_env_cls=DummyVecEnv, env_kwargs={"config": env_cfg})
    env = VecNormalize(env, norm_obs=False, norm_reward=True)
    model = PPO("MlpPolicy", env, n_steps=cfg.N_STEPS, batch_size=cfg.BATCH_SIZE, n_epochs=cfg.N_EPOCHS,
                policy_kwargs=dict(net_arch=dict(pi=cfg.NET_ARCH, vf=cfg.NET_ARCH)), device=device, verbose=0)
    per_rollout = cfg.N_STEPS * n_envs
    model.learn(per_rollout)  # warm-up
    t = time.perf_counter()
    model.learn(per_rollout * MEASURED_ROLLOUTS, reset_num_timesteps=False)
    fps = per_rollout * MEASURED_ROLLOUTS / (time.perf_counter() - t)
    env.close()
    return fps


if __name__ == "__main__":
    configs = make_configs()
    print(f"{psutil.cpu_count()} CPU threads, {len(configs)} variants:", flush=True)
    results = []
    for conf in configs:
        device, threads, n_envs = conf
        fps = bench(device, threads, n_envs)
        label = f"{device:4s} {threads:2d} threads, {n_envs:2d} simulations"
        results.append((label, fps, conf))
        print(f"{label}: {fps:6.0f} steps/s", flush=True)
    base = results[0][1]
    print("\nRanking:")
    for label, fps, _ in sorted(results, key=lambda r: -r[1]):
        print(f"  {label}: {fps:6.0f} steps/s ({fps / base:.2f}x)  -> 20 M steps in {20e6 / fps / 60:.0f} min")
    device, threads, n_envs = max(results, key=lambda r: r[1])[2]
    print("\nFastest setting -> machine.toml (template with descriptions: machine.example.toml):\n")
    print(f'[resources]\nn_envs = {n_envs}\ndevice = "{device}"\ntorch_threads = {threads}\n'
          f'priority = "normal"\ncpu_cores = 0')
