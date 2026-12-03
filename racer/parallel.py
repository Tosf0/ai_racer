"""Parallel simulations for training with light processes (see vec_worker.py).

This module imports stable_baselines3 -> only the main process uses it (train.py imports it
inside main()). Simulation processes load only racer.vec_worker.
"""
import multiprocessing as mp
import os
from functools import partial

from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnv

from .env import EnvConfig
from .vec_worker import make_env, worker


THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


class LightSubprocVecEnv(SubprocVecEnv):
    """SB3's SubprocVecEnv, except that simulation processes run our light `worker` instead of the SB3 one."""

    def __init__(self, env_fns, start_method: str = "spawn"):
        self.waiting = False
        self.closed = False
        ctx = mp.get_context(start_method)
        n = len(env_fns)
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(n)])
        self.processes = []
        # The simulation works with small arrays -> 1 NumPy thread is enough. Otherwise the default OpenBLAS
        # reserves ~0.5 GB of memory for threads in every process (and the threads would compete with other processes).
        saved = {k: os.environ.get(k) for k in THREAD_VARS}
        os.environ.update({k: "1" for k in THREAD_VARS})
        try:
            for work_remote, remote, env_fn in zip(self.work_remotes, self.remotes, env_fns):
                p = ctx.Process(target=worker, args=(work_remote, remote, env_fn), daemon=True)
                p.start()
                self.processes.append(p)
                work_remote.close()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.remotes[0].send(("get_spaces", None))
        observation_space, action_space = self.remotes[0].recv()
        VecEnv.__init__(self, n, observation_space, action_space)  # skip SubprocVecEnv.__init__


def make_parallel_env(config: EnvConfig, n_envs: int, seed: int = 0) -> LightSubprocVecEnv:
    vec = LightSubprocVecEnv([partial(make_env, config, seed + i) for i in range(n_envs)])
    vec.seed(seed)
    return vec
