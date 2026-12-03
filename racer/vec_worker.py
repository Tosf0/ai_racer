"""Light simulation process for parallel training.

Why: a process with the default parallel simulation from Stable-Baselines3 loads all of PyTorch + SB3 (~0.5 GB RAM),
even though the simulation itself only needs NumPy (~70 MB). This module imports only NumPy, Gymnasium
and our environment - with 28 simulations that saves over 10 GB of RAM.

The message protocol is the same as SB3's SubprocVecEnv, so the main process uses their code unchanged
(viz racer/parallel.py). POZOR: sem nikdy neimportovat torch ani stable_baselines3.
"""
import time

import gymnasium as gym

from .env import EnvConfig, RacingEnv


class EpisodeStats(gym.Wrapper):
    """Replacement for SB3 Monitor: at the end of a run adds info["episode"] = {"r": reward, "l": length, "t": time}.
    SB3 computes the rollout/ep_rew_mean chart from it."""

    def __init__(self, env):
        super().__init__(env)
        self.t0 = time.time()
        self.ep_reward, self.ep_len = 0.0, 0

    def reset(self, **kwargs):
        self.ep_reward, self.ep_len = 0.0, 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.ep_reward += float(reward)
        self.ep_len += 1
        if terminated or truncated:
            info = dict(info)
            info["episode"] = {"r": round(self.ep_reward, 6), "l": self.ep_len, "t": round(time.time() - self.t0, 6)}
        return obs, reward, terminated, truncated, info


def make_env(config: EnvConfig, seed: int):
    """Create one environment (called inside the simulation process). Must be a module-level function (pickle)."""
    env = EpisodeStats(RacingEnv(config))
    env.action_space.seed(seed)
    return env


def _is_wrapped(env, wrapper_class) -> bool:
    while isinstance(env, gym.Wrapper):
        if isinstance(env, wrapper_class):
            return True
        env = env.env
    return False


def worker(remote, parent_remote, env_fn) -> None:
    """Loop of the simulation process - the same messages as SB3 SubprocVecEnv._worker."""
    parent_remote.close()
    env = env_fn()
    reset_info = {}
    while True:
        try:
            cmd, data = remote.recv()
            if cmd == "step":
                observation, reward, terminated, truncated, info = env.step(data)
                done = terminated or truncated
                info["TimeLimit.truncated"] = truncated and not terminated
                if done:
                    info["terminal_observation"] = observation
                    observation, reset_info = env.reset()
                remote.send((observation, reward, done, info, reset_info))
            elif cmd == "reset":
                maybe_options = {"options": data[1]} if data[1] else {}
                observation, reset_info = env.reset(seed=data[0], **maybe_options)
                remote.send((observation, reset_info))
            elif cmd == "render":
                remote.send(env.render())
            elif cmd == "close":
                env.close()
                remote.close()
                break
            elif cmd == "get_spaces":
                remote.send((env.observation_space, env.action_space))
            elif cmd == "env_method":
                method = env.get_wrapper_attr(data[0])
                remote.send(method(*data[1], **data[2]))
            elif cmd == "get_attr":
                remote.send(env.get_wrapper_attr(data))
            elif cmd == "has_attr":
                try:
                    env.get_wrapper_attr(data)
                    remote.send(True)
                except AttributeError:
                    remote.send(False)
            elif cmd == "set_attr":
                remote.send(setattr(env, data[0], data[1]))
            elif cmd == "is_wrapped":
                remote.send(_is_wrapped(env, data))
            else:
                raise NotImplementedError(f"`{cmd}` is not implemented in the simulation process")
        except (EOFError, KeyboardInterrupt):
            break
