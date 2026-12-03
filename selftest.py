"""Quick check that the environment works (run it after every bigger change of the physics / tracks).

    .venv\\Scripts\\python.exe selftest.py            # check + autopilot laps + speed
    .venv\\Scripts\\python.exe selftest.py --shot x.png  # also saves a screenshot
    .venv\\Scripts\\python.exe selftest.py --all-tracks  # the autopilot drives all tracks (after adding a new one)
"""
import argparse
import os
import time

import numpy as np

from racer import Autopilot, AutopilotPro, CarParams, EnvConfig, RacingEnv, available_tracks, estimate_lap_time


def autopilot_laps(track: str, laps: int = 2, grip: float = 1.0, pro: bool = False, steer_mode: str = "fixed"):
    cfg = EnvConfig(tracks=(track,), laps=laps, random_start=False, offtrack="grass", max_time=600, grip=grip,
                    car=CarParams(steer_mode=steer_mode))
    env = RacingEnv(cfg)
    env.reset(options={"track": track})
    pilot = (AutopilotPro if pro else Autopilot)(env.track, cfg.car, grip=grip)
    vmax, offtrack_steps, slide_steps, steps, lap_times = 0.0, 0, 0, 0, []
    done = False
    while not done:
        _, _, term, trunc, info = env.step(pilot.act(env.car, env.pos))
        vmax = max(vmax, info["speed_kmh"])
        offtrack_steps += info["offtrack"]
        slide_steps += env.car.grip_usage > 1.0
        steps += 1
        if info["lap_completed"]:
            lap_times.append(info["last_lap"])
        done = term or trunc
    est = pilot.line.lap_time() if pro else estimate_lap_time(env.track, cfg.car, grip=grip)
    print(f"  {'PRO ' if pro else '    '}{track:12s} grip {grip:.2f} {steer_mode:5s}: laps {', '.join(f'{t:.2f} s' for t in lap_times)}  "
          f"(theory {est:.2f} s), max {vmax:.0f} km/h, off track {offtrack_steps} steps, "
          f"sliding {100 * slide_steps / steps:.1f} % of the time")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot", help="save a screenshot to a file")
    ap.add_argument("--all-tracks", action="store_true", help="the autopilot drives all tracks (check of new tracks)")
    args = ap.parse_args()

    from stable_baselines3.common.env_checker import check_env
    for markers in (True, False):
        env = RacingEnv(EnvConfig(corner_markers=markers, car=CarParams(steer_mode="grip" if markers else "fixed")))
        check_env(env, warn=True)
        print(f"check_env (boards {'on' if markers else 'off'}): OK, observation of {env.observation_space.shape[0]} numbers")

    print("Autopilot (lap 1 = standing start, lap 2 = flying):")
    for t in (available_tracks() if args.all_tracks else ("Spa", "Monza")):
        autopilot_laps(t)
        autopilot_laps(t, pro=True)
    autopilot_laps("Spa", grip=0.7)
    autopilot_laps("Spa", grip=0.7, pro=True)
    print("Grip-based steering (steer_mode=grip) - the times should match the ones above:")
    for t, grip in (("Spa", 1.0), ("Monza", 1.0), ("Spa", 0.7)):
        autopilot_laps(t, grip=grip, steer_mode="grip")
        autopilot_laps(t, grip=grip, pro=True, steer_mode="grip")

    env = RacingEnv()
    env.reset(seed=0)
    n, t0 = 5000, time.perf_counter()
    for _ in range(n):
        _, _, term, trunc, _ = env.step(env.action_space.sample() * np.array([0.3, 1.0]) + np.array([0, 0.5]))
        if term or trunc:
            env.reset()
    print(f"Simulation speed: {n / (time.perf_counter() - t0):.0f} steps/s on 1 core")

    if args.shot:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame

        cfg = EnvConfig(tracks=("Spa",), random_start=False, offtrack="grass")
        env = RacingEnv(cfg, render_mode="rgb_array")
        env.reset(options={"track": "Spa", "start_s": 150, "start_speed": 60})  # before La Source
        pilot = Autopilot(env.track, cfg.car)
        env.step(pilot.act(env.car, env.pos))
        env.overlay_lines = ["Driver: AUTOPILOT (P)", "R restart  T track  M boards  +/- zoom  ESC"]
        frame = env.render()
        pygame.image.save(pygame.surfarray.make_surface(frame.transpose(1, 0, 2)), args.shot)
        print(f"Screenshot saved: {args.shot}")


if __name__ == "__main__":
    main()
