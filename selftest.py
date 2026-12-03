"""Rychlá kontrola, že prostředí funguje (spusť po každé větší změně fyziky / tratí).

    .venv\\Scripts\\python.exe selftest.py            # kontrola + kola autopilota + rychlost
    .venv\\Scripts\\python.exe selftest.py --shot x.png  # navíc uloží snímek obrazovky
    .venv\\Scripts\\python.exe selftest.py --all-tracks  # autopilot projede všechny tratě (po přidání nové)
"""
import argparse
import os
import time

import numpy as np

from racer import Autopilot, AutopilotPro, EnvConfig, RacingEnv, available_tracks, estimate_lap_time


def autopilot_laps(track: str, laps: int = 2, grip: float = 1.0, pro: bool = False):
    cfg = EnvConfig(tracks=(track,), laps=laps, random_start=False, offtrack="grass", max_time=600, grip=grip)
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
    print(f"  {'PRO ' if pro else '    '}{track:12s} grip {grip:.2f}: kola {', '.join(f'{t:.2f} s' for t in lap_times)}  "
          f"(teorie {est:.2f} s), max {vmax:.0f} km/h, mimo trať {offtrack_steps} kroků, "
          f"klouže {100 * slide_steps / steps:.1f} % času")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot", help="uložit snímek obrazovky do souboru")
    ap.add_argument("--all-tracks", action="store_true", help="autopilot projede všechny tratě (kontrola nových tratí)")
    args = ap.parse_args()

    from stable_baselines3.common.env_checker import check_env
    for markers in (True, False):
        env = RacingEnv(EnvConfig(corner_markers=markers))
        check_env(env, warn=True)
        print(f"check_env (tabule {'zap' if markers else 'vyp'}): OK, pozorování {env.observation_space.shape[0]} čísel")

    print("Autopilot (1. kolo = start z místa, 2. kolo = letmé):")
    for t in (available_tracks() if args.all_tracks else ("Spa", "Monza")):
        autopilot_laps(t)
        autopilot_laps(t, pro=True)
    autopilot_laps("Spa", grip=0.7)
    autopilot_laps("Spa", grip=0.7, pro=True)

    env = RacingEnv()
    env.reset(seed=0)
    n, t0 = 5000, time.perf_counter()
    for _ in range(n):
        _, _, term, trunc, _ = env.step(env.action_space.sample() * np.array([0.3, 1.0]) + np.array([0, 0.5]))
        if term or trunc:
            env.reset()
    print(f"Rychlost simulace: {n / (time.perf_counter() - t0):.0f} kroků/s na 1 jádře")

    if args.shot:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame

        cfg = EnvConfig(tracks=("Spa",), random_start=False, offtrack="grass")
        env = RacingEnv(cfg, render_mode="rgb_array")
        env.reset(options={"track": "Spa", "start_s": 150, "start_speed": 60})  # před La Source
        pilot = Autopilot(env.track, cfg.car)
        env.step(pilot.act(env.car, env.pos))
        env.overlay_lines = ["Řídí: AUTOPILOT (P)", "R restart  T trať  M tabule  +/- zoom  ESC"]
        frame = env.render()
        pygame.image.save(pygame.surfarray.make_surface(frame.transpose(1, 0, 2)), args.shot)
        print(f"Snímek uložen: {args.shot}")


if __name__ == "__main__":
    main()
