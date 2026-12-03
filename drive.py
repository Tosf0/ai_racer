"""Drive yourself - test the physics, sensors and track before the AI starts learning on it.

    .venv\\Scripts\\python.exe drive.py
    .venv\\Scripts\\python.exe drive.py --track Monza --grip 0.7      # wet track
    .venv\\Scripts\\python.exe drive.py --autopilot                   # the reference bot drives
    .venv\\Scripts\\python.exe drive.py --pro                         # Autopilot Pro drives

Controls:
    arrows / WASD    throttle, brake, steering
    gamepad          left stick = steering, RT = throttle, LT = brake (when connected)
    P                who drives: you -> Autopilot -> Autopilot Pro (racing line) -> you
    M                turn the braking boards (corner information) on/off
    R                restart at the start
    T                switch track
    + / -  (wheel)   zoom in / out
    ESC              quit
"""
import argparse

import numpy as np
import pygame

from racer import Autopilot, AutopilotPro, EnvConfig, RacingEnv, available_tracks


class KeyboardSteering:
    """A keyboard is only on/off -> turn the steering smoothly, and less at high speed."""

    def __init__(self):
        self.value = 0.0

    def update(self, left: bool, right: bool, speed: float, dt: float) -> float:
        target = (1.0 if left else 0.0) - (1.0 if right else 0.0)
        rate = 3.0 if target != 0 else 6.0  # steering turn / return rate [1/s]
        self.value += float(np.clip(target - self.value, -rate * dt, rate * dt))
        return self.value * max(0.25, 1.0 - speed / 110.0)


def read_gamepad(js):
    if js is None:
        return None
    dz = lambda v: 0.0 if abs(v) < 0.08 else v
    steer = -dz(js.get_axis(0))
    if js.get_numaxes() >= 6:  # Xbox controller: triggers are axes 4 (LT) and 5 (RT), range -1..1
        lt, rt = (js.get_axis(4) + 1) / 2, (js.get_axis(5) + 1) / 2
    else:
        lt, rt = 0.0, 0.0
    return steer, rt - lt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="Spa", choices=available_tracks())
    ap.add_argument("--grip", type=float, default=1.0, help="track grip (1 = dry, 0.7 = wet)")
    ap.add_argument("--autopilot", action="store_true", help="start with the basic autopilot driving")
    ap.add_argument("--pro", action="store_true", help="start with Autopilot Pro (racing line) driving")
    args = ap.parse_args()

    cfg = EnvConfig(tracks=tuple(available_tracks()), laps=10_000, random_start=False,
                    max_time=1e9, stuck_time=1e9, offtrack="grass", grip=args.grip)
    env = RacingEnv(cfg, render_mode="human")
    track_name = args.track
    env.reset(options={"track": track_name})
    env.render()  # creates the window

    pygame.joystick.init()
    js = pygame.joystick.Joystick(0) if pygame.joystick.get_count() > 0 else None
    kb = KeyboardSteering()
    # who drives: 0 = you, 1 = Autopilot, 2 = Autopilot Pro (key P switches)
    DRIVERS = ["you", "AUTOPILOT", "AUTOPILOT PRO"]
    mode = 2 if args.pro else 1 if args.autopilot else 0
    make_pilots = lambda: {1: Autopilot(env.track, cfg.car, grip=cfg.grip),
                           2: AutopilotPro(env.track, cfg.car, grip=cfg.grip)}
    pilots = make_pilots()

    msg_until = 0.0
    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_r:
                    env.reset(options={"track": track_name})
                elif ev.key == pygame.K_t:
                    names = available_tracks()
                    track_name = names[(names.index(track_name) + 1) % len(names)]
                    env.reset(options={"track": track_name})
                    pilots = make_pilots()
                elif ev.key == pygame.K_p:
                    mode = (mode + 1) % len(DRIVERS)
                elif ev.key == pygame.K_m:
                    cfg.corner_markers = not cfg.corner_markers
                elif ev.key in (pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_EQUALS):
                    env.renderer.zoom_by(1.25)
                elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    env.renderer.zoom_by(0.8)
            elif ev.type == pygame.MOUSEWHEEL:
                env.renderer.zoom_by(1.15 ** ev.y)

        keys = pygame.key.get_pressed()
        left = keys[pygame.K_LEFT] or keys[pygame.K_a]
        right = keys[pygame.K_RIGHT] or keys[pygame.K_d]
        gas = keys[pygame.K_UP] or keys[pygame.K_w]
        brake = keys[pygame.K_DOWN] or keys[pygame.K_s]

        if mode:
            action = pilots[mode].act(env.car, env.pos)
        else:
            steer = kb.update(left, right, env.car.u, cfg.dt)
            pedal = (1.0 if gas else 0.0) - (1.0 if brake else 0.0)
            pad = read_gamepad(js)
            if pad and not (left or right or gas or brake):
                steer, pedal = pad
            action = np.array([steer, pedal], dtype=np.float32)

        env.overlay_lines = [f"Driver: {DRIVERS[mode]}   (P = switch)",
                             "R restart  T track  M boards  +/- zoom  ESC"]
        if env.time > msg_until:
            env.overlay_message = None
        _, _, _, _, info = env.step(action)  # in "human" mode it also draws
        if info["lap_completed"]:
            lap = f"{info['last_lap']:.3f} s" + ("" if info["last_lap_valid"] else " (invalid - off track)")
            env.overlay_message, msg_until = f"Lap {info['laps_done']}: {lap}", env.time + 3.0
            print(f"[{info['track']}] lap {info['laps_done']}: {lap}")
    env.close()


if __name__ == "__main__":
    main()
