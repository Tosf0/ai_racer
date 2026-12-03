"""Watch a trained AI driver - it races the autopilot (as a "ghost", the cars don't collide).

    .venv\\Scripts\\python.exe watch.py                                    # best model of ppo_tabule
    .venv\\Scripts\\python.exe watch.py models\\ppo_tabule\\best_model.zip --track Monza --laps 3

Controls:  R restart   T switch track   +/- (wheel) zoom   ESC quit
"""
import argparse
import json
from pathlib import Path

import pygame
from stable_baselines3 import PPO

from racer import Autopilot, AutopilotPro, EnvConfig, RacingEnv, available_tracks, run_env_kwargs
from racer.render import Renderer, fmt_lap



def run_env_settings(run_dir: Path) -> dict:
    """config["env"] of a run (events.jsonl), run_info.json for old runs."""
    from racer.runlog import load_run
    st = load_run(run_dir)
    if st is not None and st.config:
        return st.config.get("env", {})
    info_file = run_dir / "run_info.json"
    return json.loads(info_file.read_text()) if info_file.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="models/ppo_tabule/best_model.zip")
    ap.add_argument("--track", default="Spa", choices=available_tracks())
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--no-bot", action="store_true", help="without the autopilot")
    ap.add_argument("--bot", choices=["pro", "basic"], default="pro",
                    help="opponent: pro = Autopilot Pro (racing line), basic = basic autopilot")
    args = ap.parse_args()

    # the settings the model was trained with (boards, grip, steering)
    run = run_env_settings(Path(args.model).parent)
    cfg = EnvConfig(tracks=tuple(available_tracks()), laps=args.laps, random_start=False, max_time=1e9,
                    stuck_time=1e9, offtrack="grass", grip=run.get("grip", 1.0), **run_env_kwargs(run))
    model = PPO.load(args.model, device="cpu")
    ai, bot = RacingEnv(cfg), RacingEnv(cfg)
    renderer = Renderer(title=f"AI Racer - {Path(args.model).parent.name}")
    track = args.track

    def restart():
        o, _ = ai.reset(options={"track": track, "start_s": 0.0})
        bot.reset(options={"track": track, "start_s": 0.0})
        bot_cls = AutopilotPro if args.bot == "pro" else Autopilot
        return o, bot_cls(bot.track, cfg.car, grip=cfg.grip), {"ai": [], "bot": []}

    obs, pilot, laps = restart()
    bot_name = "Autopilot Pro" if args.bot == "pro" else "Autopilot"
    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                running = False
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_r:
                obs, pilot, laps = restart()
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_t:
                names = available_tracks()
                track = names[(names.index(track) + 1) % len(names)]
                obs, pilot, laps = restart()
            elif ev.type == pygame.KEYDOWN and ev.key in (pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_EQUALS):
                renderer.zoom_by(1.25)
            elif ev.type == pygame.KEYDOWN and ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                renderer.zoom_by(0.8)
            elif ev.type == pygame.MOUSEWHEEL:
                renderer.zoom_by(1.15 ** ev.y)

        if len(laps["ai"]) < args.laps:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, _, info = ai.step(action)
            if info["lap_completed"]:
                laps["ai"].append((info["last_lap"], info["last_lap_valid"]))
        if not args.no_bot and len(laps["bot"]) < args.laps:
            _, _, _, _, info = bot.step(pilot.act(bot.car, bot.pos))
            if info["lap_completed"]:
                laps["bot"].append((info["last_lap"], True))

        lap_txt = lambda ls: ", ".join(fmt_lap(t) + ("" if ok else "*") for t, ok in ls) or "-"
        lines = [f"AI:        {lap_txt(laps['ai'])}"]
        if not args.no_bot:
            gap = ai.progress - bot.progress
            lines += [f"{bot_name}: {lap_txt(laps['bot'])}",
                      f"AI vs {bot_name}: {gap:+.0f} m {'(AI leads)' if gap > 0 else ''}"]
        lines.append("R restart  T track  +/- zoom  ESC")

        msg = None
        if len(laps["ai"]) >= args.laps and (args.no_bot or len(laps["bot"]) >= args.laps):
            t_ai = sum(t for t, _ in laps["ai"])
            msg = f"Finish! AI {fmt_lap(t_ai)}"
            if not args.no_bot:
                t_bot = sum(t for t, _ in laps["bot"])
                msg += f"  vs {bot_name} {fmt_lap(t_bot)}  ({t_ai - t_bot:+.3f} s)   R = again"
        elif ai.offtrack:
            msg = "AI OFF TRACK"

        cars = [ai.car_view(color=(230, 40, 40), name="AI")]
        if not args.no_bot:
            cars.append(bot.car_view(color=(60, 140, 255), name=bot_name, rays=False))
        renderer.draw(ai.track, cars, focus=0, hud=ai.hud(lines), message=msg, fps=1 / cfg.dt,
                      boards=ai.track.boards(cfg.corner_radius) if cfg.corner_markers else None)
    renderer.close()


if __name__ == "__main__":
    main()
