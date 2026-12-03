"""Převod starších běhů (před events.jsonl) do nového formátu záznamu.

    .venv\\Scripts\\python.exe migrate_logs.py            # všechny běhy v models/, které events.jsonl nemají
    .venv\\Scripts\\python.exe migrate_logs.py ppo_tabule # jen vybrané

Ze starého běhu se poskládá models/<běh>/events.jsonl z toho, co je k dispozici:
  run_info.json         -> run_started (nastavení je jen částečné - starší běhy neukládaly všechno)
  logs/<běh>_N (TB)     -> metrics + eval (časy kol, ujetý podíl kola, čas zápisu)
  eval_traj/eval_*.json -> důvod konce testovacího kola (když existuje)
  checkpoints/*.zip     -> checkpoint
  final_model.zip       -> run_finished
Původní soubory zůstanou beze změny. Běh, který ještě běží, se přeskočí.
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from racer.runlog import EVENTS_FILE, SCHEMA_VERSION, STALE_AFTER_S, eval_score

ROOT = Path(__file__).resolve().parent
MODELS, LOGS = ROOT / "models", ROOT / "logs"
CKPT_RE = re.compile(r"ppo_(\d+)_steps\.zip$")


def iso(wall: float) -> str:
    return datetime.fromtimestamp(wall, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def latest_tb_dir(name: str) -> Path | None:
    pat = re.compile(rf"^{re.escape(name)}_(\d+)$")
    dirs = [d for d in LOGS.glob(f"{name}_*") if d.is_dir() and pat.match(d.name)]
    return max(dirs, key=lambda d: int(pat.match(d.name).group(1))) if dirs else None


def is_running_legacy(run_dir: Path, tb: Path | None) -> bool:
    """Starý běh bez events.jsonl ještě běží: TB log se nedávno změnil a final_model po něm nevznikl."""
    tb_files = list(tb.glob("events.*")) if tb else []
    if not tb_files:
        return False
    tb_mtime = max(f.stat().st_mtime for f in tb_files)
    final = run_dir / "final_model.zip"
    if final.exists() and final.stat().st_mtime >= tb_mtime - 60:
        return False
    return time.time() - tb_mtime < STALE_AFTER_S


def migrate(run_dir: Path, force: bool = False) -> str:
    if (run_dir / EVENTS_FILE).exists():
        return "už má events.jsonl"
    info_file = run_dir / "run_info.json"
    if not info_file.exists():
        return "není běh (chybí run_info.json)"
    tb = latest_tb_dir(run_dir.name)
    if tb is None:
        return "chybí TensorBoard log"
    if not force and is_running_legacy(run_dir, tb):
        return "ještě běží - přeskočeno (po doběhnutí spusť znovu, nebo --force)"

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(str(tb), size_guidance={"scalars": 0})
    ea.Reload()
    scalars = {tag: ea.Scalars(tag) for tag in ea.Tags()["scalars"]}
    info = json.loads(info_file.read_text())
    heldout = info.get("heldout_tracks", [])
    eval_tracks = info.get("eval_tracks", info.get("tracks", [])) + heldout

    events: list[tuple[float, int, dict]] = []  # (čas, pořadí, událost) -> seřadit podle času

    def add(wall: float, order: int, type_: str, **data):
        events.append((wall, order, {"v": SCHEMA_VERSION, "ts": iso(wall), "type": type_, **data}))

    all_walls = [e.wall_time for evs in scalars.values() for e in evs]
    first_wall = min(all_walls) if all_walls else info_file.stat().st_mtime
    last_wall = max(all_walls) if all_walls else first_wall
    config = {
        "run": run_dir.name, "partial": True,  # starší běh - ostatní nastavení se neukládalo
        "training": {"total_steps": info.get("total_steps"), "n_envs": info.get("n_envs")},
        "tracks": {"train": info.get("tracks", []), "eval": info.get("eval_tracks", info.get("tracks", [])),
                   "heldout": heldout},
        "env": {"corner_markers": info.get("corner_markers", True), "grip": info.get("grip", 1.0)},
        "reward": info.get("reward", {}),
    }
    add(first_wall - 1, 0, "run_started", run=run_dir.name, config=config, env={}, migrated=True,
        tb_dir=tb.as_posix())

    # metrics: všechny skaláry mimo eval/, seskupené podle kroku
    by_step: dict[int, tuple[float, dict]] = {}
    for tag, evs in scalars.items():
        if tag.startswith("eval/"):
            continue
        for e in evs:
            wall, vals = by_step.get(e.step, (e.wall_time, {}))
            vals[tag] = round(e.value, 6)
            by_step[e.step] = (min(wall, e.wall_time), vals)
    for step, (wall, vals) in by_step.items():
        add(wall, 1, "metrics", step=step, values=vals)

    # eval: progress je u každého testovacího kola, lap_time jen u dokončených
    progress = {t: {e.step: e for e in scalars.get(f"eval/{t}_progress", [])} for t in eval_tracks}
    lap_times = {t: {e.step: e.value for e in scalars.get(f"eval/{t}_lap_time", [])} for t in eval_tracks}
    steps = sorted({s for t in eval_tracks for s in progress[t]})
    # TensorBoard zapisuje až při dalším uložení metrik -> jeho krok je o kousek dál než skutečné
    # vyhodnocení. Skutečný krok je v názvu souboru s trasou: hledá se v intervalu (předchozí, tento].
    traj_steps = {}
    for f in (run_dir / "eval_traj").glob("eval_*_*.json"):
        m = re.match(r"eval_(\d+)_(.+)\.json$", f.name)
        if m:
            traj_steps.setdefault(m.group(2), []).append(int(m.group(1)))
    best_score, prev = None, -1
    for tb_step in steps:
        real = [s for t in eval_tracks for s in traj_steps.get(t, []) if prev < s <= tb_step]
        step, prev = (max(real) if real else tb_step), tb_step
        tracks, wall = {}, None
        for t in eval_tracks:
            prog = progress[t].get(tb_step)
            if prog is None:
                continue
            lap = lap_times[t].get(tb_step)
            traj = run_dir / "eval_traj" / f"eval_{step:010d}_{t}.json"
            reason = json.loads(traj.read_text()).get("end_reason") if traj.exists() else None
            tracks[t] = {"finished": lap is not None, "lap_time": round(lap, 3) if lap is not None else None,
                         "progress": round(prog.value, 4),
                         "reason": reason or ("cíl" if lap is not None else None),
                         "heldout": t in heldout,
                         "traj": traj.relative_to(run_dir).as_posix() if traj.exists() else None}
            wall = prog.wall_time if wall is None else max(wall, prog.wall_time)
        score = eval_score(tracks)
        best = best_score is None or score > best_score
        if best:
            best_score = score
        add(wall, 2, "eval", step=step, best=best, tracks=tracks)

    for f in sorted((run_dir / "checkpoints").glob("ppo_*_steps.zip")):
        m = CKPT_RE.search(f.name)
        if m:
            add(f.stat().st_mtime, 3, "checkpoint", step=int(m.group(1)), path=f.relative_to(run_dir).as_posix())

    final = run_dir / "final_model.zip"
    last_step = max((e.step for evs in scalars.values() for e in evs), default=0)
    models = [m for m in ("best_model", "final_model") if (run_dir / f"{m}.zip").exists()]
    if final.exists():
        total = info.get("total_steps") or 0
        status = "done" if last_step >= total * 0.99 else "interrupted"
        add(max(final.stat().st_mtime, last_wall), 9, "run_finished", status=status, step=last_step,
            elapsed_s=round(last_wall - first_wall, 1), error=None, models=models)
    # bez final_model: běh skončil bez rozloučení -> čtenář ho označí jako "stopped"

    events.sort(key=lambda x: (x[0], x[1]))
    tmp = run_dir / (EVENTS_FILE + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for _, _, ev in events:
            f.write(json.dumps(ev, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(run_dir / EVENTS_FILE)
    n_eval = sum(1 for *_, e in events if e["type"] == "eval")
    return f"převedeno: {len(events)} událostí ({n_eval} vyhodnocení)"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # čeština i při přesměrování výstupu
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="názvy běhů (bez = všechny)")
    ap.add_argument("--force", action="store_true", help="převést i běh, který se zdá běžící")
    args = ap.parse_args()
    dirs = [MODELS / r for r in args.runs] if args.runs else sorted(d for d in MODELS.iterdir() if d.is_dir()
                                                                    and not d.name.startswith("_"))
    for d in dirs:
        print(f"{d.name:24s} {migrate(d, args.force)}")


if __name__ == "__main__":
    sys.exit(main())
