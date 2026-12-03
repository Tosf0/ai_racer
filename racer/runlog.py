"""Záznam průběhu tréninku: jeden soubor událostí na běh, models/<běh>/events.jsonl (JSON Lines).

Každý řádek je jedna událost (JSON objekt). Soubor se jen připisuje, nic se nepřepisuje, takže:
  - dá se číst průběžně, i když trénink běží (čtenář si pamatuje, kam až dočetl - read_events(offset)),
  - po pádu tréninku v něm zůstane všechno až do poslední chvíle,
  - stav běhu (běží / hotovo / přerušeno / chyba) se nemusí odhadovat - je v událostech.

Společná pole každé události:
  v      verze formátu (SCHEMA_VERSION) - při nekompatibilní změně se zvýší
  ts     čas UTC, ISO-8601 (např. "2026-12-03T14:02:11.123Z")
  type   typ události:

  run_started   run, config{...celé nastavení...}, env{verze knihoven, počítač}, pid, tb_dir
  metrics       step, values{"time/fps": 11400, "rollout/ep_rew_mean": 3.2, "train/entropy_loss": ...}
                (po každé dávce učení, ~ každé 1-2 s -> slouží zároveň jako "trénink žije")
  eval          step, best (bool), tracks{<trať>: {finished, lap_time, progress, reason, heldout, traj}}
  checkpoint    step, path
  run_finished  status ("done" | "interrupted" | "error"), step, elapsed_s, error (jen u chyby), models[]

Pole navíc jsou povolená (čtenář je ignoruje), takže přidat nový údaj nevyžaduje novou verzi.
Tenhle modul nesmí importovat torch / stable_baselines3 (importuje ho každý proces simulace).
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
EVENTS_FILE = "events.jsonl"
STALE_AFTER_S = 180  # bez nové události tak dlouho a bez run_finished -> trénink už neběží (pád / zabití)

RUN_STATUSES = ("running", "done", "interrupted", "error", "stopped")
# running      běží (poslední událost je čerstvá)
# done         doběhl celý
# interrupted  přerušen ručně (Ctrl+C), final_model uložen
# error        spadl s chybou (text chyby je v run_finished.error)
# stopped      zmizel bez rozloučení (zabitý proces, vypnutý počítač...)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_ts(ts: str) -> float:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def _clean(v):
    """numpy čísla a podobné -> obyčejné JSON hodnoty."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if hasattr(v, "item") and callable(v.item):  # numpy skalár
        v = v.item()
    if isinstance(v, float) and v != v:  # NaN není platný JSON
        return None
    return v


# ----------------------------------------------------------------------------
# Zápis
# ----------------------------------------------------------------------------
class RunLog:
    """Zapisovač událostí jednoho běhu. Každá událost se hned zapíše na disk (flush)."""

    def __init__(self, run_dir: Path):
        self.path = Path(run_dir) / EVENTS_FILE
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8", newline="\n")

    def write(self, type_: str, **data) -> dict:
        ev = {"v": SCHEMA_VERSION, "ts": utc_now(), "type": type_, **_clean(data)}
        self._f.write(json.dumps(ev, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._f.flush()
        return ev

    def close(self):
        if not self._f.closed:
            self._f.close()


def make_metrics_writer(run_log: RunLog, skip_prefixes=("eval/",)):
    """Výstup pro logger stable_baselines3: každý logger.dump() -> událost "metrics".
    (Třída se vytváří až tady, ať tenhle modul na začátku neimportuje stable_baselines3.)"""
    from stable_baselines3.common.logger import KVWriter

    class JsonlMetricsWriter(KVWriter):
        def write(self, key_values, key_excluded, step=0):
            values = {k: v for k, v in key_values.items()
                      if not k.startswith(skip_prefixes) and isinstance(_clean(v), (int, float))}
            if values:
                run_log.write("metrics", step=int(step), values=values)

        def close(self):
            pass

    return JsonlMetricsWriter()


def eval_score(tracks: dict) -> tuple:
    """Pořadí testovacích kol pro výběr best_model (netrénované tratě se nepočítají):
    1) víc dokončených tratí, 2) menší součet časů na dokončených, 3) dál dojeté nedokončené."""
    n_done, total_time, total_prog = 0, 0.0, 0.0
    for r in tracks.values():
        if r.get("heldout"):
            continue
        if r["finished"]:
            n_done += 1
            total_time += r["lap_time"]
        else:
            total_prog += r["progress"]
    return (n_done, -total_time, total_prog)


def format_eval(tracks: dict) -> str:
    """Jeden řádek pro člověka: 'Spa 2:03.200 | Monza vyjel po 16 % | RedBullRing* 1:20.250'."""
    parts = []
    for t, r in tracks.items():
        tag = "*" if r.get("heldout") else ""
        if r["finished"]:
            m, s = divmod(r["lap_time"], 60)
            parts.append(f"{t}{tag} {int(m)}:{s:06.3f}")
        else:
            parts.append(f"{t}{tag} {r.get('reason') or 'nedojel'} po {r['progress'] * 100:.0f} %")
    return " | ".join(parts)


# ----------------------------------------------------------------------------
# Čtení
# ----------------------------------------------------------------------------
def read_events(path: Path, offset: int = 0) -> tuple[list[dict], int]:
    """Přečte události od bajtu `offset`. Vrací (události, nový offset).
    Nedopsaný poslední řádek (trénink právě zapisuje) se přeskočí a přečte se příště."""
    path = Path(path)
    if not path.exists():
        return [], offset
    with open(path, "rb") as f:
        f.seek(offset)
        chunk = f.read()
    end = chunk.rfind(b"\n") + 1
    events = []
    for line in chunk[:end].splitlines():
        if line.strip():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # poškozený řádek nesmí shodit čtení celého běhu
    return events, offset + end


class RunState:
    """Souhrn běhu poskládaný z událostí. Umí se průběžně doplňovat (apply) - čtenář drží jeden
    RunState na běh a přidává jen nové události, nemusí soubor číst celý znovu."""

    def __init__(self, name: str):
        self.name = name
        self.config: dict = {}
        self.env: dict = {}
        self.started: str | None = None
        self.last_ts: str | None = None
        self.finished: dict | None = None       # událost run_finished
        self.step = 0
        self.metrics: dict[str, list] = {}      # klíč -> [[step, hodnota], ...]
        self.evals: list[dict] = []             # události eval
        self.checkpoints: list[dict] = []
        self.migrated = False

    def apply(self, ev: dict):
        t = ev.get("type")
        self.last_ts = ev.get("ts", self.last_ts)
        if "step" in ev and isinstance(ev["step"], int):
            self.step = max(self.step, ev["step"])
        if t == "run_started":
            self.config, self.env = ev.get("config", {}), ev.get("env", {})
            self.started, self.finished = ev.get("ts"), None
            self.migrated = bool(ev.get("migrated"))
        elif t == "metrics":
            for k, v in ev.get("values", {}).items():
                self.metrics.setdefault(k, []).append([ev["step"], v])
        elif t == "eval":
            self.evals.append(ev)
        elif t == "checkpoint":
            self.checkpoints.append(ev)
        elif t == "run_finished":
            self.finished = ev

    def status(self, now: float | None = None) -> str:
        if self.finished:
            return self.finished.get("status", "done")
        if not self.last_ts:
            return "stopped"
        return "running" if (now or time.time()) - parse_ts(self.last_ts) < STALE_AFTER_S else "stopped"

    def best_laps(self) -> dict[str, float | None]:
        best: dict[str, float | None] = {}
        for ev in self.evals:
            for t, r in ev["tracks"].items():
                lap = r.get("lap_time") if r.get("finished") else None
                if lap is not None and (best.get(t) is None or lap < best[t]):
                    best[t] = lap
                best.setdefault(t, None)
        return best


def load_run(run_dir: Path) -> RunState | None:
    """Celý běh najednou (pro jednorázové čtení). Běh bez events.jsonl -> None."""
    run_dir = Path(run_dir)
    events, _ = read_events(run_dir / EVENTS_FILE)
    if not events:
        return None
    st = RunState(run_dir.name)
    for ev in events:
        st.apply(ev)
    return st


def env_info() -> dict:
    """Verze knihoven a počítač - ať jde po čase zjistit, v čem běh vznikl."""
    import platform
    import sys
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count()}
    for mod in ("torch", "stable_baselines3", "gymnasium", "numpy"):
        m = sys.modules.get(mod)
        if m is not None:
            info[mod] = getattr(m, "__version__", None)
    return info
