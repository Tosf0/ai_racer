"""Načítání modelů (s mezipamětí - v každém pracovním procesu zvlášť)."""
import json
from pathlib import Path

from ..paths import MODELS

MODEL_FILES = ("best_model", "final_model")
_cache: dict[str, tuple[float, object]] = {}


def load_model(path: Path):
    from stable_baselines3 import PPO
    m = path.stat().st_mtime
    key = str(path)
    if key not in _cache or _cache[key][0] != m:
        _cache[key] = (m, PPO.load(path, device="cpu"))
    return _cache[key][1]


def run_config(run: str) -> dict:
    """Nastavení běhu z run_started (events.jsonl), u starších běhů z run_info.json."""
    from racer.runlog import load_run
    st = load_run(MODELS / run)
    if st is not None and st.config:
        return st.config
    info_file = MODELS / run / "run_info.json"
    if info_file.exists():
        info = json.loads(info_file.read_text())
        return {"env": {"corner_markers": info.get("corner_markers", True), "grip": info.get("grip", 1.0)},
                "training": {"total_steps": info.get("total_steps")}}
    raise ValueError(f"Neznámý běh: {run}")


def model_path(run: str, model: str) -> Path:
    runs = {d.name for d in MODELS.iterdir() if d.is_dir()} if MODELS.exists() else set()
    if run not in runs or model not in MODEL_FILES:
        raise ValueError(f"Neznámý model: {run}/{model}")
    path = MODELS / run / f"{model}.zip"
    if not path.exists():
        raise ValueError(f"Model {run}/{model} zatím neexistuje.")
    return path
