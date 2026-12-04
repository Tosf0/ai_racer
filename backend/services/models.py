"""Model loading (cached - separately in every worker process)."""
import json
from pathlib import Path

from ..paths import MODELS

MODEL_FILES = ("best_model", "final_model")
MAX_CACHED = 6
_cache: dict[str, tuple[float, object]] = {}


def load_model(path: Path):
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)  # a worker must not compete with training (torch is imported only here, on first use)
    m = path.stat().st_mtime
    key = str(path)
    if key not in _cache or _cache[key][0] != m:
        # The learning-rate / clip schedules are saved as pickled lambdas. Their bytecode is tied to the Python version
        # that trained the model - loading a model trained on 3.12 under 3.13 crashes the whole process (access
        # violation, "worker process crashed"). Inference does not use them, so they are replaced.
        _cache[key] = (m, PPO.load(path, device="cpu", custom_objects={
            "learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0}))
        while len(_cache) > MAX_CACHED:  # analyses can drive dozens of checkpoints - don't keep them all in memory
            _cache.pop(next(iter(_cache)))
    return _cache[key][1]


def run_config(run: str) -> dict:
    """Run settings from run_started (events.jsonl), from run_info.json for older runs."""
    from racer.runlog import load_run
    st = load_run(MODELS / run)
    if st is not None and st.config:
        return st.config
    info_file = MODELS / run / "run_info.json"
    if info_file.exists():
        info = json.loads(info_file.read_text())
        return {"env": {"corner_markers": info.get("corner_markers", True), "grip": info.get("grip", 1.0)},
                "training": {"total_steps": info.get("total_steps")}}
    raise ValueError(f"Unknown run: {run}")


def model_path(run: str, model: str) -> Path:
    runs = {d.name for d in MODELS.iterdir() if d.is_dir()} if MODELS.exists() else set()
    if run not in runs or model not in MODEL_FILES:
        raise ValueError(f"Unknown model: {run}/{model}")
    path = MODELS / run / f"{model}.zip"
    if not path.exists():
        raise ValueError(f"Model {run}/{model} does not exist yet.")
    return path
