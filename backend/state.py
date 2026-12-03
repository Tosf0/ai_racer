"""Sdílený stav serveru (jen hlavní proces): běhy, joby, referenční časy."""
from __future__ import annotations

from typing import TYPE_CHECKING

from .services.runs import RunStore

if TYPE_CHECKING:
    from .jobs import JobManager

runs = RunStore()
jobs: JobManager | None = None
refs: dict[str, dict[str, float]] = {"autopilot": {}, "autopilot_pro": {}}
refs_ready = False
refs_version = 0


def shared() -> dict:
    """Data předávaná každé úloze (TaskContext.shared) - musí jít poslat do jiného procesu."""
    return {"refs": refs}
