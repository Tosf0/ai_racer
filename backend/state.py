"""Shared server state (main process only): runs, jobs, reference times."""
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
    """Data passed to every task (TaskContext.shared) - must be sendable to another process."""
    return {"refs": refs}
