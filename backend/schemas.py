"""Shapes of API responses (for the docs at /docs and for generating frontend types)."""
from typing import Any, Literal

from pydantic import BaseModel


class TaskInfo(BaseModel):
    id: str
    kind: Literal["analysis", "race", "training"]
    title: str
    description: str
    executor: Literal["inline", "process"]
    params_schema: dict[str, Any]


class JobInfo(BaseModel):
    id: str
    task: str
    kind: str
    params: dict[str, Any]
    status: Literal["queued", "running", "done", "error", "cancelled"]
    progress: float
    message: str | None
    created: float
    started: float | None
    finished: float | None
    seconds: float | None
    error: str | None
    has_result: bool


class TaskResult(BaseModel):
    """Task result - blocks, see backend/blocks.py"""
    title: str
    subtitle: str | None = None
    blocks: list[dict[str, Any]]


class References(BaseModel):
    ready: bool
    autopilot: dict[str, float]
    autopilot_pro: dict[str, float]


class Entrant(BaseModel):
    id: str
    label: str
    note: str
    color_key: str
