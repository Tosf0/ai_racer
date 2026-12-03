"""Tasks and jobs - one standard for everything the backend computes on request.

Task = a type of work: analysis, race, later training. It registers itself with the @task decorator:

    class Params(BaseModel):
        run: str = Field(json_schema_extra={"x-source": "runs"})

    @task("my_analysis", kind="analysis", title="My analysis", description="...", params=Params)
    def my_analysis(p: Params, ctx: TaskContext) -> dict:
        ctx.progress(0.5, "computing...")
        return blocks.result("My analysis", [blocks.note("hello")])

Job = one run of a task with concrete parameters. It has a status (queued -> running -> done | error | cancelled),
progress 0..1, a message and, when finished, a result (see blocks.py).

Where a task runs (executor):
  "process"  in a worker process (default) - for simulations; holds up neither the server nor training (low priority)
  "inline"   in a server thread - only for quick things that read server data (e.g. the runs recap)

Parameters: Pydantic model -> JSON Schema -> the frontend generates the form from it by itself.
Schema extensions (json_schema_extra):
  "x-source": "runs" | "tracks" | "models" | "race_entrants"  - the frontend supplies the choices from the API
  "x-options": [{"value": ..., "label": ...}]                 - fixed choice with labels
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import threading
import time
import traceback
import uuid
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from pydantic import BaseModel, ValidationError

TaskKind = Literal["analysis", "race", "training"]
JobStatus = Literal["queued", "running", "done", "error", "cancelled"]
TERMINAL = ("done", "error", "cancelled")


# ----------------------------------------------------------------------------
# Task registry
# ----------------------------------------------------------------------------
@dataclass
class Task:
    id: str
    kind: TaskKind
    title: str
    description: str
    params: type[BaseModel]
    fn: Callable[[BaseModel, "TaskContext"], dict]
    executor: Literal["inline", "process"] = "process"

    def info(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title, "description": self.description,
                "executor": self.executor, "params_schema": self.params.model_json_schema()}


TASKS: dict[str, Task] = {}


def task(id: str, *, kind: TaskKind, title: str, description: str, params: type[BaseModel],
         executor: Literal["inline", "process"] = "process"):
    def deco(fn):
        TASKS[id] = Task(id, kind, title, description, params, fn, executor)
        return fn
    return deco


def load_tasks():
    """Import all task modules (they register themselves on import)."""
    from . import tasks  # noqa: F401


# ----------------------------------------------------------------------------
# Task context - what a task may call
# ----------------------------------------------------------------------------
class Cancelled(Exception):
    pass


class TaskContext:
    """`progress()` reports progress and also checks for cancellation (raises Cancelled) - call it regularly.
    `shared` = data from the server passed at start (e.g. autopilot reference times)."""

    def __init__(self, job_id: str, report: Callable[[float, str | None], None], is_cancelled: Callable[[], bool],
                 shared: dict):
        self.job_id, self._report, self._is_cancelled, self.shared = job_id, report, is_cancelled, shared

    def progress(self, frac: float, message: str | None = None):
        if self._is_cancelled():
            raise Cancelled()
        self._report(max(0.0, min(1.0, float(frac))), message)


# ----------------------------------------------------------------------------
# Worker process (runs in another process - everything has to go through the queue)
# ----------------------------------------------------------------------------
_w_queue = None
_w_cancel = None


def _worker_init(q, cancel):
    global _w_queue, _w_cancel
    _w_queue, _w_cancel = q, cancel
    import psutil
    try:  # training has priority
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS")
                              else 10)
    except Exception:
        pass
    import torch
    torch.set_num_threads(1)
    load_tasks()


def _worker_run(task_id: str, job_id: str, params: dict, shared: dict) -> dict:
    _w_queue.put(("started", job_id, None, None))
    t = TASKS[task_id]
    ctx = TaskContext(job_id, lambda f, m: _w_queue.put(("progress", job_id, f, m)),
                      lambda: bool(_w_cancel.get(job_id)), shared)
    return t.fn(t.params.model_validate(params), ctx)


def _worker_call(fn_path: str, *args):
    """Any function in a worker process (e.g. computing reference times)."""
    mod, _, name = fn_path.rpartition(".")
    import importlib
    return getattr(importlib.import_module(mod), name)(*args)


# ----------------------------------------------------------------------------
# Job manager (main process)
# ----------------------------------------------------------------------------
@dataclass
class Job:
    id: str
    task: str
    kind: str
    params: dict
    status: JobStatus = "queued"
    progress: float = 0.0
    message: str | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    error: str | None = None
    result: dict | None = None
    version: int = 0
    future: Future | None = None

    def info(self) -> dict:
        return {"id": self.id, "task": self.task, "kind": self.kind, "params": self.params, "status": self.status,
                "progress": self.progress, "message": self.message, "created": self.created,
                "started": self.started, "finished": self.finished, "error": self.error,
                "seconds": round((self.finished or time.time()) - self.started, 2) if self.started else None,
                "has_result": self.result is not None}


class JobError(Exception):
    def __init__(self, message: str, status: int = 400, detail: Any = None):
        super().__init__(message)
        self.status, self.detail = status, detail


class JobManager:
    KEEP_FINISHED = 20  # how many finished jobs (with results) to keep in memory - per task

    def __init__(self, workers: int = 2, shared: Callable[[], dict] | None = None):
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.version = 0  # increases on every change of any job (for the live stream)
        self._shared = shared or (lambda: {})
        ctx = mp.get_context("spawn")
        self._mgr = ctx.Manager()
        self._queue = self._mgr.Queue()
        self._cancel = self._mgr.dict()
        self.pool = ProcessPoolExecutor(workers, mp_context=ctx, initializer=_worker_init,
                                        initargs=(self._queue, self._cancel))
        self.threads = ThreadPoolExecutor(4, thread_name_prefix="inline-job")
        self._stop = threading.Event()
        threading.Thread(target=self._listen, daemon=True, name="job-listener").start()

    # --- public ---
    def submit(self, task_id: str, params: dict) -> Job:
        t = TASKS.get(task_id)
        if t is None:
            raise JobError(f"Unknown task: {task_id}", 404)
        try:
            p = t.params.model_validate(params or {})
        except ValidationError as e:
            raise JobError("Invalid task parameters.", 422, e.errors(include_url=False)) from e
        job = Job(uuid.uuid4().hex[:12], t.id, t.kind, p.model_dump(mode="json"))
        with self.lock:
            self.jobs[job.id] = job
            self._prune()
        shared = self._shared()
        if t.executor == "inline":
            job.future = self.threads.submit(self._run_inline, t, job, p, shared)
        else:
            job.future = self.pool.submit(_worker_run, t.id, job.id, job.params, shared)
        job.future.add_done_callback(lambda f, j=job: self._finish(j, f))
        self._touch(job)
        return job

    def get(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise JobError(f"Unknown job: {job_id}", 404)
        return job

    def list(self, kind: str | None = None, task: str | None = None) -> list[Job]:
        jobs = sorted(self.jobs.values(), key=lambda j: j.created, reverse=True)
        return [j for j in jobs if (kind is None or j.kind == kind) and (task is None or j.task == task)]

    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        if job.status in TERMINAL:
            return job
        if job.future is not None and job.future.cancel():  # not started yet
            return job
        self._cancel[job_id] = True  # running -> ends at the next ctx.progress()
        job.message = "cancelling…"
        self._touch(job)
        return job

    def call_in_worker(self, fn_path: str, *args) -> Future:
        return self.pool.submit(_worker_call, fn_path, *args)

    def shutdown(self):
        self._stop.set()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.threads.shutdown(wait=False, cancel_futures=True)
        try:
            self._mgr.shutdown()
        except Exception:
            pass

    # --- internal ---
    def _touch(self, job: Job):
        with self.lock:
            job.version += 1
            self.version += 1

    def _run_inline(self, t: Task, job: Job, p: BaseModel, shared: dict) -> dict:
        job.status, job.started = "running", time.time()
        self._touch(job)

        def report(f, m):
            job.progress, job.message = f, m
            self._touch(job)
        return t.fn(p, TaskContext(job.id, report, lambda: bool(self._cancel.get(job.id)), shared))

    def _finish(self, job: Job, fut: Future):
        job.finished = time.time()
        job.started = job.started or job.finished
        if fut.cancelled():
            job.status = "cancelled"
        else:
            exc = fut.exception()
            if exc is None:
                job.status, job.result, job.progress = "done", fut.result(), 1.0
                job.message = None
            elif isinstance(exc, Cancelled) or type(exc).__name__ == "Cancelled":
                job.status, job.message = "cancelled", None
            else:
                job.status = "error"
                job.error = str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"
                if not isinstance(exc, ValueError):  # unexpected error -> full traceback for debugging
                    remote = exc.__cause__  # an error from the worker process carries its traceback here
                    job.error += "\n" + (str(remote) if remote else "".join(traceback.format_tb(exc.__traceback__)))
        self._cancel.pop(job.id, None)
        self._touch(job)

    def _listen(self):
        while not self._stop.is_set():
            try:
                kind, job_id, frac, msg = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            except (EOFError, OSError, BrokenPipeError):
                return
            job = self.jobs.get(job_id)
            if job is None or job.status in TERMINAL:
                continue
            if kind == "started":
                job.status, job.started = "running", time.time()
            elif kind == "progress":
                job.progress, job.message = frac, msg
            self._touch(job)

    def _prune(self):
        """Every task keeps its last KEEP_FINISHED finished jobs (frequent runs recaps don't push races out)."""
        by_task: dict[str, list[Job]] = {}
        for j in self.jobs.values():
            if j.status in TERMINAL:
                by_task.setdefault(j.task, []).append(j)
        for done in by_task.values():
            done.sort(key=lambda j: j.finished or 0)
            for j in done[:-self.KEEP_FINISHED]:
                del self.jobs[j.id]
