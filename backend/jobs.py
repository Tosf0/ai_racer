"""Úlohy a joby - jednotný standard pro všechno, co backend počítá na požádání.

Úloha (Task) = typ práce: analýza, závod, v budoucnu trénink. Registruje se dekorátorem @task:

    class Params(BaseModel):
        run: str = Field(json_schema_extra={"x-source": "runs"})

    @task("muj_rozbor", kind="analysis", title="Můj rozbor", description="...", params=Params)
    def muj_rozbor(p: Params, ctx: TaskContext) -> dict:
        ctx.progress(0.5, "počítám...")
        return blocks.result("Můj rozbor", [blocks.note("ahoj")])

Job = jedno spuštění úlohy s konkrétními parametry. Má stav (queued -> running -> done | error | cancelled),
průběh 0..1, zprávu a po dokončení výsledek (viz blocks.py).

Kde úloha běží (executor):
  "process"  v pracovním procesu (výchozí) - na simulace; nezdrží server ani trénink (nízká priorita)
  "inline"   ve vlákně serveru - jen na rychlé věci, které čtou data serveru (např. přehled běhů)

Parametry: Pydantic model -> JSON Schema -> frontend z něj sám vygeneruje formulář.
Rozšíření schématu (json_schema_extra):
  "x-source": "runs" | "tracks" | "models" | "race_entrants"  - hodnoty výběru dodá frontend z API
  "x-options": [{"value": ..., "label": ...}]                 - pevný výběr s popisky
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
# Registr úloh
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
    """Naimportuje všechny moduly s úlohami (registrují se samy při importu)."""
    from . import tasks  # noqa: F401


# ----------------------------------------------------------------------------
# Kontext úlohy - co úloha smí volat
# ----------------------------------------------------------------------------
class Cancelled(Exception):
    pass


class TaskContext:
    """`progress()` hlásí průběh a zároveň kontroluje zrušení (vyhodí Cancelled) - volej ho průběžně.
    `shared` = data ze serveru předaná při spuštění (např. referenční časy autopilota)."""

    def __init__(self, job_id: str, report: Callable[[float, str | None], None], is_cancelled: Callable[[], bool],
                 shared: dict):
        self.job_id, self._report, self._is_cancelled, self.shared = job_id, report, is_cancelled, shared

    def progress(self, frac: float, message: str | None = None):
        if self._is_cancelled():
            raise Cancelled()
        self._report(max(0.0, min(1.0, float(frac))), message)


# ----------------------------------------------------------------------------
# Pracovní proces (běží v jiném procesu - všechno musí jít přes frontu)
# ----------------------------------------------------------------------------
_w_queue = None
_w_cancel = None


def _worker_init(q, cancel):
    global _w_queue, _w_cancel
    _w_queue, _w_cancel = q, cancel
    import psutil
    try:  # trénink má přednost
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
    """Libovolná funkce v pracovním procesu (např. výpočet referenčních časů)."""
    mod, _, name = fn_path.rpartition(".")
    import importlib
    return getattr(importlib.import_module(mod), name)(*args)


# ----------------------------------------------------------------------------
# Správce jobů (hlavní proces)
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
    KEEP_FINISHED = 20  # kolik dokončených jobů (i s výsledky) držet v paměti - na každou úlohu

    def __init__(self, workers: int = 2, shared: Callable[[], dict] | None = None):
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.version = 0  # zvýší se při každé změně kteréhokoli jobu (pro živý proud)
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

    # --- veřejné ---
    def submit(self, task_id: str, params: dict) -> Job:
        t = TASKS.get(task_id)
        if t is None:
            raise JobError(f"Neznámá úloha: {task_id}", 404)
        try:
            p = t.params.model_validate(params or {})
        except ValidationError as e:
            raise JobError("Neplatné parametry úlohy.", 422, e.errors(include_url=False)) from e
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
            raise JobError(f"Neznámý job: {job_id}", 404)
        return job

    def list(self, kind: str | None = None, task: str | None = None) -> list[Job]:
        jobs = sorted(self.jobs.values(), key=lambda j: j.created, reverse=True)
        return [j for j in jobs if (kind is None or j.kind == kind) and (task is None or j.task == task)]

    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        if job.status in TERMINAL:
            return job
        if job.future is not None and job.future.cancel():  # ještě nezačal
            return job
        self._cancel[job_id] = True  # běží -> skončí při nejbližším ctx.progress()
        job.message = "ruším…"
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

    # --- vnitřní ---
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
                if not isinstance(exc, ValueError):  # neočekávaná chyba -> celý výpis pro ladění
                    remote = exc.__cause__  # chyba z pracovního procesu nese jeho výpis tady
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
        """Každá úloha si drží posledních KEEP_FINISHED dokončených jobů (častý přehled běhů tak nevytlačí závody)."""
        by_task: dict[str, list[Job]] = {}
        for j in self.jobs.values():
            if j.status in TERMINAL:
                by_task.setdefault(j.task, []).append(j)
        for done in by_task.values():
            done.sort(key=lambda j: j.finished or 0)
            for j in done[:-self.KEEP_FINISHED]:
                del self.jobs[j.id]
