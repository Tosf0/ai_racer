"""FastAPI application - API for the frontend + serving the built frontend (frontend/dist).

API overview (details at http://localhost:8050/docs):
  GET    /api/live                    live stream (SSE): system, runs, references, jobs
  GET    /api/runs                    summary of all runs
  GET    /api/runs/{run}              run detail (settings, evaluations, checkpoints)
  GET    /api/runs/{run}/events       raw events (?offset= -> only new ones)
  GET    /api/runs/{run}/metrics      metric history (?keys=time/fps,rollout/ep_rew_mean)
  GET    /api/circuits, /{name}       tracks (deliberately without the word "track" - ad blockers block it)
  GET    /api/system                  computer load
  GET    /api/references              autopilot reference times
  GET    /api/race-entrants           who can enter a race
  GET    /api/tasks                   task catalogue (?kind=analysis) incl. JSON Schema of the parameters
  POST   /api/tasks/{task}/jobs       start a task -> job
  GET    /api/jobs, /{id}             job status
  GET    /api/jobs/{id}/result        result (blocks)
  GET    /api/jobs/{id}/stream        job progress (SSE)
  DELETE /api/jobs/{id}               cancel
"""
from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager

from fastapi import Body, FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import shutdown, state
from .jobs import TASKS, TERMINAL, JobError, JobManager, load_tasks
from .paths import FRONTEND_DIST, MODELS
from .schemas import Entrant, JobInfo, References, TaskInfo, TaskResult
from .services import references as references_cache, system, tracks
from .services.runs import downsample, summary
from racer.runlog import EVENTS_FILE, read_events


def _set_refs(refs: dict):
    state.refs = refs
    state.refs_ready = True
    state.refs_version += 1


def _start_references():
    """Reference times from the disk cache; when the physics / tracks changed, they are computed again."""
    cached = references_cache.load()
    if cached is not None:
        _set_refs(cached)
        return
    fut = state.jobs.call_in_worker("backend.services.references.compute_all")

    def done(f):
        if f.exception() is None:
            _set_refs(f.result())
            references_cache.save(f.result())
        else:
            print(f"Autopilot reference times failed: {f.exception()}")
    fut.add_done_callback(done)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_tasks()
    state.jobs = JobManager(workers=2, shared=state.shared)
    _start_references()
    threading.Thread(target=lambda: state.runs.refresh(force=True), daemon=True).start()  # + converts old runs
    system.system_stats()  # the first CPU measurement is always 0
    yield
    state.jobs.shutdown()


app = FastAPI(title="AI Racer", version="2.0", lifespan=lifespan,
              description="AI Racer dashboard backend. Tasks and jobs: see backend/jobs.py, result blocks: "
                          "backend/blocks.py.")


@app.exception_handler(JobError)
async def _job_error(_req, ex: JobError):
    return JSONResponse({"error": str(ex), "detail": ex.detail}, status_code=ex.status)


@app.exception_handler(ValueError)
async def _value_error(_req, ex: ValueError):
    return JSONResponse({"error": str(ex)}, status_code=400)


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# ----------------------------------------------------------------------------
# Live stream
# ----------------------------------------------------------------------------
LIVE_TICK = 0.25         # s; how often the in-memory state (jobs, references) is checked for changes
SYSTEM_EVERY_TICKS = 8   # system stats every 2 s
RUNS_EVERY_TICKS = 20    # run files on disk are scanned every 5 s (the dashboard doesn't need to be real-time)


@app.get("/api/live", tags=["live"],
         summary="Live stream (SSE): system every 2 s, runs every 5 s (on change), references/jobs on change")
async def live(request: Request):
    async def gen():
        seen = {"runs": -1, "refs": -1, "jobs": -1}
        tick = 0
        while not shutdown.event.is_set() and not await request.is_disconnected():
            if tick % SYSTEM_EVERY_TICKS == 0:
                yield sse("system", await asyncio.to_thread(system.system_stats))
            if tick % RUNS_EVERY_TICKS == 0:  # scanning the run files on disk is the only expensive check
                v = await asyncio.to_thread(state.runs.refresh)
                if v != seen["runs"]:
                    seen["runs"] = v
                    yield sse("runs", {"version": v, "runs": state.runs.summaries()})
            if state.refs_version != seen["refs"]:
                seen["refs"] = state.refs_version
                yield sse("references", references())
            if state.jobs.version != seen["jobs"]:
                seen["jobs"] = state.jobs.version
                yield sse("jobs", [j.info() for j in state.jobs.list()])
            tick += 1
            await asyncio.sleep(LIVE_TICK)
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


# ----------------------------------------------------------------------------
# Runs
# ----------------------------------------------------------------------------
@app.get("/api/runs", tags=["runs"])
def runs():
    return {"runs": state.runs.summaries()}


@app.get("/api/runs/{run}", tags=["runs"])
def run_detail(run: str):
    st = state.runs.get(run)
    return {**summary(st), "config": st.config, "env": st.env, "evals": st.evals, "checkpoints": st.checkpoints,
            "metric_keys": sorted(st.metrics)}


@app.get("/api/runs/{run}/events", tags=["runs"], summary="Raw events from byte offset")
def run_events(run: str, offset: int = 0):
    state.runs.get(run)  # checks that the run exists
    events, new_offset = read_events(MODELS / run / EVENTS_FILE, offset)
    return {"events": events, "offset": new_offset}


@app.get("/api/runs/{run}/metrics", tags=["runs"])
def run_metrics(run: str, keys: str = Query("", description="comma-separated keys; empty = all"),
                points: int = 400):
    st = state.runs.get(run)
    want = [k for k in keys.split(",") if k] or sorted(st.metrics)
    return {k: downsample(st.metrics.get(k, []), points) for k in want}


# ----------------------------------------------------------------------------
# Tracks, system, references, entrants
# ----------------------------------------------------------------------------
@app.get("/api/circuits", tags=["circuits"])
def circuits():
    return tracks.track_list()


@app.get("/api/circuits/{name}", tags=["circuits"])
def circuit(name: str):
    return tracks.track_data(name)


@app.get("/api/system", tags=["system"])
def system_stats():
    return system.system_stats()


@app.get("/api/references", tags=["system"], response_model=References)
def references():
    return {"ready": state.refs_ready, **state.refs}


@app.get("/api/race-entrants", tags=["tasks"], response_model=list[Entrant])
def race_entrants():
    out = [{"id": "autopilot_pro", "label": "Autopilot Pro", "note": "racing line", "color_key": "autopilot_pro"},
           {"id": "autopilot", "label": "Autopilot", "note": "centre line", "color_key": "autopilot"}]
    for r in state.runs.summaries():
        for m in r["models"]:
            out.append({"id": f"{r['name']}/{m}", "label": r["name"],
                        "note": "best_model" if m == "best_model" else "final", "color_key": r["name"]})
    return out


# ----------------------------------------------------------------------------
# Tasks and jobs
# ----------------------------------------------------------------------------
@app.get("/api/tasks", tags=["tasks"], response_model=list[TaskInfo])
def tasks(kind: str | None = None):
    return [t.info() for t in TASKS.values() if kind is None or t.kind == kind]


@app.post("/api/tasks/{task_id}/jobs", tags=["tasks"], response_model=JobInfo, status_code=201)
def submit(task_id: str, params: dict | None = Body(None)):
    return state.jobs.submit(task_id, params or {}).info()


@app.get("/api/jobs", tags=["tasks"], response_model=list[JobInfo])
def jobs(kind: str | None = None, task: str | None = None):
    return [j.info() for j in state.jobs.list(kind, task)]


@app.get("/api/jobs/{job_id}", tags=["tasks"], response_model=JobInfo)
def job(job_id: str):
    return state.jobs.get(job_id).info()


@app.get("/api/jobs/{job_id}/result", tags=["tasks"], response_model=TaskResult)
def job_result(job_id: str):
    j = state.jobs.get(job_id)
    if j.result is None:
        raise JobError(f"Job {job_id} has no result (status: {j.status}).", 409)
    return j.result


@app.delete("/api/jobs/{job_id}", tags=["tasks"], response_model=JobInfo)
def cancel(job_id: str):
    return state.jobs.cancel(job_id).info()


@app.get("/api/jobs/{job_id}/stream", tags=["tasks"], summary="Job progress (SSE, event 'job'); ends with the job")
async def job_stream(job_id: str, request: Request):
    j = state.jobs.get(job_id)

    async def gen():
        seen = -1
        while not shutdown.event.is_set() and not await request.is_disconnected():
            if j.version != seen:
                seen = j.version
                yield sse("job", j.info())
                if j.status in TERMINAL:
                    return
            await asyncio.sleep(0.2)
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


# ----------------------------------------------------------------------------
# Frontend (built: cd frontend && npm run build)
# ----------------------------------------------------------------------------
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")


@app.get("/{path:path}", include_in_schema=False)
def spa(path: str):
    if path.startswith("api/"):
        return JSONResponse({"error": "unknown address"}, status_code=404)
    f = FRONTEND_DIST / path
    if path and f.is_file() and FRONTEND_DIST in f.resolve().parents:
        return FileResponse(f)
    index = FRONTEND_DIST / "index.html"
    if index.exists():
        return FileResponse(index, headers={"Cache-Control": "no-cache"})
    return JSONResponse({"error": "Frontend is not built: cd frontend && npm install && npm run build"}, 503)
