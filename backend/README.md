# AI Racer – backend (FastAPI)

```
.venv\Scripts\python.exe -m backend          # http://localhost:8050 (+ opens the browser)
```

API documentation (live, with "try it out"): http://localhost:8050/docs

The server only reads what training writes (`models/<run>/events.jsonl`), so it does not affect training
in any way. Analyses and races are computed in 2 worker processes with low priority.

## Structure

| File | What it does |
|---|---|
| `app.py` | endpoints, live stream `/api/live`, serving the built frontend |
| `jobs.py` | **task standard**: `@task` registry, `JobManager` (queue, processes, progress, cancellation) |
| `blocks.py` | **result standard**: block types (`metrics`, `table`, `line_chart`, …) |
| `tasks/` | the individual tasks – what can be started (analyses, race) |
| `services/` | reading runs, tracks, models, computer load, autopilot reference times |

## Tasks and jobs

**Task** = a type of work with parameters. It has a `kind`: `analysis` | `race` | `training` (prepared, not used yet).
**Job** = one run of a task: `queued → running → done | error | cancelled`, progress 0–1, message, result.

```
GET    /api/tasks?kind=analysis      catalogue: id, title, description, JSON Schema of the parameters
POST   /api/tasks/{task}/jobs        start (body = parameters) -> job
GET    /api/jobs/{id}                status
GET    /api/jobs/{id}/stream         live progress (SSE, event "job"), ends with the job
GET    /api/jobs/{id}/result         result: {title, subtitle, blocks: [...]}
DELETE /api/jobs/{id}                cancel (a running job ends at its next ctx.progress())
```

### New analysis = one file

`backend/tasks/my_analysis.py`:

```python
from pydantic import BaseModel, Field
from .. import blocks as B
from ..jobs import TaskContext, task

class Params(BaseModel):
    run: str = Field(title="Run", json_schema_extra={"x-source": "runs"})
    laps: int = Field(3, ge=1, le=10, title="Laps")

@task("my_analysis", kind="analysis", title="My analysis", description="What it shows.", params=Params)
def my_analysis(p: Params, ctx: TaskContext) -> dict:
    for i in range(p.laps):
        ctx.progress(i / p.laps, f"lap {i + 1}")   # progress + cancellation check
    return B.result("My analysis", [
        B.metrics([B.metric("Best lap", 95.3, "lap")]),
        B.line_chart("Speed", [B.series(p.run, [[0, 120], [100, 180]], group=p.run)],
                     B.axis("distance [m]", "int"), B.axis("km/h", "int")),
    ])
```

…and add its import to `backend/tasks/__init__.py`. The frontend shows it in the **Analyses** tab by itself,
generates the form from `Params` and renders the result. Nothing changes in the frontend as long as the
analysis uses existing block types.

- `executor="process"` (default) – runs in a worker process; suitable for simulations.
- `executor="inline"` – runs in a server thread; only for quick reads of server data (`state.runs`).
- `ctx.shared["refs"]` – autopilot reference times.
- An error for the user: `raise ValueError("an understandable message")`.

### JSON Schema extensions for the form

| `json_schema_extra` | Form |
|---|---|
| `{"x-source": "runs"}` | run picker (a checkbox list for `list[str]`) |
| `{"x-source": "tracks"}` | track picker |
| `{"x-source": "race_entrants"}` | drivers (autopilots + models) |
| `{"x-options": [{"value": 1.0, "label": "Dry"}, …]}` | fixed choice with labels |

Numbers (`ge`/`le` → min/max), `bool` (checkbox) and text work by themselves.

## Result blocks

See `blocks.py`. Data carry no colours but a `color_key` (run name / `autopilot`); the frontend assigns the
colour – a run has the same colour everywhere. `group` = run name → the frontend can hide everything that
belongs to a run.

| Type | Used for |
|---|---|
| `metrics` | number tiles |
| `table` | table (cell = a value, or `cell(value, tone="purple"|"green"|"yellow"|…, strike, suffix)`), optionally collapsed |
| `line_chart` | line chart, `None` in the data = a gap |
| `bar_list` | horizontal bars (e.g. where cars went off); `format` = "count" or a value format |
| `note` | short text (`info` / `warning` / `error`) |
| `lap_replay` | replay of test laps (training evolution) |
| `race_replay` | race replay |

Value formats: `lap`, `steps`, `duration`, `int`, `float`, `pct`, `delta`, `time`, `text`.

## Runs and live data

```
GET /api/live                     SSE: system (2 s), runs / references / jobs (on change)
GET /api/runs                     summary of all runs
GET /api/runs/{run}               detail: settings, all evaluations, checkpoints
GET /api/runs/{run}/events        raw events (?offset= -> only new ones)
GET /api/runs/{run}/metrics       metric history (?keys=time/fps,rollout/ep_rew_mean)
```

Run log format: `racer/runlog.py`. Older runs without `events.jsonl` are converted by the server at start
(`migrate_logs.py`) once they have finished.

## Future: launching training

A task with `kind="training"` is enough: it starts `train.py` as a separate process with the settings from
the form (all run settings are already in `run_started.config`) and reports progress from its `events.jsonl`.
Stopping = `DELETE /api/jobs/{id}`.
