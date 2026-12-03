# AI Racer – frontend

**Vue 3 + TypeScript + Vite**, charts with Chart.js, tracks and replays drawn on a canvas, routing with vue-router.

## Running

Normal use – the backend serves the built frontend by itself:

```
cd frontend
npm install          # first time only
npm run build        # -> dist/
cd ..
.venv\Scripts\python.exe -m backend     # http://localhost:8050
```

Development (changes show up right after saving):

```
.venv\Scripts\python.exe -m backend --no-browser    # API on :8050
cd frontend && npm run dev                          # http://localhost:5173, /api goes to :8050
```

## Structure of `src/`

| Folder / file | Contents |
|---|---|
| `api/types.ts` | types of the backend responses (runs, tasks, jobs, blocks) |
| `api/client.ts` | API calls, `runJob()` = start a task and wait for the result |
| `api/live.ts` | live data from `/api/live` (runs, computer load, references, jobs) |
| `blocks/` | a component for every result block type + `registry.ts` |
| `components/` | run card, form from JSON Schema, job progress, track picker |
| `views/` | the Training, Analyses and Race pages |
| `lib/` | formatting, run colours, track drawing, track loading |

## Adding things

The pages know nothing about particular analyses: the task catalogue (`/api/tasks`) supplies the parameters,
`ParamsForm` turns them into a form, and `ResultView` renders the result (`blocks`).
A new analysis on the backend shows up by itself. A new block **type** = a component in `blocks/`,
an entry in `blocks/registry.ts` and a type in `api/types.ts` (+ a function in `backend/blocks.py`).

Shareable links:
- `/race?track=Monza&go=1` – starts a race right away
- `/analyses/evolution?run=ppo_tabule&track=Spa&go=1` – starts an analysis right away
