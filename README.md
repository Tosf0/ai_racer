# AI Racer

A reinforcement-learning racing driver. A PPO agent (Stable-Baselines3) learns to drive a car with simplified
tyre physics around real race tracks, and tries to beat two hand-written reference drivers. A web dashboard
shows training progress, runs analyses and replays races between the trained models.

**Stack:** Python 3.12 · Gymnasium · Stable-Baselines3 (PyTorch) · FastAPI · Vue 3 + TypeScript + Vite · Chart.js

## How it works

- **Simulation** (`racer/`): a Gymnasium environment with a bicycle-model car. It models tyre grip as a
  friction circle (braking and cornering share the same grip), downforce, drag and engine power. A `grip`
  factor simulates wet weather.
- **Tracks** (`tracks/`): 25 real circuits (Spa, Monza, Silverstone, …) from the
  [TUMFTM racetrack database](https://github.com/TUMFTM/racetrack-database) (LGPL-3.0).
- **What the agent sees:** distance rays to the track edges, speed, slip, yaw rate, steering angle, heading
  relative to the track and grip usage. Optional "braking boards" add the distance, direction and sharpness
  of the next corners. Since v8 a curvature lookahead (`LOOKAHEAD` in `train.py`) adds the track shape
  ahead: the track up to 300 m ahead is cut into 12 bins and each gives its sharpest curvature (+ left,
  - right, log scale of the radius). The two boards summarise single corners, so v7 could not tell how they
  follow each other: it crashed where a corner leads straight into a tighter one (Montreal T1-T2, Bahrain T10).
- **What it controls:** steering and a single throttle/brake pedal. With `steer_mode="grip"` (the default for
  new runs) the steering range shrinks with speed, like power steering: full lock always means 1.5x the
  available grip, so the agent does not have to hit tiny fractions of the range at 300 km/h.
- **Reward:** since v7 the time gained or lost against Autopilot Pro in every step (its flying-lap time
  profile, `racer/reference.py`): 0 at Pro's pace, so a second counts the same in a hairpin and on a straight,
  and over a lap the reward is Pro's lap time minus the agent's. Time is rewarded, not Pro's line, so the agent
  may find a faster way. Up to v6: metres driven along the track minus elapsed time. Leaving the track or
  stopping is penalised.
- **Reference drivers:**
  - *Autopilot* follows the centre line, with speed computed from the corner radius.
  - *Autopilot Pro* drives a minimum-curvature racing line with a physics-based speed profile.
- **Evaluation:** every 250k steps the agent drives a standing-start lap on the test tracks. The best
  model is kept. Four tracks are never used for training: two validation tracks (Red Bull Ring, Brands Hatch)
  help pick the best model, two test tracks (Silverstone, Montreal) only show whether the agent can drive
  a track it has never seen.

## Requirements

- Windows, Linux or macOS with **Python 3.12**
- **Node.js 22+** (only to build the dashboard frontend)
- An NVIDIA GPU is optional: training runs on the CPU, because the network is small.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate                 # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt        # PyTorch is installed from the CUDA 12.8 index

cd frontend
npm install
npm run build                          # builds the dashboard into frontend/dist
cd ..
```

Check that the simulation works:

```bash
python selftest.py
```

## Usage

### Train

```bash
python train.py                                    # settings at the top of train.py
python train.py --name my_run --tracks Spa,Monza   # only some tracks (default: all except the held-out ones)
python train.py --name no_boards --no-markers      # without braking boards
```

On a 16-thread CPU, 20 M steps take about 30 minutes (28 parallel simulations, ~10k steps/s).

**Picking `best_model`.** Every `EVAL_EVERY` steps the model drives test laps - every test track from three
standing starts (start line, 1/3 and 2/3 of the lap; `EVAL_STARTS`), all of them at once. Tracks:
the trained `EVAL_TRACKS` (Spa, Monza) and the validation tracks (`VALIDATION_TRACKS`: Red Bull Ring, Brands Hatch -
never trained on) pick the model; `INFO_TRACKS` (Bahrain - trained, with the r 14 m hairpin T10) and the pure test
tracks (Silverstone, Montreal) are information only. The best model is the one that
1) finishes the most counting laps, 2) has the smallest mean gap to Autopilot Pro in % (so a long track does not
outweigh a short one), 3) gets furthest on the unfinished ones. The dashboard shows the lap from the start line.
History: up to v3 the sum of lap times on the trained tracks; v4/v5 one lap per track, one validation track
(Red Bull Ring) and one test track (Silverstone); v5.1 4 + 2 of them and 19 training tracks; v6 Bahrain picked too -
one lucky lap through its T10 decided the choice, hence 3 start points and Bahrain as information only in v7.

**Hardware settings are per computer**, in `machine.toml` (not in git). Without it, `train.py` picks
values from the CPU thread count. To tune a new computer:

```bash
copy machine.example.toml machine.toml   # then edit; or run bench_speed.py and paste its suggestion
python bench_speed.py                    # measures steps/s for several settings (~5 min)
```

Keys: `n_envs` (parallel simulations), `device`, `torch_threads`, `priority` (`below_normal` when you
work on the same computer) and `cpu_cores` (use only the last N threads). `--envs` and `--machine <file>`
override it for one run.
Each run writes to `models/<name>/`:

| File | Content |
|---|---|
| `events.jsonl` | Structured log of the whole run: config, metrics, evaluations, checkpoints, end state |
| `train.log` | The same for humans |
| `best_model.zip`, `final_model.zip`, `checkpoints/` | Trained models |
| `eval_traj/` | Trajectory of every evaluation lap (used for replays) |

TensorBoard logs are also written to `logs/` (`tensorboard --logdir logs`).

### Dashboard

```bash
python -m backend                      # http://localhost:8050 (opens the browser)
```

- **Training**: live status of all runs, lap times compared with the autopilots, and charts.
- **Analyses**: e.g. *Training evolution*, which replays every evaluation lap of a run at once, from
  the first crashes to the best model, or *Sector times*: 3 sectors and a mini-sector per corner, with
  F1 colours (purple = fastest, green = personal best), showing exactly where a model loses time.
- **Race**: pick a track, the number of laps, the weather and the drivers (autopilots and trained
  models). The server simulates the race and the browser replays it.

The dashboard only reads `models/`, so it can run while you train. API docs: http://localhost:8050/docs

### Drive yourself / watch the AI

```bash
python drive.py                        # drive with arrows/WASD or a gamepad; P switches to the autopilot
python watch.py models\my_run\best_model.zip --track Monza --laps 3
```

## Project structure

```
racer/            simulation: car physics, tracks, environment, autopilots, racing line, run log
train.py          PPO training
backend/          FastAPI dashboard server: tasks/jobs, analyses, races, live data
frontend/         Vue 3 + TypeScript + Vite dashboard
tracks/           track data (CSV) + display names (tracks.json)
drive.py          drive the car yourself (pygame)
watch.py          watch a trained model race the autopilot (pygame)
selftest.py       quick environment check
bench_speed.py    measure training speed for different CPU/GPU/thread settings
migrate_logs.py   convert runs from before events.jsonl into the new log format
```

## Extending

- **New analysis:** add one file in `backend/tasks/` with a `@task` function. It returns result blocks
  (tables, charts, replays), and the dashboard builds its form and renders it with no frontend changes.
  See [backend/README.md](backend/README.md).
- **Frontend development:** see [frontend/README.md](frontend/README.md).
- **New track:** copy a CSV in the TUMFTM format into `tracks/` (optionally add a display name to
  `tracks/tracks.json`), then run `python selftest.py --all-tracks`.

## License

The track data comes from the TUMFTM racetrack database and is licensed under LGPL-3.0
(see `tracks/LICENSE_TUMFTM.txt`).
