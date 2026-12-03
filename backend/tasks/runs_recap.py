"""Analysis: runs recap - lap times, lap completion and reward over the course of training + tables."""
from pydantic import BaseModel, Field

from .. import blocks as B
from ..jobs import TaskContext, task
from ..services.runs import downsample, summary
from racer import track_info


class Params(BaseModel):
    runs: list[str] = Field(default_factory=list, title="Runs", description="empty = all",
                            json_schema_extra={"x-source": "runs"})
    last_evals: int = Field(12, ge=1, le=200, title="Table rows per run",
                            description="how many of the latest evaluations of each run to show in the table")


@task("runs_recap", kind="analysis", title="Runs recap",
      description="Lap times on the test tracks, lap completion and reward over the course of training; "
                  "best laps against the autopilots and a table of the latest evaluations.",
      params=Params, executor="inline")
def runs_recap(p: Params, ctx: TaskContext) -> dict:
    from .. import state  # inline task -> runs in the server and reads its data
    states = [s for s in state.runs.states() if not p.runs or s.name in p.runs]
    refs = ctx.shared.get("refs", {})
    info = track_info()
    name = lambda t: info.get(t, {}).get("name", t)
    sums = {s.name: summary(s) for s in states}
    tracks: list[str] = []
    for s in states:
        tracks += [t for t in sums[s.name]["tracks"] if t not in tracks]
    heldout = {t for s in states for t in sums[s.name]["heldout"]}
    max_x = max([sums[s.name]["total_steps"] or s.step for s in states] + [1])
    steps_axis = B.axis("training steps", "steps", 0, max_x)
    blocks = []

    # lap times on every track
    for t in tracks:
        series = []
        for s in states:
            pts = [[ev["step"], ev["tracks"][t]["lap_time"] if ev["tracks"][t]["finished"] else None]
                   for ev in s.evals if t in ev["tracks"]]
            if pts:
                series.append(B.series(s.name, pts, group=s.name))
        for key, label in (("autopilot", "Autopilot"), ("autopilot_pro", "Autopilot Pro")):
            ref = refs.get(key, {}).get(t)
            if ref is not None:
                series.append(B.series(label, [[0, ref], [max_x, ref]], color_key=key, dashed=True))
        held = t in heldout
        blocks.append(B.line_chart(
            f"Lap time – {name(t)}" + (" (untrained track)" if held else ""), series, steps_axis,
            B.axis("lap time", "lap"),
            "no training on this track – shows whether the AI can drive an unknown track · lower = faster"
            if held else "standing-start lap at evaluation · lower = faster · gap = the car did not finish"))

    # lap completion (average over the trained test tracks)
    series = []
    for s in states:
        pts = []
        for ev in s.evals:
            vals = [r["progress"] for r in ev["tracks"].values() if not r.get("heldout")]
            if vals:
                pts.append([ev["step"], sum(vals) / len(vals)])
        series.append(B.series(s.name, pts, group=s.name))
    blocks.append(B.line_chart("Lap completion", series, steps_axis, B.axis("% of lap", "pct", 0, 1),
                               "average over the test tracks · 100 % = the car reached the finish"))

    blocks.append(B.line_chart(
        "Average reward per run",
        [B.series(s.name, downsample(s.metrics.get("rollout/ep_rew_mean", [])), group=s.name) for s in states],
        steps_axis, B.axis("reward", "float"), "from training runs (random start) · higher = better"))
    ctx.progress(0.6)

    # best laps
    cols = [B.column("run", "Run")] + [B.column(t, name(t) + (" *" if t in heldout else ""), "lap") for t in tracks]
    rows = [{"run": s.name, "group": s.name, "color_key": s.name, **sums[s.name]["best"]} for s in states]
    for key, label in (("autopilot", "Autopilot"), ("autopilot_pro", "Autopilot Pro")):
        if refs.get(key):
            rows.append({"run": label, "color_key": key, **{t: refs[key].get(t) for t in tracks}})
    blocks.append(B.table(cols, rows, "Best lap (standing start)", empty="No runs yet."))

    # latest evaluations
    cols = [B.column("run", "Run"), B.column("step", "Steps", "steps")] + \
           [B.column(t, name(t), "lap") for t in tracks]
    rows = []
    for s in states:
        for ev in s.evals[-p.last_evals:]:
            row = {"run": s.name, "step": ev["step"], "group": s.name, "color_key": s.name}
            for t, r in ev["tracks"].items():
                row[t] = r["lap_time"] if r["finished"] else {
                    "text": f"{r.get('reason') or 'did not finish'} at {r['progress'] * 100:.0f} %", "muted": True}
            rows.append(row)
    rows.sort(key=lambda r: -r["step"])
    blocks.append(B.table(cols, rows, "Evaluations", collapsed=True, empty="No evaluations yet."))

    return B.result("Runs recap", blocks, f"{len(states)} runs · {len(tracks)} test tracks")
