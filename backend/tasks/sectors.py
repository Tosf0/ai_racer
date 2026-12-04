"""F1-style sector times: 3 equal-length sectors + one mini-sector per corner.

Every entrant drives `laps` laps from a standing start (lap 1 = grid start, the rest are flying laps).
The time a sector boundary is crossed is interpolated linearly between simulation steps
(step 0.05 s -> ~ms precision). Colours as in F1: purple = fastest overall, green = personal best,
yellow = slower.
"""
import numpy as np
from pydantic import BaseModel, Field

from .. import blocks as B
from ..jobs import TaskContext, task
from ..services.tracks import corners, segment_geometry
from .race import _make_car
from racer import available_tracks, track_info

TIME_LIMIT_PER_LAP = 300.0
MIN_MINI_SECTOR = 150.0  # m - a shorter segment (chicane) is merged with its neighbour


class Params(BaseModel):
    track: str = Field("Spa", title="Track", json_schema_extra={"x-source": "tracks"})
    laps: int = Field(2, ge=1, le=5, title="Laps", description="lap 1 is a standing start, the rest are flying laps")
    entrants: list[str] = Field(["autopilot_pro", "autopilot"], min_length=1, title="Drivers",
                                json_schema_extra={"x-source": "race_entrants"})


def _drive(car: dict, laps: int, ctx: TaskContext, done_before: int, total: int) -> dict:
    """Drive one entrant -> time and distance travelled at every step."""
    env = car["env"]
    dt, length = env.cfg.dt, env.track.length
    ts, ps, offs = [0.0], [0.0], [False]
    for step in range(int(laps * TIME_LIMIT_PER_LAP / dt)):
        if "model" in car:
            action, _ = car["model"].predict(car["obs"], deterministic=True)
        else:
            action = car["pilot"].act(env.car, env.pos)
        car["obs"], _, term, trunc, _ = env.step(action)
        ts.append(env.time)
        ps.append(env.progress)
        offs.append(bool(env.offtrack))
        if env.progress >= laps * length or term or trunc:
            break
        if env.car.speed < 2.0 and env.time > 10 and step % 20 == 0 and _stuck(ts, ps):
            break
        if step % 500 == 0:
            ctx.progress((done_before + min(env.progress / (laps * length), 1)) / total,
                         f"{car['label']} · {env.progress / 1000:.1f} km")
    # furthest point reached (ignore reversing) -> time of the first pass through every point
    return {"t": np.array(ts), "p": np.maximum.accumulate(np.array(ps)), "off": np.array(offs)}


def _stuck(ts: list, ps: list) -> bool:
    """Standing still for the last 5 s (moved < 10 m)."""
    k = int(5.0 / (ts[1] - ts[0])) if len(ts) > 1 else 0
    return len(ps) > k > 0 and ps[-1] - ps[-k] < 10.0


def _cross_times(run: dict, marks: np.ndarray) -> np.ndarray:
    """Time of the first pass through every distance in `marks` (NaN = never got there)."""
    t, p = run["t"], run["p"]
    out = np.full(len(marks), np.nan)
    ok = marks <= p[-1]
    out[ok] = np.interp(marks[ok], p, t)  # p is non-decreasing; plateaus (standing) take the first time
    return out


def _mini_bounds(name: str, length: float) -> list[tuple[float, float, str]]:
    """Mini-sectors: boundaries in the middle of the straights between corners -> each segment = braking,
    corner, exit."""
    cs = corners(name)
    if not cs:
        return [(0.0, length, "whole lap")]
    cuts = [0.0]
    for a, b in zip(cs, cs[1:] + [{"entry_s": cs[0]["entry_s"] + length}]):
        mid = (a["entry_s"] + a["length"] + b["entry_s"]) / 2 % length
        cuts.append(mid)
    cuts = sorted(set(round(c, 1) for c in cuts)) + [length]
    merged = [cuts[0]]
    for c in cuts[1:]:
        if c - merged[-1] < MIN_MINI_SECTOR and c != length:
            continue
        merged.append(c)
    if len(merged) > 2 and merged[-1] - merged[-2] < MIN_MINI_SECTOR:
        merged.pop(-2)
    out = []
    for a, b in zip(merged, merged[1:]):
        inside = [c for c in cs if a <= (c["entry_s"] + c["length"] / 2) % length < b]
        label = " + ".join(f"T{c['n']}" for c in inside) if inside else "straight"
        out.append((a, b, label))
    return out


@task("sectors", kind="analysis", title="Sector times",
      description="Times in 3 sectors and in mini-sectors around every corner – exactly where a model "
                  "loses time to the autopilots. Purple = fastest, green = personal best.",
      params=Params)
def sectors(p: Params, ctx: TaskContext) -> dict:
    if p.track not in available_tracks():
        raise ValueError(f"Unknown track: {p.track}")
    entrants = list(dict.fromkeys(p.entrants))
    ctx.progress(0, "loading models")
    cars = [_make_car(e, p.track, p.laps, 1.0) for e in entrants]
    length = cars[0]["env"].track.length
    runs = {}
    for i, c in enumerate(cars):
        runs[c["id"]] = _drive(c, p.laps, ctx, i, len(cars))
    ctx.progress(1, "computing sectors")

    sec_bounds = [(length * k / 3, length * (k + 1) / 3, f"S{k + 1}") for k in range(3)]
    mini = _mini_bounds(p.track, length)

    # segment times: data[id][lap] = [(segment time, off track?) ...]
    def split(run, bounds):
        laps = []
        for lap in range(p.laps):
            off = lap * length
            marks = np.array([off + bounds[0][0]] + [off + b for _, b, _ in bounds])
            tc = _cross_times(run, marks)
            segs = []
            for k, (a, b, _) in enumerate(bounds):
                dt = tc[k + 1] - tc[k]
                m = (run["p"] >= off + a) & (run["p"] <= off + b)
                segs.append((float(dt), bool(run["off"][m].any())))
            laps.append(segs)
        return laps

    sec = {cid: split(r, sec_bounds) for cid, r in runs.items()}
    mins = {cid: split(r, mini) for cid, r in runs.items()}
    label = {c["id"]: c["label"] for c in cars}
    color = {c["id"]: c["color_key"] for c in cars}

    def lap_time(cid, lap):
        ts = [t for t, _ in sec[cid][lap]]
        return float(sum(ts)) if all(np.isfinite(ts)) else np.nan

    def lap_valid(cid, lap):
        return not any(o for _, o in mins[cid][lap])

    # personal bests and best lap (valid laps only - no excursion off track)
    def best_of(data, cid, k):
        vals = [data[cid][lap][k][0] for lap in range(p.laps) if not data[cid][lap][k][1]]
        vals = [v for v in vals if np.isfinite(v)]
        return min(vals) if vals else np.nan

    blocks = []
    blocks.append(B.track_map(
        "Where the sectors are", p.track,
        [B.map_layer("sectors", "3 sectors",
                     [segment_geometry(p.track, a, b, n) for a, b, n in sec_bounds]),
         B.map_layer("mini", f"{len(mini)} mini-sectors",
                     [segment_geometry(p.track, a, b, n) for a, b, n in mini])],
        "sectors are thirds of the track length; a mini-sector covers braking, corner and exit of one corner "
        "(its boundaries lie in the middle of the straights)"))
    tiles = []
    for cid in entrants:
        laps_ok = [lap_time(cid, l) for l in range(p.laps) if lap_valid(cid, l) and np.isfinite(lap_time(cid, l))]
        ideal = sum(best_of(mins, cid, k) for k in range(len(mini)))
        tiles.append(B.metric(label[cid], min(laps_ok) if laps_ok else None, "lap",
                              f"ideal lap {_fmt_lap(ideal)}" if np.isfinite(ideal) else "lap not finished"))
    blocks.append(B.metrics(tiles, "Best lap · ideal lap = sum of the best mini-sectors"))

    # --- sector table: row = entrant x lap ---
    cols = [B.column("who", "Driver"), B.column("lap", "Lap")] + \
           [B.column(n, n, "time") for *_, n in sec_bounds] + [B.column("time", "Lap time", "lap")]
    rows = []
    best_lap = {cid: min([lap_time(cid, l) for l in range(p.laps) if lap_valid(cid, l)] or [np.nan])
                for cid in entrants}
    sec_pb = {cid: [best_of(sec, cid, k) for k in range(3)] for cid in entrants}
    sec_best = [np.nanmin([sec_pb[c][k] for c in entrants] + [np.inf]) for k in range(3)]
    lap_best = np.nanmin(list(best_lap.values()) + [np.inf])
    for cid in entrants:
        for lap in range(p.laps):
            row = {"who": label[cid], "lap": f"{lap + 1}" + (" (standing)" if lap == 0 else ""),
                   "color_key": color[cid], "group": color[cid]}
            for k, (*_, n) in enumerate(sec_bounds):
                t, off = sec[cid][lap][k]
                row[n] = _tone_cell(t, off, sec_best[k], sec_pb[cid][k])
            lt = lap_time(cid, lap)
            row["time"] = _tone_cell(lt, not lap_valid(cid, lap), lap_best, best_lap[cid])
            rows.append(row)
    blocks.append(B.table(cols, rows, "Sectors (thirds of the track length)"))

    # --- mini-sectors: best time of every entrant, gap to the fastest ---
    mcols = [B.column("seg", "Segment"), B.column("km", "From km")] + \
            [B.column(cid, label[cid], "time") for cid in entrants]
    mrows = []
    loss = {cid: [] for cid in entrants}
    for k, (a, b, name) in enumerate(mini):
        pb = {cid: best_of(mins, cid, k) for cid in entrants}
        finite = [v for v in pb.values() if np.isfinite(v)]
        best = min(finite) if finite else np.nan
        row = {"seg": name, "km": f"{a / 1000:.2f}"}
        for cid in entrants:
            v = pb[cid]
            if not np.isfinite(v):
                row[cid] = None
                continue
            d = v - best
            row[cid] = B.cell(round(v, 3), tone="purple" if d <= 1e-6 else None,
                              suffix=None if d <= 1e-6 else f"+{d:.2f}")
            loss[cid].append((d, name, a))
        mrows.append(row)
    blocks.append(B.table(mcols, mrows, f"Mini-sectors ({len(mini)} segments by corner) · best time "
                                        f"of every driver, +gap to the fastest"))

    # --- where each entrant loses the most ---
    for cid in entrants:
        top = sorted(loss[cid], reverse=True)[:8]
        if top and top[0][0] > 0.05:
            blocks.append(B.bar_list(f"{label[cid]} · biggest losses to the fastest",
                                     [{"label": f"{n} (km {a / 1000:.2f})", "value": round(d, 3)}
                                      for d, n, a in top if d > 0.05], format="delta"))

    # --- gap to the fastest lap along the whole lap (like the F1 TV graphic) ---
    ref_id = min(entrants, key=lambda c: best_lap[c] if np.isfinite(best_lap[c]) else np.inf)
    if np.isfinite(best_lap[ref_id]):
        grid = np.arange(0, length, 25.0)
        def lap_curve(cid):
            lap = int(np.nanargmin([lap_time(cid, l) if lap_valid(cid, l) else np.nan for l in range(p.laps)])) \
                if np.isfinite(best_lap[cid]) else p.laps - 1
            tc = _cross_times(runs[cid], grid + lap * length)
            return tc - tc[0]
        ref = lap_curve(ref_id)
        series = []
        for cid in entrants:
            d = lap_curve(cid) - ref
            series.append(B.series(label[cid], [[round(float(x) / 1000, 3), None if not np.isfinite(v) else round(float(v), 3)]
                                                for x, v in zip(grid, d)], color_key=color[cid], group=color[cid]))
        blocks.append(B.line_chart("Time lost over the lap", series, B.axis("Distance [km]", "float"),
                                   B.axis("Gap [s]", "delta"),
                                   f"against the fastest lap ({label[ref_id]}); best valid lap of every "
                                   f"driver; line going up = losing time"))

    name = track_info(p.track)["name"]
    laps = "lap" if p.laps == 1 else "laps"
    return B.result(f"Sector times · {name}", blocks,
                    f"{p.laps} {laps} · purple = fastest, green = personal best, "
                    f"struck through = off track (invalid)")


def _tone_cell(t: float, off: bool, overall: float, personal: float):
    if not np.isfinite(t):
        return None
    if off:
        return B.cell(round(t, 3), muted=True, strike=True)
    tone = "purple" if t <= overall + 1e-6 else "green" if t <= personal + 1e-6 else "yellow"
    return B.cell(round(t, 3), tone=tone)


def _fmt_lap(s: float) -> str:
    m = int(s // 60)
    return f"{m}:{s - 60 * m:06.3f}"
