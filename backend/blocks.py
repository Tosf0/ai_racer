"""Task result blocks - the common language of the backend and frontend.

Every task (analysis, race, ...) returns a result in the form:
    {"title": str, "subtitle": str | None, "blocks": [block, block, ...]}

A block is a dict with a "type" field. The frontend has one component per type (frontend/src/blocks/),
so a new analysis that combines existing blocks needs no change in the frontend.
New block type = a new function here + a new component in the frontend (+ an entry in BLOCK_TYPES).

Value formats (the "format" field of columns, axes and metrics) - formatted by the frontend:
    lap       lap time in s -> 1:23.456          steps     steps -> 2.50 M
    duration  duration in s -> 1 h 05 min        int       integer with thousands separators
    float     number with 2 decimals             pct       fraction 0..1 -> 45 %
    delta     time difference in s -> +1.23 s    text      unchanged
    time      segment time in s -> 38.123 (from a minute on like lap: 1:38.123)

Colours: data carry no colour but a "color_key" (run name, "autopilot", "autopilot_pro", ...) - the colour
is assigned by the frontend, so a run has the same colour in all charts and tables.
"group" of a series / row = run name -> the frontend can hide everything that belongs to a hidden run.
"""
from __future__ import annotations

from typing import Any

BLOCK_TYPES = ("metrics", "table", "line_chart", "bar_list", "note", "lap_replay", "race_replay", "track_map")
FORMATS = ("lap", "steps", "duration", "int", "float", "pct", "delta", "time", "text")
TONES = ("purple", "green", "yellow", "good", "bad")  # table cell colours (purple/green/yellow like F1 timing)


def result(title: str, blocks: list[dict], subtitle: str | None = None, **meta) -> dict:
    return {"title": title, "subtitle": subtitle, "blocks": blocks, **meta}


def metrics(items: list[dict], title: str | None = None) -> dict:
    """Number tiles. item = {"label", "value", "format", "note"?}"""
    return {"type": "metrics", "title": title, "items": items}


def metric(label: str, value: Any, format: str = "text", note: str | None = None) -> dict:
    return {"label": label, "value": value, "format": format, "note": note}


def table(columns: list[dict], rows: list[dict], title: str | None = None, collapsed: bool = False,
          empty: str = "No data.") -> dict:
    """Table. column = {"key", "label", "format"}; row = {key: value, ..., "group"?, "color_key"?}.
    A cell value is a number/text (formatted by the column), or cell(...) - with a colour, note etc."""
    return {"type": "table", "title": title, "columns": columns, "rows": rows, "collapsed": collapsed,
            "empty": empty}


def cell(value: Any = None, text: str | None = None, tone: str | None = None, muted: bool = False,
         strike: bool = False, suffix: str | None = None) -> dict:
    """Table cell with extras. value is formatted by the column (or text is shown as is);
    tone = colour (TONES), strike = strike through (e.g. an invalid lap), suffix = small text after the value."""
    assert tone is None or tone in TONES, tone
    return {"value": value, "text": text, "tone": tone, "muted": muted, "strike": strike, "suffix": suffix}


def column(key: str, label: str, format: str = "text") -> dict:
    return {"key": key, "label": label, "format": format}


def line_chart(title: str, series: list[dict], x: dict, y: dict, subtitle: str | None = None) -> dict:
    """Line chart. x/y = axis(...); series = series(...). A point with y = None = a gap in the line."""
    return {"type": "line_chart", "title": title, "subtitle": subtitle, "x": x, "y": y, "series": series}


def axis(label: str, format: str = "float", min: float | None = None, max: float | None = None) -> dict:
    return {"label": label, "format": format, "min": min, "max": max}


def series(label: str, points: list, color_key: str | None = None, group: str | None = None,
           dashed: bool = False) -> dict:
    return {"label": label, "points": points, "color_key": color_key or label, "group": group, "dashed": dashed}


def bar_list(title: str, items: list[dict], empty: str = "No data.", format: str = "count") -> dict:
    """Horizontal bars (e.g. where cars went off most often). item = {"label", "value"}
    format = "count" (a count -> "12x") or any of FORMATS."""
    return {"type": "bar_list", "title": title, "items": items, "empty": empty, "format": format}


def track_map(title: str, track: str, layers: list[dict], subtitle: str | None = None) -> dict:
    """Map of the track with coloured segments (e.g. sectors). The frontend draws the track itself (from /api/tracks),
    the block carries only the segments. layers = [layer(...)] - the user switches between them."""
    return {"type": "track_map", "title": title, "subtitle": subtitle, "track": track, "layers": layers}


def map_layer(id: str, label: str, segments: list[dict]) -> dict:
    """A set of consecutive segments of the track. segment = {"label", "from", "to" (m), "path", "start"}
    - see services.tracks.segment_geometry()."""
    return {"id": id, "label": label, "segments": segments}


def note(text: str, tone: str = "info") -> dict:
    """Short text. tone = info | warning | error"""
    return {"type": "note", "text": text, "tone": tone}
