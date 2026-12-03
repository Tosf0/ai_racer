"""Bloky výsledku úlohy - společný jazyk backendu a frontendu.

Každá úloha (analýza, závod, ...) vrací výsledek ve tvaru:
    {"title": str, "subtitle": str | None, "blocks": [blok, blok, ...]}

Blok je slovník s polem "type". Frontend má pro každý typ jednu komponentu (frontend/src/blocks/),
takže nová analýza, která skládá existující bloky, nepotřebuje ve frontendu žádnou změnu.
Nový typ bloku = nová funkce tady + nová komponenta ve frontendu (+ záznam v BLOCK_TYPES).

Formáty hodnot (pole "format" u sloupců, os a metrik) - formátuje je frontend:
    lap       čas kola v s -> 1:23.456          steps     kroky -> 2.50 M
    duration  doba v s -> 1 h 05 min            int       celé číslo s mezerami
    float     číslo na 2 desetinná místa         pct       podíl 0..1 -> 45 %
    delta     rozdíl času v s -> +1.23 s         text      beze změny

Barvy: data nenesou barvu, ale "color_key" (název běhu, "autopilot", "autopilot_pro", ...) - barvu
přidělí frontend, takže jeden běh má ve všech grafech a tabulkách stejnou barvu.
"group" u řady / řádku = název běhu -> frontend umí skrýt všechno, co patří ke skrytému běhu.
"""
from __future__ import annotations

from typing import Any

BLOCK_TYPES = ("metrics", "table", "line_chart", "bar_list", "note", "lap_replay", "race_replay")
FORMATS = ("lap", "steps", "duration", "int", "float", "pct", "delta", "text")


def result(title: str, blocks: list[dict], subtitle: str | None = None, **meta) -> dict:
    return {"title": title, "subtitle": subtitle, "blocks": blocks, **meta}


def metrics(items: list[dict], title: str | None = None) -> dict:
    """Dlaždice s čísly. item = {"label", "value", "format", "note"?}"""
    return {"type": "metrics", "title": title, "items": items}


def metric(label: str, value: Any, format: str = "text", note: str | None = None) -> dict:
    return {"label": label, "value": value, "format": format, "note": note}


def table(columns: list[dict], rows: list[dict], title: str | None = None, collapsed: bool = False,
          empty: str = "Žádná data.") -> dict:
    """Tabulka. column = {"key", "label", "format"}; row = {key: hodnota, ..., "group"?, "color_key"?}.
    Hodnota buňky je číslo/text (zformátuje se podle sloupce), nebo {"text": ..., "muted": bool}."""
    return {"type": "table", "title": title, "columns": columns, "rows": rows, "collapsed": collapsed,
            "empty": empty}


def column(key: str, label: str, format: str = "text") -> dict:
    return {"key": key, "label": label, "format": format}


def line_chart(title: str, series: list[dict], x: dict, y: dict, subtitle: str | None = None) -> dict:
    """Spojnicový graf. x/y = axis(...); series = series(...). Bod s y = None = mezera v čáře."""
    return {"type": "line_chart", "title": title, "subtitle": subtitle, "x": x, "y": y, "series": series}


def axis(label: str, format: str = "float", min: float | None = None, max: float | None = None) -> dict:
    return {"label": label, "format": format, "min": min, "max": max}


def series(label: str, points: list, color_key: str | None = None, group: str | None = None,
           dashed: bool = False) -> dict:
    return {"label": label, "points": points, "color_key": color_key or label, "group": group, "dashed": dashed}


def bar_list(title: str, items: list[dict], empty: str = "Žádná data.") -> dict:
    """Vodorovné pruhy (např. kde auta nejčastěji vyjížděla). item = {"label", "value"}"""
    return {"type": "bar_list", "title": title, "items": items, "empty": empty}


def note(text: str, tone: str = "info") -> dict:
    """Krátký text. tone = info | warning | error"""
    return {"type": "note", "text": text, "tone": tone}
