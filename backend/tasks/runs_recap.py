"""Analýza: přehled běhů - časy kol, dokončení kola a odměna v průběhu tréninku + tabulky."""
from pydantic import BaseModel, Field

from .. import blocks as B
from ..jobs import TaskContext, task
from ..services.runs import downsample, summary
from racer import track_info


class Params(BaseModel):
    runs: list[str] = Field(default_factory=list, title="Běhy", description="prázdné = všechny",
                            json_schema_extra={"x-source": "runs"})
    last_evals: int = Field(12, ge=1, le=200, title="Řádků tabulky na běh",
                            description="kolik posledních vyhodnocení každého běhu ukázat v tabulce")


@task("runs_recap", kind="analysis", title="Přehled běhů",
      description="Časy kol na testovacích tratích, dokončení kola a odměna v průběhu tréninku; "
                  "nejlepší kola proti autopilotům a tabulka posledních vyhodnocení.",
      params=Params, executor="inline")
def runs_recap(p: Params, ctx: TaskContext) -> dict:
    from .. import state  # inline úloha -> běží v serveru a čte jeho data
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
    steps_axis = B.axis("kroky tréninku", "steps", 0, max_x)
    blocks = []

    # časy kol na každé trati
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
            f"Čas kola – {name(t)}" + (" (netrénovaná trať)" if held else ""), series, steps_axis,
            B.axis("čas kola", "lap"),
            "na této trati se netrénuje – ukazuje, jestli AI umí jezdit i na neznámé trati · níž = rychlejší"
            if held else "kolo z místa při vyhodnocení · níž = rychlejší · mezera = auto nedojelo"))

    # dokončení kola (průměr přes trénované testovací tratě)
    series = []
    for s in states:
        pts = []
        for ev in s.evals:
            vals = [r["progress"] for r in ev["tracks"].values() if not r.get("heldout")]
            if vals:
                pts.append([ev["step"], sum(vals) / len(vals)])
        series.append(B.series(s.name, pts, group=s.name))
    blocks.append(B.line_chart("Dokončení kola", series, steps_axis, B.axis("% kola", "pct", 0, 1),
                               "průměr přes testovací tratě · 100 % = auto dojelo do cíle"))

    blocks.append(B.line_chart(
        "Průměrná odměna za jízdu",
        [B.series(s.name, downsample(s.metrics.get("rollout/ep_rew_mean", [])), group=s.name) for s in states],
        steps_axis, B.axis("odměna", "float"), "z tréninkových jízd (náhodný start) · výš = lépe"))
    ctx.progress(0.6)

    # nejlepší kola
    cols = [B.column("run", "Běh")] + [B.column(t, name(t) + (" *" if t in heldout else ""), "lap") for t in tracks]
    rows = [{"run": s.name, "group": s.name, "color_key": s.name, **sums[s.name]["best"]} for s in states]
    for key, label in (("autopilot", "Autopilot"), ("autopilot_pro", "Autopilot Pro")):
        if refs.get(key):
            rows.append({"run": label, "color_key": key, **{t: refs[key].get(t) for t in tracks}})
    blocks.append(B.table(cols, rows, "Nejlepší kolo (z místa)", empty="Zatím žádný běh."))

    # poslední vyhodnocení
    cols = [B.column("run", "Běh"), B.column("step", "Kroky", "steps")] + \
           [B.column(t, name(t), "lap") for t in tracks]
    rows = []
    for s in states:
        for ev in s.evals[-p.last_evals:]:
            row = {"run": s.name, "step": ev["step"], "group": s.name, "color_key": s.name}
            for t, r in ev["tracks"].items():
                row[t] = r["lap_time"] if r["finished"] else {
                    "text": f"{r.get('reason') or 'nedojel'} po {r['progress'] * 100:.0f} %", "muted": True}
            rows.append(row)
    rows.sort(key=lambda r: -r["step"])
    blocks.append(B.table(cols, rows, "Tabulka vyhodnocení", collapsed=True, empty="Zatím žádné vyhodnocení."))

    return B.result("Přehled běhů", blocks, f"{len(states)} běhů · {len(tracks)} testovacích tratí")
