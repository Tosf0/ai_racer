# AI Racer – backend (FastAPI)

```
.venv\Scripts\python.exe -m backend          # http://localhost:8050 (+ otevře prohlížeč)
```

API dokumentace (živá, včetně vyzkoušení): http://localhost:8050/docs

Server jen čte, co zapisuje trénink (`models/<běh>/events.jsonl`), takže trénink nijak neovlivní.
Analýzy a závody počítá ve 2 pracovních procesech s nízkou prioritou.

## Struktura

| Soubor | Co dělá |
|---|---|
| `app.py` | endpointy, živý proud `/api/live`, servírování sestaveného frontendu |
| `jobs.py` | **standard úloh**: registr `@task`, `JobManager` (fronta, procesy, průběh, zrušení) |
| `blocks.py` | **standard výsledků**: typy bloků (`metrics`, `table`, `line_chart`, …) |
| `tasks/` | jednotlivé úlohy – co jde spustit (analýzy, závod) |
| `services/` | čtení běhů, tratě, modely, vytížení PC, referenční časy autopilotů |

## Úlohy a joby

**Úloha** (task) = typ práce s parametry. Má `kind`: `analysis` | `race` | `training` (připraveno, zatím nepoužito).
**Job** = jedno spuštění úlohy: `queued → running → done | error | cancelled`, průběh 0–1, zpráva, výsledek.

```
GET    /api/tasks?kind=analysis      katalog: id, název, popis, JSON Schema parametrů
POST   /api/tasks/{task}/jobs        spustit (tělo = parametry) -> job
GET    /api/jobs/{id}                stav
GET    /api/jobs/{id}/stream         průběh živě (SSE, událost "job"), končí s jobem
GET    /api/jobs/{id}/result         výsledek: {title, subtitle, blocks: [...]}
DELETE /api/jobs/{id}                zrušit (běžící skončí při nejbližším ctx.progress())
```

### Nová analýza = jeden soubor

`backend/tasks/muj_rozbor.py`:

```python
from pydantic import BaseModel, Field
from .. import blocks as B
from ..jobs import TaskContext, task

class Params(BaseModel):
    run: str = Field(title="Běh", json_schema_extra={"x-source": "runs"})
    laps: int = Field(3, ge=1, le=10, title="Počet kol")

@task("muj_rozbor", kind="analysis", title="Můj rozbor", description="Co to ukáže.", params=Params)
def muj_rozbor(p: Params, ctx: TaskContext) -> dict:
    for i in range(p.laps):
        ctx.progress(i / p.laps, f"kolo {i + 1}")   # průběh + kontrola zrušení
    return B.result("Můj rozbor", [
        B.metrics([B.metric("Nejlepší kolo", 95.3, "lap")]),
        B.line_chart("Rychlost", [B.series(p.run, [[0, 120], [100, 180]], group=p.run)],
                     B.axis("vzdálenost [m]", "int"), B.axis("km/h", "int")),
    ])
```

…a přidat import do `backend/tasks/__init__.py`. Frontend ji sám ukáže v záložce **Analýzy**,
z `Params` vygeneruje formulář a výsledek vykreslí. Ve frontendu se nic nemění, pokud analýza
používá existující typy bloků.

- `executor="process"` (výchozí) – běží v pracovním procesu; vhodné na simulace.
- `executor="inline"` – běží ve vlákně serveru; jen pro rychlé čtení dat serveru (`state.runs`).
- `ctx.shared["refs"]` – referenční časy autopilotů.
- Chyba pro uživatele: `raise ValueError("srozumitelná zpráva")`.

### Rozšíření JSON Schema pro formulář

| `json_schema_extra` | Formulář |
|---|---|
| `{"x-source": "runs"}` | výběr běhu (u `list[str]` zaškrtávací seznam) |
| `{"x-source": "tracks"}` | výběr trati |
| `{"x-source": "race_entrants"}` | jezdci (autopiloti + modely) |
| `{"x-options": [{"value": 1.0, "label": "Sucho"}, …]}` | pevný výběr s popisky |

Čísla (`ge`/`le` → min/max), `bool` (zaškrtávátko) a text fungují samy.

## Bloky výsledku

Viz `blocks.py`. Data nenesou barvy, ale `color_key` (název běhu / `autopilot`), barvu přidělí
frontend – jeden běh má všude stejnou barvu. `group` = název běhu → frontend umí skrýt vše, co k běhu patří.

| Typ | K čemu |
|---|---|
| `metrics` | dlaždice s čísly |
| `table` | tabulka (buňka = hodnota, nebo `{"text", "muted"}`), volitelně sbalená |
| `line_chart` | spojnicový graf, `None` v datech = mezera |
| `bar_list` | vodorovné pruhy (např. kde auta vyjížděla) |
| `note` | krátký text (`info` / `warning` / `error`) |
| `lap_replay` | přehrávání testovacích kol (vývoj tréninku) |
| `race_replay` | přehrávání závodu |

Formáty hodnot: `lap`, `steps`, `duration`, `int`, `float`, `pct`, `delta`, `text`.

## Běhy a živá data

```
GET /api/live                     SSE: system (2 s), runs / references / jobs (při změně)
GET /api/runs                     souhrn všech běhů
GET /api/runs/{run}               detail: nastavení, všechna vyhodnocení, zálohy
GET /api/runs/{run}/events        surové události (?offset= -> jen nové)
GET /api/runs/{run}/metrics       průběh metrik (?keys=time/fps,rollout/ep_rew_mean)
```

Formát záznamu běhu: `racer/runlog.py`. Starší běhy bez `events.jsonl` server při startu převede
sám (`migrate_logs.py`), jakmile doběhnou.

## Do budoucna: spouštění tréninku

Stačí úloha `kind="training"`, která spustí `train.py` jako samostatný proces s nastavením z formuláře
(celé nastavení běhu už je v `run_started.config`) a průběh hlásí z jeho `events.jsonl`.
Zastavení = `DELETE /api/jobs/{id}`.
