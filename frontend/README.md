# AI Racer – frontend

**Vue 3 + TypeScript + Vite**, grafy Chart.js, tratě a přehrávání kreslené na canvas, směrování vue-router.

## Spuštění

Běžné použití – backend servíruje sestavený frontend sám:

```
cd frontend
npm install          # jen poprvé
npm run build        # -> dist/
cd ..
.venv\Scripts\python.exe -m backend     # http://localhost:8050
```

Vývoj (změny se projeví hned po uložení):

```
.venv\Scripts\python.exe -m backend --no-browser    # API na :8050
cd frontend && npm run dev                          # http://localhost:5173, /api jde na :8050
```

## Struktura `src/`

| Složka / soubor | Co obsahuje |
|---|---|
| `api/types.ts` | typy odpovědí backendu (běhy, úlohy, joby, bloky) |
| `api/client.ts` | volání API, `runJob()` = spustit úlohu a počkat na výsledek |
| `api/live.ts` | živá data z `/api/live` (běhy, vytížení PC, reference, joby) |
| `blocks/` | komponenta pro každý typ bloku výsledku + `registry.ts` |
| `components/` | karta běhu, formulář z JSON Schema, průběh jobu, výběr trati |
| `views/` | stránky Trénink, Analýzy, Závod |
| `lib/` | formátování, barvy běhů, kreslení trati, načítání tratí |

## Standard

Stránky nevědí nic o konkrétních analýzách: katalog úloh (`/api/tasks`) dodá parametry
a `ParamsForm` z nich udělá formulář, výsledek (`blocks`) vykreslí `ResultView`.
Nová analýza na backendu se ukáže sama. Nový **typ** bloku = komponenta v `blocks/`,
záznam v `blocks/registry.ts` a typ v `api/types.ts` (+ funkce v `backend/blocks.py`).

Odkazy, které jdou sdílet:
- `/race?track=Monza&go=1` – rovnou spustí závod
- `/analyses/evolution?run=ppo_tabule&track=Spa&go=1` – rovnou spustí analýzu
