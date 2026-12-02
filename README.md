# Dyeing batch twin: offline research prototype

Code for an offline prototype that links, for one industrial dyeing batch, the recipe as set, the
controller's recorded temperature and setpoint, and the metered water, and replays them on the
batch's own clock. Every value shown carries a source label: recorded, set, derived or unavailable.

This repository holds code and documentation only. Plant data, row-level outputs and results stay on
the project machine and are excluded by `.gitignore`.

## What it does now

- `sdtwin.linkage`: links batch records, recipe lines, decoded controller logs and consumption records
  for a month of batches. It reports coverage and checks that each log covers its batch window.
- `sdtwin.replay`: builds a self-contained offline HTML replay for selected linked batches. It shows
  the recorded temperature and setpoint, level, and the batch facts, with the recipe beside them.
- `tests/`: tests on synthetic data (no plant data needed).

## What it does not do

- It is not connected to a plant and does not run in real time.
- It does not forecast, optimise or control anything yet.
- It does not show pH, actual dosing times, bath concentration or measured shade. None of these are in
  the data.

## Run

Put the input locations in `restricted/local_paths.json`, which is untracked. Relative paths are read
from the project root:

```
{"parquet": "<parquet export folder>", "series": "<decoded series folder>", "parse": "<decode stats folder>"}
```

The environment variables `SDT_PROJECT_DATA`, `SDT_SERIES` and `SDT_PARSE` override that file. Then:

```
pip install -r requirements.txt
PYTHONPATH=src python -m sdtwin.linkage --year 2026 --month 6
PYTHONPATH=src python -m sdtwin.replay --cohort 2026-06 --auto 6     # writes restricted/replay/replay.html
python -m pytest -q
```

The decoded series come from a separate log decoder in the earlier project. See `docs/DATA_SOURCES.md`.

## Layout

| Path | Contents |
| --- | --- |
| `src/sdtwin/` | Data access, linkage, recipe parsing, replay builder |
| `viewer/replay_template.html` | Replay page (no data; the builder embeds data into a local copy) |
| `tests/` | Synthetic-data tests |
| `docs/` | Architecture, data sources and time-alignment method |
| `restricted/` | Local outputs with row-level data (never committed) |

## Status

This is an early prototype for research use. The linkage and replay run on historical data. Model
evaluation and the program-step decoding have not been done yet.
