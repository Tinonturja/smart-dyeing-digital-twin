# Dyeing batch twin: offline research prototype

Offline research code for industrial dyeing batches. It links each batch's recipe as set, its machine
program and the controller's recorded temperature and setpoint, replays them on the batch's own clock,
and tests how well the bath temperature 15 minutes ahead can be forecast from information available at
the moment of the forecast.

This repository holds code and documentation only. Plant data and row-level outputs stay on the project
machine and are excluded by `.gitignore`. The figures below are aggregate error statistics.

## Main result so far (exploratory)

On June 2026 development data, with a chronological split (fitted on batches started before 21 June,
scored on 1,239 later batches; 115,730 forecasts), the mean absolute error of the temperature
15 minutes ahead was:

| Method | Error, C |
| --- | --- |
| Assume the current setpoint is reached (held setpoint) | 4.90 |
| Existing thermal model, setpoint held | 4.90 |
| Existing thermal model, driven by the planned setpoint path from the machine program | 4.49 |
| Gradient-boosted trees, no program information | 4.20 |
| Gradient-boosted trees, with program information | 3.53 |
| Hybrid: thermal model with planned path plus a learned correction | 3.33 |
| Reference only: thermal model given the recorded future setpoint (ORACLE) | 1.34 |

The hybrid was lower than the held setpoint by 1.57 C (95% bootstrap interval over batches 1.48 to
1.65) and lower than the trees with program information by 0.20 C (0.15 to 0.24).

Checks on May 2026 (also exploratory, same eligible forecasts for every method, 3,580 batches):
fitted on April only, hybrid 3.23, held setpoint 4.97, trees with program 3.42 C; the June-trained
models applied to May (trained on later data, so a retrospective transfer check) gave 3.25, 4.97, 3.45 C.

Leakage tests and their limits: `docs/LEAKAGE_TESTS.md`.

**Limitations.**
- June was already inspected in earlier work. This is not an independent test. A final test is
  planned on a later, unopened export under a frozen protocol (`docs/FORECAST_PROTOCOL.md`).
- When the setpoint does not change within 15 minutes, simply assuming the current setpoint is best
  (0.54 C) and the hybrid is worse (1.21 C). On one machine type (35 evaluation batches) the thermal
  model with planned path and the hybrid are worse than the held setpoint.
- Program-informed methods use step meanings inferred from the data, not confirmed by the plant, and
  assume the running step can be read during a batch, which is not verified.
- The thermal model's parameters are effective closed-loop estimates, not physical constants
  (`docs/THERMAL_MODEL.md`).

## What the code does

| Module | Purpose |
| --- | --- |
| `sdtwin.linkage` | Links batch records, recipe lines, decoded controller logs and consumption records; checks that each log covers its batch window |
| `sdtwin.thermal_overlay`, `sdtwin.thermal_eval` | Earlier thermal model, run retrospectively against simple baselines with the earlier protocol's segmentation |
| `sdtwin.forecast` | Decision-time forecasts (persistence, held setpoint, trend, thermal model) and coverage accounting |
| `sdtwin.program_params`, `sdtwin.step_events`, `sdtwin.planned_path` | Program step parameters, logged step events, and a causal planned setpoint path (hypothesised semantics) |
| `sdtwin.log_gaps` | Suspected logging gaps in the temperature channel |
| `sdtwin.freeze` | Seal and freeze records; the final test refuses to run without them |
| `sdtwin.replay` | Offline HTML replay with recorded curves, recipe, program and 15-minute forecasts; `--redact` hides identities for demonstrations |
| `tools/` | Reports, robustness checks, the machine-learning comparison and reconciliation scripts |

Every value in the replay carries a source label: RECORDED, SET, PLANNED, PREDICTED, DERIVED,
INFERRED, ORACLE or UNAVAILABLE.

## What it does not do
- It is not connected to a plant, does not run in real time and controls nothing.
- It does not show pH, actual dosing times, bath concentration or measured shade; none are in the data.

## Run

Input locations go in `restricted/local_paths.json` (untracked; paths relative to the project root):

```
{"parquet": "<parquet export>", "series": "<decoded series>", "parse": "<decode stats>", "program": "<program steps>"}
```

```
pip install -r requirements.txt scikit-learn
PYTHONPATH=src python -m sdtwin.linkage --year 2026 --month 6
PYTHONPATH=src python -m sdtwin.forecast --cohort 2026-06
PYTHONPATH=src python tools/extract_planned.py --cohort 2026-06 --what steps     # and --what events
PYTHONPATH=src python tools/ml_dataset.py --fit-rates --cohort 2026-06 --before 2026-06-21 --rates-out rates_june_train.json
PYTHONPATH=src python tools/ml_dataset.py --cohort 2026-06 --rates rates_june_train.json --tag jun_jr --shard 0   # shards 0..7, then --combine
PYTHONPATH=src python tools/ml_forecast.py --exp june                            # also may_transfer, may_prior
PYTHONPATH=src python tools/ml_report.py --exp june
PYTHONPATH=src python tools/ml_checks.py
PYTHONPATH=src python -m sdtwin.replay --cohort 2026-06 --auto 3 --forecasts restricted/ml/eval_predictions.parquet --results restricted/ml/viewer_results.json --redact
python -m pytest -q
```

## Layout

| Path | Contents |
| --- | --- |
| `src/sdtwin/` | Library code |
| `tools/` | Command-line analyses and reports |
| `viewer/replay_template.html` | Replay page (no data; the builder embeds data into a local copy) |
| `tests/` | Synthetic-data tests |
| `docs/` | Data sources, time alignment, thermal model, forecast protocol, planned path |
| `restricted/` | Local outputs with row-level data (never committed) |
