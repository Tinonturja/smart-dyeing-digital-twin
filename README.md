# Fifteen minutes ahead

**Forecasting bath temperature in industrial dyeing machines.** A dyeing machine follows a program of ramps and holds. During a batch, the current setpoint is easy to observe. Predicting the temperature fifteen minutes later requires anticipating when the program will move to its next step.

This offline digital twin links controller events, stored programs and temperature records on the batch clock. A thermal model follows the planned setpoint path. A gradient-boosted model learns a correction from earlier batches.

![June forecast errors across all forecasts and during steady setpoints](docs/forecast-comparison.svg)

## Run a replay

From the repository root, run the command below with Python 3. Open the resulting HTML file in a browser and select **Follow one forecast**. Watch the temperature trace advance to the target minute, then compare the reading with the predictions made fifteen minutes earlier.

```sh
python3 tools/example_replay.py
```

This example generates a fictional batch with a programmed ramp, a hold and a cooldown. It illustrates the held-setpoint and thermal forecasts. The industrial hybrid evaluation below uses separate historical records held locally by the research project.

## Where the program helped

Each entry is the mean absolute error in °C for a 15-minute forecast. Lower values indicate smaller errors. Each method was evaluated at the same decision times within a column.

| Method | April training → May evaluation | Early June training → late June evaluation |
| --- | ---: | ---: |
| Current setpoint | 4.97 | 4.90 |
| Thermal response to the planned program | 4.38 | 4.49 |
| Gradient-boosted model with program information | 3.42 | 3.53 |
| Thermal forecast with a learned correction | **3.23** | **3.33** |
| Evaluation batches | 3,580 | 1,239 |

On the June evaluation, the hybrid gained **0.20 °C** over the program-informed machine-learning model (95% batch-bootstrap interval 0.15–0.24 °C). Against the current setpoint, the gain was 1.57 °C (1.48–1.65 °C). During periods when the setpoint held steady, the simple forecast did better: 0.54 °C against 1.21 °C for the hybrid. Steady periods were identified retrospectively.

Both periods had been inspected during development. These results are exploratory. Program-step meanings were inferred from the records, and live access to the running step still needs verification. Independent evaluation on a later factory export is pending.

## Read the implementation

| Question | Start here |
| --- | --- |
| How is each batch aligned to the controller clock? | [Time alignment](docs/TIME_ALIGNMENT.md) |
| How are future setpoints estimated? | [Program interpretation](docs/PLANNED_PATH.md) |
| What does the thermal time constant measure? | [Thermal model](docs/THERMAL_MODEL.md) |
| What did the future-information tests cover? | [Leakage checks](docs/LEAKAGE_TESTS.md) |
| How are the hybrid models fitted and compared? | [Fitting and evaluation](tools/ml_forecast.py) |
| What does the version 1 benchmark cover? | [Forecast protocol](docs/FORECAST_PROTOCOL.md) |

To run the synthetic test suite in a Python environment with the project dependencies:

```sh
python3 -m pip install -r requirements.txt
PYTHONPATH=src python3 -m pytest -q
```

Reproducing the industrial estimates requires the restricted controller and recipe records. The source tree includes the [batch linkage](src/sdtwin/linkage.py), [feature construction](src/sdtwin/ml_features.py), [forecast comparisons](tools/ml_report.py) and [offline viewer](viewer/replay_template.html).

## Licence and credit

Code: MIT ([`LICENSE`](LICENSE)). Documentation, figures and example outputs: CC BY 4.0
([`LICENSE-DOCS.md`](LICENSE-DOCS.md)). Both licences require credit to the author when the work is reused.
To cite this repository, use the **Cite this repository** button ([`CITATION.cff`](CITATION.cff)).

Author: Tinon Turja Majumder · [ORCID 0009-0000-0684-398X](https://orcid.org/0009-0000-0684-398X) · tinonturja@gmail.com
