# Forecast test protocol, version 1

Status: revised draft, NOT frozen. Freezing means: commit this file and the code, run
`tools/freeze_tools.py freeze` (writes a dated record of file hashes), and tag the commit
`forecast-protocol-v1`. No test data may be opened before that. Changes after freezing go into a dated
deviations note with the reason, and are reported.

## 1. Question
At a decision time t inside a batch, how accurately can the bath temperature at t + h be predicted from
information available at t, and is the earlier thermal model more accurate than simple baselines?

## 2. Data and roles
- Development: all batches in the current export (August 2025 to mid-September 2026). Every month in it
  was used in earlier work, so development results are exploratory.
- Final test: batches that started on or after 1 October 2026, taken from a new export, whose production
  IDs are not in the current export. Batches from mid-September 2026 to 30 September 2026 are also
  unseen; they are sealed with the test export and reported separately, not pooled with the test.
- Linkage and inclusion rules are the frozen code applied unchanged (batch record, recipe and log linked;
  log covers the batch window).
- The test export is checksummed on receipt (`freeze_tools.py seal`) before anything reads it.

## 3. Decision times
Every 5 minutes from the recorded batch start, beginning 10 minutes after it. A minute is a decision time
if the setpoint is active (above 5 C) and the observed temperature exists at t and at t - 5.

## 4. Horizons
Primary: 15 minutes. Secondary: 5, 30 and 60 minutes.

## 5. Information at t and initialisation
- Known: temperature and setpoint up to and including t; the machine and its machine type.
- The setpoint is forward filled only. Back filling would use the future and is not allowed.
- Every forecast is initialised from the observed temperature T(t). No model state is carried between
  decision times.
- "The setpoint stays at SP(t)" is a forecast assumption, not known future information.
- The recorded future setpoint is not known at t. Anything that uses it is labelled ORACLE.

## 6. Methods
| Method | Forecast of T(t + h) |
| --- | --- |
| Persistence | T(t) |
| Held setpoint | SP(t) |
| Trend | T(t) + h x (T(t) - T(t - 5)) / 5, then limited to the range between T(t) and SP(t) |
| Model, held setpoint | Earlier model m2a for the machine type, frozen parameters, no refit. Driven by the recorded setpoint up to t (needed for dead time) and by SP(t) afterwards |
| Model, ORACLE | Same model driven by the recorded future setpoint. Reference only: shows what knowing the setpoint path would be worth. Never reported as a forecast |

In both model runs, when the delayed setpoint is at or below 5 C the model state is held, not driven.

## 7. Forecasts that cross a setpoint-off period or the batch end
- Main analysis: forecasts whose horizon crosses a setpoint-off period are INCLUDED. The forecast is made
  at t with what is known at t; the target is the observed temperature at t + h. Nothing is restarted
  inside the horizon.
- Targets after the recorded batch finish are NOT scored, because the bath is being emptied or unloaded
  and there is no batch temperature to predict. They are counted as coverage loss.
- Targets with a missing or out-of-range (outside 0 to 140 C) observed temperature are not scored and
  are counted.
- For every horizon the report gives: decision times, targets after batch end, targets missing, scored
  forecasts, coverage in percent, and the share that crosses an off period.
- Restricted analysis, reported separately: only forecasts that stay within the same active-setpoint
  segment (no off minute in the horizon, segment of 10 minutes or more).

## 8. Metrics, uncertainty and decision rules
- MAE in C at each horizon, all methods on the same decision times and targets.
- Primary endpoint: MAE at 15 minutes over all scored forecasts.
- Contrasts: model (held setpoint) minus each of persistence, held setpoint and trend. Also ORACLE
  model minus model (held setpoint), as the value of knowing the setpoint path.
- Uncertainty: 95% percentile intervals from 1000 bootstrap resamples of batches (seed 0). Batches, not
  minutes, are resampled because forecasts within a batch are correlated.
- Decision rule: the model is called more accurate than a baseline at 15 minutes only if the upper
  end of the interval is below 0. It is called practically equivalent to a baseline only if the whole
  interval lies within -0.1 to +0.1 C. Otherwise the result is reported as inconclusive.

## 9. Breakdowns (descriptive)
Labels that use the future are retrospective: they describe what happened, they are not inputs.
- Setpoint unchanged in (t, t + h] versus changed (a change above 0.5 C); crosses an off period.
- Stage at t from the setpoint change over the previous 10 minutes (heat above +2, cool below -2, hold
  within 0.5 at 40 C or more, otherwise other). This label is causal.
- Machine type (intervals for types with 30 or more batches).
- Near a logging gap: a gap is a silence of 10 or more minutes in the temperature channel that ends with
  a jump above 2 C; minutes from the silence start to 10 minutes after the jump are affected. A forecast
  is near a gap if any affected minute lies in [t - 10, t + h].
- Log anchor (which batch time the log start matches).
- Per batch: MAE quantiles; share of batches in which the model beats each baseline; the worst 5% of
  batches with their machine types and the shares of setpoint changes and gaps in them.

## 10. Robustness
On development data, and repeated descriptively on the test data (never used to choose anything):
batch window shifted by -2 and +2 minutes; decision times near logging gaps removed. For the
retrospective comparison: minimum segment length 5 and 20 minutes, and no restarts.

## 11. Fixed before the test (no tuning on the test)
Thresholds: active setpoint above 5 C; decision step 5 min; history 10 min; trend window 5 min;
temperature range 0 to 140 C; gap definition (10 min, 2 C, 10 min after); setpoint-change threshold
0.5 C; equivalence margin 0.1 C; horizons; bootstrap settings. Model parameters and the machine-to-type
mapping are those of the earlier identification period. A machine without a mapping is reported, not
dropped silently and not mapped by hand.

## 12. Known limitation
On development data the fitted model follows its setpoint within one to two minutes. With the setpoint
held, its forecast becomes almost the same as the held-setpoint baseline after a few minutes. A real
forecast advantage would need the planned setpoint path, which is not available (program step
parameters are not decoded and the plant has not confirmed their meaning).
