# Leakage tests and checks for the 15-minute forecasts

## Automated tests (synthetic data, `tests/test_ml_leakage.py`)
| Test | What it shows |
| --- | --- |
| `test_features_and_forecasts_ignore_the_future` (4 decision times) | After replacing every temperature and setpoint after decision minute i with random values, and changing, moving and adding step events after the end of minute i, every feature and every non-ORACLE forecast at minute i is unchanged. The target does change, so the scramble reached the future. |
| `test_model_predictions_ignore_the_future` (ML without program, ML with program, hybrid) | With models fitted on other synthetic batches, the same scramble leaves each model's prediction at minute i unchanged. |
| `test_model_inputs_exclude_future_columns` | No model input is one of the columns that look ahead: target, setpoint-changed label, crosses-off label, ORACLE forecast. |
| `test_category_codes_come_from_training_rows_only` | Step-category codes are learned from the training rows; a code seen only in evaluation becomes missing. |
Related earlier tests: `tests/test_forecast.py` (version-1 forecasts ignore the future), `tests/test_planned_path.py` (the planned path uses only events logged by the decision time).

## Pipeline checks on the real runs (`tools/ml_checks.py`, results in restricted/ml/CHECKS.md)
- Ramp-rate defaults are fitted from a recorded list of batches. For June, every batch in the list
  started before the split date. For April, every batch is from April and none from May.
- Step-category codes are fitted on training rows in every experiment.
- Training and evaluation batches are disjoint, and every training batch starts before every
  evaluation batch (June split, April to May). The May transfer check is the deliberate exception:
  its training batches are later than its evaluation batches, and it is labelled as such.
- No batch from 13 September 2026 or later is in any cohort used.
- Model fitting receives training rows only (by construction in `tools/ml_forecast.py`; the script
  asserts that no batch is in both portions).

## Leakage risks these do not resolve
- **Model and threshold choices made after seeing the data.** The tree settings were fixed without
  tuning, but the feature list, the gap and stage thresholds, the step interpretation and the decision
  to try a hybrid were made by people who had seen June and the earlier months. This is why all
  results are exploratory.
- **Thermal model parameters** come from the earlier protocol's identification months (August 2025 to
  January 2026). They predate April to June, but the earlier protocol also read April to September.
- **Recurring batches.** The same machines, programs and recipes recur within and across months, so
  training and evaluation rows are not independent. A small gap between training and evaluation error
  does not show that the models generalise.
- **Overlap at the split.** A batch is assigned by its start time; a training batch that started
  shortly before the split can still be running after it. Its rows are training rows only, but
  conditions near the boundary are shared.
- **Data available in hindsight.** The program record and the step events come from an after-the-fact
  export. Whether the program record can change after the batch starts, and whether step events can be
  read while a batch runs, is not verified. If either is false, program-informed features would not be
  available as assumed.
- **Machine-type mapping** comes from the earlier project and was not re-derived per split.
