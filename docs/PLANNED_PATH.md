# Planned setpoint path (development method, not part of forecast protocol version 1)

Status: exploratory. The meanings of program functions and logged step events used here are
hypotheses checked against recorded data, not confirmed by the plant. Live availability of the
logged step events is not verified. Results must not be described as a known planned path.

## Inputs at a decision time t
- The batch's program record (written before the batch starts): steps in order, with function group,
  function number, theoretical time and parameters.
- Step start and end events logged by the controller up to t (raw log records of one type; byte layout
  inferred and checked against the program record, see `src/sdtwin/step_events.py`).
- Recorded setpoint and temperature up to t.

## Working interpretation (window 1, function group 1)
| Function | Interpretation |
| --- | --- |
| 4 | go to temperature p1 at gradient p2 (C/min); gradient 0 uses a machine-type default rate estimated on development data |
| 5 | hold for p1 minutes |
| 3 | run at temperature p1 for the theoretical time |
| other | setpoint unchanged for the theoretical time |

## Path and forecast
The current step is the last started window-1 step logged by t. Its remaining time comes from its
logged parameters and the time already spent; later steps follow the stored order with stored
parameters and theoretical times. The resulting setpoint path drives the frozen thermal model, which
is initialised from the observed temperature at t. "Planned SP" (the path itself) is reported as a
second method. The recorded future setpoint is used only by the ORACLE reference.

## What would make it a final-test candidate
1. Plant confirmation of the function meanings and of the step-event fields.
2. Confirmation that step events (or an equivalent current-step signal) are available during the batch.
3. A separate protocol (version 2) frozen with its code before any unseen data is opened. Version 1
   and version 2 results are reported separately.
