# Thermal overlay and its evaluation (method)

**What it is.** A retrospective reproduction of the recorded bath temperature by an earlier identified
rate-limited first-order model, driven by the **recorded** setpoint. It is labelled ORACLE because it
uses future recorded values. It is not a forecast, not real time, and not connected to any plant.

**Protocol alignment.** It uses the same model form, parameters per machine type, machine-to-type
mapping and stage rule as the earlier locked evaluation:
- The setpoint is forward- and back-filled.
- A setpoint of 5 °C or less is treated as inactive.
- The simulation restarts from the measured temperature at the first valid minute of each active
  segment of 10 minutes or more. That first minute is not scored.
- Values outside 0 to 140 °C are treated as missing.
- Stages (heat, hold, cool, other) come from the setpoint shape over a centred ±5-minute window.

**Baselines on identical minutes.**
- Ideal tracking: T = SP.
- One-minute delay of the setpoint.
- An untuned one-minute first-order lag.

**Uncertainty.** Batch-bootstrap 95% intervals of the MAE difference, model minus baseline. They are
shown per machine type when it has 30 or more batches.

**Reconciliation.** `tools/reconcile_phase4b.py` recomputes the earlier stored per-batch results on the
same batches. It should reproduce them exactly when the restart rule is applied.

**Run record.** `tools/eval_record.py` writes the code commit, input hashes, split, rules and an
exclusion ledger (minutes filtered, filled, inactive, dropped, restarts) for each run, and can check
that a re-run reproduces an earlier output exactly.

**Correction history.** An earlier version did not restart at each active segment. The simulated state
drifted during setpoint-off periods, which inflated errors on some machine types. Fixed and tested
(`tests/test_thermal_overlay.py`).

**Limits.** ORACLE input. Stage labels are retrospective. The meaning of SP 0 is unconfirmed. The
evaluation month had already been inspected in earlier work, so results are exploratory.
