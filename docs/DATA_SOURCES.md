# Data sources and fields used

| Table | Fields used | Meaning as used here | Status |
| --- | --- | --- | --- |
| t_Batch | c_ProductionId | Batch key | Unique in the export (checked) |
| | c_MachineId | Machine | Recorded |
| | c_LoadedDT, c_StartedDT, c_FinishedDT | Load, start, finish (plant local time) | Recorded; timezone inferred from log alignment |
| | c_BatchTime, c_SetTime, c_StopTime, c_IdleTime | Durations in seconds | Recorded; SetTime matches the sum of the program's stored times in most batches, so it is probably the planned program time (plant to confirm) |
| | c_NumOfAdditions | Count of additions | Recorded count only; no addition times |
| | c_Text01, c_Text04, c_Text05, c_Text06, c_Text09 | Buyer, process name, lot, fabric text, colour name | Free text; meaning read from content |
| t_BatchPrepProducts | step, sub-step, sequence, product, amount, unit, concentration, product type | Recipe as set | Set amounts, not dispensed amounts; order is not dosing time |
| t_BatchConsData | consumption id 1 | Batch water (litres) | Recorded meter total |
| t_BatchLogData | binary log | Controller event log | Decoded by an earlier script to 1-minute series |

## Decoded controller channels

| Channel | Used as | Status |
| --- | --- | --- |
| 1 | Bath temperature (°C) | Inferred; consistent with setpoint during holds |
| 25 | Temperature setpoint (°C) | Inferred; a value of 0 probably means control is off (unconfirmed) |
| 10 | Level | Inferred; unit unconfirmed |
| 11 | Water inflow | Inferred; unit unconfirmed; often empty |

Each grid value is the last update at or before the end of its minute (zero-order hold).

## Derived values

- Fabric weight = median over the batch's % lines of set amount ÷ (% owf ÷ 100).
- Liquor volume = median over g/l lines of set amount (g) ÷ concentration (g/l).

Both are only as accurate as the recipe's set amounts.

## Not in the data

pH (the batch notes hold only a fixed target instruction), actual dosing times and amounts, program
step meanings, metered steam per batch, bath concentration, and final measured shade.

## Machine program (from earlier extraction)

An earlier script decoded the program XML in `t_BatchLoadableInfo` into a step table. For each step it
gives the program index, step index, window, line, function group, function number, synchronisation
flags, theoretical time and maximum time. The step parameters (`treatmentParameter` / `itemValue`),
which may hold target temperatures, are still undecoded, and there is no dictionary for the function
numbers. The prototype reuses that table rather than decoding the XML again, and labels step meanings
as unconfirmed.

## Additional log content not yet used

Besides channels 1, 10, 11 and 25, the type-27 records carry further channels (for example 12, 20 and
21) and there are other record types (2, 7, 11, 12, 20, 23, 28). One record type carries the batch's lot
text at the batch start, which independently confirms the log-to-batch link. A state-like record (type
11, values 0 to 2) and event codes (type 23) are present. Their meanings are unknown and need plant
confirmation.
