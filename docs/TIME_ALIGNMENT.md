# Aligning controller logs with batch records

Log timestamps are UTC unix seconds. Batch-record times are plant local time. For every batch in a
cohort, the linkage step compares the log's first timestamp (shifted to local time) with
`c_StartedDT` and with `c_LoadedDT`. It records which one matches within 2 minutes.

The two anchors behave differently:
- **Most logs start at the batch start.** In these batches, log minute 0 matches `c_StartedDT`.
- **Some logs start at loading.** These can begin days before the batch starts. The batch start
  then sits at a later log minute, computed per batch.
- **A minority match neither.** These usually start a few minutes before the batch start.

A batch can be replayed when its log starts no later than the batch start (2-minute tolerance) and
ends within 15 minutes of the recorded finish.

Do not assume log minute 0 is the batch start. Use the per-batch `batch_start_minute` from linkage.

Unconfirmed: the plant's timezone setting for each field, and why some logs start at loading.

## Independent checks

- For logs that start at loading, the batch start computed from the batch record can be compared with
  the first sign of activity in the log (level rising or the setpoint changing). The two should
  coincide within a few minutes.
- A log record that carries the lot text at the batch start gives a second, independent anchor where
  it is present.
