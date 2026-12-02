# Architecture

The prototype is built in layers, so a later approved data feed can replace the historical export
without changing the replay or the labels.

1. **Sources (read-only).** Batch-database parquet tables: batch header, recipe lines, consumption
   records, controller logs. There are also decoded 1-minute controller series from an earlier
   decoder. `sdtwin.sources` reads only the columns it needs.
2. **Linkage.** `sdtwin.linkage` joins everything on the production ID. It checks the following:
   - duplicate IDs;
   - whether a log row exists and decodes;
   - which recorded time the log's minute 0 matches;
   - whether the log covers the batch window;
   - whether metered water exists.

   Each batch gets one status.
3. **Batch bundle.** `sdtwin.replay.bundle` collects the following for each batch:
   - the batch facts;
   - the recorded series, trimmed to the batch window plus context;
   - the recipe steps;
   - derived weights;
   - a fixed list of quantities the data does not contain.
4. **Presentation.** `viewer/replay_template.html` is a static page with no external libraries. It
   replays the bundle offline, with a time slider and source labels.
5. **Later.** Two further modules are planned, each a separate, labelled layer:
   - **Model overlays.** Thermal-model response to the recorded setpoint, marked ORACLE because it uses
     future recorded values.
   - **Forecasts.** These use only information available at a stated decision time.

   A live feed would replace step 1 for one machine only, and only after the plant approves read-only
   access.

## Source labels

| Label | Meaning |
| --- | --- |
| RECORDED | Logged by the controller or stored in the batch record |
| SET | Recipe as set in the recipe system; not confirmed dispensing |
| DERIVED | Computed here from recorded or set values (method stated beside it) |
| UNAVAILABLE | Not present in the data; listed so its absence is visible |
| ORACLE (planned) | Uses recorded future values; for evaluation only, not deployable |
