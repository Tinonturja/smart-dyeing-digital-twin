"""Link t_Batch, recipe lines, controller logs and consumption for a cohort, and report coverage.

Usage:  python -m sdtwin.linkage --year 2026 --month 6
Writes restricted/linkage/<cohort>_rows.parquet (row-level) and _summary.json (counts).
"""
import argparse, json
import numpy as np
import pandas as pd

from . import paths, sources, recipe

ANCHOR_TOL_MIN = 2      # log start vs c_StartedDT or c_LoadedDT (local time)
END_TOL_MIN = 15        # log end vs c_FinishedDT (UTC-adjusted)


def log_anchor(start_vs_started_min, start_vs_loaded_min, tol=ANCHOR_TOL_MIN):
    """Which recorded time the log's minute 0 matches: c_StartedDT, else c_LoadedDT, else neither."""
    a = np.asarray(start_vs_started_min, dtype=float); b = np.asarray(start_vs_loaded_min, dtype=float)
    return np.select([np.abs(a) <= tol, np.abs(b) <= tol], ["c_StartedDT", "c_LoadedDT"], "neither")


def covers_batch(start_vs_started_min, end_vs_finished_min, tol_start=ANCHOR_TOL_MIN, tol_end=END_TOL_MIN):
    """The log can replay the batch if it starts no later than the batch start and ends near the finish."""
    a = np.asarray(start_vs_started_min, dtype=float); e = np.asarray(end_vs_finished_min, dtype=float)
    return (a <= tol_start) & (np.abs(e) <= tol_end)


def build(year, month):
    b = sources.batches()
    n_dup_tbatch = int(b.c_ProductionId.duplicated().sum())
    J = b[(b.c_StartedDT.dt.year == year) & (b.c_StartedDT.dt.month == month)].copy()
    ids = set(J.c_ProductionId)

    p = recipe.prepare(sources.recipe_lines(ids))
    J["recipe_lines"] = J.c_ProductionId.map(p.groupby("c_ProductionId").size()).fillna(0).astype(int)

    raw_ids = sources.log_ids()
    n_dup_log = int(raw_ids[raw_ids.isin(ids)].duplicated().sum())
    J["log_row"] = J.c_ProductionId.isin(set(raw_ids))

    ps = sources.parse_stats()
    ps = ps[ps.pid.isin(ids)].drop_duplicates("pid", keep="last").set_index("pid")
    J["decode_ok"] = J.c_ProductionId.map(ps.ok).astype("boolean").fillna(False).astype(bool)
    J["decode_reason"] = J.c_ProductionId.map(ps.reason)

    ext = sources.series_extent()
    ext = ext[ext.pid.isin(ids)].drop_duplicates("pid").set_index("pid")
    off = pd.Timedelta(hours=paths.LOCAL_UTC_OFFSET_HOURS)
    t0 = pd.to_datetime(J.c_ProductionId.map(ext.t0), unit="s")
    J["log_start_local"] = t0 + off
    J["log_end_local"] = J.log_start_local + pd.to_timedelta(J.c_ProductionId.map(ext.last_minute), unit="min")
    J["start_vs_loaded_min"] = (J.log_start_local - J.c_LoadedDT).dt.total_seconds() / 60
    J["start_vs_started_min"] = (J.log_start_local - J.c_StartedDT).dt.total_seconds() / 60
    J["end_vs_finished_min"] = (J.log_end_local - J.c_FinishedDT).dt.total_seconds() / 60
    J["batch_start_minute"] = (J.c_StartedDT - J.log_start_local).dt.total_seconds() / 60
    # Which recorded time the log's minute 0 corresponds to (observed, per batch).
    J["log_anchor"] = log_anchor(J.start_vs_started_min, J.start_vs_loaded_min)
    # Replay needs the log to cover the batch window: starts no later than the batch start
    # (plus tolerance) and ends within END_TOL_MIN of the recorded finish.
    J["anchor_ok"] = J.start_vs_started_min <= ANCHOR_TOL_MIN
    J["end_ok"] = J.end_vs_finished_min.abs() <= END_TOL_MIN

    cons = sources.consumption()
    cons = cons[cons.c_ProductionId.isin(ids)]
    J["water_l_metered"] = J.c_ProductionId.map(cons[cons.c_ConsumptionId == "1"].groupby("c_ProductionId").value.sum())

    J["linked_full"] = (J.recipe_lines > 0) & J.decode_ok & J.anchor_ok & J.end_ok & (J.water_l_metered > 0)
    J["status"] = np.select(
        [~J.log_row, ~J.decode_ok, ~(J.anchor_ok & J.end_ok), J.recipe_lines == 0, ~(J.water_l_metered > 0)],
        ["no log row", "log not decodable", "log times do not line up", "no recipe lines", "no metered water"],
        "linked: recipe + curve + water")
    s = {
        "cohort": f"t_Batch started {year}-{month:02d} (local time)",
        "batches": int(len(J)), "duplicate_pid_in_t_Batch_all": n_dup_tbatch, "duplicate_pid_in_log_cohort": n_dup_log,
        "with_recipe_lines": int((J.recipe_lines > 0).sum()), "with_log_row": int(J.log_row.sum()),
        "decoded_ok": int(J.decode_ok.sum()), "decode_failures": J.loc[J.log_row & ~J.decode_ok, "decode_reason"].value_counts().to_dict(),
        "log_anchor_counts": J.log_anchor.value_counts().to_dict(),
        "log_covers_batch_start": int(J.anchor_ok.sum()),
        "log_end_matches_finished_within_15min": int(J.end_ok.sum()),
        "log_start_matches_started_within_2min": int((J.start_vs_started_min.abs() <= 2).sum()),
        "with_metered_water": int((J.water_l_metered > 0).sum()),
        "linked_full": int(J.linked_full.sum()),
        "status_counts": J.status.value_counts().to_dict(),
        "start_vs_loaded_min_quantiles": J.start_vs_loaded_min.quantile([.01, .5, .99]).round(2).to_dict(),
        "end_vs_finished_min_quantiles": J.end_vs_finished_min.quantile([.01, .5, .99]).round(2).to_dict(),
        "batch_start_minute_quantiles": J.batch_start_minute.quantile([.1, .5, .9, .99]).round(1).to_dict(),
    }
    return J, s


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--year", type=int, default=2026); ap.add_argument("--month", type=int, default=6)
    a = ap.parse_args()
    J, s = build(a.year, a.month)
    out = paths.OUT / "linkage"; out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.year}-{a.month:02d}"
    J.to_parquet(out / f"{tag}_rows.parquet", index=False)
    (out / f"{tag}_summary.json").write_text(json.dumps(s, indent=2, default=str))
    print(json.dumps(s, indent=2, default=str))
