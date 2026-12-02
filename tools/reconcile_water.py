"""Reproduce the reconciliation of plant report water against the batch database's water records.

Report water is not given in litres; it is reconstructed as Lt/kg x Kg Fabric (Lt/kg is stored to 6
decimals). Database water is t_BatchConsData consumption id 1 (litres), summed per production ID.
Inputs: report files listed in restricted/external/water_reports/SOURCES.md; database paths from
restricted/local_paths.json. Outputs (local only): restricted/water/reconciliation_rows.parquet,
reconciliation_summary.json, RECONCILIATION.md.
Usage: PYTHONPATH=src python3 tools/reconcile_water.py
"""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

from sdtwin import paths, sources
from sdtwin.report_match import read_report, match

REP = paths.OUT / "external" / "water_reports"
# Section label -> report file name, kept in a local (untracked) mapping file next to the reports.
FILES = json.loads((REP / "files.json").read_text()) if (REP / "files.json").exists() else {}
TOL_L = 0.5


def main():
    frames, info = [], {}
    for sec, fn in FILES.items():
        p = REP / fn; d, tot = read_report(p, sec); frames.append(d)
        info[sec] = {"file": fn, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "rows": int(len(d)), "total_rows_dropped": tot}
    R = pd.concat(frames, ignore_index=True)
    key = ["Mc No", "Batch No", "Batch Load Date", "Batch Finish Date"]
    dup = R.duplicated(key, keep="first"); n_dup = int(dup.sum()); R = R[~dup]
    M = match(R, sources.batches())
    cons = sources.consumption(); w = cons[cons.c_ConsumptionId == "1"].groupby("c_ProductionId").value.agg(["sum", "size"])
    M["report_l"] = M["Lt/kg"] * M["Kg Fabric"]
    M["db_l"] = M.c_ProductionId.map(w["sum"]); M["db_records"] = M.c_ProductionId.map(w["size"])
    M["diff_l"] = M.db_l - M.report_l
    M["category"] = np.select([
        M.c_ProductionId.isna(),
        M.db_l.isna(),
        (M.report_l == 0) & (M.db_l == 0),
        (M["Kg Fabric"] == 0) & (M.db_l > 0),
        (M.report_l == 0) & (M.db_l > 0),
        (M.report_l > 0) & (M.db_l > 0) & (M.diff_l.abs() <= TOL_L),
        (M.report_l > 0) & (M.db_l > 0)],
        ["report row not matched to a batch", "matched; no database water record", "matched; zero in both",
         "matched; report Kg Fabric = 0, database has water", "matched; report Lt/kg = 0, database has water",
         "matched; equal within 0.5 L", "matched; both positive, differ by more than 0.5 L"],
        "other")
    out = paths.OUT / "water"; out.mkdir(parents=True, exist_ok=True)
    M.drop(columns=["rid"]).to_parquet(out / "reconciliation_rows.parquet", index=False)
    cat = M.category.value_counts()
    byc = M.pivot_table(index="category", columns="section", values="Batch No", aggfunc="size", fill_value=0)
    eq = M[M.category == "matched; equal within 0.5 L"]
    zw = M[M.category == "matched; report Kg Fabric = 0, database has water"]
    S = {"inputs": info, "duplicate_rows_across_files_dropped": n_dup, "report_rows_after_dedup": int(len(M)),
         "matched_to_batch": int(M.c_ProductionId.notna().sum()),
         "match_quality": {"finish_within_1_min": int((M.finish_gap_min <= 1).sum()),
                           "lot_digits_agree": int(M.lot_agrees.fillna(False).astype(bool).sum())},
         "categories": cat.to_dict(), "categories_by_section": byc.to_dict(orient="index"),
         "equal_rows_max_abs_diff_l": float(eq.diff_l.abs().max()) if len(eq) else None,
         "zero_weight_rows_db_water_l": {"sum": float(zw.db_l.sum()), "median": float(zw.db_l.median()) if len(zw) else None,
                                         "colour_depth_counts": zw["Color Depth*"].value_counts().to_dict()},
         "multiple_db_water_records_per_batch": int((M.db_records > 1).sum())}
    (out / "reconciliation_summary.json").write_text(json.dumps(S, indent=1, default=str))
    lines = ["# Water reconciliation: plant reports vs batch database (local only)", "",
             "Report water = Lt/kg x Kg Fabric; database water = t_BatchConsData id 1. Sources: restricted/external/water_reports/SOURCES.md.", "",
             f"- Report rows after removing {n_dup} duplicate rows listed in two files: {len(M)}",
             f"- Matched to a production ID: {S['matched_to_batch']} (finish within 1 min: {S['match_quality']['finish_within_1_min']}; lot digits agree: {S['match_quality']['lot_digits_agree']})", "",
             "| Category | Rows |", "| --- | --- |"] + [f"| {k} | {v} |" for k, v in cat.items()] + ["",
             f"Largest difference among equal rows: {S['equal_rows_max_abs_diff_l']} L.",
             f"Zero-weight rows: database water total {zw.db_l.sum():,.0f} L, median {zw.db_l.median():,.0f} L; colour depth {zw['Color Depth*'].value_counts().to_dict()}.", ""]
    (out / "RECONCILIATION.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
