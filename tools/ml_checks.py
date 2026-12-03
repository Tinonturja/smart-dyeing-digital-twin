"""Pipeline checks for the 15-minute experiments: training-only fitting and disjoint splits.
Usage: PYTHONPATH=src python3 tools/ml_checks.py   (prints PASS/FAIL lines; writes restricted/ml/CHECKS.md)"""
import json
import pandas as pd

from sdtwin import paths

O = paths.OUT / "ml"


def main():
    out = []; ok = lambda c, m: out.append(("PASS " if c else "FAIL ") + m)
    J = {c: pd.read_parquet(paths.OUT / "linkage" / f"{c}_rows.parquet", columns=["c_ProductionId", "c_StartedDT"]).assign(pid=lambda d: d.c_ProductionId.astype(str)).set_index("pid").c_StartedDT
         for c in ("2026-04", "2026-05", "2026-06")}
    rj = json.loads((O / "rates_june_train.json").read_text()); used = set(rj["batches_used"])
    ok(all(J["2026-06"].get(p, pd.Timestamp("2100")) < pd.Timestamp("2026-06-21") for p in used) and used <= set(J["2026-06"].index),
       f"June ramp-rate defaults use {len(used)} batches, all June batches started before 21 June")
    ra = json.loads((O / "rates_april.json").read_text()); used = set(ra["batches_used"])
    ok(used <= set(J["2026-04"].index) and not used & set(J["2026-05"].index), f"April ramp-rate defaults use {len(used)} batches, all April, none from May")
    for exp in ("june", "may_transfer", "may_prior"):
        s = json.loads((O / f"exp_{exp}_split.json").read_text()); ev = pd.read_parquet(O / f"exp_{exp}_rows.parquet", columns=["pid", "start"])
        ok(s["step_codes_fitted_on"] == "training rows", f"{exp}: step-category codes fitted on training rows")
        if exp == "june":
            ok(pd.Timestamp(s["train"]["start_max"]) < pd.Timestamp("2026-06-21") <= ev.start.min(), "june: every training batch starts before every evaluation batch")
        if exp == "may_prior":
            ok(pd.Timestamp(s["train"]["start_max"]) < ev.start.min(), "may_prior: every training batch (April) starts before every evaluation batch (May)")
        if exp == "may_transfer":
            ok(pd.Timestamp(s["train"]["start_min"]) > ev.start.max(), "may_transfer: training batches are LATER than evaluation batches (retrospective by design)")
    reserved = [p for c in J.values() for p, t in c.items() if t >= pd.Timestamp("2026-09-13")]
    ok(not reserved, "no batch from 13 September 2026 or later appears in any cohort used")
    (O / "CHECKS.md").write_text("# Pipeline checks\n\n" + "\n".join(f"- {x}" for x in out) + "\n"); print("\n".join(out))


if __name__ == "__main__":
    main()
