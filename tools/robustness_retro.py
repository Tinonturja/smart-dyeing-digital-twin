"""Sensitivity of the retrospective (ORACLE-input) thermal comparison to protocol choices.
Variants: base, min_seg5, min_seg20, no_restart, shift-2, shift+2, no_gaps. Each is run on one cohort and
written to restricted/eval/robust/<cohort>_<variant>_{perbatch.parquet,summary.json}. Exploratory only.
Usage: PYTHONPATH=src python3 tools/robustness_retro.py --cohort 2026-06 --variants base min_seg5 ...
"""
import argparse, glob, json
import pandas as pd

from sdtwin import paths, thermal_eval
from sdtwin.log_gaps import gap_flags

VARIANTS = {"base": {}, "min_seg5": {"min_seg": 5}, "min_seg20": {"min_seg": 20}, "no_restart": {"restart": False},
            "shift-2": {"shift_min": -2.0}, "shift+2": {"shift_min": 2.0}, "no_gaps": {}}


def main(a):
    o = paths.OUT / "eval" / "robust"; o.mkdir(parents=True, exist_ok=True)
    for v in a.variants:
        kw = dict(VARIANTS[v])
        if v == "no_gaps":
            J = pd.read_parquet(paths.OUT / "linkage" / f"{a.cohort}_rows.parquet", columns=["c_ProductionId", "linked_full"])
            S = pd.concat([pd.read_parquet(f, columns=["pid", "minute", "T"]) for f in glob.glob(str(paths.SERIES / "rg_*.parquet"))])
            S = S[S.pid.isin(J.loc[J.linked_full, "c_ProductionId"])]
            F = gap_flags(a.cohort, S); F = F[F.gap_affected]
            kw["exclude"] = F.groupby("pid").minute.apply(list).to_dict()
            print(v, "gap-affected minutes", len(F), "batches", F.pid.nunique())
        D, skipped, A = thermal_eval.run(a.cohort, **kw)
        D.to_parquet(o / f"{a.cohort}_{v}_perbatch.parquet", index=False)
        S = thermal_eval.summarise(D, skipped); (o / f"{a.cohort}_{v}_summary.json").write_text(json.dumps(S, indent=1))
        print(v, {st: (S["pooled"][st]["minutes"], S["pooled"][st]["mae_m2a"], S["pooled"][st]["mae_ideal"]) for st in ("heat", "hold", "cool")}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="2026-06"); ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    main(ap.parse_args())
