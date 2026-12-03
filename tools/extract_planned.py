"""Extract program steps (with parameters) and logged step events for one linked cohort (read only).
Writes restricted/planned/<cohort>_steps.parquet and <cohort>_events.parquet. Resumable per table.
Usage: PYTHONPATH=src python3 tools/extract_planned.py --cohort 2026-06 --what steps|events
"""
import argparse
from multiprocessing import Pool
import pandas as pd
import pyarrow.parquet as pq

from sdtwin import paths
from sdtwin.program_params import decode, steps
from sdtwin.step_events import events


def _steps(a):
    pid, h = a
    try:
        return steps(decode(h), pid)
    except Exception:
        return []


def _events(a):
    pid, h = a
    try:
        return events(pid, h)
    except Exception:
        return None


def main(a):
    J = pd.read_parquet(paths.OUT / "linkage" / f"{a.cohort}_rows.parquet", columns=["c_ProductionId", "linked_full"])
    want = set(J.loc[J.linked_full, "c_ProductionId"].astype(str))
    tab, col = ("t_BatchLoadableInfo", "c_XMLDataZip") if a.what == "steps" else ("t_BatchLogData", "c_Data")
    pf = pq.ParquetFile(paths.PARQUET / tab / "part-0000.parquet"); out = []
    with Pool(4) as pool:
        for g in range(pf.metadata.num_row_groups):
            ids = pf.read_row_group(g, columns=["c_ProductionId"]).column(0).to_pylist()
            hit = want.intersection(ids)
            if not hit:
                continue
            t = pf.read_row_group(g, columns=["c_ProductionId", col]).to_pandas(); t = t[t.c_ProductionId.isin(hit) & t[col].notna()]
            args = list(zip(t.c_ProductionId, t[col]))
            if a.what == "steps":
                out += [r for rows in pool.map(_steps, args, chunksize=20) for r in rows]
            else:
                out += [d for d in pool.map(_events, args, chunksize=8) if d is not None and len(d)]
    D = pd.DataFrame(out) if a.what == "steps" else pd.concat(out, ignore_index=True)
    D.to_parquet(paths.OUT / "planned" / f"{a.cohort}_{a.what}.parquet", index=False)
    print(a.what, len(D), D.pid.nunique())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="2026-06"); ap.add_argument("--what", required=True)
    main(ap.parse_args())
