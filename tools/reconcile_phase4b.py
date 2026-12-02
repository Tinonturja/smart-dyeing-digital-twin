"""Reconcile this project's thermal simulator with the earlier Phase 4B evaluation on identical batches.

For each machine type: take the Phase 4B stored per-batch results (validation period) for the batches of
one linked cohort; recompute heat-stage MAE on the Phase 4B grid with (a) the protocol segmentation
(restart per active-setpoint segment) and (b) one simulation over the whole series without restarts.
(a) should reproduce the stored values; the gap to (b) shows the effect of the restart rule.
Usage: PYTHONPATH=src python3 tools/reconcile_phase4b.py --phase4b ../phase4b --cohort 2026-06 --types 11 7 1
Prints aggregates only.
"""
import argparse, glob, json
from pathlib import Path
import numpy as np
import pandas as pd

from sdtwin import paths
from sdtwin.thermal_overlay import fopdt, active_segments, prepare_sp


def main(a):
    P4 = Path(a.phase4b)
    coh = pd.read_parquet(P4 / "restricted" / "thermal_cohort.parquet")
    J = pd.read_parquet(paths.OUT / "linkage" / f"{a.cohort}_rows.parquet"); J = J[J.linked_full]
    out = {}
    for mt in a.types:
        prm = json.loads((P4 / "restricted" / "params" / f"params_{mt}.json").read_text())
        tau, d, rh, rc = prm["m2a"]["tau"], prm["m2a"]["d"], prm["rh"], prm["rc"]
        pb = pd.read_parquet(P4 / "restricted" / "eval" / f"perbatch_valid_{mt}.parquet")
        pb = pb[pb.pid.isin(set(J.c_ProductionId) & set(coh[coh.mtype == mt].pid))]
        stored = (pb.groupby(["model", "stage"])[["n", "abs"]].sum().pipe(lambda g: g["abs"] / g.n)).round(3)
        G = pd.concat([pd.read_parquet(f) for f in glob.glob(str(P4 / "restricted" / "grid" / f"valid_{mt}_*.parquet"))])
        G = G[G.pid.isin(set(pb.pid))].sort_values(["pid", "minute"])
        acc = {"m2a_restart": [0.0, 0], "m2a_no_restart": [0.0, 0], "ideal": [0.0, 0]}
        for _, g in G.groupby("pid"):
            T = g["T"].to_numpy(float); SP = prepare_sp(g.SP.to_numpy(float)); st = g.stage.to_numpy()
            pr = np.full(len(T), np.nan)
            for s0, e in active_segments(T, SP):
                pr[s0:e] = fopdt(T[s0], SP[s0:e], tau, d, rh, rc); pr[s0] = np.nan
            f0 = np.flatnonzero(~np.isnan(T))[0]; nr = np.full(len(T), np.nan); nr[f0:] = fopdt(T[f0], SP[f0:], tau, d, rh, rc)
            m = (st == 1) & ~np.isnan(pr) & ~np.isnan(T)
            for k, v in (("m2a_restart", pr), ("m2a_no_restart", nr), ("ideal", SP)):
                acc[k][0] += float(np.abs(v[m] - T[m]).sum()); acc[k][1] += int(m.sum())
        out[mt] = {"batches": int(pb.pid.nunique()), "heat_minutes": acc["ideal"][1],
                   "stored_phase4b_heat_mae": {"m2a": float(stored.get(("m2a", 1), np.nan)), "ideal": float(stored.get(("ideal", 1), np.nan))},
                   "recomputed_heat_mae": {k: round(v[0] / v[1], 3) for k, v in acc.items()}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--phase4b", required=True); ap.add_argument("--cohort", default="2026-06")
    ap.add_argument("--types", nargs="+", default=["11", "7", "1"]); main(ap.parse_args())
