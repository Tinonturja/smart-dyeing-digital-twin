"""Exploratory, retrospective (ORACLE-input) comparison of the thermal model with simple baselines.

Every method is driven by the RECORDED setpoint over the batch window, so this measures how well each
reproduces the recorded bath temperature given the setpoint that actually happened. It is not a forecast.
The cohort month was already inspected in earlier work, so results are exploratory.

Scored minutes: inside the batch window, T and SP present, SP > 0 (SP = 0 is taken to mean temperature
control off; unconfirmed). Classes by setpoint only: 'SP changed in last 10 min' and 'SP steady 10+ min'.
Usage: python -m sdtwin.thermal_eval --cohort 2026-06
Writes restricted/eval/<cohort>_thermal_{perbatch.parquet,summary.json}.
"""
import argparse, glob, json
import numpy as np
import pandas as pd

from . import paths
from .thermal_overlay import Params, simulate

METHODS = ["m2a", "lag1", "delay1", "ideal"]


def run(cohort):
    J = pd.read_parquet(paths.OUT / "linkage" / f"{cohort}_rows.parquet")
    J = J[J.linked_full].set_index("c_ProductionId")
    J["end_minute"] = J.batch_start_minute + (J.c_FinishedDT - J.c_StartedDT).dt.total_seconds() / 60
    P = Params(); rows = []; nomodel = 0
    for f in sorted(glob.glob(str(paths.SERIES / "rg_*.parquet"))):
        s = pd.read_parquet(f, columns=["pid", "minute", "T", "SP"]); s = s[s.pid.isin(J.index)]
        for pid, g in s.groupby("pid"):
            r = J.loc[pid]; mt, p = P.for_machine(r.c_MachineId)
            if p is None:
                nomodel += 1; continue
            g = g[(g.minute >= np.floor(r.batch_start_minute)) & (g.minute <= r.end_minute)].sort_values("minute")
            T, SP = g["T"].to_numpy(float), g.SP.to_numpy(float)
            if len(T) < 2:
                continue
            sim = simulate(T, SP, **p)
            chg = pd.Series(SP).diff().ne(0).rolling(10, min_periods=1).max().astype(bool).to_numpy()
            ok = ~np.isnan(T) & ~np.isnan(SP) & (SP > 0)
            for cls, m in (("all", ok), ("sp_changed_10min", ok & chg), ("sp_steady_10min", ok & ~chg)):
                if m.sum() == 0:
                    continue
                row = dict(pid=pid, machine=r.c_MachineId, mtype=mt, cls=cls, n=int(m.sum()))
                for k in METHODS:
                    row[f"sae_{k}"] = float(np.abs(sim[k][m] - T[m]).sum())
                rows.append(row)
    return pd.DataFrame(rows), nomodel


def summarise(D, nomodel, B=1000, seed=0):
    rng = np.random.default_rng(seed); out = {"note": "ORACLE input (recorded setpoint); exploratory; MAE in degC on identical minutes",
                                              "batches_without_model_for_machine": nomodel}
    for cls, g in D.groupby("cls"):
        g = g.reset_index(drop=True); n = g.n.sum()
        res = {"batches": int(len(g)), "minutes": int(n)}
        for k in METHODS:
            res[f"mae_{k}"] = round(g[f"sae_{k}"].sum() / n, 3)
        idx = rng.integers(0, len(g), size=(B, len(g)))
        nn = g.n.to_numpy()[idx].sum(1)
        for k in ("lag1", "delay1", "ideal"):
            diff = (g.sae_m2a.to_numpy()[idx].sum(1) - g[f"sae_{k}"].to_numpy()[idx].sum(1)) / nn
            res[f"m2a_minus_{k}_ci95"] = [round(float(np.percentile(diff, 2.5)), 3), round(float(np.percentile(diff, 97.5)), 3)]
        by = g.groupby("mtype").agg(batches=("pid", "size"), minutes=("n", "sum"), **{f"s_{k}": (f"sae_{k}", "sum") for k in METHODS})
        res["by_machine_type"] = {mt: {"batches": int(v.batches), **{f"mae_{k}": round(v[f's_{k}'] / v.minutes, 3) for k in METHODS}} for mt, v in by.iterrows()}
        out[cls] = res
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="2026-06"); a = ap.parse_args()
    D, nomodel = run(a.cohort)
    o = paths.OUT / "eval"; o.mkdir(parents=True, exist_ok=True)
    D.to_parquet(o / f"{a.cohort}_thermal_perbatch.parquet", index=False)
    S = summarise(D, nomodel); (o / f"{a.cohort}_thermal_summary.json").write_text(json.dumps(S, indent=1))
    print(json.dumps({k: (v if k in ("note", "batches_without_model_for_machine") else {kk: vv for kk, vv in v.items() if kk != "by_machine_type"}) for k, v in S.items()}, indent=1))
