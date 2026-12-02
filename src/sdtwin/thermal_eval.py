"""Exploratory, retrospective (ORACLE-input) comparison of the thermal model with simple baselines.

All methods are driven by the RECORDED setpoint, so this measures how well each reproduces the recorded
bath temperature given the setpoint that actually happened. It is not a forecast. The cohort month was
already inspected in earlier work, so results are exploratory.

Protocol alignment with the earlier Phase 4B evaluation: same model (m2a per machine type), same
machine-to-type mapping, same segmentation (restart per active-setpoint segment, SP <= 5 inactive,
segments >= 10 min, first minute unscored) and same stage labels. Differences: the window here is the
batch window (start to finish from the batch record), and the cohort is the linked batches of one month.
Usage: python -m sdtwin.thermal_eval --cohort 2026-06
Writes restricted/eval/<cohort>_thermal_perbatch.parquet (one row per batch x stage), _audit.parquet
(one row per linked batch: window, missing and filled minutes, restarts, exclusion reason) and _summary.json.
"""
import argparse, glob, json
import numpy as np
import pandas as pd

from . import paths
from .thermal_overlay import Params, simulate, stages, prepare_sp, segments, active_segments, ACTIVE_SP

METHODS = ["m2a", "lag1", "delay1", "ideal"]
STAGE = {0: "other", 1: "heat", 2: "hold", 3: "cool"}
MIN_BATCHES_FOR_CI = 30


def run(cohort, min_seg=10, restart=True, shift_min=0.0, exclude=None):
    """shift_min moves the batch window (start and end) by that many minutes; exclude is an optional set of
    (pid, minute) pairs left unscored (for example gap-affected minutes). Both are for sensitivity only."""
    J = pd.read_parquet(paths.OUT / "linkage" / f"{cohort}_rows.parquet")
    J = J[J.linked_full].set_index("c_ProductionId")
    J["batch_start_minute"] = J.batch_start_minute + shift_min
    J["end_minute"] = J.batch_start_minute + (J.c_FinishedDT - J.c_StartedDT).dt.total_seconds() / 60
    P = Params(); rows = []; audit = []; skipped = {"no_model_for_machine": 0, "no_scored_minutes": 0}
    seen = set()
    for f in sorted(glob.glob(str(paths.SERIES / "rg_*.parquet"))):
        s = pd.read_parquet(f, columns=["pid", "minute", "T", "SP"]); s = s[s.pid.isin(J.index)]
        for pid, g in s.groupby("pid"):
            seen.add(pid)
            r = J.loc[pid]; mt, p = P.for_machine(r.c_MachineId)
            a = dict(pid=pid, machine=r.c_MachineId, mtype=mt, excluded="")
            if p is None:
                skipped["no_model_for_machine"] += 1; audit.append({**a, "excluded": "no_model_for_machine"}); continue
            g = g[(g.minute >= np.floor(r.batch_start_minute)) & (g.minute <= r.end_minute)].sort_values("minute")
            T = g["T"].to_numpy(float); SP = g.SP.to_numpy(float)
            a.update(window_min=len(T), T_missing=int(np.isnan(T).sum()), SP_missing=int(np.isnan(SP).sum()),
                     T_out_of_range=int(((T < 0) | (T > 140)).sum()), SP_out_of_range=int(((SP < 0) | (SP > 140)).sum()))
            T[(T < 0) | (T > 140)] = np.nan; SP[(SP < 0) | (SP > 140)] = np.nan       # protocol range filter
            if len(T) < 11:
                skipped["no_scored_minutes"] += 1; audit.append({**a, "excluded": "window_under_11_min"}); continue
            spf = prepare_sp(SP); runs = segments(spf > ACTIVE_SP); segs = active_segments(T, spf, min_seg)
            a.update(SP_filled=int(np.isnan(SP).sum()), SP_inactive=int((spf <= ACTIVE_SP).sum()),
                     active_runs=len(runs), runs_dropped_short=len(runs) - len(segs), restarts=len(segs),
                     restart_minutes_unscored=len(segs))
            sim = simulate(T, SP, **p, min_seg=min_seg, restart=restart); st = stages(spf)
            scored = ~np.isnan(sim["m2a"]) & ~np.isnan(T); added = False
            if exclude is not None:
                scored &= ~np.isin(g.minute.to_numpy(), exclude.get(pid, []))
            a.update(in_segment_T_missing=int((~np.isnan(sim["m2a"]) & np.isnan(T)).sum()), scored=int(scored.sum()))
            for code, name in STAGE.items():
                m = scored & (st == code)
                if m.any():
                    rows.append(dict(pid=pid, machine=r.c_MachineId, mtype=mt, stage=name, n=int(m.sum()),
                                     **{f"sae_{k}": float(np.abs(sim[k][m] - T[m]).sum()) for k in METHODS}))
                    added = True
            if not added:
                skipped["no_scored_minutes"] += 1; a["excluded"] = "no_scored_minutes"
            audit.append(a)
    for pid in J.index.difference(pd.Index(list(seen))):
        audit.append(dict(pid=pid, machine=J.loc[pid].c_MachineId, excluded="no_decoded_series"))
    return pd.DataFrame(rows), skipped, pd.DataFrame(audit)


def _boot(g, a, b, B, rng):
    idx = rng.integers(0, len(g), size=(B, len(g)))
    n = g.n.to_numpy()[idx].sum(1)
    d = (g[f"sae_{a}"].to_numpy()[idx].sum(1) - g[f"sae_{b}"].to_numpy()[idx].sum(1)) / n
    return [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]


def block(g, B, rng):
    out = {"batches": int(g.pid.nunique()), "minutes": int(g.n.sum())}
    for k in METHODS:
        out[f"mae_{k}"] = round(g[f"sae_{k}"].sum() / g.n.sum(), 3)
    if out["batches"] >= MIN_BATCHES_FOR_CI:
        bb = g.groupby("pid")[["n"] + [f"sae_{k}" for k in METHODS]].sum().reset_index()
        out["m2a_minus_ideal_ci95"] = _boot(bb, "m2a", "ideal", B, rng)
        out["m2a_minus_lag1_ci95"] = _boot(bb, "m2a", "lag1", B, rng)
    else:
        out["ci"] = f"not computed (fewer than {MIN_BATCHES_FOR_CI} batches)"
    return out


def summarise(D, skipped, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    S = {"note": "ORACLE input (recorded setpoint); retrospective; exploratory; MAE degC on identical minutes; "
                 "CIs are batch-bootstrap 95% intervals of the MAE difference", "skipped": skipped,
         "pooled": {}, "by_machine_type": {}}
    for st, g in D.groupby("stage"):
        S["pooled"][st] = block(g, B, rng)
    for (mt, st), g in D.groupby(["mtype", "stage"]):
        S["by_machine_type"].setdefault(mt, {})[st] = block(g, B, rng)
    return S


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="2026-06"); a = ap.parse_args()
    D, skipped, A = run(a.cohort)
    o = paths.OUT / "eval"; o.mkdir(parents=True, exist_ok=True)
    D.to_parquet(o / f"{a.cohort}_thermal_perbatch.parquet", index=False)
    A.to_parquet(o / f"{a.cohort}_thermal_audit.parquet", index=False)
    S = summarise(D, skipped); (o / f"{a.cohort}_thermal_summary.json").write_text(json.dumps(S, indent=1))
    print(json.dumps({"skipped": S["skipped"], "pooled": S["pooled"]}, indent=1))
