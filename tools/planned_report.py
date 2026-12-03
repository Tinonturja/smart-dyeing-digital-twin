"""Compare the causal planned-path forecast with version-1 methods on development data (exploratory).
Same decision times and targets for every method (rows where a program position was available).
Uncertainty: bootstrap over batches; also over machines and over calendar days (clusters), to show
whether the conclusions survive correlation within machines and days.
Writes restricted/planned/<cohort>_PLANNED_REPORT.md and _planned_summary.json.
"""
import argparse, json
import numpy as np
import pandas as pd

from sdtwin import paths
from sdtwin.forecast import HORIZONS, PRIMARY_H

B, SEED = 1000, 0
M = ["persistence", "held_sp", "trend", "m2a_held", "planned_sp", "m2a_planned", "m2a_oracle"]
C = [("m2a_planned", "m2a_held"), ("m2a_planned", "held_sp"), ("m2a_planned", "persistence"), ("m2a_planned", "trend"),
     ("planned_sp", "held_sp"), ("m2a_oracle", "m2a_planned")]


def boot(g, a, b, unit, rng):
    pb = g.groupby(unit).agg(n=("h", "size"), sa=(f"ae_{a}", "sum"), sb=(f"ae_{b}", "sum"))
    k = len(pb); idx = rng.integers(0, k, (B, k)); n = pb.n.to_numpy()[idx].sum(1)
    d = (pb.sa.to_numpy()[idx].sum(1) - pb.sb.to_numpy()[idx].sum(1)) / n
    return [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3), int(k)]


def block(g, rng, units=("pid",)):
    o = {"batches": int(g.pid.nunique()), "forecasts": int(len(g))}
    o.update({f"mae_{m}": round(float(g[f"ae_{m}"].mean()), 3) for m in M})
    pbm = g.groupby("pid")[[f"ae_{m}" for m in M]].mean()
    o.update({f"perbatch_mae_{m}": round(float(pbm[f"ae_{m}"].mean()), 3) for m in M})
    for a, b in C:
        o[f"{a}_minus_{b}"] = {"diff": round(float(g[f"ae_{a}"].mean() - g[f"ae_{b}"].mean()), 3),
                               **{u: boot(g, a, b, u, rng) for u in units}}
    return o


def main(a):
    o = paths.OUT / "planned"
    X = pd.read_parquet(o / f"{a.cohort}_planned_rows.parquet")
    J = pd.read_parquet(paths.OUT / "linkage" / f"{a.cohort}_rows.parquet", columns=["c_ProductionId", "c_StartedDT"])
    J["pid"] = J.c_ProductionId.astype(str); X = X.merge(J[["pid", "c_StartedDT"]], on="pid", how="left")
    X["day"] = X.c_StartedDT.dt.date.astype(str); X["machine"] = X.machine.astype(str)
    cov = X.groupby("h").plan_available.agg(["size", "sum"]).rename(columns={"size": "v1_forecasts", "sum": "with_plan"})
    X = X[X.plan_available]
    rng = np.random.default_rng(SEED)
    S = {"note": "development data (June 2026, already inspected); planned path uses HYPOTHESISED step meanings; m2a_oracle is ORACLE",
         "coverage": cov.reset_index().to_dict("records"), "by_h": {}, "clusters": {"machines": int(X.machine.nunique()), "days": int(X.day.nunique())}}
    for h in HORIZONS:
        g = X[X.h == h]
        S["by_h"][h] = {"all": block(g, rng, ("pid", "machine", "day") if h == PRIMARY_H else ("pid",)),
                        "sp_unchanged (retrospective)": block(g[~g.sp_changed], rng), "sp_changed (retrospective)": block(g[g.sp_changed], rng),
                        "crosses_off (retrospective)": block(g[g.crosses_off], rng), "same_segment only (restricted)": block(g[g.same_segment], rng)}
    g = X[X.h == PRIMARY_H]
    S["by_machine_type_h15"] = {mt: block(gg, rng) for mt, gg in sorted(g.groupby("mtype"), key=lambda t: int(t[0]))}
    pb = g.groupby(["pid", "machine", "mtype"])[[f"ae_{m}" for m in M]].mean().reset_index()
    w = pb[pb.ae_m2a_planned >= pb.ae_m2a_planned.quantile(.95)]
    S["per_batch_h15"] = {"batches": int(len(pb)),
                          "quantiles_m2a_planned": {str(k): round(float(v), 2) for k, v in pb.ae_m2a_planned.quantile([.5, .9, .95, .99]).items()},
                          "share_m2a_planned_better_than_held_sp": round(float((pb.ae_m2a_planned < pb.ae_held_sp).mean()), 3),
                          "share_m2a_planned_better_than_m2a_held": round(float((pb.ae_m2a_planned < pb.ae_m2a_held).mean()), 3),
                          "worst_5pct": {"batches": int(len(w)), "median_mae_m2a_planned": round(float(w.ae_m2a_planned.median()), 2),
                                         "median_mae_held_sp": round(float(w.ae_held_sp.median()), 2),
                                         "by_mtype": {str(k): int(v) for k, v in w.mtype.value_counts().items()}}}
    w.sort_values("ae_m2a_planned", ascending=False).to_csv(o / f"{a.cohort}_planned_worst_h15.csv", index=False)
    (o / f"{a.cohort}_planned_summary.json").write_text(json.dumps(S, indent=1, default=str))
    L = [f"# Planned-path forecast, development data ({a.cohort}): exploratory", "",
         "Development data only (already inspected). The planned path uses HYPOTHESISED meanings of program functions and logged step events; "
         "availability of step events at decision time in live operation is NOT verified. m2a_oracle uses the recorded future setpoint (ORACLE). "
         "Each forecast starts from the observed temperature at the decision time. MAE in C. Intervals: 95% bootstrap, 1000 resamples, seed 0.", "",
         "## Coverage", "", "| h | Version-1 forecasts | With a program position |", "| --- | --- | --- |"]
    L += [f"| {r['h']} | {r['v1_forecasts']:,} | {r['with_plan']:,} |" for r in S["coverage"]]
    L += ["", "## All forecasts", "", "Forecast-weighted MAE (each forecast counts once) and per-batch MAE (each batch counts once).", "",
          "| h | Forecasts | Persistence | Held SP | Trend | Model held SP | Planned SP | Model planned | Model ORACLE | Per-batch: held SP / model planned |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for h, x in S["by_h"].items():
        v = x["all"]
        L.append(f"| {h} | {v['forecasts']:,} | {v['mae_persistence']} | {v['mae_held_sp']} | {v['mae_trend']} | {v['mae_m2a_held']} | {v['mae_planned_sp']} | {v['mae_m2a_planned']} | {v['mae_m2a_oracle']} | {v['perbatch_mae_held_sp']} / {v['perbatch_mae_m2a_planned']} |")
    L += ["", "## Contrasts with batch-bootstrap intervals [low, high, batches]", "", "| h | Subset | planned model minus held-SP model | minus held SP | minus persistence | minus trend | planned SP minus held SP | ORACLE minus planned model |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for h, x in S["by_h"].items():
        for k, v in x.items():
            f = lambda c: f"{v[c]['diff']} {v[c]['pid'][:2]}"
            L.append(f"| {h} | {k} | {f('m2a_planned_minus_m2a_held')} | {f('m2a_planned_minus_held_sp')} | {f('m2a_planned_minus_persistence')} | {f('m2a_planned_minus_trend')} | {f('planned_sp_minus_held_sp')} | {f('m2a_oracle_minus_m2a_planned')} |")
    v = S["by_h"][PRIMARY_H]["all"]
    L += ["", f"## Cluster checks at h = {PRIMARY_H}", "", f"Clusters available: {S['clusters']['machines']} machines, {S['clusters']['days']} calendar days of batch start.", "",
          "| Contrast | Diff | Batch bootstrap | Machine bootstrap | Day bootstrap |", "| --- | --- | --- | --- | --- |"]
    for a_, b_ in C:
        c = v[f"{a_}_minus_{b_}"]; L.append(f"| {a_} minus {b_} | {c['diff']} | {c['pid'][:2]} | {c['machine'][:2]} | {c['day'][:2]} |")
    L += ["", f"## By machine type, h = {PRIMARY_H}", "", "| Type | Batches | Held SP | Model held SP | Planned SP | Model planned | ORACLE | planned model minus held SP [CI] |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for mt, x in S["by_machine_type_h15"].items():
        c = x["m2a_planned_minus_held_sp"]; L.append(f"| {mt} | {x['batches']} | {x['mae_held_sp']} | {x['mae_m2a_held']} | {x['mae_planned_sp']} | {x['mae_m2a_planned']} | {x['mae_m2a_oracle']} | {c['diff']} {c['pid'][:2] if x['batches'] >= 30 else '(under 30 batches)'} |")
    p = S["per_batch_h15"]; ww = p["worst_5pct"]
    L += ["", f"## Per batch, h = {PRIMARY_H}", "", f"Batches {p['batches']}; planned-model per-batch MAE quantiles {p['quantiles_m2a_planned']}. "
          f"Planned model beats held SP in {p['share_m2a_planned_better_than_held_sp']} of batches and the held-SP model in {p['share_m2a_planned_better_than_m2a_held']}. "
          f"Worst 5% ({ww['batches']} batches): median MAE planned model {ww['median_mae_m2a_planned']}, held SP {ww['median_mae_held_sp']}; by type {ww['by_mtype']}. List kept local."]
    (o / f"{a.cohort}_PLANNED_REPORT.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="2026-06"); main(ap.parse_args())
