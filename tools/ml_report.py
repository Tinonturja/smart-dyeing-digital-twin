"""Compare all 15-minute forecasts on the evaluation portion (development data, exploratory).
Writes restricted/ml/ML_REPORT.md, ml_summary.json, eval_predictions.parquet and examples for the viewer.
"""
import json
import numpy as np
import pandas as pd

from sdtwin import paths
import importlib.util, sys
spec = importlib.util.spec_from_file_location("mlf", str(paths.ROOT / "tools" / "ml_forecast.py")); mlf = importlib.util.module_from_spec(spec); spec.loader.exec_module(mlf)

O = paths.OUT / "ml"; B, SEED = 1000, 0
M = ["persistence", "held_sp", "trend", "m2a_held", "m2a_planned", "ml_basic", "ml_program", "hybrid", "m2a_oracle"]
LABEL = {"persistence": "Persistence", "held_sp": "Held setpoint", "trend": "Trend", "m2a_held": "Thermal model, held SP",
         "m2a_planned": "Thermal model, planned path", "ml_basic": "ML, no program", "ml_program": "ML, with program",
         "hybrid": "Hybrid (thermal + ML correction)", "m2a_oracle": "Thermal model, ORACLE"}
C = [("hybrid", "m2a_planned"), ("hybrid", "ml_program"), ("ml_program", "m2a_planned"), ("ml_basic", "held_sp"),
     ("ml_basic", "m2a_planned"), ("m2a_planned", "held_sp"), ("hybrid", "held_sp")]


def boot(g, a, b, unit, rng):
    pb = g.groupby(unit).agg(n=("pid", "size"), sa=(f"ae_{a}", "sum"), sb=(f"ae_{b}", "sum"))
    k = len(pb); idx = rng.integers(0, k, (B, k)); n = pb.n.to_numpy()[idx].sum(1)
    d = (pb.sa.to_numpy()[idx].sum(1) - pb.sb.to_numpy()[idx].sum(1)) / n
    return [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]


def main():
    D = mlf.load()
    for n in ("ml_basic", "ml_program", "hybrid"):
        D = D.merge(pd.read_parquet(O / f"pred_{n}.parquet"), on=["pid", "i"], how="left")
    for m in M:
        D[f"ae_{m}"] = (D[f"f_{m}"] - D.target).abs()
    tr, ev = D[D.portion == "train"], D[D.portion == "eval"]
    rng = np.random.default_rng(SEED)
    S = {"note": "June 2026 development data (already inspected); chronological split at 2026-06-21; exploratory; m2a_oracle is ORACLE",
         "rows": {"train": int(len(tr)), "eval": int(len(ev))}, "batches": {"train": int(tr.pid.nunique()), "eval": int(ev.pid.nunique())},
         "eval_days": int(ev.day.nunique()), "eval_machines": int(ev.machine.nunique()),
         "mae_eval": {m: round(float(ev[f"ae_{m}"].mean()), 3) for m in M}, "mae_train": {m: round(float(tr[f"ae_{m}"].mean()), 3) for m in M}}
    pbm = ev.groupby("pid")[[f"ae_{m}" for m in M]].mean()
    S["perbatch_mae_eval"] = {m: round(float(pbm[f"ae_{m}"].mean()), 3) for m in M}
    S["contrasts"] = {f"{a} minus {b}": {"diff": round(float(ev[f'ae_{a}'].mean() - ev[f'ae_{b}'].mean()), 3),
                                          "batch": boot(ev, a, b, "pid", rng), "machine": boot(ev, a, b, "machine", rng), "day": boot(ev, a, b, "day", rng)} for a, b in C}
    S["share_batches_better"] = {f"{a} vs {b}": round(float((pbm[f"ae_{a}"] < pbm[f"ae_{b}"]).mean()), 3) for a, b in C}
    S["by_sp_change"] = {k: {m: round(float(g[f"ae_{m}"].mean()), 3) for m in M} | {"rows": int(len(g))}
                         for k, g in (("setpoint unchanged in horizon", ev[~ev.sp_changed]), ("setpoint changed in horizon", ev[ev.sp_changed]),
                                      ("crosses setpoint-off period", ev[ev.crosses_off]))}
    S["by_mtype"] = {mt: {"batches": int(g.pid.nunique())} | {m: round(float(g[f"ae_{m}"].mean()), 3) for m in M}
                     for mt, g in sorted(ev.groupby("mtype"), key=lambda t: int(t[0]))}
    q = pbm.quantile([.5, .9, .95, .99]); S["perbatch_quantiles"] = {m: [round(float(v), 2) for v in q[f"ae_{m}"]] for m in ("held_sp", "m2a_planned", "ml_program", "hybrid")}
    w = pbm[pbm.ae_hybrid >= pbm.ae_hybrid.quantile(.95)]
    S["hybrid_worst_5pct"] = {"batches": int(len(w)), **{m: round(float(w[f"ae_{m}"].median()), 2) for m in ("held_sp", "m2a_planned", "ml_program", "hybrid")}}
    worse = (pbm.ae_m2a_planned - pbm.ae_held_sp)
    S["planned_worse_than_held"] = {"share_batches": round(float((worse > 0).mean()), 3), "median_excess_in_those": round(float(worse[worse > 0].median()), 2)}
    (O / "ml_summary.json").write_text(json.dumps(S, indent=1))
    keep = ["pid", "i", "machine", "mtype", "target", "T0", "SP0", "plan15", "sp_changed"] + [f"f_{m}" for m in M]
    ev[keep].to_parquet(O / "eval_predictions.parquet", index=False)
    ex = pd.DataFrame({"pid": pbm.index, "gain": (pbm.ae_held_sp - pbm.ae_hybrid).to_numpy(), "plan_vs_held": worse.to_numpy()})
    ex.to_csv(O / "eval_batch_differences.csv", index=False)
    L = ["# 15-minute forecasts: data-driven and hybrid models (development data, exploratory)", "",
         "Split: chronological by batch start inside June 2026 (train before 21 June, evaluate 21 to 30 June). June was already inspected, so this is not an independent test. "
         "All features use information available at the decision time. Ramp-rate defaults and model fitting used training batches only; model settings were fixed before scoring. "
         "Program-informed methods use hypothesised step meanings and assume step events are readable during the batch (not verified).", "",
         f"Evaluation: {S['rows']['eval']:,} forecasts, {S['batches']['eval']} batches, {S['eval_machines']} machines, {S['eval_days']} days. Training: {S['rows']['train']:,} forecasts, {S['batches']['train']} batches.", "",
         "| Method | Eval MAE (forecast-weighted) | Eval MAE (per batch) | Train MAE |", "| --- | --- | --- | --- |"]
    L += [f"| {LABEL[m]} | {S['mae_eval'][m]} | {S['perbatch_mae_eval'][m]} | {S['mae_train'][m]} |" for m in M]
    L += ["", "## Contrasts (evaluation; 95% bootstrap over batches / machines / days)", "", "| Contrast | Difference C | Batches | Machines | Days | Share of batches where first is better |", "| --- | --- | --- | --- | --- | --- |"]
    for a, b in C:
        c = S["contrasts"][f"{a} minus {b}"]; L.append(f"| {LABEL[a]} minus {LABEL[b]} | {c['diff']} | {c['batch']} | {c['machine']} | {c['day']} | {S['share_batches_better'][f'{a} vs {b}']} |")
    L += ["", "## Setpoint changed or not within the horizon (retrospective labels)", "", "| Subset | Rows | " + " | ".join(LABEL[m] for m in M) + " |", "|" + " --- |" * (len(M) + 2)]
    L += [f"| {k} | {v['rows']:,} | " + " | ".join(str(v[m]) for m in M) + " |" for k, v in S["by_sp_change"].items()]
    L += ["", "## By machine type (evaluation)", "", "| Type | Batches | Held SP | Thermal planned | ML program | Hybrid |", "| --- | --- | --- | --- | --- | --- |"]
    L += [f"| {mt} | {v['batches']} | {v['held_sp']} | {v['m2a_planned']} | {v['ml_program']} | {v['hybrid']} |" for mt, v in S["by_mtype"].items()]
    L += ["", "## Per batch", "", "Per-batch MAE quantiles (p50, p90, p95, p99): " + "; ".join(f"{LABEL[m]} {v}" for m, v in S["perbatch_quantiles"].items()) + ".",
          f"Hybrid worst 5% ({S['hybrid_worst_5pct']['batches']} batches), median MAE: held SP {S['hybrid_worst_5pct']['held_sp']}, thermal planned {S['hybrid_worst_5pct']['m2a_planned']}, ML program {S['hybrid_worst_5pct']['ml_program']}, hybrid {S['hybrid_worst_5pct']['hybrid']}.",
          f"Thermal planned is worse than held SP in {S['planned_worse_than_held']['share_batches']} of evaluation batches (median excess {S['planned_worse_than_held']['median_excess_in_those']} C in those)."]
    (O / "ML_REPORT.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
