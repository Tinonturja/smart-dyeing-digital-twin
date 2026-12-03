"""Report one 15-minute forecast experiment (development data, exploratory). See tools/ml_forecast.py.
Writes restricted/ml/REPORT_<exp>.md and summary_<exp>.json; for june also eval_predictions.parquet and
eval_batch_differences.csv (used by the viewer).
Usage: PYTHONPATH=src python3 tools/ml_report.py --exp june|may_transfer|may_prior
"""
import argparse, json
import numpy as np
import pandas as pd

from sdtwin import paths

O = paths.OUT / "ml"; B, SEED = 1000, 0
M = ["persistence", "held_sp", "trend", "m2a_held", "m2a_planned", "ml_basic", "ml_program", "hybrid", "m2a_oracle"]
LABEL = {"persistence": "Persistence", "held_sp": "Held setpoint", "trend": "Trend", "m2a_held": "Thermal model, held SP",
         "m2a_planned": "Thermal model, planned path (program-informed)", "ml_basic": "ML, no program", "ml_program": "ML, with program (program-informed)",
         "hybrid": "Hybrid (planned-path thermal model + ML correction)", "m2a_oracle": "Thermal model, ORACLE (reference only)"}
C = [("hybrid", "held_sp"), ("hybrid", "ml_program"), ("hybrid", "m2a_planned"), ("ml_program", "held_sp"), ("m2a_planned", "held_sp"), ("ml_basic", "held_sp")]
TITLE = {"june": "June 2026, chronological split inside June",
         "may_transfer": "May 2026, retrospective transfer check of the June-trained models (trained on LATER data)",
         "may_prior": "May 2026, models fitted on April 2026 only (earlier data)"}


def boot(g, a, b, unit, rng):
    pb = g.groupby(unit).agg(n=("pid", "size"), sa=(f"ae_{a}", "sum"), sb=(f"ae_{b}", "sum"))
    k = len(pb); idx = rng.integers(0, k, (B, k)); n = pb.n.to_numpy()[idx].sum(1)
    d = (pb.sa.to_numpy()[idx].sum(1) - pb.sb.to_numpy()[idx].sum(1)) / n
    return [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]


def main(exp):
    ev = pd.read_parquet(O / f"exp_{exp}_rows.parquet"); info = json.loads((O / f"exp_{exp}_split.json").read_text())
    ev["day"] = ev.start.dt.date.astype(str); ev["machine"] = ev.machine.astype(str)
    for m in M:
        ev[f"ae_{m}"] = (ev[f"f_{m}"] - ev.target).abs()
    rng = np.random.default_rng(SEED); pbm = ev.groupby("pid")[[f"ae_{m}" for m in M]].mean()
    S = {"experiment": exp, "label": "exploratory; previously inspected period; not an independent test", **{k: info[k] for k in ("train", "eval", "train_mae")},
         "mae": {m: round(float(ev[f"ae_{m}"].mean()), 3) for m in M}, "perbatch_mae": {m: round(float(pbm[f"ae_{m}"].mean()), 3) for m in M}}
    S["contrasts"] = {f"{a} minus {b}": {"diff": round(float(ev[f'ae_{a}'].mean() - ev[f'ae_{b}'].mean()), 3), "batch": boot(ev, a, b, "pid", rng),
                                          "machine": boot(ev, a, b, "machine", rng), "day": boot(ev, a, b, "day", rng),
                                          "share_batches_first_better": round(float((pbm[f'ae_{a}'] < pbm[f'ae_{b}']).mean()), 3)} for a, b in C}
    S["by_sp_change"] = {k: {"forecasts": int(len(g)), **{m: round(float(g[f"ae_{m}"].mean()), 3) for m in M}}
                         for k, g in (("setpoint unchanged in horizon", ev[~ev.sp_changed]), ("setpoint changed in horizon", ev[ev.sp_changed]),
                                      ("crosses setpoint-off period", ev[ev.crosses_off]))}
    S["by_mtype"] = {}
    for mt, g in sorted(ev.groupby("mtype"), key=lambda t: int(t[0])):
        x = {"batches": int(g.pid.nunique()), **{m: round(float(g[f"ae_{m}"].mean()), 3) for m in ("held_sp", "m2a_planned", "ml_program", "hybrid")}}
        if x["batches"] >= 30:
            x["hybrid_minus_held_sp_ci"] = boot(g, "hybrid", "held_sp", "pid", rng); x["hybrid_minus_ml_program_ci"] = boot(g, "hybrid", "ml_program", "pid", rng)
        S["by_mtype"][mt] = x
    q = pbm.quantile([.5, .9, .95, .99]); S["perbatch_quantiles"] = {m: [round(float(v), 2) for v in q[f"ae_{m}"]] for m in ("held_sp", "m2a_planned", "ml_program", "hybrid")}
    w = pbm[pbm.ae_hybrid >= pbm.ae_hybrid.quantile(.95)]
    S["hybrid_worst_5pct"] = {"batches": int(len(w)), **{m: round(float(w[f"ae_{m}"].median()), 2) for m in ("held_sp", "m2a_planned", "ml_program", "hybrid")}}
    S["hybrid_worse_than_held_sp_batches"] = round(float((pbm.ae_hybrid > pbm.ae_held_sp).mean()), 3)
    worse_types = [mt for mt, x in S["by_mtype"].items() if x["hybrid"] > x["held_sp"]]
    (O / f"summary_{exp}.json").write_text(json.dumps(S, indent=1))
    if exp == "june":
        ev.drop(columns=[c for c in ev.columns if c.startswith("ae_")] + ["day"]).to_parquet(O / "eval_predictions.parquet", index=False)
        pd.DataFrame({"pid": pbm.index, "gain": (pbm.ae_held_sp - pbm.ae_hybrid).to_numpy(),
                      "plan_vs_held": (pbm.ae_m2a_planned - pbm.ae_held_sp).to_numpy()}).to_csv(O / "eval_batch_differences.csv", index=False)
    t, e = S["train"], S["eval"]
    L = [f"# 15-minute forecasts: {TITLE[exp]}", "", "**Exploratory.** This period was inspected in earlier work. It is not an independent test.", "",
         "## Split", "", "| Portion | Batch starts (plant clock) | Batches | Forecasts |", "| --- | --- | --- | --- |",
         f"| Training | {t['start_min'][:16]} to {t['start_max'][:16]} | {t['batches']:,} | {t['forecasts']:,} |",
         f"| Evaluation | {e['start_min'][:16]} to {e['start_max'][:16]} | {e['batches']:,} | {e['forecasts']:,} |", "",
         f"Evaluation covers {e['machines']} machines and {e['days']} calendar days. Only forecasts with a program position are used, for every method. "
         "Ramp-rate defaults, step-category codes and models were fitted on the training portion only; model settings are fixed in code and were not tuned.", "",
         "## Mean absolute error at 15 minutes (C)", "", "| Method | All forecasts | Per batch |", "| --- | --- | --- |"]
    L += [f"| {LABEL[m]} | {S['mae'][m]} | {S['perbatch_mae'][m]} |" for m in M]
    L += ["", f"Training-portion MAE: {S['train_mae']}. A small gap between training and evaluation error does not by itself show the models generalise: "
          "the same machines and recurring programs appear in both portions.", "",
          "## Contrasts (difference in MAE, C; 95% bootstrap intervals)", "", "| Contrast | Difference | Over batches | Over machines | Over days | Batches where first is better |", "| --- | --- | --- | --- | --- | --- |"]
    for a, b in C:
        c = S["contrasts"][f"{a} minus {b}"]
        L.append(f"| {LABEL[a]} minus {LABEL[b]} | {c['diff']} | {c['batch']} | {c['machine']} | {c['day']} | {c['share_batches_first_better']} |")
    L += ["", "## Failure cases", "", "| Subset (retrospective label) | Forecasts | Held SP | Thermal planned | ML program | Hybrid |", "| --- | --- | --- | --- | --- | --- |"]
    L += [f"| {k} | {v['forecasts']:,} | {v['held_sp']} | {v['m2a_planned']} | {v['ml_program']} | {v['hybrid']} |" for k, v in S["by_sp_change"].items()]
    L += ["", f"Machine types where the hybrid is worse than the held setpoint: {worse_types or 'none'}. "
          f"Batches where the hybrid is worse than the held setpoint: {S['hybrid_worse_than_held_sp_batches']}. "
          f"Hybrid worst 5% ({S['hybrid_worst_5pct']['batches']} batches), median MAE: held SP {S['hybrid_worst_5pct']['held_sp']}, thermal planned {S['hybrid_worst_5pct']['m2a_planned']}, "
          f"ML program {S['hybrid_worst_5pct']['ml_program']}, hybrid {S['hybrid_worst_5pct']['hybrid']}.", "",
          "## By machine type", "", "| Type | Batches | Held SP | Thermal planned | ML program | Hybrid | Hybrid minus held SP [CI] | Hybrid minus ML program [CI] |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for mt, x in S["by_mtype"].items():
        L.append(f"| {mt} | {x['batches']} | {x['held_sp']} | {x['m2a_planned']} | {x['ml_program']} | {x['hybrid']} | {x.get('hybrid_minus_held_sp_ci', 'under 30 batches')} | {x.get('hybrid_minus_ml_program_ci', 'under 30 batches')} |")
    L += ["", "Per-batch MAE quantiles (p50, p90, p95, p99): " + "; ".join(f"{LABEL[m]} {v}" for m, v in S["perbatch_quantiles"].items()) + ".", "",
          "## Caveats", "", "- Program-informed methods use step meanings inferred from the data (not confirmed by the plant) and assume the running step can be read during a batch (not verified).",
          "- The ORACLE row uses the recorded future setpoint; it is a reference, not a forecast."]
    if exp == "may_transfer":
        L.append("- The models were trained on June and evaluated on May, so training used later data. This checks transfer across months, not forecasting of the future.")
    if exp == "may_prior":
        L.append("- April and May were both in the earlier protocol's validation period and were read there.")
    (O / f"REPORT_{exp}.md").write_text("\n".join(L) + "\n"); print("\n".join(L[:40]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True); main(ap.parse_args().exp)
