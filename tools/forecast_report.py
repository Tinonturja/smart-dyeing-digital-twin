"""Summarise forecast rows: coverage, MAE by method, contrasts with batch-bootstrap intervals, retrospective
breakdowns, machine types, per-batch errors and worst batches. Development data only (exploratory).
Usage: PYTHONPATH=src python3 tools/forecast_report.py --cohort 2026-06 [--tag 2026-06]
Writes restricted/forecast/<tag>_FORECAST_REPORT.md and _forecast_summary.json.
"""
import argparse, json
import numpy as np
import pandas as pd

from sdtwin import paths
from sdtwin.forecast import HORIZONS, PRIMARY_H, METHODS

B, SEED, MIN_B = 1000, 0, 30   # MIN_B: batches needed for a batch-bootstrap interval; cluster bootstraps need 10 clusters
CONTRASTS = [("m2a_held", "persistence"), ("m2a_held", "held_sp"), ("m2a_held", "trend"), ("m2a_oracle", "m2a_held")]


def ci(g, a, b, rng, unit="pid", min_units=MIN_B, show_k=False):
    pb = g.groupby(unit).agg(n=("h", "size"), sa=(f"ae_{a}", "sum"), sb=(f"ae_{b}", "sum"))
    if len(pb) < min_units:
        return None
    idx = rng.integers(0, len(pb), (B, len(pb))); n = pb.n.to_numpy()[idx].sum(1)
    d = (pb.sa.to_numpy()[idx].sum(1) - pb.sb.to_numpy()[idx].sum(1)) / n
    r = [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]
    return r + [f"{len(pb)} {unit}s"] if show_k else r


def block(g, rng, with_ci=True, clusters=False):
    o = {"batches": int(g.pid.nunique()), "decisions": int(len(g))}
    o.update({f"mae_{m}": round(float(g[f"ae_{m}"].mean()), 3) for m in METHODS})
    pbm = g.groupby("pid")[[f"ae_{m}" for m in METHODS]].mean()
    o.update({f"perbatch_mae_{m}": round(float(pbm[f"ae_{m}"].mean()), 3) for m in METHODS})
    if with_ci:
        for a, b in CONTRASTS:
            o[f"{a}_minus_{b}"] = [round(float(g[f"ae_{a}"].mean() - g[f"ae_{b}"].mean()), 3), ci(g, a, b, rng)]
            if clusters:
                o[f"{a}_minus_{b}_machine_ci"] = ci(g, a, b, rng, "machine", 10, True); o[f"{a}_minus_{b}_day_ci"] = ci(g, a, b, rng, "day", 10, True)
                o[f"{a}_minus_{b}_within_provisional_0.1"] = bool(o[f"{a}_minus_{b}"][1] and -0.1 <= o[f"{a}_minus_{b}"][1][0] and o[f"{a}_minus_{b}"][1][1] <= 0.1)
    return o


def main(a):
    o = paths.OUT / "forecast"; tag = a.tag or a.cohort
    D = pd.read_parquet(o / f"{tag}_rows.parquet"); C = json.loads((o / f"{tag}_coverage.json").read_text())
    Jd = pd.read_parquet(paths.OUT / "linkage" / f"{a.cohort}_rows.parquet", columns=["c_ProductionId", "c_StartedDT"])
    D = D.merge(Jd.rename(columns={"c_ProductionId": "pid"}), on="pid", how="left")
    D["day"] = D.c_StartedDT.dt.date.astype(str); D["machine"] = D.machine.astype(str)
    rng = np.random.default_rng(SEED); S = {"note": "development data, exploratory; m2a_oracle is ORACLE", "coverage": {}, "by_h": {}}
    for h in HORIZONS:
        g = D[D.h == h]; c = C["horizons"][str(h)]
        S["coverage"][h] = {**c, "coverage_pct": round(100 * c["evaluated"] / c["candidates"], 1),
                            "same_segment_pct_of_evaluated": round(100 * g.same_segment.mean(), 1),
                            "crosses_off_pct": round(100 * g.crosses_off.mean(), 1), "sp_changed_pct": round(100 * g.sp_changed.mean(), 1)}
        x = {"all": block(g, rng, clusters=(h == PRIMARY_H)),
             "sp_unchanged (retrospective)": block(g[~g.sp_changed], rng), "sp_changed (retrospective)": block(g[g.sp_changed], rng),
             "crosses_off (retrospective)": block(g[g.crosses_off], rng),
             "same_segment only (restricted)": block(g[g.same_segment], rng),
             "bias_m2a_held_mean_signed": round(float(g.err_m2a_held.mean()), 3)}
        if "near_gap" in g:
            x["near_gap"] = block(g[g.near_gap], rng); x["not_near_gap"] = block(g[~g.near_gap], rng, False)
        for st, gg in g.groupby("stage"):
            x[f"stage_at_t={st}"] = block(gg, rng)
        for an, gg in g.groupby("anchor"):
            x[f"anchor={an}"] = block(gg, rng, False)
        S["by_h"][h] = x
    g = D[D.h == PRIMARY_H]
    S["by_machine_type_h15"] = {mt: block(gg, rng) for mt, gg in sorted(g.groupby("mtype"), key=lambda t: int(t[0]))}
    pb = g.groupby(["pid", "machine", "mtype"])[[f"ae_{m}" for m in METHODS]].mean().reset_index()
    pb["n"] = g.groupby("pid").size().reindex(pb.pid).to_numpy()
    q = pb.ae_m2a_held.quantile([.5, .9, .95, .99])
    worst = pb[pb.ae_m2a_held >= pb.ae_m2a_held.quantile(.95)]
    S["per_batch_h15"] = {"batches": int(len(pb)), "mae_m2a_held_quantiles": {str(k): round(float(v), 2) for k, v in q.items()},
                          **{f"share_m2a_held_better_than_{b}": round(float((pb.ae_m2a_held < pb[f"ae_{b}"]).mean()), 3) for b in ("persistence", "held_sp", "trend")},
                          "worst_5pct": {"batches": int(len(worst)), "median_mae_m2a_held": round(float(worst.ae_m2a_held.median()), 2),
                                         "median_mae_persistence": round(float(worst.ae_persistence.median()), 2),
                                         "by_mtype": {str(k): int(v) for k, v in worst.mtype.value_counts().items()},
                                         "share_of_decisions_sp_changed": round(float(g[g.pid.isin(worst.pid)].sp_changed.mean()), 3),
                                         "share_of_decisions_near_gap": round(float(g[g.pid.isin(worst.pid)].near_gap.mean()), 3) if "near_gap" in g else None}}
    pb.to_parquet(o / f"{tag}_perbatch_h15.parquet", index=False)
    worst.sort_values("ae_m2a_held", ascending=False).to_csv(o / f"{tag}_worst_batches_h15.csv", index=False)
    (o / f"{tag}_forecast_summary.json").write_text(json.dumps(S, indent=1, default=str))
    L = [f"# Forecast test on development data ({tag}): exploratory", "",
         "Development data only. Every month in the current export was used in earlier work, so none of this is a final test. "
         "m2a_held assumes the setpoint stays at its current value (an assumption). m2a_oracle uses the recorded future setpoint (ORACLE, reference only). "
         "Each forecast starts from the observed temperature at the decision time. Intervals: 95% batch bootstrap (1000, seed 0), types with 30+ batches. MAE in degC.", "",
         "## Coverage", "", "| h (min) | Decision times | After batch end (not scored) | Evaluated | Coverage % | Same segment % | Crosses off period % | Setpoint changed % |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for h, c in S["coverage"].items():
        L.append(f"| {h} | {c['candidates']:,} | {c['after_batch_end']:,} | {c['evaluated']:,} | {c['coverage_pct']} | {c['same_segment_pct_of_evaluated']} | {c['crosses_off_pct']} | {c['sp_changed_pct']} |")
    def table(title, key_filter):
        L.extend(["", f"## {title}", "", "| h | Subset | Batches | Decisions | Persistence | Held SP | Trend | m2a held | m2a ORACLE | m2a held minus persistence [CI] | minus held SP [CI] | minus trend [CI] |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
        for h, x in S["by_h"].items():
            for k, v in x.items():
                if isinstance(v, dict) and key_filter(k):
                    f = lambda c: f"{v[c][0]} {v[c][1]}" if c in v else ""
                    L.append(f"| {h} | {k} | {v['batches']:,} | {v['decisions']:,} | {v['mae_persistence']} | {v['mae_held_sp']} | {v['mae_trend']} | {v['mae_m2a_held']} | {v['mae_m2a_oracle']} | {f('m2a_held_minus_persistence')} | {f('m2a_held_minus_held_sp')} | {f('m2a_held_minus_trend')} |")
    table("All decision times (main analysis)", lambda k: k == "all")
    L.extend(["", "Per-batch MAE (each batch counts once): " + "; ".join(f"h={h}: persistence {x['all']['perbatch_mae_persistence']}, held SP {x['all']['perbatch_mae_held_sp']}, trend {x['all']['perbatch_mae_trend']}, model held SP {x['all']['perbatch_mae_m2a_held']}" for h, x in S["by_h"].items())])
    v = S["by_h"][PRIMARY_H]["all"]
    L.extend(["", f"Cluster intervals at h = {PRIMARY_H} (batch / machine / day bootstrap):"] + [f"- {a_} minus {b_}: {v[f'{a_}_minus_{b_}'][0]}; batch {v[f'{a_}_minus_{b_}'][1]}, machine {v[f'{a_}_minus_{b_}_machine_ci']}, day {v[f'{a_}_minus_{b_}_day_ci']}; inside the provisional +-0.1 C band: {v[f'{a_}_minus_{b_}_within_provisional_0.1']} (sensitivity only, not an equivalence claim)" for a_, b_ in CONTRASTS])
    table("Retrospective breakdowns and restricted same-segment analysis", lambda k: "retrospective" in k or "restricted" in k)
    table("By stage at decision time (causal label)", lambda k: k.startswith("stage_at_t"))
    table("Near a logging gap, and by log anchor", lambda k: k.startswith("near_gap") or k.startswith("anchor"))
    L += ["", f"Mean signed error of m2a held (prediction minus observed): " + ", ".join(f"h={h}: {x['bias_m2a_held_mean_signed']}" for h, x in S["by_h"].items()), "",
          f"## By machine type, h = {PRIMARY_H}", "", "| Type | Batches | Decisions | Persistence | Held SP | Trend | m2a held | m2a held minus persistence [CI] | minus held SP [CI] | minus trend [CI] |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for mt, v in S["by_machine_type_h15"].items():
        f = lambda c: f"{v[c][0]} {v[c][1]}"
        L.append(f"| {mt} | {v['batches']} | {v['decisions']:,} | {v['mae_persistence']} | {v['mae_held_sp']} | {v['mae_trend']} | {v['mae_m2a_held']} | {f('m2a_held_minus_persistence')} | {f('m2a_held_minus_held_sp')} | {f('m2a_held_minus_trend')} |")
    pbs = S["per_batch_h15"]; w = pbs["worst_5pct"]
    L += ["", f"## Per batch, h = {PRIMARY_H}", "", f"Batches {pbs['batches']}. m2a held per-batch MAE quantiles: {pbs['mae_m2a_held_quantiles']}.",
          f"Share of batches where m2a held beats persistence {pbs['share_m2a_held_better_than_persistence']}, held SP {pbs['share_m2a_held_better_than_held_sp']}, trend {pbs['share_m2a_held_better_than_trend']}.", "",
          f"Worst 5% ({w['batches']} batches): median MAE m2a held {w['median_mae_m2a_held']}, persistence {w['median_mae_persistence']}; by machine type {w['by_mtype']}; "
          f"share of their decisions with a setpoint change in the horizon {w['share_of_decisions_sp_changed']}; near a logging gap {w['share_of_decisions_near_gap']}. "
          f"List: {tag}_worst_batches_h15.csv (local only)."]
    (o / f"{tag}_FORECAST_REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="2026-06"); ap.add_argument("--tag"); main(ap.parse_args())
