"""Decision-time dataset for one linked cohort (development data only, exploratory).

  --fit-rates : estimate the default ramp rate for gradient-0 'go to temperature' steps from the batches
                of --cohort that started before --before (all of the cohort if omitted). Writes the rates
                and the exact list of batches used.
  --shard/--combine : build rows with src/sdtwin/ml_features.decision_rows, using the given rates file.
Usage:
  PYTHONPATH=src python3 tools/ml_dataset.py --fit-rates --cohort 2026-06 --before 2026-06-21 --rates-out rates_june_train.json
  PYTHONPATH=src python3 tools/ml_dataset.py --cohort 2026-05 --rates rates_june_train.json --tag may_jrates --shard k --nshards 8
  PYTHONPATH=src python3 tools/ml_dataset.py --cohort 2026-05 --tag may_jrates --combine --nshards 8
"""
import argparse, glob, json
from multiprocessing import Pool
import numpy as np
import pandas as pd

from sdtwin import paths
from sdtwin.ml_features import decision_rows
from sdtwin.planned_path import plan_sequence, event_index
from sdtwin.thermal_overlay import Params

OUT = paths.OUT / "ml"
G = {}


def linkage(cohort):
    J = pd.read_parquet(paths.OUT / "linkage" / f"{cohort}_rows.parquet"); J = J[J.linked_full].copy()
    J["pid"] = J.c_ProductionId.astype(str); J = J.set_index("pid")
    J["w0"] = np.floor(J.batch_start_minute); J["end"] = J.batch_start_minute + (J.c_FinishedDT - J.c_StartedDT).dt.total_seconds() / 60
    return J


def rates_from(pairs, sp_lookup, mtype_of):
    """Median |dSP|/duration over gradient-0 ramp steps with a setpoint change above 5 C, per machine type."""
    q = pairs[(pairs.fg == 1) & (pairs.fn == 4) & (pairs.v2 == 0) & (pairs.dur > 2)].copy()
    q["a"] = [sp_lookup(p, t) for p, t in zip(q.pid, q.ts)]; q["b"] = [sp_lookup(p, t) for p, t in zip(q.pid, q.ts_end)]
    q = q[(q.b - q.a).abs() > 5]; q["rate"] = (q.b - q.a).abs() / q.dur; q["mtype"] = q.pid.map(mtype_of)
    r = q.groupby("mtype").rate.median().round(3).to_dict(); r["_pooled"] = round(float(q.rate.median()), 3); r["_n_steps"] = int(len(q))
    return r, sorted(q.pid.unique())


def fit_rates(a):
    J = linkage(a.cohort); tr = J if not a.before else J[J.c_StartedDT < pd.Timestamp(a.before)]
    EV = pd.read_parquet(paths.OUT / "planned" / f"{a.cohort}_events.parquet"); EV["pid"] = EV.pid.astype(str)
    EV = EV[(EV.window == 1) & EV.pid.isin(set(tr.index))].sort_values(["pid", "ts"])
    k = ["pid", "prog", "window", "line"]; s = EV[EV.event == 1].copy(); e = EV[EV.event == 0].copy()
    s["n"] = s.groupby(k).cumcount(); e["n"] = e.groupby(k).cumcount()
    P = s.merge(e[k + ["n", "ts"]], on=k + ["n"], suffixes=("", "_end")); P["dur"] = (P.ts_end - P.ts) / 60
    S = pd.concat([pd.read_parquet(f, columns=["pid", "minute", "t0", "SP"]) for f in glob.glob(str(paths.SERIES / "rg_*.parquet"))])
    S["pid"] = S.pid.astype(str); S = S[S.pid.isin(set(P.pid))]; t0 = S.groupby("pid").t0.first(); S = S.set_index(["pid", "minute"]).SP
    P = P[P.pid.isin(t0.index)]
    mt = Params().mtype
    r, used = rates_from(P, lambda p, ts: S.get((p, int((ts - t0[p]) // 60)), np.nan), tr.c_MachineId.astype(str).map(mt).to_dict())
    rec = {"rates": r, "cohort": a.cohort, "before": a.before, "train_batches": int(len(tr)),
           "train_start_min": str(tr.c_StartedDT.min()), "train_start_max": str(tr.c_StartedDT.max()), "batches_used": used}
    (OUT / a.rates_out).write_text(json.dumps(rec, indent=1)); print(a.rates_out, r, "from", len(used), "batches")


def one_file(f):
    J, STg, EVg, rates = G["J"], G["STg"], G["EVg"], G["rates"]
    P = Params(); out = []
    s = pd.read_parquet(f, columns=["pid", "minute", "t0", "T", "SP"]); s["pid"] = s.pid.astype(str); s = s[s.pid.isin(J.index)]
    for pid, g in s.groupby("pid"):
        r = J.loc[pid]; mt, p = P.for_machine(r.c_MachineId)
        if p is None:
            continue
        g = g[(g.minute >= r.w0) & (g.minute <= r.end)].sort_values("minute")
        T = g["T"].to_numpy(float); SP = g.SP.to_numpy(float)
        T[(T < 0) | (T > 140)] = np.nan; SP[(SP < 0) | (SP > 140)] = np.nan; SP = pd.Series(SP).ffill().to_numpy()
        rows = decision_rows(T, SP, g.minute.to_numpy(), int(g.t0.iloc[0]) if len(g) else 0, p, STg.get(pid), EVg.get(pid),
                             float(rates.get(str(mt), rates["_pooled"])))
        out += [dict(row, pid=pid, machine=str(r.c_MachineId), mtype=str(mt), start=r.c_StartedDT) for row in rows]
    return out


def build(a):
    J = linkage(a.cohort)
    ST = pd.read_parquet(paths.OUT / "planned" / f"{a.cohort}_steps.parquet"); ST["pid"] = ST.pid.astype(str)
    EV = pd.read_parquet(paths.OUT / "planned" / f"{a.cohort}_events.parquet"); EV["pid"] = EV.pid.astype(str); EV = EV[EV.window == 1]
    G.update(J=J, STg={k: plan_sequence(v) for k, v in ST.groupby("pid")}, EVg={k: event_index(v) for k, v in EV.groupby("pid")},
             rates=json.loads((OUT / a.rates).read_text())["rates"])
    files = sorted(glob.glob(str(paths.SERIES / "rg_*.parquet")))[a.shard::a.nshards]
    with Pool(4) as pool:
        rows = [r for part in pool.map(one_file, files) for r in part]
    pd.DataFrame(rows).to_parquet(OUT / f"{a.tag}_part{a.shard}of{a.nshards}.parquet", index=False); print(a.tag, "shard", a.shard, len(rows))


def combine(a):
    D = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(OUT / f"{a.tag}_part*of{a.nshards}.parquet")))], ignore_index=True)
    D.to_parquet(OUT / f"{a.tag}.parquet", index=False)
    print(a.tag, "rows", len(D), "batches", D.pid.nunique(), "with plan", round(float(D.plan.mean()), 4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", required=True); ap.add_argument("--fit-rates", action="store_true")
    ap.add_argument("--before"); ap.add_argument("--rates-out"); ap.add_argument("--rates"); ap.add_argument("--tag")
    ap.add_argument("--combine", action="store_true"); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fit_rates(a) if a.fit_rates else combine(a) if a.combine else build(a)
