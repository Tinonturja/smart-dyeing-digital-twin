"""Decision-time dataset for the 15-minute forecast comparison (development data only, exploratory).

Split: chronological by recorded batch start (plant clock). Batches started before SPLIT_DATE are the
training portion; later ones are the evaluation portion. Anything estimated from data (the default ramp
rate for gradient-0 steps) is estimated from training batches only.

Every feature uses only information available at the decision minute t:
  recorded T and SP up to t; the program record (stored before the batch starts); window-1 step events
  logged up to t; machine type. The target is the observed T(t+15).
Also stored for comparison: persistence, held setpoint, trend, model with held setpoint, model with the
planned path (hypothesised semantics), and the ORACLE model (recorded future setpoint; reference only).
Usage:
  PYTHONPATH=src python3 tools/ml_dataset.py --rates
  PYTHONPATH=src python3 tools/ml_dataset.py --shard k --nshards N      (each k)
  PYTHONPATH=src python3 tools/ml_dataset.py --combine --nshards N
"""
import argparse, glob, json
from multiprocessing import Pool
import numpy as np
import pandas as pd

from sdtwin import paths
from sdtwin.forecast import run_model, HIST, STEP
from sdtwin.planned_path import plan_sequence, event_index, path_at, H
from sdtwin.thermal_overlay import Params, ACTIVE_SP

COHORT = "2026-06"; SPLIT_DATE = "2026-06-21"; HZ = 15
OUT = paths.OUT / "ml"
G = {}


def linkage():
    J = pd.read_parquet(paths.OUT / "linkage" / f"{COHORT}_rows.parquet"); J = J[J.linked_full].copy()
    J["pid"] = J.c_ProductionId.astype(str); J = J.set_index("pid")
    J["w0"] = np.floor(J.batch_start_minute); J["end"] = J.batch_start_minute + (J.c_FinishedDT - J.c_StartedDT).dt.total_seconds() / 60
    J["portion"] = np.where(J.c_StartedDT < pd.Timestamp(SPLIT_DATE), "train", "eval")
    return J


def fit_rates(J):
    """Median recorded setpoint rate in gradient-0 'go to temperature' steps, per machine type, TRAINING batches only."""
    EV = pd.read_parquet(paths.OUT / "planned" / f"{COHORT}_events.parquet"); EV["pid"] = EV.pid.astype(str)
    tr = set(J.index[J.portion == "train"]); EV = EV[(EV.window == 1) & EV.pid.isin(tr)].sort_values(["pid", "ts"])
    k = ["pid", "prog", "window", "line"]; s = EV[EV.event == 1].copy(); e = EV[EV.event == 0].copy()
    s["n"] = s.groupby(k).cumcount(); e["n"] = e.groupby(k).cumcount()
    P = s.merge(e[k + ["n", "ts"]], on=k + ["n"], suffixes=("", "_end")); P["dur"] = (P.ts_end - P.ts) / 60
    q = P[(P.fg == 1) & (P.fn == 4) & (P.v2 == 0) & (P.dur > 2)]
    S = pd.concat([pd.read_parquet(f, columns=["pid", "minute", "t0", "SP"]) for f in glob.glob(str(paths.SERIES / "rg_*.parquet"))])
    S["pid"] = S.pid.astype(str); S = S[S.pid.isin(set(q.pid))]; t0 = S.groupby("pid").t0.first(); S = S.set_index(["pid", "minute"]).SP
    q = q[q.pid.isin(t0.index)].copy()
    sp = lambda p, ts: S.get((p, int((ts - t0[p]) // 60)), np.nan)
    q["a"] = [sp(p, t) for p, t in zip(q.pid, q.ts)]; q["b"] = [sp(p, t) for p, t in zip(q.pid, q.ts_end)]
    q = q[(q.b - q.a).abs() > 5]; q["rate"] = (q.b - q.a).abs() / q.dur
    mt = Params().mtype; q["mtype"] = q.pid.map(J.c_MachineId.astype(str)).map(mt)
    r = q.groupby("mtype").rate.median().round(3).to_dict(); r["_pooled"] = round(float(q.rate.median()), 3); r["_n_steps"] = int(len(q))
    (OUT / "rates_train.json").write_text(json.dumps(r, indent=1)); print("rates (train only):", r)


def one_file(f):
    J, STg, EVg, rates = G["J"], G["STg"], G["EVg"], G["rates"]
    P = Params(); out = []
    s = pd.read_parquet(f, columns=["pid", "minute", "t0", "T", "SP"]); s["pid"] = s.pid.astype(str); s = s[s.pid.isin(J.index)]
    for pid, g in s.groupby("pid"):
        r = J.loc[pid]; mt, p = P.for_machine(r.c_MachineId)
        if p is None:
            continue
        g = g[(g.minute >= r.w0) & (g.minute <= r.end)].sort_values("minute")
        T = g["T"].to_numpy(float); SP = g.SP.to_numpy(float); mins = g.minute.to_numpy(); n = len(T)
        if n <= HIST + HZ:
            continue
        t0 = int(g.t0.iloc[0])
        T[(T < 0) | (T > 140)] = np.nan; SP[(SP < 0) | (SP > 140)] = np.nan; SP = pd.Series(SP).ffill().to_numpy()
        I = np.arange(HIST, n, STEP); I = I[(SP[I] > ACTIVE_SP) & ~np.isnan(T[I]) & ~np.isnan(T[I - 5]) & ~np.isnan(SP[I])]
        I = I[(I + HZ < n)]; I = I[~np.isnan(T[I + HZ])]
        if not len(I):
            continue
        seq, E = STg.get(pid), EVg.get(pid); rate = float(rates.get(str(mt), rates["_pooled"])); d = int(p["d"])
        K = np.arange(H); idx = I[:, None] + K[None, :] - d
        rec = SP[np.clip(idx, 0, n - 1)]; held = np.where(idx <= I[:, None], rec, SP[I][:, None])
        Mh = run_model(T[I], held, p["tau"], d, p["rh"], p["rc"], H)[:, HZ]
        Mo = run_model(T[I], rec, p["tau"], d, p["rh"], p["rc"], H)[:, HZ]
        for q, i in enumerate(I):
            cut = t0 + 60 * (int(mins[i]) + 1) - 1
            pth = None if seq is None or E is None else path_at(seq, E, cut, SP[i], rate)
            row = dict(pid=pid, i=int(i), machine=str(r.c_MachineId), mtype=str(mt), portion=r.portion, start=r.c_StartedDT,
                       T0=T[i], T5=T[i - 5], T10=T[i - 10], SP0=SP[i], SP10=SP[i - 10], tmin=float(i),
                       target=T[i + HZ], m2a_held=Mh[q], m2a_oracle=Mo[q],
                       sp_changed=bool((np.abs(SP[i + 1:i + HZ + 1] - SP[i]) > 0.5).any()),
                       crosses_off=bool((SP[i + 1:i + HZ + 1] <= ACTIVE_SP).any()), plan=pth is not None)
            if pth is not None:
                j = np.arange(H) - d
                drive = np.where(j <= 0, SP[np.clip(i + j, 0, n - 1)], pth[np.clip(j - 1, 0, H - 1)])
                row["m2a_planned"] = run_model(np.array([T[i]]), drive[None, :], p["tau"], d, p["rh"], p["rc"], H)[0][HZ]
                row["plan5"], row["plan15"], row["plan_mean15"], row["plan_max15"] = pth[4], pth[HZ - 1], pth[:HZ].mean(), pth[:HZ].max()
                c = int(np.searchsorted(E["ts"], cut, side="right")); jj = int(E["last_start"][c - 1])
                row.update(step_fg=int(E["fg"][jj]), step_fn=int(E["fn"][jj]), step_running=bool(E["end_ts"][jj] > cut),
                           step_elapsed=(cut - E["ts"][jj]) / 60.0, step_theo=float(E["theo"][jj]),
                           step_v1=float(E["v1"][jj]) if np.isfinite(E["v1"][jj]) else np.nan,
                           step_v2=float(E["v2"][jj]) if np.isfinite(E["v2"][jj]) else np.nan)
            out.append(row)
    return out


def main(a):
    OUT.mkdir(parents=True, exist_ok=True); J = linkage()
    if a.rates:
        return fit_rates(J)
    if a.combine:
        D = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(OUT / f"part*of{a.nshards}.parquet")))], ignore_index=True)
        D.to_parquet(OUT / f"{COHORT}_h{HZ}.parquet", index=False)
        print(D.groupby("portion").agg(rows=("pid", "size"), batches=("pid", "nunique"), plan=("plan", "mean")).to_string()); return
    ST = pd.read_parquet(paths.OUT / "planned" / f"{COHORT}_steps.parquet"); ST["pid"] = ST.pid.astype(str)
    EV = pd.read_parquet(paths.OUT / "planned" / f"{COHORT}_events.parquet"); EV["pid"] = EV.pid.astype(str); EV = EV[EV.window == 1]
    G.update(J=J, STg={k: plan_sequence(v) for k, v in ST.groupby("pid")}, EVg={k: event_index(v) for k, v in EV.groupby("pid")},
             rates=json.loads((OUT / "rates_train.json").read_text()))
    files = sorted(glob.glob(str(paths.SERIES / "rg_*.parquet")))[a.shard::a.nshards]
    with Pool(4) as pool:
        rows = [r for part in pool.map(one_file, files) for r in part]
    pd.DataFrame(rows).to_parquet(OUT / f"part{a.shard}of{a.nshards}.parquet", index=False); print("shard", a.shard, len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--rates", action="store_true"); ap.add_argument("--combine", action="store_true")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=8); main(ap.parse_args())
