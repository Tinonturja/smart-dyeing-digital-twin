"""Score the causal planned-path forecast on development data, on exactly the decision times and
targets of the version-1 forecast rows (inner join on batch, decision minute and horizon).
Writes restricted/planned/<cohort>_planned_rows.parquet. Development data only.
Usage: PYTHONPATH=src python3 tools/planned_forecast.py --cohort 2026-06 --shard k --nshards N  (each k), then --combine --nshards N
"""
import argparse, glob, json
import numpy as np
import pandas as pd

from sdtwin import paths
from sdtwin.forecast import HORIZONS, run_model, HIST, STEP
from sdtwin.planned_path import plan_sequence, event_index, path_at, H
from sdtwin.thermal_overlay import Params, ACTIVE_SP


G = {}


def main(a):
    o = paths.OUT / "planned"
    J = pd.read_parquet(paths.OUT / "linkage" / f"{a.cohort}_rows.parquet"); J = J[J.linked_full].copy()
    J["pid"] = J.c_ProductionId.astype(str); J = J.set_index("pid")
    J["w0"] = np.floor(J.batch_start_minute); J["end"] = J.batch_start_minute + (J.c_FinishedDT - J.c_StartedDT).dt.total_seconds() / 60
    ST = pd.read_parquet(o / f"{a.cohort}_steps.parquet"); ST["pid"] = ST.pid.astype(str)
    EV = pd.read_parquet(o / f"{a.cohort}_events.parquet"); EV["pid"] = EV.pid.astype(str); EV = EV[EV.window == 1]
    rates = json.loads((o / f"{a.cohort}_default_rate_by_mtype.json").read_text())
    STg = {k: plan_sequence(v) for k, v in ST.groupby("pid")}; EVg = {k: event_index(v) for k, v in EV.groupby("pid")}
    G.update(J=J, STg=STg, EVg=EVg, rates=rates)
    files = sorted(glob.glob(str(paths.SERIES / "rg_*.parquet")))[a.shard::a.nshards]
    from multiprocessing import Pool
    with Pool(4) as pool:
        out = [r for part in pool.map(one_file, files) for r in part]
    Q = pd.DataFrame(out, columns=["pid", "i", "h", "plan_available", "ae_planned_sp", "ae_m2a_planned"])
    Q.to_parquet(o / f"{a.cohort}_planned_part{a.shard}of{a.nshards}.parquet", index=False)
    print("shard", a.shard, "rows", len(Q))


def combine(a):
    o = paths.OUT / "planned"
    Q = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(o / f"{a.cohort}_planned_part*of{a.nshards}.parquet")))])
    R = pd.read_parquet(paths.OUT / "forecast" / f"{a.cohort}_rows.parquet"); R["pid"] = R.pid.astype(str)
    X = R.merge(Q, on=["pid", "i", "h"], how="inner")
    X.to_parquet(o / f"{a.cohort}_planned_rows.parquet", index=False)
    print("rows", len(X), "of v1 rows", len(R), "| plan available share by h:", X.groupby("h").plan_available.mean().round(3).to_dict())


def one_file(f):
    J, STg, EVg, rates = G["J"], G["STg"], G["EVg"], G["rates"]
    P = Params(); out = []
    if True:
        s = pd.read_parquet(f, columns=["pid", "minute", "t0", "T", "SP"]); s["pid"] = s.pid.astype(str); s = s[s.pid.isin(J.index)]
        for pid, g in s.groupby("pid"):
            r = J.loc[pid]; mt, p = P.for_machine(r.c_MachineId)
            if p is None:
                continue
            g = g[(g.minute >= r.w0) & (g.minute <= r.end)].sort_values("minute")
            T = g["T"].to_numpy(float); SP = g.SP.to_numpy(float); mins = g.minute.to_numpy(); n = len(T)
            if n <= HIST:
                continue
            t0 = int(g.t0.iloc[0])
            T[(T < 0) | (T > 140)] = np.nan; SP[(SP < 0) | (SP > 140)] = np.nan; SP = pd.Series(SP).ffill().to_numpy()
            I = np.arange(HIST, n, STEP); I = I[(SP[I] > ACTIVE_SP) & ~np.isnan(T[I]) & ~np.isnan(T[I - 5]) & ~np.isnan(SP[I])]
            seq, E = STg.get(pid), EVg.get(pid); rate = float(rates.get(str(mt), 5.0)); d = int(p["d"])
            for i in I:
                pth = None if seq is None or E is None else path_at(seq, E, t0 + 60 * (int(mins[i]) + 1) - 1, SP[i], rate)
                if pth is not None:
                    j = np.arange(H) - d                    # setpoint used at step k is the path at t + k - d
                    drive = np.where(j <= 0, SP[np.clip(i + j, 0, n - 1)], pth[np.clip(j - 1, 0, H - 1)])
                    m = run_model(np.array([T[i]]), drive[None, :], p["tau"], d, p["rh"], p["rc"], H)[0]
                for h in HORIZONS:
                    if i + h >= n or np.isnan(T[i + h]):
                        continue
                    if pth is None:
                        out.append((pid, int(i), h, False, np.nan, np.nan))
                    else:
                        out.append((pid, int(i), h, True, abs(pth[h - 1] - T[i + h]), abs(m[h] - T[i + h])))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="2026-06")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--combine", action="store_true")
    a = ap.parse_args(); combine(a) if a.combine else main(a)
