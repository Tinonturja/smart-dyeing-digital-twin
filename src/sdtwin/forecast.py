"""Forecast test of bath temperature at decision times inside a batch (see FORECAST_PROTOCOL.md).

At a decision time t the methods may use only T and SP up to t. Each forecast is initialised from the
OBSERVED temperature T(t); no state is carried from earlier forecasts.
Methods, all scored on the same decision times and targets:
  persistence   T_hat(t+h) = T(t)
  held_sp       T_hat(t+h) = SP(t)
  trend         T_hat(t+h) = T(t) + h * (T(t) - T(t-5)) / 5, limited to the range between T(t) and SP(t)
  m2a_held      earlier model, frozen parameters, driven by recorded SP up to t and SP(t) held afterwards
                (a forecast ASSUMPTION, not known future information)
  m2a_oracle    same model driven by the RECORDED future SP. ORACLE reference only, never a forecast.
In both model runs a delayed setpoint at or below 5 C means no active setpoint: the state is held.
Setpoint handling: values outside 0-140 C are missing, then forward filled only (no back fill, which
would use the future). Targets after the recorded batch finish are not scored (counted as coverage loss).
Usage: python -m sdtwin.forecast --cohort 2026-06 [--shift 0]
Writes restricted/forecast/<cohort>[_shift<s>]_rows.parquet and _coverage.json. Development data only.
"""
import argparse, glob, json
import numpy as np
import pandas as pd

from . import paths
from .thermal_overlay import Params, ACTIVE_SP, MIN_SEG, segments

HORIZONS = (5, 15, 30, 60)
PRIMARY_H = 15
STEP = 5          # minutes between decision times, counted from the batch start
HIST = 10         # minutes of history needed (causal stage uses 10, trend uses 5)
METHODS = ("persistence", "held_sp", "trend", "m2a_held", "m2a_oracle")


def causal_stage(SP, i):
    d = SP[i] - SP[i - HIST]
    return np.select([d > 2, d < -2, (np.abs(d) <= 0.5) & (SP[i] >= 40)], ["heat", "cool", "hold"], "other")


def run_model(T0, SPpath, tau, d, rh, rc, H):
    """Vectorised over decision times. SPpath[:, k] is the setpoint used at step k (already delayed)."""
    a = 1 - np.exp(-1.0 / tau); x = T0.astype(float).copy(); out = np.empty((len(T0), H + 1)); out[:, 0] = x
    for k in range(H):
        tgt = SPpath[:, k]; act = tgt > ACTIVE_SP
        x = np.where(act, x + np.clip((tgt - x) * a, -rc, rh), x); out[:, k + 1] = x
    return out


def batch_rows(T, SP, p, gap=None, hmax=max(HORIZONS)):
    n = len(T); I = np.arange(HIST, n, STEP)
    I = I[(SP[I] > ACTIVE_SP) & ~np.isnan(T[I]) & ~np.isnan(T[I - 5]) & ~np.isnan(SP[I])]
    cov = {h: {"candidates": int(len(I)), "after_batch_end": int((I + h >= n).sum())} for h in HORIZONS}
    if not len(I):
        return None, cov
    d = int(p["d"]); K = np.arange(hmax)
    idx = I[:, None] + K[None, :] - d                                  # delayed setpoint index for step k
    rec = SP[np.clip(idx, 0, n - 1)]
    held = np.where(idx <= I[:, None], rec, SP[I][:, None])
    M_h = run_model(T[I], held, p["tau"], d, p["rh"], p["rc"], hmax)
    M_o = run_model(T[I], rec, p["tau"], d, p["rh"], p["rc"], hmax)
    st = causal_stage(SP, I); slope = (T[I] - T[I - 5]) / 5
    runs = segments(SP > ACTIVE_SP); run_id = np.full(n, -1); run_len = np.zeros(n, int)
    for r, (a, b) in enumerate(runs):
        run_id[a:b] = r; run_len[a:b] = b - a
    out = []
    for h in HORIZONS:
        ok = I + h < n; j = I[ok]; tgt = T[np.clip(I + h, 0, n - 1)][ok]; ok2 = ~np.isnan(tgt)
        cov[h]["target_T_missing"] = int((~ok2).sum()); j = j[ok2]; tgt = tgt[ok2]; sel = np.flatnonzero(ok)[ok2]
        cov[h]["evaluated"] = int(len(j))
        if not len(j):
            continue
        fut = SP[j[:, None] + np.arange(1, h + 1)[None, :]]
        lo = np.minimum(T[j], SP[j]); hi = np.maximum(T[j], SP[j])
        pred = {"persistence": T[j], "held_sp": SP[j], "trend": np.clip(T[j] + slope[sel] * h, lo, hi),
                "m2a_held": M_h[sel, h], "m2a_oracle": M_o[sel, h]}
        r = pd.DataFrame({"i": j, "h": h, "stage": st[sel],
                          "sp_changed": (np.abs(fut - SP[j][:, None]) > 0.5).any(1),
                          "crosses_off": (fut <= ACTIVE_SP).any(1),
                          "same_segment": ~(fut <= ACTIVE_SP).any(1) & (run_len[j] >= MIN_SEG) & (run_id[j + h] == run_id[j]),
                          **{f"ae_{k}": np.abs(v - tgt) for k, v in pred.items()},
                          "err_m2a_held": pred["m2a_held"] - tgt})
        if gap is not None:
            g = np.r_[0, np.cumsum(gap)]; lo_i = np.clip(j - HIST, 0, n); hi_i = np.clip(j + h + 1, 0, n)
            r["near_gap"] = (g[hi_i] - g[lo_i]) > 0
        out.append(r)
    return (pd.concat(out, ignore_index=True) if out else None), cov


def run(cohort, shift_min=0.0, use_gaps=True):
    J = pd.read_parquet(paths.OUT / "linkage" / f"{cohort}_rows.parquet"); J = J[J.linked_full].set_index("c_ProductionId")
    J["w0"] = np.floor(J.batch_start_minute + shift_min)
    J["end"] = J.batch_start_minute + shift_min + (J.c_FinishedDT - J.c_StartedDT).dt.total_seconds() / 60
    F = None
    if use_gaps:
        from .log_gaps import gap_flags
        S_all = pd.concat([pd.read_parquet(f, columns=["pid", "minute", "T"]) for f in glob.glob(str(paths.SERIES / "rg_*.parquet"))])
        F = gap_flags(cohort, S_all[S_all.pid.isin(J.index)]).set_index(["pid", "minute"]).gap_affected
    P = Params(); rows = []; cov = {h: {} for h in HORIZONS}; nob = 0
    for f in sorted(glob.glob(str(paths.SERIES / "rg_*.parquet"))):
        s = pd.read_parquet(f, columns=["pid", "minute", "T", "SP"]); s = s[s.pid.isin(J.index)]
        for pid, g in s.groupby("pid"):
            r = J.loc[pid]; mt, p = P.for_machine(r.c_MachineId)
            if p is None:
                nob += 1; continue
            g = g[(g.minute >= r.w0) & (g.minute <= r.end)].sort_values("minute")
            T = g["T"].to_numpy(float); SP = g.SP.to_numpy(float)
            T[(T < 0) | (T > 140)] = np.nan; SP[(SP < 0) | (SP > 140)] = np.nan
            SP = pd.Series(SP).ffill().to_numpy()
            gap = None if F is None else F.reindex(list(zip([pid] * len(g), g.minute))).fillna(False).to_numpy(bool)
            if len(T) <= HIST:
                continue
            R, c = batch_rows(T, SP, p, gap)
            for h in HORIZONS:
                for k, v in c[h].items():
                    cov[h][k] = cov[h].get(k, 0) + v
            if R is not None:
                rows.append(R.assign(pid=pid, machine=r.c_MachineId, mtype=mt, anchor=r.log_anchor))
    D = pd.concat(rows, ignore_index=True)
    return D, {"horizons": cov, "batches_without_model": nob, "batches_with_rows": int(D.pid.nunique())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="2026-06"); ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--final", metavar="SEAL_LABEL", help="final test: refuses unless the freeze and seal records verify")
    a = ap.parse_args()
    if a.final:
        from .freeze import verify
        print("verified:", verify(a.final))
    D, C = run(a.cohort, a.shift, use_gaps=(a.shift == 0))
    o = paths.OUT / "forecast"; o.mkdir(parents=True, exist_ok=True); tag = a.cohort + ("" if a.shift == 0 else f"_shift{a.shift:+g}")
    D.to_parquet(o / f"{tag}_rows.parquet", index=False); (o / f"{tag}_coverage.json").write_text(json.dumps(C, indent=1))
    print(json.dumps(C, indent=1))
