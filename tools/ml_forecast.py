"""Data-driven and hybrid 15-minute forecasts on development data (exploratory).

Fitted on the training portion only (batches started before the split date); scored once on the
evaluation portion. Settings are fixed in this file, chosen before scoring, not tuned on evaluation rows.
  ml_basic   gradient-boosted trees predicting T(t+15) - T(t) from recent T, SP and machine type
  ml_program the same plus program-informed features (planned setpoint path, current logged step)
  hybrid     the same inputs as ml_program, predicting the error of the thermal model driven by the
             planned path; forecast = thermal model + predicted correction
All forecasts start from information at t only. Rows without a program position are left out for every
method, so all methods are scored on identical rows.
Usage: PYTHONPATH=src python3 tools/ml_forecast.py --fit ml_basic|ml_program|hybrid ;  then --report
"""
import argparse, json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from sdtwin import paths

O = paths.OUT / "ml"; HZ = 15
SETTINGS = dict(loss="absolute_error", learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=200,
                l2_regularization=0.0, early_stopping=False, random_state=0)
BASE = ["T0", "dT5", "dT10", "SP0", "gap0", "dSP10", "tmin", "mtype_c"]
PROG = ["plan5_d", "plan15_d", "planmean_d", "planmax_d", "step_c", "step_running", "step_elapsed", "step_theo", "step_v1_d", "step_v2"]
CAT = ["mtype_c", "step_c"]


def load():
    D = pd.read_parquet(O / f"2026-06_h{HZ}.parquet"); D = D[D.plan].copy()
    D["dT5"] = D.T0 - D.T5; D["dT10"] = D.T0 - D.T10; D["gap0"] = D.SP0 - D.T0; D["dSP10"] = D.SP0 - D.SP10
    for c, s in [("plan5_d", "plan5"), ("plan15_d", "plan15"), ("planmean_d", "plan_mean15"), ("planmax_d", "plan_max15"), ("step_v1_d", "step_v1")]:
        D[c] = D[s] - D.SP0
    D["step_running"] = D.step_running.astype(float)
    D["mtype_c"] = D.mtype.astype(int)
    codes = {c: k for k, c in enumerate(sorted((D.step_fg * 100 + D.step_fn).dropna().unique()))}
    D["step_c"] = (D.step_fg * 100 + D.step_fn).map(codes).astype(float)
    lo, hi = np.minimum(D.T0, D.SP0), np.maximum(D.T0, D.SP0)
    D["f_persistence"] = D.T0; D["f_held_sp"] = D.SP0; D["f_trend"] = np.clip(D.T0 + HZ * (D.T0 - D.T5) / 5, lo, hi)
    D["f_m2a_held"] = D.m2a_held; D["f_m2a_planned"] = D.m2a_planned; D["f_m2a_oracle"] = D.m2a_oracle
    D["day"] = D.start.dt.date.astype(str)
    return D


def fit(name):
    D = load(); tr = D[D.portion == "train"]; ev = D[D.portion == "eval"]
    feats = BASE if name == "ml_basic" else BASE + PROG
    if name == "hybrid":
        feats = feats + ["m2a_planned_d"]; D["m2a_planned_d"] = D.m2a_planned - D.T0; tr = D[D.portion == "train"]; ev = D[D.portion == "eval"]
        y = tr.target - tr.m2a_planned; base_tr, base_ev = tr.m2a_planned, ev.m2a_planned
    else:
        y = tr.target - tr.T0; base_tr, base_ev = tr.T0, ev.T0
    cat = [f in CAT for f in feats]
    m = HistGradientBoostingRegressor(categorical_features=cat, **SETTINGS).fit(tr[feats], y)
    out = pd.DataFrame({"pid": D.pid, "i": D.i, f"f_{name}": np.r_[base_tr + m.predict(tr[feats]), base_ev + m.predict(ev[feats])]}
                       if False else {"pid": pd.concat([tr.pid, ev.pid]), "i": pd.concat([tr.i, ev.i]),
                                      f"f_{name}": np.r_[base_tr + m.predict(tr[feats]), base_ev + m.predict(ev[feats])]})
    out.to_parquet(O / f"pred_{name}.parquet", index=False)
    print(name, "train MAE %.3f" % np.abs(base_tr + m.predict(tr[feats]) - tr.target).mean(),
          "| eval MAE %.3f" % np.abs(base_ev + m.predict(ev[feats]) - ev.target).mean(), "| features", len(feats))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fit"); a = ap.parse_args()
    if a.fit:
        fit(a.fit)
