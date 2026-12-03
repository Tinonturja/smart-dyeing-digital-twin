"""Decision-time features, feature preparation and models for the 15-minute forecast comparison.

decision_rows() is the single place where forecasts and features are computed from one batch. At a
decision minute i it reads T and SP only up to i, the program record, and window-1 step events logged up
to the end of minute i. The target T(i + HZ) and two retrospective labels (setpoint changed, crosses an
off period) are the only values taken from after i; they are stored as `target`, `sp_changed` and
`crosses_off` and are never model inputs. The ORACLE model also uses the future setpoint and is a
reference only.

prepare() derives model inputs. The only learned preprocessing (the step-function category codes) is
fitted on training rows (fit_codes) and applied unchanged to evaluation rows; unseen codes become missing.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .forecast import run_model, HIST, STEP
from .planned_path import path_at, H
from .thermal_overlay import ACTIVE_SP

HZ = 15
SETTINGS = dict(loss="absolute_error", learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=200,
                l2_regularization=0.0, early_stopping=False, random_state=0)
BASE = ["T0", "dT5", "dT10", "SP0", "gap0", "dSP10", "tmin", "mtype_c"]
PROG = ["plan5_d", "plan15_d", "planmean_d", "planmax_d", "step_c", "step_running", "step_elapsed", "step_theo", "step_v1_d", "step_v2"]
CAT = ["mtype_c", "step_c"]
FUTURE_ONLY = {"target", "sp_changed", "crosses_off", "m2a_oracle"}      # never model inputs
MODELS = {"ml_basic": BASE, "ml_program": BASE + PROG, "hybrid": BASE + PROG + ["m2a_planned_d"]}


def decision_rows(T, SP, mins, t0, p, seq, E, rate, hz=HZ):
    """Rows for every eligible decision minute of one batch window. T, SP: arrays over the window
    (already range-filtered, SP forward-filled); mins: absolute log minutes; t0: log origin (unix s)."""
    n = len(T); out = []
    if n <= HIST + hz:
        return out
    I = np.arange(HIST, n, STEP); I = I[(SP[I] > ACTIVE_SP) & ~np.isnan(T[I]) & ~np.isnan(T[I - 5]) & ~np.isnan(SP[I])]
    I = I[I + hz < n]; I = I[~np.isnan(T[I + hz])]
    d = int(p["d"])
    for i in I:
        k = np.arange(H) - d                                    # setpoint used at model step k is the path at i + k - d
        held = np.where(k <= 0, SP[np.clip(i + k, 0, n - 1)], SP[i])
        rec = SP[np.clip(i + k, 0, n - 1)]                      # ORACLE: recorded future setpoint
        mh = run_model(np.array([T[i]]), held[None, :], p["tau"], d, p["rh"], p["rc"], H)[0][hz]
        mo = run_model(np.array([T[i]]), rec[None, :], p["tau"], d, p["rh"], p["rc"], H)[0][hz]
        cut = t0 + 60 * (int(mins[i]) + 1) - 1
        pth = None if seq is None or E is None else path_at(seq, E, cut, SP[i], rate)
        row = dict(i=int(i), T0=T[i], T5=T[i - 5], T10=T[i - 10], SP0=SP[i], SP10=SP[i - 10], tmin=float(i),
                   m2a_held=mh, m2a_oracle=mo, target=T[i + hz],
                   sp_changed=bool((np.abs(SP[i + 1:i + hz + 1] - SP[i]) > 0.5).any()),
                   crosses_off=bool((SP[i + 1:i + hz + 1] <= ACTIVE_SP).any()), plan=pth is not None)
        if pth is not None:
            drive = np.where(k <= 0, SP[np.clip(i + k, 0, n - 1)], pth[np.clip(k - 1, 0, H - 1)])
            row["m2a_planned"] = run_model(np.array([T[i]]), drive[None, :], p["tau"], d, p["rh"], p["rc"], H)[0][hz]
            row.update(plan5=pth[4], plan15=pth[hz - 1], plan_mean15=pth[:hz].mean(), plan_max15=pth[:hz].max())
            c = int(np.searchsorted(E["ts"], cut, side="right")); j = int(E["last_start"][c - 1])
            row.update(step_fg=int(E["fg"][j]), step_fn=int(E["fn"][j]), step_running=bool(E["end_ts"][j] > cut),
                       step_elapsed=(cut - E["ts"][j]) / 60.0, step_theo=float(E["theo"][j]),
                       step_v1=float(E["v1"][j]) if np.isfinite(E["v1"][j]) else np.nan,
                       step_v2=float(E["v2"][j]) if np.isfinite(E["v2"][j]) else np.nan)
        out.append(row)
    return out


def fit_codes(train):
    return {int(c): k for k, c in enumerate(sorted((train.step_fg * 100 + train.step_fn).dropna().unique()))}


def prepare(D, codes):
    D = D.copy()
    D["dT5"] = D.T0 - D.T5; D["dT10"] = D.T0 - D.T10; D["gap0"] = D.SP0 - D.T0; D["dSP10"] = D.SP0 - D.SP10
    for c, s in [("plan5_d", "plan5"), ("plan15_d", "plan15"), ("planmean_d", "plan_mean15"), ("planmax_d", "plan_max15"), ("step_v1_d", "step_v1")]:
        D[c] = D[s] - D.SP0
    D["step_running"] = D.step_running.astype(float); D["mtype_c"] = D.mtype.astype(int)
    D["step_c"] = (D.step_fg * 100 + D.step_fn).map(codes).astype(float)
    D["m2a_planned_d"] = D.m2a_planned - D.T0
    lo, hi = np.minimum(D.T0, D.SP0), np.maximum(D.T0, D.SP0)
    D["f_persistence"] = D.T0; D["f_held_sp"] = D.SP0; D["f_trend"] = np.clip(D.T0 + HZ * (D.T0 - D.T5) / 5, lo, hi)
    D["f_m2a_held"] = D.m2a_held; D["f_m2a_planned"] = D.m2a_planned; D["f_m2a_oracle"] = D.m2a_oracle
    return D


def fit_model(name, train):
    feats = MODELS[name]; assert not FUTURE_ONLY & set(feats)
    if not train.plan.all():
        raise ValueError("fit on rows with a program position only (plan == True), as in the comparison")
    base = train.m2a_planned if name == "hybrid" else train.T0
    return HistGradientBoostingRegressor(categorical_features=[f in CAT for f in feats], **SETTINGS).fit(train[feats], train.target - base)


def predict(name, model, rows):
    base = rows.m2a_planned if name == "hybrid" else rows.T0
    return base.to_numpy() + model.predict(rows[MODELS[name]])
