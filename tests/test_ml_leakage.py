"""Leakage tests for the decision-time features and the ML / hybrid models (synthetic data)."""
import numpy as np
import pandas as pd
import pytest

import sdtwin.ml_features as mf
from sdtwin.planned_path import plan_sequence, event_index

P = dict(tau=1.0, d=0, rh=11.0, rc=10.0)
STEPS = pd.DataFrame({"window": [1, 1, 1, 1], "prog": [1, 1, 1, 1], "line": [1, 2, 3, 4],
                      "functionGroup": [1, 1, 1, 1], "functionNumber": [4, 5, 4, 5], "theoreticalTime": [20, 30, 10, 20],
                      "p1": [80.0, 30.0, 60.0, 20.0], "p2": [2.0, 1.0, 0.0, 1.0]})
T0 = 1_700_000_000


def batch(seed, n=240):
    rng = np.random.default_rng(seed)
    SP = np.r_[np.full(20, 40.0), np.linspace(40, 80, 20), np.full(60, 80.0), np.linspace(80, 60, 10), np.full(n - 110, 60.0)]
    T = np.empty(n); T[0] = 35.0
    for k in range(n - 1):
        T[k + 1] = T[k] + np.clip((SP[k] - T[k]) * 0.6, -3, 3)
    T = np.round(T + rng.normal(0, 0.3, n))
    ev = pd.DataFrame([(T0 + 60 * 20, 1, 2, 1, 1, 4, 20, 80, 20), (T0 + 60 * 40, 0, 2, 1, 1, 4, 20, 80, 20),
                       (T0 + 60 * 40, 1, 2, 2, 1, 5, 30, 300, 10), (T0 + 60 * 100, 0, 2, 2, 1, 5, 30, 300, 10),
                       (T0 + 60 * 100, 1, 2, 3, 1, 4, 10, 60, 0)], columns=["ts", "event", "prog", "line", "fg", "fn", "theo", "v1", "v2"])
    return T, SP, np.arange(n), ev


def rows_for(T, SP, mins, ev):
    return pd.DataFrame(mf.decision_rows(T, SP, mins, T0, P, plan_sequence(STEPS), event_index(ev), 5.0))


def scramble_after(T, SP, ev, i, seed):
    rng = np.random.default_rng(seed); T2, SP2 = T.copy(), SP.copy()
    T2[i + 1:] = rng.uniform(20, 130, len(T) - i - 1); SP2[i + 1:] = rng.uniform(0, 130, len(SP) - i - 1)
    cut = T0 + 60 * (i + 1) - 1
    later = ev[ev.ts > cut].copy(); later["v1"] = 125; later["ts"] = later.ts + 300          # change and move future events
    extra = pd.DataFrame([(cut + 1, 1, 2, 4, 1, 5, 20, 999, 10)], columns=ev.columns)       # an event right after the cutoff
    return T2, SP2, pd.concat([ev[ev.ts <= cut], later, extra], ignore_index=True).sort_values("ts")


INPUT_COLS = None


@pytest.mark.parametrize("i", [30, 60, 100, 150])
def test_features_and_forecasts_ignore_the_future(i):
    T, SP, mins, ev = batch(1)
    a = rows_for(T, SP, mins, ev); T2, SP2, ev2 = scramble_after(T, SP, ev, i, 7)
    b = rows_for(T2, SP2, mins, ev2)
    ra, rb = a[a.i == i].iloc[0], b[b.i == i].iloc[0]
    keep = [c for c in a.columns if c not in mf.FUTURE_ONLY]
    for c in keep:
        x, y = ra[c], rb[c]
        assert (pd.isna(x) and pd.isna(y)) or x == pytest.approx(y), c
    assert ra.target != rb.target or ra.m2a_oracle != rb.m2a_oracle     # the scramble did reach the future


def train_frame(seeds):
    out = []
    for s in seeds:
        T, SP, mins, ev = batch(s)
        r = rows_for(T, SP, mins, ev); r["pid"] = str(s); r["mtype"] = "1"; out.append(r)
    return pd.concat(out, ignore_index=True)


@pytest.mark.parametrize("name", ["ml_basic", "ml_program", "hybrid"])
def test_model_predictions_ignore_the_future(name, monkeypatch):
    monkeypatch.setitem(mf.SETTINGS, "min_samples_leaf", 5); monkeypatch.setitem(mf.SETTINGS, "max_iter", 50)
    tr = train_frame(range(10, 22)); tr = tr[tr.plan]; codes = mf.fit_codes(tr); tr = mf.prepare(tr, codes)
    model = mf.fit_model(name, tr)
    T, SP, mins, ev = batch(99); i = 100
    a = mf.prepare(rows_for(T, SP, mins, ev).assign(mtype="1"), codes)
    T2, SP2, ev2 = scramble_after(T, SP, ev, i, 3)
    b = mf.prepare(rows_for(T2, SP2, mins, ev2).assign(mtype="1"), codes)
    assert a[a.i == i].plan.all()
    pa = mf.predict(name, model, a[a.i == i]); pb = mf.predict(name, model, b[b.i == i])
    assert pa == pytest.approx(pb)


def test_model_inputs_exclude_future_columns():
    for feats in mf.MODELS.values():
        assert not mf.FUTURE_ONLY & set(feats)


def test_category_codes_come_from_training_rows_only():
    tr = pd.DataFrame({"step_fg": [1, 1], "step_fn": [4, 5]}); codes = mf.fit_codes(tr)
    ev = train_frame([5]).assign(step_fg=2, step_fn=9)          # a code never seen in training
    assert mf.prepare(ev, codes).step_c.isna().all() and set(codes) == {104, 105}
