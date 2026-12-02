import numpy as np

from sdtwin.forecast import batch_rows, run_model
from sdtwin.thermal_overlay import fopdt_hold

P = dict(tau=6.0, d=2, rh=1.5, rc=2.0)


def synthetic(n=200, seed=1):
    rng = np.random.default_rng(seed)
    SP = np.r_[np.full(40, 60.0), np.full(60, 98.0), np.full(20, 0.0), np.full(n - 120, 70.0)]
    T = np.empty(n); T[0] = 30.0
    for k in range(n - 1):
        T[k + 1] = T[k] + np.clip((SP[max(k - 2, 0)] - T[k]) * 0.15, -2, 1.5) if SP[max(k - 2, 0)] > 5 else T[k]
    return np.round(T + rng.normal(0, 0.2, n), 1), SP


def test_oracle_matches_reference():
    T, SP = synthetic()
    t = 30; idx = np.clip(t + np.arange(60) - P["d"], 0, len(SP) - 1)
    vec = run_model(np.array([T[t]]), SP[idx][None, :], P["tau"], P["d"], P["rh"], P["rc"], 60)[0]
    ref = fopdt_hold(T[t], SP[t - P["d"]:t - P["d"] + 61], P["tau"], 0, P["rh"], P["rc"])   # delay applied by slicing
    assert np.allclose(vec[:61], ref[:61], atol=1e-9)


def test_held_setpoint_uses_no_future():
    T, SP = synthetic(); SP2 = SP.copy(); SP2[36:] = 120.0      # change the future only (after t + d)
    R1, _ = batch_rows(T, SP, P); R2, _ = batch_rows(T, SP2, P)
    a = R1[R1.i == 35]; b = R2[R2.i == 35]
    assert np.allclose(a.ae_persistence, b.ae_persistence) and np.allclose(a.ae_m2a_held, b.ae_m2a_held)
    assert np.allclose(a.ae_trend, b.ae_trend) and np.allclose(a.ae_held_sp, b.ae_held_sp)


def test_coverage_and_off_period_flags():
    T, SP = synthetic(); R, c = batch_rows(T, SP, P)
    assert c[60]["after_batch_end"] > 0 and c[5]["evaluated"] + c[5]["after_batch_end"] == c[5]["candidates"]
    x = R[(R.i == 95) & (R.h == 15)].iloc[0]
    assert x.crosses_off and x.sp_changed and not x.same_segment
