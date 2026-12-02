"""Simulator and protocol segmentation (synthetic data)."""
import numpy as np
from sdtwin.thermal_overlay import fopdt, simulate, active_segments, stages


def reference(T0, SP, tau, d, rh, rc):          # line-by-line restatement of the earlier sim_fopdt for one batch
    a = 1 - np.exp(-1 / tau); x = T0; out = [x]
    for k in range(len(SP) - 1):
        x = x + np.clip((SP[max(k - d, 0)] - x) * a, -rc, rh); out.append(x)
    return np.array(out)


def test_matches_reference_with_rate_limits_and_delay():
    rng = np.random.default_rng(0)
    for _ in range(20):
        SP = np.repeat(rng.uniform(20, 130, 8), 15); tau = rng.choice([1, 2, 5, 10]); d = int(rng.integers(0, 4))
        assert np.allclose(fopdt(30.0, SP, tau, d, 6, 4), reference(30.0, SP, tau, d, 6, 4))


def test_rate_limit_binds_on_large_step():
    assert np.allclose(np.diff(fopdt(20.0, np.full(10, 100.0), 1.0, 0, 3.0, 3.0)), 3.0)


def test_restarts_at_each_active_setpoint_segment():
    SP = np.r_[np.full(15, 60.0), np.zeros(20), np.full(15, 80.0)]
    T = np.r_[np.full(15, 58.0), np.full(20, 40.0), np.full(15, 75.0)]
    r = simulate(T, SP, 1.0, 0, 5, 5)
    assert active_segments(T, SP) == [(0, 15), (35, 50)]
    assert np.isnan(r["m2a"][0]) and np.isnan(r["m2a"][35])      # first minute of each segment unscored
    assert np.isnan(r["m2a"][20])                                  # inactive setpoint: no prediction
    assert abs(r["m2a"][36] - 80.0) <= 5.0                         # restarted from measured 75, not from a drifted state


def test_short_segments_dropped_and_stage_labels():
    SP = np.r_[np.zeros(5), np.full(8, 60.0), np.zeros(5)]
    assert active_segments(np.full(18, 30.0), SP) == []
    st = stages(np.r_[np.full(20, 40.0), np.linspace(40, 80, 20), np.full(20, 80.0)])
    assert 1 in st and 2 in st and 3 not in st
