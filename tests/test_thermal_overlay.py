"""The standalone simulator must reproduce the earlier rate-limited first-order step (synthetic data)."""
import numpy as np
from sdtwin.thermal_overlay import fopdt, simulate, segments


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
    out = fopdt(20.0, np.full(10, 100.0), 1.0, 0, 3.0, 3.0)
    assert np.allclose(np.diff(out), 3.0)


def test_restarts_after_gap():
    T = np.array([30, 31, np.nan, 50, 51, 52.0]); SP = np.full(6, 60.0)
    r = simulate(T, SP, 1.0, 0, 5, 5)
    assert np.isnan(r["m2a"][2]) and r["m2a"][3] == 50 and segments(~np.isnan(T)) == [(0, 2), (3, 6)]
