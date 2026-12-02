"""Retrospective thermal overlay: the earlier identified setpoint-to-temperature model, driven by the
RECORDED setpoint, plus simple baselines on the same minutes.

ORACLE: every trace here uses the recorded setpoint, including its future values, as input. It shows
how well the model reproduces what happened. It is not a forecast and not usable in real time unless
the planned setpoint is known in advance, which the plant has not confirmed.

Model m2a (carried model of the earlier locked protocol), per machine type:
    x[k+1] = x[k] + clip((SP[k-d] - x[k]) * a, -rc, +rh),  a = 1 - exp(-1/tau)
Baselines on identical minutes:
    ideal   T_hat[k] = SP[k]
    delay1  T_hat[k] = SP[k-1]
    lag1    first-order lag, tau = 1 min, no dead time, no rate limits, no fitting
Segmentation follows the earlier locked protocol (Phase 4B, deviation D1): the setpoint is forward/back
filled, a setpoint <= 5 degC means no active setpoint, and the simulation restarts from the measured
temperature at the first valid minute of each active-setpoint segment of 10+ minutes. That first minute
is not scored. An earlier version of this module ran through inactive periods without restarting; that
inflated errors on machine types with frequent setpoint-off periods (see docs/THERMAL_EVALUATION.md).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from . import paths


def fopdt(T0, SP, tau, d, rh, rc):
    """Rate-limited first-order response of one contiguous segment (1-minute steps)."""
    a = 1 - np.exp(-1.0 / tau)
    n = len(SP); out = np.empty(n); x = float(T0); out[0] = x
    for k in range(n - 1):
        tgt = SP[max(k - int(d), 0)]
        x = x + float(np.clip((tgt - x) * a, -rc, rh)); out[k + 1] = x
    return out


ACTIVE_SP = 5.0     # degC; at or below this the setpoint is treated as inactive (protocol D1)
MIN_SEG = 10        # minutes


def segments(valid):
    """Start/end indices of contiguous True runs."""
    v = np.asarray(valid, bool); edges = np.flatnonzero(np.diff(np.r_[0, v.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


def active_segments(T, SP, min_seg=MIN_SEG):
    """Protocol segments: (first valid-T index, end) of each active-setpoint run with >= min_seg minutes."""
    out = []
    for a, b in segments(SP > ACTIVE_SP):
        ok = np.flatnonzero(~np.isnan(T[a:b]))
        if len(ok) and b - (a + ok[0]) >= min_seg:
            out.append((a + ok[0], b))
    return out


def stages(SP):
    """Protocol stage labels from setpoint shape only: 1 heat, 2 hold, 3 cool, 0 other.
    Uses a centred +-5 min window, so it is a retrospective label, not available in real time."""
    sp = np.asarray(SP, float); n = len(sp); d = np.full(n, np.nan)
    if n > 10:
        d[5:n - 5] = sp[10:] - sp[:n - 10]
    s = np.zeros(n, np.int8)
    s[d > 2] = 1; s[d < -2] = 3; s[(np.abs(d) <= 0.5) & (sp >= 40)] = 2
    return s


def prepare_sp(SP):
    return pd.Series(np.asarray(SP, float)).ffill().bfill().to_numpy()


def fopdt_hold(T0, SP, tau, d, rh, rc):
    """As fopdt, but the state is held (not driven) when the delayed setpoint is inactive (<= ACTIVE_SP)."""
    a = 1 - np.exp(-1.0 / tau)
    n = len(SP); out = np.empty(n); x = float(T0); out[0] = x
    for k in range(n - 1):
        tgt = SP[max(k - int(d), 0)]
        if tgt > ACTIVE_SP:
            x = x + float(np.clip((tgt - x) * a, -rc, rh))
        out[k + 1] = x
    return out


def simulate(T, SP, tau, d, rh, rc, min_seg=MIN_SEG, restart=True):
    """m2a and baselines per protocol segment; NaN outside segments and at each segment's first minute.

    Initialisation: with restart=True (protocol) every method starts from the observed temperature at the
    first valid minute of each segment. With restart=False (sensitivity only) m2a is initialised once,
    from the observed temperature at the first scored segment start, and runs on through setpoint-off
    periods with its state held; it is scored on the same minutes as the protocol run."""
    T = np.asarray(T, float); SP = prepare_sp(SP); n = len(T)
    res = {k: np.full(n, np.nan) for k in ("m2a", "ideal", "delay1", "lag1")}
    segs = active_segments(T, SP, min_seg)
    if not restart and segs:
        s_first = segs[0][0]; free = np.full(n, np.nan)
        free[s_first:] = fopdt_hold(T[s_first], SP[s_first:], tau, d, rh, rc)
    for s0, e in segs:
        sp = SP[s0:e]
        res["m2a"][s0:e] = fopdt(T[s0], sp, tau, d, rh, rc) if restart else free[s0:e]
        res["lag1"][s0:e] = fopdt(T[s0], sp, 1.0, 0, 1e9, 1e9)
        res["ideal"][s0:e] = sp
        res["delay1"][s0:e] = np.r_[T[s0], sp[:-1]]
        for k in res:
            res[k][s0] = np.nan
    return res


class Params:
    """Machine -> machine type (from the earlier cohort table) and per-type parameters."""
    def __init__(self, params_dir=None, cohort=None):
        base = paths.SERIES.parent if paths.SERIES else None
        self.dir = Path(params_dir or base / "params")
        coh = pd.read_parquet(cohort or base / "thermal_cohort.parquet", columns=["machine", "mtype"])
        self.mtype = coh.drop_duplicates("machine").set_index("machine").mtype.astype(str).to_dict()
        self._cache = {}

    def for_machine(self, machine):
        mt = self.mtype.get(str(machine))
        if mt is None:
            return None, None
        if mt not in self._cache:
            f = self.dir / f"params_{mt}.json"
            if not f.exists():
                return mt, None
            p = json.loads(f.read_text())
            self._cache[mt] = dict(tau=p["m2a"]["tau"], d=p["m2a"]["d"], rh=p["rh"], rc=p["rc"])
        return mt, self._cache[mt]
