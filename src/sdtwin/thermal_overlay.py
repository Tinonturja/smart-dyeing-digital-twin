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
Simulation restarts from the recorded temperature after any gap (missing T or SP).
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


def segments(valid):
    """Start/end indices of contiguous True runs."""
    v = np.asarray(valid, bool); edges = np.flatnonzero(np.diff(np.r_[0, v.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


def simulate(T, SP, tau, d, rh, rc):
    """m2a and baselines over a whole window; NaN where inputs are missing."""
    T = np.asarray(T, float); SP = np.asarray(SP, float); n = len(T)
    res = {k: np.full(n, np.nan) for k in ("m2a", "ideal", "delay1", "lag1")}
    for s, e in segments(~np.isnan(T) & ~np.isnan(SP)):
        t, sp = T[s:e], SP[s:e]
        res["m2a"][s:e] = fopdt(t[0], sp, tau, d, rh, rc)
        res["lag1"][s:e] = fopdt(t[0], sp, 1.0, 0, 1e9, 1e9)
        res["ideal"][s:e] = sp
        dl = np.r_[t[0], sp[:-1]]; res["delay1"][s:e] = dl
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
