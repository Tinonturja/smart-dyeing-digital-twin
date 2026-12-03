"""Causal planned-setpoint-path forecast (development only; semantics are HYPOTHESES, see docs).

At decision minute m the method may use: the program record (stored before the batch starts), the
window-1 step events logged up to the end of minute m, and the recorded setpoint up to m. It builds a
planned setpoint path for the next 60 minutes and feeds it to the frozen model (m2a), initialised from
the observed temperature T(m).

Working interpretation of window-1 functions (consistent with June 2026 data, not plant-confirmed):
  group 1 function 4  go to temperature p1 at gradient p2 (C/min); p2 = 0 -> machine-type default rate
  group 1 function 5  hold for p1 minutes
  group 1 function 3  run at temperature p1 for the theoretical time
  anything else       setpoint unchanged for the theoretical time
For the step running at m, the logged values (temperature; gradient and hold time in tenths) and the
time already spent are used; for later steps, the stored program values and theoretical times.
Waits, operator calls and manual changes are not predictable and are not modelled.
"""
import numpy as np
import pandas as pd

H = 60


def plan_sequence(steps_pid):
    """Window-1 steps in execution order, as arrays. Log program index = record program index + 1."""
    w = steps_pid[steps_pid.window == 1].copy(); w["lprog"] = w.prog + 1; w = w.sort_values(["lprog", "line"])
    g = lambda c: w[c].to_numpy(float) if c in w else np.full(len(w), np.nan)
    return {"lprog": w.lprog.to_numpy(), "line": w.line.to_numpy(), "fg": w.functionGroup.to_numpy(), "fn": w.functionNumber.to_numpy(),
            "theo": np.maximum(w.theoreticalTime.to_numpy(float), 0), "p1": g("p1"), "p2": g("p2")}


def event_index(ev):
    """Window-1 events of one batch, sorted by time, with each start paired to its end time."""
    ev = ev.sort_values("ts").reset_index(drop=True)
    end_ts = np.full(len(ev), np.inf); open_ = {}
    for k, (e, pr, ln, ts) in enumerate(zip(ev.event, ev.prog, ev.line, ev.ts)):
        if e == 1:
            open_.setdefault((pr, ln), []).append(k)
        elif open_.get((pr, ln)):
            end_ts[open_[(pr, ln)].pop(0)] = ts
    is_start = (ev.event == 1).to_numpy()
    last_start = np.maximum.accumulate(np.where(is_start, np.arange(len(ev)), -1)) if len(ev) else np.array([], int)
    col = lambda c: ev[c].to_numpy(float) if c in ev else np.full(len(ev), np.nan)
    return {"ts": ev.ts.to_numpy(), "last_start": last_start, "end_ts": end_ts, "prog": ev.prog.to_numpy(), "line": ev.line.to_numpy(),
            "fg": ev.fg.to_numpy(), "fn": ev.fn.to_numpy(), "theo": ev.theo.to_numpy(float), "v1": col("v1"), "v2": col("v2")}


def _add(path, cur, kind, a, b, dur, rate):
    """Append minutes to path. kind: 'ramp' to a at rate b (C/min), 'set' to a for dur, 'hold' for dur."""
    if kind == "ramp":
        if not (b > 0):
            b = rate
        while abs(a - cur) > 1e-9 and len(path) < H:
            cur = cur + np.sign(a - cur) * min(b, abs(a - cur)); path.append(cur)
        return cur
    if kind == "set":
        cur = a
    for _ in range(int(round(max(dur, 0)))):
        if len(path) >= H:
            break
        path.append(cur)
    return cur


def _step(path, cur, fg, fn, theo, a1, a2, el, rate, logged):
    if fg == 1 and fn == 4 and np.isfinite(a1):
        return _add(path, cur, "ramp", a1, (a2 / 10 if logged else a2) if np.isfinite(a2) else 0, 0, rate)
    if fg == 1 and fn == 5 and np.isfinite(a1):
        return _add(path, cur, "hold", 0, 0, (a1 / 10 if logged else a1) - el, rate)
    if fg == 1 and fn == 3 and np.isfinite(a1) and a1 > 5:
        return _add(path, cur, "set", a1, 0, theo - el, rate)
    return _add(path, cur, "hold", 0, 0, theo - el, rate)


def path_at(seq, E, cutoff_ts, sp_now, rate):
    """Planned setpoint for minutes 1..H after the decision, or None if the program position is unknown."""
    c = int(np.searchsorted(E["ts"], cutoff_ts, side="right"))
    if c == 0 or E["last_start"][c - 1] < 0:
        return None
    j = int(E["last_start"][c - 1])
    pos = np.flatnonzero((seq["lprog"] == E["prog"][j]) & (seq["line"] == E["line"][j]))
    if not len(pos):
        return None
    pos = int(pos[0]); path = []; cur = float(sp_now)
    if E["end_ts"][j] > cutoff_ts:                                   # step still running at the decision
        el = (cutoff_ts - E["ts"][j]) / 60.0
        cur = _step(path, cur, int(E["fg"][j]), int(E["fn"][j]), float(E["theo"][j]), E["v1"][j], E["v2"][j], el, rate, True)
    for k in range(pos + 1, len(seq["line"])):
        if len(path) >= H:
            break
        cur = _step(path, cur, int(seq["fg"][k]), int(seq["fn"][k]), float(seq["theo"][k]), seq["p1"][k], seq["p2"][k], 0.0, rate, False)
    while len(path) < H:
        path.append(cur)                      # program exhausted: hold the last planned value
    return np.asarray(path[:H])
