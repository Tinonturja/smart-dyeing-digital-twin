import numpy as np
import pandas as pd

from sdtwin.planned_path import plan_sequence, event_index, path_at

STEPS = pd.DataFrame({"window": [1, 1, 1, 2], "prog": [1, 1, 1, 1], "line": [1, 2, 3, 1],
                      "functionGroup": [1, 1, 1, 2], "functionNumber": [4, 5, 4, 15], "theoreticalTime": [10, 20, 5, 3],
                      "p1": [80.0, 20.0, 60.0, 25.0], "p2": [2.0, 1.0, 0.0, 6.0]})


def events(rows):
    return pd.DataFrame(rows, columns=["ts", "event", "prog", "line", "fg", "fn", "theo", "v1", "v2"])


def test_ramp_then_hold_then_default_rate_cool():
    seq = plan_sequence(STEPS)
    E = event_index(events([(0, 1, 2, 1, 1, 4, 10, 80, 20)]))          # step at log program 2, line 1 started at ts 0
    p = path_at(seq, E, 59, 60.0, 5.0)                                 # one minute in, SP 60
    assert np.allclose(p[:10], [62, 64, 66, 68, 70, 72, 74, 76, 78, 80])   # logged gradient 20 = 2.0 C/min
    assert np.allclose(p[10:30], 80) and p[30] == 75 and p[33] == 60       # 20 min hold, then cool at default 5 C/min


def test_unknown_position_and_future_events_ignored():
    seq = plan_sequence(STEPS)
    E = event_index(events([(600, 1, 2, 1, 1, 4, 10, 80, 20)]))
    assert path_at(seq, E, 599, 60.0, 5.0) is None                    # nothing logged yet at the decision
    E2 = event_index(events([(0, 1, 2, 1, 1, 4, 10, 80, 20), (300, 0, 2, 1, 1, 4, 10, 80, 20), (300, 1, 2, 2, 1, 5, 20, 200, 10)]))
    a = path_at(seq, E2, 299, 70.0, 5.0)                              # before the hold started: still ramping
    b = path_at(seq, E2, 301, 80.0, 5.0)                              # hold running, 20.0 min logged in tenths
    assert a[0] == 72 and np.allclose(b[:20], 80) and b[20] == 75     # remaining hold rounds to whole minutes
