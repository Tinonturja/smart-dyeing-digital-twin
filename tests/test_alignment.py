"""Synthetic tests of the log-to-batch time alignment rules used in linkage."""
from sdtwin.linkage import log_anchor, covers_batch


def test_anchor_prefers_started_then_loaded():
    assert list(log_anchor([0.5, -9500, -6], [300, 0.1, 40])) == ["c_StartedDT", "c_LoadedDT", "neither"]


def test_log_must_cover_batch_start_and_reach_finish():
    assert list(covers_batch([-9500, 1.9, 30, 0], [-1, -14, 0, -40])) == [True, True, False, False]
