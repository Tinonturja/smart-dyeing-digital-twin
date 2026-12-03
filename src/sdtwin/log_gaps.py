"""Suspected logging gaps in the bath temperature channel, on the same minute grid as the decoded series.

The decoded series is zero-order held, so a gap in logging looks like a repeated value. This module
re-reads the raw controller log (read only) and records, for every grid minute, how long it has been
since the last temperature update ("staleness", minutes). Grid origin t0 is the earliest update of
channels 1, 25, 10 or 11, as in the earlier decoder, so minutes line up with the decoded series.
Usage: python -m sdtwin.log_gaps --cohort 2026-06   (resumable; one output file per row group)
Writes restricted/gaps/<cohort>/rg_<g>.parquet (pid, minute, stale_T).
"""
import argparse, struct
from multiprocessing import Pool
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import paths

CH = (1, 25, 10, 11)


def staleness(args):
    pid, h = args
    try:
        b = bytes.fromhex(h[2:] if h.startswith("0x") else h)
    except Exception:
        return None
    i, n = 0, len(b); t_all = []; t_T = []
    while i + 12 <= n:
        typ, ts, ln = struct.unpack_from("<III", b, i)
        if ln > n - i - 12:
            break
        if typ == 27 and ln >= 4:
            k = struct.unpack_from("<I", b, i + 12)[0]
            if 4 + 12 * k + 8 == ln:
                for j in range(k):
                    ch = struct.unpack_from("<I", b, i + 16 + 12 * j)[0]
                    if ch in CH:
                        t_all.append(ts)
                        if ch == 1:
                            t_T.append(ts)
        i += 12 + ln
    if not t_T:
        return None
    t0, t1 = min(t_all), max(t_all)
    m = np.arange(0, (t1 - t0) // 60 + 1); edges = t0 + 60 * (m + 1) - 1
    tt = np.sort(np.asarray(t_T, np.int64)); idx = np.searchsorted(tt, edges, side="right") - 1
    st = np.where(idx >= 0, (edges - tt[np.clip(idx, 0, None)]) / 60.0, np.nan)
    return pd.DataFrame({"pid": pid, "minute": m.astype(np.int32), "stale_T": st.astype(np.float32)})


def main(cohort, workers, budget_s):
    import time
    t_start = time.time()
    J = pd.read_parquet(paths.OUT / "linkage" / f"{cohort}_rows.parquet", columns=["c_ProductionId", "linked_full"])
    want = set(J.loc[J.linked_full, "c_ProductionId"])
    out = paths.OUT / "gaps" / cohort; out.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(paths.PARQUET / "t_BatchLogData" / "part-0000.parquet")
    done = 0
    with Pool(workers) as pool:
        for g in range(pf.metadata.num_row_groups):
            f = out / f"rg_{g:03d}.parquet"
            if f.exists():
                done += 1; continue
            if time.time() - t_start > budget_s:
                break
            ids = pf.read_row_group(g, columns=["c_ProductionId"]).column(0).to_pylist()
            if not want.intersection(ids):
                pd.DataFrame({"pid": pd.Series(dtype="int64")}).to_parquet(f); done += 1; continue
            t = pf.read_row_group(g, columns=["c_ProductionId", "c_Data"]).to_pandas()
            t = t[t.c_ProductionId.isin(want)]
            res = [r for r in pool.map(staleness, list(zip(t.c_ProductionId, t.c_Data)), chunksize=8) if r is not None]
            (pd.concat(res, ignore_index=True) if res else pd.DataFrame({"pid": pd.Series(dtype="int64")})).to_parquet(f, index=False)
            done += 1
    print(f"row groups done {done} of {pf.metadata.num_row_groups}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="2026-06"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--budget", type=float, default=150); a = ap.parse_args(); main(a.cohort, a.workers, a.budget)


GAP_SILENCE_MIN = 10     # minutes without a temperature update
GAP_JUMP_C = 2.0         # and the temperature has moved by more than this when updates resume
GAP_AFTER_MIN = 10       # minutes after the resume still counted as affected


def gap_flags(cohort, series):
    """Per-minute flags. A SUSPECTED logging gap is a silence of GAP_SILENCE_MIN+ minutes in the temperature channel
    that ends with a jump above GAP_JUMP_C (the temperature appears to have changed while nothing was
    logged). Suspected, because the logging rule (on change, dead band, resolution) is not confirmed. Silences
    that end with no jump are treated as 'no change', since the channel is logged on change.
    Returns pid, minute, stale_T, gap_affected (from the silence start to GAP_AFTER_MIN after the resume)."""
    import glob
    G = pd.concat([pd.read_parquet(f) for f in glob.glob(str(paths.OUT / "gaps" / cohort / "rg_*.parquet"))], ignore_index=True)
    M = series[["pid", "minute", "T"]].merge(G, on=["pid", "minute"], how="left").sort_values(["pid", "minute"])
    prev = M.groupby("pid").stale_T.shift(); Tprev = M.groupby("pid")["T"].shift()
    end = (prev >= GAP_SILENCE_MIN) & (M.stale_T < 1) & ((M["T"] - Tprev).abs() > GAP_JUMP_C)
    M["gap_affected"] = False
    for i in np.flatnonzero(end.to_numpy()):
        pid = M.pid.iat[i]; r = M.minute.iat[i]; s0 = r - int(np.ceil(prev.iat[i]))
        M.loc[(M.pid == pid) & (M.minute >= s0) & (M.minute <= r + GAP_AFTER_MIN), "gap_affected"] = True
    return M[["pid", "minute", "stale_T", "gap_affected"]]
