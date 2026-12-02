"""Machine program per batch, from a step table extracted earlier from the program XML.

What is recorded: the program numbers, each program's stored time, and for each step its index, window,
line, function group, function number, synchronisation flags, theoretical time and maximum time.
What is inferred: program times are taken as minutes (their sum matches c_SetTime/60 in most batches),
and planned program boundaries are placed by adding program times from the batch start. That ignores
waits, holds and manual changes, so it is a plan, not when steps actually ran.
What is undecoded: step parameters (for example target temperatures) and the meaning of function numbers.
"""
import glob
import pandas as pd
import pyarrow.dataset as ds

from . import paths


def _ds(prefix):
    files = sorted(glob.glob(str(paths.PROGRAM / f"{prefix}_*.parquet")))
    return ds.dataset(files, format="parquet") if files else None


def load(pids):
    if paths.PROGRAM is None:
        return {}, {}
    st, me = _ds("rg"), _ds("meta")
    pids = [str(p) for p in pids]
    S = st.to_table(filter=ds.field("pid").isin(pids)).to_pandas() if st else pd.DataFrame()
    M = me.to_table(filter=ds.field("pid").isin(pids)).to_pandas() if me else pd.DataFrame()
    return S, M


def for_batch(pid, S, M):
    m = M[M.pid == pid]
    if m.empty or not bool(m.ok.iloc[0]):
        return None
    m = m.iloc[0]
    split = lambda v: [x.strip() for x in str(v).split(",")] if v is not None and str(v) not in ("None", "nan") else []
    numbers, times = split(m.progNumbers), split(m.programTimes)
    progs = [{"index": i, "number": numbers[i] if i < len(numbers) else None,
              "time": int(times[i]) if i < len(times) and times[i].lstrip("-").isdigit() else None} for i in range(int(m.nprog))]
    s = S[S.pid == pid].sort_values("ord")
    steps = [{"prog": int(r.prog), "idx": int(r.idx), "window": int(r.window), "line": int(r.line), "fgroup": int(r.fgroup),
              "fnum": int(r.fnum), "insync": int(r.insync), "outsync": int(r.outsync), "theo": int(r.theo), "maxt": int(r.maxt)}
             for r in s.itertuples()]
    return {"programs": progs, "steps": steps, "n_steps": int(m.nsteps), "last_change": str(m.modify)}
