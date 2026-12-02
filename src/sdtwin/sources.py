"""Column-selective readers for the batch-database parquet tables and decoded series.

All readers are read-only and select columns to stay within 8 GB machines.
"""
from pathlib import Path
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from . import paths

BATCH_COLS = ["c_ProductionId", "c_MachineId", "c_StartedDT", "c_FinishedDT", "c_LoadedDT",
              "c_Text01", "c_Text04", "c_Text05", "c_Text06", "c_Text09", "c_ProcessNo",
              "c_BatchTime", "c_SetTime", "c_StopTime", "c_IdleTime", "c_NumOfAdditions"]
RECIPE_COLS = ["c_ProductionId", "c_PreparationId", "c_SubPreparationId", "c_ProductSeqNo",
               "c_ProductId", "c_ProductDescr", "c_Amount", "c_Unit", "c_ProductType",
               "c_FlexRecipeConcentration", "c_FlexRecipeConcentrationUnit"]
DT_COLS = ["c_StartedDT", "c_FinishedDT", "c_LoadedDT"]


def table(name, columns=None, root=None):
    root = Path(root or paths.PARQUET)
    p = root / name
    if p.is_dir():
        files = sorted(p.glob("*.parquet"))
        return pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)
    return pd.read_parquet(p.with_suffix(".parquet") if not p.exists() else p, columns=columns)


def batches(root=None):
    b = table("t_Batch", BATCH_COLS, root)
    for c in DT_COLS:
        b[c] = pd.to_datetime(b[c], errors="coerce")
    for c in ["c_BatchTime", "c_SetTime", "c_StopTime", "c_IdleTime", "c_NumOfAdditions"]:
        b[c] = pd.to_numeric(b[c], errors="coerce")
    return b


def recipe_lines(ids=None, root=None):
    p = table("t_BatchPrepProducts", RECIPE_COLS, root)
    if ids is not None:
        p = p[p.c_ProductionId.isin(set(ids))]
    return p.copy()


def consumption(root=None):
    c = table("t_BatchConsData", ["c_ProductionId", "c_ConsumptionId", "c_Consumption"], root)
    c["value"] = pd.to_numeric(c.c_Consumption, errors="coerce")
    return c


def log_ids(root=None):
    """Production IDs present in the raw controller-log table (column read only)."""
    root = Path(root or paths.PARQUET)
    f = sorted((root / "t_BatchLogData").glob("*.parquet"))[0]
    return pq.read_table(f, columns=["c_ProductionId"]).column(0).to_pandas()


def series_dataset(path=None):
    return ds.dataset(str(path or paths.SERIES), format="parquet")


def series_for(pids, path=None):
    """Decoded 1-minute series (pid, minute, t0, T, SP, L, Q) for the given production IDs."""
    d = series_dataset(path)
    return d.to_table(filter=ds.field("pid").isin([str(p) for p in pids])).to_pandas()


def series_extent(path=None):
    """Per production ID: log start (t0, UTC unix s) and number of minutes, read file by file."""
    out = []
    for f in sorted(Path(path or paths.SERIES).glob("rg_*.parquet")):
        t = pd.read_parquet(f, columns=["pid", "t0", "minute"])
        if len(t):
            out.append(t.groupby("pid").agg(t0=("t0", "first"), last_minute=("minute", "max"), n=("minute", "size")).reset_index())
    return pd.concat(out, ignore_index=True)


def parse_stats(path=None):
    files = sorted(Path(path or paths.PARSE).glob("rg_*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
