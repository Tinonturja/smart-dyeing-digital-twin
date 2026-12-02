"""Locations of inputs and outputs. Override with environment variables.

SDT_PROJECT_DATA  folder holding the batch-database parquet export (read-only)
SDT_SERIES        folder of decoded 1-minute controller series (read-only)
SDT_OUT           folder for restricted outputs (row-level data; never committed)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                     # digital_twin_15day

OUT = Path(os.environ.get("SDT_OUT", ROOT / "restricted"))

# Machine-specific input locations live in an untracked file, restricted/local_paths.json,
# e.g. {"parquet": "...", "series": "...", "parse": "..."}. Environment variables override it.
_local = {}
_cfg = OUT / "local_paths.json"
if _cfg.exists():
    import json
    _local = json.loads(_cfg.read_text())


def _path(env, key):
    v = os.environ.get(env) or _local.get(key)
    if not v:
        return None
    v = Path(v)
    return v if v.is_absolute() else (ROOT / v).resolve()      # relative paths are relative to the project root


PARQUET = _path("SDT_PROJECT_DATA", "parquet")
SERIES = _path("SDT_SERIES", "series")
PARSE = _path("SDT_PARSE", "parse")
PROGRAM = _path("SDT_PROGRAM", "program")      # step table extracted earlier from the program XML

# Controller log clock: log timestamps are UTC unix seconds; t_Batch datetimes are
# plant local time. The offset below was observed (not assumed) on the linked
# cohort; see docs/TIME_ALIGNMENT.md and the linkage report.
LOCAL_UTC_OFFSET_HOURS = 6
