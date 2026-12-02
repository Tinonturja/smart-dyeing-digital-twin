"""Write a run record for one thermal evaluation: code version, input versions, split, rules and an
exclusion ledger. Optionally compare with an earlier output to confirm the run reproduces it.
Usage: PYTHONPATH=src python3 tools/eval_record.py --cohort 2026-06 [--previous <prefix>]
Writes restricted/eval/<cohort>_RUN_RECORD.md and _run_record.json. Aggregates only.
"""
import argparse, glob, hashlib, json, platform, subprocess
from pathlib import Path
import numpy as np
import pandas as pd

from sdtwin import paths

SPLIT = [("2025-08-01", "2026-02-01", "identification"), ("2026-02-01", "2026-04-01", "model selection"),
         ("2026-04-01", "2026-10-01", "validation (read once in the earlier protocol)")]


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    return subprocess.run(["git", *a], cwd=paths.ROOT, capture_output=True, text=True).stdout.strip()


def inputs(cohort, phase4b):
    files = {"linkage rows": paths.OUT / "linkage" / f"{cohort}_rows.parquet",
             "machine-to-type mapping": phase4b / "restricted" / "thermal_cohort.parquet",
             "export inventory": paths.PARQUET / "_inventory.json"}
    files.update({f"params type {Path(f).stem.split('_')[1]}": Path(f)
                  for f in sorted(glob.glob(str(phase4b / "restricted" / "params" / "params_*.json")))})
    out = {k: {"file": str(Path(v).resolve().relative_to(paths.ROOT.resolve().parent)), "sha256": sha(v)} for k, v in files.items()}
    ser = sorted(glob.glob(str(paths.SERIES / "rg_*.parquet")))
    h = hashlib.sha256()
    for f in ser:
        h.update(sha(f).encode())
    out["decoded 1-min series"] = {"files": len(ser), "sha256_of_file_hashes": h.hexdigest()}
    return out


def ledger(A, D):
    used = A[A.excluded == ""]
    return {"linked batches": int(len(A)),
            "excluded": {k: int(v) for k, v in A.excluded[A.excluded != ""].value_counts().items()},
            "evaluated batches": int(len(used)),
            "window minutes": int(used.window_min.sum()),
            "T missing in log": int(used.T_missing.sum()), "T outside 0-140": int(used.T_out_of_range.sum()),
            "SP missing in log": int(used.SP_missing.sum()), "SP outside 0-140": int(used.SP_out_of_range.sum()),
            "SP filled (forward/back)": int(used.SP_filled.sum()),
            "SP inactive (<= 5 C) after filling": int(used.SP_inactive.sum()),
            "active-setpoint runs": int(used.active_runs.sum()),
            "runs dropped (< 10 min)": int(used.runs_dropped_short.sum()),
            "segments (restarts)": int(used.restarts.sum()),
            "restart minutes not scored": int(used.restart_minutes_unscored.sum()),
            "T missing inside segments (not scored)": int(used.in_segment_T_missing.sum()),
            "scored minutes": int(used.scored.sum()),
            "restarts per batch (median, p90, max)": [float(used.restarts.median()), float(used.restarts.quantile(.9)), int(used.restarts.max())],
            "scored minutes check (sum of per-stage rows)": int(D.n.sum())}


def reproduce(cohort, prev):
    o = paths.OUT / "eval"
    a = pd.read_parquet(o / f"{cohort}_thermal_perbatch.parquet"); b = pd.read_parquet(o / f"{prev}_thermal_perbatch.parquet")
    k = ["pid", "stage"]; a, b = a.sort_values(k).reset_index(drop=True), b.sort_values(k).reset_index(drop=True)
    same_rows = len(a) == len(b) and (a[k] == b[k]).all().all()
    num = [c for c in a.columns if c.startswith("sae_") or c == "n"]
    maxdiff = float(np.abs(a[num].to_numpy(float) - b[num].to_numpy(float)).max()) if same_rows else None
    s1 = json.loads((o / f"{cohort}_thermal_summary.json").read_text()); s0 = json.loads((o / f"{prev}_thermal_summary.json").read_text())
    return {"compared_with": prev, "same batch x stage rows": bool(same_rows), "max abs difference in sums": maxdiff,
            "summary identical": s1 == s0}


def main(a):
    o = paths.OUT / "eval"
    A = pd.read_parquet(o / f"{a.cohort}_thermal_audit.parquet"); D = pd.read_parquet(o / f"{a.cohort}_thermal_perbatch.parquet")
    R = {"cohort": a.cohort, "code": {"commit": git("rev-parse", "--short", "HEAD"),
                                      "uncommitted changes": git("status", "--porcelain", "--untracked-files=no").splitlines()},
         "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
         "inputs": inputs(a.cohort, Path(a.phase4b)),
         "split": [{"from": f, "to_before": t, "role": r} for f, t, r in SPLIT],
         "split_note": "Every month in the export (Aug 2025 to Sep 2026) falls in an earlier split. No untouched later batches exist.",
         "rules": {"input": "recorded setpoint (ORACLE)", "window": "batch start to recorded finish",
                   "range filter": "T and SP outside 0-140 C set missing", "setpoint filling": "forward fill, then back fill",
                   "inactive setpoint": "SP <= 5 C", "segments": "active runs of 10+ min, starting at first valid T",
                   "restart": "model state set to measured T at each segment start; that minute not scored",
                   "stages": "centred +-5 min setpoint change: heat > 2, cool < -2, hold |d| <= 0.5 and SP >= 40, else other",
                   "bootstrap": "1000 batch resamples, seed 0, 95% percentile interval, types with 30+ batches"},
         "ledger": ledger(A, D)}
    if a.previous:
        R["reproduction"] = reproduce(a.cohort, a.previous)
    (o / f"{a.cohort}_run_record.json").write_text(json.dumps(R, indent=1))
    L = R["ledger"]
    md = [f"# Run record: thermal evaluation, cohort {a.cohort}", "",
          f"Code commit {R['code']['commit']}; uncommitted tracked changes: {len(R['code']['uncommitted changes'])}. "
          f"Python {R['environment']['python']}, pandas {R['environment']['pandas']}, numpy {R['environment']['numpy']}.", "",
          "## Inputs", "", "| Input | File | SHA-256 |", "| --- | --- | --- |"]
    for k, v in R["inputs"].items():
        md.append(f"| {k} | {v.get('file', str(v.get('files')) + ' files')} | {(v.get('sha256') or v['sha256_of_file_hashes'])[:16]}... |")
    md += ["", "## Split", ""] + [f"- {s['from']} to before {s['to_before']}: {s['role']}" for s in R["split"]] + ["", R["split_note"], "",
           "## Rules", ""] + [f"- {k}: {v}" for k, v in R["rules"].items()] + ["", "## Exclusion ledger", "", "| Item | Count |", "| --- | --- |"]
    for k, v in L.items():
        if k == "excluded":
            md += [f"| excluded: {kk} | {vv:,} |" for kk, vv in v.items()]
        else:
            md.append(f"| {k} | {v if isinstance(v, list) else f'{v:,}'} |")
    if "reproduction" in R:
        r = R["reproduction"]
        md += ["", "## Reproduction", "", f"Compared with the earlier output ({r['compared_with']}): same rows {r['same batch x stage rows']}, "
               f"largest difference in error sums {r['max abs difference in sums']}, summary identical {r['summary identical']}."]
    (o / f"{a.cohort}_RUN_RECORD.md").write_text("\n".join(md) + "\n")
    print(json.dumps({"ledger": L, "reproduction": R.get("reproduction"), "commit": R["code"]["commit"],
                      "uncommitted": R["code"]["uncommitted changes"]}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="2026-06"); ap.add_argument("--phase4b", default="../phase4b")
    ap.add_argument("--previous"); main(ap.parse_args())
