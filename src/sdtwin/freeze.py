"""Freeze and seal records for the final forecast test.

seal(dir):   checksum every file of a received test export WITHOUT opening its contents, and record the
             time. Run on receipt, before anything reads the data.
freeze():    record the protocol, code and parameter files (SHA-256), the git commit and the UTC time.
             Refuses if tracked files have uncommitted changes.
verify():    used by the final run: the freeze record must exist and still match, and the sealed test
             files must still match their checksums.
Records go to restricted/freeze/.
"""
import datetime as dt, glob, hashlib, json, subprocess
from pathlib import Path

from . import paths

FROZEN = ["docs/FORECAST_PROTOCOL.md", "src/sdtwin/*.py", "tools/forecast_report.py", "tools/eval_record.py"]
REC = paths.OUT / "freeze"


def _sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _frozen_files(phase4b):
    files = [Path(f) for pat in FROZEN for f in sorted(glob.glob(str(paths.ROOT / pat)))]
    files += [Path(f) for f in sorted(glob.glob(str(Path(phase4b) / "restricted" / "params" / "params_*.json")))]
    files.append(Path(phase4b) / "restricted" / "thermal_cohort.parquet")
    return {str(f.resolve().relative_to(paths.ROOT.resolve().parent)): _sha(f) for f in files}


def seal(test_dir, label):
    files = sorted(p for p in Path(test_dir).rglob("*") if p.is_file())
    rec = {"label": label, "sealed_utc": _now(), "dir": str(Path(test_dir).resolve()),
           "files": {str(p.relative_to(test_dir)): {"bytes": p.stat().st_size, "sha256": _sha(p)} for p in files}}
    REC.mkdir(parents=True, exist_ok=True); (REC / f"SEAL_{label}.json").write_text(json.dumps(rec, indent=1))
    return rec


def freeze(phase4b="../phase4b", tag="forecast-protocol-v1"):
    git = lambda *a: subprocess.run(["git", *a], cwd=paths.ROOT, capture_output=True, text=True).stdout.strip()
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise SystemExit("refusing to freeze: tracked files have uncommitted changes:\n" + dirty)
    rec = {"frozen_utc": _now(), "commit": git("rev-parse", "HEAD"), "tag": tag, "files": _frozen_files(phase4b)}
    REC.mkdir(parents=True, exist_ok=True)
    if (REC / "FREEZE.json").exists():
        raise SystemExit("a freeze record already exists; a new protocol version needs a new record name")
    (REC / "FREEZE.json").write_text(json.dumps(rec, indent=1))
    return rec


def verify(label, phase4b="../phase4b"):
    f = REC / "FREEZE.json"
    if not f.exists():
        raise SystemExit("final test refused: no freeze record")
    fr = json.loads(f.read_text()); now = _frozen_files(phase4b)
    changed = [k for k in set(fr["files"]) | set(now) if fr["files"].get(k) != now.get(k)]
    if changed:
        raise SystemExit("final test refused: frozen files changed: " + ", ".join(sorted(changed)))
    s = REC / f"SEAL_{label}.json"
    if not s.exists():
        raise SystemExit(f"final test refused: test data '{label}' was not sealed on receipt")
    se = json.loads(s.read_text())
    bad = [k for k, v in se["files"].items() if _sha(Path(se["dir"]) / k) != v["sha256"]]
    if bad:
        raise SystemExit("final test refused: sealed test files changed: " + ", ".join(bad[:5]))
    return {"freeze": fr["frozen_utc"], "seal": se["sealed_utc"], "commit": fr["commit"]}
