"""Command line for seal, freeze and verify (see src/sdtwin/freeze.py).
  PYTHONPATH=src python3 tools/freeze_tools.py seal <test_export_dir> <label>
  PYTHONPATH=src python3 tools/freeze_tools.py freeze      (then: git tag forecast-protocol-v1)
  PYTHONPATH=src python3 tools/freeze_tools.py verify <label>
"""
import json, sys

from sdtwin import freeze

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "seal":
        r = freeze.seal(sys.argv[2], sys.argv[3]); print(f"sealed {len(r['files'])} files at {r['sealed_utc']}")
    elif cmd == "freeze":
        r = freeze.freeze(); print(json.dumps({k: r[k] for k in ("frozen_utc", "commit", "tag")}))
    elif cmd == "verify":
        print(json.dumps(freeze.verify(sys.argv[2])))
