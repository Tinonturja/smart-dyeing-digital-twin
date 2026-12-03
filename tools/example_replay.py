"""Build a self-contained teaching example using only the standard library."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def schedule(minute):
    """A fictional ramp, hold and cooldown expressed in degrees Celsius."""
    return 32 + min(36, max(0, minute - 10)) - min(36, max(0, minute - 65))


def sample_batch():
    minutes = list(range(121))
    setpoints = [schedule(m) for m in minutes]
    bath = [32.0]
    for target in setpoints[:-1]:
        bath.append(bath[-1] + 0.27 * (target - bath[-1]))
    forecasts = []
    for m in range(10, 106, 5):
        predicted = bath[m]
        for k in range(m, m + 15):
            predicted += 0.35 * (schedule(k) - predicted)
        forecasts.append([m, m + 15, bath[m + 15], setpoints[m], predicted, None, None])
    missing = [None] * len(minutes)
    return {
        "pid": "Synthetic batch", "machine": "Simulation", "lot": "—",
        "loaded": "2000-01-01 08:00:00", "started": "2000-01-01 08:00:00",
        "finished": "2000-01-01 10:00:00", "log_start_local": "2000-01-01 08:00:00",
        "log_anchor": "simulation start", "batch_start_minute": 0, "duration_min": 120,
        "batch_time_min": 120, "has_heating": True, "recipe": [], "program": None,
        "channels_present": {"T": True, "SP": True, "L": False, "Q": False},
        "series": {"minute": minutes, "T": bath, "SP": setpoints, "L": missing,
                   "Q": missing, "M": missing}, "forecasts": forecasts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("synthetic_replay.html"))
    args = parser.parse_args()
    template = (ROOT / "viewer/replay_template.html").read_text()
    payload = {"synthetic": True, "batches": [sample_batch()], "unavailable": [], "results": {}}
    args.out.write_text(template.replace("/*__DATA__*/null", json.dumps(payload)))
