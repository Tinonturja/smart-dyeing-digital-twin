"""Build an offline replay bundle for selected linked batches and write a self-contained HTML page.

Usage:  python -m sdtwin.replay --cohort 2026-06 --pids <production id> ... [--auto 6]
The page replays RECORDED controller values (bath temperature, setpoint, level, inflow) on the
batch's local clock, beside the recipe as SET in the recipe system. It is a historical replay,
not a live view, a forecast or a control tool.
Output: restricted/replay/replay.html (embeds row-level data; never commit or upload).
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

from . import paths, sources, recipe, program
from .thermal_overlay import Params, simulate

PRE_MIN, POST_MIN = 60, 15

UNAVAILABLE = [
    ["pH", "No pH channel in the decoded log channels or the consumption channels; batch notes hold only a fixed 'Required pH' instruction"],
    ["Actual dosing times and amounts", "Recipe gives set amounts and step order only; no dispense or addition timestamps decoded"],
    ["Program step parameters", "Step targets (e.g. temperatures) and function-number meanings are not decoded; only the step skeleton and times are shown"],
    ["When each program step actually ran", "Not recorded as such; planned boundaries are inferred from program times"],
    ["Steam and power per batch", "Plant report steam is water x a fixed factor; no metered steam in this replay"],
    ["Final shade or colour measurement", "No spectrophotometer, dE or lab-to-bulk values in the data"],
    ["Bath concentration, exhaustion, fixation", "Not measured"],
]


def pick_auto(rows, n, seed=0):
    """Linked batches with a heating profile (setpoint >= 60 C during the batch) and dyes, one per machine."""
    c = rows[rows.linked_full].copy()
    return c.sample(frac=1, random_state=seed).drop_duplicates("c_MachineId").head(n).c_ProductionId.tolist()


def bundle(pids, rows):
    rows = rows.set_index("c_ProductionId")
    lines = recipe.prepare(sources.recipe_lines(pids))
    weights = recipe.derived_weights(lines)
    ser = sources.series_for(pids)
    off = pd.Timedelta(hours=paths.LOCAL_UTC_OFFSET_HOURS)
    P = Params()
    progS, progM = program.load(pids)
    out = []
    for pid in pids:
        r = rows.loc[pid]
        s = ser[ser.pid == pid].sort_values("minute")
        if s.empty:
            continue
        log0 = pd.to_datetime(int(s.t0.iloc[0]), unit="s") + off
        m0 = max(0, int(np.floor(r.batch_start_minute)) - PRE_MIN)
        dur = (r.c_FinishedDT - r.c_StartedDT).total_seconds() / 60
        m1 = int(np.ceil(r.batch_start_minute + dur)) + POST_MIN
        w = s[(s.minute >= m0) & (s.minute <= m1)]
        heat = bool((w.SP >= 60).any())
        # ORACLE overlay: thermal model driven by the recorded setpoint, from the batch start onward.
        mt, prm = P.for_machine(r.c_MachineId)
        model = [None] * len(w)
        if prm is not None:
            run_ = (w.minute >= np.floor(r.batch_start_minute)).to_numpy()
            sim = simulate(w["T"].to_numpy(float)[run_], w.SP.to_numpy(float)[run_], **prm)["m2a"]
            k0 = int(np.argmax(run_)) if run_.any() else len(w)
            spw = w.SP.to_numpy(float)
            for i, v in enumerate(sim):
                # hidden where SP = 0 (taken as control off, unconfirmed); those minutes are not scored either
                model[k0 + i] = None if np.isnan(v) or not spw[k0 + i] > 0 else round(float(v), 1)
        g = lines[lines.c_ProductionId == pid]
        wt = weights.loc[pid] if pid in weights.index else None
        num = lambda v, k=1: None if v is None or pd.isna(v) else round(float(v), k)
        out.append({
            "pid": pid,
            "machine": r.c_MachineId, "lot": r.c_Text05, "buyer": r.c_Text01, "colour": r.c_Text09, "fabric": r.c_Text06,
            "process_name": r.c_Text04, "program_no": r.c_ProcessNo,
            "loaded": str(r.c_LoadedDT), "started": str(r.c_StartedDT), "finished": str(r.c_FinishedDT),
            "log_start_local": str(log0), "log_anchor": r.log_anchor,
            "batch_start_minute": round(float(r.batch_start_minute), 2), "duration_min": round(dur, 1),
            "batch_time_min": num(r.c_BatchTime / 60), "set_time_min": num(r.c_SetTime / 60), "stop_time_min": num(r.c_StopTime / 60),
            "additions_recorded": None if pd.isna(r.c_NumOfAdditions) else int(r.c_NumOfAdditions),
            "water_l_metered": num(r.water_l_metered, 0),
            "fabric_kg_derived": num(wt.fabric_kg_derived) if wt is not None else None,
            "liquor_l_derived": num(wt.liquor_l_derived, 0) if wt is not None else None,
            "has_heating": heat,
            "series": {"minute": w.minute.astype(int).tolist(),
                       "T": [num(v) for v in w["T"]], "SP": [num(v) for v in w.SP],
                       "L": [num(v, 0) for v in w.L], "Q": [num(v, 1) for v in w.Q], "M": model},
            "model_type": mt, "model_params": prm,
            "channels_present": {k: bool(w[k].notna().any()) for k in ("T", "SP", "L", "Q")},
            "recipe": recipe.steps(g),
            "program": program.for_batch(pid, progS, progM) if len(progM) else None,
        })
    return out


def add_forecasts(batches, rows, pred_file):
    """Attach 15-minute forecasts (evaluation portion of the development split) to batches that have them.
    Each entry: [issue minute, target minute, recorded T at target, held SP, thermal planned, ML with program, hybrid]."""
    P = pd.read_parquet(pred_file); P["pid"] = P.pid.astype(str)
    st = rows.assign(pid=rows.c_ProductionId.astype(str)).set_index("pid").batch_start_minute
    for b in batches:
        g = P[P.pid == str(b["pid"])].sort_values("i")
        if not len(g):
            continue
        w0 = int(np.floor(st[str(b["pid"])]))
        r = lambda v: None if pd.isna(v) else round(float(v), 2)
        b["forecasts"] = [[w0 + int(i), w0 + int(i) + 15, r(t), r(a), r(c), r(d), r(e)] for i, t, a, c, d, e in
                          zip(g.i, g.target, g.f_held_sp, g.f_m2a_planned, g.f_ml_program, g.f_hybrid)]
    return batches


def redact(batches):
    """Demo copy: hide batch IDs, lot, buyer, colour, process name and product names and codes.
    Curves, machine numbers, times and amounts stay; showing even this copy outside the project needs approval."""
    for k, b in enumerate(batches, 1):
        b["pid"] = f"Example {k}"
        for f in ("lot", "buyer", "colour", "process_name"):
            b[f] = "hidden"
        nd = nc = 0
        for st in b.get("recipe") or []:
            for it in st["items"]:
                if it.get("is_dye"):
                    nd += 1; it["product"] = f"Dye {nd}"
                else:
                    nc += 1; it["product"] = f"Chemical {nc}"
                it["code"] = "hidden"
    return batches


def write(batches, template, out, results=None):
    html = Path(template).read_text()
    data = json.dumps({"batches": batches, "unavailable": UNAVAILABLE, "results": results}, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace("/*__DATA__*/null", data)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(html)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="2026-06"); ap.add_argument("--pids", nargs="*", default=[])
    ap.add_argument("--auto", type=int, default=0)
    ap.add_argument("--template", default=str(paths.ROOT / "viewer" / "replay_template.html"))
    ap.add_argument("--out", default=str(paths.OUT / "replay" / "replay.html"))
    ap.add_argument("--forecasts", help="eval_predictions.parquet from tools/ml_report.py")
    ap.add_argument("--results", help="ml_summary.json from tools/ml_report.py")
    ap.add_argument("--redact", action="store_true", help="hide batch IDs, lot, buyer, colour and product names (demo copy)")
    a = ap.parse_args()
    rows = pd.read_parquet(paths.OUT / "linkage" / f"{a.cohort}_rows.parquet")
    pids = list(a.pids)
    if a.auto:
        heat = rows[rows.linked_full]
        pids += [p for p in pick_auto(heat, a.auto * 3) if p not in pids]
    b = bundle(pids, rows)
    if a.auto:   # keep requested ids, then heating batches up to --auto
        keep = [x for x in b if x["pid"] in a.pids] + [x for x in b if x["pid"] not in a.pids and x["has_heating"]][:a.auto]
        b = keep
    print("batches in replay:", [(x["pid"], x["machine"], x["has_heating"], len(x["series"]["minute"])) for x in b])
    if a.forecasts:
        b = add_forecasts(b, rows, a.forecasts)
    res = json.loads(Path(a.results).read_text()) if a.results else None
    if a.redact:
        b = redact(b)
    print("wrote", write(b, a.template, a.out, res))
