"""15-minute forecast experiments on development data (all exploratory; every period was inspected before).

Experiments (training rows -> evaluation rows; all use rows with a program position only):
  june          June batches started before 21 June -> June batches started 21 June or later.
                Ramp-rate defaults from the June training batches (rates_june_train.json).
  may_transfer  the June-trained models, unchanged -> May batches. Retrospective transfer check:
                the models were trained on LATER data than they are evaluated on.
                May rows built with the June-training ramp-rate defaults.
  may_prior     April batches -> May batches. Everything fitted on April only, including the ramp-rate
                defaults (rates_april.json) and the step-category codes.
Model settings are fixed in src/sdtwin/ml_features.py (SETTINGS) and were not tuned on any evaluation rows.
Usage: PYTHONPATH=src python3 tools/ml_forecast.py --exp june|may_transfer|may_prior
Writes restricted/ml/exp_<exp>_rows.parquet (evaluation rows with all forecasts) and exp_<exp>_split.json.
"""
import argparse, json
import numpy as np
import pandas as pd

from sdtwin import paths
from sdtwin import ml_features as mf

O = paths.OUT / "ml"
EXPS = {"june": ("jun_jr", "jun_jr", "2026-06-21"), "may_transfer": ("jun_jr", "may_jr", "2026-06-21"),
        "may_prior": ("apr_ar", "may_ar", None)}


def load(tag):
    D = pd.read_parquet(O / f"{tag}.parquet"); return D[D.plan].copy()


def run(exp):
    trn_tag, ev_tag, cut = EXPS[exp]
    tr = load(trn_tag); ev = load(ev_tag)
    if exp == "june":
        tr, ev = tr[tr.start < pd.Timestamp(cut)], ev[ev.start >= pd.Timestamp(cut)]
    elif exp == "may_transfer":
        tr = tr[tr.start < pd.Timestamp(cut)]
    assert not set(tr.pid) & set(ev.pid), "a batch is in both training and evaluation"
    codes = mf.fit_codes(tr); trp = mf.prepare(tr, codes); evp = mf.prepare(ev, codes)
    for name in mf.MODELS:
        m = mf.fit_model(name, trp)
        evp[f"f_{name}"] = mf.predict(name, m, evp); trp[f"f_{name}"] = mf.predict(name, m, trp)
    keep = ["pid", "i", "machine", "mtype", "start", "target", "T0", "SP0", "plan15", "sp_changed", "crosses_off"] + \
           [c for c in evp.columns if c.startswith("f_")]
    evp[keep].to_parquet(O / f"exp_{exp}_rows.parquet", index=False)
    info = {"experiment": exp, "train_tag": trn_tag, "eval_tag": ev_tag,
            "train": {"batches": int(tr.pid.nunique()), "forecasts": int(len(tr)), "start_min": str(tr.start.min()), "start_max": str(tr.start.max())},
            "eval": {"batches": int(ev.pid.nunique()), "forecasts": int(len(ev)), "start_min": str(ev.start.min()), "start_max": str(ev.start.max()),
                     "machines": int(ev.machine.nunique()), "days": int(ev.start.dt.date.nunique())},
            "rates_file": json.loads((O / ("rates_april.json" if exp == "may_prior" else "rates_june_train.json")).read_text())["rates"],
            "step_codes_fitted_on": "training rows", "train_mae": {n: round(float(np.abs(trp[f'f_{n}'] - trp.target).mean()), 3) for n in mf.MODELS}}
    (O / f"exp_{exp}_split.json").write_text(json.dumps(info, indent=1)); print(json.dumps({k: info[k] for k in ("train", "eval", "train_mae")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True, choices=list(EXPS)); run(ap.parse_args().exp)
