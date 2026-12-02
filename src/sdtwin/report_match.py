"""Link rows of the plant's per-batch production reports to batch-database production IDs.

Rule: same machine (report 'Mc No' = c_MachineId); a pair qualifies if the finish times are within 5 min,
or the start times are within 60 min and the lot digits agree, or the start times are within 20 min and
the finish times within 60 min. Pairs are assigned one-to-one, best score first
(score = finish gap + 0.5 x start gap - 30 if lot digits agree). Report times are plant local time.
"""
import re
import numpy as np
import pandas as pd

LOT = re.compile(r"\d{5,6}")


def lot_digits(v):
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return ""
    found = LOT.findall(str(v))
    return max(found, key=len) if found else ""


def read_report(path, section):
    d = pd.read_excel(path)
    d.columns = [c.strip() for c in d.columns]
    d["Mc No"] = pd.to_numeric(d["Mc No"], errors="coerce")
    total_rows = int((d["Mc No"] >= 10000).sum() + d["Mc No"].isna().sum())
    d = d[d["Mc No"] < 10000].copy()               # drop the report's grand-total row
    d.insert(0, "section", section)
    return d, total_rows


def match(reports: pd.DataFrame, batches: pd.DataFrame) -> pd.DataFrame:
    W = reports.reset_index(drop=True).copy(); W["rid"] = W.index
    S = batches[(batches.c_StartedDT >= W["Batch Load Date"].min() - pd.Timedelta(days=10)) &
                (batches.c_StartedDT <= W["Batch Finish Date"].max() + pd.Timedelta(days=2))].copy()
    S["mc"] = pd.to_numeric(S.c_MachineId, errors="coerce")
    W["lot"] = W["Batch No"].map(lot_digits); S["lot"] = S.c_Text05.map(lot_digits)
    c = W[["rid", "Mc No", "lot", "Batch Load Date", "Batch Finish Date"]].merge(
        S[["c_ProductionId", "mc", "lot", "c_StartedDT", "c_FinishedDT"]], left_on="Mc No", right_on="mc", suffixes=("", "_s"))
    c["finish_gap_min"] = (c.c_FinishedDT - c["Batch Finish Date"]).dt.total_seconds().abs() / 60
    c["start_gap_min"] = (c.c_StartedDT - c["Batch Load Date"]).dt.total_seconds().abs() / 60
    c["lot_agrees"] = (c.lot != "") & (c.lot == c.lot_s)
    c = c[(c.finish_gap_min <= 5) | ((c.start_gap_min <= 60) & c.lot_agrees) | ((c.start_gap_min <= 20) & (c.finish_gap_min <= 60))]
    c["score"] = c.finish_gap_min + 0.5 * c.start_gap_min - np.where(c.lot_agrees, 30, 0)
    used_r, used_p, keep = set(), set(), []
    for r in c.sort_values("score").itertuples():
        if r.rid in used_r or r.c_ProductionId in used_p:
            continue
        used_r.add(r.rid); used_p.add(r.c_ProductionId); keep.append(r.Index)
    m = c.loc[keep, ["rid", "c_ProductionId", "finish_gap_min", "start_gap_min", "lot_agrees"]]
    return W.merge(m, on="rid", how="left")
