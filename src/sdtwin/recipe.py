"""Recipe context for a batch, from t_BatchPrepProducts.

What these records are: the recipe as set in the dispensing/recipe system
(set amounts, concentrations, step and sequence). What they are not: confirmed
dispensed amounts or the time a product entered the bath.
"""
import numpy as np
import pandas as pd

UNIT_TO_KG = {"g": 1e-3, "kg": 1.0}


def prepare(lines: pd.DataFrame) -> pd.DataFrame:
    p = lines.copy()
    p["kg"] = pd.to_numeric(p.c_Amount, errors="coerce") * p.c_Unit.map(UNIT_TO_KG)
    p["conc"] = pd.to_numeric(p.c_FlexRecipeConcentration, errors="coerce")
    for c in ("c_PreparationId", "c_SubPreparationId", "c_ProductSeqNo"):
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p["product"] = p.c_ProductDescr.astype(str).str.strip()
    p["unit"] = p.c_FlexRecipeConcentrationUnit
    p["is_dye"] = pd.to_numeric(p.c_ProductType, errors="coerce").eq(1)   # 1 = dyes and brighteners
    return p[p.kg > 0]                                                    # 0-amount lines are placeholders


def derived_weights(p: pd.DataFrame) -> pd.DataFrame:
    """Back-calculated per batch (derived, not recorded):
    fabric_kg = median(amount / (% owf / 100)); liquor_l = median(amount_g / (g/l))."""
    g = p.kg * 1000
    pc = p[(p.unit == "%") & (p.conc > 0)]
    gl = p[(p.unit == "g/l") & (p.conc > 0)]
    fab = (g[pc.index] / (pc.conc / 100) / 1000).groupby(pc.c_ProductionId).median()
    liq = (g[gl.index] / gl.conc).groupby(gl.c_ProductionId).median()
    return pd.DataFrame({"fabric_kg_derived": fab, "liquor_l_derived": liq})


def steps(p_one: pd.DataFrame) -> list:
    """Recipe steps for one batch, in recorded step / sequence order (order only, no times)."""
    out = []
    srt = p_one.sort_values(["c_PreparationId", "c_SubPreparationId", "c_ProductSeqNo"])
    for (st, sub), h in srt.groupby(["c_PreparationId", "c_SubPreparationId"], sort=True):
        out.append({
            "step": int(st), "sub": int(sub) if not np.isnan(sub) else 0,
            "items": [{"product": r.product, "code": None if pd.isna(r.c_ProductId) else str(r.c_ProductId),
                       "conc": None if pd.isna(r.conc) else round(float(r.conc), 4), "unit": r.unit,
                       "set_kg": round(float(r.kg), 4), "is_dye": bool(r.is_dye)} for r in h.itertuples()],
        })
    return out
