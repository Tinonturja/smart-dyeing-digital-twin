"""Synthetic-data tests for recipe parsing and back-calculated weights (no plant data)."""
import pandas as pd
import pytest
from sdtwin import recipe


def lines():
    return pd.DataFrame({
        "c_ProductionId": ["1", "1", "1", "1", "2"],
        "c_PreparationId": ["1", "2", "2", "3", "1"], "c_SubPreparationId": ["0", "0", "0", "0", "0"],
        "c_ProductSeqNo": ["1", "2", "1", "1", "1"], "c_ProductId": ["A", "B", "C", "D", "E"],
        "c_ProductDescr": [" Salt ", "Dye red", "Dye blue", "Soda", "Placeholder"],
        "c_Amount": ["6000", "2000", "1.5", "0", "0"], "c_Unit": ["g", "g", "kg", "g", "g"],
        "c_ProductType": ["0", "1", "1", "0", "0"],
        "c_FlexRecipeConcentration": ["60", "1", "0.75", "20", "5"],
        "c_FlexRecipeConcentrationUnit": ["g/l", "%", "%", "g/l", "g/l"],
    })


def test_prepare_drops_zero_amount_and_converts_units():
    p = recipe.prepare(lines())
    assert set(p.c_ProductId) == {"A", "B", "C"}
    assert p.set_index("c_ProductId").kg.to_dict() == pytest.approx({"A": 6.0, "B": 2.0, "C": 1.5})
    assert p.set_index("c_ProductId").is_dye.to_dict() == {"A": False, "B": True, "C": True}


def test_derived_weights():
    w = recipe.derived_weights(recipe.prepare(lines())).loc["1"]
    assert w.fabric_kg_derived == pytest.approx(200.0)    # 2 kg at 1 % and 1.5 kg at 0.75 % -> 200 kg
    assert w.liquor_l_derived == pytest.approx(100.0)     # 6000 g at 60 g/l -> 100 L


def test_steps_follow_recorded_order():
    st = recipe.steps(recipe.prepare(lines()))
    assert [s["step"] for s in st] == [1, 2]
    assert [i["code"] for i in st[1]["items"]] == ["C", "B"]   # sequence 1 before 2
