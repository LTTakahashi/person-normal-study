"""Plumbing test for the recovery study (the full study is run separately
with ``python -m pnstudy.recovery``; its results are in results/simulation)."""
import numpy as np
import pandas as pd

from pnstudy import recovery, sim


def test_truth_for_floored_scores_is_attenuated():
    w = sim.four_worlds()["One-year drift"]
    cont, flo = recovery.truth_table(w, False), recovery.truth_table(w, True)
    for k in recovery.GAPS:
        assert 0 < flo[f"r_{k}"] < cont[f"r_{k}"]
    assert cont["r_1"] == 0.72 or abs(cont["r_1"] - 0.72) < 1e-12
    assert cont["half_life"] == flo["half_life"]


def test_one_replicate_and_summary():
    rows = [recovery.one_replicate(("One-year drift", floor, rep, 1, 100))
            for floor in (False, True) for rep in (0, 1)]
    reps = pd.DataFrame(rows)
    assert {"share_fixed__est", "r_156__lo", "emp_r_52__hi", "lr_slow", "ml_world"} <= set(reps.columns)
    assert reps["n_people"].eq(200).all()
    assert reps.loc[reps.floor, "p_zero"].between(0.25, 0.45).all()
    summ = recovery.summarise(reps)
    assert set(summ["scores"]) == {"continuous", "integer 0-12 with floor"}
    r1 = summ[(summ.quantity == "r_1") & (summ.scores == "continuous")].iloc[0]
    assert abs(r1["bias"]) < 0.08 and r1["n_reps"] == 2
    assert "uid" not in summ.columns
