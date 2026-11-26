"""Tests for pnstudy.globem on SIMULATED GLOBEM-shaped folders only."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from pnstudy import globem as g  # noqa: E402


@pytest.mark.parametrize("cols,how", [
    (["pid", "date", "phq4_EMA", "pss4_EMA"], "total"),
    (["pid", "date", "phq4_anxiety_EMA", "phq4_depression_EMA"], "subscales"),
    (["pid", "date", "phq4-1_EMA", "phq4-2_EMA", "phq4-3_EMA", "phq4-4_EMA"], "items"),
])
def test_detect_phq4_layouts(cols, how):
    assert g.detect_phq4(cols)["how"] == how


def test_detect_phq4_fails_loudly():
    with pytest.raises(ValueError, match="phq4_anxiety_EMA"):
        g.detect_phq4(["pid", "date", "phq4_anxiety_EMA", "pss4_EMA"])


@pytest.mark.parametrize("header", ["total", "subscales", "items"])
def test_three_layouts_give_the_same_totals(tmp_path, header):
    g.simulate_globem(str(tmp_path / header), np.random.default_rng(1), n_per=20, header=header)
    a = g.load_globem(str(tmp_path / header))["answers"]
    ref_root = tmp_path / "ref"
    g.simulate_globem(str(ref_root), np.random.default_rng(1), n_per=20, header="total")
    ref = g.load_globem(str(ref_root))["answers"]
    assert len(a) == len(ref)
    assert np.array_equal(a["phq4_total"].to_numpy(), ref["phq4_total"].to_numpy())


def test_weekly_keeps_first_answer_of_iso_week():
    df = pd.DataFrame({"uid": ["a", "a", "a"], "date": pd.to_datetime(["2019-04-03", "2019-04-06", "2019-04-08"]),
                       "phq4_total": [5.0, 1.0, 2.0], "dataset": "INS-W_2"})
    w = g.weekly(df, "phq4_total")
    assert list(w["value"]) == [5.0, 2.0]
    assert w["week"].diff().iloc[1] == 1


def test_write_aggregate_refuses_ids(tmp_path):
    with pytest.raises(ValueError):
        g.write_aggregate(pd.DataFrame({"pid": ["x"], "value": [1]}), str(tmp_path / "x.csv"))


def test_end_to_end_simulated_run_is_aggregate_only(tmp_path):
    res = g.run(None, str(tmp_path / "out"), n_boot=30, simulate=True, fit=False)
    files = sorted(f for f in os.listdir(tmp_path / "out") if f.endswith(".csv"))
    assert {"globem_retest_by_gap.csv", "globem_label_exam.csv", "globem_counts.csv"} <= set(files)
    for f in files:
        cols = {c.lower() for c in pd.read_csv(tmp_path / "out" / f).columns}
        assert not (cols & g.ID_COLUMNS)
    curve = res["retest_by_gap"]
    assert (curve["n_people"] >= g.MIN_GROUP).all()
    # returning participants fill the one-year bin in the simulation
    assert "one_year" in set(curve["anchor"])
    one_week = curve.loc[curve["anchor"] == "one_week", "r_pearson"].iloc[0]
    one_year = curve.loc[curve["anchor"] == "one_year", "r_pearson"].iloc[0]
    assert one_week > one_year
    exam = res["label_exam"]
    assert set(exam["label"]) == {"phq4_class_0-2", "dep_weekly"}
    assert (exam["acc_lo"] <= exam["accuracy"]).all() and (exam["accuracy"] <= exam["acc_hi"]).all()
    ewm = exam[(exam["label"] == "dep_weekly") & (exam["predictor"] == "ewm")]["balanced_accuracy"].iloc[0]
    maj = exam[(exam["label"] == "dep_weekly") & (exam["predictor"] == "always_majority")]["balanced_accuracy"].iloc[0]
    assert ewm > maj
