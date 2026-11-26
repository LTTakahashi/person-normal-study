import numpy as np
import pandas as pd
import pytest
from scipy import stats

from pnstudy import rci


def test_rci_formula():
    assert rci.s_diff(3.0, 0.72) == pytest.approx(3.0 * np.sqrt(2 * 0.28))
    z = rci.rci(2.0, 6.0, 3.0, 0.72)
    assert float(z) == pytest.approx(4.0 / (3.0 * np.sqrt(0.56)))
    with pytest.raises(ValueError):
        rci.s_diff(3.0, 1.0)


def test_threshold_is_1_96_noise_sds():
    sd, r = 2.5, 0.6
    edge = 1.96 * rci.s_diff(sd, r)
    y1 = np.zeros(4)
    y2 = np.array([edge + 1e-9, edge - 1e-9, -edge - 1e-9, np.nan])
    assert list(rci.reliable_change(y1, y2, sd, r)) == [1, 0, -1, 0]


def test_false_positive_rate_under_no_true_change():
    rng = np.random.default_rng(0)
    n, rel = 200_000, 0.72
    true = rng.standard_normal(n) * np.sqrt(rel)
    y1 = true + rng.standard_normal(n) * np.sqrt(1 - rel)
    y2 = true + rng.standard_normal(n) * np.sqrt(1 - rel)
    out = rci.reliable_change_rate(y1, y2, sd=1.0, r=rel)
    assert out["n"] == n
    assert out["rate_rise"] == pytest.approx(0.025, abs=0.003)
    assert out["rate_fall"] == pytest.approx(0.025, abs=0.003)
    # a real one-SD rise in everyone is detected far more often
    up = rci.reliable_change_rate(y1, y2 + 1.0, sd=1.0, r=rel)
    expect = stats.norm.sf(1.96 - 1.0 / rci.s_diff(1.0, rel))
    assert up["rate_rise"] == pytest.approx(expect, abs=0.005)


def _terms(rng, n=3000, weeks=10, shift=0.0):
    i, t, w = np.meshgrid(np.arange(n), np.arange(2), np.arange(weeks), indexing="ij")
    level = rng.normal(0, 3, (n, 1, 1))
    v = level + rng.standard_normal((n, 2, weeks))
    v[:, 1, :] += shift
    return pd.DataFrame({"uid": i.ravel(), "term": t.ravel(), "week": (t * weeks + w).ravel(),
                         "value": v.ravel()})


def test_alarm_hand_example():
    df = pd.DataFrame({"uid": "a", "term": [0] * 4 + [1] * 3, "week": range(7),
                       "value": [1.0, 2.0, 3.0, 2.0, 2.0, 4.0, 0.2]})
    out = rci.two_sd_alarm(df)
    m, s = 2.0, np.std([1, 2, 3, 2], ddof=1)
    assert len(out) == 3 and set(out["term"]) == {1}
    assert np.allclose(out["base_mean"], m) and np.allclose(out["base_sd"], s)
    assert np.allclose(out["z"], (np.array([2.0, 4.0, 0.2]) - m) / s)
    assert list(out["alarm_high"]) == [False, True, False]
    assert list(out["alarm_low"]) == [False, False, True]
    # too short a baseline: nothing evaluable
    assert len(rci.two_sd_alarm(df, min_weeks=5)) == 0


def test_alarm_false_positive_rate_matches_theory():
    df = _terms(np.random.default_rng(1))
    out = rci.two_sd_alarm(df)
    n = 10
    expect = 2 * stats.t.sf(2 / np.sqrt(1 + 1 / n), n - 1)   # value vs mean and SD of n weeks
    assert out["alarm"].mean() == pytest.approx(expect, abs=0.006)
    summ = rci.alarm_summary(out)
    assert "uid" not in summ.columns
    assert summ["n_people"].iloc[0] == 3000 and summ["n_weeks"].iloc[0] == 30000
    assert summ["weeks_flagged"].iloc[0] == pytest.approx(expect, abs=0.006)
    assert summ["people_any"].iloc[0] > summ["weeks_flagged"].iloc[0]


def test_alarm_fires_on_a_context_shift_without_any_change_in_noise():
    out = rci.two_sd_alarm(_terms(np.random.default_rng(2), n=500, shift=4.0))
    summ = rci.alarm_summary(out)
    assert summ["people_high"].iloc[0] > 0.95 and summ["people_low"].iloc[0] < 0.2


def test_fixed_baseline_term_and_by_term_summary():
    rng = np.random.default_rng(3)
    i, t, w = np.meshgrid(np.arange(50), np.arange(4), np.arange(8), indexing="ij")
    df = pd.DataFrame({"uid": i.ravel(), "term": t.ravel(), "week": (t * 8 + w).ravel(),
                       "value": rng.standard_normal(i.size)})
    prev = rci.two_sd_alarm(df)
    assert set(prev["term"]) == {1, 2, 3}
    fixed = rci.two_sd_alarm(df, baseline_term=1)
    assert set(fixed["term"]) == {2, 3}
    base = df[df.term == 1].groupby("uid")["value"].mean()
    assert np.allclose(fixed["base_mean"], fixed["uid"].map(base))
    by = rci.alarm_summary(prev, by="term")
    assert list(by.index) == [1, 2, 3] and (by["n_people"] == 50).all()


def test_sd_floor():
    df = pd.DataFrame({"uid": "a", "term": [0] * 4 + [1], "week": range(5),
                       "value": [2.0, 2.0, 2.0, 2.0, 2.5]})
    assert rci.two_sd_alarm(df)["alarm"].iloc[0]                    # zero SD flags any departure
    assert not rci.two_sd_alarm(df, sd_floor=1.0)["alarm"].iloc[0]
