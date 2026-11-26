import numpy as np
import pandas as pd
import pytest

from pnstudy import bootstrap as bs
from pnstudy import forward as fw


def _clustered(rng, n=150, rows=40):
    level = rng.normal(0, 2, n)
    return pd.DataFrame({"uid": np.repeat(np.arange(n), rows),
                         "value": np.repeat(level, rows) + rng.normal(0, 0.5, n * rows)})


def test_default_draws_and_percentile_interval():
    assert bs.N_BOOT == 2000
    lo, hi = bs.percentile_interval(np.arange(1001.0))
    assert lo == pytest.approx(25.0) and hi == pytest.approx(975.0)


def test_people_are_the_resampling_unit():
    df = _clustered(np.random.default_rng(0))
    out, draws = bs.person_bootstrap(df, lambda d: d["value"].mean(), n_boot=600, return_draws=True)
    per = df.groupby("uid")["value"].mean()
    se_people = per.std(ddof=1) / np.sqrt(len(per))
    se_rows = df["value"].std(ddof=1) / np.sqrt(len(df))          # wrong: treats weeks as independent
    assert out.loc["stat", "se"] == pytest.approx(se_people, rel=0.15)
    assert out.loc["stat", "se"] > 4 * se_rows
    assert out.loc["stat", "lo"] < out.loc["stat", "estimate"] < out.loc["stat", "hi"]
    assert out.loc["stat", "n_people"] == 150 and draws.shape == (600, 1)


def test_each_draw_has_n_people_and_whole_people():
    df = _clustered(np.random.default_rng(1), n=30, rows=5)
    seen = []

    def stat(d):
        seen.append((d["uid"].nunique(), len(d)))
        return 0.0
    bs.person_bootstrap(df, stat, n_boot=20)
    assert all(n == 30 and rows == 150 for n, rows in seen)
    # without relabelling, duplicates collapse to fewer distinct ids
    seen.clear()
    bs.person_bootstrap(df, stat, n_boot=20, relabel=False)
    assert all(rows == 150 for _, rows in seen[1:]) and min(n for n, _ in seen[1:]) < 30


def test_dict_statistics_and_seed():
    df = _clustered(np.random.default_rng(2), n=40, rows=6)
    f = lambda d: {"mean": d["value"].mean(), "sd": d["value"].std()}
    a = bs.person_bootstrap(df, f, n_boot=100, seed=5)
    b = bs.person_bootstrap(df, f, n_boot=100, seed=5)
    c = bs.person_bootstrap(df, f, n_boot=100, seed=6)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.index) == ["mean", "sd"] and not np.allclose(a["lo"], c["lo"])


def test_paired_difference_identical_predictors_is_exactly_zero():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"uid": np.repeat(np.arange(50), 20), "y": rng.integers(0, 4, 1000)})
    df["a"] = np.where(rng.random(1000) < 0.7, df["y"], 0)
    df["b"] = df["a"]
    out = bs.paired_difference(df, "y", "a", "b", fw.accuracy, n_boot=200)
    assert out.loc["a_minus_b", ["estimate", "lo", "hi"]].abs().max() == 0.0


def test_paired_difference_detects_a_known_gap_and_pairing_helps():
    rng = np.random.default_rng(4)
    n, rows = 120, 30
    uid = np.repeat(np.arange(n), rows)
    y = rng.integers(0, 2, n * rows)
    ease = np.repeat(rng.uniform(0.3, 0.9, n), rows)          # some people are easy for both
    hit_a = rng.random(n * rows) < np.clip(ease + 0.05, 0, 1)
    hit_b = rng.random(n * rows) < ease
    df = pd.DataFrame({"uid": uid, "y": y, "a": np.where(hit_a, y, 1 - y),
                       "b": np.where(hit_b, y, 1 - y)})
    out = bs.paired_difference(df, "y", "a", "b", fw.accuracy, n_boot=500)
    assert out.loc["a_minus_b", "estimate"] == pytest.approx(0.05, abs=0.03)
    assert out.loc["a_minus_b", "lo"] > 0
    assert out.loc["a", "estimate"] - out.loc["b", "estimate"] == pytest.approx(out.loc["a_minus_b", "estimate"])
    # the paired interval is tighter than what two independent intervals would give
    unpaired = np.hypot(out.loc["a", "se"], out.loc["b", "se"])
    assert out.loc["a_minus_b", "se"] < 0.7 * unpaired
