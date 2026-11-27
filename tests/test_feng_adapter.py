"""pnstudy.feng_adapter on simulated data only."""
import numpy as np
import pandas as pd
import pytest

from pnstudy import feng_adapter as fa

FEATS = ["f1", "f2"]


def make(n_users=3, n_days=60, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2019-01-01", periods=n_days, freq="D")
    daily = pd.DataFrame([(f"u{u}", d, rng.normal(), rng.normal()) for u in range(n_users) for d in days],
                         columns=["uid", "day", *FEATS])
    rows = []
    for u in range(n_users):
        for i, k in enumerate((20, 30, 40, 50)):
            rows.append((f"u{u}", days[k], float(rng.integers(0, 13)), ("train", "train", "validation", "test")[i]))
    samples = pd.DataFrame(rows, columns=["uid", "eval_day", "total", "split"])
    return samples, daily


def test_one_row_per_window_day_and_required_columns():
    samples, daily = make()
    out = fa.to_feng_format(samples, daily, FEATS)
    assert list(out.columns) == [*fa.REQUIRED, *FEATS]
    assert len(out) == len(samples) * 14
    g = out.groupby(["uid", "eval_day"])
    assert (g["day"].max() == g["eval_day"].first()).all()                      # window ends on the evaluation day
    assert ((g["eval_day"].first() - g["day"].min()).dt.days == 13).all()      # and starts 13 days before
    assert set(out["split"]) == {"train", "val", "test"}


def test_features_are_the_daily_values_of_that_person_and_day():
    samples, daily = make()
    out = fa.to_feng_format(samples, daily, FEATS)
    chk = out.merge(daily, on=["uid", "day"], suffixes=("", "_src"))
    assert np.allclose(chk["f1"], chk["f1_src"]) and np.allclose(chk["f2"], chk["f2_src"])


def test_missing_days_are_dropped_not_filled():
    samples, daily = make()
    # u0's windows end on 21 Jan, 31 Jan, 10 Feb and 20 Feb. 10 Jan lies in one of them; 20 Jan lies in two.
    one = daily[~((daily["uid"] == "u0") & (daily["day"] == pd.Timestamp("2019-01-10")))]
    two = daily[~((daily["uid"] == "u0") & (daily["day"] == pd.Timestamp("2019-01-20")))]
    assert len(fa.to_feng_format(samples, one, FEATS)) == len(samples) * 14 - 1
    assert len(fa.to_feng_format(samples, two, FEATS)) == len(samples) * 14 - 2


def test_scores_and_split_survive_and_order_matches_released_code():
    samples, daily = make()
    out = fa.to_feng_format(samples, daily, FEATS)
    idx = fa.sample_index(out)
    ref = samples.sort_values(["uid", "eval_day"]).reset_index(drop=True)
    assert (idx["uid"] == ref["uid"]).all() and (idx["eval_day"] == ref["eval_day"]).all()
    assert np.allclose(idx["eval_score"], ref["total"])
    # the released code aggregates with groupby(["uid", "eval_day"]), which sorts the same way
    agg = out.groupby(["uid", "eval_day"], as_index=False).agg(eval_score=("eval_score", "first"))
    assert (agg["uid"] == idx["uid"]).all() and np.allclose(agg["eval_score"], idx["eval_score"])


def test_duplicate_samples_and_unknown_splits_are_refused():
    samples, daily = make()
    with pytest.raises(ValueError):
        fa.to_feng_format(pd.concat([samples, samples.iloc[:1]]), daily, FEATS)
    bad = samples.assign(split="holdout")
    with pytest.raises(ValueError):
        fa.to_feng_format(bad, daily, FEATS)
