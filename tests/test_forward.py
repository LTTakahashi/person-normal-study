import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as skm

from pnstudy import forward as fw
from pnstudy import statespace as ss


def test_class_cut_points():
    v = np.arange(13)
    assert list(fw.to_class(v)) == [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert list(fw.to_class(v, fw.PHQ4_CUTS["kroenke"])) == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3]
    assert fw.to_class([np.nan, 2.4])[0] == -1


def test_scores_match_scikit_learn():
    rng = np.random.default_rng(0)
    yt = rng.choice(4, 500, p=[0.62, 0.22, 0.11, 0.05])
    yp = np.where(rng.random(500) < 0.6, yt, rng.choice(4, 500))
    assert fw.accuracy(yt, yp) == pytest.approx(skm.accuracy_score(yt, yp))
    assert fw.balanced_accuracy(yt, yp) == pytest.approx(skm.balanced_accuracy_score(yt, yp))
    assert fw.macro_f1(yt, yp) == pytest.approx(skm.f1_score(yt, yp, average="macro"))
    # a constant prediction: macro-F1 over four labels counts the empty classes as 0
    const = np.zeros(500, dtype=int)
    assert fw.macro_f1(yt, const, labels=[0, 1, 2, 3]) == pytest.approx(
        skm.f1_score(yt, const, average="macro", labels=[0, 1, 2, 3], zero_division=0))
    assert fw.balanced_accuracy(yt, const) == pytest.approx(0.25)
    s = fw.score(np.append(yt, -1), np.append(yp, 2))
    assert s["n"] == 500 and s["accuracy"] == pytest.approx(skm.accuracy_score(yt, yp))
    tab = fw.score_table(yt, {"a": yp, "b": const})
    assert list(tab.index) == ["a", "b"] and "macro_f1" in tab.columns


def _series(weeks, values, uid="a"):
    return pd.DataFrame({"uid": uid, "week": weeks, "value": values})


def test_chronological_split_fractions_and_order():
    df = pd.concat([_series(range(10), np.arange(10.0), "a"),
                    _series(range(100, 126, 2), np.arange(13.0), "b")]).reset_index(drop=True)
    df = df.sample(frac=1, random_state=0)                    # row order must not matter
    sp = fw.chronological_split(df)
    cnt = pd.crosstab(df["uid"], sp)
    assert list(cnt.loc["a", ["train", "val", "test"]]) == [7, 1, 2]
    assert list(cnt.loc["b", ["train", "val", "test"]]) == [9, 1, 3]
    for u in ("a", "b"):
        d = df[df.uid == u]
        assert d.loc[sp[d.index] == "train", "week"].max() < d.loc[sp[d.index] == "val", "week"].min()
        assert d.loc[sp[d.index] == "val", "week"].max() < d.loc[sp[d.index] == "test", "week"].min()
    two = fw.chronological_split(df, (0.5, 0.5), ("early", "late"))
    assert (two == "early").sum() == 5 + 6
    with pytest.raises(ValueError):
        fw.chronological_split(df, (0.5, 0.4), ("a", "b"))


def test_thin_grid_and_greedy():
    df = _series([3, 4, 5, 7, 8, 11, 12, 15], np.arange(8.0))
    assert list(fw.thin(df, 4)["week"]) == [3, 7, 11, 15]
    assert list(fw.thin(df, 4, offset=1)["week"]) == [4, 8, 12]
    assert list(fw.thin(df, 3)["week"]) == [3, 12, 15]         # prompts at 3,6,9,12,15; 6 and 9 missed
    assert list(fw.thin(df, 3, mode="greedy")["week"]) == [3, 7, 11, 15]
    assert len(fw.thin(df, 1)) == len(df)


def test_carry_forward_values_ages_and_windows():
    ans = _series([0, 4, 9], [1.0, 3.0, 8.0])
    tg = _series([0, 1, 4, 5, 9, 12], 0.0)
    out = fw.carry_forward(ans, tg)
    assert np.isnan(out["baseline"].iloc[0])
    assert list(out["baseline"].iloc[1:]) == [1.0, 1.0, 3.0, 3.0, 8.0]
    assert list(out["baseline_age"].iloc[1:]) == [1, 4, 1, 5, 3]
    two = fw.carry_forward(ans, tg, n_last=2)
    assert list(two["baseline"].iloc[1:]) == [1.0, 1.0, 2.0, 2.0, 5.5]
    assert list(two["n_used"]) == [0, 1, 1, 2, 2, 2]
    capped = fw.carry_forward(ans, tg, max_age=3)
    assert list(capped["baseline"].isna()) == [True, False, True, False, True, False]
    # a person with no answers gets nothing
    assert fw.carry_forward(ans, _series([5], 0.0, "zz"))["baseline"].isna().all()


def test_predictions_never_use_the_present_or_the_future():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"uid": np.repeat(["a", "b", "c"], 30),
                       "week": np.tile(np.arange(30), 3), "value": rng.normal(size=90)})
    df = df.sample(frac=0.8, random_state=2)
    cut = 17
    changed = df.copy()
    late = changed["week"] >= cut
    changed.loc[late, "value"] = changed.loc[late, "value"] + 100.0
    early = df["week"] <= cut            # predictions FOR weeks up to the cut
    for f in (fw.predict_last, lambda d: fw.ewm_predict(d, 0.3),
              lambda d: fw.ewm_predict(d, 0.3, time_decay=True),
              lambda d: fw.carry_forward(d, d, n_last=8)["baseline"]):
        a, b = f(df), f(changed)
        assert np.allclose(a[early], b[early], equal_nan=True)


def test_last_answer_and_ewm_recursion():
    df = _series([0, 1, 3, 4], [2.0, 4.0, 0.0, 6.0])
    assert np.allclose(fw.predict_last(df), [np.nan, 2.0, 4.0, 0.0], equal_nan=True)
    assert np.allclose(fw.ewm_predict(df, 1.0), fw.predict_last(df), equal_nan=True)
    # lam = 0.5: level 2 -> 3 -> 1.5
    assert np.allclose(fw.ewm_predict(df, 0.5), [np.nan, 2.0, 3.0, 1.5], equal_nan=True)
    # time decay: the answer after a two-week gap gets weight 1 - 0.5^2 = 0.75
    assert np.allclose(fw.ewm_predict(df, 0.5, time_decay=True), [np.nan, 2.0, 3.0, 0.75], equal_nan=True)
    grid = fw.ewm_predict(df, [0.5, 1.0])
    assert list(grid.columns) == [0.5, 1.0] and np.allclose(grid[1.0], fw.predict_last(df), equal_nan=True)


def test_lambda_chosen_on_training_rows_matches_random_walk_theory():
    rng = np.random.default_rng(3)
    q, n, T = 0.25, 40, 400
    level = np.cumsum(rng.normal(0, np.sqrt(q), (n, T)), axis=1)
    y = level + rng.standard_normal((n, T))
    df = pd.DataFrame({"uid": np.repeat(np.arange(n), T), "week": np.tile(np.arange(T), n),
                       "value": y.ravel()})
    split = fw.chronological_split(df, (0.7, 0.3), ("train", "test"))
    lam, mse = fw.choose_lambda(df[split == "train"])
    assert lam == pytest.approx(float(ss.rw_noise_lambda(q)), abs=0.051)     # grid step 0.05
    assert mse.idxmin() == lam and mse[1.0] > mse[lam]
    # and it beats the last answer on the later rows it never saw
    te = (split == "test").to_numpy()
    e_ewm = ((fw.ewm_predict(df, lam) - df["value"]) ** 2)[te].mean()
    e_last = ((fw.predict_last(df) - df["value"]) ** 2)[te].mean()
    assert e_ewm < e_last


def test_everyone_else_this_week():
    df = pd.DataFrame({"uid": list("abcab"), "week": [0, 0, 0, 1, 1], "grp": [0, 0, 1, 0, 0],
                       "value": [1.0, 3.0, 8.0, 5.0, 7.0]})
    assert np.allclose(fw.loo_week_mean(df), [5.5, 4.5, 2.0, 7.0, 5.0])
    by = fw.loo_week_mean(df, by="grp")
    assert np.allclose(by.iloc[[0, 1, 3, 4]], [3.0, 1.0, 7.0, 5.0]) and np.isnan(by.iloc[2])


def test_id_only_uses_training_rows_only():
    train = pd.DataFrame({"uid": list("aaaabbbb"), "value": [0, 1, 5, 2, 7, 8, 4, 4.0]})
    test = pd.DataFrame({"uid": list("abz"), "value": [12.0, 0.0, 9.0]})
    # a: classes 0,0,1,0 -> 0; b: 2,2,1,1 -> tie -> lowest (1); z unseen -> pooled mode (0)
    assert list(fw.id_only(train, test)) == [0, 1, 0]
    m = fw.id_only(train, test, kind="mean")
    assert np.allclose(m, [2.0, 5.75, train["value"].mean()])
    # the test rows' own values never matter
    test2 = test.assign(value=[0.0, 12.0, 0.0])
    assert list(fw.id_only(train, test2)) == [0, 1, 0]
