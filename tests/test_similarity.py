import numpy as np
import pandas as pd
import pytest

from pnstudy import similarity as sm

FEATS = ["f1", "f2", "f3", "f4", "f5", "f6"]


def _profiles(rng, n=60, T=40, person_sd=1.0, noise_sd=0.3, drift_sd=0.0):
    base = rng.normal(0, person_sd, (n, 1, 6))
    drift = np.cumsum(rng.normal(0, drift_sd, (n, T, 6)), axis=1) if drift_sd else 0.0
    X = base + drift + rng.normal(0, noise_sd, (n, T, 6))
    i, t = np.meshgrid(np.arange(n), np.arange(T), indexing="ij")
    df = pd.DataFrame(X.reshape(-1, 6), columns=FEATS)
    df.insert(0, "week", t.ravel())
    df.insert(0, "uid", [f"p{k:03d}" for k in i.ravel()])
    df["cohort"] = (i.ravel() >= n // 2).astype(int)
    return df


def test_returns_aggregates_only():
    df = _profiles(np.random.default_rng(0))
    out = sm.self_similarity_rate(df, FEATS, gaps=[1, 10], cohort="cohort")
    assert list(out.columns) == ["gap", "n_people", "n_self_nearer", "rate_people", "n_weeks", "rate_weeks"]
    assert len(out) == 2 and "uid" not in out.columns
    assert not any(str(v).startswith("p0") for v in out.to_numpy().ravel())


def test_stable_distinct_people_are_nearer_to_themselves():
    df = _profiles(np.random.default_rng(1), person_sd=1.0, noise_sd=0.2)
    out = sm.self_similarity_rate(df, FEATS, gaps=[1, 13, 30])
    assert (out["rate_people"] > 0.95).all() and (out["rate_weeks"] > 0.95).all()
    assert list(out["n_people"]) == [60, 60, 60]
    assert list(out["n_weeks"]) == [60 * 39, 60 * 27, 60 * 10]


def test_no_person_signal_gives_a_coin_flip():
    df = _profiles(np.random.default_rng(2), n=80, T=60, person_sd=0.0, noise_sd=1.0)
    out = sm.self_similarity_rate(df, FEATS, gaps=[1, 20])
    assert np.allclose(out["rate_weeks"], 0.5, atol=0.04)


def _ar_profiles(rng, n=80, T=60, phi=0.9):
    """No stable person part: each feature is a stationary AR(1) per person."""
    X = np.empty((n, T, 6))
    X[:, 0] = rng.standard_normal((n, 6))
    for t in range(1, T):
        X[:, t] = phi * X[:, t - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal((n, 6))
    i, t = np.meshgrid(np.arange(n), np.arange(T), indexing="ij")
    df = pd.DataFrame(X.reshape(-1, 6), columns=FEATS)
    df.insert(0, "week", t.ravel())
    df.insert(0, "uid", i.ravel())
    return df


def test_self_similarity_decays_when_nothing_about_a_person_is_fixed():
    # squared distance to one's own profile g weeks back: 6*2*(1 - phi^g);
    # to a classmate: 6*2.  At g = 1 the own profile is far nearer; by g = 30
    # (phi^30 = 0.04) the own old profile is no nearer than a classmate.
    out = sm.self_similarity_rate(_ar_profiles(np.random.default_rng(3)), FEATS, gaps=[1, 5, 12, 30])
    r = out["rate_weeks"].to_numpy()
    assert r[0] > 0.95
    assert np.all(np.diff(r) < 0)
    assert r[-1] == pytest.approx(0.5, abs=0.08)


def test_random_walk_drift_does_not_lower_the_rate():
    """A property worth knowing: when everyone drifts apart, each person stays
    nearer to their own past than to classmates, although every baseline has
    moved.  The rate measures distinctiveness, not stability of the level."""
    df = _profiles(np.random.default_rng(3), person_sd=1.0, noise_sd=0.2, drift_sd=0.25)
    out = sm.self_similarity_rate(df, FEATS, gaps=[1, 30])
    assert (out["rate_weeks"] > 0.95).all()


def test_hand_example_one_feature():
    # week 1 values: a=0, b=1, c=10 ; week 0 values: a=0.2, b=9, c=10
    df = pd.DataFrame({"uid": list("abcabc"), "week": [0, 0, 0, 1, 1, 1],
                       "f": [0.2, 9.0, 10.0, 0.0, 1.0, 10.0]})
    out = sm.self_similarity_rate(df, ["f"], gaps=[1], standardize=False, min_classmates=2)
    # d_self: a 0.2, b 8, c 0 ; median distance to the two classmates: a 5.5, b 5, c 9.5
    assert out["n_people"].iloc[0] == 3 and out["n_self_nearer"].iloc[0] == 2
    assert out["rate_people"].iloc[0] == pytest.approx(2 / 3)
    alt = sm.self_similarity_rate(df, ["f"], gaps=[1], standardize=False, min_classmates=2,
                                  reference="median_profile")
    # distance to the cohort median profile (1): a 1, b 0, c 9 -> a and c are self-nearer
    assert alt["n_self_nearer"].iloc[0] == 2


def test_missing_profiles_cohorts_and_bad_input():
    df = _profiles(np.random.default_rng(4), n=20, T=12)
    df.loc[df.index[::7], "f3"] = np.nan                 # incomplete profiles are skipped
    out = sm.self_similarity_rate(df, FEATS, gaps=[2, 50], cohort="cohort")
    assert out["n_weeks"].iloc[0] < 20 * 10 and out["n_people"].iloc[1] == 0
    assert np.isnan(out["rate_people"].iloc[1])
    # too few classmates in a cohort: nothing is eligible
    none = sm.self_similarity_rate(df, FEATS, gaps=[2], cohort="cohort", min_classmates=15)
    assert none["n_people"].iloc[0] == 0
    with pytest.raises(ValueError):
        sm.self_similarity_rate(pd.concat([df, df.iloc[[1]]]), FEATS, gaps=[1])   # row 1 is complete
    with pytest.raises(ValueError):
        sm.self_similarity_rate(df, FEATS, gaps=[1], reference="nearest")
