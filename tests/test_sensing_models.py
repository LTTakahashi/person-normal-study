import numpy as np
import pandas as pd
import pytest

from pnstudy import feng_sample as fs
from pnstudy import module_a as ma
from pnstudy import sensing_models as sm


def test_distance_rule_b13():
    P = pd.DataFrame({"uid": ["a"] * 3, "day": pd.date_range("2019-01-01", periods=3),
                      **{f: [1.0, 2.0, 3.0] for f in sm.FEATURES}})
    P.loc[1, "loc_dist_ep_0"] = 5e10        # above 40,075 km
    d = sm.daily_transform(P)
    assert np.isnan(d.loc[1, "loc_dist_ep_0"])
    assert d.loc[0, "loc_dist_ep_0"] == pytest.approx(np.log1p(1.0))
    assert d.loc[0, "sleep_duration"] == 1.0


def test_window_features_brute_force_and_min_days():
    days = pd.date_range("2019-01-01", periods=30)
    P = pd.DataFrame({"uid": "a", "day": days, **{f: np.arange(30, dtype=float) for f in sm.FEATURES}})
    P.loc[10:13, "loc_visit_num_ep_0"] = np.nan          # 4 missing days
    S = pd.DataFrame({"uid": ["a", "a"], "eval_day": [days[20], days[26]], "total": [1, 2]})
    F = sm.window_features(S, sm.daily_transform(P))
    # sample 0: window days 7..13 (eval 20 - 13 .. 20 - 7)
    assert F.loc[0, "sleep_duration"] == pytest.approx(np.mean(np.arange(7, 14)))
    assert F.loc[0, "loc_visit_num_ep_0"] == pytest.approx(np.mean([7, 8, 9]))  if False else np.isnan(F.loc[0, "loc_visit_num_ep_0"])
    # sample 1: window days 13..19, one missing visit day -> 6 days >= 4
    assert F.loc[1, "loc_visit_num_ep_0"] == pytest.approx(np.mean(np.arange(14, 20)))
    Fm = sm.window_features(S, sm.daily_transform(P), stat_distance="median")
    assert Fm.loc[0, "loc_dist_ep_0"] == pytest.approx(np.median(np.log1p(np.arange(7, 14))))


def test_person_deviations_use_fit_rows_only():
    feat = pd.DataFrame({f: [1.0, 3.0, 100.0] for f in sm.FEATURES})
    uid = pd.Series(["a", "a", "a"])
    dev = sm.person_deviations(feat, uid, [True, True, False])
    assert dev.iloc[2, 0] == pytest.approx(98.0) and dev.iloc[0, 0] == pytest.approx(-1.0)
    dev2 = sm.person_deviations(feat, pd.Series(["a", "a", "b"]), [True, True, False])
    assert np.isnan(dev2.iloc[2, 0])


def test_models_learn_planted_signal_and_ignore_noise():
    rng = np.random.default_rng(0)
    n = 3000
    dev = pd.DataFrame(rng.normal(size=(n, 6)), columns=list(sm.FEATURES))
    y = np.digitize(dev["act_still_ep_0"] + 0.3 * rng.normal(size=n), [0.0, 0.8, 1.6])
    X = sm.make_design(dev, rng.normal(size=n))
    X.iloc[:50, 4] = np.nan                                          # some missing
    kind, sc = sm.fit_select(X[:2000], y[:2000], X[2000:], y[2000:])
    assert max(sc.values()) > 0.8 and kind in ("lr", "gbt")
    yn = rng.integers(0, 2, n)
    _, scn = sm.fit_select(X[:2000], yn[:2000], X[2000:], yn[2000:])
    assert max(scn.values()) < 0.56


def test_deterministic_fits():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(500, 7)))
    y = rng.integers(0, 3, 500)
    p1 = sm.predict(sm.fit_gbt(X, y), X)
    p2 = sm.predict(sm.fit_gbt(X, y), X)
    assert (p1 == p2).all()


def test_sensing_beats_no_sensor_when_linked():
    """End to end: a planted feature that carries the latent level near the
    target day (lead 10 days from the input window) lets the reference model
    beat the no-sensor predictors; the paired interval comes with n people."""
    rng = np.random.default_rng(4)
    A, P, _ = fs.simulate_inputs(rng, n_people=50, n_weeks=60, feature_link=3.0, feature_lead_days=10)
    S = fs.build_samples(A, P)
    sp = fs.assign_split(S)
    r = ma.run_label_exam(S, sp, A, P, fs.CUTSETS["primary_0-2"], n_boot=100)
    t = r["test"].set_index("predictor")
    assert t.loc["sensing", "accuracy"] > t.loc[r["best"], "accuracy"]
    assert r["paired"]["accuracy"]["estimate"] > 0
    assert r["paired"]["accuracy"]["n_people"] == S.uid.nunique()
    assert r["sensing"]["chosen"] in ("lr", "gbt")


def test_no_link_gives_no_sensing_gain():
    """With no planted link, the paired sensing gain interval includes zero."""
    rng = np.random.default_rng(4)
    A, P, _ = fs.simulate_inputs(rng, n_people=50, n_weeks=60, feature_link=0.0)
    S = fs.build_samples(A, P)
    r = ma.run_label_exam(S, fs.assign_split(S), A, P, fs.CUTSETS["primary_0-2"], n_boot=200)
    pa = r["paired"]["accuracy"]
    assert pa["lo"] <= 0.0 or pa["estimate"] < 0.03
