"""Tests for Module E (Q5) on simulated data only."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pnstudy import module_e as me

SRC = Path(me.__file__).resolve().parent


@pytest.fixture(scope="module")
def sim_period():
    pw, pdd = me.simulate_tables(seed=11, n_people=120,
                                 slopes={"pre_remote": 0.2, "remote": 0.6, "post_return": 0.1})
    long = me.prepare(pw, me.distance_weekly(pdd))
    return pw, pdd, long


def test_registered_library_files_unchanged():
    reg = {"rci.py": "caedd91c9e66f29b4779af4ca604164d5ced5097ace25cf3f00d0fba5022ec76",
           "bootstrap.py": "ae71325c1a3ef1af0f5dd1864725c4144a935c33d9a300c8ad7c88f02d3caf36",
           "decompose.py": "447fcbf1656fb53423023e028a1ac554f793d2458df27a87de6d0fdf3ebc86d4",
           "sim.py": "af9d00144cd1ce6f78ddc5a746e1172c8990d123a0d63af4213567ceaedd4e3c"}
    for f, h in reg.items():
        assert hashlib.sha256((SRC / f).read_bytes()).hexdigest() == h, f


def test_distance_weekly_b13():
    day = pd.DataFrame({"uid": ["a"] * 5, "week_start": pd.Timestamp("2020-01-06"),
                        "loc_dist_ep_0": [0.0, 99.0, 5e7, np.nan, 999.0]})
    w = me.distance_weekly(day).iloc[0]
    vals = np.log1p([0.0, 99.0, 999.0])
    assert w["n_days_dist_b13"] == 3                      # 5e7 m > 40,075 km dropped
    assert w["dist_log_mean"] == pytest.approx(vals.mean())
    assert w["dist_log_median"] == pytest.approx(np.median(vals))


def test_floor_analytic_matches_registered_8_9_percent():
    assert me.floor_analytic(10) == pytest.approx(0.089, abs=0.0015)
    r = me.simulate_alarm_floor(10, n_target=12, n_people=40000, seed=3)
    assert r["week_rate"] == pytest.approx(me.floor_analytic(10), abs=0.004)
    # a person with 12 target weeks is flagged far more often than one week
    assert r["person_rate_one"] > 0.4 and r["person_rate_any"] > r["person_rate_one"]


def test_floor_decreases_with_feature_correlation():
    a = me.simulate_alarm_floor(10, rho=0.0, n_people=20000, seed=4)["person_rate_any"]
    b = me.simulate_alarm_floor(10, rho=0.6, n_people=20000, seed=4)["person_rate_any"]
    assert b < a


def test_matched_floor_equals_design_floor_when_complete():
    nb = np.full((300, 3), 10)
    nt = np.full((300, 3), 12)
    m = me.simulate_alarm_floor_matched(nb, nt, n_reps=60, seed=5)
    d = me.simulate_alarm_floor(10, n_people=20000, seed=5)
    assert m["person_rate_any"] == pytest.approx(d["person_rate_any"], abs=0.02)
    assert m["week_rate"] == pytest.approx(d["week_rate"], abs=0.005)


def test_alarm_people_known_values():
    base = [0, 1, 0, 1, 0, 1]                            # mean 0.5, sd 0.5477
    rows = []
    for k, v in enumerate(base):
        rows.append(dict(uid="p", week_start=pd.Timestamp("2020-01-06") + pd.Timedelta(weeks=k),
                         term="2020W", period="pre_remote", x=v))
    rows.append(dict(uid="p", week_start=pd.Timestamp("2020-03-16"), term="2020W",
                     period="remote", x=100.0))          # post-closure break: not baseline
    for k, v in enumerate([0.5, 1.5, 2.0]):
        rows.append(dict(uid="p", week_start=pd.Timestamp("2020-03-30") + pd.Timedelta(weeks=k),
                         term="2020S", period="remote", x=v))
    # a second person with only 3 baseline weeks is not evaluable
    for k in range(3):
        rows.append(dict(uid="q", week_start=pd.Timestamp("2020-01-06") + pd.Timedelta(weeks=k),
                         term="2020W", period="pre_remote", x=float(k)))
    rows.append(dict(uid="q", week_start=pd.Timestamp("2020-03-30"), term="2020S",
                     period="remote", x=50.0))
    per = me.alarm_people(pd.DataFrame(rows), "x")
    assert list(per.index) == ["p"]
    p = per.loc["p"]
    sd = np.std(base, ddof=1)
    assert p["n_base"] == 6 and p["n_target"] == 3
    assert p["n_flag_weeks"] == int(np.sum(np.abs(np.array([0.5, 1.5, 2.0]) - 0.5) / sd > 2))
    assert bool(p["flag"]) and bool(p["flag_high"]) and not bool(p["flag_low"])


def test_rise_people_known_values():
    rows = [dict(uid="a", week_start=pd.Timestamp("2020-02-03"), term="2020W", period="pre_remote", y=2.0),
            dict(uid="a", week_start=pd.Timestamp("2020-03-23"), term="2020W", period="remote", y=3.0),
            dict(uid="a", week_start=pd.Timestamp("2020-04-06"), term="2020S", period="remote", y=6.0),
            dict(uid="a", week_start=pd.Timestamp("2020-04-13"), term="2020S", period="remote", y=4.0),
            dict(uid="b", week_start=pd.Timestamp("2020-02-03"), term="2020W", period="pre_remote", y=5.0),
            dict(uid="b", week_start=pd.Timestamp("2020-04-06"), term="2020S", period="remote", y=1.0)]
    d = pd.DataFrame(rows)
    sd, r = 2.0, 0.776
    sdiff = sd * np.sqrt(2 * (1 - r))
    per = me.rise_people(d, sd, r)
    assert per.loc["a", "max_rci"] == pytest.approx((6.0 - 3.0) / sdiff)   # y1 = last winter answer
    assert bool(per.loc["a", "rise"]) == ((6.0 - 3.0) / sdiff > 1.96)
    assert bool(per.loc["b", "fall"]) and not bool(per.loc["b", "rise"])
    per2 = me.rise_people(d, sd, r, base_period="pre_remote")
    assert per2.loc["a", "max_rci"] == pytest.approx((6.0 - 2.0) / sdiff)


def test_between_person_sd_pools_pre_remote_only():
    d = pd.DataFrame({"period": ["pre_remote"] * 4 + ["remote"], "y": [0, 2, 4, 6, 100.0]})
    assert me.between_person_sd(d) == pytest.approx(np.std([0, 2, 4, 6], ddof=1))


def test_weight_matrix_resamples_people():
    W = me.weight_matrix(37, 50, seed=1)
    assert W.shape == (50, 37) and np.all(W.sum(1) == 37)


def test_period_slopes_recovered(sim_period):
    _, _, long = sim_period
    W = me.weight_matrix(long["uid"].nunique(), 400)
    s, d = me.test2(long, W)
    for lev, b in {"pre_remote": 0.2, "remote": 0.6, "post_return": 0.1}.items():
        v = s.loc[s["level"] == lev, "slope"].to_numpy()
        assert np.all(np.abs(v - b) < 0.12), (lev, v)
    pr = d[d["contrast"] == "pre_remote - remote"]
    assert not pr["includes_zero"].any()
    assert (s["n_people"] >= 10).all()


def test_null_slopes_give_wrong_rule():
    pw, pdd = me.simulate_tables(seed=12, n_people=100,
                                 slopes={"pre_remote": 0.3, "remote": 0.3, "post_return": 0.3})
    long = me.prepare(pw, me.distance_weekly(pdd))
    W = me.weight_matrix(long["uid"].nunique(), 400)
    t1 = me.test1(long, W)["rows"]
    s, d = me.test2(long, W)
    v = me.q5_verdict(t1, s, d)
    assert v["n_all_include_zero"] >= 4
    assert v["verdict"] == "failed"


def test_switch_slopes_recovered():
    pw, pdd = me.simulate_tables(seed=13, n_people=100, phase_slopes={"term": 0.1, "break": 0.5})
    long = me.prepare(pw, me.distance_weekly(pdd))
    W = me.weight_matrix(long["uid"].nunique(), 300)
    s, d = me.test3(long, W)
    t = s[s["test"].str.contains("term vs break")]
    assert np.all(np.abs(t.loc[t["level"] == "term", "slope"] - 0.1) < 0.1)
    assert np.all(np.abs(t.loc[t["level"] == "break", "slope"] - 0.5) < 0.15)
    pw, pdd = me.simulate_tables(seed=14, n_people=100, campus_slopes={1: 0.5, 0: 0.0})
    long = me.prepare(pw, me.distance_weekly(pdd))
    s, d = me.test3(long, me.weight_matrix(long["uid"].nunique(), 300))
    c = s[s["test"].str.contains("campus")]
    assert np.all(np.abs(c.loc[c["level"] == "on campus", "slope"] - 0.5) < 0.12)
    assert np.all(np.abs(c.loc[c["level"] == "away", "slope"]) < 0.12)


def test_planted_spring_shift_and_rise():
    pw, pdd = me.simulate_tables(seed=15, n_people=100, spring_shift_sd=4.0,
                                 spring_rise_share=0.5, rise_size=8.0, integer=True)
    long = me.prepare(pw, me.distance_weekly(pdd))
    W = me.weight_matrix(long["uid"].nunique(), 300)
    t1 = me.test1(long, W)["rows"]
    c = t1[t1["set"] == "common"]
    place = c[c["feature"] == "place (any of 3)"].iloc[0]
    rise = c[c["quantity"].str.startswith("share with a reliable rise")].iloc[0]
    assert place["estimate"] > 0.95
    assert rise["estimate"] > 0.45
    hi = c[(c["quantity"] == "share flagged above (+2 SD)") & (c["feature"] == "act_still_ep_0")]
    assert hi["estimate"].iloc[0] > 0.9


def test_b4_versus_main_set_and_valid_week_rule(sim_period):
    pw, pdd, long = sim_period
    allp = me.prepare(pw, me.distance_weekly(pdd), main_only=False)
    assert allp["uid"].nunique() >= long["uid"].nunique()
    pw2 = pw.copy()
    pw2.loc[:, "n_days_loc_visit_num_ep_0"] = 3          # below B12 for locations only
    l2 = me.prepare(pw2, me.distance_weekly(pdd))
    assert l2["loc_visit_num_ep_0"].isna().all() and l2["sleep_duration"].notna().any()
    assert not (allp["week_start"] > pd.Timestamp("2022-06-12")).any()   # B20


def test_verdict_rules_constructed():
    def t1(alarm, rise):
        return pd.DataFrame([
            dict(set="common", feature="place (any of 3)", quantity="share flagged on >= 1",
                 estimate=alarm, lo=0, hi=1, n_people=100, n_flagged=int(alarm * 100)),
            dict(set="common", feature="PHQ-4", quantity="share with a reliable rise",
                 estimate=rise, lo=0, hi=1, n_people=100, n_flagged=int(rise * 100))])

    def tabs(slopes, inc):
        s = pd.DataFrame([dict(feature=f, level=p, slope=slopes[k])
                          for f in me.FEATURES for k, p in enumerate(me.PERIODS)])
        d = pd.DataFrame([dict(feature=f, contrast=c, includes_zero=inc)
                          for f in me.FEATURES for c in ["a - b", "a - c", "b - c"]])
        return s, d
    s, d = tabs([0.1, 0.3, 0.2], False)
    assert me.q5_verdict(t1(0.7, 0.2), s, d)["verdict"] == "held"
    assert me.q5_verdict(t1(0.6, 0.2), s, d)["verdict"] == "undetermined"   # not > 0.60
    assert me.q5_verdict(t1(0.7, 0.25), s, d)["verdict"] == "undetermined"  # not < 0.25
    s2, d2 = tabs([0.2, 0.3, 0.25], False)
    assert me.q5_verdict(t1(0.7, 0.2), s2, d2)["verdict"] == "undetermined"  # ratio < 2
    s3, d3 = tabs([0.1, 0.3, 0.2], True)
    v = me.q5_verdict(t1(0.7, 0.2), s3, d3)
    assert v["held_conditions_met"] and v["wrong_condition_met"] and v["verdict"] == "failed"


def test_rise_floor_positive_under_no_change():
    from pnstudy.sim import four_worlds
    w = four_worlds(r1=me.R_ONE_WEEK)["Fixed baseline"]
    r = me.simulate_rise_floor(w, n_people=5000, seed=2)
    assert 0.0 < r["person_rate_rise"] < 0.6


def test_run_module_e_end_to_end_aggregate_only(tmp_path):
    pw, pdd = me.simulate_tables(seed=16, n_people=80,
                                 slopes={"pre_remote": 0.1, "remote": 0.4, "post_return": 0.1})
    from pnstudy.module_b import completers
    out = me.run_module_e(pw, pdd, n_boot=100, completer_ids=completers(pw), floor_reps=10)
    assert out["verdicts"]["main"]["verdict"] in {"held", "failed", "undetermined"}
    for k in ["alarm_vs_rise", "floor", "rise_floor", "slopes", "diffs", "switches", "switch_diffs"]:
        tab = out[k]
        assert "uid" not in tab.columns
        assert not tab.astype(str).apply(lambda c: c.str.contains("sim0")).any().any()
    assert {"main", "B4 (all with an answer)", "completers (B5)", "cohort 2017", "cohort 2018",
            "distance weekly median (B13)"} <= set(out["slopes"]["run"])
    assert (out["slopes"]["status"] == "EXPLORATORY").any()
    p = me.make_figure(out, str(tmp_path / "fig.png"))
    assert Path(p).exists()
