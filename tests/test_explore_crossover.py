"""Tests for the exploratory analysis N6 (Amendment 2, case-crossover).
Simulated data only.  n_boot <= 200 everywhere."""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar

from pnstudy import bootstrap as bs
from pnstudy import explore_crossover as xc
from pnstudy import module_e as me
from pnstudy import rci as rcimod

SRC = Path(xc.__file__).resolve().parent
SAME, BEFORE = xc.TIMINGS
SD_REG = 2.5305                                   # main-set B16 SD printed in docs/moduleE/methods.md


def _run(tb, **kw):
    kw.setdefault("n_boot", 200)
    return xc.run_crossover(tb["person_week"], tb["person_day"], tb["terms"], **kw)


def _row(tab, feature, timing):
    return tab[(tab["feature"] == feature) & (tab["timing"] == timing)].iloc[0]


@pytest.fixture(scope="module")
def small():
    tb = xc.simulate_tables(seed=7, n_people=30)
    frame, checks = xc.analysis_frame(tb["person_week"], tb["person_day"], tb["terms"])
    ev = xc.find_events(frame, me.between_person_sd(frame))
    return dict(tb=tb, frame=frame, checks=checks, ev=ev, expo=xc.exposures(frame))


# --------------------------------------------------------------------------
# registered code is reused unchanged
# --------------------------------------------------------------------------
def test_registered_library_files_unchanged():
    reg = {"module_e.py": "2ef8de876754e0e26e25f9a52c971a7336b3635323091aff92ae01a87fb0e720",
           "rci.py": "caedd91c9e66f29b4779af4ca604164d5ced5097ace25cf3f00d0fba5022ec76",
           "bootstrap.py": "ae71325c1a3ef1af0f5dd1864725c4144a935c33d9a300c8ad7c88f02d3caf36",
           "sim.py": "af9d00144cd1ce6f78ddc5a746e1172c8990d123a0d63af4213567ceaedd4e3c",
           "data/build_person_week.py": "54609b666d7d313e44ca927a2746dfb6358bc7a94d613968134639300756a667"}
    for f, h in reg.items():
        assert hashlib.sha256((SRC / f).read_bytes()).hexdigest() == h, f


def test_settings_follow_the_amendment():
    assert xc.FEATURES == me.FEATURES and len(xc._MODELS) == 12
    assert xc.R_ONE_WEEK == 0.7758127774047915 and xc.RCI_CRIT == 1.96
    assert (xc.MAX_GAP_WEEKS, xc.MAX_CONTROLS, xc.POS_WINDOW) == (2, 4, 1)
    assert (xc.MIN_EVENTS, xc.MIN_EVENT_PEOPLE) == (100, 30)
    assert (xc.OR_LO, xc.OR_HI, xc.LEVEL, xc.LEVEL_WIDE) == (0.5, 2.0, 0.95, 0.996)
    assert (xc.N_BOOT, xc.SEED, xc.MIN_GROUP) == (2000, 20261122, 10)
    assert set(me.PW_COLUMNS) < set(xc.PW_COLUMNS) and "week_of_term" in xc.PW_COLUMNS


# --------------------------------------------------------------------------
# simulated tables have the real layout
# --------------------------------------------------------------------------
def test_simulated_tables_have_the_real_dtypes(small):
    pw, day, ans = (small["tb"][k] for k in ("person_week", "person_day", "phq4_answers"))
    assert set(xc.PW_COLUMNS) <= set(pw.columns)
    want = {"uid": "object", "week_start": "datetime64[ns]", "cohort": "int16", "term": "object",
            "term_phase": "object", "week_of_term": "Int16", "period": "object", "on_campus": "Int8",
            "post_commencement": "bool", "flag_person_ge52_answered_weeks": "bool",
            "flag_week_ge4_sensing_days": "bool", "phq4_total_first": "Int8",
            "n_days_loc_dist_ep_0": "int8", "n_days_loc_visit_num_ep_0": "int8", "sleep_duration_mean": "float64"}
    for c, t in want.items():
        assert str(pw[c].dtype) == t, c
    assert pw["week_of_term"].isna().equals(pw["term_phase"] == "break")      # empty in break weeks only
    assert str(day["loc_dist_ep_0"].dtype) == "float64" and str(day["week_start"].dtype) == "datetime64[ns]"
    assert str(ans["phq4_total"].dtype) == "int8" and set(xc.ANS_COLUMNS) <= set(ans.columns)
    assert pw["phq4_total_first"].dropna().between(0, 12).all()
    assert not pw.duplicated(["uid", "week_start"]).any()
    assert all(v == 0 for k, v in small["checks"].items() if k != "rows")


def test_break_position_and_week_of_term_follow_the_calendar(small):
    cal = xc.calendar_weeks(small["tb"]["terms"], pd.Timestamp("2022-06-27")).set_index("week_start")
    # winter break after fall 2019: exams end Wed 27 Nov 2019, winter classes begin Mon 6 Jan 2020
    assert cal.loc["2019-11-18", "cal_phase"] == "exam" and cal.loc["2019-11-18", "cal_week_of_term"] == 10
    got = cal.loc["2019-11-25":"2019-12-30", ["cal_term", "cal_phase", "break_pos"]]
    assert (got["cal_term"] == "2019F").all() and (got["cal_phase"] == "break").all()
    assert got["break_pos"].tolist() == [1, 2, 3, 4, 5, 6]
    assert cal.loc["2020-01-06", "cal_week_of_term"] == 1 and np.isnan(cal.loc["2020-01-06", "break_pos"])
    # spring break 2020: two weeks, then week 1 of spring term
    assert cal.loc["2020-03-16":"2020-03-23", "break_pos"].tolist() == [1, 2]
    assert cal.loc["2020-03-30", "cal_term"] == "2020S" and cal.loc["2020-03-30", "cal_week_of_term"] == 1
    assert cal["term_idx"].is_monotonic_increasing
    f = small["frame"]
    brk = f["term_phase"] == "break"
    assert f.loc[~brk, "pos"].between(1, 13).all() and f.loc[brk, "pos"].between(1, 7).all()


# --------------------------------------------------------------------------
# events (B16 formula)
# --------------------------------------------------------------------------
def test_events_are_reliable_rises_over_the_previous_answer_within_two_weeks():
    def person(uid, weeks, ys):
        return pd.DataFrame({"uid": uid, "week_no": weeks, "y": ys})
    f = pd.concat([
        person("a", [10, 11, 12, 13, 14, 17, 18], [2, 6, np.nan, 5, 9, 12, 12]),
        person("b", [10, 12, 15, 16], [0, 4, 9, 12]),
        person("c", [11, 12], [5, 9])], ignore_index=True)
    ev = xc.find_events(f, SD_REG)
    # threshold: 1.96 * SD * sqrt(2 (1 - r)) = 3.32 points, so +4 is a reliable rise and +3 is not
    assert rcimod.s_diff(SD_REG, xc.R_ONE_WEEK) * 1.96 == pytest.approx(3.321, abs=0.002)
    a = ev[f["uid"] == "a"]
    assert a["event"].tolist() == [False, True, False, False, True, False, False]
    #   week 11: +4 over week 10; week 13: previous answer is week 11 (gap 2), 5 - 6 < 0;
    #   week 14: +4; week 17: previous answer 3 weeks earlier -> not evaluable although +3..; week 18: +0
    assert a["evaluable"].tolist() == [False, True, False, True, True, False, True]
    b = ev[f["uid"] == "b"]
    assert b["event"].tolist() == [False, True, False, False]          # +4 at gap 2; +5 at gap 3 is not evaluable
    assert b["gap"].tolist()[1:] == [2, 3, 1]
    c = ev[f["uid"] == "c"]
    assert c["event"].tolist() == [False, True]                         # the first answer of a person has no y1
    z = rcimod.rci(2, 6, SD_REG, xc.R_ONE_WEEK)
    assert a["rci"].iloc[1] == pytest.approx(float(z)) and float(z) > 1.96


def test_events_match_a_brute_force_pass(small):
    f, ev = small["frame"], small["ev"]
    sd = me.between_person_sd(f)
    thr = 1.96 * sd * np.sqrt(2 * (1 - xc.R_ONE_WEEK))
    want = np.zeros(len(f), bool)
    for _, g in f.groupby("uid"):
        last_w, last_y = None, None
        for i, w, y in zip(g.index, g["week_no"], g["y"]):
            if np.isnan(y):
                continue
            if last_w is not None and w - last_w <= 2 and y - last_y > thr:
                want[i] = True
            last_w, last_y = w, y
    assert want.sum() > 20 and (ev["event"].to_numpy() == want).all()


# --------------------------------------------------------------------------
# exposure (B15)
# --------------------------------------------------------------------------
def test_alarm_matches_a_brute_force_pass_and_uses_the_previous_calendar_term(small):
    f = small["frame"].copy()
    feat = "sleep_duration"
    # one person loses a whole term of this feature: the next term then has no previous-term baseline
    u0 = f["uid"].iloc[0]
    terms_u0 = np.sort(f.loc[f["uid"] == u0, "term_idx"].unique())
    gone = terms_u0[3]
    f.loc[(f["uid"] == u0) & (f["term_idx"] == gone), feat] = np.nan
    x = xc.alarm_flags(f)[feat]
    rng = np.random.default_rng(0)
    rows = np.r_[rng.choice(len(f), 400, replace=False), np.flatnonzero((f["uid"] == u0).to_numpy())]
    n_alarm = 0
    for i in rows:
        r = f.iloc[i]
        base = f[(f["uid"] == r["uid"]) & (f["term_idx"] == r["term_idx"] - 1)][feat].dropna()
        if np.isnan(r[feat]) or len(base) < 4:
            assert np.isnan(x[i])
            continue
        flag = abs(r[feat] - base.mean()) > 2 * base.std(ddof=1)
        assert x[i] == float(flag)
        n_alarm += int(flag)
    assert n_alarm > 10
    after = (f["uid"] == u0) & (f["term_idx"] == gone + 1)
    assert after.sum() > 5 and np.isnan(x[after.to_numpy()]).all()      # not taken from two terms back
    assert 0.05 < np.nanmean(x) < 0.5


def test_week_before_is_the_calendar_week_before(small):
    f = small["frame"]
    x = np.arange(len(f), dtype=float)
    b = xc.week_before(f, x)
    look = {(u, w): v for u, w, v in zip(f["uid"], f["week_no"], x)}
    for i in np.random.default_rng(1).choice(len(f), 300, replace=False):
        want = look.get((f["uid"].iat[i], f["week_no"].iat[i] - 1), np.nan)
        assert (np.isnan(want) and np.isnan(b[i])) or b[i] == want
    assert np.array_equal(small["expo"][("loc_dist_ep_0", BEFORE)],
                          xc.week_before(f, small["expo"][("loc_dist_ep_0", SAME)]), equal_nan=True)


# --------------------------------------------------------------------------
# matched control weeks
# --------------------------------------------------------------------------
@pytest.mark.parametrize("window", [1, 0])
def test_controls_match_a_brute_force_pass(small, window):
    f, ev = small["frame"], small["ev"]
    m = xc.match_controls(f, ev, window=window)
    assert len(m["event_row"]) + len(m["dropped_row"]) == int(ev["event"].sum())
    assert len(m["event_row"]) > 20
    d = f.assign(answered=ev["answered"], event=ev["event"], row=np.arange(len(f)))
    for s, i in enumerate(m["event_row"]):
        e = d.iloc[i]
        cand = d[(d["uid"] == e["uid"]) & d["answered"] & ~d["event"] & (d["term"] != e["term"])
                 & (d["term_phase"] == e["term_phase"]) & ((d["pos"] - e["pos"]).abs() <= window)].copy()
        cand["dist"] = (cand["week_no"] - e["week_no"]).abs()
        want = cand.sort_values(["dist", "week_no"]).head(4)["row"].tolist()
        got = m["ctrl_row"][m["ctrl_stratum"] == s].tolist()
        assert got == want and 1 <= len(got) <= 4
    for i in m["dropped_row"]:
        e = d.iloc[i]
        cand = d[(d["uid"] == e["uid"]) & d["answered"] & ~d["event"] & (d["term"] != e["term"])
                 & (d["term_phase"] == e["term_phase"]) & ((d["pos"] - e["pos"]).abs() <= window)]
        assert len(cand) == 0
    c = d.iloc[m["ctrl_row"]]
    e = d.iloc[m["event_row"]].iloc[m["ctrl_stratum"]]
    assert not c["event"].any() and c["answered"].all()
    assert (c["uid"].to_numpy() == e["uid"].to_numpy()).all()
    assert (c["term"].to_numpy() != e["term"].to_numpy()).all()
    assert (c["term_phase"].to_numpy() == e["term_phase"].to_numpy()).all()


def test_nearest_controls_and_ties_go_to_the_earlier_week():
    # one person, event in term 5 week 3; candidates at equal distance before and after
    rows = []
    for term in range(11):
        for wk in range(1, 11):
            rows.append(dict(uid="a", week_no=term * 13 + wk, term_idx=float(term), term="t%d" % term,
                             term_phase="in_term", phase=0.0, pos=float(wk), y=1.0))
    f = pd.DataFrame(rows)
    e = (f["term_idx"] == 5) & (f["pos"] == 3)
    f.loc[e, "y"] = 9.0
    f.loc[(f["term_idx"] == 5) & (f["pos"] == 4), "y"] = 9.0           # stays high: not a second event
    ev = xc.find_events(f, SD_REG)
    assert ev["event"].sum() == 1
    m = xc.match_controls(f, ev)
    got = f.iloc[m["ctrl_row"]]
    # nearest four: term 4 weeks 4, 3, 2 are 12, 13, 14 weeks before; term 6 weeks 2, 3, 4 are 12, 13, 14 after
    assert sorted(zip(got["term_idx"], got["pos"])) == [(4.0, 3.0), (4.0, 4.0), (6.0, 2.0), (6.0, 3.0)]
    assert len(xc.match_controls(f, ev, window=0)["ctrl_row"]) == 4
    f2 = f[f["term_idx"] == 5].reset_index(drop=True)                   # no other term: the event is dropped
    m2 = xc.match_controls(f2, xc.find_events(f2, SD_REG))
    assert len(m2["event_row"]) == 0 and len(m2["dropped_row"]) == 1


# --------------------------------------------------------------------------
# conditional logistic regression
# --------------------------------------------------------------------------
def _toy_strata(seed, n_strata=120, p_event=0.5, p_ctrl=0.3, p_missing=0.1):
    rng = np.random.default_rng(seed)
    nc = rng.integers(1, 5, n_strata)
    event_row = np.arange(n_strata)
    ctrl_stratum = np.repeat(np.arange(n_strata), nc)
    ctrl_row = n_strata + np.arange(len(ctrl_stratum))
    x = np.r_[rng.random(n_strata) < p_event, rng.random(len(ctrl_row)) < p_ctrl].astype(float)
    x[rng.random(len(x)) < p_missing] = np.nan
    return x, dict(event_row=event_row, ctrl_row=ctrl_row, ctrl_stratum=ctrl_stratum, dropped_row=np.zeros(0, int))


def _brute_loglik(b, x, m):
    ll = 0.0
    for s, i in enumerate(m["event_row"]):
        xc_ = x[m["ctrl_row"][m["ctrl_stratum"] == s]]
        xc_ = xc_[np.isfinite(xc_)]
        if np.isnan(x[i]) or not len(xc_):
            continue
        ll += b * x[i] - np.log(np.exp(b * x[i]) + np.exp(b * xc_).sum())
    return ll


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_newton_solution_equals_statsmodels_and_a_brute_force_maximum(seed):
    from statsmodels.discrete.conditional_models import ConditionalLogit
    x, m = _toy_strata(seed)
    st = xc.stratum_stats(x, m)
    b_newton = float(xc.solve_beta(xc.type_counts(st).sum(0)))
    b_sm, how = xc.fit_statsmodels(st, m)
    assert how == "statsmodels ConditionalLogit" and b_sm == pytest.approx(b_newton, abs=1e-7)
    brute = minimize_scalar(lambda b: -_brute_loglik(b, x, m), bounds=(-5, 5), method="bounded",
                            options=dict(xatol=1e-9))
    assert brute.x == pytest.approx(b_newton, abs=1e-5)
    # statsmodels on ALL usable strata (those without variation included) gives the same estimate
    used = st["used"]
    keep = st["known"] & used[m["ctrl_stratum"]]
    groups = np.r_[np.flatnonzero(used), m["ctrl_stratum"][keep]]
    endog = np.r_[np.ones(int(used.sum())), np.zeros(int(keep.sum()))]
    exog = np.r_[st["xe"][used], st["xc"][keep]].reshape(-1, 1)
    o = np.argsort(groups, kind="stable")
    full = ConditionalLogit(endog[o], exog[o], groups=groups[o]).fit(method="newton", disp=False)
    assert float(full.params[0]) == pytest.approx(b_newton, abs=1e-7)
    assert st["informative"].sum() < used.sum() < len(used)             # both kinds of dropped strata occur


def test_separation_and_empty_strata_are_handled():
    k = xc._TYPE_INDEX
    c = np.zeros((4, xc._K))
    c[0, k[(3, 1, 1)]] = 5; c[0, k[(2, 1, 1)]] = 2          # event exposed in every informative stratum
    c[1, k[(3, 2, 0)]] = 4                                   # event never exposed
    c[2, k[(2, 1, 1)]] = 3; c[2, k[(2, 1, 0)]] = 1          # 1:1 pairs: OR = 3/1
    b = xc.solve_beta(c)                                     # row 3: no informative stratum
    assert b[0] == np.inf and b[1] == -np.inf and np.isnan(b[3])
    assert b[2] == pytest.approx(np.log(3.0), abs=1e-9)
    # a stratum without variation, or with an unknown exposure, carries no information
    x = np.array([1.0, 1.0, 1.0, np.nan, 0.0, 0.0, 1.0])
    m = dict(event_row=np.array([0, 3, 4]), ctrl_row=np.array([1, 2, 5, 6]), ctrl_stratum=np.array([0, 0, 1, 2]),
             dropped_row=np.zeros(0, int))
    st = xc.stratum_stats(x, m)
    assert st["used"].tolist() == [True, False, True] and st["informative"].tolist() == [False, False, True]
    b_sm, how = xc.fit_statsmodels(st, m)
    assert b_sm == -np.inf and how.startswith("separation")
    st0 = xc.stratum_stats(np.ones(7), m)
    assert np.isnan(xc.fit_statsmodels(st0, m)[0])


def test_interval_with_infinite_and_missing_draws():
    d = np.r_[np.linspace(-1, 1, 196), [np.nan, np.nan, np.inf, -np.inf]]
    lo, hi = xc.interval(d, 0.95)
    assert np.isfinite(lo) and np.isfinite(hi) and -1 <= lo < -0.9 and 0.9 < hi <= 1
    lo2, hi2 = xc.interval(np.r_[np.zeros(50), np.full(50, np.inf)], 0.95)
    assert lo2 == 0 and hi2 == np.inf
    fin = np.random.default_rng(0).normal(size=500)
    assert xc.interval(fin, 0.95) == pytest.approx(tuple(float(v) for v in bs.percentile_interval(fin, 0.95)))
    assert all(np.isnan(v) for v in xc.interval(np.full(5, np.nan), 0.95))
    w = xc.interval(fin, 0.996)
    assert w[0] < xc.interval(fin, 0.95)[0] and w[1] > xc.interval(fin, 0.95)[1]


def test_bootstrap_resamples_people_with_all_their_strata(small):
    f, ev = small["frame"], small["ev"]
    m = xc.match_controls(f, ev)
    T, _ = xc.person_table(f, ev, m, small["expo"])
    assert T.shape[0] == f["uid"].nunique()
    assert T[:, xc._GI["events_kept"]].sum() == len(m["event_row"])
    est, draws = xc.bootstrap_draws(T, n_boot=5, seed=3)
    assert np.allclose(est, xc.statistics(T.sum(0)), equal_nan=True)
    rng = np.random.default_rng(3)                          # the draws of pnstudy.bootstrap.person_bootstrap
    for b in range(5):
        pick = rng.integers(0, len(T), len(T))
        assert np.allclose(draws[b], xc.statistics(T[pick].sum(0)), equal_nan=True)


# --------------------------------------------------------------------------
# verdict rule
# --------------------------------------------------------------------------
def _or_table(lo=0.8, hi=1.25, lw=0.7, hw=1.4):
    return pd.DataFrame({"lo95": [lo] * 12, "hi95": [hi] * 12, "lo996": [lw] * 12, "hi996": [hw] * 12})


def test_verdict_rule():
    assert xc.verdict_rule(True, _or_table())["verdict"] == xc.VERDICT_SUPPORTS
    t = _or_table(); t.loc[3, "hi95"] = 2.01
    assert xc.verdict_rule(True, t)["verdict"] == xc.VERDICT_OPEN
    t = _or_table(); t.loc[3, "lo95"] = 0.49
    assert xc.verdict_rule(True, t)["verdict"] == xc.VERDICT_OPEN
    t = _or_table(); t.loc[5, ["lo95", "lo996"]] = [1.2, 1.01]; t.loc[5, ["hi95", "hi996"]] = [1.9, 1.95]
    v = xc.verdict_rule(True, t)                             # inside 0.5-2.0 AND excludes 1: "counts against" stands
    assert v["verdict"] == xc.VERDICT_AGAINST and v["n_within"] == 12 and v["n_exclude_1"] == 1
    t = _or_table(); t.loc[5, ["lo95", "hi95", "lo996", "hi996"]] = [0.3, 0.8, 0.2, 0.95]
    assert xc.verdict_rule(True, t)["verdict"] == xc.VERDICT_AGAINST
    t = _or_table(); t.loc[5, ["lo95", "hi95", "lo996", "hi996"]] = [1.1, 1.9, 0.99, 2.1]
    assert xc.verdict_rule(True, t)["verdict"] == xc.VERDICT_SUPPORTS      # excludes 1 at 95% only
    t = _or_table(); t.loc[0, ["lo95", "hi95", "lo996", "hi996"]] = np.nan
    assert xc.verdict_rule(True, t)["verdict"] == xc.VERDICT_OPEN          # a blank model cannot support
    t.loc[1, ["lo996", "hi996"]] = [1.5, np.inf]
    assert xc.verdict_rule(True, t)["verdict"] == xc.VERDICT_AGAINST
    assert xc.verdict_rule(True, _or_table().iloc[:11])["verdict"] == xc.VERDICT_OPEN
    assert xc.verdict_rule(False, None)["verdict"] == xc.VERDICT_NOT_RUN


# --------------------------------------------------------------------------
# (a) a planted effect is recovered; (b) no effect supports the reading
# --------------------------------------------------------------------------
def test_planted_odds_ratio_2_is_recovered_and_counts_against():
    key = ("sleep_duration", SAME)
    tb = xc.simulate_tables(seed=3, n_people=120, natural=False, spike_rate=0.03, odds_ratio={key: 2.0})
    out = _run(tb, sensitivity=False)
    r = _row(out["odds_ratios"], *key)
    assert 1.5 < r["odds_ratio"] < 2.8 and r["lo95"] > 1 and r["lo996"] > 1
    assert r["lo95"] < 2.0 < r["hi95"]
    assert out["verdict"]["verdict"] == xc.VERDICT_AGAINST
    assert r["share_event_alarm"] > r["share_control_alarm"] + 0.08
    assert r["newton_minus_statsmodels"] < 1e-6
    other = out["odds_ratios"][out["odds_ratios"]["feature"] != "sleep_duration"]
    assert other["odds_ratio"].between(0.6, 1.6).all()


def test_planted_effect_in_the_week_before_is_found_at_that_timing():
    key = ("loc_dist_ep_0", BEFORE)
    tb = xc.simulate_tables(seed=4, n_people=120, natural=False, spike_rate=0.03, odds_ratio={key: 2.0})
    out = _run(tb, sensitivity=False)
    r = _row(out["odds_ratios"], *key)
    assert 1.5 < r["odds_ratio"] < 2.8 and r["lo95"] > 1
    assert _row(out["odds_ratios"], "loc_dist_ep_0", SAME)["odds_ratio"] < r["odds_ratio"] - 0.5
    assert out["verdict"]["verdict"] == xc.VERDICT_AGAINST


def test_no_effect_supports_the_reading():
    tb = xc.simulate_tables(seed=5, n_people=120, natural=False, spike_rate=0.08)
    out = _run(tb, sensitivity=False)
    ot = out["odds_ratios"]
    assert out["gate_ok"] and out["n_events_kept"] > 800
    assert (ot["lo95"] >= 0.5).all() and (ot["hi95"] <= 2.0).all()
    assert out["verdict"]["verdict"] == xc.VERDICT_SUPPORTS and out["verdict"]["n_exclude_1"] == 0


def test_no_effect_at_the_real_size_supports_in_at_least_9_of_10_replicates():
    """About 178 people with about 130 answered weeks each; integer scores with chance rises only."""
    within, verdicts, answered, events = 0, [], [], []
    for k in range(10):
        tb = xc.simulate_tables(seed=xc.SEED + 2000 + k, n_people=178)
        pw = tb["person_week"]
        answered.append(pw.loc[~pw["post_commencement"], "has_phq4"].sum() / 178)
        out = _run(tb, sensitivity=False)
        ot = out["odds_ratios"]
        within += int(((ot["lo95"] >= 0.5) & (ot["hi95"] <= 2.0)).all())
        verdicts.append(out["verdict"]["verdict"])
        events.append(out["n_events_kept"])
    assert 120 < np.mean(answered) < 140
    assert within >= 9, (within, verdicts, events)
    assert verdicts.count(xc.VERDICT_SUPPORTS) >= 8, verdicts   # one "counts against" in ten is within chance


# --------------------------------------------------------------------------
# calendar confound: removed by matching, present without it
# --------------------------------------------------------------------------
def test_calendar_confound_is_removed_by_matching_but_not_without_it():
    key = ("act_still_ep_0", SAME)
    tb = xc.simulate_tables(seed=6, n_people=120, natural=False, spike_rate=0.02, calendar_or=6.0,
                            calendar_shift=5.0, calendar_phases=("exam",))
    out = _run(tb)
    r = _row(out["odds_ratios"], *key)
    assert r["lo95"] < 1 < r["hi95"] and 0.6 < r["odds_ratio"] < 1.6
    assert r["lo996"] < 1 < r["hi996"]
    frame, ev, expo = xc._sim_parts(tb)
    crude = xc.unmatched_odds_ratio(frame, ev, expo[key])
    assert crude["odds_ratio"] > 2.5 and crude["odds_ratio"] > r["hi95"]
    s0 = _row(out["sensitivity_exact_week"], *key)
    assert s0["lo95"] < 1 < s0["hi95"] and s0["status"].startswith("SENSITIVITY")


def test_a_one_week_calendar_spike_passes_a_match_within_one_but_not_an_exact_match():
    """Known limit of the amendment's "within one" rule, shown by the sensitivity run."""
    key = ("act_still_ep_0", SAME)
    tb = xc.simulate_tables(seed=6, n_people=120, natural=False, spike_rate=0.02, calendar_or=6.0,
                            calendar_shift=5.0, calendar_phases=(), calendar_week_of_term=(5,))
    out = _run(tb)
    assert _row(out["odds_ratios"], *key)["odds_ratio"] > 1.5
    s0 = _row(out["sensitivity_exact_week"], *key)
    assert s0["lo95"] < 1 < s0["hi95"] and 0.6 < s0["odds_ratio"] < 1.6


# --------------------------------------------------------------------------
# (c) forward-only where the amendment requires it
# --------------------------------------------------------------------------
def test_alarm_thresholds_and_events_use_earlier_weeks_only(small):
    f = small["frame"]
    cut = int(f["week_no"].quantile(0.55))
    early = (f["week_no"] <= cut).to_numpy()
    g = f.copy()
    rng = np.random.default_rng(5)
    for c in xc.FEATURES:                                    # change every later feature value
        g.loc[~early, c] = g.loc[~early, c] + rng.normal(0, 5, int((~early).sum()))
    late_y = (~early) & g["y"].notna().to_numpy()
    g.loc[late_y, "y"] = rng.integers(0, 13, int(late_y.sum())).astype(float)
    a0, a1 = xc.alarm_flags(f), xc.alarm_flags(g)
    for c in xc.FEATURES:
        assert np.array_equal(a0[c][early], a1[c][early], equal_nan=True)
        assert not np.array_equal(a0[c][~early], a1[c][~early], equal_nan=True)
    sd = me.between_person_sd(f)
    e0, e1 = xc.find_events(f, sd), xc.find_events(g, sd)
    assert e0.loc[early].equals(e1.loc[early]) and not e0.loc[~early].equals(e1.loc[~early])
    # the alarm baseline is the previous term: it never contains the week it is applied to
    x0 = xc.alarm_flags(f)["sleep_duration"]
    h = f.copy()
    i = int(np.flatnonzero(np.isfinite(x0) & (x0 == 0))[50])
    h.loc[i, "sleep_duration"] = h.loc[i, "sleep_duration"] + 100.0
    x1 = xc.alarm_flags(h)["sleep_duration"]
    same_person_earlier = ((h["uid"] == h["uid"].iat[i]) & (h["term_idx"] <= h["term_idx"].iat[i])).to_numpy()
    same_person_earlier[i] = False
    assert x1[i] == 1.0 and np.array_equal(x0[same_person_earlier], x1[same_person_earlier], equal_nan=True)
    # the B16 SD uses pre-remote answers only
    k = f.copy()
    k.loc[k["period"] != "pre_remote", "y"] = 12.0
    assert me.between_person_sd(k) == sd


# --------------------------------------------------------------------------
# (d) aggregate outputs only; cells under 10 people are blank; gate
# --------------------------------------------------------------------------
def _scan_no_ids(folder, uids):
    files = sorted(Path(folder).iterdir())
    assert files
    for p in files:
        text = p.read_text()
        assert not any(u in text for u in uids), p.name
        if p.suffix == ".csv" and p.name != "run_info.csv":
            tab = pd.read_csv(p)
            assert not any(c.lower() in xc._ID_COLS for c in tab.columns), p.name
            assert "n_people" in tab.columns, p.name
            assert {"lo", "hi"} <= set(tab.columns) or {"lo95", "hi95"} <= set(tab.columns), p.name
            small_ = tab["n_people"] < 10
            for c in [c for c in ("estimate", "lo", "hi", "odds_ratio", "lo95", "hi95", "lo996", "hi996",
                                  "log_odds_ratio", "share_alarm", "share_event_alarm", "share_control_alarm")
                      if c in tab.columns]:
                assert tab.loc[small_, c].isna().all(), (p.name, c)
    return [p.name for p in files]


def test_rows_under_ten_people_are_blank_and_no_id_is_written(tmp_path):
    tb = xc.simulate_tables(seed=8, n_people=70)
    pw = tb["person_week"].copy()
    few = pw["uid"].drop_duplicates().iloc[:6]
    pw.loc[~pw["uid"].isin(few), "unlock_num_ep_0_mean"] = np.nan      # this feature is known for 6 people only
    out = xc.run_crossover(pw, tb["person_day"], tb["terms"], n_boot=100)
    assert out["gate_ok"]
    ot = out["odds_ratios"]
    thin = ot["feature"] == "unlock_num_ep_0"
    assert (ot.loc[thin, "n_people"] < 10).all() and (ot.loc[~thin, "n_people"] >= 10).all()
    assert ot.loc[thin, xc._OR_STATS].isna().all().all() and ot.loc[~thin, "odds_ratio"].notna().all()
    assert (ot.loc[thin, "note"] == "suppressed: fewer than 10 people").all()
    assert out["verdict"]["verdict"] in (xc.VERDICT_OPEN, xc.VERDICT_AGAINST)   # a blank model cannot support
    sh = out["alarm_shares"]
    assert sh.loc[sh["n_people"] < 10, ["share_alarm", "lo", "hi"]].isna().all().all()
    assert (sh["n_people"] < 10).any()
    names = xc.write_outputs(out, tmp_path / "o", {"mode": "SIMULATED"})
    assert set(names) == {"n6_counts.csv", "n6_odds_ratios.csv", "n6_alarm_shares.csv",
                          "n6_sensitivity_exact_week.csv", "n6_verdict.md", "run_info.csv"}
    _scan_no_ids(tmp_path / "o", pw["uid"].unique().tolist())
    for tab in (out["counts"], ot, sh, out["sensitivity_exact_week"]):
        assert "uid" not in tab.columns
    bad = out["counts"].copy()
    bad.loc[0, "n_people"] = 9
    with pytest.raises(ValueError):
        xc.check_aggregate(bad, ["estimate", "lo", "hi"])
    with pytest.raises(ValueError):
        xc.check_aggregate(out["counts"].assign(uid="x"), ["estimate"])
    with pytest.raises(ValueError):
        xc.check_aggregate(out["counts"].assign(note="0123456789abcdef0123456789abcdef"), ["estimate"])


def test_gate_too_few_events_writes_counts_only(tmp_path):
    tb = xc.simulate_tables(seed=9, n_people=40, p_answer=0.42)        # enough people, too few events
    out = _run(tb, n_boot=50)
    assert not out["gate_ok"] and out["n_events_kept"] < 100 and out["n_people_kept"] >= 30
    assert out["verdict"]["verdict"] == xc.VERDICT_NOT_RUN and out["odds_ratios"] is None
    assert out["counts"]["estimate"].notna().all()
    names = xc.write_outputs(out, tmp_path / "g", {"mode": "SIMULATED"})
    assert set(names) == {"n6_counts.csv", "n6_verdict.md", "run_info.csv"}
    md = (tmp_path / "g" / "n6_verdict.md").read_text()
    assert "**Verdict: not run: too few events**" in md and "Gate met: no" in md
    # fewer than 30 people is enough to fail the gate, whatever the number of events
    tb = xc.simulate_tables(seed=9, n_people=25, natural=False, spike_rate=0.08)
    out = _run(tb, n_boot=50)
    assert out["n_events_kept"] >= 100 and out["n_people_kept"] < 30 and not out["gate_ok"]
    # a table resting on fewer than 10 people has blank statistics
    tb = xc.simulate_tables(seed=9, n_people=8)
    c = _run(tb, n_boot=50)["counts"]
    assert (c["n_people"] < 10).all() and c[["estimate", "lo", "hi"]].isna().all().all()


def test_real_mode_refuses_tables_with_other_hashes(tmp_path):
    d = xc.write_simulated(tmp_path / "derived", seed=1, n_people=12)
    with pytest.raises(SystemExit) as e:
        xc.run_folder(d, tmp_path / "out", n_boot=10, simulated=False)
    assert "registered SHA-256" in str(e.value) and not (tmp_path / "out").exists()
    with pytest.raises(SystemExit):
        xc.main(["--out", str(tmp_path / "out")])
    assert xc.REGISTERED_SHA256["person_week.parquet"].startswith("a3f959e6")
    assert xc.REGISTERED_SHA256["person_day.parquet"].startswith("56311df8")
    assert xc.REGISTERED_SHA256["phq4_answers.parquet"].startswith("de390040")


# --------------------------------------------------------------------------
# (e) the --simulate entry point runs end to end
# --------------------------------------------------------------------------
def test_simulate_entry_point_runs_end_to_end(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(SRC.parent), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               MKL_NUM_THREADS="2")
    cmd = [sys.executable, "-m", "pnstudy.explore_crossover", "--simulate", "--out", str(tmp_path),
           "--n-boot", "100", "--sim-people", "70", "--sim-seed", "11"]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=280)
    assert res.returncode == 0, res.stderr[-2000:]
    od = tmp_path / xc.OUT_SUBDIR
    names = _scan_no_ids(od, ["sim00"])
    assert set(names) == {"n6_counts.csv", "n6_odds_ratios.csv", "n6_alarm_shares.csv",
                          "n6_sensitivity_exact_week.csv", "n6_verdict.md", "run_info.csv"}
    info = pd.read_csv(od / "run_info.csv").set_index("key")["value"]
    for k in ("start_utc", "end_utc", "module_sha256", "n_boot", "seed", "sha256 person_week.parquet",
              "sha256 person_day.parquet", "sha256 phq4_answers.parquet", "sha256 calendar_terms.csv"):
        assert k in info.index, k
    assert info["module_sha256"] == hashlib.sha256(Path(xc.__file__).read_bytes()).hexdigest()
    assert info["n_boot"] == "100" and info["seed"] == str(xc.SEED) and "SIMULATED" in info["mode"]
    assert info["first-answer check: first_answer_differs"] == "0"
    ot = pd.read_csv(od / "n6_odds_ratios.csv")
    assert len(ot) == 12 and set(ot["timing"]) == set(xc.TIMINGS) and set(ot["feature"]) == set(xc.FEATURES)
    assert (ot["status"] == "EXPLORATORY").all()
    md = (od / "n6_verdict.md").read_text()
    verdicts = [v for v in (xc.VERDICT_SUPPORTS, xc.VERDICT_AGAINST, xc.VERDICT_OPEN, xc.VERDICT_NOT_RUN)
                if f"**Verdict: {v}**" in md]
    assert len(verdicts) == 1 and "Lowest 95% lower bound" in md and "SIMULATED" in md
    v = xc.verdict_rule(True, ot)["verdict"]
    assert verdicts[0] == v                                  # the written verdict follows from the written table
    assert "VERDICT: " + v in res.stdout
