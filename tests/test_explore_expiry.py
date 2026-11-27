"""Tests for pnstudy.explore_expiry (Amendment 2, N4 and N5) on simulated data
only.  No real data is read.  Bootstrap draws are kept at 200 or fewer."""
import os

import numpy as np
import pandas as pd
import pytest

from pnstudy import explore_expiry as ee
from pnstudy import module_b as mb
from pnstudy import module_c as mc
from pnstudy import module_f as mf
from pnstudy import sim
from pnstudy import statespace as ss
from pnstudy.bootstrap import percentile_interval

QUIET = lambda s: None
N_BOOT = 100


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def sims():
    return {sc: ee.simulate_tables(seed=3, n_per_cohort=45, scenario=sc) for sc in ("reading", "against")}


@pytest.fixture(scope="module")
def runs(sims):
    return {sc: ee.run_pipeline(t["person_week"], t["person_day"], t["phq4_answers"], n_boot=N_BOOT, log=QUIET)
            for sc, t in sims.items()}


def theory_slope(w, L, g):
    """Slope of week t+g on the mean of L complete weeks ending at t."""
    k = np.arange(L)
    return float(np.mean(w.autocov(g + k)) / np.mean(w.autocov(k[:, None] - k[None, :])))


def ages_table(visit, dist, phq, calendar=ee.CAL_REMOVED, last=156, blank=False):
    """An expiry-age table with given (lo, hi) codes at L = 4."""
    rows = []
    for s, (lo, hi) in ((ee.RULE_PLACE[0], visit), (ee.RULE_PLACE[1], dist), (ee.PHQ_B, phq)):
        rows.append(dict(series=s, calendar=calendar, baseline_weeks=4, expiry_age=str(lo), expiry_lo=str(lo),
                         expiry_hi=str(hi), expiry_age_code=lo, expiry_lo_code=lo, expiry_hi_code=hi,
                         n_people=100, last_gap_evaluated=last, blank=blank))
    return pd.DataFrame(rows)


# ------------------------------------------------------- N4: building blocks
def test_half_rule_identity():
    """Var(x - baseline) < Var(x - population mean) exactly when slope > 0.5."""
    rng = np.random.default_rng(0)
    for b in (0.05, 0.3, 0.45, 0.49, 0.51, 0.55, 0.8, 1.2):
        base = rng.normal(2.0, 1.3, 4000)
        x = 1.0 + b * base + rng.normal(0, 0.7, 4000)
        slope = np.cov(base, x)[0, 1] / np.var(base, ddof=1)
        closer_to_baseline = np.var(x - base) < np.var(x - x.mean())
        assert closer_to_baseline == (slope > 0.5)
        S = ee._sums6(base, x, np.zeros(4000, int), 1)[:, None, :]
        st = ee.slope_stats(S.sum(0))
        assert st["slope"] == pytest.approx(slope, abs=1e-10)
        assert st["var_ratio"] == pytest.approx(np.var(x - base) / np.var(x), abs=1e-10)
        assert (st["var_ratio"] < 1) == (st["slope"] > 0.5)


def test_half_rule_identity_on_panel_at_every_gap():
    """On a simulated panel with missing weeks, at every gap and length the
    variance ratio is below 1 exactly when the slope is above 0.5."""
    rng = np.random.default_rng(1)
    Y = sim.simulate_panel(sim.four_worlds()["One-year drift"], 120, 150, rng)
    Y[rng.random(Y.shape) < 0.25] = np.nan
    gaps = list(range(1, 121))
    n_above = 0
    for L in ee.LENGTHS:
        X = ee.baseline_means(Y, L)
        st = ee.slope_stats(ee.pair_sums(Y, X, gaps).sum(axis=1)[:, None, :])
        assert np.all((st["var_ratio"] < 1) == (st["slope"] > 0.5))
        g = 30                                           # direct check on the raw pairs at one gap
        x, y = X[:, :-g].ravel(), Y[:, g:].ravel()
        m = np.isfinite(x) & np.isfinite(y)
        assert st["slope"][g - 1] == pytest.approx(np.cov(x[m], y[m])[0, 1] / np.var(x[m], ddof=1), abs=1e-9)
        assert st["var_ratio"][g - 1] == pytest.approx(np.var(y[m] - x[m]) / np.var(y[m]), abs=1e-9)
        n_above += int((st["slope"] > 0.5).sum())
    assert 0 < n_above < 4 * len(gaps)                   # both sides of 0.5 occur


def test_baseline_means_window_and_half_rule():
    Y = np.array([[1.0, np.nan, 3.0, 5.0, np.nan, np.nan, 7.0, 9.0]])
    assert ee.min_valid(1) == 1 and ee.min_valid(4) == 2 and ee.min_valid(8) == 4 and ee.min_valid(13) == 7
    X1 = ee.baseline_means(Y, 1)
    assert np.array_equal(np.isfinite(X1), np.isfinite(Y)) and np.nanmax(np.abs(X1 - Y)) == 0
    X4 = ee.baseline_means(Y, 4)
    # windows end at the column: [0], [0,1], [0..2], [0..3], [1..4], [2..5], [3..6], [4..7]
    exp = [np.nan, np.nan, 2.0, 3.0, 4.0, 4.0, 6.0, 8.0]
    assert np.allclose(X4, [exp], equal_nan=True)
    X8 = ee.baseline_means(Y, 8)
    assert np.isnan(X8[0, :6]).all() and X8[0, 6] == pytest.approx(4.0) and X8[0, 7] == pytest.approx(5.0)


def test_baseline_never_uses_the_target_week_or_later():
    """Forward-only: the baseline ending at week j ignores every later week,
    and a pair at gap g joins the baseline ending g weeks before the target."""
    rng = np.random.default_rng(2)
    Y = rng.normal(size=(6, 60))
    Y[rng.random(Y.shape) < 0.3] = np.nan
    for L in ee.LENGTHS:
        X = ee.baseline_means(Y, L)
        for j in (10, 25, 40):
            Y2 = Y.copy()
            Y2[:, j + 1:] = rng.normal(size=Y2[:, j + 1:].shape) * 50
            assert np.allclose(ee.baseline_means(Y2, L)[:, :j + 1], X[:, :j + 1], equal_nan=True)
    # one person, values in weeks 0-3 and week 10 only (L = 4, at least 2 valid weeks)
    Y = np.full((1, 20), np.nan)
    Y[0, :4] = [1.0, 2.0, 3.0, 6.0]
    Y[0, 10] = 9.0
    S = ee.pair_sums(Y, ee.baseline_means(Y, 4), list(range(1, 16)))
    n = S[:, 0, 0]
    assert n[6] == 1 and S[6, 0, 1] == pytest.approx(3.0) and S[6, 0, 2] == pytest.approx(9.0)
    # target week 10 pairs with the windows ending at weeks 5, 4, 3, 2, 1 (gaps 5 to 9); the window
    # ending at week 0 holds one valid week and the one ending at week 6 holds one, so gaps 10 and 4 are empty.
    # Targets 2 and 3 pair with the windows ending at weeks 1 and 2 (gaps 1 and 2).
    assert list(np.flatnonzero(n) + 1) == [1, 2, 5, 6, 7, 8, 9]
    assert list(n[[0, 1, 4, 5, 6, 7, 8]]) == [2, 1, 1, 1, 1, 1, 1]
    assert S[4, 0, 1] == pytest.approx(4.5) and S[5, 0, 1] == pytest.approx(11 / 3)
    assert S[7, 0, 1] == pytest.approx(2.0) and S[8, 0, 1] == pytest.approx(1.5)
    assert np.all(S[4:9, 0, 2] == 9.0)


def test_expiry_age_rule():
    s = np.full(156, 0.8)
    assert ee.expiry_age(s) == ee.BEYOND == 157
    s2 = s.copy(); s2[9:12] = 0.4                        # three gaps below: not enough
    assert ee.expiry_age(s2) == 157
    s2[12] = 0.4                                         # gaps 10-13 below
    assert ee.expiry_age(s2) == 10
    s3 = s.copy(); s3[4:7] = 0.1; s3[7] = 0.5; s3[20:] = 0.49       # 0.5 itself is not below
    assert ee.expiry_age(s3) == 21
    s4 = s.copy(); s4[30:34] = 0.3; s4[32] = np.nan      # a missing slope breaks the run
    assert ee.expiry_age(s4) == 157
    s5 = s.copy(); s5[152:] = 0.2                        # gaps 153-156: the last possible start
    assert ee.expiry_age(s5) == 153
    s6 = s.copy(); s6[153:] = 0.2                        # only three gaps left
    assert ee.expiry_age(s6) == 157
    assert ee.expiry_age(np.full(156, 0.1)) == 1
    both = ee.expiry_age(np.stack([s2, s5, s]))
    assert list(both) == [10, 153, 157]


def test_age_interval_treats_beyond_as_largest():
    codes = np.r_[np.full(30, 12), np.full(120, 40), np.full(50, 157)]
    lo, hi = ee.age_interval(codes)
    assert (lo, hi) == (12, 157)
    assert ee.age_label(hi) == "beyond 156" and ee.age_label(lo) == "12" and ee.age_label(156) == "156"
    lo, hi = ee.age_interval(np.r_[np.full(199, 20), 157])
    assert (lo, hi) == (20, 20)                          # one draw in 200 beyond: inside the tail
    lo, hi = ee.age_interval(np.full(200, 157))
    assert ee.age_label(lo) == ee.age_label(hi) == "beyond 156"
    draws = np.random.default_rng(0).integers(1, 158, 2000)
    lo, hi = ee.age_interval(draws)
    assert lo <= np.quantile(draws, 0.025) and hi >= np.quantile(draws, 0.975)


def test_ci_cols_equals_library_percentile_interval():
    rng = np.random.default_rng(3)
    D = rng.normal(size=(200, 6))
    D[:7, 1] = np.nan
    D[:, 2] = np.nan
    D[:195, 3] = np.nan                                  # five finite draws: no interval
    lo, hi = ee._ci_cols(D)
    for j in (0, 1, 4, 5):
        a, b = percentile_interval(D[:, j])
        assert lo[j] == pytest.approx(a) and hi[j] == pytest.approx(b)
    assert np.isnan(lo[2]) and np.isnan(hi[3])


def test_slope_curve_and_expiry_age_recover_theory():
    """Planted decay: stable 0.30, slow 0.45 (half-life 26 weeks), error 0.25."""
    w = ee._world("decay", 0.30, 0.45, 0.0, 0.25, 26.0, 0.5)
    rng = np.random.default_rng(5)
    Y = sim.simulate_panel(w, 300, 200, rng)
    C = mc.draw_matrix(300, 200, ee.SEED)
    cu, ag = ee.n4_series(Y, np.zeros(300, int), C)
    for L in ee.LENGTHS:
        th = np.array([theory_slope(w, L, g) for g in ee.GAPS])
        c = cu[cu["baseline_weeks"] == L]
        assert np.nanmax(np.abs(c["slope"].to_numpy() - th)) < 0.04
        assert np.mean((c["slope_lo"] <= th) & (th <= c["slope_hi"])) > 0.85
        a = ag[ag["baseline_weeks"] == L].iloc[0]
        true_age = int(ee.expiry_age(th))
        assert 20 < true_age < 100
        assert a["expiry_lo_code"] <= true_age <= a["expiry_hi_code"]
        assert abs(a["expiry_age_code"] - true_age) <= 12
        assert a["n_people"] == 300 and not a["blank"]
    # a longer baseline lasts longer
    codes = ag.sort_values("baseline_weeks")["expiry_age_code"].to_numpy()
    assert np.all(np.diff(codes) >= 0)


def test_identity_draw_reproduces_the_point_estimate():
    rng = np.random.default_rng(6)
    Y = sim.simulate_panel(sim.four_worlds()["One-year drift"], 40, 120, rng)
    Y[rng.random(Y.shape) < 0.2] = np.nan
    cu, ag = ee.n4_series(Y, np.zeros(40, int), np.ones((12, 40)), lengths=(4,), gaps=range(1, 61))
    assert np.allclose(cu["slope"], cu["slope_lo"]) and np.allclose(cu["slope"], cu["slope_hi"])
    assert ag["expiry_age_code"].iloc[0] == ag["expiry_lo_code"].iloc[0] == ag["expiry_hi_code"].iloc[0]


def test_within_platform_slope_ignores_a_platform_offset():
    rng = np.random.default_rng(7)
    N, T = 80, 100
    strat = (np.arange(N) < 20).astype(int)
    Y = rng.normal(size=(N, T)) + 3.0 * strat[:, None]   # no persistence; a fixed platform level
    C = mc.draw_matrix(N, 50, ee.SEED)
    one, _ = ee.n4_series(Y, np.zeros(N, int), C, lengths=(4,), gaps=range(1, 9))
    two, _ = ee.n4_series(Y, strat, C, lengths=(4,), gaps=range(1, 9))
    assert one["slope"].min() > 0.7                      # the offset poses as a baseline
    assert two["slope"].abs().max() < 0.08               # pooled within platform: none


# --------------------------------------------------------------- N4: verdict
def test_n4_verdict_branches():
    v = ee.n4_verdict(ages_table((2, 5), (3, 25), (27, 157)))
    assert v["verdict"] == ee.SUPPORTS
    assert ee.n4_verdict(ages_table((2, 5), (3, 26), (27, 157)))["verdict"] == ee.NOT_SETTLED   # 26 is not below 26
    assert ee.n4_verdict(ages_table((2, 5), (3, 25), (26, 157)))["verdict"] == ee.NOT_SETTLED   # 26 is not above 26
    assert ee.n4_verdict(ages_table((27, 40), (3, 25), (27, 157)))["verdict"] == ee.AGAINST
    assert ee.n4_verdict(ages_table((2, 5), (30, 157), (27, 157)))["verdict"] == ee.AGAINST
    assert ee.n4_verdict(ages_table((2, 5), (3, 25), (4, 25)))["verdict"] == ee.AGAINST
    assert ee.n4_verdict(ages_table((2, 30), (3, 40), (10, 60)))["verdict"] == ee.NOT_SETTLED
    assert ee.n4_verdict(ages_table((2, 5), (3, 25), (27, 157), blank=True))["verdict"] == ee.NOT_SETTLED
    assert ee.n4_verdict(ages_table((2, 5), (3, 25), (27, 157), last=20))["verdict"] == ee.NOT_SETTLED
    assert ee.n4_verdict(ages_table((2, 5), (3, 25), (27, 157)), calendar=ee.CAL_KEPT)["verdict"] == ee.NOT_SETTLED
    for txt in (ee.SUPPORTS, ee.AGAINST, ee.NOT_SETTLED):
        assert txt in ("supports the reading", "counts against the reading", "not settled")


def test_planted_stable_place_features_count_against(runs):
    """(a) Place features that are stable traits never expire: the rule
    returns 'counts against the reading'."""
    n4 = runs["against"]["n4"]
    assert n4["verdict"]["verdict"] == ee.AGAINST
    a = n4["ages"]
    a = a[(a["calendar"] == ee.CAL_REMOVED) & (a["baseline_weeks"] == 4)].set_index("series")
    for f in ee.RULE_PLACE:
        assert a.loc[f, "expiry_lo_code"] > 26 and a.loc[f, "expiry_age"] == "beyond 156"
    assert a.loc[ee.PHQ_B, "expiry_hi_code"] < 26        # the weekly-state PHQ-4 expires at once


def test_reading_world_supports(runs):
    """(b) Place features that are fast change and error, with a stable
    PHQ-4: the rule returns 'supports the reading'."""
    n4 = runs["reading"]["n4"]
    assert n4["verdict"]["verdict"] == ee.SUPPORTS
    a = n4["ages"]
    a = a[(a["calendar"] == ee.CAL_REMOVED) & (a["baseline_weeks"] == 4)].set_index("series")
    for f in ee.RULE_PLACE:
        assert a.loc[f, "expiry_hi_code"] <= 6
    assert a.loc[ee.PHQ_B, "expiry_lo_code"] > 26
    cu = n4["curves"]
    assert set(cu["series"]) == set(mc.FEATURES) | {ee.PHQ_B, ee.PHQ_C}
    assert len(cu) == 8 * 2 * 4 * 156 and len(n4["ages"]) == 8 * 2 * 4
    assert set(cu.loc[cu["series"] == ee.PHQ_B, "n_people_set"]) == {n4["counts"]["n4_people_moduleB_main"]}
    assert set(cu.loc[cu["series"] == "sleep_duration", "n_people_set"]) == {n4["counts"]["n4_people_moduleC_main"]}
    assert n4["counts"]["n4_people_moduleC_main"] < n4["counts"]["n4_people_moduleB_main"]   # switchers left out


def test_b14_removes_a_shared_calendar():
    """Pure noise plus a strong slow wave shared by a cohort: with the
    calendar kept the wave poses as a baseline; B14 removes it."""
    noise = ee._world("noise", 0.0, 0.0, 0.0, 1.0)
    t = ee.simulate_tables(seed=8, n_per_cohort=40, worlds={s: noise for s in ee.SIM_SERIES}, mu_sd=2.0,
                           android_offset=0.0, floor=False)
    n4 = ee.run_n4(t["person_week"], t["person_day"], n_boot=20, lengths=(4,), gaps=range(1, 9), log=QUIET)
    c = n4["curves"]
    for s in ("sleep_duration", ee.PHQ_B):
        kept = c[(c["series"] == s) & (c["calendar"] == ee.CAL_KEPT)].set_index("gap")["slope"]
        removed = c[(c["series"] == s) & (c["calendar"] == ee.CAL_REMOVED)]["slope"]
        assert kept.loc[1] > 0.6 and kept.loc[2] > 0.5       # the wave (AR 0.9) at short gaps
        assert removed.abs().max() < 0.1


# ----------------------------------------------------------- N5: predictors
def test_kalman_one_step_matches_memory_weights_and_brute_force():
    rng = np.random.default_rng(9)
    p = dict(var_u=0.3, var_a=0.25, var_s=0.25, var_e=0.2, phi_a=0.98, phi_s=0.6)
    weeks = np.array([[0, 1, 2, 5, 6, 9, 15, 16, 17, 30, 31, 60],
                      [3, 4, 8, 9, 10, 11, 12, 40, 41, 42, -1, -1]])
    n_ans = np.array([12, 10])
    vals = rng.normal(size=(2, 12))
    vals[1, 10:] = np.nan
    pred, F = ee.kalman_one_step(p, weeks, vals, n_ans)
    tot = sum(p[k] for k in ("var_u", "var_a", "var_s", "var_e"))
    assert np.allclose(pred[:, 0], 0.0) and np.allclose(F[:, 0], tot)
    assert np.isnan(pred[1, 10:]).all()
    for i in range(2):
        w = weeks[i, :n_ans[i]]
        cov = ss.autocov(p, w[:, None] - w[None, :])            # brute force: the joint normal
        for j in range(1, n_ans[i]):
            mw = ss.memory_weights(p, w[j] - w[:j])
            assert pred[i, j] == pytest.approx(float(mw["weights"] @ vals[i, :j]), abs=1e-9)
            assert F[i, j] == pytest.approx((1 - mw["r2"]) * tot, abs=1e-9)
            brute = cov[j, :j] @ np.linalg.solve(cov[:j, :j], vals[i, :j])
            assert pred[i, j] == pytest.approx(float(brute), abs=1e-9)
        Yw = np.full((1, w.max() + 1), np.nan)
        Yw[0, w] = vals[i, :n_ans[i]]
        ll = -0.5 * np.sum(np.log(2 * np.pi * F[i, :n_ans[i]]) + (vals[i, :n_ans[i]] - pred[i, :n_ans[i]]) ** 2
                           / F[i, :n_ans[i]])
        assert ll == pytest.approx(ss.kalman_loglik(p, Yw), abs=1e-8)


def test_kalman_one_step_is_forward_only():
    rng = np.random.default_rng(10)
    p = dict(var_u=0.4, var_a=0.2, var_s=0.2, var_e=0.2, phi_a=0.97, phi_s=0.5)
    weeks = np.cumsum(rng.integers(1, 4, size=(5, 30)), axis=1)
    vals = rng.normal(size=(5, 30))
    pred, _ = ee.kalman_one_step(p, weeks, vals, np.full(5, 30))
    for j in (1, 7, 20, 29):
        v2 = vals.copy()
        v2[:, j:] = rng.normal(size=v2[:, j:].shape) * 10        # change answer j and all later ones
        pred2, _ = ee.kalman_one_step(p, weeks, v2, np.full(5, 30))
        assert np.array_equal(pred2[:, :j + 1], pred[:, :j + 1])
        if j < 29:
            assert not np.allclose(pred2[:, j + 1:], pred[:, j + 1:])


def test_n5_fit_and_predictions_are_forward_only(sims):
    """(c) Changing every person's later scored answers changes neither the
    EWM weight, nor the state-space parameters, nor any prediction for an
    earlier week."""
    t = sims["reading"]
    pw, ans = t["person_week"], t["phq4_answers"]
    R = ee.n5_rows(pw, ans, QUIET)
    pw2 = pw.copy()
    ok = pw2["phq4_total_first"].notna() & pw2["flag_person_ge52_answered_weeks"] & ~pw2["post_commencement"]
    rank = pw2[ok].sort_values(["uid", "week_start"]).groupby("uid").cumcount()
    n = pw2[ok].groupby("uid")["uid"].transform("size")
    late = rank.index[(rank >= np.ceil(0.75 * n.loc[rank.index])).to_numpy()]
    pw2.loc[late, "phq4_total_first"] = (pw2.loc[late, "phq4_total_first"].astype(int) + 6) % 13
    assert len(late) > 500
    R2 = ee.n5_rows(pw2, ans, QUIET)
    assert R2["info"]["n5_ewm_lambda"] == R["info"]["n5_ewm_lambda"]
    for k in ss.PARAM_NAMES:
        assert R2["info"]["n5_ss_" + k] == R["info"]["n5_ss_" + k]
    assert np.array_equal(R["i"], R2["i"]) and np.array_equal(R["rank"], R2["rank"])
    n_i = np.bincount(R["i"], minlength=R["n"]) + 1                  # answered weeks per person
    first_changed = np.ceil(0.75 * n_i).astype(int)[R["i"]]
    before = R["rank"] <= first_changed                              # targets up to the first changed week
    assert before[R["is_sc"]].sum() > 500 and (~before).sum() > 500
    assert np.array_equal(R["p_ewm"][before], R2["p_ewm"][before])
    assert np.array_equal(R["p_ss"][before], R2["p_ss"][before])
    assert not np.allclose(R["p_ss"][~before], R2["p_ss"][~before])
    assert np.array_equal(R["is_fit"], R2["is_fit"]) and not np.any(R["is_fit"] & ~before)


def test_n5_fit_frame_holds_fitting_rows_only(sims):
    t = sims["reading"]
    a = mb.prepare_long(t["person_week"])
    panel = mf.build_panel(a)
    fit_t, _, score_t = mf.split_masks(panel, mf.KS)
    d, level = ee.n5_fit_frame(panel, fit_t)
    assert len(d) == fit_t.sum() and not np.any(fit_t & score_t)
    last_fit = np.where(fit_t, panel.weeks, -1).max(axis=1)
    first_scored = np.where(score_t, panel.weeks, 10 ** 9).min(axis=1)
    assert np.all(last_fit < first_scored)
    assert d.groupby("uid")["week"].max().to_numpy() == pytest.approx(last_fit)
    assert abs(d["value"].mean()) < 1e-9 and set(np.round(level, 6)).__len__() == 2      # one level per cohort


def test_n5_scored_weeks_and_pairs_match_an_independent_count(sims, runs):
    """Scored part as Module F defines it (F4): the last 40% of each person's
    answered weeks, rank >= 26; (iii) only on scored weeks with two answers."""
    t = sims["reading"]
    pw, ans = t["person_week"], t["phq4_answers"]
    d = pw[pw["phq4_total_first"].notna() & pw["flag_person_ge52_answered_weeks"] & ~pw["post_commencement"]]
    d = d.sort_values(["uid", "week_start"])
    rank = d.groupby("uid").cumcount()
    n = d.groupby("uid")["uid"].transform("size")
    scored = d[(rank >= np.floor(0.6 * n + 1e-9)) & (rank >= 26)]
    cnt = ans.groupby(["uid", "week_start"]).size().rename("k").reset_index()
    with_pair = scored.merge(cnt[cnt["k"] >= 2], on=["uid", "week_start"])
    info = runs["reading"]["n5"]["info"]
    assert info["n5_scored_rows"] == len(scored)
    assert info["n5_scored_rows_with_pair"] == len(with_pair) > 300
    assert info["n5_pairs_first_answer_differs_from_week_table"] == 0
    p = runs["reading"]["n5"]["predictors"].set_index(["predictor", "weeks"])
    assert p.loc[(ee.P_SECOND, ee.W_PAIR), "n_weeks"] == len(with_pair)
    assert p.loc[(ee.P_EWM, ee.W_ALL), "n_weeks"] == len(scored)
    assert (ee.P_SECOND, ee.W_ALL) not in p.index
    # r(iii) equals the plain correlation of first and second answers on those weeks
    a2 = ans.sort_values(["uid", "date"]).assign(k=lambda x: x.groupby(["uid", "week_start"]).cumcount())
    second = a2[a2["k"] == 1].set_index(["uid", "week_start"])["phq4_total"]
    j = with_pair.join(second.rename("second"), on=["uid", "week_start"])
    r = np.corrcoef(j["phq4_total_first"].astype(float), j["second"].astype(float))[0, 1]
    assert p.loc[(ee.P_SECOND, ee.W_PAIR), "r"] == pytest.approx(r, abs=1e-9)


def test_n5_statespace_is_at_least_as_good_as_ewm_in_its_own_world(runs):
    p = runs["reading"]["n5"]["predictors"].set_index(["predictor", "weeks"])
    assert p.loc[(ee.P_SS, ee.W_ALL), "r"] > p.loc[(ee.P_EWM, ee.W_ALL), "r"] - 0.01
    assert p.loc[(ee.P_SS, ee.W_ALL), "r"] > 0.6
    assert (p["r_lo"] <= p["r"]).all() and (p["r"] <= p["r_hi"]).all()
    assert np.allclose(p["r2"], p["r"] ** 2)


# --------------------------------------------------------------- N5: verdict
def test_n5_planted_weekly_state_counts_against(runs):
    """(a) A week-specific state that a same-week second answer shares and
    history cannot forecast: 'counts against the reading'."""
    n5 = runs["against"]["n5"]
    assert n5["verdict"]["verdict"] == ee.AGAINST
    assert n5["verdict"]["numbers"]["lo"] > 0.10
    d = n5["differences"]
    assert d["decides_rule"].sum() == 1
    same = d[d["quantity"].str.contains("both on scored weeks with a same-week pair")].iloc[0]
    assert same["lo"] > 0.10                              # the same-weeks comparison agrees


def test_n5_no_gap_supports(runs):
    """(b) History reaches the single-answer ceiling: 'supports the reading'."""
    n5 = runs["reading"]["n5"]
    assert n5["verdict"]["verdict"] == ee.SUPPORTS
    assert n5["verdict"]["numbers"]["hi"] < 0.10
    d = n5["differences"].set_index("quantity")
    dec = d[d["decides_rule"]].iloc[0]
    p = n5["predictors"].set_index(["predictor", "weeks"])
    best = n5["best"]
    assert dec["estimate"] == pytest.approx(p.loc[(ee.P_SECOND, ee.W_PAIR), "r"] - p.loc[(best, ee.W_ALL), "r"])
    head = d.loc[[q for q in d.index if q.startswith("headroom") and q.endswith("all scored weeks")][0]]
    assert head["estimate"] == pytest.approx(p.loc[(ee.P_SECOND, ee.W_PAIR), "r"] - p.loc[(best, ee.W_ALL), "r2"])


def test_n5_verdict_branches():
    def tab(lo, hi, blank=False):
        return pd.DataFrame([dict(quantity="q", estimate=(lo + hi) / 2, lo=lo, hi=hi, n_weeks_minuend=500,
                                  n_weeks_subtrahend=900, n_people=50, decides_rule=True, blank=blank,
                                  blank_reason="fewer than 10 people" if blank else ""),
                             dict(quantity="other", estimate=9.0, lo=9.0, hi=9.0, n_weeks_minuend=500,
                                  n_weeks_subtrahend=900, n_people=50, decides_rule=False, blank=False,
                                  blank_reason="")])
    assert ee.n5_verdict(tab(-0.02, 0.09))["verdict"] == ee.SUPPORTS
    assert ee.n5_verdict(tab(0.11, 0.30))["verdict"] == ee.AGAINST
    assert ee.n5_verdict(tab(0.05, 0.15))["verdict"] == ee.NOT_SETTLED
    assert ee.n5_verdict(tab(0.02, 0.10))["verdict"] == ee.NOT_SETTLED          # 0.10 is not below 0.10
    assert ee.n5_verdict(tab(0.10, 0.20))["verdict"] == ee.NOT_SETTLED          # 0.10 is not above 0.10
    assert ee.n5_verdict(tab(np.nan, np.nan, blank=True))["verdict"] == ee.NOT_SETTLED


def test_n5_rows_under_ten_people_are_blank():
    """(d) Only 6 of 40 people have a scored same-week pair: every statistic
    that rests on the pairs is blank and the rule is not settled."""
    rng = np.random.default_rng(11)
    n, per = 40, 60
    i = np.repeat(np.arange(n), per)
    y = rng.normal(size=n * per) + np.repeat(rng.normal(size=n), per)
    second = np.where(i < 6, y + rng.normal(0, 0.5, n * per), np.nan)
    rows = dict(i=i, rank=np.tile(np.arange(per), n), y=y, p_ewm=y + rng.normal(size=n * per),
                p_ss=y + rng.normal(size=n * per), second=second, is_fit=np.tile(np.arange(per) < 36, n),
                is_sc=np.tile(np.arange(per) >= 36, n), n=n,
                info={"n5_ewm_lambda": 0.3, **{"n5_ss_" + k: 0.0 for k in ss.PARAM_NAMES}})
    out = ee.run_n5(None, None, n_boot=50, rows=rows, log=QUIET)
    p = out["predictors"]
    small = p["n_people"] < 10
    assert small.sum() == 3 and p.loc[small, ee.N5_STATS].isna().all().all() and p.loc[small, "blank"].all()
    assert p.loc[~small, ee.N5_STATS].notna().all().all()
    d = out["differences"]
    pair_rows = d["n_people"] < 10
    assert pair_rows.sum() == len(d) - 1 and d.loc[pair_rows, ee.DIFF_STATS].isna().all().all()
    assert out["verdict"]["verdict"] == ee.NOT_SETTLED
    ee.check_aggregate(p, ee.N5_STATS)
    ee.check_aggregate(d, ee.DIFF_STATS)


# ------------------------------------------------------ outputs and the CLI
def test_outputs_hold_no_id_and_blank_small_cells(tmp_path):
    """(d) Few people stay long: long gaps rest on fewer than 10 people.
    Their statistics are blank, and no written file holds an identifier."""
    t = ee.simulate_tables(seed=12, n_per_cohort=34, p_complete=0.05, scenario="reading")
    pw = t["person_week"]
    out = ee.run_pipeline(pw, t["person_day"], t["phq4_answers"], n_boot=40, log=QUIET)
    cu, ag = out["n4"]["curves"], out["n4"]["ages"]
    small = cu["n_people"] < ee.MIN_PEOPLE
    assert small.sum() > 100 and (~small).sum() > 100
    assert cu.loc[small, ee.N4_STATS].isna().all().all() and cu.loc[small, "blank"].all()
    assert cu.loc[~cu["blank"], ["slope", "slope_lo", "slope_hi"]].notna().all().all()
    assert (ag["last_gap_evaluated"] < 156).any()
    files = ee.write_outputs(out, str(tmp_path), {"n_boot": 40, "seed": ee.SEED})
    uids = set(pw["uid"]) | set(t["person_day"]["uid"]) | set(t["phq4_answers"]["uid"])
    names = {os.path.relpath(f, tmp_path) for f in files}
    assert names == {"N4_expiry/slope_by_gap.csv", "N4_expiry/expiry_ages.csv", "N4_expiry/n4_verdict.md",
                     "N5_headroom/predictors.csv", "N5_headroom/differences.csv", "N5_headroom/n5_verdict.md",
                     "run_info.csv", "N4_expiry/run_info.csv", "N5_headroom/run_info.csv"}
    for f in files:
        text = open(f).read()
        assert not any(u in text for u in uids)
        if f.endswith(".csv") and not f.endswith("run_info.csv"):
            tab = pd.read_csv(f)
            assert "n_people" in tab.columns
            assert not any(c.lower() in ("uid", "user_id", "pid", "id") for c in tab.columns)
            stats = [c for c in tab.columns if c in ee.N4_STATS + ee.AGE_STATS + ee.N5_STATS + ee.DIFF_STATS]
            assert len(stats) >= 3
            assert tab.loc[tab["n_people"] < 10, stats].isna().all().all()
            lo_cols = [c for c in tab.columns if c.endswith("_lo") or c == "lo" or c == "expiry_lo"]
            assert lo_cols, "every table carries an interval"


def test_check_aggregate_refuses_ids_and_small_cells():
    good = pd.DataFrame({"series": ["a", "b"], "slope": [0.4, np.nan], "n_people": [12, 4]})
    ee.check_aggregate(good, ["slope"])
    with pytest.raises(ValueError):
        ee.check_aggregate(good.assign(uid=["x", "y"]), ["slope"])
    with pytest.raises(ValueError):
        ee.check_aggregate(good.assign(slope=[0.4, 0.2]), ["slope"])
    with pytest.raises(ValueError):
        ee.check_aggregate(good.drop(columns="n_people"), ["slope"])
    with pytest.raises(ValueError):
        ee.check_aggregate(good.assign(series=["0123456789abcdef0123456789abcdef", "b"]), ["slope"])


def test_simulated_tables_have_the_real_layout(sims, tmp_path):
    t = sims["reading"]
    pw, pday, ans = t["person_week"], t["person_day"], t["phq4_answers"]
    assert list(pw.columns) == ee.REAL_PW_COLUMNS and len(ee.REAL_PW_COLUMNS) == 62
    assert list(pday.columns) == ee.REAL_PD_COLUMNS and len(ee.REAL_PD_COLUMNS) == 17
    assert list(ans.columns) == ee.REAL_ANS_COLUMNS and len(ee.REAL_ANS_COLUMNS) == 12
    assert set(ee.PW_COLS) <= set(pw.columns) and set(ee.PD_COLS) <= set(pday.columns)
    dt = pw.dtypes.astype(str)
    assert dt["phq4_total_first"] == "Int8" and dt["is_ios"] == "Int8" and dt["week_of_term"] == "Int16"
    assert dt["week_start"] == "datetime64[ns]" and dt["term"] == "object" and dt["cohort"] == "int16"
    assert dt["n_days_loc_visit_num_ep_0"] == "int8" and dt["flag_week_ge4_sensing_days"] == "bool"
    assert pw["phq4_total_first"].isna().any() and pw["is_ios"].isna().any()
    assert not pw.duplicated(["uid", "week_start"]).any() and not ans.duplicated(["uid", "date"]).any()
    assert (pw["week_start"].dt.dayofweek == 0).all()
    assert pw["post_commencement"].any() and set(pw["platform_group"]) == {"ios_only", "android_only", "switcher"}
    assert (pday["loc_dist_ep_0"] > mc.DIST_CAP_M).any()
    # the loader path: parquet files read back with the registered modules' column lists
    ee.write_simulated(str(tmp_path), t)
    pw2, pday2, ans2 = ee.load_tables(str(tmp_path))
    assert list(pw2.columns) == ee.PW_COLS and str(pw2["phq4_total_first"].dtype) == "Int8"
    assert str(pw2["is_ios"].dtype) == "Int8" and str(pw2["week_start"].dtype).startswith("datetime64")
    assert list(pday2.columns) == ee.PD_COLS and list(ans2.columns) == ee.ANS_COLS
    frame = mc.build_frame(pw2, mc.weekly_distance(pday2))
    assert set(mc.SERIES) <= set(frame.columns) and frame["phq4"].notna().sum() == (
        pw["phq4_total_first"].notna() & ~pw["post_commencement"]).sum()


def test_entry_point_simulate_runs_end_to_end(tmp_path):
    """(e) python -m pnstudy.explore_expiry --simulate --out <folder>."""
    out = tmp_path / "out"
    rc = ee.main(["--simulate", "--out", str(out), "--n-boot", "60", "--sim-people", "40", "--sim-seed", "4"])
    assert rc == 0
    for rel in ("N4_expiry/slope_by_gap.csv", "N4_expiry/expiry_ages.csv", "N4_expiry/n4_verdict.md",
                "N5_headroom/predictors.csv", "N5_headroom/differences.csv", "N5_headroom/n5_verdict.md",
                "run_info.csv", "N4_expiry/run_info.csv", "N5_headroom/run_info.csv"):
        assert (out / rel).exists(), rel
    assert sorted(p.name for p in out.iterdir()) == ["N4_expiry", "N5_headroom", "run_info.csv"]
    info = pd.read_csv(out / "run_info.csv").set_index("key")["value"]
    for k in ("started_utc", "finished_utc", "module_sha256", "n_boot", "seed", "sha256_person_week.parquet",
              "sha256_person_day.parquet", "sha256_phq4_answers.parquet", "sha256_calendar_terms.csv"):
        assert k in info.index
    assert info["seed"] == "20261122" and info["n_boot"] == "60" and len(info["module_sha256"]) == 64
    assert info["module_sha256"] == ee.sha256_file(ee.__file__)
    assert "SIMULATED" in info["data"]
    for rel, key in (("N4_expiry/n4_verdict.md", "n4_verdict"), ("N5_headroom/n5_verdict.md", "n5_verdict")):
        text = (out / rel).read_text()
        assert info[key] in (ee.SUPPORTS, ee.AGAINST, ee.NOT_SETTLED)
        assert f"**Verdict: {info[key]}.**" in text and "Deciding numbers" in text and "SIMULATED" in text
    ages = pd.read_csv(out / "N4_expiry/expiry_ages.csv")
    assert set(ages["baseline_weeks"]) == {1, 4, 8, 13} and set(ages["calendar"]) == {"removed_B14", "kept"}


def test_entry_point_refuses_tables_that_are_not_the_registered_build(sims, tmp_path):
    d = tmp_path / "derived"
    ee.write_simulated(str(d), sims["reading"])
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        ee.main(["--derived", str(d), "--out", str(out), "--n-boot", "20"])
    assert "REFUSED" in str(exc.value)
    assert not (out / "run_info.csv").exists() and not (out / "N4_expiry").exists()
    with pytest.raises(SystemExit):
        ee.main(["--out", str(out)])                       # neither --derived nor --simulate
    with pytest.raises(SystemExit):
        ee.main(["--derived", str(d), "--simulate", "--out", str(out)])
    assert len(ee.REGISTERED_SHA256) == 3 and all(len(v) == 64 for v in ee.REGISTERED_SHA256.values())
