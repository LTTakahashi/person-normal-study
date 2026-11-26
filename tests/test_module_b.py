"""Tests for pnstudy.module_b on simulated data only."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from pnstudy import module_b as mb
from pnstudy import retest, sim

W = sim.four_worlds()


def simulate_inputs(world, seed=0, n_people=200, n_weeks=200, floor=True, p_second=0.25):
    """Simulated person-week and answer frames with the columns module_b reads."""
    rng = np.random.default_rng(seed)
    long = sim.simulate_design(world, rng, n_people=n_people, n_weeks=n_weeks, floor=floor)
    ws = pd.Timestamp("2017-09-04") + pd.to_timedelta(long["week"] * 7, unit="D")
    pw = pd.DataFrame({"uid": long["uid"], "week_start": ws,
                       "cohort": np.where(long["cohort"] == 0, 2017, 2018),
                       "phq4_total_first": long["value"].round().astype("Int8")})
    pw["cohort_fit"] = "fall_window"
    pw["period"] = np.where(ws < pd.Timestamp("2020-03-16"), "pre_remote",
                            np.where(ws < pd.Timestamp("2021-09-13"), "remote", "post_return"))
    comm = pw["cohort"].map(mb.COMMENCEMENT)
    pw["post_commencement"] = pw["week_start"] > comm
    pw["flag_person_ge52_answered_weeks"] = pw.groupby("uid")["week_start"].transform("size") >= 52
    pw["flag_week_ge4_sensing_days"] = True
    a1 = pd.DataFrame({"uid": pw["uid"], "week_start": pw["week_start"],
                       "date": pw["week_start"] + pd.Timedelta(days=1),
                       "phq4_total": pw["phq4_total_first"].astype(float)})
    m = rng.random(len(a1)) < p_second
    a2 = a1[m].copy()
    a2["date"] = a2["date"] + pd.to_timedelta(rng.integers(0, 5, m.sum()), unit="D")
    a2["phq4_total"] = np.clip(a2["phq4_total"] + np.rint(rng.normal(0, 1, m.sum())), 0, 12)
    ans = pd.concat([a1, a2]).sort_values(["uid", "date"], kind="stable").reset_index(drop=True)
    return pw, ans


# ---------------------------------------------------------------- preparation
def test_week_index():
    ws = pd.to_datetime(["2017-01-02", "2017-09-04", "2020-03-16"])
    assert list(mb.week_index(ws)) == [0, 35, 167]
    with pytest.raises(ValueError):
        mb.week_index(pd.to_datetime(["2017-01-03"]))


def _pw_small():
    rows = []
    for u, coh, n, flag in [("a", 2017, 3, True), ("b", 2018, 2, False)]:
        for i in range(n):
            rows.append(dict(uid=u, cohort=coh, week_start=pd.Timestamp("2021-05-31") + pd.Timedelta(weeks=i),
                             phq4_total_first=i, flag_person_ge52_answered_weeks=flag,
                             period="remote", cohort_fit="fall_window",
                             flag_week_ge4_sensing_days=True))
    pw = pd.DataFrame(rows)
    pw["post_commencement"] = pw["week_start"] > pw["cohort"].map(mb.COMMENCEMENT)
    return pw


def test_prepare_long_filters():
    pw = _pw_small()
    main = mb.prepare_long(pw)
    # person a: weeks 31 May, 7 Jun (kept), 14 Jun 2021 (post-commencement, dropped)
    assert set(main["uid"]) == {"a"} and len(main) == 2
    allp = mb.prepare_long(pw, main_only=False, drop_post_commencement=False)
    assert len(allp) == 5
    assert set(mb.prepare_long(pw, main_only=False, people=["b"])["uid"]) == {"b"}


def test_completers_window():
    pw = pd.DataFrame(dict(
        uid=["in_last", "in_first", "too_early", "after", "invalid", "c18"],
        cohort=[2017, 2017, 2017, 2017, 2017, 2018],
        week_start=pd.to_datetime(["2021-06-07", "2021-04-05", "2021-03-29", "2021-06-14",
                                   "2021-05-03", "2022-06-06"]),
        flag_week_ge4_sensing_days=[True, True, True, True, False, True]))
    assert mb.completers(pw) == {"in_last", "in_first", "c18"}


def test_first_year():
    long = pd.DataFrame(dict(uid=["a"] * 4 + ["b"] * 2, week=[10, 20, 61, 62, 0, 52], value=0.0))
    fy = mb.first_year(long)
    assert sorted(fy.loc[fy.uid == "a", "week"]) == [10, 20, 61]
    assert sorted(fy.loc[fy.uid == "b", "week"]) == [0]


# ------------------------------------------------------------- model-free curve
@pytest.fixture(scope="module")
def drift_long():
    return sim.simulate_design(W["One-year drift"], np.random.default_rng(21))


def test_retest_curve_anchors_and_joint_difference(drift_long):
    ret = mb.retest_curve(drift_long, gaps=(1, 2, 13), n_boot=300, seed=4)
    ref = retest.retest_by_gap(drift_long, gaps=mb._anchor_gaps())
    assert np.allclose(ret["anchors"]["r_pearson"], ref["r_pearson"])
    assert list(ret["anchors"]["n_pairs"]) == list(ref["n_pairs"])
    assert ret["anchors"].loc[0, "r_pearson"] == pytest.approx(ret["curve"].loc[0, "r_pearson"])
    P = ret["draws"]["pearson"]
    d = P[:, 3 + 1] - P[:, 3 + 3]
    assert ret["diff"]["lo"] == pytest.approx(np.quantile(d, 0.025))
    assert ret["diff"]["estimate"] == pytest.approx(ref["r_pearson"][1] - ref["r_pearson"][3])
    # the curve recovers the world (continuous scores): bias well inside 0.05
    truth = [np.mean(W["One-year drift"].r(np.arange(lo, hi + 1))) for lo, hi in mb.ANCHORS.values()]
    assert np.max(np.abs(ret["anchors"]["r_pearson"] - truth)) < 0.06
    assert ret["diff"]["lo"] > 0.05      # this world keeps falling after one term


def test_flat_world_meets_wrong_rule():
    w = W["Fixed baseline"]
    long = sim.simulate_design(w, np.random.default_rng(3), n_people=400)
    ret = mb.retest_curve(long, gaps=(1,), n_boot=300, seed=1)
    assert abs(ret["diff"]["estimate"]) < 0.03
    assert ret["diff"]["lo"] < 0 < ret["diff"]["hi"]
    v = mb.q2_verdict(ret["diff"], dict(zip(ret["anchors"]["anchor"], ret["anchors"]["r_pearson"])),
                      dict(half_life=np.nan, share_slow=0.0, p_slow=1.0))
    assert v["verdict"] in {"failed", "undetermined"}


# ---------------------------------------------------------------- same week
def test_same_week_pairs_order_and_exclusion():
    ans = pd.DataFrame(dict(
        uid=["a", "a", "a", "a", "b", "b", "c"],
        date=pd.to_datetime(["2020-01-08", "2020-01-06", "2020-01-08", "2020-01-14",
                             "2020-01-06", "2020-01-07", "2020-01-06"]),
        week_start=pd.to_datetime(["2020-01-06"] * 3 + ["2020-01-13"] + ["2020-01-06"] * 3),
        phq4_total=[5, 1, 7, 2, 3, 4, 9]))
    pr = mb.same_week_pairs(ans)
    a = pr[pr.uid == "a"].iloc[0]
    assert (a["x"], a["y"], a["days_apart"]) == (1, 5, 2)    # 6 Jan first, then 8 Jan (row order)
    assert len(pr) == 2 and set(pr.uid) == {"a", "b"}
    ex = pd.DataFrame(dict(uid=["b"], week_start=pd.to_datetime(["2020-01-06"])))
    assert set(mb.same_week_pairs(ans, exclude_weeks=ex).uid) == {"a"}
    assert set(mb.same_week_pairs(ans, people=["b", "c"]).uid) == {"b"}


def test_same_week_ceiling_matches_numpy():
    rng = np.random.default_rng(0)
    n = 500
    x = rng.normal(size=n); y = 0.8 * x + 0.6 * rng.normal(size=n)
    pairs = pd.DataFrame(dict(uid=np.repeat(np.arange(50), 10), x=x, y=y, days_apart=rng.integers(0, 4, n)))
    row = mb.same_week_ceiling(pairs, "t", n_boot=200, seed=1)
    assert row["r_pearson"] == pytest.approx(np.corrcoef(x, y)[0, 1])
    assert row["r_spearman"] == pytest.approx(stats.spearmanr(x, y)[0])
    assert row["r_pearson_lo"] < row["r_pearson"] < row["r_pearson_hi"]
    assert row["n_people"] == 50 and row["n_pairs"] == n


# ---------------------------------------------------------------- ordinal
def test_bvn_cdf_against_scipy():
    rng = np.random.default_rng(2)
    for rho in (-0.6, 0.0, 0.4, 0.85, 0.98):
        for h, k in rng.normal(size=(4, 2)) * 1.5:
            ref = stats.multivariate_normal([0, 0], [[1, rho], [rho, 1]]).cdf([h, k])
            assert mb.bvn_cdf(h, k, rho) == pytest.approx(ref, abs=2e-6)
    assert mb.bvn_cdf(9.0, 9.0, 0.5) == pytest.approx(1.0)


@pytest.mark.parametrize("rho", [0.3, 0.6, 0.85])
def test_polychoric_recovers_latent_correlation_under_floor(rho):
    rng = np.random.default_rng(int(rho * 100))
    tr = sim.PHQ4Transform.from_shares()
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=20000)
    x, y = tr(z[:, 0]).astype(int), tr(z[:, 1]).astype(int)
    T = np.zeros((13, 13)); np.add.at(T, (x, y), 1)
    assert mb.polychoric(T) == pytest.approx(rho, abs=0.02)
    assert np.corrcoef(x, y)[0, 1] < rho - 0.015          # Pearson is pulled down by the floor


def test_polychoric_curve_on_floored_study_beats_pearson():
    """The registered ordinal treatment, chosen on simulated floored data:
    the polychoric anchors recover the latent retest; Pearson reads low."""
    biases_poly, biases_pear = [], []
    for name in ("Half-year season", "No fixed baseline"):
        w = W[name]
        truth = np.array([np.mean(w.r(np.arange(lo, hi + 1))) for lo, hi in mb.ANCHORS.values()])
        for rep in range(3):
            long = sim.simulate_design(w, np.random.default_rng(500 + rep), floor=True)
            pc = mb.polychoric_curve(long, gaps=mb._anchor_gaps())["curve"]["r_polychoric"].to_numpy()
            pe = retest.retest_by_gap(long, gaps=mb._anchor_gaps())["r_pearson"].to_numpy()
            biases_poly.append(pc - truth); biases_pear.append(pe - truth)
    bp, be = np.mean(biases_poly, 0), np.mean(biases_pear, 0)
    assert np.all(np.abs(bp) < 0.025)
    assert np.all(be < -0.015)


def test_polychoric_bootstrap_shapes_and_joint_draws():
    long = sim.simulate_design(W["One-year drift"], np.random.default_rng(8), n_people=120, floor=True)
    pc = mb.polychoric_curve(long, gaps=(1, 5), boot_gaps=[(1, 1), (12, 14)], n_boot=40, seed=2)
    assert pc["draws"].shape == (40, 2)
    b = pc["boot"]
    assert (b["lo"] <= b["r_polychoric"]).all() and (b["r_polychoric"] <= b["hi"]).all()
    assert pc["boot"].loc[0, "r_polychoric"] == pytest.approx(pc["curve"].loc[0, "r_polychoric"])
    with pytest.raises(ValueError):
        bad = long.copy(); bad["value"] = bad["value"] + 0.5
        mb.polychoric_curve(bad, gaps=(1,))


# ---------------------------------------------------------------- state space
@pytest.fixture(scope="module")
def drift_fit(drift_long):
    return mb.fit_model(drift_long, by="cohort", n_draws=300, seed=1)


def test_fit_model_recovers_world_with_cohort_week_removal(drift_fit):
    w = W["One-year drift"]
    s = drift_fit["summary"].set_index("quantity")
    for nm, (lo, hi) in mb.ANCHORS.items():
        assert s.loc[f"r_model_{nm}", "estimate"] == pytest.approx(np.mean(w.r(np.arange(lo, hi + 1))), abs=0.05)
    assert 20 < s.loc["half_life", "estimate"] < 150
    assert s.loc["share_slow", "lo"] <= s.loc["share_slow", "estimate"] <= s.loc["share_slow", "hi"]
    assert drift_fit["fits"]["p_slow"] < 0.05
    assert len(drift_fit["nested"]) == 3


def test_memory_weights_add_up(drift_fit):
    m = drift_fit["memory"].set_index("quantity")["estimate"]
    stretches = [f"w_lags_{lo}_{hi}" for lo, hi in mb.MW_STRETCHES]
    assert m[stretches].sum() + m["weight_on_population_mean"] == pytest.approx(1.0, abs=1e-8)
    assert 0 <= m["share_of_weight_over_52_weeks"] <= 1
    # fixed-baseline world: the plan's 0.31 for 156 weeks of history (pdf_check reading 5)
    wf = W["Fixed baseline"]
    p = dict(var_u=wf.var_u, var_a=wf.var_a, var_s=wf.var_s, var_e=wf.var_e, phi_a=0.5, phi_s=wf.phi_s)
    assert mb.memory_summary(p)["share_of_weight_over_52_weeks"] == pytest.approx(0.3068, abs=0.002)


# ---------------------------------------------------------------- verdict
def test_q2_verdict_rules():
    good_anc = dict(one_week=0.70, one_term=0.52, one_year=0.45, three_years=0.35)
    slow = dict(half_life=52.0, share_slow=0.2, p_slow=1e-5)
    v = mb.q2_verdict(dict(estimate=0.17, lo=0.10, hi=0.24), good_anc, slow)
    assert v["verdict"] == "held" and len(v["checks"]) == 8
    v = mb.q2_verdict(dict(estimate=0.0, lo=-0.04, hi=0.045), good_anc, slow)
    assert v["verdict"] == "failed" and v["wrong_rule_met"]
    v = mb.q2_verdict(dict(estimate=0.17, lo=0.10, hi=0.24), dict(good_anc, one_term=0.551), slow)
    assert v["verdict"] == "undetermined"
    v = mb.q2_verdict(dict(estimate=0.17, lo=0.10, hi=0.24), good_anc, dict(slow, p_slow=0.2))
    assert v["verdict"] == "undetermined"
    v = mb.q2_verdict(dict(estimate=0.04, lo=-0.02, hi=0.09), good_anc, slow)
    assert v["verdict"] == "undetermined"
    assert [c[1] for c in mb.q2_verdict(dict(estimate=0.17, lo=0.10, hi=0.24),
                                        dict(good_anc, one_year=0.40, three_years=0.42),
                                        dict(slow, half_life=26.0, share_slow=0.15))["checks"]] == [True] * 8


def test_group_difference_same_world():
    w = W["Half-year season"]
    a = sim.simulate_design(w, np.random.default_rng(1), n_people=100, n_weeks=52)
    b = sim.simulate_design(w, np.random.default_rng(2), n_people=100, n_weeks=52)
    b["uid"] = "z" + b["uid"]
    gd = mb.group_difference(a, b, [1, (12, 14)], n_boot=200, seed=3)
    assert np.allclose(gd["diff"], gd["r_a"] - gd["r_b"])
    assert ((gd["diff_lo"] < 0.12) & (gd["diff_hi"] > -0.12)).all()


# ---------------------------------------------------------------- end to end
def test_run_module_b_end_to_end_on_simulated_inputs(tmp_path):
    pw, ans = simulate_inputs(W["One-year drift"], seed=3)
    out = mb.run_module_b(pw, ans, n_boot=60, n_draws=60, log=lambda m: None)
    assert out["verdict"]["verdict"] in {"held", "failed", "undetermined"}
    assert out["counts"]["n_main"] == pw.loc[pw.flag_person_ge52_answered_weeks, "uid"].nunique()
    tabs = mb.output_tables(out)
    assert set(tabs) == {"retest_by_gap.csv", "anchors.csv", "statespace_fit.csv", "nested_tests.csv",
                         "memory_weights.csv", "same_week_ceiling.csv", "robustness.csv"}
    runs = set(tabs["robustness.csv"]["run"])
    for r in ["main", "ordinal (polychoric)", "completers (B5)", "cohort 2017 (B6)", "cohort 2018 (B6)",
              "pre-remote weeks only (B9)", "stayers (B5) vs leavers, first-year pairs (all B4)"]:
        assert r in runs
    uids = set(pw["uid"])
    for name, t in tabs.items():
        assert "uid" not in t.columns
        t.to_csv(tmp_path / name, index=False)
        text = (tmp_path / name).read_text()
        assert not any(u in text.split(",") for u in list(uids)[:50])
    assert tabs["retest_by_gap.csv"]["n_pairs"].min() >= 0 and len(tabs["retest_by_gap.csv"]) == 156
    md = mb.verdict_markdown(out)
    assert "Verdict:" in md and "Known biases" in md


def test_output_labels_report_the_draw_counts_used():
    """Interval labels follow n_boot / n_draws (review finding 192021d1)."""
    pw, ans = simulate_inputs(W["Half-year season"], seed=7)
    out = mb.run_module_b(pw, ans, n_boot=100, n_draws=80, log=lambda m: None)
    assert (out["n_boot"], out["n_draws"]) == (100, 80)
    tabs = mb.output_tables(out)
    sf = tabs["statespace_fit.csv"]
    assert set(sf.loc[~sf["quantity"].str.startswith("param_"), "interval"]) == {
        "person-clustered sandwich, 80 normal draws"}
    assert tabs["memory_weights.csv"]["definition"].str.contains("intervals from 80 sandwich draws").all()
    md = mb.verdict_markdown(out)
    assert "100-draw person bootstrap" in md
    assert "2,000" not in md and "2,000" not in sf.to_csv() and "2,000" not in tabs["memory_weights.csv"].to_csv()
