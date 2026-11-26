"""Tests for Module F (Q6, label budget).  Simulated data only."""
import numpy as np
import pandas as pd
import pytest

from pnstudy import module_f as mf
from pnstudy import forward
from pnstudy.sim import four_worlds


def _toy_answers(n_people=6, n_weeks=60, seed=0, p_missing=0.3):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_people):
        wk = np.flatnonzero(rng.random(n_weeks) >= p_missing)
        v = rng.integers(0, 9, len(wk)).astype(float)
        rows.append(pd.DataFrame({"uid": f"p{i}", "week": wk + 100, "value": v}))
    a = pd.concat(rows, ignore_index=True)
    a["y"] = (a["value"] >= 3).astype(np.int8)
    return a


def test_best_threshold_matches_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(20):
        s = rng.integers(0, 8, 200).astype(float) + rng.random(200) * (rng.random() < 0.5)
        y = rng.random(200) < 0.4
        t, ba = mf.best_threshold(s, y)
        cands = np.r_[np.unique(s), np.inf]
        bas = np.array([mf._ba(s >= c, y) for c in cands])
        assert ba == pytest.approx(bas.max(), abs=1e-12)
        assert t == cands[np.flatnonzero(np.isclose(bas, bas.max(), atol=1e-12))[0]]


def test_ewm_levels_match_forward_ewm():
    a = _toy_answers()
    pan = mf.build_panel(a)
    L = mf.ewm_levels(pan.value, mf.LAMBDAS)
    P = forward.ewm_predict(a, mf.LAMBDAS)           # prediction = level BEFORE each answer
    for i, (u, g) in enumerate(a.sort_values(["uid", "week"]).groupby("uid", sort=True)):
        pred = P.loc[g.index].to_numpy()
        np.testing.assert_allclose(L[i, :len(g) - 1], pred[1:], atol=1e-12)


def test_prediction_uses_only_retained_answers_strictly_before_target():
    a = _toy_answers(seed=3)
    pan = mf.build_panel(a)
    k, p = 4, 2
    res = mf.run_schedule(pan, k, p, sensing=False, return_predictions=True)
    lam = res["info"]["lam"]
    for j in range(0, len(res["ii"]), 7):
        i, r = res["ii"][j], res["rr"][j]
        kept = [m for m in range(r) if m % k == p]       # retained ranks before r
        assert kept, "every returned target has an earlier retained answer"
        lev = pan.value[i, kept[0]]
        for m in kept[1:]:
            lev = lev + lam * (pan.value[i, m] - lev)
        assert res["level"][j] == pytest.approx(lev, abs=1e-12)


def test_forward_only_future_values_do_not_change_scored_predictions():
    """Altering answers at or after a target's rank leaves its level unchanged."""
    a = _toy_answers(seed=4)
    pan = mf.build_panel(a)
    res1 = mf.run_schedule(pan, 2, 1, sensing=False, return_predictions=True)
    lam = res1["info"]["lam"]
    pan2 = mf.build_panel(a)
    cut = 25
    pan2.value[:, cut:] = np.where(np.isfinite(pan2.value[:, cut:]), 99.0, np.nan)
    L1 = mf.ewm_levels(pan.value[:, 1::2], [lam])[..., 0]
    L2 = mf.ewm_levels(pan2.value[:, 1::2], [lam])[..., 0]
    sel = res1["rr"] <= cut                              # targets at rank <= cut use ranks < cut
    mm = (res1["rr"][sel] - 2) // 2
    np.testing.assert_allclose(L1[res1["ii"][sel], mm], L2[res1["ii"][sel], mm])
    np.testing.assert_allclose(res1["level"][sel], L1[res1["ii"][sel], mm])


def test_scored_set_identical_across_k_offsets_and_methods():
    rng = np.random.default_rng(5)
    ans, feat = mf.simulate_budget_study(four_worlds()["One-year drift"], rng, 40, 120,
                                         p_missing=0.25, floor=True, signal=1.0)
    pan = mf.build_panel(ans, feat)
    counts, info = mf.run_budget(pan, ks=(1, 4, 13), score_ks=mf.KS)
    rows = {(r.k, r.offset): r.n_scored_rows for r in info.itertuples()}
    assert len(set(rows.values())) == 1
    for k in (1, 4, 13):
        per = counts[k].sum(axis=3)                      # (n, k, 2) rows per person
        assert np.all(per == per[:, :1, :1])


def test_summarize_point_is_pooled_ba_and_draws_are_joint():
    rng = np.random.default_rng(6)
    ans, feat = mf.simulate_budget_study(four_worlds()["Half-year season"], rng, 50, 110,
                                         floor=True, signal=0.5)
    pan = mf.build_panel(ans, feat)
    counts, _ = mf.run_budget(pan, ks=(1, 4), score_ks=mf.KS)
    s = mf.summarize(counts, n_boot=200, seed=1)
    for k in (1, 4):
        direct = np.mean([mf.ba_counts(counts[k][:, p, 0].sum(axis=0)) for p in range(k)])
        assert s["est"][(k, 0)] == pytest.approx(direct)
        assert s["draws"][(k, 0)].shape == (200,)
    d = mf.derived(s).set_index(["quantity", "k"])
    assert d.loc[("loss_vs_weekly", 4), "estimate"] == pytest.approx(s["est"][(1, 0)] - s["est"][(4, 0)])
    assert d.loc[("loss_vs_weekly", 4), "n_people"] == 50


def test_no_sensing_curve_reproduces_plan_simulated_numbers():
    df = mf.sim_plan_check()
    assert len(df) == 6
    assert df["within_tol"].all(), df.to_string()


def test_noise_sensing_recovers_little_and_signal_sensing_recovers_most():
    W = four_worlds()["One-year drift"]
    out = {}
    for sig in (0.0, 1.5):
        rng = np.random.default_rng(11)
        ans, feat = mf.simulate_budget_study(W, rng, 150, 160, p_missing=0.25, floor=True,
                                             signal=sig, p_feature_missing=0.1)
        counts, _ = mf.run_budget(mf.build_panel(ans, feat), ks=(1, 4, 13), score_ks=mf.KS)
        d = mf.derived(mf.summarize(counts, n_boot=300))
        out[sig] = mf.q6_verdict(d)
    assert out[0.0]["recovery13"]["estimate"] < 0.25
    assert out[1.5]["recovery13"]["estimate"] > 0.5
    assert out[1.5]["verdict"] == "failed"


def _der(l4, l13, l13_lo, l13_hi, rec):
    return pd.DataFrame([
        dict(quantity="loss_vs_weekly", k=4, estimate=l4, lo=l4 - .01, hi=l4 + .01, n_people=100),
        dict(quantity="loss_vs_weekly", k=13, estimate=l13, lo=l13_lo, hi=l13_hi, n_people=100),
        dict(quantity="recovery", k=13, estimate=rec, lo=rec - .1, hi=rec + .1, n_people=100)])


def test_q6_verdict_rules():
    assert mf.q6_verdict(_der(0.025, 0.045, 0.03, 0.06, 0.1))["verdict"] == "held"
    assert mf.q6_verdict(_der(0.025, 0.045, 0.03, 0.06, 0.6))["verdict"] == "failed"
    assert mf.q6_verdict(_der(0.025, 0.045, -0.01, 0.09, 0.1))["verdict"] == "undetermined"
    assert mf.q6_verdict(_der(-0.02, -0.03, -0.05, -0.01, 0.1))["verdict"] == "undetermined"
    v = mf.q6_verdict(_der(0.01, 0.045, 0.03, 0.06, 0.1))
    assert v["verdict"] == "undetermined" and "loss4" in v["reason"]
    v = mf.q6_verdict(_der(0.025, 0.045, 0.03, 0.06, 0.3))   # between a quarter and a half
    assert v["verdict"] == "undetermined"
    assert mf.q6_verdict(_der(0.02, 0.06, 0.04, 0.08, 0.0))["verdict"] == "held"   # closed ranges


def test_weekly_features_b12_b13():
    ws = pd.Timestamp("2018-01-01")
    pw = pd.DataFrame({
        "uid": ["a", "a", "b"], "week_start": [ws, ws + pd.Timedelta(weeks=1), ws],
        "cohort": [2017, 2017, 2017], "post_commencement": [False, False, True],
        "flag_week_ge4_sensing_days": [True, False, True],
        "sleep_duration_mean": [7.0, 6.0, 5.0], "unlock_duration_ep_0_mean": [1.0, 1.0, 1.0],
        "unlock_num_ep_0_mean": [2.0, 2.0, 2.0], "act_still_ep_0_mean": [3.0, 3.0, 3.0],
        "loc_visit_num_ep_0_mean": [4.0, 4.0, 4.0], "n_days_loc_visit_num_ep_0": [3, 7, 7]})
    days = pd.date_range(ws, periods=7)
    dist = [10.0, 100.0, 1000.0, 5e7, 0.0, np.nan, 10.0]  # one day above the cap
    pday = pd.DataFrame({"uid": "a", "week_start": ws, "day": days, "loc_dist_ep_0": dist})
    f = mf.weekly_features(pw, pday)
    assert len(f) == 2                                   # post-commencement week dropped
    r0 = f.iloc[0]
    assert r0["sleep_duration"] == 7.0 and np.isnan(f.iloc[1]["sleep_duration"])
    assert np.isnan(r0["loc_visit_num_ep_0"]) and f.iloc[1]["loc_visit_num_ep_0"] == 4.0
    ok = np.log1p([10.0, 100.0, 1000.0, 0.0, 10.0])
    assert r0["loc_dist_ep_0"] == pytest.approx(ok.mean())
    fm = mf.weekly_features(pw, pday, "median")
    assert fm.iloc[0]["loc_dist_ep_0"] == pytest.approx(np.median(ok))
    pday2 = pday.copy()
    pday2.loc[:3, "loc_dist_ep_0"] = np.nan              # only 2 valid days left
    assert np.isnan(mf.weekly_features(pw, pday2).iloc[0]["loc_dist_ep_0"])


def test_remove_shared_calendar_needs_20_others():
    rng = np.random.default_rng(2)
    n = 25
    f = pd.DataFrame({"uid": [f"u{i}" for i in range(n)], "week": 5, "cohort": 2017})
    for c in mf.FEATURES:
        f[c] = rng.random(n)
    f.loc[:6, "sleep_duration"] = np.nan                 # 18 valid -> 17 others
    out = mf.remove_shared_calendar(f)
    assert out["sleep_duration"].isna().all()
    v = f["unlock_num_ep_0"].to_numpy()
    expect = v - (v.sum() - v) / (n - 1)
    np.testing.assert_allclose(out["unlock_num_ep_0"].to_numpy(), expect)


def test_build_panel_rejects_two_answers_in_one_week():
    a = pd.DataFrame({"uid": ["x", "x"], "week": [3, 3], "value": [1.0, 2.0]})
    with pytest.raises(ValueError):
        mf.build_panel(a)


def test_prompts_per_year_complete_weekly():
    a = pd.DataFrame({"uid": "x", "week": np.arange(104), "value": 1.0})
    pan = mf.build_panel(a)
    assert mf.prompts_per_year(pan, 1) == pytest.approx(52.0)
    assert mf.prompts_per_year(pan, 4) == pytest.approx(13.0)


def test_window_features_use_correct_weeks():
    a = pd.DataFrame({"uid": "x", "week": [10, 20], "value": [1.0, 5.0]})
    feat = pd.DataFrame({"uid": "x", "week": np.arange(0, 30)})
    for j, c in enumerate(mf.FEATURES):
        feat[c] = np.arange(0, 30, dtype=float) * (j + 1)
    feat.loc[feat.week == 19, "sleep_duration"] = np.nan
    pan = mf.build_panel(a, feat)
    rec = mf.window_mean(pan, np.array([0]), np.array([19]), np.array([20]))
    anc = mf.window_mean(pan, np.array([0]), np.array([7]), np.array([10]))
    assert rec[0, 0] == pytest.approx(20.0)              # week 19 missing for sleep
    assert rec[0, 1] == pytest.approx(19.5 * 2)
    assert anc[0, 0] == pytest.approx(8.5)


def test_real_run_pipeline_on_simulated_tables(tmp_path):
    """End-to-end run_module_f on synthetic person-week / person-day tables
    shaped like the real ones (no real data)."""
    rng = np.random.default_rng(9)
    W = four_worlds()["One-year drift"]
    rows, drows = [], []
    start = pd.Timestamp("2017-09-04")
    for i in range(60):
        coh = 2017 if i % 2 == 0 else 2018
        s0 = start if coh == 2017 else start + pd.Timedelta(weeks=52)
        n_w = 150 if coh == 2017 else 120
        z = mf.simulate_budget_study(W, rng, 1, n_w, floor=True)[0]["value"].to_numpy()
        for t in range(n_w):
            ws = s0 + pd.Timedelta(weeks=t)
            ans = rng.random() > 0.2
            rows.append(dict(uid=f"q{i:03d}", week_start=ws, cohort=coh,
                             period="pre_remote" if ws < pd.Timestamp("2020-03-16") else "remote",
                             post_commencement=False, flag_person_ge52_answered_weeks=True,
                             phq4_total_first=z[t] if ans else np.nan,
                             flag_week_ge4_sensing_days=True,
                             sleep_duration_mean=rng.normal(7), unlock_duration_ep_0_mean=rng.normal(5),
                             unlock_num_ep_0_mean=rng.normal(50), act_still_ep_0_mean=rng.normal(10),
                             loc_visit_num_ep_0_mean=rng.normal(4), n_days_loc_visit_num_ep_0=7))
            for d in range(7):
                drows.append(dict(uid=f"q{i:03d}", week_start=ws, loc_dist_ep_0=rng.lognormal(7)))
    pw = pd.DataFrame(rows)
    pw["phq4_total_first"] = pw["phq4_total_first"].astype("Float64")
    pday = pd.DataFrame(drows)
    out = mf.run_module_f(pw, pday, log=None)
    runs = set(out["derived"]["run"])
    assert {"main", "cohort_2017", "cohort_2018", "pre_remote_weeks",
            "distance_weekly_median_B13", "shared_calendar_removed_B14"} <= runs
    # nobody in this synthetic study reaches commencement, so B5 is skipped, not run on < 10 people
    assert "completers_B5" not in runs
    assert any(s.startswith("completers_B5") for s in out["skipped_runs"])
    lb = mf.label_budget_table(out["derived"], out["fit_info"])
    assert set(lb.loc[lb.run == "main", "k"]) == set(mf.KS)
    assert out["verdict"]["verdict"] in ("held", "failed", "undetermined")
    md = mf.verdict_markdown(out, {"x": 1})
    assert "Q6 verdict" in md
    assert "uid" not in lb.columns and "uid" not in out["fit_info"].columns
