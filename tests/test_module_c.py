"""Tests for pnstudy.module_c on simulated data only (no real data is read)."""
import os

import numpy as np
import pandas as pd
import pytest

from pnstudy import module_c as mc
from pnstudy import sim
from pnstudy.module_b import COMMENCEMENT, WEEK0, week_index

W = sim.four_worlds()
DRIFT = W["One-year drift"]


# ------------------------------------------------------------------ simulator
def _calendar():
    rows = []
    for y in range(2017, 2023):
        for code, md in (("W", "01-05"), ("S", "03-28"), ("X", "06-22"), ("F", "09-12")):
            rows.append(dict(row_type="term", term=f"{y}{code}", classes_begin=f"{y}-{md}"))
    cal = pd.DataFrame(rows)
    cal = cal[(cal["classes_begin"] >= "2017-06-22") & (cal["classes_begin"] <= "2022-06-23")]
    ev = pd.DataFrame([dict(row_type="event", term=np.nan, classes_begin=np.nan)])
    return pd.concat([cal, ev], ignore_index=True)


def _os():
    return pd.DataFrame(dict(
        platform=["iOS"] * 5 + ["Android"] * 6,
        version=["11", "12", "13", "14", "15", "8.1", "9", "10", "11", "12", "12L"],
        release_date=["2017-09-19", "2018-09-17", "2019-09-19", "2020-09-16", "2021-09-20",
                      "2017-12-05", "2018-08-06", "2019-09-03", "2020-09-08", "2021-10-04", "2022-03-07"]))


def simulate_inputs(seed=0, n_per_cohort=100, n_weeks=200, n_android=10, n_switch=0,
                    worlds=None, mu_sd=0.0, android_offset=0.0, p_missing=0.2,
                    jump_sd=0.0, jump_events="term"):
    """Person-week, person-day, calendar and OS frames shaped like the real
    ones.  ``worlds`` maps series -> sim.World (default: one-year drift)."""
    rng = np.random.default_rng(seed)
    worlds = worlds or {}
    cal, rel = _calendar(), _os()
    ev = mc.event_days(cal, rel)
    pws, pds = [], []
    for c, start in ((2017, "2017-09-04"), (2018, "2018-09-03")):
        n = n_per_cohort
        ws = pd.Timestamp(start) + pd.to_timedelta(np.arange(n_weeks) * 7, unit="D")
        wk = week_index(ws)
        grp = np.array(["android_only"] * n_android + ["switcher"] * n_switch +
                       ["ios_only"] * (n - n_android - n_switch))
        ios = np.repeat((grp != "android_only")[:, None], n_weeks, axis=1).astype(float)
        sw = grp == "switcher"
        ios[sw, n_weeks // 2:] = 0.0                       # switchers move to Android
        mixed = np.zeros_like(ios, dtype=bool)
        mixed[sw, n_weeks // 2] = True
        vals = {}
        for s in mc.SERIES:
            w = worlds.get(s, DRIFT)
            y = sim.simulate_panel(w, n, n_weeks, rng)
            if mu_sd:
                y += rng.normal(0, mu_sd, n_weeks)[None, :]
            y += android_offset * (ios == 0)
            if jump_sd:
                # a new person-specific level for every stretch between events
                days = np.sort(ev["term_change"] if jump_events == "term" else ev["march_2020"])
                seg = np.searchsorted(days, 7 * wk, side="right")
                y += rng.normal(0, jump_sd, (n, len(days) + 1))[:, seg]
            y[rng.random(y.shape) < p_missing] = np.nan
            vals[s] = y
        ii, tt = np.meshgrid(np.arange(n), np.arange(n_weeks), indexing="ij")
        ii, tt = ii.ravel(), tt.ravel()
        uid = np.array([f"s{c}{i:03d}" for i in range(n)])
        d = pd.DataFrame({"uid": uid[ii], "week_start": ws[tt], "cohort": c,
                          "platform_group": grp[ii]})
        d["is_ios"] = pd.array(ios[ii, tt].astype(int), dtype="Int8")
        d["is_ios_mixed_week"] = mixed[ii, tt]
        d["post_commencement"] = d["week_start"] > COMMENCEMENT[c]
        d["period"] = np.where(d["week_start"] < pd.Timestamp("2020-03-16"), "pre_remote",
                               np.where(d["week_start"] < pd.Timestamp("2021-09-13"), "remote", "post_return"))
        d["flag_week_ge4_sensing_days"] = True
        d["phq4_total_first"] = vals["phq4"][ii, tt]
        for f in mc.FEATURES:
            if f != "loc_dist_ep_0":
                d[f + "_mean"] = vals[f][ii, tt]
        d["n_days_loc_visit_num_ep_0"] = np.where(np.isfinite(vals["loc_visit_num_ep_0"][ii, tt]), 7, 0)
        pws.append(d)
        # daily distance: 7 days at expm1(8 + latent) so the weekly mean of log1p is exact
        dist = vals["loc_dist_ep_0"][ii, tt]
        rep = np.repeat(np.arange(len(d)), 7)
        pd_ = pd.DataFrame({"uid": d["uid"].to_numpy()[rep], "week_start": d["week_start"].to_numpy()[rep],
                            "loc_dist_ep_0": np.expm1(8.0 + np.clip(dist[rep], -7, 7))})
        pds.append(pd_)
    pw = pd.concat(pws, ignore_index=True)
    cnt = pw.groupby("uid")["phq4_total_first"].transform("count")
    pw["flag_person_ge52_answered_weeks"] = cnt >= 52
    pday = pd.concat(pds, ignore_index=True)
    return pw, pday, cal, rel


# ------------------------------------------------------------- correlations
def test_within_r_single_stratum_is_pearson():
    rng = np.random.default_rng(1)
    x = rng.normal(size=500); y = 0.6 * x + rng.normal(size=500)
    p = rng.integers(0, 50, 500); s = np.ones(500, dtype=int)
    S = mc._sums(x, y, p, s, 50).sum(0)
    assert mc.within_r(S) == pytest.approx(np.corrcoef(x, y)[0, 1], abs=1e-12)


def test_within_r_two_strata_removes_offset():
    rng = np.random.default_rng(2)
    n = 2000
    s = (rng.random(n) < 0.3).astype(int)
    x = rng.normal(size=n); y = 0.5 * x + rng.normal(size=n) * np.sqrt(0.75)
    x2, y2 = x + 5 * s, y + 5 * s                      # platform offset
    p = rng.integers(0, 100, n)
    r = mc.within_r(mc._sums(x2, y2, p, s, 100).sum(0))
    xc = np.concatenate([x2[s == g] - x2[s == g].mean() for g in (0, 1)])
    yc = np.concatenate([y2[s == g] - y2[s == g].mean() for g in (0, 1)])
    assert r == pytest.approx(np.corrcoef(xc, yc)[0, 1], abs=1e-10)
    assert np.corrcoef(x2, y2)[0, 1] > 0.85 and abs(r - 0.5) < 0.06


def test_identity_draw_reproduces_point():
    rng = np.random.default_rng(3)
    x = rng.normal(size=300); y = x + rng.normal(size=300)
    p = rng.integers(0, 30, 300); s = rng.integers(0, 2, 300)
    C = np.ones((2, 30))
    res = mc.corr_with_draws(x, y, p, s, 30, C)
    assert res["d_pearson"][0] == pytest.approx(res["r_pearson"], abs=1e-12)
    assert res["d_spearman"][1] == pytest.approx(res["r_spearman"], abs=1e-12)


def test_draw_matrix_resamples_people():
    C = mc.draw_matrix(17, 100, 5)
    assert C.shape == (100, 17) and np.all(C.sum(1) == 17)


# ------------------------------------------------------------- events
def test_straddle_and_touch():
    # event on a Monday (day 7*10): pair (6,10) straddles, (7,11) straddles, (10,14) does not
    t = np.array([5, 6, 9, 10])
    st, to = mc.straddle_touch(t, np.array([70]), 4)
    assert st.tolist() == [False, True, True, False]
    assert to.tolist() == [False, True, True, True]
    # Wednesday event (day 72): week 10 contains it -> pair (6,10) touches but does not straddle
    st, to = mc.straddle_touch(np.array([6, 7]), np.array([72]), 4)
    assert st.tolist() == [False, True] and to.tolist() == [True, True]


def test_event_days_rules():
    cal, rel = _calendar(), _os()
    ev = mc.event_days(cal, rel)
    n_terms = (cal["row_type"] == "term").sum()
    assert len(ev["term_change"]) == n_terms - 1
    assert (pd.Timestamp("2021-10-04") - WEEK0).days in ev["os"][mc.ANDROID]
    assert (pd.Timestamp("2022-03-07") - WEEK0).days not in ev["os"][mc.ANDROID]     # 12L not counted
    assert len(ev["os"][mc.IOS]) == 5 and ev["march_2020"][0] % 7 == 0               # a Monday


def test_jump_masks_platform_specific():
    ev = dict(term_change=np.array([]), march_2020=np.array([]),
              os={mc.IOS: np.array([70]), mc.ANDROID: np.array([700])})
    t = np.array([7, 7]); s = np.array([mc.IOS, mc.ANDROID])
    m = mc.jump_masks(t, s, ev)
    assert m["os_release"].tolist() == [True, False] and m["none"].tolist() == [False, True]


# ------------------------------------------------------------- verdict
def _rf(place, other):
    return {**{f: place for f in mc.PLACE}, **{f: other for f in mc.OTHER}}


def test_verdict_rules():
    assert mc.q3_verdict(_rf(0.2, 0.6), 0.45)["verdict"] == "held"
    assert mc.q3_verdict(_rf(0.44, 0.6), 0.45)["verdict"] == "failed"        # within 0.05: wrong wins (C-V1)
    assert mc.q3_verdict(_rf(0.44, 0.6), 0.45)["held"] is True
    r = _rf(0.2, 0.6); r["sleep_duration"] = 0.3
    assert mc.q3_verdict(r, 0.45)["verdict"] == "undetermined"
    r = _rf(0.2, 0.6); r["loc_dist_ep_0"] = 0.5
    assert mc.q3_verdict(r, 0.45)["verdict"] == "undetermined"
    r = _rf(0.2, 0.6); r["act_still_ep_0"] = np.nan
    assert mc.q3_verdict(r, 0.45)["verdict"] == "undetermined"
    assert mc.q3_verdict(_rf(0.9, 0.9), 0.45)["verdict"] == "failed"
    # exactly 0.05 below is not "more than 0.05 below"
    assert mc.q3_verdict(_rf(0.40, 0.45), 0.45)["wrong"] is True


# ------------------------------------------------------------- preparation
def test_weekly_distance_cap_log_median():
    pday = pd.DataFrame({"uid": ["a"] * 6, "week_start": pd.Timestamp("2018-01-01"),
                         "loc_dist_ep_0": [0.0, np.e - 1, 5e7, np.nan, np.e ** 2 - 1, 1e3]})
    out = mc.weekly_distance(pday)
    assert out["n_days_dist"].iloc[0] == 4
    assert out["dist_mean"].iloc[0] == pytest.approx((0 + 1 + 2 + np.log1p(1e3)) / 4)
    assert out["dist_median"].iloc[0] == pytest.approx(1.5)


def test_build_frame_b12_b20_b4():
    pw, pday, cal, rel = simulate_inputs(seed=4, n_per_cohort=30, n_weeks=200, n_android=3)
    # make one week invalid by sensing days and one by distance days
    pw.loc[0, "flag_week_ge4_sensing_days"] = False
    pw.loc[1, "n_days_loc_visit_num_ep_0"] = 3
    k = pw.index[2]
    m = (pday["uid"] == pw.loc[k, "uid"]) & (pday["week_start"] == pw.loc[k, "week_start"])
    pday.loc[pday.index[m][:4], "loc_dist_ep_0"] = 5e7      # 4 of 7 days above the cap -> 3 left
    # a person with no PHQ-4 answer is not in B4
    pw.loc[pw["uid"] == "s2017029", "phq4_total_first"] = np.nan
    fr = mc.build_frame(pw, mc.weekly_distance(pday))
    assert "s2017029" not in set(fr["uid"])
    r0 = fr[(fr["uid"] == pw.loc[0, "uid"]) & (fr["week"] == week_index(pw.loc[[0], "week_start"])[0])]
    assert len(r0) == 1 and r0[list(mc.FEATURES)].isna().all(axis=None)
    r1 = fr[(fr["uid"] == pw.loc[1, "uid"]) & (fr["week"] == week_index(pw.loc[[1], "week_start"])[0])]
    assert r1["loc_visit_num_ep_0"].isna().all()
    r2 = fr[(fr["uid"] == pw.loc[k, "uid"]) & (fr["week"] == week_index(pw.loc[[k], "week_start"])[0])]
    assert r2["loc_dist_ep_0"].isna().all()
    assert pw["post_commencement"].sum() > 0
    assert len(fr) == int((~pw["post_commencement"] & pw["uid"].isin(fr["uid"])).sum())


def test_calendar_needs_20_others():
    fr = pd.DataFrame({"uid": [f"u{i}" for i in range(21)] * 1, "week": 5, "cohort": 2017,
                       **{s: np.arange(21.0) for s in mc.SERIES}})
    out = mc.remove_calendar(fr)
    assert np.isfinite(out["phq4"]).all()                    # 20 others each
    out = mc.remove_calendar(fr.iloc[:20])
    assert out["phq4"].isna().all()                           # 19 others
    v = fr["phq4"].to_numpy()
    assert mc.remove_calendar(fr)["phq4"].iloc[0] == pytest.approx(v[0] - v[1:].mean())


# ------------------------------------------------------------- recovery on simulated panels
def _curve(pw, pday, cal, rel, gaps, strata=(mc.ANDROID, mc.IOS), series=("sleep_duration",), raw=False,
           group=("ios_only", "android_only")):
    fr = mc.build_frame(pw, mc.weekly_distance(pday))
    if not raw:
        fr = mc.remove_calendar(fr)
    people = set(fr.loc[fr["main"] & fr["platform_group"].isin(group), "uid"])
    panel = mc.Panel(fr, people)
    C = mc.draw_matrix(panel.N, 200, 0)
    tab, dr = mc.curves(panel, gaps, C, strata, series)
    return tab, dr, panel, C, fr


def test_calendar_removal_recovers_curve():
    pw, pday, cal, rel = simulate_inputs(seed=5, mu_sd=0.8, n_android=0)
    gaps = [1, (12, 14), (50, 54)]
    raw, *_ = _curve(pw, pday, cal, rel, gaps, raw=True)
    rem, *_ = _curve(pw, pday, cal, rel, gaps)
    truth = [DRIFT.r(1), np.mean([DRIFT.r(k) for k in range(12, 15)]), np.mean([DRIFT.r(k) for k in range(50, 55)])]
    # a week-to-week shared level adds variance but no cross-week covariance: it attenuates
    assert np.all(raw["r_pearson"].to_numpy() < np.array(truth) - 0.08)
    assert np.max(np.abs(rem["r_pearson"].to_numpy() - truth)) < 0.06
    assert np.all((rem["r_pearson_lo"] < rem["r_pearson"]) & (rem["r_pearson"] < rem["r_pearson_hi"]))


def test_platform_offset_handled_within_platform():
    pw, pday, cal, rel = simulate_inputs(seed=6, n_android=25, android_offset=3.0)
    gaps = [(50, 54)]
    within, *_ = _curve(pw, pday, cal, rel, gaps)
    t = np.mean([DRIFT.r(k) for k in range(50, 55)])
    assert abs(within["r_pearson"].iloc[0] - t) < 0.06
    # a naive pooled Pearson (both platforms treated as one stratum) is inflated by the offset
    fr = mc.remove_calendar(mc.build_frame(pw, mc.weekly_distance(pday)))
    fr["stratum"] = mc.IOS
    panel = mc.Panel(fr, set(fr["uid"]))
    naive, _ = mc.curves(panel, gaps, mc.draw_matrix(panel.N, 50, 0), (mc.IOS,), ("sleep_duration",))
    assert naive["r_pearson"].iloc[0] > t + 0.2


def test_switchers_pairs_need_same_weekly_platform():
    pw, pday, cal, rel = simulate_inputs(seed=7, n_per_cohort=60, n_android=0, n_switch=12)
    fr = mc.remove_calendar(mc.build_frame(pw, mc.weekly_distance(pday)))
    people = set(fr.loc[fr["platform_group"] == "switcher", "uid"])
    panel = mc.Panel(fr, people)
    x, y, p, s, t = panel.pairs("sleep_duration", 150)
    assert len(x) == 0                        # switch at week 100: no same-platform pair 150 weeks apart
    x, y, p, s, t = panel.pairs("sleep_duration", 4)
    assert set(np.unique(s)) == {mc.ANDROID, mc.IOS}


def test_jumps_detect_person_specific_shift_and_null():
    pw, pday, cal, rel = simulate_inputs(seed=8, jump_sd=1.0, n_android=0)
    fr = mc.remove_calendar(mc.build_frame(pw, mc.weekly_distance(pday)))
    people = set(fr.loc[fr["main"], "uid"])
    panel = mc.Panel(fr, people)
    C = mc.draw_matrix(panel.N, 300, 1)
    ev = mc.event_days(cal, rel)
    jt = mc.jumps(panel, C, ev, series=("sleep_duration",)).set_index("pairs")
    assert jt.loc["term_change", "diff_hi"] < 0
    # null world: no shift -> the interval of the difference covers zero
    pw, pday, cal, rel = simulate_inputs(seed=9, n_android=0)
    fr = mc.remove_calendar(mc.build_frame(pw, mc.weekly_distance(pday)))
    panel = mc.Panel(fr, set(fr.loc[fr["main"], "uid"]))
    jt = mc.jumps(panel, mc.draw_matrix(panel.N, 300, 1), ev, series=("sleep_duration",)).set_index("pairs")
    assert jt.loc["term_change", "diff_lo"] < 0 < jt.loc["term_change", "diff_hi"]
    assert jt.loc["none", "n_pairs"] > jt.loc["term_change", "n_pairs"] > 0


def test_self_similarity_rates_and_privacy():
    stable = sim.World("stable", 0.8, 0.0, 0.1, 0.1, 0.0, 0.5)
    noise = sim.World("noise", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    for world, col, lo, hi in ((stable, "rate_people", 0.9, 1.0), (noise, "rate_weeks", 0.4, 0.6)):
        pw, pday, cal, rel = simulate_inputs(seed=10, n_per_cohort=40, n_weeks=120, n_android=5,
                                             worlds={s: world for s in mc.SERIES}, p_missing=0.1)
        fr = mc.remove_calendar(mc.build_frame(pw, mc.weekly_distance(pday)), min_others=5)
        tab = mc.self_similarity(fr, set(fr["uid"]), [1, 10, 52])
        assert set(tab.columns) >= {"gap", "n_people", "n_self_nearer", "rate_people", "n_weeks", "rate_weeks"}
        assert "uid" not in tab.columns
        assert tab[col].between(lo, hi).all()
    tab = mc.self_similarity(fr, set(sorted(fr["uid"])[:8]), [1])
    assert tab["suppressed_lt10_people"].all() and tab["rate_people"].isna().all()


def test_check_aggregate_refuses_ids():
    with pytest.raises(ValueError):
        mc.check_aggregate(pd.DataFrame({"uid": ["a"], "v": [1]}))
    with pytest.raises(ValueError):
        mc.check_aggregate(pd.DataFrame({"note": ["0123456789abcdef0123456789abcdef"], "v": [1]}))
    mc.check_aggregate(pd.DataFrame({"series": ["phq4"], "v": [1]}))


# ------------------------------------------------------------- end to end
def _worlds_held():
    low = sim.World("low", 0.10, 0.10, 0.30, 0.50, 0.95, 0.5)       # r(52) about 0.11
    high = sim.World("high", 0.60, 0.10, 0.10, 0.20, 0.95, 0.5)     # r(52) about 0.61
    mid = DRIFT                                                      # r(52) about 0.45
    return {**{f: low for f in mc.PLACE}, **{f: high for f in mc.OTHER}, "phq4": mid}


def test_run_module_c_end_to_end(tmp_path):
    pw, pday, cal, rel = simulate_inputs(seed=11, n_per_cohort=60, n_android=6, n_switch=6,
                                         worlds=_worlds_held())
    logs = []
    out = mc.run_module_c(pw, pday, cal, rel, n_boot=60, gaps=list(range(1, 8)), log=logs.append)
    assert out["verdict"]["verdict"] == "held"
    an = out["anchors"]
    # Android-only (12 people) is reported, switchers (12) exploratory; every row with < 10 people blanked
    assert (an["status"].str.contains("EXPLORATORY") == (an["run"] == "switchers")).all()
    small = an["n_people"] < 10
    assert an.loc[small, "r_pearson"].isna().all()
    assert set(out["one_year"]["feature"]) == set(mc.FEATURES)
    assert (out["jumps"]["pairs"].unique().tolist() == ["term_change", "march_2020", "os_release", "none"])
    pre = an[(an["run"] == "pre-remote weeks only (B9)") & (an["anchor"] == "three_years")]
    assert pre["r_pearson"].isna().all()
    files = mc.write_outputs(out, str(tmp_path), {"started": "x"})
    assert len(files) == 6
    for f in files:
        txt = open(os.path.join(tmp_path, f)).read()
        assert "s2017" not in txt and "s2018" not in txt             # no simulated uid leaks
    # figure from aggregates only
    mc.make_figure(pd.read_csv(tmp_path / "retest_by_gap_features.csv"),
                   pd.read_csv(tmp_path / "anchors_features.csv"), str(tmp_path / "f.png"), 108)
    assert os.path.getsize(tmp_path / "f.png") > 10_000


def test_run_module_c_failed_world():
    low = sim.World("low", 0.10, 0.10, 0.30, 0.50, 0.95, 0.5)
    pw, pday, cal, rel = simulate_inputs(seed=12, n_per_cohort=60, n_android=10, worlds={"phq4": low})
    out = mc.run_module_c(pw, pday, cal, rel, n_boot=40, gaps=[1, 2], log=lambda *_: None)
    assert out["verdict"]["verdict"] == "failed"         # every feature above the PHQ-4: one clock
