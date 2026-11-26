"""Tests for pnstudy.module_d on simulated data only."""
import re

import numpy as np
import pandas as pd
import pytest

from pnstudy import decompose as dc
from pnstudy import module_d as md

COLS = ["share_x", "share_y", "r", "share_x_adj", "share_y_adj", "r_adj"]


def _table(seed=0, **kw):
    pw, pday = md.simulate_inputs(seed=seed, **kw)
    return md.add_calendar_removed(md.build_table(pw, pday)), pw, pday


# ---------------------------------------------------------------- fast decomposition
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fast_three_level_equals_library(seed):
    rng = np.random.default_rng(seed)
    t, _, _ = _table(seed, n_people=60, n_weeks=70)
    d = t[t.main].dropna(subset=["y", "act_still_ep_0"])
    d = d.sample(frac=0.7, random_state=seed)               # unbalanced
    d = d.groupby(["uid", "term"]).head(rng.integers(1, 12))  # some one-week terms
    ref = dc.three_level(d, "act_still_ep_0", "y")["table"][COLS].to_numpy()
    p = pd.factorize(d.uid)[0]
    q = pd.factorize(d.uid + "|" + d.term)[0]
    got = md.fast_three_level(p, q, d.act_still_ep_0.to_numpy(), d.y.to_numpy())
    assert np.allclose(got, ref, atol=1e-10, equal_nan=True)


def test_fast_three_level_ignores_empty_codes():
    rng = np.random.default_rng(3)
    t, _, _ = _table(3, n_people=40, n_weeks=60)
    d = t[t.main].dropna(subset=["y", "sleep_duration"])
    p = pd.factorize(d.uid)[0]
    q = pd.factorize(d.uid + "|" + d.term)[0]
    a = md.fast_three_level(p, q, d.sleep_duration.to_numpy(), d.y.to_numpy())
    b = md.fast_three_level(p * 3 + 5, q * 2 + 7, d.sleep_duration.to_numpy(), d.y.to_numpy())
    assert np.allclose(a, b, equal_nan=True)


# ---------------------------------------------------------------- table rules
def test_build_table_rules_b4_b12_b13_b20():
    pw, pday = md.simulate_inputs(seed=4, n_people=30, n_weeks=40)
    # a person without any PHQ-4 answer is not in B4
    no_ans = pw.uid.iloc[0]
    pw.loc[pw.uid == no_ans, md.Y] = np.nan
    # a week with only 3 location-visit days, and a week with 3 distance days
    k = pw.index[(pw.uid == pw.uid.iloc[100]) & pw.flag_week_ge4_sensing_days][0]
    pw.loc[k, "n_days_loc_visit_num_ep_0"] = 3
    wk = pw.loc[k, ["uid", "week_start"]]
    sel = pday.index[(pday.uid == wk.uid) & (pday.week_start == wk.week_start)]
    pday.loc[sel[:4], "loc_dist_ep_0"] = np.nan
    t = md.build_table(pw, pday)
    assert no_ans not in set(t.uid)
    assert t.loc[(t.uid == wk.uid) & (t.week_start == wk.week_start), "loc_visit_num_ep_0"].isna().all()
    assert t.loc[(t.uid == wk.uid) & (t.week_start == wk.week_start), "loc_dist_ep_0"].isna().all()
    # B20: post-commencement weeks dropped
    assert len(t) == int(((~pw.post_commencement) & (pw.uid != no_ans)).sum())
    # invalid sensing weeks carry no feature value
    m = t.merge(pw[["uid", "week_start", "flag_week_ge4_sensing_days"]], on=["uid", "week_start"])
    assert m.loc[~m.flag_week_ge4_sensing_days, list(md.FEATURES)].isna().all().all()


def test_distance_b13_cap_and_log():
    pday = pd.DataFrame({"uid": ["a"] * 7, "week_start": pd.Timestamp("2018-01-01"),
                         "loc_dist_ep_0": [100.0, 1000.0, 5e10, 10.0, np.nan, 0.0, 50.0]})
    w = md.weekly_distance(pday)
    vals = np.log1p([100.0, 1000.0, 10.0, 0.0, 50.0])
    assert w.n_days_dist.iloc[0] == 5
    assert w.loc_dist_ep_0.iloc[0] == pytest.approx(vals.mean())
    assert md.weekly_distance(pday, "median").loc_dist_ep_0.iloc[0] == pytest.approx(np.median(vals))


def test_calendar_removal_is_leave_one_out_with_20_others():
    rng = np.random.default_rng(5)
    rows = []
    for n_people, week in ((21, 0), (20, 1)):        # 20 others vs 19 others
        for i in range(n_people):
            rows.append(dict(uid=f"p{i}", week_start=pd.Timestamp("2018-01-01") + pd.Timedelta(weeks=week),
                             cohort=2017, y=rng.normal(), **{f: rng.normal() for f in md.FEATURES}))
    t = md.add_calendar_removed(pd.DataFrame(rows))
    w0 = t.week_start == t.week_start.min()
    assert t.loc[w0, "y_cal"].notna().all() and t.loc[~w0, "y_cal"].isna().all()
    y = t.loc[w0, "y"].to_numpy()
    loo = (y.sum() - y) / (len(y) - 1)
    assert np.allclose(t.loc[w0, "y_cal"], y - loo)


def test_calendar_removal_removes_shared_term_link():
    """Term-level link created only by the shared calendar disappears after B14."""
    est = []
    for s in range(3):
        t, _, _ = _table(10 + s, n_people=160, r_levels=(0.2, 0.0, 0.0), cal_sd=(0.8, 0.8), cal_r=0.8)
        est.append(md.analyse_feature(t, "sleep_duration", t.main.to_numpy(), n_boot=0)["est"][:, :, 5])
    m = np.mean(est, axis=0)
    assert m[0, 1] > 0.3                      # before B14: strong term-level link (calendar)
    assert abs(m[1, 1]) < 0.06                # after B14: gone
    assert m[1, 0] == pytest.approx(0.2, abs=0.07)
    assert abs(m[1, 2]) < 0.03


# ---------------------------------------------------------------- bootstrap
def test_bootstrap_shapes_counts_and_point_estimate():
    t, _, _ = _table(6, n_people=50, n_weeks=60)
    rows = t.main.to_numpy()
    res = md.analyse_feature(t, "unlock_num_ep_0", rows, n_boot=40, seed=1)
    assert res["draws"].shape == (40, 3, 3, 6)
    d = t[rows].dropna(subset=["y", "unlock_num_ep_0"])
    p = pd.factorize(d.uid)[0]
    q = pd.factorize(d.uid + "|" + d.term)[0]
    direct = md.fast_three_level(p, q, d.unlock_num_ep_0.to_numpy(), d.y.to_numpy())
    assert np.allclose(res["est"][0], direct, equal_nan=True)
    c = res["counts"]["before_B14"]
    assert c["n_rows"] == len(d) and c["n_people"] == d.uid.nunique()
    assert np.isfinite(res["draws"][:, 0, 0, 5]).all()
    # resampling people: same seed gives identical draws
    res2 = md.analyse_feature(t, "unlock_num_ep_0", rows, n_boot=40, seed=1)
    assert np.allclose(res["draws"], res2["draws"], equal_nan=True)


def test_bootstrap_duplicate_person_counts_as_two_people():
    """Two copies of one person's rows must give two persons with separate person-terms."""
    t, _, _ = _table(7, n_people=30, n_weeks=50)
    d = t[t.main].dropna(subset=["y", "sleep_duration"]).sort_values(["uid", "term"])
    u = d.uid.unique()[:2]
    one = d[d.uid == u[0]]
    two = pd.concat([one, one.assign(uid="copy")])
    p = pd.factorize(two.uid)[0]
    q = pd.factorize(two.uid + "|" + two.term)[0]
    ref = dc.three_level(two, "sleep_duration", "y")["table"][COLS].to_numpy()
    assert np.allclose(md.fast_three_level(p, q, two.sleep_duration.to_numpy(), two.y.to_numpy()), ref,
                       atol=1e-10, equal_nan=True)


def test_rank_version_invariant_to_monotone_transform():
    t, _, _ = _table(8, n_people=50, n_weeks=60)
    rows = t.main.to_numpy()
    a = md.analyse_feature(t, "act_still_ep_0", rows, rank=True, n_boot=0)["est"]
    t2 = t.copy()
    t2["act_still_ep_0"] = np.exp(t2["act_still_ep_0"])
    t2["act_still_ep_0_cal"] = t2["act_still_ep_0_cal"] ** 3
    b = md.analyse_feature(t2, "act_still_ep_0", rows, rank=True, n_boot=0)["est"]
    assert np.allclose(a, b, equal_nan=True)


# ---------------------------------------------------------------- verdict logic
def _est(vals):
    """vals: feature -> (person, term, week, term_matched, term_after)."""
    rows = []
    for f, (p, t, w, tm, ta) in vals.items():
        for s, lv in (("before_B14", (p, t, w)), ("before_B14_matched", (p, tm, w)), ("after_B14", (p, ta, w))):
            for lev, r in zip(md.LEVELS, lv):
                rows.append(dict(feature=f, state=s, level=lev, r_adj=r))
    for f in md.FEATURES:
        if f not in vals:
            for s in md.STATES:
                for lev in md.LEVELS:
                    rows.append(dict(feature=f, state=s, level=lev, r_adj=0.01))
    return pd.DataFrame(rows)


def test_verdict_held():
    v = md.q4_verdict(_est({"sleep_duration": (0.2, 0.1, 0.02, 0.1, 0.04),
                            "act_still_ep_0": (-0.25, -0.12, 0.01, -0.12, -0.05)}))
    assert v["features"] == ["act_still_ep_0", "sleep_duration"]
    assert v["verdict"] == "held" and all(c["met"] for c in v["checks"] if "WRONG" not in c["criterion"])


def test_verdict_failed_and_undetermined():
    f = md.q4_verdict(_est({"sleep_duration": (0.2, 0.05, 0.08, 0.05, 0.02),
                            "act_still_ep_0": (0.25, 0.02, -0.03, 0.02, 0.0)}))
    assert f["verdict"] == "failed"
    u = md.q4_verdict(_est({"sleep_duration": (0.2, 0.05, 0.08, 0.05, 0.02),        # wrong for one only
                            "act_still_ep_0": (0.25, 0.10, 0.01, 0.10, 0.08)}))     # and fall < half
    assert u["verdict"] == "undetermined"
    out_of_range = md.q4_verdict(_est({"sleep_duration": (0.4, 0.1, 0.01, 0.1, 0.0),
                                       "act_still_ep_0": (0.35, 0.1, 0.01, 0.1, 0.0)}))
    assert out_of_range["verdict"] == "undetermined"


def test_verdict_nan_and_conflict_rules():
    nan = md.q4_verdict(_est({"sleep_duration": (0.2, np.nan, 0.01, np.nan, np.nan),
                              "act_still_ep_0": (0.25, 0.1, 0.01, 0.1, 0.0)}))
    assert nan["verdict"] == "undetermined"
    # held criteria met AND week >= term for both: the falsifier wins
    c = md.q4_verdict(_est({"sleep_duration": (0.2, 0.01, 0.03, 0.01, 0.0),
                            "act_still_ep_0": (0.25, 0.02, 0.04, 0.02, 0.0)}))
    assert c["conflict"] and c["verdict"] == "failed"


def test_selection_uses_size_of_between_person_r():
    v = md.q4_verdict(_est({"sleep_duration": (0.15, 0.1, 0.0, 0.1, 0.0),
                            "act_still_ep_0": (-0.29, 0.1, 0.0, 0.1, 0.0),
                            "loc_dist_ep_0": (0.2, 0.1, 0.0, 0.1, 0.0)}))
    assert v["features"] == ["act_still_ep_0", "loc_dist_ep_0"]


# ---------------------------------------------------------------- end to end
def test_run_module_d_end_to_end_outputs_are_aggregate():
    pw, pday = md.simulate_inputs(seed=9, n_people=80, n_weeks=70, r_levels=(0.25, 0.0, 0.0),
                                  cal_sd=(0.25, 0.25), cal_r=0.5)
    comp = set(pw.uid.unique()[::2])
    out = md.run_module_d(pw, pday, comp, n_boot=20)
    assert set(out["runs"]) == {"main", "rank (Spearman-type)", "completers (B5)", "cohort 2017", "cohort 2018",
                                "iOS-only people (B14 within iOS)", "distance weekly median (B13)"}
    tabs = md.output_tables(out)
    hexre = re.compile(r"[0-9a-f]{32}")
    for name, df in tabs.items():
        assert "uid" not in df.columns
        assert not hexre.search(df.to_csv(index=False)), name
    three = tabs["three_level"]
    assert len(three) == 6 * 3 * 3 * 2
    assert set(three.estimate_type) == {"descriptive", "moment_corrected"}
    assert (three.n_boot == 20).all()
    md_text = md.verdict_markdown(out)
    assert out["verdict"]["verdict"] in ("held", "failed", "undetermined")
    assert not hexre.search(md_text)
    for v in out["robustness_verdicts"].values():
        assert v["features"] == out["verdict"]["features"]


def test_output_guard_rejects_small_groups_and_ids():
    with pytest.raises(AssertionError):
        md._assert_aggregate(pd.DataFrame({"n_people": [9], "r": [0.1]}))
    with pytest.raises(AssertionError):
        md._assert_aggregate(pd.DataFrame({"note": ["0123456789abcdef0123456789abcdef"], "n_people": [50]}))
