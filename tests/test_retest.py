import numpy as np
import pandas as pd
import pytest
from scipy import stats

from pnstudy import retest, sim


def _brute(df, k, lo=None, hi=None):
    xs, ys, people = [], [], set()
    for uid, g in df.groupby("uid"):
        d = dict(zip(g["week"], g["value"]))
        for t, v in d.items():
            if t + k in d and (lo is None or t >= lo) and (hi is None or t + k <= hi):
                xs.append(v); ys.append(d[t + k]); people.add(uid)
    return np.array(xs), np.array(ys), people


@pytest.fixture(scope="module")
def panel():
    w = sim.four_worlds()["One-year drift"]
    long = sim.simulate_design(w, np.random.default_rng(0), n_people=120, n_weeks=80)
    return w, long


def test_pairs_and_correlations_match_brute_force(panel):
    _, long = panel
    tab = retest.retest_by_gap(long, gaps=[1, 4, 13, 40])
    for _, row in tab.iterrows():
        x, y, people = _brute(long, int(row["gap"]))
        assert row["n_pairs"] == len(x) and row["n_people"] == len(people)
        assert row["r_pearson"] == pytest.approx(np.corrcoef(x, y)[0, 1])
        assert row["r_spearman"] == pytest.approx(stats.spearmanr(x, y)[0])


def test_hand_example_uneven_gaps():
    df = pd.DataFrame({"uid": ["a"] * 4 + ["b"] * 3,
                       "week": [0, 1, 3, 4, 0, 2, 3],
                       "value": [1.0, 2.0, 4.0, 3.0, 5.0, 1.0, 2.0]})
    tab = retest.retest_by_gap(df, gaps=[1, 2, 3], min_pairs=1).set_index("gap")
    # gap 1: a(0,1) a(3,4) b(2,3); gap 2: a(1,3) b(0,2); gap 3: a(0,3) a(1,4) b(0,3)
    assert list(tab["n_pairs"]) == [3, 2, 3]
    assert list(tab["n_people"]) == [2, 2, 2]
    assert tab.loc[1, "r_pearson"] == pytest.approx(np.corrcoef([1, 4, 1], [2, 3, 2])[0, 1])
    assert np.isnan(tab.loc[2, "r_pearson"])          # two pairs: undefined on purpose


def test_week_range_keeps_only_pairs_inside(panel):
    _, long = panel
    cut = 50
    tab = retest.retest_by_gap(long, gaps=[1, 13], week_range=(None, cut - 1))
    for _, row in tab.iterrows():
        x, y, _ = _brute(long, int(row["gap"]), hi=cut - 1)
        assert row["n_pairs"] == len(x)
        assert row["r_pearson"] == pytest.approx(np.corrcoef(x, y)[0, 1])
    tab2 = retest.retest_by_gap(long, gaps=[5], week_range=(20, 60))
    x, y, _ = _brute(long, 5, lo=20, hi=60)
    assert tab2["n_pairs"].iloc[0] == len(x)


def test_gap_bins_pool_pairs(panel):
    _, long = panel
    tab = retest.retest_by_gap(long, gaps=[(10, 12)])
    n = sum(len(_brute(long, k)[0]) for k in (10, 11, 12))
    assert tab["n_pairs"].iloc[0] == n and tab["gap"].iloc[0] == 11
    assert tab["gap_lo"].iloc[0] == 10 and tab["gap_hi"].iloc[0] == 12


def test_recovers_the_model_curve_with_missing_weeks():
    w = sim.four_worlds()["No fixed baseline"]
    rng = np.random.default_rng(1)
    y = sim.simulate_panel(w, 3000, 170, rng)
    y[rng.random(y.shape) < 0.25] = np.nan
    tab = retest.retest_by_gap(sim.wide_to_long(y), gaps=[1, 13, 52, 156])
    assert np.allclose(tab["r_pearson"], w.r(np.array([1, 13, 52, 156])), atol=0.03)


def test_bootstrap_equals_explicit_person_resampling(panel):
    _, long = panel
    n_boot, seed = 25, 3
    tab, draws = retest.retest_bootstrap(long, gaps=[1, 13], n_boot=n_boot, seed=seed,
                                         return_draws=True)
    uids = np.sort(long["uid"].unique())
    C = np.random.default_rng(seed).multinomial(len(uids), np.full(len(uids), 1 / len(uids)),
                                                size=n_boot)
    groups = {u: g for u, g in long.groupby("uid")}
    for b in (0, 7, 24):
        parts = []
        for j, (u, c) in enumerate(zip(uids, C[b])):
            for rep in range(c):
                parts.append(groups[u].assign(uid=f"{u}_{rep}"))
        res = retest.retest_by_gap(pd.concat(parts), gaps=[1, 13])
        assert np.allclose(res["r_pearson"], draws["pearson"][b])
    assert np.all(tab["r_pearson_lo"] <= tab["r_pearson"]) and np.all(tab["r_pearson"] <= tab["r_pearson_hi"])
    assert np.all(tab["r_spearman_lo"] <= tab["r_spearman"]) and np.all(tab["r_spearman"] <= tab["r_spearman_hi"])
    again = retest.retest_bootstrap(long, gaps=[1, 13], n_boot=n_boot, seed=seed)
    pd.testing.assert_frame_equal(tab, again)


def test_exact_spearman_bootstrap_is_close_to_the_fast_one(panel):
    _, long = panel
    fast = retest.retest_bootstrap(long, gaps=[4], n_boot=150, seed=1)
    exact = retest.retest_bootstrap(long, gaps=[4], n_boot=150, seed=1, exact_spearman=True)
    assert exact["r_spearman"].iloc[0] == pytest.approx(fast["r_spearman"].iloc[0])
    assert exact["r_spearman_lo"].iloc[0] == pytest.approx(fast["r_spearman_lo"].iloc[0], abs=0.02)
    assert exact["r_spearman_hi"].iloc[0] == pytest.approx(fast["r_spearman_hi"].iloc[0], abs=0.02)


def test_bootstrap_interval_width_reflects_people_not_pairs():
    # 40 people with 150 weeks each: many pairs, few people -> wide interval
    w = sim.four_worlds()["Fixed baseline"]
    y = sim.simulate_panel(w, 40, 150, np.random.default_rng(2))
    tab = retest.retest_bootstrap(sim.wide_to_long(y), gaps=[1], n_boot=400, seed=0)
    width = tab["r_pearson_hi"].iloc[0] - tab["r_pearson_lo"].iloc[0]
    n_pairs = tab["n_pairs"].iloc[0]
    naive = 2 * 1.96 * (1 - 0.72 ** 2) / np.sqrt(n_pairs)       # if pairs were independent
    assert width > 3 * naive


def test_default_is_2000_draws():
    import inspect
    assert inspect.signature(retest.retest_bootstrap).parameters["n_boot"].default == 2000
