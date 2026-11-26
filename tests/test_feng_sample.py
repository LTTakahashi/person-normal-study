import numpy as np
import pandas as pd
import pytest

from pnstudy import feng_sample as fs
from pnstudy import forward as fw


@pytest.fixture(scope="module")
def simdata():
    rng = np.random.default_rng(7)
    A, P, _ = fs.simulate_inputs(rng, n_people=25, n_weeks=40)
    return A, P


def test_window_counts_match_brute_force(simdata):
    A, P = simdata
    n = fs.window_day_counts(A, P, -13, 0, "quality_loc", 8)
    good = P[P.quality_loc >= 8]
    sets = {u: set(g.day) for u, g in good.groupby("uid")}
    for i in np.random.default_rng(0).choice(len(A), 60, replace=False):
        u, d = A.uid.iloc[i], A.date.iloc[i]
        want = sum((d - pd.Timedelta(days=k)) in sets.get(u, set()) for k in range(14))
        assert n[i] == want


def test_build_samples_rule(simdata):
    A, P = simdata
    S = fs.build_samples(A, P)
    assert (S.n_window_days == 14).all()
    assert len(S) < len(A)            # the planted low-quality blocks remove some
    loose = fs.build_samples(A, P, fs.SampleRule(min_days=7))
    assert len(loose) >= len(S)
    anyrow = fs.build_samples(A, P, fs.SampleRule(day_column=None, min_days=1))
    assert len(anyrow) == len(A)
    um = fs.build_samples(A, P, fs.SampleRule(user_min=40))
    assert (um.groupby("uid").size() >= 40).all()


def test_split_is_chronological_and_sized(simdata):
    A, P = simdata
    S = fs.build_samples(A, P)
    sp = fs.assign_split(S, rounding="separate")
    S = S.assign(split=sp)
    for u, g in S.groupby("uid"):
        n = len(g)
        c = g.split.value_counts()
        assert c.get("train", 0) == int(np.floor(0.7 * n))
        assert c.get("val", 0) == int(np.floor(0.1 * n))
        order = g.sort_values("eval_day").split.map({"train": 0, "val": 1, "test": 2}).to_numpy()
        assert (np.diff(order) >= 0).all()
    # cumulative rounding reproduces forward.chronological_split
    spc = fs.assign_split(S, rounding="cumulative")
    ref = fw.chronological_split(S.assign(week=S.eval_day), uid="uid", week="week")
    assert (spc == ref.to_numpy()).all()
    with pytest.raises(ValueError):
        fs.assign_split(S, rounding="bad")


def test_split_order_independent_of_row_order(simdata):
    A, P = simdata
    S = fs.build_samples(A, P)
    sp = fs.assign_split(S)
    shuf = S.sample(frac=1, random_state=3)
    sp2 = pd.Series(fs.assign_split(shuf), index=shuf.index).reindex(S.index).to_numpy()
    assert (sp == sp2).all()


def test_structural_summary_and_cutsets(simdata):
    A, P = simdata
    S = fs.build_samples(A, P)
    d = fs.structural_summary(S, fs.CUTSETS["primary_0-2"])
    assert sum(d[f"class{k}_n"] for k in range(4)) == d["samples"] == len(S)
    assert d["lowest_share"] == pytest.approx((S.total <= 2).mean())
    d2 = fs.structural_summary(S, fs.CUTSETS["alt_0-3"])
    assert d2["lowest_share"] == pytest.approx((S.total <= 3).mean())
    # B7 primary: 2 -> lowest class, 3 -> second class
    assert list(fw.to_class([2, 3, 5, 6, 8, 9], fs.CUTSETS["primary_0-2"])) == [0, 1, 1, 2, 2, 3]
    assert list(fw.to_class([3, 4, 6, 7, 9, 10], fs.CUTSETS["alt_0-3"])) == [0, 1, 1, 2, 2, 3]


def test_candidate_grid_aggregate_only(simdata):
    A, P = simdata
    g = fs.candidate_grid(A, P, [fs.FENG_RULE, fs.SampleRule(day_min=0)])
    assert len(g) == 2 and "uid" not in g.columns
    assert g.samples.iloc[1] >= g.samples.iloc[0]


def test_targets_consistent():
    t = fs.FENG_TARGETS
    assert sum(t["class_counts"]) == t["samples"]
    assert t["class_counts"][0] / t["samples"] == pytest.approx(t["lowest_share"], abs=5e-5)
    tt = fs.FENG_TEST_TARGETS
    assert sum(tt["class_counts"]) == tt["samples"]
    assert tt["class_counts"][0] / tt["samples"] == pytest.approx(tt["lowest_share"], abs=5e-5)
