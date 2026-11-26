import numpy as np
import pandas as pd
import pytest

from pnstudy import feng_sample as fs
from pnstudy import forward as fw
from pnstudy import module_a as ma
from pnstudy import sim

CUTS = fs.CUTSETS["primary_0-2"]


@pytest.fixture(scope="module")
def simdata():
    rng = np.random.default_rng(11)
    A, P, _ = fs.simulate_inputs(rng, n_people=40, n_weeks=50)
    S = fs.build_samples(A, P)
    return A, P, S


def _brute_last(A, u, f):
    a = A[(A.uid == u) & (A.date <= f)].sort_values("date")
    return a.phq4_total.iloc[-1] if len(a) else np.nan


def test_last_answer_brute_force(simdata):
    A, P, S = simdata
    v = ma.last_answer_at(S, A)
    for i in np.random.default_rng(1).choice(len(S), 50, replace=False):
        f = S.eval_day.iloc[i] - pd.Timedelta(days=7)
        b = _brute_last(A, S.uid.iloc[i], f)
        assert (np.isnan(b) and np.isnan(v[i])) or v[i] == b


def test_ewm_level_matches_recursion_and_lambda_one(simdata):
    A, P, S = simdata
    L = ma.ewm_levels_at(S, A, lams=[0.3, 1.0])
    assert np.allclose(L[:, 1], ma.last_answer_at(S, A), equal_nan=True)
    for i in np.random.default_rng(2).choice(len(S), 30, replace=False):
        f = S.eval_day.iloc[i] - pd.Timedelta(days=7)
        a = A[(A.uid == S.uid.iloc[i]) & (A.date <= f)].sort_values("date").phq4_total.to_numpy(float)
        if len(a) == 0:
            assert np.isnan(L[i, 0]); continue
        m = a[0]
        for x in a[1:]:
            m = m + 0.3 * (x - m)
        assert L[i, 0] == pytest.approx(m)


def test_forward_only_no_leak(simdata):
    """Changing every answer dated after the forecast time must not change
    last, ewm or loo_prev for that sample."""
    A, P, S = simdata
    i = len(S) // 2
    f = S.eval_day.iloc[i] - pd.Timedelta(days=7)
    A2 = A.copy()
    late = A2.date > f
    A2.loc[late, "phq4_total"] = 12 - A2.loc[late, "phq4_total"]
    one = S.iloc[[i]]
    assert ma.last_answer_at(one, A)[0] == ma.last_answer_at(one, A2)[0]
    assert np.allclose(ma.ewm_levels_at(one, A), ma.ewm_levels_at(one, A2), equal_nan=True)
    a1, a2 = ma.loo_week_predictions(one, A), ma.loo_week_predictions(one, A2)
    assert np.allclose(a1["loo_prev"], a2["loo_prev"], equal_nan=True)
    # the target-week version is NOT forward-available and does move
    assert not np.allclose(a1["loo_target"], a2["loo_target"], equal_nan=True)


def test_loo_week_toy():
    d = pd.Timestamp("2019-01-07")          # a Monday
    A = pd.DataFrame({"uid": ["a", "a", "b", "c", "a", "b"],
                      "date": [d, d + pd.Timedelta(days=2), d + pd.Timedelta(days=1), d + pd.Timedelta(days=6),
                               d + pd.Timedelta(days=14), d + pd.Timedelta(days=15)],
                      "phq4_total": [4, 10, 2, 6, 1, 3]})
    # forecast on Sunday 13 Jan (eval 20 Jan): week of 7 Jan is complete -> others of 'a' = mean(2, 6)
    S = pd.DataFrame({"uid": ["a", "b"], "eval_day": [d + pd.Timedelta(days=13)] * 2, "total": [0, 0]})
    o = ma.loo_week_predictions(S, A)
    assert o["loo_prev"][0] == pytest.approx(4.0)       # a's first answer (4) left out, b=2, c=6
    assert o["loo_prev"][1] == pytest.approx(5.0)       # a first-of-week 4, c 6
    # forecast on Saturday 12 Jan (eval 19 Jan): last complete week is 31 Dec - 6 Jan -> nobody -> NaN
    S2 = S.assign(eval_day=d + pd.Timedelta(days=12))
    assert np.isnan(ma.loo_week_predictions(S2, A)["loo_prev"]).all()
    # target week of 21 Jan: a=1, b=3
    S3 = pd.DataFrame({"uid": ["a"], "eval_day": [d + pd.Timedelta(days=15)], "total": [0]})
    assert ma.loo_week_predictions(S3, A)["loo_target"][0] == pytest.approx(3.0)


def test_choose_lambda_horizon_is_argmin():
    rng = np.random.default_rng(0)
    L = rng.normal(size=(200, len(ma.LAMBDA_GRID)))
    t = L[:, 5] + rng.normal(scale=0.01, size=200)
    lam, k, mse = ma.choose_lambda_horizon(L, t, np.ones(200, bool))
    assert k == 5 and lam == ma.LAMBDA_GRID[5] and mse.idxmin() == lam


def test_lambda_tracks_world():
    """Fixed baseline -> small weight; no fixed baseline -> large weight."""
    lams = {}
    for name in ["Fixed baseline", "No fixed baseline"]:
        rng = np.random.default_rng(5)
        A, P, _ = fs.simulate_inputs(rng, n_people=40, n_weeks=60, world=sim.four_worlds()[name],
                                     p_bad_day=0.0)
        S = fs.build_samples(A, P)
        L = ma.ewm_levels_at(S, A)
        lams[name] = ma.choose_lambda_horizon(L, S.total, np.ones(len(S), bool))[0]
    assert lams["Fixed baseline"] < lams["No fixed baseline"]


def test_feng_table_implied_scores():
    t = ma.feng_table()
    assert t.loc["Random Forest", "acc_without"] == pytest.approx(0.5573)
    assert t.loc["Random Forest", "f1_without"] == pytest.approx(0.2274)
    assert t.loc["Logistic Regression", "acc_without"] == pytest.approx(0.3124)
    assert t.loc["Transformer", "f1_without"] == pytest.approx(0.2865)
    assert t.reconcilable.sum() == 9 and not t.loc["Decision Tree", "reconcilable"]
    assert t.acc_with.max() == ma.FENG_BEST_ACC


def test_always_normal_identity():
    p = 0.5523
    y = np.r_[np.zeros(5523), np.ones(4477)].astype(int)
    s = fw.score(y, np.zeros_like(y), labels=[0, 1, 2, 3])
    assert s["accuracy"] == pytest.approx(p)
    assert s["macro_f1"] == pytest.approx(ma.FENG_ALWAYS_NORMAL[1], abs=1e-4)


def test_id_gain_ratio_hand_values():
    r = ma.id_gain_ratios(0.40)
    assert r.loc["MLP", "ratio"] == pytest.approx((0.40 - 0.1804) / 0.3635, abs=1e-4)
    med = np.median(r.loc[[k for k, v in ma.FENG_MODELS.items() if v[4]], "ratio"])
    assert r.loc["MEDIAN of 9 reconcilable", "ratio"] == pytest.approx(med)
    draws = np.full(100, 0.40)
    r2 = ma.id_gain_ratios(0.40, draws)
    assert r2.loc["MEDIAN of 9 reconcilable", "ratio_lo"] == pytest.approx(med)


@pytest.mark.parametrize("acc,lo,hi,ratio,want", [
    (0.66, 0.64, 0.68, 0.8, "held"),
    (0.6462, 0.62, 0.67, 0.67, "held"),
    (0.66, 0.64, 0.68, 0.5, "undetermined"),       # accuracy part held, ratio part not
    (0.60, 0.58, 0.62, 0.9, "failed"),              # 0.0662 > 0.03 and hi < 0.6662
    (0.62, 0.55, 0.68, 0.9, "undetermined"),        # gap > 0.03 but interval includes zero
    (0.64, 0.60, 0.65, 0.9, "undetermined"),        # gap 0.0262 <= 0.03
])
def test_q1_verdict_rules(acc, lo, hi, ratio, want):
    assert ma.q1_verdict(acc, lo, hi, ratio)["verdict"] == want


def test_end_to_end_fixed_baseline():
    """In a world with a strong fixed baseline, the person's own history
    beats always-Normal and the run returns valid aggregate tables."""
    rng = np.random.default_rng(3)
    A, P, _ = fs.simulate_inputs(rng, n_people=50, n_weeks=60, world=sim.four_worlds()["Fixed baseline"])
    S = fs.build_samples(A, P)
    sp = fs.assign_split(S)
    r = ma.run_label_exam(S, sp, A, P, CUTS, n_boot=100, with_sensing=False)
    t = r["test"].set_index("predictor")
    assert set(ma.ELIGIBLE) <= set(t.index)
    assert r["best"] in ma.ELIGIBLE
    assert t.loc["ewm", "accuracy"] > t.loc["always_normal", "accuracy"]
    assert t.loc["id_only", "macro_f1"] > t.loc["always_normal", "macro_f1"]
    assert (t.accuracy_lo <= t.accuracy + 1e-12).all() and (t.accuracy <= t.accuracy_hi + 1e-12).all()
    assert (t.n_people == S.uid.nunique()).all()
    assert t.n_samples.iloc[0] == (sp == "test").sum()
    assert "uid" not in r["test"].columns and r["refit"]
    assert len(r["id_f1_draws"]) == 100


def test_run_all_aggregate_outputs(tmp_path):
    rng = np.random.default_rng(9)
    A, P, _ = fs.simulate_inputs(rng, n_people=40, n_weeks=50)
    res = ma.run_all(A, P, n_boot=50)
    assert set(res["verdicts"]) == set(fs.CUTSETS)
    for v in res["verdicts"].values():
        assert v["verdict"] in ("held", "failed", "undetermined")
        assert v["best"] in ma.ELIGIBLE
    ex = res["exam"]
    assert {"cutset", "predictor", "accuracy", "accuracy_lo", "accuracy_hi", "macro_f1",
            "n_people", "n_samples", "role"} <= set(ex.columns)
    assert "uid" not in ex.columns and "uid" not in res["match"].columns
    assert (res["ratios"].feng_model == "MEDIAN of 9 reconcilable").sum() == 2
    ma.write_outputs(res, str(tmp_path))
    for f in ["sample_match.csv", "label_exam.csv", "id_gain_ratio.csv"]:
        txt = (tmp_path / f).read_text()
        assert "p0" not in txt          # no simulated uid leaks into the aggregate tables
