import numpy as np
import pandas as pd
import pytest
from scipy import stats

from pnstudy import sim, statespace as ss

P = dict(var_u=0.32, var_a=0.25, var_s=0.23, var_e=0.20, phi_a=0.9868, phi_s=0.6666)


def test_implied_r_and_half_life_closed_form():
    k = 13
    expect = (0.32 + 0.25 * 0.9868 ** k + 0.23 * 0.6666 ** k) / 1.0
    assert float(ss.implied_r(P, k)) == pytest.approx(expect)
    assert ss.half_life(0.5 ** (1 / 26)) == pytest.approx(26.0)
    assert np.isnan(ss.half_life(0.0)) and np.isnan(ss.half_life(1.0))


def _mvn_loglik(params, Y):
    """Brute force: multivariate normal density of each person's answers."""
    tot = 0.0
    for row in Y:
        t = np.flatnonzero(np.isfinite(row))
        S = ss.autocov(params, t[:, None] - t[None, :])
        tot += stats.multivariate_normal.logpdf(row[t], mean=np.zeros(len(t)), cov=S)
    return tot


def test_kalman_likelihood_equals_multivariate_normal_with_missing_weeks():
    rng = np.random.default_rng(0)
    Y = rng.standard_normal((6, 25))
    Y[rng.random(Y.shape) < 0.35] = np.nan
    Y[0, :5] = np.nan                 # late starter
    Y[1, 15:] = np.nan                # dropout
    ref = _mvn_loglik(P, Y)
    assert ss.kalman_loglik(P, Y) == pytest.approx(ref, rel=1e-10)
    filt = ss._BatchFilter(Y)
    pm = np.array([[P[k] for k in ss.PARAM_NAMES]])
    assert filt.loglik(pm).sum() == pytest.approx(ref, rel=1e-10)
    # per-person values and a batch of two parameter vectors
    P2 = dict(P, var_u=0.1, phi_a=0.95)
    pm2 = np.array([[P[k] for k in ss.PARAM_NAMES], [P2[k] for k in ss.PARAM_NAMES]])
    out = filt.loglik(pm2)
    assert out.shape == (2, 6)
    assert out[1].sum() == pytest.approx(_mvn_loglik(P2, Y), rel=1e-10)
    assert np.allclose(out[0], ss.kalman_loglik(P, Y, per_person=True))


def test_likelihood_of_nested_models_matches_brute_force():
    rng = np.random.default_rng(1)
    Y = rng.standard_normal((4, 15))
    Y[rng.random(Y.shape) < 0.3] = np.nan
    for p in (dict(P, var_a=0.0, phi_a=0.0), dict(P, var_u=0.0)):
        pm = np.array([[p[k] for k in ss.PARAM_NAMES]])
        assert ss._BatchFilter(Y).loglik(pm).sum() == pytest.approx(_mvn_loglik(p, Y), rel=1e-10)


def test_memory_weights_closed_forms():
    # one past answer k weeks back: weight = r(k), predictive correlation = r(k)
    mw = ss.memory_weights(P, [7])
    r7 = float(ss.implied_r(P, 7))
    assert mw["weights"][0] == pytest.approx(r7)
    assert mw["r"] == pytest.approx(r7)
    assert mw["weight_on_mean"] == pytest.approx(1 - r7)
    # trait + error only: n past answers share equal weight vu / (n*vu + ve)
    q = dict(var_u=0.6, var_a=0.0, var_s=0.0, var_e=0.4, phi_a=0.0, phi_s=0.0)
    mw = ss.memory_weights(q, np.arange(1, 11))
    assert np.allclose(mw["weights"], 0.6 / (10 * 0.6 + 0.4))
    assert ss.weight_share_older_than(mw, 5) == pytest.approx(0.5)
    # more history never predicts worse
    assert ss.memory_weights(P, np.arange(1, 53))["r"] >= ss.memory_weights(P, np.arange(1, 9))["r"]
    with pytest.raises(ValueError):
        ss.memory_weights(P, [0, 1])


def test_memory_weights_match_a_regression_on_simulated_data():
    w = sim.World("x", **{k: P[k] for k in ("var_u", "var_a", "var_s", "var_e", "phi_a", "phi_s")})
    y = sim.simulate_panel(w, 60000, 6, np.random.default_rng(4))
    X, t = y[:, :5], y[:, 5]
    beta = np.linalg.lstsq(X, t, rcond=None)[0]
    mw = ss.memory_weights(P, [5, 4, 3, 2, 1])        # column j is 5-j weeks back
    assert np.allclose(beta, mw["weights"], atol=0.02)
    assert np.corrcoef(X @ beta, t)[0, 1] == pytest.approx(mw["r"], abs=0.01)


def test_rw_noise_lambda_is_the_steady_state_kalman_gain():
    assert ss.rw_noise_lambda(0.0) == 0.0
    assert ss.rw_noise_lambda(1e9) == pytest.approx(1.0, abs=1e-4)
    for q in (0.01, 0.1, 1.0, 5.0):
        p = 1.0                                    # filtered variance / noise variance
        for _ in range(5000):
            pred = p + q
            gain = pred / (pred + 1.0)
            p = (1 - gain) * pred
        assert float(ss.rw_noise_lambda(q)) == pytest.approx(gain, rel=1e-8)
    # the formula in the plan, at q = 1: (sqrt(5) - 1) / 2
    assert float(ss.rw_noise_lambda(1.0)) == pytest.approx((np.sqrt(5) - 1) / 2)


def test_to_wide_and_duplicates():
    df = pd.DataFrame({"uid": ["a", "a", "b"], "week": [3, 5, 4], "value": [1.0, 2.0, 3.0]})
    Y, uids, weeks = ss.to_wide(df)
    assert list(uids) == ["a", "b"] and list(weeks) == [3, 4, 5]
    assert np.isnan(Y[0, 1]) and Y[0, 0] == 1.0 and Y[0, 2] == 2.0 and Y[1, 1] == 3.0
    with pytest.raises(ValueError):
        ss.to_wide(pd.concat([df, df.iloc[[0]]]))


def test_remove_week_effect_mean_and_leave_one_out():
    rng = np.random.default_rng(0)
    n, T = 300, 20
    mu = rng.normal(0, 2, T)
    pers = rng.standard_normal((n, T))
    long = sim.wide_to_long(pers + mu[None, :])
    base = sim.wide_to_long(pers)
    a = ss.remove_week_effect(long, how="mean")
    b = ss.remove_week_effect(base, how="mean")
    assert np.allclose(a["value"], b["value"])                 # mu_t removed exactly
    assert np.allclose(a.groupby("week")["value"].mean(), 0, atol=1e-12)
    loo = ss.remove_week_effect(long, how="loo")
    assert np.allclose(loo["value"], a["value"] * n / (n - 1))
    # weeks with too few answers are dropped
    small = long[(long.week > 0) | (long.uid < "s0003")]
    assert 0 not in set(ss.remove_week_effect(small, min_n=5)["week"])


@pytest.fixture(scope="module")
def drift_fit():
    w = sim.four_worlds()["One-year drift"]
    long = sim.simulate_design(w, np.random.default_rng(7), n_people=300)
    return w, long, ss.fit_with_nested(long)


def test_fit_recovers_one_year_drift(drift_fit):
    w, long, res = drift_fit
    f = res["full"]
    assert f.converged and f.n_people == 300 and f.k == 6
    sh = f.shares
    assert sum(sh.values()) == pytest.approx(1.0)
    assert sh["error"] == pytest.approx(0.20, abs=0.04)
    assert sh["fast"] == pytest.approx(0.23, abs=0.05)
    assert sh["fixed"] + sh["slow"] == pytest.approx(0.57, abs=0.08)
    for k in (1, 13, 52):
        assert float(f.r(k)) == pytest.approx(float(w.r(k)), abs=0.05)
    assert 20 < f.half_life < 140
    s = f.summary()
    assert np.all(s["lo"] <= s["estimate"] + 1e-9) and np.all(s["estimate"] <= s["hi"] + 1e-9)
    assert s.loc["r_1", "hi"] - s.loc["r_1", "lo"] < 0.12


def test_nested_models_are_ordered_and_rejected(drift_fit):
    _, _, res = drift_fit
    assert res["full"].loglik >= res["no_slow"].loglik - 1e-6
    assert res["full"].loglik >= res["no_trait"].loglik - 1e-6
    assert res["no_slow"].k == 4 and res["no_trait"].k == 5
    assert res["no_slow"].params["var_a"] == 0.0 and res["no_trait"].params["var_u"] == 0.0
    assert res["lr_slow"] > 50 and res["p_slow"] < 0.001       # the slow part is clearly there
    assert min(res["bic"], key=res["bic"].get) == "full"


def test_fixed_baseline_world_does_not_need_a_slow_part():
    w = sim.four_worlds()["Fixed baseline"]
    long = sim.simulate_design(w, np.random.default_rng(8), n_people=200)
    res = ss.fit_with_nested(long)
    assert res["lr_slow"] < 12            # no strong evidence for a slow part
    assert res["lr_trait"] > 10           # the fixed part is needed
    assert res["full"].shares["fixed"] == pytest.approx(0.53, abs=0.10)


def test_fit_ignores_a_shared_week_effect():
    w = sim.four_worlds()["Half-year season"]
    rng = np.random.default_rng(9)
    y = sim.simulate_panel(w, 150, 80, rng)
    mu = rng.normal(0, 1.5, 80)
    f0 = ss.fit_statespace(sim.wide_to_long(y), robust=False)
    f1 = ss.fit_statespace(sim.wide_to_long(y + mu[None, :]), robust=False)
    assert f1.loglik == pytest.approx(f0.loglik, rel=1e-9)
    for k in ss.PARAM_NAMES:
        assert f1.params[k] == pytest.approx(f0.params[k], rel=1e-4, abs=1e-6)
