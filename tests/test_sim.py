import numpy as np
import pytest

from pnstudy import sim


def test_four_worlds_match_plan_inputs():
    W = sim.four_worlds()
    assert list(W) == list(sim.WORLD_ORDER)
    for w in W.values():
        assert w.total == pytest.approx(1.0)
        assert w.var_e == pytest.approx(0.20)
        assert float(w.r(1)) == pytest.approx(0.72, abs=1e-12)      # solved exactly
        assert float(w.r(15)) == pytest.approx(0.53, abs=0.006)     # follows from rounded shares
        assert 0 < w.phi_s < 1
    assert np.isnan(W["Fixed baseline"].half_life)
    assert W["Half-year season"].half_life == pytest.approx(26)
    assert W["One-year drift"].half_life == pytest.approx(52)
    assert W["No fixed baseline"].half_life == pytest.approx(115)
    # year-three retest: 0.53 down to 0.23 (plan pages 1 and 12)
    assert float(W["Fixed baseline"].r(156)) == pytest.approx(0.53, abs=0.005)
    assert float(W["No fixed baseline"].r(156)) == pytest.approx(0.23, abs=0.005)


def test_autocov_closed_form():
    w = sim.World("x", 0.3, 0.2, 0.3, 0.2, 0.9, 0.5)
    assert float(w.autocov(0)) == pytest.approx(1.0)
    assert float(w.autocov(2)) == pytest.approx(0.3 + 0.2 * 0.81 + 0.3 * 0.25)
    assert float(w.r(-2)) == pytest.approx(float(w.r(2)))


@pytest.mark.parametrize("name", sim.WORLD_ORDER)
def test_simulated_panel_has_the_model_autocorrelation(name):
    w = sim.four_worlds()[name]
    rng = np.random.default_rng(3)
    y = sim.simulate_panel(w, 4000, 120, rng)
    assert y.var() == pytest.approx(1.0, abs=0.05)
    # stationarity from week 0: first and last week have the same variance
    assert y[:, 0].var() == pytest.approx(y[:, -1].var(), abs=0.1)
    for k in (1, 15, 52, 100):
        emp = np.corrcoef(y[:, :-k].ravel(), y[:, k:].ravel())[0, 1]
        assert emp == pytest.approx(float(w.r(k)), abs=0.03)


def test_week_effect_is_added():
    w = sim.four_worlds()["Fixed baseline"]
    mu = np.linspace(-1, 1, 30)
    y = sim.simulate_panel(w, 5000, 30, np.random.default_rng(0), mu_t=mu)
    assert np.allclose(y.mean(axis=0), mu, atol=0.06)


def test_phq4_transform_shares():
    tr = sim.PHQ4Transform.from_shares()
    pmf = tr.pmf()
    assert pmf.sum() == pytest.approx(1.0)
    assert pmf[0] == pytest.approx(0.34, abs=1e-9)
    assert pmf[:4].sum() == pytest.approx(0.715, abs=1e-9)
    z = np.random.default_rng(1).standard_normal(200_000)
    s = tr(z)
    assert set(np.unique(s)) <= set(range(13))
    assert (s == 0).mean() == pytest.approx(0.34, abs=0.005)
    assert (s <= 3).mean() == pytest.approx(0.715, abs=0.005)


def test_transformed_corr_limits_and_monte_carlo():
    tr = sim.PHQ4Transform.from_shares()
    assert sim.transformed_corr(0.0, tr)[0] == pytest.approx(0.0, abs=1e-6)
    assert sim.transformed_corr(1.0, tr)[0] == 1.0
    vals = sim.transformed_corr(np.array([0.2, 0.5, 0.72, 0.9]), tr)
    assert np.all(np.diff(vals) > 0)
    assert np.all(vals < np.array([0.2, 0.5, 0.72, 0.9]))          # the floor attenuates
    rng = np.random.default_rng(5)
    z1 = rng.standard_normal(400_000)
    z2 = 0.72 * z1 + np.sqrt(1 - 0.72 ** 2) * rng.standard_normal(400_000)
    mc = np.corrcoef(tr(z1), tr(z2))[0, 1]
    assert vals[2] == pytest.approx(mc, abs=0.005)


def test_design_shape_missingness_and_dropout():
    w = sim.four_worlds()["One-year drift"]
    rng = np.random.default_rng(11)
    long, Y, cohort = sim.simulate_design(w, rng, n_people=400, return_wide=True)
    assert list(long.columns) == ["uid", "week", "value", "cohort"]
    assert Y.shape == (400, 252)
    assert (cohort == 0).sum() == 200 and (cohort == 1).sum() == 200
    # second cohort starts one year (52 weeks) later
    first = long.groupby("cohort")["week"].min()
    assert first[0] <= 2 and 52 <= first[1] <= 54
    # no person is followed for more than 200 weeks
    span = long.groupby("uid")["week"].agg(lambda s: s.max() - s.min() + 1)
    assert span.max() <= 200
    # about 60% reach the end (an answer in their last 12 scheduled weeks)
    start = np.where(cohort == 0, 0, 52)
    last = np.array([np.flatnonzero(np.isfinite(r)).max() for r in Y]) - start
    assert (last >= 188).mean() == pytest.approx(0.60, abs=0.08)
    # a quarter of the weeks before dropout are missing
    obs_rate = np.mean([np.isfinite(r[s:s + l + 1]).mean() for r, s, l in zip(Y, start, last)])
    assert obs_rate == pytest.approx(0.75, abs=0.02)


def test_design_floor_gives_integers_with_a_third_zeros():
    w = sim.four_worlds()["Half-year season"]
    long = sim.simulate_design(w, np.random.default_rng(2), n_people=400, floor=True)
    v = long["value"].to_numpy()
    assert np.all(v == np.round(v)) and v.min() == 0 and v.max() <= 12
    assert (v == 0).mean() == pytest.approx(0.34, abs=0.04)
