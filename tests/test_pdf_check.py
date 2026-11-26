import numpy as np
import pytest

from pnstudy import pdf_check as pc
from pnstudy import sim


def test_binary_balanced_accuracy_closed_forms():
    assert pc.binary_ba(0.0) == pytest.approx(0.5, abs=1e-6)
    assert pc.binary_ba(0.999999) == pytest.approx(1.0, abs=2e-3)
    # median split: accuracy = 1/2 + asin(rho)/pi
    for rho in (0.3, 0.72):
        assert pc.binary_ba(rho, p_pos=0.5) == pytest.approx(0.5 + np.arcsin(rho) / np.pi, abs=1e-5)


def test_binary_balanced_accuracy_matches_monte_carlo():
    rng = np.random.default_rng(0)
    rho, n = 0.64, 400_000
    y = rng.standard_normal(n)
    p = 0.8 * (rho * y + np.sqrt(1 - rho ** 2) * rng.standard_normal(n))
    lab = y > np.quantile(y, 0.62)
    for pred, kw in ((p > np.quantile(p, 0.62), {}),
                     (p > np.quantile(y, 0.62), {"pred_sd": 0.8})):
        ba = 0.5 * ((pred & lab).sum() / lab.sum() + (~pred & ~lab).sum() / (~lab).sum())
        assert pc.binary_ba(rho, **kw) == pytest.approx(ba, abs=0.004)


def test_window_mean_stats_against_simulation():
    w = sim.four_worlds()["One-year drift"]
    y = sim.simulate_panel(w, 40000, 70, np.random.default_rng(1))
    base = y[:, 10:18].mean(axis=1)                      # last baseline week 17
    rho, sd = pc.window_mean_stats(w, age=52)            # target week 69
    assert np.corrcoef(base, y[:, 69])[0, 1] == pytest.approx(rho, abs=0.012)
    assert base.std() == pytest.approx(sd, abs=0.01)


def test_table_reproduces_the_plan_where_no_class_shares_are_needed():
    df = pc.build_table(mc=False)
    prim = df[df.reading == "primary"]
    assert prim["within_0_02"].all()
    by = prim.set_index(["quantity", "world"])["our_value"]
    assert by[("retest at year three (lowest world)", "No fixed baseline")] == pytest.approx(0.2265, abs=1e-3)
    assert by[("weight an answer over a year old deserves", "Fixed baseline")] == pytest.approx(0.31, abs=0.01)
    assert (df[df.reading == "by construction"]["our_value"] == 0.72).all()


def test_repeat_last_exact_matches_simulation():
    w = sim.four_worlds()["Half-year season"]
    mc = pc.four_class_mc(w, pc.CLASS_SHARES, np.random.default_rng(2), n_people=6000)
    assert pc.repeat_last_exact(0.72, pc.CLASS_SHARES) == pytest.approx(mc["repeat_last"], abs=0.006)
    assert mc["always_normal"] == pytest.approx(pc.CLASS_SHARES[0], abs=0.01)
