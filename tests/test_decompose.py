import numpy as np
import pandas as pd
import pytest

from pnstudy import decompose as dc


def _three_level_data(rng, n=500, terms=8, weeks=10, r=(0.8, 0.0, -0.5), sd=(1.0, 0.7, 1.2)):
    def pair(shape, rho, s):
        a = rng.standard_normal(shape)
        b = rho * a + np.sqrt(1 - rho ** 2) * rng.standard_normal(shape)
        return a * s, b * s
    px, py = pair((n, 1, 1), r[0], sd[0])
    tx, ty = pair((n, terms, 1), r[1], sd[1])
    wx, wy = pair((n, terms, weeks), r[2], sd[2])
    x, y = px + tx + wx, py + ty + wy
    i, t, w = np.meshgrid(np.arange(n), np.arange(terms), np.arange(weeks), indexing="ij")
    return pd.DataFrame({"uid": i.ravel(), "term": t.ravel(), "week": (t * weeks + w).ravel(),
                         "x": x.ravel(), "y": y.ravel()})


def test_weighted_sum_reproduces_total_correlation_exactly():
    rng = np.random.default_rng(0)
    df = _three_level_data(rng, n=60)
    df = df.sample(frac=0.6, random_state=1)            # unbalanced, weeks missing
    df.loc[df.index[:50], "x"] = np.nan                 # rows with one variable missing
    res = dc.three_level(df, "x", "y")
    tab = res["table"]
    assert list(tab.index) == ["person", "term", "week"]
    assert tab["share_x"].sum() == pytest.approx(1.0, abs=1e-12)
    assert tab["share_y"].sum() == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(tab["weight"], np.sqrt(tab["share_x"] * tab["share_y"]))
    assert res["r_reconstructed"] == pytest.approx(res["r_total"], abs=1e-12)
    d = df.dropna(subset=["x", "y"])
    assert res["n_rows"] == len(d) and res["n_people"] == d["uid"].nunique()
    assert res["r_total"] == pytest.approx(np.corrcoef(d["x"], d["y"])[0, 1])


def test_descriptive_levels_match_direct_means_and_closed_form():
    """The descriptive person-level r IS the correlation of person means, and
    it differs from the latent 0.8 by the carry-over of term and week
    variance into a person mean (closed forms below).  Averaged over six
    simulated datasets; tolerances are about three standard errors."""
    rs, shares = [], []
    for seed in range(100, 106):
        df = _three_level_data(np.random.default_rng(seed))        # latent r = (0.8, 0, -0.5)
        tab = dc.three_level(df, "x", "y")["table"]
        pm = df.groupby("uid")[["x", "y"]].mean()
        assert tab.loc["person", "r"] == pytest.approx(np.corrcoef(pm.x, pm.y)[0, 1], abs=1e-12)
        rs.append(tab["r"].to_numpy())
        shares.append(tab["share_x"].to_numpy())
    r, sh = np.mean(rs, axis=0), np.mean(shares, axis=0)
    vP, vT, vW, nt, nw = 1.0, 0.49, 1.44, 8, 10
    # person mean = P + mean of 8 term parts + mean of 80 week parts
    r_person = (0.8 * vP - 0.5 * vW / (nt * nw)) / (vP + vT / nt + vW / (nt * nw))
    # term part = term mean - person mean: T plus the term's mean week part
    r_term = (-0.5 * vW / nw) / (vT + vW / nw)
    assert r_person == pytest.approx(0.733, abs=1e-3) and r_term == pytest.approx(-0.114, abs=1e-3)
    assert r[0] == pytest.approx(r_person, abs=0.03)
    assert r[1] == pytest.approx(r_term, abs=0.02)
    assert r[2] == pytest.approx(-0.5, abs=0.01)
    tot = vP + vT + vW
    expect = np.array([vP + vT / nt + vW / (nt * nw), (vT + vW / nw) * (1 - 1 / nt),
                       vW * (1 - 1 / nw)]) / tot
    assert expect.sum() == pytest.approx(1.0)
    assert np.allclose(sh, expect, atol=0.02)


def test_corrected_columns_recover_the_latent_levels():
    est = []
    for seed in range(6):
        df = _three_level_data(np.random.default_rng(100 + seed))
        df = df.sample(frac=0.75, random_state=seed)          # unbalanced
        est.append(dc.three_level(df, "x", "y")["table"][["share_x_adj", "share_y_adj", "r_adj"]].to_numpy())
    m = np.mean(est, axis=0)                                  # rows: person, term, week
    tot = 1.0 + 0.49 + 1.44
    assert np.allclose(m[:, 0], np.array([1.0, 0.49, 1.44]) / tot, atol=0.02)
    assert np.allclose(m[:, 1], np.array([1.0, 0.49, 1.44]) / tot, atol=0.02)
    assert np.allclose(m[:, 2], [0.8, 0.0, -0.5], atol=0.04)
    assert np.allclose(np.array(est)[:, :, 0].sum(axis=1), 1.0)


def test_corrected_columns_are_nan_when_a_level_is_missing():
    df = pd.DataFrame({"uid": [0, 0, 1, 1], "term": [0, 0, 0, 0],
                       "x": [1.0, 2.0, 3.0, 5.0], "y": [2.0, 1.0, 4.0, 4.5]})
    res = dc.three_level(df, "x", "y")                 # one term per person: no term level
    assert res["table"]["r_adj"].isna().all()
    assert res["r_reconstructed"] == pytest.approx(res["r_total"])


def test_opposite_signs_can_cancel_in_the_total():
    rng = np.random.default_rng(2)
    df = _three_level_data(rng, n=300, r=(0.9, 0.0, -0.9), sd=(1.0, 0.01, 1.0))
    res = dc.three_level(df, "x", "y")
    assert abs(res["r_total"]) < 0.1
    assert res["table"].loc["person", "r"] > 0.8 and res["table"].loc["week", "r"] < -0.8


def test_leave_one_out_hand_example():
    df = pd.DataFrame({"uid": list("abc") * 2, "week": [0] * 3 + [1] * 3, "cohort": 1,
                       "value": [1.0, 2.0, 6.0, 4.0, 4.0, 10.0]})
    out = dc.remove_shared_calendar(df, "value", min_others=1)
    assert np.allclose(out, [1 - 4, 2 - 3.5, 6 - 1.5, 4 - 7, 4 - 7, 10 - 4])
    assert dc.remove_shared_calendar(df, "value", min_others=5).isna().all()


def test_shared_calendar_is_removed_within_cohort():
    rng = np.random.default_rng(3)
    n, T = 80, 30
    i, t = np.meshgrid(np.arange(n), np.arange(T), indexing="ij")
    cohort = (i >= n // 2).astype(int)
    personal = rng.standard_normal((n, T))
    cal = rng.normal(0, 3, (2, T))                       # a different calendar per cohort
    df = pd.DataFrame({"uid": i.ravel(), "week": t.ravel(), "cohort": cohort.ravel(),
                       "v": (personal + cal[cohort, t]).ravel(), "p": personal.ravel()})
    df = df.sample(frac=0.8, random_state=0)
    a = dc.remove_shared_calendar(df, "v")
    b = dc.remove_shared_calendar(df, "p")
    assert np.allclose(a, b)                             # calendar gone exactly
    # pooling the cohorts would leave the cohort-specific calendar in
    c = dc.remove_shared_calendar(df, "v", cohort=None)
    assert not np.allclose(c, b)
    both = dc.remove_shared_calendar(df, ["v", "p"])
    assert list(both.columns) == ["v", "p"] and both.index.equals(df.index)


def test_shared_calendar_removal_lowers_a_calendar_driven_term_link():
    rng = np.random.default_rng(4)
    n, terms, weeks = 100, 8, 10
    df = _three_level_data(rng, n=n, terms=terms, weeks=weeks, r=(0.0, 0.0, 0.0))
    season = rng.normal(0, 1.5, terms)[df["term"].to_numpy()]     # shared by everyone
    df["x"] += season
    df["y"] += season
    df["cohort"] = 0
    raw = dc.three_level(df, "x", "y")["table"].loc["term", "r"]
    df[["x", "y"]] = dc.remove_shared_calendar(df, ["x", "y"])
    clean = dc.three_level(df, "x", "y")["table"].loc["term", "r"]
    assert raw > 0.6 and abs(clean) < 0.1
