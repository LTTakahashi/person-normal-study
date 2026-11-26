"""End-to-end flows of the later modules, on one simulated study.

These check that the pieces compose the way Modules A, B, E and F will use
them; all data are simulated."""
import numpy as np
import pandas as pd
import pytest

from pnstudy import bootstrap as bs
from pnstudy import forward as fw
from pnstudy import rci, sim, statespace as ss


@pytest.fixture(scope="module")
def study():
    w = sim.four_worlds()["One-year drift"]
    long = sim.simulate_design(w, np.random.default_rng(42), floor=True)
    long["cls"] = fw.to_class(long["value"])
    long["split"] = fw.chronological_split(long)
    return long


def test_module_a_label_exam_flow(study):
    df = study
    train, test = df[df.split == "train"], df[df.split == "test"]
    # forward-only: every person's training weeks precede their test weeks
    assert (train.groupby("uid")["week"].max() < test.groupby("uid")["week"].min()).all()
    lam, _ = fw.choose_lambda(train)
    preds = pd.DataFrame({
        "last": fw.to_class(fw.predict_last(df)),
        "ewm": fw.to_class(np.rint(fw.ewm_predict(df, lam))),
        "everyone_else": fw.to_class(np.rint(fw.loo_week_mean(df))),
    }, index=df.index).loc[test.index]
    preds["id_only"] = fw.id_only(train, test)
    preds["always_normal"] = 0
    tab = fw.score_table(test["cls"].to_numpy(), {c: preds[c].to_numpy() for c in preds})
    assert list(tab.index) == ["last", "ewm", "everyone_else", "id_only", "always_normal"]
    assert tab["n"].min() > 0.95 * len(test)
    # with over half of the variance tied to the person, the person's own
    # history beats what everyone else answered that week
    for own in ("last", "ewm", "id_only"):
        assert tab.loc[own, "balanced_accuracy"] > tab.loc["everyone_else", "balanced_accuracy"] + 0.05
    assert tab.loc["always_normal", "balanced_accuracy"] == pytest.approx(0.25)
    # paired person-bootstrap of the difference between two predictors
    sc = test[["uid", "cls"]].assign(a=preds["ewm"].to_numpy(), b=preds["last"].to_numpy())
    sc = sc[(sc.a >= 0) & (sc.b >= 0)]
    diff = bs.paired_difference(sc, "cls", "a", "b", fw.accuracy, n_boot=200)
    assert diff.loc["a_minus_b", "lo"] <= diff.loc["a_minus_b", "estimate"] <= diff.loc["a_minus_b", "hi"]
    assert diff["n_people"].iloc[0] == sc["uid"].nunique()


def test_module_f_label_budget_flow(study):
    df = study
    y = (df["value"] >= 4).to_numpy().astype(int)          # 'not normal' label
    ba = {}
    for k in (1, 4, 13):
        kept = fw.thin(df, k)
        cf = fw.carry_forward(kept, df)
        ok = cf["baseline"].notna().to_numpy()
        pred = (cf["baseline"].to_numpy() >= 4).astype(int)
        ba[k] = fw.balanced_accuracy(y[ok], pred[ok])
        if k > 1:
            assert cf["baseline_age"].max() >= k and len(kept) < len(df)
        prompts_per_year = 52 / k
        assert prompts_per_year > 0
    assert ba[1] > ba[4] > ba[13] > 0.5                    # asking less often costs accuracy


def test_module_e_alarm_against_reliable_change_flow(study):
    df = study.copy()
    df["term"] = df["week"] // 13
    alarms = rci.two_sd_alarm(df, sd_floor=0.5)
    summ = rci.alarm_summary(alarms, by="term")
    assert {"n_people", "people_any", "weeks_flagged"} <= set(summ.columns)
    assert summ["people_any"].between(0, 1).all()
    means = df.groupby(["uid", "term"])["value"].mean().unstack()
    sd = float(df.groupby("uid")["value"].mean().std())
    out = rci.reliable_change_rate(means[3], means[4], sd=sd, r=0.72)
    assert 0 <= out["rate_rise"] < 0.5 and out["n"] > 50


def test_module_b_bootstrap_fit_plumbing():
    w = sim.four_worlds()["Half-year season"]
    long = sim.simulate_design(w, np.random.default_rng(5), n_people=60, n_weeks=80)
    tab = ss.fit_bootstrap(long, n_boot=3, gaps=(1, 13))
    assert list(tab.index) == ["share_fixed", "share_slow", "share_fast", "share_error",
                               "phi_a", "phi_s", "half_life", "r_1", "r_13"]
    assert (tab["lo"] <= tab["hi"]).all()
