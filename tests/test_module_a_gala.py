import numpy as np
import pandas as pd
import pytest

from pnstudy import gala_sample as gs
from pnstudy import module_a_gala as mg
from pnstudy import sim

CUTS = gs.CUTSETS["primary_0-2"]


@pytest.fixture(scope="module")
def simrec():
    A, P = gs.simulate_inputs(np.random.default_rng(5), n_people=30, n_weeks=200, n_constant=0)
    rec = gs.keep_people(gs.make_records(A, P, "a"), min_records=160)
    return A, P, rec


def test_predictions_use_only_earlier_records(simrec):
    A, P, rec = simrec
    Pr = mg.prepare(rec, A, CUTS)
    t = Pr["target"]
    # last = previous record's total
    prev = rec.groupby("uid").total.shift(1).to_numpy()
    assert np.allclose(Pr["prev_tot"][t], prev[t])
    # changing the target value leaves every forward prediction unchanged
    i = int(np.nonzero(t)[0][50])
    rec2 = rec.copy()
    rec2.loc[i, "total"] = 12 - rec2.loc[i, "total"]
    A2 = A.copy()
    j = A2.index[(A2.uid == rec.uid[i]) & (pd.to_datetime(A2.date).dt.normalize() == rec.date[i])]
    A2.loc[j, "phq4_total"] = rec2.loc[i, "total"]
    Pr2 = mg.prepare(rec2, A2, CUTS)
    for k in ("prev_tot", "id_run"):
        assert Pr[k][i] == Pr2[k][i]
    assert np.allclose(Pr["levels"][i], Pr2["levels"][i])
    assert Pr["loo4"][i] == Pr2["loo4"][i] or (np.isnan(Pr["loo4"][i]) and np.isnan(Pr2["loo4"][i]))


def test_running_mode():
    cls = np.array([0, 1, 1, 0, 2, 2, 2, 0])
    codes = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    out = mg._running_mode(cls, codes)
    assert out.tolist() == [-1, 0, 0, 1, 0, -1, 2, 2]   # tie (1 each) -> lower class 0


def test_louo_lambda_excludes_user():
    sse = np.array([[10.0, 0.0], [1.0, 5.0], [1.0, 5.0]])
    cnt = np.array([1.0, 1.0, 1.0])
    k = mg.louo_lambda(sse, cnt)
    assert k.tolist() == [0, 1, 1]       # user 0's own error does not decide user 0's weight


def test_louo_best_excludes_user():
    acc = {"last": np.array([1.0, 0.0, 0.0]), "loo_week4": np.zeros(3), "id_only": np.zeros(3)}
    ewm = np.array([[0.5], [0.5], [0.5]])
    choice, best = mg.louo_best(acc, ewm, np.zeros(3, int))
    names = [mg.ELIGIBLE[c] for c in choice]
    assert names[0] == "ewm" and best[0] == 0.5          # 'last' only looks good because of user 0
    assert names[1] == "ewm" or names[1] == "last"


def test_markov_value_rules():
    rec = pd.DataFrame({"uid": "x", "idx": range(9), "date": pd.date_range("2019-01-01", periods=9, freq="7D"),
                        "total": [0, 3, 0, 3, 0, 3, 0, 3, 0]})
    cuts = gs.CUTSETS["primary_0-2"]
    m = mg.markov_value(rec, cuts, "class", k=2)
    # classes alternate 0,1; context (0,1) first seen at t=2 -> fallback previous; later learned -> 0
    assert m[1] == 0 and m[2] == 1                   # fallbacks: previous state
    assert m[4] == 0 and m[5] == 1                   # learned alternation
    assert m[0] == -1


def test_verdict_rules_and_combined():
    assert mg.gala_verdict(0.76, 0.73, 0.79)["verdict"] == "held"
    assert mg.gala_verdict(0.70, 0.68, 0.72)["verdict"] == "failed"
    assert mg.gala_verdict(0.74, 0.70, 0.78)["verdict"] == "undetermined"   # gap 0.037, interval spans 0
    assert mg.gala_verdict(0.75, 0.74, 0.76)["verdict"] == "undetermined"   # gap 0.027 <= 0.03
    assert mg.combined_q1("held", "held") == "held"
    assert mg.combined_q1("held", "failed") == "failed"
    assert mg.combined_q1("held", "undetermined") == "undetermined"


def test_run_gala_aggregate(simrec):
    A, P, rec = simrec
    r = mg.run_gala(rec, A, CUTS, n_boot=100, n_splits=20)
    b = r["boot"]
    for nm in ("best", "last", "ewm", "loo_week4", "id_only", "loo_target", "always_normal", "markov_class_k4"):
        assert 0 <= b.loc[nm, "estimate"] <= 1 and b.loc[nm, "lo"] <= b.loc[nm, "hi"]
    assert (b.n_people == rec.uid.nunique()).all()
    assert r["n_samples"] == int(gs.window_targets(rec).sum())
    assert b.loc["best", "estimate"] >= b.loc["always_normal", "estimate"]
    sp = r["spread"]
    assert set(["best", "ewm"]) <= set(sp.predictor) and (sp.n_test_users == round(32 / 121 * 30)).all()
    assert r["verdict"]["verdict"] in ("held", "failed", "undetermined")
    assert "uid" not in sp.columns


def test_history_beats_always_normal_in_fixed_world():
    A, P = gs.simulate_inputs(np.random.default_rng(8), n_people=30, n_weeks=200, n_constant=0,
                              world=sim.four_worlds()["Fixed baseline"])
    rec = gs.keep_people(gs.make_records(A, P, "a"), min_records=160)
    r = mg.run_gala(rec, A, CUTS, n_boot=50, n_splits=10, exploratory=False)
    b = r["boot"]
    assert b.loc["ewm", "estimate"] > b.loc["always_normal", "estimate"]
    assert b.loc["ewm", "estimate"] > b.loc["loo_week4", "estimate"]


def test_write_full_outputs_aggregate(tmp_path):
    A, P = gs.simulate_inputs(np.random.default_rng(9), n_people=25, n_weeks=190)
    S = dict(counts=gs.definition_counts(A, P), chosen="a", why="test")
    mg.write_full(A, P, S, str(tmp_path), n_boot=30, n_splits=5)
    for f in ("label_exam_gala.csv", "sample_match.csv", "split_spread.csv", "run_meta.csv"):
        txt = (tmp_path / f).read_text()
        assert "p0" not in txt and ",uid" not in txt and "uid," not in txt
    ex = pd.read_csv(tmp_path / "label_exam_gala.csv")
    assert (ex[ex.quantity.str.contains("markov|correlation")].role == "EXPLORATORY").all()
