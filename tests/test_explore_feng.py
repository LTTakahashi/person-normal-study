"""pnstudy.explore_feng (N7 of Amendment 2) on simulated data only."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pnstudy import explore_feng as ef
from pnstudy import forward as fw
from pnstudy import module_a as ma

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("simulate_input", ROOT / "scripts" / "feng" / "simulate_input.py")
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)

CAL = ROOT / "data" / "derived" / "calendar_terms.csv"


@pytest.fixture(scope="module")
def sim_file(tmp_path_factory):
    p = tmp_path_factory.mktemp("feng") / "sim.csv"
    sim.simulate(users=30, weeks=70, signal=0.0, seed=3).to_csv(p, index=False)
    return str(p)


@pytest.fixture(scope="module")
def samples(sim_file):
    return ef.read_samples(sim_file)


def fake_pred(test, columns, rng=None):
    """Driver-format predictions built from columns of ``test``: {(model, window): column or array}."""
    rows = []
    for (model, window), col in columns.items():
        yp = test[col].to_numpy() if isinstance(col, str) else np.asarray(col)
        rows.append(pd.DataFrame({"model": model, "test_window": window, "uid": test["uid"], "eval_day": test["eval_day"],
                                  "label": test["y"], "y_pred": yp}))
    return pd.concat(rows, ignore_index=True)


def test_read_samples_and_structure(sim_file, samples):
    assert samples["uid"].nunique() == 30 and set(samples["split"]) == {"train", "val", "test"}
    assert (samples["n_days"] == 14).all()
    s = ef.structure(samples, 35).set_index("quantity")
    assert s.loc["users", "file"] == 30 and s.loc["users", "matches_paper"] == "NO"
    assert s.loc["feature columns", "matches_paper"] == "yes"
    assert s.loc["users whose split is in time order", "file"] == 30
    assert s.loc["test samples", "file"] == (samples["split"] == "test").sum()


def test_ladder_equals_the_registered_label_exam(samples):
    test, info = ef.ladder(samples)
    answers = pd.DataFrame({"uid": samples["uid"], "date": samples["eval_day"], "phq4_total": samples["total"]})
    ref = ma.run_label_exam(samples, samples["split"].to_numpy(), answers, None, ef.CUTS, n_boot=20, with_sensing=False)
    assert info["best"] == ref["best"] and info["lambda_fit"] == ref["lambda_fit"]
    rt = ref["test"].set_index("predictor")
    for nm in ("last", "ewm", "id_only", "always_normal", "loo_prev"):
        assert fw.accuracy(test["y"], test[nm]) == pytest.approx(rt.loc[nm, "accuracy"], abs=1e-12)


def test_last_answer_is_forward_only(samples):
    test, _ = ef.ladder(samples)
    s = samples.copy()
    s["cls"] = fw.to_class(s["total"].to_numpy(float), ef.CUTS)
    checked = 0
    for r in test.sample(60, random_state=0).itertuples():
        past = s[(s["uid"] == r.uid) & (s["eval_day"] <= r.eval_day - pd.Timedelta(days=7))]
        if len(past):
            assert r.last == past.sort_values("eval_day")["cls"].iloc[-1]
            checked += 1
    assert checked > 30


def test_date_fields_on_the_registrar_calendar():
    terms = ef.read_terms(CAL)
    f17 = terms[terms["term"] == "2017F"].iloc[0]
    days = pd.to_datetime([f17.classes_begin, f17.classes_end, f17.classes_end + pd.Timedelta(days=1), f17.exam_end + pd.Timedelta(days=2),
                           "2020-03-15", "2020-03-16", "2021-09-12", "2021-09-13"])
    d = ef.date_fields(days, terms)
    assert d["date_in_term"].tolist()[:4] == [1, 1, 0, 0] and d["date_exam"].tolist()[:4] == [0, 0, 1, 0]
    assert d["date_break"].tolist()[3] == 1 and d["date_week_of_term"].tolist()[0] == 1 and d["date_week_of_term"].tolist()[3] == 0
    assert d["date_remote"].tolist()[4:] == [0, 1, 1, 0] and d["date_post_return"].tolist()[4:] == [0, 0, 0, 1]
    dow = d[[f"date_dow_{k}" for k in range(7)]].to_numpy()
    assert (dow.sum(axis=1) == 1).all() and dow[5, 0] == 1          # 16 Mar 2020 was a Monday
    assert (d[["date_in_term", "date_exam", "date_break"]].sum(axis=1) == 1).all()


def test_period_dates_match_the_table_builder():
    bpw = pytest.importorskip("pnstudy.data.build_person_week")
    assert ef.PERIOD_REMOTE_FROM == bpw.PERIOD_REMOTE_FROM and ef.PERIOD_RETURN_FROM == bpw.PERIOD_RETURN_FROM


def test_variants_change_only_the_feature_columns(sim_file, tmp_path):
    src = pd.read_csv(sim_file)
    keep = ["uid", "eval_day", "day", "eval_score", "split", "window_len"]
    c = tmp_path / "const.csv"
    feats = ef.write_variant(sim_file, str(c), "constant")
    dc = pd.read_csv(c)
    assert len(feats) == 35 and (dc[feats] == 0).all().all() and dc[keep].equals(src[keep]) and list(dc.columns) == list(src.columns)
    d = tmp_path / "dates.csv"
    new = ef.write_variant(sim_file, str(d), "dates", str(CAL))
    dd = pd.read_csv(d)
    assert len(new) == 13 and dd[keep].equals(src[keep]) and ef.feature_columns(dd.columns) == new
    assert dd.groupby("day")[new].nunique().max().max() == 1          # a date field depends on the day only
    assert ef.read_samples(str(d)).equals(ef.read_samples(sim_file))
    with pytest.raises(ValueError):
        ef.write_variant(sim_file, str(d), "dates")


def test_attach_released_refuses_misaligned_predictions(samples):
    test, _ = ef.ladder(samples)
    good = fake_pred(test, {("MLP", 7): "ewm", ("MLP", 14): "last", ("MLP", 10): "last"})
    out = ef.attach_released(test, good.sample(frac=1, random_state=1), "original", True)
    assert (out["original|id|MLP|w7"] == test["ewm"]).all() and "original|id|MLP|w10" not in out
    with pytest.raises(ValueError):
        ef.attach_released(test, good.iloc[5:], "original", True)
    wrong = good.copy()
    wrong.loc[0, "label"] = (wrong.loc[0, "label"] + 1) % 4
    with pytest.raises(ValueError):
        ef.attach_released(test, wrong, "original", True)


def test_verdict_rule():
    def q(lo, hi):
        return dict(accuracy=(lo + hi) / 2, accuracy_lo=lo, accuracy_hi=hi)
    assert ef.verdict(q(0.01, 0.08), q(-0.03, 0.01), q(-0.02, 0.015))["verdict"] == "supports the reading"
    assert ef.verdict(q(-0.09, -0.03), q(-0.03, 0.01), q(-0.02, 0.01))["verdict"] == "counts against the reading"
    assert ef.verdict(q(0.01, 0.08), q(0.005, 0.04), q(-0.02, 0.01))["verdict"] == "counts against the reading"
    assert ef.verdict(q(0.01, 0.08), q(-0.01, 0.03), q(-0.02, 0.01))["verdict"] == "not settled"
    assert ef.verdict(q(-0.03, 0.04), q(-0.03, 0.01), q(-0.02, 0.01))["verdict"] == "not settled"


def test_best_released_ignores_other_variants_and_seeds():
    s = pd.DataFrame({"predictor": ["ewm", "original|id|MLP|w7", "original|id|SVM|w14", "dates|id|SVM|w14", "original|id|MLP|w7|seed43"],
                      "accuracy": [0.9, 0.60, 0.65, 0.99, 0.98], "macro_f1": [0.5] * 5})
    assert ef.best_released(s) == "original|id|SVM|w14"
    assert ef.counterpart("original|id|SVM|w14", "constant") == "constant|id|SVM|w14"


def planted(samples, features_help: bool, rng):
    """Synthetic 'released' predictions: an identity-only model for every variant; with ``features_help`` the model
    on the original features also gets half of the id-only errors right."""
    test, _ = ef.ladder(samples)
    idp = test["id_only"].to_numpy()
    better = idp.copy()
    wrong = np.flatnonzero(idp != test["y"].to_numpy())
    fix = rng.choice(wrong, size=len(wrong) // 2, replace=False)
    better[fix] = test["y"].to_numpy()[fix]
    orig = better if features_help else idp
    cols = lambda a: {("MLP", 7): a, ("MLP", 14): a}
    return {("original", True, 42): fake_pred(test, cols(orig)), ("constant", True, 42): fake_pred(test, cols(idp)),
            ("dates", True, 42): fake_pred(test, cols(idp))}


def test_analyse_returns_against_when_features_help_and_supports_when_not(samples):
    rng = np.random.default_rng(0)
    res = ef.analyse(samples, planted(samples, True, rng), n_boot=200)
    p = res["pairs"].set_index("quantity")
    assert p.loc["Q7.2 original features minus constant features, best released model", "accuracy_lo"] > 0
    assert res["verdict"]["verdict"] == "counts against the reading"
    res0 = ef.analyse(samples, planted(samples, False, rng), n_boot=200)
    p0 = res0["pairs"].set_index("quantity")
    assert p0.loc["Q7.2 original features minus constant features, best released model", "accuracy"] == 0
    assert p0.loc["Q7.1 best no-sensor minus best released model", "accuracy"] >= 0
    assert res0["verdict"]["verdict"] in ("supports the reading", "not settled")
    assert res0["verdict"]["q72_supports"] and res0["verdict"]["q73_supports"]
    att, att0 = res["attribution"], res0["attribution"]
    assert len(att) == 4 and set(att["compared_with"]) == {"constant", "dates"} and (att["n_people"] == 30).all()
    assert att["interval_above_zero"].all() and not att0["interval_above_zero"].any() and (att0["accuracy_difference"] == 0).all()


def test_outputs_are_aggregate(samples, sim_file, tmp_path):
    rng = np.random.default_rng(1)
    preds = planted(samples, False, rng)
    pd_dir = tmp_path / "pred"
    pd_dir.mkdir()
    for (variant, with_id, seed), df in preds.items():
        df.to_csv(pd_dir / f"pred_{variant}_{'id' if with_id else 'noid'}_dl.csv", index=False)
    out = tmp_path / "out"
    assert ef.main(["--data", sim_file, "--pred-dir", str(pd_dir), "--out", str(out), "--n-boot", "50"]) == 0
    uids = set(samples["uid"])
    for f in out.iterdir():
        text = f.read_text()
        assert not any(u in text for u in uids), f.name
        if f.suffix == ".csv" and f.name in ("scores.csv", "paired_differences.csv", "attribution_all_models.csv"):
            assert (pd.read_csv(f)["n_people"] == 30).all()
    assert "Result by the amendment's rule" in (out / "q7_verdict.md").read_text()
