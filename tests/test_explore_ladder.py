"""Tests for pnstudy.explore_ladder (Amendment 2, N1-N3) on simulated data
only.  No real data is read.  Bootstraps use at most 200 draws."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pnstudy import bootstrap as bs
from pnstudy import explore_ladder as el
from pnstudy import feng_sample as fs
from pnstudy import forward as fw
from pnstudy import gala_sample as gs
from pnstudy import module_a as ma

ROOT = Path(el.__file__).resolve().parents[2]
CUTS = fs.CUTSETS[el.PRIMARY]
NB = 200


def _load(tmp, **kw):
    """Simulated tables written as the real build writes them, then read
    back through the module's loader (the real-data code path)."""
    T = el.simulate_tables(**kw)
    el.write_tables(T, tmp)
    return el.load_tables(tmp), T


# ------------------------------------------------------------------ worlds
@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """40 people, one cohort, no planted effect."""
    tabs, T = _load(tmp_path_factory.mktemp("small"), seed=3, n_people=40, n_weeks=120, starts=("2018-09-10",))
    return tabs, T


@pytest.fixture(scope="module")
def feng_null(tmp_path_factory):
    """No link between features and the PHQ-4; features move with the calendar."""
    tabs, _ = _load(tmp_path_factory.mktemp("fnull"), seed=2, n_people=130, n_weeks=235,
                    break_shift=1.0, remote_shift=0.6)
    prep = el.feng_prepare(tabs["answers"], tabs["person_day"], tabs["terms"])
    cache = {}
    n1 = el.run_n1(prep, tabs["answers"], n_boot=NB, cache=cache)
    n3 = el.run_n3(prep, tabs["answers"], tabs["person_day"], n_boot=NB, cache=cache, with_gala=False)
    return n1, n3


@pytest.fixture(scope="module")
def feng_planted(tmp_path_factory):
    """Sedentary time carries the person's PHQ-4 deviation near the target day."""
    tabs, _ = _load(tmp_path_factory.mktemp("fplant"), seed=5, n_people=60, n_weeks=235,
                    feature_link=3.0, feature_lead_days=10, break_shift=1.0, remote_shift=0.6)
    prep = el.feng_prepare(tabs["answers"], tabs["person_day"], tabs["terms"])
    cache = {}
    n1 = el.run_n1(prep, tabs["answers"], n_boot=NB, cache=cache)
    n3 = el.run_n3(prep, tabs["answers"], tabs["person_day"], n_boot=NB, cache=cache)
    return n1, n3


@pytest.fixture(scope="module")
def decode_worlds(tmp_path_factory):
    out = {}
    for name, kw in (("null", dict(seed=7)), ("planted", dict(seed=8, break_shift=1.0, remote_shift=0.6))):
        tabs, _ = _load(tmp_path_factory.mktemp("n2" + name), n_people=40, n_weeks=125, starts=("2018-09-10",),
                        **kw)
        out[name] = el.run_n2(tabs["pw"], tabs["person_day"], tabs["terms"], n_boot=NB, log=lambda s: None,
                              tasks=("break_vs_in_term", "remote_vs_pre_remote"),
                              strata=("within_platform", "android"))
    return out


# ------------------------------------------------------------- unit: rules
def test_rules_follow_the_amendment():
    assert el.n1_rule((-0.01, 0.019), (-0.02, 0.01))[0] == el.SUPPORTS
    assert el.n1_rule((-0.01, 0.02), (-0.02, 0.01))[0] == el.NOT_SETTLED          # +0.02 is not below +0.02
    assert el.n1_rule((0.001, 0.05), (-0.02, 0.01))[0] == el.AGAINST              # either wholly above 0
    assert el.n1_rule((-0.02, 0.01), (0.001, 0.05))[0] == el.AGAINST
    assert el.n1_rule((0.001, 0.015), (0.002, 0.010))[0] == el.AGAINST            # both rules met -> against (L3)
    assert el.n1_rule((0.0, 0.03), (-0.02, 0.01))[0] == el.NOT_SETTLED            # 0 is not wholly above 0
    assert el.n1_rule((np.nan, np.nan), (-0.02, 0.01))[0] == el.NOT_SETTLED
    ok = {"break": (0.71, 0.80), "remote": (0.90, 0.95)}
    assert el.n2_rule(ok)[0] == el.SUPPORTS
    assert el.n2_rule({"break": (0.70, 0.80), "remote": (0.90, 0.95)})[0] == el.NOT_SETTLED
    assert el.n2_rule({"break": (0.45, 0.59), "remote": (0.90, 0.95)})[0] == el.AGAINST
    assert el.n2_rule({"break": (0.45, 0.60), "remote": (0.90, 0.95)})[0] == el.NOT_SETTLED
    assert el.n2_rule({"break": (np.nan, np.nan), "remote": (0.90, 0.95)})[0] == el.NOT_SETTLED
    assert el.n3_rule(-0.02, 0.029)[0] == el.SUPPORTS
    assert el.n3_rule(-0.02, 0.03)[0] == el.NOT_SETTLED
    assert el.n3_rule(0.001, 0.02)[0] == el.AGAINST
    assert el.n3_rule(0.01, 0.09)[0] == el.AGAINST
    assert el.n3_rule(np.nan, np.nan)[0] == el.NOT_SETTLED


def test_finish_blanks_small_rows_and_refuses_ids():
    t = pd.DataFrame({"analysis": "N9", "predictor": ["a", "b"], "estimate": [0.5, 0.6], "lo": [0.4, 0.5],
                      "hi": [0.6, 0.7], "n_people": [9, 10], "n_samples": [50, 60], "model_chosen": ["lr", "gbt"]})
    f = el.finish(t)
    assert f["suppressed_lt10_people"].tolist() == [True, False]
    assert f.loc[0, ["estimate", "lo", "hi"]].isna().all() and f.loc[0, "model_chosen"] is None
    assert f.loc[0, "n_samples"] == 50 and f.loc[1, "estimate"] == 0.6 and f.loc[1, "model_chosen"] == "gbt"
    with pytest.raises(ValueError):
        el.finish(t.assign(uid=["x", "y"]))
    with pytest.raises(ValueError):
        el.finish(t.assign(note=["0123456789abcdef0123456789abcdef", "ok"]))
    with pytest.raises(ValueError):
        el.finish(t.drop(columns=["n_people"]))


# -------------------------------------------------------- unit: bootstraps
def test_auc_and_fast_bootstraps_equal_the_row_level_bootstrap():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    n = 1500
    uid = rng.integers(0, 30, n).astype(str)
    y = rng.integers(0, 2, n)
    s = np.round(rng.normal(size=n) + 0.6 * y, 1)                 # rounded: many ties
    assert el.auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    tab = pd.DataFrame({"uid": uid, "y": y, "p_lr": s, "p_gbt": -s, "p_selected": rng.normal(size=n)})
    fast = el.auc_bootstrap(tab, n_boot=60, seed=4)
    slow = bs.person_bootstrap(tab, lambda d: {m: el.auc(d["y"].to_numpy(), d["p_" + m].to_numpy())
                                               for m in ("lr", "gbt", "selected")}, n_boot=60, seed=4)
    assert np.allclose(fast[["estimate", "lo", "hi"]].to_numpy(), slow[["estimate", "lo", "hi"]].to_numpy(), atol=1e-12)
    assert (fast["n_people"] == 30).all()
    hit = (rng.random(n) < 0.6).astype(float)
    f = el.ratio_bootstrap(el.person_sums(uid, {"h": hit}), ["h"], n_boot=60, seed=4)
    sl = bs.person_bootstrap(pd.DataFrame({"uid": uid, "h": hit}), lambda d: float(d["h"].mean()), n_boot=60, seed=4)
    assert np.allclose(f[["estimate", "lo", "hi"]].to_numpy(), sl[["estimate", "lo", "hi"]].to_numpy(), atol=1e-12)


# ---------------------------------------------------------- unit: calendar
def test_dates_come_from_the_registrar_calendar(small):
    tabs, T = small
    terms = tabs["terms"]
    days = pd.to_datetime(["2018-01-03", "2019-12-25", "2020-03-12", "2020-03-16", "2021-09-13", "2019-11-22"])
    w = el.week_dates(days, terms)
    assert w["week_start"].dt.dayofweek.eq(0).all()
    assert w["term_phase"].tolist()[:2] == ["in_term", "break"]
    assert w["week_of_term"].iloc[0] == 1 and np.isnan(w["week_of_term"].iloc[1]) and w["days_break"].iloc[1] == 7
    assert w["period"].tolist()[2:5] == ["pre_remote", "remote", "post_return"]            # B9
    assert w["term_phase"].iloc[5] == "exam"
    X = el.date_design(days, terms)
    assert list(X.columns) == list(el.DATE_COLUMNS)
    assert X[["phase_in_term", "phase_exam", "phase_break"]].sum(axis=1).eq(1).all()
    assert X["phase_break"].tolist()[:2] == [0.0, 1.0] and X["period_post_return"].iloc[4] == 1.0
    # identical to the calendar fields stored in person_week, for every week
    assert el.calendar_check(tabs["pw"], terms) == {"calendar_weeks_checked": tabs["pw"]["week_start"].nunique(),
                                                    "calendar_weeks_differ": 0}
    # the date inputs of a sample depend on its date alone
    S = pd.DataFrame({"d": pd.to_datetime(["2019-10-07", "2019-10-07", "2019-10-13"])})
    D = el.date_design(S["d"], terms)
    assert D.iloc[0].equals(D.iloc[1]) and D.iloc[0].equals(D.iloc[2])


def test_rare_indicator_is_not_used():
    d = pd.DataFrame({c: 0.0 for c in el.DATE_COLUMNS}, index=range(200))
    d["week_of_term"] = 3.0
    d.loc[:119, "phase_in_term"] = 1.0
    d.loc[195:, "period_post_return"] = 1.0          # 5 of 200 rows overall; 1 of 150 fitting rows
    d.loc[60:149, "period_remote"] = 1.0
    fit = np.arange(200) < 150
    fit[196:] = False
    fit[195] = True
    u = el.usable_dates(d, fit)
    assert (u["period_post_return"] == 0).all()      # rare on the fitting rows -> not told apart
    assert u["period_remote"].equals(d["period_remote"]) and u["phase_in_term"].equals(d["phase_in_term"])
    assert u["week_of_term"].equals(d["week_of_term"])
    # the rule reads the fitting rows only
    d2 = d.copy()
    d2.loc[~fit, "period_remote"] = 1.0
    assert el.usable_dates(d2, fit)["period_remote"].equals(d2["period_remote"])


# ------------------------------------------------- simulated tables: layout
def _recipe_columns():
    txt = (ROOT / "docs" / "stage0" / "table_recipe.md").read_text()
    out = {}
    for name in ("person_week", "person_day", "phq4_answers"):
        sec = txt.split(f"## Column dictionary: `{name}.parquet`")[1].split("\n## ")[0]
        out[name] = re.findall(r"^\| \d+ \| `([^`]+)` \| ([^ ]+) \|", sec, flags=re.M)
    return out


def test_simulated_tables_have_the_real_layout(small):
    _, T = small
    for name, cols in _recipe_columns().items():
        t = T[name]
        assert list(t.columns) == [c for c, _ in cols], name
        for c, typ in cols:
            assert str(t[c].dtype) == typ, (name, c, str(t[c].dtype), typ)
    pw = T["person_week"]
    assert set(pw["platform_group"].unique()) == {"ios_only", "android_only", "switcher"}
    assert pw["week_of_term"].isna().any() and pw["phq4_total_first"].isna().any()      # nullable columns in use
    assert {"pre_remote", "remote"} <= set(pw["period"]) and {"in_term", "exam", "break"} <= set(pw["term_phase"])


def test_loader_reads_real_dtypes(small):
    tabs, _ = small
    assert list(tabs["answers"].columns) == el.ANS_COLS and list(tabs["person_day"].columns) == el.PD_COLS
    assert list(tabs["pw"].columns) == el.PW_COLS
    assert str(tabs["pw"]["week_of_term"].dtype) == "Int16" and str(tabs["pw"]["is_ios"].dtype) == "Int8"
    assert str(tabs["pw"]["week_start"].dtype) == "datetime64[ns]" and tabs["pw"]["term"].dtype == object


# --------------------------------------------- N1: variant (a) is registered
def test_variant_a_is_the_registered_sensing_model(small):
    tabs, _ = small
    A, P = tabs["answers"], tabs["person_day"]
    prep = el.feng_prepare(A, P, tabs["terms"])
    test, info = el.feng_predict(prep, A, CUTS)
    reg = ma.run_label_exam(prep["S"], prep["split"], A, P, CUTS, refit=True, n_boot=20)
    t = reg["test"].set_index("predictor")
    assert len(test) == reg["n_test"] and info["variants"]["a"]["chosen"] == reg["sensing"]["chosen"]
    for mine, theirs in (("model_a", "sensing"), ("sensing", "sensing"), ("ewm", "ewm"), ("last", "last"),
                         ("id_only", "id_only"), ("always_normal", "always_normal")):
        assert fw.accuracy(test["y"], test[mine]) == pytest.approx(t.loc[theirs, "accuracy"], abs=1e-12)
        assert fw.macro_f1(test["y"], test[mine], labels=(0, 1, 2, 3)) == pytest.approx(t.loc[theirs, "macro_f1"], abs=1e-12)
    # N1 and the registered module give the same interval for the same predictor and seed
    n1 = el.run_n1(prep, A, n_boot=20)
    a = n1["scores"].query("cutset == @el.PRIMARY and variant == 'a' and metric == 'accuracy'").iloc[0]
    assert (a["estimate"], a["lo"], a["hi"]) == pytest.approx(
        (t.loc["sensing", "accuracy"], t.loc["sensing", "accuracy_lo"], t.loc["sensing", "accuracy_hi"]), abs=1e-12)
    assert a["n_people"] == reg["n_test_people"]


# ------------------------------------------------------- (c) forward-only
def test_feng_predictions_are_forward_only(small):
    """Changing a person's answers and sensing days after a forecast time
    does not move any prediction made at or before that forecast time."""
    tabs, _ = small
    A, P, terms = tabs["answers"].copy(), tabs["person_day"].copy(), tabs["terms"]
    prep = el.feng_prepare(A, P, terms)
    S, sp = prep["S"], prep["split"]
    base, _ = el.feng_predict(prep, A, CUTS)
    test_s = S[sp == "test"].reset_index(drop=True)
    # per person: the first test sample whose forecast day is not before the person's last fitting sample
    last_fit = S[sp != "test"].groupby("uid")["eval_day"].max()
    ok = (test_s["eval_day"] - pd.Timedelta(days=7)) >= test_s["uid"].map(last_fit)
    cut = (test_s[ok].groupby("uid")["eval_day"].min() - pd.Timedelta(days=7)).rename("cut")
    assert len(cut) >= 30
    A2 = A.merge(cut, left_on="uid", right_index=True, how="left")
    late = (A2["date"] > A2["cut"]).to_numpy()
    A2.loc[late, "phq4_total"] = (12 - A2.loc[late, "phq4_total"]).astype(A["phq4_total"].dtype)
    A2 = A2[el.ANS_COLS]
    P2 = P.merge(cut, left_on="uid", right_index=True, how="left")
    lateP = (P2["day"] > P2["cut"]).to_numpy()
    for f in el.FEATURES:
        P2.loc[lateP, f] = P2.loc[lateP, f] * 3 + 1
    P2 = P2[el.PD_COLS]
    prep2 = el.feng_prepare(A2, P2, terms)
    assert (prep2["S"]["eval_day"].to_numpy() == S["eval_day"].to_numpy()).all() and (prep2["split"] == sp).all()
    new, _ = el.feng_predict(prep2, A2, CUTS)
    early = (test_s["eval_day"] - pd.Timedelta(days=7) <= test_s["uid"].map(cut)).to_numpy()
    assert early.sum() >= 30 and (~early).sum() >= 100
    cols = ["last_class", "always_normal", "id_only", "last", "ewm", "model_a", "model_b", "model_c", "sensing"]
    assert (base.loc[early, cols].to_numpy() == new.loc[early, cols].to_numpy()).all()
    # the change was real: later forecasts do move
    assert (base.loc[~early, "last"].to_numpy() != new.loc[~early, "last"].to_numpy()).mean() > 0.2
    assert (base.loc[~early, "ewm"].to_numpy() != new.loc[~early, "ewm"].to_numpy()).any()
    # the date inputs are a function of the date only: same for everyone, untouched by the change
    assert prep["dates"].equals(prep2["dates"])
    # every fitting row is earlier than the same person's test rows
    d = S.assign(sp=sp)
    assert (d[d.sp != "test"].groupby("uid")["eval_day"].max() < d[d.sp == "test"].groupby("uid")["eval_day"].min()).all()


def test_gala_predictions_are_forward_only(small):
    tabs, _ = small
    A, P = tabs["answers"], tabs["person_day"]
    rec, info = el.gala_records(A, P, min_records=60)
    assert info["n_people"] >= 20
    base = el.gala_predict(rec, A, CUTS)
    # for one person, change every record from index 30 on
    rec2 = rec.copy()
    first = rec2["uid"].iloc[0]
    m = (rec2["uid"] == first) & (rec2["idx"] >= 30)
    rec2.loc[m, "total"] = 12 - rec2.loc[m, "total"]
    new = el.gala_predict(rec2, A, CUTS)
    tgt = rec[rec["idx"] >= 4].reset_index(drop=True)
    mine = (tgt["uid"] == first).to_numpy()
    early = mine & (tgt["idx"] <= 30).to_numpy()
    cols = ["last_class", "id_only", "last", "ewm", "always_normal"]
    assert early.sum() == 27
    assert (base.loc[early, cols].to_numpy() == new.loc[early, cols].to_numpy()).all()
    assert (base.loc[mine & ~early, "last"].to_numpy() != new.loc[mine & ~early, "last"].to_numpy()).any()
    # last-answer forecast is wrong on every change sample, right on every stay sample
    ch = base["y"] != base["last_class"]
    assert (base.loc[ch, "last"] != base.loc[ch, "y"]).all() and (base.loc[~ch, "last"] == base.loc[~ch, "y"]).all()


def test_decode_holds_people_out():
    rng = np.random.default_rng(1)
    n_p, n_w = 30, 40
    uid = np.repeat([f"u{i:02d}" for i in range(n_p)], n_w)
    y = rng.integers(0, 2, n_p * n_w)
    X = pd.DataFrame(rng.normal(size=(n_p * n_w, 6)) + 0.8 * y[:, None], columns=list(el.FEATURES))
    fold = el.fold_ids(uid)
    assert pd.Series(fold).groupby(uid).nunique().eq(1).all() and set(fold) == set(range(5))
    tab, info = el.decode_cv(X, y, uid)
    assert el.auc(tab["y"], tab["p_selected"]) > 0.8 and len(info["choice"]) == 5
    # the labels of a fold are never used for that fold's predictions or its model choice
    y2 = y.copy()
    y2[fold == 2] = 1 - y2[fold == 2]
    tab2, info2 = el.decode_cv(X, y2, uid)
    k = fold == 2
    for c in ("p_lr", "p_gbt", "p_selected"):
        assert np.array_equal(tab.loc[k, c].to_numpy(), tab2.loc[k, c].to_numpy())
        assert not np.array_equal(tab.loc[~k, c].to_numpy(), tab2.loc[~k, c].to_numpy())
    assert info["choice"][2] == info2["choice"][2]


def test_decode_frame_uses_person_deviations_and_complete_weeks(small):
    tabs, T = small
    fr = el.decode_frame(tabs["pw"], tabs["person_day"], tabs["terms"])
    pw = T["person_week"]
    assert not set(fr["uid"]) & set(pw.loc[pw["platform_group"] == "switcher", "uid"])       # B19
    assert np.isfinite(fr[list(el.FEATURES)].to_numpy()).all()
    main = pw.loc[pw["flag_person_ge52_answered_weeks"] & (pw["platform_group"] != "switcher"), "uid"].nunique()
    assert fr["uid"].nunique() == main
    # a person's deviations average to about zero over their valid weeks (exactly zero if all weeks are complete)
    assert fr.groupby("uid")["sleep_duration"].mean().abs().max() < 0.5
    lab = el.task_labels(fr, "remote_vs_pre_remote")
    assert set(np.unique(lab)) <= {-1, 0, 1} and ((lab == 1) == (fr["period"] == "remote").to_numpy()).all()
    assert (el.task_labels(fr, "break_vs_in_term")[fr["term_phase"].to_numpy() == "exam"] == -1).all()


# ------------------------------------------------ (a), (b): simulation checks
def test_n1_null_supports_and_planted_counts_against(feng_null, feng_planted):
    v0 = feng_null[0]["verdicts"][el.PRIMARY]
    assert v0["verdict"] == el.SUPPORTS, v0
    assert v0["ab"][1] < 0.02 and v0["ac"][1] < 0.02 and v0["ab"][0] <= 0 and v0["ac"][0] <= 0
    v1 = feng_planted[0]["verdicts"][el.PRIMARY]
    assert v1["verdict"] == el.AGAINST, v1
    assert v1["ab"][0] > 0.02 and v1["ac"][0] > 0.02            # the planted gain is recovered against both
    p = feng_planted[0]["paired"]
    assert p["in_rule"].sum() == 2 and set(p["metric"]) == {"accuracy", "macro_f1"}
    assert set(p["cutset"]) == set(fs.CUTSETS) and len(p) == 8
    s = feng_planted[0]["scores"]
    acc = s[(s["cutset"] == el.PRIMARY) & (s["metric"] == "accuracy")].set_index("variant")["estimate"]
    assert acc["a"] > acc["b"] + 0.03 and abs(acc["b"] - acc["c"]) < 0.03


def test_n3_planted_counts_against_and_null_does_not(feng_null, feng_planted):
    v1 = feng_planted[1]["verdict"]
    assert v1["verdict"] == el.AGAINST and v1["lo"] > 0.05, v1
    v0 = feng_null[1]["verdict"]
    assert v0["verdict"] in (el.SUPPORTS, el.NOT_SETTLED) and v0["lo"] <= 0, v0
    pr = feng_null[1]["paired"]
    r = pr[(pr["task"] == "feng") & (pr["cutset"] == el.PRIMARY) & (pr["part"] == "change")
           & pr["contrast"].str.startswith("BESIDE: model (a) minus model (c)")].iloc[0]
    assert r["lo"] <= 0 <= r["hi"]                              # same model class, no feature link: no gain
    assert set(feng_null[1]["accuracy"]["task"]) == {"feng"}               # Gala half left out of this fixture
    for n3 in (feng_null[1], feng_planted[1]):
        acc = n3["accuracy"]
        last = acc[acc["predictor"] == "last"]
        assert (last.loc[last["part"] == "change", "estimate"] == 0).all()
        assert (last.loc[last["part"] == "stay", "estimate"] == 1).all()
        assert set(acc["part"]) == {"all", "change", "stay"}
        assert "sensing" not in set(acc.loc[acc["task"] == "gala", "predictor"])
        sh = n3["share"]
        assert sh["estimate"].between(0.05, 0.6).all()
        lift = n3["lift"]
        assert set(lift["quantity"]) == {"mean per-person lift over id_only", "share of people with positive lift"}
        assert "id_only" not in set(lift["predictor"]) and (lift["lo"] <= lift["hi"]).all()
        assert n3["paired"]["in_rule"].sum() == 1
    acc = feng_planted[1]["accuracy"]
    assert set(acc["task"]) == {"feng", "gala"} and len(feng_planted[1]["share"]) == 4
    assert set(acc.loc[acc["task"] == "gala", "predictor"]) == set(el.GALA_NAMES)
    assert set(acc.loc[acc["task"] == "feng", "predictor"]) == set(el.FENG_NAMES)


def test_n3_rule_supports_when_sensing_and_ewm_err_alike():
    """A constructed null: the sensing forecast is the EWM forecast, redrawn
    on one sample in ten with the same chance of being right.  The paired
    difference on change samples is near zero and the rule returns
    'supports'."""
    rng = np.random.default_rng(0)
    n_p, n_s = 150, 60
    uid = np.repeat(np.arange(n_p), n_s)
    y = rng.integers(0, 2, n_p * n_s)
    last = np.where(rng.random(len(y)) < 0.7, y, 1 - y)
    t = pd.DataFrame({"uid": uid, "y": y, "last_class": last, "last": last, "always_normal": 0, "id_only": 0})
    t["ewm"] = np.where(rng.random(len(y)) < 0.6, y, 1 - y)
    t["sensing"] = np.where(rng.random(len(y)) < 0.1, np.where(rng.random(len(y)) < 0.6, y, 1 - y), t["ewm"])
    t["model_a"], t["model_b"], t["model_c"] = t["sensing"], t["ewm"], t["ewm"]
    r = el.change_tables(t, el.FENG_NAMES, el.FENG_CONTRASTS, "feng", el.PRIMARY, n_boot=NB)
    row = [x for x in r["paired"] if x["in_rule"]]
    assert len(row) == 1 and row[0]["part"] == "change"
    assert el.n3_rule(row[0]["lo"], row[0]["hi"])[0] == el.SUPPORTS
    assert row[0]["n_samples"] == int((y != last).sum()) and row[0]["n_people"] == n_p
    assert r["share"][0]["estimate"] == pytest.approx(float((y != last).mean()))
    # the fast per-part accuracy equals the row-level person bootstrap of the registered library
    sub = t[y != last]
    slow = bs.person_bootstrap(sub, lambda d: float((d["sensing"] == d["y"]).mean()), n_boot=NB, seed=el.SEED).iloc[0]
    mine = [x for x in r["accuracy"] if x["part"] == "change" and x["predictor"] == "sensing"][0]
    assert (mine["estimate"], mine["lo"], mine["hi"]) == pytest.approx((slow.estimate, slow.lo, slow.hi), abs=1e-12)
    # a sample with no earlier answer is in neither part and is counted
    t2 = t.copy()
    t2.loc[:9, "last_class"] = -1
    r2 = el.change_tables(t2, el.FENG_NAMES, el.FENG_CONTRASTS, "feng", el.PRIMARY, n_boot=20)
    assert r2["share"][0]["n_undefined"] == 10 and r2["share"][0]["n_samples"] == len(t) - 10


def test_n2_planted_supports_and_null_counts_against(decode_worlds):
    v1 = decode_worlds["planted"]["verdict"]
    assert v1["verdict"] == el.SUPPORTS, v1
    assert all(iv[0] > 0.85 for iv in v1["intervals"].values())
    v0 = decode_worlds["null"]["verdict"]
    assert v0["verdict"] == el.AGAINST, v0
    assert all(iv[0] < 0.5 < iv[1] or abs(iv[2] - 0.5) < 0.05 for iv in v0["intervals"].values())
    t = decode_worlds["planted"]["auc"]
    assert set(t["model"]) == {"lr", "gbt", "selected"}
    assert set(t["task"]) == {"break_vs_in_term", "remote_vs_pre_remote"}
    assert t["in_rule"].sum() == 6                               # two targets x three models, pooled platforms
    # the Android group has fewer than 10 people here: not run, statistics blank
    a = el.finish(t)
    a = a[a["stratum"] == "android"]
    assert len(a) == 6 and (a["n_people"] < 10).all() and a[["estimate", "lo", "hi"]].isna().all().all()
    assert a["suppressed_lt10_people"].all() and a["status"].str.startswith("not run").all()


# ------------------------------------------------ (d), (e): outputs and CLI
def _check_output_folder(out: Path, uids):
    csvs = sorted(out.rglob("*.csv"))
    names = {str(p.relative_to(out)) for p in csvs}
    assert names == {"run_info.csv", "N1_dates/n1_scores.csv", "N1_dates/n1_paired_differences.csv",
                     "N2_decode/n2_auc.csv", "N3_change/n3_accuracy_by_part.csv", "N3_change/n3_change_share.csv",
                     "N3_change/n3_person_lift.csv", "N3_change/n3_paired_differences.csv"}
    for p in csvs:
        t = pd.read_csv(p)
        if p.name == "run_info.csv":
            continue
        assert {"estimate", "lo", "hi", "n_people", "suppressed_lt10_people"} <= set(t.columns), p
        assert not {"uid", "user", "user_id", "pid", "person", "id"} & {c.lower() for c in t.columns}, p
        small = t["n_people"] < 10
        assert t.loc[small, ["estimate", "lo", "hi"]].isna().all().all(), p
        assert t.loc[small, "suppressed_lt10_people"].all() and not t.loc[~small, "suppressed_lt10_people"].any()
        ok = ~small & t["estimate"].notna()
        assert (t.loc[ok, "lo"] <= t.loc[ok, "estimate"] + 1e-9).all() and (t.loc[ok, "estimate"] <= t.loc[ok, "hi"] + 1e-9).all()
        assert t["n_people"].notna().all()
    for p in out.rglob("*"):
        if p.is_file():
            txt = p.read_text()
            assert not any(u in txt for u in uids), p                     # no participant ID anywhere
    mds = {str(p.relative_to(out)) for p in out.rglob("*.md")}
    assert mds == {"ladder_verdicts.md", "N1_dates/n1_verdict.md", "N2_decode/n2_verdict.md", "N3_change/n3_verdict.md"}
    for m in mds:
        txt = (out / m).read_text()
        assert any(v in txt for v in (el.SUPPORTS, el.AGAINST, el.NOT_SETTLED)) and "EXPLORATORY" in txt
    return {str(p.relative_to(out)): pd.read_csv(p) for p in csvs}


def test_cli_simulate_runs_end_to_end(tmp_path):
    out = tmp_path / "out"
    rc = el.main(["--simulate", "--out", str(out), "--n-boot", "40", "--sim-people", "30", "--sim-weeks", "160",
                  "--sim-gala-min-records", "60", "--sim-seed", "4"])
    assert rc == 0
    uids = set(el.simulate_tables(seed=4, n_people=30, n_weeks=160, break_shift=1.0, remote_shift=0.6)
               ["person_week"]["uid"])                       # the IDs the run used (same seed and settings)
    assert len(uids) == 30
    tables = _check_output_folder(out, uids)
    info = pd.read_csv(out / "run_info.csv").set_index("key")["value"]
    for k in ("start_utc", "end_utc", "module_sha256", "n_boot", "seed", "input_sha256 person_week.parquet",
              "input_sha256 person_day.parquet", "input_sha256 phq4_answers.parquet", "input_sha256 calendar_terms.csv"):
        assert k in info.index, k
    assert info["mode"] == "simulated" and info["seed"] == str(el.SEED) and info["n_boot"] == "40"
    assert len(info["module_sha256"]) == 64 and info["calendar_weeks_differ"] == "0"
    assert info["verdict_N1"] in (el.SUPPORTS, el.AGAINST, el.NOT_SETTLED)
    assert "SIMULATED DATA" in (out / "ladder_verdicts.md").read_text()
    # the Android group has fewer than 10 people in this world: its rows are blank
    auc = tables["N2_decode/n2_auc.csv"]
    andr = auc[auc["stratum"] == "android"]
    assert len(andr) == 6 and (andr["n_people"] < 10).all() and andr["suppressed_lt10_people"].all()
    assert andr[["estimate", "lo", "hi"]].isna().all().all()
    # the verdict files print the deciding numbers of the tables
    pr = tables["N3_change/n3_paired_differences.csv"]
    r = pr[pr["in_rule"]].iloc[0]
    txt = (out / "N3_change" / "n3_verdict.md").read_text()
    m = re.search(r"Deciding number: ([+-][0-9.]+) \(([+-][0-9.]+) to ([+-][0-9.]+)\); (\d+) people", txt)
    assert m and np.allclose([float(m.group(i)) for i in (1, 2, 3)], [r["estimate"], r["lo"], r["hi"]], atol=1e-4)
    assert int(m.group(4)) == r["n_people"]
    assert f"**Result: {el.n3_rule(r['lo'], r['hi'])[0]}**" in txt
    p1 = tables["N1_dates/n1_paired_differences.csv"]
    q = p1[p1["in_rule"]].set_index("contrast")
    want = el.n1_rule(tuple(q.loc["(a) minus (b)", ["lo", "hi"]]), tuple(q.loc["(a) minus (c)", ["lo", "hi"]]))[0]
    assert f"**Result: {want}**" in (out / "N1_dates" / "n1_verdict.md").read_text() and info["verdict_N1"] == want
    a2 = auc[auc["in_rule"] & (auc["model"] == "selected")].set_index("task")
    want2 = el.n2_rule({k: (v["lo"], v["hi"]) for k, v in a2.iterrows()})[0]
    assert f"**Result: {want2}**" in (out / "N2_decode" / "n2_verdict.md").read_text() and info["verdict_N2"] == want2
    # a second run into the same folder is refused and changes nothing
    before = (out / "run_info.csv").read_text()
    assert el.main(["--simulate", "--out", str(out), "--n-boot", "40"]) == 3
    assert (out / "run_info.csv").read_text() == before


def test_cli_refuses_tables_with_other_hashes(small, tmp_path, capsys):
    _, T = small
    d = tmp_path / "derived"
    el.write_tables(T, d)
    with pytest.raises(ValueError):
        el.check_hashes(d)
    out = tmp_path / "out"
    assert el.main(["--derived", str(d), "--out", str(out)]) == 2
    assert not out.exists() and "registered SHA-256" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        el.main(["--derived", str(d), "--simulate", "--out", str(out)])
    assert set(el.REGISTERED_SHA256) == {"person_week.parquet", "person_day.parquet", "phq4_answers.parquet"}
    assert el.REGISTERED_SHA256["person_week.parquet"].startswith("a3f959e6") and el.SEED == 20261122 and el.N_BOOT == 2000
