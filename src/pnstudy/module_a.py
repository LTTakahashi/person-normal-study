"""Module A (Q1): the label exam on the Feng et al. (2026) task.

Every predictor is forward-only.  For a sample (uid, eval_day) the forecast
time is the end of the 7-day input window, eval_day - 7 days; a predictor may
use only PHQ-4 answers dated on or before that day (any period, any answer,
including answers that are not themselves samples).

No-sensor predictors (registered, Q1 / A3-A5)
---------------------------------------------
last      class of the person's latest answer at the forecast time
ewm       exponentially weighted mean of the person's answers up to the
          forecast time (forward.ewm_predict), weight chosen on the fitting
          part by squared error at this horizon, then class by cut-points
loo_prev  leave-one-out mean of the other students' first-of-week totals in
          the last complete ISO week ending on or before the forecast day
          (forward-available; eligible as best no-sensor predictor)
loo_target the same in the ISO week of eval_day (NOT available at forecast
          time; reported beside, never eligible)
id_only   the person's modal class in the fitting part (forward.id_only)

Fitting part: train for the validation step; train + validation for the test
step (Feng's code refits on the first 80%).  The best no-sensor predictor is
chosen by validation accuracy among last, ewm, loo_prev and id_only.

All functions keep person-level objects in memory and return aggregate
tables; nothing here writes a file.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from . import forward as fw
from . import bootstrap as bs
from . import sensing_models as sm

__all__ = ["HORIZON_DAYS", "LAMBDA_GRID", "ELIGIBLE", "FENG_MODELS", "FENG_BEST_ACC",
           "FENG_ALWAYS_NORMAL", "feng_table", "last_answer_at", "ewm_levels_at",
           "choose_lambda_horizon", "loo_week_predictions", "fill_missing",
           "run_label_exam", "id_gain_ratios", "q1_verdict"]

HORIZON_DAYS = 7
LAMBDA_GRID = np.round(np.arange(0.05, 1.0001, 0.05), 2)   # = forward.choose_lambda default
ELIGIBLE = ("last", "ewm", "loo_prev", "id_only")
LABELS = (0, 1, 2, 3)
_ORIGIN = pd.Timestamp("2000-01-01")

#: Feng et al. Table 2 (with user ID) and Table 4 (gain from the user ID),
#: copied from docs/benchmarks/benchmark_specs.md.  Columns: with-ID accuracy,
#: with-ID macro-F1, accuracy gain, macro-F1 gain.  reconcilable=False for the
#: Decision Tree (its Table 2 - Table 4 cells are negative).
FENG_MODELS = {
    "Random Forest":       (0.6190, 0.4053, 0.0617, 0.1779, True),
    "Decision Tree":       (0.5699, 0.2738, 0.0300, 0.1144, False),
    "XGBoost":             (0.6401, 0.4437, 0.0849, 0.1746, True),
    "LightGBM":            (0.6436, 0.4534, 0.0907, 0.1491, True),
    "SVM":                 (0.6565, 0.4914, 0.1435, 0.2241, True),
    "Logistic Regression": (0.6150, 0.5003, 0.3026, 0.2504, True),
    "MLP":                 (0.6662, 0.5439, 0.1166, 0.3635, True),
    "TCN":                 (0.6515, 0.5456, 0.2746, 0.2899, True),
    "LSTM+Attention":      (0.6430, 0.5147, 0.1076, 0.2894, True),
    "Transformer":         (0.6416, 0.5808, 0.1947, 0.2943, True),
}
FENG_BEST_ACC = 0.6662          # MLP, with user ID (A3)
FENG_BEST_F1 = (0.5808, 0.6416)  # Transformer macro-F1 at accuracy
FENG_ALWAYS_NORMAL = (0.5523, 0.1779)   # Table 3 zero-shot rows (accuracy, macro-F1)


def feng_table() -> pd.DataFrame:
    """Feng's published scores with the implied without-ID scores."""
    t = pd.DataFrame(FENG_MODELS, index=["acc_with", "f1_with", "acc_gain", "f1_gain", "reconcilable"]).T
    for c in ["acc_with", "f1_with", "acc_gain", "f1_gain"]:
        t[c] = t[c].astype(float)
    t["reconcilable"] = t["reconcilable"].astype(bool)
    t["acc_without"] = (t.acc_with - t.acc_gain).round(4)
    t["f1_without"] = (t.f1_with - t.f1_gain).round(4)
    return t


def _dn(s) -> np.ndarray:
    return ((pd.to_datetime(s) - _ORIGIN) // pd.Timedelta(days=1)).to_numpy().astype(np.int64)


def _sorted_answers(answers: pd.DataFrame) -> pd.DataFrame:
    a = pd.DataFrame({"uid": answers["uid"].to_numpy(), "dn": _dn(answers["date"]),
                      "value": answers["phq4_total"].to_numpy(float)})
    a = a.dropna(subset=["value"])
    return a.sort_values(["uid", "dn"], kind="stable").reset_index(drop=True)


def _latest_index(samples: pd.DataFrame, a: pd.DataFrame, horizon: int) -> np.ndarray:
    """Row position in ``a`` of each sample's latest answer dated on or
    before eval_day - horizon (-1 if none)."""
    f = _dn(samples["eval_day"]) - horizon
    out = np.full(len(samples), -1, dtype=np.int64)
    ag = a.groupby("uid", sort=False).indices
    for u, pos in samples.groupby("uid", sort=False).indices.items():
        idx = ag.get(u)
        if idx is None:
            continue
        j = np.searchsorted(a["dn"].to_numpy()[idx], f[pos], side="right") - 1
        out[pos] = np.where(j >= 0, idx[np.maximum(j, 0)], -1)
    return out


def last_answer_at(samples: pd.DataFrame, answers: pd.DataFrame, horizon: int = HORIZON_DAYS) -> np.ndarray:
    """Total of the person's latest answer dated <= eval_day - horizon (NaN if none)."""
    a = _sorted_answers(answers)
    j = _latest_index(samples, a, horizon)
    v = a["value"].to_numpy()
    return np.where(j >= 0, v[np.maximum(j, 0)], np.nan)


def ewm_levels_at(samples: pd.DataFrame, answers: pd.DataFrame, lams=LAMBDA_GRID,
                  horizon: int = HORIZON_DAYS) -> np.ndarray:
    """EWM level of the person's answers up to eval_day - horizon, for each
    lambda (array n_samples x n_lambda; NaN if no answer yet).

    Uses forward.ewm_predict: its prediction for an answer is the level after
    all earlier answers, so the level after answer j is the prediction for row
    j + 1.  One sentinel row (value NaN) is appended after each person's last
    answer so that the level after the last answer is available too."""
    a = _sorted_answers(answers)
    last = a.groupby("uid", sort=False).tail(1)
    sent = pd.DataFrame({"uid": last["uid"].to_numpy(), "dn": last["dn"].to_numpy() + 1, "value": np.nan})
    aa = pd.concat([a.assign(_pos=np.arange(len(a))), sent.assign(_pos=-1)], ignore_index=True)
    aa = aa.sort_values(["uid", "dn"], kind="stable").reset_index(drop=True)
    P = fw.ewm_predict(aa.rename(columns={"dn": "week"}), np.atleast_1d(lams))
    P = P.to_numpy()
    # level after original answer at position p = prediction of the next row in aa
    after = np.full((len(a), P.shape[1]), np.nan)
    pos = aa["_pos"].to_numpy()
    real = np.nonzero(pos >= 0)[0]
    after[pos[real]] = P[real + 1]
    j = _latest_index(samples, a, horizon)
    out = np.where((j >= 0)[:, None], after[np.maximum(j, 0)], np.nan)
    return out


def choose_lambda_horizon(levels: np.ndarray, target, fit_mask, grid=LAMBDA_GRID):
    """Weight with the smallest mean squared error of the horizon EWM level
    against the target total over the fitting samples (same criterion as
    forward.choose_lambda, at the task's 7-day horizon).  Ties -> smaller
    lambda.  Returns (lambda, column index, mse per lambda)."""
    t = np.asarray(target, float)[np.asarray(fit_mask, bool)]
    L = levels[np.asarray(fit_mask, bool)]
    ok = np.isfinite(L).all(axis=1) & np.isfinite(t)
    mse = np.mean((L[ok] - t[ok, None]) ** 2, axis=0)
    k = int(np.argmin(mse))
    return float(np.asarray(grid)[k]), k, pd.Series(mse, index=np.asarray(grid))


def loo_week_predictions(samples: pd.DataFrame, answers: pd.DataFrame, horizon: int = HORIZON_DAYS) -> Dict[str, np.ndarray]:
    """Leave-one-out mean of the other students' first-of-week totals (B2).

    loo_prev:   in the last complete ISO week (Mon-Sun) ending on or before
                eval_day - horizon;
    loo_target: in the ISO week holding eval_day (not available at forecast
                time).
    Uses every student in ``answers``; the sample's own person is left out.
    Returns totals (NaN when nobody else answered that week)."""
    a = _sorted_answers(answers)
    a["wk"] = a["dn"] - ((a["dn"] + _ORIGIN.dayofweek) % 7)     # Monday day number
    first = a.groupby(["uid", "wk"], sort=False).head(1)
    S = first.groupby("wk")["value"].sum()
    N = first.groupby("wk")["value"].size()
    own = first.set_index(["uid", "wk"])["value"]

    ev = _dn(samples["eval_day"])
    f = ev - horizon
    wd = (f + _ORIGIN.dayofweek) % 7                                # 0 = Monday, 6 = Sunday
    mon_f = f - wd
    wk_prev = np.where(wd == 6, mon_f, mon_f - 7)
    wk_tgt = ev - ((ev + _ORIGIN.dayofweek) % 7)
    out = {}
    uid = samples["uid"].to_numpy()
    for name, wk in (("loo_prev", wk_prev), ("loo_target", wk_tgt)):
        s = S.reindex(wk).to_numpy(float)
        n = N.reindex(wk).to_numpy(float)
        o = own.reindex(pd.MultiIndex.from_arrays([uid, wk])).to_numpy(float)
        has = np.isfinite(o)
        s = np.where(np.isfinite(s), s, 0.0) - np.where(has, o, 0.0)
        n = np.where(np.isfinite(n), n, 0.0) - has
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = np.where(n > 0, s / n, np.nan)
    return out


def fill_missing(pred_class: np.ndarray, fallback: int):
    """Replace missing class predictions (-1) by ``fallback``; returns
    (filled, number filled)."""
    p = np.asarray(pred_class).copy()
    miss = p < 0
    p[miss] = fallback
    return p, int(miss.sum())


def _scores(y, p):
    s = fw.score(y, p, labels=LABELS)
    return s["accuracy"], s["macro_f1"]


def _no_sensor_predictions(samples, split, answers, cuts, fit_parts, lv, loo, last_tot):
    """Class predictions of the four registered predictors (+ loo_target and
    always-Normal) with fitting on rows whose split is in ``fit_parts``."""
    y_tot = samples["total"].to_numpy(float)
    fit = np.isin(split, fit_parts)
    lam, k, _ = choose_lambda_horizon(lv, y_tot, fit)
    ycls = fw.to_class(y_tot, cuts)
    fallback = int(np.bincount(ycls[fit], minlength=4).argmax())
    preds, n_filled = {}, {}
    raw = {"last": last_tot, "ewm": lv[:, k], "loo_prev": loo["loo_prev"], "loo_target": loo["loo_target"]}
    for name, v in raw.items():
        c = fw.to_class(v, cuts)
        n_filled[name] = c < 0                       # boolean mask; counted later on the scored rows
        preds[name], _ = fill_missing(c, fallback)
    tr = pd.DataFrame({"uid": samples["uid"].to_numpy()[fit], "value": y_tot[fit]})
    te = pd.DataFrame({"uid": samples["uid"].to_numpy()})
    preds["id_only"] = fw.id_only(tr, te, kind="class", cuts=cuts)
    n_filled["id_only"] = ~te["uid"].isin(tr["uid"]).to_numpy()
    preds["always_normal"] = np.zeros(len(samples), dtype=int)
    n_filled["always_normal"] = np.zeros(len(samples), dtype=bool)
    return preds, n_filled, lam, lv[:, k]


def _boot_stat(names):
    def stat(d: pd.DataFrame):
        y = d["y"].to_numpy()
        out = {}
        for nm in names:
            a, f = _scores(y, d[nm].to_numpy())
            out[f"{nm}|accuracy"] = a
            out[f"{nm}|macro_f1"] = f
        return out
    return stat


def run_label_exam(samples: pd.DataFrame, split: np.ndarray, answers: pd.DataFrame,
                   person_day: Optional[pd.DataFrame], cuts: Sequence[float], refit: bool = True,
                   n_boot: int = bs.N_BOOT, seed: int = 20261122, with_sensing: bool = True,
                   distance_stat: Optional[str] = None) -> Dict:
    """Run the whole Module A exam for one cut-point set.

    Returns a dict of AGGREGATE results: validation scores, the chosen best
    no-sensor predictor, test scores with person-bootstrap intervals, the
    sensing comparison and the bootstrap draws of the ID-only macro-F1
    (draws are aggregate statistics, not person-level data)."""
    split = np.asarray(split)
    y_tot = samples["total"].to_numpy(float)
    y = fw.to_class(y_tot, cuts)
    last_tot = last_answer_at(samples, answers)
    lv = ewm_levels_at(samples, answers)
    loo = loo_week_predictions(samples, answers)

    # --- validation step: fit on train, score on validation
    p_val, _, lam_tr, base_tr = _no_sensor_predictions(samples, split, answers, cuts, ["train"], lv, loo, last_tot)
    v = split == "val"
    val_rows = []
    for nm, p in p_val.items():
        a, f = _scores(y[v], p[v])
        val_rows.append(dict(predictor=nm, val_accuracy=a, val_macro_f1=f, eligible=nm in ELIGIBLE))
    val_tab = pd.DataFrame(val_rows)
    el = val_tab[val_tab.eligible]
    best = el.sort_values(["val_accuracy", "val_macro_f1"], ascending=False, kind="stable").iloc[0]["predictor"]

    # --- test step: fit on train+val (Feng refits on 80%) or train only
    fit_parts = ["train", "val"] if refit else ["train"]
    p_test, filled, lam_te, base_te = _no_sensor_predictions(samples, split, answers, cuts, fit_parts, lv, loo, last_tot)
    t = split == "test"
    test = pd.DataFrame({"uid": samples["uid"].to_numpy()[t], "y": y[t]})
    names = list(p_test.keys())
    for nm in names:
        test[nm] = p_test[nm][t]

    sens = {}
    if with_sensing and person_day is not None:
        daily = sm.daily_transform(person_day)
        feat = sm.window_features(samples, daily, stat_distance=distance_stat)
        uid_s = samples["uid"]
        # selection: fit on train, choose on validation
        dev_tr = sm.person_deviations(feat, uid_s, split == "train")
        X1 = sm.make_design(dev_tr, base_tr)
        trm = split == "train"
        kind, val_sc = sm.fit_select(X1[trm], y[trm], X1[v], y[v])
        # final: refit chosen model on the fitting part, score on test
        fm = np.isin(split, fit_parts)
        dev_f = sm.person_deviations(feat, uid_s, fm)
        X2 = sm.make_design(dev_f, base_te)
        fitted = (sm.fit_lr if kind == "lr" else sm.fit_gbt)(X2[fm], y[fm])
        test["sensing"] = sm.predict(fitted, X2[t])
        names.append("sensing")
        sens = dict(chosen=kind, val_accuracy_lr=val_sc["lr"], val_accuracy_gbt=val_sc["gbt"],
                    feature_missing_share_test=float(np.isnan(feat.to_numpy()[t]).mean()))

    boot, draws = bs.person_bootstrap(test, _boot_stat(names), n_boot=n_boot, seed=seed,
                                      return_draws=True)
    rows = []
    for nm in names:
        ra, rf = boot.loc[f"{nm}|accuracy"], boot.loc[f"{nm}|macro_f1"]
        rows.append(dict(predictor=nm, accuracy=ra.estimate, accuracy_lo=ra.lo, accuracy_hi=ra.hi,
                         macro_f1=rf.estimate, macro_f1_lo=rf.lo, macro_f1_hi=rf.hi,
                         n_people=int(ra.n_people), n_samples=int(len(test)),
                         n_filled=int(filled[nm][t].sum()) if nm in filled else 0,
                         is_best_no_sensor=(nm == best)))
    test_tab = pd.DataFrame(rows)
    col = list(boot.index)
    id_f1_draws = draws[:, col.index("id_only|macro_f1")]
    best_acc_draws = draws[:, col.index(f"{best}|accuracy")]

    paired = None
    if "sensing" in test:
        pa = bs.paired_difference(test, "y", "sensing", best, fw.accuracy, n_boot=n_boot, seed=seed)
        pf = bs.paired_difference(test, "y", "sensing", best,
                                  lambda a, b: fw.macro_f1(a, b, labels=LABELS), n_boot=n_boot, seed=seed)
        paired = dict(accuracy=pa.loc["a_minus_b"].to_dict(), macro_f1=pf.loc["a_minus_b"].to_dict())

    return dict(val=val_tab, best=best, lambda_train=lam_tr, lambda_fit=lam_te, test=test_tab,
                sensing=sens, paired=paired, id_f1_draws=id_f1_draws, best_acc_draws=best_acc_draws,
                n_test_people=int(test["uid"].nunique()), n_test=int(len(test)),
                test_class_counts=np.bincount(test["y"], minlength=4).tolist(),
                refit=refit)


def id_gain_ratios(f1_id: float, f1_id_draws: Optional[np.ndarray] = None) -> pd.DataFrame:
    """(F1_IDonly - F1_without) / (F1_with - F1_without) for each Feng model,
    with a bootstrap interval from the draws of our ID-only macro-F1 (Feng's
    scores fixed).  The last row is the median over the nine reconcilable
    models."""
    t = feng_table()
    t["ratio"] = (f1_id - t.f1_without) / t.f1_gain
    rec = t[t.reconcilable]
    rows = t.copy()
    if f1_id_draws is not None:
        D = (np.asarray(f1_id_draws)[:, None] - t.f1_without.to_numpy()[None, :]) / t.f1_gain.to_numpy()[None, :]
        lo, hi = bs.percentile_interval(D)
        rows["ratio_lo"], rows["ratio_hi"] = lo, hi
        med = np.median(D[:, t.reconcilable.to_numpy()], axis=1)
        mlo, mhi = bs.percentile_interval(med)
    else:
        mlo = mhi = np.nan
    med_row = pd.DataFrame([dict(acc_with=np.nan, f1_with=np.nan, acc_gain=np.nan, f1_gain=np.nan,
                                 reconcilable=True, acc_without=np.nan, f1_without=np.nan,
                                 ratio=float(np.median(rec.ratio)), ratio_lo=mlo, ratio_hi=mhi)],
                           index=["MEDIAN of 9 reconcilable"])
    return pd.concat([rows, med_row])


def q1_verdict(best_acc: float, best_acc_lo: float, best_acc_hi: float, median_ratio: float,
               published: float = FENG_BEST_ACC) -> Dict:
    """Section 7, Q1.  Held: best no-sensor accuracy >= published - 0.02 AND
    median ID-gain ratio >= 2/3.  Wrong: published - best > 0.03 and the 95%
    interval of (published - best), i.e. (published - hi, published - lo),
    excludes zero.  Otherwise undetermined."""
    diff = published - best_acc
    d_lo, d_hi = published - best_acc_hi, published - best_acc_lo
    excl0 = (d_lo > 0) or (d_hi < 0)
    held = (best_acc >= published - 0.02 - 1e-12) and (median_ratio >= 2 / 3)
    wrong = (diff > 0.03) and excl0
    v = "held" if held else ("failed" if wrong else "undetermined")
    return dict(verdict=v, diff=diff, diff_lo=d_lo, diff_hi=d_hi, interval_excludes_zero=bool(excl0),
                accuracy_part_held=bool(best_acc >= published - 0.02 - 1e-12),
                ratio_part_held=bool(median_ratio >= 2 / 3))


# ------------------------------------------------------------------ runner
ROLE = {"last": "registered (no-sensor, eligible)", "ewm": "registered (no-sensor, eligible)",
        "loo_prev": "registered (no-sensor, eligible)", "id_only": "registered (no-sensor, eligible)",
        "loo_target": "registered beside; NOT available at forecast time; never eligible",
        "always_normal": "check against Feng's printed always-Normal (0.5523 / 0.1779)",
        "sensing": "registered reference sensing model (A4 ii, A5); beside the verdict"}


def run_all(answers: pd.DataFrame, person_day: pd.DataFrame, n_boot: int = bs.N_BOOT,
            seed: int = 20261122, rule=None) -> Dict:
    """The whole registered Module A run: rebuild, both cut-point sets, the
    B13 distance-median robustness run of the sensing model.  Returns
    aggregate tables only."""
    from . import feng_sample as fs
    rule = fs.FENG_RULE if rule is None else rule
    S = fs.build_samples(answers, person_day, rule)
    sp = fs.assign_split(S, rounding=rule.split_rounding)

    match_rows = []
    for cs, cuts in fs.CUTSETS.items():
        for part, mask in (("full sample", None), ("test split", sp == "test")):
            d = fs.structural_summary(S, cuts, mask)
            tg = fs.FENG_TARGETS if part == "full sample" else fs.FENG_TEST_TARGETS
            tgt = dict(users=tg.get("users"), samples=tg["samples"], min_per_user=tg.get("min_per_user"),
                       max_per_user=tg.get("max_per_user"), class0_n=tg["class_counts"][0],
                       class1_n=tg["class_counts"][1], class2_n=tg["class_counts"][2],
                       class3_n=tg["class_counts"][3], lowest_share=tg["lowest_share"])
            for k, v in tgt.items():
                rb = d[k]
                match_rows.append(dict(cutset=cs, part=part, quantity=k,
                                       feng_target=v, target_status=("printed (Table 1)" if part == "full sample"
                                                                     else "derived, not printed (benchmark_specs)"),
                                       rebuild=rb, difference=(None if v is None else rb - v),
                                       relative_difference=(None if (v is None or k == "lowest_share") else (rb - v) / v)))
    match = pd.DataFrame(match_rows)
    full = {cs: fs.structural_summary(S, c) for cs, c in fs.CUTSETS.items()}
    matched = {cs: bool(abs(full[cs]["samples"] - 24778) / 24778 <= 0.02 and
                        abs(full[cs]["lowest_share"] - 0.6246) <= 0.01) for cs in fs.CUTSETS}

    exam, ratios, verdicts, extra = [], [], {}, {}
    for cs, cuts in fs.CUTSETS.items():
        r = run_label_exam(S, sp, answers, person_day, cuts, refit=True, n_boot=n_boot, seed=seed)
        t = r["test"].merge(r["val"][["predictor", "val_accuracy", "val_macro_f1"]], on="predictor", how="left")
        t.insert(0, "cutset", cs)
        t["role"] = t.predictor.map(ROLE)
        t["sample_status"] = "matched" if matched[cs] else "APPROXIMATE"
        exam.append(t)
        tb = t.set_index("predictor")
        best = r["best"]
        f1_id = float(tb.loc["id_only", "macro_f1"])
        ir = id_gain_ratios(f1_id, r["id_f1_draws"])
        ir["best_no_sensor_acc_minus_acc_without"] = float(tb.loc[best, "accuracy"]) - ir["acc_without"]
        ir["idonly_f1_minus_f1_without"] = f1_id - ir["f1_without"]
        ir.insert(0, "cutset", cs)
        ratios.append(ir)
        med = float(ir.loc["MEDIAN of 9 reconcilable", "ratio"])
        v = q1_verdict(float(tb.loc[best, "accuracy"]), float(tb.loc[best, "accuracy_lo"]),
                       float(tb.loc[best, "accuracy_hi"]), med)
        v.update(best=best, best_accuracy=float(tb.loc[best, "accuracy"]),
                 best_accuracy_lo=float(tb.loc[best, "accuracy_lo"]),
                 best_accuracy_hi=float(tb.loc[best, "accuracy_hi"]),
                 best_macro_f1=float(tb.loc[best, "macro_f1"]),
                 median_ratio=med, median_ratio_lo=float(ir.loc["MEDIAN of 9 reconcilable", "ratio_lo"]),
                 median_ratio_hi=float(ir.loc["MEDIAN of 9 reconcilable", "ratio_hi"]),
                 n_people=r["n_test_people"], n_test=r["n_test"], test_class_counts=r["test_class_counts"],
                 lambda_train=r["lambda_train"], lambda_fit=r["lambda_fit"], sensing=r["sensing"],
                 paired=r["paired"], sample_status="matched" if matched[cs] else "APPROXIMATE")
        verdicts[cs] = v
        # B13 robustness: weekly median for distance, sensing model only
        rr = run_label_exam(S, sp, answers, person_day, cuts, refit=True, n_boot=n_boot, seed=seed,
                            distance_stat="median")
        tr = rr["test"].set_index("predictor").loc[["sensing"]].reset_index()
        tr["predictor"] = "sensing (distance weekly median, B13 robustness)"
        tr = tr.merge(rr["val"][["predictor", "val_accuracy", "val_macro_f1"]], on="predictor", how="left")
        tr.insert(0, "cutset", cs)
        tr["role"] = "registered robustness run (section 8, B13)"
        tr["sample_status"] = "matched" if matched[cs] else "APPROXIMATE"
        exam.append(tr)
        extra[cs] = dict(sensing=rr["sensing"], paired=rr["paired"])
    exam = pd.concat(exam, ignore_index=True)
    ratios = pd.concat(ratios)
    ratios.index.name = "feng_model"
    return dict(rule=rule.label(), full=full, matched=matched, match=match, exam=exam,
                ratios=ratios.reset_index(), verdicts=verdicts, robust=extra,
                n_users=int(S.uid.nunique()), n_samples=int(len(S)))


def write_outputs(res: Dict, outdir: str) -> None:
    """Write the aggregate CSVs (sample_match, label_exam, id_gain_ratio)."""
    import os
    os.makedirs(outdir, exist_ok=True)
    res["match"].to_csv(os.path.join(outdir, "sample_match.csv"), index=False)
    res["exam"].to_csv(os.path.join(outdir, "label_exam.csv"), index=False, float_format="%.4f")
    res["ratios"].to_csv(os.path.join(outdir, "id_gain_ratio.csv"), index=False, float_format="%.4f")


def main(argv=None) -> None:   # pragma: no cover - thin CLI
    import argparse
    import os
    ap = argparse.ArgumentParser(description="Module A (Q1) label exam on the Feng task")
    ap.add_argument("--root", help="project root holding data/derived")
    ap.add_argument("--out", required=True, help="output folder for the aggregate tables")
    ap.add_argument("--simulate", action="store_true", help="dry run on simulated inputs")
    ap.add_argument("--n-boot", type=int, default=bs.N_BOOT)
    a = ap.parse_args(argv)
    if a.simulate:
        from . import feng_sample as fs
        answers, person_day, _ = fs.simulate_inputs(np.random.default_rng(0), n_people=80, n_weeks=80)
    else:
        d = os.path.join(a.root, "data", "derived")
        answers = pd.read_parquet(os.path.join(d, "phq4_answers.parquet"), columns=["uid", "date", "phq4_total"])
        person_day = pd.read_parquet(os.path.join(d, "person_day.parquet"),
                                     columns=["uid", "day", "quality_loc", *sm.FEATURES])
    write_outputs(run_all(answers, person_day, n_boot=a.n_boot), a.out)


if __name__ == "__main__":   # pragma: no cover
    main()
