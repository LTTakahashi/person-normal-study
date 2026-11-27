"""N7 of Amendment 2 (exploratory): the code released with Feng et al. (2026) on identical samples.

Inputs
- the processed data file distributed by Feng et al. (one row per uid, eval_day, day; see pnstudy.feng_adapter);
- per-sample predictions of the released models, recorded by scripts/feng/run_released.py for three versions of
  that file: the original features, every feature set to a constant, and the features replaced by date fields.

What this module does
1. structural counts of the file, against the paper;
2. the no-sensor ladder on the file's own (uid, eval_day, eval_score, split) columns, by Module A's registered
   functions (forecast time = eval_day - 7 days; fitting on train, selection on validation, refit on train + val);
3. accuracy and macro-F1 of every predictor on the same test samples, with person-bootstrap intervals;
4. the paired differences Q7.1 to Q7.3 and the amendment's rule.

Outputs are aggregates over people. The per-sample prediction files are participant-level and stay outside the
repository.  Tested on simulated data in tests/test_explore_feng.py.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from . import bootstrap as bs
from . import forward as fw
from . import module_a as ma

NON_FEATURE = ("uid", "eval_day", "eval_score", "day", "window_len", "split", "split_x", "label")
CUTS = fw.PHQ4_CUTS["kroenke"]            # 0-2 / 3-5 / 6-8 / 9-12, the cut-points in the released code (B7 primary)
LABELS = ma.LABELS
SEED = 20261122
WINDOWS = (7, 14)
VARIANTS = ("original", "constant", "dates")
PAPER = dict(users=215, samples=24778, test_samples=5171, test_class_counts=(2856, 1639, 438, 238),
             min_per_user=61, max_per_user=432)
PERIOD_REMOTE_FROM = pd.Timestamp("2020-03-16")     # B9, as in pnstudy.data.build_person_week
PERIOD_RETURN_FROM = pd.Timestamp("2021-09-13")
#: released model name -> name in Feng's tables (pnstudy.module_a.FENG_MODELS)
PRINTED_NAME = {"RandomForest": "Random Forest", "DecisionTree": "Decision Tree", "XGBoost": "XGBoost",
                "LightGBM": "LightGBM", "SVM": "SVM", "LogisticRegression": "Logistic Regression", "MLP": "MLP",
                "TCN": "TCN", "LSTM-Attention": "LSTM+Attention", "Transformer": "Transformer"}
SUPPORT_Q71, SUPPORT_Q72 = -0.02, 0.02      # amendment, N7


# ------------------------------------------------------------------ the file
def split_column(columns) -> str:
    return "split_x" if "split_x" in columns else "split"


def feature_columns(columns) -> list:
    return [c for c in columns if c not in NON_FEATURE]


def read_samples(path: str) -> pd.DataFrame:
    """One row per sample: uid, eval_day, total, split, n_days. Sorted by uid, eval_day."""
    cols = pd.read_csv(path, nrows=0).columns
    sc = split_column(cols)
    d = pd.read_csv(path, usecols=["uid", "eval_day", "eval_score", "day", sc])
    g = d.groupby(["uid", "eval_day"], sort=False)
    s = g.agg(total=("eval_score", "first"), n_scores=("eval_score", "nunique"), split=(sc, "first"),
              n_splits=(sc, "nunique"), n_days=("day", "nunique")).reset_index()
    if (s["n_scores"] > 1).any() or (s["n_splits"] > 1).any():
        raise ValueError("a sample carries more than one score or split")
    s["eval_day"] = pd.to_datetime(s["eval_day"])
    s["split"] = s["split"].replace({"validation": "val"})
    return s[["uid", "eval_day", "total", "split", "n_days"]].sort_values(["uid", "eval_day"], kind="stable").reset_index(drop=True)


def structure(samples: pd.DataFrame, n_features: int) -> pd.DataFrame:
    """Structural counts against the paper. No score is involved."""
    y = fw.to_class(samples["total"].to_numpy(float), CUTS)
    per_user = samples.groupby("uid").size()
    t = (samples["split"] == "test").to_numpy()
    order = samples["split"].map({"train": 0, "val": 1, "test": 2})
    in_order = samples.assign(o=order).groupby("uid")["o"].apply(lambda x: bool((np.diff(x.to_numpy()) >= 0).all()))
    rows = [("users", samples["uid"].nunique(), PAPER["users"]), ("samples", len(samples), PAPER["samples"]),
            ("feature columns", n_features, 35),
            ("samples per user, minimum", int(per_user.min()), PAPER["min_per_user"]),
            ("samples per user, maximum", int(per_user.max()), PAPER["max_per_user"]),
            ("lowest-class share, all samples", float((y == 0).mean()), 0.6246),
            ("test samples", int(t.sum()), PAPER["test_samples"])]
    rows += [(f"test samples, class {k}", int((y[t] == k).sum()), PAPER["test_class_counts"][k]) for k in range(4)]
    rows += [("train samples", int((samples["split"] == "train").sum()), np.nan),
             ("validation samples", int((samples["split"] == "val").sum()), np.nan),
             ("users whose split is in time order", int(in_order.sum()), np.nan),
             ("days per sample, minimum", int(samples["n_days"].min()), 14),
             ("days per sample, maximum", int(samples["n_days"].max()), 14)]
    out = pd.DataFrame(rows, columns=["quantity", "file", "paper"])
    out["matches_paper"] = np.where(out["paper"].isna(), "", np.where(np.isclose(out["file"], out["paper"], atol=5e-5), "yes", "NO"))
    return out


# ------------------------------------------------------------------ ladder
def ladder(samples: pd.DataFrame, cuts: Sequence[float] = CUTS):
    """No-sensor predictors on the test samples, by Module A's registered functions (M4 to M9).

    The person's history is the file's own samples (the amendment's text). Returns (test, info): ``test`` has one
    row per test sample with uid, eval_day, y and one class column per predictor; ``info`` holds the predictor
    chosen on validation, the EWM weights and the validation scores.
    """
    split = samples["split"].to_numpy()
    answers = pd.DataFrame({"uid": samples["uid"].to_numpy(), "date": samples["eval_day"].to_numpy(),
                            "phq4_total": samples["total"].to_numpy(float)})
    y = fw.to_class(samples["total"].to_numpy(float), cuts)
    last_tot = ma.last_answer_at(samples, answers)
    lv = ma.ewm_levels_at(samples, answers)
    loo = ma.loo_week_predictions(samples, answers)
    p_val, _, lam_tr, _ = ma._no_sensor_predictions(samples, split, answers, cuts, ["train"], lv, loo, last_tot)
    v = split == "val"
    val = pd.DataFrame([dict(predictor=nm, val_accuracy=fw.accuracy(y[v], p[v]),
                             val_macro_f1=fw.macro_f1(y[v], p[v], labels=LABELS), eligible=nm in ma.ELIGIBLE)
                        for nm, p in p_val.items()])
    el = val[val["eligible"]]
    best = el.sort_values(["val_accuracy", "val_macro_f1"], ascending=False, kind="stable").iloc[0]["predictor"]
    p_test, filled, lam_fit, _ = ma._no_sensor_predictions(samples, split, answers, cuts, ["train", "val"], lv, loo, last_tot)
    t = split == "test"
    test = pd.DataFrame({"uid": samples["uid"].to_numpy()[t], "eval_day": samples["eval_day"].to_numpy()[t], "y": y[t]})
    for nm, p in p_test.items():
        test[nm] = p[t]
    info = dict(best=best, lambda_train=lam_tr, lambda_fit=lam_fit, val=val,
                n_filled={nm: int(m[t].sum()) for nm, m in filled.items()})
    return test.reset_index(drop=True), info


# ------------------------------------------------------------------ input variants
def read_terms(calendar_csv: str) -> pd.DataFrame:
    cal = pd.read_csv(calendar_csv, dtype=str).fillna("")
    terms = cal[cal["row_type"] == "term"].copy()
    for c in ("classes_begin", "classes_end", "exam_end"):
        terms[c] = pd.to_datetime(terms[c])
    return terms.sort_values("classes_begin").reset_index(drop=True)


def date_fields(days, terms: pd.DataFrame) -> pd.DataFrame:
    """Date fields of each day, from the registrar calendar only (B9, B10): phase (in term, exam, break),
    week of term (1 = the ISO week of the first day of classes; 0 in a break), period, day of week."""
    d = pd.DatetimeIndex(pd.to_datetime(days)).normalize()
    phase = np.full(len(d), "break", dtype=object)
    wot = np.zeros(len(d))
    for r in terms.itertuples():
        first_week = r.classes_begin - pd.Timedelta(days=r.classes_begin.weekday())
        in_term = (d >= r.classes_begin) & (d <= r.classes_end)
        exam = (d > r.classes_end) & (d <= r.exam_end)
        phase[in_term] = "in_term"
        phase[exam] = "exam"
        both = in_term | exam
        wot[both] = ((d[both] - first_week).days // 7 + 1)
    out = pd.DataFrame({"date_in_term": (phase == "in_term").astype(float), "date_exam": (phase == "exam").astype(float),
                        "date_break": (phase == "break").astype(float), "date_week_of_term": wot,
                        "date_remote": ((d >= PERIOD_REMOTE_FROM) & (d < PERIOD_RETURN_FROM)).astype(float),
                        "date_post_return": (d >= PERIOD_RETURN_FROM).astype(float)})
    for k in range(7):
        out[f"date_dow_{k}"] = (d.weekday == k).astype(float)
    return out


def write_variant(src: str, dst: str, kind: str, calendar_csv: Optional[str] = None) -> list:
    """Write a version of the input file in which only the feature columns differ.

    ``constant``: every feature is 0, so a model with a user identity has identity only.
    ``dates``: the features are replaced by ``date_fields`` of each row's day.
    Rows, order, uid, eval_day, eval_score, day, window_len and the split are unchanged. Returns the new feature names.
    """
    df = pd.read_csv(src)
    feats = feature_columns(df.columns)
    if kind == "constant":
        df[feats] = 0.0
        new = feats
    elif kind == "dates":
        if calendar_csv is None:
            raise ValueError("the dates variant needs the calendar file")
        uniq = pd.Series(pd.to_datetime(df["day"]).dt.normalize().unique())
        f = date_fields(uniq, read_terms(calendar_csv))
        f.index = uniq.to_numpy()
        fields = f.loc[pd.to_datetime(df["day"]).dt.normalize().to_numpy()].reset_index(drop=True)
        df = pd.concat([df.drop(columns=feats).reset_index(drop=True), fields], axis=1)
        new = list(f.columns)
    else:
        raise ValueError(f"unknown variant {kind!r}")
    df.to_csv(dst, index=False)
    return new


# ------------------------------------------------------------------ released predictions
def column_name(variant: str, with_id: bool, model: str, window: int, seed: int = 42) -> str:
    return f"{variant}|{'id' if with_id else 'noid'}|{model}|w{window}" + ("" if seed == 42 else f"|seed{seed}")


def attach_released(test: pd.DataFrame, pred: pd.DataFrame, variant: str, with_id: bool, seed: int = 42,
                    windows: Sequence[int] = WINDOWS) -> pd.DataFrame:
    """Add one column per released model and window. ``pred`` is the driver's file (model, test_window, uid,
    eval_day, label, y_pred). Rows are matched on (uid, eval_day) and the true labels must agree."""
    out = test.copy()
    key = pd.MultiIndex.from_frame(out[["uid", "eval_day"]])
    p = pred[pred["test_window"].isin(list(windows))].copy()
    p["eval_day"] = pd.to_datetime(p["eval_day"])
    for (model, window), g in p.groupby(["model", "test_window"], sort=True):
        g = g.set_index(["uid", "eval_day"])
        if len(g) != len(out) or not g.index.is_unique:
            raise ValueError(f"{model} window {window}: {len(g)} predictions for {len(out)} test samples")
        g = g.reindex(key)
        if g["y_pred"].isna().any() or not np.array_equal(g["label"].to_numpy().astype(int), out["y"].to_numpy()):
            raise ValueError(f"{model} window {window}: predictions do not match the test samples")
        out[column_name(variant, with_id, model, int(window), seed)] = g["y_pred"].to_numpy().astype(int)
    return out


# ------------------------------------------------------------------ scores
def _stat(names):
    def stat(d: pd.DataFrame):
        y = d["y"].to_numpy()
        res = {}
        for nm in names:
            p = d[nm].to_numpy()
            res[f"{nm}|accuracy"] = fw.accuracy(y, p)
            res[f"{nm}|macro_f1"] = fw.macro_f1(y, p, labels=LABELS)
        return res
    return stat


def score_all(test: pd.DataFrame, names: Sequence[str], n_boot: int = bs.N_BOOT, seed: int = SEED) -> pd.DataFrame:
    boot = bs.person_bootstrap(test[["uid", "y", *names]], _stat(list(names)), n_boot=n_boot, seed=seed)
    rows = []
    for nm in names:
        a, f = boot.loc[f"{nm}|accuracy"], boot.loc[f"{nm}|macro_f1"]
        rows.append(dict(predictor=nm, accuracy=a["estimate"], accuracy_lo=a["lo"], accuracy_hi=a["hi"],
                         macro_f1=f["estimate"], macro_f1_lo=f["lo"], macro_f1_hi=f["hi"],
                         n_people=int(a["n_people"]), n_samples=len(test)))
    return pd.DataFrame(rows)


def paired(test: pd.DataFrame, a: str, b: str, n_boot: int = bs.N_BOOT, seed: int = SEED) -> dict:
    """a minus b on the same person-bootstrap draws: accuracy and macro-F1, each (estimate, lo, hi)."""
    pa = bs.paired_difference(test, "y", a, b, fw.accuracy, n_boot=n_boot, seed=seed).loc["a_minus_b"]
    pf = bs.paired_difference(test, "y", a, b, lambda t, p: fw.macro_f1(t, p, labels=LABELS), n_boot=n_boot, seed=seed).loc["a_minus_b"]
    return dict(a=a, b=b, accuracy=float(pa["estimate"]), accuracy_lo=float(pa["lo"]), accuracy_hi=float(pa["hi"]),
                macro_f1=float(pf["estimate"]), macro_f1_lo=float(pf["lo"]), macro_f1_hi=float(pf["hi"]),
                n_people=int(pa["n_people"]), n_samples=len(test))


def parse_column(name: str) -> dict:
    parts = name.split("|")
    return dict(variant=parts[0], identity=parts[1], model=parts[2], window=int(parts[3][1:]),
                seed=int(parts[4][4:]) if len(parts) > 4 else 42)


def best_released(scores: pd.DataFrame) -> str:
    """The released model run (original features, seed 42) with the highest test accuracy, over models, identity
    settings and windows. Ties go to the higher macro-F1, then to the first in table order."""
    s = scores[scores["predictor"].str.startswith("original|") & ~scores["predictor"].str.contains(r"\|seed")]
    return s.sort_values(["accuracy", "macro_f1"], ascending=False, kind="stable").iloc[0]["predictor"]


def counterpart(name: str, variant: str) -> str:
    return variant + name[len("original"):]


def verdict(q71: dict, q72: dict, q73: dict) -> dict:
    """The amendment's rule for N7, on the accuracy intervals."""
    supports = q71["accuracy_lo"] > SUPPORT_Q71 and q72["accuracy_hi"] < SUPPORT_Q72 and q73["accuracy_hi"] < SUPPORT_Q72
    against = q71["accuracy_hi"] < SUPPORT_Q71 or q72["accuracy_lo"] > 0 or q73["accuracy_lo"] > 0
    label = "counts against the reading" if against else ("supports the reading" if supports else "not settled")
    parts = dict(q71_supports=q71["accuracy_lo"] > SUPPORT_Q71, q71_against=q71["accuracy_hi"] < SUPPORT_Q71,
                 q72_supports=q72["accuracy_hi"] < SUPPORT_Q72, q72_against=q72["accuracy_lo"] > 0,
                 q73_supports=q73["accuracy_hi"] < SUPPORT_Q72, q73_against=q73["accuracy_lo"] > 0)
    return dict(verdict=label, **parts)


def attribution_table(test: pd.DataFrame, n_boot: int = bs.N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Beside the rule, and free of any choice made on the test set: for EVERY released run on the original
    features (seed 42), the paired difference from the same run on constant features and on date fields."""
    rows = []
    for col in test.columns:
        if not col.startswith("original|") or "|seed" in col:
            continue
        c = parse_column(col)
        for variant in ("constant", "dates"):
            other = counterpart(col, variant)
            if other not in test.columns:
                continue
            d = paired(test, col, other, n_boot, seed)
            rows.append(dict(model=c["model"], identity=c["identity"], window=c["window"], compared_with=variant,
                             accuracy_difference=d["accuracy"], accuracy_lo=d["accuracy_lo"], accuracy_hi=d["accuracy_hi"],
                             macro_f1_difference=d["macro_f1"], macro_f1_lo=d["macro_f1_lo"], macro_f1_hi=d["macro_f1_hi"],
                             interval_above_zero=d["accuracy_lo"] > 0, interval_below_0_02=d["accuracy_hi"] < SUPPORT_Q72,
                             n_people=d["n_people"], n_samples=d["n_samples"]))
    return pd.DataFrame(rows)


def reproduction_check(scores: pd.DataFrame) -> pd.DataFrame:
    """Our run of each released model (original features, seed 42) beside its printed score."""
    rows = []
    for r in scores.itertuples():
        if not r.predictor.startswith("original|") or "|seed" in r.predictor:
            continue
        c = parse_column(r.predictor)
        printed = ma.FENG_MODELS.get(PRINTED_NAME.get(c["model"], ""))
        if printed is None:
            continue
        acc_with, f1_with, acc_gain, f1_gain, reconcilable = printed
        p_acc = acc_with if c["identity"] == "id" else acc_with - acc_gain
        p_f1 = f1_with if c["identity"] == "id" else f1_with - f1_gain
        rows.append(dict(model=c["model"], identity=c["identity"], window=c["window"], accuracy=r.accuracy,
                         printed_accuracy=p_acc, accuracy_minus_printed=r.accuracy - p_acc, macro_f1=r.macro_f1,
                         printed_macro_f1=p_f1, macro_f1_minus_printed=r.macro_f1 - p_f1,
                         printed_cells_reconcilable=reconcilable, within_0_02=abs(r.accuracy - p_acc) <= 0.02,
                         n_people=r.n_people, n_samples=r.n_samples))
    return pd.DataFrame(rows)


def seed_sensitivity(scores: pd.DataFrame) -> pd.DataFrame:
    s = scores[scores["predictor"].str.startswith("original|id|")].copy()
    if s.empty:
        return pd.DataFrame()
    meta = pd.DataFrame([parse_column(p) for p in s["predictor"]], index=s.index)
    s = pd.concat([s, meta], axis=1)
    g = s.groupby(["model", "window"])
    out = g.agg(n_seeds=("seed", "nunique"), accuracy_mean=("accuracy", "mean"), accuracy_min=("accuracy", "min"),
                accuracy_max=("accuracy", "max"), macro_f1_mean=("macro_f1", "mean"), n_people=("n_people", "first"),
                n_samples=("n_samples", "first")).reset_index()
    return out[out["n_seeds"] > 1].reset_index(drop=True)


# ------------------------------------------------------------------ driver
def analyse(samples: pd.DataFrame, predictions: Dict[tuple, pd.DataFrame], n_boot: int = bs.N_BOOT, seed: int = SEED) -> dict:
    """``predictions`` maps (variant, with_id, seed) to the driver's prediction table."""
    test, info = ladder(samples)
    ladder_names = [c for c in test.columns if c not in ("uid", "eval_day", "y")]
    for (variant, with_id, sd), pred in sorted(predictions.items(), key=lambda kv: (VARIANTS.index(kv[0][0]), kv[0][1], kv[0][2])):
        test = attach_released(test, pred, variant, with_id, sd)
    names = [c for c in test.columns if c not in ("uid", "eval_day", "y")]
    scores = score_all(test, names, n_boot=n_boot, seed=seed)
    scores.insert(1, "kind", np.where(scores["predictor"].isin(ladder_names), "no-sensor ladder", "released code"))
    best_ns = info["best"]
    top = best_released(scores)
    pairs = [dict(quantity="Q7.1 best no-sensor minus best released model", **paired(test, best_ns, top, n_boot, seed))]
    out = dict(test_columns=names, scores=scores, info=info, best_no_sensor=best_ns, best_released=top,
               n_test=len(test), n_people=int(test["uid"].nunique()))
    have = {v: counterpart(top, v) in test.columns for v in ("constant", "dates")}
    if have["constant"]:
        pairs.append(dict(quantity="Q7.2 original features minus constant features, best released model",
                          **paired(test, top, counterpart(top, "constant"), n_boot, seed)))
    if have["dates"]:
        pairs.append(dict(quantity="Q7.3 original features minus date fields, best released model",
                          **paired(test, top, counterpart(top, "dates"), n_boot, seed)))
    for nm in ("last", "ewm", "id_only", "always_normal"):
        if nm != best_ns:
            pairs.append(dict(quantity=f"beside: {nm} minus best released model", **paired(test, nm, top, n_boot, seed)))
    out["pairs"] = pd.DataFrame(pairs)
    if have["constant"] and have["dates"]:
        out["verdict"] = verdict(pairs[0], pairs[1], pairs[2])
    else:
        out["verdict"] = dict(verdict="not computed: attribution runs missing")
    out["attribution"] = attribution_table(test, n_boot, seed)
    out["reproduction"] = reproduction_check(scores)
    out["seeds"] = seed_sensitivity(scores)
    return out


def _f(x, k=4):
    return f"{x:.{k}f}"


def verdict_markdown(res: dict, struct: pd.DataFrame, meta: dict) -> str:
    p = res["pairs"].set_index("quantity")
    v = res["verdict"]
    sc = res["scores"].set_index("predictor")
    top, ns = res["best_released"], res["best_no_sensor"]
    L = ["# N7. The released Feng code on identical samples (exploratory, Amendment 2)", "",
         f"**Result by the amendment's rule: {v['verdict']}.**", "",
         f"Test samples: {res['n_test']} from {res['n_people']} people. Intervals: 95%, person bootstrap, {meta['n_boot']} draws.", "",
         "## Deciding quantities", "", "| Quantity | Accuracy difference | Macro-F1 difference |", "|---|---|---|"]
    for q, r in p.iterrows():
        L.append(f"| {q} | {_f(r.accuracy)} [{_f(r.accuracy_lo)}, {_f(r.accuracy_hi)}] | {_f(r.macro_f1)} [{_f(r.macro_f1_lo)}, {_f(r.macro_f1_hi)}] |")
    L += ["", f"- Best no-sensor predictor (chosen on validation): `{ns}`, accuracy {_f(sc.loc[ns, 'accuracy'])} "
              f"[{_f(sc.loc[ns, 'accuracy_lo'])}, {_f(sc.loc[ns, 'accuracy_hi'])}].",
          f"- Best released model (highest test accuracy): `{top}`, accuracy {_f(sc.loc[top, 'accuracy'])} "
          f"[{_f(sc.loc[top, 'accuracy_lo'])}, {_f(sc.loc[top, 'accuracy_hi'])}].",
          "- Rule: supports if the Q7.1 interval lies above -0.02 and the Q7.2 and Q7.3 intervals lie below +0.02; "
          "counts against if the Q7.1 interval lies wholly below -0.02, or the Q7.2 or Q7.3 interval lies wholly above 0."]
    if "q71_supports" in v:
        L.append(f"- Parts: Q7.1 supports {v['q71_supports']}, against {v['q71_against']}; Q7.2 supports {v['q72_supports']}, "
                 f"against {v['q72_against']}; Q7.3 supports {v['q73_supports']}, against {v['q73_against']}.")
    att = res.get("attribution")
    if att is not None and len(att):
        L += ["", "## Beside the rule: every released model, not only the best", "",
              "The rule's model is chosen on the test set, which favours its score on the original features. "
              "The table counts, over all released runs, how the same paired differences fall.", "",
              "| Identity | Compared with | Runs | Interval wholly above 0 | Interval wholly below +0.02 | Median accuracy difference |",
              "|---|---|---|---|---|---|"]
        for (ident, comp), g in att.groupby(["identity", "compared_with"], sort=True):
            L.append(f"| {'with' if ident == 'id' else 'without'} | {comp} features | {len(g)} | {int(g['interval_above_zero'].sum())} | "
                     f"{int(g['interval_below_0_02'].sum())} | {_f(g['accuracy_difference'].median())} |")
    L += ["", "## The file against the paper (counts only)", "", "| Quantity | File | Paper | Match |", "|---|---|---|---|"]
    for r in struct.itertuples():
        paper = "" if pd.isna(r.paper) else f"{r.paper:g}"
        L.append(f"| {r.quantity} | {r.file:g} | {paper} | {r.matches_paper} |")
    L += ["", "## Run", ""] + [f"- {k}: {val}" for k, val in meta.items()]
    return "\n".join(L) + "\n"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="N7: scores and paired differences from the released code's predictions")
    ap.add_argument("--data", required=True, help="the Feng-format input file (original features)")
    ap.add_argument("--pred-dir", required=True, help="folder of driver predictions named pred_<variant>_<id|noid>_<ml|dl>[_seed<k>].csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=bs.N_BOOT)
    a = ap.parse_args(argv)
    start = pd.Timestamp.now(tz="UTC")
    samples = read_samples(a.data)
    struct = structure(samples, len(feature_columns(pd.read_csv(a.data, nrows=0).columns)))
    preds: Dict[tuple, pd.DataFrame] = {}
    for fn in sorted(os.listdir(a.pred_dir)):
        if not (fn.startswith("pred_") and fn.endswith(".csv")):
            continue
        parts = fn[5:-4].split("_")
        variant, ident = parts[0], parts[1]
        sd = int(parts[3][4:]) if len(parts) > 3 else 42
        key = (variant, ident == "id", sd)
        df = pd.read_csv(os.path.join(a.pred_dir, fn))
        preds[key] = pd.concat([preds[key], df], ignore_index=True) if key in preds else df
    res = analyse(samples, preds, n_boot=a.n_boot)
    os.makedirs(a.out, exist_ok=True)
    meta = {"started (UTC)": str(start), "n_boot": a.n_boot, "seed": SEED,
            "explore_feng.py sha256": sha256_file(__file__), "input file sha256": sha256_file(a.data),
            "prediction sets": ", ".join(f"{v}/{'id' if i else 'noid'}/seed{s}" for v, i, s in sorted(preds))}
    struct.to_csv(os.path.join(a.out, "structure.csv"), index=False)
    res["scores"].to_csv(os.path.join(a.out, "scores.csv"), index=False, float_format="%.4f")
    res["pairs"].to_csv(os.path.join(a.out, "paired_differences.csv"), index=False, float_format="%.4f")
    res["attribution"].to_csv(os.path.join(a.out, "attribution_all_models.csv"), index=False, float_format="%.4f")
    res["reproduction"].to_csv(os.path.join(a.out, "reproduction_check.csv"), index=False, float_format="%.4f")
    res["seeds"].to_csv(os.path.join(a.out, "dl_seed_sensitivity.csv"), index=False, float_format="%.4f")
    res["info"]["val"].to_csv(os.path.join(a.out, "ladder_validation.csv"), index=False, float_format="%.4f")
    meta["finished (UTC)"] = str(pd.Timestamp.now(tz="UTC"))
    with open(os.path.join(a.out, "q7_verdict.md"), "w") as f:
        f.write(verdict_markdown(res, struct, meta))
    pd.DataFrame([dict(key=k, value=v) for k, v in meta.items()]).to_csv(os.path.join(a.out, "run_info.csv"), index=False)
    print("N7:", res["verdict"]["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
