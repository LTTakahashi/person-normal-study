"""Forward-only utilities and the four no-sensor predictors (Modules A, F).

Input everywhere: a LONG person-week DataFrame with one row per answered
person-week and the columns uid, week (integer index), value.

"Forward-only" means every prediction for week t uses the person's own
answers from weeks < t only, and anything that is fitted (the smoothing
weight, a person's usual class) is fitted on training rows that come earlier
than the rows it is scored on.

Utilities
---------
chronological_split  per-person split by fraction of answered weeks
thin                 keep one answer every k weeks
carry_forward        last answer (or mean of the last n) before each target
                     week, with the baseline's age in weeks

No-sensor predictors
--------------------
predict_last         the person's last answer
ewm_predict          exponentially weighted mean of the person's past answers
choose_lambda        picks the weight on training rows only
loo_week_mean        mean of everyone else's answer in the same week
id_only              the person's training-period modal class / mean

Scores
------
to_class, accuracy, balanced_accuracy, macro_f1, score, score_table
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "PHQ4_CUTS", "to_class", "accuracy", "balanced_accuracy", "macro_f1", "score",
    "score_table", "chronological_split", "thin", "carry_forward", "predict_last",
    "ewm_predict", "choose_lambda", "loo_week_mean", "id_only",
]

#: class cut-points on the PHQ-4 total.  'published' = Normal 0-3, Mild 4-6,
#: Moderate 7-9, Severe 10-12 (used by the published CES tasks);
#: 'kroenke' = 0-2, 3-5, 6-8, 9-12 (the original PHQ-4 bands).
PHQ4_CUTS = {"published": (3.5, 6.5, 9.5), "kroenke": (2.5, 5.5, 8.5)}


# ------------------------------------------------------------------ scores
def to_class(values, cuts: Sequence[float] = PHQ4_CUTS["published"]) -> np.ndarray:
    """Class index 0..len(cuts) of each value; NaN -> -1."""
    v = np.asarray(values, dtype=float)
    out = np.searchsorted(np.asarray(cuts, float), v, side="right")
    return np.where(np.isfinite(v), out, -1)


def _clean(y_true, y_pred):
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred differ in length")
    return yt, yp


def accuracy(y_true, y_pred) -> float:
    yt, yp = _clean(y_true, y_pred)
    return float(np.mean(yt == yp)) if len(yt) else np.nan


def balanced_accuracy(y_true, y_pred) -> float:
    """Mean recall over the classes present in y_true."""
    yt, yp = _clean(y_true, y_pred)
    rec = [np.mean(yp[yt == c] == c) for c in np.unique(yt)]
    return float(np.mean(rec)) if rec else np.nan


def macro_f1(y_true, y_pred, labels: Optional[Sequence] = None) -> float:
    """Unweighted mean F1 over ``labels`` (default: every class present in
    y_true or y_pred, as in scikit-learn).  A class with no true and no
    predicted cases scores 0."""
    yt, yp = _clean(y_true, y_pred)
    labels = np.union1d(yt, yp) if labels is None else np.asarray(labels)
    f = []
    for c in labels:
        tp = np.sum((yt == c) & (yp == c))
        den = np.sum(yt == c) + np.sum(yp == c)
        f.append(2.0 * tp / den if den > 0 else 0.0)
    return float(np.mean(f)) if len(f) else np.nan


def score(y_true, y_pred, labels: Optional[Sequence] = None) -> Dict[str, float]:
    """accuracy, balanced accuracy and macro-F1 on rows where both are valid
    (class >= 0)."""
    yt, yp = _clean(y_true, y_pred)
    ok = (yt >= 0) & (yp >= 0)
    return dict(n=int(ok.sum()), accuracy=accuracy(yt[ok], yp[ok]),
                balanced_accuracy=balanced_accuracy(yt[ok], yp[ok]),
                macro_f1=macro_f1(yt[ok], yp[ok], labels))


def score_table(y_true, preds: Dict[str, Sequence], labels: Optional[Sequence] = None) -> pd.DataFrame:
    """One row of scores per named predictor."""
    return pd.DataFrame({k: score(y_true, v, labels) for k, v in preds.items()}).T


# --------------------------------------------------------------- utilities
def chronological_split(df: pd.DataFrame, fractions: Sequence[float] = (0.7, 0.1, 0.2),
                        names: Sequence[str] = ("train", "val", "test"),
                        uid: str = "uid", week: str = "week") -> pd.Series:
    """Per-person chronological split by fraction of that person's answered
    weeks (default: first 70% train, next 10% validation, last 20% test).

    A person with n rows gets floor(c*n) rows up to each cumulative fraction c;
    the last part takes the remainder.  Returns a Series of split names
    aligned with ``df.index``.
    """
    if abs(sum(fractions) - 1) > 1e-9 or len(fractions) != len(names):
        raise ValueError("fractions must sum to 1 and match names")
    rank = df.groupby(uid)[week].rank(method="first").to_numpy() - 1
    n = df.groupby(uid)[week].transform("size").to_numpy()
    cum = np.cumsum(fractions)[:-1]
    bounds = np.floor(cum[None, :] * n[:, None] + 1e-9)
    part = (rank[:, None] >= bounds).sum(axis=1)
    return pd.Series(np.asarray(names, dtype=object)[part], index=df.index, name="split")


def thin(df: pd.DataFrame, every: int, uid: str = "uid", week: str = "week",
         mode: str = "grid", offset: int = 0) -> pd.DataFrame:
    """Keep one answer every ``every`` weeks.

    mode='grid'   prompts fall on a fixed schedule counted from the person's
                  first answered week (+ offset); a prompt week without an
                  answer is simply lost, as a missed prompt would be.
    mode='greedy' keep the first answer, then the next answer at least
                  ``every`` weeks after the last one kept.
    """
    if every < 1:
        raise ValueError("every must be >= 1")
    d = df.sort_values([uid, week])
    if mode == "grid":
        first = d.groupby(uid)[week].transform("min")
        keep = ((d[week] - first - offset) % every == 0).to_numpy()
    elif mode == "greedy":
        keep = np.zeros(len(d), dtype=bool)
        wk = d[week].to_numpy()
        codes = pd.factorize(d[uid])[0]
        last_code, last_week = -1, 0
        for i in range(len(d)):
            if codes[i] != last_code or wk[i] - last_week >= every:
                keep[i] = True
                last_code, last_week = codes[i], wk[i]
    else:
        raise ValueError("mode must be 'grid' or 'greedy'")
    return d[keep].copy()


def carry_forward(answers: pd.DataFrame, targets: pd.DataFrame, uid: str = "uid",
                  week: str = "week", value: str = "value", n_last: int = 1,
                  max_age: Optional[int] = None) -> pd.DataFrame:
    """Baseline carried forward to each target person-week.

    For every row of ``targets`` (uid, week = t) take the person's answers in
    ``answers`` with week < t, and return the mean of the last ``n_last`` of
    them.  Returns a DataFrame aligned with ``targets.index`` with columns
    baseline, baseline_age (weeks from the most recent answer used to t) and
    n_used.  Targets with no earlier answer, or whose most recent answer is
    older than ``max_age``, get NaN.
    """
    a = answers[[uid, week, value]].dropna().sort_values([uid, week])
    groups = {k: (g[week].to_numpy(), np.concatenate([[0.0], np.cumsum(g[value].to_numpy(float))]))
              for k, g in a.groupby(uid, sort=False)}
    base = np.full(len(targets), np.nan)
    age = np.full(len(targets), np.nan)
    used = np.zeros(len(targets), dtype=int)
    t_week = targets[week].to_numpy()
    for k, pos in targets.groupby(uid, sort=False).indices.items():
        if k not in groups:
            continue
        wk, cs = groups[k]
        j = np.searchsorted(wk, t_week[pos], side="left")       # answers strictly before t
        ok = j > 0
        lo = np.maximum(j - n_last, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = (cs[j] - cs[lo]) / (j - lo)
        base[pos] = np.where(ok, m, np.nan)
        age[pos] = np.where(ok, t_week[pos] - wk[np.maximum(j - 1, 0)], np.nan)
        used[pos] = np.where(ok, j - lo, 0)
    if max_age is not None:
        old = age > max_age
        base[old], age[old], used[old] = np.nan, np.nan, 0
    return pd.DataFrame({"baseline": base, "baseline_age": age, "n_used": used},
                        index=targets.index)


# -------------------------------------------------------------- predictors
def predict_last(df: pd.DataFrame, uid: str = "uid", week: str = "week",
                 value: str = "value") -> pd.Series:
    """Predictor 1: the person's last answer before each week (NaN for a
    person's first answer).  Aligned with ``df.index``."""
    return carry_forward(df, df, uid, week, value)["baseline"].rename("pred_last")


def ewm_predict(df: pd.DataFrame, lam, uid: str = "uid", week: str = "week",
                value: str = "value", time_decay: bool = False):
    """Predictor 2: exponentially weighted mean of the person's PAST answers.

    For each person, in week order: the prediction for an answer is the
    running level m before that answer is seen; then
    m <- m + lam_eff * (answer - m).  The level starts at the first answer
    (whose own prediction is NaN).  ``lam`` is the weight on the newest answer
    (lam = 1 reproduces predict_last).  With ``time_decay=True`` the weight
    grows with the gap g in weeks since the previous answer:
    lam_eff = 1 - (1 - lam)**g.

    ``lam`` may be a number (returns a Series aligned with df.index) or a
    sequence (returns a DataFrame with one column per value).
    """
    lams = np.atleast_1d(np.asarray(lam, dtype=float))
    d = df[[uid, week, value]]
    ucode = pd.factorize(d[uid])[0]
    order = np.lexsort((d[week].to_numpy(), ucode))
    codes = ucode[order]
    wk = d[week].to_numpy()[order]
    val = d[value].to_numpy(float)[order]
    pred = np.full((len(d), len(lams)), np.nan)
    m = None
    for i in range(len(d)):
        if i == 0 or codes[i] != codes[i - 1]:
            m = np.full(len(lams), val[i])
            continue
        pred[i] = m
        le = 1.0 - (1.0 - lams) ** (wk[i] - wk[i - 1]) if time_decay else lams
        m = m + le * (val[i] - m)
    res = np.empty_like(pred)
    res[order] = pred
    if np.ndim(lam) == 0:
        return pd.Series(res[:, 0], index=df.index, name="pred_ewm")
    return pd.DataFrame(res, index=df.index, columns=[float(l) for l in lams])


def choose_lambda(train: pd.DataFrame, grid: Optional[Sequence[float]] = None,
                  uid: str = "uid", week: str = "week", value: str = "value",
                  time_decay: bool = False) -> Tuple[float, pd.Series]:
    """Choose the EWM weight on EARLIER data only: the value in ``grid`` with
    the smallest one-step-ahead squared error over the training rows.

    Returns (lambda, Series of mean squared error by lambda).
    """
    grid = np.round(np.arange(0.05, 1.0001, 0.05), 2) if grid is None else np.asarray(grid, float)
    P = ewm_predict(train, grid, uid, week, value, time_decay)
    err = P.sub(train[value].astype(float), axis=0) ** 2
    mse = err.mean(axis=0)
    return float(mse.idxmin()), mse


def loo_week_mean(df: pd.DataFrame, uid: str = "uid", week: str = "week",
                  value: str = "value", by: Optional[str] = None) -> pd.Series:
    """Predictor 3: the mean answer of everyone ELSE in the same week (within
    ``by`` groups if given).  NaN when nobody else answered that week.  Uses
    other people's answers from the same week, never the person's own."""
    keys = [df[week]] if by is None else [df[by], df[week]]
    v = df[value].astype(float)
    g = v.groupby(keys)
    n, s = g.transform("count"), g.transform("sum")
    others = n - v.notna().astype(int)
    return ((s - v.fillna(0.0)) / others.where(others > 0)).rename("pred_loo_week")


def id_only(train: pd.DataFrame, test: pd.DataFrame, kind: str = "class",
            uid: str = "uid", value: str = "value",
            cuts: Sequence[float] = PHQ4_CUTS["published"]) -> np.ndarray:
    """Predictor 4: what a model given only the user ID can know.

    kind='class' : the person's most common class in the TRAINING rows (ties
                   go to the lowest class);
    kind='mean'  : the person's training mean.
    People absent from training get the pooled training mode / mean.
    Returns an array aligned with the rows of ``test``.
    """
    tr = train[[uid, value]].dropna()
    if kind == "class":
        cls = to_class(tr[value], cuts)
        k = len(cuts) + 1
        codes, uids = pd.factorize(tr[uid])
        counts = np.zeros((len(uids), k), dtype=int)
        np.add.at(counts, (codes, cls), 1)
        per = pd.Series(counts.argmax(axis=1), index=uids)
        default = int(np.bincount(cls, minlength=k).argmax())
        return test[uid].map(per).fillna(default).to_numpy().astype(int)
    if kind == "mean":
        per = tr.groupby(uid)[value].mean()
        return test[uid].map(per).fillna(float(tr[value].mean())).to_numpy(float)
    raise ValueError("kind must be 'class' or 'mean'")
