"""A5 reference sensing models (Modules A and F).

Fixed in advance by the pre-registration (A5): an L2-penalised logistic
regression and a gradient-boosted tree model.  Inputs are the six weekly
features (section 4.3; distance per B13) as deviations from the person's
baseline (the person's mean over the rows the model is fitted on), plus the
carried-forward baseline.  Sensing is credited with the better of the two,
chosen on earlier data (validation part), never on test rows.

No hyper-parameter is tuned.  Settings (decision M9, fixed before any real
run): LogisticRegression(C=1.0, l1_ratio=0 [L2], lbfgs, max_iter=2000) on
standardised inputs with missing deviations set to 0 (= the person's mean)
plus one missing-indicator per feature; HistGradientBoostingClassifier
(max_iter=100, learning_rate=0.1, early_stopping=False, random_state=0) on
the raw deviations with NaN left for the model's native missing handling.

Functions
---------
FEATURES            the six registered feature columns
daily_transform     B13 distance rule on a person-day table
window_features     per-sample feature means over a day window (B12 >= 4 days)
person_deviations   feature minus the person's mean over fitting rows
make_design         deviation matrix + baseline column(s)
fit_lr / fit_gbt    the two models
fit_select          fit both on one part, choose by accuracy on another
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = ["FEATURES", "DIST_CAP_M", "daily_transform", "window_features",
           "person_deviations", "make_design", "fit_lr", "fit_gbt", "fit_select",
           "predict"]

FEATURES = ("sleep_duration", "unlock_duration_ep_0", "unlock_num_ep_0",
            "act_still_ep_0", "loc_dist_ep_0", "loc_visit_num_ep_0")
#: B13: days with distance above the Earth's circumference are missing.
DIST_CAP_M = 40_075_000.0
_ORIGIN = pd.Timestamp("2000-01-01")


def daily_transform(person_day: pd.DataFrame) -> pd.DataFrame:
    """uid, day number and the six features, with B13 applied to distance:
    values above 40,075 km set to missing, then log(1 + metres)."""
    d = pd.DataFrame({"uid": person_day["uid"].to_numpy(),
                      "dn": ((pd.to_datetime(person_day["day"]) - _ORIGIN) // pd.Timedelta(days=1)).to_numpy()})
    for f in FEATURES:
        v = person_day[f].to_numpy(float).copy()
        if f == "loc_dist_ep_0":
            v[v > DIST_CAP_M] = np.nan
            v = np.log1p(v)
        d[f] = v
    return d


def window_features(samples: pd.DataFrame, daily: pd.DataFrame, lo_off: int = -13,
                    hi_off: int = -7, min_days: int = 4, stat: str = "mean",
                    stat_distance: Optional[str] = None) -> pd.DataFrame:
    """Per sample, the mean (or median) of each feature over the days
    eval_day + lo_off .. eval_day + hi_off (default: the first 7 days of
    Feng's 14-day window, i.e. the test-time input).  B12: a feature is
    missing unless at least ``min_days`` days in the window have it.
    ``stat_distance`` overrides ``stat`` for distance (B13 sensitivity run:
    'median').  Returns a DataFrame aligned with ``samples.index``."""
    sdn = ((pd.to_datetime(samples["eval_day"]) - _ORIGIN) // pd.Timedelta(days=1)).to_numpy()
    out = np.full((len(samples), len(FEATURES)), np.nan)
    width = hi_off - lo_off + 1
    dgroups = {u: idx for u, idx in daily.groupby("uid", sort=False).indices.items()}
    dn_all = daily["dn"].to_numpy()
    vals_all = daily[list(FEATURES)].to_numpy(float)
    for u, pos in samples.groupby("uid", sort=False).indices.items():
        idx = dgroups.get(u)
        if idx is None:
            continue
        order = np.argsort(dn_all[idx])
        dn, vals = dn_all[idx][order], vals_all[idx][order]
        # dense day grid for this person
        lo_d, hi_d = dn.min(), dn.max()
        grid = np.full((hi_d - lo_d + 1, len(FEATURES)), np.nan)
        grid[dn - lo_d] = vals
        for p in pos:
            a, b = sdn[p] + lo_off - lo_d, sdn[p] + hi_off - lo_d
            a0, b0 = max(a, 0), min(b, len(grid) - 1)
            if b0 < a0:
                continue
            w = grid[a0:b0 + 1]
            n_ok = np.sum(np.isfinite(w), axis=0)
            for j, f in enumerate(FEATURES):
                st = stat_distance if (f == "loc_dist_ep_0" and stat_distance) else stat
                if n_ok[j] >= min_days:
                    out[p, j] = np.nanmedian(w[:, j]) if st == "median" else np.nanmean(w[:, j])
    assert width >= min_days
    return pd.DataFrame(out, index=samples.index, columns=list(FEATURES))


def person_deviations(feat: pd.DataFrame, uid: pd.Series, fit_mask) -> pd.DataFrame:
    """Feature minus the person's mean over the rows in ``fit_mask`` (NaN-aware).
    People without a fitted mean get NaN deviations."""
    fit_mask = np.asarray(fit_mask, bool)
    means = feat[fit_mask].groupby(uid[fit_mask].to_numpy()).mean()
    m = means.reindex(uid.to_numpy()).to_numpy()
    return pd.DataFrame(feat.to_numpy(float) - m, index=feat.index, columns=feat.columns)


def make_design(dev: pd.DataFrame, baseline) -> pd.DataFrame:
    """Design matrix: the six deviations plus the carried-forward baseline."""
    X = dev.copy()
    b = np.asarray(baseline, float)
    if b.ndim == 1:
        X["baseline"] = b
    else:
        for j in range(b.shape[1]):
            X[f"baseline{j}"] = b[:, j]
    return X


def _lr_matrix(X: pd.DataFrame, stats=None):
    A = X.to_numpy(float)
    miss = ~np.isfinite(A)
    if stats is None:
        mu = np.nanmean(np.where(miss, np.nan, A), axis=0)
        sd = np.nanstd(np.where(miss, np.nan, A), axis=0)
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        stats = (mu, sd)
    mu, sd = stats
    Z = (A - mu) / sd
    Z[miss] = 0.0
    return np.hstack([Z, miss[:, :len(FEATURES)].astype(float)]), stats


def fit_lr(X: pd.DataFrame, y) -> Dict:
    from sklearn.linear_model import LogisticRegression
    Z, stats = _lr_matrix(X)
    m = LogisticRegression(C=1.0, l1_ratio=0.0, solver="lbfgs", max_iter=2000)
    m.fit(Z, np.asarray(y))
    return {"kind": "lr", "model": m, "stats": stats}


def fit_gbt(X: pd.DataFrame, y, seed: int = 0) -> Dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, early_stopping=False,
                                       random_state=seed)
    m.fit(X.to_numpy(float), np.asarray(y))
    return {"kind": "gbt", "model": m}


def predict(fitted: Dict, X: pd.DataFrame) -> np.ndarray:
    if fitted["kind"] == "lr":
        Z, _ = _lr_matrix(X, fitted["stats"])
        return fitted["model"].predict(Z)
    return fitted["model"].predict(X.to_numpy(float))


def fit_select(X_fit: pd.DataFrame, y_fit, X_sel: pd.DataFrame, y_sel,
               metric=None) -> Tuple[str, Dict[str, float]]:
    """Fit both models on (X_fit, y_fit) and score them on (X_sel, y_sel)
    (default metric: accuracy).  Returns (chosen kind, {kind: score}).
    Ties go to the logistic regression (the simpler model)."""
    if metric is None:
        metric = lambda a, b: float(np.mean(np.asarray(a) == np.asarray(b)))
    sc = {}
    for kind, fn in (("lr", fit_lr), ("gbt", fit_gbt)):
        f = fn(X_fit, y_fit)
        sc[kind] = metric(np.asarray(y_sel), predict(f, X_sel))
    best = "lr" if sc["lr"] >= sc["gbt"] else "gbt"
    return best, sc
