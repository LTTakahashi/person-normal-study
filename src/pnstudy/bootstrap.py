"""Person-level bootstrap: resample PEOPLE, never weeks.

Input: a LONG DataFrame with a person column (default ``uid``) and whatever
columns the statistic needs (week, value, predictions, ...).  A draw takes
n_people people with replacement; a person drawn twice appears twice with all
of their rows.  Default 2,000 draws; percentile intervals.

Functions
---------
person_bootstrap      any statistic of the resampled long table
percentile_interval   (lo, hi) of an array of draws
paired_difference     interval for metric(predictor A) - metric(predictor B)
                      on the same rows (people resampled jointly)
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Union

import numpy as np
import pandas as pd

__all__ = ["person_bootstrap", "percentile_interval", "paired_difference",
           "person_index", "N_BOOT"]

N_BOOT = 2000


def percentile_interval(draws, level: float = 0.95, axis: int = 0):
    """Percentile interval (lo, hi) of bootstrap draws, ignoring NaN."""
    a = (1 - level) / 2
    d = np.asarray(draws, dtype=float)
    with np.errstate(all="ignore"):
        return np.nanquantile(d, a, axis=axis), np.nanquantile(d, 1 - a, axis=axis)


def person_index(uid_values) -> list:
    """Row positions of each person, as a list of integer arrays."""
    codes, _ = pd.factorize(np.asarray(uid_values), sort=True)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(codes.max() + 2))
    return [order[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]


def person_bootstrap(df: pd.DataFrame, stat_fn: Callable[[pd.DataFrame], Union[float, Dict[str, float], Sequence[float]]],
                     n_boot: int = N_BOOT, uid: str = "uid", seed: int = 0,
                     level: float = 0.95, relabel: bool = True,
                     return_draws: bool = False):
    """Bootstrap any statistic by resampling people.

    Parameters
    ----------
    df : long DataFrame with a ``uid`` column.
    stat_fn : function of a DataFrame of the same layout returning a number,
        a dict of numbers or a sequence of numbers.
    relabel : give each drawn copy of a person a new integer id in the ``uid``
        column (so a person drawn twice counts as two people in statistics
        that group by uid).  The original ids are never returned.
    Returns
    -------
    DataFrame indexed by statistic name with columns estimate, lo, hi, se
    (bootstrap standard deviation) and n_people; with ``return_draws=True``
    also the (n_boot, n_stats) array of draws.
    """
    groups = person_index(df[uid].to_numpy())
    n = len(groups)
    sizes = np.array([len(g) for g in groups])

    def as_series(v):
        if isinstance(v, dict):
            return pd.Series(v, dtype=float)
        if np.isscalar(v):
            return pd.Series({"stat": float(v)})
        return pd.Series(np.asarray(v, dtype=float))

    est = as_series(stat_fn(df))
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, len(est)))
    for b in range(n_boot):
        pick = rng.integers(0, n, n)
        idx = np.concatenate([groups[i] for i in pick])
        d = df.iloc[idx]
        if relabel:
            d = d.assign(**{uid: np.repeat(np.arange(n), sizes[pick])})
        draws[b] = as_series(stat_fn(d)).to_numpy()
    lo, hi = percentile_interval(draws, level)
    out = pd.DataFrame({"estimate": est.to_numpy(), "lo": lo, "hi": hi,
                        "se": np.nanstd(draws, axis=0, ddof=1), "n_people": n},
                       index=est.index)
    return (out, draws) if return_draws else out


def paired_difference(df: pd.DataFrame, y_true: str, pred_a: str, pred_b: str,
                      metric: Callable[[np.ndarray, np.ndarray], float],
                      n_boot: int = N_BOOT, uid: str = "uid", seed: int = 0,
                      level: float = 0.95) -> pd.DataFrame:
    """Paired person-level bootstrap for the difference between two predictors
    scored on the same rows.

    ``df`` has one row per test person-week with the true value/class in
    ``y_true`` and the two predictions in ``pred_a`` and ``pred_b``.
    ``metric(y_true, y_pred)`` returns a number (e.g. forward.accuracy).
    Each draw resamples people and scores both predictors on the SAME draw.

    Returns rows a, b, a_minus_b with estimate, lo, hi, se, n_people.
    """
    y = df[y_true].to_numpy()
    a = df[pred_a].to_numpy()
    b = df[pred_b].to_numpy()
    groups = person_index(df[uid].to_numpy())
    n = len(groups)
    rng = np.random.default_rng(seed)

    def score(idx):
        ma, mb = metric(y[idx], a[idx]), metric(y[idx], b[idx])
        return ma, mb, ma - mb

    est = score(np.arange(len(y)))
    draws = np.empty((n_boot, 3))
    for i in range(n_boot):
        idx = np.concatenate([groups[j] for j in rng.integers(0, n, n)])
        draws[i] = score(idx)
    lo, hi = percentile_interval(draws, level)
    return pd.DataFrame({"estimate": est, "lo": lo, "hi": hi,
                         "se": np.nanstd(draws, axis=0, ddof=1), "n_people": n},
                        index=["a", "b", "a_minus_b"])
