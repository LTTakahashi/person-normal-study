"""Retest correlation by gap for unevenly spaced, partly missing series.

Input: a LONG person-week DataFrame with one row per answered person-week,

    uid    person identifier
    week   integer week index on a shared calendar
    value  the score (PHQ-4 total, a weekly feature mean, ...)

For a gap of k weeks the retest correlation uses ALL pairs of answers by the
same person that are exactly k weeks apart, pooled over people.  Pearson and
Spearman (rank) versions are returned with the number of pairs and of people.
Uncertainty comes from a person-level cluster bootstrap: whole people are
resampled, never weeks.

Functions
---------
retest_by_gap      point estimates by gap (or by gap bin)
retest_bootstrap   the same with percentile intervals (2,000 draws by default)
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from .statespace import to_wide

__all__ = ["retest_by_gap", "retest_bootstrap", "pair_arrays"]

Gap = Union[int, Tuple[int, int]]


def _prepare(df, uid, week, value, week_range):
    Y, uids, weeks = to_wide(df, uid, week, value)
    if week_range is not None:
        lo, hi = week_range
        out = np.zeros(len(weeks), dtype=bool)
        if lo is not None:
            out |= weeks < lo
        if hi is not None:
            out |= weeks > hi
        Y = Y.copy()
        Y[:, out] = np.nan
    return Y, uids, weeks


def _groups(gaps, max_gap, T):
    """Normalise gaps to a list of (label_lo, label_hi, [k, ...])."""
    if gaps is None:
        max_gap = T - 1 if max_gap is None else min(max_gap, T - 1)
        gaps = range(1, max_gap + 1)
    out = []
    for g in gaps:
        if isinstance(g, (tuple, list)):
            lo, hi = int(g[0]), int(g[1])
        else:
            lo = hi = int(g)
        if lo < 1 or hi < lo:
            raise ValueError("gaps must be positive integers or (lo, hi) with lo <= hi")
        out.append((lo, hi, [k for k in range(lo, hi + 1) if k <= T - 1]))
    return out


def pair_arrays(Y: np.ndarray, ks: Sequence[int]):
    """All (earlier, later) answer pairs at the gaps ``ks`` in a people x weeks
    array.  Returns (x, y, person_index)."""
    xs, ys, ps = [], [], []
    for k in ks:
        a, b = Y[:, :-k], Y[:, k:]
        m = np.isfinite(a) & np.isfinite(b)
        i, _ = np.nonzero(m)
        xs.append(a[m]); ys.append(b[m]); ps.append(i)
    if not xs:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=int)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ps)


def _pearson(x, y):
    if len(x) < 3:
        return np.nan
    xc, yc = x - x.mean(), y - y.mean()
    d = np.sqrt((xc @ xc) * (yc @ yc))
    return float(xc @ yc / d) if d > 0 else np.nan


def retest_by_gap(df: pd.DataFrame, gaps: Optional[Sequence[Gap]] = None,
                  max_gap: Optional[int] = None, uid: str = "uid", week: str = "week",
                  value: str = "value",
                  week_range: Optional[Tuple[Optional[int], Optional[int]]] = None,
                  min_pairs: int = 30) -> pd.DataFrame:
    """Retest correlation at each gap.

    Parameters
    ----------
    df : long person-week DataFrame (uid, week, value); one row per answered
         person-week.
    gaps : gaps in weeks; each entry an int or an inclusive (lo, hi) bin whose
         pairs are pooled.  Default: every gap from 1 to ``max_gap`` (or the
         longest possible).
    week_range : (first, last) inclusive; only pairs with BOTH answers inside
         the range are used.  ``(None, c - 1)`` keeps pairs ending before a
         cut-off week c (e.g. everything before the remote period).
    min_pairs : gaps with fewer pairs get NaN correlations (counts still
         reported).

    Returns
    -------
    DataFrame with columns gap (bin midpoint), gap_lo, gap_hi, r_pearson,
    r_spearman, n_pairs, n_people (people contributing at least one pair).
    """
    Y, _, _ = _prepare(df, uid, week, value, week_range)
    rows = []
    for lo, hi, ks in _groups(gaps, max_gap, Y.shape[1]):
        x, y, p = pair_arrays(Y, ks)
        n = len(x)
        rp = rs = np.nan
        if n >= max(min_pairs, 3):
            rp = _pearson(x, y)
            rs = _pearson(stats.rankdata(x), stats.rankdata(y))
        rows.append(dict(gap=(lo + hi) / 2 if lo != hi else lo, gap_lo=lo, gap_hi=hi,
                         r_pearson=rp, r_spearman=rs, n_pairs=n,
                         n_people=int(len(np.unique(p)))))
    return pd.DataFrame(rows)


def _suff(x, y, p, N):
    """Per-person sums (n, sx, sy, sxx, syy, sxy), shape (N, 6)."""
    cols = [np.ones_like(x), x, y, x * x, y * y, x * y]
    return np.stack([np.bincount(p, weights=c, minlength=N) for c in cols], axis=1)


def _r_from_sums(S):
    n, sx, sy, sxx, syy, sxy = (S[..., i] for i in range(6))
    with np.errstate(all="ignore"):
        num = n * sxy - sx * sy
        den = np.sqrt((n * sxx - sx * sx) * (n * syy - sy * sy))
        r = num / den
    return np.where((n >= 3) & (den > 0), r, np.nan)


def retest_bootstrap(df: pd.DataFrame, gaps: Optional[Sequence[Gap]] = None,
                     max_gap: Optional[int] = None, n_boot: int = 2000, seed: int = 0,
                     level: float = 0.95, uid: str = "uid", week: str = "week",
                     value: str = "value",
                     week_range: Optional[Tuple[Optional[int], Optional[int]]] = None,
                     min_pairs: int = 30, exact_spearman: bool = False,
                     return_draws: bool = False):
    """Retest by gap with person-level bootstrap intervals.

    People are resampled with replacement (``n_boot`` draws, 2,000 by
    default); a drawn person brings all of their pairs.  Intervals are
    percentile intervals.

    Spearman: by default the ranks are computed once on the full sample and
    the resampling is applied to those ranks (fast; ignores the small change
    in ranks between resamples).  ``exact_spearman=True`` re-ranks inside every
    draw (slow; use for a few gaps).

    Returns the :func:`retest_by_gap` table with added columns
    r_pearson_lo/hi and r_spearman_lo/hi.  With ``return_draws=True`` returns
    (table, draws) where draws is a dict of (n_boot, n_gaps) arrays, so that
    differences between gaps can be bootstrapped (e.g. r(13) - r(156)).
    """
    Y, _, _ = _prepare(df, uid, week, value, week_range)
    N = Y.shape[0]
    groups = _groups(gaps, max_gap, Y.shape[1])
    rng = np.random.default_rng(seed)
    C = rng.multinomial(N, np.full(N, 1.0 / N), size=n_boot).astype(float)   # (B, N)
    a = (1 - level) / 2
    rows, dP, dS = [], [], []
    for lo, hi, ks in groups:
        x, y, p = pair_arrays(Y, ks)
        n = len(x)
        row = dict(gap=(lo + hi) / 2 if lo != hi else lo, gap_lo=lo, gap_hi=hi,
                   n_pairs=n, n_people=int(len(np.unique(p))))
        if n < max(min_pairs, 3):
            row.update(r_pearson=np.nan, r_spearman=np.nan, r_pearson_lo=np.nan,
                       r_pearson_hi=np.nan, r_spearman_lo=np.nan, r_spearman_hi=np.nan)
            rows.append(row)
            dP.append(np.full(n_boot, np.nan)); dS.append(np.full(n_boot, np.nan))
            continue
        rx, ry = stats.rankdata(x), stats.rankdata(y)
        bp = _r_from_sums(C @ _suff(x, y, p, N))
        if exact_spearman:
            order = np.argsort(p, kind="stable")
            starts = np.searchsorted(p[order], np.arange(N + 1))
            bs = np.empty(n_boot)
            for b in range(n_boot):
                idx = np.concatenate([np.tile(order[starts[i]:starts[i + 1]], int(c))
                                      for i, c in enumerate(C[b]) if c > 0])
                bs[b] = _pearson(stats.rankdata(x[idx]), stats.rankdata(y[idx])) if len(idx) > 2 else np.nan
        else:
            bs = _r_from_sums(C @ _suff(rx, ry, p, N))
        with np.errstate(all="ignore"):
            row.update(r_pearson=_pearson(x, y), r_spearman=_pearson(rx, ry),
                       r_pearson_lo=np.nanquantile(bp, a), r_pearson_hi=np.nanquantile(bp, 1 - a),
                       r_spearman_lo=np.nanquantile(bs, a), r_spearman_hi=np.nanquantile(bs, 1 - a))
        rows.append(row)
        dP.append(bp); dS.append(bs)
    cols = ["gap", "gap_lo", "gap_hi", "r_pearson", "r_pearson_lo", "r_pearson_hi",
            "r_spearman", "r_spearman_lo", "r_spearman_hi", "n_pairs", "n_people"]
    tab = pd.DataFrame(rows)[cols]
    if return_draws:
        return tab, dict(pearson=np.array(dP).T, spearman=np.array(dS).T)
    return tab
