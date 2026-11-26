"""Person / term / week decomposition of two variables (Module D).

Input: a LONG person-week DataFrame with one row per person-week and columns

    uid    person identifier
    term   term label of that week (any hashable; a person-term is the unit)
    x, y   the two variables (e.g. a weekly feature mean and the PHQ-4)
    week, cohort   only needed for shared-calendar removal

Each variable is split, using only rows where both are present, into

    v_itw = mu + P_i + T_it + W_itw

P_i = the person's mean minus the grand mean, T_it = the person-term mean
minus the person's mean, W_itw = the week's value minus its person-term mean.
The three parts are orthogonal over rows by construction, so with
rho_L = var(L) / var(v) (row-weighted variances)

    r_xy = sum over L in {person, term, week} of sqrt(rho_L^x * rho_L^y) * r_L

holds EXACTLY in the sample, where r_L is the correlation of the two
variables' level-L parts.

Known limit of the descriptive split, and the correction supplied.  A term
mean over n weeks still contains 1/n of the week-level (co)variance, and a
person mean part of the term- and week-level (co)variance.  So the
descriptive term-level correlation is pulled towards the week-level one (and
the person-level towards both) and the person and term shares are inflated.
Example from the tests: latent correlations (0.8, 0, -0.5) with 8 terms of 10
weeks appear as (0.73, -0.11, -0.5).  ``three_level`` therefore also returns
moment-corrected columns (``share_x_adj``, ``share_y_adj``, ``r_adj``) from the
unbalanced nested analysis of (co)variance: the week component is the
within-term mean square, and the term and person components have the lower
levels' expected contribution subtracted.  The corrected columns assume the
weeks inside a term are exchangeable; positive week-to-week autocorrelation
(the PHQ-4's fast part) leaves some under-correction.  The exact identity
holds for the descriptive columns only.

Functions
---------
three_level             shares, level correlations, weights, contributions
remove_shared_calendar  subtract the mean of the OTHER students in the same
                        cohort and week (leave-one-out)
"""
from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd

__all__ = ["three_level", "remove_shared_calendar", "LEVELS"]

LEVELS = ("person", "term", "week")


def _parts(v: pd.Series, uid: pd.Series, term: pd.Series):
    pm = v.groupby(uid).transform("mean")
    tm = v.groupby([uid, term]).transform("mean")
    return (pm - v.mean()).to_numpy(), (tm - pm).to_numpy(), (v - tm).to_numpy()


def three_level(df: pd.DataFrame, x: str, y: str, uid: str = "uid",
                term: str = "term") -> dict:
    """Three-level decomposition of the correlation between ``x`` and ``y``.

    Returns a dict with
      table  DataFrame indexed by level (person, term, week) with columns
             share_x, share_y (variance shares, each summing to 1), r (the
             level-specific correlation), weight = sqrt(share_x*share_y),
             contribution = weight * r, and the moment-corrected
             share_x_adj, share_y_adj, r_adj (see the module docstring; a
             negative variance estimate gives share 0 and r_adj NaN)
      r_total          Pearson correlation over all rows
      r_reconstructed  sum of the contributions (equals r_total)
      n_rows, n_people, n_person_terms
    """
    d = df[[uid, term, x, y]].dropna()
    px = _parts(d[x].astype(float), d[uid], d[term])
    py = _parts(d[y].astype(float), d[uid], d[term])
    vx = float(np.var(d[x].to_numpy(float)))
    vy = float(np.var(d[y].to_numpy(float)))
    rows = []
    for name, a, b in zip(LEVELS, px, py):
        va, vb = float(np.mean(a * a)), float(np.mean(b * b))
        r = float(np.mean(a * b) / np.sqrt(va * vb)) if va > 0 and vb > 0 else np.nan
        sx, sy = va / vx, vb / vy
        w = float(np.sqrt(sx * sy))
        rows.append(dict(level=name, share_x=sx, share_y=sy, r=r, weight=w,
                         contribution=0.0 if np.isnan(r) else w * r))
    tab = pd.DataFrame(rows).set_index("level")
    r_total = float(np.corrcoef(d[x].to_numpy(float), d[y].to_numpy(float))[0, 1])

    # ---- moment-corrected components (unbalanced nested ANOVA/ANCOVA) ----
    N = len(d)
    n_i = d.groupby(uid)[x].transform("size").to_numpy(float)
    n_it = d.groupby([uid, term])[x].transform("size").to_numpy(float)
    n_people = int(d[uid].nunique())
    n_pt = int(d.groupby([uid, term]).ngroups)
    df_w, df_t, df_p = N - n_pt, n_pt - n_people, n_people - 1
    # sum over person-terms of n_it^2 / n_i  ==  sum over rows of n_it / n_i
    s_it_i = float(np.sum(n_it / n_i))
    s_it_N = float(np.sum(n_it)) / N            # sum over person-terms of n_it^2 / N
    s_i_N = float(np.sum(n_i)) / N              # sum over people of n_i^2 / N
    comp = {}
    if df_w > 0 and df_t > 0 and df_p > 0:
        k1 = (N - s_it_i) / df_t
        k2 = (s_it_i - s_it_N) / df_p
        k3 = (N - s_i_N) / df_p
        for key, (a, b) in dict(xx=(px, px), yy=(py, py), xy=(px, py)).items():
            ms_p = float(np.sum(a[0] * b[0])) / df_p
            ms_t = float(np.sum(a[1] * b[1])) / df_t
            ms_w = float(np.sum(a[2] * b[2])) / df_w
            c_w = ms_w
            c_t = (ms_t - ms_w) / k1
            c_p = (ms_p - ms_w - k2 * c_t) / k3
            comp[key] = (c_p, c_t, c_w)
        tx = sum(max(c, 0.0) for c in comp["xx"])
        ty = sum(max(c, 0.0) for c in comp["yy"])
        adj = []
        for j in range(3):
            cx, cy, cxy = comp["xx"][j], comp["yy"][j], comp["xy"][j]
            r_adj = cxy / np.sqrt(cx * cy) if cx > 0 and cy > 0 else np.nan
            adj.append((max(cx, 0.0) / tx, max(cy, 0.0) / ty,
                        float(np.clip(r_adj, -1, 1)) if np.isfinite(r_adj) else np.nan))
        tab["share_x_adj"] = [a[0] for a in adj]
        tab["share_y_adj"] = [a[1] for a in adj]
        tab["r_adj"] = [a[2] for a in adj]
    else:
        tab["share_x_adj"] = tab["share_y_adj"] = tab["r_adj"] = np.nan
    return dict(table=tab, r_total=r_total, r_reconstructed=float(tab["contribution"].sum()),
                n_rows=int(N), n_people=n_people, n_person_terms=n_pt)


def remove_shared_calendar(df: pd.DataFrame, value: Union[str, Sequence[str]],
                           uid: str = "uid", week: str = "week",
                           cohort: Optional[str] = "cohort", min_others: int = 5):
    """Subtract the mean of the other students in the same cohort and week.

    For each row the leave-one-out mean of ``value`` over the OTHER people
    with a value in the same (cohort, week) is subtracted; what remains is
    personal.  Rows with fewer than ``min_others`` other people get NaN.
    ``cohort=None`` pools everyone in the week.

    ``value`` may be one column name (returns a Series) or several (returns a
    DataFrame); the result is aligned with ``df.index``.  Assumes one row per
    person-week.
    """
    cols = [value] if isinstance(value, str) else list(value)
    keys = [week] if cohort is None else [cohort, week]
    out = {}
    for c in cols:
        v = df[c].astype(float)
        g = v.groupby([df[k] for k in keys])
        n = g.transform("count")
        s = g.transform("sum")
        others = n - v.notna().astype(int)
        loo = (s - v.fillna(0.0)) / others.where(others > 0)
        out[c] = (v - loo).where(others >= min_others)
    res = pd.DataFrame(out, index=df.index)
    return res[value] if isinstance(value, str) else res
