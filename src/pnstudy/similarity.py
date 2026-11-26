"""Self-similarity of feature profiles over time (Module C).

Question: for a gap of g weeks, how many people have a current feature profile
that is nearer to THEIR OWN profile g weeks earlier than to a classmate's
current one?

Input: a LONG person-week DataFrame with columns uid, week (integer index),
optionally cohort, and one column per feature (e.g. the six pre-fixed sensing
features as weekly means).

Privacy rule built in: the function returns RATES AND COUNTS per gap only.
No per-person result, match or identifier is returned, printed or stored.
Only the dataset's own uid is used, to line up a person's rows.

Definition (stated because the plan leaves it open)
---------------------------------------------------
* Features are z-scored over all person-weeks (so no feature dominates);
  distance is Euclidean over the features, on complete profiles only.
* For person i in week t with a profile also in week t-g:
    d_self  = distance(profile_i,t , profile_i,t-g)
    d_other = MEDIAN over classmates j (same cohort, j != i, with a profile
              in week t) of distance(profile_i,t , profile_j,t)
  ("the median classmate's current profile" = the classmate at the median
  distance; ``reference='median_profile'`` instead uses the distance to the
  feature-wise median profile of the classmates).
* The person-week is 'self-nearer' when d_self < d_other.
* A person counts as self-nearer at gap g when more than half of their
  eligible weeks are self-nearer.  The rate over people is the headline; the
  rate over person-weeks is given beside it.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

__all__ = ["self_similarity_rate"]


def self_similarity_rate(df: pd.DataFrame, features: Sequence[str], gaps: Sequence[int],
                         uid: str = "uid", week: str = "week",
                         cohort: Optional[str] = None, standardize: bool = True,
                         reference: str = "median_classmate", min_classmates: int = 5,
                         min_weeks: int = 1) -> pd.DataFrame:
    """Rate of people nearer to their own older profile than to the median
    classmate's current one, for each gap (see module docstring).

    Parameters
    ----------
    df : long person-week DataFrame; one row per person-week.
    features : feature columns forming the profile.
    gaps : gaps in weeks.
    cohort : column defining classmates (None = everyone).
    min_classmates : a week needs at least this many classmates with a
        profile for d_other to be defined.
    min_weeks : a person needs at least this many eligible weeks at a gap to
        be counted.

    Returns
    -------
    DataFrame with one row per gap: gap, n_people, n_self_nearer, rate_people,
    n_weeks (eligible person-weeks), rate_weeks.  Aggregates only.
    """
    if reference not in ("median_classmate", "median_profile"):
        raise ValueError("reference must be 'median_classmate' or 'median_profile'")
    feats = list(features)
    d = df[[uid, week] + feats + ([cohort] if cohort else [])].dropna(subset=feats)
    if d.duplicated([uid, week]).any():
        raise ValueError("more than one row per (uid, week)")
    X = d[feats].to_numpy(float)
    if standardize:
        sd = X.std(axis=0)
        X = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    pid, _ = pd.factorize(d[uid])
    wk = d[week].to_numpy().astype(np.int64)
    w0 = wk.min()
    N, T, F = int(pid.max()) + 1, int(wk.max() - w0 + 1), len(feats)
    P = np.full((N, T, F), np.nan)
    P[pid, wk - w0] = X
    has = np.isfinite(P).all(axis=2)
    person_cohort = np.zeros(N, dtype=int)
    if cohort:
        person_cohort[pid] = pd.factorize(d[cohort])[0]

    # d_other for every person-week
    d_other = np.full((N, T), np.nan)
    for t in range(T):
        for c in np.unique(person_cohort):
            idx = np.flatnonzero(has[:, t] & (person_cohort == c))
            if len(idx) < min_classmates + 1:
                continue
            A = P[idx, t]
            if reference == "median_classmate":
                D = np.sqrt(((A[:, None, :] - A[None, :, :]) ** 2).sum(axis=2))
                np.fill_diagonal(D, np.nan)
                d_other[idx, t] = np.nanmedian(D, axis=1)
            else:
                # all-inclusive feature-wise median of the cohort that week
                med = np.median(A, axis=0)
                d_other[idx, t] = np.sqrt(((A - med) ** 2).sum(axis=1))

    rows = []
    for g in gaps:
        g = int(g)
        if g < 1 or g >= T:
            rows.append(dict(gap=g, n_people=0, n_self_nearer=0, rate_people=np.nan,
                             n_weeks=0, rate_weeks=np.nan))
            continue
        d_self = np.sqrt(((P[:, g:, :] - P[:, :-g, :]) ** 2).sum(axis=2))
        ok = np.isfinite(d_self) & np.isfinite(d_other[:, g:])
        nearer = ok & (d_self < d_other[:, g:])
        n_ok = ok.sum(axis=1)
        counted = n_ok >= max(min_weeks, 1)
        frac = np.divide(nearer.sum(axis=1), n_ok, out=np.zeros(N), where=n_ok > 0)
        n_people = int(counted.sum())
        n_self = int((frac[counted] > 0.5).sum())
        n_weeks = int(ok.sum())
        rows.append(dict(gap=g, n_people=n_people, n_self_nearer=n_self,
                         rate_people=n_self / n_people if n_people else np.nan,
                         n_weeks=n_weeks,
                         rate_weeks=float(nearer.sum() / n_weeks) if n_weeks else np.nan))
    return pd.DataFrame(rows)
