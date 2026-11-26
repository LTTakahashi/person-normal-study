"""Reliable change index and the two-SD alarm (Module E).

Reliable change (Jacobson & Truax form used in the plan)::

    RCI = (y2 - y1) / (SD * sqrt(2 * (1 - r)))      reliable rise if RCI > 1.96

SD is the between-person standard deviation of the score and r the short-gap
retest correlation from Module B, so SD*sqrt(2(1-r)) is the standard
deviation of a difference produced by measurement noise alone.

Two-SD alarm: a weekly value is flagged when it lies more than two standard
deviations from the person's PREVIOUS-TERM mean, the SD being the person's own
SD of weekly values in that previous term.

Input for the alarm: a LONG person-week DataFrame with columns uid, week,
term (sortable: an integer term index) and the value column.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

__all__ = ["s_diff", "rci", "reliable_change", "reliable_change_rate",
           "two_sd_alarm", "alarm_summary"]


def s_diff(sd: float, r: float) -> float:
    """Standard deviation of a difference due to noise: SD*sqrt(2(1-r))."""
    if not (r < 1):
        raise ValueError("r must be below 1")
    return float(sd * np.sqrt(2.0 * (1.0 - r)))


def rci(y1, y2, sd: float, r: float) -> np.ndarray:
    """Reliable change index (y2 - y1) / (SD*sqrt(2(1-r)))."""
    return (np.asarray(y2, float) - np.asarray(y1, float)) / s_diff(sd, r)


def reliable_change(y1, y2, sd: float, r: float, crit: float = 1.96) -> np.ndarray:
    """+1 reliable rise (RCI > crit), -1 reliable fall (RCI < -crit), else 0.
    NaN inputs give 0."""
    z = rci(y1, y2, sd, r)
    return np.where(z > crit, 1, np.where(z < -crit, -1, 0))


def reliable_change_rate(y1, y2, sd: float, r: float, crit: float = 1.96) -> dict:
    """Counts and rates of reliable rises and falls among pairs with both
    values present (one pair per person).  Aggregates only."""
    y1, y2 = np.asarray(y1, float), np.asarray(y2, float)
    ok = np.isfinite(y1) & np.isfinite(y2)
    c = reliable_change(y1[ok], y2[ok], sd, r, crit)
    n = int(ok.sum())
    return dict(n=n, n_rise=int((c == 1).sum()), n_fall=int((c == -1).sum()),
                rate_rise=float((c == 1).mean()) if n else np.nan,
                rate_fall=float((c == -1).mean()) if n else np.nan)


def two_sd_alarm(df: pd.DataFrame, value: str = "value", uid: str = "uid",
                 week: str = "week", term: str = "term", n_sd: float = 2.0,
                 min_weeks: int = 4, sd_floor: Optional[float] = None,
                 baseline_term=None) -> pd.DataFrame:
    """Flag weekly values more than ``n_sd`` SDs from the person's
    previous-term mean.

    For every row, the baseline is the person's immediately preceding term
    among the terms in which that person has data (``baseline_term=None``), or
    the fixed term ``baseline_term`` for all rows in later terms.  The baseline
    needs at least ``min_weeks`` weekly values; its SD uses ddof=1 and can be
    floored with ``sd_floor`` (a zero SD otherwise flags any departure).

    Returns a copy of the evaluable rows (those with a valid baseline) with
    added columns base_mean, base_sd, base_n, z, alarm_high, alarm_low, alarm.
    The frame is person-level: keep it local and report :func:`alarm_summary`.
    """
    d = df[[uid, week, term, value]].dropna(subset=[value]).copy()
    st = d.groupby([uid, term])[value].agg(base_mean="mean", base_sd="std", base_n="count").reset_index()
    if baseline_term is None:
        st = st.sort_values([uid, term])
        st["_target_term"] = st.groupby(uid)[term].shift(-1)
        st = st.dropna(subset=["_target_term"]).drop(columns=[term])
        d = d.merge(st, left_on=[uid, term], right_on=[uid, "_target_term"], how="inner")
        d = d.drop(columns=["_target_term"])
    else:
        st = st[st[term] == baseline_term].drop(columns=[term])
        d = d[d[term] > baseline_term].merge(st, on=uid, how="inner")
    d = d[d["base_n"] >= min_weeks].copy()
    sd = d["base_sd"].to_numpy(float)
    if sd_floor is not None:
        sd = np.maximum(sd, sd_floor)
    diff = d[value].to_numpy(float) - d["base_mean"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sd > 0, diff / sd, np.where(diff == 0, 0.0, np.sign(diff) * np.inf))
    d["base_sd"] = sd
    d["z"] = z
    d["alarm_high"] = z > n_sd
    d["alarm_low"] = z < -n_sd
    d["alarm"] = d["alarm_high"] | d["alarm_low"]
    return d.reset_index(drop=True)


def alarm_summary(alarms: pd.DataFrame, uid: str = "uid", by: Optional[str] = None) -> pd.DataFrame:
    """Aggregate the output of :func:`two_sd_alarm`: number of people and
    person-weeks evaluated, and the share of people with at least one alarm
    (any / high / low) and of person-weeks flagged.  Optionally by a column
    (e.g. term).  Returns counts and rates only."""
    def one(g):
        per = g.groupby(uid)[["alarm", "alarm_high", "alarm_low"]].any()
        return pd.Series(dict(n_people=len(per), n_weeks=len(g),
                              people_any=per["alarm"].mean(), people_high=per["alarm_high"].mean(),
                              people_low=per["alarm_low"].mean(), n_people_any=int(per["alarm"].sum()),
                              weeks_flagged=g["alarm"].mean()))
    if by is None:
        return one(alarms).to_frame().T
    return pd.DataFrame({k: one(g) for k, g in alarms.groupby(by)}).T.rename_axis(by)
