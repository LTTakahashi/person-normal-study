"""Module A, Gala task: rebuild of the Gala et al. (2026, IEEE/ACM CHASE,
doi 10.1109/CHASE69719.2026.00011) sample, as fixed by Amendment 1, section 2.

Gala keep people with at least 160 PHQ-4 'records' and slide a window of
five consecutive records (stride one) over each person's records: four input
records, the fifth is the target, so a person with n records gives n - 4
samples.  The paper does not define a record.  Four candidate definitions are
built and one is chosen on structural counts only (people with >= 160
records; ties by class shares of records).

Inputs (in memory only; nothing person-level is written by this module)
------------------------------------------------------------------------
answers     one row per PHQ-4 answer: uid, date, phq4_total
person_day  one row per uid and sensing day: uid, day, unlock_duration_ep_0
            (seconds, full day)

Functions
---------
make_records        records under definition 'a' .. 'd'
keep_people         people with >= min_records records, record index added
window_targets      the target rows of the five-record windows
definition_counts   aggregate counts for every definition (no scores)
select_definition   the amendment's structural choice rule
match_status        the amendment's match rule
simulate_inputs     simulated answers + person_day (NO real data)
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd

from .forward import PHQ4_CUTS, to_class

__all__ = ["DEFINITIONS", "GALA_TARGETS", "CUTSETS", "UNLOCK_MAX_SECONDS", "WINDOW",
           "make_records", "keep_people", "window_targets", "class_shares",
           "definition_counts", "select_definition", "match_status", "simulate_inputs"]

DEFINITIONS = {
    "a": "every PHQ-4 answer",
    "b": "every answer with a daily-sensing row for the same person and day",
    "c": "(b) after the I-HOPE exclusions (day unlock time > 1,000 min; people whose PHQ-4 or unlock never varies)",
    "d": "the first answer of each ISO week",
}
#: Gala Sec. II-C1 and III-B1 (printed); match rule from Amendment 1, 2.4.
GALA_TARGETS = dict(people=121, min_records=160, shares=(0.6287, 0.2603, 0.0724, 0.0387),
                    match_people=(118, 124), lowest_share=0.6287, lowest_share_tol=0.01)
#: B7, unchanged: 0-2 primary, 0-3 beside.
CUTSETS = {"primary_0-2": PHQ4_CUTS["kroenke"], "alt_0-3": PHQ4_CUTS["published"]}
#: I-HOPE exclusion: unlock time above 1,000 minutes on the day.  The
#: archive column unlock_duration_ep_0 is in seconds (table recipe).
UNLOCK_MAX_SECONDS = 1000 * 60
WINDOW = 5


def _iso_monday(d: pd.Series) -> pd.Series:
    d = pd.to_datetime(d).dt.normalize()
    return d - pd.to_timedelta(d.dt.dayofweek, unit="D")


def make_records(answers: pd.DataFrame, person_day: pd.DataFrame, definition: str) -> pd.DataFrame:
    """Records (uid, date, total) under one definition, sorted by uid and date."""
    a = pd.DataFrame({"uid": answers["uid"].to_numpy(),
                      "date": pd.to_datetime(answers["date"]).dt.normalize().to_numpy(),
                      "total": answers["phq4_total"].to_numpy(float)}).dropna(subset=["total"])
    a = a.sort_values(["uid", "date"], kind="stable")
    if definition == "a":
        r = a
    elif definition in ("b", "c"):
        pdd = pd.DataFrame({"uid": person_day["uid"].to_numpy(),
                            "date": pd.to_datetime(person_day["day"]).dt.normalize().to_numpy(),
                            "unlock": person_day["unlock_duration_ep_0"].to_numpy(float)})
        pdd = pdd.drop_duplicates(["uid", "date"])
        r = a.merge(pdd, on=["uid", "date"], how="inner")
        if definition == "c":
            r = r[~(r["unlock"] > UNLOCK_MAX_SECONDS)]
            g = r.groupby("uid")
            vary = (g["total"].transform("nunique") > 1) & (g["unlock"].transform("nunique") > 1)
            r = r[vary]
        r = r[["uid", "date", "total"]]
    elif definition == "d":
        a = a.assign(wk=_iso_monday(a["date"]))
        r = a.groupby(["uid", "wk"], sort=False).head(1)[["uid", "date", "total"]]
    else:
        raise ValueError("definition must be one of a, b, c, d")
    return r.sort_values(["uid", "date"], kind="stable").reset_index(drop=True)


def keep_people(records: pd.DataFrame, min_records: int = GALA_TARGETS["min_records"]) -> pd.DataFrame:
    """People with at least ``min_records`` records; adds idx (0-based record
    order within the person)."""
    n = records.groupby("uid")["uid"].transform("size")
    r = records[n >= min_records].copy()
    r["idx"] = r.groupby("uid").cumcount()
    return r.reset_index(drop=True)


def window_targets(rec: pd.DataFrame, window: int = WINDOW) -> np.ndarray:
    """Boolean mask of target rows: record idx >= window - 1 (each person with
    n records gives n - window + 1 targets)."""
    return rec["idx"].to_numpy() >= window - 1


def class_shares(totals, cuts) -> np.ndarray:
    c = to_class(np.asarray(totals, float), cuts)
    c = c[c >= 0]
    return np.bincount(c, minlength=len(cuts) + 1) / max(len(c), 1)


def _gap_days(rec: pd.DataFrame) -> np.ndarray:
    d = pd.to_datetime(rec["date"]).to_numpy()
    prev = np.roll(d, 1)
    g = (d - prev) / np.timedelta64(1, "D")
    g[rec["idx"].to_numpy() == 0] = np.nan
    return g


def definition_counts(answers: pd.DataFrame, person_day: pd.DataFrame,
                      min_records: int = GALA_TARGETS["min_records"]) -> pd.DataFrame:
    """Aggregate structural counts for each record definition (no scores)."""
    rows = []
    for d, label in DEFINITIONS.items():
        r = make_records(answers, person_day, d)
        k = keep_people(r, min_records)
        t = window_targets(k)
        n_per = k.groupby("uid").size()
        gap = _gap_days(k)[t]
        row = dict(definition=d, description=label, people_all=int(r["uid"].nunique()), records_all=int(len(r)),
                   people_ge160=int(k["uid"].nunique()), records_kept=int(len(k)),
                   min_records_per_person=int(n_per.min()) if len(n_per) else 0,
                   max_records_per_person=int(n_per.max()) if len(n_per) else 0,
                   samples=int(t.sum()),
                   share_gap_gt7d=float(np.mean(gap > 7)) if len(gap) else np.nan,
                   share_gap_eq0d=float(np.mean(gap == 0)) if len(gap) else np.nan)
        for cs, cuts in CUTSETS.items():
            sh = class_shares(k["total"], cuts)
            for j in range(4):
                row[f"share{j}_{cs}"] = float(sh[j])
            row[f"share_distance_{cs}"] = float(np.abs(sh - np.asarray(GALA_TARGETS["shares"])).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def select_definition(counts: pd.DataFrame, target: int = GALA_TARGETS["people"],
                      cutset: str = "primary_0-2") -> Tuple[str, str]:
    """Amendment 1, 2.2: the definition giving exactly ``target`` people with
    >= 160 records; if none or several, the one with people closest to the
    target, ties going to the class shares (of records, under ``cutset``)
    closest to the printed ones (sum of absolute differences)."""
    c = counts.assign(dpeople=(counts["people_ge160"] - target).abs())
    exact = c[c.dpeople == 0]
    if len(exact) == 1:
        return str(exact.definition.iloc[0]), f"only definition with exactly {target} people"
    pool = exact if len(exact) > 1 else c[c.dpeople == c.dpeople.min()]
    pool = pool.sort_values(f"share_distance_{cutset}", kind="stable")
    why = (f"{len(exact)} definitions give exactly {target}" if len(exact) > 1 else
           f"no definition gives exactly {target}; closest |people - {target}| = {int(c.dpeople.min())}")
    if len(pool) > 1:
        why += f"; tie broken by class shares under {cutset}"
    return str(pool.definition.iloc[0]), why


def match_status(people: int, lowest_share_primary: float) -> bool:
    """Amendment 1, 2.4: 118-124 people AND lowest-class share (0-2) within
    1 percentage point of 62.87%."""
    lo, hi = GALA_TARGETS["match_people"]
    return bool(lo <= people <= hi and abs(lowest_share_primary - GALA_TARGETS["lowest_share"])
                <= GALA_TARGETS["lowest_share_tol"] + 1e-12)


def simulate_inputs(rng: np.random.Generator, n_people: int = 40, n_weeks: int = 220,
                    world=None, p_second: float = 0.3, p_skip_week: float = 0.15,
                    p_no_sensing_day: float = 0.05, n_constant: int = 1, p_long_unlock: float = 0.02,
                    start: str = "2018-09-03"):
    """Simulated answers and person_day (NO real data).  Some answer days lack
    a sensing row, some days have unlock time above 1,000 minutes, and the
    first ``n_constant`` people answer the same total every time."""
    from . import feng_sample as fs
    A, P, _ = fs.simulate_inputs(rng, n_people=n_people, n_weeks=n_weeks, world=world,
                                 p_skip_week=p_skip_week, p_second=p_second, start=start)
    P = P[rng.random(len(P)) >= p_no_sensing_day].copy()
    big = rng.random(len(P)) < p_long_unlock
    P.loc[big, "unlock_duration_ep_0"] = UNLOCK_MAX_SECONDS + 1 + rng.integers(0, 10000, big.sum())
    const_ids = sorted(A["uid"].unique())[:n_constant]
    A.loc[A["uid"].isin(const_ids), "phq4_total"] = 1.0
    return A.reset_index(drop=True), P.reset_index(drop=True)
