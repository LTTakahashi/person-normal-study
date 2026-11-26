"""Module A: rebuild of the Feng et al. (2026, arXiv 2601.03603v2) sample.

A Feng sample is one PHQ-4 answer (uid, eval_day) with the 14-day sensing
window that ends at it.  At test time the first 7 days of the window are the
input and the label is the class of the answer on eval_day.  Feng's
sample-building script is not public, so the inclusion rule is rebuilt from
the printed structural targets only (users, samples, min/max per user, lowest
class share), never from any score.  See docs/moduleA/methods.md.

Inputs (all in memory; nothing person-level is written by this module)
-----------------------------------------------------------------------
answers     one row per PHQ-4 answer: uid, date (datetime64), phq4_total
person_day  one row per uid and sensing day: uid, day (datetime64) and the
            columns a day rule refers to (e.g. quality_loc)

Functions
---------
window_day_counts   number of qualifying sensing days in a window per answer
build_samples       apply a SampleRule -> samples (uid, eval_day, total)
assign_split        per-person chronological 70/10/20 split by samples
structural_summary  users, samples, min/max per user, class counts and shares
candidate_grid      aggregate counts for a list of candidate rules
simulate_inputs     simulated answers + person_day with the same layout
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .forward import PHQ4_CUTS, to_class

__all__ = ["FENG_TARGETS", "FENG_TEST_TARGETS", "SampleRule", "FENG_RULE",
           "window_day_counts", "build_samples", "assign_split",
           "structural_summary", "candidate_grid", "simulate_inputs",
           "CUTSETS"]

#: Table 1 of Feng et al. (printed).
FENG_TARGETS = dict(users=215, samples=24778, min_per_user=61, max_per_user=432,
                    class_counts=(15477, 6524, 1795, 982), lowest_share=0.6246)
#: Test split derived in docs/benchmarks/benchmark_specs.md (not printed;
#: conditional on the paper's 20% test statement).
FENG_TEST_TARGETS = dict(samples=5171, class_counts=(2856, 1639, 438, 238),
                         lowest_share=0.5523)

#: B7: primary 0-2/3-5/6-8/9-12 (= forward.PHQ4_CUTS['kroenke']); beside it
#: 0-3/4-6/7-9/10-12 (= forward.PHQ4_CUTS['published']).
CUTSETS = {"primary_0-2": PHQ4_CUTS["kroenke"], "alt_0-3": PHQ4_CUTS["published"]}

_ORIGIN = pd.Timestamp("2000-01-01")


@dataclass(frozen=True)
class SampleRule:
    """Inclusion rule for a Feng sample.

    A day qualifies if it has a person_day row and ``day_column >= day_min``
    (``day_column=None``: any row qualifies).  The window is the days
    eval_day + lo_off .. eval_day + hi_off (inclusive); a sample is kept if at
    least ``min_days`` days of the window qualify.  ``user_min`` drops people
    with fewer kept samples.
    """
    day_column: Optional[str] = "quality_loc"
    day_min: float = 8.0
    lo_off: int = -13
    hi_off: int = 0
    min_days: int = 14
    user_min: int = 0
    split_rounding: str = "separate"

    def label(self) -> str:
        dc = "any_row" if self.day_column is None else f"{self.day_column}>={self.day_min:g}"
        return (f"{dc}; window d{self.lo_off:+d}..d{self.hi_off:+d}; >= {self.min_days} days; "
                f"user_min {self.user_min}; split {self.split_rounding}")


#: Rule chosen on structural counts (docs/moduleA/methods.md, decision M1).
FENG_RULE = SampleRule()


def _daynum(s) -> np.ndarray:
    return ((pd.to_datetime(s) - _ORIGIN) // pd.Timedelta(days=1)).to_numpy().astype(np.int64)


def window_day_counts(answers: pd.DataFrame, person_day: pd.DataFrame, lo_off: int, hi_off: int,
                      day_column: Optional[str] = None, day_min: float = 0.0) -> np.ndarray:
    """For each answer, the number of qualifying person_day rows dated
    eval_day + lo_off .. eval_day + hi_off (inclusive).  Aligned with the rows
    of ``answers``."""
    pdd = person_day
    if day_column is not None:
        pdd = pdd[pdd[day_column].astype(float) >= day_min]
    dn = _daynum(pdd["day"])
    days = {u: np.sort(dn[idx]) for u, idx in pdd.groupby("uid", sort=False).indices.items()}
    adn = _daynum(answers["date"])
    out = np.zeros(len(answers), dtype=int)
    for u, idx in answers.groupby("uid", sort=False).indices.items():
        s = days.get(u)
        if s is None:
            continue
        d = adn[idx]
        out[idx] = np.searchsorted(s, d + hi_off, side="right") - np.searchsorted(s, d + lo_off, side="left")
    return out


def build_samples(answers: pd.DataFrame, person_day: pd.DataFrame,
                  rule: SampleRule = FENG_RULE) -> pd.DataFrame:
    """Apply ``rule``.  Returns samples sorted by uid and eval_day with columns
    uid, eval_day, total (PHQ-4 total of the answer) and n_window_days."""
    n = window_day_counts(answers, person_day, rule.lo_off, rule.hi_off, rule.day_column, rule.day_min)
    keep = n >= rule.min_days
    s = pd.DataFrame({"uid": answers["uid"].to_numpy()[keep],
                      "eval_day": pd.to_datetime(answers["date"]).to_numpy()[keep],
                      "total": answers["phq4_total"].to_numpy(float)[keep],
                      "n_window_days": n[keep]})
    if rule.user_min > 0:
        c = s.groupby("uid")["uid"].transform("size")
        s = s[c >= rule.user_min]
    return s.sort_values(["uid", "eval_day"], kind="stable").reset_index(drop=True)


def assign_split(samples: pd.DataFrame, fractions: Sequence[float] = (0.7, 0.1, 0.2),
                 rounding: str = "separate") -> np.ndarray:
    """Per-person chronological split by samples (ordered by eval_day).

    rounding='separate': train = floor(0.7 n), validation = floor(0.1 n),
                         test = the rest (chosen, decision M2);
    rounding='cumulative': train = floor(0.7 n), validation up to floor(0.8 n)
                         (= forward.chronological_split).
    Returns an array of 'train' / 'val' / 'test' aligned with ``samples``.
    """
    f_tr, f_va, _ = fractions
    order = np.lexsort((pd.to_datetime(samples["eval_day"]).to_numpy(), pd.factorize(samples["uid"])[0]))
    s = samples.iloc[order]
    r = s.groupby("uid", sort=False).cumcount().to_numpy()
    n = s.groupby("uid", sort=False)["uid"].transform("size").to_numpy()
    b1 = np.floor(f_tr * n + 1e-9)
    if rounding == "separate":
        b2 = b1 + np.floor(f_va * n + 1e-9)
    elif rounding == "cumulative":
        b2 = np.floor((f_tr + f_va) * n + 1e-9)
    else:
        raise ValueError("rounding must be 'separate' or 'cumulative'")
    part = np.where(r < b1, "train", np.where(r < b2, "val", "test")).astype(object)
    out = np.empty(len(samples), dtype=object)
    out[order] = part
    return out


def structural_summary(samples: pd.DataFrame, cuts: Sequence[float], mask=None) -> Dict[str, float]:
    """Aggregate structural counts (no person-level output)."""
    s = samples if mask is None else samples[np.asarray(mask)]
    c = s.groupby("uid").size()
    cls = to_class(s["total"].to_numpy(float), cuts)
    cc = np.bincount(cls[cls >= 0], minlength=len(cuts) + 1)
    out = dict(users=int(len(c)), samples=int(len(s)),
               min_per_user=int(c.min()) if len(c) else 0,
               max_per_user=int(c.max()) if len(c) else 0)
    for k in range(len(cc)):
        out[f"class{k}_n"] = int(cc[k])
    out["lowest_share"] = float(cc[0] / max(len(s), 1))
    return out


def candidate_grid(answers: pd.DataFrame, person_day: pd.DataFrame, rules: Iterable[SampleRule],
                   cuts: Sequence[float] = PHQ4_CUTS["kroenke"]) -> pd.DataFrame:
    """Structural counts for each candidate rule (aggregate only)."""
    rows = []
    for r in rules:
        s = build_samples(answers, person_day, r)
        d = structural_summary(s, cuts)
        sp = assign_split(s, rounding=r.split_rounding)
        t = structural_summary(s, cuts, sp == "test")
        rows.append({"rule": r.label(), **asdict(r), **d,
                     **{f"test_{k}": v for k, v in t.items() if k in ("samples", "class0_n", "class1_n", "class2_n", "class3_n", "lowest_share")}})
    return pd.DataFrame(rows)


def simulate_inputs(rng: np.random.Generator, n_people: int = 60, n_weeks: int = 80,
                    world=None, p_skip_week: float = 0.2, p_second: float = 0.15,
                    p_bad_day: float = 0.03, feature_link: float = 0.0,
                    feature_lead_days: int = 0, start: str = "2018-09-03"):
    """Simulated inputs with the real layout (NO real data).

    Weekly latent scores from pnstudy.sim (integer 0-12 with a floor); each
    answered week gets an answer on a random weekday, sometimes a second one.
    person_day has one row per day with quality_loc (low on a share
    ``p_bad_day`` of days and on a random block per person) and the six
    features; ``act_still_ep_0`` carries ``feature_link`` times the person's
    current latent deviation (0 = no link).

    Returns (answers, person_day, latent) where latent is (n_people, n_days).
    """
    from . import sim
    w = world if world is not None else sim.four_worlds()["One-year drift"]
    z = sim.simulate_panel(w, n_people, n_weeks, rng)
    y = sim.PHQ4Transform.from_shares()(z)
    t0 = pd.Timestamp(start)
    uids = np.array([f"p{i:03d}" for i in range(n_people)])
    a_rows = []
    for i in range(n_people):
        for t in range(n_weeks):
            if rng.random() < p_skip_week:
                continue
            d1 = int(rng.integers(0, 5))
            a_rows.append((uids[i], t0 + pd.Timedelta(days=7 * t + d1), y[i, t]))
            if rng.random() < p_second:
                a_rows.append((uids[i], t0 + pd.Timedelta(days=7 * t + d1 + 1 + int(rng.integers(0, 2))),
                               float(np.clip(y[i, t] + rng.integers(-1, 2), 0, 12))))
    answers = pd.DataFrame(a_rows, columns=["uid", "date", "phq4_total"]).drop_duplicates(["uid", "date"])
    n_days = 7 * n_weeks
    zd = np.repeat(z, 7, axis=1)
    q = rng.integers(10, 25, size=(n_people, n_days)).astype(float)
    q[rng.random((n_people, n_days)) < p_bad_day] = 2.0
    for i in range(n_people):                       # one low-coverage block per person
        b = int(rng.integers(0, n_days - 20))
        q[i, b:b + int(rng.integers(3, 15))] = 0.0
    ii, dd = np.meshgrid(np.arange(n_people), np.arange(n_days), indexing="ij")
    ii, dd = ii.ravel(), dd.ravel()
    noise = rng.standard_normal((6, ii.size))
    zz = zd[ii, np.minimum(dd + feature_lead_days, n_days - 1)] - z.mean(axis=1)[ii]
    person_day = pd.DataFrame({
        "uid": uids[ii], "day": t0 + pd.to_timedelta(dd, unit="D"), "quality_loc": q[ii, dd],
        "sleep_duration": 7 + noise[0],
        "unlock_duration_ep_0": np.exp(8 + 0.3 * noise[1]),
        "unlock_num_ep_0": np.round(np.exp(4 + 0.3 * noise[2])),
        "act_still_ep_0": 40000 + 3000 * noise[3] + 3000 * feature_link * zz,
        "loc_dist_ep_0": np.exp(8 + noise[4]),
        "loc_visit_num_ep_0": np.round(np.exp(1.5 + 0.3 * noise[5])),
    })
    return answers.sort_values(["uid", "date"]).reset_index(drop=True), person_day, zd
