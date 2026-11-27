"""Exploratory analysis N6 (Amendment 2): abrupt rises against the person's
own matched weeks (case-crossover).

Amendment 2 to the pre-registration, https://osf.io/rf97d (registered
2026-11-27T00:54:32Z), section 3, analysis N6.  EXPLORATORY.  Choices the
amendment leaves open are fixed here and listed in
docs/exploratory/crossover/methods.md; they were fixed on simulated data.

What is computed
----------------
event week    an answered week whose first answer is a reliable rise (B16
              formula, registered SD and one-week retest) over the person's
              previous answered week, at most two weeks earlier
control weeks the same person's answered weeks in a different term, same
              term phase, position in the term within one (B10), not event
              weeks; at most four per event, the nearest in time
exposure      the two-SD alarm (B15, either direction) on each of the six
              features, in the event / control week ("same week") and in the
              calendar week before it ("week before")
model         conditional logistic regression, one stratum per event, one
              model per feature and timing -> odds ratio
intervals     2,000-draw bootstrap that resamples people with all their
              strata (pnstudy.bootstrap), percentile 95% and 99.6%
gate          run only with >= 100 events from >= 30 people
verdict       supports: all 12 95% intervals within 0.5-2.0; counts against:
              any 99.6% interval excludes 1; otherwise not settled

Every function that sees person-level rows keeps them in memory.  The entry
point writes aggregate tables only.  No uid value is placed in any output.

Run
---
python -m pnstudy.explore_crossover --derived <folder> --out <folder> [--n-boot 2000]
python -m pnstudy.explore_crossover --simulate --out <folder> [--n-boot 2000]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import resource
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import bootstrap as bs
from . import module_e as me
from . import rci as rcimod
from .data import build_person_week as bpw

# --------------------------------------------------------------------------
# fixed settings (see docs/exploratory/crossover/methods.md)
# --------------------------------------------------------------------------
FEATURES = me.FEATURES                          # 4.3, the six features
LABELS = me.LABELS
TIMINGS = ("same week", "week before")          # N6: two timings
R_ONE_WEEK = me.R_ONE_WEEK                      # B16: registered one-week retest
RCI_CRIT = me.RCI_CRIT                          # B16: 1.96
N_SD = me.N_SD                                  # B15: two SDs
MIN_BASE_WEEKS = me.MIN_BASE_WEEKS              # B15: at least four weeks
MAX_GAP_WEEKS = 2                               # N6: previous answer at most two weeks earlier
MAX_CONTROLS = 4                                # N6: at most four controls per event
POS_WINDOW = 1                                  # N6: week of term within one
MIN_EVENTS, MIN_EVENT_PEOPLE = 100, 30          # N6 gate
OR_LO, OR_HI = 0.5, 2.0                         # N6 "supports" range
LEVEL, LEVEL_WIDE = 0.95, 0.996                 # N6: 95%; 99.6% for 12 comparisons
MIN_GROUP = 10                                  # no cell rests on fewer than 10 people
N_BOOT = bs.N_BOOT                              # B17: 2,000
SEED = 20261122
PHASE_CODE = {"in_term": 0, "exam": 1, "break": 2}
PHASES = ("in_term", "exam", "break")
STATUS = "EXPLORATORY"
SENSITIVITY = "SENSITIVITY: exact week of term; not in Amendment 2; not used by the verdict"
_OR_STATS = ["odds_ratio", "lo95", "hi95", "lo996", "hi996", "log_odds_ratio", "controls_per_event",
             "share_event_alarm", "share_control_alarm", "newton_minus_statsmodels"]

REGISTERED_SHA256 = {
    "person_week.parquet": "a3f959e6801084da742f463d82119bf423eeba448bb6596f25eb3ec383f7103b",
    "person_day.parquet": "56311df8a21a26deb51d4f7142bd05a385a583dc0f57b6cb76a274ddebcdc62a",
    "phq4_answers.parquet": "de3900409b579154ce1691cf136ceee032b2907affa8ecbc6ecd5a3c201092a6",
}
PW_COLUMNS = list(me.PW_COLUMNS) + ["week_of_term"]     # Module E's columns plus B10 week of term
PD_COLUMNS = list(me.PD_COLUMNS)
ANS_COLUMNS = ["uid", "date", "week_start", "phq4_total"]
OUT_SUBDIR = "N6_crossover"

VERDICT_SUPPORTS = "supports the reading"
VERDICT_AGAINST = "counts against the reading"
VERDICT_OPEN = "not settled"
VERDICT_NOT_RUN = "not run: too few events"

# stratum types of the one-covariate conditional likelihood: n members
# (event + controls with a known exposure), n1 of them exposed, xe = the
# event's exposure.  Only strata with 0 < n1 < n carry information.
_TYPES = [(n, n1, xe) for n in range(2, MAX_CONTROLS + 2) for n1 in range(1, n) for xe in (0, 1)]
_T_N1 = np.array([t[1] for t in _TYPES], float)
_T_N0 = np.array([t[0] - t[1] for t in _TYPES], float)
_T_XE = np.array([t[2] for t in _TYPES], float)
_TYPE_INDEX = {t: k for k, t in enumerate(_TYPES)}
_K = len(_TYPES)


# --------------------------------------------------------------------------
# loading (the same parquet code path as Modules C to F)
# --------------------------------------------------------------------------
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_tables(derived) -> Dict[str, pd.DataFrame]:
    """Read the columns this analysis needs from the derived folder.  The
    term dates are read with the build script's own calendar loader."""
    d = Path(derived)
    pw = pd.read_parquet(d / "person_week.parquet", columns=PW_COLUMNS)
    pday = pd.read_parquet(d / "person_day.parquet", columns=PD_COLUMNS)
    ans = pd.read_parquet(d / "phq4_answers.parquet", columns=ANS_COLUMNS)
    terms, _ = bpw.load_calendar(d / "calendar_terms.csv")
    return dict(person_week=pw, person_day=pday, phq4_answers=ans, terms=terms)


# --------------------------------------------------------------------------
# calendar: term order and position within the term (B10)
# --------------------------------------------------------------------------
def calendar_weeks(terms: pd.DataFrame, last_week: pd.Timestamp) -> pd.DataFrame:
    """One row per Monday week from the first full week of the first listed
    term to ``last_week``: term, phase and week of term by the build script's
    own rule (bpw.week_calendar), the integer order of the term, and for break
    weeks ``break_pos`` = 1 for the first break week of that term's break, 2
    for the second, and so on (calendar facts only)."""
    first = bpw.monday(terms["classes_begin"].min()) + pd.Timedelta(days=7)
    weeks = pd.date_range(first, pd.Timestamp(last_week), freq="W-MON")
    cal = bpw.week_calendar(pd.DatetimeIndex(weeks), terms)
    cal = cal[["week_start", "term", "term_phase", "week_of_term"]].sort_values("week_start").reset_index(drop=True)
    order = {t: i for i, t in enumerate(terms.sort_values("classes_begin")["term"])}
    cal["term_idx"] = cal["term"].map(order).astype(float)
    is_break = cal["term_phase"] == "break"
    cal["break_pos"] = np.where(is_break, cal.groupby(["term", is_break]).cumcount() + 1.0, np.nan)
    return cal.rename(columns={"term": "cal_term", "term_phase": "cal_phase", "week_of_term": "cal_week_of_term"})


def analysis_frame(pw: pd.DataFrame, person_day: pd.DataFrame, terms: pd.DataFrame,
                   main_only: bool = True) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Module E's analysis frame (me.prepare: B2-B4, B12, B13, B20) with the
    matching fields added, sorted by person and week.

    Added columns: week_no (weeks since 2017-01-02), term_idx (calendar order
    of the term), phase (0 in_term, 1 exam, 2 break), pos (the table's
    week_of_term in in-term and exam weeks; the calendar's break position in
    break weeks).  Also returns counts of rows where the table's term, phase
    or week of term differ from the calendar file (expected 0)."""
    long = me.prepare(pw, me.distance_weekly(person_day), main_only=main_only)
    wot = pw[["uid", "week_start", "week_of_term"]].copy()
    wot["week_start"] = pd.to_datetime(wot["week_start"])
    wot["week_of_term"] = pd.to_numeric(wot["week_of_term"], errors="coerce").astype(float)
    long = long.merge(wot, on=["uid", "week_start"], how="left", validate="one_to_one")
    last = long["week_start"].max() if len(long) else terms["classes_begin"].max()
    cal = calendar_weeks(terms, last)
    long = long.merge(cal, on="week_start", how="left")
    long = long.sort_values(["uid", "week_start"]).reset_index(drop=True)
    long["week_no"] = ((long["week_start"] - pd.Timestamp("2017-01-02")).dt.days // 7).astype(int)
    order = {t: i for i, t in enumerate(terms.sort_values("classes_begin")["term"])}
    long["term_idx"] = long["term"].map(order).astype(float)
    long["phase"] = long["term_phase"].map(PHASE_CODE).astype(float)
    is_break = long["term_phase"] == "break"
    cal_break = long["cal_phase"] == "break"
    long["pos"] = np.where(is_break, np.where(cal_break, long["break_pos"], np.nan), long["week_of_term"])
    cw = pd.to_numeric(long["cal_week_of_term"], errors="coerce").astype(float)
    tw = long["week_of_term"]
    checks = dict(
        rows=int(len(long)),
        term_differs_from_calendar=int((long["term"] != long["cal_term"]).sum()),
        phase_differs_from_calendar=int((long["term_phase"] != long["cal_phase"]).sum()),
        week_of_term_differs_from_calendar=int(((tw != cw) & ~(tw.isna() & cw.isna())).sum()),
        rows_without_position=int(long["pos"].isna().sum()))
    keep = ["uid", "week_start", "week_no", "cohort", "term", "term_idx", "term_phase", "phase", "pos",
            "period", "y", *FEATURES]
    return long[keep], checks


def first_answer_check(pw: pd.DataFrame, answers: pd.DataFrame) -> Dict[str, int]:
    """Aggregate check of B2: the first answer of each person-week in the
    answers table equals ``phq4_total_first`` in the person-week table."""
    a = answers.sort_values(["uid", "date"]).drop_duplicates(["uid", "week_start"], keep="first")
    a = a[["uid", "week_start", "phq4_total"]].copy()
    a["week_start"] = pd.to_datetime(a["week_start"])
    p = pw.loc[pw["phq4_total_first"].notna(), ["uid", "week_start", "phq4_total_first"]].copy()
    p["week_start"] = pd.to_datetime(p["week_start"])
    m = p.merge(a, on=["uid", "week_start"], how="outer", indicator=True)
    both = m["_merge"] == "both"
    diff = both & (m["phq4_total_first"].astype(float) != m["phq4_total"].astype(float))
    return dict(answered_weeks_person_week=int(len(p)), answered_weeks_answers_table=int(len(a)),
                weeks_in_one_table_only=int((~both).sum()), first_answer_differs=int(diff.sum()))


# --------------------------------------------------------------------------
# events (B16 formula on consecutive answered weeks)
# --------------------------------------------------------------------------
def find_events(frame: pd.DataFrame, sd: float, r: float = R_ONE_WEEK) -> pd.DataFrame:
    """Per row of the frame (sorted by person and week): answered, gap (weeks
    since the person's previous answered week), evaluable (gap <= 2), rci and
    event (evaluable and RCI > 1.96).  Uses only the week's own answer and
    the previous answered week.  Person-level; keep in memory."""
    n = len(frame)
    answered = frame["y"].notna().to_numpy()
    idx = np.flatnonzero(answered)
    u = frame["uid"].to_numpy()[idx]
    w = frame["week_no"].to_numpy()[idx].astype(float)
    y = frame["y"].to_numpy(float)[idx]
    same = np.zeros(len(idx), bool)
    same[1:] = u[1:] == u[:-1]
    gap = np.full(len(idx), np.nan)
    y1 = np.full(len(idx), np.nan)
    gap[1:] = np.where(same[1:], w[1:] - w[:-1], np.nan)
    y1[1:] = np.where(same[1:], y[:-1], np.nan)
    ev = same & (gap <= MAX_GAP_WEEKS)
    z = np.full(len(idx), np.nan)
    z[ev] = rcimod.rci(y1[ev], y[ev], sd, r)
    out = pd.DataFrame({"answered": answered, "gap": np.nan, "evaluable": False, "rci": np.nan,
                        "event": False}, index=frame.index)
    out.iloc[idx, out.columns.get_loc("gap")] = gap
    out.iloc[idx, out.columns.get_loc("evaluable")] = ev
    out.iloc[idx, out.columns.get_loc("rci")] = z
    out.iloc[idx, out.columns.get_loc("event")] = ev & (z > RCI_CRIT)
    assert len(out) == n
    return out


# --------------------------------------------------------------------------
# exposure (B15 two-SD alarm, either direction)
# --------------------------------------------------------------------------
def alarm_flags(frame: pd.DataFrame) -> Dict[str, np.ndarray]:
    """For each feature, one float per row of the frame: 1 alarm, 0 no alarm,
    NaN not evaluable.  The alarm is the registered pnstudy.rci.two_sd_alarm:
    the weekly value lies more than two of the person's own SDs (ddof = 1)
    from their previous-term mean, with at least four valid weeks in that
    term.  "Previous term" is the calendar term just before the week's term;
    a week whose previous calendar term holds no valid week of the feature is
    not evaluable.  Thresholds come from earlier weeks only."""
    out = {}
    ucode = pd.factorize(frame["uid"])[0].astype(np.int64)
    term = frame["term_idx"].to_numpy(float)
    rows = np.arange(len(frame))
    for f in FEATURES:
        v = frame[f].to_numpy(float)
        ok = np.isfinite(v) & np.isfinite(term)
        x = np.full(len(frame), np.nan)
        if ok.sum():
            d = pd.DataFrame({"uid": ucode[ok], "row": rows[ok], "term": term[ok].astype(np.int64),
                              "value": v[ok]})
            a = rcimod.two_sd_alarm(d, value="value", uid="uid", week="row", term="term",
                                    n_sd=N_SD, min_weeks=MIN_BASE_WEEKS)
            if len(a):
                have = set((d["uid"].to_numpy() * 1000 + d["term"].to_numpy()).tolist())
                prev = a["uid"].to_numpy().astype(np.int64) * 1000 + a["term"].to_numpy().astype(np.int64) - 1
                adjacent = np.fromiter((p in have for p in prev.tolist()), bool, len(a))
                a = a[adjacent]
                x[a["row"].to_numpy().astype(int)] = a["alarm"].to_numpy().astype(float)
        out[f] = x
    return out


def week_before(frame: pd.DataFrame, x: np.ndarray) -> np.ndarray:
    """The value of ``x`` in the calendar week before each row (same person);
    NaN if that week has no row."""
    u = frame["uid"].to_numpy()
    w = frame["week_no"].to_numpy()
    out = np.full(len(frame), np.nan)
    ok = np.zeros(len(frame), bool)
    ok[1:] = (u[1:] == u[:-1]) & (w[1:] - w[:-1] == 1)
    out[ok] = x[np.flatnonzero(ok) - 1]
    return out


def exposures(frame: pd.DataFrame) -> Dict[Tuple[str, str], np.ndarray]:
    """Exposure per (feature, timing), one float per row of the frame."""
    al = alarm_flags(frame)
    out = {}
    for f in FEATURES:
        out[(f, TIMINGS[0])] = al[f]
        out[(f, TIMINGS[1])] = week_before(frame, al[f])
    return out


# --------------------------------------------------------------------------
# matched control weeks
# --------------------------------------------------------------------------
def match_controls(frame: pd.DataFrame, ev: pd.DataFrame, window: int = POS_WINDOW) -> dict:
    """Choose control weeks for every event week.

    Candidate: the same person's answered week that is not an event week, in
    a different term, same phase, |pos difference| <= ``window`` (1 in the
    amendment; 0 in the exact-week sensitivity run).  Kept: the four
    nearest in time (weeks between the two week starts; ties go to the
    earlier week).  Returns row positions (person-level; keep in memory):
    event_row (kept events), ctrl_row and ctrl_stratum (one entry per
    control), dropped_row (events without a control)."""
    u = frame["uid"].to_numpy()
    wk = frame["week_no"].to_numpy()
    term = frame["term_idx"].to_numpy(float)
    phase = frame["phase"].to_numpy(float)
    pos = frame["pos"].to_numpy(float)
    answered = ev["answered"].to_numpy()
    event = ev["event"].to_numpy()
    cand_ok = answered & ~event & np.isfinite(pos) & np.isfinite(term) & np.isfinite(phase)
    bounds = np.flatnonzero(np.r_[True, u[1:] != u[:-1], True])
    event_row, ctrl_row, ctrl_stratum, dropped = [], [], [], []
    for s, e in zip(bounds[:-1], bounds[1:]):
        evs = s + np.flatnonzero(event[s:e])
        if not len(evs):
            continue
        cs = s + np.flatnonzero(cand_ok[s:e])
        for i in evs:
            if not (np.isfinite(pos[i]) and np.isfinite(term[i]) and np.isfinite(phase[i])) or not len(cs):
                dropped.append(i)
                continue
            c = cs[(term[cs] != term[i]) & (phase[cs] == phase[i]) & (np.abs(pos[cs] - pos[i]) <= window)]
            if not len(c):
                dropped.append(i)
                continue
            order = np.lexsort((wk[c], np.abs(wk[c] - wk[i])))
            pick = c[order[:MAX_CONTROLS]]
            ctrl_row.extend(pick.tolist())
            ctrl_stratum.extend([len(event_row)] * len(pick))
            event_row.append(i)
    return dict(event_row=np.array(event_row, int), ctrl_row=np.array(ctrl_row, int),
                ctrl_stratum=np.array(ctrl_stratum, int), dropped_row=np.array(dropped, int))


# --------------------------------------------------------------------------
# conditional logistic regression with one binary covariate
# --------------------------------------------------------------------------
def stratum_stats(x: np.ndarray, match: dict) -> dict:
    """Per stratum for one exposure vector: xe (event's exposure), nc and n1c
    (controls with a known exposure; exposed among them), used (xe known and
    at least one control known), informative (exposure varies)."""
    S = len(match["event_row"])
    xe = x[match["event_row"]] if S else np.zeros(0)
    xc = x[match["ctrl_row"]] if S else np.zeros(0)
    known = np.isfinite(xc)
    st = match["ctrl_stratum"]
    nc = np.bincount(st[known], minlength=S).astype(float)
    n1c = np.bincount(st[known], weights=xc[known], minlength=S)
    used = np.isfinite(xe) & (nc >= 1)
    n = 1 + nc
    n1 = np.where(used, np.nan_to_num(xe) + n1c, 0.0)
    informative = used & (n1 > 0) & (n1 < n)
    return dict(xe=xe, nc=nc, n1c=n1c, used=used, n=n, n1=n1, informative=informative, known=known, xc=xc)


def solve_beta(counts: np.ndarray, max_iter: int = 100, tol: float = 1e-10) -> np.ndarray:
    """Maximum conditional-likelihood log odds ratio for one binary covariate.

    ``counts`` has shape (..., K): the (weighted) number of informative strata
    of each type in _TYPES.  The log-likelihood is
    sum_k c_k [xe_k b - log(n1_k e^b + n0_k)], concave in b, solved by Newton.
    Returns NaN where there is no informative stratum, +inf where the event
    is exposed in every informative stratum and -inf where it is exposed in
    none (separation: the estimate does not exist as a finite number)."""
    c = np.asarray(counts, float)
    tot = c.sum(-1)
    a = (c * _T_XE).sum(-1)
    beta = np.zeros(tot.shape)
    sep_hi = (tot > 0) & (a >= tot)
    sep_lo = (tot > 0) & (a <= 0)
    live = (tot > 0) & ~sep_hi & ~sep_lo
    b = np.zeros(tot.shape)
    for _ in range(max_iter):
        eb = np.exp(b)[..., None]
        den = _T_N1 * eb + _T_N0
        p = _T_N1 * eb / den
        g = a - (c * p).sum(-1)
        h = (c * p * (1 - p)).sum(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = np.where(live & (h > 0), g / h, 0.0)
        step = np.clip(step, -2.0, 2.0)
        b = b + step
        if np.all(np.abs(step) < tol):
            break
    beta = np.where(live, b, np.where(sep_hi, np.inf, np.where(sep_lo, -np.inf, np.nan)))
    return beta


def type_counts(st: dict) -> np.ndarray:
    """Number of informative strata of each type, per stratum row -> (S, K)
    one-hot, so that sums over a person's strata give that person's counts."""
    S = len(st["xe"])
    out = np.zeros((S, _K))
    inf = np.flatnonzero(st["informative"])
    if len(inf):
        k = np.array([_TYPE_INDEX[(int(st["n"][s]), int(st["n1"][s]), int(st["xe"][s]))] for s in inf])
        out[inf, k] = 1.0
    return out


def fit_statsmodels(st: dict, match: dict) -> Tuple[float, str]:
    """Point estimate of the log odds ratio from statsmodels' ConditionalLogit
    on the informative strata (one group per event), fitted by its Newton
    method from a zero start.  Returns (log OR, how).  Separation and empty
    data are handled before the fit."""
    from statsmodels.discrete.conditional_models import ConditionalLogit
    c = type_counts(st).sum(0)
    b_newton = float(solve_beta(c))
    if not np.isfinite(b_newton):
        how = "no informative stratum" if np.isnan(b_newton) else "separation: no finite estimate"
        return b_newton, how
    inf = st["informative"]
    keep_c = st["known"] & inf[match["ctrl_stratum"]]
    groups = np.r_[np.flatnonzero(inf), match["ctrl_stratum"][keep_c]]
    endog = np.r_[np.ones(int(inf.sum())), np.zeros(int(keep_c.sum()))]
    exog = np.r_[st["xe"][inf], st["xc"][keep_c]].reshape(-1, 1)
    order = np.argsort(groups, kind="stable")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = ConditionalLogit(endog[order], exog[order], groups=groups[order]).fit(method="newton", disp=False)
        b = float(np.asarray(res.params)[0])
        if not np.isfinite(b):
            raise FloatingPointError("non-finite estimate")
        return b, "statsmodels ConditionalLogit"
    except Exception as exc:  # pragma: no cover - defensive: keep the single real run alive
        return b_newton, f"Newton solution of the same likelihood (ConditionalLogit failed: {type(exc).__name__})"


def interval(draws: np.ndarray, level: float) -> Tuple[float, float]:
    """Percentile interval of bootstrap draws.  NaN draws (no fit possible)
    are left out.  With only finite draws this is pnstudy.bootstrap's
    interpolated percentile.  If any draw is infinite (separation), the lower
    bound is the largest draw at or below the percentile and the upper bound
    the smallest at or above it, so no arithmetic is done on infinities."""
    d = np.asarray(draws, float)
    d = d[~np.isnan(d)]
    if not len(d):
        return np.nan, np.nan
    if np.isfinite(d).all():
        lo, hi = bs.percentile_interval(d, level)
        return float(lo), float(hi)
    a = (1 - level) / 2
    return (float(np.quantile(d, a, method="lower")), float(np.quantile(d, 1 - a, method="higher")))


# --------------------------------------------------------------------------
# person table of sufficient statistics and the bootstrap statistic
# --------------------------------------------------------------------------
_G = ["events_all", "events_kept", "events_dropped", "evaluable_weeks", "controls",
      "has_event", "has_kept", "has_evaluable", "ev_in_term", "ev_exam", "ev_break", "ev_four", "one"]
_M = ["used", "event_alarm", "ctrl_weeks", "ctrl_alarm"]
_GI = {k: i for i, k in enumerate(_G)}
_MODELS = [(f, t) for t in TIMINGS for f in FEATURES]
_NM = len(_MODELS)
_BLOCK = len(_M) + _K


def person_table(frame: pd.DataFrame, ev: pd.DataFrame, match: dict,
                 expo: Dict[Tuple[str, str], np.ndarray]) -> Tuple[np.ndarray, List[dict]]:
    """(n_people, n_columns) sums per person: the general counts in _G, then
    for each model the counts in _M and the K stratum-type counts.  Also
    returns each model's stratum statistics.  Person-level; keep in memory."""
    pcode, people = pd.factorize(frame["uid"], sort=True)
    P = len(people)
    T = np.zeros((P, len(_G) + _NM * _BLOCK))

    def add(col, rows, w=None):
        T[:, col] += np.bincount(pcode[rows], weights=w, minlength=P)

    event = ev["event"].to_numpy()
    add(_GI["events_all"], np.flatnonzero(event))
    add(_GI["events_kept"], match["event_row"])
    add(_GI["events_dropped"], match["dropped_row"])
    add(_GI["evaluable_weeks"], np.flatnonzero(ev["evaluable"].to_numpy()))
    add(_GI["controls"], match["ctrl_row"])
    S = len(match["event_row"])
    nctrl = np.bincount(match["ctrl_stratum"], minlength=S)
    ph = frame["phase"].to_numpy(float)[match["event_row"]] if S else np.zeros(0)
    for name, code in (("ev_in_term", 0), ("ev_exam", 1), ("ev_break", 2)):
        add(_GI[name], match["event_row"][ph == code])
    add(_GI["ev_four"], match["event_row"][nctrl == MAX_CONTROLS])
    T[:, _GI["has_event"]] = T[:, _GI["events_all"]] > 0
    T[:, _GI["has_kept"]] = T[:, _GI["events_kept"]] > 0
    T[:, _GI["has_evaluable"]] = T[:, _GI["evaluable_weeks"]] > 0
    T[:, _GI["one"]] = 1.0
    sp = pcode[match["event_row"]] if S else np.zeros(0, int)
    stats = []
    for m, key in enumerate(_MODELS):
        st = stratum_stats(expo[key], match)
        base = len(_G) + m * _BLOCK
        u = st["used"]
        T[:, base + 0] = np.bincount(sp[u], minlength=P)
        T[:, base + 1] = np.bincount(sp[u], weights=st["xe"][u], minlength=P)
        T[:, base + 2] = np.bincount(sp[u], weights=st["nc"][u], minlength=P)
        T[:, base + 3] = np.bincount(sp[u], weights=st["n1c"][u], minlength=P)
        tc = type_counts(st)
        for k in range(_K):
            T[:, base + len(_M) + k] = np.bincount(sp, weights=tc[:, k], minlength=P)
        stats.append(st)
    return T, stats


_STAT_NAMES = (["events_per_person", "kept_events_per_person", "share_people_with_kept_event",
                "share_events_dropped", "event_rate", "controls_per_event", "kept_events_per_person_with_event",
                "share_in_term", "share_exam", "share_break", "share_four_controls"]
               + [f"log_or|{f}|{t}" for f, t in _MODELS]
               + [f"share_event_alarm|{f}|{t}" for f, t in _MODELS]
               + [f"share_control_alarm|{f}|{t}" for f, t in _MODELS])


def _div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.asarray(b) > 0, np.asarray(a, float) / np.asarray(b, float), np.nan)


def statistics(sums: np.ndarray) -> np.ndarray:
    """All reported statistics from the column sums of a (resampled) person
    table, in the order of _STAT_NAMES."""
    g = sums[:len(_G)]
    G = lambda k: g[_GI[k]]                                   # noqa: E731
    M = sums[len(_G):].reshape(_NM, _BLOCK)
    head = [_div(G("events_all"), G("one")), _div(G("events_kept"), G("one")), _div(G("has_kept"), G("one")),
            _div(G("events_dropped"), G("events_all")), _div(G("events_all"), G("evaluable_weeks")),
            _div(G("controls"), G("events_kept")), _div(G("events_kept"), G("has_kept")),
            _div(G("ev_in_term"), G("events_kept")), _div(G("ev_exam"), G("events_kept")),
            _div(G("ev_break"), G("events_kept")), _div(G("ev_four"), G("events_kept"))]
    beta = solve_beta(M[:, len(_M):])
    return np.concatenate([np.array(head, float), beta, _div(M[:, 1], M[:, 0]), _div(M[:, 3], M[:, 2])])


def bootstrap_draws(T: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Person bootstrap with pnstudy.bootstrap.person_bootstrap: each draw
    takes n people with replacement, each with all their strata, and
    recomputes every statistic.  Returns (estimates, draws)."""
    cols = [f"c{j}" for j in range(T.shape[1])]
    df = pd.DataFrame(T, columns=cols)
    df.insert(0, "uid", np.arange(len(df)))                    # row number only, never a participant ID
    fn = lambda d: statistics(d[cols].to_numpy(float).sum(0))  # noqa: E731
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore")
        tab, draws = bs.person_bootstrap(df, fn, n_boot=n_boot, uid="uid", seed=seed, return_draws=True)
    return tab["estimate"].to_numpy(float), draws


# --------------------------------------------------------------------------
# verdict rule (Amendment 2, N6)
# --------------------------------------------------------------------------
def verdict_rule(gate_ok: bool, or_tab: Optional[pd.DataFrame]) -> dict:
    """Supports: all 12 models estimable and every 95% interval within
    [0.5, 2.0].  Counts against: any 99.6% interval excludes 1.  If both
    hold, "counts against" stands.  Not run if the gate fails."""
    if not gate_ok or or_tab is None:
        return dict(verdict=VERDICT_NOT_RUN, n_models=0, n_estimable=0, n_within=0, n_exclude_1=0)
    lo = pd.to_numeric(or_tab["lo95"], errors="coerce").to_numpy(float)
    hi = pd.to_numeric(or_tab["hi95"], errors="coerce").to_numpy(float)
    lw = pd.to_numeric(or_tab["lo996"], errors="coerce").to_numpy(float)
    hw = pd.to_numeric(or_tab["hi996"], errors="coerce").to_numpy(float)
    est = ~np.isnan(lo) & ~np.isnan(hi)
    within = est & (lo >= OR_LO) & (hi <= OR_HI)
    excl = (~np.isnan(lw) & (lw > 1)) | (~np.isnan(hw) & (hw < 1))
    against = bool(excl.any())
    supports = bool(len(or_tab) == _NM and est.all() and within.all())
    v = VERDICT_AGAINST if against else (VERDICT_SUPPORTS if supports else VERDICT_OPEN)
    return dict(verdict=v, n_models=int(len(or_tab)), n_estimable=int(est.sum()), n_within=int(within.sum()),
                n_exclude_1=int(excl.sum()), within=within, exclude_1=excl)


# --------------------------------------------------------------------------
# the whole analysis
# --------------------------------------------------------------------------
def _blank(tab: pd.DataFrame, stat_cols: Sequence[str], people_col: str = "n_people") -> pd.DataFrame:
    """Blank the statistics of every row resting on fewer than 10 people."""
    small = pd.to_numeric(tab[people_col], errors="coerce").fillna(0) < MIN_GROUP
    tab = tab.copy()
    for c in stat_cols:
        tab[c] = tab[c].where(~small)
    tab["note"] = np.where(small, "suppressed: fewer than 10 people", tab["note"])
    return tab


def run_crossover(pw: pd.DataFrame, person_day: pd.DataFrame, terms: pd.DataFrame,
                  n_boot: int = N_BOOT, seed: int = SEED, log=lambda s: None,
                  sensitivity: bool = True) -> dict:
    """N6 on given tables.  Returns aggregate tables, the verdict and run
    counts.  No person-level object is returned.  ``sensitivity=False`` skips
    the exact-week sensitivity run (used to keep simulation checks short;
    the entry point always runs it)."""
    frame, cal_checks = analysis_frame(pw, person_day, terms, main_only=True)
    sd = me.between_person_sd(frame)
    ev = find_events(frame, sd, R_ONE_WEEK)
    match = match_controls(frame, ev)
    expo = exposures(frame)
    T, stats = person_table(frame, ev, match, expo)
    P = T.shape[0]
    g = T[:, :len(_G)].sum(0)
    G = lambda k: float(g[_GI[k]])                              # noqa: E731
    n_kept, n_kept_people = int(G("events_kept")), int(G("has_kept"))
    gate_ok = (n_kept >= MIN_EVENTS) and (n_kept_people >= MIN_EVENT_PEOPLE)
    log(f"people {P}; events {int(G('events_all'))}; kept {n_kept} from {n_kept_people} people; gate {gate_ok}")
    est, draws = bootstrap_draws(T, n_boot, seed)
    name_ix = {n: i for i, n in enumerate(_STAT_NAMES)}

    def ci(name, level=LEVEL):
        return interval(draws[:, name_ix[name]], level)

    # ---- counts table (always written)
    def crow(quantity, name, num, den, n_people, note=""):
        lo, hi = ci(name)
        return dict(quantity=quantity, estimate=float(est[name_ix[name]]), lo=lo, hi=hi, n_people=int(n_people),
                    numerator=int(num), denominator=int(den), status=STATUS, note=note)

    crows = [
        crow("event weeks per person in the analysis set", "events_per_person", G("events_all"), P, P,
             "numerator = event weeks, before the control rule"),
        crow("event weeks with a control, per person in the analysis set", "kept_events_per_person",
             n_kept, P, P, f"numerator = events kept; gate: >= {MIN_EVENTS} events"),
        crow("share of people with an event that has a control", "share_people_with_kept_event",
             n_kept_people, P, P, f"numerator = people with a kept event; gate: >= {MIN_EVENT_PEOPLE} people"),
        crow("share of event weeks dropped for having no control", "share_events_dropped",
             G("events_dropped"), G("events_all"), G("has_event"), "numerator = events dropped"),
        crow("share of evaluable answered weeks that are event weeks", "event_rate",
             G("events_all"), G("evaluable_weeks"), G("has_evaluable"),
             "evaluable = previous answered week at most two weeks earlier"),
        crow("control weeks per kept event", "controls_per_event", G("controls"), n_kept, n_kept_people),
        crow("kept events per person with a kept event", "kept_events_per_person_with_event",
             n_kept, n_kept_people, n_kept_people),
        crow("share of kept events in in-term weeks", "share_in_term", G("ev_in_term"), n_kept, n_kept_people),
        crow("share of kept events in exam weeks", "share_exam", G("ev_exam"), n_kept, n_kept_people),
        crow("share of kept events in break weeks", "share_break", G("ev_break"), n_kept, n_kept_people,
             "break weeks are matched on the position within the break"),
        crow("share of kept events with four controls", "share_four_controls", G("ev_four"), n_kept, n_kept_people),
    ]
    counts = _blank(pd.DataFrame(crows), ["estimate", "lo", "hi"])
    out = dict(counts=counts, gate_ok=gate_ok, n_people=P, n_events_all=int(G("events_all")),
               n_events_kept=n_kept, n_people_kept=n_kept_people, n_events_dropped=int(G("events_dropped")),
               sd_b16=float(sd), r_one_week=R_ONE_WEEK, n_boot=int(n_boot), seed=int(seed),
               calendar_checks=cal_checks, odds_ratios=None, alarm_shares=None,
               sensitivity_exact_week=None, sensitivity_counts=None)
    if not gate_ok:
        out["verdict"] = verdict_rule(False, None)
        return out

    # ---- odds ratios and alarm shares (the amendment's definition)
    ot, shares = _model_tables(frame, match, T, stats, est, draws, n_boot, STATUS)
    v = verdict_rule(True, ot)
    ot["interval_within_0.5_2.0"] = v["within"]
    ot["interval_99.6_excludes_1"] = v["exclude_1"]
    out["odds_ratios"] = ot
    out["alarm_shares"] = shares
    out["verdict"] = v

    # ---- sensitivity, not in the amendment and not used by the verdict: exact week of term
    if not sensitivity:
        return out
    m0 = match_controls(frame, ev, window=0)
    T0, stats0 = person_table(frame, ev, m0, expo)
    g0 = T0[:, :len(_G)].sum(0)
    k0, p0 = int(g0[_GI["events_kept"]]), int(g0[_GI["has_kept"]])
    out["sensitivity_counts"] = dict(n_events_kept=k0, n_people_kept=p0, n_controls=int(g0[_GI["controls"]]))
    if k0 >= MIN_EVENTS and p0 >= MIN_EVENT_PEOPLE:
        est0, draws0 = bootstrap_draws(T0, n_boot, seed)
        st0, _ = _model_tables(frame, m0, T0, stats0, est0, draws0, n_boot, SENSITIVITY)
        v0 = verdict_rule(True, st0)
        st0["interval_within_0.5_2.0"] = v0["within"]
        st0["interval_99.6_excludes_1"] = v0["exclude_1"]
        out["sensitivity_exact_week"] = st0
    return out


def _model_tables(frame: pd.DataFrame, match: dict, T: np.ndarray, stats: List[dict], est: np.ndarray,
                  draws: np.ndarray, n_boot: int, status: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Odds-ratio table and alarm-share table for one matching (aggregate)."""
    name_ix = {n: i for i, n in enumerate(_STAT_NAMES)}
    n_kept = int(T[:, _GI["events_kept"]].sum())
    sp = pd.factorize(frame["uid"], sort=True)[0][match["event_row"]]
    orows, srows = [], []
    for m, (f, t) in enumerate(_MODELS):
        st = stats[m]
        base = len(_G) + m * _BLOCK
        used, inf = st["used"], st["informative"]
        n_used, n_inf = int(used.sum()), int(inf.sum())
        ppl_used = int(len(np.unique(sp[used])))
        ppl_inf = int(len(np.unique(sp[inf])))
        b_sm, how = fit_statsmodels(st, match)
        b_nw = float(est[name_ix[f"log_or|{f}|{t}"]])
        d = draws[:, name_ix[f"log_or|{f}|{t}"]]
        lo95, hi95 = interval(d, LEVEL)
        lo996, hi996 = interval(d, LEVEL_WIDE)
        with np.errstate(over="ignore"):
            orow = dict(feature=f, label=LABELS[f], timing=t,
                        odds_ratio=float(np.exp(b_sm)), lo95=float(np.exp(lo95)), hi95=float(np.exp(hi95)),
                        lo996=float(np.exp(lo996)), hi996=float(np.exp(hi996)), log_odds_ratio=b_sm)
        orow.update(
            n_people=ppl_inf, n_people_with_stratum=ppl_used, n_events=n_used, n_events_informative=n_inf,
            n_events_no_variation=n_used - n_inf, n_events_exposure_unknown=n_kept - n_used,
            n_control_weeks=int(T[:, base + 2].sum()),
            controls_per_event=float(T[:, base + 2].sum() / n_used) if n_used else np.nan,
            share_event_alarm=float(est[name_ix[f"share_event_alarm|{f}|{t}"]]),
            share_control_alarm=float(est[name_ix[f"share_control_alarm|{f}|{t}"]]),
            n_boot=int(n_boot), n_draws_not_fitted=int(np.isnan(d).sum()),
            n_draws_separated=int(np.isinf(d).sum()), point_fit=how,
            newton_minus_statsmodels=(abs(b_nw - b_sm) if np.isfinite(b_nw) and np.isfinite(b_sm) else 0.0),
            status=status, note="")
        orows.append(orow)
        for wt, name, n_w, n_a in (("event", f"share_event_alarm|{f}|{t}", T[:, base + 0].sum(), T[:, base + 1].sum()),
                                   ("control", f"share_control_alarm|{f}|{t}", T[:, base + 2].sum(),
                                    T[:, base + 3].sum())):
            lo, hi = interval(draws[:, name_ix[name]], LEVEL)
            srows.append(dict(feature=f, label=LABELS[f], timing=t, week_type=wt,
                              share_alarm=float(est[name_ix[name]]), lo=lo, hi=hi, n_people=ppl_used,
                              n_weeks=int(n_w), n_alarm=int(n_a), status=status, note=""))
    ot = _blank(pd.DataFrame(orows), _OR_STATS)
    return ot, _blank(pd.DataFrame(srows), ["share_alarm", "lo", "hi"])


# --------------------------------------------------------------------------
# unmatched comparison (used by the simulation checks only)
# --------------------------------------------------------------------------
def unmatched_odds_ratio(frame: pd.DataFrame, ev: pd.DataFrame, x: np.ndarray) -> dict:
    """Crude odds ratio of an event week against the exposure over all
    evaluable answered weeks with a known exposure, ignoring person and
    calendar.  Not part of the analysis; shows what matching removes."""
    ok = ev["evaluable"].to_numpy() & np.isfinite(x)
    e = ev["event"].to_numpy()[ok]
    xx = x[ok] > 0
    a, b = float((e & xx).sum()), float((e & ~xx).sum())
    c, d = float((~e & xx).sum()), float((~e & ~xx).sum())
    orr = (a * d) / (b * c) if b > 0 and c > 0 else np.nan
    return dict(odds_ratio=orr, n_weeks=int(ok.sum()), n_events=int(e.sum()))


# --------------------------------------------------------------------------
# outputs (aggregate only)
# --------------------------------------------------------------------------
_ID_COLS = ("uid", "user_id", "pid", "id", "participant", "participant_id", "person", "person_id", "user")
_HEX32 = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{32}(?![0-9a-fA-F])")


def check_aggregate(tab: pd.DataFrame, stat_cols: Sequence[str]) -> None:
    """Refuse a table that has an identifier column, a 32-character hex
    string, no people count, or a statistic on fewer than 10 people."""
    if any(str(c).lower() in _ID_COLS for c in tab.columns):
        raise ValueError("person identifier column in output")
    if "n_people" not in tab.columns:
        raise ValueError("output table without n_people")
    if _HEX32.search(tab.to_csv(index=False)):
        raise ValueError("32-character hex string in output")
    small = pd.to_numeric(tab["n_people"], errors="coerce").fillna(0) < MIN_GROUP
    for c in stat_cols:
        if tab.loc[small, c].notna().any():
            raise ValueError(f"statistic {c} on fewer than {MIN_GROUP} people")


def _f(x, d=3) -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "NA"
    if np.isnan(x):
        return "NA"
    if np.isinf(x):
        return "inf" if x > 0 else "-inf"
    return f"{x:.{d}f}"


def verdict_markdown(out: dict, info: Dict[str, object]) -> str:
    """n6_verdict.md, written from the aggregate tables only."""
    v = out["verdict"]
    L = ["# N6 verdict: abrupt rises against the person's own matched weeks (case-crossover)", "",
         "Amendment 2 (https://osf.io/rf97d), section 3, analysis N6. **Exploratory.** "
         "It does not change any registered verdict.", "",
         f"Data: {info.get('mode', '')}. Analysis set: people with at least 52 answered weeks, "
         f"weeks after commencement dropped (B4, B20): {out['n_people']} people.", "",
         f"**Verdict: {v['verdict']}**", ""]
    L += ["## Gate", "",
          f"- Rule: at least {MIN_EVENTS} event weeks with a control, from at least {MIN_EVENT_PEOPLE} people.",
          f"- Event weeks found: {out['n_events_all']}. With at least one control: {out['n_events_kept']}, "
          f"from {out['n_people_kept']} people. Dropped for having no control: {out['n_events_dropped']}.",
          f"- Gate met: {'yes' if out['gate_ok'] else 'no'}.",
          f"- Reliable rise: RCI > {RCI_CRIT} with SD = {out['sd_b16']:.4f} (between-person SD of pre-remote first "
          f"answers) and r = {out['r_one_week']:.4f} (registered one-week retest). "
          f"That is a rise of more than {RCI_CRIT * rcimod.s_diff(out['sd_b16'], out['r_one_week']):.2f} points "
          "over the previous answered week.", ""]
    if not out["gate_ok"]:
        L += ["The models were not run. Only the counts are reported (`n6_counts.csv`).", ""]
    else:
        ot = out["odds_ratios"]
        lo = pd.to_numeric(ot["lo95"], errors="coerce")
        hi = pd.to_numeric(ot["hi95"], errors="coerce")
        L += ["## Rule and deciding numbers", "",
              f"- Supports the reading: all {_NM} 95% intervals lie between {OR_LO} and {OR_HI}.",
              "- Counts against the reading: any interval, widened to 99.6% for 12 comparisons, excludes 1.",
              "- Otherwise: not settled. If both rules are met, \"counts against\" stands.",
              f"- Models with an interval: {v['n_estimable']} of {_NM}.",
              f"- 95% intervals inside {OR_LO} to {OR_HI}: {v['n_within']} of {_NM}.",
              f"- 99.6% intervals that exclude 1: {v['n_exclude_1']} of {_NM}."]
        if lo.notna().any():
            i, j = lo.idxmin(), hi.idxmax()
            L += [f"- Lowest 95% lower bound: {_f(lo[i])} ({ot.loc[i, 'label']}, {ot.loc[i, 'timing']}).",
                  f"- Highest 95% upper bound: {_f(hi[j])} ({ot.loc[j, 'label']}, {ot.loc[j, 'timing']})."]
        L += ["", "## Odds ratios", "",
              "| Feature | Timing | Odds ratio | 95% interval | 99.6% interval | People | Events used | "
              "Events with variation | Alarm share, event weeks | Alarm share, control weeks | "
              "Inside 0.5-2.0 | 99.6% excludes 1 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in ot.iterrows():
            L.append(f"| {r['label']} | {r['timing']} | {_f(r['odds_ratio'])} | {_f(r['lo95'])} to {_f(r['hi95'])} | "
                     f"{_f(r['lo996'])} to {_f(r['hi996'])} | {r['n_people']} | {r['n_events']} | "
                     f"{r['n_events_informative']} | {_f(r['share_event_alarm'])} | {_f(r['share_control_alarm'])} | "
                     f"{'yes' if r['interval_within_0.5_2.0'] else 'no'} | "
                     f"{'yes' if r['interval_99.6_excludes_1'] else 'no'} |")
        L += ["", "An odds ratio above 1 means an alarm is more common in the event week than in the person's own "
              "matched weeks. \"People\" counts those with at least one event whose exposure differs within the "
              "stratum; only they inform the odds ratio. Rows resting on fewer than 10 people are blank.",
              f"Intervals: {out['n_boot']} bootstrap draws that resample people with all their strata, seed "
              f"{out['seed']}, percentile. Draws that could not be fitted: "
              f"{int(ot['n_draws_not_fitted'].sum())} in total (left out). Draws with separation: "
              f"{int(ot['n_draws_separated'].sum())} in total (counted as an infinite odds ratio).", ""]
        if out["n_boot"] < 1000:
            L += [f"**Warning: {out['n_boot']} draws are too few for a 99.6% interval. "
                  "Use at least 1,000; the registered number is 2,000.**", ""]
    if out["gate_ok"] and out.get("sensitivity_counts") is not None:
        sc = out["sensitivity_counts"]
        L += ["## Sensitivity run: exact week of term (not in Amendment 2; not used by the verdict)", "",
              "Controls must have the same position in the term as the event, not a position within one. "
              "A calendar effect that is confined to one week of term can pass a match within one; "
              "it cannot pass an exact match.",
              f"Events with a control: {sc['n_events_kept']}, from {sc['n_people_kept']} people; "
              f"control weeks: {sc['n_controls']}.", ""]
        st0 = out.get("sensitivity_exact_week")
        if st0 is None:
            L += [f"Too few events for this run (fewer than {MIN_EVENTS} events or {MIN_EVENT_PEOPLE} people).", ""]
        else:
            L += ["| Feature | Timing | Odds ratio | 95% interval | 99.6% interval | People | Events used | "
                  "Inside 0.5-2.0 | 99.6% excludes 1 |", "|---|---|---|---|---|---|---|---|---|"]
            for _, r in st0.iterrows():
                L.append(f"| {r['label']} | {r['timing']} | {_f(r['odds_ratio'])} | {_f(r['lo95'])} to "
                         f"{_f(r['hi95'])} | {_f(r['lo996'])} to {_f(r['hi996'])} | {r['n_people']} | "
                         f"{r['n_events']} | {'yes' if r['interval_within_0.5_2.0'] else 'no'} | "
                         f"{'yes' if r['interval_99.6_excludes_1'] else 'no'} |")
            L.append("")
    L += ["## Counts", "", "| Quantity | Estimate | 95% interval | People | Numerator | Denominator |",
          "|---|---|---|---|---|---|"]
    for _, r in out["counts"].iterrows():
        L.append(f"| {r['quantity']} | {_f(r['estimate'])} | {_f(r['lo'])} to {_f(r['hi'])} | {r['n_people']} | "
                 f"{r['numerator']} | {r['denominator']} |")
    L += ["", "## Run record", ""] + [f"- {k}: {val}" for k, val in info.items()]
    return "\n".join(L) + "\n"


def write_outputs(out: dict, outdir, info: Dict[str, object]) -> List[str]:
    """Write the aggregate files into ``outdir``; returns their names."""
    od = Path(outdir)
    od.mkdir(parents=True, exist_ok=True)
    files = [("n6_counts.csv", out["counts"], ["estimate", "lo", "hi"])]
    if out["gate_ok"]:
        files += [("n6_odds_ratios.csv", out["odds_ratios"],
                   ["odds_ratio", "lo95", "hi95", "lo996", "hi996", "log_odds_ratio"]),
                  ("n6_alarm_shares.csv", out["alarm_shares"], ["share_alarm", "lo", "hi"])]
        if out.get("sensitivity_exact_week") is not None:
            files.append(("n6_sensitivity_exact_week.csv", out["sensitivity_exact_week"],
                          ["odds_ratio", "lo95", "hi95", "lo996", "hi996", "log_odds_ratio"]))
    written = []
    for name, tab, stat_cols in files:
        check_aggregate(tab, stat_cols)
        tab.to_csv(od / name, index=False, float_format="%.6g")
        written.append(name)
    (od / "n6_verdict.md").write_text(verdict_markdown(out, info))
    pd.DataFrame({"key": list(info.keys()), "value": [str(v) for v in info.values()]}) \
        .to_csv(od / "run_info.csv", index=False)
    return written + ["n6_verdict.md", "run_info.csv"]


# --------------------------------------------------------------------------
# simulated tables with the real layout (no real data)
# --------------------------------------------------------------------------
def sim_calendar_path() -> Path:
    """Registrar term dates shipped with the package's project folder, else
    $PNSTUDY_CALENDAR.  Calendar facts only; no person data."""
    p = Path(__file__).resolve().parents[2] / "data" / "derived" / "calendar_terms.csv"
    if p.exists():
        return p
    env = os.environ.get("PNSTUDY_CALENDAR")
    if env and Path(env).exists():
        return Path(env)
    raise FileNotFoundError("calendar_terms.csv not found; set PNSTUDY_CALENDAR")


def simulate_tables(seed: int = 0, n_people: int = 178, p_answer: float = 0.66, p_sensing: float = 0.9,
                    natural: bool = True, spike_rate: float = 0.0, spike_size: int = 5,
                    odds_ratio: Optional[Dict[Tuple[str, str], float]] = None,
                    calendar_or: float = 1.0, calendar_shift: float = 0.0,
                    calendar_feature: str = "act_still_ep_0",
                    calendar_phases: Sequence[str] = ("exam",), calendar_week_of_term: Sequence[int] = (),
                    calendar_path: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    """Simulated person_week, person_day and phq4_answers with the columns and
    dtypes this analysis reads from the real tables, plus the term dates.

    Features, sensing gaps and the table layout come from
    module_e.simulate_tables.  Term, phase, week of term and period are then
    set by the build script's calendar rule, as in the real tables.

    Score.  ``natural=True``: integer PHQ-4-like scores from pnstudy.sim (the
    "Half-year season" world with the registered one-week retest, floored
    0-12), independent of every feature.  ``natural=False``: a constant level
    of 0 to 2 per person, so that no week rises by chance.

    Planted events.  Each answered week is a spike week with probability
    expit(logit(spike_rate) + sum log(odds_ratio[feature, timing]) * alarm
    + log(calendar_or) * [calendar week]).  A spike adds ``spike_size``
    points over the person's previous answer, so it is a reliable rise.  The
    alarm is the analysis's own exposure, computed on the simulated features.

    Calendar confound.  The calendar weeks are the weeks of every term whose
    phase is in ``calendar_phases`` or whose week of term is in
    ``calendar_week_of_term``.  ``calendar_shift`` adds that many weekly SDs
    to ``calendar_feature`` in those weeks, for everyone; ``calendar_or``
    raises the spike odds in the same weeks.  There is no link within the
    person beyond the calendar.

    Returns dict(person_week, person_day, phq4_answers, terms)."""
    from .sim import PHQ4Transform, four_worlds, simulate_panel
    cpath = Path(calendar_path) if calendar_path else sim_calendar_path()
    raw = pd.read_csv(cpath)
    terms, _ = bpw.load_calendar(cpath)
    pw, pday = me.simulate_tables(seed=seed, n_people=n_people, p_answer=p_answer, p_sensing=p_sensing,
                                  integer=True, terms=raw[raw["row_type"] == "term"])
    rng = np.random.default_rng([int(seed), 6])
    pw = pw.sort_values(["uid", "week_start"]).reset_index(drop=True)
    cal = bpw.week_calendar(pd.DatetimeIndex(pw["week_start"].unique()), terms)
    cal = cal.set_index("week_start")
    for c in ["term", "term_phase", "week_of_term", "period"]:
        pw[c] = pw["week_start"].map(cal[c])
    special = (pw["term_phase"].isin(list(calendar_phases))
               | pw["week_of_term"].astype(float).isin([float(k) for k in calendar_week_of_term])).to_numpy()
    if calendar_shift:
        col = calendar_feature + "_mean"
        pw[col] = pw[col] + calendar_shift * special
    # ---- score
    answered = pw["phq4_total_first"].notna().to_numpy()
    pcode = pd.factorize(pw["uid"])[0]
    weeks = np.sort(pw["week_start"].unique())
    wcode = np.searchsorted(weeks, pw["week_start"].to_numpy())
    if natural:
        world = four_worlds(r1=R_ONE_WEEK)["Half-year season"]
        z = simulate_panel(world, n_people, len(weeks), rng) / np.sqrt(world.total)
        base = PHQ4Transform.from_shares()(z)[pcode, wcode]
    else:
        base = rng.integers(0, 3, n_people).astype(float)[pcode]
    y = base.copy()
    if spike_rate > 0:
        pw["flag_person_ge52_answered_weeks"] = pd.Series(answered).groupby(pcode).transform("sum").to_numpy() >= 52
        frame, _ = analysis_frame(pw, pday, terms)
        expo = exposures(frame)
        logit = np.full(len(pw), np.log(spike_rate / (1 - spike_rate)))
        if odds_ratio:
            key = pd.MultiIndex.from_frame(frame[["uid", "week_start"]])
            at = pd.MultiIndex.from_frame(pw[["uid", "week_start"]])
            for k, val in odds_ratio.items():
                x = pd.Series(np.nan_to_num(expo[k]), index=key).reindex(at).fillna(0.0).to_numpy()
                logit = logit + np.log(val) * x
        logit = logit + np.log(calendar_or) * special
        spike = answered & (rng.random(len(pw)) < 1 / (1 + np.exp(-logit)))
        # a spike rises over the previous ANSWERED week: stack spikes on consecutive answered weeks
        idx = np.flatnonzero(answered)
        run = np.zeros(len(idx))
        s, p = spike[idx], pcode[idx]
        for j in range(len(idx)):
            run[j] = (run[j - 1] + 1 if (j > 0 and p[j] == p[j - 1] and s[j - 1]) else 1) if s[j] else 0
        y[idx] = base[idx] + spike_size * run
    y = np.clip(y, 0, 12)
    # ---- real layout and dtypes
    n_ans = pd.Series(answered).groupby(pcode).transform("sum").to_numpy()
    out_pw = pd.DataFrame({
        "uid": pw["uid"].astype(object), "week_start": pd.to_datetime(pw["week_start"]).astype("datetime64[ns]"),
        "cohort": pw["cohort"].astype("int16"), "term": pw["term"].astype(object),
        "term_phase": pw["term_phase"].astype(object), "week_of_term": pw["week_of_term"].astype("Int16"),
        "period": pw["period"].astype(object), "post_commencement": pw["post_commencement"].astype(bool),
        "has_phq4": answered,
        "phq4_total_first": pd.array(np.where(answered, y, np.nan), dtype="Float64").astype("Int8"),
        "n_sensing_days": np.where(pw["flag_week_ge4_sensing_days"], 7, 0).astype("int8")})
    for f in FEATURES:
        if f != "loc_dist_ep_0":
            out_pw[f + "_mean"] = pw[f + "_mean"].astype("float64")
    out_pw["n_days_loc_dist_ep_0"] = pw["n_days_loc_dist_ep_0"].astype("int8")
    out_pw["n_days_loc_visit_num_ep_0"] = pw["n_days_loc_visit_num_ep_0"].astype("int8")
    out_pw["on_campus"] = pw["on_campus"].astype("Int8")
    out_pw["flag_week_ge4_sensing_days"] = pw["flag_week_ge4_sensing_days"].astype(bool)
    out_pw["n_answered_weeks_person"] = n_ans.astype("int16")
    out_pw["flag_person_ge52_answered_weeks"] = n_ans >= 52
    day = pday.copy()
    day["day"] = day["week_start"] + pd.to_timedelta(np.tile(np.arange(7), len(day) // 7), "D")
    day = day[["uid", "day", "week_start", "loc_dist_ep_0"]]
    a = out_pw.loc[answered, ["uid", "week_start", "phq4_total_first"]].reset_index(drop=True)
    first = pd.DataFrame({"uid": a["uid"], "date": a["week_start"] + pd.to_timedelta(rng.integers(0, 4, len(a)), "D"),
                          "week_start": a["week_start"], "phq4_total": a["phq4_total_first"].astype("int8")})
    sec = first[rng.random(len(first)) < 0.35].copy()
    sec["date"] = sec["date"] + pd.to_timedelta(rng.integers(1, 4, len(sec)), "D")
    sec["phq4_total"] = np.clip(sec["phq4_total"].to_numpy() + rng.integers(-1, 2, len(sec)), 0, 12).astype("int8")
    ans = pd.concat([first, sec], ignore_index=True).sort_values(["uid", "date"]).reset_index(drop=True)
    return dict(person_week=out_pw, person_day=day, phq4_answers=ans, terms=terms, calendar_path=cpath)


def write_simulated(folder, **kw) -> Path:
    """Write simulated tables into ``folder`` in the layout of data/derived
    (three parquet files and calendar_terms.csv)."""
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    t = simulate_tables(**kw)
    for name in ("person_week", "person_day", "phq4_answers"):
        t[name].to_parquet(d / f"{name}.parquet", index=False)
    (d / "calendar_terms.csv").write_bytes(Path(t["calendar_path"]).read_bytes())
    return d


# --------------------------------------------------------------------------
# simulation checks (simulated data only; aggregate table)
# --------------------------------------------------------------------------
def _sim_parts(tb: dict):
    frame, _ = analysis_frame(tb["person_week"], tb["person_day"], tb["terms"])
    ev = find_events(frame, me.between_person_sd(frame))
    return frame, ev, exposures(frame)


def simulation_checks(n_boot: int = N_BOOT, n_rep: int = 10, seed: int = SEED, log=print) -> pd.DataFrame:
    """The simulation checks of docs/exploratory/crossover/methods.md, as one
    aggregate table.  Every replicate runs :func:`run_crossover` unchanged.

    A  planted odds ratio 2 (sleep, same week; 120 people; no chance rises)
    B  no effect at the size of the real study (178 people, natural scores)
    C  no effect, 178 people, with about 300 and about 150 events (planted
       spikes, no chance rises), to show how the "supports" rule depends on
       the number of events
    D  calendar confound in exam weeks: matched against unmatched
    E  calendar confound in one week of term (week 5): the limit of a match
       "within one" week of term"""
    rows = []

    def add(check, setting, n_people, quantity, value, lo=np.nan, hi=np.nan, note=""):
        rows.append(dict(check=check, setting=setting, n_people=int(n_people), n_replicates=int(n_rep),
                         quantity=quantity, value=float(value), lo=float(lo), hi=float(hi),
                         n_boot=int(n_boot), note=note))

    def gm(v):
        v = np.asarray(v, float)
        return float(np.exp(np.mean(np.log(v))))

    def run(tb, sensitivity=False):
        return run_crossover(tb["person_week"], tb["person_day"], tb["terms"], n_boot=n_boot, seed=seed,
                             sensitivity=sensitivity)

    def pick(out, f, t):
        ot = out["odds_ratios"]
        return ot[(ot["feature"] == f) & (ot["timing"] == t)].iloc[0]

    # A
    key = ("sleep_duration", TIMINGS[0])
    orr, ex95, ex996, ver, nev = [], 0, 0, 0, []
    for k in range(n_rep):
        o = run(simulate_tables(seed=seed + 1000 + k, n_people=120, natural=False, spike_rate=0.03,
                                odds_ratio={key: 2.0}))
        r = pick(o, *key)
        orr.append(r["odds_ratio"]); nev.append(o["n_events_kept"])
        ex95 += int(r["lo95"] > 1); ex996 += int(r["lo996"] > 1)
        ver += int(o["verdict"]["verdict"] == VERDICT_AGAINST)
        log(f"A {k}: OR {r['odds_ratio']:.3f} [{r['lo95']:.3f}, {r['hi95']:.3f}] {o['verdict']['verdict']}")
    sa = "planted odds ratio 2, sleep duration, same week; no chance rises"
    add("A planted effect", sa, 120, "odds ratio, geometric mean over replicates", gm(orr), min(orr), max(orr),
        "lo and hi are the smallest and largest replicate estimate; target 2")
    add("A planted effect", sa, 120, "replicates whose 95% interval lies above 1", ex95)
    add("A planted effect", sa, 120, "replicates whose 99.6% interval lies above 1", ex996)
    add("A planted effect", sa, 120, "replicates with the verdict 'counts against the reading'", ver)
    add("A planted effect", sa, 120, "kept events per replicate, mean", np.mean(nev), min(nev), max(nev))
    # B and C
    for tag, n_people, kw in (
            ("B no effect, real size", 178, dict()),
            ("C no effect, about 300 events", 178, dict(natural=False, spike_rate=0.015)),
            ("C no effect, about 150 events", 178, dict(natural=False, spike_rate=0.0075))):
        within, verd, nev, lows, highs = 0, {VERDICT_SUPPORTS: 0, VERDICT_AGAINST: 0, VERDICT_OPEN: 0,
                                             VERDICT_NOT_RUN: 0}, [], [], []
        for k in range(n_rep):
            o = run(simulate_tables(seed=seed + 2000 + k, n_people=n_people, **kw))
            v = o["verdict"]
            verd[v["verdict"]] += 1
            nev.append(o["n_events_kept"])
            if o["gate_ok"]:
                within += int(v["n_within"] == _NM)
                lows.append(float(o["odds_ratios"]["lo95"].min())); highs.append(float(o["odds_ratios"]["hi95"].max()))
            log(f"{tag} {k}: events {o['n_events_kept']} within {v['n_within']} {v['verdict']}")
        sb = ("no link between features and score; " + ("planted spikes at a fixed rate, no chance rises"
                                                         if kw else "natural integer scores, chance rises only"))
        add(tag, sb, n_people, "replicates with all 12 intervals within 0.5-2.0", within)
        for name, cnt in verd.items():
            add(tag, sb, n_people, f"replicates with the verdict '{name}'", cnt)
        add(tag, sb, n_people, "kept events per replicate, mean", np.mean(nev), min(nev), max(nev))
        if lows:
            add(tag, sb, n_people, "lowest 95% lower bound of a replicate, median", np.median(lows), min(lows),
                max(lows))
            add(tag, sb, n_people, "highest 95% upper bound of a replicate, median", np.median(highs), min(highs),
                max(highs))
    # D and E
    ckey = ("act_still_ep_0", TIMINGS[0])
    for tag, kw, sd_ in (("D calendar confound, exam weeks", dict(calendar_phases=("exam",)),
                          "sedentary time +5 SD and spike odds x6 in every exam week; no within-person link"),
                         ("E calendar confound, one week of term (known limit)",
                          dict(calendar_phases=(), calendar_week_of_term=(5,)),
                          "sedentary time +5 SD and spike odds x6 in week 5 of every term; no within-person link")):
        matched, crude, exact, incl = [], [], [], 0
        for k in range(n_rep):
            tb = simulate_tables(seed=seed + 3000 + k, n_people=120, natural=False, spike_rate=0.02,
                                 calendar_or=6.0, calendar_shift=5.0, **kw)
            o = run(tb, sensitivity=True)
            r = pick(o, *ckey)
            frame, ev, expo = _sim_parts(tb)
            matched.append(r["odds_ratio"]); crude.append(unmatched_odds_ratio(frame, ev, expo[ckey])["odds_ratio"])
            s0 = o["sensitivity_exact_week"]
            exact.append(float(s0[(s0["feature"] == ckey[0]) & (s0["timing"] == ckey[1])]["odds_ratio"].iloc[0]))
            incl += int(r["lo95"] <= 1 <= r["hi95"])
            log(f"{tag[0]} {k}: matched {r['odds_ratio']:.3f} [{r['lo95']:.3f}, {r['hi95']:.3f}] crude {crude[-1]:.3f}")
        add(tag, sd_, 120, "matched odds ratio (sedentary time, same week), geometric mean", gm(matched),
            min(matched), max(matched), "target 1")
        add(tag, sd_, 120, "unmatched odds ratio, geometric mean", gm(crude), min(crude), max(crude))
        add(tag, sd_, 120, "exact-week sensitivity odds ratio, geometric mean", gm(exact), min(exact), max(exact),
            "target 1")
        add(tag, sd_, 120, "replicates whose matched 95% interval includes 1", incl)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def run_folder(derived, out, n_boot: int = N_BOOT, seed: int = SEED, simulated: bool = False,
               log=print) -> dict:
    """Hash check, load, analyse and write.  The same code path serves the
    real tables and the simulated ones."""
    t0 = _utc()
    d = Path(derived)
    hashes = {n: sha256_file(d / n) for n in list(REGISTERED_SHA256) + ["calendar_terms.csv"]}
    match = {n: hashes[n] == h for n, h in REGISTERED_SHA256.items()}
    if not simulated and not all(match.values()):
        bad = ", ".join(n for n, ok in match.items() if not ok)
        raise SystemExit(f"input tables do not match the registered SHA-256: {bad}. Nothing was run.")
    tabs = load_tables(d)
    fa = first_answer_check(tabs["person_week"], tabs["phq4_answers"])
    out_ = run_crossover(tabs["person_week"], tabs["person_day"], tabs["terms"], n_boot=n_boot, seed=seed, log=log)
    del tabs
    info: Dict[str, object] = {
        "analysis": "N6 case-crossover (Amendment 2, https://osf.io/rf97d), exploratory",
        "mode": "SIMULATED tables (no real data)" if simulated else "real tables",
        "start_utc": t0, "end_utc": _utc(),
        "module_sha256": sha256_file(__file__), "n_boot": int(n_boot), "seed": int(seed)}
    for n, h in hashes.items():
        info[f"sha256 {n}"] = h
    info["inputs match the registered hashes"] = ("not checked (simulated)" if simulated
                                                  else str(all(match.values())))
    info["B16 SD"] = f"{out_['sd_b16']:.6f}"
    info["B16 r (one week)"] = repr(R_ONE_WEEK)
    info["reliable rise: more than this many points"] = f"{RCI_CRIT * rcimod.s_diff(out_['sd_b16'], R_ONE_WEEK):.4f}"
    info["people in the analysis set"] = out_["n_people"]
    for k, val in out_["calendar_checks"].items():
        info[f"calendar check: {k}"] = val
    for k, val in fa.items():
        info[f"first-answer check: {k}"] = val
    import statsmodels
    info["versions"] = (f"python {sys.version.split()[0]}, numpy {np.__version__}, pandas {pd.__version__}, "
                        f"statsmodels {statsmodels.__version__}")
    info["peak_rss_mb"] = f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f}"
    files = write_outputs(out_, Path(out) / OUT_SUBDIR, info)
    log(f"written to {Path(out) / OUT_SUBDIR}: {files}")
    log(f"VERDICT: {out_['verdict']['verdict']}")
    return out_


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Exploratory N6 (Amendment 2): case-crossover of abrupt rises")
    ap.add_argument("--derived", help="folder with person_week.parquet, person_day.parquet, "
                                      "phq4_answers.parquet and calendar_terms.csv")
    ap.add_argument("--out", required=True, help="output folder; files go to <out>/N6_crossover/")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--simulate", action="store_true", help="run the same pipeline on simulated tables")
    ap.add_argument("--sim-people", type=int, default=178, help="people in the simulated tables")
    ap.add_argument("--sim-seed", type=int, default=SEED, help="seed of the simulated tables")
    ap.add_argument("--sim-checks", action="store_true",
                    help="run the simulation checks instead (simulated data only) and write sim_checks.csv")
    ap.add_argument("--sim-reps", type=int, default=10, help="replicates per simulation check")
    a = ap.parse_args(argv)
    if a.sim_checks:
        if a.derived:
            raise SystemExit("--sim-checks takes no --derived folder")
        od = Path(a.out) / OUT_SUBDIR
        od.mkdir(parents=True, exist_ok=True)
        t0 = _utc()
        tab = simulation_checks(n_boot=a.n_boot, n_rep=a.sim_reps)
        tab.insert(0, "module_sha256", sha256_file(__file__))
        tab["run_utc"] = f"{t0} to {_utc()}"
        tab.to_csv(od / "sim_checks.csv", index=False, float_format="%.6g")
        print(f"written: {od / 'sim_checks.csv'}")
        return 0
    if a.simulate:
        if a.derived:
            raise SystemExit("--simulate takes no --derived folder")
        with tempfile.TemporaryDirectory(prefix="n6_sim_") as tmp:
            write_simulated(tmp, seed=a.sim_seed, n_people=a.sim_people)
            run_folder(tmp, a.out, n_boot=a.n_boot, simulated=True)
        return 0
    if not a.derived:
        raise SystemExit("give --derived <folder>, or --simulate")
    run_folder(a.derived, a.out, n_boot=a.n_boot, simulated=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
