"""Module C (Q3): do the phone's baselines expire faster than the person's?

Pre-registration https://osf.io/r346m: sections 3 (Q3), 4.2 (B4, B12-B14,
B17-B20), 4.3 (six features), 4.4 (gap anchors), 6 (Module C), 7 (Q3 verdict)
and 8 (robustness runs, limit 6).  Operational details the registration
leaves open are fixed here BEFORE the real run; each is listed in
docs/moduleC/methods.md with its reason.

Everything is computed on person-week arrays kept in memory.  Every function
that returns something returns AGGREGATE tables only (rows per gap, anchor,
event type or run); no uid, person-week row or per-person estimate leaves
this module.  Any aggregate row resting on fewer than ``MIN_PEOPLE_REPORT``
people has its estimates blanked.

Design (fixed before the real run)
----------------------------------
* People: the B4 analysis set provides the shared calendar (B14); the main
  curves use the main set (>= 52 answered weeks, B4) without the platform
  switchers (B19): ``main_within`` = iOS-only + Android-only people.
* Within platform (B19): every person-week carries a platform stratum
  (non-switchers: the person's platform; switchers: the weekly platform,
  unknown or mixed weeks excluded).  A pair counts only if both weeks have the
  same stratum.  The correlation is the POOLED WITHIN-PLATFORM correlation:
  co-moments are taken about each platform's own pair means at that gap and
  summed over platforms (one platform -> ordinary Pearson).  iOS and Android
  curves are reported separately; the switchers are EXPLORATORY.
* B13: distance days above 40,075 km are missing; weekly mean of
  log(1 + metres) over the remaining days (median as a robustness run).
* B12: a feature week is valid with >= 4 sensing days; for distance and
  locations visited it also needs >= 4 days with that feature.
* B14: each value minus the leave-one-out mean of the OTHER B4 students in the
  same cohort and ISO week with a value (any platform), >= 20 others, else
  missing.  Applied identically to ``phq4_total_first``.
* B20: post-commencement weeks dropped before anything else.
* Bootstrap (B17): 2,000 draws resampling PEOPLE; one draw matrix per run is
  shared by the six features and the PHQ-4, so differences use joint draws.
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from . import decompose, similarity
from .module_b import ANCHORS, COMMENCEMENT, WEEK0, completers, week_index

# --------------------------------------------------------------------------
# fixed settings
# --------------------------------------------------------------------------
FEATURES: Tuple[str, ...] = ("sleep_duration", "unlock_duration_ep_0", "unlock_num_ep_0",
                             "act_still_ep_0", "loc_dist_ep_0", "loc_visit_num_ep_0")
LABELS: Dict[str, str] = {
    "sleep_duration": "Sleep duration", "unlock_duration_ep_0": "Phone-unlock time",
    "unlock_num_ep_0": "Number of unlocks", "act_still_ep_0": "Sedentary time",
    "loc_dist_ep_0": "Distance travelled", "loc_visit_num_ep_0": "Locations visited",
    "phq4": "PHQ-4 total",
}
PLACE = ("act_still_ep_0", "loc_dist_ep_0", "loc_visit_num_ep_0")       # section 4.3
OTHER = ("sleep_duration", "unlock_duration_ep_0", "unlock_num_ep_0")
SERIES = FEATURES + ("phq4",)
GAPS: Tuple[int, ...] = tuple(range(1, 157))
ANCHOR_GAPS = [tuple(v) for v in ANCHORS.values()]
N_BOOT = 2000
SEED = 20261122
MIN_OTHERS = 20                # B14
MIN_PEOPLE_REPORT = 10         # no aggregate on fewer than 10 people
MIN_PAIRS = 30                 # library default (module B, D22)
MIN_FEATURE_DAYS = 4           # B12
DIST_CAP_M = 40_075_000.0      # B13
JUMP_GAP = 4                   # section 6
MARCH_2020 = pd.Timestamp("2020-03-16")
WRONG_MARGIN = 0.05            # section 7, Q3
IOS, ANDROID, UNKNOWN = 1, 0, -1
STRATA = {"within_platform": (ANDROID, IOS), "ios": (IOS,), "android": (ANDROID,)}

PW_COLS = ["uid", "week_start", "cohort", "platform_group", "is_ios", "is_ios_mixed_week",
           "post_commencement", "period", "flag_person_ge52_answered_weeks",
           "flag_week_ge4_sensing_days", "phq4_total_first", "n_days_loc_visit_num_ep_0"] + \
          [f + "_mean" for f in FEATURES if f != "loc_dist_ep_0"]
PD_COLS = ["uid", "week_start", "loc_dist_ep_0"]


# --------------------------------------------------------------------------
# data preparation (person-level objects stay inside these calls)
# --------------------------------------------------------------------------
def weekly_distance(person_day: pd.DataFrame) -> pd.DataFrame:
    """B13: per person-week, the mean and median of log(1 + metres) over days
    with a distance of at most 40,075 km, and the number of such days."""
    v = person_day["loc_dist_ep_0"].to_numpy(float).copy()
    v[v > DIST_CAP_M] = np.nan
    d = pd.DataFrame({"uid": person_day["uid"].to_numpy(),
                      "week_start": pd.to_datetime(person_day["week_start"]).to_numpy(),
                      "lv": np.log1p(v)})
    g = d.groupby(["uid", "week_start"], sort=False)["lv"]
    out = pd.DataFrame({"dist_mean": g.mean(), "dist_median": g.median(),
                        "n_days_dist": g.count()}).reset_index()
    return out


def build_frame(pw: pd.DataFrame, dist_week: pd.DataFrame, distance_stat: str = "mean") -> pd.DataFrame:
    """Person-week frame for Module C: B4 people, B20 applied, B12/B13 valid
    feature values (NaN otherwise), PHQ-4 first-of-week total, platform
    stratum per week.  One row per person-week."""
    if distance_stat not in ("mean", "median"):
        raise ValueError("distance_stat must be 'mean' or 'median'")
    b4 = set(pw.loc[pw["phq4_total_first"].notna(), "uid"])
    d = pw[pw["uid"].isin(b4) & ~pw["post_commencement"].astype(bool)].copy()
    d["week_start"] = pd.to_datetime(d["week_start"])
    d = d.merge(dist_week, on=["uid", "week_start"], how="left")
    ok = d["flag_week_ge4_sensing_days"].astype(bool).to_numpy()
    out = pd.DataFrame({"uid": d["uid"].to_numpy(), "week": week_index(d["week_start"]),
                        "cohort": d["cohort"].to_numpy(), "period": d["period"].to_numpy(),
                        "platform_group": d["platform_group"].to_numpy(),
                        "main": d["flag_person_ge52_answered_weeks"].astype(bool).to_numpy()})
    for f in ("sleep_duration", "unlock_duration_ep_0", "unlock_num_ep_0", "act_still_ep_0"):
        out[f] = np.where(ok, d[f + "_mean"].to_numpy(float), np.nan)
    nvis = d["n_days_loc_visit_num_ep_0"].fillna(0).to_numpy(float)
    out["loc_visit_num_ep_0"] = np.where(ok & (nvis >= MIN_FEATURE_DAYS),
                                         d["loc_visit_num_ep_0_mean"].to_numpy(float), np.nan)
    ndist = d["n_days_dist"].fillna(0).to_numpy(float)
    out["loc_dist_ep_0"] = np.where(ok & (ndist >= MIN_FEATURE_DAYS),
                                    d["dist_" + distance_stat].to_numpy(float), np.nan)
    out["phq4"] = d["phq4_total_first"].astype(float).to_numpy()
    ios = d["is_ios"].astype("float").to_numpy()
    w = np.where(np.isnan(ios), UNKNOWN, np.where(ios > 0.5, IOS, ANDROID))
    w = np.where(d["is_ios_mixed_week"].fillna(False).astype(bool).to_numpy(), UNKNOWN, w)
    pg = out["platform_group"].to_numpy()
    out["stratum"] = np.where(pg == "ios_only", IOS, np.where(pg == "android_only", ANDROID, w)).astype(int)
    if out.duplicated(["uid", "week"]).any():
        raise ValueError("more than one row per person-week")
    return out.reset_index(drop=True)


def remove_calendar(frame: pd.DataFrame, cols: Sequence[str] = SERIES,
                    min_others: int = MIN_OTHERS) -> pd.DataFrame:
    """B14 on every series (decompose.remove_shared_calendar, leave-one-out
    within cohort and week, >= ``min_others`` others).  Returns a copy with
    the residuals in place of the values; the pool is every row of ``frame``."""
    res = decompose.remove_shared_calendar(frame, list(cols), uid="uid", week="week",
                                           cohort="cohort", min_others=min_others)
    out = frame.copy()
    for c in cols:
        out[c] = res[c].to_numpy()
    return out


class Panel:
    """People x weeks arrays for one person set (index is internal)."""

    def __init__(self, frame: pd.DataFrame, people: Iterable, series: Sequence[str] = SERIES):
        people = sorted(set(people))
        d = frame[frame["uid"].isin(set(people))]
        pid = pd.Index(people).get_indexer(d["uid"])
        if (pid < 0).any():
            raise ValueError("person index mismatch")
        self.N = len(people)
        self.T = int(frame["week"].max()) + 1
        t = d["week"].to_numpy(np.int64)
        self.G = np.full((self.N, self.T), UNKNOWN, dtype=np.int8)
        self.G[pid, t] = d["stratum"].to_numpy()
        self.Y = {}
        for s in series:
            Y = np.full((self.N, self.T), np.nan)
            Y[pid, t] = d[s].to_numpy(float)
            self.Y[s] = Y

    def pairs(self, s: str, k: int, strata: Sequence[int] = (ANDROID, IOS)):
        """All (week t, week t+k) pairs of series ``s``: both finite, same
        stratum, stratum in ``strata``.  Returns x, y, person, stratum, t."""
        Y, G = self.Y[s], self.G
        if k >= self.T:
            e = np.zeros(0)
            return e, e, e.astype(int), e.astype(int), e.astype(int)
        a, b, ga, gb = Y[:, :-k], Y[:, k:], G[:, :-k], G[:, k:]
        m = np.isfinite(a) & np.isfinite(b) & (ga == gb) & np.isin(ga, list(strata))
        i, t = np.nonzero(m)
        return a[m], b[m], i, ga[m].astype(int), t


# --------------------------------------------------------------------------
# pooled within-platform correlation and its person bootstrap
# --------------------------------------------------------------------------
def _sums(x, y, p, s, N):
    """Per person and stratum sums (n, sx, sy, sxx, syy, sxy): (N, 2, 6)."""
    idx = p * 2 + s
    cols = [np.ones_like(x), x, y, x * x, y * y, x * y]
    S = np.stack([np.bincount(idx, weights=c, minlength=2 * N) for c in cols], axis=1)
    return S.reshape(N, 2, 6)


def within_r(S: np.ndarray) -> np.ndarray:
    """Pooled within-stratum correlation from sums of shape (..., 2, 6)."""
    n, sx, sy, sxx, syy, sxy = (S[..., i] for i in range(6))
    with np.errstate(all="ignore"):
        inv = np.where(n > 0, 1.0 / np.where(n > 0, n, 1.0), 0.0)
        cxy = (sxy - sx * sy * inv).sum(-1)
        cxx = (sxx - sx * sx * inv).sum(-1)
        cyy = (syy - sy * sy * inv).sum(-1)
        den = np.sqrt(cxx * cyy)
        r = cxy / den
    ntot = n.sum(-1)
    return np.where((ntot >= 3) & (den > 0), r, np.nan)


def _rank_within(v, s):
    out = np.empty_like(v, dtype=float)
    for g in np.unique(s):
        m = s == g
        out[m] = stats.rankdata(v[m])
    return out


def draw_matrix(N: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """(n_boot, N) multinomial counts: each draw resamples N people."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(N, np.full(N, 1.0 / N), size=n_boot).astype(float)


def corr_with_draws(x, y, p, s, N, C, min_pairs: int = MIN_PAIRS) -> dict:
    """Point estimates and draws (Pearson and Spearman, pooled within stratum)."""
    n = len(x)
    out = dict(n_pairs=n, n_people=int(len(np.unique(p))))
    B = C.shape[0]
    if n < max(min_pairs, 3):
        out.update(r_pearson=np.nan, r_spearman=np.nan,
                   d_pearson=np.full(B, np.nan), d_spearman=np.full(B, np.nan))
        return out
    Sp = _sums(x, y, p, s, N)
    rx, ry = _rank_within(x, s), _rank_within(y, s)
    Ss = _sums(rx, ry, p, s, N)
    out["r_pearson"] = float(within_r(Sp.sum(0)))
    out["r_spearman"] = float(within_r(Ss.sum(0)))
    out["d_pearson"] = within_r((C @ Sp.reshape(N, 12)).reshape(B, 2, 6))
    out["d_spearman"] = within_r((C @ Ss.reshape(N, 12)).reshape(B, 2, 6))
    return out


def _q(d, a):
    ok = np.isfinite(d)
    return float(np.quantile(d[ok], a)) if ok.sum() >= 10 else np.nan


def _summ(res: dict, suppress: bool = True) -> dict:
    row = dict(r_pearson=res["r_pearson"], r_pearson_lo=_q(res["d_pearson"], 0.025),
               r_pearson_hi=_q(res["d_pearson"], 0.975), r_spearman=res["r_spearman"],
               r_spearman_lo=_q(res["d_spearman"], 0.025), r_spearman_hi=_q(res["d_spearman"], 0.975),
               n_pairs=res["n_pairs"], n_people=res["n_people"])
    row["suppressed_lt10_people"] = bool(suppress and res["n_people"] < MIN_PEOPLE_REPORT)
    if row["suppressed_lt10_people"]:
        for k in ("r_pearson", "r_pearson_lo", "r_pearson_hi", "r_spearman", "r_spearman_lo", "r_spearman_hi"):
            row[k] = np.nan
    return row


def _gap_pairs(panel: Panel, s: str, g, strata):
    lo, hi = (g, g) if np.isscalar(g) else (int(g[0]), int(g[1]))
    parts = [panel.pairs(s, k, strata) for k in range(lo, hi + 1)]
    return tuple(np.concatenate([q[j] for q in parts]) for j in range(5)), lo, hi


def curves(panel: Panel, gaps: Sequence, C: np.ndarray, strata=(ANDROID, IOS),
           series: Sequence[str] = SERIES):
    """Retest by gap for every series on one panel and one draw matrix.

    Returns (table, draws) with draws[(series, gap_label)] = dict of Pearson and
    Spearman draw vectors (blanked when the row is suppressed)."""
    rows, draws = [], {}
    for s in series:
        for g in gaps:
            (x, y, p, st, _), lo, hi = _gap_pairs(panel, s, g, strata)
            res = corr_with_draws(x, y, p, st, panel.N, C)
            row = dict(series=s, gap=(lo + hi) / 2, gap_lo=lo, gap_hi=hi, **_summ(res))
            if row["suppressed_lt10_people"]:
                res["d_pearson"] = np.full(C.shape[0], np.nan)
                res["d_spearman"] = np.full(C.shape[0], np.nan)
                res["r_pearson"] = res["r_spearman"] = np.nan
            rows.append(row)
            draws[(s, (lo, hi))] = dict(p=res["d_pearson"], s=res["d_spearman"],
                                        rp=res["r_pearson"], rs=res["r_spearman"])
    return pd.DataFrame(rows), draws


def one_year_diffs(draws: dict, n_set: int, key=(50, 54)) -> pd.DataFrame:
    """Feature minus PHQ-4 at the one-year anchor, joint draws."""
    rows = []
    ph = draws[("phq4", key)]
    for f in FEATURES:
        fe = draws[(f, key)]
        row = dict(feature=f, r_feature=fe["rp"], r_phq4=ph["rp"], diff=fe["rp"] - ph["rp"],
                   diff_lo=_q(fe["p"] - ph["p"], 0.025), diff_hi=_q(fe["p"] - ph["p"], 0.975),
                   r_feature_spearman=fe["rs"], r_phq4_spearman=ph["rs"],
                   diff_spearman=fe["rs"] - ph["rs"],
                   diff_spearman_lo=_q(fe["s"] - ph["s"], 0.025),
                   diff_spearman_hi=_q(fe["s"] - ph["s"], 0.975),
                   n_people_set=n_set)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# verdict (section 7, Q3)
# --------------------------------------------------------------------------
def q3_verdict(r_feat: Dict[str, float], r_phq: float, margin: float = WRONG_MARGIN) -> dict:
    """Held: every place-and-movement feature below the PHQ-4 at one year and
    sleep, unlock time and unlocks each at or above it.  Wrong (failed): no
    feature more than ``margin`` below the PHQ-4.  If both hold, the
    falsification rule wins (decision C-V1).  Any missing value -> undetermined."""
    vals = [r_feat.get(f, np.nan) for f in FEATURES] + [r_phq]
    if not np.all(np.isfinite(vals)):
        return dict(verdict="undetermined", held=False, wrong=False,
                    reason="a one-year retest is missing")
    held = all(r_feat[f] < r_phq for f in PLACE) and all(r_feat[f] >= r_phq for f in OTHER)
    below = {f: r_phq - r_feat[f] for f in FEATURES}
    wrong = all(v <= margin for v in below.values())
    if wrong:
        v, why = "failed", f"no feature's one-year retest is more than {margin} below the PHQ-4's"
    elif held:
        v, why = "held", "all three place-and-movement features below the PHQ-4 and the other three at or above it"
    else:
        bad = [f for f in PLACE if not r_feat[f] < r_phq] + [f for f in OTHER if not r_feat[f] >= r_phq]
        v = "undetermined"
        why = ("held pattern not met (" + ", ".join(LABELS[f] for f in bad) +
               " on the wrong side) and at least one feature more than " + f"{margin} below the PHQ-4")
    return dict(verdict=v, held=held, wrong=wrong, reason=why,
                n_more_than_margin_below=int(sum(v_ > margin for v_ in below.values())))


# --------------------------------------------------------------------------
# jumps (section 6)
# --------------------------------------------------------------------------
def event_days(calendar: pd.DataFrame, os_rel: pd.DataFrame) -> Dict[str, object]:
    """Event dates as day numbers since WEEK0.

    term_change: classes_begin of every term after the first in the calendar
    march_2020: 16 Mar 2020
    os: {IOS: iOS release dates, ANDROID: Android release dates without 12L}"""
    t = calendar[calendar["row_type"] == "term"].copy()
    t["cb"] = pd.to_datetime(t["classes_begin"])
    t = t.sort_values("cb")
    term = ((t["cb"].iloc[1:] - WEEK0).dt.days).to_numpy()
    rel = os_rel.copy()
    rel["d"] = (pd.to_datetime(rel["release_date"]) - WEEK0).dt.days
    ios = rel.loc[rel["platform"] == "iOS", "d"].to_numpy()
    andr = rel.loc[(rel["platform"] == "Android") & (rel["version"].astype(str) != "12L"), "d"].to_numpy()
    return dict(term_change=term, march_2020=np.array([(MARCH_2020 - WEEK0).days]),
                os={IOS: ios, ANDROID: andr})


def straddle_touch(t: np.ndarray, days: np.ndarray, gap: int = JUMP_GAP):
    """For pairs (week t, week t+gap): straddle = earlier week ends before the
    event day and the later week starts on or after it; touch = the event day
    falls anywhere from the start of week t to the end of week t+gap."""
    t = np.asarray(t, dtype=np.int64)[:, None]
    d = np.asarray(days, dtype=np.int64)[None, :]
    if d.size == 0:
        z = np.zeros(t.shape[0], dtype=bool)
        return z, z
    strad = ((7 * (t + 1) <= d) & (d <= 7 * (t + gap))).any(axis=1)
    touch = ((7 * t <= d) & (d < 7 * (t + gap + 1))).any(axis=1)
    return strad, touch


def jump_masks(t: np.ndarray, s: np.ndarray, ev: dict, gap: int = JUMP_GAP) -> Dict[str, np.ndarray]:
    st_term, to_term = straddle_touch(t, ev["term_change"], gap)
    st_mar, to_mar = straddle_touch(t, ev["march_2020"], gap)
    st_os = np.zeros(len(t), dtype=bool)
    to_os = np.zeros(len(t), dtype=bool)
    for code, days in ev["os"].items():
        m = s == code
        if m.any():
            a, b = straddle_touch(t[m], days, gap)
            st_os[m], to_os[m] = a, b
    none = ~(to_term | to_mar | to_os)
    return dict(term_change=st_term, march_2020=st_mar, os_release=st_os, none=none)


def jumps(panel: Panel, C: np.ndarray, ev: dict, strata=(ANDROID, IOS),
          series: Sequence[str] = SERIES, gap: int = JUMP_GAP) -> pd.DataFrame:
    rows = []
    for sname in series:
        x, y, p, s, t = panel.pairs(sname, gap, strata)
        masks = jump_masks(t, s, ev, gap)
        res = {k: corr_with_draws(x[m], y[m], p[m], s[m], panel.N, C) for k, m in masks.items()}
        base = res["none"]
        base_sup = base["n_people"] < MIN_PEOPLE_REPORT
        for k in ("term_change", "march_2020", "os_release", "none"):
            r = res[k]
            row = dict(series=sname, pairs=k, gap=gap, **_summ(r))
            sup = row["suppressed_lt10_people"] or base_sup
            if k != "none":
                dp, ds = r["d_pearson"] - base["d_pearson"], r["d_spearman"] - base["d_spearman"]
                row.update(diff_vs_none=r["r_pearson"] - base["r_pearson"],
                           diff_lo=_q(dp, 0.025), diff_hi=_q(dp, 0.975),
                           diff_spearman_vs_none=r["r_spearman"] - base["r_spearman"],
                           diff_spearman_lo=_q(ds, 0.025), diff_spearman_hi=_q(ds, 0.975))
                if sup:
                    for c in ("diff_vs_none", "diff_lo", "diff_hi", "diff_spearman_vs_none",
                              "diff_spearman_lo", "diff_spearman_hi"):
                        row[c] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# self-similarity (section 6; limit 6 of section 8)
# --------------------------------------------------------------------------
def self_similarity(frame: pd.DataFrame, people: Iterable, gaps: Sequence[int] = GAPS) -> pd.DataFrame:
    """Rates of people whose six-feature profile (B14 residuals, z-scored
    within platform over complete-profile weeks) is nearer their own profile
    g weeks earlier than the median same-cohort classmate's current profile
    (similarity.self_similarity_rate, standardize=False).  Rates and counts."""
    d = frame[frame["uid"].isin(set(people))].dropna(subset=list(FEATURES)).copy()
    for f in FEATURES:
        z = d.groupby("stratum")[f].transform(lambda v: (v - v.mean()) / (v.std(ddof=0) or 1.0))
        d[f] = z.to_numpy()
    tab = similarity.self_similarity_rate(d[["uid", "week", "cohort"] + list(FEATURES)],
                                          FEATURES, gaps, cohort="cohort", standardize=False)
    tab["suppressed_lt10_people"] = tab["n_people"] < MIN_PEOPLE_REPORT
    for c in ("n_self_nearer", "rate_people", "rate_weeks"):
        tab[c] = tab[c].astype(float)
        tab.loc[tab["suppressed_lt10_people"], c] = np.nan
    return tab


# --------------------------------------------------------------------------
# the registered analysis
# --------------------------------------------------------------------------
def person_sets(frame: pd.DataFrame, pw: pd.DataFrame) -> Dict[str, set]:
    per = frame.groupby("uid").agg(pg=("platform_group", "first"), main=("main", "first"),
                                   cohort=("cohort", "first"))
    main = per[per["main"]]
    within = set(main.index[main["pg"].isin(["ios_only", "android_only"])])
    comp = completers(pw)
    return {"main_within": within,
            "ios": set(main.index[main["pg"] == "ios_only"]),
            "android": set(main.index[main["pg"] == "android_only"]),
            "switchers": set(main.index[main["pg"] == "switcher"]),
            "completers": within & comp,
            "cohort_2017": within & set(main.index[main["cohort"] == 2017]),
            "cohort_2018": within & set(main.index[main["cohort"] == 2018])}


def run_module_c(pw: pd.DataFrame, person_day: pd.DataFrame, calendar: pd.DataFrame,
                 os_rel: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED,
                 gaps: Sequence[int] = GAPS, log=print) -> dict:
    """Registered Module C analysis; returns AGGREGATE tables only."""
    out: dict = {}
    dist = weekly_distance(person_day)
    frame_raw = build_frame(pw, dist, "mean")
    frame = remove_calendar(frame_raw)
    sets = person_sets(frame, pw)
    # structural/aggregate counts for range checks
    cnt = {f"n_people_{k}": len(v) for k, v in sets.items()}
    cnt["n_people_b4_pool"] = int(frame["uid"].nunique())
    for s in SERIES:
        cnt[f"valid_weeks_{s}"] = int(np.isfinite(frame_raw[s]).sum())
        cnt[f"resid_weeks_{s}"] = int(np.isfinite(frame[s]).sum())
    cnt["distance_days_above_cap"] = int((person_day["loc_dist_ep_0"].to_numpy(float) > DIST_CAP_M).sum())
    out["counts"] = cnt
    log(f"counts: {cnt}")

    anchor_rows, oy_rows, curve_rows = [], [], []

    def run(name, status, people, fr, strata, full):
        if len(people) == 0:
            log(f"run {name} ({strata}) skipped: no people")
            return None, None, None
        panel = Panel(fr, people)
        C = draw_matrix(panel.N, n_boot, seed)
        gl = (list(gaps) if full else []) + ANCHOR_GAPS
        tab, dr = curves(panel, gl, C, strata)
        tab.insert(0, "stratum", strat_name(strata))
        tab.insert(0, "run", name)
        tab["n_people_set"] = panel.N
        tab["status"] = status
        ng = len(gl) - len(ANCHOR_GAPS)
        is_anchor = tab["gap_lo"].astype(str) + "-" + tab["gap_hi"].astype(str)
        akeys = {f"{a}-{b}": nm for nm, (a, b) in ANCHORS.items()}
        per = len(gl)
        idx_anchor = np.concatenate([np.arange(i * per + ng, (i + 1) * per) for i in range(len(SERIES))])
        idx_curve = np.setdiff1d(np.arange(len(tab)), idx_anchor)
        anc = tab.iloc[idx_anchor].copy()
        anc.insert(3, "anchor", is_anchor.iloc[idx_anchor].map(akeys).to_numpy())
        anchor_rows.append(anc)
        if full:
            curve_rows.append(tab.iloc[idx_curve])
        oy = one_year_diffs(dr, panel.N)
        oy.insert(0, "stratum", strat_name(strata))
        oy.insert(0, "run", name)
        oy["status"] = status
        oy_rows.append(oy)
        log(f"run {name} ({strata}) done: {panel.N} people")
        return panel, C, oy

    def strat_name(strata):
        return {(ANDROID, IOS): "within_platform", (IOS,): "ios", (ANDROID,): "android"}[tuple(strata)]

    W = STRATA["within_platform"]
    panel, C, oy_main = run("main", "registered", sets["main_within"], frame, W, True)
    run("main", "registered (B19 platform reporting)", sets["ios"], frame, (IOS,), True)
    run("main", "registered (B19 platform reporting)", sets["android"], frame, (ANDROID,), True)
    run("switchers", "EXPLORATORY (B19)", sets["switchers"], frame, W, True)
    # verdict
    rf = dict(zip(oy_main["feature"], oy_main["r_feature"]))
    rp = float(oy_main["r_phq4"].iloc[0])
    out["verdict"] = q3_verdict(rf, rp)
    out["verdict"]["n_people"] = panel.N
    # jumps on the main within-platform panel
    ev = event_days(calendar, os_rel)
    jt = jumps(panel, C, ev, W)
    jt.insert(0, "run", "main")
    jt["n_people_set"] = panel.N
    jt["status"] = "registered"
    out["jumps"] = jt
    log("jumps done")
    # self-similarity
    ssr = self_similarity(frame, sets["main_within"], list(gaps))
    ssr.insert(0, "run", "main")
    ssr["n_people_set"] = len(sets["main_within"])
    ssr["status"] = "registered"
    out["self_similarity"] = ssr
    log("self-similarity done")
    del panel, C
    # robustness runs (anchors and one-year differences only)
    rob_verdicts = []
    for name, people, fr in [
        ("completers (B5)", sets["completers"], frame),
        ("cohort 2017 (B6)", sets["cohort_2017"], frame),
        ("cohort 2018 (B6)", sets["cohort_2018"], frame),
        ("pre-remote weeks only (B9)", sets["main_within"], frame[frame["period"] == "pre_remote"]),
    ]:
        _, _, oy = run(name, "registered robustness", people, fr, W, False)
        if oy is None:
            rob_verdicts.append(dict(run=name, verdict="undetermined", held=False, wrong=False,
                                     reason="no people in this set", n_more_than_margin_below=0))
            continue
        rob_verdicts.append(dict(run=name, **q3_verdict(dict(zip(oy["feature"], oy["r_feature"])),
                                                        float(oy["r_phq4"].iloc[0]))))
    fmed = remove_calendar(build_frame(pw, dist, "median"))
    _, _, oy = run("distance weekly median (B13)", "registered robustness", sets["main_within"], fmed, W, False)
    rob_verdicts.append(dict(run="distance weekly median (B13)",
                             **q3_verdict(dict(zip(oy["feature"], oy["r_feature"])), float(oy["r_phq4"].iloc[0]))))
    out["robust_verdicts"] = pd.DataFrame(rob_verdicts)
    out["anchors"] = pd.concat(anchor_rows, ignore_index=True)
    out["curves"] = pd.concat(curve_rows, ignore_index=True)
    out["one_year"] = pd.concat(oy_rows, ignore_index=True)
    return out


# --------------------------------------------------------------------------
# outputs (aggregate only)
# --------------------------------------------------------------------------
def check_aggregate(tab: pd.DataFrame) -> None:
    """Refuse to write a table with a uid column or any 32-character hex string."""
    import re
    if any(c.lower() in ("uid", "user_id", "pid") for c in tab.columns):
        raise ValueError("person identifier column in output")
    pat = re.compile(r"\b[0-9a-fA-F]{32}\b")
    for c in tab.columns:
        if tab[c].dtype == object and tab[c].astype(str).str.contains(pat).any():
            raise ValueError("32-character hex string in output")


def verdict_markdown(out: dict, run_info: dict) -> str:
    v = out["verdict"]
    oy = out["one_year"]
    m = oy[(oy["run"] == "main") & (oy["stratum"] == "within_platform")]
    lines = ["# Q3 verdict (Module C)", "",
             f"**Verdict: {v['verdict'].upper()}** - {v['reason']}.", "",
             "Rule (registration section 7, Q3): held if at one year (gaps 50-54 pooled) sedentary time, distance and "
             "locations visited each have a retest below the PHQ-4's and sleep, unlock time and number of unlocks each at "
             "or above it; wrong if no feature's one-year retest is more than 0.05 below the PHQ-4's; otherwise "
             "undetermined. Point estimates decide; if both conditions hold the falsification rule wins (decision C-V1).", "",
             f"Main set: {v['n_people']} people (main set without the platform switchers), pooled within-platform "
             "Pearson after B13 and B14; PHQ-4 on the same people, pairs rule and calendar removal. "
             "Intervals: 2,000-draw person bootstrap, joint draws for the difference.", "",
             "| Feature | r feature (95% CI) | r PHQ-4 (95% CI) | feature - PHQ-4 (95% CI) | side |",
             "|---|---|---|---|---|"]
    an = out["anchors"]
    a1 = an[(an["run"] == "main") & (an["stratum"] == "within_platform") & (an["anchor"] == "one_year")].set_index("series")
    for _, r in m.iterrows():
        f = r["feature"]
        side = "below" if r["r_feature"] < r["r_phq4"] else "at or above"
        lines.append(f"| {LABELS[f]} | {r['r_feature']:.3f} ({a1.loc[f,'r_pearson_lo']:.3f} to {a1.loc[f,'r_pearson_hi']:.3f}) "
                     f"| {r['r_phq4']:.3f} ({a1.loc['phq4','r_pearson_lo']:.3f} to {a1.loc['phq4','r_pearson_hi']:.3f}) "
                     f"| {r['diff']:+.3f} ({r['diff_lo']:+.3f} to {r['diff_hi']:+.3f}) | {side} |")
    lines += ["", f"Features more than 0.05 below the PHQ-4: {v['n_more_than_margin_below']} of 6.", "",
              "## Robustness runs (reported, not deciding)", "", "| Run | verdict under the same rule | reason |", "|---|---|---|"]
    for _, r in out["robust_verdicts"].iterrows():
        lines.append(f"| {r['run']} | {r['verdict']} | {r['reason']} |")
    lines += ["", "## Run", ""] + [f"- {k}: {val}" for k, val in run_info.items()]
    lines += ["", "Limit (registration section 8, item 6): the self-similarity rate stays near 1 under pure drift; it "
              "measures distinctiveness, not stability of level.", ""]
    return "\n".join(lines)


def make_figure(curves_tab: pd.DataFrame, anchors_tab: pd.DataFrame, path: str, n_people: int):
    """Six panels: each feature's pooled within-platform retest curve (95%
    band) over the PHQ-4 curve on the same people. Aggregates only."""
    import matplotlib.pyplot as plt
    style = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
             "xtick.labelsize": 6, "ytick.labelsize": 6, "xtick.direction": "out",
             "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False,
             "savefig.dpi": 300}
    with plt.rc_context(style):
        return _make_figure(curves_tab, anchors_tab, path, n_people, plt)


def _make_figure(curves_tab, anchors_tab, path, n_people, plt):
    c = curves_tab[(curves_tab["run"] == "main") & (curves_tab["stratum"] == "within_platform")]
    ph = c[c["series"] == "phq4"].sort_values("gap")
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey=True)
    col_f, col_p = "#1f5fa8", "#555555"
    a1 = anchors_tab[(anchors_tab["run"] == "main") & (anchors_tab["stratum"] == "within_platform")
                     & (anchors_tab["anchor"] == "one_year")].set_index("series")
    for ax, f in zip(axes.ravel(), FEATURES):
        d = c[c["series"] == f].sort_values("gap")
        ax.axvspan(50, 54, color="#e8e8e8", lw=0, zorder=0)
        ax.fill_between(ph["gap"], ph["r_pearson_lo"], ph["r_pearson_hi"], color=col_p, alpha=0.18, lw=0)
        ax.plot(ph["gap"], ph["r_pearson"], color=col_p, lw=1.0, label="PHQ-4 total")
        ax.fill_between(d["gap"], d["r_pearson_lo"], d["r_pearson_hi"], color=col_f, alpha=0.25, lw=0)
        ax.plot(d["gap"], d["r_pearson"], color=col_f, lw=1.4, label="Sensor feature")
        ax.axhline(0, color="black", lw=0.5)
        diff = a1.loc[f, "r_pearson"] - a1.loc["phq4", "r_pearson"]
        ax.set_title(LABELS[f], loc="left")
        ax.text(0.97, 0.95, f"one year: {diff:+.2f} vs PHQ-4", transform=ax.transAxes, ha="right", va="top",
                fontsize=7, bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.0))
        ax.set_xlim(0, 158)
        ax.set_xticks([1, 52, 104, 156])
    for ax in axes[1]:
        ax.set_xlabel("Gap between weeks (weeks)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Retest correlation")
    axes[0, 0].legend(loc="lower left", frameon=False)
    fig.suptitle(f"Retest by gap, within platform, shared calendar removed ({n_people} people; bands 95% person bootstrap; grey span = one-year anchor)",
                 fontsize=7, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def write_outputs(out: dict, outdir: str, run_info: dict) -> List[str]:
    os.makedirs(outdir, exist_ok=True)
    files = {
        "retest_by_gap_features.csv": out["curves"],
        "anchors_features.csv": out["anchors"],
        "one_year_vs_phq4.csv": out["one_year"],
        "jumps.csv": out["jumps"],
        "self_similarity.csv": out["self_similarity"],
    }
    written = []
    for name, tab in files.items():
        check_aggregate(tab)
        tab.to_csv(os.path.join(outdir, name), index=False, float_format="%.6g")
        written.append(name)
    with open(os.path.join(outdir, "q3_verdict.md"), "w") as fh:
        fh.write(verdict_markdown(out, run_info))
    written.append("q3_verdict.md")
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description="Module C (Q3), registered run")
    ap.add_argument("--derived", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    t0 = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    pw = pd.read_parquet(os.path.join(a.derived, "person_week.parquet"), columns=PW_COLS)
    pday = pd.read_parquet(os.path.join(a.derived, "person_day.parquet"), columns=PD_COLS)
    cal = pd.read_csv(os.path.join(a.derived, "calendar_terms.csv"))
    rel = pd.read_csv(os.path.join(a.derived, "os_releases.csv"))
    out = run_module_c(pw, pday, cal, rel, n_boot=a.n_boot)
    del pw, pday
    t1 = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    info = {"started": t0, "finished": t1, "n_boot": a.n_boot, "seed": SEED}
    info.update({k: v for k, v in out["counts"].items()})
    import hashlib
    info["module_c_sha256"] = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
    files = write_outputs(out, a.out, info)
    make_figure(out["curves"], out["anchors"], os.path.join(a.out, "shelf_life_features.png"),
                out["verdict"]["n_people"])
    files.append("shelf_life_features.png")
    print("written:", files)
    print("verdict:", out["verdict"]["verdict"], "|", out["verdict"]["reason"])
    return out


if __name__ == "__main__":
    main()
