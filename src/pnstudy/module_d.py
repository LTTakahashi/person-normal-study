"""Module D (Q4): who, which term, or which week?

Pre-registration https://osf.io/r346m, sections 3 (Q4), 4.2 (B4, B5, B6, B10,
B12, B13, B14, B17, B19, B20), 4.3 (six features), 6 (Module D), 7 (Q4 rule)
and 8 (robustness runs; limit 5).

Each of the six features and the PHQ-4 total (first answer of the week, B2/B3)
is split, on the person-weeks where both are present, into the person's mean,
each term's departure from it, and each week's departure from its term
(``pnstudy.decompose.three_level``; terms per B10 are the person_week ``term``
column, in which a break week belongs to the term before it).  Variance shares
and the level-specific correlation are reported DESCRIPTIVE and
MOMENT-CORRECTED; the verdict uses the moment-corrected values.  Everything is
done before and after removing the shared calendar (B14: leave-one-out mean of
the other students in the same cohort and ISO week, at least 20 others),
applied to both the feature and the PHQ-4.

Operational decisions fixed BEFORE the real run (docs/moduleD/methods.md):

D1  Analysis rows: main set (flag_person_ge52_answered_weeks), B20 weeks
    dropped, a PHQ-4 answer that week and a valid feature week (B12).
D2  B12: >= 4 sensing days (flag_week_ge4_sensing_days) and a feature value;
    for distance and locations visited also >= 4 days with that feature
    (distance days counted after the B13 cap).
D3  B13: distance rebuilt from person_day: days > 40,075 km missing, weekly
    mean of log(1 + metres) (median in the registered sensitivity run).
D4  B14 pool: for each variable, all its valid weeks of the B4 people (218),
    B20 weeks dropped -- not only the rows paired with the other variable.
    The iOS-only robustness run recomputes the calendar inside the iOS-only
    people.  The calendar is computed once and held fixed in the bootstrap.
D5  Before/after comparison (criterion 4) on matched rows: the 'before' value
    recomputed on exactly the rows that have both B14-adjusted values.
    Criteria 1-3 use all analysis rows before B14.
D6  Bootstrap: 2,000 draws resampling people (B17); one set of draws per
    feature shared by all calendar states of that feature; percentile 95%
    intervals.  A person drawn twice counts as two people (two persons, two
    sets of person-terms).
D7  Rank version (section 8): each variable replaced by its average rank over
    the rows of that state, then the same decomposition (Spearman-type);
    ranks computed once and held fixed in the bootstrap.
D8  Verdict reading: 'in size' = absolute value; ranges decided on point
    estimates (intervals reported beside); 'falls by at least half' =
    |r_term after| <= 0.5 |r_term before (matched rows)|; a criterion that
    cannot be evaluated (moment-corrected variance <= 0, r NaN) counts as
    not met for both 'held' and 'wrong'; if the held and wrong conditions are
    both met, the registered falsifier takes precedence (verdict 'failed').
D9  Robustness runs use the two features selected in the main run.

No function here writes person-level data.  ``run_module_d`` returns
aggregate tables only.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import decompose as dc
from .sensing_models import DIST_CAP_M, FEATURES

__all__ = ["FEATURES", "FEATURE_LABELS", "Y", "MIN_OTHERS", "N_BOOT", "SEED", "STATES",
           "fast_three_level", "build_table", "add_calendar_removed", "analyse_feature",
           "run_variant", "q4_verdict", "run_module_d", "output_tables", "verdict_markdown"]

FEATURE_LABELS = {"sleep_duration": "sleep duration", "unlock_duration_ep_0": "phone-unlock time",
                  "unlock_num_ep_0": "number of unlocks", "act_still_ep_0": "sedentary time",
                  "loc_dist_ep_0": "distance travelled", "loc_visit_num_ep_0": "locations visited"}
Y = "phq4_total_first"
MIN_OTHERS = 20                      # B14
N_BOOT = 2000                        # B17
SEED = 20261122
LEVELS = dc.LEVELS
STATES = ("before_B14", "after_B14", "before_B14_matched")
_STAT_COLS = ("share_x", "share_y", "r", "share_x_adj", "share_y_adj", "r_adj")
# Q4 ranges (section 7)
BETWEEN_RANGE = (0.10, 0.30)
WEEK_MAX = 0.05
FALL_MIN = 0.5


# --------------------------------------------------------------------------
# fast decomposition on integer codes (identical to decompose.three_level)
# --------------------------------------------------------------------------
def fast_three_level(p: np.ndarray, q: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Three-level decomposition on integer codes.

    p : person code per row (non-negative ints; empty codes allowed)
    q : person-term code per row (unique across persons)
    x, y : values, no NaN.
    Returns an array of shape (3, 6): rows person, term, week; columns
    share_x, share_y, r, share_x_adj, share_y_adj, r_adj -- the same numbers
    as ``decompose.three_level`` (tested to 1e-10).
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    N = len(x)
    out = np.full((3, 6), np.nan)
    if N < 3:
        return out
    cp = np.bincount(p).astype(float)
    cq = np.bincount(q).astype(float)
    nP, nQ = int(np.count_nonzero(cp)), int(np.count_nonzero(cq))
    cps, cqs = np.where(cp > 0, cp, 1.0), np.where(cq > 0, cq, 1.0)

    def parts(v):
        pm = (np.bincount(p, v, minlength=len(cp)) / cps)[p]
        tm = (np.bincount(q, v, minlength=len(cq)) / cqs)[q]
        return pm - v.mean(), tm - pm, v - tm

    px, py = parts(x), parts(y)
    vx, vy = float(np.mean((x - x.mean()) ** 2)), float(np.mean((y - y.mean()) ** 2))
    for j in range(3):
        a, b = px[j], py[j]
        va, vb = float(np.mean(a * a)), float(np.mean(b * b))
        out[j, 0] = va / vx if vx > 0 else np.nan
        out[j, 1] = vb / vy if vy > 0 else np.nan
        out[j, 2] = float(np.mean(a * b) / np.sqrt(va * vb)) if va > 0 and vb > 0 else np.nan
    n_i, n_it = cp[p], cq[q]
    df_w, df_t, df_p = N - nQ, nQ - nP, nP - 1
    if not (df_w > 0 and df_t > 0 and df_p > 0):
        return out
    s_it_i = float(np.sum(n_it / n_i))
    s_it_N = float(np.sum(n_it)) / N
    s_i_N = float(np.sum(n_i)) / N
    k1 = (N - s_it_i) / df_t
    k2 = (s_it_i - s_it_N) / df_p
    k3 = (N - s_i_N) / df_p
    comp = {}
    for key, (a, b) in dict(xx=(px, px), yy=(py, py), xy=(px, py)).items():
        ms_p = float(np.sum(a[0] * b[0])) / df_p
        ms_t = float(np.sum(a[1] * b[1])) / df_t
        ms_w = float(np.sum(a[2] * b[2])) / df_w
        c_t = (ms_t - ms_w) / k1
        c_p = (ms_p - ms_w - k2 * c_t) / k3
        comp[key] = (c_p, c_t, ms_w)
    tx = sum(max(c, 0.0) for c in comp["xx"])
    ty = sum(max(c, 0.0) for c in comp["yy"])
    for j in range(3):
        cx, cy, cxy = comp["xx"][j], comp["yy"][j], comp["xy"][j]
        out[j, 3] = max(cx, 0.0) / tx if tx > 0 else np.nan
        out[j, 4] = max(cy, 0.0) / ty if ty > 0 else np.nan
        r_adj = cxy / np.sqrt(cx * cy) if cx > 0 and cy > 0 else np.nan
        out[j, 5] = float(np.clip(r_adj, -1, 1)) if np.isfinite(r_adj) else np.nan
    return out


# --------------------------------------------------------------------------
# table preparation (real or simulated inputs with the same columns)
# --------------------------------------------------------------------------
PW_COLUMNS = ["uid", "week_start", "cohort", "cohort_fit", "term", "platform_group", "post_commencement",
              "flag_person_ge52_answered_weeks", "flag_week_ge4_sensing_days", Y,
              "sleep_duration_mean", "unlock_duration_ep_0_mean", "unlock_num_ep_0_mean",
              "act_still_ep_0_mean", "loc_visit_num_ep_0_mean", "n_days_loc_visit_num_ep_0"]
PD_COLUMNS = ["uid", "week_start", "loc_dist_ep_0"]


def weekly_distance(person_day: pd.DataFrame, stat: str = "mean") -> pd.DataFrame:
    """B13 on the daily table: days > 40,075 km missing, log(1 + metres), then
    the weekly mean (or median) and the number of days with a value."""
    v = person_day["loc_dist_ep_0"].to_numpy(float).copy()
    v[v > DIST_CAP_M] = np.nan
    d = pd.DataFrame({"uid": person_day["uid"].to_numpy(), "week_start": person_day["week_start"].to_numpy(),
                      "v": np.log1p(v)})
    g = d.groupby(["uid", "week_start"], sort=False)["v"]
    out = g.agg(["count", stat]).reset_index()
    return out.rename(columns={"count": "n_days_dist", stat: "loc_dist_ep_0"})


def build_table(pw: pd.DataFrame, person_day: pd.DataFrame, dist_stat: str = "mean") -> pd.DataFrame:
    """Person-week analysis table for Module D (B4 people, B20 dropped).

    Columns: uid, week_start, cohort, term, platform_group, main (B4 main
    set flag), y (PHQ-4 first total) and the six features with B12 applied
    (invalid feature weeks set to NaN) and B13 for distance.
    """
    b4 = set(pw.loc[pw[Y].notna(), "uid"].unique())
    d = pw[pw["uid"].isin(b4) & ~pw["post_commencement"].astype(bool)].copy()
    dist = weekly_distance(person_day, dist_stat)
    d = d.merge(dist, on=["uid", "week_start"], how="left")
    ok = d["flag_week_ge4_sensing_days"].fillna(False).astype(bool).to_numpy()
    t = pd.DataFrame({"uid": d["uid"].to_numpy(), "week_start": pd.to_datetime(d["week_start"]).to_numpy(),
                      "cohort": d["cohort"].to_numpy(), "term": d["term"].astype(str).to_numpy(),
                      "platform_group": d["platform_group"].astype(str).to_numpy(),
                      "main": d["flag_person_ge52_answered_weeks"].astype(bool).to_numpy(),
                      "y": d[Y].astype(float).to_numpy()})
    for f in FEATURES:
        if f == "loc_dist_ep_0":
            v = d["loc_dist_ep_0"].to_numpy(float)
            valid = ok & (d["n_days_dist"].fillna(0).to_numpy() >= 4)
        else:
            v = d[f + "_mean"].to_numpy(float)
            valid = ok.copy()
            if f == "loc_visit_num_ep_0":
                valid &= d["n_days_loc_visit_num_ep_0"].fillna(0).to_numpy() >= 4
        t[f] = np.where(valid & np.isfinite(v), v, np.nan)
    return t


def add_calendar_removed(t: pd.DataFrame, pool: Optional[np.ndarray] = None,
                         min_others: int = MIN_OTHERS) -> pd.DataFrame:
    """Add ``<col>_cal`` columns: B14 leave-one-out removal of the shared
    calendar for y and the six features, computed over the rows in ``pool``
    (default all rows); rows outside the pool get NaN."""
    t = t.copy()
    pool = np.ones(len(t), bool) if pool is None else np.asarray(pool, bool)
    cols = ["y"] + list(FEATURES)
    sub = t.loc[pool, ["uid", "week_start", "cohort"] + cols]
    adj = dc.remove_shared_calendar(sub, cols, uid="uid", week="week_start", cohort="cohort",
                                    min_others=min_others)
    for c in cols:
        v = np.full(len(t), np.nan)
        v[pool] = adj[c].to_numpy(float)
        t[c + "_cal"] = v
    return t


# --------------------------------------------------------------------------
# one feature: estimates and person bootstrap for all calendar states
# --------------------------------------------------------------------------
def _avg_rank(v: np.ndarray) -> np.ndarray:
    return rankdata(v, method="average")


def analyse_feature(t: pd.DataFrame, feature: str, rows: np.ndarray, rank: bool = False,
                    n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Decomposition of ``feature`` with the PHQ-4 on ``rows`` of ``t`` in the
    three calendar states, with a person bootstrap shared by the states.

    Returns dict(est: array (3 states, 3 levels, 6 stats), draws: array
    (n_boot, 3, 3, 6), counts: dict per state of n_rows, n_people,
    n_person_terms, n_people_boot).
    """
    rows = np.asarray(rows, bool)
    base = rows & np.isfinite(t[feature].to_numpy(float)) & np.isfinite(t["y"].to_numpy(float))
    d = t.loc[base, ["uid", "term", feature, "y", feature + "_cal", "y_cal"]].copy()
    d = d.sort_values(["uid", "term"], kind="stable").reset_index(drop=True)
    pc, _ = pd.factorize(d["uid"], sort=True)
    qc, _ = pd.factorize(d["uid"].astype(str) + "\x1f" + d["term"].astype(str), sort=True)
    # make person-term codes contiguous within person (sorted order -> monotone)
    qc = pd.factorize(qc, sort=False)[0]
    matched = (np.isfinite(d[feature + "_cal"].to_numpy(float)) & np.isfinite(d["y_cal"].to_numpy(float)))
    xs = {"before_B14": (np.ones(len(d), bool), d[feature].to_numpy(float), d["y"].to_numpy(float)),
          "after_B14": (matched, d[feature + "_cal"].to_numpy(float), d["y_cal"].to_numpy(float)),
          "before_B14_matched": (matched, d[feature].to_numpy(float), d["y"].to_numpy(float))}
    vals = {}
    for s, (m, x, y) in xs.items():
        xx, yy = x.copy(), y.copy()
        if rank and m.any():
            xx[m] = _avg_rank(x[m])
            yy[m] = _avg_rank(y[m])
        vals[s] = (m, xx, yy)

    def compute(idx, p, q):
        res = np.full((3, 3, 6), np.nan)
        for k, s in enumerate(STATES):
            m, x, y = vals[s]
            mm = m[idx]
            if mm.sum() >= 3:
                res[k] = fast_three_level(p[mm], q[mm], x[idx][mm], y[idx][mm])
        return res

    n = int(pc.max()) + 1 if len(pc) else 0
    est = compute(np.arange(len(d)), pc, qc)
    counts = {}
    for s in STATES:
        m = vals[s][0]
        counts[s] = dict(n_rows=int(m.sum()), n_people=int(len(np.unique(pc[m]))),
                         n_person_terms=int(len(np.unique(qc[m]))), n_people_boot=n)
    # person bootstrap
    starts = np.searchsorted(pc, np.arange(n + 1))
    sizes = np.diff(starts)
    q_first = qc[starts[:-1]]
    npt = np.array([qc[starts[i + 1] - 1] - q_first[i] + 1 for i in range(n)])
    rng = np.random.default_rng(seed)
    draws = np.full((n_boot, 3, 3, 6), np.nan)
    for b in range(n_boot):
        pick = rng.integers(0, n, n)
        idx = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in pick])
        rep = np.repeat(np.arange(n), sizes[pick])
        off = np.concatenate([[0], np.cumsum(npt[pick])[:-1]])
        q = qc[idx] - np.repeat(q_first[pick], sizes[pick]) + np.repeat(off, sizes[pick])
        draws[b] = compute(idx, rep, q)
    return dict(est=est, draws=draws, counts=counts)


# --------------------------------------------------------------------------
# verdict
# --------------------------------------------------------------------------
def _get(est_tab: pd.DataFrame, feature, state, level, col="r_adj"):
    m = ((est_tab["feature"] == feature) & (est_tab["state"] == state) & (est_tab["level"] == level))
    v = est_tab.loc[m, col]
    return float(v.iloc[0]) if len(v) else np.nan


def select_top2(est_tab: pd.DataFrame) -> List[str]:
    """The two features with the largest |moment-corrected between-person r|
    before B14 (NaN excluded)."""
    rp = {f: abs(_get(est_tab, f, "before_B14", "person")) for f in FEATURES}
    rp = {f: v for f, v in rp.items() if np.isfinite(v)}
    return sorted(rp, key=lambda f: -rp[f])[:2]


def q4_verdict(est_tab: pd.DataFrame, features: Optional[Sequence[str]] = None) -> dict:
    """Section 7, Q4, on a long table of point estimates with columns feature,
    state, level, r_adj (moment-corrected).  Returns verdict, the selected
    features and a list of criterion checks (feature, criterion, value, met)."""
    feats = list(features) if features is not None else select_top2(est_tab)
    checks = []
    held_f, wrong_f = [], []
    for f in feats:
        rp = _get(est_tab, f, "before_B14", "person")
        rt = _get(est_tab, f, "before_B14", "term")
        rw = _get(est_tab, f, "before_B14", "week")
        rt_m = _get(est_tab, f, "before_B14_matched", "term")
        rt_a = _get(est_tab, f, "after_B14", "term")
        ap, at, aw, atm, ata = map(abs, (rp, rt, rw, rt_m, rt_a))
        fin = np.isfinite
        c1 = bool(fin(ap) and BETWEEN_RANGE[0] <= ap <= BETWEEN_RANGE[1])
        c2 = bool(fin(ap) and fin(at) and at < ap)
        c3 = bool(fin(aw) and aw < WEEK_MAX)
        c4 = bool(fin(atm) and fin(ata) and atm > 0 and ata <= FALL_MIN * atm)
        w = bool(fin(aw) and fin(at) and aw >= at)
        fall = 1 - ata / atm if fin(atm) and fin(ata) and atm > 0 else np.nan
        checks += [
            dict(feature=f, criterion="between-person |r| in 0.10-0.30", value=ap, met=c1),
            dict(feature=f, criterion="term-level |r| smaller than between-person |r|", value=at, met=c2),
            dict(feature=f, criterion="week-level |r| under 0.05", value=aw, met=c3),
            dict(feature=f, criterion="term-level |r| falls by at least half after B14 (matched rows)",
                 value=fall, met=c4),
            dict(feature=f, criterion="WRONG condition: week-level |r| >= term-level |r|", value=aw - at, met=w),
        ]
        held_f.append(c1 and c2 and c3 and c4)
        wrong_f.append(w)
    held = len(feats) == 2 and all(held_f)
    wrong = len(feats) == 2 and all(wrong_f)
    if wrong:
        verdict = "failed"
    elif held:
        verdict = "held"
    else:
        verdict = "undetermined"
    return dict(verdict=verdict, features=feats, checks=checks, held_conditions=held,
                wrong_conditions=wrong, conflict=bool(held and wrong))


# --------------------------------------------------------------------------
# variants and the whole module
# --------------------------------------------------------------------------
def _long_rows(variant: str, feature: str, res: dict) -> List[dict]:
    est, draws, counts = res["est"], res["draws"], res["counts"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo = np.nanquantile(draws, 0.025, axis=0)
        hi = np.nanquantile(draws, 0.975, axis=0)
    nvalid = np.sum(np.isfinite(draws), axis=0)
    rows = []
    for k, s in enumerate(STATES):
        for j, lev in enumerate(LEVELS):
            r = dict(variant=variant, feature=feature, state=s, level=lev, **counts[s])
            for c, col in enumerate(_STAT_COLS):
                r[col] = est[k, j, c]
                r[col + "_lo"] = lo[k, j, c]
                r[col + "_hi"] = hi[k, j, c]
            r["n_valid_draws_r_adj"] = int(nvalid[k, j, 5])
            rows.append(r)
    return rows


def _derived_rows(variant: str, feature: str, res: dict) -> List[dict]:
    """Bootstrap intervals for the derived verdict quantities."""
    def q(e, d):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, hi = (float(np.nanquantile(d, 0.025)), float(np.nanquantile(d, 0.975))) if len(d) else (np.nan, np.nan)
        return dict(estimate=float(e), lo=lo, hi=hi, n_valid_draws=int(np.isfinite(d).sum()))
    est, dr = res["est"], res["draws"]
    i_b, i_a, i_m = STATES.index("before_B14"), STATES.index("after_B14"), STATES.index("before_B14_matched")
    R = 5
    out = []
    with np.errstate(invalid="ignore", divide="ignore"):
        fall_e = 1 - abs(est[i_a, 1, R]) / abs(est[i_m, 1, R])
        fall_d = 1 - np.abs(dr[:, i_a, 1, R]) / np.abs(dr[:, i_m, 1, R])
    out.append(dict(quantity="fall in |term-level r_adj| after B14 (1 - after/before, matched rows)", **q(fall_e, fall_d)))
    out.append(dict(quantity="|week r_adj| - |term r_adj| (before B14)",
                    **q(abs(est[i_b, 2, R]) - abs(est[i_b, 1, R]), np.abs(dr[:, i_b, 2, R]) - np.abs(dr[:, i_b, 1, R]))))
    out.append(dict(quantity="|person r_adj| - |term r_adj| (before B14)",
                    **q(abs(est[i_b, 0, R]) - abs(est[i_b, 1, R]), np.abs(dr[:, i_b, 0, R]) - np.abs(dr[:, i_b, 1, R]))))
    for r in out:
        r.update(variant=variant, feature=feature, n_people=res["counts"]["before_B14"]["n_people"])
    return out


def run_variant(t: pd.DataFrame, rows: np.ndarray, variant: str, features: Sequence[str] = FEATURES,
                rank: bool = False, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    long, derived = [], []
    for i, f in enumerate(features):
        res = analyse_feature(t, f, rows, rank=rank, n_boot=n_boot, seed=seed + 101 * i)
        long += _long_rows(variant, f, res)
        derived += _derived_rows(variant, f, res)
    return dict(table=pd.DataFrame(long), derived=pd.DataFrame(derived))


def run_module_d(pw: pd.DataFrame, person_day: pd.DataFrame, completers: Iterable,
                 n_boot: int = N_BOOT, seed: int = SEED, robustness: bool = True) -> dict:
    """Whole module on person-week / person-day inputs.  ``completers`` is the
    B5 set of ids (``module_b.completers``).  Returns aggregate tables only."""
    t = add_calendar_removed(build_table(pw, person_day))
    main = t["main"].to_numpy(bool)
    info = dict(n_boot=int(n_boot), n_people_B4=int(t["uid"].nunique()), n_people_main=int(t.loc[main, "uid"].nunique()),
                late_starters_in_main=int(pw.loc[pw["flag_person_ge52_answered_weeks"].astype(bool)
                                                 & (pw["cohort_fit"] != "fall_window"), "uid"].nunique()))
    runs = {"main": run_variant(t, main, "main", n_boot=n_boot, seed=seed)}
    verdict = q4_verdict(runs["main"]["table"])
    top2 = verdict["features"]
    rob_verdicts = {}
    if robustness:
        comp = set(completers)
        cmask = t["uid"].isin(comp).to_numpy()
        specs = [("rank (Spearman-type)", main, t, True),
                 ("completers (B5)", main & cmask, t, False)]
        for c in sorted(t["cohort"].unique()):
            specs.append((f"cohort {c}", main & (t["cohort"] == c).to_numpy(), t, False))
        ios_pool = (t["platform_group"] == "ios_only").to_numpy()
        t_ios = add_calendar_removed(t.drop(columns=[c for c in t.columns if c.endswith("_cal")]), pool=ios_pool)
        specs.append(("iOS-only people (B14 within iOS)", main & ios_pool, t_ios, False))
        info["n_people_completers_main"] = int(t.loc[main & cmask, "uid"].nunique())
        for name, rows, tt, rk in specs:
            runs[name] = run_variant(tt, rows, name, rank=rk, n_boot=n_boot, seed=seed)
            rob_verdicts[name] = q4_verdict(runs[name]["table"], features=top2)
        # B13 sensitivity: weekly median of log(1 + metres) for distance
        t_med = add_calendar_removed(build_table(pw, person_day, dist_stat="median"))
        name = "distance weekly median (B13)"
        runs[name] = run_variant(t_med, t_med["main"].to_numpy(bool), name, features=["loc_dist_ep_0"],
                                 n_boot=n_boot, seed=seed)
    # structural counts of B14 availability (aggregate)
    for c in ["y"] + list(FEATURES):
        has = main & np.isfinite(t[c].to_numpy(float))
        info[f"rows_main_{c}"] = int(has.sum())
        info[f"rows_main_{c}_with_B14"] = int((has & np.isfinite(t[c + "_cal"].to_numpy(float))).sum())
    return dict(runs=runs, verdict=verdict, robustness_verdicts=rob_verdicts, info=info)


# --------------------------------------------------------------------------
# outputs (aggregate only)
# --------------------------------------------------------------------------
_HEX32 = re.compile(r"\b[0-9a-fA-F]{32}\b")


def _assert_aggregate(df: pd.DataFrame, min_people: int = 10):
    assert "uid" not in df.columns
    txt = df.to_csv(index=False)
    assert not _HEX32.search(txt), "32-hex string in an output table"
    for c in [c for c in df.columns if c.startswith("n_people")]:
        v = pd.to_numeric(df[c], errors="coerce").dropna()
        assert (v >= min_people).all(), f"group with fewer than {min_people} people"


def output_tables(out: dict) -> Dict[str, pd.DataFrame]:
    main = out["runs"]["main"]["table"]
    nb = out["info"].get("n_boot", N_BOOT)
    lv, sh = [], []
    for _, r in main.iterrows():
        for typ, suf in (("descriptive", ""), ("moment_corrected", "_adj")):
            base = dict(feature=r["feature"], feature_label=FEATURE_LABELS[r["feature"]], level=r["level"],
                        calendar_state=r["state"], estimate_type=typ)
            cnt = dict(n_people=r["n_people"], n_person_weeks=r["n_rows"], n_person_terms=r["n_person_terms"],
                       n_boot=nb, status="registered")
            lv.append({**base, "r": r["r" + suf], "r_lo": r["r" + suf + "_lo"], "r_hi": r["r" + suf + "_hi"],
                       "share_feature": r["share_x" + suf], "share_feature_lo": r["share_x" + suf + "_lo"],
                       "share_feature_hi": r["share_x" + suf + "_hi"],
                       "share_phq4": r["share_y" + suf], "share_phq4_lo": r["share_y" + suf + "_lo"],
                       "share_phq4_hi": r["share_y" + suf + "_hi"], **cnt})
            for var, k in (("feature", "x"), ("PHQ-4 total", "y")):
                sh.append({**base, "variable": var, "share": r[f"share_{k}{suf}"],
                           "lo": r[f"share_{k}{suf}_lo"], "hi": r[f"share_{k}{suf}_hi"], **cnt})
    three = pd.DataFrame(lv)
    shares = pd.DataFrame(sh)
    rob = []
    for name, run in out["runs"].items():
        if name == "main":
            continue
        for _, r in run["table"].iterrows():
            for typ, suf in (("descriptive", ""), ("moment_corrected", "_adj")):
                rob.append(dict(run=name, status="registered robustness (section 8)", feature=r["feature"],
                                level=r["level"], calendar_state=r["state"], estimate_type=typ,
                                r=r["r" + suf], r_lo=r["r" + suf + "_lo"], r_hi=r["r" + suf + "_hi"],
                                share_feature=r["share_x" + suf], share_phq4=r["share_y" + suf],
                                n_people=r["n_people"], n_person_weeks=r["n_rows"], n_boot=nb))
    for name, v in out["robustness_verdicts"].items():
        rob.append(dict(run=name, status="registered robustness (section 8)", feature="+".join(v["features"]),
                        level="Q4 rule applied", calendar_state="", estimate_type="moment_corrected",
                        r=np.nan, verdict=v["verdict"],
                        checks="; ".join(f"{c['feature']}: {c['criterion']} = {c['value']:.3f} "
                                         f"({'hit' if c['met'] else 'missed'})" for c in v["checks"])))
    robust = pd.DataFrame(rob)
    derived = pd.concat([r["derived"] for r in out["runs"].values()], ignore_index=True)
    for df in (three, shares, robust, derived):
        _assert_aggregate(df)
    return dict(three_level=three, variance_shares=shares, robustness=robust, derived=derived)


def _esc(s: str) -> str:
    return str(s).replace("|", "\\|")


def _fmt(v, nd=3):
    return "NaN" if not np.isfinite(v) else f"{v:.{nd}f}"


def verdict_markdown(out: dict) -> str:
    v = out["verdict"]
    main = out["runs"]["main"]["table"]
    der = out["runs"]["main"]["derived"]
    info = out["info"]
    L = ["# Q4 verdict (Module D): who, which term, or which week?", "",
         f"**Verdict: {v['verdict'].upper()}** under the registered rule (section 7, Q4).", "",
         f"Analysis set: main set of {info['n_people_main']} people (>= 52 answered weeks, B4), post-commencement "
         "weeks dropped (B20), person-weeks with a PHQ-4 answer and a valid feature week (B12; distance per B13). "
         f"Intervals: {info.get('n_boot', N_BOOT):,}-draw person bootstrap (B17), percentile 95%. Verdict uses moment-corrected correlations.", "",
         "Reading fixed before the real run: the two features with the largest |moment-corrected between-person r| "
         "before B14 removal are the 'strongest'; 'in size' = absolute value; ranges decided on point estimates; "
         "the fall after B14 is measured on the rows with both B14-adjusted values; if held and wrong conditions "
         "both hold, the falsifier wins.", "",
         f"Selected features: {', '.join(FEATURE_LABELS[f] + ' (' + f + ')' for f in v['features'])}.", "",
         "## Criteria (hit / missed)", "", "| Feature | Criterion | Value | Result |", "|---|---|---|---|"]
    for c in v["checks"]:
        L.append(f"| {FEATURE_LABELS[c['feature']]} | {_esc(c['criterion'])} | {_fmt(c['value'])} | "
                 f"{'hit' if c['met'] else 'missed'} |")
    L += ["", f"Held conditions met for both: {v['held_conditions']}. Wrong conditions met for both: "
          f"{v['wrong_conditions']}.", "",
          "## Moment-corrected correlations of the selected features", "",
          "| Feature | State | Level | r_adj | 95% interval | People | Person-weeks |", "|---|---|---|---|---|---|---|"]
    for f in v["features"]:
        for s in STATES:
            for lev in LEVELS:
                r = main[(main.feature == f) & (main.state == s) & (main.level == lev)].iloc[0]
                L.append(f"| {FEATURE_LABELS[f]} | {s} | {lev} | {_fmt(r['r_adj'])} | "
                         f"[{_fmt(r['r_adj_lo'])}, {_fmt(r['r_adj_hi'])}] | {r['n_people']} | {r['n_rows']} |")
    L += ["", "## Derived quantities (main run)", "", "| Feature | Quantity | Estimate | 95% interval | People |",
          "|---|---|---|---|---|"]
    for _, r in der.iterrows():
        if r["feature"] in v["features"]:
            L.append(f"| {FEATURE_LABELS[r['feature']]} | {_esc(r['quantity'])} | {_fmt(r['estimate'])} | "
                     f"[{_fmt(r['lo'])}, {_fmt(r['hi'])}] | {r['n_people']} |")
    L += ["", "## Robustness runs (registered, section 8; same two features)", ""]
    for name, rv in out["robustness_verdicts"].items():
        L.append(f"- {name}: rule gives **{rv['verdict']}**")
    L += ["", "Limit (section 8, item 5): descriptive level correlations carry lower-level covariance; the corrected "
          "values assume exchangeable weeks within a term, so the PHQ-4's week-to-week autocorrelation leaves some "
          "under-correction. PHQ-4 is an integer score with a floor.", ""]
    return "\n".join(L)


# --------------------------------------------------------------------------
# simulated inputs (tests and recovery checks; NO real data)
# --------------------------------------------------------------------------
def simulate_inputs(seed: int = 0, n_people: int = 120, n_weeks: int = 110, term_len: int = 11,
                    r_levels=(0.2, 0.0, 0.0), sd_x=(1.0, 0.5, 1.0), sd_y=(1.0, 0.6, 1.0),
                    cal_sd=(0.8, 0.8), cal_r: float = 0.8, cal_week_sd: float = 0.0,
                    p_answer: float = 0.8, p_sensing: float = 0.9):
    """Simulated person_week and person_day frames with the columns Module D reads.

    Latent model for each of the six features (x) and the PHQ-4 (y):
        v = calendar(cohort, term) [+ calendar(cohort, week)] + P_i + T_it + W_itw
    with corr(P_x, P_y), corr(T_x, T_y), corr(W_x, W_y) = r_levels, and the
    term-level calendar shifts of x and y correlated cal_r (sd cal_sd).  The
    calendar is shared by everyone in a cohort, so B14 removes it.  Ids are
    random 32-hex strings (to exercise the leak checks).  Distance comes from
    a daily table (exp of the latent weekly value, so the B13 log returns it
    up to daily noise); one day per person above 40,075 km is planted.
    """
    rng = np.random.default_rng(seed)
    uids = np.array(["".join(rng.choice(list("0123456789abcdef"), 32)) for _ in range(n_people)])
    cohort = np.where(np.arange(n_people) < n_people // 2, 2017, 2018)
    n_terms = int(np.ceil(n_weeks / term_len))
    week0 = pd.Timestamp("2017-09-04")
    rp, rt, rw = r_levels

    def pair(shape, rho, sx, sy):
        a = rng.standard_normal(shape)
        b = rho * a + np.sqrt(1 - rho ** 2) * rng.standard_normal(shape)
        return a * sx, b * sy

    term_of_week = np.arange(n_weeks) // term_len
    # calendar per cohort x term (and optional per week), correlated between x and y
    cal_x, cal_y = pair((2, n_terms), cal_r, cal_sd[0], cal_sd[1])
    calw_x, calw_y = pair((2, n_weeks), cal_r, cal_week_sd, cal_week_sd)
    # centre the shared calendar within cohort (no cohort offset in the person means)
    cal_x -= cal_x[:, term_of_week].mean(axis=1, keepdims=True)
    cal_y -= cal_y[:, term_of_week].mean(axis=1, keepdims=True)
    ci = (cohort == 2018).astype(int)
    px, py = pair((n_people, 1), rp, sd_x[0], sd_y[0])
    tx, ty = pair((n_people, n_terms), rt, sd_x[1], sd_y[1])
    wx, wy = pair((n_people, n_weeks), rw, sd_x[2], sd_y[2])
    X = cal_x[ci][:, term_of_week] + calw_x[ci] + px + tx[:, term_of_week] + wx
    Yl = cal_y[ci][:, term_of_week] + calw_y[ci] + py + ty[:, term_of_week] + wy
    i, w = np.meshgrid(np.arange(n_people), np.arange(n_weeks), indexing="ij")
    i, w = i.ravel(), w.ravel()
    ws = week0 + pd.to_timedelta(w * 7, unit="D")
    ans = rng.random(len(i)) < p_answer
    sens = rng.random(len(i)) < p_sensing
    y = np.where(ans, Yl.ravel(), np.nan)
    pw = pd.DataFrame({"uid": uids[i], "week_start": ws, "cohort": cohort[i],
                       "cohort_fit": "fall_window", "term": np.array([f"T{k:02d}" for k in range(n_terms)])[term_of_week[w]],
                       "platform_group": np.where(i % 7 == 0, "android_only", "ios_only"),
                       "post_commencement": w >= n_weeks - 2,
                       Y: y, "flag_week_ge4_sensing_days": sens})
    pw["flag_person_ge52_answered_weeks"] = pw.groupby("uid")[Y].transform("count") >= min(52, n_weeks // 2)
    xv = X.ravel()
    for k, f in enumerate(FEATURES):
        if f == "loc_dist_ep_0":
            continue
        pw[f + "_mean"] = np.where(sens, xv + 0.0 * k, np.nan)
    pw["n_days_loc_visit_num_ep_0"] = np.where(sens, 7, 2).astype("int8")
    # daily distance: 7 days per sensing week; exp(latent + small noise) metres
    day_rows = np.repeat(np.arange(len(i)), 7)
    noise = 0.05 * rng.standard_normal(len(day_rows))
    dist = np.exp(xv[day_rows] + 8.0 + noise)
    dist[~sens[day_rows]] = np.nan
    pday = pd.DataFrame({"uid": uids[i][day_rows], "week_start": ws[day_rows] if isinstance(ws, np.ndarray)
                         else np.asarray(ws)[day_rows], "loc_dist_ep_0": dist})
    first_day_of_person = np.searchsorted(day_rows, np.arange(n_people) * n_weeks)
    pday.loc[first_day_of_person, "loc_dist_ep_0"] = 5e10        # > 40,075 km -> missing under B13
    return pw, pday


RECOVERY_WORLDS = {
    "plan world, weak calendar": dict(r_levels=(0.25, 0.0, 0.0), cal_sd=(0.25, 0.25), cal_r=0.5),
    "plan world, strong calendar": dict(r_levels=(0.2, 0.0, 0.0), cal_sd=(0.8, 0.8), cal_r=0.8),
    "week-level link, no calendar": dict(r_levels=(0.2, 0.05, 0.2), cal_sd=(0.0, 0.0)),
    "personal term link, no calendar": dict(r_levels=(0.2, 0.3, 0.0), cal_sd=(0.0, 0.0)),
    "null world": dict(r_levels=(0.0, 0.0, 0.0), cal_sd=(0.0, 0.0)),
}


def recovery_study(n_rep: int = 40, n_people: int = 178, n_weeks: int = 200, n_cov: int = 20,
                   n_boot_cov: int = 200, seed0: int = 5000) -> Dict[str, pd.DataFrame]:
    """Simulation only.  For each world in RECOVERY_WORLDS: mean and SD over
    replicates of the descriptive and corrected r at each level and calendar
    state (two features with the same latent link), the share of verdicts
    the registered rule returns, and percentile-interval coverage of the
    latent r after B14 (``n_cov`` replicates with ``n_boot_cov`` draws)."""
    est_rows, ver_rows, cov_rows = [], [], []
    for wi, (wname, kw) in enumerate(RECOVERY_WORLDS.items()):
        E, V = [], []
        for rep in range(n_rep):
            pw, pday = simulate_inputs(seed=seed0 + 1000 * wi + rep, n_people=n_people, n_weeks=n_weeks, **kw)
            t = add_calendar_removed(build_table(pw, pday))
            rows = t["main"].to_numpy(bool)
            long = []
            for k, f in enumerate(FEATURES[:2]):
                nb = n_boot_cov if (k == 0 and rep < n_cov) else 0
                res = analyse_feature(t, f, rows, n_boot=nb, seed=rep)
                long += _long_rows(wname, f, res)
                if k == 0:
                    E.append(res["est"])
                    if nb:
                        lo = np.nanquantile(res["draws"], 0.025, axis=0)
                        hi = np.nanquantile(res["draws"], 0.975, axis=0)
                        for j, lev in enumerate(LEVELS):
                            cov_rows.append(dict(world=wname, level=lev, state="after_B14",
                                                 covered=bool(lo[1, j, 5] <= kw["r_levels"][j] <= hi[1, j, 5])))
            V.append(q4_verdict(pd.DataFrame(long), features=FEATURES[:2])["verdict"])
        E = np.array(E)
        for k, st in enumerate(STATES[:2]):
            for j, lev in enumerate(LEVELS):
                for c, typ in ((2, "descriptive"), (5, "moment_corrected")):
                    est_rows.append(dict(world=wname, latent_r=kw["r_levels"][j], state=st, level=lev,
                                         estimate_type=typ, mean=float(np.nanmean(E[:, k, j, c])),
                                         sd=float(np.nanstd(E[:, k, j, c], ddof=1)), n_rep=n_rep,
                                         n_people_per_rep=n_people))
        vc = pd.Series(V).value_counts()
        for v in ("held", "failed", "undetermined"):
            ver_rows.append(dict(world=wname, verdict=v, share=float(vc.get(v, 0)) / n_rep, n_rep=n_rep))
    cov = pd.DataFrame(cov_rows).groupby(["world", "level", "state"], as_index=False)["covered"].mean()
    cov["n_rep"] = n_cov
    cov["n_boot"] = n_boot_cov
    return dict(estimates=pd.DataFrame(est_rows), verdicts=pd.DataFrame(ver_rows), coverage=cov)


# --------------------------------------------------------------------------
# command line: the single real run
# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Module D real run (aggregate outputs only)")
    ap.add_argument("--data", required=True, type=Path, help="data/derived folder")
    ap.add_argument("--out", required=True, type=Path, help="output folder (aggregates only)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    from . import module_b
    start = pd.Timestamp.now(tz="UTC")
    pw = pd.read_parquet(a.data / "person_week.parquet", columns=PW_COLUMNS)
    pday = pd.read_parquet(a.data / "person_day.parquet", columns=PD_COLUMNS)
    comp = module_b.completers(pw)
    out = run_module_d(pw, pday, comp, n_boot=a.n_boot)
    del pw, pday
    tabs = output_tables(out)
    a.out.mkdir(parents=True, exist_ok=True)
    tabs["three_level"].to_csv(a.out / "three_level.csv", index=False)
    tabs["variance_shares"].to_csv(a.out / "variance_shares.csv", index=False)
    tabs["robustness"].to_csv(a.out / "robustness.csv", index=False)
    tabs["derived"].to_csv(a.out / "derived_quantities.csv", index=False)
    (a.out / "q4_verdict.md").write_text(verdict_markdown(out))
    end = pd.Timestamp.now(tz="UTC")
    src = Path(__file__).read_bytes()
    info = pd.DataFrame([dict(key=k, value=v) for k, v in out["info"].items()]
                        + [dict(key="run_start_utc", value=str(start)), dict(key="run_end_utc", value=str(end)),
                           dict(key="module_d_sha256", value=hashlib.sha256(src).hexdigest()),
                           ])
    info.to_csv(a.out / "run_info.csv", index=False)
    print("verdict:", out["verdict"]["verdict"], "features:", out["verdict"]["features"])


if __name__ == "__main__":
    main()
