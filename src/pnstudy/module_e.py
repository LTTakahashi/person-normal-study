"""Module E (Q5): when the context moves, does a deviation keep its meaning?

Pre-registration https://osf.io/r346m, sections 3 (Q5), 4.2 (B4, B9-B17,
B20), 4.3 (six features), 6 (Module E), 7 (Q5 verdict) and 8 (robustness runs,
limit 7).  Operational details the registration leaves open are fixed here and
documented in docs/moduleE/methods.md; they were fixed on simulated data before
the single real-data run.

Test 1  two-SD alarm (B15) set on each person's winter-2020 term weeks that lie
        in the pre-remote period (B9), applied to their spring-2020 term weeks
        (B10 term assignment), against the reliable change index (B16).
Test 2  within-person slope of the PHQ-4's departure from the person's term mean
        on the feature's departure from the person's term mean, fitted
        separately in the three periods of B9 (pooled OLS through the origin
        on person-term-demeaned values), person bootstrap with joint draws.
Test 3  the same slope in term weeks (in_term + exam) against break weeks, and
        in on-campus against away weeks (B11; unknown status excluded).

Every function that sees person-level rows keeps them in memory and returns
aggregate tables only (counts, shares, slopes, intervals, number of people).
No uid value is ever placed in a returned table.

Contents
--------
distance_weekly         B13 distance: cap, log(1 + metres), weekly mean/median
prepare                 person-week table -> analysis frame (B4/B12/B13/B20)
analysis_people         uids of a run's analysis set (kept in memory only)
alarm_people            Test 1 alarm per person (person-level, in memory)
rise_people             Test 1 reliable rise per person (person-level, memory)
between_person_sd       B16 SD: pooled SD of pre-remote first-of-week answers
floor_analytic          per-week no-change alarm rate (t distribution)
simulate_alarm_floor    no-change floor for this design (per week / person)
simulate_alarm_floor_matched  floor matched to the evaluable people's counts
simulate_rise_floor     no-change reliable-rise rate in the measurement model
departures              person-term-demeaned PHQ-4 and feature values
person_sums             per-person cross-products by group (in memory)
weight_matrix           2,000 x n person-resampling weights (B17)
test1, test2, test3     aggregate tables
q5_verdict              section 7 rule
run_module_e            the whole registered analysis on given frames
simulate_tables         simulated person_week / person_day for testing
make_figure             aggregate figure
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from . import rci as rcimod
from .decompose import remove_shared_calendar

# --------------------------------------------------------------------------
# fixed settings (decided before the real run; see docs/moduleE/methods.md)
# --------------------------------------------------------------------------
FEATURES = ("sleep_duration", "unlock_duration_ep_0", "unlock_num_ep_0",
            "act_still_ep_0", "loc_dist_ep_0", "loc_visit_num_ep_0")       # 4.3
LABELS = {"sleep_duration": "Sleep duration", "unlock_duration_ep_0": "Phone-unlock time",
          "unlock_num_ep_0": "Number of unlocks", "act_still_ep_0": "Sedentary time",
          "loc_dist_ep_0": "Distance travelled", "loc_visit_num_ep_0": "Locations visited"}
PLACE = ("act_still_ep_0", "loc_dist_ep_0", "loc_visit_num_ep_0")         # 4.3
MIN_DAYS = 4                                   # B12
DIST_MAX_M = 40_075_000.0                      # B13: 40,075 km
R_ONE_WEEK = 0.7758127774047915                # B16: Module B gap-1 Pearson, 178 people
RCI_CRIT = 1.96                                # B16
N_SD = 2.0                                     # B15
MIN_BASE_WEEKS = 4                             # B15
BASE_TERM, BASE_PERIOD, TARGET_TERM = "2020W", "pre_remote", "2020S"
PERIODS = ("pre_remote", "remote", "post_return")                          # B9
PHASE_GROUP = {"in_term": "term", "exam": "term", "break": "break"}       # Test 3
N_BOOT = 2000                                  # B17
SEED = 20261122
ALARM_SHARE_MIN, RISE_SHARE_MAX = 0.60, 0.25   # section 7, Q5
RATIO_MIN, N_FEATURES_RULE = 2.0, 4            # section 7, Q5
B14_MIN_OTHERS = 20                            # B14 (exploratory run only)
MIN_GROUP = 10                                 # no table cell rests on < 10 people
COMMENCEMENT = {2017: pd.Timestamp("2021-06-13"), 2018: pd.Timestamp("2022-06-12")}

PW_COLUMNS = ["uid", "week_start", "cohort", "term", "term_phase", "period", "on_campus",
              "post_commencement", "flag_person_ge52_answered_weeks",
              "flag_week_ge4_sensing_days", "phq4_total_first",
              "n_days_loc_dist_ep_0", "n_days_loc_visit_num_ep_0"] + \
             [f + "_mean" for f in FEATURES if f != "loc_dist_ep_0"]
PD_COLUMNS = ["uid", "week_start", "loc_dist_ep_0"]


# --------------------------------------------------------------------------
# data preparation
# --------------------------------------------------------------------------
def distance_weekly(person_day: pd.DataFrame) -> pd.DataFrame:
    """B13: days above 40,075 km (or negative) set to missing; weekly mean and
    median of log(1 + metres) and the number of days with a value."""
    v = person_day["loc_dist_ep_0"].astype(float)
    v = v.where((v >= 0) & (v <= DIST_MAX_M))
    lv = np.log1p(v)
    g = lv.groupby([person_day["uid"], person_day["week_start"]])
    out = pd.DataFrame({"dist_log_mean": g.mean(), "dist_log_median": g.median(),
                        "n_days_dist_b13": g.count()})
    out.index.names = ["uid", "week_start"]
    return out.reset_index()


def prepare(pw: pd.DataFrame, dist_w: pd.DataFrame, main_only: bool = True,
            people: Optional[Iterable] = None, dist_stat: str = "mean",
            shared_calendar: bool = False) -> pd.DataFrame:
    """Person-week table -> analysis frame.

    Rows: weeks before commencement (B20) of people in the analysis set (B4:
    people with a PHQ-4 answer; ``main_only`` keeps the 178 with >= 52
    answered weeks).  Columns: uid, week_start, cohort, term, term_phase,
    period, on_campus (float, NaN = unknown), y (first-of-week PHQ-4 total,
    B2/B3) and one column per feature holding the weekly value where the week
    is valid (B12: >= 4 sensing days; distance and locations also >= 4 days
    with that feature), NaN otherwise.  Distance is the B13 weekly mean (or
    median, ``dist_stat='median'``) of log(1 + metres).

    ``shared_calendar=True`` subtracts the B14 leave-one-out cohort-week mean
    (>= 20 others) from y and every feature (EXPLORATORY in Module E).
    """
    d = pw[~pw["post_commencement"].astype(bool)]
    has_answer = d.groupby("uid")["phq4_total_first"].transform(lambda s: s.notna().any())
    d = d[has_answer.astype(bool)]
    if main_only:
        d = d[d["flag_person_ge52_answered_weeks"].astype(bool)]
    if people is not None:
        d = d[d["uid"].isin(set(people))]
    d = d.merge(dist_w, on=["uid", "week_start"], how="left")
    ok = d["flag_week_ge4_sensing_days"].astype(bool).to_numpy()
    oc = d["on_campus"]
    out = pd.DataFrame({
        "uid": d["uid"].to_numpy(), "week_start": pd.to_datetime(d["week_start"]).to_numpy(),
        "cohort": d["cohort"].to_numpy(), "term": d["term"].to_numpy(),
        "term_phase": d["term_phase"].to_numpy(), "period": d["period"].to_numpy(),
        "on_campus": pd.to_numeric(oc, errors="coerce").astype(float).to_numpy(),
        "y": d["phq4_total_first"].astype(float).to_numpy()})
    for f in FEATURES:
        if f == "loc_dist_ep_0":
            col = "dist_log_mean" if dist_stat == "mean" else "dist_log_median"
            x = d[col].astype(float).to_numpy()
            valid = ok & (d["n_days_dist_b13"].fillna(0).to_numpy() >= MIN_DAYS)
        elif f == "loc_visit_num_ep_0":
            x = d[f + "_mean"].astype(float).to_numpy()
            valid = ok & (d["n_days_loc_visit_num_ep_0"].fillna(0).to_numpy() >= MIN_DAYS)
        else:
            x = d[f + "_mean"].astype(float).to_numpy()
            valid = ok
        out[f] = np.where(valid, x, np.nan)
    if shared_calendar:
        adj = remove_shared_calendar(out, ["y", *FEATURES], uid="uid", week="week_start",
                                     cohort="cohort", min_others=B14_MIN_OTHERS)
        for c in ["y", *FEATURES]:
            out[c] = adj[c].to_numpy()
    return out.reset_index(drop=True)


def analysis_people(long: pd.DataFrame) -> np.ndarray:
    """Sorted uids of the run (in memory only; never written)."""
    return np.sort(long["uid"].unique())


# --------------------------------------------------------------------------
# Test 1: alarm and reliable rise (person-level, in memory)
# --------------------------------------------------------------------------
def alarm_people(long: pd.DataFrame, feature: str, base_term: str = BASE_TERM,
                 base_period: Optional[str] = BASE_PERIOD, target_term: str = TARGET_TERM,
                 n_sd: float = N_SD, min_weeks: int = MIN_BASE_WEEKS) -> pd.DataFrame:
    """Per-person alarm for one feature, indexed by uid (person-level; keep in
    memory).  Baseline = valid weeks of ``base_term`` in ``base_period``
    (>= ``min_weeks``); target = valid weeks of ``target_term``.  Uses
    :func:`pnstudy.rci.two_sd_alarm` with a fixed baseline term.  Columns:
    flag, flag_high, flag_low, n_target, n_flag_weeks, n_base."""
    b = long[(long["term"] == base_term)]
    if base_period is not None:
        b = b[b["period"] == base_period]
    t = long[long["term"] == target_term]
    d = pd.concat([b[["uid", "week_start", feature]].assign(t=0),
                   t[["uid", "week_start", feature]].assign(t=1)], ignore_index=True)
    d = d.rename(columns={feature: "value"})
    a = rcimod.two_sd_alarm(d, value="value", uid="uid", week="week_start", term="t",
                            n_sd=n_sd, min_weeks=min_weeks, baseline_term=0)
    if a.empty:
        return pd.DataFrame(columns=["flag", "flag_high", "flag_low", "n_target",
                                     "n_flag_weeks", "n_base"])
    per = a.groupby("uid").agg(flag=("alarm", "any"), flag_high=("alarm_high", "any"),
                               flag_low=("alarm_low", "any"), n_target=("alarm", "size"),
                               n_flag_weeks=("alarm", "sum"), n_base=("base_n", "first"))
    return per


def between_person_sd(long: pd.DataFrame) -> float:
    """B16 SD: SD (ddof=1) of all pre-remote first-of-week answers of the run's
    people, pooled over people and weeks (the scale on which the Module B
    pooled retest r is defined)."""
    v = long.loc[long["period"] == "pre_remote", "y"].dropna()
    return float(v.std(ddof=1))


def rise_people(long: pd.DataFrame, sd: float, r: float = R_ONE_WEEK,
                base_term: str = BASE_TERM, base_period: Optional[str] = None,
                target_term: str = TARGET_TERM, crit: float = RCI_CRIT) -> pd.DataFrame:
    """Per-person reliable rise, indexed by uid (person-level; keep in memory).
    y1 = the last first-of-week answer in ``base_term`` (optionally only in
    ``base_period``); y2 = every first-of-week answer in ``target_term``.
    Columns: rise (any RCI > crit), fall (any RCI < -crit), max_rci, n_target."""
    y = long[long["y"].notna()]
    b = y[y["term"] == base_term]
    if base_period is not None:
        b = b[b["period"] == base_period]
    y1 = b.sort_values(["uid", "week_start"]).groupby("uid")["y"].last().rename("y1")
    s = y[y["term"] == target_term][["uid", "y"]].merge(y1, left_on="uid", right_index=True)
    if s.empty:
        return pd.DataFrame(columns=["rise", "fall", "max_rci", "n_target"])
    s["z"] = rcimod.rci(s["y1"].to_numpy(), s["y"].to_numpy(), sd, r)
    per = s.groupby("uid").agg(max_rci=("z", "max"), min_rci=("z", "min"), n_target=("z", "size"))
    per["rise"] = per["max_rci"] > crit
    per["fall"] = per["min_rci"] < -crit
    return per[["rise", "fall", "max_rci", "n_target"]]


# --------------------------------------------------------------------------
# no-change floors (simulated data only)
# --------------------------------------------------------------------------
def floor_analytic(n_base: int, n_sd: float = N_SD) -> float:
    """Per-week probability that an iid normal week lies more than n_sd sample
    SDs (ddof=1, n_base baseline weeks) from the baseline mean:
    P(|t_{n-1}| > n_sd / sqrt(1 + 1/n))."""
    t = n_sd / np.sqrt(1.0 + 1.0 / n_base)
    return float(2.0 * stats.t.sf(t, n_base - 1))


def _ar1_correlated(rng, shape_pf, n_weeks, rho, phi):
    """(P, F, n_weeks) stationary AR(1) series with unit variance, features
    correlated rho within a week (common innovation factor)."""
    P, F = shape_pf
    z0 = rng.standard_normal((P, 1, n_weeks))
    zk = rng.standard_normal((P, F, n_weeks))
    e = np.sqrt(rho) * z0 + np.sqrt(1.0 - rho) * zk
    if phi == 0:
        return e
    x = np.empty_like(e)
    x[..., 0] = e[..., 0]
    s = np.sqrt(1.0 - phi * phi)
    for w in range(1, n_weeks):
        x[..., w] = phi * x[..., w - 1] + s * e[..., w]
    return x


def _alarm_from_series(x, base_mask, target_mask, n_sd):
    nb = base_mask.sum(-1)
    xb = np.where(base_mask, x, np.nan)
    with np.errstate(all="ignore"):
        m = np.nanmean(xb, -1, keepdims=True)
        sd = np.nanstd(xb, -1, ddof=1, keepdims=True)
        z = np.abs(x - m) / sd
    flag_w = (z > n_sd) & target_mask
    evaluable = (nb >= MIN_BASE_WEEKS) & (target_mask.sum(-1) >= 1)
    return flag_w, evaluable


def simulate_alarm_floor(n_base: int, n_target: int = 12, gap: int = 2, n_features: int = 3,
                         rho: float = 0.0, phi: float = 0.0, n_people: int = 20000,
                         n_sd: float = N_SD, seed: int = SEED) -> Dict[str, float]:
    """No-change floor for the Test 1 design: every person has ``n_base``
    baseline weeks, ``gap`` unused weeks and ``n_target`` target weeks of a
    stationary unit-variance AR(1) series per feature (no change at all).
    Returns the per-week alarm rate, the share of people flagged on one
    feature, and the share flagged on at least one of ``n_features``."""
    rng = np.random.default_rng(seed)
    W = n_base + gap + n_target
    x = _ar1_correlated(rng, (n_people, n_features), W, rho, phi)
    wk = np.arange(W)
    bm = np.broadcast_to(wk < n_base, x.shape)
    tm = np.broadcast_to(wk >= n_base + gap, x.shape)
    fw, _ = _alarm_from_series(x, bm, tm, n_sd)
    per = fw.any(-1)
    return dict(week_rate=float(fw.sum() / tm.sum()), person_rate_one=float(per[:, 0].mean()),
                person_rate_any=float(per.any(-1).mean()))


def simulate_alarm_floor_matched(n_base: np.ndarray, n_target: np.ndarray, rho: float = 0.0,
                                 phi: float = 0.0, n_reps: int = 200, base_len: int = 10,
                                 gap: int = 2, target_len: int = 12, n_sd: float = N_SD,
                                 seed: int = SEED) -> Dict[str, float]:
    """No-change floor matched to a set of people: ``n_base`` and ``n_target``
    are (P, F) integer arrays of valid baseline / target weeks per person and
    feature (0 where the feature is not evaluable).  Valid weeks are placed at
    random positions within the 10 baseline and 12 target weeks.  Returns the
    mean over replicates of the per-week rate and of the share of evaluable
    people flagged on at least one evaluable feature (aggregates only)."""
    rng = np.random.default_rng(seed)
    n_base = np.asarray(n_base, int)
    n_target = np.asarray(n_target, int)
    P, F = n_base.shape
    W = base_len + gap + target_len
    any_rates, week_rates = [], []
    for _ in range(n_reps):
        x = _ar1_correlated(rng, (P, F), W, rho, phi)
        rb = np.argsort(np.argsort(rng.random((P, F, base_len)), -1), -1)
        rt = np.argsort(np.argsort(rng.random((P, F, target_len)), -1), -1)
        bm = np.zeros((P, F, W), bool)
        tm = np.zeros((P, F, W), bool)
        bm[..., :base_len] = rb < n_base[..., None]
        tm[..., base_len + gap:] = rt < n_target[..., None]
        fw, ev = _alarm_from_series(x, bm, tm, n_sd)
        flag = fw.any(-1) & ev
        person_ev = ev.any(-1)
        if person_ev.sum() == 0:
            continue
        any_rates.append(flag.any(-1)[person_ev].mean())
        week_rates.append(fw[ev].sum() / max(tm[ev].sum(), 1))
    return dict(person_rate_any=float(np.mean(any_rates)),
                person_rate_any_p2_5=float(np.quantile(any_rates, 0.025)),
                person_rate_any_p97_5=float(np.quantile(any_rates, 0.975)),
                week_rate=float(np.mean(week_rates)), n_people=int((n_base.max(1) > 0).sum()),
                n_reps=int(n_reps))


def simulate_rise_floor(world, n_target: int = 12, first_gap: int = 1, n_people: int = 20000,
                        r: float = R_ONE_WEEK, integer: bool = False,
                        seed: int = SEED) -> Dict[str, float]:
    """No-change reliable-rise rate in the section-5 measurement model (a
    :class:`pnstudy.sim.World`, no calendar change): y1 at week 0, y2 at weeks
    first_gap .. first_gap + n_target - 1; SD = the marginal SD of the scores;
    a person counts if any RCI > 1.96.  ``integer`` maps scores through the
    floored PHQ-4 transform of :mod:`pnstudy.sim`."""
    from .sim import simulate_panel, PHQ4Transform
    rng = np.random.default_rng(seed)
    W = first_gap + n_target
    y = simulate_panel(world, n_people, W, rng) / np.sqrt(world.total)
    if integer:
        y = PHQ4Transform.from_shares()(y)
    sd = float(y.std(ddof=1))
    z = rcimod.rci(y[:, [0]], y[:, first_gap:], sd, r)
    return dict(person_rate_rise=float((z > RCI_CRIT).any(1).mean()),
                answer_rate_rise=float((z > RCI_CRIT).mean()))


# --------------------------------------------------------------------------
# bootstrap helpers
# --------------------------------------------------------------------------
def weight_matrix(n_people: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """(n_boot, n_people) multinomial counts: each row is one draw of n_people
    people with replacement (B17: people, never weeks)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_people, np.full(n_people, 1.0 / n_people), size=n_boot).astype(float)


def _ci(draws):
    with np.errstate(all="ignore"):
        return float(np.nanquantile(draws, 0.025)), float(np.nanquantile(draws, 0.975))


def _share(num: np.ndarray, den: np.ndarray, W: np.ndarray) -> Dict[str, float]:
    """Share sum(num)/sum(den) over people with joint bootstrap draws."""
    n = int(den.sum())
    est = float(num.sum() / den.sum()) if n else np.nan
    with np.errstate(all="ignore"):
        dr = (W @ num) / (W @ den)
    lo, hi = _ci(dr) if n else (np.nan, np.nan)
    return dict(estimate=est, lo=lo, hi=hi, n_people=n, n_flagged=int(num.sum()))


def _align(per: pd.DataFrame, people: np.ndarray, col: str) -> np.ndarray:
    if per.empty:
        return np.zeros(len(people))
    return per[col].reindex(people).fillna(0).astype(float).to_numpy()


# --------------------------------------------------------------------------
# Test 1 table
# --------------------------------------------------------------------------
def test1(long: pd.DataFrame, W: np.ndarray, r: float = R_ONE_WEEK, run: str = "main",
          status: str = "registered", y1_period: Optional[str] = None) -> Dict[str, object]:
    """Aggregate Test 1 rows.  Primary set ("common"): people evaluable for the
    alarm (>= 4 baseline weeks and >= 1 spring week on the feature or, for
    the place summary, on at least one place feature) AND for the reliable
    rise (a winter-2020 answer and >= 1 spring-2020 answer).  Own-set shares
    (each measure on everyone evaluable for it) are reported beside them.
    Returns dict(rows=DataFrame, matched=(n_base, n_target) arrays for the
    place features of the common set, sd=SD used)."""
    people = analysis_people(long)
    sd = between_person_sd(long)
    rise = rise_people(long, sd, r, base_period=y1_period)
    rise_ev = np.isin(people, rise.index).astype(float)
    rise_fl = _align(rise, people, "rise")
    fall_fl = _align(rise, people, "fall")
    rows = []

    def add(quantity, feature, sset, d, note=""):
        rows.append(dict(run=run, quantity=quantity, feature=feature, set=sset, **d,
                         status=status, note=note))

    alarm = {f: alarm_people(long, f) for f in FEATURES}
    ev = {f: np.isin(people, alarm[f].index).astype(float) for f in FEATURES}
    fl = {f: _align(alarm[f], people, "flag") for f in FEATURES}
    place_ev = np.clip(sum(ev[f] for f in PLACE), 0, 1)
    place_all3 = np.prod([ev[f] for f in PLACE], axis=0)
    place_fl = np.clip(sum(fl[f] * ev[f] for f in PLACE), 0, 1)
    common = place_ev * rise_ev

    add("share flagged on >= 1 place-and-movement feature", "place (any of 3)", "common",
        _share(place_fl * common, common, W))
    add("share with a reliable rise (any spring RCI > 1.96)", "PHQ-4", "common",
        _share(rise_fl * common, common, W))
    add("share with a reliable fall (any spring RCI < -1.96)", "PHQ-4", "common",
        _share(fall_fl * common, common, W), "descriptive companion to the rise")
    c3 = place_all3 * rise_ev
    add("share flagged on >= 1 place-and-movement feature", "place (any of 3)",
        "common, evaluable on all 3 place features", _share(place_fl * c3, c3, W))
    add("share flagged on >= 1 place-and-movement feature", "place (any of 3)", "own",
        _share(place_fl, place_ev, W))
    add("share with a reliable rise (any spring RCI > 1.96)", "PHQ-4", "own",
        _share(rise_fl, rise_ev, W))
    for f in FEATURES:
        cf = ev[f] * rise_ev
        add("share flagged (any spring week > 2 SD)", f, "common", _share(fl[f] * cf, cf, W))
        hi = _align(alarm[f], people, "flag_high")
        lo = _align(alarm[f], people, "flag_low")
        add("share flagged above (+2 SD)", f, "common", _share(hi * cf, cf, W))
        add("share flagged below (-2 SD)", f, "common", _share(lo * cf, cf, W))
        add("share flagged (any spring week > 2 SD)", f, "own", _share(fl[f], ev[f], W))
        nw = _align(alarm[f], people, "n_flag_weeks") * cf
        nt = _align(alarm[f], people, "n_target") * cf
        d = _share(nw, nt, W)
        d["n_people"] = int(cf.sum())
        d["n_flagged"] = int(nw.sum())
        add("share of spring person-weeks flagged", f, "common", d,
            f"{int(nt.sum())} person-weeks; compare with the no-change per-week floor")
    nb = np.stack([_align(alarm[f], people, "n_base") * ev[f] for f in PLACE], 1)
    nt = np.stack([_align(alarm[f], people, "n_target") * ev[f] for f in PLACE], 1)
    keep = common.astype(bool)
    out = pd.DataFrame(rows)
    out.insert(3, "label", out["feature"].map(LABELS).fillna(out["feature"]))
    return dict(rows=out, matched=(nb[keep], nt[keep]), sd=sd,
                n_base_dist=pd.Series(nb[keep][nb[keep] > 0]).value_counts().sort_index())


# --------------------------------------------------------------------------
# Tests 2 and 3: slopes
# --------------------------------------------------------------------------
def departures(long: pd.DataFrame, feature: str) -> pd.DataFrame:
    """Rows with both an answer and a valid feature value; dy and dx are the
    departures from the person's term mean (B10 term, all phases), computed
    over those rows (person-level; keep in memory)."""
    d = long.loc[long["y"].notna() & long[feature].notna() & long["term"].notna(),
                 ["uid", "term", "period", "term_phase", "on_campus", "y", feature]]
    g = d.groupby(["uid", "term"])
    dy = d["y"] - g["y"].transform("mean")
    dx = d[feature] - g[feature].transform("mean")
    return pd.DataFrame({"uid": d["uid"].to_numpy(), "period": d["period"].to_numpy(),
                         "phase_group": d["term_phase"].map(PHASE_GROUP).to_numpy(),
                         "campus": np.where(d["on_campus"] == 1, "on campus",
                                            np.where(d["on_campus"] == 0, "away", None)),
                         "dy": dy.to_numpy(), "dx": dx.to_numpy()})


def person_sums(dep: pd.DataFrame, people: np.ndarray, group_col: str,
                levels: Sequence[str]):
    """Per-person sums of dx*dy and dx^2 within each level (n_people, n_levels)
    plus rows and contributing people per level (person-level arrays stay in
    memory)."""
    sxy = np.zeros((len(people), len(levels)))
    sxx = np.zeros_like(sxy)
    n_rows, n_ppl = [], []
    for j, lev in enumerate(levels):
        s = dep[dep[group_col] == lev]
        agg = pd.DataFrame({"sxy": s["dx"] * s["dy"], "sxx": s["dx"] ** 2, "uid": s["uid"]}) \
            .groupby("uid")[["sxy", "sxx"]].sum().reindex(people).fillna(0.0)
        sxy[:, j] = agg["sxy"].to_numpy()
        sxx[:, j] = agg["sxx"].to_numpy()
        n_rows.append(int(len(s)))
        n_ppl.append(int((sxx[:, j] > 0).sum()))
    return sxy, sxx, np.array(n_rows), np.array(n_ppl)


def slope_table(long: pd.DataFrame, W: np.ndarray, group_col: str, levels: Sequence[str],
                run: str = "main", status: str = "registered", test: str = "Test 2"):
    """Slopes per feature and level, the joint draws, and all pairwise
    differences.  Estimator: pooled OLS through the origin of dy on dx within
    the level, slope = sum(dx*dy) / sum(dx^2); draws reweight people.
    ``slope_per_sd`` multiplies by the SD of dx over all levels of the run
    (a fixed constant per feature, so ratios and interval inclusion of zero
    are unchanged)."""
    people = analysis_people(long)
    srows, drows = [], []
    for f in FEATURES:
        dep = departures(long, f)
        sxy, sxx, n_rows, n_ppl = person_sums(dep, people, group_col, levels)
        sd_dx = float(dep.loc[dep[group_col].isin(levels), "dx"].std(ddof=1))
        with np.errstate(all="ignore"):
            est = sxy.sum(0) / sxx.sum(0)
            dr = (W @ sxy) / (W @ sxx)
        for j, lev in enumerate(levels):
            lo, hi = _ci(dr[:, j])
            small = n_ppl[j] < MIN_GROUP
            srows.append(dict(run=run, test=test, feature=f, label=LABELS[f], level=lev,
                              slope=np.nan if small else est[j],
                              lo=np.nan if small else lo, hi=np.nan if small else hi,
                              slope_per_sd=np.nan if small else est[j] * sd_dx,
                              lo_per_sd=np.nan if small else lo * sd_dx,
                              hi_per_sd=np.nan if small else hi * sd_dx,
                              sd_dx=sd_dx, n_people=int(n_ppl[j]), n_person_weeks=int(n_rows[j]),
                              status=status,
                              note="suppressed: fewer than 10 people" if small else ""))
        for i in range(len(levels)):
            for j in range(i + 1, len(levels)):
                lo, hi = _ci(dr[:, i] - dr[:, j])
                small = min(n_ppl[i], n_ppl[j]) < MIN_GROUP
                drows.append(dict(run=run, test=test, feature=f, label=LABELS[f],
                                  contrast=f"{levels[i]} - {levels[j]}",
                                  difference=np.nan if small else est[i] - est[j],
                                  lo=np.nan if small else lo, hi=np.nan if small else hi,
                                  includes_zero=bool(lo <= 0 <= hi) if not small else None,
                                  n_people=int(len(people)), status=status))
    return pd.DataFrame(srows), pd.DataFrame(drows)


def test2(long, W, run="main", status="registered"):
    return slope_table(long, W, "period", PERIODS, run, status, "Test 2: periods")


def test3(long, W, run="main", status="registered"):
    a = slope_table(long, W, "phase_group", ("term", "break"), run, status,
                    "Test 3: term vs break")
    b = slope_table(long, W, "campus", ("on campus", "away"), run, status,
                    "Test 3: on campus vs away")
    return pd.concat([a[0], b[0]], ignore_index=True), pd.concat([a[1], b[1]], ignore_index=True)


# --------------------------------------------------------------------------
# verdict
# --------------------------------------------------------------------------
def q5_verdict(t1_rows: pd.DataFrame, slopes: pd.DataFrame, diffs: pd.DataFrame) -> dict:
    """Section 7, Q5.  Held if share flagged on >= 1 place feature > 0.60 AND
    share with a reliable rise < 0.25 (common set) AND for >= 4 of 6 features
    max |period slope| >= 2 x min |period slope|.  Wrong if for >= 4 of 6
    features all three pairwise period differences have 95% intervals that
    include zero.  If both are met, the falsifier takes precedence (fixed
    before the run).  Otherwise undetermined."""
    c = t1_rows[(t1_rows["set"] == "common")]
    a = c[c["feature"] == "place (any of 3)"].iloc[0]
    r = c[c["quantity"].str.startswith("share with a reliable rise")].iloc[0]
    s = slopes[slopes["level"].isin(PERIODS)]
    ratio = {}
    for f in FEATURES:
        v = np.abs(s.loc[s["feature"] == f, "slope"].to_numpy(float))
        ratio[f] = float(v.max() / v.min()) if np.all(np.isfinite(v)) and v.min() > 0 else (
            np.inf if np.all(np.isfinite(v)) else np.nan)
    n_ratio = int(sum(np.isfinite(v) and v >= RATIO_MIN or v == np.inf for v in ratio.values()))
    d = diffs[diffs["contrast"].str.count("-") >= 1]
    all_zero = {f: bool(d.loc[d["feature"] == f, "includes_zero"].astype(bool).all()
                        and len(d.loc[d["feature"] == f]) == 3) for f in FEATURES}
    n_all_zero = int(sum(all_zero.values()))
    c1 = bool(a["estimate"] > ALARM_SHARE_MIN)
    c2 = bool(r["estimate"] < RISE_SHARE_MAX)
    c3 = n_ratio >= N_FEATURES_RULE
    held = c1 and c2 and c3
    wrong = n_all_zero >= N_FEATURES_RULE
    verdict = "failed" if wrong else ("held" if held else "undetermined")
    return dict(verdict=verdict, held_conditions_met=held, wrong_condition_met=wrong,
                alarm_share=float(a["estimate"]), alarm_lo=float(a["lo"]), alarm_hi=float(a["hi"]),
                alarm_n=int(a["n_people"]), alarm_k=int(a["n_flagged"]), alarm_hit=c1,
                rise_share=float(r["estimate"]), rise_lo=float(r["lo"]), rise_hi=float(r["hi"]),
                rise_n=int(r["n_people"]), rise_k=int(r["n_flagged"]), rise_hit=c2,
                ratio=ratio, n_ratio_ge2=n_ratio, ratio_hit=c3,
                all_diffs_include_zero=all_zero, n_all_include_zero=n_all_zero)


# --------------------------------------------------------------------------
# whole module
# --------------------------------------------------------------------------
def floor_grid(seed: int = SEED, n_people: int = 20000) -> pd.DataFrame:
    """Design-level no-change floors (simulated data only)."""
    rows = []
    for nb in (4, 6, 8, 10):
        rows.append(dict(source="analytic (iid normal)", n_base_weeks=nb, n_target_weeks=1,
                         rho_between_features=np.nan, phi_ar1=0.0,
                         week_rate=floor_analytic(nb), person_rate_one_feature=np.nan,
                         person_rate_any_of_3=np.nan))
        for rho in (0.0, 0.3, 0.6):
            for phi in (0.0, 0.3, 0.6):
                r = simulate_alarm_floor(nb, 12, 2, 3, rho, phi, n_people, seed=seed)
                rows.append(dict(source="simulated design (12 target weeks, 2-week gap)",
                                 n_base_weeks=nb, n_target_weeks=12, rho_between_features=rho,
                                 phi_ar1=phi, week_rate=r["week_rate"],
                                 person_rate_one_feature=r["person_rate_one"],
                                 person_rate_any_of_3=r["person_rate_any"]))
    return pd.DataFrame(rows)


def rise_floor_grid(seed: int = SEED, n_people: int = 20000) -> pd.DataFrame:
    """No-change reliable-rise rates in the four simulated worlds with the
    one-week retest set to the Module B value (simulated data only)."""
    from .sim import four_worlds
    rows = []
    for name, w in four_worlds(r1=R_ONE_WEEK).items():
        for integer in (False, True):
            for fg in (1, 3):
                r = simulate_rise_floor(w, 12, fg, n_people, R_ONE_WEEK, integer, seed)
                rows.append(dict(source="simulated reliable-rise floor", world=name,
                                 score="integer 0-12" if integer else "continuous",
                                 first_gap_weeks=fg, n_target_weeks=12,
                                 person_rate_rise=r["person_rate_rise"],
                                 answer_rate_rise=r["answer_rate_rise"]))
    return pd.DataFrame(rows)


def run_module_e(pw: pd.DataFrame, person_day: pd.DataFrame, n_boot: int = N_BOOT,
                 seed: int = SEED, completer_ids: Optional[Iterable] = None,
                 floor_reps: int = 200) -> dict:
    """The registered analysis.  Runs: main (178, ``main_only``), B4 (218),
    completers (B5, main set), each cohort (main set), distance weekly median
    (B13).  EXPLORATORY: B14-adjusted slopes; y1 restricted to pre-remote
    weeks.  Returns aggregate tables, the verdict and run metadata."""
    dist_w = distance_weekly(person_day)
    runs = {"main": dict(main_only=True), "B4 (all with an answer)": dict(main_only=False)}
    if completer_ids is not None:
        runs["completers (B5)"] = dict(main_only=True, people=set(completer_ids))
    for coh in sorted(pd.unique(pw["cohort"].dropna())):
        runs[f"cohort {int(coh)}"] = dict(main_only=True, cohort=int(coh))
    runs["distance weekly median (B13)"] = dict(main_only=True, dist_stat="median")
    t1, sl, df_, sw, swd, meta = [], [], [], [], [], {}
    verdicts = {}
    matched = None
    for name, spec in runs.items():
        spec = dict(spec)
        coh = spec.pop("cohort", None)
        long = prepare(pw, dist_w, **spec)
        if coh is not None:
            long = long[long["cohort"] == coh].reset_index(drop=True)
        people = analysis_people(long)
        W = weight_matrix(len(people), n_boot, seed)
        r1 = test1(long, W, run=name)
        s2, d2 = test2(long, W, run=name)
        t1.append(r1["rows"]); sl.append(s2); df_.append(d2)
        verdicts[name] = q5_verdict(r1["rows"], s2, d2)
        meta[name] = dict(n_people=len(people), sd_b16=r1["sd"])
        if name == "main":
            matched = r1["matched"]
            meta[name]["n_base_dist"] = r1["n_base_dist"].to_dict()
            s3, d3 = test3(long, W, run=name)
            sw.append(s3); swd.append(d3)
            # EXPLORATORY: y1 = last winter-2020 answer in the pre-remote period
            ex = test1(long, W, run="main: y1 pre-remote only (EXPLORATORY)",
                       status="EXPLORATORY", y1_period=BASE_PERIOD)["rows"]
            t1.append(ex[ex["quantity"].str.contains("reliable") & (ex["set"] == "common")])
            # EXPLORATORY: B14 shared calendar removed before term demeaning
            lc = prepare(pw, dist_w, main_only=True, shared_calendar=True)
            Wc = weight_matrix(len(analysis_people(lc)), n_boot, seed)
            e2, ed2 = test2(lc, Wc, run="main: B14 shared calendar removed (EXPLORATORY)",
                            status="EXPLORATORY")
            sl.append(e2); df_.append(ed2)
            e3, ed3 = test3(lc, Wc, run="main: B14 shared calendar removed (EXPLORATORY)",
                            status="EXPLORATORY")
            sw.append(e3); swd.append(ed3)
            del lc
    floor = floor_grid(seed)
    mrows = []
    nb, nt = matched
    for rho in (0.0, 0.3, 0.6):
        for phi in (0.0, 0.3):
            m = simulate_alarm_floor_matched(nb, nt, rho, phi, floor_reps, seed=seed)
            mrows.append(dict(source="simulated, matched to the main common set's valid-week counts",
                              n_base_weeks=np.nan, n_target_weeks=np.nan,
                              rho_between_features=rho, phi_ar1=phi, week_rate=m["week_rate"],
                              person_rate_one_feature=np.nan,
                              person_rate_any_of_3=m["person_rate_any"],
                              person_rate_any_p2_5=m["person_rate_any_p2_5"],
                              person_rate_any_p97_5=m["person_rate_any_p97_5"],
                              n_people=m["n_people"], n_reps=m["n_reps"]))
    floor = pd.concat([floor, pd.DataFrame(mrows)], ignore_index=True)
    return dict(alarm_vs_rise=pd.concat(t1, ignore_index=True), floor=floor,
                rise_floor=rise_floor_grid(seed),
                slopes=pd.concat(sl, ignore_index=True), diffs=pd.concat(df_, ignore_index=True),
                switches=pd.concat(sw, ignore_index=True),
                switch_diffs=pd.concat(swd, ignore_index=True),
                verdicts=verdicts, meta=meta)


# --------------------------------------------------------------------------
# simulated tables (testing only; no real data)
# --------------------------------------------------------------------------
def _calendar_path() -> Path:
    """Registrar term dates (calendar facts, no person data): the package's
    project folder, else $PNSTUDY_CALENDAR, else the study's project folder."""
    import os
    p = Path(__file__).resolve().parents[2] / "data" / "derived" / "calendar_terms.csv"
    if p.exists():
        return p
    env = os.environ.get("PNSTUDY_CALENDAR")
    if env and Path(env).exists():
        return Path(env)
    return Path("/home/luiztakahashi/projects/research/person-normal-study/data/derived/calendar_terms.csv")


def sim_calendar(weeks: pd.DatetimeIndex, terms: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """term / term_phase / period for Monday weeks from registrar term dates
    (B9, B10): each day is in_term, exam or break (a break belongs to the term
    before it); a week takes the phase and term holding most of its days."""
    if terms is None:
        terms = pd.read_csv(_calendar_path())
        terms = terms[terms["row_type"] == "term"]
    t = terms[["term", "classes_begin", "classes_end", "exam_end"]].copy()
    for c in ["classes_begin", "classes_end", "exam_end"]:
        t[c] = pd.to_datetime(t[c])
    t = t.sort_values("classes_begin").reset_index(drop=True)
    days = pd.date_range(weeks.min(), weeks.max() + pd.Timedelta(days=6))
    idx = np.searchsorted(t["classes_begin"].to_numpy(), days.to_numpy(), side="right") - 1
    term = np.where(idx >= 0, t["term"].to_numpy()[np.clip(idx, 0, None)], None)
    cb = t["classes_begin"].to_numpy()[np.clip(idx, 0, None)]
    ce = t["classes_end"].to_numpy()[np.clip(idx, 0, None)]
    ee = t["exam_end"].to_numpy()[np.clip(idx, 0, None)]
    dv = days.to_numpy()
    phase = np.where(dv <= ce, "in_term", np.where(dv <= ee, "exam", "break"))
    dd = pd.DataFrame({"week_start": days - pd.to_timedelta(days.dayofweek, "D"),
                       "term": term, "phase": phase})
    tm = dd.groupby("week_start")["term"].agg(lambda s: s.value_counts().index[0]
                                               if s.notna().any() else None)
    ph = dd.groupby("week_start")["phase"].agg(lambda s: s.value_counts().index[0])
    out = pd.DataFrame({"week_start": weeks})
    out["term"] = out["week_start"].map(tm)
    out["term_phase"] = out["week_start"].map(ph)
    out["period"] = np.where(out["week_start"] < pd.Timestamp("2020-03-16"), "pre_remote",
                             np.where(out["week_start"] < pd.Timestamp("2021-09-13"),
                                      "remote", "post_return"))
    return out


def simulate_tables(seed: int = 0, n_people: int = 120, slopes: Optional[Dict[str, float]] = None,
                    phase_slopes: Optional[Dict[str, float]] = None,
                    campus_slopes: Optional[Dict[str, float]] = None,
                    spring_shift_sd: float = 0.0, spring_rise_share: float = 0.0,
                    rise_size: float = 6.0, p_answer: float = 0.8, p_sensing: float = 0.9,
                    integer: bool = False, terms: Optional[pd.DataFrame] = None):
    """Simulated person_week and person_day tables with the columns Module E
    reads.  Within each person-term, every feature's weekly value is the
    person mean + a term shift + a unit-variance weekly departure e; the
    PHQ-4 departure is slope(context) * e(first feature group) + noise, where
    the slope depends on period (``slopes``), optionally overridden by phase
    (``phase_slopes``, keys 'term'/'break') or campus (``campus_slopes``,
    keys 1/0).  Every feature gets the same slope structure (its own e).
    ``spring_shift_sd`` shifts the three place features in spring 2020 by that
    many weekly SDs; ``spring_rise_share`` of people get +``rise_size`` on
    their spring-2020 PHQ-4.  Returns (person_week, person_day)."""
    from .sim import four_worlds, simulate_panel
    rng = np.random.default_rng(seed)
    slopes = slopes or {"pre_remote": 0.0, "remote": 0.0, "post_return": 0.0}
    weeks = pd.date_range("2017-09-11", "2022-06-13", freq="W-MON")
    cal = sim_calendar(weeks, terms)
    nW = len(weeks)
    world = four_worlds(r1=R_ONE_WEEK)["Half-year season"]
    base = simulate_panel(world, n_people, nW, rng)   # PHQ-4 trajectory (latent)
    cohort = np.where(np.arange(n_people) < n_people // 2, 2017, 2018)
    start = np.where(cohort == 2017, pd.Timestamp("2017-09-11"), pd.Timestamp("2018-09-10"))
    rows = []
    feats = list(FEATURES)
    termcodes = pd.factorize(cal["term"].fillna("none"))[0]
    spring = (cal["term"] == TARGET_TERM).to_numpy()
    rise_people_ = rng.random(n_people) < spring_rise_share
    for i in range(n_people):
        pm = rng.normal(0, 1, len(feats))
        tshift = rng.normal(0, 0.7, (termcodes.max() + 1, len(feats)))
        e = rng.standard_normal((nW, len(feats)))
        x = pm[None, :] + tshift[termcodes] + e
        b = cal["period"].map(slopes).to_numpy(float)
        if phase_slopes is not None:
            b = cal["term_phase"].map(PHASE_GROUP).map(phase_slopes).to_numpy(float)
        oc = rng.random(nW)
        oc_flag = np.where(cal["period"].to_numpy() == "remote", oc < 0.2, oc < 0.8).astype(float)
        oc_flag[rng.random(nW) < 0.15] = np.nan
        if campus_slopes is not None:
            b = np.where(oc_flag == 1, campus_slopes[1], campus_slopes[0])
        lat = 3.0 + 2.0 * base[i] + tshift[termcodes, 0] * 0.5 + (b[:, None] * e).sum(1) \
            + rng.normal(0, 1, nW)
        if spring_shift_sd:
            for j, f in enumerate(feats):
                if f in PLACE:
                    x[spring, j] += spring_shift_sd
        if rise_people_[i]:
            lat = lat + rise_size * spring
        y = np.clip(np.rint(lat), 0, 12) if integer else lat
        ans = rng.random(nW) < p_answer
        sens = rng.random(nW) < p_sensing
        ws = weeks.to_numpy()
        comm = COMMENCEMENT[int(cohort[i])]
        inrange = ws >= start[i]
        uid = f"sim{i:04d}"
        for w in np.flatnonzero(inrange):
            rec = dict(uid=uid, week_start=weeks[w], cohort=int(cohort[i]),
                       term=cal["term"].iat[w], term_phase=cal["term_phase"].iat[w],
                       period=cal["period"].iat[w],
                       on_campus=(pd.NA if np.isnan(oc_flag[w]) else int(oc_flag[w])),
                       post_commencement=bool(weeks[w] > comm),
                       phq4_total_first=(float(y[w]) if ans[w] else np.nan),
                       flag_week_ge4_sensing_days=bool(sens[w]),
                       n_days_loc_dist_ep_0=7 if sens[w] else 0,
                       n_days_loc_visit_num_ep_0=7 if sens[w] else 0)
            for j, f in enumerate(feats):
                if f != "loc_dist_ep_0":
                    rec[f + "_mean"] = float(x[w, j]) if sens[w] else np.nan
                else:
                    rec["_dist_week"] = float(x[w, j]) if sens[w] else np.nan
            rows.append(rec)
    pw = pd.DataFrame(rows)
    pw["on_campus"] = pw["on_campus"].astype("Int8")
    n_ans = pw.groupby("uid")["phq4_total_first"].transform(lambda s: s.notna().sum())
    pw["flag_person_ge52_answered_weeks"] = n_ans >= 52
    # person_day: 7 days per week; log1p(metres) = weekly value + 9 + day noise
    dw = pw.loc[pw["_dist_week"].notna(), ["uid", "week_start", "_dist_week"]]
    rep = dw.loc[dw.index.repeat(7)].reset_index(drop=True)
    rep["day"] = rep["week_start"] + pd.to_timedelta(np.tile(np.arange(7), len(dw)), "D")
    noise = rng.normal(0, 0.3, len(rep))
    rep["loc_dist_ep_0"] = np.expm1(9.0 + rep["_dist_week"].to_numpy() + noise
                                    - np.repeat(noise.reshape(-1, 7).mean(1), 7))
    person_day = rep[["uid", "week_start", "loc_dist_ep_0"]].copy()
    pw = pw.drop(columns=["_dist_week"])
    return pw, person_day


# --------------------------------------------------------------------------
# figure (aggregates only)
# --------------------------------------------------------------------------
def make_figure(out: dict, path: str):
    """Three panels from aggregate tables: (a) Test 1 shares with intervals and
    the matched no-change floor; (b) period slopes per feature (per SD of the
    feature's departure) with intervals; (c) switch slopes."""
    import matplotlib.pyplot as plt
    t1 = out["alarm_vs_rise"]
    t1 = t1[(t1["run"] == "main") & (t1["set"] == "common")]
    fl = out["floor"]
    m = fl[fl["source"].str.startswith("simulated, matched") & (fl["phi_ar1"] == 0)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw=dict(width_ratios=[1.1, 1.3, 1.3]))
    ax = axes[0]
    sel = [("share flagged (any spring week > 2 SD)", f, LABELS[f]) for f in FEATURES] + \
          [("share flagged on >= 1 place-and-movement feature", "place (any of 3)", "Any place feature"),
           ("share with a reliable rise (any spring RCI > 1.96)", "PHQ-4", "PHQ-4 reliable rise")]
    ys = np.arange(len(sel))[::-1]
    for yv, (q, f, lab) in zip(ys, sel):
        r = t1[(t1["quantity"] == q) & (t1["feature"] == f)].iloc[0]
        col = "#7a7a7a" if f in FEATURES else ("#1f5f99" if f.startswith("place") else "#b2182b")
        ax.errorbar(r["estimate"], yv, xerr=[[r["estimate"] - r["lo"]], [r["hi"] - r["estimate"]]],
                    fmt="o", color=col, capsize=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([s[2] for s in sel])
    ax.axvline(ALARM_SHARE_MIN, ls="--", color="#1f5f99", lw=1)
    ax.axvline(RISE_SHARE_MAX, ls="--", color="#b2182b", lw=1)
    if len(m):
        lo_, hi_ = m["person_rate_any_of_3"].min(), m["person_rate_any_of_3"].max()
        ax.axvspan(lo_, hi_, color="#1f5f99", alpha=0.12, lw=0)
    ax.set_xlim(0, 1.03)
    ytop = ys.max() + 0.6
    ax.text(ALARM_SHARE_MIN + 0.01, ytop, "alarm >0.60", color="#1f5f99", ha="left", va="bottom", fontsize=7)
    ax.text(RISE_SHARE_MAX + 0.01, ytop, "rise <0.25", color="#b2182b", ha="left", va="bottom", fontsize=7)
    if len(m):
        ax.text((lo_ + hi_) / 2, ys.min() - 0.75, "no-change\nfloor (sim.)", color="#1f5f99",
                ha="center", va="top", fontsize=7)
    ax.set_ylim(ys.min() - 1.6, ytop + 0.7)
    ax.set_xlabel("Share of students (95% person-bootstrap interval)")
    ax.set_title("a  Spring 2020: alarm vs reliable rise", loc="left")
    for k, (tab, levels, title) in enumerate([
            (out["slopes"], PERIODS, "b  Slope by period (Test 2)"),
            (out["switches"], ("term", "break", "on campus", "away"), "c  Slope by switch (Test 3)")]):
        ax = axes[k + 1]
        s = tab[(tab["run"] == "main")]
        cols = ["#4d4d4d", "#d6604d", "#4393c3", "#1b7837"] if k == 0 else ["#4d4d4d", "#d6604d", "#4393c3", "#b8860b"]
        width = 0.8 / len(levels)
        for j, lev in enumerate(levels):
            ss = s[s["level"] == lev].set_index("feature").reindex(list(FEATURES))
            xs = np.arange(len(FEATURES)) + (j - (len(levels) - 1) / 2) * width
            ax.errorbar(xs, ss["slope_per_sd"], yerr=[ss["slope_per_sd"] - ss["lo_per_sd"],
                                                       ss["hi_per_sd"] - ss["slope_per_sd"]],
                        fmt="o", ms=4, capsize=2, color=cols[j], label=lev.replace("_", "-"))
        ax.axhline(0, color="k", lw=0.7)
        ax.set_xticks(np.arange(len(FEATURES)))
        ax.set_xticklabels([LABELS[f].replace(" ", "\n", 1) for f in FEATURES], fontsize=8)
        ax.set_ylabel("PHQ-4 points per SD of feature departure")
        ax.set_title(title, loc="left")
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# output files (aggregate only)
# --------------------------------------------------------------------------
def _f(x, d=3):
    return "NA" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def verdict_markdown(out: dict, run_info: str = "") -> str:
    """q5_verdict.md text from aggregate tables."""
    v = out["verdicts"]["main"]
    fl = out["floor"]
    m = fl[fl["source"].str.startswith("simulated, matched")]
    a10 = fl[(fl["source"].str.startswith("analytic")) & (fl["n_base_weeks"] == 10)]["week_rate"]
    L = ["# Q5 verdict: when the context moves, does a deviation keep its meaning?", "",
         "Pre-registration https://osf.io/r346m, section 7 (Q5). Main set: people with >= 52 answered weeks "
         f"({out['meta']['main']['n_people']} people), weeks after commencement dropped (B20).", ""]
    if run_info:
        L += [run_info, ""]
    L += [f"**Verdict: {v['verdict'].upper()}**", "",
          "| Component | Rule | Estimate | 95% interval | People | Met |", "|---|---|---|---|---|---|",
          f"| Share flagged on >= 1 place-and-movement feature (spring 2020) | > 0.60 | {_f(v['alarm_share'])} "
          f"({v['alarm_k']}/{v['alarm_n']}) | {_f(v['alarm_lo'])} to {_f(v['alarm_hi'])} | {v['alarm_n']} | "
          f"{'yes' if v['alarm_hit'] else 'no'} |",
          f"| Share with a reliable rise (any spring RCI > 1.96) | < 0.25 | {_f(v['rise_share'])} "
          f"({v['rise_k']}/{v['rise_n']}) | {_f(v['rise_lo'])} to {_f(v['rise_hi'])} | {v['rise_n']} | "
          f"{'yes' if v['rise_hit'] else 'no'} |",
          f"| Features with max/min absolute period slope >= 2 | >= 4 of 6 | {v['n_ratio_ge2']} of 6 | - | "
          f"{out['meta']['main']['n_people']} | {'yes' if v['ratio_hit'] else 'no'} |",
          f"| Features whose three period differences all have intervals including 0 (falsifier) | >= 4 of 6 | "
          f"{v['n_all_include_zero']} of 6 | - | {out['meta']['main']['n_people']} | "
          f"{'yes' if v['wrong_condition_met'] else 'no'} |", "",
          "Held conditions met: " + ("yes" if v["held_conditions_met"] else "no") +
          "; falsifier met: " + ("yes" if v["wrong_condition_met"] else "no") +
          " (if both were met the falsifier would take precedence; rule fixed before the run).", "",
          "## Period slopes per feature (main set)", "",
          "| Feature | Pre-remote | Remote | Post-return | max/min | All 3 differences include 0 |",
          "|---|---|---|---|---|---|"]
    s = out["slopes"]
    s = s[s["run"] == "main"]
    for f in FEATURES:
        cells = []
        for p in PERIODS:
            r = s[(s["feature"] == f) & (s["level"] == p)].iloc[0]
            cells.append(f"{_f(r['slope_per_sd'])} ({_f(r['lo_per_sd'])} to {_f(r['hi_per_sd'])}; n={r['n_people']})")
        L.append(f"| {LABELS[f]} | " + " | ".join(cells) +
                 f" | {_f(v['ratio'][f], 2)} | {'yes' if v['all_diffs_include_zero'][f] else 'no'} |")
    L += ["", "Slopes are PHQ-4 points per one SD of the feature's departure from the person's term mean "
          "(the SD is a fixed constant per feature, so ratios and interval signs equal those of the raw slopes). "
          "Intervals: 2,000-draw person bootstrap, joint draws across periods.", "",
          "## No-change floors (simulated data, section 8 limit 7)", "",
          f"- Per-week floor for a 10-week baseline (analytic, iid normal): {_f(float(a10.iloc[0]))} "
          "(the registered 8.9%)."]
    for _, r in m.iterrows():
        L.append(f"- Matched to the main common set ({int(r['n_people'])} people, their valid-week counts), "
                 f"between-feature correlation {r['rho_between_features']}, AR(1) phi {r['phi_ar1']}: "
                 f"share flagged on >= 1 place feature with no change = {_f(r['person_rate_any_of_3'])} "
                 f"(2.5-97.5% of replicates {_f(r['person_rate_any_p2_5'])} to {_f(r['person_rate_any_p97_5'])}); "
                 f"per-week rate {_f(r['week_rate'])}.")
    rf = out["rise_floor"]
    L.append(f"- Reliable-rise rate with no change (four simulated worlds, r1 = {R_ONE_WEEK:.3f}, 12 spring "
             f"answers): {_f(rf['person_rate_rise'].min())} to {_f(rf['person_rate_rise'].max())}.")
    L += ["", "## Registered robustness runs (verdict components)", "",
          "| Run | People | Alarm share (place) | Rise share | Features ratio >= 2 | Features all diffs include 0 | Verdict by rule |",
          "|---|---|---|---|---|---|---|"]
    for name, rv in out["verdicts"].items():
        L.append(f"| {name} | {out['meta'][name]['n_people']} | {_f(rv['alarm_share'])} ({rv['alarm_k']}/{rv['alarm_n']}) | "
                 f"{_f(rv['rise_share'])} ({rv['rise_k']}/{rv['rise_n']}) | {rv['n_ratio_ge2']} | "
                 f"{rv['n_all_include_zero']} | {rv['verdict']} |")
    L += ["", "Cohort 2017 has no post-return weeks before its commencement (13 Jun 2021), so its post-return "
          "slopes are empty and its period components cannot be evaluated.", "",
          "EXPLORATORY rows (not registered) are labelled in the CSV files: B14-adjusted slopes and y1 restricted "
          "to pre-remote weeks."]
    return "\n".join(L) + "\n"


def write_outputs(out: dict, outdir: str, run_info: str = "") -> List[str]:
    """Write the aggregate result files; returns their paths."""
    od = Path(outdir)
    od.mkdir(parents=True, exist_ok=True)
    floor = pd.concat([out["floor"].assign(kind="two-SD alarm floor"),
                       out["rise_floor"].assign(kind="reliable-rise floor")], ignore_index=True)
    files = {"alarm_vs_rise.csv": out["alarm_vs_rise"], "alarm_floor_sim.csv": floor,
             "slopes_by_period.csv": out["slopes"],
             "slope_differences.csv": pd.concat([out["diffs"], out["switch_diffs"]], ignore_index=True),
             "slopes_switches.csv": out["switches"]}
    paths = []
    for name, tab in files.items():
        assert "uid" not in tab.columns
        p = od / name
        tab.to_csv(p, index=False)
        paths.append(str(p))
    p = od / "q5_verdict.md"
    p.write_text(verdict_markdown(out, run_info))
    paths.append(str(p))
    return paths


def outputs_from_csv(outdir: str) -> dict:
    """Reload the aggregate result files written by :func:`write_outputs` into
    the layout :func:`make_figure` reads (no person-level data involved)."""
    od = Path(outdir)
    fl = pd.read_csv(od / "alarm_floor_sim.csv")
    return dict(alarm_vs_rise=pd.read_csv(od / "alarm_vs_rise.csv"),
                floor=fl[fl["kind"] == "two-SD alarm floor"].reset_index(drop=True),
                slopes=pd.read_csv(od / "slopes_by_period.csv"),
                switches=pd.read_csv(od / "slopes_switches.csv"))
