"""Exploratory track "expiry": analyses N4 and N5 of Amendment 2.

Amendment 2 to the pre-registration at https://osf.io/r346m is registered at
https://osf.io/rf97d (2026-11-27T00:54:32Z, SHA-256
2431c8cdba107d944c6afbced142364ca625d6637f1bbe4bc7cc6924ca6c589f).  Both
analyses are EXPLORATORY.  Every choice the amendment leaves open is fixed
here on simulated data and listed in docs/exploratory/expiry/methods.md.

N4  Expiry ages for multi-week baselines.  For a baseline of L consecutive
    calendar weeks (L = 1, 4, 8, 13; at least ceil(L/2) valid weeks) that ends
    g weeks before a target week (g = 1..156), the slope of the target value
    on the baseline mean is estimated over all (person, target week) pairs.
    A deviation from the baseline is less variable than a deviation from the
    population mean exactly when the slope is above 0.5.  The expiry age A(L)
    is the first gap at which the slope is below 0.5 for four consecutive
    gaps; "beyond 156" if that never happens.  Series: the first-of-week
    PHQ-4 total in Module B's main set and the six weekly features in Module
    C's main set (within platform), with the shared calendar removed (B14,
    primary) and kept (beside).

N5  Headroom, out of sample.  On Module F's scored part (weekly asking), three
    predictors of the first answer of the target week: (i) the EWM level with
    its weight chosen on the fitting part; (ii) the one-step forecast of the
    section 5 state-space model fitted on the fitting parts only; (iii) a
    second answer given in the same ISO week.

Outputs are AGGREGATE tables only.  No function returns or writes a person
identifier, a person-week row or a per-person estimate.  A row resting on
fewer than 10 people has its statistics blank.

Run:
    python -m pnstudy.explore_expiry --derived <folder> --out <folder> [--n-boot 2000]
    python -m pnstudy.explore_expiry --simulate --out <folder> [--n-boot 2000]
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import shutil
import sys
import tempfile
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import module_b as mb
from . import module_c as mc
from . import module_f as mf
from . import sim
from . import statespace as ss
from .bootstrap import percentile_interval

# --------------------------------------------------------------------------
# fixed settings (decided before the real run; docs/exploratory/expiry/methods.md)
# --------------------------------------------------------------------------
AMENDMENT_URL = "https://osf.io/rf97d"
AMENDMENT_SHA256 = "2431c8cdba107d944c6afbced142364ca625d6637f1bbe4bc7cc6924ca6c589f"
REGISTERED_SHA256 = {
    "person_week.parquet": "a3f959e6801084da742f463d82119bf423eeba448bb6596f25eb3ec383f7103b",
    "person_day.parquet": "56311df8a21a26deb51d4f7142bd05a385a583dc0f57b6cb76a274ddebcdc62a",
    "phq4_answers.parquet": "de3900409b579154ce1691cf136ceee032b2907affa8ecbc6ecd5a3c201092a6",
}
N_BOOT = 2000                       # B17
SEED = 20261122                     # one seed for every bootstrap
MIN_PEOPLE = 10                     # amendment 1.4: no cell on fewer than 10 people
MIN_PAIRS = 30                      # library default (Module B D22, Module C C8)
SUPPORTS = "supports the reading"
AGAINST = "counts against the reading"
NOT_SETTLED = "not settled"

# N4
GAPS: Tuple[int, ...] = tuple(range(1, 157))
LENGTHS: Tuple[int, ...] = (1, 4, 8, 13)
SLOPE_LIMIT = 0.5
RUN_LENGTH = 4
BEYOND = GAPS[-1] + 1               # code for "beyond 156": larger than any gap
RULE_L = 4
RULE_AGE = 26
RULE_PLACE = ("loc_visit_num_ep_0", "loc_dist_ep_0")
CAL_REMOVED, CAL_KEPT = "removed_B14", "kept"
PHQ_B, PHQ_C = "phq4", "phq4_moduleC_set"
N4_LABELS = dict(mc.LABELS)
N4_LABELS[PHQ_B] = "PHQ-4 total (Module B main set)"
N4_LABELS[PHQ_C] = "PHQ-4 total (Module C main set, within platform; beside)"

# N5
N5_MARGIN = 0.10
P_EWM, P_SS, P_SECOND = "ewm_level", "statespace_one_step", "same_week_second_answer"
W_ALL, W_PAIR = "all_scored_weeks", "scored_weeks_with_pair"

# the same column lists the registered modules read (Modules C and F)
PW_COLS: List[str] = list(dict.fromkeys(list(mc.PW_COLS) + list(mf.PW_COLS)))
PD_COLS: List[str] = list(mc.PD_COLS)
ANS_COLS: List[str] = ["uid", "date", "week_start", "phq4_total"]

__all__ = ["baseline_means", "pair_sums", "slope_stats", "expiry_age", "age_interval",
           "n4_series", "run_n4", "n4_verdict", "kalman_one_step", "n5_rows", "n5_fit",
           "run_n5", "n5_verdict", "simulate_tables", "write_simulated", "load_tables",
           "run_pipeline", "write_outputs", "main"]


def _q(d, a: float) -> float:
    """Percentile of bootstrap draws (pnstudy.bootstrap.percentile_interval
    convention); NaN with fewer than 10 finite draws."""
    d = np.asarray(d, float)
    if np.isfinite(d).sum() < 10:
        return float("nan")
    lo, hi = percentile_interval(d[np.isfinite(d)], level=1 - 2 * min(a, 1 - a))
    return float(lo if a < 0.5 else hi)


def _ci(d) -> Tuple[float, float]:
    return _q(d, 0.025), _q(d, 0.975)


def _ci_cols(D: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Column-wise 95% percentile interval of draws (draws, columns), equal to
    bootstrap.percentile_interval; NaN for a column with fewer than 10 finite
    draws.  Columns without a missing draw take the fast numpy path (the same
    linear-interpolation percentile)."""
    D = np.asarray(D, float)
    fin = np.isfinite(D)
    full = fin.all(axis=0)
    part = ~full & (fin.sum(axis=0) >= 10)
    lo = np.full(D.shape[1], np.nan)
    hi = np.full(D.shape[1], np.nan)
    if full.any() and D.shape[0] >= 10:
        lo[full], hi[full] = np.quantile(D[:, full], [0.025, 0.975], axis=0)
    if part.any():
        Dp = np.where(fin[:, part], D[:, part], np.nan)
        lo[part], hi[part] = percentile_interval(Dp, level=0.95, axis=0)
    return lo, hi


# ==========================================================================
# N4: expiry ages
# ==========================================================================
def min_valid(L: int) -> int:
    """At least half of the L baseline weeks valid: ceil(L / 2)."""
    return int(math.ceil(L / 2))


def baseline_means(Y: np.ndarray, L: int, n_min: Optional[int] = None) -> np.ndarray:
    """Y: (people, calendar weeks), NaN = no valid value.  Returns X of the
    same shape: X[i, j] = mean of the valid values of person i in the L
    consecutive calendar weeks j-L+1 .. j (the window ENDS at week j), NaN
    when fewer than ``n_min`` (default ceil(L/2)) of them are valid.  Weeks
    before the first column count as not valid.  X[:, j] uses no week later
    than j."""
    n_min = min_valid(L) if n_min is None else int(n_min)
    ok = np.isfinite(Y)
    z = np.zeros((Y.shape[0], 1))
    cs = np.concatenate([z, np.cumsum(np.where(ok, Y, 0.0), axis=1)], axis=1)
    cn = np.concatenate([z, np.cumsum(ok, axis=1)], axis=1)
    T = Y.shape[1]
    hi = np.arange(1, T + 1)
    lo = np.clip(hi - L, 0, None)
    s = cs[:, hi] - cs[:, lo]
    c = cn[:, hi] - cn[:, lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c >= n_min, s / np.where(c > 0, c, 1.0), np.nan)


def pair_sums(Y: np.ndarray, X: np.ndarray, gaps: Sequence[int] = GAPS) -> np.ndarray:
    """Per-person sums over all (baseline, target) pairs at each gap.

    The baseline X[:, j] ends at week j; the target is Y[:, j + g].  Returns
    (len(gaps), people, 6): n, sum x, sum y, sum xx, sum yy, sum xy, with
    x = baseline mean and y = target value."""
    N, T = Y.shape
    out = np.zeros((len(gaps), N, 6))
    yf, xf = np.isfinite(Y), np.isfinite(X)
    Y0, X0 = np.where(yf, Y, 0.0), np.where(xf, X, 0.0)
    for k, g in enumerate(gaps):
        if g >= T:
            continue
        m = xf[:, :T - g] & yf[:, g:]
        x = X0[:, :T - g] * m
        y = Y0[:, g:] * m
        out[k, :, 0] = m.sum(axis=1)
        out[k, :, 1] = x.sum(axis=1)
        out[k, :, 2] = y.sum(axis=1)
        out[k, :, 3] = (x * x).sum(axis=1)
        out[k, :, 4] = (y * y).sum(axis=1)
        out[k, :, 5] = (x * y).sum(axis=1)
    return out


def slope_stats(S: np.ndarray) -> Dict[str, np.ndarray]:
    """From sums of shape (..., strata, 6): the pooled within-stratum slope of
    y on x, their correlation and the variance ratio Var(y - x) / Var(y).
    Co-moments are taken about each stratum's own means and summed over
    strata (one stratum: the ordinary least-squares slope with an intercept).
    var_ratio < 1 exactly when slope > 0.5."""
    n, sx, sy, sxx, syy, sxy = (S[..., i] for i in range(6))
    with np.errstate(all="ignore"):
        inv = np.where(n > 0, 1.0 / np.where(n > 0, n, 1.0), 0.0)
        cxy = (sxy - sx * sy * inv).sum(-1)
        cxx = (sxx - sx * sx * inv).sum(-1)
        cyy = (syy - sy * sy * inv).sum(-1)
        ok = (n.sum(-1) >= 3) & (cxx > 0) & (cyy > 0)
        slope = np.where(ok, cxy / cxx, np.nan)
        r = np.where(ok, cxy / np.sqrt(cxx * cyy), np.nan)
        vr = np.where(ok, (cyy + cxx - 2.0 * cxy) / cyy, np.nan)
    return dict(slope=slope, r=r, var_ratio=vr)


def expiry_age(slopes: np.ndarray, limit: float = SLOPE_LIMIT, run: int = RUN_LENGTH,
               first_gap: int = 1) -> np.ndarray:
    """slopes: (..., G) for consecutive gaps first_gap .. first_gap+G-1.
    Returns the first gap at which the slope is below ``limit`` for ``run``
    consecutive gaps (that gap and the next run-1), or first_gap + G (the
    code for "beyond") if there is none.  A missing slope is not below."""
    s = np.asarray(slopes, float)
    G = s.shape[-1]
    with np.errstate(invalid="ignore"):
        below = s < limit
    if G < run:
        return np.full(s.shape[:-1], first_gap + G, dtype=np.int64)
    win = below[..., :G - run + 1].copy()
    for j in range(1, run):
        win &= below[..., j:G - run + 1 + j]
    return np.where(win.any(axis=-1), win.argmax(axis=-1) + first_gap, first_gap + G).astype(np.int64)


def age_interval(codes: np.ndarray) -> Tuple[int, int]:
    """2.5th and 97.5th percentile of the ages across bootstrap draws, with
    "beyond" coded larger than any gap.  No interpolation: the lower bound is
    rounded down to a drawn value and the upper bound up."""
    c = np.asarray(codes)
    return (int(np.quantile(c, 0.025, method="lower")), int(np.quantile(c, 0.975, method="higher")))


def age_label(code, last_gap: int = GAPS[-1]) -> str:
    """Text of an age code: the gap, or "beyond <last gap>"."""
    if code is None or (isinstance(code, float) and not np.isfinite(code)):
        return ""
    return f"beyond {last_gap}" if int(code) > last_gap else str(int(code))


def _strata_sums(S: np.ndarray, strat: np.ndarray, n_strata: int) -> np.ndarray:
    """(G, N, 6) -> (G, N, strata, 6) with each person's sums in their stratum."""
    G, N, _ = S.shape
    out = np.zeros((G, N, n_strata, 6))
    out[:, np.arange(N), strat, :] = S
    return out


def n4_series(Y: np.ndarray, strat: np.ndarray, C: np.ndarray, lengths: Sequence[int] = LENGTHS,
              gaps: Sequence[int] = GAPS) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """One series on one person set.  Y: (people, weeks); strat: (people,)
    stratum codes 0..K-1 (platform, or all zero); C: (draws, people) bootstrap
    counts.  Returns (curve rows, expiry-age rows); aggregate only."""
    N = Y.shape[0]
    K = int(strat.max()) + 1 if N else 1
    B = C.shape[0]
    gaps = [int(g) for g in gaps]
    if gaps != list(range(gaps[0], gaps[0] + len(gaps))):
        raise ValueError("gaps must be consecutive integers")
    g_last = gaps[-1]
    curve, ages = [], []
    for L in lengths:
        X = baseline_means(Y, L)
        S = _strata_sums(pair_sums(Y, X, gaps), strat, K)            # (G, N, K, 6)
        n_pairs = S[..., 0].sum(axis=(1, 2))
        n_people = (S[..., 0].sum(axis=2) > 0).sum(axis=1)
        point = slope_stats(S.sum(axis=1))                            # (G,)
        D = (C @ S.transpose(1, 0, 2, 3).reshape(N, -1)).reshape(B, len(gaps), K, 6)
        draws = slope_stats(D)                                        # (B, G)
        del D
        shown = (n_people >= MIN_PEOPLE) & (n_pairs >= MIN_PAIRS) & np.isfinite(point["slope"])
        sl = np.where(shown, point["slope"], np.nan)
        dsl = np.where(shown[None, :], draws["slope"], np.nan)
        slo, shi = _ci_cols(dsl)
        vlo, vhi = _ci_cols(np.where(shown[None, :], draws["var_ratio"], np.nan))
        curve.append(pd.DataFrame({
            "baseline_weeks": L, "min_valid_weeks": min_valid(L), "gap": gaps,
            "slope": sl, "slope_lo": slo, "slope_hi": shi, "r": np.where(shown, point["r"], np.nan),
            "var_ratio": np.where(shown, point["var_ratio"], np.nan), "var_ratio_lo": vlo, "var_ratio_hi": vhi,
            "n_pairs": n_pairs.astype(np.int64), "n_people": n_people.astype(np.int64),
            "blank": ~shown,
            "blank_reason": np.where(shown, "", np.where(n_people < MIN_PEOPLE, f"fewer than {MIN_PEOPLE} people",
                                                         np.where(n_pairs < MIN_PAIRS, f"fewer than {MIN_PAIRS} pairs",
                                                                  "no variance")))}))
        # expiry age: point estimate and bootstrap draws
        n_any = int((S[..., 0].sum(axis=(0, 2)) > 0).sum())
        last = int(max([g for g, s_ in zip(gaps, shown) if s_], default=0))
        arow = dict(baseline_weeks=L, min_valid_weeks=min_valid(L), expiry_age="", expiry_lo="",
                    expiry_hi="", expiry_age_code=np.nan, expiry_lo_code=np.nan,
                    expiry_hi_code=np.nan, share_draws_beyond=np.nan, last_gap_evaluated=last,
                    n_people=n_any, n_people_min_over_gaps=int(n_people[shown].min()) if shown.any() else 0,
                    blank=bool(n_any < MIN_PEOPLE or not shown.any()))
        arow["blank_reason"] = "" if not arow["blank"] else (
            f"fewer than {MIN_PEOPLE} people" if n_any < MIN_PEOPLE else "no gap can be read")
        if not arow["blank"]:
            a0 = int(expiry_age(sl, first_gap=gaps[0]))
            ad = expiry_age(dsl, first_gap=gaps[0])
            lo, hi = age_interval(ad)
            arow.update(expiry_age=age_label(a0, g_last), expiry_lo=age_label(lo, g_last),
                        expiry_hi=age_label(hi, g_last), expiry_age_code=a0, expiry_lo_code=lo,
                        expiry_hi_code=hi, share_draws_beyond=float(np.mean(ad > g_last)))
        ages.append(arow)
    return pd.concat(curve, ignore_index=True), pd.DataFrame(ages)


def _panel(frame: pd.DataFrame, people: Iterable, series: str, platform: bool):
    """People x calendar-week array of one series and a stratum per person
    (platform for the feature sets; one stratum otherwise)."""
    people = sorted(set(people))
    d = frame[frame["uid"].isin(set(people))]
    pid = pd.Index(people).get_indexer(d["uid"])
    w0, w1 = int(frame["week"].min()), int(frame["week"].max())
    Y = np.full((len(people), w1 - w0 + 1), np.nan)
    Y[pid, d["week"].to_numpy(np.int64) - w0] = d[series].to_numpy(float)
    strat = np.zeros(len(people), dtype=np.int64)
    if platform:
        st = d["stratum"].to_numpy(np.int64)
        hi_ = np.full(len(people), -10, np.int64)
        lo_ = np.full(len(people), 10, np.int64)
        np.maximum.at(hi_, pid, st)
        np.minimum.at(lo_, pid, st)
        if np.any(hi_ != lo_) or np.any((hi_ != mc.IOS) & (hi_ != mc.ANDROID)):
            raise ValueError("a person in the within-platform set has more than one platform stratum")
        strat = hi_
    return Y, strat


def run_n4(pw: pd.DataFrame, pday: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED,
           lengths: Sequence[int] = LENGTHS, gaps: Sequence[int] = GAPS, log=print) -> Dict:
    """N4 on the person-week and person-day tables.  Returns aggregate tables."""
    dist = mc.weekly_distance(pday)
    raw = mc.build_frame(pw, dist, "mean")                 # B4 people, B20, B12, B13
    frames = {CAL_REMOVED: mc.remove_calendar(raw), CAL_KEPT: raw}       # B14 / none
    sets = mc.person_sets(raw, pw)
    per = raw.groupby("uid")["main"].first()
    set_b = set(per.index[per.to_numpy(bool)])             # Module B main set
    set_c = sets["main_within"]                            # Module C main set (C1)
    counts = dict(n4_people_b4_pool=int(raw["uid"].nunique()), n4_people_moduleB_main=len(set_b),
                  n4_people_moduleC_main=len(set_c),
                  n4_people_moduleC_ios=len(sets["ios"]), n4_people_moduleC_android=len(sets["android"]))
    log(f"N4 sets: {counts}")
    plan = [(PHQ_B, "phq4", set_b, False)] + [(f, f, set_c, True) for f in mc.FEATURES] + \
           [(PHQ_C, "phq4", set_c, True)]
    Cs: Dict[int, np.ndarray] = {}
    curves, ages = [], []
    for cal, fr in frames.items():
        for name, col, people, platform in plan:
            if len(people) == 0:
                continue
            Y, strat = _panel(fr, people, col, platform)
            N = Y.shape[0]
            if N not in Cs:
                Cs[N] = mc.draw_matrix(N, n_boot, seed)    # one draw matrix per person set
            cu, ag = n4_series(Y, strat, Cs[N], lengths, gaps)
            for t in (cu, ag):
                t.insert(0, "calendar", cal)
                t.insert(0, "label", N4_LABELS[name])
                t.insert(0, "series", name)
                t["n_people_set"] = N
            curves.append(cu)
            ages.append(ag)
        log(f"N4 calendar {cal} done")
    ages_t = pd.concat(ages, ignore_index=True)
    ages_t["n_boot"] = int(n_boot)
    out = dict(curves=pd.concat(curves, ignore_index=True), ages=ages_t, counts=counts)
    out["verdict"] = n4_verdict(ages_t, CAL_REMOVED)
    out["verdict_beside"] = n4_verdict(ages_t, CAL_KEPT)
    return out


def n4_verdict(ages: pd.DataFrame, calendar: str = CAL_REMOVED, L: int = RULE_L,
               age: int = RULE_AGE) -> Dict:
    """Amendment 2, N4 rule at L = 4.  Supports: the upper bounds for
    locations visited and for distance are below 26 weeks and the lower bound
    for the PHQ-4 is above 26 weeks.  Counts against: the lower bound for
    either place feature is above 26 weeks, or the upper bound for the PHQ-4
    is below 26 weeks.  Anything else, a blank row, or a curve that cannot be
    read up to gap 26 + 3: not settled."""
    need = list(RULE_PLACE) + [PHQ_B]
    a = ages[(ages["calendar"] == calendar) & (ages["baseline_weeks"] == L)].set_index("series")
    num = {}
    for s in need:
        if s not in a.index:
            return dict(verdict=NOT_SETTLED, reason=f"no row for {s}", numbers={}, calendar=calendar)
        r = a.loc[s]
        num[s] = dict(age=r["expiry_age"], lo=r["expiry_lo"], hi=r["expiry_hi"],
                      lo_code=r["expiry_lo_code"], hi_code=r["expiry_hi_code"],
                      n_people=int(r["n_people"]), last_gap=int(r["last_gap_evaluated"]),
                      blank=bool(r["blank"]))
    bad = [s for s in need if num[s]["blank"] or not np.isfinite(num[s]["lo_code"])]
    if bad:
        return dict(verdict=NOT_SETTLED, numbers=num, calendar=calendar,
                    reason="blank row for " + ", ".join(bad))
    short = [s for s in need if num[s]["last_gap"] < age + RUN_LENGTH - 1]
    if short:
        return dict(verdict=NOT_SETTLED, numbers=num, calendar=calendar,
                    reason=f"the slope curve cannot be read up to gap {age + RUN_LENGTH - 1} for "
                           + ", ".join(short))
    v, d, p = (num[s] for s in need)
    supports = (v["hi_code"] < age) and (d["hi_code"] < age) and (p["lo_code"] > age)
    against = (v["lo_code"] > age) or (d["lo_code"] > age) or (p["hi_code"] < age)
    if supports and against:        # cannot happen; kept as a guard
        raise AssertionError("N4 rule: both conditions hold")
    if supports:
        why = (f"both place-feature upper bounds are below {age} weeks and the PHQ-4 lower bound "
               f"is above {age} weeks")
        return dict(verdict=SUPPORTS, reason=why, numbers=num, calendar=calendar)
    if against:
        parts = []
        if v["lo_code"] > age:
            parts.append(f"the lower bound for locations visited is above {age} weeks")
        if d["lo_code"] > age:
            parts.append(f"the lower bound for distance is above {age} weeks")
        if p["hi_code"] < age:
            parts.append(f"the upper bound for the PHQ-4 is below {age} weeks")
        return dict(verdict=AGAINST, reason="; ".join(parts), numbers=num, calendar=calendar)
    parts = []
    if not v["hi_code"] < age:
        parts.append(f"the upper bound for locations visited is not below {age} weeks")
    if not d["hi_code"] < age:
        parts.append(f"the upper bound for distance is not below {age} weeks")
    if not p["lo_code"] > age:
        parts.append(f"the lower bound for the PHQ-4 is not above {age} weeks")
    return dict(verdict=NOT_SETTLED, reason="; ".join(parts) + "; no condition against the reading holds",
                numbers=num, calendar=calendar)


# ==========================================================================
# N5: headroom, out of sample
# ==========================================================================
def kalman_one_step(params: Dict[str, float], weeks: np.ndarray, value: np.ndarray,
                    n_ans: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """One-step forecasts of the section 5 model with FIXED parameters.

    weeks, value: (people, T) answered weeks in order (pads at the end);
    value is centred.  Returns (pred, F), both (people, T): pred[i, j] is the
    expected value of answer j given answers 0..j-1 of the same person (0 for
    j = 0, the prior mean) and F[i, j] its forecast variance.  The state is
    (u, a, s); between two answers g weeks apart the exact g-step transition
    phi**g is used, as in statespace._BatchFilter.  Nothing at or after
    answer j enters pred[i, j]."""
    vu, va, vs, ve = (float(params[k]) for k in ("var_u", "var_a", "var_s", "var_e"))
    pa, ps = float(params["phi_a"]), float(params["phi_s"])
    n, T = value.shape
    x = np.zeros((n, 3))
    P = np.broadcast_to(np.diag([vu, va, vs]), (n, 3, 3)).copy()
    pred = np.full((n, T), np.nan)
    F = np.full((n, T), np.nan)
    for j in range(T):
        valid = j < n_ans
        if j:
            g = np.where(valid, weeks[:, j] - weeks[:, j - 1], 1).astype(float)
            if np.any(g < 1):
                raise ValueError("answered weeks must be strictly increasing")
            ta, ts = pa ** g, ps ** g
            Tv = np.stack([np.ones(n), ta, ts], axis=1)
            x = x * Tv
            P = P * Tv[:, :, None] * Tv[:, None, :]
            P[:, 1, 1] += va * (1.0 - ta * ta)
            P[:, 2, 2] += vs * (1.0 - ts * ts)
        Pz = P.sum(axis=2)
        Fj = Pz.sum(axis=1) + ve
        pj = x.sum(axis=1)
        pred[valid, j] = pj[valid]
        F[valid, j] = Fj[valid]
        v = np.where(valid, np.where(valid, value[:, j], 0.0) - pj, 0.0)
        Kg = Pz * (valid / Fj)[:, None]
        x = x + Kg * v[:, None]
        P = P - Kg[:, :, None] * Pz[:, None, :]
    return pred, F


def n5_fit_frame(panel: "mf.Panel", fit_t: np.ndarray) -> Tuple[pd.DataFrame, np.ndarray]:
    """The rows the state-space model is fitted on: the fitting part only.
    Returns (long frame uid/week/value centred on the cohort's fitting-part
    mean, level per person = that cohort mean).  Scored weeks do not enter."""
    fi, fr = np.nonzero(fit_t)
    coh = np.asarray(panel.cohort)
    d = pd.DataFrame({"uid": fi, "week": panel.weeks[fi, fr], "value": panel.value[fi, fr],
                      "cohort": coh[fi]})
    cm = d.groupby("cohort")["value"].mean()
    d["value"] = d["value"] - d["cohort"].map(cm)
    level = pd.Series(coh).map(cm).to_numpy(float)
    if not np.all(np.isfinite(level)):
        raise ValueError("a cohort has no fitting-part answer")
    return d[["uid", "week", "value"]], level


def n5_fit(panel: "mf.Panel", fit_t: np.ndarray):
    """Section 5 model fitted ONCE on the fitting parts (statespace.fit_statespace,
    centred on the cohort's fitting-part mean, no week effect: the week level
    of a scored week is not known from earlier answers)."""
    d, level = n5_fit_frame(panel, fit_t)
    fit = ss.fit_statespace(d, week_effect=None, robust=False)
    return fit, level


def n5_rows(pw: pd.DataFrame, answers: pd.DataFrame, log=print) -> Dict:
    """Targets and the three predictions for every target week of Module F's
    panel (weekly asking, k = 1, offset 0).  Person-level; stays in memory."""
    ans = mb.prepare_long(pw, main_only=True, drop_post_commencement=True)      # as module_f._answers
    panel = mf.build_panel(ans)
    uniq = np.array(sorted(ans["uid"].unique()))
    masks = mf.split_masks(panel, mf.KS)                                        # F4
    fit_t, _, score_t = masks
    res = mf.run_schedule(panel, 1, 0, masks, sensing=False, ks=mf.KS, return_predictions=True)
    ii, rr = res["ii"], res["rr"]
    # (ii) state-space one-step forecast, parameters from the fitting parts only
    fit, level = n5_fit(panel, fit_t)
    pred, _ = kalman_one_step(fit.params, panel.weeks, panel.value - level[:, None], panel.n_ans)
    p_ss = pred[ii, rr] + level[ii]
    # (iii) second answer of the same ISO week (B2), post-commencement weeks dropped (B20)
    post = pw.loc[pw["post_commencement"].astype(bool), ["uid", "week_start"]]
    sw = mb.same_week_pairs(answers, people=set(uniq), exclude_weeks=post)
    right = pd.DataFrame({"i": pd.Index(uniq).get_indexer(sw["uid"]),
                          "week": mb.week_index(sw["week_start"]) if len(sw) else np.zeros(0, np.int64),
                          "first": sw["x"].to_numpy(float), "second": sw["y"].to_numpy(float)})
    left = pd.DataFrame({"i": ii, "week": panel.weeks[ii, rr]})
    j = left.merge(right, on=["i", "week"], how="left", validate="one_to_one")
    second = j["second"].to_numpy(float)
    y = panel.value[ii, rr]
    has = np.isfinite(second)
    info = dict(n5_people_set=int(panel.n), n5_ewm_lambda=float(res["info"]["lam"]),
                n5_fit_rows=int(res["is_fit"].sum()), n5_scored_rows=int(res["is_sc"].sum()),
                n5_scored_rows_with_pair=int((has & res["is_sc"]).sum()),
                n5_same_week_pairs_all=int(len(sw)),
                n5_pairs_first_answer_differs_from_week_table=int(np.sum(has & (j["first"].to_numpy(float) != y))),
                n5_ss_fit_rows=int(fit.n_obs), n5_ss_fit_people=int(fit.n_people),
                n5_ss_converged=bool(fit.converged), n5_ss_at_bound=";".join(fit.at_bound),
                n5_ss_loglik=float(fit.loglik))
    info.update({f"n5_ss_{k}": float(v) for k, v in fit.params.items()})
    return dict(i=ii, rank=rr, y=y, p_ewm=res["level"], p_ss=p_ss, second=second,
                is_fit=res["is_fit"], is_sc=res["is_sc"], n=panel.n, info=info)


def _sums6(x, y, i, N: int) -> np.ndarray:
    """Per-person sums (N, 6): n, sx, sy, sxx, syy, sxy; x = predictor, y = target."""
    cols = [np.ones_like(x, dtype=float), x, y, x * x, y * y, x * y]
    return np.stack([np.bincount(i, weights=c, minlength=N) for c in cols], axis=1)


def r_stats(S: np.ndarray) -> Dict[str, np.ndarray]:
    """From sums (..., 6): Pearson r, its square, and the skill R-squared
    1 - sum (y - x)^2 / sum (y - mean y)^2 of x used as the prediction of y."""
    n, sx, sy, sxx, syy, sxy = (S[..., i] for i in range(6))
    with np.errstate(all="ignore"):
        inv = np.where(n > 0, 1.0 / np.where(n > 0, n, 1.0), 0.0)
        cxy, cxx, cyy = sxy - sx * sy * inv, sxx - sx * sx * inv, syy - sy * sy * inv
        ok = (n >= 3) & (cxx > 0) & (cyy > 0)
        r = np.where(ok, cxy / np.sqrt(cxx * cyy), np.nan)
        skill = np.where(ok, 1.0 - (syy - 2.0 * sxy + sxx) / cyy, np.nan)
    return dict(r=r, r2=r * r, skill_r2=skill)


def _blank(n_people: int, n_pairs: int) -> Dict:
    """Blank flag of an N5 row: fewer than 10 people or fewer than 30 pairs."""
    why = (f"fewer than {MIN_PEOPLE} people" if n_people < MIN_PEOPLE
           else f"fewer than {MIN_PAIRS} pairs" if n_pairs < MIN_PAIRS else "")
    return dict(blank=bool(why), blank_reason=why)


def run_n5(pw: pd.DataFrame, answers: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED,
           log=print, rows: Optional[Dict] = None) -> Dict:
    """N5.  The state-space model and the EWM weight are fitted once; the
    bootstrap resamples people's (prediction, target) pairs with both held
    fixed.  One draw matrix serves every quantity, so differences are paired."""
    R = n5_rows(pw, answers, log) if rows is None else rows
    N = R["n"]
    C = mc.draw_matrix(N, n_boot, seed)
    i, y = R["i"], R["y"]
    sc = R["is_sc"]
    pair = sc & np.isfinite(R["second"])
    sets = {W_ALL: sc, W_PAIR: pair}
    preds = {P_EWM: R["p_ewm"], P_SS: R["p_ss"], P_SECOND: R["second"]}
    # the better of (i) and (ii), chosen on the fitting part by Pearson r (ties: EWM)
    fit_r = {p: float(r_stats(_sums6(preds[p][R["is_fit"]], y[R["is_fit"]], i[R["is_fit"]], N).sum(0))["r"])
             for p in (P_EWM, P_SS)}
    best = P_SS if fit_r[P_SS] > fit_r[P_EWM] else P_EWM
    est, drw, cnt = {}, {}, {}
    for p, x in preds.items():
        for w, m in sets.items():
            if p == P_SECOND and w == W_ALL:
                continue
            S = _sums6(x[m], y[m], i[m], N)
            est[(p, w)] = {k: float(v) for k, v in r_stats(S.sum(0)).items()}
            drw[(p, w)] = r_stats(C @ S)
            cnt[(p, w)] = (int(m.sum()), int((S[:, 0] > 0).sum()))
    info = dict(R["info"])
    info.update(n5_r_fitting_part_ewm=fit_r[P_EWM], n5_r_fitting_part_statespace=fit_r[P_SS],
                n5_better_on_fitting_part=best, n5_people_scored=cnt[(P_EWM, W_ALL)][1],
                n5_people_with_scored_pair=cnt[(P_SECOND, W_PAIR)][1])
    log(f"N5 fit: {info}")
    prow = []
    for (p, w), e in est.items():
        nw, npl = cnt[(p, w)]
        row = dict(predictor=p, weeks=w, r=np.nan, r_lo=np.nan, r_hi=np.nan, r2=np.nan, r2_lo=np.nan,
                   r2_hi=np.nan, skill_r2=np.nan, skill_r2_lo=np.nan, skill_r2_hi=np.nan,
                   n_weeks=nw, n_people=npl, n_people_set=N,
                   better_on_fitting_part=bool(p == best), **_blank(npl, nw))
        if not row["blank"]:
            for k in ("r", "r2", "skill_r2"):
                lo, hi = _ci(drw[(p, w)][k])
                row.update({k: e[k], k + "_lo": lo, k + "_hi": hi})
        prow.append(row)
    drow = []

    def diff(quantity, a, b, fa, fb, deciding=False):
        """estimate fa(a) - fb(b) with its paired interval."""
        ea, eb = est[a][fa], est[b][fb]
        d = drw[a][fa] - drw[b][fb]
        npl = min(cnt[a][1], cnt[b][1])
        row = dict(quantity=quantity, minuend=f"{fa} of {a[0]} on {a[1]}",
                   subtrahend=f"{fb} of {b[0]} on {b[1]}", estimate=np.nan, lo=np.nan, hi=np.nan,
                   n_weeks_minuend=cnt[a][0], n_weeks_subtrahend=cnt[b][0], n_people=npl,
                   n_people_set=N, decides_rule=bool(deciding),
                   **_blank(npl, min(cnt[a][0], cnt[b][0])))
        if not row["blank"]:
            lo, hi = _ci(d)
            row.update(estimate=ea - eb, lo=lo, hi=hi)
        drow.append(row)

    third = (P_SECOND, W_PAIR)
    diff("r(iii) - r(better of i and ii); history scored on all scored weeks", third, (best, W_ALL),
         "r", "r", deciding=True)
    diff("r(iii) - r(better of i and ii); both on scored weeks with a same-week pair", third,
         (best, W_PAIR), "r", "r")
    for p in (P_EWM, P_SS):
        for w in (W_ALL, W_PAIR):
            diff(f"r(iii) - r({p}); history on {w}", third, (p, w), "r", "r")
    diff("headroom: r(iii) as the largest R-squared - R-squared(better of i and ii); all scored weeks",
         third, (best, W_ALL), "r", "r2")
    diff("headroom: r(iii) as the largest R-squared - R-squared(better of i and ii); scored weeks with a pair",
         third, (best, W_PAIR), "r", "r2")
    diff("r(statespace_one_step) - r(ewm_level); all scored weeks", (P_SS, W_ALL), (P_EWM, W_ALL), "r", "r")
    out = dict(predictors=pd.DataFrame(prow), differences=pd.DataFrame(drow), info=info, best=best)
    out["verdict"] = n5_verdict(out["differences"])
    return out


def n5_verdict(differences: pd.DataFrame, margin: float = N5_MARGIN) -> Dict:
    """Amendment 2, N5 rule on the difference r(iii) - r(better of i and ii).
    Supports: the upper bound is below 0.10.  Counts against: the lower bound
    is above 0.10.  Anything else or a blank row: not settled."""
    d = differences[differences["decides_rule"].astype(bool)]
    if len(d) != 1:
        return dict(verdict=NOT_SETTLED, reason="no deciding row", numbers={})
    r = d.iloc[0]
    num = dict(estimate=float(r["estimate"]), lo=float(r["lo"]), hi=float(r["hi"]),
               n_people=int(r["n_people"]), n_weeks_pairs=int(r["n_weeks_minuend"]),
               n_weeks_history=int(r["n_weeks_subtrahend"]))
    if bool(r["blank"]) or not (np.isfinite(num["lo"]) and np.isfinite(num["hi"])):
        return dict(verdict=NOT_SETTLED, numbers=num,
                    reason="blank row (" + (str(r["blank_reason"]) or "no interval") + " with a scored same-week pair)")
    if num["hi"] < margin:
        return dict(verdict=SUPPORTS, numbers=num, reason=f"the upper bound is below {margin:.2f}")
    if num["lo"] > margin:
        return dict(verdict=AGAINST, numbers=num, reason=f"the lower bound is above {margin:.2f}")
    return dict(verdict=NOT_SETTLED, numbers=num, reason=f"the interval contains {margin:.2f}")


# ==========================================================================
# simulated tables with the real layout (NO real data)
# ==========================================================================
REAL_PW_COLUMNS = [
    "uid", "week_start", "iso_year", "iso_week", "study_week", "cohort", "cohort_fit", "class_year",
    "acad_year", "term", "term_season", "term_phase", "week_of_term", "days_in_term", "days_exam",
    "days_break", "period", "period_boundary_week", "post_commencement", "is_ios", "is_ios_mixed_week",
    "platform_switch", "platform_group", "n_platform_switches", "has_phq4", "n_phq4_answers",
    "date_first_answer", "phq4_total_first", "phq4_anx_first", "phq4_dep_first", "phq4_total_mean_week",
    "phq4_score_stored_first", "stored_total_mismatch", "stored_total_mismatch_first", "has_sensing",
    "n_sensing_days", "sleep_duration_mean", "unlock_duration_ep_0_mean", "unlock_num_ep_0_mean",
    "act_still_ep_0_mean", "loc_dist_ep_0_mean", "loc_visit_num_ep_0_mean", "n_days_sleep_duration",
    "n_days_unlock_duration_ep_0", "n_days_unlock_num_ep_0", "n_days_act_still_ep_0",
    "n_days_loc_dist_ep_0", "n_days_loc_visit_num_ep_0", "quality_activity_mean", "quality_loc_mean",
    "n_days_quality_activity_gt0", "n_days_quality_loc_gt0", "on_campus", "on_campus_share",
    "on_campus_days", "on_campus_known_days", "within_5mi_all_day_days", "flag_week_ge4_sensing_days",
    "n_answered_weeks_person", "flag_person_ge52_answered_weeks", "flag_person_ge104_answered_weeks",
    "in_demographics"]
REAL_PD_COLUMNS = [
    "uid", "day", "week_start", "is_ios", "platform_switch_day", "sleep_duration",
    "unlock_duration_ep_0", "unlock_num_ep_0", "act_still_ep_0", "loc_dist_ep_0", "loc_visit_num_ep_0",
    "quality_activity", "quality_loc", "loc_max_dis_from_campus_ep_0", "campus_place_hours",
    "on_campus_day", "within_5mi_all_day"]
REAL_ANS_COLUMNS = ["uid", "date", "week_start", "phq4_1", "phq4_2", "phq4_3", "phq4_4", "phq4_anx",
                    "phq4_dep", "phq4_total", "phq4_score_stored", "stored_total_mismatch"]
SIM_SERIES = tuple(mc.FEATURES) + ("phq4",)


def _world(name: str, vu: float, va: float, vs: float, ve: float, half_life: float = 52.0,
           phi_s: float = 0.6) -> sim.World:
    return sim.World(name, vu, va, vs, ve, float(0.5 ** (1.0 / half_life)) if va > 0 else 0.0, phi_s)


def sim_worlds(scenario: str = "reading") -> Dict[str, sim.World]:
    """Worlds per series for two planted scenarios.

    'reading': the PHQ-4 has a large stable part (a 4-week baseline keeps a
    slope above 0.5 at every gap) and is predictable from its history; the two
    place features are mostly fast change and error (they expire within a few
    weeks).  'against': the two place features are stable traits (never
    expire) and the PHQ-4 is dominated by a week-specific state that a second
    answer in the same week shares but history cannot forecast."""
    stable = _world("stable", 0.45, 0.20, 0.15, 0.20, 52.0, 0.6)
    mid = _world("mid", 0.25, 0.15, 0.30, 0.30, 26.0, 0.6)
    w = {s: mid for s in SIM_SERIES}
    w["unlock_duration_ep_0"] = w["unlock_num_ep_0"] = stable
    if scenario == "reading":
        w["phq4"] = stable
        w["loc_dist_ep_0"] = w["loc_visit_num_ep_0"] = _world("fast", 0.10, 0.0, 0.50, 0.40, 52.0, 0.7)
    elif scenario == "against":
        w["phq4"] = _world("weekly state", 0.25, 0.0, 0.55, 0.20, 52.0, 0.15)
        w["loc_dist_ep_0"] = w["loc_visit_num_ep_0"] = _world("trait", 0.70, 0.0, 0.0, 0.30)
    else:
        raise ValueError("scenario must be 'reading' or 'against'")
    return w


def _nullable(values, present, dtype: str):
    """Nullable integer array: ``values`` where ``present``, empty elsewhere."""
    a = pd.array(np.where(present, values, 0).astype(dtype.lower()), dtype=dtype)
    a[~np.asarray(present, bool)] = pd.NA
    return a


def sim_terms() -> pd.DataFrame:
    """A synthetic term calendar with the columns of calendar_terms.csv
    (four terms a year, 2017 to 2022; not the registrar's dates)."""
    cols = ["row_type", "term", "season", "registrar_calendar_year", "classes_begin", "classes_end",
            "exam_begin", "exam_end", "event_date", "event_label", "source_url", "source_retrieval", "note"]
    spec = (("W", "winter", "01-04", "03-08", "03-10", "03-14"), ("S", "spring", "03-27", "05-31", "06-02", "06-06"),
            ("X", "summer", "06-22", "08-24", "08-26", "08-30"), ("F", "fall", "09-11", "11-15", "11-17", "11-22"))
    rows = []
    for y in range(2017, 2023):
        for code, season, cb, ce, eb, ee in spec:
            if (y == 2017 and code in "WS") or (y == 2022 and code == "F"):
                continue
            ay = f"{y}-{(y + 1) % 100:02d}" if code in "XF" else f"{y - 1}-{y % 100:02d}"
            rows.append(dict(row_type="term", term=f"{y}{code}", season=season, registrar_calendar_year=ay,
                             classes_begin=f"{y}-{cb}", classes_end=f"{y}-{ce}", exam_begin=f"{y}-{eb}",
                             exam_end=f"{y}-{ee}", note="SIMULATED calendar"))
    rows.append(dict(row_type="event", event_date="2020-03-16", event_label="remote instruction begins",
                     note="SIMULATED calendar"))
    return pd.DataFrame(rows, columns=cols)


def simulate_tables(seed: int = 0, n_per_cohort: int = 110, scenario: str = "reading",
                    worlds: Optional[Dict[str, sim.World]] = None, mu_sd: float = 0.3,
                    android_offset: float = 1.0, n_android: int = 10, n_switch: int = 6,
                    p_answer: float = 0.78, p_second: float = 0.33, p_sensing: float = 0.93,
                    p_complete: float = 0.8, floor: bool = True) -> Dict[str, pd.DataFrame]:
    """Simulated person_week, person_day, phq4_answers and calendar tables
    with the real columns and dtypes (docs/stage0/table_recipe.md).

    Built from the study's simulators: latent weekly series from
    sim.simulate_panel (one sim.World per series, see sim_worlds), the 0-12
    floor from sim.PHQ4Transform, term fields from module_e.sim_calendar on a
    synthetic term table.  Each cohort shares a slow calendar wave (sd
    ``mu_sd``) in every series; Android weeks carry ``android_offset`` in
    every feature.  The second answer of a week shares the week's error-free
    level with the first and has its own error.  Ids are random 32-character
    hex strings (to exercise the leak checks)."""
    from scipy.signal import lfilter
    from . import module_e as me
    rng = np.random.default_rng(seed)
    W_ = dict(sim_worlds(scenario))
    W_.update(worlds or {})
    terms = sim_terms()
    tt = terms[terms["row_type"] == "term"]
    tr = sim.PHQ4Transform.from_shares()
    hexd = np.array(list("0123456789abcdef"))
    pws, pds, anss = [], [], []
    for c, start in ((2017, "2017-09-11"), (2018, "2018-09-10")):
        n = int(n_per_cohort)
        comm = mb.COMMENCEMENT[c]
        ws = pd.date_range(start, comm + pd.Timedelta(days=14), freq="W-MON")
        nW = len(ws)
        cal = me.sim_calendar(ws, tt)
        uid = np.array(["".join(rng.choice(hexd, 32)) for _ in range(n)])
        grp = np.array(["android_only"] * n_android + ["switcher"] * n_switch
                       + ["ios_only"] * (n - n_android - n_switch))[:n]
        last = np.where(rng.random(n) < p_complete, nW, rng.integers(20, nW, n))
        inside = np.arange(nW)[None, :] < last[:, None]
        # platform by day: switchers move from iPhone to Android at day 3 of a mid week
        sw_week = np.where(grp == "switcher", np.minimum(last, nW) // 2, -1)
        day_no = np.arange(nW)[:, None] * 7 + np.arange(7)[None, :]                # (W, 7)
        ios_d = np.repeat((grp != "android_only")[:, None, None], nW, axis=1).repeat(7, axis=2)
        is_sw = grp == "switcher"
        ios_d[is_sw] = day_no[None, :, :] < (sw_week[is_sw] * 7 + 3)[:, None, None]

        def wave():
            m = lfilter([1.0], [1.0, -0.9], rng.standard_normal(nW))
            return (m - m.mean()) / m.std() * mu_sd if mu_sd > 0 else np.zeros(nW)

        # ---- PHQ-4: error-free level + one error per answer
        w = W_["phq4"]
        true = sim.simulate_panel(sim.World(w.name, w.var_u, w.var_a, w.var_s, 0.0, w.phi_a, w.phi_s),
                                  n, nW, rng) + wave()[None, :]
        z1 = true + rng.standard_normal((n, nW)) * np.sqrt(w.var_e)
        z2 = true + rng.standard_normal((n, nW)) * np.sqrt(w.var_e)
        y1, y2 = (tr(z1), tr(z2)) if floor else (z1, z2)
        has1 = inside & (rng.random((n, nW)) < p_answer)
        has2 = has1 & (rng.random((n, nW)) < p_second)
        d1 = rng.integers(0, 4, (n, nW))
        d2 = d1 + rng.integers(1, 4, (n, nW))
        # ---- sensing days
        sens_w = inside & (rng.random((n, nW)) < p_sensing)
        full = rng.random((n, nW)) < 0.85
        sens_d = sens_w[:, :, None] & (full[:, :, None] | (rng.random((n, nW, 7)) < 0.5))
        block = rng.random((n, nW)) < 0.08                                          # weeks without location
        loc_ok = sens_d & ~block[:, :, None]
        ok = {f: sens_d for f in mc.FEATURES}
        ok["loc_dist_ep_0"] = loc_ok & (rng.random((n, nW, 7)) < 0.88)
        ok["loc_visit_num_ep_0"] = loc_ok & (rng.random((n, nW, 7)) < 0.90)
        daily = {}
        for f in mc.FEATURES:
            zf = sim.simulate_panel(W_[f], n, nW, rng) + wave()[None, :]
            lat = zf[:, :, None] + android_offset * (~ios_d) + 0.5 * rng.standard_normal((n, nW, 7))
            if f == "sleep_duration":
                v = 7.0 + 1.0 * lat
            elif f == "unlock_duration_ep_0":
                v = 9000.0 + 2500.0 * lat
            elif f == "unlock_num_ep_0":
                v = np.rint(80.0 + 20.0 * lat)
            elif f == "act_still_ep_0":
                v = np.rint(40000.0 + 6000.0 * lat)
            elif f == "loc_dist_ep_0":
                v = np.expm1(8.5 + 1.0 * lat)
                v[rng.random(v.shape) < 0.0005] = 5.0e10                              # above the B13 cap
            else:
                v = np.rint(8.0 + 2.0 * lat)
            daily[f] = np.where(ok[f], v, np.nan)
        on_known = ok["loc_dist_ep_0"]
        remote = (cal["period"].to_numpy() == "remote")[None, :, None]
        on_day = np.where(on_known, rng.random((n, nW, 7)) < np.where(remote, 0.2, 0.8), False)
        near = on_day & (rng.random((n, nW, 7)) < 0.7)
        q_act = np.where(sens_d, rng.integers(10, 25, (n, nW, 7)), 0)
        q_loc = np.where(loc_ok, rng.integers(8, 25, (n, nW, 7)), 0)
        # ---- person_week
        nd = {f: np.isfinite(daily[f]).sum(axis=2) for f in mc.FEATURES}
        n_sens = sens_d.sum(axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            wmean = {f: np.where(nd[f] > 0, np.nansum(daily[f], axis=2) / np.maximum(nd[f], 1), np.nan)
                     for f in mc.FEATURES}
            n_ios = (ios_d & sens_d).sum(axis=2)
            is_ios_w = np.where(n_sens > 0, (n_ios * 2 >= n_sens).astype(float), np.nan)
            mixed = (n_ios > 0) & (n_ios < n_sens)
            known = on_known.sum(axis=2)
            on_days = on_day.sum(axis=2)
            share = np.where(known > 0, on_days / np.maximum(known, 1), np.nan)
            qa = np.where(n_sens > 0, q_act.sum(axis=2) / np.maximum(n_sens, 1), np.nan)
            ql = np.where(n_sens > 0, q_loc.sum(axis=2) / np.maximum(n_sens, 1), np.nan)
        keep = has1 | (n_sens > 0)
        ii, ww = np.nonzero(keep)
        first_w = np.where(keep.any(axis=1), keep.argmax(axis=1), 0)
        n_answered = has1.sum(axis=1)
        term = cal["term"].to_numpy()
        phase = cal["term_phase"].to_numpy()
        cb = pd.to_datetime(tt.set_index("term")["classes_begin"])
        cb_week = (cb - pd.to_timedelta(cb.dt.dayofweek, unit="D")).reindex(term).to_numpy()
        wot = ((ws.to_numpy() - cb_week) / np.timedelta64(7, "D")).astype(float) + 1.0
        wot = np.where(phase == "break", np.nan, wot)
        season = pd.Series(term).str[-1].map({"F": "fall", "W": "winter", "S": "spring", "X": "summer"}).to_numpy()
        iso = ws.isocalendar()
        fall_year = np.where(ws.month >= 9, ws.year, ws.year - 1)
        acad = np.array([f"{y}-{(y + 1) % 100:02d}" for y in fall_year])
        tot1 = y1[ii, ww]
        tot2 = y2[ii, ww]
        h1, h2 = has1[ii, ww], has2[ii, ww]
        mism = h1 & (rng.random(len(ii)) < 0.005)
        it = np.clip(np.rint(tot1), 0, 12).astype(int)
        pw = pd.DataFrame({
            "uid": uid[ii], "week_start": ws.to_numpy()[ww],
            "iso_year": iso["year"].to_numpy()[ww].astype(np.int16),
            "iso_week": iso["week"].to_numpy()[ww].astype(np.int8),
            "study_week": (ww - first_w[ii]).astype(np.int16),
            "cohort": np.full(len(ii), c, np.int16), "cohort_fit": "fall_window",
            "class_year": np.minimum(fall_year[ww] - c + 1, 5).astype(np.int8),
            "acad_year": acad[ww], "term": term[ww], "term_season": season[ww], "term_phase": phase[ww],
            "week_of_term": _nullable(np.nan_to_num(wot[ww]), np.isfinite(wot[ww]), "Int16"),
            "days_in_term": np.where(phase[ww] == "in_term", 7, 0).astype(np.int8),
            "days_exam": np.where(phase[ww] == "exam", 7, 0).astype(np.int8),
            "days_break": np.where(phase[ww] == "break", 7, 0).astype(np.int8),
            "period": cal["period"].to_numpy()[ww],
            "period_boundary_week": ws.to_numpy()[ww] == np.datetime64("2020-03-09"),
            "post_commencement": ws.to_numpy()[ww] > np.datetime64(comm),
            "is_ios": _nullable(np.nan_to_num(is_ios_w[ii, ww]), n_sens[ii, ww] > 0, "Int8"),
            "is_ios_mixed_week": mixed[ii, ww],
            "platform_switch": (ww == sw_week[ii]),
            "platform_group": grp[ii],
            "n_platform_switches": (grp[ii] == "switcher").astype(np.int8),
            "has_phq4": h1, "n_phq4_answers": (h1.astype(np.int16) + h2.astype(np.int16)),
            "date_first_answer": np.where(h1, ws.to_numpy()[ww] + d1[ii, ww].astype("timedelta64[D]"),
                                          np.datetime64("NaT")),
            "phq4_total_first": _nullable(it, h1, "Int8") if floor else np.where(h1, tot1, np.nan),
            "phq4_anx_first": _nullable(it - it // 2, h1, "Int8"),
            "phq4_dep_first": _nullable(it // 2, h1, "Int8"),
            "phq4_total_mean_week": np.where(h1, np.where(h2, (tot1 + tot2) / 2.0, tot1), np.nan),
            "phq4_score_stored_first": _nullable(it + mism, h1, "Int16"), "stored_total_mismatch": mism,
            "stored_total_mismatch_first": mism, "has_sensing": n_sens[ii, ww] > 0,
            "n_sensing_days": n_sens[ii, ww].astype(np.int8)})
        for f in mc.FEATURES:
            pw[f + "_mean"] = wmean[f][ii, ww]
        for f in mc.FEATURES:
            pw["n_days_" + f] = nd[f][ii, ww].astype(np.int8)
        pw["quality_activity_mean"] = qa[ii, ww]
        pw["quality_loc_mean"] = ql[ii, ww]
        pw["n_days_quality_activity_gt0"] = n_sens[ii, ww].astype(np.int8)
        pw["n_days_quality_loc_gt0"] = loc_ok.sum(axis=2)[ii, ww].astype(np.int8)
        pw["on_campus"] = _nullable(np.nan_to_num(share[ii, ww]) >= 0.5, known[ii, ww] > 0, "Int8")
        pw["on_campus_share"] = share[ii, ww]
        pw["on_campus_days"] = on_days[ii, ww].astype(np.int8)
        pw["on_campus_known_days"] = known[ii, ww].astype(np.int8)
        pw["within_5mi_all_day_days"] = near.sum(axis=2)[ii, ww].astype(np.int8)
        pw["flag_week_ge4_sensing_days"] = n_sens[ii, ww] >= 4
        pw["n_answered_weeks_person"] = n_answered[ii].astype(np.int16)
        pw["flag_person_ge52_answered_weeks"] = n_answered[ii] >= 52
        pw["flag_person_ge104_answered_weeks"] = n_answered[ii] >= 104
        pw["in_demographics"] = True
        pws.append(pw[REAL_PW_COLUMNS])
        # ---- person_day (one row per sensing day)
        pi, pwk, pdy = np.nonzero(sens_d)
        day = ws.to_numpy()[pwk] + pdy.astype("timedelta64[D]")
        switch_day = (pwk == sw_week[pi]) & (pdy == 3)
        pdf = pd.DataFrame({
            "uid": uid[pi], "day": day, "week_start": ws.to_numpy()[pwk],
            "is_ios": ios_d[pi, pwk, pdy].astype(np.int8), "platform_switch_day": switch_day,
            "sleep_duration": daily["sleep_duration"][pi, pwk, pdy],
            "unlock_duration_ep_0": daily["unlock_duration_ep_0"][pi, pwk, pdy],
            "unlock_num_ep_0": daily["unlock_num_ep_0"][pi, pwk, pdy].astype(np.int64),
            "act_still_ep_0": daily["act_still_ep_0"][pi, pwk, pdy].astype(np.int64),
            "loc_dist_ep_0": daily["loc_dist_ep_0"][pi, pwk, pdy],
            "loc_visit_num_ep_0": daily["loc_visit_num_ep_0"][pi, pwk, pdy],
            "quality_activity": q_act[pi, pwk, pdy].astype(np.int64),
            "quality_loc": q_loc[pi, pwk, pdy].astype(np.int64)})
        kn = on_known[pi, pwk, pdy]
        od = on_day[pi, pwk, pdy]
        nr = near[pi, pwk, pdy]
        pdf["loc_max_dis_from_campus_ep_0"] = np.where(kn, np.where(nr, 2000.0, 60000.0), np.nan)
        pdf["campus_place_hours"] = np.where(od, 6.0, 0.0)
        pdf["on_campus_day"] = _nullable(od, kn, "Int8")
        pdf["within_5mi_all_day"] = _nullable(nr, kn, "Int8")
        pds.append(pdf[REAL_PD_COLUMNS])
        # ---- phq4_answers (every answer)
        for has, tot, dd in ((has1, y1, d1), (has2, y2, d2)):
            ai, aw = np.nonzero(has)
            t = np.clip(np.rint(tot[ai, aw]), 0, 12).astype(np.int8) if floor else tot[ai, aw]
            ti = np.clip(np.rint(tot[ai, aw]), 0, 12).astype(int)
            dep, anx = ti // 2, ti - ti // 2
            mm = rng.random(len(ai)) < 0.005
            anss.append(pd.DataFrame({
                "uid": uid[ai], "date": ws.to_numpy()[aw] + dd[ai, aw].astype("timedelta64[D]"),
                "week_start": ws.to_numpy()[aw],
                "phq4_1": (anx - anx // 2).astype(np.int8), "phq4_2": (anx // 2).astype(np.int8),
                "phq4_3": (dep - dep // 2).astype(np.int8), "phq4_4": (dep // 2).astype(np.int8),
                "phq4_anx": anx.astype(np.int8), "phq4_dep": dep.astype(np.int8), "phq4_total": t,
                "phq4_score_stored": ti.astype(float) + mm, "stored_total_mismatch": mm}))
    pw = pd.concat(pws, ignore_index=True)
    pday = pd.concat(pds, ignore_index=True)
    ans = pd.concat(anss, ignore_index=True).sort_values(["uid", "date"], kind="stable").reset_index(drop=True)
    for t in (pw, pday, ans):
        for col in ("week_start", "day", "date", "date_first_answer"):
            if col in t:
                t[col] = pd.to_datetime(t[col]).astype("datetime64[ns]")
    return {"person_week": pw, "person_day": pday, "phq4_answers": ans[REAL_ANS_COLUMNS],
            "calendar_terms": terms}


def write_simulated(folder: str, tables: Dict[str, pd.DataFrame]) -> None:
    """Write simulated tables under the real file names."""
    os.makedirs(folder, exist_ok=True)
    for name in ("person_week", "person_day", "phq4_answers"):
        tables[name].to_parquet(os.path.join(folder, name + ".parquet"), index=False)
    tables["calendar_terms"].to_csv(os.path.join(folder, "calendar_terms.csv"), index=False)


# ==========================================================================
# loading, outputs, entry point
# ==========================================================================
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_inputs(derived: str, enforce: bool = True) -> Dict[str, str]:
    """SHA-256 of each input table.  With ``enforce`` the three parquet files
    must equal the registered build; a mismatch raises SystemExit."""
    hashes = {}
    for name in list(REGISTERED_SHA256) + ["calendar_terms.csv"]:
        p = os.path.join(derived, name)
        if not os.path.exists(p):
            if name in REGISTERED_SHA256:
                raise SystemExit(f"missing input table: {name}")
            hashes[name] = "not present"
            continue
        hashes[name] = sha256_file(p)
    if enforce:
        bad = [n for n, h in REGISTERED_SHA256.items() if hashes[n] != h]
        if bad:
            raise SystemExit("REFUSED: input table(s) differ from the registered build: " + ", ".join(bad)
                             + ". Nothing was computed.")
    return hashes


def load_tables(derived: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The same reads as module_c.main and module_f.main (their column lists),
    plus the answer table as Module B reads it."""
    pw = pd.read_parquet(os.path.join(derived, "person_week.parquet"), columns=PW_COLS)
    pday = pd.read_parquet(os.path.join(derived, "person_day.parquet"), columns=PD_COLS)
    ans = pd.read_parquet(os.path.join(derived, "phq4_answers.parquet"), columns=ANS_COLS)
    return pw, pday, ans


def run_pipeline(pw: pd.DataFrame, pday: pd.DataFrame, answers: pd.DataFrame, n_boot: int = N_BOOT,
                 seed: int = SEED, log=print) -> Dict:
    """N4 then N5 on the three tables; aggregate tables only."""
    n4 = run_n4(pw, pday, n_boot=n_boot, seed=seed, log=log)
    n5 = run_n5(pw, answers, n_boot=n_boot, seed=seed, log=log)
    return dict(n4=n4, n5=n5)


_ID_NAMES = ("uid", "user_id", "userid", "pid", "participant", "participant_id", "person", "person_id", "id")
N4_STATS = ["slope", "slope_lo", "slope_hi", "r", "var_ratio", "var_ratio_lo", "var_ratio_hi"]
AGE_STATS = ["expiry_age", "expiry_lo", "expiry_hi", "expiry_age_code", "expiry_lo_code", "expiry_hi_code",
             "share_draws_beyond"]
N5_STATS = ["r", "r_lo", "r_hi", "r2", "r2_lo", "r2_hi", "skill_r2", "skill_r2_lo", "skill_r2_hi"]
DIFF_STATS = ["estimate", "lo", "hi"]


def check_aggregate(tab: pd.DataFrame, stats: Sequence[str]) -> None:
    """Refuse a table that has an identifier column, a 32-character hex
    string, no n_people column, or a statistic on fewer than 10 people."""
    mc.check_aggregate(tab)
    if any(str(c).lower() in _ID_NAMES for c in tab.columns):
        raise ValueError("person identifier column in output")
    if "n_people" not in tab.columns:
        raise ValueError("output table without n_people")
    small = tab["n_people"].to_numpy(float) < MIN_PEOPLE
    for c in stats:
        v = tab.loc[small, c]
        filled = v.notna() & (v.astype(str) != "")
        if filled.any():
            raise ValueError(f"statistic {c} on fewer than {MIN_PEOPLE} people")


def _f(x, d: int = 3) -> str:
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def n4_markdown(n4: Dict, info: Dict) -> str:
    v, vb = n4["verdict"], n4["verdict_beside"]
    ages, cur = n4["ages"], n4["curves"]
    L = ["# N4 verdict: expiry ages for multi-week baselines (Amendment 2, exploratory)", "",
         f"**Verdict: {v['verdict']}.** {v['reason'][:1].upper() + v['reason'][1:]}.", "",
         f"Rule (Amendment 2, N4, at L = {RULE_L}, shared calendar removed by B14). Supports the reading: the upper "
         f"bounds for locations visited and for distance are below {RULE_AGE} weeks, and the lower bound for the "
         f"PHQ-4 is above {RULE_AGE} weeks. Counts against the reading: the lower bound for either place feature is "
         f"above {RULE_AGE} weeks, or the upper bound for the PHQ-4 is below {RULE_AGE} weeks. Any other result is "
         "not settled.", "",
         f"The expiry age A(L) is the first gap at which the slope of the target week on the baseline mean is below "
         f"{SLOPE_LIMIT} for {RUN_LENGTH} consecutive gaps (gaps 1 to {GAPS[-1]}). Intervals are the 2.5th and "
         f"97.5th percentile of the ages over {info.get('n_boot')} person-bootstrap draws; \"beyond {GAPS[-1]}\" "
         "counts as larger than any number.", "",
         "## Deciding numbers", "",
         "| Series | A(4), weeks | 95% interval | draws beyond 156 | people | slope at gap 1 | gap 13 | gap 26 | gap 52 |",
         "|---|---|---|---|---|---|---|---|---|"]

    def slope_cell(series, cal, g):
        r = cur[(cur["series"] == series) & (cur["calendar"] == cal) & (cur["baseline_weeks"] == RULE_L)
                & (cur["gap"] == g)]
        if len(r) == 0 or not np.isfinite(r["slope"].iloc[0]):
            return "blank"
        r = r.iloc[0]
        return f"{r['slope']:.3f} ({r['slope_lo']:.3f} to {r['slope_hi']:.3f})"

    def age_rows(cal):
        out = []
        for s in list(RULE_PLACE) + [PHQ_B]:
            r = ages[(ages["series"] == s) & (ages["calendar"] == cal) & (ages["baseline_weeks"] == RULE_L)]
            if len(r) == 0:
                continue
            r = r.iloc[0]
            if r["blank"]:
                out.append(f"| {N4_LABELS[s]} | blank | blank | | {int(r['n_people'])} | | | | |")
                continue
            out.append(f"| {N4_LABELS[s]} | {r['expiry_age']} | {r['expiry_lo']} to {r['expiry_hi']} | "
                       f"{r['share_draws_beyond']:.3f} | {int(r['n_people'])} | "
                       + " | ".join(slope_cell(s, cal, g) for g in (1, 13, 26, 52)) + " |")
        return out

    L += age_rows(CAL_REMOVED)
    L += ["", "## Beside: shared calendar kept (does not decide)", "",
          f"The same rule on the series without B14 gives: {vb['verdict']} ({vb['reason']}).", "",
          "| Series | A(4), weeks | 95% interval | draws beyond 156 | people | slope at gap 1 | gap 13 | gap 26 | gap 52 |",
          "|---|---|---|---|---|---|---|---|---|"]
    L += age_rows(CAL_KEPT)
    L += ["", "## All expiry ages", "",
          "| Series | calendar | L | A(L), weeks | 95% interval | people | last gap read |", "|---|---|---|---|---|---|---|"]
    for _, r in ages.iterrows():
        a = "blank" if r["blank"] else r["expiry_age"]
        iv = "blank" if r["blank"] else f"{r['expiry_lo']} to {r['expiry_hi']}"
        L.append(f"| {r['label']} | {r['calendar']} | {int(r['baseline_weeks'])} | {a} | {iv} | "
                 f"{int(r['n_people'])} | {int(r['last_gap_evaluated'])} |")
    L += ["", "Sets: " + ", ".join(f"{k} = {val}" for k, val in n4["counts"].items()) + ".",
          "The PHQ-4 row on Module C's set is reported beside the deciding row and does not enter the rule.",
          "", "## Run record", ""] + [f"- {k}: {val}" for k, val in info.items()]
    return "\n".join(L) + "\n"


def n5_markdown(n5: Dict, info: Dict) -> str:
    v = n5["verdict"]
    num = v.get("numbers", {})
    fi = n5["info"]
    L = ["# N5 verdict: headroom, out of sample (Amendment 2, exploratory)", "",
         f"**Verdict: {v['verdict']}.** {v['reason'][:1].upper() + v['reason'][1:]}.", "",
         f"Rule (Amendment 2, N5). The quantity is r(iii) minus r of the better of (i) and (ii), the better one "
         f"chosen on the fitting part. Supports the reading: the upper bound is below {N5_MARGIN:.2f}. Counts "
         f"against the reading: the lower bound is above {N5_MARGIN:.2f}. Any other result is not settled.", "",
         "## Deciding numbers", ""]
    if num:
        L += [f"- r(iii) - r(better): {_f(num['estimate'])} (95% interval {_f(num['lo'])} to {_f(num['hi'])}).",
              f"- People with a scored same-week pair: {num['n_people']}. Scored weeks with a pair: "
              f"{num['n_weeks_pairs']}. Scored weeks for the history predictor: {num['n_weeks_history']}."]
    L += [f"- Better of (i) and (ii) on the fitting part: {n5['best']} (Pearson r on fitting-part targets: EWM "
          f"{_f(fi['n5_r_fitting_part_ewm'], 4)}, state-space {_f(fi['n5_r_fitting_part_statespace'], 4)}).",
          f"- EWM weight chosen on the fitting part: {fi['n5_ewm_lambda']:.2f}.",
          "- State-space parameters fitted on the fitting parts only: "
          + ", ".join(f"{k} = {fi['n5_ss_' + k]:.4g}" for k in ss.PARAM_NAMES)
          + f" ({fi['n5_ss_fit_people']} people, {fi['n5_ss_fit_rows']} answers; converged: {fi['n5_ss_converged']}; "
          f"at bound: {fi['n5_ss_at_bound'] or 'none'}).", "",
          "## Predictors", "",
          "| Predictor | weeks | r (95% interval) | R-squared = r squared | skill R-squared | weeks | people |",
          "|---|---|---|---|---|---|---|"]
    for _, r in n5["predictors"].iterrows():
        if r["blank"]:
            L.append(f"| {r['predictor']} | {r['weeks']} | blank | blank | blank | {int(r['n_weeks'])} | {int(r['n_people'])} |")
            continue
        L.append(f"| {r['predictor']} | {r['weeks']} | {r['r']:.3f} ({r['r_lo']:.3f} to {r['r_hi']:.3f}) | "
                 f"{r['r2']:.3f} ({r['r2_lo']:.3f} to {r['r2_hi']:.3f}) | "
                 f"{r['skill_r2']:.3f} ({r['skill_r2_lo']:.3f} to {r['skill_r2_hi']:.3f}) | "
                 f"{int(r['n_weeks'])} | {int(r['n_people'])} |")
    L += ["", "## Differences (paired person bootstrap)", "", "| Quantity | estimate (95% interval) | people | decides |",
          "|---|---|---|---|"]
    for _, r in n5["differences"].iterrows():
        cell = "blank" if r["blank"] else f"{r['estimate']:.3f} ({r['lo']:.3f} to {r['hi']:.3f})"
        L.append(f"| {r['quantity']} | {cell} | {int(r['n_people'])} | {'yes' if r['decides_rule'] else 'no'} |")
    L += ["", "Notes.",
          "- (iii) is the correlation of the first and second answer of the same ISO week, on scored weeks only. "
          "It is the reliability of one answer, the largest R-squared any predictor of a single answer can reach. "
          "The headroom rows set it against the R-squared of the history predictor.",
          "- The state-space model and the EWM weight are fitted once. The bootstrap resamples people with both "
          "held fixed, so the intervals leave out refitting variance.",
          "- Every scored prediction uses only answers from earlier weeks of the same person.",
          "", "## Run record", ""] + [f"- {k}: {val}" for k, val in info.items()]
    return "\n".join(L) + "\n"


def write_outputs(out: Dict, outdir: str, info: Dict) -> List[str]:
    """Aggregate tables, the two verdict files and run_info.csv (run record,
    set sizes and the fitted N5 values that the bootstrap holds fixed)."""
    d4 = os.path.join(outdir, "N4_expiry")
    d5 = os.path.join(outdir, "N5_headroom")
    for d in (d4, d5):
        os.makedirs(d, exist_ok=True)
    files = [(os.path.join(d4, "slope_by_gap.csv"), out["n4"]["curves"], N4_STATS),
             (os.path.join(d4, "expiry_ages.csv"), out["n4"]["ages"], AGE_STATS),
             (os.path.join(d5, "predictors.csv"), out["n5"]["predictors"], N5_STATS),
             (os.path.join(d5, "differences.csv"), out["n5"]["differences"], DIFF_STATS)]
    written = []
    for path, tab, stats in files:
        check_aggregate(tab, stats)
        tab.to_csv(path, index=False, float_format="%.6g")
        written.append(path)
    full = dict(info)
    full.update({k: v for k, v in out["n4"]["counts"].items()})
    full.update({k: v for k, v in out["n5"]["info"].items()})
    full["n4_verdict"] = out["n4"]["verdict"]["verdict"]
    full["n4_verdict_calendar_kept_beside"] = out["n4"]["verdict_beside"]["verdict"]
    full["n5_verdict"] = out["n5"]["verdict"]["verdict"]
    for path, text in ((os.path.join(d4, "n4_verdict.md"), n4_markdown(out["n4"], info)),
                       (os.path.join(d5, "n5_verdict.md"), n5_markdown(out["n5"], info))):
        with open(path, "w") as fh:
            fh.write(text)
        written.append(path)
    ri = pd.DataFrame({"key": list(full.keys()), "value": [str(v) for v in full.values()]})
    mc.check_aggregate(ri)
    # one copy at the root and one beside each analysis (another track may write its own root file)
    for d in (outdir, d4, d5):
        ri.to_csv(os.path.join(d, "run_info.csv"), index=False)
        written.append(os.path.join(d, "run_info.csv"))
    return written


def _peak_mb() -> float:
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:       # pragma: no cover
        return float("nan")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Amendment 2, analyses N4 and N5 (exploratory track 'expiry')")
    ap.add_argument("--derived", help="folder with person_week.parquet, person_day.parquet, "
                                      "phq4_answers.parquet, calendar_terms.csv")
    ap.add_argument("--out", required=True, help="output folder (aggregate tables only)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--simulate", action="store_true",
                    help="run the identical pipeline on simulated tables with the real layout")
    ap.add_argument("--sim-seed", type=int, default=0)
    ap.add_argument("--sim-people", type=int, default=110, help="simulated people per cohort")
    ap.add_argument("--sim-scenario", choices=("reading", "against"), default="reading")
    a = ap.parse_args(argv)
    if a.simulate == bool(a.derived):
        ap.error("give exactly one of --derived and --simulate")
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    os.makedirs(a.out, exist_ok=True)
    tmp = None
    try:
        if a.simulate:
            tmp = tempfile.mkdtemp(prefix="pnstudy_sim_")
            write_simulated(tmp, simulate_tables(seed=a.sim_seed, n_per_cohort=a.sim_people,
                                                 scenario=a.sim_scenario))
            derived = tmp
        else:
            derived = a.derived
        hashes = check_inputs(derived, enforce=not a.simulate)
        pw, pday, ans = load_tables(derived)
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    out = run_pipeline(pw, pday, ans, n_boot=a.n_boot, seed=SEED, log=log)
    del pw, pday, ans
    info = {"data": "SIMULATED tables (no real data)" if a.simulate else "real tables (registered build)",
            "amendment": f"{AMENDMENT_URL} (SHA-256 {AMENDMENT_SHA256})",
            "started_utc": start, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seconds": round(time.time() - t0, 1), "peak_memory_mb": round(_peak_mb(), 1),
            "module_sha256": sha256_file(os.path.abspath(__file__)), "n_boot": int(a.n_boot), "seed": SEED,
            "registered_hash_check": "skipped (--simulate)" if a.simulate else "passed"}
    info.update({f"sha256_{k}": v for k, v in hashes.items()})
    if a.simulate:
        info.update(sim_seed=a.sim_seed, sim_people_per_cohort=a.sim_people, sim_scenario=a.sim_scenario)
    info.update(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__)
    files = write_outputs(out, a.out, info)
    log("written: " + ", ".join(os.path.relpath(f, a.out) for f in files))
    log(f"N4 verdict: {out['n4']['verdict']['verdict']} | {out['n4']['verdict']['reason']}")
    log(f"N5 verdict: {out['n5']['verdict']['verdict']} | {out['n5']['verdict']['reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
