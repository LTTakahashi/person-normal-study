"""Module B (Q2): how long does the PHQ-4 baseline last?

Pre-registration https://osf.io/r346m, sections 4.2 (B2-B6, B9, B17, B20),
4.4 (gap anchors), 5 (measurement model), 6 (Module B), 7 (Q2 verdict) and 8
(robustness runs).  Everything here works on a LONG person-week frame with the
columns ``uid``, ``week`` (integer ISO-week index on one calendar) and
``value``.  Functions return aggregate tables; person-level objects stay in
memory.

Contents
--------
week_index              ISO week start -> integer week on a shared calendar
prepare_long            person-week table -> long frame for one analysis set
completers              B5 completer rule (structural: sensing weeks only)
first_year              each person's first 52 weeks from their first answer
retest_curve            Pearson / Spearman retest for gaps 1..156 + the four
                        anchors in one 2,000-draw person bootstrap (joint
                        draws for r(term) - r(three years))
same_week_pairs         first vs second answer in one ISO week (B2 ceiling)
same_week_ceiling       their Pearson / Spearman with a person bootstrap
fit_model               stable-slow-fast-error fit + nested LR tests, shares,
                        half-life, model anchors, memory weights, sandwich
                        intervals
bvn_cdf, polychoric     latent-threshold (polychoric) correlation of two
                        integer scores with common thresholds
polychoric_curve        ordinal retest by gap with a person bootstrap
group_difference        two disjoint groups, independent person bootstraps,
                        difference of draws (leavers vs stayers)
q2_verdict              section 7 rule
run_module_b            the whole registered analysis on given frames
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats

from . import retest
from . import statespace as ss

# --------------------------------------------------------------------------
# fixed settings (decided before the real run; see docs/moduleB/methods.md)
# --------------------------------------------------------------------------
WEEK0 = pd.Timestamp("2017-01-02")            # Monday of ISO week 2017-W01
ANCHORS: Dict[str, Tuple[int, int]] = {        # section 4.4
    "one_week": (1, 1), "one_term": (12, 14),
    "one_year": (50, 54), "three_years": (150, 162),
}
RANGES: Dict[str, Tuple[float, float]] = {     # section 7, Q2
    "one_week": (0.65, 0.75), "one_term": (0.50, 0.55),
    "one_year": (0.40, 0.50), "three_years": (0.30, 0.42),
}
GAPS = tuple(range(1, 157))                    # section 6: every gap 1..156
N_BOOT = 2000                                  # B17
SEED = 20261122                                # one seed for every bootstrap
MW_HISTORY = 156                               # memory weights: 156 weekly lags
MW_STRETCHES = ((1, 1), (2, 4), (5, 13), (14, 26), (27, 52), (53, 104), (105, 156))
SLOW_HL = (26.0, 104.0)
SLOW_SHARE_MIN = 0.15
LR_ALPHA = 0.05
FLAT_BAND = 0.05
COMMENCEMENT = {2017: pd.Timestamp("2021-06-13"), 2018: pd.Timestamp("2022-06-12")}


# --------------------------------------------------------------------------
# data preparation
# --------------------------------------------------------------------------
def week_index(week_start) -> np.ndarray:
    """Integer week on a shared calendar: weeks since 2017-01-02 (a Monday)."""
    ws = pd.to_datetime(pd.Series(week_start))
    if (ws.dt.dayofweek != 0).any():
        raise ValueError("week_start must be a Monday (ISO week start)")
    return ((ws - WEEK0).dt.days // 7).to_numpy(dtype=np.int64)


def prepare_long(pw: pd.DataFrame, people: Optional[Iterable] = None,
                 value_col: str = "phq4_total_first", main_only: bool = True,
                 drop_post_commencement: bool = True,
                 period: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Person-week table -> long frame (uid, week, value, cohort).

    main_only : keep people with flag_person_ge52_answered_weeks (B4 main set)
    drop_post_commencement : drop weeks after the cohort's commencement (B20)
    period : keep only weeks whose ``period`` is listed (e.g. ['pre_remote'])
    people : optional further restriction to these uids
    """
    d = pw[pw[value_col].notna()]
    if main_only:
        d = d[d["flag_person_ge52_answered_weeks"].astype(bool)]
    if drop_post_commencement:
        d = d[~d["post_commencement"].astype(bool)]
    if period is not None:
        d = d[d["period"].isin(list(period))]
    if people is not None:
        d = d[d["uid"].isin(set(people))]
    out = pd.DataFrame({"uid": d["uid"].to_numpy(),
                        "week": week_index(d["week_start"]),
                        "value": d[value_col].astype(float).to_numpy(),
                        "cohort": d["cohort"].to_numpy()})
    return out.reset_index(drop=True)


def completers(pw: pd.DataFrame, n_weeks: int = 10) -> set:
    """B5: people with at least one valid sensing week (B12, >= 4 sensing days)
    among the last ``n_weeks`` ISO weeks before their cohort's commencement.

    The last week before commencement is the ISO week holding the
    commencement day (13 Jun 2021 and 12 Jun 2022 are Sundays, so it is the
    week starting six days earlier); the window is that week and the nine
    before it.
    """
    keep = set()
    for coh, day in COMMENCEMENT.items():
        last = day - pd.Timedelta(days=int(day.dayofweek))
        first = last - pd.Timedelta(weeks=n_weeks - 1)
        m = ((pw["cohort"] == coh) & (pw["week_start"] >= first) & (pw["week_start"] <= last)
             & pw["flag_week_ge4_sensing_days"].astype(bool))
        keep |= set(pw.loc[m, "uid"].unique())
    return keep


def first_year(long: pd.DataFrame, n_weeks: int = 52) -> pd.DataFrame:
    """Rows within each person's first ``n_weeks`` weeks, counted from their
    first answered week (that week = week 0)."""
    w0 = long.groupby("uid")["week"].transform("min")
    return long[long["week"] - w0 < n_weeks].reset_index(drop=True)


# --------------------------------------------------------------------------
# model-free retest
# --------------------------------------------------------------------------
def _anchor_gaps():
    return [tuple(v) for v in ANCHORS.values()]


def retest_curve(long: pd.DataFrame, gaps: Sequence = GAPS, n_boot: int = N_BOOT,
                 seed: int = SEED, week_range=None) -> dict:
    """Retest by gap plus the four anchors in ONE bootstrap (same draws).

    Returns dict with
      curve    table for the single gaps (retest.retest_bootstrap columns)
      anchors  table for the four pooled anchors, Pearson and Spearman
      diff     r(one term) - r(three years), Pearson, from the joint draws
      draws    dict of bootstrap arrays (pearson, spearman), gaps then anchors
      n_people people in the analysis set (the units resampled)
    """
    allg = list(gaps) + _anchor_gaps()
    tab, draws = retest.retest_bootstrap(long, gaps=allg, n_boot=n_boot, seed=seed,
                                         week_range=week_range, return_draws=True)
    ng = len(gaps)
    curve = tab.iloc[:ng].reset_index(drop=True)
    anc = tab.iloc[ng:].reset_index(drop=True)
    anc.insert(0, "anchor", list(ANCHORS))
    names = list(ANCHORS)
    P = draws["pearson"]
    i_t, i_3 = ng + names.index("one_term"), ng + names.index("three_years")
    d = P[:, i_t] - P[:, i_3]
    est = anc.loc[1, "r_pearson"] - anc.loc[3, "r_pearson"]
    ok = np.isfinite(d)
    diff = dict(quantity="r(one term) - r(three years)", estimate=float(est),
                lo=float(np.quantile(d[ok], 0.025)) if ok.any() else np.nan,
                hi=float(np.quantile(d[ok], 0.975)) if ok.any() else np.nan,
                n_valid_draws=int(ok.sum()))
    return dict(curve=curve, anchors=anc, diff=diff, draws=draws,
                n_people=int(long["uid"].nunique()))


# --------------------------------------------------------------------------
# same-week ceiling (B2)
# --------------------------------------------------------------------------
def same_week_pairs(answers: pd.DataFrame, people: Optional[Iterable] = None,
                    exclude_weeks: Optional[pd.DataFrame] = None,
                    value_col: str = "phq4_total") -> pd.DataFrame:
    """First and second answer of every ISO week with two or more answers.

    Answers are ordered by date and, within a date, by their row order in the
    file (the answer table carries dates without times).  ``exclude_weeks``
    is an optional frame of (uid, week_start) to drop (post-commencement).
    Returns columns uid, week_start, x (first), y (second), days_apart.
    """
    a = answers[["uid", "date", "week_start", value_col]].copy()
    a["_row"] = np.arange(len(a))
    if people is not None:
        a = a[a["uid"].isin(set(people))]
    if exclude_weeks is not None and len(exclude_weeks):
        key = pd.MultiIndex.from_frame(exclude_weeks[["uid", "week_start"]])
        a = a[~pd.MultiIndex.from_frame(a[["uid", "week_start"]]).isin(key)]
    a = a.sort_values(["uid", "week_start", "date", "_row"])
    a["_k"] = a.groupby(["uid", "week_start"]).cumcount()
    f = a[a["_k"] == 0].set_index(["uid", "week_start"])
    s = a[a["_k"] == 1].set_index(["uid", "week_start"])
    j = f[[value_col, "date"]].join(s[[value_col, "date"]], how="inner", rsuffix="_2")
    out = pd.DataFrame({"x": j[value_col].astype(float).to_numpy(),
                        "y": j[value_col + "_2"].astype(float).to_numpy(),
                        "days_apart": (j["date_2"] - j["date"]).dt.days.to_numpy()},
                       index=j.index).reset_index()
    return out


def _boot_r(x, y, p, n_boot, seed):
    """Pearson and rank (full-sample ranks) correlation with a person
    bootstrap on pre-paired data; p = integer person codes 0..N-1."""
    N = int(p.max()) + 1
    rng = np.random.default_rng(seed)
    C = rng.multinomial(N, np.full(N, 1.0 / N), size=n_boot).astype(float)
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    bp = retest._r_from_sums(C @ retest._suff(x, y, p, N))
    bs = retest._r_from_sums(C @ retest._suff(rx, ry, p, N))
    return (retest._pearson(x, y), np.nanquantile(bp, [0.025, 0.975]),
            retest._pearson(rx, ry), np.nanquantile(bs, [0.025, 0.975]), N)


def same_week_ceiling(pairs: pd.DataFrame, label: str, n_boot: int = N_BOOT,
                      seed: int = SEED) -> dict:
    """Aggregate ceiling row for a set of same-week pairs."""
    if len(pairs) < 30:
        return dict(set=label, n_pairs=len(pairs), n_people=int(pairs["uid"].nunique()))
    p = pd.factorize(pairs["uid"])[0]
    rp, ip, rs, is_, N = _boot_r(pairs["x"].to_numpy(), pairs["y"].to_numpy(), p, n_boot, seed)
    return dict(set=label, r_pearson=rp, r_pearson_lo=ip[0], r_pearson_hi=ip[1],
                r_spearman=rs, r_spearman_lo=is_[0], r_spearman_hi=is_[1],
                n_pairs=int(len(pairs)), n_people=int(N),
                share_same_day=float((pairs["days_apart"] == 0).mean()),
                median_days_apart=float(np.median(pairs["days_apart"])))


# --------------------------------------------------------------------------
# state-space model (section 5)
# --------------------------------------------------------------------------
def model_anchor_r(params: dict) -> Dict[str, float]:
    """Model-implied r at each anchor: the mean of r(k) over the anchor's gaps."""
    return {nm: float(np.mean(ss.implied_r(params, np.arange(lo, hi + 1))))
            for nm, (lo, hi) in ANCHORS.items()}


def memory_summary(params: dict, history: int = MW_HISTORY) -> Dict[str, float]:
    """Best linear prediction of next week's answer from the previous
    ``history`` weekly answers (all present): summed weight in each stretch,
    share of the summed weights on answers more than 52 weeks old, weight
    left on the population mean, predictive r."""
    mw = ss.memory_weights(params, np.arange(1, history + 1))
    w, lags = mw["weights"], mw["lags"]
    out = {f"w_lags_{lo}_{hi}": float(w[(lags >= lo) & (lags <= hi)].sum()) for lo, hi in MW_STRETCHES}
    out["share_of_weight_over_52_weeks"] = ss.weight_share_older_than(mw, 52)
    out["weight_on_population_mean"] = mw["weight_on_mean"]
    out["r_prediction"] = mw["r"]
    return out


def _derived(p: dict) -> Dict[str, float]:
    t = p["var_u"] + p["var_a"] + p["var_s"] + p["var_e"]
    out = dict(share_fixed=p["var_u"] / t, share_slow=p["var_a"] / t,
               share_fast=p["var_s"] / t, share_error=p["var_e"] / t,
               phi_a=p["phi_a"], phi_s=p["phi_s"],
               half_life=ss.half_life(p["phi_a"]) if p["var_a"] > 0 else np.nan)
    out.update({f"r_model_{k}": v for k, v in model_anchor_r(p).items()})
    return out


def _pct(col):
    col = np.asarray(col, float)
    ok = np.isfinite(col)
    if not ok.any():
        return np.nan, np.nan
    return float(np.quantile(col[ok], 0.025)), float(np.quantile(col[ok], 0.975))


def fit_model(long: pd.DataFrame, by: Optional[str] = "cohort", n_draws: int = N_BOOT,
              seed: int = SEED, with_memory: bool = True) -> dict:
    """Section 5 model with the shared week level removed first.

    Calls ``statespace.fit_with_nested(week_effect='mean', by=by)``.  Intervals
    are percentiles of ``n_draws`` draws from the asymptotic normal with the
    person-clustered sandwich covariance (B17); parameters on a boundary are
    held fixed (reported in at_bound).

    Returns dict with
      fits     the nested-fit dict from statespace
      summary  DataFrame (quantity, estimate, lo, hi)
      memory   DataFrame (quantity, estimate, lo, hi) or None
      nested   DataFrame of the three models with LR tests and BIC
    """
    res = ss.fit_with_nested(long, week_effect="mean", by=by, robust=True)
    full = res["full"]
    draws = full.param_draws(n_draws, seed)
    est = _derived(full.params)
    D = pd.DataFrame([_derived(p) for p in draws])
    summ = pd.DataFrame([dict(quantity=k, estimate=v, lo=_pct(D[k])[0], hi=_pct(D[k])[1])
                         for k, v in est.items()])
    mem = None
    if with_memory:
        m_est = memory_summary(full.params)
        M = pd.DataFrame([memory_summary(p) for p in draws])
        mem = pd.DataFrame([dict(quantity=k, estimate=v, lo=_pct(M[k])[0], hi=_pct(M[k])[1])
                            for k, v in m_est.items()])

    def row(model, f, lr=np.nan, ref="", p=np.nan):
        return dict(model=model, loglik=f.loglik, k=f.k, bic=f.bic, n_people=f.n_people,
                    n_obs=f.n_obs, converged=f.converged, at_bound=";".join(f.at_bound),
                    lr=lr, reference=ref, p=p)
    nested = pd.DataFrame([
        row("full (stable+slow+fast+error)", full),
        row("no slow part (stable+fast+error)", res["no_slow"], res["lr_slow"],
            "chi-square(2), conservative", res["p_slow"]),
        row("no stable part (slow+fast+error)", res["no_trait"], res["lr_trait"],
            "50:50 chi-square(0)/chi-square(1)", res["p_trait"]),
    ])
    return dict(fits=res, summary=summ, memory=mem, nested=nested,
                n_people=full.n_people, n_obs=full.n_obs)


# --------------------------------------------------------------------------
# ordinal treatment of the floor: polychoric (latent-threshold) retest
# --------------------------------------------------------------------------
_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)
_ZMAX = 8.0
RHO_MAX = 0.98


def bvn_cdf(h, k, rho: float) -> np.ndarray:
    """Standard bivariate normal CDF P(Z1 <= h, Z2 <= k) with correlation rho.

    Uses Phi2 = Phi(h)Phi(k) + int_0^rho phi2(h, k; r) dr with 64-point
    Gauss-Legendre quadrature; limits are clipped to +-8.  Tested against
    scipy for |rho| <= 0.98.
    """
    h = np.clip(np.asarray(h, float), -_ZMAX, _ZMAX)
    k = np.clip(np.asarray(k, float), -_ZMAX, _ZMAX)
    r = 0.5 * rho * (_GL_X + 1.0)
    w = 0.5 * rho * _GL_W
    hh, kk = h[..., None], k[..., None]
    one = 1.0 - r * r
    dens = np.exp(-(hh * hh - 2.0 * r * hh * kk + kk * kk) / (2.0 * one)) / (2.0 * np.pi * np.sqrt(one))
    return stats.norm.cdf(h) * stats.norm.cdf(k) + (dens * w).sum(-1)


def polychoric(T: np.ndarray) -> float:
    """Two-step polychoric correlation of a square contingency table of two
    administrations of the same ordinal score.

    Thresholds are common to both margins (same instrument) and come from
    the pooled marginal; empty categories are dropped.  rho is the
    maximum-likelihood value in [-0.98, 0.98].
    """
    T = np.asarray(T, float)
    marg = T.sum(0) + T.sum(1)
    keep = marg > 0
    if keep.sum() < 2 or T.sum() < 3:
        return np.nan
    Tk = T[np.ix_(keep, keep)]
    cp = np.cumsum(marg[keep]) / marg.sum()
    tau = np.concatenate([[-_ZMAX], stats.norm.ppf(cp[:-1]), [_ZMAX]])
    H, K = np.meshgrid(tau, tau, indexing="ij")
    nz = Tk > 0

    def nll(rho):
        F = bvn_cdf(H, K, rho)
        P = F[1:, 1:] - F[:-1, 1:] - F[1:, :-1] + F[:-1, :-1]
        return -float((Tk[nz] * np.log(np.clip(P[nz], 1e-300, None))).sum())

    res = optimize.minimize_scalar(nll, bounds=(-RHO_MAX, RHO_MAX), method="bounded",
                                   options=dict(xatol=1e-5))
    return float(res.x)


def _person_tables(Y: np.ndarray, ks, n_cat: int):
    """(N, n_cat*n_cat) per-person pair tables at gaps ks; also pairs, people."""
    x, y, p = retest.pair_arrays(Y, ks)
    N = Y.shape[0]
    idx = p * n_cat * n_cat + x.astype(int) * n_cat + y.astype(int)
    tabs = np.bincount(idx, minlength=N * n_cat * n_cat).reshape(N, n_cat * n_cat)
    return tabs.astype(float), len(x), int(len(np.unique(p)))


def polychoric_curve(long: pd.DataFrame, gaps: Sequence = GAPS, boot_gaps: Sequence = (),
                     n_boot: int = N_BOOT, seed: int = SEED, n_cat: int = 13,
                     min_pairs: int = 30, week_range=None) -> dict:
    """Ordinal retest by gap: the polychoric correlation of the pooled pairs.

    gaps      gaps (int or (lo, hi) bins) with point estimates only
    boot_gaps gaps with person-bootstrap intervals (one common set of draws,
              so differences between them are joint)
    Values must be integers 0..n_cat-1.

    Returns dict(curve=DataFrame, boot=DataFrame, draws=(n_boot, len(boot_gaps)))
    """
    Y, _, _ = retest._prepare(long, "uid", "week", "value", week_range)
    if np.nanmax(Y) > n_cat - 1 or np.nanmin(Y) < 0 or np.any(np.mod(Y[np.isfinite(Y)], 1) != 0):
        raise ValueError("values must be integers in 0..n_cat-1")
    T = Y.shape[1]
    rows = []
    for lo, hi, ks in retest._groups(gaps, None, T):
        tabs, n, npp = _person_tables(Y, ks, n_cat)
        r = polychoric(tabs.sum(0).reshape(n_cat, n_cat)) if n >= min_pairs else np.nan
        rows.append(dict(gap=(lo + hi) / 2 if lo != hi else lo, gap_lo=lo, gap_hi=hi,
                         r_polychoric=r, n_pairs=n, n_people=npp))
    curve = pd.DataFrame(rows)
    boot, draws = None, None
    if len(boot_gaps):
        N = Y.shape[0]
        rng = np.random.default_rng(seed)
        C = rng.multinomial(N, np.full(N, 1.0 / N), size=n_boot).astype(float)
        brow, dl = [], []
        for lo, hi, ks in retest._groups(boot_gaps, None, T):
            tabs, n, npp = _person_tables(Y, ks, n_cat)
            if n < min_pairs:
                d = np.full(n_boot, np.nan); est = np.nan
            else:
                est = polychoric(tabs.sum(0).reshape(n_cat, n_cat))
                d = np.array([polychoric(b.reshape(n_cat, n_cat)) for b in C @ tabs])
            dl.append(d)
            lo_, hi_ = _pct(d)
            brow.append(dict(gap=(lo + hi) / 2 if lo != hi else lo, gap_lo=lo, gap_hi=hi,
                             r_polychoric=est, lo=lo_, hi=hi_, n_pairs=n, n_people=npp))
        boot = pd.DataFrame(brow)
        draws = np.array(dl).T
    return dict(curve=curve, boot=boot, draws=draws, n_people=int(long["uid"].nunique()))


# --------------------------------------------------------------------------
# two disjoint groups (leavers vs stayers)
# --------------------------------------------------------------------------
def group_difference(long_a: pd.DataFrame, long_b: pd.DataFrame, gaps: Sequence,
                     n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Retest of two disjoint groups at the same gaps; independent person
    bootstraps (stratified by group) and the percentile interval of the
    difference a - b."""
    ta, da = retest.retest_bootstrap(long_a, gaps=gaps, n_boot=n_boot, seed=seed, return_draws=True)
    tb, db = retest.retest_bootstrap(long_b, gaps=gaps, n_boot=n_boot, seed=seed + 1, return_draws=True)
    d = da["pearson"] - db["pearson"]
    with np.errstate(all="ignore"):
        lo = np.array([_pct(d[:, j])[0] for j in range(d.shape[1])])
        hi = np.array([_pct(d[:, j])[1] for j in range(d.shape[1])])
    return pd.DataFrame(dict(gap_lo=ta["gap_lo"], gap_hi=ta["gap_hi"],
                             r_a=ta["r_pearson"], r_a_lo=ta["r_pearson_lo"], r_a_hi=ta["r_pearson_hi"],
                             n_pairs_a=ta["n_pairs"], n_people_a=ta["n_people"],
                             r_b=tb["r_pearson"], r_b_lo=tb["r_pearson_lo"], r_b_hi=tb["r_pearson_hi"],
                             n_pairs_b=tb["n_pairs"], n_people_b=tb["n_people"],
                             diff=ta["r_pearson"] - tb["r_pearson"], diff_lo=lo, diff_hi=hi))


# --------------------------------------------------------------------------
# verdict (section 7, Q2)
# --------------------------------------------------------------------------
def q2_verdict(diff: dict, anchors: Dict[str, float], slow: Dict[str, float]) -> dict:
    """Section 7 rule for Q2.

    diff    dict with estimate, lo, hi of r(one term) - r(three years)
    anchors model-free Pearson anchor values {name: r}
    slow    dict(half_life, share_slow, p_slow) from the full state-space fit

    Ranges are closed intervals compared with unrounded estimates.
    """
    checks = []
    c_diff = bool(np.isfinite(diff["lo"]) and diff["lo"] > FLAT_BAND)
    checks.append(("r(one term) - r(three years): 95% interval wholly above 0.05", c_diff,
                   f"{diff['estimate']:.3f} [{diff['lo']:.3f}, {diff['hi']:.3f}]"))
    for nm, (lo, hi) in RANGES.items():
        v = anchors.get(nm, np.nan)
        checks.append((f"anchor {nm} in {lo:.2f}-{hi:.2f}", bool(np.isfinite(v) and lo <= v <= hi),
                       f"{v:.3f}"))
    hl, sh, p = slow["half_life"], slow["share_slow"], slow["p_slow"]
    checks.append((f"slow half-life in {SLOW_HL[0]:.0f}-{SLOW_HL[1]:.0f} weeks",
                   bool(np.isfinite(hl) and SLOW_HL[0] <= hl <= SLOW_HL[1]), f"{hl:.1f} weeks"))
    checks.append((f"slow share >= {SLOW_SHARE_MIN:.2f}", bool(np.isfinite(sh) and sh >= SLOW_SHARE_MIN),
                   f"{sh:.3f}"))
    checks.append((f"slow part supported by LR test (p < {LR_ALPHA})", bool(np.isfinite(p) and p < LR_ALPHA),
                   f"p = {p:.3g}"))
    held = all(c[1] for c in checks)
    wrong = bool(np.isfinite(diff["lo"]) and diff["lo"] >= -FLAT_BAND and diff["hi"] <= FLAT_BAND)
    verdict = "held" if held else ("failed" if wrong else "undetermined")
    return dict(verdict=verdict, checks=checks, wrong_rule_met=wrong)


# --------------------------------------------------------------------------
# full registered run
# --------------------------------------------------------------------------
def _row(run, quantity, estimate, lo=np.nan, hi=np.nan, n_pairs=np.nan, n_people=np.nan,
         status="registered", note=""):
    return dict(run=run, quantity=quantity, estimate=estimate, lo=lo, hi=hi, n_pairs=n_pairs,
                n_people=n_people, status=status, note=note)


def _anchor_rows(run: str, ret: dict, status: str = "registered", note: str = "") -> list:
    rows = []
    for _, a in ret["anchors"].iterrows():
        n = f"{note}; pairs < 30" if a["n_pairs"] < 30 else note
        rows.append(_row(run, f"r_{a['anchor']} (Pearson)", a["r_pearson"], a["r_pearson_lo"],
                         a["r_pearson_hi"], a["n_pairs"], a["n_people"], status, n))
        rows.append(_row(run, f"r_{a['anchor']} (Spearman)", a["r_spearman"], a["r_spearman_lo"],
                         a["r_spearman_hi"], a["n_pairs"], a["n_people"], status, n))
    d = ret["diff"]
    rows.append(_row(run, "r_one_term - r_three_years (Pearson)", d["estimate"], d["lo"], d["hi"],
                     np.nan, ret["n_people"], status, note + "; joint person-bootstrap draws"))
    return rows


def _fit_rows(run: str, fm: dict, status: str = "registered", note: str = "") -> list:
    rows = []
    s = fm["summary"].set_index("quantity")
    for q in ["share_fixed", "share_slow", "share_fast", "share_error", "phi_a", "phi_s", "half_life",
              "r_model_one_week", "r_model_one_term", "r_model_one_year", "r_model_three_years"]:
        rows.append(_row(run, f"{q} (state-space)", s.loc[q, "estimate"], s.loc[q, "lo"], s.loc[q, "hi"],
                         np.nan, fm["n_people"], status, note + "; sandwich interval"))
    nt = fm["nested"]
    for i, lab in [(1, "LR test p, no slow part"), (2, "LR test p, no stable part")]:
        rows.append(_row(run, lab, nt.loc[i, "p"], np.nan, np.nan, np.nan, fm["n_people"], status,
                         f"LR={nt.loc[i, 'lr']:.2f}; BIC full {nt.loc[0, 'bic']:.1f} vs nested {nt.loc[i, 'bic']:.1f}"))
    return rows


def run_module_b(pw: pd.DataFrame, answers: pd.DataFrame, n_boot: int = N_BOOT,
                 seed: int = SEED, n_draws: int = N_BOOT, log=print) -> dict:
    """The registered Module B analysis.  Returns a dict of AGGREGATE tables
    and summary values only (person-level frames are local to this call)."""
    out = {"n_boot": int(n_boot), "n_draws": int(n_draws)}   # recorded for the output labels
    main = prepare_long(pw)
    comp = completers(pw)
    b4_people = set(pw.loc[pw["phq4_total_first"].notna(), "uid"])
    main_people = set(main["uid"])
    out["counts"] = dict(n_b4=len(b4_people), n_main=len(main_people),
                         n_completers_all=len(comp), n_completers_b4=len(comp & b4_people),
                         n_completers_main=len(comp & main_people), n_obs_main=len(main))
    log(f"sets: {out['counts']}")
    # ---- 1. retest by gap -------------------------------------------------
    ret = retest_curve(main, n_boot=n_boot, seed=seed)
    out["retest"] = {k: v for k, v in ret.items() if k != "draws"}
    log("retest curve done")
    # ---- same-week ceiling --------------------------------------------------
    post = pw.loc[pw["post_commencement"].astype(bool), ["uid", "week_start"]]
    sw_main = same_week_pairs(answers, people=main_people, exclude_weeks=post)
    sw_b4 = same_week_pairs(answers, people=b4_people, exclude_weeks=post)
    ceil = [same_week_ceiling(sw_main, "main set (>= 52 answered weeks)", n_boot, seed),
            same_week_ceiling(sw_b4, "B4 (all with an answer)", n_boot, seed),
            same_week_ceiling(sw_main[sw_main["days_apart"] > 0],
                              "main set, two answers on different days [EXPLORATORY]", n_boot, seed)]
    out["ceiling"] = pd.DataFrame(ceil)
    del sw_main, sw_b4
    # ---- 2. state-space -----------------------------------------------------
    fm = fit_model(main, n_draws=n_draws, seed=seed)
    out["fit"] = {k: v for k, v in fm.items() if k != "fits"}
    out["fit"]["params"] = dict(fm["fits"]["full"].params)
    out["fit"]["p_slow"] = fm["fits"]["p_slow"]
    out["fit"]["p_trait"] = fm["fits"]["p_trait"]
    log("state-space fit done")
    anc = dict(zip(ret["anchors"]["anchor"], ret["anchors"]["r_pearson"]))
    s = fm["summary"].set_index("quantity")["estimate"]
    out["verdict"] = q2_verdict(ret["diff"], anc, dict(half_life=s["half_life"],
                                                       share_slow=s["share_slow"],
                                                       p_slow=fm["fits"]["p_slow"]))
    # ---- 3. robustness ------------------------------------------------------
    rob = _anchor_rows("main", ret) + _fit_rows("main", fm)
    del ret
    # ordinal treatment of the floor: polychoric (latent-threshold) retest.
    # A least-squares fit of the section-5 curve to the polychoric curve was
    # tried on simulated floored data and was not identified (slow and fast
    # parts swapped), so no latent shares are reported (methods.md, 4).
    poly = polychoric_curve(main, gaps=GAPS, boot_gaps=_anchor_gaps(), n_boot=n_boot, seed=seed)
    out["poly_curve"] = poly["curve"]
    pb, D = poly["boot"], poly["draws"]
    for i, nm in enumerate(ANCHORS):
        rob.append(_row("ordinal (polychoric)", f"r_{nm} (polychoric)", pb.loc[i, "r_polychoric"],
                        pb.loc[i, "lo"], pb.loc[i, "hi"], pb.loc[i, "n_pairs"], pb.loc[i, "n_people"],
                        note="latent-threshold retest, common thresholds"))
    lo_, hi_ = _pct(D[:, 1] - D[:, 3])
    rob.append(_row("ordinal (polychoric)", "r_one_term - r_three_years (polychoric)",
                    pb.loc[1, "r_polychoric"] - pb.loc[3, "r_polychoric"], lo_, hi_, np.nan,
                    poly["n_people"], note="joint person-bootstrap draws"))
    out["poly_anchors"] = pb
    log("ordinal run done")
    # subsets: completers, cohorts, pre-remote, late starters
    sub = {
        "completers (B5)": prepare_long(pw, people=comp),
        "cohort 2017 (B6)": main[main["cohort"] == 2017].reset_index(drop=True),
        "cohort 2018 (B6)": main[main["cohort"] == 2018].reset_index(drop=True),
        "pre-remote weeks only (B9)": prepare_long(pw, period=["pre_remote"]),
    }
    late = set(pw.loc[pw["cohort_fit"] != "fall_window", "uid"])
    out["n_late_in_main"] = len(late & main_people)
    if out["n_late_in_main"]:
        sub["main minus late starters (B6)"] = main[~main["uid"].isin(late)].reset_index(drop=True)
    for name, lg in sub.items():
        r_ = retest_curve(lg, gaps=(1,), n_boot=n_boot, seed=seed)
        rob += _anchor_rows(name, r_)
        f_ = fit_model(lg, by="cohort", n_draws=n_draws, seed=seed, with_memory=False)
        rob += _fit_rows(name, f_)
        log(f"robustness {name} done ({lg['uid'].nunique()} people)")
    # leavers vs stayers, early curves within the first year
    fy = first_year(prepare_long(pw, main_only=False))
    stay = fy[fy["uid"].isin(comp)].reset_index(drop=True)
    leave = fy[~fy["uid"].isin(comp)].reset_index(drop=True)
    gd = group_difference(stay, leave, list(range(1, 27)) + [(12, 14), (1, 26)],
                          n_boot=n_boot, seed=seed)
    out["leavers_stayers"] = gd
    run = "stayers (B5) vs leavers, first-year pairs (all B4)"
    for _, g in gd.iterrows():
        key = (int(g["gap_lo"]), int(g["gap_hi"]))
        if key in [(1, 1), (12, 14), (1, 26)]:
            lab = f"gap {key[0]}" if key[0] == key[1] else f"gaps {key[0]}-{key[1]} pooled"
            rob.append(_row(run, f"r {lab}: stayers", g["r_a"], g["r_a_lo"], g["r_a_hi"],
                            g["n_pairs_a"], g["n_people_a"]))
            rob.append(_row(run, f"r {lab}: leavers", g["r_b"], g["r_b_lo"], g["r_b_hi"],
                            g["n_pairs_b"], g["n_people_b"]))
            rob.append(_row(run, f"r {lab}: stayers - leavers", g["diff"], g["diff_lo"], g["diff_hi"],
                            np.nan, g["n_people_a"] + g["n_people_b"],
                            note="independent bootstraps by group"))
    log("leavers vs stayers done")
    out["robustness"] = pd.DataFrame(rob)
    return out


# --------------------------------------------------------------------------
# aggregate outputs
# --------------------------------------------------------------------------
def output_tables(out: dict) -> Dict[str, pd.DataFrame]:
    """The aggregate result tables written to results/moduleB/."""
    ret, fit = out["retest"], out["fit"]
    cur = ret["curve"].copy()
    pc = out["poly_curve"].set_index("gap_lo")["r_polychoric"]
    cur["r_polychoric"] = cur["gap_lo"].map(pc)
    cur = cur[["gap", "r_pearson", "r_pearson_lo", "r_pearson_hi", "r_spearman", "r_spearman_lo",
               "r_spearman_hi", "r_polychoric", "n_pairs", "n_people"]]
    cur.insert(0, "analysis_set", f"main ({ret['n_people']} people, >= 52 answered weeks, B20 applied)")

    s = fit["summary"].set_index("quantity")
    pa = out["poly_anchors"].reset_index(drop=True)
    arows = []
    for i, a in ret["anchors"].iterrows():
        nm = a["anchor"]
        lo_r, hi_r = RANGES[nm]
        hit = lambda v: "hit" if (np.isfinite(v) and lo_r <= v <= hi_r) else "missed"
        arows.append(dict(anchor=nm, gaps=f"{ANCHORS[nm][0]}-{ANCHORS[nm][1]}", estimate_type="model-free Pearson (verdict)",
                          estimate=a["r_pearson"], lo=a["r_pearson_lo"], hi=a["r_pearson_hi"],
                          n_pairs=a["n_pairs"], n_people=a["n_people"], predicted_range=f"{lo_r:.2f}-{hi_r:.2f}",
                          range_check=hit(a["r_pearson"])))
        arows.append(dict(anchor=nm, gaps=f"{ANCHORS[nm][0]}-{ANCHORS[nm][1]}", estimate_type="model-free Spearman",
                          estimate=a["r_spearman"], lo=a["r_spearman_lo"], hi=a["r_spearman_hi"],
                          n_pairs=a["n_pairs"], n_people=a["n_people"], predicted_range=f"{lo_r:.2f}-{hi_r:.2f}",
                          range_check=hit(a["r_spearman"])))
        arows.append(dict(anchor=nm, gaps=f"{ANCHORS[nm][0]}-{ANCHORS[nm][1]}", estimate_type="polychoric (ordinal robustness)",
                          estimate=pa.loc[i, "r_polychoric"], lo=pa.loc[i, "lo"], hi=pa.loc[i, "hi"],
                          n_pairs=pa.loc[i, "n_pairs"], n_people=pa.loc[i, "n_people"],
                          predicted_range=f"{lo_r:.2f}-{hi_r:.2f}", range_check=hit(pa.loc[i, "r_polychoric"])))
        q = f"r_model_{nm}"
        arows.append(dict(anchor=nm, gaps=f"{ANCHORS[nm][0]}-{ANCHORS[nm][1]}",
                          estimate_type="state-space implied (week level removed)",
                          estimate=s.loc[q, "estimate"], lo=s.loc[q, "lo"], hi=s.loc[q, "hi"],
                          n_pairs=np.nan, n_people=fit["n_people"], predicted_range=f"{lo_r:.2f}-{hi_r:.2f}",
                          range_check=hit(s.loc[q, "estimate"])))
    d = ret["diff"]
    arows.append(dict(anchor="one_term minus three_years", gaps="12-14 vs 150-162",
                      estimate_type="model-free Pearson, joint bootstrap (verdict)", estimate=d["estimate"],
                      lo=d["lo"], hi=d["hi"], n_pairs=np.nan, n_people=ret["n_people"],
                      predicted_range="interval wholly above 0.05",
                      range_check="hit" if d["lo"] > FLAT_BAND else "missed"))
    anchors = pd.DataFrame(arows)

    sf = fit["summary"].copy()
    sf["n_people"] = fit["n_people"]
    sf["n_obs"] = fit["n_obs"]
    sf["interval"] = f"person-clustered sandwich, {out['n_draws']:,} normal draws"
    for k, v in fit["params"].items():
        sf.loc[len(sf)] = dict(quantity=f"param_{k}", estimate=v, lo=np.nan, hi=np.nan,
                               n_people=fit["n_people"], n_obs=fit["n_obs"], interval="point estimate")
    mem = fit["memory"].copy()
    mem["n_people"] = fit["n_people"]
    mem["definition"] = ("best linear prediction of next week's answer from the previous 156 weekly answers "
                         f"(all present), full-model parameters; intervals from {out['n_draws']:,} sandwich draws")
    return {"retest_by_gap.csv": cur, "anchors.csv": anchors, "statespace_fit.csv": sf,
            "nested_tests.csv": fit["nested"].copy(), "memory_weights.csv": mem,
            "same_week_ceiling.csv": out["ceiling"].copy(), "robustness.csv": out["robustness"].copy()}


def verdict_markdown(out: dict) -> str:
    """q2_verdict.md text from the aggregate results."""
    v, ret, fit = out["verdict"], out["retest"], out["fit"]
    s = fit["summary"].set_index("quantity")
    n = ret["n_people"]
    L = ["# Q2 verdict: how long does the PHQ-4 baseline last?", "",
         f"**Verdict: {v['verdict'].upper()}** (pre-registration section 7, Q2).", "",
         f"Analysis set: {n} people with at least 52 answered weeks; post-commencement weeks dropped (B20); "
         "first answer of each ISO week, total recomputed from items (B2, B3). "
         f"Intervals: {out['n_boot']:,}-draw person bootstrap for model-free quantities; person-clustered "
         "sandwich for the state-space fit (B17).", "",
         "## Each condition of the 'held' rule", "", "| condition | value | result |", "|---|---|---|"]
    for name, ok, val in v["checks"]:
        L.append(f"| {name} | {val} | {'hit' if ok else 'missed'} |")
    d = ret["diff"]
    L += ["", "## 'We are wrong' rule", "",
          f"The 95% interval of r(one term) - r(three years) is [{d['lo']:.3f}, {d['hi']:.3f}] "
          f"({n} people). It {'lies' if v['wrong_rule_met'] else 'does not lie'} wholly within -0.05 to 0.05.", "",
          "## State-space shares (observed-score shares)", "",
          "| part | share | 95% interval |", "|---|---|---|"]
    for q in ["share_fixed", "share_slow", "share_fast", "share_error"]:
        L.append(f"| {q.replace('share_', '')} | {s.loc[q, 'estimate']:.3f} | {s.loc[q, 'lo']:.3f} to {s.loc[q, 'hi']:.3f} |")
    L += ["", f"Slow half-life {s.loc['half_life', 'estimate']:.1f} weeks "
              f"(95% interval {s.loc['half_life', 'lo']:.1f} to {s.loc['half_life', 'hi']:.1f}); "
              f"phi_a {s.loc['phi_a', 'estimate']:.4f}, phi_s {s.loc['phi_s', 'estimate']:.3f}; "
              f"LR test for 'no slow part' p = {fit['p_slow']:.3g}, for 'no stable part' p = {fit['p_trait']:.3g} "
              f"({fit['n_people']} people, {fit['n_obs']} answered weeks).", "",
          "Known biases of observed-score shares (pre-registration section 8, limits 2-4; recovery study): with an "
          "integer score and a floor the error share reads about 0.04 too high and the stable and slow shares too "
          "low; a share whose true value is zero is over-estimated and is judged by the LR test; a six-month and a "
          "one-year half-life are confused in 7% to 20% of simulated studies. The half-life itself is nearly "
          "unaffected by the floor.", ""]
    return "\n".join(L)


def make_figure(out: dict, sim_points: pd.DataFrame, path: str):
    """Real retest curve (95% band) over the four simulated worlds' aggregate
    retest points, with the four anchors and their predicted ranges.
    Aggregates only."""
    import matplotlib.pyplot as plt
    ret = out["retest"]
    cur = ret["curve"]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    greys = {"Fixed baseline": "#9a9a9a", "Half-year season": "#b9a27a",
             "One-year drift": "#8fa9c4", "No fixed baseline": "#b08fb3"}
    for w, g in sim_points.groupby("world", sort=False):
        g = g.sort_values("gap")
        ax.plot(g["gap"], g["r_pearson"], "-", color=greys.get(w, "#aaaaaa"), lw=1.0, alpha=0.9, zorder=1)
        ax.text(167, g["r_pearson"].iloc[-1], f"simulated: {w}", fontsize=6,
                color=greys.get(w, "#777777"), va="center")
    ok = cur["r_pearson"].notna()
    ax.fill_between(cur.loc[ok, "gap"], cur.loc[ok, "r_pearson_lo"], cur.loc[ok, "r_pearson_hi"],
                    color="#1f4e79", alpha=0.18, lw=0, zorder=2)
    ax.plot(cur.loc[ok, "gap"], cur.loc[ok, "r_pearson"], "-", color="#1f4e79", lw=1.4, zorder=3,
            label=f"PHQ-4, real data (Pearson, 95% person-bootstrap band; {ret['n_people']} people)")
    anc = ret["anchors"]
    for _, a in anc.iterrows():
        lo, hi = ANCHORS[a["anchor"]]
        x = (lo + hi) / 2
        rlo, rhi = RANGES[a["anchor"]]
        ax.add_patch(plt.Rectangle((lo - 1.5, rlo), (hi - lo) + 3, rhi - rlo, facecolor="none",
                                   edgecolor="#c0504d", lw=1.0, ls="--", zorder=4))
        ax.errorbar([x], [a["r_pearson"]], yerr=[[a["r_pearson"] - a["r_pearson_lo"]],
                                                 [a["r_pearson_hi"] - a["r_pearson"]]],
                    fmt="o", color="#1f4e79", mec="white", ms=5, capsize=2, zorder=5)
    ax.plot([], [], ls="--", color="#c0504d", lw=1.0, label="predicted range at each anchor (Q2)")
    ax.plot([], [], "o", color="#1f4e79", label="pooled anchor: 1, 12-14, 50-54, 150-162 weeks")
    ax.set_xlabel("Gap between two weekly answers (weeks)")
    ax.set_ylabel("Retest correlation")
    ax.set_xlim(-3, 222)
    ax.set_ylim(0, 0.85)
    ax.set_xticks([1, 13, 26, 52, 78, 104, 130, 156])
    ax.legend(loc="lower left", frameon=False, fontsize=6.5)
    ax.set_title("PHQ-4 retest by gap against the four pre-registered worlds", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    return fig
