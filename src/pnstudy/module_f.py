"""Module F (Q6): how many questionnaires can sensing save?

Pre-registration https://osf.io/r346m, sections 3 (Q6), 4.1 (A5), 4.2 (B2-B5,
B8, B9, B12-B14, B17, B20), 4.3 (six features), 6 (Module F), 7 (Q6 verdict)
and 8 (robustness runs).

Design (all choices fixed before the single real-data run; see
docs/moduleF/methods.md):

* Answered weeks of each person are ranked 0..n-1 in week order (first answer
  of the ISO week, B2/B3).  The label is B8: total >= 3.
* Thinning: one retained answer every k answered weeks, k in KS.  The phase
  (which answered week is the first retained one) is handled by running every
  offset p = 0..k-1 and AVERAGING the balanced accuracy over the k offsets
  (each offset scored on the identical set of target weeks).
* Targets: EVERY answered week of the person (retained or not).  The
  prediction for a target uses only retained answers with a rank lower than the
  target's, i.e. answers strictly before the target week.
* Split: first floor(0.6 n) answered weeks of each person = fitting part;
  the rest = scored part.  Scored targets must also have rank >= max(KS), so
  that every k and every offset has an earlier retained answer and the scored
  set is identical across k, offsets and methods.
* No sensing: exponentially weighted mean (EWM) of the retained answers
  (level starts at the first retained answer, then m <- m + lam (x - m)).
  lam is chosen on the fitting targets by squared error of the total at the
  horizons the thinned schedule produces; the cut-point maximises balanced
  accuracy on the fitting targets (predict 'yes' when level >= cut).
* With sensing (A5 models from sensing_models.py): six feature changes
  (mean of the valid weeks t-1..t minus mean of the valid weeks a-3..a, with a
  the week of the latest retained answer), weeks since that answer (t - a) and
  the no-sensing EWM level.  The fitting part is split per person into an
  inner-train (first 2/3 of the person's fitting weeks) and an inner-select
  part (last 1/3).  Both models are fitted on inner-train; each gets the
  probability cut-point maximising balanced accuracy on inner-select; the
  model with the higher inner-select balanced accuracy is chosen (ties: LR).
  The chosen model is refitted on the whole fitting part and scored on the
  scored part with its inner-select cut-point.
* Score: balanced accuracy pooled over scored target weeks (and over people),
  averaged over offsets.  Intervals: 2,000-draw person bootstrap of the
  per-person confusion counts with models held fixed (B17); one set of draws
  for every quantity of a run (joint draws).

Nothing in this module writes a person-level object.  Per-person arrays live
in memory only; the outputs are pooled tables.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from pnstudy import sensing_models as sm
from pnstudy import module_b as mb
from pnstudy.bootstrap import percentile_interval

# --------------------------------------------------------------------------
# fixed settings (decided before the real run)
# --------------------------------------------------------------------------
KS: Tuple[int, ...] = (1, 2, 4, 8, 13, 26)       # task / section 6
VERDICT_KS: Tuple[int, ...] = (1, 4, 13)          # k used by the Q6 rule
FIT_FRAC = 0.6                                    # section 6
INNER_FRAC = 2.0 / 3.0                            # inner-train share of the fitting part
LAMBDAS = np.round(np.arange(0.05, 1.0001, 0.05), 2)
LABEL_CUT = 3                                     # B8
RECENT_WEEKS = 2                                  # weeks t-1, t
ANCHOR_WEEKS = 4                                  # weeks a-3 .. a
N_BOOT = 2000                                     # B17
SEED = 20261122
FEATURES = sm.FEATURES
LOSS4_RANGE = (0.02, 0.03)                        # section 7, Q6
LOSS13_RANGE = (0.03, 0.06)
HELD_RECOVERY_MAX = 0.25
WRONG_RECOVERY_MIN = 0.50
#: plan's simulated no-sensing balanced accuracy (pdf_check), range over worlds
PLAN_SIM_BA = {1: (0.78, 0.79), 4: (0.75, 0.77), 13: (0.72, 0.75)}
PLAN_TOL = 0.02                                   # pdf_check.TOL
B14_MIN_OTHERS = 20
MIN_GROUP = 10                                    # R2: groups of >= 10 people
WEEKS_PER_YEAR = 52.0

__all__ = ["Panel", "build_panel", "ewm_levels", "best_threshold", "ba_counts",
           "run_schedule", "run_budget", "summarize", "q6_verdict", "prompts_per_year",
           "simulate_budget_study", "sim_plan_check", "weekly_features", "remove_shared_calendar",
           "run_module_f", "KS"]


# --------------------------------------------------------------------------
# panel: padded person x answered-week arrays plus a feature grid
# --------------------------------------------------------------------------
@dataclass
class Panel:
    """Per-person padded arrays (person-level; kept in memory only).

    weeks, value, y : (n, T) answered weeks in order (pad: -1 / NaN / -1)
    n_ans           : (n,) number of answered weeks
    cohort          : (n,) cohort label (or zeros)
    g0              : calendar week of grid column 0
    fcs, fcn        : (n, G+1, 6) cumulative sums of valid feature values and
                      of valid-week counts along calendar weeks (leading 0)
    """
    weeks: np.ndarray
    value: np.ndarray
    y: np.ndarray
    n_ans: np.ndarray
    cohort: np.ndarray
    g0: int = 0
    fcs: Optional[np.ndarray] = None
    fcn: Optional[np.ndarray] = None

    @property
    def n(self) -> int:
        return int(len(self.n_ans))

    def subset(self, mask) -> "Panel":
        m = np.asarray(mask, bool)
        T = int(self.n_ans[m].max()) if m.any() else 1
        return Panel(self.weeks[m, :T], self.value[m, :T], self.y[m, :T], self.n_ans[m],
                     self.cohort[m], self.g0,
                     None if self.fcs is None else self.fcs[m],
                     None if self.fcn is None else self.fcn[m])


def build_panel(ans: pd.DataFrame, feat: Optional[pd.DataFrame] = None,
                label_cut: Optional[float] = LABEL_CUT) -> Panel:
    """ans: long answered weeks with uid, week (int), value and optionally y
    (binary label; default value >= label_cut) and cohort.  feat: long
    uid, week, six FEATURES columns (NaN = not a valid week).  People are
    those in ``ans``; feature rows of other people are ignored."""
    a = ans.sort_values(["uid", "week"], kind="stable")
    codes, uniq = pd.factorize(a["uid"], sort=True)
    n = len(uniq)
    cnt = np.bincount(codes, minlength=n)
    T = int(cnt.max())
    pos = a.groupby(codes, sort=False).cumcount().to_numpy()
    weeks = np.full((n, T), -1, np.int64)
    value = np.full((n, T), np.nan)
    y = np.full((n, T), -1, np.int8)
    weeks[codes, pos] = a["week"].to_numpy(np.int64)
    value[codes, pos] = a["value"].to_numpy(float)
    yy = a["y"].to_numpy() if "y" in a else (a["value"].to_numpy(float) >= label_cut)
    y[codes, pos] = np.asarray(yy, dtype=np.int8)
    if "cohort" in a:
        coh = a.groupby(codes, sort=True)["cohort"].first().to_numpy()
    else:
        coh = np.zeros(n, int)
    if np.any((np.diff(weeks, axis=1) <= 0) & (weeks[:, 1:] >= 0)):
        raise ValueError("more than one answer per person-week; keep the first (B2)")
    p = Panel(weeks, value, y, cnt.astype(int), np.asarray(coh))
    if feat is not None:
        f = feat[feat["uid"].isin(set(uniq))]
        wmin = int(min(weeks[weeks >= 0].min(), f["week"].min() if len(f) else 0)) - ANCHOR_WEEKS - 1
        wmax = int(max(weeks.max(), f["week"].max() if len(f) else 0)) + 1
        G = wmax - wmin + 1
        grid = np.full((n, G, len(FEATURES)), np.nan)
        fc = pd.Index(uniq).get_indexer(f["uid"])
        grid[fc, f["week"].to_numpy(np.int64) - wmin] = f[list(FEATURES)].to_numpy(float)
        ok = np.isfinite(grid)
        z = np.zeros((n, 1, len(FEATURES)))
        p.g0 = wmin
        p.fcs = np.concatenate([z, np.cumsum(np.where(ok, grid, 0.0), axis=1)], axis=1)
        p.fcn = np.concatenate([z, np.cumsum(ok, axis=1)], axis=1)
    return p


def window_mean(panel: Panel, ii: np.ndarray, lo_week: np.ndarray, hi_week: np.ndarray) -> np.ndarray:
    """Mean of each feature over the VALID weeks lo_week..hi_week (inclusive)
    of person ii; NaN when no valid week falls in the window."""
    G = panel.fcs.shape[1] - 1
    lo = np.clip(lo_week - panel.g0, 0, G)
    hi = np.clip(hi_week - panel.g0 + 1, 0, G)
    s = panel.fcs[ii, hi] - panel.fcs[ii, lo]
    c = panel.fcn[ii, hi] - panel.fcn[ii, lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / np.where(c > 0, c, 1), np.nan)


# --------------------------------------------------------------------------
# small exact helpers
# --------------------------------------------------------------------------
def ewm_levels(V: np.ndarray, lams: np.ndarray = LAMBDAS) -> np.ndarray:
    """V: (n, M) retained answers in order, NaN-padded at the end.  Returns
    L (n, M, len(lams)): the EWM level AFTER the m-th retained answer.  The
    level starts at the first retained answer; NaN pads leave it unchanged."""
    n, M = V.shape
    lams = np.asarray(lams, float)
    L = np.full((n, M, len(lams)), np.nan)
    if M == 0:
        return L
    lev = np.repeat(V[:, :1], len(lams), axis=1)
    L[:, 0] = lev
    for m in range(1, M):
        x = V[:, m:m + 1]
        upd = lev + lams[None, :] * (x - lev)
        lev = np.where(np.isfinite(x), upd, lev)
        L[:, m] = lev
    return L


def ba_counts(c: np.ndarray) -> np.ndarray:
    """Balanced accuracy from counts [..., (TP, FN, TN, FP)]."""
    c = np.asarray(c, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        sens = c[..., 0] / (c[..., 0] + c[..., 1])
        spec = c[..., 2] / (c[..., 2] + c[..., 3])
    return 0.5 * (sens + spec)


def best_threshold(score: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Cut-point t maximising the balanced accuracy of (score >= t) for the
    binary y.  Candidates: every distinct score value and +inf.  Ties go to
    the LOWEST cut-point attaining the maximum.  Returns (t, BA)."""
    s = np.asarray(score, float)
    yb = np.asarray(y).astype(bool)
    P, N = yb.sum(), (~yb).sum()
    if P == 0 or N == 0:
        return float("inf"), float("nan")
    order = np.argsort(-s, kind="stable")
    ss, yy = s[order], yb[order]
    tp = np.cumsum(yy)
    fp = np.cumsum(~yy)
    last = np.r_[ss[1:] != ss[:-1], True]          # end of each block of equal scores
    cand = ss[last]
    ba = 0.5 * (tp[last] / P + (N - fp[last]) / N)
    ba_all = np.r_[ba, 0.5]                          # +inf: predict nobody positive
    cand_all = np.r_[cand, np.inf]
    best = np.max(ba_all)
    j = np.flatnonzero(np.isclose(ba_all, best, rtol=0, atol=1e-12))
    jj = j[np.argmin(cand_all[j])]
    return float(cand_all[jj]), float(ba_all[jj])


def _ba(pred: np.ndarray, y: np.ndarray) -> float:
    pred, y = np.asarray(pred, bool), np.asarray(y, bool)
    return float(0.5 * (np.mean(pred[y]) + np.mean(~pred[~y])))


def _proba(fitted: Dict, X: pd.DataFrame) -> np.ndarray:
    """P(yes) from an A5 model fitted by sensing_models (same input handling
    as sensing_models.predict)."""
    if fitted["kind"] == "lr":
        Z, _ = sm._lr_matrix(X, fitted["stats"])
        return fitted["model"].predict_proba(Z)[:, 1]
    return fitted["model"].predict_proba(X.to_numpy(float))[:, 1]


def _person_counts(ii: np.ndarray, pred: np.ndarray, y: np.ndarray, n: int) -> np.ndarray:
    pred, y = np.asarray(pred, bool), np.asarray(y, bool)
    out = np.zeros((n, 4), np.int64)
    for j, m in enumerate((pred & y, ~pred & y, ~pred & ~y, pred & ~y)):
        out[:, j] = np.bincount(ii[m], minlength=n)
    return out


def split_masks(panel: Panel, ks: Sequence[int] = KS):
    """(fit_t, inner_t, score_t) boolean (n, T) masks.  fit_t: first
    floor(0.6 n) answered weeks; inner_t: fitting weeks in the inner-train part
    (first floor(2/3 nfit)); score_t: the rest with rank >= max(ks)."""
    T = panel.weeks.shape[1]
    r = np.arange(T)[None, :]
    nfit = np.floor(FIT_FRAC * panel.n_ans + 1e-9).astype(int)[:, None]
    ninner = np.floor(INNER_FRAC * nfit + 1e-9).astype(int)
    valid = r < panel.n_ans[:, None]
    fit_t = valid & (r < nfit)
    inner_t = fit_t & (r < ninner)
    score_t = valid & (r >= nfit) & (r >= max(ks))
    return fit_t, inner_t, score_t


# --------------------------------------------------------------------------
# one thinning schedule (k, offset p)
# --------------------------------------------------------------------------
def run_schedule(panel: Panel, k: int, p: int, masks=None, sensing: bool = True,
                 ks: Sequence[int] = KS, return_predictions: bool = False) -> Dict:
    """Fit on the fitting part and score on the scored part for one thinning
    schedule.  Returns per-person confusion counts (n, 2, 4) for
    [no sensing, sensing] (sensing counts are zero when sensing=False), and
    pooled fit details."""
    if not (0 <= p < k):
        raise ValueError("offset p must be in 0..k-1")
    n, T = panel.weeks.shape
    fit_t, inner_t, score_t = split_masks(panel, ks) if masks is None else masks
    r = np.arange(T)
    valid = r[None, :] < panel.n_ans[:, None]
    has_prev = valid & ((r[None, :] - 1) >= p)
    ret_ranks = np.arange(p, T, k)
    L = ewm_levels(panel.value[:, ret_ranks], LAMBDAS)
    ii, rr = np.nonzero(has_prev)
    mm = (rr - 1 - p) // k                          # index of latest retained answer
    a_rank = p + k * mm
    pred = L[ii, mm, :]                             # (rows, n_lambda)
    val = panel.value[ii, rr]
    yv = panel.y[ii, rr].astype(bool)
    is_fit = fit_t[ii, rr]
    is_sc = score_t[ii, rr]
    if not np.all(has_prev[score_t]):
        raise AssertionError("a scored target has no earlier retained answer")
    # --- no sensing
    mse = np.mean((pred[is_fit] - val[is_fit, None]) ** 2, axis=0)
    li = int(np.argmin(mse))
    lam = float(LAMBDAS[li])
    level = pred[:, li]
    thr, ba_fit = best_threshold(level[is_fit], yv[is_fit])
    pred_no = level >= thr
    counts = np.zeros((n, 2, 4), np.int64)
    counts[:, 0] = _person_counts(ii[is_sc], pred_no[is_sc], yv[is_sc], n)
    info = dict(k=k, offset=p, lam=lam, cut_no_sensing=thr, ba_fit_no_sensing=ba_fit,
                n_fit_rows=int(is_fit.sum()), n_scored_rows=int(is_sc.sum()),
                n_people_scored=int(len(np.unique(ii[is_sc]))))
    out = {"counts": counts, "info": info}
    if sensing:
        t_week = panel.weeks[ii, rr]
        a_week = panel.weeks[ii, a_rank]
        rec = window_mean(panel, ii, t_week - (RECENT_WEEKS - 1), t_week)
        anc = window_mean(panel, ii, a_week - (ANCHOR_WEEKS - 1), a_week)
        dev = pd.DataFrame(rec - anc, columns=list(FEATURES))
        X = sm.make_design(dev, np.c_[(t_week - a_week).astype(float), level])
        is_in = inner_t[ii, rr]
        is_sel = is_fit & ~is_in
        scores, cuts, fitted = {}, {}, {}
        for kind, fn in (("lr", sm.fit_lr), ("gbt", sm.fit_gbt)):
            f = fn(X[is_in], yv[is_in])
            cuts[kind], scores[kind] = best_threshold(_proba(f, X[is_sel]), yv[is_sel])
        chosen = "lr" if scores["lr"] >= scores["gbt"] else "gbt"
        final = (sm.fit_lr if chosen == "lr" else sm.fit_gbt)(X[is_fit], yv[is_fit])
        prob = np.full(len(ii), np.nan)
        prob[is_sc] = _proba(final, X[is_sc])
        pred_s = prob >= cuts[chosen]
        counts[:, 1] = _person_counts(ii[is_sc], pred_s[is_sc], yv[is_sc], n)
        info.update(chosen_model=chosen, ba_select_lr=scores["lr"], ba_select_gbt=scores["gbt"],
                    cut_sensing=cuts[chosen], n_inner_rows=int(is_in.sum()),
                    n_select_rows=int(is_sel.sum()),
                    share_scored_rows_all_features_missing=float(
                        np.mean(np.all(~np.isfinite(dev.to_numpy()[is_sc]), axis=1))))
        if return_predictions:
            out["pred_sensing"] = pred_s
    if return_predictions:
        out.update(ii=ii, rr=rr, level=level, pred_no=pred_no, is_fit=is_fit, is_sc=is_sc)
    return out


def run_budget(panel: Panel, ks: Sequence[int] = KS, sensing: bool = True,
               score_ks: Sequence[int] = KS, log=None) -> Tuple[Dict[int, np.ndarray], pd.DataFrame]:
    """All offsets of every k in ``ks``.  Returns ({k: counts (n, k, 2, 4)},
    pooled fit details).  ``score_ks`` fixes the scored-target rule
    (rank >= max(score_ks)) so the scored set does not depend on ``ks``."""
    masks = split_masks(panel, score_ks)
    counts, info = {}, []
    for k in ks:
        C = np.zeros((panel.n, k, 2, 4), np.int64)
        for p in range(k):
            res = run_schedule(panel, k, p, masks, sensing, score_ks)
            C[:, p] = res["counts"]
            info.append(res["info"])
            if log:
                log(f"k={k} offset={p} done")
        counts[k] = C
    return counts, pd.DataFrame(info)


def prompts_per_year(panel: Panel, k: int) -> float:
    """Retained answers per 52 weeks of follow-up (first to last answered week,
    inclusive), averaged over people and over the k offsets."""
    span = (panel.weeks[np.arange(panel.n), panel.n_ans - 1] - panel.weeks[:, 0] + 1).astype(float)
    vals = []
    for p in range(k):
        kept = np.maximum(np.ceil((panel.n_ans - p) / k), 0)
        vals.append(np.mean(kept / (span / WEEKS_PER_YEAR)))
    return float(np.mean(vals))


# --------------------------------------------------------------------------
# bootstrap summary and verdict
# --------------------------------------------------------------------------
def summarize(counts: Dict[int, np.ndarray], n_boot: int = N_BOOT, seed: int = SEED,
              sensing: bool = True) -> Dict:
    """Point estimates and joint person-bootstrap draws of BA(k, method),
    averaged over offsets.  People without any scored target are left out
    (they cannot be scored).  Returns dict with 'est' {(k, m): float},
    'draws' {(k, m): array}, 'n_people', 'n_scored_rows' {k: per-offset rows}."""
    ks = sorted(counts)
    tot = sum(counts[k][:, 0, 0, :].sum(axis=1) for k in ks[:1])
    keep = tot > 0
    n_eff = int(keep.sum())
    rng = np.random.default_rng(seed)
    W = rng.multinomial(n_eff, np.full(n_eff, 1.0 / n_eff), size=n_boot).astype(np.float64)
    methods = (0, 1) if sensing else (0,)
    est, draws, rows = {}, {}, {}
    for k in ks:
        C = counts[k][keep]                                    # (n, k, 2, 4)
        rows[k] = int(C[:, 0, 0, :].sum())
        point = ba_counts(C.sum(axis=0)).mean(axis=0)          # (2,)
        D = (W @ C.reshape(n_eff, -1)).reshape(n_boot, k, 2, 4)
        bd = ba_counts(D).mean(axis=1)                         # (n_boot, 2)
        for m in methods:
            est[(k, m)] = float(point[m])
            draws[(k, m)] = bd[:, m]
    return {"est": est, "draws": draws, "n_people": n_eff, "n_scored_rows": rows, "ks": ks,
            "sensing": sensing}


def derived(summ: Dict) -> pd.DataFrame:
    """loss(k) = BA(1, no) - BA(k, no); gain(k) = BA(k, sens) - BA(k, no);
    recovery(k) = gain(k) / loss(k), with joint-draw percentile intervals."""
    E, D = summ["est"], summ["draws"]
    rows = []

    def add(q, k, e, d):
        lo, hi = percentile_interval(d)
        rows.append(dict(quantity=q, k=k, estimate=e, lo=float(lo), hi=float(hi),
                         n_people=summ["n_people"]))
    for k in summ["ks"]:
        add("ba_no_sensing", k, E[(k, 0)], D[(k, 0)])
        if summ["sensing"]:
            add("ba_sensing", k, E[(k, 1)], D[(k, 1)])
            add("sensing_gain", k, E[(k, 1)] - E[(k, 0)], D[(k, 1)] - D[(k, 0)])
        if k != 1 and 1 in summ["ks"]:
            loss_e, loss_d = E[(1, 0)] - E[(k, 0)], D[(1, 0)] - D[(k, 0)]
            add("loss_vs_weekly", k, loss_e, loss_d)
            if summ["sensing"]:
                with np.errstate(invalid="ignore", divide="ignore"):
                    add("recovery", k, (E[(k, 1)] - E[(k, 0)]) / loss_e,
                        (D[(k, 1)] - D[(k, 0)]) / loss_d)
    return pd.DataFrame(rows)


def _in(x, rng_):
    return bool(rng_[0] <= x <= rng_[1])


def q6_verdict(der: pd.DataFrame) -> Dict:
    """Section 7, Q6.  Order of checks (fixed before the run):
    1. loss(13) interval includes zero, or lies wholly below zero -> recovery
       undefined -> UNDETERMINED;
    2. recovery(13) > 0.5 -> FAILED ('we are wrong');
    3. loss(4) in [0.02, 0.03] and loss(13) in [0.03, 0.06] and
       recovery(13) < 0.25 -> HELD;
    4. otherwise UNDETERMINED (neither rule met).
    Ranges are closed and checked on unrounded point estimates."""
    g = der.set_index(["quantity", "k"])
    l4, l13, rec = g.loc[("loss_vs_weekly", 4)], g.loc[("loss_vs_weekly", 13)], g.loc[("recovery", 13)]
    checks = {
        "loss4_in_0.02_0.03": _in(l4.estimate, LOSS4_RANGE),
        "loss13_in_0.03_0.06": _in(l13.estimate, LOSS13_RANGE),
        "recovery13_below_0.25": bool(rec.estimate < HELD_RECOVERY_MAX),
        "recovery13_above_0.5": bool(rec.estimate > WRONG_RECOVERY_MIN),
        "loss13_interval_includes_zero": bool(l13.lo <= 0 <= l13.hi),
        "loss13_interval_below_zero": bool(l13.hi < 0),
    }
    if checks["loss13_interval_includes_zero"] or checks["loss13_interval_below_zero"]:
        v, why = "undetermined", ("the 95% interval of the 13-week loss includes zero, so the recovery "
                                  "share is undefined" if checks["loss13_interval_includes_zero"] else
                                  "the 13-week loss is negative (thinning improved accuracy), so the "
                                  "recovery share is undefined")
    elif checks["recovery13_above_0.5"]:
        v, why = "failed", "sensing recovers more than half of the 13-week loss"
    elif checks["loss4_in_0.02_0.03"] and checks["loss13_in_0.03_0.06"] and checks["recovery13_below_0.25"]:
        v, why = "held", "both losses fall in their ranges and sensing recovers less than a quarter"
    else:
        miss = [c for c in ("loss4_in_0.02_0.03", "loss13_in_0.03_0.06", "recovery13_below_0.25")
                if not checks[c]]
        v, why = "undetermined", "neither rule is met (missed: " + ", ".join(miss) + ")"
    return {"verdict": v, "reason": why, "checks": checks,
            "loss4": l4.to_dict(), "loss13": l13.to_dict(), "recovery13": rec.to_dict()}


# --------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------
def simulate_budget_study(world, rng: np.random.Generator, n_people: int = 300, n_weeks: int = 160,
                          p_missing: float = 0.0, floor: bool = False, signal: float = 0.0,
                          feature_noise: float = 1.0, p_feature_missing: float = 0.0
                          ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Simulated answers and weekly features (no real data).

    Scores: sim.simulate_panel(world).  floor=False: Gaussian score, label =
    score above its 62nd percentile (the plan's reading, 38% positive).
    floor=True: PHQ4Transform integers, label = total >= 3.
    Features: feature 0 = signal * (slow + fast part of the score, i.e. its
    time-varying state) + noise; features 1-5 = a person offset + noise.
    signal = 0 gives pure-noise sensing.  Each answered week is missing with
    p_missing; each feature-week with p_feature_missing."""
    from scipy import stats
    from pnstudy.sim import PHQ4Transform

    n, T = n_people, n_weeks
    # simulate the parts separately so the time-varying state is known
    def ar1(var, phi):
        if var <= 0:
            return np.zeros((n, T))
        from scipy.signal import lfilter
        inn = rng.standard_normal((n, T)) * np.sqrt(var * (1 - phi * phi))
        inn[:, 0] = rng.standard_normal(n) * np.sqrt(var)
        return lfilter([1.0], [1.0, -phi], inn, axis=1)
    state = ar1(world.var_a, world.phi_a) + ar1(world.var_s, world.phi_s)
    z = state + (rng.standard_normal(n) * np.sqrt(world.var_u))[:, None] \
        + rng.standard_normal((n, T)) * np.sqrt(world.var_e)
    if floor:
        val = PHQ4Transform.from_shares()(z)
        y = val >= LABEL_CUT
    else:
        val = z
        y = z > stats.norm.ppf(0.62) * np.sqrt(world.total)
    ok = rng.random((n, T)) >= p_missing
    ii, tt = np.nonzero(ok)
    uid = np.array([f"s{i:04d}" for i in range(n)])
    ans = pd.DataFrame({"uid": uid[ii], "week": tt, "value": val[ii, tt],
                        "y": y[ii, tt].astype(np.int8), "cohort": ii % 2})
    sd_state = np.sqrt(max(world.var_a + world.var_s, 1e-12))
    F = rng.standard_normal((n, T, len(FEATURES))) * feature_noise
    F[:, :, 1:] += rng.standard_normal((n, 1, len(FEATURES) - 1)) * 2.0
    F[:, :, 0] += signal * state / sd_state
    F[rng.random(F.shape) < p_feature_missing] = np.nan
    fi, ft = np.meshgrid(np.arange(n), np.arange(T), indexing="ij")
    feat = pd.DataFrame(F.reshape(-1, len(FEATURES)), columns=list(FEATURES))
    feat.insert(0, "week", ft.ravel())
    feat.insert(0, "uid", uid[fi.ravel()])
    return ans, feat


def sim_plan_check(n_people: int = 400, n_weeks: int = 160, seed: int = SEED,
                   ks: Sequence[int] = (1, 4, 13)) -> pd.DataFrame:
    """Module F no-sensing pipeline on complete Gaussian panels of the four
    worlds (the plan's reading: 38% positive label, weekly answers), compared
    with the plan's simulated label-budget numbers (lowest and highest world)
    within pdf_check.TOL."""
    from pnstudy.sim import four_worlds, WORLD_ORDER
    W = four_worlds()
    rng = np.random.default_rng(seed)
    ba = {}
    for name in WORLD_ORDER:
        ans, _ = simulate_budget_study(W[name], rng, n_people, n_weeks)
        pan = build_panel(ans)
        counts, _ = run_budget(pan, ks=ks, sensing=False, score_ks=KS)
        for k in ks:
            ba[(name, k)] = float(ba_counts(counts[k][:, :, 0].sum(axis=0)).mean())
    rows = []
    for k in ks:
        v = [ba[(nm, k)] for nm in WORLD_ORDER]
        lo, hi = PLAN_SIM_BA[k]
        for which, plan, ours in (("lowest world", lo, min(v)), ("highest world", hi, max(v))):
            rows.append(dict(k=k, which=which, plan_value=plan, module_f_value=round(ours, 4),
                             abs_diff=round(abs(ours - plan), 4),
                             within_tol=bool(abs(ours - plan) <= PLAN_TOL + 1e-9),
                             worlds=" | ".join(f"{nm}: {ba[(nm, k)]:.4f}" for nm in WORLD_ORDER)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# real-data preparation (aggregate outputs only)
# --------------------------------------------------------------------------
PW_COLS = ["uid", "week_start", "cohort", "period", "post_commencement",
           "flag_person_ge52_answered_weeks", "phq4_total_first", "flag_week_ge4_sensing_days",
           "sleep_duration_mean", "unlock_duration_ep_0_mean", "unlock_num_ep_0_mean",
           "act_still_ep_0_mean", "loc_visit_num_ep_0_mean", "n_days_loc_visit_num_ep_0"]


def weekly_features(pw: pd.DataFrame, pday: pd.DataFrame, distance_stat: str = "mean") -> pd.DataFrame:
    """Long uid, week, cohort, six features with B12/B13 applied, for every
    person-week of ``pw`` that is not post-commencement (B20).

    sleep, unlock time, unlocks, sedentary: weekly mean, valid if the week has
    >= 4 sensing days.  locations visited: weekly mean, valid if >= 4 days have
    it.  distance (B13): days above 40,075 km missing, log(1 + metres) per day,
    weekly mean (or median), valid if >= 4 days have a value after the cap."""
    d = pw[~pw["post_commencement"].astype(bool)]
    out = pd.DataFrame({"uid": d["uid"].to_numpy(), "week": mb.week_index(d["week_start"]),
                        "cohort": d["cohort"].to_numpy()})
    ok4 = d["flag_week_ge4_sensing_days"].astype(bool).to_numpy()
    for f in ("sleep_duration", "unlock_duration_ep_0", "unlock_num_ep_0", "act_still_ep_0"):
        out[f] = np.where(ok4, d[f + "_mean"].to_numpy(float), np.nan)
    okv = d["n_days_loc_visit_num_ep_0"].to_numpy() >= 4
    out["loc_visit_num_ep_0"] = np.where(okv, d["loc_visit_num_ep_0_mean"].to_numpy(float), np.nan)
    v = pday["loc_dist_ep_0"].to_numpy(float).copy()
    v[v > sm.DIST_CAP_M] = np.nan
    dd = pd.DataFrame({"uid": pday["uid"].to_numpy(), "week": mb.week_index(pday["week_start"]),
                       "x": np.log1p(v)}).dropna()
    g = dd.groupby(["uid", "week"])["x"]
    agg = pd.DataFrame({"n": g.size(), "m": g.median() if distance_stat == "median" else g.mean()})
    agg = agg[agg["n"] >= 4]
    out = out.merge(agg["m"].rename("loc_dist_ep_0").reset_index(), on=["uid", "week"], how="left")
    return out[["uid", "week", "cohort"] + list(FEATURES)]


def remove_shared_calendar(feat: pd.DataFrame, min_others: int = B14_MIN_OTHERS) -> pd.DataFrame:
    """B14: each feature minus the leave-one-out mean of the other students in
    the same cohort and week (>= min_others others with a valid value; else
    missing)."""
    out = feat.copy()
    for f in FEATURES:
        v = out[f].astype(float)
        g = v.groupby([out["cohort"], out["week"]])
        cnt, s = g.transform("count"), g.transform("sum")
        others = cnt - v.notna().astype(int)
        loo = (s - v.fillna(0.0)) / others.where(others > 0)
        out[f] = np.where(others >= min_others, v - loo, np.nan)
    return out


def _answers(pw: pd.DataFrame, period=None) -> pd.DataFrame:
    a = mb.prepare_long(pw, main_only=True, drop_post_commencement=True, period=period)
    a["y"] = (a["value"] >= LABEL_CUT).astype(np.int8)
    return a


def _run_one(name: str, status: str, panel: Panel, ks, note: str, log, sensing=True):
    t0 = time.time()
    counts, info = run_budget(panel, ks=ks, sensing=sensing, score_ks=KS)
    summ = summarize(counts, sensing=sensing)
    der = derived(summ)
    der.insert(0, "run", name)
    der["status"] = status
    der["note"] = note
    der["n_scored_weeks_per_offset"] = der["k"].map(summ["n_scored_rows"])
    ppy = {k: prompts_per_year(panel, k) for k in ks}
    der["prompts_per_year"] = der["k"].map(ppy)
    info.insert(0, "run", name)
    if log:
        log(f"run {name}: {time.time() - t0:.0f} s, {summ['n_people']} people")
    return der, info, summ


def run_module_f(pw: pd.DataFrame, pday: pd.DataFrame, log=print) -> Dict:
    """The registered Module F analysis on the real tables (main run and the
    section-8 robustness runs that apply), plus one EXPLORATORY run (B14).
    Returns aggregate tables only."""
    ans = _answers(pw)
    feat = weekly_features(pw, pday, "mean")
    pan = build_panel(ans, feat)
    der_all, info_all = [], []
    der, info, summ = _run_one("main", "registered", pan, KS, "", log)
    verdict = q6_verdict(der)
    der_all.append(der); info_all.append(info)
    comp = mb.completers(pw)
    uniq = np.array(sorted(ans["uid"].unique()))
    is_comp = np.isin(uniq, list(comp))
    runs = [("completers_B5", "registered", pan.subset(is_comp), "B5 completers within the main set"),
            ("cohort_2017", "registered", pan.subset(pan.cohort == 2017), "cohort 2017 alone"),
            ("cohort_2018", "registered", pan.subset(pan.cohort == 2018), "cohort 2018 alone")]
    a_pre = _answers(pw, period=["pre_remote"])
    runs.append(("pre_remote_weeks", "registered", build_panel(a_pre, feat),
                 "only weeks before 16 Mar 2020 (period pre_remote, B9); 60/40 split within them"))
    feat_med = weekly_features(pw, pday, "median")
    runs.append(("distance_weekly_median_B13", "registered", build_panel(ans, feat_med),
                 "distance as weekly median of log(1 + metres); other features unchanged"))
    feat_b14 = remove_shared_calendar(feat)
    runs.append(("shared_calendar_removed_B14", "EXPLORATORY", build_panel(ans, feat_b14),
                 "EXPLORATORY: each feature minus the leave-one-out cohort-week mean (B14) before the "
                 "window means; not in the Module F registration text"))
    skipped = []
    for name, status, p, note in runs:
        n_scorable = int(np.sum(p.n_ans > max(KS))) if p.n > 0 else 0
        if n_scorable < MIN_GROUP:
            skipped.append(f"{name}: {n_scorable} people with a scored week (< {MIN_GROUP}); not run")
            continue
        d, i, _ = _run_one(name, status, p, VERDICT_KS, note, log)
        der_all.append(d); info_all.append(i)
    return {"derived": pd.concat(der_all, ignore_index=True),
            "fit_info": pd.concat(info_all, ignore_index=True),
            "verdict": verdict, "n_people_main": summ["n_people"],
            "n_completers_in_main": int(is_comp.sum()), "skipped_runs": skipped}


# --------------------------------------------------------------------------
# output tables
# --------------------------------------------------------------------------
def label_budget_table(der: pd.DataFrame, fit_info: pd.DataFrame) -> pd.DataFrame:
    """One row per run and k: prompts per year, BA with and without sensing,
    gain and loss with intervals, people and scored weeks."""
    rows = []
    for (run, k), g in der.groupby(["run", "k"], sort=False):
        q = g.set_index("quantity")
        r = dict(run=run, status=q["status"].iloc[0], k=k, nominal_prompts_per_year=WEEKS_PER_YEAR / k,
                 prompts_per_year=q["prompts_per_year"].iloc[0])
        for name in ("ba_no_sensing", "ba_sensing", "sensing_gain", "loss_vs_weekly"):
            if name in q.index:
                r[name], r[name + "_lo"], r[name + "_hi"] = q.loc[name, ["estimate", "lo", "hi"]]
            else:
                r[name] = r[name + "_lo"] = r[name + "_hi"] = np.nan
        fi = fit_info[(fit_info["run"] == run) & (fit_info["k"] == k)]
        r.update(n_people=int(q["n_people"].iloc[0]),
                 n_scored_weeks_per_offset=int(q["n_scored_weeks_per_offset"].iloc[0]),
                 n_offsets=int(len(fi)),
                 offsets_lr_chosen=int((fi["chosen_model"] == "lr").sum()),
                 offsets_gbt_chosen=int((fi["chosen_model"] == "gbt").sum()),
                 lambda_median=float(fi["lam"].median()))
        rows.append(r)
    return pd.DataFrame(rows)


def recovery_table(der: pd.DataFrame) -> pd.DataFrame:
    keep = der["quantity"].isin(["loss_vs_weekly", "sensing_gain", "recovery"]) & (der["k"] != 1)
    cols = ["run", "status", "quantity", "k", "estimate", "lo", "hi", "n_people", "note"]
    return der.loc[keep, cols].reset_index(drop=True)


def _f(x, d=3):
    return "NA" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def verdict_markdown(out: Dict, meta: Dict) -> str:
    v = out["verdict"]
    der = out["derived"]
    m = der[der["run"] == "main"].set_index(["quantity", "k"])
    n = out["n_people_main"]

    def iv(q, k):
        r = m.loc[(q, k)]
        return f"{_f(r.estimate)} [{_f(r.lo)}, {_f(r.hi)}]"
    L = ["# Q6 verdict: how many questionnaires can sensing save?", "",
         f"**Verdict: {v['verdict'].upper()}** (pre-registration section 7, Q6): {v['reason']}.", "",
         f"Analysis set: {n} people with at least 52 answered weeks (B4) and a scored target week; "
         "post-commencement weeks dropped (B20); label PHQ-4 total (first answer of the ISO week) >= 3 (B8). "
         "Answers thinned to one every k answered weeks, every phase offset run and averaged. "
         "Fitting part: first 60% of each person's answered weeks; scored part: the last 40%. "
         "Intervals: 2,000-draw person bootstrap, joint draws for every quantity (B17).", "",
         "## Conditions of the rule (point estimates, closed ranges; 95% joint-draw intervals)", "",
         "| condition | value | result |", "|---|---|---|",
         f"| loss(4) = BA(weekly) - BA(every 4) in 0.02-0.03 | {iv('loss_vs_weekly', 4)} | "
         f"{'hit' if v['checks']['loss4_in_0.02_0.03'] else 'missed'} |",
         f"| loss(13) in 0.03-0.06 | {iv('loss_vs_weekly', 13)} | "
         f"{'hit' if v['checks']['loss13_in_0.03_0.06'] else 'missed'} |",
         f"| recovery(13) < 0.25 (held rule) | {iv('recovery', 13)} | "
         f"{'hit' if v['checks']['recovery13_below_0.25'] else 'missed'} |",
         f"| recovery(13) > 0.5 (we are wrong) | {iv('recovery', 13)} | "
         f"{'yes' if v['checks']['recovery13_above_0.5'] else 'no'} |",
         f"| interval of loss(13) includes zero (recovery undefined) | {iv('loss_vs_weekly', 13)} | "
         f"{'yes' if v['checks']['loss13_interval_includes_zero'] else 'no'} |", "",
         "## Balanced accuracy by answer budget (main run)", "",
         "| k | prompts per year | BA without sensing | BA with sensing | sensing gain |",
         "|---|---|---|---|---|"]
    lb = label_budget_table(der, out["fit_info"])
    for _, r in lb[lb["run"] == "main"].iterrows():
        L.append(f"| {r.k} | {r.prompts_per_year:.1f} | {_f(r.ba_no_sensing)} [{_f(r.ba_no_sensing_lo)}, "
                 f"{_f(r.ba_no_sensing_hi)}] | {_f(r.ba_sensing)} [{_f(r.ba_sensing_lo)}, {_f(r.ba_sensing_hi)}] | "
                 f"{_f(r.sensing_gain)} [{_f(r.sensing_gain_lo)}, {_f(r.sensing_gain_hi)}] |")
    L += ["", "## Robustness runs (k = 1, 4, 13)", "",
          "| run | status | people | loss(4) | loss(13) | recovery(13) |", "|---|---|---|---|---|---|"]
    for run, g in der[der["run"] != "main"].groupby("run", sort=False):
        q = g.set_index(["quantity", "k"])

        def iv2(qq, k):
            r = q.loc[(qq, k)]
            return f"{_f(r.estimate)} [{_f(r.lo)}, {_f(r.hi)}]"
        L.append(f"| {run} | {g['status'].iloc[0]} | {int(g['n_people'].iloc[0])} | {iv2('loss_vs_weekly', 4)} | "
                 f"{iv2('loss_vs_weekly', 13)} | {iv2('recovery', 13)} |")
    for sk in out.get("skipped_runs", []):
        L.append(f"| {sk} | | | | | |")
    L += ["", "## Run record", ""] + [f"- {k}: {v_}" for k, v_ in meta.items()]
    return "\n".join(L) + "\n"


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Module F (Q6) single real-data run")
    ap.add_argument("--data", required=True, help="folder holding person_week.parquet, person_day.parquet")
    ap.add_argument("--out", required=True, help="output folder for aggregate tables")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t_start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    pw = pd.read_parquet(os.path.join(a.data, "person_week.parquet"), columns=PW_COLS)
    pday = pd.read_parquet(os.path.join(a.data, "person_day.parquet"),
                           columns=["uid", "week_start", "loc_dist_ep_0"])
    out = run_module_f(pw, pday, log=lambda s: print(s, flush=True))
    lb = label_budget_table(out["derived"], out["fit_info"])
    lb.to_csv(os.path.join(a.out, "label_budget.csv"), index=False)
    recovery_table(out["derived"]).to_csv(os.path.join(a.out, "recovery.csv"), index=False)
    fi = out["fit_info"].copy()
    fi.to_csv(os.path.join(a.out, "fit_details.csv"), index=False)
    t_end = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta = {"module_f.py sha256": _sha256(__file__), "real run start (UTC)": t_start,
            "real run end (UTC)": t_end, "people in main set scored": out["n_people_main"],
            "completers (B5) in main set": out["n_completers_in_main"],
            "bootstrap": f"{N_BOOT} person draws, seed {SEED}"}
    with open(os.path.join(a.out, "q6_verdict.md"), "w") as fh:
        fh.write(verdict_markdown(out, meta))
    print("VERDICT:", out["verdict"]["verdict"], "|", out["verdict"]["reason"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
