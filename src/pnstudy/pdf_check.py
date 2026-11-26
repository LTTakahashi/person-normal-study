"""Reproduce the plan's simulated numbers (pages 1, 12-14) from the rebuilt
four-world simulator and tabulate  pdf value / our value / assumption.

Run:  python -m pnstudy.pdf_check  [out_csv]

No real data is used.  Every reading that the PDF leaves open is written down
in ``READINGS`` below; the primary reading was fixed before the numbers were
computed, and alternative readings are reported as separate, labelled rows
(``reading='alternative'``) that do NOT count towards the reproduced total.
"""
from __future__ import annotations

import sys
from typing import Dict, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .sim import four_worlds, simulate_panel, World, WORLD_ORDER
from .statespace import memory_weights, weight_share_older_than

TOL = 0.02
P_POS = 0.38
CLASS_SHARES = (0.62, 0.22, 0.11, 0.05)      # ASSUMED; only the first is in the PDF
ALT_CLASS_SHARES = ((0.62, 0.26, 0.09, 0.03), (0.62, 0.19, 0.12, 0.07))

READINGS = {
    "worlds": "Shares and half-lives as printed (rounded); error 20%; fast share = remainder; "
              "fast phi solved so that r(1) = 0.72 exactly; r(15) not tuned further.",
    "label": "Yes/no label = the week's score above the 62nd percentile of all scores "
             "(38% positive); Gaussian scores.",
    "baseline": "Baseline = mean of 8 consecutive weekly answers; its age = weeks from the "
                "last of the 8 to the labelled week (1, 52, 156).",
    "rule": "A predictor says 'yes' when it is above its own 62nd percentile (it predicts 38% "
            "positive). Alternative: the same cut-point as the label on the score scale.",
    "old_weight": "Best linear prediction of next week from weekly answers over the previous "
                  "three years (156 weeks); 'weight an answer over a year old deserves' = share "
                  "of the summed weights on answers more than 52 weeks old. Alternatives: "
                  "two-year (104) and four-year (208) histories.",
    "past_year": "Correlation between next week's answer and its best linear prediction from "
                 "the 52 previous weekly answers.",
    "budget": "Answers every k weeks (k = 1 weekly, 4 monthly, 13 once a term) over the past "
              "year; best linear prediction of each week from the answers before it; balanced "
              "accuracy averaged over the 1..k weeks since the latest answer; range over worlds.",
    "four_class": f"Gaussian score cut into four classes with shares {CLASS_SHARES} (only the "
                  "first share, about 62%, is in the PDF; the other three are assumed); score = "
                  "accuracy; target = next week's class; modal class of the last 8 weeks with "
                  "ties going to the lowest class.",
}


def binary_ba(rho: float, p_pos: float = P_POS, pred_sd: float | None = None) -> float:
    """Balanced accuracy when a Gaussian predictor with correlation ``rho`` to
    a Gaussian score is thresholded to predict 'score above its (1-p_pos)
    quantile'.

    pred_sd=None: the predictor is cut at its own (1-p_pos) quantile.
    pred_sd=s:    the predictor (sd s, score sd 1, same mean) is cut at the
                  label's cut-point on the score scale.
    """
    c = stats.norm.ppf(1 - p_pos)
    cp = c if pred_sd is None else c / pred_sd
    both_neg = stats.multivariate_normal.cdf([c, cp], mean=[0, 0], cov=[[1, rho], [rho, 1]])
    spec = both_neg / (1 - p_pos)
    # P(y>c, p>cp) = 1 - P(y<c) - P(p<cp) + both_neg
    sens = (1 - (1 - p_pos) - stats.norm.cdf(cp) + both_neg) / p_pos
    return float(0.5 * (sens + spec))


def window_mean_stats(w: World, age: int, n: int = 8):
    """(correlation with the target week, sd) of the mean of n weekly answers
    whose most recent one is ``age`` weeks before the target."""
    lags = age + np.arange(n)
    cov = w.autocov(lags).mean()
    var = w.autocov(lags[:, None] - lags[None, :]).mean()
    return float(cov / np.sqrt(var * w.total)), float(np.sqrt(var / w.total))


def params_of(w: World) -> Dict[str, float]:
    return dict(var_u=w.var_u, var_a=w.var_a, var_s=w.var_s, var_e=w.var_e,
                phi_a=w.phi_a, phi_s=w.phi_s)


def budget_ba(w: World, k: int, history: int = 52) -> float:
    """Balanced accuracy with one answer every k weeks (see READINGS['budget'])."""
    out = []
    for d in range(1, k + 1):
        lags = np.arange(d, history + 1, k)
        out.append(binary_ba(memory_weights(params_of(w), lags)["r"]))
    return float(np.mean(out))


def four_class_mc(w: World, shares: Sequence[float], rng, n_people=4000, n_weeks=60,
                  tie="lowest") -> Dict[str, float]:
    """Monte-Carlo accuracy of three no-sensor rules on the four-class task."""
    z = simulate_panel(w, n_people, n_weeks, rng)
    cuts = stats.norm.ppf(np.cumsum(shares)[:-1])
    cls = np.searchsorted(cuts, z)                      # 0..3
    tgt = cls[:, 8:]
    out = {"always_normal": float((tgt == 0).mean()),
           "repeat_last": float((tgt == cls[:, 7:-1]).mean())}
    counts = np.zeros((4,) + tgt.shape, dtype=np.int16)
    for j in range(8):
        past = cls[:, j:n_weeks - 8 + j]
        for c in range(4):
            counts[c] += past == c
    if tie == "lowest":
        modal = counts.argmax(axis=0)
    else:  # ties go to the most recent answer's class when it is among the tied
        last = cls[:, 7:-1]
        mx = counts.max(axis=0)
        last_cnt = np.take_along_axis(counts, last[None], axis=0)[0]
        modal = np.where(last_cnt == mx, last, counts.argmax(axis=0))
    out["modal_8"] = float((tgt == modal).mean())
    return out


def repeat_last_exact(r1: float, shares: Sequence[float]) -> float:
    """P(same class two weeks running) for bivariate normal scores, corr r1."""
    cuts = np.concatenate([[-8.5], stats.norm.ppf(np.cumsum(shares)[:-1]), [8.5]])
    mvn = stats.multivariate_normal(mean=[0, 0], cov=[[1, r1], [r1, 1]])
    tot = 0.0
    for a, b in zip(cuts[:-1], cuts[1:]):
        tot += mvn.cdf([b, b]) - mvn.cdf([a, b]) - mvn.cdf([b, a]) + mvn.cdf([a, a])
    return float(tot)


def ba_mc(w: World, rng, ages=(1, 52, 156), n_people=6000, n_weeks=176) -> Dict[int, float]:
    """Monte-Carlo check of the eight-week-mean balanced accuracy."""
    z = simulate_panel(w, n_people, n_weeks, rng, dtype=np.float32)
    cs = np.cumsum(np.concatenate([np.zeros((n_people, 1), np.float32), z], axis=1), axis=1)
    out = {}
    for g in ages:
        t0 = g + 7                                  # first target with a full window
        tg = z[:, t0:]
        end = np.arange(t0, n_weeks) - g            # last baseline week
        base = (cs[:, end + 1] - cs[:, end - 7]) / 8.0
        y = tg > np.quantile(tg, 1 - P_POS)
        p = base > np.quantile(base, 1 - P_POS)
        out[g] = float(0.5 * ((p & y).sum() / y.sum() + (~p & ~y).sum() / (~y).sum()))
    return out


PDF = {
    "ba": {"Fixed baseline": (0.76, 0.73, 0.72), "Half-year season": (0.76, 0.69, 0.68),
           "One-year drift": (0.76, 0.68, 0.64), "No fixed baseline": (0.76, 0.66, 0.58)},
    "old_weight": {"Fixed baseline": 0.31, "Half-year season": 0.10,
                   "One-year drift": 0.05, "No fixed baseline": 0.00},
}


def build_table(seed: int = 20261122, mc: bool = True) -> pd.DataFrame:
    W = four_worlds()
    rng = np.random.default_rng(seed)
    rows = []

    def add(quantity, world, pdf, ours, assumption, reading="primary", mc_value=np.nan):
        rows.append(dict(quantity=quantity, world=world, pdf_value=pdf, our_value=round(ours, 4),
                         mc_value=mc_value if np.isnan(mc_value) else round(mc_value, 4),
                         abs_diff=round(abs(ours - pdf), 4),
                         within_0_02=bool(abs(ours - pdf) <= TOL + 1e-9),
                         reading=reading, assumption=assumption))

    # tuning targets and year-three retest
    for n in WORLD_ORDER:
        add("retest at 1 week", n, 0.72, float(W[n].r(1)), READINGS["worlds"],
            reading="by construction")
        add("retest at 15 weeks", n, 0.53, float(W[n].r(15)), READINGS["worlds"])
    r156 = {n: float(W[n].r(156)) for n in WORLD_ORDER}
    add("retest at year three (highest world)", "Fixed baseline", 0.53, max(r156.values()),
        READINGS["worlds"] + " Year three = 156 weeks.")
    add("retest at year three (lowest world)", "No fixed baseline", 0.23, min(r156.values()),
        READINGS["worlds"] + " Year three = 156 weeks.")
    add("retest gap between extreme worlds at year three", "all", 0.30,
        max(r156.values()) - min(r156.values()), READINGS["worlds"])

    # eight-week mean balanced accuracy
    ass = " ".join([READINGS["label"], READINGS["baseline"], READINGS["rule"]])
    for n in WORLD_ORDER:
        mcv = ba_mc(W[n], rng) if mc else {}
        for age, lab, pdf in zip((1, 52, 156), ("1 week", "1 year", "3 years"), PDF["ba"][n]):
            rho, sd = window_mean_stats(W[n], age)
            add(f"balanced accuracy, 8-week mean, baseline {lab} old", n, pdf, binary_ba(rho),
                ass, mc_value=mcv.get(age, np.nan))
            add(f"balanced accuracy, 8-week mean, baseline {lab} old", n, pdf,
                binary_ba(rho, pred_sd=sd), "As primary, but the mean is cut at the label's "
                "own cut-point on the score scale.", reading="alternative")

    # weight on answers over a year old
    for n in WORLD_ORDER:
        for H, rd in ((156, "primary"), (104, "alternative"), (208, "alternative")):
            mw = memory_weights(params_of(W[n]), np.arange(1, H + 1))
            a = READINGS["old_weight"] if rd == "primary" else f"As primary with a {H}-week history."
            add("weight an answer over a year old deserves", n, PDF["old_weight"][n],
                weight_share_older_than(mw, 52), a, reading=rd)

    # past year predicts next week
    for n in WORLD_ORDER:
        add("past year of weekly answers predicts next week (r)", n, 0.78,
            memory_weights(params_of(W[n]), np.arange(1, 53))["r"], READINGS["past_year"])

    # label budget without sensing
    ass = " ".join([READINGS["label"], READINGS["budget"], READINGS["rule"]])
    for k, lab, (lo, hi) in ((1, "weekly", (0.78, 0.79)), (4, "monthly", (0.75, 0.77)),
                             (13, "once a term", (0.72, 0.75))):
        v = [budget_ba(W[n], k) for n in WORLD_ORDER]
        add(f"no-sensing balanced accuracy, {lab} answers (lowest world)", "range", lo, min(v), ass)
        add(f"no-sensing balanced accuracy, {lab} answers (highest world)", "range", hi, max(v), ass)

    # four-class task
    if mc:
        res = {n: four_class_mc(W[n], CLASS_SHARES, rng) for n in WORLD_ORDER}
        mean = {k: float(np.mean([res[n][k] for n in WORLD_ORDER])) for k in res[WORLD_ORDER[0]]}
        rng_txt = {k: (min(res[n][k] for n in WORLD_ORDER), max(res[n][k] for n in WORLD_ORDER))
                   for k in mean}
        a4 = READINGS["four_class"]
        add("four-class accuracy, always 'normal'", "all", 0.63, CLASS_SHARES[0], a4,
            mc_value=mean["always_normal"])
        add("four-class accuracy, repeat last week's class", "all", 0.66,
            repeat_last_exact(0.72, CLASS_SHARES), a4, mc_value=mean["repeat_last"])
        add("four-class accuracy, modal class of last eight weeks", "mean of worlds", 0.68,
            mean["modal_8"], a4 + f" Monte Carlo; range over worlds {rng_txt['modal_8'][0]:.3f}"
            f"-{rng_txt['modal_8'][1]:.3f}.", mc_value=mean["modal_8"])
        for sh in ALT_CLASS_SHARES:
            r2 = [four_class_mc(W[n], sh, rng) for n in WORLD_ORDER]
            add("four-class accuracy, repeat last week's class", "all", 0.66,
                repeat_last_exact(0.72, sh), f"As primary with assumed class shares {sh}.",
                reading="alternative")
            add("four-class accuracy, modal class of last eight weeks", "mean of worlds", 0.68,
                float(np.mean([r["modal_8"] for r in r2])),
                f"As primary with assumed class shares {sh}.", reading="alternative")
        r3 = [four_class_mc(W[n], CLASS_SHARES, rng, tie="recent") for n in WORLD_ORDER]
        add("four-class accuracy, modal class of last eight weeks", "mean of worlds", 0.68,
            float(np.mean([r["modal_8"] for r in r3])),
            "As primary, ties going to the most recent answer's class.", reading="alternative")
    return pd.DataFrame(rows)


def main(out_csv: str = "results/simulation/pdf_table_check.csv") -> pd.DataFrame:
    df = build_table()
    df.to_csv(out_csv, index=False)
    prim = df[df.reading == "primary"]
    print(f"rows true by construction (not counted): {int((df.reading == 'by construction').sum())}")
    print(f"primary rows: {len(prim)}; within +/-{TOL}: {int(prim.within_0_02.sum())}; "
          f"not within: {int((~prim.within_0_02).sum())}")
    return df


if __name__ == "__main__":
    main(*sys.argv[1:])
