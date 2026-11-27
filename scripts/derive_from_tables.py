"""Post hoc quantities derived from the committed aggregate result tables. No participant data is read.

1. Headroom: how much of next week's PHQ-4 a person's past answers predict (R2), against the ceilings
   implied by the Module B state-space parameters and by the same-week retest (the reliability, which
   caps R2 for any predictor of a single answer).
2. Operational expiry age: the first gap at which the retest correlation stays below 0.5 for four
   consecutive gaps. Below 0.5, a deviation from a single old week is noisier than a deviation from
   the population mean (Var(x_t - x_old) = 2 s^2 (1 - r) > s^2).
3. Boundary contrast: four-week retest across a boundary (term change, March 2020, OS release)
   minus four-week retest with no boundary, for the PHQ-4 and the six features.
4. Self-similarity of the six-feature vector by gap.

These are exploratory readings of registered outputs, not registered analyses.
Usage:  python scripts/derive_from_tables.py --results results --out results/derived/derived_from_tables.csv
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd


def first_below(d: pd.DataFrame, col: str, thr: float = 0.5, run: int = 4):
    d = d.sort_values("gap")
    v, gaps = (d[col] < thr).values, d["gap"].values
    for i in range(len(v) - run + 1):
        if v[i:i + run].all():
            return float(gaps[i])
    return np.nan


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/derived/derived_from_tables.csv")
    a = ap.parse_args(argv)
    R = a.results
    rows = []

    def add(block, item, quantity, estimate, lo=np.nan, hi=np.nan, source=""):
        rows.append(dict(block=block, item=item, quantity=quantity, estimate=estimate, lo=lo, hi=hi, source=source))

    s = pd.read_csv(f"{R}/moduleB/statespace_fit.csv").set_index("quantity")["estimate"]
    vu, va, vs, ve = (s[f"param_var_{k}"] for k in "uase")
    pa, ps = s["param_phi_a"], s["param_phi_s"]
    tot = vu + va + vs + ve
    mw = pd.read_csv(f"{R}/moduleB/memory_weights.csv").set_index("quantity")
    rh = mw.loc["r_prediction"]
    sw = pd.read_csv(f"{R}/moduleB/same_week_ceiling.csv").iloc[0]
    src = "moduleB/statespace_fit.csv"
    add("headroom", "phq4", "r, best linear forecast from past answers (model-implied)", rh["estimate"], rh["lo"], rh["hi"], "moduleB/memory_weights.csv")
    add("headroom", "phq4", "R2, forecast from past answers (model-implied)", rh["estimate"] ** 2, source="moduleB/memory_weights.csv")
    res_fore = va * (1 - pa ** 2) + vs * (1 - ps ** 2) + ve
    add("headroom", "phq4", "R2 ceiling, last week's true state known (forecast)", 1 - res_fore / tot, source=src)
    add("headroom", "phq4", "R2 ceiling, this week's true state known (nowcast)", 1 - ve / tot, source=src)
    add("headroom", "phq4", "variance share, fast-part innovation", vs * (1 - ps ** 2) / tot, source=src)
    add("headroom", "phq4", "variance share, error", ve / tot, source=src)
    # Two answers in the same week share the week's true state, so their correlation is the reliability.
    # A predictor that knew the true state exactly would reach R2 = reliability (r = its square root).
    sw_src = "moduleB/same_week_ceiling.csv"
    add("headroom", "phq4", "reliability: r between two answers in the same week (empirical R2 ceiling for any predictor)",
        sw["r_pearson"], sw["r_pearson_lo"], sw["r_pearson_hi"], sw_src)
    add("headroom", "phq4", "R2, a second answer from the same week used as the predictor", sw["r_pearson"] ** 2,
        sw["r_pearson_lo"] ** 2, sw["r_pearson_hi"] ** 2, sw_src)

    g = pd.read_csv(f"{R}/moduleB/retest_by_gap.csv")
    g = g[g["analysis_set"].str.startswith("main")]
    add("expiry_age_weeks", "phq4 (model-free, Module B)", "first gap with r < 0.5 (4 consecutive gaps)",
        first_below(g, "r_pearson"), first_below(g, "r_pearson_lo"), first_below(g, "r_pearson_hi"), "moduleB/retest_by_gap.csv")
    f = pd.read_csv(f"{R}/moduleC/retest_by_gap_features.csv")
    f = f[(f["run"] == "main") & (f["stratum"] == "within_platform")]
    for name, d in f.groupby("series", sort=False):
        add("expiry_age_weeks", f"{name} (calendar removed, Module C)", "first gap with r < 0.5 (4 consecutive gaps)",
            first_below(d, "r_pearson"), first_below(d, "r_pearson_lo"), first_below(d, "r_pearson_hi"), "moduleC/retest_by_gap_features.csv")

    j = pd.read_csv(f"{R}/moduleC/jumps.csv")
    j = j[j["run"] == "main"]
    for r in j.itertuples():
        if r.pairs == "none":
            add("boundary_contrast", r.series, "4-week retest, no boundary", r.r_pearson, r.r_pearson_lo, r.r_pearson_hi, "moduleC/jumps.csv")
        else:
            add("boundary_contrast", r.series, f"4-week retest across {r.pairs} minus no boundary", r.diff_vs_none, r.diff_lo, r.diff_hi, "moduleC/jumps.csv")

    ss = pd.read_csv(f"{R}/moduleC/self_similarity.csv")
    ss = ss[ss["run"] == "main"]
    for gap in (1, 4, 13, 52, 104, 156):
        add("self_similarity", "six features", f"share of person-weeks nearer to own week {gap} weeks earlier than to anyone else's",
            float(ss.loc[ss["gap"] == gap, "rate_weeks"].iloc[0]), source="moduleC/self_similarity.csv")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False, float_format="%.4f")
    print(f"{len(rows)} rows -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
