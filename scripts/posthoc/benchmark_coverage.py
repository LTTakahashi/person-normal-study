"""POST HOC description: who is in the two benchmark samples. Not registered, not in Amendment 2.

Chosen on 27 Nov 2026 after the N7 structural check showed that the data file distributed with Feng et al. holds
120 users, not the 215 printed. Questions, fixed before computing:
  - how many of the 218 students with a PHQ-4 answer are in Feng's file, in the Gala sample (Amendment 1,
    definition b, at least 160 records), in both, and in the registered main set (at least 52 answered weeks);
  - how the students in Feng's file differ from the other students: mean PHQ-4 total, share of answers at 3 or
    more (B8), answers per person, cohort and completer status (B5).

Reads participant-level tables and writes group counts and group means only (no cell under 10 people).
Usage: python scripts/posthoc/benchmark_coverage.py --derived data/derived --feng healthcare_data.csv --out results/posthoc/benchmark_coverage
"""
from __future__ import annotations

import argparse
import hashlib
import os
import time

import numpy as np
import pandas as pd

from pnstudy import gala_sample as gs
from pnstudy import module_b as mb

LABEL = "POST HOC (not registered; not in Amendment 2)"
N_BOOT, SEED, MIN_GROUP = 2000, 20261122, 10


def per_person(answers: pd.DataFrame, pw: pd.DataFrame) -> pd.DataFrame:
    a = answers.dropna(subset=["phq4_total"])
    g = a.groupby("uid")["phq4_total"]
    p = pd.DataFrame({"mean_phq4": g.mean(), "share_answers_ge3": g.apply(lambda s: float((s >= 3).mean())),
                      "n_answers": g.size()})
    weeks = pw.dropna(subset=["phq4_total_first"]).groupby("uid").size().rename("answered_weeks")
    p = p.join(weeks, how="left").fillna({"answered_weeks": 0})
    first = pw.groupby("uid")["cohort"].first()
    p["cohort_2018"] = (first.reindex(p.index).astype(str).str.contains("2018")).astype(float)
    comp = mb.completers(pw)
    p["completer"] = p.index.isin(comp).astype(float)
    return p


def diff_interval(x: np.ndarray, y: np.ndarray, rng) -> tuple:
    """Mean of x minus mean of y, with a bootstrap that resamples people within each group."""
    est = x.mean() - y.mean()
    d = np.array([rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(N_BOOT)])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--derived", required=True)
    ap.add_argument("--feng", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    D = a.derived
    answers = pd.read_parquet(os.path.join(D, "phq4_answers.parquet"), columns=["uid", "date", "phq4_total"])
    pday = pd.read_parquet(os.path.join(D, "person_day.parquet"), columns=["uid", "day", "unlock_duration_ep_0"])
    pw = pd.read_parquet(os.path.join(D, "person_week.parquet"))
    feng = set(pd.read_csv(a.feng, usecols=["uid"])["uid"].astype(str).unique())
    rec = gs.keep_people(gs.make_records(answers, pday, "b"))
    gala = set(rec["uid"].astype(str).unique())
    main_set = set(pw.loc[pw["flag_person_ge52_answered_weeks"].astype(bool), "uid"].astype(str).unique())
    p = per_person(answers, pw)
    p.index = p.index.astype(str)
    everyone = set(p.index)
    counts = [("students with a PHQ-4 answer", len(everyone)), ("in Feng's file", len(feng & everyone)),
              ("in Feng's file but not in the answer table", len(feng - everyone)),
              ("in the Gala sample (definition b, >= 160 records)", len(gala)), ("in both benchmark samples", len(feng & gala)),
              ("in Feng's file only", len(feng - gala)), ("in the Gala sample only", len(gala - feng)),
              ("in neither", len(everyone - feng - gala)), ("registered main set (>= 52 answered weeks)", len(main_set)),
              ("main set and in Feng's file", len(main_set & feng)), ("main set but not in Feng's file", len(main_set - feng))]
    ctab = pd.DataFrame(counts, columns=["group", "n_people"])
    ctab["status"] = LABEL
    rng = np.random.default_rng(SEED)
    inside, outside = p.loc[p.index.isin(feng)], p.loc[~p.index.isin(feng)]
    rows = []
    for col, what in (("mean_phq4", "mean PHQ-4 total per person"), ("share_answers_ge3", "share of a person's answers at 3 or more"),
                      ("n_answers", "answers per person"), ("answered_weeks", "answered weeks per person"),
                      ("cohort_2018", "share in the 2018 cohort"), ("completer", "share who completed (B5)")):
        x, y = inside[col].to_numpy(float), outside[col].to_numpy(float)
        est, lo, hi = diff_interval(x, y, rng)
        rows.append(dict(quantity=what, in_feng_file=x.mean(), not_in_feng_file=y.mean(), difference=est, lo=lo, hi=hi,
                         n_people_in=len(x), n_people_out=len(y), n_boot=N_BOOT, status=LABEL))
    dtab = pd.DataFrame(rows)
    for t, col in ((ctab, "n_people"),):
        t.loc[(t[col] > 0) & (t[col] < MIN_GROUP), col] = np.nan     # no published count under 10 people
    assert (dtab[["n_people_in", "n_people_out"]] >= MIN_GROUP).all().all()
    os.makedirs(a.out, exist_ok=True)
    ctab.to_csv(os.path.join(a.out, "sample_counts.csv"), index=False)
    dtab.to_csv(os.path.join(a.out, "in_vs_out.csv"), index=False, float_format="%.4f")
    L = ["# Who is in the benchmark samples (POST HOC)", "", "**Post hoc description.** Not registered and not in Amendment 2.", "",
         "| Group | People |", "|---|---|"] + [f"| {r.group} | {'fewer than 10' if pd.isna(r.n_people) else int(r.n_people)} |" for r in ctab.itertuples()]
    L += ["", "| Per person | In Feng's file | Not in it | Difference (95% interval) |", "|---|---|---|---|"]
    L += [f"| {r.quantity} | {r.in_feng_file:.3f} | {r.not_in_feng_file:.3f} | {r.difference:.3f} ({r.lo:.3f} to {r.hi:.3f}) |" for r in dtab.itertuples()]
    L += ["", f"People: {int(dtab.n_people_in.iloc[0])} in Feng's file, {int(dtab.n_people_out.iloc[0])} not in it. "
          f"Intervals: {N_BOOT} draws resampling people within each group.", "",
          f"- run {t0}; this script {hashlib.sha256(open(__file__, 'rb').read()).hexdigest()}",
          f"- Feng file {hashlib.sha256(open(a.feng, 'rb').read()).hexdigest()}"]
    open(os.path.join(a.out, "coverage.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
