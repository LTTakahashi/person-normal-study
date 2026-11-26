"""Run Module A (Q1, the Feng et al. task) on the real data and write its aggregate tables.

``python -m pnstudy.module_a`` writes the core tables. The registered run on
2026-11-22 used a driver, not kept, that also appended the verdict and
comparison rows to label_exam.csv and the registered-match rows to
sample_match.csv. This script rebuilds those rows from the same frozen
functions. ``module_a.run_all`` is called unchanged; each inner
``run_label_exam`` result is recorded as it returns, because ``run_all`` keeps
the main sensing comparison internal. docs/provenance.md shows that the output
matches the saved tables.

Usage:  python scripts/run_module_a.py --root . --out results/moduleA
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from pnstudy import bootstrap as bs
from pnstudy import module_a as ma
from pnstudy import sensing_models as sm

FENG_BEST = ma.FENG_BEST_ACC
MATCH_LABEL = "REGISTERED MATCH (samples within 2% AND lowest share within 1 pp)"
CHOSEN = {"lr": "L2 logistic", "gbt": "gradient-boosted trees"}


def run(answers: pd.DataFrame, person_day: pd.DataFrame, n_boot: int = bs.N_BOOT):
    calls = []
    inner = ma.run_label_exam

    def recording(*args, **kwargs):
        r = inner(*args, **kwargs)
        calls.append(r)
        return r

    ma.run_label_exam = recording
    try:
        res = ma.run_all(answers, person_day, n_boot=n_boot)
    finally:
        ma.run_label_exam = inner
    # run_all calls run_label_exam twice per cut-point set: the main run, then the B13 run.
    main_runs = {cs: calls[2 * i] for i, cs in enumerate(res["verdicts"])}
    for i, cs in enumerate(res["verdicts"]):   # the second call of each pair must be the B13 run
        assert calls[2 * i + 1]["sensing"] == res["robust"][cs]["sensing"], "unexpected run_label_exam order"
    return res, main_runs


def assemble(res: dict, main_runs: dict, n_boot: int):
    exam = res["exam"].copy()
    rows = []
    for cs, v in res["verdicts"].items():
        r = main_runs[cs]
        status = "matched" if res["matched"][cs] else "APPROXIMATE"
        label = f"sensing (chosen: {CHOSEN[r['sensing']['chosen']]})"
        is_s = (exam["cutset"] == cs) & (exam["predictor"] == "sensing")
        exam.loc[is_s, "predictor"] = label
        exam.loc[is_s, "val_accuracy"] = r["sensing"][f"val_accuracy_{r['sensing']['chosen']}"]
        is_b = (exam["cutset"] == cs) & exam["predictor"].str.startswith("sensing (distance weekly median")
        rb = res["robust"][cs]["sensing"]
        exam.loc[is_b, "val_accuracy"] = rb[f"val_accuracy_{rb['chosen']}"]
        n_people, n_test, best = v["n_people"], v["n_test"], v["best"]
        rows.append(dict(cutset=cs, predictor=f"DIFFERENCE Feng best {FENG_BEST} minus best no-sensor ({best})",
                         accuracy=v["diff"], accuracy_lo=v["diff_lo"], accuracy_hi=v["diff_hi"],
                         n_people=n_people, n_samples=n_test,
                         role="registered verdict quantity (A4 i); published score fixed", sample_status=status))
        for name, p in ((f"PAIRED sensing minus {best}", r["paired"]),
                        (f"PAIRED sensing (distance weekly median, B13 robustness) minus {best}", res["robust"][cs]["paired"])):
            rows.append(dict(cutset=cs, predictor=name,
                             accuracy=p["accuracy"]["estimate"], accuracy_lo=p["accuracy"]["lo"], accuracy_hi=p["accuracy"]["hi"],
                             macro_f1=p["macro_f1"]["estimate"], macro_f1_lo=p["macro_f1"]["lo"], macro_f1_hi=p["macro_f1"]["hi"],
                             n_people=n_people, n_samples=n_test,
                             role="registered beside the verdict (A4 ii); paired person bootstrap", sample_status=status))
    exam = pd.concat([exam, pd.DataFrame(rows)], ignore_index=True)
    exam["n_boot"] = n_boot
    match = res["match"].copy()
    match.insert(1, "rule", res["rule"])
    extra = pd.DataFrame([dict(cutset=cs, rule=res["rule"], part="full sample", quantity=MATCH_LABEL,
                               feng_target=np.nan, target_status="section 6 Module A",
                               rebuild="matched" if res["matched"][cs] else "not matched -> APPROXIMATE")
                          for cs in res["matched"]])
    match = pd.concat([match, extra], ignore_index=True)
    return exam, match


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, help="repository root holding data/derived")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=bs.N_BOOT)
    a = ap.parse_args(argv)
    d = os.path.join(a.root, "data", "derived")
    answers = pd.read_parquet(os.path.join(d, "phq4_answers.parquet"), columns=["uid", "date", "phq4_total"])
    person_day = pd.read_parquet(os.path.join(d, "person_day.parquet"),
                                 columns=["uid", "day", "quality_loc", *sm.FEATURES])
    res, main_runs = run(answers, person_day, n_boot=a.n_boot)
    del answers, person_day
    exam, match = assemble(res, main_runs, a.n_boot)
    os.makedirs(a.out, exist_ok=True)
    match.to_csv(os.path.join(a.out, "sample_match.csv"), index=False)
    exam.to_csv(os.path.join(a.out, "label_exam.csv"), index=False, float_format="%.4f")
    res["ratios"].to_csv(os.path.join(a.out, "id_gain_ratio.csv"), index=False, float_format="%.4f")
    for cs, v in res["verdicts"].items():
        print(f"Q1 Feng task ({cs}): {v['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
