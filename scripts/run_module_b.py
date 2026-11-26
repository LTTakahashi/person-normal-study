"""Run Module B (Q2, the PHQ-4 shelf life) on the real data and write its aggregate outputs.

Calls the module's functions unchanged: ``run_module_b`` -> ``output_tables``,
``verdict_markdown`` and ``make_figure``.  The registered run on 2026-11-22
used the same calls from a driver that was not kept; this script reproduces it
(see docs/provenance.md for the comparison with the saved results).

Usage:  python scripts/run_module_b.py --derived data/derived --out results/moduleB
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from pnstudy import module_b as mb

#: SHA-256 of the analysis tables recorded in the pre-registration (section 2).
REGISTERED = {"person_week.parquet": "a3f959e6801084da742f463d82119bf423eeba448bb6596f25eb3ec383f7103b",
              "phq4_answers.parquet": "de3900409b579154ce1691cf136ceee032b2907affa8ecbc6ecd5a3c201092a6"}
REPO = Path(__file__).resolve().parents[1]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--derived", required=True, type=Path, help="folder with the analysis tables (data/derived)")
    ap.add_argument("--out", required=True, type=Path, help="output folder for aggregate results")
    ap.add_argument("--sim-points", type=Path, default=REPO / "results" / "simulation" / "four_worlds_retest_points.csv",
                    help="aggregate simulated retest points drawn under the real curve")
    a = ap.parse_args(argv)
    for name, h in REGISTERED.items():
        if sha256(a.derived / name) != h:
            raise SystemExit(f"{name} does not match the registered SHA-256; rebuild it with the data build step")
    pw = pd.read_parquet(a.derived / "person_week.parquet")
    answers = pd.read_parquet(a.derived / "phq4_answers.parquet")
    out = mb.run_module_b(pw, answers, n_boot=mb.N_BOOT, seed=mb.SEED, n_draws=mb.N_BOOT)
    del pw, answers
    a.out.mkdir(parents=True, exist_ok=True)
    for fname, tab in mb.output_tables(out).items():
        if fname == "robustness.csv":
            # The registered run's driver removed the "; " that output_tables leaves at the start of a
            # note when the base note is empty. The same clean-up is applied here (text column only).
            tab = tab.assign(note=tab["note"].str.removeprefix("; "))
        tab.to_csv(a.out / fname, index=False)
    (a.out / "q2_verdict.md").write_text(mb.verdict_markdown(out))
    mb.make_figure(out, pd.read_csv(a.sim_points), str(a.out / "shelf_life.png"))
    print("Q2 verdict:", out["verdict"]["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
