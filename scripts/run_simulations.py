"""Regenerate the simulation-only outputs. No participant data is read.

    results/simulation/pdf_table_check.csv          pnstudy.pdf_check.main
    results/simulation/recovery_{replicates,summary,confusion}.csv   pnstudy.recovery.run
    results/moduleD/simulation_recovery_{estimates,verdicts,coverage}.csv   pnstudy.module_d.recovery_study
    results/moduleF/sim_budget_check.csv            pnstudy.module_f.sim_plan_check

All seeds and sizes are each function's registered defaults.
Usage:  python scripts/run_simulations.py --out results [--only pdf,recovery,moduleD,moduleF] [--workers 4]
"""
from __future__ import annotations

import argparse
import os
import time

PARTS = ("pdf", "recovery", "moduleD", "moduleF")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=",".join(PARTS))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    parts = a.only.split(",")
    for p in parts:
        if p not in PARTS:
            ap.error(f"unknown part {p!r}; choose from {PARTS}")
    t0 = time.time()
    if "pdf" in parts:
        from pnstudy import pdf_check
        os.makedirs(os.path.join(a.out, "simulation"), exist_ok=True)
        pdf_check.main(os.path.join(a.out, "simulation", "pdf_table_check.csv"))
    if "recovery" in parts:
        from pnstudy import recovery
        recovery.run(workers=a.workers, out=os.path.join(a.out, "simulation"))
    if "moduleD" in parts:
        from pnstudy import module_d
        d = os.path.join(a.out, "moduleD")
        os.makedirs(d, exist_ok=True)
        for name, df in module_d.recovery_study().items():
            df.to_csv(os.path.join(d, f"simulation_recovery_{name}.csv"), index=False)
    if "moduleF" in parts:
        from pnstudy import module_f
        d = os.path.join(a.out, "moduleF")
        os.makedirs(d, exist_ok=True)
        chk = module_f.sim_plan_check()
        chk.insert(0, "check", "plan simulated no-sensing BA (complete Gaussian panels, 400 people x 160 weeks per world)")
        chk.to_csv(os.path.join(d, "sim_budget_check.csv"), index=False)
    print(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
