"""Run Module E (Q5, context shifts) on the real data and write its aggregate outputs.

Portable version of the registered driver kept at scripts/provenance/run_module_e_real.py
(SHA-256 85fb3efa...ec672ae): identical calls, with the data folder passed as an
argument instead of a fixed path on the original machine.

Usage:  python scripts/run_module_e.py --derived data/derived --out results/moduleE
"""
from __future__ import annotations

import argparse
import hashlib
import resource
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from pnstudy import module_e as me
from pnstudy.module_b import completers

REGISTERED = {"person_week.parquet": "a3f959e6801084da742f463d82119bf423eeba448bb6596f25eb3ec383f7103b",
              "person_day.parquet": "56311df8a21a26deb51d4f7142bd05a385a583dc0f57b6cb76a274ddebcdc62a"}


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def merged_counts(nb: dict, floor: int = 10) -> str:
    """Counts by number of baseline weeks, with every cell below ``floor`` merged into one range (rule R2:
    no published cell below 10). If the merged cell is still below ``floor``, it absorbs the next cells up."""
    items = sorted((int(k), int(v)) for k, v in nb.items())
    small = [i for i, (_, v) in enumerate(items) if v < floor]
    if not small:
        return ", ".join(f"{k} weeks: {v}" for k, v in items)
    lo, hi = small[0], small[-1]
    while sum(v for _, v in items[lo:hi + 1]) < floor and hi + 1 < len(items):
        hi += 1
    group = items[lo:hi + 1]
    cells = [f"{k} weeks: {v}" for k, v in items[:lo]]
    cells.append(f"{group[0][0]}-{group[-1][0]} weeks: {sum(v for _, v in group)}")
    cells += [f"{k} weeks: {v}" for k, v in items[hi + 1:]]
    return ", ".join(cells) + f" (cells below {floor} merged for R2; total {sum(v for _, v in items)})"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--derived", required=True, type=Path, help="folder with the analysis tables (data/derived)")
    ap.add_argument("--out", required=True, type=Path, help="output folder for aggregate results")
    a = ap.parse_args(argv)
    t0 = datetime.now(timezone.utc)
    checks = {k: sha256(a.derived / k) == v for k, v in REGISTERED.items()}
    if not all(checks.values()):
        raise SystemExit(f"input tables do not match the registered SHA-256: {checks}")
    pw = pd.read_parquet(a.derived / "person_week.parquet", columns=me.PW_COLUMNS)
    pdd = pd.read_parquet(a.derived / "person_day.parquet", columns=me.PD_COLUMNS)
    comp = completers(pw)
    out = me.run_module_e(pw, pdd, n_boot=me.N_BOOT, seed=me.SEED, completer_ids=comp)
    t1 = datetime.now(timezone.utc)
    info = (f"Real-data run: started {t0:%Y-%m-%dT%H:%M:%SZ}, finished {t1:%Y-%m-%dT%H:%M:%SZ}; "
            f"module_e.py sha256 {sha256(me.__file__)}; input hashes match the registration: {all(checks.values())}; "
            f"n_boot {me.N_BOOT}, seed {me.SEED}, r(one week) {me.R_ONE_WEEK}.")
    a.out.mkdir(parents=True, exist_ok=True)
    me.write_outputs(out, str(a.out), info)
    me.make_figure(out, str(a.out / "context_shifts.png"))
    lines = ["# Module E run log", "", info, "", f"Completers (B5) among all IDs: {len(comp)} (count only).", "",
             "| Run | People | B16 SD (pooled pre-remote first-of-week answers) |", "|---|---|---|"]
    for k, v in out["meta"].items():
        lines.append(f"| {k} | {v['n_people']} | {v['sd_b16']:.4f} |")
    nb = out["meta"]["main"]["n_base_dist"]
    lines += ["", "Valid winter-2020 pre-remote baseline weeks per evaluable person-feature (place features, main common set): "
              + merged_counts(nb), "",
              f"Peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB."]
    (a.out / "run_log.md").write_text("\n".join(lines) + "\n")
    print(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
