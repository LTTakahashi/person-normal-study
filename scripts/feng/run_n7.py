"""Run N7 of Amendment 2 end to end: the released Feng code on three versions of one input file.

Steps
1. Write two more versions of the input file in which only the feature columns differ (pnstudy.explore_feng):
   every feature constant, and the features replaced by date fields.
2. Run the released code through scripts/feng/run_released.py once per configuration:
   classical models (run_ml.py) x {without, with user identity} x {original, constant, dates};
   deep models (run_dl.py, always with a user embedding) x {original, constant, dates}, seed 42;
   deep models on the original features with seeds 43 to 46 (sensitivity).
3. Score everything on the same test samples and apply the amendment's rule (pnstudy.explore_feng).

A configuration whose prediction file already exists is not run again; the log says so. A configuration that
is stopped before it finishes (for example by a machine that runs out of memory) writes no prediction file, so
running this script again repeats that configuration and no other. Before each configuration the script waits
until enough memory is available. The work folder holds
copies of the input file and per-sample predictions: on real data these are participant-level. Keep the work
folder outside the repository. Only the files written to --out are aggregates.

Run this in an environment with scikit-learn 1.6.1 and PyTorch (see the driver's docstring).

Usage:
  python scripts/feng/run_n7.py --data healthcare_data.csv --code /path/to/clone --calendar data/derived/calendar_terms.csv \
      --work /private/n7_work --out results/exploratory/N7_feng
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DL_SEEDS_SENSITIVITY = (43, 44, 45, 46)


def configurations(ml_models: str, dl_models: str, seeds_extra):
    cfg = []
    for variant in ("original", "constant", "dates"):
        for ident in ("noid", "id"):
            rest = ["--models", ml_models] + (["--one-hot"] if ident == "id" else [])
            cfg.append((f"{variant}_{ident}_ml", "ml", variant, rest))
        cfg.append((f"{variant}_id_dl", "dl", variant, ["--models", dl_models, "--test-windows", "7,14", "--seed", "42"]))
    for s in seeds_extra:
        cfg.append((f"original_id_dl_seed{s}", "dl", "original", ["--models", dl_models, "--test-windows", "7,14", "--seed", str(s)]))
    return cfg


def available_mb() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return float("inf")          # no such file (not Linux): do not wait


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--code", required=True, type=Path)
    ap.add_argument("--calendar", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ml-models", default="all")
    ap.add_argument("--dl-models", default="all")
    ap.add_argument("--no-seed-sensitivity", action="store_true")
    ap.add_argument("--allow-other-commit", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--only", default="", help="comma-separated configuration names to run (default: all), so that "
                    "several copies of this script can share one work folder")
    ap.add_argument("--skip-analysis", action="store_true", help="run configurations only")
    ap.add_argument("--min-free-mb", type=float, default=2000,
                    help="wait before each configuration until this much memory is available (0 = never wait)")
    a = ap.parse_args(argv)

    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from pnstudy import explore_feng as ef

    a.work.mkdir(parents=True, exist_ok=True)
    pred_dir = a.work / "pred"
    pred_dir.mkdir(exist_ok=True)
    files = {"original": a.data, "constant": a.work / "input_constant.csv", "dates": a.work / "input_dates.csv"}
    for kind in ("constant", "dates"):
        if not files[kind].exists():
            ef.write_variant(str(a.data), str(files[kind]), kind, str(a.calendar))
    log = open(a.work / "n7_runs.log", "a")

    def say(msg):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    seeds = () if a.no_seed_sensitivity else DL_SEEDS_SENSITIVITY
    only = {x for x in a.only.split(",") if x}
    for name, pipeline, variant, rest in configurations(a.ml_models, a.dl_models, seeds):
        if only and name not in only:
            continue
        pred = pred_dir / f"pred_{name}.csv"
        if pred.exists():
            say(f"{name}: prediction file exists, not run again")
            continue
        cmd = [sys.executable, str(HERE / "run_released.py"), "--code", str(a.code), "--pipeline", pipeline,
               "--data-path", str(files[variant].resolve()), "--pred-out", str(pred)]
        if a.allow_other_commit:
            cmd.append("--allow-other-commit")
        cmd += ["--", *rest, "--output", str((a.work / f"metrics_{name}.csv").resolve())]
        waited = 0
        while a.min_free_mb > 0 and available_mb() < a.min_free_mb and waited < 3600:
            if waited == 0:
                say(f"{name}: waiting for memory ({available_mb():.0f} MB available, need {a.min_free_mb:.0f})")
            time.sleep(30)
            waited += 30
        t0 = time.time()
        say(f"{name}: start")
        with open(a.work / f"log_{name}.txt", "w") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
        say(f"{name}: exit {rc} after {time.time() - t0:.0f} s")
        if rc != 0:
            say(f"{name}: FAILED; see log_{name}.txt")
            return rc
    if a.skip_analysis:
        say("configurations done; analysis skipped")
        return 0
    rc = ef.main(["--data", str(a.data), "--pred-dir", str(pred_dir), "--out", str(a.out), "--n-boot", str(a.n_boot)])
    say(f"analysis: exit {rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
