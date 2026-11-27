"""Run the code released with Feng et al. (2026) unmodified, and keep its per-sample predictions.

The released code (github.com/KaiDF/Study_MentalHealth_Forecasting) carries no licence, so it is not copied into
this repository. Clone it yourself and pass the path with --code. This driver:

1. checks that the clone is at the commit this study read (PINNED_COMMIT);
2. imports the released entry point (run_ml.py or run_dl.py) and calls its ``main`` with your arguments;
3. records the (true, predicted) labels that the released code passes to its own ``evaluate_predictions``, per
   model and test window, so that person-bootstrap intervals and paired comparisons can be computed;
4. checks that the true labels match the test samples of the input file in (uid, eval_day) order, then attaches
   uid and eval_day.

Two things differ from running the released scripts directly, and neither changes a computation:
- ``dl_pipeline.evaluation`` does not re-export ``write_results_csv``, which run_dl.py imports. The function of
  that name from ``ml_pipeline.evaluation`` (the module it re-exports everything else from) is supplied at import.
- The released code needs scikit-learn < 1.7 (its logistic regression passes ``multi_class``). Tested with 1.6.1.

The predictions file has one row per test sample with the participant ID. On real data it is participant-level:
write it outside the repository and never share it.

Usage:
  python scripts/feng/run_released.py --code /path/to/clone --pipeline ml --data-path feng.csv \
      --pred-out /private/pred_ml.csv -- --models all --one-hot --output metrics_ml.csv
"""
from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PINNED_COMMIT = "6d66e959c24ba9925c2c111c4afa2d44b150ac36"


def clone_commit(code: Path) -> str:
    return subprocess.run(["git", "-C", str(code), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()


def test_sample_index(data_path: Path, score_to_label) -> pd.DataFrame:
    df = pd.read_csv(data_path, usecols=lambda c: c in ("uid", "eval_day", "eval_score", "split", "split_x"))
    split_col = "split_x" if "split_x" in df.columns else "split"
    s = df[df[split_col] == "test"].drop_duplicates(["uid", "eval_day"]).copy()
    s["eval_day"] = pd.to_datetime(s["eval_day"])
    s = s.sort_values(["uid", "eval_day"], kind="stable").reset_index(drop=True)
    s["label"] = s["eval_score"].apply(score_to_label).astype(int)
    return s[["uid", "eval_day", "eval_score", "label"]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--code", required=True, type=Path, help="path to a clone of the released code")
    ap.add_argument("--pipeline", required=True, choices=["ml", "dl"])
    ap.add_argument("--data-path", required=True, type=Path)
    ap.add_argument("--pred-out", required=True, type=Path, help="per-sample predictions (participant-level on real data)")
    ap.add_argument("--allow-other-commit", action="store_true")
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="arguments passed to the released entry point after --")
    a = ap.parse_args(argv)
    rest = a.rest[1:] if a.rest[:1] == ["--"] else a.rest

    commit = clone_commit(a.code)
    if commit != PINNED_COMMIT and not a.allow_other_commit:
        raise SystemExit(f"clone is at {commit}, not the pinned {PINNED_COMMIT}")
    sys.path.insert(0, str(a.code.resolve()))

    ml_eval = importlib.import_module("ml_pipeline.evaluation")
    base = importlib.import_module(f"{a.pipeline}_pipeline.models.base")
    if a.pipeline == "dl":
        dl_eval = importlib.import_module("dl_pipeline.evaluation")
        if not hasattr(dl_eval, "write_results_csv"):
            dl_eval.write_results_csv = ml_eval.write_results_csv      # see the module docstring
    data_mod = importlib.import_module(f"{a.pipeline}_pipeline.data")

    records = []
    inner = base.evaluate_predictions

    def recording(y_true, y_pred, *args, **kwargs):
        caller = sys._getframe(1).f_locals      # train_and_evaluate: holds ``self`` (the trainer) and ``window``
        records.append((caller["self"].name, int(caller["window"]), np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)))
        return inner(y_true, y_pred, *args, **kwargs)

    base.evaluate_predictions = recording
    entry = importlib.import_module("run_ml" if a.pipeline == "ml" else "run_dl")
    code = entry.main(["--data-path", str(a.data_path), *rest])
    base.evaluate_predictions = inner
    if code != 0:
        return code
    if not records:
        raise SystemExit("the released code returned no predictions")

    idx = test_sample_index(a.data_path, data_mod.score_to_label)
    out = []
    for model, window, y_true, y_pred in records:
        if len(y_true) != len(idx) or not np.array_equal(y_true, idx["label"].to_numpy()):
            raise SystemExit(f"{model} window {window}: true labels do not match the test samples in (uid, eval_day) order")
        out.append(idx.assign(model=model, test_window=window, y_pred=y_pred))
    a.pred_out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(out, ignore_index=True)[["model", "test_window", "uid", "eval_day", "label", "y_pred"]].to_csv(a.pred_out, index=False)
    print(f"[driver] commit {commit[:8]}; {len(records)} model-window results; {len(idx)} test samples -> {a.pred_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
