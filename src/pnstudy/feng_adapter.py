"""Write a rebuilt sample in the input format of the code released with Feng et al. (2026).

That code (github.com/KaiDF/Study_MentalHealth_Forecasting, read at commit 6d66e959) loads one CSV with one row
per (uid, eval_day, day): the daily features of the 14 days before each evaluation day, the evaluation score
``eval_score``, and a ``split`` column with the values train / val / test. Every column other than uid, eval_day,
day, eval_score, split and window_len is treated as a feature. This module only reshapes tables; the released
code itself is not copied here and is run unmodified.

Exploratory (Amendment 2). Tested on simulated data in tests/test_feng_adapter.py.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

WINDOW = 14
SPLIT_NAMES = {"train": "train", "validation": "val", "val": "val", "test": "test"}
REQUIRED = ("uid", "eval_day", "day", "eval_score", "split", "window_len")


def to_feng_format(samples: pd.DataFrame, daily: pd.DataFrame, feature_cols: Sequence[str],
                   lo_off: int = -13, hi_off: int = 0, score_col: str = "total",
                   split_col: str = "split", day_col: str = "day") -> pd.DataFrame:
    """Long table for the released code.

    ``samples``: one row per sample with uid, eval_day, ``score_col`` and ``split_col``.
    ``daily``: one row per (uid, day) with ``feature_cols``.
    The window is eval_day + lo_off .. eval_day + hi_off (the registered Feng rule is -13 .. 0).
    Days absent from ``daily`` are absent from the output, as in a file with missing days.
    """
    s = samples[["uid", "eval_day", score_col, split_col]].copy()
    s["eval_day"] = pd.to_datetime(s["eval_day"]).dt.normalize()
    if s.duplicated(["uid", "eval_day"]).any():
        raise ValueError("samples must be unique on (uid, eval_day): the released code groups on that key")
    unknown = set(s[split_col]) - set(SPLIT_NAMES)
    if unknown:
        raise ValueError(f"unknown split labels {sorted(unknown)}")
    s["split"] = s[split_col].map(SPLIT_NAMES)
    offs = np.arange(lo_off, hi_off + 1)
    long = s.loc[s.index.repeat(len(offs))].reset_index(drop=True)
    long["day"] = long["eval_day"] + pd.to_timedelta(np.tile(offs, len(s)), unit="D")
    d = daily[["uid", day_col, *feature_cols]].rename(columns={day_col: "day"}).copy()
    d["day"] = pd.to_datetime(d["day"]).dt.normalize()
    out = long.merge(d, on=["uid", "day"], how="inner", validate="many_to_one")
    out["window_len"] = len(offs)
    out = out.rename(columns={score_col: "eval_score"})
    cols = ["uid", "eval_day", "day", "eval_score", "split", "window_len", *feature_cols]
    return out[cols].sort_values(["uid", "eval_day", "day"], kind="stable").reset_index(drop=True)


def sample_index(feng_long: pd.DataFrame) -> pd.DataFrame:
    """One row per sample (uid, eval_day, eval_score, split), in the order the released code aggregates them
    (sorted by uid, then eval_day). Use it to attach uid to the predictions that code returns."""
    cols = ["uid", "eval_day", "eval_score", "split"]
    s = feng_long[cols].drop_duplicates(["uid", "eval_day"])
    s = s.assign(eval_day=pd.to_datetime(s["eval_day"]))
    return s.sort_values(["uid", "eval_day"], kind="stable").reset_index(drop=True)
