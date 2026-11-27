"""Simulated input in the file format read by the code released with Feng et al. (2026).

One row per (uid, eval_day, day): a 14-day window of daily features before each evaluation day, with the
evaluation score, a chronological 70/10/20 split per user, and 35 feature columns. No real data is used.

The simulated world has a known answer. Each feature is the sum of a per-user offset (identity), a shared
seasonal term (calendar) and noise. With ``signal=0`` the features carry no information about the score beyond
identity and calendar. With ``signal>0`` the first five features also track the time-varying part of the score.

Usage:  python scripts/feng/simulate_input.py --out /tmp/feng_sim.csv [--users 60 --signal 0.0 --seed 0]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

N_FEATURES = 35
WINDOW = 14


def simulate(users: int = 60, weeks: int = 90, signal: float = 0.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = np.datetime64("2018-01-01")
    feat_names = [f"feature_{i + 1:02d}" for i in range(N_FEATURES)]
    blocks = []
    for u in range(users):
        trait = rng.normal(2.5, 1.6)
        offset = rng.normal(0, 1, N_FEATURES)                 # identity carried by the features
        n = int(rng.integers(40, weeks))
        days = np.sort(rng.choice(np.arange(WINDOW, weeks * 7), size=n, replace=False))
        state = np.empty(n)
        prev, last = 0.0, days[0]
        for i, d in enumerate(days):                          # AR(1) state with unequal gaps
            rho = 0.69 ** ((d - last) / 7.0)
            prev = rho * prev + rng.normal(0, 1.2 * np.sqrt(1 - rho ** 2))
            state[i], last = prev, d
        season = 0.6 * np.sin(2 * np.pi * days / 77.0)        # shared term-length calendar effect
        score = np.clip(np.rint(trait + state + season + rng.normal(0, 1.0, n)), 0, 12).astype(int)
        cut1, cut2 = int(np.floor(0.7 * n)), int(np.floor(0.8 * n))
        split = np.where(np.arange(n) < cut1, "train", np.where(np.arange(n) < cut2, "val", "test"))
        day = (days[:, None] - WINDOW + np.arange(WINDOW)[None, :]).ravel()      # the 14 days before each evaluation day
        x = offset[None, :] + 0.8 * np.sin(2 * np.pi * day / 77.0)[:, None] + rng.normal(0, 1, (n * WINDOW, N_FEATURES))
        x[:, :5] += signal * np.repeat(state, WINDOW)[:, None]
        b = pd.DataFrame(x, columns=feat_names)
        b.insert(0, "window_len", WINDOW)
        b.insert(0, "split", np.repeat(split, WINDOW))
        b.insert(0, "eval_score", np.repeat(score, WINDOW))
        b.insert(0, "day", start + day.astype("timedelta64[D]"))
        b.insert(0, "eval_day", start + np.repeat(days, WINDOW).astype("timedelta64[D]"))
        b.insert(0, "uid", f"sim{u:03d}")
        blocks.append(b)
    return pd.concat(blocks, ignore_index=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--users", type=int, default=60)
    ap.add_argument("--weeks", type=int, default=90)
    ap.add_argument("--signal", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    df = simulate(a.users, a.weeks, a.signal, a.seed)
    df.to_csv(a.out, index=False)
    s = df.drop_duplicates(["uid", "eval_day"])
    print(f"{len(df)} rows, {len(s)} samples, {s['uid'].nunique()} users; split counts {s['split'].value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
