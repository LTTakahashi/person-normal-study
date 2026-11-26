"""Modules A and B of the audit, run on the GLOBEM datasets (Module G, replication).

GLOBEM (Xu et al., 2022; PhysioNet) is under a data use agreement that forbids
sharing access with online tools, so this module is meant to be run by the data
holder on their own machine.  It reads the GLOBEM ``data_raw`` layout:

    <root>/<dataset>/SurveyData/ema.csv          pid, date, PHQ-4 columns
    <root>/<dataset>/SurveyData/dep_weekly.csv   pid, date, dep (0/1)

for datasets INS-W_1 ... INS-W_4.  The PHQ-4 columns are detected
(``detect_phq4``); if they cannot be found the run stops and lists every column
containing 'phq', so nothing is guessed silently.

Outputs are AGGREGATE tables only (per gap, per predictor, per dataset with at
least ``MIN_GROUP`` people).  ``write_aggregate`` refuses any table with a
person identifier column.  No person-level row is written anywhere.

Run:   PYTHONPATH=src python -m pnstudy.globem --root <data_raw> --out <folder>
Dry:   PYTHONPATH=src python -m pnstudy.globem --simulate --out <folder>
"""
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from . import forward, retest
from . import module_b as mb

DATASETS = ("INS-W_1", "INS-W_2", "INS-W_3", "INS-W_4")
MIN_GROUP = 10            # smallest number of people any output row may rest on
N_BOOT = 2000
SEED = 20261122
#: Gaps in weeks: within a 10-week study, plus year-over-year bins that only
#: returning participants can fill (the plan's Module G).
GAPS_WITHIN = list(range(1, 10))
GAP_BINS = {"four_weeks": (3, 5), "one_year": (48, 56), "two_years": (100, 108), "three_years": (150, 160)}
ID_COLUMNS = {"uid", "pid", "user_id", "participant", "participant_id"}


# --------------------------------------------------------------------------- input
def detect_phq4(columns: Sequence[str]) -> Dict[str, object]:
    """Find the PHQ-4 total in an ema.csv header.

    Preference: a total column (``phq4_EMA``, ``phq4``, ``phq4_total`` ...);
    else one anxiety plus one depression subscale column; else the four items.
    Returns {'how': 'total'|'subscales'|'items', 'cols': [...]}.  Raises
    ValueError listing every column containing 'phq' when none fits.
    """
    cols = list(columns)
    low = {c.lower(): c for c in cols}
    for name in ("phq4_ema", "phq4", "phq4_total", "phq4_score", "phq_4", "phq4_total_ema"):
        if name in low:
            return {"how": "total", "cols": [low[name]]}
    anx = [c for c in cols if re.fullmatch(r"phq4[_-]?anxiety(_ema)?", c.lower())]
    dep = [c for c in cols if re.fullmatch(r"phq4[_-]?depression(_ema)?", c.lower())]
    if len(anx) == 1 and len(dep) == 1:
        return {"how": "subscales", "cols": [anx[0], dep[0]]}
    items = sorted(c for c in cols if re.fullmatch(r"phq4[_-]?[1-4](_ema)?", c.lower()))
    if len(items) == 4:
        return {"how": "items", "cols": items}
    cands = [c for c in cols if "phq" in c.lower()]
    raise ValueError("PHQ-4 columns not recognised in ema.csv. Columns containing 'phq': "
                     f"{cands or 'none'}. Pass --phq4-cols explicitly (comma-separated).")


def phq4_total(ema: pd.DataFrame, spec: Dict[str, object]) -> pd.Series:
    """PHQ-4 total (0-12) from the detected columns; NaN if any part is missing."""
    part = ema[list(spec["cols"])].apply(pd.to_numeric, errors="coerce")
    tot = part.sum(axis=1, min_count=len(spec["cols"]))
    return tot.where(tot.between(0, 12))


def load_globem(root: str, datasets: Sequence[str] = DATASETS,
                phq4_cols: Optional[Sequence[str]] = None) -> Dict[str, object]:
    """Read ema.csv and dep_weekly.csv of each dataset folder present under ``root``.

    Returns dict(answers=DataFrame[uid, date, phq4_total, dataset],
                 dep=DataFrame[uid, date, dep, dataset], detected=dict).
    ``uid`` is GLOBEM's ``pid`` as given.  Whether a pid recurs across
    datasets (returning participants) is reported as a count, never listed.
    """
    ans, dep, detected = [], [], {}
    for ds in datasets:
        sd = os.path.join(root, ds, "SurveyData")
        if not os.path.isdir(sd):
            continue
        ema = pd.read_csv(os.path.join(sd, "ema.csv"))
        spec = {"how": "explicit", "cols": list(phq4_cols)} if phq4_cols else detect_phq4(ema.columns)
        detected[ds] = spec
        a = pd.DataFrame({"uid": ema["pid"].astype(str), "date": pd.to_datetime(ema["date"]),
                          "phq4_total": phq4_total(ema, spec), "dataset": ds})
        ans.append(a.dropna(subset=["phq4_total"]))
        fp = os.path.join(sd, "dep_weekly.csv")
        if os.path.exists(fp):
            d = pd.read_csv(fp)
            d = pd.DataFrame({"uid": d["pid"].astype(str), "date": pd.to_datetime(d["date"]),
                              "dep": pd.to_numeric(d["dep"], errors="coerce"), "dataset": ds})
            dep.append(d.dropna(subset=["dep"]))
    if not ans:
        raise FileNotFoundError(f"No GLOBEM dataset folder with SurveyData/ema.csv under {root}")
    return {"answers": pd.concat(ans, ignore_index=True),
            "dep": pd.concat(dep, ignore_index=True) if dep else pd.DataFrame(columns=["uid", "date", "dep", "dataset"]),
            "detected": detected}


def weekly(df: pd.DataFrame, value: str) -> pd.DataFrame:
    """First answer of each ISO week (rule B2) -> long frame uid, week, value, dataset."""
    d = df.sort_values(["uid", "date"], kind="stable").copy()
    d["week_start"] = d["date"] - pd.to_timedelta(d["date"].dt.weekday, unit="D")
    d = d.groupby(["uid", "week_start"], sort=False, as_index=False).first()
    return pd.DataFrame({"uid": d["uid"].to_numpy(), "week": mb.week_index(d["week_start"]),
                         "value": d[value].astype(float).to_numpy(), "dataset": d["dataset"].to_numpy()})


# --------------------------------------------------------------------------- output
def check_aggregate(tab: pd.DataFrame) -> pd.DataFrame:
    """Refuse a table with a person identifier column."""
    bad = ID_COLUMNS & {str(c).lower() for c in tab.columns}
    if bad:
        raise ValueError(f"refusing to write person identifiers: {sorted(bad)}")
    return tab


def write_aggregate(tab: pd.DataFrame, path: str) -> None:
    check_aggregate(tab).to_csv(path, index=False)


# --------------------------------------------------------------------------- Module B
def _anchor_name(lo: int, hi: int) -> str:
    if lo == hi == 1:
        return "one_week"
    for k, (a, b) in GAP_BINS.items():
        if (lo, hi) == (a, b):
            return k
    return ""


def module_b_globem(long: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED,
                    n_draws: int = N_BOOT, fit: bool = True) -> Dict[str, pd.DataFrame]:
    """Retest by gap (within study and across years) and the state-space fit."""
    gaps = GAPS_WITHIN + list(GAP_BINS.values())
    curve = retest.retest_bootstrap(long[["uid", "week", "value"]], gaps=gaps, n_boot=n_boot,
                                    seed=seed, min_pairs=30)
    curve = curve[curve["n_people"] >= MIN_GROUP].reset_index(drop=True)
    curve.insert(0, "anchor", [_anchor_name(int(a), int(b)) for a, b in zip(curve["gap_lo"], curve["gap_hi"])])
    out = {"retest_by_gap": curve}
    by_ds = []
    for ds, g in long.groupby("dataset"):
        if g["uid"].nunique() < MIN_GROUP:
            continue
        r = retest.retest_by_gap(g[["uid", "week", "value"]], gaps=[1, (3, 5)], min_pairs=30)
        r.insert(0, "dataset", ds)
        by_ds.append(r[r["n_people"] >= MIN_GROUP])
    out["retest_by_dataset"] = pd.concat(by_ds, ignore_index=True) if by_ds else pd.DataFrame()
    returners = long.groupby("uid")["dataset"].nunique()
    rows = [{"quantity": "people with any PHQ-4 week", "value": int(long["uid"].nunique())},
            {"quantity": "answered person-weeks", "value": int(len(long))},
            {"quantity": "people in two or more datasets (returning)", "value": int((returners >= 2).sum())},
            {"quantity": "people in three or more datasets", "value": int((returners >= 3).sum())}]
    rows += [{"quantity": f"people in {ds}", "value": int(n)} for ds, n in long.groupby("dataset")["uid"].nunique().items()]
    out["counts"] = pd.DataFrame(rows)
    if fit:
        try:
            fm = mb.fit_model(long.rename(columns={"dataset": "cohort"}), by="cohort",
                              n_draws=n_draws, seed=seed, with_memory=False)
            out["statespace_fit"] = fm["summary"]
            nt = fm["nested"]
            out["nested_tests"] = nt if isinstance(nt, pd.DataFrame) else pd.DataFrame(nt)
        except Exception as e:  # a short panel may not identify the slow part
            out["statespace_fit"] = pd.DataFrame([{"quantity": "fit_failed", "estimate": str(e)[:300],
                                                   "lo": np.nan, "hi": np.nan}])
    return out


# --------------------------------------------------------------------------- Module A
def module_a_globem(long: pd.DataFrame, label: str, cuts: Optional[Sequence[float]] = None,
                    n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """No-sensor predictors of the next answered week, per-person chronological 70/10/20 split.

    ``cuts=None``: binary label (GLOBEM's weekly ``dep``, 0/1; a prediction is
    positive at >= 0.5).  Otherwise the PHQ-4 total is cut into classes.
    Predictors use only the person's earlier weeks (last answer; EWM with the
    weight chosen on training rows), other people's PREVIOUS-week mean in the
    same dataset (forward-available), the person's training mode or mean
    (ID-only), and the training majority class.  Test-part accuracy, balanced
    accuracy and macro-F1 with person-bootstrap intervals.
    """
    d = long.sort_values(["uid", "week"]).reset_index(drop=True)
    d["split"] = forward.chronological_split(d).to_numpy()

    def tocls(v):
        v = np.asarray(v, dtype=float)
        if cuts is None:
            return np.where(np.isnan(v), -1, (v >= 0.5).astype(int))
        return np.where(np.isnan(v), -1, forward.to_class(np.nan_to_num(v), cuts))

    y = tocls(d["value"])
    train = d[d["split"] == "train"]
    lam, _ = forward.choose_lambda(train)
    shifted = d[["uid", "week", "value", "dataset"]].assign(week=d["week"] + 1)   # last week's answers
    tot = shifted.groupby(["dataset", "week"])["value"].agg(["sum", "count"]).reset_index()
    d = d.merge(tot, on=["dataset", "week"], how="left")
    d = d.merge(shifted.rename(columns={"value": "own_prev"})[["uid", "week", "own_prev"]], on=["uid", "week"], how="left")
    s = d["sum"].fillna(0) - d["own_prev"].fillna(0)
    c = d["count"].fillna(0) - d["own_prev"].notna().astype(int)
    loo_prev = np.where(c > 0, s / c.where(c > 0), np.nan)
    if cuts is None:
        id_pred = tocls(forward.id_only(train, d, kind="mean"))
    else:
        id_pred = np.asarray(forward.id_only(train, d, kind="class", cuts=cuts))
    preds = {"last": tocls(forward.predict_last(d)),
             "ewm": tocls(forward.ewm_predict(d, lam)),
             "everyone_else_previous_week": tocls(loo_prev),
             "id_only": id_pred}
    ytr = y[(d["split"] == "train").to_numpy() & (y >= 0)]
    base = int(pd.Series(ytr).mode().iloc[0])
    preds["always_majority"] = np.full(len(d), base)
    test = (d["split"] == "test").to_numpy() & (y >= 0)
    uids = d.loc[test, "uid"].to_numpy()
    people = pd.unique(uids)
    idx_by = {u: np.flatnonzero(uids == u) for u in people}
    rng = np.random.default_rng(seed)
    take_list = [np.concatenate([idx_by[u] for u in rng.choice(people, size=len(people), replace=True)])
                 for _ in range(n_boot)]
    rows = []
    for name, p in preds.items():
        p = np.where(np.asarray(p) < 0, base, p)[test]
        yt = y[test]
        est = forward.score(yt, p)
        draws = np.array([[forward.accuracy(yt[t], p[t]), forward.balanced_accuracy(yt[t], p[t]),
                           forward.macro_f1(yt[t], p[t])] for t in take_list])
        q = np.nanpercentile(draws, [2.5, 97.5], axis=0)
        rows.append({"label": label, "predictor": name, "ewm_lambda": lam if name == "ewm" else np.nan,
                     "accuracy": est["accuracy"], "acc_lo": q[0, 0], "acc_hi": q[1, 0],
                     "balanced_accuracy": est["balanced_accuracy"], "ba_lo": q[0, 1], "ba_hi": q[1, 1],
                     "macro_f1": est["macro_f1"], "f1_lo": q[0, 2], "f1_hi": q[1, 2],
                     "n_people": int(len(people)), "n_test_weeks": int(test.sum()), "n_boot": n_boot})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- simulation
def simulate_globem(root: str, rng: np.random.Generator, n_per: int = 60, weeks: int = 10,
                    returning: float = 0.5, header: str = "subscales") -> None:
    """Write a GLOBEM-shaped folder of SIMULATED data (dry runs and tests only).

    Four 10-week studies a year apart; a share of people return each year,
    carrying a stable trait and a slowly drifting level.  ``header`` picks the
    PHQ-4 layout of ema.csv: 'total', 'subscales' or 'items'."""
    pool, pid_n, trait, level = [], 0, {}, {}
    layout = {"total": ["phq4_EMA"], "subscales": ["phq4_anxiety_EMA", "phq4_depression_EMA"],
              "items": ["phq4-1_EMA", "phq4-2_EMA", "phq4-3_EMA", "phq4-4_EMA"]}[header]
    for k, ds in enumerate(DATASETS):
        keep = [p for p in pool if rng.random() < returning]
        new = [f"S{pid_n + i:04d}" for i in range(n_per - len(keep))]
        pid_n += len(new)
        pool = keep + new
        start = pd.Timestamp(f"{2018 + k}-04-02")
        ema_rows, dep_rows = [], []
        for p in pool:
            trait.setdefault(p, rng.normal(0, 1.2))
            level[p] = 0.6 * level.get(p, 0.0) + rng.normal(0, 0.8)
            a = 0.0
            for w in range(weeks):
                a = 0.5 * a + rng.normal(0, 0.6)
                if rng.random() < 0.8:
                    tot = int(np.clip(np.round(2.2 + trait[p] + level[p] + a + rng.normal(0, 0.8)), 0, 12))
                    day = (start + pd.Timedelta(days=7 * w + 2)).date()
                    anx = tot // 2
                    dpv = tot - anx
                    ema_rows.append({"pid": p, "date": day, "phq4_EMA": tot, "phq4_anxiety_EMA": anx,
                                     "phq4_depression_EMA": dpv, "phq4-1_EMA": anx // 2, "phq4-2_EMA": anx - anx // 2,
                                     "phq4-3_EMA": dpv // 2, "phq4-4_EMA": dpv - dpv // 2})
                    dep_rows.append({"pid": p, "date": day, "dep": int(tot >= 3)})
        sd = os.path.join(root, ds, "SurveyData")
        os.makedirs(sd, exist_ok=True)
        pd.DataFrame(ema_rows)[["pid", "date"] + layout].to_csv(os.path.join(sd, "ema.csv"), index=False)
        pd.DataFrame(dep_rows).to_csv(os.path.join(sd, "dep_weekly.csv"), index=False)


# --------------------------------------------------------------------------- driver
def run(root: Optional[str], out: str, n_boot: int = N_BOOT, phq4_cols=None, simulate: bool = False,
        fit: bool = True) -> Dict[str, pd.DataFrame]:
    """Whole GLOBEM run; writes globem_*.csv and globem_run_info.json to ``out``."""
    os.makedirs(out, exist_ok=True)
    if simulate:
        root = os.path.join(out, "_simulated_globem")
        simulate_globem(root, np.random.default_rng(SEED))
    data = load_globem(root, phq4_cols=phq4_cols)
    phq = weekly(data["answers"], "phq4_total")
    res = module_b_globem(phq, n_boot=n_boot, n_draws=n_boot, fit=fit)
    exam = [module_a_globem(phq, "phq4_class_0-2", cuts=forward.PHQ4_CUTS["kroenke"], n_boot=n_boot)]
    if len(data["dep"]):
        exam.append(module_a_globem(weekly(data["dep"], "dep"), "dep_weekly", cuts=None, n_boot=n_boot))
    res["label_exam"] = pd.concat(exam, ignore_index=True)
    for name, tab in res.items():
        if isinstance(tab, pd.DataFrame) and len(tab):
            write_aggregate(tab, os.path.join(out, f"globem_{name}.csv"))
    with open(os.path.join(out, "globem_run_info.json"), "w") as f:
        json.dump({"detected_phq4_columns": data["detected"], "n_boot": n_boot, "seed": SEED,
                   "simulated": simulate, "min_group": MIN_GROUP}, f, indent=1, default=str)
    return res


def main(argv=None) -> None:   # pragma: no cover - thin CLI
    ap = argparse.ArgumentParser(description="Modules A and B of the baseline audit on GLOBEM (aggregate outputs only)")
    ap.add_argument("--root", help="GLOBEM data_raw folder holding INS-W_1 ... INS-W_4")
    ap.add_argument("--out", required=True, help="output folder for aggregate CSVs")
    ap.add_argument("--simulate", action="store_true", help="dry run on simulated GLOBEM-shaped data")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--phq4-cols", help="comma-separated PHQ-4 columns of ema.csv, if detection fails")
    ap.add_argument("--no-fit", action="store_true", help="skip the state-space fit")
    a = ap.parse_args(argv)
    if not a.simulate and not a.root:
        ap.error("--root is required unless --simulate")
    run(a.root, a.out, n_boot=a.n_boot, simulate=a.simulate, fit=not a.no_fit,
        phq4_cols=a.phq4_cols.split(",") if a.phq4_cols else None)


if __name__ == "__main__":   # pragma: no cover
    main()
