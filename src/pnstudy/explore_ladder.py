"""Exploratory track "ladder": analyses N1, N2 and N3 of Amendment 2.

Contract: Amendment 2 to the pre-registration (https://osf.io/rf97d,
registered 2026-11-27T00:54:32Z, SHA-256 2431c8cd...c589f), sections 1 to 3.
Status of every result: EXPLORATORY.  Decisions the amendment leaves open are
fixed here on simulated data and listed in docs/exploratory/ladder/methods.md
(IDs L1 ...).

N1  Dates in place of features (Feng task).  The registered reference sensing
    model (A5; Module A, M13) refitted three ways on the registered sample and
    split: (a) six feature deviations + EWM level (as registered); (b) date
    fields + EWM level; (c) EWM level alone.  Paired person-bootstrap
    differences (a) - (b) and (a) - (c) on the test split.
N2  What the features decode.  Six weekly features (Module C frame, no B14),
    each as a deviation from the person's own mean; people held out (five
    folds by person); break week against in-term week, remote against
    pre-remote; AUC of the A5 logistic and gradient-boosted models.
N3  Change samples and per-person lift (Feng and Gala tasks).

Everything person-level stays in memory.  ``main`` writes aggregate tables
only: every row carries an interval and a count of people, no table has an ID
column, and a row resting on fewer than 10 people has its statistics blank.

Command line
------------
python -m pnstudy.explore_ladder --derived <folder> --out <folder> [--n-boot 2000]
python -m pnstudy.explore_ladder --simulate --out <folder> [--n-boot 2000]
python -m pnstudy.explore_ladder --sim-checks --out <folder>      (simulation checks of the methods file)
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import bootstrap as bs
from . import feng_sample as fs
from . import forward as fw
from . import gala_sample as gs
from . import module_a as ma
from . import module_a_gala as mag
from . import module_b as mb
from . import module_c as mc
from . import module_f as mf
from . import sensing_models as sm
from .data import build_person_week as bpw

__all__ = ["REGISTERED_SHA256", "SEED", "N_BOOT", "MIN_PEOPLE", "DATE_COLUMNS", "load_tables",
           "check_hashes", "week_dates", "date_design", "usable_dates", "feng_prepare", "feng_predict", "run_n1",
           "n1_rule", "decode_frame", "auc", "fold_ids", "decode_cv", "run_n2", "n2_rule",
           "person_sums", "ratio_bootstrap", "auc_pair_matrix", "auc_bootstrap",
           "gala_records", "gala_predict", "change_tables", "run_n3", "n3_rule", "finish",
           "simulate_tables", "write_tables", "simulated_loaded", "simulation_checks", "run_all", "write_outputs", "main"]

# --------------------------------------------------------------------------
# fixed settings
# --------------------------------------------------------------------------
AMENDMENT = "Amendment 2, https://osf.io/rf97d, registered 2026-11-27T00:54:32Z"
AMENDMENT_SHA256 = "2431c8cdba107d944c6afbced142364ca625d6637f1bbe4bc7cc6924ca6c589f"
#: registered hashes of the three person-level tables (table recipe)
REGISTERED_SHA256 = {
    "person_week.parquet": "a3f959e6801084da742f463d82119bf423eeba448bb6596f25eb3ec383f7103b",
    "person_day.parquet": "56311df8a21a26deb51d4f7142bd05a385a583dc0f57b6cb76a274ddebcdc62a",
    "phq4_answers.parquet": "de3900409b579154ce1691cf136ceee032b2907affa8ecbc6ecd5a3c201092a6",
}
CALENDAR_SHA256 = "3016bcf8df0dfb768c2b9fd9907d54f4294eff9184a6b5f0859b2b13f7a9f39b"   # recorded, not enforced
SEED = 20261122                 # B17
N_BOOT = bs.N_BOOT              # 2,000
MIN_PEOPLE = 10                 # amendment 1.4
PRIMARY = "primary_0-2"         # B7
LABELS = (0, 1, 2, 3)
FEATURES = sm.FEATURES

# rules (amendment section 3)
N1_MARGIN = 0.02
N2_SUPPORT_MIN = 0.70
N2_AGAINST_MAX = 0.60
N3_MARGIN = 0.03
SUPPORTS, AGAINST, NOT_SETTLED = "supports the reading", "counts against the reading", "not settled"

#: registered test accuracy of the reference sensing model, 0-2 cut-points
#: (results/moduleA/label_exam.csv); variant (a) must reproduce it on the real data.
REGISTERED_SENSING_ACC = 0.7151

N_OUTER = 5                     # N2: five folds by person
N2_SET = "main_within"          # Module C main set: >= 52 answered weeks, no platform switchers

# columns read from the real tables (same lists as the modules that are reused)
ANS_COLS = ["uid", "date", "phq4_total"]                                    # module_a.main
PD_COLS = ["uid", "day", "week_start", "quality_loc", *FEATURES]            # module_a.main + module_c.PD_COLS
CAL_COLS = ["term", "term_phase", "week_of_term", "days_break"]
PW_COLS = list(mc.PW_COLS) + CAL_COLS                                       # module_c.PW_COLS + calendar fields

#: date inputs of variant (b): week of term (empty in break weeks), break
#: status as days of the week outside any term, term phase, period.
DATE_COLUMNS = ("week_of_term", "days_break", "phase_in_term", "phase_exam", "phase_break",
                "period_remote", "period_post_return")

DATE_INDICATORS = DATE_COLUMNS[2:]
MIN_LEVEL_SHARE = 0.05          # decision L6

COUNT_COLS = ("n_people", "n_samples", "n_weeks", "n_positive", "n_change", "n_undefined",
              "folds_lr", "folds_gbt", "n_boot")
KEY_COLS = ("analysis", "task", "cutset", "variant", "inputs", "metric", "contrast", "part", "predictor",
            "quantity", "stratum", "model", "status", "in_rule", "world", "seed", "verdict", "expected",
            "as_expected")


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_hashes(derived) -> Dict[str, str]:
    """SHA-256 of the three parquet inputs and the calendar; raises
    ValueError if a parquet file differs from its registered hash."""
    got = {name: _sha256(os.path.join(derived, name)) for name in REGISTERED_SHA256}
    got["calendar_terms.csv"] = _sha256(os.path.join(derived, "calendar_terms.csv"))
    bad = [n for n, h in REGISTERED_SHA256.items() if got[n] != h]
    if bad:
        raise ValueError("input table(s) differ from the registered SHA-256: " + ", ".join(bad)
                         + ". Refusing to run (use --simulate for simulated tables).")
    return got


def load_tables(derived) -> Dict[str, pd.DataFrame]:
    """Read the columns this track needs, through the same calls the
    registered modules use (pd.read_parquet with a column list;
    build_person_week.load_calendar for the registrar file)."""
    d = str(derived)
    answers = pd.read_parquet(os.path.join(d, "phq4_answers.parquet"), columns=ANS_COLS)
    person_day = pd.read_parquet(os.path.join(d, "person_day.parquet"), columns=PD_COLS)
    pw = pd.read_parquet(os.path.join(d, "person_week.parquet"), columns=PW_COLS)
    terms, events = bpw.load_calendar(Path(d) / "calendar_terms.csv")
    return dict(answers=answers, person_day=person_day, pw=pw, terms=terms, events=events)


# --------------------------------------------------------------------------
# calendar facts (from the registrar file only; no person data)
# --------------------------------------------------------------------------
def week_dates(days, terms: pd.DataFrame) -> pd.DataFrame:
    """Calendar facts of the ISO week holding each day (B9, B10), derived
    from the registrar term dates with the function that built person_week
    (build_person_week.week_calendar).  Aligned with ``days``."""
    d = pd.to_datetime(pd.Series(np.asarray(days))).dt.normalize()
    ws = bpw.monday(d)
    cal = bpw.week_calendar(pd.DatetimeIndex(ws.unique()), terms).set_index("week_start")
    c = cal.reindex(ws.to_numpy())
    return pd.DataFrame({
        "week_start": ws.to_numpy(),
        "term": c["term"].to_numpy(),
        "term_phase": c["term_phase"].to_numpy(),
        "week_of_term": pd.to_numeric(c["week_of_term"]).to_numpy(dtype=float, na_value=np.nan),
        "days_break": c["days_break"].to_numpy(float),
        "period": c["period"].to_numpy()})


def date_design(days, terms: pd.DataFrame, index=None) -> pd.DataFrame:
    """Date inputs of variant (b) for the ISO week holding each day."""
    w = week_dates(days, terms)
    ph, pe = w["term_phase"].to_numpy(), w["period"].to_numpy()
    X = pd.DataFrame({
        "week_of_term": w["week_of_term"].to_numpy(),
        "days_break": w["days_break"].to_numpy(),
        "phase_in_term": (ph == "in_term").astype(float),
        "phase_exam": (ph == "exam").astype(float),
        "phase_break": (ph == "break").astype(float),
        "period_remote": (pe == "remote").astype(float),
        "period_post_return": (pe == "post_return").astype(float)})
    if index is not None:
        X.index = index
    return X[list(DATE_COLUMNS)]


def usable_dates(dates: pd.DataFrame, fit_mask, min_share: float = MIN_LEVEL_SHARE) -> pd.DataFrame:
    """Date inputs as a model fitted on the rows in ``fit_mask`` may use them.

    A 0/1 indicator that is almost constant on the fitting rows (its smaller
    group holds fewer than MIN_LEVEL_SHARE of them) is set to 0 on every row,
    so the level is not told apart from the reference level.  The rule looks
    at the fitting rows only (forward-only).  Reason (decision L6): the split
    is chronological, so the test rows can lie in a period that the fitting
    rows hardly contain; the logistic model standardises its inputs and would
    multiply such an indicator by a very large factor on the test rows."""
    fit_mask = np.asarray(fit_mask, bool)
    X = dates.copy()
    for c in DATE_INDICATORS:
        share = float(X[c].to_numpy()[fit_mask].mean()) if fit_mask.any() else 0.0
        if min(share, 1.0 - share) < min_share:
            X[c] = 0.0
    return X


def calendar_check(pw: pd.DataFrame, terms: pd.DataFrame) -> Dict[str, int]:
    """Number of distinct weeks of person_week whose stored calendar fields
    differ from the fields derived from the registrar file (expected 0)."""
    w = pw.drop_duplicates("week_start")
    d = week_dates(w["week_start"], terms)
    wot = pd.to_numeric(w["week_of_term"]).to_numpy(dtype=float, na_value=np.nan)
    same = ((d["term_phase"].to_numpy() == w["term_phase"].to_numpy())
            & (d["period"].to_numpy() == w["period"].to_numpy())
            & (d["days_break"].to_numpy() == w["days_break"].to_numpy(float))
            & ((d["week_of_term"].to_numpy() == wot) | (np.isnan(d["week_of_term"].to_numpy()) & np.isnan(wot))))
    return dict(calendar_weeks_checked=int(len(w)), calendar_weeks_differ=int((~same).sum()))


# --------------------------------------------------------------------------
# output hygiene
# --------------------------------------------------------------------------
def finish(tab: pd.DataFrame) -> pd.DataFrame:
    """Blank every statistic of a row that rests on fewer than MIN_PEOPLE
    people (counts stay), and refuse a table with an ID column."""
    t = tab.copy()
    if "n_people" not in t.columns:
        raise ValueError("table without n_people")
    mc.check_aggregate(t)                                  # before blanking, so nothing is hidden by it
    small = (t["n_people"].fillna(0) < MIN_PEOPLE).to_numpy()
    t["suppressed_lt10_people"] = small
    for c in t.columns:
        if c in COUNT_COLS or c in KEY_COLS or c == "suppressed_lt10_people":
            continue
        if t[c].dtype == object or t[c].dtype == bool:
            t[c] = t[c].astype(object)
            t.loc[small, c] = None
        else:
            t[c] = t[c].astype(float)
            t.loc[small, c] = np.nan
    mc.check_aggregate(t)
    if any(c.lower() in ("uid", "user", "user_id", "pid", "person", "person_id", "id") for c in t.columns):
        raise ValueError("person identifier column in output")
    return t


def person_sums(uid, columns: Dict[str, np.ndarray]) -> pd.DataFrame:
    """One row per person: the number of rows (n) and the sum of each column.
    ``uid`` in the result is an integer code (sorted order of the IDs)."""
    codes, _ = pd.factorize(np.asarray(uid), sort=True)
    P = int(codes.max()) + 1 if len(codes) else 0
    out = {"uid": np.arange(P), "n": np.bincount(codes, minlength=P).astype(float)}
    for k, v in columns.items():
        out[k] = np.bincount(codes, weights=np.asarray(v, float), minlength=P)
    return pd.DataFrame(out)


def ratio_bootstrap(per: pd.DataFrame, names: Sequence[str], n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Person bootstrap (pnstudy.bootstrap) of pooled means sum(column) /
    sum(n), from a one-row-per-person table of sums.  The draws are the same
    people as a bootstrap of the long table with the same seed, so the result
    is the same; only the arithmetic is shorter."""
    names = list(names)

    def stat(d: pd.DataFrame):
        n = float(d["n"].sum())
        return dict(zip(names, d[names].to_numpy(float).sum(axis=0) / n))
    return bs.person_bootstrap(per, stat, n_boot=n_boot, seed=seed, relabel=False)


# --------------------------------------------------------------------------
# N1 (and the Feng half of N3): predictions on the registered sample
# --------------------------------------------------------------------------
VARIANTS = {"a": "six feature deviations + EWM level (as registered)",
            "b": "date fields + EWM level",
            "c": "EWM level alone"}


def feng_prepare(answers: pd.DataFrame, person_day: pd.DataFrame, terms: pd.DataFrame,
                 rule: fs.SampleRule = fs.FENG_RULE) -> Dict:
    """Registered Feng sample and split (M1, M2) with everything that does not
    depend on the cut-points: last answer and EWM levels at the forecast time
    (M4-M6), window features (M13) and the date inputs of the forecast week."""
    S = fs.build_samples(answers, person_day, rule)
    sp = np.asarray(fs.assign_split(S, rounding=rule.split_rounding))
    forecast_day = pd.to_datetime(S["eval_day"]) - pd.Timedelta(days=ma.HORIZON_DAYS)
    return dict(S=S, split=sp,
                last_tot=ma.last_answer_at(S, answers),
                lv=ma.ewm_levels_at(S, answers),
                loo=ma.loo_week_predictions(S, answers),
                feat=sm.window_features(S, sm.daily_transform(person_day)),
                dates=date_design(forecast_day, terms, index=S.index))


def feng_predict(prep: Dict, answers: pd.DataFrame, cuts: Sequence[float],
                 min_level_share: float = MIN_LEVEL_SHARE) -> Tuple[pd.DataFrame, Dict]:
    """Test-split predictions for one cut-point set.  The steps and calls are
    those of module_a.run_label_exam (refit=True); variants (b) and (c) change
    only the columns that stand in place of the six feature deviations.

    ``min_level_share`` is the rare-level rule of ``usable_dates`` (decision
    L6); a value of 0 switches it off and is used by one simulation check only.

    Returns (test table with uid, y, last_class and one column per predictor;
    info).  The table is person-level and never leaves the caller."""
    S, split = prep["S"], prep["split"]
    y = fw.to_class(S["total"].to_numpy(float), cuts)
    lv, loo, last_tot = prep["lv"], prep["loo"], prep["last_tot"]
    _, _, lam_tr, base_tr = ma._no_sensor_predictions(S, split, answers, cuts, ["train"], lv, loo, last_tot)
    fit_parts = ["train", "val"]
    p_test, filled, lam_te, base_te = ma._no_sensor_predictions(S, split, answers, cuts, fit_parts, lv, loo, last_tot)
    trm, v, t = split == "train", split == "val", split == "test"
    fm = np.isin(split, fit_parts)
    uid_s, feat, dates = S["uid"], prep["feat"], prep["dates"]
    empty = pd.DataFrame(index=S.index)
    inputs = {"a": (sm.person_deviations(feat, uid_s, trm), sm.person_deviations(feat, uid_s, fm)),
              "b": (usable_dates(dates, trm, min_level_share), usable_dates(dates, fm, min_level_share)),
              "c": (empty, empty)}
    test = pd.DataFrame({"uid": S["uid"].to_numpy()[t], "y": y[t],
                         "last_class": fw.to_class(last_tot, cuts)[t]})
    for nm in ("always_normal", "id_only", "last", "ewm"):
        test[nm] = p_test[nm][t]
    info = dict(lambda_train=lam_tr, lambda_fit=lam_te, n_test=int(t.sum()),
                n_filled={nm: int(np.asarray(filled[nm])[t].sum()) for nm in ("id_only", "last", "ewm")},
                feature_missing_share_test=float(np.isnan(feat.to_numpy()[t]).mean()), variants={})
    for key, (in_tr, in_fit) in inputs.items():
        X1 = sm.make_design(in_tr, base_tr)               # selection: fit on train, choose on validation
        kind, val_sc = sm.fit_select(X1[trm], y[trm], X1[v], y[v])
        X2 = sm.make_design(in_fit, base_te)              # final: refit on train + validation
        fitted = (sm.fit_lr if kind == "lr" else sm.fit_gbt)(X2[fm], y[fm])
        test["model_" + key] = sm.predict(fitted, X2[t])
        info["variants"][key] = dict(chosen=kind, val_accuracy_lr=val_sc["lr"], val_accuracy_gbt=val_sc["gbt"])
    info["date_columns_used"] = [c for c in DATE_COLUMNS if c not in DATE_INDICATORS
                                 or inputs["b"][1][c].to_numpy().any()]
    test["sensing"] = test["model_a"]
    return test, info


def n1_rule(ab: Tuple[float, float], ac: Tuple[float, float]) -> Tuple[str, str]:
    """Amendment N1.  Supports: both accuracy intervals lie below +0.02.
    Counts against: either interval lies wholly above 0.  If both hold, the
    result counts against (decision L3)."""
    iv = {"(a) - (b)": ab, "(a) - (c)": ac}
    if any(not np.all(np.isfinite(x)) for x in iv.values()):
        return NOT_SETTLED, "an interval is missing"
    above = [k for k, (lo, hi) in iv.items() if lo > 0]
    if above:
        return AGAINST, " and ".join(above) + " lie(s) wholly above 0"
    if all(hi < N1_MARGIN for lo, hi in iv.values()):
        return SUPPORTS, "both intervals lie below +0.02"
    return NOT_SETTLED, "no interval lies wholly above 0, and at least one upper bound is +0.02 or more"


def run_n1(prep: Dict, answers: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED,
           cache: Optional[Dict] = None, min_level_share: float = MIN_LEVEL_SHARE) -> Dict:
    """N1 tables (aggregate) for both cut-point sets."""
    score_rows, paired_rows, verdicts = [], [], {}
    f1 = lambda a, b: fw.macro_f1(a, b, labels=LABELS)
    for cs, cuts in fs.CUTSETS.items():
        test, info = feng_predict(prep, answers, cuts, min_level_share)
        if cache is not None:
            cache[cs] = (test, info)
        names = ["model_a", "model_b", "model_c"]
        boot = bs.person_bootstrap(test, ma._boot_stat(names), n_boot=n_boot, seed=seed)
        for key in "abc":
            vi = info["variants"][key]
            for metric in ("accuracy", "macro_f1"):
                r = boot.loc[f"model_{key}|{metric}"]
                score_rows.append(dict(analysis="N1", cutset=cs, variant=key, inputs=VARIANTS[key], metric=metric,
                                       estimate=float(r.estimate), lo=float(r.lo), hi=float(r.hi),
                                       n_people=int(r.n_people), n_samples=int(len(test)), n_boot=n_boot,
                                       model_chosen=vi["chosen"], val_accuracy_lr=vi["val_accuracy_lr"],
                                       val_accuracy_gbt=vi["val_accuracy_gbt"]))
        ivs = {}
        for other in "bc":
            for metric, fn in (("accuracy", fw.accuracy), ("macro_f1", f1)):
                p = bs.paired_difference(test, "y", "model_a", "model_" + other, fn, n_boot=n_boot, seed=seed)
                r = p.loc["a_minus_b"]
                ivs[(other, metric)] = (float(r.lo), float(r.hi), float(r.estimate))
                paired_rows.append(dict(analysis="N1", cutset=cs, contrast=f"(a) minus ({other})", metric=metric,
                                        estimate=float(r.estimate), lo=float(r.lo), hi=float(r.hi), se=float(r.se),
                                        n_people=int(r.n_people), n_samples=int(len(test)), n_boot=n_boot,
                                        in_rule=bool(metric == "accuracy" and cs == PRIMARY)))
        n_people = int(test["uid"].nunique())
        if n_people < MIN_PEOPLE:
            v, why = NOT_SETTLED, f"fewer than {MIN_PEOPLE} people"
        else:
            v, why = n1_rule(ivs[("b", "accuracy")][:2], ivs[("c", "accuracy")][:2])
        verdicts[cs] = dict(verdict=v, reason=why, ab=ivs[("b", "accuracy")], ac=ivs[("c", "accuracy")],
                            acc_a=float(boot.loc["model_a|accuracy", "estimate"]), n_people=n_people,
                            n_samples=int(len(test)), info=info)
    return dict(scores=pd.DataFrame(score_rows), paired=pd.DataFrame(paired_rows), verdicts=verdicts,
                n_users=int(prep["S"]["uid"].nunique()), n_samples=int(len(prep["S"])))


# --------------------------------------------------------------------------
# N2: what the features decode
# --------------------------------------------------------------------------
N2_TASKS = {
    "break_vs_in_term": dict(label="break week (1) against in-term week (0); exam weeks left out", in_rule=True),
    "remote_vs_pre_remote": dict(label="remote period (1) against pre-remote (0); post-return weeks left out",
                                 in_rule=True),
    "break_vs_term_incl_exam": dict(label="SENSITIVITY: break week (1) against in-term or exam week (0)",
                                    in_rule=False),
}


def decode_frame(pw: pd.DataFrame, person_day: pd.DataFrame, terms: pd.DataFrame) -> pd.DataFrame:
    """Person-weeks for N2.  Module C's frame (B4, B20, B12, B13; no B14),
    Module C's main set without platform switchers (B19), each feature minus
    the person's own mean over that person's valid weeks, weeks with all six
    features valid, and the calendar facts of the week."""
    frame = mc.build_frame(pw, mc.weekly_distance(person_day), "mean")
    people = mc.person_sets(frame, pw)[N2_SET]
    d = frame[frame["uid"].isin(people)].reset_index(drop=True)
    F = list(FEATURES)
    dev = d[F] - d.groupby("uid")[F].transform("mean")
    ws = mb.WEEK0 + pd.to_timedelta(d["week"].to_numpy() * 7, unit="D")
    cal = week_dates(ws, terms)
    out = pd.concat([d[["uid", "week", "stratum"]], dev], axis=1)
    out["term_phase"] = cal["term_phase"].to_numpy()
    out["period"] = cal["period"].to_numpy()
    return out[np.isfinite(dev.to_numpy()).all(axis=1)].reset_index(drop=True)


def task_labels(fr: pd.DataFrame, task: str) -> np.ndarray:
    """1 / 0 label of each row for a task; -1 = row not in the task."""
    ph, pe = fr["term_phase"].to_numpy(), fr["period"].to_numpy()
    if task == "break_vs_in_term":
        return np.where(ph == "break", 1, np.where(ph == "in_term", 0, -1))
    if task == "break_vs_term_incl_exam":
        return np.where(ph == "break", 1, 0)
    if task == "remote_vs_pre_remote":
        return np.where(pe == "remote", 1, np.where(pe == "pre_remote", 0, -1))
    raise ValueError(task)


def auc(y, score) -> float:
    """Area under the ROC curve (rank form, ties get the average rank)."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = int(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(np.asarray(score, float))
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fold_ids(uid, n_splits: int = N_OUTER) -> np.ndarray:
    """Fold of each row; every person is in exactly one fold (GroupKFold)."""
    from sklearn.model_selection import GroupKFold
    codes = pd.factorize(np.asarray(uid), sort=True)[0]
    fold = np.full(len(codes), -1, dtype=int)
    for k, (_, te) in enumerate(GroupKFold(n_splits=n_splits).split(np.zeros(len(codes)), groups=codes)):
        fold[te] = k
    return fold


def decode_cv(X: pd.DataFrame, y: np.ndarray, uid, n_splits: int = N_OUTER) -> Tuple[pd.DataFrame, Dict]:
    """Held-out probabilities of the A5 logistic and gradient-boosted models.

    People are split into ``n_splits`` folds.  For test fold k both models are
    fitted on the other folds and predict fold k.  The model credited for fold
    k is chosen by inner validation on the training folds only: for each
    training fold j, both models are fitted on the folds other than j and k
    and predict fold j; the model with the higher AUC over those pooled inner
    predictions is taken (ties: logistic).  Labels of fold k are never used
    for the model that predicts fold k, nor for its choice.

    Returns (table uid, y, p_lr, p_gbt, p_selected; info)."""
    y = np.asarray(y).astype(int)
    X = X.reset_index(drop=True)
    fold = fold_ids(uid, n_splits)
    fits = {"lr": sm.fit_lr, "gbt": sm.fit_gbt}
    p = {m: np.full(len(y), np.nan) for m in fits}
    inner = {m: {} for m in fits}                         # (k, j) -> probabilities for the rows of fold j
    for k in range(n_splits):
        tr, te = fold != k, fold == k
        if len(np.unique(y[tr])) < 2:
            raise ValueError("a training set holds one class only")
        for m, fn in fits.items():
            p[m][te] = mf._proba(fn(X[tr], y[tr]), X[te])
    for j in range(n_splits):
        for k in range(j + 1, n_splits):
            tr = (fold != j) & (fold != k)
            if len(np.unique(y[tr])) < 2:
                raise ValueError("an inner training set holds one class only")
            for m, fn in fits.items():
                f = fn(X[tr], y[tr])
                inner[m][(k, j)] = mf._proba(f, X[fold == j])
                inner[m][(j, k)] = mf._proba(f, X[fold == k])
    sel = np.full(len(y), np.nan)
    choice, inner_auc = [], []
    for k in range(n_splits):
        others = [j for j in range(n_splits) if j != k]
        yy = np.concatenate([y[fold == j] for j in others])
        sc = {m: auc(yy, np.concatenate([inner[m][(k, j)] for j in others])) for m in fits}
        best = "lr" if sc["lr"] >= sc["gbt"] else "gbt"
        choice.append(best)
        inner_auc.append(sc)
        sel[fold == k] = p[best][fold == k]
    tab = pd.DataFrame({"uid": np.asarray(uid), "y": y, "p_lr": p["lr"], "p_gbt": p["gbt"], "p_selected": sel})
    return tab, dict(choice=choice, inner_auc=inner_auc, fold=fold)


def auc_pair_matrix(y, score, codes: np.ndarray, n_people: int):
    """M[p, q] = number of (positive row of person p, negative row of person
    q) pairs in which the positive row has the higher score (ties count one
    half); n1[p], n0[q] = rows of each class per person.  With people drawn
    w[p] times, the AUC of the resampled rows is w'Mw / ((w.n1) (w.n0))."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(score, float)
    pos_s, pos_c = s[y], codes[y]
    neg_s, neg_c = s[~y], codes[~y]
    order = np.argsort(neg_c, kind="stable")
    neg_s, neg_c = neg_s[order], neg_c[order]
    bounds = np.searchsorted(neg_c, np.arange(n_people + 1))
    M = np.zeros((n_people, n_people))
    for q in range(n_people):
        v = np.sort(neg_s[bounds[q]:bounds[q + 1]])
        if len(v) == 0:
            continue
        lt = np.searchsorted(v, pos_s, side="left")
        le = np.searchsorted(v, pos_s, side="right")
        M[:, q] = np.bincount(pos_c, weights=lt + 0.5 * (le - lt), minlength=n_people)
    return (M, np.bincount(pos_c, minlength=n_people).astype(float),
            np.bincount(neg_c, minlength=n_people).astype(float))


def auc_bootstrap(tab: pd.DataFrame, models: Sequence[str] = ("lr", "gbt", "selected"),
                  n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Person bootstrap (pnstudy.bootstrap) of the pooled AUC: people are
    resampled within the pooled held-out predictions, a person drawn twice
    appears twice with all rows.  Computed from person-by-person pair counts,
    which gives the same value as re-ranking the resampled rows."""
    codes, _ = pd.factorize(tab["uid"].to_numpy(), sort=True)
    P = int(codes.max()) + 1
    mats = {m: auc_pair_matrix(tab["y"].to_numpy(), tab["p_" + m].to_numpy(), codes, P) for m in models}

    def stat(d: pd.DataFrame):
        w = np.bincount(d["uid"].to_numpy(), minlength=P).astype(float)
        out = {}
        for m, (M, n1, n0) in mats.items():
            den = float(w @ n1) * float(w @ n0)
            out[m] = float(w @ M @ w) / den if den > 0 else np.nan
        return out
    return bs.person_bootstrap(pd.DataFrame({"uid": np.arange(P)}), stat, n_boot=n_boot, seed=seed, relabel=False)


def n2_rule(ivs: Dict[str, Tuple[float, float]]) -> Tuple[str, str]:
    """Amendment N2.  Supports: the lower bound of each interval is above
    0.70.  Counts against: the upper bound of either is below 0.60."""
    if any(not np.all(np.isfinite(x)) for x in ivs.values()):
        return NOT_SETTLED, "an interval is missing"
    low = [k for k, (lo, hi) in ivs.items() if hi < N2_AGAINST_MAX]
    if low:
        return AGAINST, "upper bound below 0.60 for: " + ", ".join(low)
    if all(lo > N2_SUPPORT_MIN for lo, hi in ivs.values()):
        return SUPPORTS, "the lower bound of each interval is above 0.70"
    return NOT_SETTLED, "no upper bound is below 0.60, and at least one lower bound is 0.70 or less"


def run_n2(pw: pd.DataFrame, person_day: pd.DataFrame, terms: pd.DataFrame, n_boot: int = N_BOOT,
           seed: int = SEED, log=print, tasks: Optional[Sequence[str]] = None,
           strata: Optional[Sequence[str]] = None) -> Dict:
    """N2 table (aggregate).  ``tasks`` and ``strata`` (default: all) only
    shorten tests and simulation checks; the real run uses the defaults."""
    fr = decode_frame(pw, person_day, terms)
    rows, ivs = [], {}
    all_strata = {"within_platform": (mc.ANDROID, mc.IOS), "ios": (mc.IOS,), "android": (mc.ANDROID,)}
    for task, meta in N2_TASKS.items():
        if tasks is not None and task not in tasks:
            continue
        lab = task_labels(fr, task)
        for sname, svals in all_strata.items():
            if strata is not None and sname not in strata:
                continue
            if not meta["in_rule"] and sname != "within_platform":
                continue
            m = (lab >= 0) & fr["stratum"].isin(svals).to_numpy()
            d = fr[m]
            y = lab[m]
            n_people = int(d["uid"].nunique())
            base = dict(analysis="N2", task=task, stratum=sname, n_people=n_people, n_weeks=int(len(d)),
                        n_positive=int(y.sum()), n_boot=n_boot,
                        in_rule=bool(meta["in_rule"] and sname == "within_platform"))
            status, tab = "run", None
            per_class = pd.Series(d["uid"].to_numpy()).groupby(y).nunique().reindex([0, 1]).fillna(0)
            if n_people < MIN_PEOPLE:
                status = f"not run: fewer than {MIN_PEOPLE} people"
            elif per_class.min() < MIN_PEOPLE:
                status = f"not run: a class has weeks from fewer than {MIN_PEOPLE} people"
            else:
                try:
                    tab, info = decode_cv(d[list(FEATURES)], y, d["uid"].to_numpy())
                except ValueError as e:
                    status = f"not run: {e}"
            if tab is None:
                for model in ("lr", "gbt", "selected"):
                    rows.append(dict(base, model=model, estimate=np.nan, lo=np.nan, hi=np.nan, status=status))
                if base["in_rule"]:
                    ivs[task] = (np.nan, np.nan, np.nan)
                continue
            boot = auc_bootstrap(tab, n_boot=n_boot, seed=seed)
            n_lr = sum(c == "lr" for c in info["choice"])
            for model in ("lr", "gbt", "selected"):
                r = boot.loc[model]
                rows.append(dict(base, model=model, estimate=float(r.estimate), lo=float(r.lo), hi=float(r.hi),
                                 status=status, folds_lr=n_lr, folds_gbt=N_OUTER - n_lr))
            if base["in_rule"]:
                r = boot.loc["selected"]
                ivs[task] = (float(r.lo), float(r.hi), float(r.estimate))
            log(f"N2 {task} / {sname}: {n_people} people, {len(d)} weeks")
    tab = pd.DataFrame(rows)
    v, why = n2_rule({k: x[:2] for k, x in ivs.items()})
    return dict(auc=tab, verdict=dict(verdict=v, reason=why, intervals=ivs),
                n_people=int(fr["uid"].nunique()), n_weeks=int(len(fr)))


# --------------------------------------------------------------------------
# N3: change samples and per-person lift
# --------------------------------------------------------------------------
def gala_records(answers: pd.DataFrame, person_day: pd.DataFrame,
                 min_records: int = gs.GALA_TARGETS["min_records"]) -> Tuple[pd.DataFrame, Dict]:
    """Gala records by the registered structural choice (Amendment 1, 2.2):
    the same calls as module_a_gala.structural and write_full."""
    counts = gs.definition_counts(answers, person_day, min_records)
    chosen, why = gs.select_definition(counts)
    rec = gs.keep_people(gs.make_records(answers, person_day, chosen), min_records)
    rec = rec.sort_values(["uid", "idx"], kind="stable").reset_index(drop=True)
    return rec, dict(definition=chosen, reason=why, n_people=int(rec["uid"].nunique()), n_records=int(len(rec)))


def gala_predict(rec: pd.DataFrame, answers: pd.DataFrame, cuts: Sequence[float]) -> pd.DataFrame:
    """Target rows of the Gala task with the no-sensor predictions of
    module_a_gala (G4, G6): last record, EWM with the weight chosen on the
    other users, running modal class, always-Normal.  ``uid`` is an integer
    code; the table never leaves the caller."""
    P = mag.prepare(rec, answers, cuts)
    U = mag._user_tables(P)
    k_u = mag.louo_lambda(U["sse"], U["cnt"])
    codes, y, t = P["codes"], P["y"], P["target"]
    last, _ = mag._cls(P["prev_tot"], cuts)
    Lc = fw.to_class(P["levels"], cuts)[np.arange(len(y)), k_u[codes]]
    ewm = np.where(Lc < 0, 0, Lc)
    idr = np.where(P["id_run"] < 0, 0, P["id_run"])
    tab = pd.DataFrame({"uid": codes, "y": y, "last_class": fw.to_class(P["prev_tot"], cuts),
                        "always_normal": np.zeros(len(y), dtype=int), "id_only": idr, "last": last, "ewm": ewm})
    return tab[t].reset_index(drop=True)


def n3_rule(lo: float, hi: float) -> Tuple[str, str]:
    """Amendment N3.  Supports: the interval lies below +0.03.  Counts
    against: the interval lies wholly above 0.  If both hold, the result
    counts against (decision L3)."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return NOT_SETTLED, "the interval is missing"
    if lo > 0:
        return AGAINST, "the interval lies wholly above 0"
    if hi < N3_MARGIN:
        return SUPPORTS, "the interval lies below +0.03"
    return NOT_SETTLED, "the interval includes 0 and its upper bound is +0.03 or more"


def change_tables(test: pd.DataFrame, names: Sequence[str], contrasts: Sequence[Tuple[str, str, str]],
                  task: str, cutset: str, n_boot: int = N_BOOT, seed: int = SEED) -> Dict[str, List[dict]]:
    """Aggregate rows for one task and cut-point set.

    ``test`` has uid, y, last_class (class of the person's last answer at the
    forecast time; -1 if none) and one class column per predictor.  A change
    sample has y != last_class; a stay sample y == last_class; a sample with
    no earlier answer is in neither part and is counted."""
    y, lc = test["y"].to_numpy(), test["last_class"].to_numpy()
    names = list(names)
    defined = lc >= 0
    change = defined & (y != lc)
    parts = {"all": np.ones(len(test), bool), "change": change, "stay": defined & (y == lc)}
    key = dict(analysis="N3", task=task, cutset=cutset)
    hits = {nm: (test[nm].to_numpy() == y).astype(float) for nm in names}
    acc, share, lift, paired = [], [], [], []
    for part, m in parts.items():
        if not m.any():
            acc += [dict(key, part=part, predictor=nm, estimate=np.nan, lo=np.nan, hi=np.nan, n_people=0,
                         n_samples=0, n_boot=n_boot) for nm in names]
            continue
        sub = test[m]
        boot = ratio_bootstrap(person_sums(sub["uid"].to_numpy(), {nm: hits[nm][m] for nm in names}), names,
                               n_boot=n_boot, seed=seed)
        for nm in names:
            r = boot.loc[nm]
            acc.append(dict(key, part=part, predictor=nm, estimate=float(r.estimate), lo=float(r.lo),
                            hi=float(r.hi), n_people=int(r.n_people), n_samples=int(m.sum()), n_boot=n_boot))
        for a, b, label in contrasts:
            pdif = bs.paired_difference(sub, "y", a, b, fw.accuracy, n_boot=n_boot, seed=seed).loc["a_minus_b"]
            paired.append(dict(key, part=part, contrast=label, estimate=float(pdif.estimate), lo=float(pdif.lo),
                               hi=float(pdif.hi), se=float(pdif.se), n_people=int(pdif.n_people),
                               n_samples=int(m.sum()), n_boot=n_boot,
                               in_rule=bool(task == "feng" and cutset == PRIMARY and part == "change"
                                            and label == "sensing minus ewm")))
    if defined.any():
        per = person_sums(test["uid"].to_numpy()[defined], {"change": change[defined]})
        b = ratio_bootstrap(per, ["change"], n_boot=n_boot, seed=seed).iloc[0]
        share.append(dict(key, quantity="share of change samples", estimate=float(b.estimate), lo=float(b.lo),
                          hi=float(b.hi), n_people=int(b.n_people), n_samples=int(defined.sum()),
                          n_change=int(change.sum()), n_undefined=int((~defined).sum()), n_boot=n_boot))
    # per-person lift over the person's ID-only predictor, over all of the person's test samples
    per = person_sums(test["uid"].to_numpy(), hits)
    others = [nm for nm in names if nm != "id_only"]
    L = pd.DataFrame({nm: (per[nm] - per["id_only"]) / per["n"] for nm in others})
    L.insert(0, "uid", np.arange(len(L)))

    def stat(q):
        v = q[others].to_numpy(float)
        out = dict(zip([f"{nm}|mean per-person lift over id_only" for nm in others], v.mean(axis=0)))
        out.update(zip([f"{nm}|share of people with positive lift" for nm in others], (v > 0).mean(axis=0)))
        return out
    bl = bs.person_bootstrap(L, stat, n_boot=n_boot, seed=seed, relabel=False)
    for nm_q, r in bl.iterrows():
        nm, q = nm_q.split("|")
        lift.append(dict(key, predictor=nm, quantity=q, estimate=float(r.estimate), lo=float(r.lo),
                         hi=float(r.hi), n_people=int(r.n_people), n_samples=int(len(test)), n_boot=n_boot))
    return dict(accuracy=acc, share=share, lift=lift, paired=paired)


FENG_NAMES = ("always_normal", "id_only", "last", "ewm", "sensing")
FENG_CONTRASTS = (("sensing", "ewm", "sensing minus ewm"),
                  ("model_a", "model_c", "BESIDE: model (a) minus model (c), same model class"),
                  ("model_a", "model_b", "BESIDE: model (a) minus model (b), same model class"))
GALA_NAMES = ("always_normal", "id_only", "last", "ewm")
GALA_CONTRASTS = (("ewm", "last", "ewm minus last"),)


def run_n3(prep: Dict, answers: pd.DataFrame, person_day: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED,
           cache: Optional[Dict] = None, gala_min_records: int = gs.GALA_TARGETS["min_records"],
           with_gala: bool = True) -> Dict:
    """N3 tables (aggregate).  ``with_gala=False`` (simulation checks only)
    leaves the Gala half out."""
    parts = {k: [] for k in ("accuracy", "share", "lift", "paired")}
    for cs, cuts in fs.CUTSETS.items():
        test = cache[cs][0] if cache and cs in cache else feng_predict(prep, answers, cuts)[0]
        r = change_tables(test, FENG_NAMES, FENG_CONTRASTS, "feng", cs, n_boot, seed)
        for k in parts:
            parts[k] += r[k]
    ginfo = dict(definition="not run", reason="", n_people=0, n_records=0)
    if with_gala:
        rec, ginfo = gala_records(answers, person_day, gala_min_records)
    if ginfo["n_people"] > 0:
        for cs, cuts in gs.CUTSETS.items():
            r = change_tables(gala_predict(rec, answers, cuts), GALA_NAMES, GALA_CONTRASTS, "gala", cs, n_boot, seed)
            for k in parts:
                parts[k] += r[k]
    out = {k: pd.DataFrame(v) for k, v in parts.items()}
    pr = out["paired"]
    row = pr[pr["in_rule"]]
    if len(row) == 1 and int(row["n_people"].iloc[0]) >= MIN_PEOPLE:
        lo, hi, est = float(row["lo"].iloc[0]), float(row["hi"].iloc[0]), float(row["estimate"].iloc[0])
        v, why = n3_rule(lo, hi)
        npl, ns = int(row["n_people"].iloc[0]), int(row["n_samples"].iloc[0])
    else:
        lo = hi = est = np.nan
        v, why, npl, ns = NOT_SETTLED, "no change samples, or fewer than 10 people with one", 0, 0
    out["verdict"] = dict(verdict=v, reason=why, estimate=est, lo=lo, hi=hi, n_people=npl, n_samples=ns)
    out["gala"] = ginfo
    return out


# --------------------------------------------------------------------------
# simulated tables with the real layout (NO real data)
# --------------------------------------------------------------------------
def _default_calendar() -> Path:
    """The registrar file shipped with the repository (calendar facts only)."""
    return Path(__file__).resolve().parents[2] / "data" / "derived" / "calendar_terms.csv"


def simulate_tables(seed: int = 0, n_people: int = 70, n_weeks: int = 235,
                    starts: Sequence[str] = ("2017-09-11", "2018-09-10"), calendar=None,
                    feature_link: float = 0.0, feature_lead_days: int = 10,
                    break_shift: float = 0.0, remote_shift: float = 0.0, phq_term_shift: int = 0,
                    person_sd: float = 1.0, n_android: Optional[int] = None, n_switch: Optional[int] = None,
                    p_skip_week: float = 0.15, p_second: float = 0.3, p_bad_day: float = 0.02,
                    p_no_day: float = 0.02, p_loc_missing: float = 0.1) -> Dict[str, pd.DataFrame]:
    """Simulated person_week, person_day and phq4_answers with the REAL
    layout (columns and dtypes), built in three steps: (1) answers and daily
    features from feng_sample.simulate_inputs, one call per cohort; (2) a raw
    sensing table and a raw survey table in the archive's layout; (3) the
    study's own table builder (build_person_week.derive_person_day,
    derive_phq4, build_person_week) with the registrar calendar.

    Planted effects (all 0 by default):
    feature_link, feature_lead_days  sedentary time carries the person's
        latent PHQ-4 deviation ``lead`` days ahead (as in Module A's tests);
    break_shift, remote_shift  sleep, sedentary time, distance and locations
        visited move by that many daily SDs in break weeks / the remote period;
    phq_term_shift  points added to every answer given in an in-term or exam
        week (a calendar effect on the PHQ-4 itself).
    ``n_weeks`` counts from the first start; later cohorts end the same week.
    ``n_android`` / ``n_switch``: Android-only people and platform switchers
    (default: 17% and 6% of the people).
    """
    n_android = int(round(0.17 * n_people)) if n_android is None else n_android
    n_switch = int(round(0.06 * n_people)) if n_switch is None else n_switch
    rng = np.random.default_rng(seed)
    terms, events = bpw.load_calendar(Path(calendar) if calendar is not None else _default_calendar())
    t_first = pd.Timestamp(starts[0])
    A_all, P_all = [], []
    n_c = [n_people // len(starts) + (1 if i < n_people % len(starts) else 0) for i in range(len(starts))]
    for c, (start, n) in enumerate(zip(starts, n_c)):
        nw = n_weeks - int((pd.Timestamp(start) - t_first).days // 7)
        if n == 0 or nw < 30:
            continue
        A, P, _ = fs.simulate_inputs(rng, n_people=n, n_weeks=nw, p_skip_week=p_skip_week, p_second=p_second,
                                     p_bad_day=p_bad_day, feature_link=feature_link,
                                     feature_lead_days=feature_lead_days, start=start)
        ren = {u: hashlib.md5(f"simulated-{seed}-{c}-{u}".encode()).hexdigest() for u in pd.unique(P["uid"])}
        A["uid"], P["uid"] = A["uid"].map(ren), P["uid"].map(ren)
        A_all.append(A)
        P_all.append(P)
    A = pd.concat(A_all, ignore_index=True)
    P = pd.concat(P_all, ignore_index=True)
    uids = np.sort(pd.unique(P["uid"]))
    code = pd.Series(np.arange(len(uids)), index=uids)
    pc = code.reindex(P["uid"]).to_numpy()
    # platform: the first n_android people are Android-only, the next n_switch switch half-way
    order = rng.permutation(len(uids))
    android = np.zeros(len(uids), bool)
    switch = np.zeros(len(uids), bool)
    android[order[:n_android]] = True
    switch[order[n_android:n_android + n_switch]] = True
    mid = P.groupby("uid")["day"].transform(lambda s: s.min() + (s.max() - s.min()) / 2)
    is_ios = np.where(android[pc], 0, np.where(switch[pc] & (P["day"] > mid).to_numpy(), 0, 1))
    # calendar position of each day, person offsets, planted shifts (in daily SD units)
    cal = week_dates(P["day"], terms)
    brk = (cal["term_phase"].to_numpy() == "break").astype(float)
    rem = (cal["period"].to_numpy() == "remote").astype(float)
    off = rng.normal(0, person_sd, (len(uids), 6))
    shift = break_shift * brk + remote_shift * rem
    u = {f: off[pc, j] for j, f in enumerate(FEATURES)}
    for f in ("sleep_duration", "act_still_ep_0", "loc_dist_ep_0", "loc_visit_num_ep_0"):
        u[f] = u[f] + shift
    P["sleep_duration"] = np.clip(P["sleep_duration"] + 1.0 * u["sleep_duration"], 0, 24)
    P["unlock_duration_ep_0"] = P["unlock_duration_ep_0"] * np.exp(0.3 * u["unlock_duration_ep_0"])
    P["unlock_num_ep_0"] = np.round(P["unlock_num_ep_0"] * np.exp(0.3 * u["unlock_num_ep_0"])
                                    * np.where(is_ios == 1, 1.0, 1.5)).astype("int64")
    P["act_still_ep_0"] = np.clip(np.round(P["act_still_ep_0"] + 3000 * u["act_still_ep_0"]), 0, 86400).astype("int64")
    P["loc_dist_ep_0"] = P["loc_dist_ep_0"] * np.exp(u["loc_dist_ep_0"])
    P["loc_visit_num_ep_0"] = np.round(P["loc_visit_num_ep_0"] * np.exp(0.3 * u["loc_visit_num_ep_0"]))
    no_loc = (rng.random(len(P)) < p_loc_missing) | (P["quality_loc"].to_numpy() <= 0)
    P.loc[no_loc, ["loc_dist_ep_0", "loc_visit_num_ep_0"]] = np.nan
    P["is_ios"] = is_ios
    P["quality_loc"] = P["quality_loc"].astype("int64")
    P["quality_activity"] = rng.integers(10, 25, len(P))
    on_campus = rng.random(len(P)) < np.where(rem == 1, 0.2, 0.8)
    P[bpw.CAMPUS_DIST] = np.where(no_loc, np.nan, np.where(on_campus, rng.uniform(100, 5000, len(P)),
                                                           rng.uniform(20000, 500000, len(P))))
    for c_ in bpw.CAMPUS_PLACES:
        P[c_] = 0.0
    P["loc_self_dorm_dur"] = np.where(on_campus & ~no_loc, rng.uniform(1, 12, len(P)), 0.0)
    P = P[rng.random(len(P)) >= p_no_day]
    sen = P.assign(day=P["day"].dt.strftime("%Y%m%d").astype(int))[bpw.SENSING_USECOLS].reset_index(drop=True)
    # survey rows in the archive's layout: four items that add up to the total
    tot = A["phq4_total"].to_numpy(float)
    if phq_term_shift:
        in_term = week_dates(A["date"], terms)["term_phase"].to_numpy() != "break"
        tot = np.clip(tot + phq_term_shift * in_term, 0, 12)
    tot = tot.astype(int)
    ema = pd.DataFrame({"uid": A["uid"].to_numpy(), "day": A["date"].dt.strftime("%Y%m%d").astype(int)})
    for i, col in enumerate(bpw.PHQ_ITEMS):
        ema[col] = tot // 4 + (i < tot % 4)
    ema["phq4_score"] = tot.astype(float)
    ema = ema.drop_duplicates(["uid", "day"]).reset_index(drop=True)
    pday = bpw.derive_person_day(sen)
    phq = bpw.derive_phq4(ema)
    ema_first = pd.to_datetime(ema["day"].astype(str), format="%Y%m%d").groupby(ema["uid"]).min()
    pw = bpw.build_person_week(pday, phq, terms, events, set(uids), ema_first)
    return {"person_week": pw, "person_day": pday.drop(columns=["any_feature_present"]), "phq4_answers": phq}


def write_tables(tables: Dict[str, pd.DataFrame], folder, calendar=None) -> None:
    """Write simulated tables as the real build does (parquet, no index) and
    copy the registrar calendar beside them."""
    os.makedirs(folder, exist_ok=True)
    for name in ("person_week", "person_day", "phq4_answers"):
        tables[name].to_parquet(os.path.join(folder, name + ".parquet"), index=False)
    shutil.copyfile(Path(calendar) if calendar is not None else _default_calendar(),
                    os.path.join(folder, "calendar_terms.csv"))


def simulated_loaded(calendar=None, **kw) -> Dict[str, pd.DataFrame]:
    """Simulated tables written as the real build writes them and read back
    through ``load_tables`` (the real-data code path)."""
    tmp = tempfile.mkdtemp(prefix="ladder_sim_")
    try:
        write_tables(simulate_tables(calendar=calendar, **kw), tmp, calendar=calendar)
        return load_tables(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def simulation_checks(n_boot: int = N_BOOT, n_people: int = 215, seeds: Sequence[int] = (0, 1, 2, 3, 4),
                      n_weeks: int = 235, calendar=None, log=print) -> pd.DataFrame:
    """The simulation checks reported in docs/exploratory/ladder/methods.md:
    the three rules applied to simulated worlds with a known answer, at about
    the size of the real tables.  Simulated data only.  One row per world,
    seed and deciding quantity, with its interval, people and verdict."""
    shifts = dict(break_shift=1.0, remote_shift=0.6)
    rows: List[dict] = []

    def add(world, seed, analysis, quantity, est, lo, hi, n, verdict, expected):
        rows.append(dict(world=world, seed=seed, analysis=analysis, quantity=quantity, estimate=est, lo=lo, hi=hi,
                         n_people=n, n_boot=n_boot, verdict=verdict, expected=expected,
                         as_expected=bool(verdict in expected.split(" or "))))

    def feng(world, seed, exp1, exp3, **kw):
        sim_kw = {k: x for k, x in kw.items() if not k.startswith("_")}
        tabs = simulated_loaded(calendar=calendar, seed=seed, n_weeks=n_weeks, **sim_kw)
        prep = feng_prepare(tabs["answers"], tabs["person_day"], tabs["terms"])
        cache: Dict = {}
        n1 = run_n1(prep, tabs["answers"], n_boot=n_boot, cache=cache)
        n3 = run_n3(prep, tabs["answers"], tabs["person_day"], n_boot=n_boot, cache=cache, with_gala=False)
        v = n1["verdicts"][PRIMARY]
        add(world, seed, "N1", "accuracy, (a) minus (b)", v["ab"][2], v["ab"][0], v["ab"][1], v["n_people"],
            v["verdict"], exp1)
        add(world, seed, "N1", "accuracy, (a) minus (c)", v["ac"][2], v["ac"][0], v["ac"][1], v["n_people"],
            v["verdict"], exp1)
        w = n3["verdict"]
        add(world, seed, "N3", "accuracy on change samples, sensing minus EWM", w["estimate"], w["lo"], w["hi"],
            w["n_people"], w["verdict"], exp3)
        pr = n3["paired"]
        r = pr[(pr["cutset"] == PRIMARY) & (pr["part"] == "change")
               & pr["contrast"].str.startswith("BESIDE: model (a) minus model (c)")].iloc[0]
        add(world, seed, "N3", "BESIDE (not in the rule): accuracy on change samples, model (a) minus model (c)",
            float(r["estimate"]), float(r["lo"]), float(r["hi"]), int(r["n_people"]),
            n3_rule(float(r["lo"]), float(r["hi"]))[0], exp3)
        log(f"{world} / seed {seed}: N1 {v['verdict']}; N3 {w['verdict']}")
        if kw.get("_also_without_rare_level_rule"):
            u = run_n1(prep, tabs["answers"], n_boot=n_boot, min_level_share=0.0)["verdicts"][PRIMARY]
            add(world, seed, "N1", "WITHOUT the rare-level rule (L6), for comparison: accuracy, (a) minus (b)",
                u["ab"][2], u["ab"][0], u["ab"][1], u["n_people"], u["verdict"], exp1)
        return tabs

    def decode(world, seed, tabs, exp):
        n2 = run_n2(tabs["pw"], tabs["person_day"], tabs["terms"], n_boot=n_boot, log=lambda s_: None,
                    tasks=("break_vs_in_term", "remote_vs_pre_remote"), strata=("within_platform",))
        for task, iv in n2["verdict"]["intervals"].items():
            add(world, seed, "N2", f"AUC, chosen model, {task}", iv[2], iv[0], iv[1], n2["n_people"],
                n2["verdict"]["verdict"], exp)
        log(f"{world} / seed {seed}: N2 {n2['verdict']['verdict']}")

    null = "no link: features follow the calendar, the PHQ-4 follows neither"
    for i, seed in enumerate(seeds):
        tabs = feng(null, seed, SUPPORTS, f"{SUPPORTS} or {NOT_SETTLED}", n_people=n_people,
                    _also_without_rare_level_rule=(i == 0), **shifts)
        if i == 0:
            decode(null, seed, tabs, SUPPORTS)
        del tabs
    feng("planted link: sedentary time carries the PHQ-4 deviation near the target day", seeds[0], AGAINST, AGAINST,
         n_people=max(n_people // 2, 20), feature_link=3.0, feature_lead_days=10, **shifts)
    feng("calendar world: the PHQ-4 is 2 points higher in term weeks; features follow the calendar only",
         seeds[0], f"{SUPPORTS} or {NOT_SETTLED} or {AGAINST}", f"{SUPPORTS} or {NOT_SETTLED} or {AGAINST}",
         n_people=n_people, phq_term_shift=2, **shifts)
    plain = "plain noise: features follow neither the calendar nor the PHQ-4"
    decode(plain, seeds[0], simulated_loaded(calendar=calendar, seed=seeds[0], n_people=n_people, n_weeks=n_weeks),
           AGAINST)
    return finish(pd.DataFrame(rows))


# --------------------------------------------------------------------------
# the whole track
# --------------------------------------------------------------------------
def run_all(tables: Dict[str, pd.DataFrame], n_boot: int = N_BOOT, seed: int = SEED,
            gala_min_records: int = gs.GALA_TARGETS["min_records"], log=print) -> Dict:
    """N1, N2 and N3 on loaded tables.  Returns aggregate tables only."""
    answers, person_day, pw, terms = tables["answers"], tables["person_day"], tables["pw"], tables["terms"]
    out = {"calendar_check": calendar_check(pw, terms)}
    log(f"calendar check: {out['calendar_check']}")
    prep = feng_prepare(answers, person_day, terms)
    log(f"Feng sample: {prep['S']['uid'].nunique()} people, {len(prep['S'])} samples")
    cache: Dict = {}
    out["N1"] = run_n1(prep, answers, n_boot=n_boot, seed=seed, cache=cache)
    log("N1 done: " + out["N1"]["verdicts"][PRIMARY]["verdict"])
    out["N3"] = run_n3(prep, answers, person_day, n_boot=n_boot, seed=seed, cache=cache,
                       gala_min_records=gala_min_records)
    log("N3 done: " + out["N3"]["verdict"]["verdict"])
    del cache, prep
    out["N2"] = run_n2(pw, person_day, terms, n_boot=n_boot, seed=seed, log=log)
    log("N2 done: " + out["N2"]["verdict"]["verdict"])
    return out


def _iv(est, lo, hi, d=4) -> str:
    if not np.all(np.isfinite([est, lo, hi])):
        return "not available"
    return f"{est:+.{d}f} ({lo:+.{d}f} to {hi:+.{d}f})"


def _header(title: str, mode: str) -> List[str]:
    lines = [f"# {title}", "",
             f"Status: EXPLORATORY ({AMENDMENT}). Written by `pnstudy.explore_ladder`.", ""]
    if mode != "real":
        lines += ["**SIMULATED DATA. This file shows the output layout only. No number here describes the study.**", ""]
    return lines


def n1_markdown(n1: Dict, mode: str, n_boot: int) -> str:
    L = _header("N1. Dates in place of features (Feng task)", mode)
    L += ["Rule (amendment N1): supports the reading if both accuracy intervals, (a) minus (b) and (a) minus (c), "
          "lie below +0.02. Counts against it if either interval lies wholly above 0. Anything else is not settled. "
          "The rule is applied under the primary 0-2 cut-points (B7). If both conditions hold, the result counts "
          "against the reading.", ""]
    v = n1["verdicts"][PRIMARY]
    L += [f"**Result: {v['verdict']}** ({v['reason']}).", "",
          "| Cut-points | (a) minus (b), accuracy | (a) minus (c), accuracy | rule | people | test samples |",
          "|---|---|---|---|---|---|"]
    for cs, w in n1["verdicts"].items():
        tag = w["verdict"] if cs == PRIMARY else f"{w['verdict']} (beside, not deciding)"
        L.append(f"| {cs} | {_iv(w['ab'][2], w['ab'][0], w['ab'][1])} | {_iv(w['ac'][2], w['ac'][0], w['ac'][1])} "
                 f"| {tag} | {w['n_people']} | {w['n_samples']} |")
    L += ["", "| Cut-points | Variant | Inputs | Model kept | Accuracy (95% interval) | Macro-F1 (95% interval) |",
          "|---|---|---|---|---|---|"]
    s = finish(n1["scores"])
    for (cs, key), g in s.groupby(["cutset", "variant"], sort=False):
        a = g[g["metric"] == "accuracy"].iloc[0]
        f = g[g["metric"] == "macro_f1"].iloc[0]
        L.append(f"| {cs} | ({key}) | {a['inputs']} | {a['model_chosen']} | {a['estimate']:.4f} ({a['lo']:.4f} to "
                 f"{a['hi']:.4f}) | {f['estimate']:.4f} ({f['lo']:.4f} to {f['hi']:.4f}) |")
    used = ", ".join(v["info"]["date_columns_used"])
    L += ["", f"Date inputs of (b), taken in the week of the forecast day (target day minus 7 days): {used}. "
          f"An indicator whose smaller group holds under {MIN_LEVEL_SHARE:.0%} of the fitting samples is not used."]
    L += ["", f"Check: variant (a) is the registered reference sensing model. Its test accuracy under the 0-2 "
          f"cut-points is {v['acc_a']:.4f}."]
    if mode == "real":
        ok = abs(round(v["acc_a"], 4) - REGISTERED_SENSING_ACC) < 5e-5
        L.append(f"Registered value: {REGISTERED_SENSING_ACC:.4f}. " + ("The two agree." if ok else
                 "**THE TWO DIFFER. Variant (a) did not reproduce the registered row; do not use this table.**"))
    L += ["", f"Sample: {n1['n_users']} people, {n1['n_samples']} samples (registered rule and split). Intervals: "
          f"{n_boot}-draw bootstrap that resamples people, seed {SEED}, percentile 95%; differences are paired.", ""]
    return "\n".join(L)


def n2_markdown(n2: Dict, mode: str, n_boot: int) -> str:
    L = _header("N2. What the features decode", mode)
    L += ["Rule (amendment N2): supports the reading if the lower bound of each AUC interval is above 0.70. Counts "
          "against it if the upper bound of either is below 0.60. Anything else is not settled. The rule uses the "
          "two registered targets, all platforms together (each person is on one platform), and the model chosen "
          "by inner validation on the training folds.", ""]
    v = n2["verdict"]
    L += [f"**Result: {v['verdict']}** ({v['reason']}).", "",
          "| Target | Platform | Model | AUC (95% interval) | people | weeks | weeks in class 1 | in rule |",
          "|---|---|---|---|---|---|---|---|"]
    t = finish(n2["auc"])
    for _, r in t.iterrows():
        val = (f"{r['estimate']:.4f} ({r['lo']:.4f} to {r['hi']:.4f})" if np.isfinite(r["estimate"])
               else f"blank ({r['status']})")
        L.append(f"| {r['task']} | {r['stratum']} | {r['model']} | {val} | {int(r['n_people'])} | {int(r['n_weeks'])} "
                 f"| {int(r['n_positive'])} | {'yes' if (r['in_rule'] and r['model'] == 'selected') else 'no'} |")
    L += ["", f"People are held out: five folds by person. {n2['n_people']} people and {n2['n_weeks']} weeks with "
          f"all six features valid. Intervals: {n_boot}-draw bootstrap that resamples people within the pooled "
          f"held-out predictions, seed {SEED}, percentile 95%.", ""]
    return "\n".join(L)


def n3_markdown(n3: Dict, mode: str, n_boot: int) -> str:
    L = _header("N3. Change samples and per-person lift", mode)
    L += ["Rule (amendment N3): on the Feng task, primary 0-2 cut-points, the paired difference in accuracy on "
          "change samples, sensing minus EWM. Supports the reading if the interval lies below +0.03. Counts against "
          "it if the interval lies wholly above 0. Anything else is not settled. If both conditions hold, the result "
          "counts against the reading.", ""]
    v = n3["verdict"]
    L += [f"**Result: {v['verdict']}** ({v['reason']}).", "",
          f"Deciding number: {_iv(v['estimate'], v['lo'], v['hi'])}; {v['n_people']} people, "
          f"{v['n_samples']} change samples.", ""]
    sh = finish(n3["share"])
    L += ["| Task | Cut-points | Share of change samples (95% interval) | people | samples | change samples |",
          "|---|---|---|---|---|---|"]
    for _, r in sh.iterrows():
        L.append(f"| {r['task']} | {r['cutset']} | {r['estimate']:.4f} ({r['lo']:.4f} to {r['hi']:.4f}) | "
                 f"{int(r['n_people'])} | {int(r['n_samples'])} | {int(r['n_change'])} |")
    acc = finish(n3["accuracy"])
    L += ["", "| Task | Cut-points | Predictor | Accuracy, change samples | Accuracy, stay samples | Accuracy, all |",
          "|---|---|---|---|---|---|"]
    for (task, cs, nm), g in acc.groupby(["task", "cutset", "predictor"], sort=False):
        cell = {}
        for part in ("change", "stay", "all"):
            r = g[g["part"] == part]
            cell[part] = (f"{r['estimate'].iloc[0]:.4f} ({r['lo'].iloc[0]:.4f} to {r['hi'].iloc[0]:.4f})"
                          if len(r) and np.isfinite(r["estimate"].iloc[0]) else "blank")
        L.append(f"| {task} | {cs} | {nm} | {cell['change']} | {cell['stay']} | {cell['all']} |")
    pr = finish(n3["paired"])
    L += ["", "| Task | Cut-points | Part | Paired difference | Estimate (95% interval) | people | samples |",
          "|---|---|---|---|---|---|---|"]
    for _, r in pr.iterrows():
        L.append(f"| {r['task']} | {r['cutset']} | {r['part']} | {r['contrast']} | "
                 f"{_iv(r['estimate'], r['lo'], r['hi'])} | {int(r['n_people'])} | {int(r['n_samples'])} |")
    g = n3["gala"]
    L += ["", "The last answer is wrong on every change sample and right on every stay sample by definition. "
          "Per-person lift is in `n3_person_lift.csv`.",
          f"Gala task: record definition ({g['definition']}), {g['n_people']} people, {g['n_records']} records. "
          f"Intervals: {n_boot}-draw bootstrap that resamples people, seed {SEED}, percentile 95%.", ""]
    return "\n".join(L)


def write_outputs(out: Dict, outdir, run_info: Dict, mode: str = "real", n_boot: int = N_BOOT) -> List[str]:
    """Write the aggregate CSV tables, the three verdict files, the summary
    and run_info.csv.  Returns the list of files written (relative paths)."""
    outdir = Path(outdir)
    files = {
        "N1_dates/n1_scores.csv": out["N1"]["scores"],
        "N1_dates/n1_paired_differences.csv": out["N1"]["paired"],
        "N2_decode/n2_auc.csv": out["N2"]["auc"],
        "N3_change/n3_accuracy_by_part.csv": out["N3"]["accuracy"],
        "N3_change/n3_change_share.csv": out["N3"]["share"],
        "N3_change/n3_person_lift.csv": out["N3"]["lift"],
        "N3_change/n3_paired_differences.csv": out["N3"]["paired"],
    }
    written = []
    for name, tab in files.items():
        (outdir / name).parent.mkdir(parents=True, exist_ok=True)
        finish(tab).to_csv(outdir / name, index=False, float_format="%.6g")
        written.append(name)
    md = {"N1_dates/n1_verdict.md": n1_markdown(out["N1"], mode, n_boot),
          "N2_decode/n2_verdict.md": n2_markdown(out["N2"], mode, n_boot),
          "N3_change/n3_verdict.md": n3_markdown(out["N3"], mode, n_boot)}
    for name, text in md.items():
        (outdir / name).write_text(text)
        written.append(name)
    v1, v2, v3 = out["N1"]["verdicts"][PRIMARY], out["N2"]["verdict"], out["N3"]["verdict"]
    L = _header("Ladder track (N1, N2, N3): results against the amendment's rules", mode)
    L += ["| Analysis | Result | Deciding numbers (95% intervals) | people |", "|---|---|---|---|",
          f"| N1 Dates in place of features | **{v1['verdict']}** | accuracy (a) minus (b): "
          f"{_iv(v1['ab'][2], v1['ab'][0], v1['ab'][1])}; (a) minus (c): {_iv(v1['ac'][2], v1['ac'][0], v1['ac'][1])} "
          f"| {v1['n_people']} |"]
    iv2 = v2["intervals"]
    cells = "; ".join(f"{k}: " + (f"{x[2]:.4f} ({x[0]:.4f} to {x[1]:.4f})" if np.isfinite(x[2]) else "not available")
                      for k, x in iv2.items())
    L += [f"| N2 What the features decode | **{v2['verdict']}** | AUC, chosen model, {cells} | {out['N2']['n_people']} |",
          f"| N3 Change samples | **{v3['verdict']}** | Feng task, change samples, accuracy of sensing minus EWM: "
          f"{_iv(v3['estimate'], v3['lo'], v3['hi'])} | {v3['n_people']} |", "",
          "Rules: see the verdict file in each subfolder. Every table row carries an interval and a count of "
          "people; rows resting on fewer than 10 people are blank.", ""]
    (outdir / "ladder_verdicts.md").write_text("\n".join(L))
    written.append("ladder_verdicts.md")
    pd.DataFrame({"key": list(run_info.keys()), "value": [str(x) for x in run_info.values()]}).to_csv(
        outdir / "run_info.csv", index=False)
    written.append("run_info.csv")
    return written


def _peak_mb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Exploratory ladder track: N1, N2, N3 of Amendment 2")
    ap.add_argument("--derived", help="folder with person_week.parquet, person_day.parquet, "
                                      "phq4_answers.parquet and calendar_terms.csv")
    ap.add_argument("--out", required=True, help="output folder (aggregate tables only)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--simulate", action="store_true", help="run the same pipeline on simulated tables")
    ap.add_argument("--sim-seed", type=int, default=0, help="with --simulate only")
    ap.add_argument("--sim-people", type=int, default=70, help="with --simulate only")
    ap.add_argument("--sim-weeks", type=int, default=235, help="with --simulate only")
    ap.add_argument("--sim-gala-min-records", type=int, default=gs.GALA_TARGETS["min_records"],
                    help="with --simulate only")
    ap.add_argument("--sim-calendar", default=None, help="with --simulate only: registrar calendar file")
    ap.add_argument("--sim-checks", action="store_true",
                    help="simulated data only: run the simulation checks of the methods file and write "
                         "<out>/simulation_checks.csv (no other output)")
    a = ap.parse_args(argv)
    if a.sim_checks:
        if a.derived or a.simulate:
            ap.error("--sim-checks takes --out and --n-boot only")
        os.makedirs(a.out, exist_ok=True)
        tab = simulation_checks(n_boot=a.n_boot, calendar=a.sim_calendar, log=lambda s_: print(s_, flush=True))
        tab.to_csv(os.path.join(a.out, "simulation_checks.csv"), index=False, float_format="%.6g")
        with open(os.path.join(a.out, "simulation_checks_info.txt"), "w") as fh:
            fh.write(f"module_sha256 {_sha256(__file__)}\nn_boot {a.n_boot}\nseed {SEED}\n"
                     f"written_utc {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        return 0
    if a.simulate == bool(a.derived):
        ap.error("give exactly one of --derived and --simulate")
    if os.path.exists(os.path.join(a.out, "run_info.csv")):
        print("ERROR: the output folder already holds a run (run_info.csv). Nothing was run or overwritten.",
              file=sys.stderr)
        return 3
    t0 = time.time()
    start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log = lambda s: print(s, flush=True)
    tmp = None
    try:
        if a.simulate:
            mode, min_rec = "simulated", a.sim_gala_min_records
            tmp = tempfile.mkdtemp(prefix="ladder_sim_")
            write_tables(simulate_tables(seed=a.sim_seed, n_people=a.sim_people, n_weeks=a.sim_weeks,
                                         calendar=a.sim_calendar, break_shift=1.0, remote_shift=0.6),
                         tmp, calendar=a.sim_calendar)
            derived = tmp
            hashes = {n: _sha256(os.path.join(derived, n))
                      for n in list(REGISTERED_SHA256) + ["calendar_terms.csv"]}
        else:
            mode, min_rec = "real", gs.GALA_TARGETS["min_records"]
            derived = a.derived
            try:
                hashes = check_hashes(derived)
            except ValueError as e:
                print("ERROR: " + str(e), file=sys.stderr)
                return 2
        tables = load_tables(derived)
        out = run_all(tables, n_boot=a.n_boot, seed=SEED, gala_min_records=min_rec, log=log)
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    import sklearn
    info = {"mode": mode, "amendment": AMENDMENT, "amendment_sha256": AMENDMENT_SHA256,
            "start_utc": start, "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": round(time.time() - t0, 1), "peak_memory_mb": round(_peak_mb(), 1),
            "module": "pnstudy.explore_ladder", "module_sha256": _sha256(__file__),
            "n_boot": a.n_boot, "seed": SEED}
    for n, h in hashes.items():
        info["input_sha256 " + n] = h + (" (simulated table)" if mode != "real" and n in REGISTERED_SHA256 else "")
    info["inputs_match_registered_hashes"] = ("yes" if mode == "real" else "not checked (simulated tables)")
    info["calendar_matches_recipe_hash"] = "yes" if hashes["calendar_terms.csv"] == CALENDAR_SHA256 else "no"
    info.update(out["calendar_check"])
    info["feng_people"], info["feng_samples"] = out["N1"]["n_users"], out["N1"]["n_samples"]
    info["gala_definition"] = out["N3"]["gala"]["definition"]
    info["gala_people"], info["gala_records"] = out["N3"]["gala"]["n_people"], out["N3"]["gala"]["n_records"]
    info["gala_min_records"] = min_rec
    info["n2_people"], info["n2_weeks"] = out["N2"]["n_people"], out["N2"]["n_weeks"]
    acc_a = out["N1"]["verdicts"][PRIMARY]["acc_a"]
    info["feng_test_predictions_filled_primary"] = "; ".join(
        f"{k}={v}" for k, v in out["N1"]["verdicts"][PRIMARY]["info"]["n_filled"].items())
    info["n1_date_columns_used_primary"] = " ".join(out["N1"]["verdicts"][PRIMARY]["info"]["date_columns_used"])
    info["n1_variant_a_accuracy_primary"] = f"{acc_a:.4f}"
    info["n1_variant_a_reproduces_registered_0.7151"] = (
        ("yes" if abs(round(acc_a, 4) - REGISTERED_SENSING_ACC) < 5e-5 else "NO") if mode == "real"
        else "not checked (simulated tables)")
    info["verdict_N1"] = out["N1"]["verdicts"][PRIMARY]["verdict"]
    info["verdict_N2"] = out["N2"]["verdict"]["verdict"]
    info["verdict_N3"] = out["N3"]["verdict"]["verdict"]
    info["python"], info["numpy"], info["pandas"] = sys.version.split()[0], np.__version__, pd.__version__
    info["scikit_learn"] = sklearn.__version__
    info["threads_env"] = os.environ.get("OMP_NUM_THREADS", "unset")
    files = write_outputs(out, a.out, info, mode=mode, n_boot=a.n_boot)
    log("written: " + ", ".join(files))
    log(f"N1: {info['verdict_N1']} | N2: {info['verdict_N2']} | N3: {info['verdict_N3']}")
    return 0


if __name__ == "__main__":   # pragma: no cover
    sys.exit(main())
