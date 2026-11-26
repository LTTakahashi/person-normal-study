"""Module A (Q1), Gala et al. 2026 task, as fixed by Amendment 1.

A target is the fifth record of a five-record window (records idx >= 4 of a
kept person).  A forecast may use only the person's records up to and
including the fourth input record (idx - 1), from the person's whole history.

No-sensor predictors (Amendment 1, section 3)
---------------------------------------------
last        class of the fourth input record
ewm         exponentially weighted mean of all earlier records
            (forward.ewm_predict, record order), weight chosen on the OTHER
            users (leave-one-user-out) by squared error, then cut into a class
loo_week4   leave-one-out mean of other students' first-of-week totals in the
            ISO week of the fourth input record (eligible)
loo_target  the same in the target record's ISO week (NOT available at
            forecast time; never eligible)
id_only     the person's running modal class over all earlier records
always_normal  check against Gala's inferred ~0.60

Best no-sensor predictor: chosen separately for each user, as the eligible
predictor with the highest user-averaged accuracy over the other users (the
EWM weight in that comparison is the one chosen without the user).

Metric: per-user accuracy over all of the user's targets, averaged over
users.  Interval: 2,000-draw bootstrap resampling users.  Fold check: 200
random 89/32 user splits (weight and best predictor chosen on the 89).

Exploratory (labelled so everywhere): a reimplementation of Gala's
single-user Markov model on value, and the correlation of per-user accuracy
with the per-user SD of PHQ-4 totals.

Nothing here writes person-level data; ``main`` writes aggregate tables only.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from . import bootstrap as bs
from . import forward as fw
from . import gala_sample as gs
from . import module_a as ma

__all__ = ["LAMBDA_GRID", "ELIGIBLE", "GALA_PUBLISHED", "prepare", "per_user_mean",
           "louo_lambda", "louo_best", "markov_value", "split_spread", "run_gala",
           "gala_verdict", "combined_q1", "main"]

LAMBDA_GRID = ma.LAMBDA_GRID
ELIGIBLE = ("last", "ewm", "loo_week4", "id_only")          # tie order = this order
GALA_PUBLISHED = {
    "generic XGBoost (sensing + own last 4 PHQ-4; Table II)": 0.777,
    "single-user Markov on value (no sensing; Fig. 3)": 0.708,
    "single-user Markov on delta (no sensing; Fig. 3)": 0.682,
    "single-user PatchTST (sensing + own PHQ-4; Fig. 3)": 0.744,
    "always-Normal (inferred from similarity ElasticNet rows; Table II)": 0.596,
}
GALA_BEST = 0.777
HELD_AT = 0.757
FALSIFY_GAP = 0.03
MARKOV_VARIANTS = (("class", 4), ("class", 5), ("raw", 4), ("raw", 5))


# ------------------------------------------------------------ predictions
def _running_mode(cls: np.ndarray, codes: np.ndarray, k: int = 4) -> np.ndarray:
    """Modal class of each person's EARLIER records (ties -> lower class;
    -1 for a person's first record)."""
    out = np.full(len(cls), -1, dtype=int)
    counts = np.zeros(k, dtype=int)
    for i in range(len(cls)):
        if i == 0 or codes[i] != codes[i - 1]:
            counts[:] = 0
        else:
            out[i] = int(np.argmax(counts))
        counts[cls[i]] += 1
    return out


def prepare(rec: pd.DataFrame, answers: pd.DataFrame, cuts: Sequence[float]) -> Dict:
    """All predictions for every record of the kept people (aligned with rec,
    which must be sorted by uid and idx).  Returns arrays; the caller scores
    the target rows only."""
    rec = rec.reset_index(drop=True)
    codes = pd.factorize(rec["uid"])[0]
    tot = rec["total"].to_numpy(float)
    y = fw.to_class(tot, cuts)
    first = np.r_[True, codes[1:] != codes[:-1]]
    prev_tot = np.where(first, np.nan, np.roll(tot, 1))
    prev_date = pd.Series(pd.to_datetime(rec["date"]).to_numpy()).shift(1)
    lv = fw.ewm_predict(rec.rename(columns={"idx": "week", "total": "value"})[["uid", "week", "value"]],
                        LAMBDA_GRID).to_numpy()
    s4 = pd.DataFrame({"uid": rec["uid"].to_numpy(), "eval_day": prev_date.where(~first).to_numpy()})
    s4["eval_day"] = s4["eval_day"].fillna(pd.Timestamp("1900-01-01"))
    loo4 = ma.loo_week_predictions(s4, answers, horizon=0)["loo_target"]
    loo4 = np.where(first, np.nan, loo4)
    st = pd.DataFrame({"uid": rec["uid"].to_numpy(), "eval_day": pd.to_datetime(rec["date"]).to_numpy()})
    loot = ma.loo_week_predictions(st, answers, horizon=0)["loo_target"]
    gap = (pd.to_datetime(rec["date"]).to_numpy() - prev_date.to_numpy()) / np.timedelta64(1, "D")
    same_week = (gs._iso_monday(pd.Series(pd.to_datetime(rec["date"]))).to_numpy()
                 == gs._iso_monday(prev_date).to_numpy())
    return dict(codes=codes, uids=pd.unique(rec["uid"]), y=y, tot=tot, prev_tot=prev_tot, levels=lv,
                loo4=loo4, loo_target=loot, id_run=_running_mode(y, codes, len(cuts) + 1),
                gap=gap, same_week=same_week, target=gs.window_targets(rec), cuts=cuts)


def per_user_mean(values: np.ndarray, codes: np.ndarray, mask: np.ndarray, n_users: int) -> np.ndarray:
    """Mean of ``values`` (1-D or 2-D, rows) over each user's masked rows."""
    v = np.asarray(values, float)[mask]
    c = codes[mask]
    n = np.bincount(c, minlength=n_users).astype(float)
    if v.ndim == 1:
        return np.bincount(c, weights=v, minlength=n_users) / n
    out = np.zeros((n_users, v.shape[1]))
    np.add.at(out, c, v)
    return out / n[:, None]


def louo_lambda(sse: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    """For each user, the grid index minimising pooled squared error over the
    OTHER users (ties -> smaller weight)."""
    tot_s, tot_c = sse.sum(0), cnt.sum()
    mse = (tot_s[None, :] - sse) / (tot_c - cnt)[:, None]
    return np.argmin(mse, axis=1)


def louo_best(acc_fixed: Dict[str, np.ndarray], acc_ewm: np.ndarray, k_u: np.ndarray):
    """Per user, the eligible predictor with the highest mean accuracy over
    the other users, with the EWM weight that was chosen without the user.
    Returns (choice index per user, best accuracy per user)."""
    n = acc_ewm.shape[0]
    choice = np.zeros(n, dtype=int)
    best = np.zeros(n)
    sums = {k: v.sum() for k, v in acc_fixed.items()}
    ewm_sums = acc_ewm.sum(0)
    for u in range(n):
        means = []
        for name in ELIGIBLE:
            if name == "ewm":
                means.append((ewm_sums[k_u[u]] - acc_ewm[u, k_u[u]]) / (n - 1))
            else:
                means.append((sums[name] - acc_fixed[name][u]) / (n - 1))
        j = int(np.argmax(means))
        choice[u] = j
        name = ELIGIBLE[j]
        best[u] = acc_ewm[u, k_u[u]] if name == "ewm" else acc_fixed[name][u]
    return choice, best


def markov_value(rec: pd.DataFrame, cuts: Sequence[float], state: str = "class", k: int = 4) -> np.ndarray:
    """EXPLORATORY reimplementation of Gala's single-user Markov model on
    value: order-k chain over the person's own earlier states, updated after
    every record; forecast = most frequent next state seen after the current
    context (ties -> the previous state if tied, else the lowest); an unseen
    context (or fewer than k earlier records) forecasts the previous state.
    state='class' uses the class, 'raw' the 0-12 total (forecast then cut).
    Returns class forecasts aligned with rec (-1 for a person's first record)."""
    rec = rec.reset_index(drop=True)
    tot = rec["total"].to_numpy(float)
    s = fw.to_class(tot, cuts) if state == "class" else tot.astype(int)
    out = np.full(len(rec), -1, dtype=int)
    for _, pos in rec.groupby("uid", sort=False).indices.items():
        pos = np.sort(pos)
        seq = s[pos]
        table: Dict[tuple, Counter] = defaultdict(Counter)
        for t in range(len(seq)):
            if t >= 1:
                prev = seq[t - 1]
                pred = prev
                if t >= k:
                    ctx = tuple(seq[t - k:t])
                    c = table.get(ctx)
                    if c:
                        m = max(c.values())
                        tied = sorted(v for v, n in c.items() if n == m)
                        pred = prev if prev in tied else tied[0]
                out[pos[t]] = pred
            if t >= k:
                table[tuple(seq[t - k:t])][seq[t]] += 1
        if state == "raw":
            out[pos[1:]] = fw.to_class(out[pos[1:]].astype(float), cuts)
    return out


# ---------------------------------------------------------------- scoring
def _cls(v, cuts, fallback=0):
    c = fw.to_class(v, cuts)
    miss = c < 0
    return np.where(miss, fallback, c), miss


def _user_tables(P: Dict) -> Dict:
    t, codes, y, cuts = P["target"], P["codes"], P["y"], P["cuts"]
    n = len(P["uids"])
    preds, filled = {}, {}
    for name, v in (("last", P["prev_tot"]), ("loo_week4", P["loo4"]), ("loo_target", P["loo_target"])):
        preds[name], filled[name] = _cls(v, cuts)
    preds["id_only"], filled["id_only"] = P["id_run"], P["id_run"] < 0
    preds["always_normal"], filled["always_normal"] = np.zeros(len(y), int), np.zeros(len(y), bool)
    acc = {k: per_user_mean(preds[k] == y, codes, t, n) for k in preds}
    L = P["levels"]
    Lc = fw.to_class(L, cuts)
    acc_ewm = per_user_mean(Lc == y[:, None], codes, t, n)
    err = (L - P["tot"][:, None]) ** 2
    sse = np.zeros((n, L.shape[1]))
    np.add.at(sse, codes[t], err[t])
    cnt = np.bincount(codes[t], minlength=n).astype(float)
    nfill = {k: int(v[t].sum()) for k, v in filled.items()}
    nfill["ewm"] = int((~np.isfinite(L[t])).any(axis=1).sum())
    return dict(acc=acc, acc_ewm=acc_ewm, sse=sse, cnt=cnt, n_filled=nfill, n=n)


def split_spread(U: Dict, n_splits: int = 200, seed: int = 20261122, n_train: Optional[int] = None) -> pd.DataFrame:
    """Gala fold check: random user splits (default 89/32 for 121 users,
    scaled otherwise).  EWM weight and best predictor chosen on the training
    users; user-averaged accuracy on the test users.  Aggregate summary."""
    n = U["n"]
    n_test = int(round(32 / 121 * n)) if n_train is None else n - n_train
    rng = np.random.default_rng(seed)
    names = list(ELIGIBLE) + ["loo_target", "always_normal", "best"]
    rec = {k: [] for k in names}
    chosen = Counter()
    for _ in range(n_splits):
        perm = rng.permutation(n)
        te, tr = perm[:n_test], perm[n_test:]
        k = int(np.argmin(U["sse"][tr].sum(0) / U["cnt"][tr].sum()))
        tr_means = [U["acc_ewm"][tr, k].mean() if nm == "ewm" else U["acc"][nm][tr].mean() for nm in ELIGIBLE]
        j = int(np.argmax(tr_means))
        chosen[ELIGIBLE[j]] += 1
        for nm in names[:-1]:
            rec[nm].append(U["acc_ewm"][te, k].mean() if nm == "ewm" else U["acc"][nm][te].mean())
        rec["best"].append(rec[ELIGIBLE[j]][-1])
    rows = []
    for nm in names:
        v = np.asarray(rec[nm])
        rows.append(dict(predictor=nm, n_splits=n_splits, n_train_users=n - n_test, n_test_users=n_test,
                         mean=v.mean(), sd=v.std(ddof=1), q025=np.quantile(v, 0.025), q975=np.quantile(v, 0.975),
                         min=v.min(), max=v.max(),
                         times_chosen_best=(chosen.get(nm, 0) if nm in ELIGIBLE else None)))
    return pd.DataFrame(rows)


def gala_verdict(best: float, lo: float, hi: float) -> Dict:
    """Amendment 1, section 4 (Gala task)."""
    diff = GALA_BEST - best
    d_lo, d_hi = GALA_BEST - hi, GALA_BEST - lo
    excl0 = d_lo > 0 or d_hi < 0
    if best >= HELD_AT - 1e-12:
        v = "held"
    elif diff > FALSIFY_GAP and excl0:
        v = "failed"
    else:
        v = "undetermined"
    return dict(verdict=v, diff=diff, diff_lo=d_lo, diff_hi=d_hi, interval_excludes_zero=bool(excl0))


def combined_q1(feng: str, gala: str) -> str:
    """Amendment 1, section 4 (Q1 as a whole): held on both -> held; the
    falsifier met on either -> failed; otherwise undetermined."""
    if "failed" in (feng, gala):
        return "failed"
    if feng == "held" and gala == "held":
        return "held"
    return "undetermined"


def run_gala(rec: pd.DataFrame, answers: pd.DataFrame, cuts: Sequence[float], n_boot: int = bs.N_BOOT,
             seed: int = 20261122, n_splits: int = 200, exploratory: bool = True) -> Dict:
    """The registered Gala-task exam for one cut-point set (aggregate output)."""
    rec = rec.sort_values(["uid", "idx"], kind="stable").reset_index(drop=True)
    P = prepare(rec, answers, cuts)
    U = _user_tables(P)
    n = U["n"]
    k_u = louo_lambda(U["sse"], U["cnt"])
    choice, best = louo_best(U["acc"], U["acc_ewm"], k_u)
    per = pd.DataFrame({"uid": np.arange(n)})              # integer ids only; never written
    for nm in ("last", "loo_week4", "loo_target", "id_only", "always_normal"):
        per[nm] = U["acc"][nm]
    per["ewm"] = U["acc_ewm"][np.arange(n), k_u]
    per["best"] = best
    # per-user SD (ddof=1) of the PHQ-4 total over all of the user's records
    per["phq4_sd"] = pd.Series(P["tot"]).groupby(P["codes"]).std(ddof=1).reindex(range(n)).to_numpy()
    names = ["best", "last", "ewm", "loo_week4", "id_only", "loo_target", "always_normal"]
    if exploratory:
        for st, k in MARKOV_VARIANTS:
            mk = markov_value(rec, cuts, st, k)
            per[f"markov_{st}_k{k}"] = per_user_mean(mk == P["y"], P["codes"], P["target"], n)
            names.append(f"markov_{st}_k{k}")

    def stat(d):
        out = {nm: float(d[nm].mean()) for nm in names}
        if exploratory:
            for nm in ("markov_class_k4", "best", "last"):
                out[f"corr_sd|{nm}"] = float(np.corrcoef(d[nm], d["phq4_sd"])[0, 1])
        return out
    boot = bs.person_bootstrap(per, stat, n_boot=n_boot, seed=seed)
    t = P["target"]
    out = dict(boot=boot, n_users=n, n_samples=int(t.sum()), lambda_values=LAMBDA_GRID[k_u],
               choice_counts=Counter(ELIGIBLE[j] for j in choice), n_filled=U["n_filled"],
               share_gap_gt7=float(np.mean(P["gap"][t] > 7)), share_same_week=float(np.mean(P["same_week"][t])),
               min_user_acc={nm: float(per[nm].min()) for nm in names},
               max_user_acc={nm: float(per[nm].max()) for nm in names},
               spread=split_spread(U, n_splits=n_splits, seed=seed))
    b = boot.loc["best"]
    out["verdict"] = gala_verdict(float(b.estimate), float(b.lo), float(b.hi))
    return out


# --------------------------------------------------------------------- CLI
def _load(root: str):
    import os
    d = os.path.join(root, "data", "derived")
    answers = pd.read_parquet(os.path.join(d, "phq4_answers.parquet"), columns=["uid", "date", "phq4_total"])
    person_day = pd.read_parquet(os.path.join(d, "person_day.parquet"), columns=["uid", "day", "unlock_duration_ep_0"])
    pw = pd.read_parquet(os.path.join(d, "person_week.parquet"), columns=["uid", "date_first_answer", "phq4_total_first"])
    return answers, person_day, pw


def _check_d_against_person_week(answers, person_day, pw) -> Dict:
    """Structural cross-check: definition (d) built from the answers equals the
    first-of-week answers stored in person_week (counts and totals)."""
    d = gs.make_records(answers, person_day, "d")
    p = pw.dropna(subset=["date_first_answer"])
    p = pd.DataFrame({"uid": p["uid"].to_numpy(), "date": pd.to_datetime(p["date_first_answer"]).dt.normalize().to_numpy(),
                      "total": p["phq4_total_first"].astype(float).to_numpy()}).sort_values(["uid", "date"]).reset_index(drop=True)
    same = len(d) == len(p) and (d[["date", "total"]].to_numpy() == p[["date", "total"]].to_numpy()).all() \
        and (d["uid"].to_numpy() == p["uid"].to_numpy()).all()
    return dict(records_from_answers=len(d), records_in_person_week=len(p), identical=bool(same))


def structural(answers, person_day, pw) -> Dict:
    """Stage 1: counts only, no score."""
    counts = gs.definition_counts(answers, person_day)
    chosen, why = gs.select_definition(counts)
    return dict(counts=counts, chosen=chosen, why=why, d_check=_check_d_against_person_week(answers, person_day, pw))


def main(argv=None) -> None:   # pragma: no cover - thin CLI, exercised by the tests through its parts
    import argparse
    import json
    import os
    ap = argparse.ArgumentParser(description="Module A, Gala task (Amendment 1)")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=["structural", "full"], required=True)
    ap.add_argument("--n-boot", type=int, default=bs.N_BOOT)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    answers, person_day, pw = _load(a.root)
    S = structural(answers, person_day, pw)
    S["counts"].to_csv(os.path.join(a.out, "record_definition_counts.csv"), index=False, float_format="%.4f")
    with open(os.path.join(a.out, "structural_choice.txt"), "w") as f:
        f.write(f"chosen={S['chosen']}\nreason={S['why']}\nd_check={json.dumps(S['d_check'])}\n")
    if a.stage == "structural":
        return
    write_full(answers, person_day, S, a.out, n_boot=a.n_boot)


def write_full(answers, person_day, S: Dict, outdir: str, n_boot: int = bs.N_BOOT, n_splits: int = 200) -> Dict:
    """Stage 2: the registered run on the chosen definition; aggregate files."""
    import os
    rec = gs.keep_people(gs.make_records(answers, person_day, S["chosen"]))
    counts = S["counts"].set_index("definition").loc[S["chosen"]]
    match_rows, results, exam_rows, spread_rows = [], {}, [], []
    matched = gs.match_status(int(counts.people_ge160), float(counts["share0_primary_0-2"]))
    for cs, cuts in gs.CUTSETS.items():
        sh = gs.class_shares(rec["total"], cuts)
        for q, tgt, val in [("people_ge160", 121, int(rec.uid.nunique())), ("records_kept", None, len(rec)),
                            ("samples", None, int(gs.window_targets(rec).sum())),
                            ("min_records_per_person", 160, int(rec.groupby("uid").size().min()))] + \
                           [(f"share{j}", gs.GALA_TARGETS["shares"][j], float(sh[j])) for j in range(4)]:
            match_rows.append(dict(definition=S["chosen"], cutset=cs, quantity=q, gala_target=tgt,
                                   target_status=("printed (Gala Sec. II-C1 / III-B1)" if tgt is not None else "not printed"),
                                   rebuild=val, difference=(None if tgt is None else val - tgt)))
        match_rows.append(dict(definition=S["chosen"], cutset=cs,
                               quantity="REGISTERED MATCH (118-124 people AND 0-2 lowest share within 1 pp of 62.87%)",
                               gala_target=None, target_status="Amendment 1, 2.4",
                               rebuild=("matched" if matched else "not matched -> APPROXIMATE"), difference=None))
        r = run_gala(rec, answers, cuts, n_boot=n_boot, n_splits=n_splits)
        results[cs] = r
        role = {"best": "registered: best no-sensor (chosen per user, leave-one-user-out)",
                "last": "registered, eligible", "ewm": "registered, eligible", "loo_week4": "registered, eligible",
                "id_only": "registered, eligible",
                "loo_target": "registered beside; NOT available at forecast time; never eligible",
                "always_normal": "registered check (Gala inferred ~0.60)"}
        for nm, row in r["boot"].iterrows():
            is_corr = nm.startswith("corr_sd|")
            exam_rows.append(dict(cutset=cs, quantity=("correlation of per-user accuracy with per-user PHQ-4 SD: " + nm.split("|")[1]) if is_corr
                                  else f"user-averaged accuracy: {nm}",
                                  estimate=row.estimate, lo=row.lo, hi=row.hi, n_people=int(row.n_people),
                                  n_samples=r["n_samples"], n_boot=n_boot,
                                  min_user=(None if is_corr else r["min_user_acc"].get(nm)),
                                  max_user=(None if is_corr else r["max_user_acc"].get(nm)),
                                  n_filled=(None if is_corr else r["n_filled"].get(nm)),
                                  role=("EXPLORATORY" if (is_corr or nm.startswith("markov")) else role.get(nm, "")),
                                  sample_status="matched" if matched else "APPROXIMATE"))
        v = r["verdict"]
        exam_rows.append(dict(cutset=cs, quantity="DIFFERENCE Gala best 0.777 minus best no-sensor", estimate=v["diff"],
                              lo=v["diff_lo"], hi=v["diff_hi"], n_people=r["n_users"], n_samples=r["n_samples"],
                              n_boot=n_boot, role="registered verdict quantity (published score fixed)",
                              sample_status="matched" if matched else "APPROXIMATE"))
        sp = r["spread"].assign(cutset=cs)
        spread_rows.append(sp)
    exam = pd.DataFrame(exam_rows)
    exam.to_csv(os.path.join(outdir, "label_exam_gala.csv"), index=False, float_format="%.4f")
    pd.DataFrame(match_rows).to_csv(os.path.join(outdir, "sample_match.csv"), index=False)
    pd.concat(spread_rows, ignore_index=True).to_csv(os.path.join(outdir, "split_spread.csv"), index=False, float_format="%.4f")
    meta = []
    for cs, r in results.items():
        lam = r["lambda_values"]
        meta.append(dict(cutset=cs, verdict=r["verdict"]["verdict"], n_users=r["n_users"], n_samples=r["n_samples"],
                         share_gap_gt7=r["share_gap_gt7"], share_target_same_iso_week_as_4th=r["share_same_week"],
                         lambda_min=lam.min(), lambda_median=float(np.median(lam)), lambda_max=lam.max(),
                         best_choice_counts="; ".join(f"{k}={v}" for k, v in sorted(r["choice_counts"].items())),
                         matched=matched, definition=S["chosen"], definition_reason=S["why"]))
    pd.DataFrame(meta).to_csv(os.path.join(outdir, "run_meta.csv"), index=False, float_format="%.4f")
    return dict(results=results, matched=matched)


if __name__ == "__main__":   # pragma: no cover
    main()
