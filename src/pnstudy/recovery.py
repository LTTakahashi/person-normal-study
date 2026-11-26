"""Parameter-recovery study on SIMULATED data (no real data).

Run:  python -m pnstudy.recovery --reps 100 --workers 4 --out results/simulation

For each of the four worlds and for continuous and floored-integer scores it
simulates a study shaped like the real one (``sim.simulate_design``: 200
people in two cohorts one year apart, up to 200 weeks each, 25% of weeks
missing at random, dropout so that 60% reach the end; the integer version is
clip(round(.), 0, 12) with about 34% zeros), runs the SAME functions that the
real-data modules will call (``statespace.fit_with_nested``,
``retest.retest_bootstrap``) and compares estimates and 95% intervals with
the truth.

Pass criteria - written before the study was run
------------------------------------------------
C1  model-implied r(k), k = 1, 13, 52, 156: |mean bias| <= 0.03
C2  model-implied r(k): 95% interval covers the truth in 85-99% of replicates
C3  variance shares (fixed, slow, fast, error): |mean bias| <= 0.05 and
    coverage 85-99%
C4  half-life (worlds with a slow part): median estimate within +/-25% of
    the truth and coverage 85-99%
C5  model-free retest (all pairs at gap k, person bootstrap): |mean bias|
    <= 0.03 and coverage 85-99%
C6  telling the worlds apart: the likelihood-ratio test at the 5% level
    rejects a WRONG nested model ('no slow part' / 'no fixed part') in >= 80%
    of replicates and a TRUE one in <= 10%; and the true world has the
    highest likelihood of the four in >= 80% of replicates.

Truth used.  Continuous scores: the simulating world.  Integer/floored
scores: for r(k) (C1, C2, C5) the population retest OF THE FLOORED SCORE,
computed exactly from the latent r(k) (``sim.transformed_corr``); for shares
and half-life (C3, C4) the latent world, so that the table shows what the
floor does to them.
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import sim, statespace as ss, retest

GAPS = (1, 13, 52, 156)
DESIGN = dict(n_people=200, n_weeks=200, cohort_offset=52, p_missing=0.25, p_complete=0.60)
CRITERIA = dict(r_bias=0.03, share_bias=0.05, cover_lo=0.85, cover_hi=0.99,
                half_life_rel=0.25, reject_wrong=0.80, reject_true=0.10, classify=0.80)
COVER_TOL = 1e-3            # slack for parameters sitting on a boundary


def truth_table(world: sim.World, floor: bool) -> dict:
    tr = sim.PHQ4Transform.from_shares()
    t = dict(share_fixed=world.var_u, share_slow=world.var_a, share_fast=world.var_s,
             share_error=world.var_e, half_life=world.half_life)
    r = world.r(np.array(GAPS))
    if floor:
        r = sim.transformed_corr(r, tr)
    for k, v in zip(GAPS, r):
        t[f"r_{k}"] = float(v)
        t[f"emp_r_{k}"] = float(v)
    return t


def one_replicate(args):
    world_name, floor, rep, base_seed, n_boot = args
    W = sim.four_worlds()
    world = W[world_name]
    widx = sim.WORLD_ORDER.index(world_name)
    rng = np.random.default_rng(np.random.SeedSequence([base_seed, widx, int(floor), rep]))
    long = sim.simulate_design(world, rng, floor=floor, **DESIGN)
    out = dict(world=world_name, floor=floor, rep=rep, n_obs=len(long),
               n_people=long["uid"].nunique(),
               p_zero=float((long["value"] == 0).mean()) if floor else np.nan)
    t0 = time.time()
    res = ss.fit_with_nested(long)
    full = res["full"]
    summ = full.summary(GAPS)
    for name, row in summ.iterrows():
        out[f"{name}__est"], out[f"{name}__lo"], out[f"{name}__hi"] = row["estimate"], row["lo"], row["hi"]
    out.update(lr_slow=res["lr_slow"], p_slow=res["p_slow"], lr_trait=res["lr_trait"],
               p_trait=res["p_trait"], converged=full.converged,
               at_bound=",".join(full.at_bound), loglik=full.loglik,
               bic_best=min(res["bic"], key=res["bic"].get))
    # which of the four worlds has the highest likelihood (variances scaled
    # to the sample variance of the centred scores)
    Y = ss._centre(long, "uid", "week", "value", "mean", None)
    scale = float(np.nanvar(Y))
    filt = ss._BatchFilter(Y[np.isfinite(Y).any(axis=1)])
    PM = np.array([[w.var_u * scale, w.var_a * scale, w.var_s * scale, w.var_e * scale,
                    w.phi_a, w.phi_s] for w in (W[n] for n in sim.WORLD_ORDER)])
    ll = filt.loglik(PM).sum(axis=1)
    out["ml_world"] = sim.WORLD_ORDER[int(np.argmax(ll))]
    # model-free retest with person bootstrap
    tab = retest.retest_bootstrap(long, gaps=GAPS, n_boot=n_boot, seed=rep)
    for _, row in tab.iterrows():
        k = int(row["gap"])
        out[f"emp_r_{k}__est"], out[f"emp_r_{k}__lo"], out[f"emp_r_{k}__hi"] = (
            row["r_pearson"], row["r_pearson_lo"], row["r_pearson_hi"])
        out[f"emp_rs_{k}__est"] = row["r_spearman"]
        out[f"emp_pairs_{k}"] = row["n_pairs"]
    out["seconds"] = time.time() - t0
    return out


def summarise(reps: pd.DataFrame) -> pd.DataFrame:
    """Aggregate replicate results against the truth and the pass criteria."""
    W = sim.four_worlds()
    C = CRITERIA
    rows = []
    for (wn, floor), g in reps.groupby(["world", "floor"], sort=False):
        world = W[wn]
        truth = truth_table(world, bool(floor))
        scores = "integer 0-12 with floor" if floor else "continuous"
        n = len(g)

        def add(quantity, criterion, passed, **kw):
            rows.append(dict(world=wn, scores=scores, quantity=quantity, n_reps=n,
                             criterion=criterion, passed=passed, **kw))

        for q in (["share_fixed", "share_slow", "share_fast", "share_error", "half_life"]
                  + [f"r_{k}" for k in GAPS] + [f"emp_r_{k}" for k in GAPS]):
            tv = truth[q]
            est = g[f"{q}__est"].to_numpy(float)
            lo, hi = g[f"{q}__lo"].to_numpy(float), g[f"{q}__hi"].to_numpy(float)
            if q == "half_life" and not np.isfinite(tv):
                add(q, "not defined (no slow part in this world)", np.nan, truth=np.nan,
                    mean_est=np.nan, median_est=float(np.nanmedian(est)) if np.isfinite(est).any() else np.nan,
                    bias=np.nan, sd_est=np.nan, coverage=np.nan)
                continue
            ok = np.isfinite(est)
            cover = float(np.mean((lo[ok] - COVER_TOL <= tv) & (tv <= hi[ok] + COVER_TOL)))
            mean_est, med = float(np.mean(est[ok])), float(np.median(est[ok]))
            bias = mean_est - tv
            cov_ok = C["cover_lo"] <= cover <= C["cover_hi"]
            if q == "half_life":
                rel = med / tv - 1
                crit = f"C4: median within +/-{C['half_life_rel']:.0%} of truth; coverage 85-99%"
                passed = bool(abs(rel) <= C["half_life_rel"] and cov_ok)
            elif q.startswith("share"):
                crit = f"C3: |bias| <= {C['share_bias']}; coverage 85-99% (truth = latent world)"
                passed = bool(abs(bias) <= C["share_bias"] and cov_ok)
            elif q.startswith("emp_r"):
                crit = f"C5: |bias| <= {C['r_bias']}; bootstrap coverage 85-99%"
                passed = bool(abs(bias) <= C["r_bias"] and cov_ok)
            else:
                crit = f"C1+C2: |bias| <= {C['r_bias']}; coverage 85-99%"
                passed = bool(abs(bias) <= C["r_bias"] and cov_ok)
            add(q, crit, passed, truth=tv, mean_est=mean_est, median_est=med, bias=bias,
                sd_est=float(np.std(est[ok], ddof=1)), coverage=cover,
                bias_ok=bool(abs(bias) <= (C["share_bias"] if q.startswith("share") else C["r_bias"]))
                if q != "half_life" else bool(abs(med / tv - 1) <= C["half_life_rel"]),
                coverage_ok=bool(cov_ok))

        # C6: telling the worlds apart
        rej_slow = float((g["p_slow"] < 0.05).mean())
        rej_trait = float((g["p_trait"] < 0.05).mean())
        slow_true_null = world.var_a == 0
        trait_true_null = world.var_u == 0
        add("LR test rejects 'no slow part'",
            "C6: <= 10% when the world has no slow part, else >= 80%",
            bool(rej_slow <= C["reject_true"]) if slow_true_null else bool(rej_slow >= C["reject_wrong"]),
            truth=0.0 if slow_true_null else 1.0, mean_est=rej_slow)
        add("LR test rejects 'no fixed part'",
            "C6: <= 10% when the world has no fixed part, else >= 80%",
            bool(rej_trait <= C["reject_true"]) if trait_true_null else bool(rej_trait >= C["reject_wrong"]),
            truth=0.0 if trait_true_null else 1.0, mean_est=rej_trait)
        hit = float((g["ml_world"] == wn).mean())
        add("true world has the highest likelihood of the four", "C6: >= 80% of replicates",
            bool(hit >= C["classify"]), truth=1.0, mean_est=hit)
        add("share of replicates with a parameter on a boundary", "information only", np.nan,
            mean_est=float((g["at_bound"].fillna("") != "").mean()))
        add("share of replicates where the optimiser reported convergence", "information only",
            np.nan, mean_est=float(g["converged"].mean()))
        if floor:
            add("share of zeros in the simulated scores", "information only (target 0.34)", np.nan,
                truth=0.34, mean_est=float(g["p_zero"].mean()))
    return pd.DataFrame(rows)


def confusion(reps: pd.DataFrame) -> pd.DataFrame:
    """Counts of replicates by simulating world (rows) and the world with the
    highest likelihood (columns), for continuous and floored scores."""
    out = []
    for floor, g in reps.groupby("floor", sort=True):
        c = pd.crosstab(g["world"], g["ml_world"]).reindex(
            index=list(sim.WORLD_ORDER), columns=list(sim.WORLD_ORDER), fill_value=0)
        c.insert(0, "scores", "integer 0-12 with floor" if floor else "continuous")
        out.append(c.rename_axis("simulated_world").reset_index())
    return pd.concat(out, ignore_index=True)


def run(reps: int = 100, workers: int = 4, out: str = "results/simulation",
        base_seed: int = 20261122, n_boot: int = 2000, worlds=None, floors=(False, True)):
    worlds = list(sim.WORLD_ORDER) if worlds is None else list(worlds)
    jobs = [(w, f, r, base_seed, n_boot) for w in worlds for f in floors for r in range(reps)]
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    results = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(one_replicate, jobs, chunksize=2)):
                results.append(r)
                if (i + 1) % 40 == 0:
                    print(f"{i + 1}/{len(jobs)} replicates, {time.time() - t0:.0f} s", flush=True)
    else:
        results = [one_replicate(j) for j in jobs]
    rep_df = pd.DataFrame(results)
    rep_df.to_csv(os.path.join(out, "recovery_replicates.csv"), index=False)
    summ = summarise(rep_df)
    summ.to_csv(os.path.join(out, "recovery_summary.csv"), index=False)
    confusion(rep_df).to_csv(os.path.join(out, "recovery_confusion.csv"), index=False)
    print(f"done: {len(rep_df)} replicates in {time.time() - t0:.0f} s")
    return rep_df, summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/simulation")
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    run(a.reps, a.workers, a.out, a.seed, a.n_boot)
