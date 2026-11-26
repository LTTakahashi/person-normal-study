# Module A (Q1) methods: the label exam on the Feng et al. (2026) task

Author of this run: Module A track, Phase 3, 22 Nov 2026. Contract: pre-registration sections 3-9 (https://osf.io/r346m, registered 2026-11-22 21:32 UTC), approved definitions A1-A5 and B7.
Scope: Feng et al. 2026 (arXiv 2601.03603v2) only. The Gala et al. task is deferred by A1 and was not built.

## Timeline

| Time (UTC) | Event |
|---|---|
| 21:32 | Pre-registration public. |
| between 21:32 and 21:54 (not separately logged) | Structural search for Feng's sample rule on the real data: counts of users, samples, min/max per user and lowest-class share only. No score of any kind was computed. |
| before 21:54 (not separately logged) | Code written and tested on simulated data (pnstudy.sim / feng_sample.simulate_inputs). |
| 21:54:43 | Code frozen: feng_sample.py `af4458d5...`, module_a.py `9670a4d0...`, sensing_models.py `359faa32...`; forward.py and bootstrap.py unchanged (registered hashes `095e2930...`, `ae71325c...`). Full suite 113 passed. |
| 21:55 | One real run: `module_a.run_all(answers, person_day, n_boot=2000, seed=20261122)`, 54 s, peak 0.39 GiB. Not repeated. |
| after | Tables written; figure drawn from label_exam.csv; this document. Presentation edits only (labels, merged rows); no setting changed. |

## Inputs

`data/derived/phq4_answers.parquet` (uid, date, phq4_total: every answer, total recomputed from items, B3) and `data/derived/person_day.parquet` (uid, day, quality_loc, the six features), read directly from the project folder and kept in memory. No person-level file was written to the workspace or the artifact store. The archive and `Raw Sensing/` were not opened.

## Decisions, each made before the real run

| ID | Decision | Reason | Basis |
|---|---|---|---|
| M1 | **Sample rule.** A sample is a PHQ-4 answer (uid, eval_day) whose 14-day window eval_day-13 .. eval_day has a person_day row with at least 8 hours of location data (`quality_loc >= 8`) on all 14 days. No per-user filter. Every answer can be a sample, several per week (Feng's code keys samples by (uid, eval_day)). | Feng's sample script is not public. Requiring a complete window reproduces the printed maximum of 432 samples per user exactly. Feng's 35 I-HOPE features are mostly place-based, so a location-coverage condition is plausible. Among rules without a user filter, this one is closest to 24,778 samples. | Structural counts only (table below) |
| M2 | **Split rounding.** Per user, chronological by eval_day: train = floor(0.7 n), validation = floor(0.1 n), test = rest. | The derived test set (5,171 = 20.87%) is larger than 20%. This rounding gives 5,156 test samples; the cumulative rule (forward.chronological_split) gives 5,042. | Structural counts |
| M3 | **Cut-points.** Primary 0-2/3-5/6-8/9-12 (`forward.PHQ4_CUTS['kroenke']`), beside it 0-3/4-6/7-9/10-12 (`PHQ4_CUTS['published']`), as B7. | Registered. The rebuild also settles which rule Feng used: lowest-class share 0.6327 with 0-2 against 0.7229 with 0-3 (target 0.6246). | B7 |
| M4 | **Forecast time** = eval_day - 7 days. Predictors use answers dated on or before it, from all 218 people's answers in any period, including answers that are not samples. | Registered in the task (end of the 7-day input window). | Task text |
| M5 | **Last answer and EWM use every answer**, not only the first of each week. | Feng's sample unit is the answer. B2 (first of week) is a table rule for the weekly modules. | Design |
| M6 | **EWM weight.** Grid 0.05-1.00 by 0.05 (forward.choose_lambda's grid). The weight minimises the mean squared error between the EWM level at the forecast time (built with forward.ewm_predict) and the target total, over the fitting samples. | choose_lambda scores the next answer, whatever its gap. Here the task horizon is 7+ days, so the same criterion is applied at that horizon. Tested on simulated worlds: a fixed baseline gives a smaller weight than a drifting one. | Simulation |
| M7 | **Everyone else that week (forward version).** Leave-one-out mean of the other students' first-of-week totals (B2) in the last complete ISO week (Mon-Sun) ending on or before the forecast day; all 218 students with answers. Target-week version: the ISO week holding eval_day, labelled not available at forecast time and never eligible. | An ISO week is fully observed only once it has ended. Using all students mirrors "everyone else", not only sample members. | Design |
| M8 | **ID-only** = the person's modal class over the fitting samples' labels (forward.id_only, ties to the lower class). | Registered. As in Feng's with-ID models, a test sample's forecast time can fall before the last fitting label (several answers per week), so ID-only can see labels up to 7 days after the forecast time. Kept to mirror Feng's design. | Registered, noted |
| M9 | **Refit.** Validation step: fit on train, score on validation; choose the best of {last, ewm, loo_prev, id_only} by validation accuracy (ties by macro-F1). Test step: refit (EWM weight, ID-only mode, sensing model and person baselines) on train + validation, then score on test. | Feng's released code refits on the first 80% (benchmark_specs). | Task text |
| M10 | **Missing predictions** take the pooled fitting-part modal class; the number filled is reported. | So that every predictor is scored on the same rows. In the real run, 0 predictions were filled for every predictor. | Design |
| M11 | **Metrics.** Accuracy and macro-F1 pooled over test samples. Macro-F1 averages over all four labels, so an absent class counts 0, which reproduces Feng's always-Normal 0.1779 (unit-tested). | Feng's evaluation code. | benchmark_specs |
| M12 | **Intervals.** pnstudy.bootstrap.person_bootstrap, 2,000 draws, percentile 95%, seed 20261122. Paired sensing comparison: bootstrap.paired_difference (same draws for both predictors). Published scores are fixed (A4). | Registered (B17, A4). | Registered |
| M13 | **Reference sensing models (A5).** Inputs: the six features (section 4.3) averaged over the 7-day input window (eval_day-13 .. eval_day-7), with a feature missing unless at least 4 days in the window have it (B12). Distance: days above 40,075 km missing, log(1 + m) (B13). Each feature is entered as a deviation from the person's mean over the fitting samples, plus the EWM level at the forecast time. L2 logistic regression (C = 1, lbfgs, max_iter 2000; inputs standardised, missing set to 0 with six missing indicators) and HistGradientBoostingClassifier (100 iterations, rate 0.1, early stopping off, random_state 0). Fitted on train, the better on validation accuracy is kept (ties to the logistic model), refitted on train + validation, scored on test. No tuning. | A5. Training and test use the same 7-day input (forward-only); Feng trained on 14 days. Early stopping is off because it would hold out a random, non-chronological slice. | Registered + design |
| M14 | **Robustness runs.** (i) The 0-3 cut-point set (B7), with the full exam re-run. (ii) Distance as the weekly median (B13), sensing model only. | Section 8 lists both. The other section 8 runs (completers, cohorts, pre-2020 gaps, leavers) are written for the retest curves and are not defined for Module A. | Section 8 |
| M15 | **Verdict** per section 7 (module_a.q1_verdict). The ratio part uses the median point estimate over Feng's nine reconcilable models (Decision Tree excluded), with our ID-only macro-F1 and Feng's with-ID and implied without-ID macro-F1. The interval of the median comes from the bootstrap draws of our ID-only macro-F1. | Registered. | Section 7 |

## Structural candidates for M1 (real data, counts only; primary cut-points unless stated)

A grid of 1,512 rules was counted first. It covered the day condition (any row; location quality > 0; non-missing distance, visits or max-distance; activity quality > 0), the window ending at d or d-1, 1-14 required days and a per-user minimum of 0-61. Location-quality thresholds of 1-12 hours were counted next. The rows below are the ones that decided the choice.

| rule | users | samples | min_per_user | max_per_user | lowest_share | share_0-3 | test_samples | test_lowest_share |
|---|---|---|---|---|---|---|---|---|
| any_row; window d-13..d+0; >= 0 days; user_min 0; split separate | 218 | 35348 | 1 | 441 | 0.6236 | 0.7154 | 7273 | 0.5402 |
| any_row; window d-13..d+0; >= 14 days; user_min 0; split separate | 216 | 32607 | 5 | 432 | 0.6213 | 0.7133 | 6716 | 0.5409 |
| quality_loc>=1; window d-13..d+0; >= 14 days; user_min 0; split separate | 213 | 26566 | 5 | 432 | 0.6291 | 0.7197 | 5506 | 0.5449 |
| quality_loc>=6; window d-13..d+0; >= 14 days; user_min 0; split separate | 213 | 25358 | 5 | 432 | 0.631 | 0.7208 | 5253 | 0.5464 |
| quality_loc>=8; window d-13..d+0; >= 14 days; user_min 0; split separate | 213 | 24824 | 5 | 432 | 0.6327 | 0.7229 | 5156 | 0.5456 |
| quality_loc>=8; window d-14..d-1; >= 14 days; user_min 0; split separate | 213 | 24661 | 5 | 432 | 0.6326 | 0.7228 | 5126 | 0.5458 |
| quality_loc>=1; window d-13..d+0; >= 14 days; user_min 61; split separate | 165 | 24876 | 61 | 432 | 0.6302 | 0.7208 | 5126 | 0.5417 |
| any_row; window d-13..d+0; >= 14 days; user_min 61; split separate | 183 | 31566 | 61 | 432 | 0.6243 | 0.7162 | 6479 | 0.5424 |
| quality_loc>=8; window d-13..d+0; >= 14 days; user_min 0; split cumulative | 213 | 24824 | 5 | 432 | 0.6327 | 0.7229 | 5042 | 0.545 |

Findings that fixed the choice:
- No rule reaches both 215 users and a minimum of 61 per user. Only 186 people have 61 or more answers of any kind, so Feng's Table 1 minimum (like its printed average of 206) cannot be reproduced from one sample per answer.
- Every rule that met the registered match criterion through a per-user minimum kept 195 people or fewer, so a per-user filter was ruled out.
- A complete 14-day window reproduces the maximum of 432 exactly. The location-quality condition brings the total from 32,607 down to the 24,778 region with 213 users.
- Thresholds of 6 or 8 hours, with the window ending at d or d-1, all fall within 2% of 24,778. The chosen rule (8 h, window ending at d) is closest to 24,778 (+0.19%) and has the test-split size closest to the derived 5,171 (5,156).

## Code

`src/pnstudy/feng_sample.py` (sample builder, split, structural summaries, simulator of inputs), `src/pnstudy/module_a.py` (predictors, exam, ID-gain ratio, verdict, `run_all`, CLI `python -m pnstudy.module_a --root <root> --out <dir>`; `--simulate` for a dry run), `src/pnstudy/sensing_models.py` (A5 models, reusable by Module F).
Tests: `tests/test_feng_sample.py`, `tests/test_module_a.py`, `tests/test_sensing_models.py`. They cover windows and splits against brute force, forward-only behaviour (changing answers after the forecast time does not move last/EWM/everyone-else-previous-week), the EWM recursion, the ISO-week logic on a toy calendar, the verdict rule boundaries, the ID-gain ratio by hand, Feng's implied scores, the always-Normal identity, a planted sensing signal being found, no gain without a link, and aggregate-only outputs.

One test was corrected before the real run. The first planted-signal test put the feature link on the latent level inside the input window, and that information overlaps the EWM baseline, so sensing could not beat it. The simulator gained a `feature_lead_days` option, and the test now plants a signal near the target day. This changed a test, not the analysis code path.

Cite: Nepal et al. 2024, doi 10.1145/3643501; Feng et al. 2026, arXiv 2601.03603v2.


## Gala et al. 2026 task (added 2026-11-26)

Contract: Amendment 1 (`amendment_01_gala.md`, SHA-256 `1004f21f1b776bb6c8fc8c0f9e39ec6e3f70cfa87ab61cfed247c4c32b19651e`, 5,859 bytes, written 2026-11-22 21:53 UTC). It is filed as OSF registration **https://osf.io/92kws**, date_registered **2026-11-26T18:31:45Z**; the lead verified it as public and identical to the hashed copy.

### Timeline (UTC)

| Time | Event |
|---|---|
| 2026-11-22 21:53 | Amendment written; no Gala sample existed. |
| 2026-11-26, before 18:39 | `gala_sample.py`, `module_a_gala.py` and their tests written; 15 tests pass on simulated data; full-size simulated dry run (125 people, 2,000 draws, 200 splits): 10 s, 0.23 GiB. |
| 2026-11-26T18:39:00Z | Structural pass on the real data (bash script, counts only, no score): `record_definition_counts.csv`. |
| 2026-11-26T18:39:40Z | Code frozen: `gala_sample.py` a4130abf167c71453d21d27aa105f12b1ee74b0e523869d366f14cf915166374, `module_a_gala.py` c6335e0e2e1fe6f55a0429455cfc269f186de36ab963f661d2f04819113f8b31, `test_gala_sample.py` b9f85caf..., `test_module_a_gala.py` 36364bf8...; saved to the folder. forward.py, bootstrap.py, module_a.py unchanged. |
| **2026-11-26T18:39:54Z - 18:40:04Z** | **Single real-data run**, `python -m pnstudy.module_a_gala --stage full`, from the folder's `src/` (hashes re-checked first), after the registration time 18:31:45Z. 9.6 s, peak 0.19 GiB. Not repeated. |
| after | q1_gala_verdict.md and the figure written from the aggregate CSVs. |

Leak mitigation: every real-data computation ran in a bash-launched script reading the folder by absolute path. The script wrote only aggregate CSV/TXT to the workspace. No person-level data was loaded in the python kernel.

### Decisions, all fixed before the real run

| ID | Decision | Reason |
|---|---|---|
| G1 | Records (a)-(d) as Amendment 1, 2.1. (b): inner join of answers and person_day on person and calendar day. (c): (b) minus days with `unlock_duration_ep_0` > 60,000 s (1,000 min; the column is in seconds), then minus people whose total or unlock value has a single distinct value over their remaining records. (d): first answer of each ISO week, cross-checked as identical to person_week's first-of-week answers (24,405 records). | Amendment text; units from the table recipe. |
| G2 | Selection (2.2) implemented as `gala_sample.select_definition`: exact 121; else closest; ties by the sum of absolute differences between record class shares (0-2 cut-points, B7 primary) and 62.87/26.03/7.24/3.87. | The amendment does not name the cut-points for the tie; the primary set is used, as in its match rule. |
| G3 | B20 (weeks after commencement) not applied, as for Feng. | Gala and Feng used all records. |
| G4 | EWM: forward.ewm_predict over the person's records in order (one step per record). Weight grid 0.05-1.00. For each user, the weight minimises pooled squared error of the one-step EWM level against the target total over the OTHER users' targets. | Same criterion as the Feng half (M6) and forward.choose_lambda. |
| G5 | Everyone else: leave-one-out mean of the other students' first-of-week totals (B2), all students with answers (218), in the ISO week of the 4th input record. That is the amendment's text, so it can include other students' answers given after the 4th input record within that week. Target-week version beside it. A week with nobody else -> Normal (0 filled in the real run). | Amendment 1, 3.3; first-of-week and all students as in Feng M7. |
| G6 | ID-only: running modal class over all earlier records; ties -> lower class. | Amendment 1, 3.4; tie rule as forward.id_only. |
| G7 | Best no-sensor per user: the eligible predictor (last, EWM, everyone-else week-of-4th, ID-only; ties in that order) with the highest mean per-user accuracy over the other users. For EWM, that comparison uses the weight chosen without the user, so no step uses the user's own data. | Amendment 1, section 3. |
| G8 | Metric: per-user accuracy over all of the user's targets (n - 4), averaged over users. Interval: bootstrap.person_bootstrap over users, 2,000 draws, seed 20261122, with per-user choices fixed. | Amendment; B17. |
| G9 | Fold check: 200 random splits, seed 20261122, 32 test / 89 training users. Weight and best predictor chosen on the 89, user-averaged accuracy on the 32; summary of the 200 values. | Amendment 1, section 3. |
| G10 | EXPLORATORY Markov on value: order-k chain over the person's own earlier states, updated after each record. Forecast = most frequent next state after the current context (ties -> previous state if tied, else lowest). Unseen context or fewer than k earlier records -> previous state. Four variants (class or raw 0-12 state; k = 4 or 5), all reported, none chosen. | Gala Sec. II-A1 leaves state, k and tie rule open. |
| G11 | EXPLORATORY: Pearson correlation over users of per-user accuracy with the per-user SD (ddof 1) of PHQ-4 totals over all their records. Reported for Markov (class, k = 4), the best no-sensor predictor and last answer; bootstrap interval over users. | Gala Table I does not say raw or class; raw totals used. |

### Structural result (real data, counts only)

Definitions (a), (b) and (c) each keep exactly 121 people, the same 121. Their kept records number 26,926, 26,876 and 26,867. Distances from Gala's shares (0-2): 0.00111, 0.00106 and 0.00114, so (b) is chosen by the tie rule; it is also closest at the printed two-decimal precision. (d) keeps 40 people. (b) is the I-HOPE data point (35,289 records before the 160-record rule).
Rebuild under (b): 121 people, 26,392 samples, 0-2 shares 62.91/25.98/7.23/3.87% -> **matched** (2.4). 0-3 lowest share 71.79%.

Code: `src/pnstudy/gala_sample.py`, `src/pnstudy/module_a_gala.py` (CLI `python -m pnstudy.module_a_gala --root <root> --out <dir> --stage structural|full`); tests `tests/test_gala_sample.py`, `tests/test_module_a_gala.py` (15 tests, simulated data only).
