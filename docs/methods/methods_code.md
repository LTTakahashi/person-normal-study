# Methods code (`pnstudy`): what it does, what was assumed, how it was tested

Written 2026-11-22 for the project *Does a personal baseline expire?* (four-year audit of the
College Experience Study). Everything in this document was built and tested on **simulated data only**. The dataset
and `archive.zip` were not opened by this track. No retest correlation, variance share, association or model score
has been computed on real data.

Test status: `python -m pytest tests -q` from a clean process gave **82 passed in 34.13s** in the build workspace,
and **82 passed in 33.41s** when the copy saved in the project folder was run with `src` put on the path.

Note on running the tests in the project folder: `tests/conftest.py` (five lines that put `src` on the import path)
could not be saved into the folder, because the sandbox does not write files that programs run by themselves. It is
kept as an artifact. Without it, run the tests with `src` on the path: `PYTHONPATH=src python -m pytest tests -q`.

## 1. What is in the package

Import with `sys.path.insert(0, '<project>/src')`. Every function takes a long person-week DataFrame with one row
per answered person-week and the columns `uid`, `week` (integer week index on a shared calendar) and `value`
(column names can be changed by argument). Only numpy, pandas, scipy and scikit-learn (tests only) are used.

| module | main functions | what it computes | used by |
|---|---|---|---|
| `sim.py` | `four_worlds`, `simulate_panel`, `simulate_design`, `PHQ4Transform`, `transformed_corr` | the measurement model in four worlds; a study shaped like the real one; integer 0-12 scores with a floor; the exact retest of the floored score | tests, recovery |
| `retest.py` | `retest_by_gap`, `retest_bootstrap` | retest correlation at each gap from all pairs of a person's answers exactly k weeks apart; Pearson and Spearman; pairs and people counted; pairs restricted to a week range; person-level bootstrap | B, C |
| `statespace.py` | `fit_statespace`, `fit_with_nested`, `SSFit.summary`, `implied_r`, `memory_weights`, `rw_noise_lambda`, `fit_bootstrap` | maximum-likelihood fit of stable + slow + fast + error that skips missing weeks; variance shares, phi's, half-life, r(k), intervals; nested-model tests; memory weights; lambda* | B, C |
| `decompose.py` | `three_level`, `remove_shared_calendar` | person / term / week shares and level correlations whose weighted sum equals the total correlation; leave-one-out removal of the cohort-week mean | C, D |
| `rci.py` | `rci`, `reliable_change`, `reliable_change_rate`, `two_sd_alarm`, `alarm_summary` | reliable change index; two-SD alarm against the previous-term mean; aggregate alarm rates | E |
| `bootstrap.py` | `person_bootstrap`, `paired_difference`, `percentile_interval` | resampling of people (never weeks), 2,000 draws by default, percentile intervals, paired difference between two predictors | all |
| `forward.py` | `chronological_split`, `thin`, `carry_forward`, `predict_last`, `ewm_predict`, `choose_lambda`, `loo_week_mean`, `id_only`, `to_class`, `score`, `score_table` | forward-only splits, thinning, carried-forward baselines with their age, the four no-sensor predictors, accuracy / balanced accuracy / macro-F1 | A, F |
| `similarity.py` | `self_similarity_rate` | per gap, the rate of people nearer to their own older feature profile than to the median classmate's current one; rates and counts only | C |
| `pdf_check.py` | `build_table`, `main` | reproduces the plan's simulated numbers | this document |
| `recovery.py` | `run`, `one_replicate`, `summarise`, `confusion` | the parameter-recovery study | this document |

## 2. The simulator and the check against the plan's table

Model (plan pages 10-11): y_it = mu_t + u_i + a_it + s_it + e_it, with a slow AR(1) part a (phi_a), a fast AR(1) part
s (phi_s), a stable trait u and error e. r(k) = (var_u + var_a phi_a^k + var_s phi_s^k) / total; half-life =
ln 0.5 / ln phi_a.

The original `stage0_shelf_life.py` was not available. The rebuild takes the plan's printed shares and half-lives,
20% error, and solves the fast phi so that r(1) = 0.72 exactly. The 15-week retest is then not tuned further.

| world | fixed | slow | fast | error | phi_slow | phi_fast | half_life_weeks | r_1 | r_15 | r_52 | r_156 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fixed baseline | 0.530 | 0.000 | 0.270 | 0.200 | 0.000 | 0.704 |  | 0.720 | 0.531 | 0.530 | 0.530 |
| Half-year season | 0.420 | 0.160 | 0.220 | 0.200 | 0.974 | 0.655 | 26.000 | 0.720 | 0.528 | 0.460 | 0.422 |
| One-year drift | 0.320 | 0.250 | 0.230 | 0.200 | 0.987 | 0.667 | 52.000 | 0.720 | 0.525 | 0.445 | 0.351 |
| No fixed baseline | 0.000 | 0.580 | 0.220 | 0.200 | 0.994 | 0.652 | 115.000 | 0.720 | 0.530 | 0.424 | 0.227 |

### Readings chosen where the plan leaves a detail open

These were written into `pdf_check.READINGS` before the numbers were computed. Other readings are reported as
separate rows marked `alternative` in the CSV and do not count as reproduced.

1. **Worlds.** Shares as printed; fast share = 1 - 0.20 - fixed - slow; fast phi solved from r(1) = 0.72.
2. **Yes/no label.** The week's score is above the 62nd percentile of all scores (38% positive). Scores are Gaussian.
3. **Baseline and its age.** Mean of eight consecutive weekly answers; age = weeks from the last of the eight to the labelled week (1, 52, 156).
4. **Decision rule.** A predictor says yes when it is above its own 62nd percentile. Alternative: the label's cut-point on the score scale.
5. **Weight an answer over a year old deserves.** Best linear prediction of next week from the previous 156 weekly answers; share of the summed weights on answers more than 52 weeks old. Alternatives: 104 and 208 weeks of history.
6. **Past year predicts next week.** Correlation between next week's answer and its best linear prediction from the 52 previous weekly answers.
7. **Label budget without sensing.** Answers every k weeks (1, 4, 13) over the past year; best linear prediction of each week from earlier answers; balanced accuracy averaged over the 1..k weeks since the latest answer; range over worlds.
8. **Four-class task.** Gaussian score cut into four classes with shares 0.62 / 0.22 / 0.11 / 0.05. **Only the first share (about 62%) is in the plan; the other three are an assumption**, because the Gala et al. class shares are not printed in the plan. Score = accuracy; target = next week's class; ties in the modal class go to the lowest class.

### Result

**34 of 36 plan numbers are reproduced within +/-0.02** under the primary readings. Four further rows
(the one-week retest of 0.72 in each world) are true by construction and are not counted. Values in the `ours`
column are exact (closed form or one-dimensional integration) unless the Monte Carlo column is the only source.

| quantity | world | PDF | ours | ours (Monte Carlo) | abs diff | within 0.02 |
|---|---|---|---|---|---|---|
| retest at 15 weeks | Fixed baseline | 0.5300 | 0.5314 |  | 0.0014 | yes |
| retest at 15 weeks | Half-year season | 0.5300 | 0.5277 |  | 0.0023 | yes |
| retest at 15 weeks | One-year drift | 0.5300 | 0.5252 |  | 0.0048 | yes |
| retest at 15 weeks | No fixed baseline | 0.5300 | 0.5302 |  | 0.0002 | yes |
| retest at year three (highest world) | Fixed baseline | 0.5300 | 0.5300 |  | 0.0000 | yes |
| retest at year three (lowest world) | No fixed baseline | 0.2300 | 0.2265 |  | 0.0035 | yes |
| retest gap between extreme worlds at year three | all | 0.3000 | 0.3035 |  | 0.0035 | yes |
| balanced accuracy, 8-week mean, baseline 1 week old | Fixed baseline | 0.7600 | 0.7585 | 0.7613 | 0.0015 | yes |
| balanced accuracy, 8-week mean, baseline 1 year old | Fixed baseline | 0.7300 | 0.7185 | 0.7217 | 0.0115 | yes |
| balanced accuracy, 8-week mean, baseline 3 years old | Fixed baseline | 0.7200 | 0.7185 | 0.7233 | 0.0015 | yes |
| balanced accuracy, 8-week mean, baseline 1 week old | Half-year season | 0.7600 | 0.7616 | 0.7631 | 0.0016 | yes |
| balanced accuracy, 8-week mean, baseline 1 year old | Half-year season | 0.6900 | 0.6826 | 0.6865 | 0.0074 | yes |
| balanced accuracy, 8-week mean, baseline 3 years old | Half-year season | 0.6800 | 0.6671 | 0.6725 | 0.0129 | yes |
| balanced accuracy, 8-week mean, baseline 1 week old | One-year drift | 0.7600 | 0.7608 | 0.7624 | 0.0008 | yes |
| balanced accuracy, 8-week mean, baseline 1 year old | One-year drift | 0.6800 | 0.6749 | 0.6766 | 0.0051 | yes |
| balanced accuracy, 8-week mean, baseline 3 years old | One-year drift | 0.6400 | 0.6360 | 0.6387 | 0.0040 | yes |
| balanced accuracy, 8-week mean, baseline 1 week old | No fixed baseline | 0.7600 | 0.7624 | 0.7630 | 0.0024 | yes |
| balanced accuracy, 8-week mean, baseline 1 year old | No fixed baseline | 0.6600 | 0.6638 | 0.6628 | 0.0038 | yes |
| balanced accuracy, 8-week mean, baseline 3 years old | No fixed baseline | 0.5800 | 0.5840 | 0.5849 | 0.0040 | yes |
| weight an answer over a year old deserves | Fixed baseline | 0.3100 | 0.3068 |  | 0.0032 | yes |
| weight an answer over a year old deserves | Half-year season | 0.1000 | 0.0994 |  | 0.0006 | yes |
| weight an answer over a year old deserves | One-year drift | 0.0500 | 0.0531 |  | 0.0031 | yes |
| weight an answer over a year old deserves | No fixed baseline | 0.0000 | 0.0097 |  | 0.0097 | yes |
| past year of weekly answers predicts next week (r) | Fixed baseline | 0.7800 | 0.7809 |  | 0.0009 | yes |
| past year of weekly answers predicts next week (r) | Half-year season | 0.7800 | 0.7779 |  | 0.0021 | yes |
| past year of weekly answers predicts next week (r) | One-year drift | 0.7800 | 0.7770 |  | 0.0030 | yes |
| past year of weekly answers predicts next week (r) | No fixed baseline | 0.7800 | 0.7776 |  | 0.0024 | yes |
| no-sensing balanced accuracy, weekly answers (lowest world) | range | 0.7800 | 0.7809 |  | 0.0009 | yes |
| no-sensing balanced accuracy, weekly answers (highest world) | range | 0.7900 | 0.7829 |  | 0.0071 | yes |
| no-sensing balanced accuracy, monthly answers (lowest world) | range | 0.7500 | 0.7556 |  | 0.0056 | yes |
| no-sensing balanced accuracy, monthly answers (highest world) | range | 0.7700 | 0.7613 |  | 0.0087 | yes |
| no-sensing balanced accuracy, once a term answers (lowest world) | range | 0.7200 | 0.7247 |  | 0.0047 | yes |
| no-sensing balanced accuracy, once a term answers (highest world) | range | 0.7500 | 0.7355 |  | 0.0145 | yes |
| four-class accuracy, always 'normal' | all | 0.6300 | 0.6200 | 0.6205 | 0.0100 | yes |
| four-class accuracy, repeat last week's class | all | 0.6600 | 0.6370 | 0.6390 | 0.0230 | NO |
| four-class accuracy, modal class of last eight weeks | mean of worlds | 0.6800 | 0.6563 | 0.6563 | 0.0237 | NO |

**Not reproduced within +/-0.02 (2):**

| quantity | PDF | ours | abs diff |
|---|---|---|---|
| four-class accuracy, repeat last week's class | 0.6600 | 0.6370 | 0.0230 |
| four-class accuracy, modal class of last eight weeks | 0.6800 | 0.6563 | 0.0237 |

Both depend on the three assumed class shares. With shares 0.62 / 0.26 / 0.09 / 0.03 the two values are
0.655 and 0.667;
with 0.62 / 0.19 / 0.12 / 0.07 they are 0.628 and
0.646. This is a sensitivity range, not a reproduction: the
plan's 0.66 and 0.68 can be checked only with the published class shares.

Notes on the rest:

- The plan's table is itself simulated, so it carries Monte Carlo noise of about 0.01. Example: in the fixed-baseline
  world the exact value is the same at one and three years (0.7185); the plan prints 0.73 and 0.72.
- Alternative reading 4 (the label's own cut-point) changes the balanced accuracies by at most
  0.0043; all stay within 0.02.
- Alternative histories for reading 5: with 104 weeks the fixed-baseline weight is 0.230
  and with 208 weeks 0.346, against 0.31 in the plan. Only the
  156-week history matches all four worlds, so the plan's column is read as "three years of weekly history".

Figure `results/simulation/four_worlds_retest.png` shows the four model curves with one simulated study per world
(200 people, design of section 5; `retest.retest_bootstrap`, 2,000 draws; plotted points in
`results/simulation/four_worlds_retest_points.csv`).

## 3. Definitions and choices inside the library

**retest.py.** A pair is two answers by the same person exactly k weeks apart; all pairs are pooled over people.
`week_range=(a, b)` keeps pairs with both answers inside the range; `(None, c-1)` gives pairs ending before a cut-off.
Gaps can be single weeks or inclusive bins. Gaps with fewer than `min_pairs` (30) pairs return NaN with the counts.
The bootstrap draws people with replacement; a drawn person brings all pairs. Spearman intervals reuse the
full-sample ranks by default (`exact_spearman=True` re-ranks in each draw; slow).

**statespace.py.** State (u, a, s); Kalman filter per person run for everyone at once; a week without an answer takes
a prediction step only. phi_a > phi_s is imposed. The shared week level is removed first (`week_effect='mean'`, or
`'loo'`, optionally within cohort via `by`). Optimiser: L-BFGS-B with central-difference gradients from a
moment-based start plus one generic start. Intervals: draws from the asymptotic normal of the estimate on the
unconstrained scale with a person-clustered sandwich covariance, then percentiles of each derived quantity. A
variance estimated at zero is held fixed and reported in `at_bound`. `fit_with_nested` also fits "no slow part" and
"no fixed part" and reports likelihood-ratio tests (chi-square(2) reference for the slow part, 50:50 mixture of
chi-square(0) and chi-square(1) for the fixed part) and BIC. `memory_weights(params, lags)` solves the normal
equations for the best linear predictor of a future week from answers at the given lags and returns the weights, the
weight left on the population mean, and the predictive correlation. `rw_noise_lambda(q)` is the plan's lambda*.
`fit_bootstrap` refits on resampled people (one optimisation per draw; about 7 s per fit of this size, so
2,000 draws take hours).

**decompose.py.** P = person mean - grand mean; T = person-term mean - person mean; W = value - person-term mean, on
rows where both variables are present. The three parts are orthogonal over rows, so the weighted sum reproduces the
total correlation exactly (tested to 1e-12). **Finding from testing:** the descriptive level correlations are not the
latent ones. A term mean over n weeks keeps 1/n of the week-level covariance. With latent correlations
(0.80, 0.00, -0.50) and 8 terms of 10 weeks the descriptive values are (0.73, -0.11, -0.50) in closed form and in
simulation. `three_level` therefore also returns moment-corrected columns (`share_x_adj`, `share_y_adj`, `r_adj`,
unbalanced nested analysis of covariance), which recover (0.80, 0.00, -0.50) within 0.04 on average over six simulated datasets in the tests. The exact
identity holds for the descriptive columns only. Q4 compares the term-level and week-level links, so Module D
should report both sets.

**rci.py.** RCI = (y2 - y1) / (SD sqrt(2(1 - r))), reliable rise if > 1.96. The alarm compares each weekly value with
the person's immediately preceding term (mean and SD of that term's weekly values, ddof = 1, at least 4 weeks), or
with one fixed baseline term. The alarm frame is person-level and stays local; `alarm_summary` returns counts and
rates only. Tested false-alarm rate with a 10-week baseline and no change at all: 2 t_9.sf(2 / sqrt(1.1)) = 8.9% of
weeks, which is the floor any spring-2020 alarm rate must be compared with.

**bootstrap.py.** People are the unit. A person drawn twice appears twice, relabelled as two people. Percentile
intervals. `paired_difference` scores two predictors on the same resampled rows.

**forward.py.** `chronological_split`: per person, floor(c n) rows up to each cumulative fraction c (0.7 / 0.1 / 0.2
by default). `thin(mode='grid')`: prompts on a fixed schedule from the person's first answer; a prompt week without
an answer is lost. `carry_forward`: mean of the last n answers strictly before the target week, with the age of the
newest one. Predictors: (1) last answer; (2) exponentially weighted mean of past answers, level updated per answer
(optionally by weeks elapsed), weight chosen by one-step squared error on training rows only; (3) mean of everyone
else in the same week; (4) the person's modal class or mean in the training rows (pooled value for unseen people).
Class cut-points: `published` = 0-3 / 4-6 / 7-9 / 10-12 (the cut the two benchmark papers use) and `kroenke` =
0-2 / 3-5 / 6-8 / 9-12; both are available because the plan asks for both sets to be reported. Macro-F1 follows
scikit-learn (classes present in truth or prediction, or an explicit label list).

**similarity.py.** z-scored features, Euclidean distance, complete profiles only. A person-week is self-nearer when
the distance to the person's own profile g weeks earlier is below the median distance to classmates' profiles that
week. A person counts when more than half of their eligible weeks are self-nearer. Output: per gap, people counted,
people self-nearer, the two rates and the number of person-weeks. **Property found in testing:** if everyone drifts
apart like a random walk, the rate stays near 1 although every level has moved. The rate measures how distinctive a
person stays, not whether their level is stable.

## 4. Unit tests

`tests/` holds 11 test files; result: **82 passed in 34.13s**. Each module is tested
against closed-form or brute-force answers, for example: the Kalman likelihood equals the multivariate normal density
with missing weeks (relative error below 1e-10); pair counts and correlations equal a brute-force loop; the fast
bootstrap equals explicit resampling of people; lambda* equals the steady-state Kalman gain; the alarm's false-positive
rate equals its t-distribution value; scores equal scikit-learn; predictions for weeks up to a cut are unchanged when
later answers are altered. `test_integration.py` runs the Module A, B, E and F flows end to end on one simulated study.

What the tests caught while the library was written:

- One code defect: `sim.transformed_corr` returned 4.7e-5 instead of 0 at a latent correlation of 0 (error of the
  numerical integration over a step function). The covariance is now taken on one grid so the error cancels.
- Four failing assertions that were wrong expectations in the tests, each confirmed by an independent computation;
  the library code was not changed to make them pass. The decompose test expected the latent person-level
  correlation and ignored the carry-over described above (it now checks the closed form averaged over six datasets
  with tolerances of about three standard errors, and the corrected columns were added). A share tolerance in the
  same test was 1.5 sampling standard deviations wide. The similarity test used random-walk drift (it now uses a
  stationary profile, where the rate must decay to 0.5). One duplicate-row check used a row with a missing feature.

## 5. Parameter-recovery study

**Design** (`sim.simulate_design`): 200 people in two cohorts starting 52 weeks apart; up to 200 weeks each (252
calendar weeks); each week missing at random with probability 0.25; 40% of people drop out at a uniformly drawn
week, so 60% reach the end; about 24,568 answers per study. Integer version: clip(round(m + sd z), 0, 12)
with m and sd set so that 34% of scores are 0 and 71.5% are 0-3 (the plan's two marginal figures). Each replicate
runs `statespace.fit_with_nested` (week mean removed) and `retest.retest_bootstrap` (2,000 draws), the same calls
the real-data modules will make. **100 replicates per world and score type, 800 fits in all.**

**Pass criteria, written in `recovery.py` before the study was run:**

- C1: model-implied r(k) at k = 1, 13, 52, 156: |mean bias| <= 0.03.
- C2: 95% interval for r(k) covers the truth in 85-99% of replicates.
- C3: each variance share: |mean bias| <= 0.05 and coverage 85-99%.
- C4: half-life (worlds with a slow part): median within +/-25% of the truth and coverage 85-99%.
- C5: model-free retest with person bootstrap: |mean bias| <= 0.03 and coverage 85-99%.
- C6: the likelihood-ratio test at 5% rejects a wrong nested model in >= 80% of replicates and a true one in
  <= 10%; the true world has the highest likelihood of the four in >= 80%.

Truth for integer scores: for r(k) (C1, C2, C5) the exact retest of the floored score (`sim.transformed_corr`); for
shares and half-life (C3, C4) the latent world, so the table shows what the floor does.

**Result: 114 of 126 criterion rows pass** (continuous 61 of 63; integer with floor
53 of 63).

### Failures (12)

| world | scores | quantity | truth | mean estimate | bias | coverage |
|---|---|---|---|---|---|---|
| Fixed baseline | continuous | share_slow | 0.000 | 0.036 | 0.036 | 0.640 |
| Fixed baseline | integer 0-12 with floor | share_fixed | 0.530 | 0.469 | -0.061 | 0.630 |
| Fixed baseline | integer 0-12 with floor | share_slow | 0.000 | 0.044 | 0.044 | 0.580 |
| Fixed baseline | integer 0-12 with floor | share_error | 0.200 | 0.234 | 0.034 | 0.740 |
| Fixed baseline | integer 0-12 with floor | LR test rejects 'no slow part' | 0.000 | 0.110 |  |  |
| Half-year season | integer 0-12 with floor | share_fixed | 0.420 | 0.374 | -0.046 | 0.700 |
| Half-year season | integer 0-12 with floor | share_error | 0.200 | 0.240 | 0.040 | 0.280 |
| One-year drift | integer 0-12 with floor | share_error | 0.200 | 0.238 | 0.038 | 0.320 |
| No fixed baseline | continuous | share_fixed | 0.000 | 0.045 | 0.045 | 0.670 |
| No fixed baseline | integer 0-12 with floor | share_fixed | 0.000 | 0.047 | 0.047 | 0.660 |
| No fixed baseline | integer 0-12 with floor | share_slow | 0.580 | 0.490 | -0.090 | 0.500 |
| No fixed baseline | integer 0-12 with floor | share_error | 0.200 | 0.236 | 0.036 | 0.530 |

Reading of the failures:

1. **A share whose true value is zero** (slow share in the fixed-baseline world, fixed share in the no-fixed-baseline
   world; continuous and integer scores). The estimate cannot be negative, so its mean is 0.036 to
   0.047 above zero and an interval built on the log scale cannot reach zero unless the estimate
   sits on the boundary (coverage 0.58 to 0.67). Rule for Module B: when a share is near
   zero, report the likelihood-ratio test and BIC, not the interval. Those behave: with continuous scores the test
   wrongly finds a slow part in 6% and a fixed part in 3% of replicates.
2. **The floor moves variance from the stable parts into error** (integer scores). Rounding and the floor lower the
   retest at every gap (one-week retest 0.681 instead of 0.720). The model reads this as 0.034 to 0.040
   more error share, and correspondingly less fixed or slow share (fixed share -0.061 to -0.045; slow share
   -0.090 in the no-fixed-baseline world). The shares of an integer PHQ-4 therefore describe the observed score,
   not a latent continuous one; "20% error" in the plan's worlds corresponds to about 24% in the observed score.
3. **One test is slightly liberal with integer scores**: in the fixed-baseline world a slow part is wrongly
   detected in 11% of replicates (criterion: at most 10%).

### What passes

- **r(k) from the model**: |bias| at most 0.012 (continuous) and 0.008 (integer, against the floored-score
  retest); coverage 0.85 to 0.99.
- **Model-free retest with person bootstrap**: |bias| at most 0.009; coverage 0.90 to 0.98.
- **Half-life**: medians (continuous / integer) 25.7 / 25.9 weeks for a true 26,
  52.7 / 50.7 for 52, 105.1 / 98.8 for 115; coverage
  0.87 to 0.97. The floor leaves the half-life nearly unchanged; the longest
  half-life is underestimated by 9% (continuous) and 14% (integer) at the median, inside the criterion.

### Continuous scores

| world | quantity | truth | mean | median | bias | SD | coverage | result |
|---|---|---|---|---|---|---|---|---|
| Fixed baseline | share_fixed | 0.530 | 0.496 | 0.504 | -0.034 | 0.060 | 0.900 | pass |
| Fixed baseline | share_slow | 0.000 | 0.036 | 0.008 | 0.036 | 0.066 | 0.640 | FAIL |
| Fixed baseline | share_fast | 0.270 | 0.263 | 0.270 | -0.007 | 0.039 | 0.980 | pass |
| Fixed baseline | share_error | 0.200 | 0.204 | 0.204 | 0.004 | 0.013 | 0.950 | pass |
| Fixed baseline | r_1 | 0.720 | 0.713 | 0.712 | -0.007 | 0.016 | 0.950 | pass |
| Fixed baseline | r_13 | 0.533 | 0.524 | 0.524 | -0.009 | 0.027 | 0.970 | pass |
| Fixed baseline | r_52 | 0.530 | 0.520 | 0.520 | -0.010 | 0.027 | 0.960 | pass |
| Fixed baseline | r_156 | 0.530 | 0.518 | 0.518 | -0.012 | 0.027 | 0.940 | pass |
| Fixed baseline | emp_r_1 | 0.720 | 0.714 | 0.712 | -0.006 | 0.016 | 0.920 | pass |
| Fixed baseline | emp_r_13 | 0.533 | 0.523 | 0.522 | -0.009 | 0.028 | 0.910 | pass |
| Fixed baseline | emp_r_52 | 0.530 | 0.521 | 0.522 | -0.009 | 0.028 | 0.970 | pass |
| Fixed baseline | emp_r_156 | 0.530 | 0.523 | 0.524 | -0.007 | 0.032 | 0.950 | pass |
| Half-year season | share_fixed | 0.420 | 0.418 | 0.423 | -0.002 | 0.036 | 0.910 | pass |
| Half-year season | share_slow | 0.160 | 0.161 | 0.161 | 0.001 | 0.016 | 0.960 | pass |
| Half-year season | share_fast | 0.220 | 0.219 | 0.219 | -0.001 | 0.015 | 0.920 | pass |
| Half-year season | share_error | 0.200 | 0.202 | 0.202 | 0.002 | 0.014 | 0.930 | pass |
| Half-year season | half_life | 26.000 | 26.270 | 25.716 | 0.270 | 4.931 | 0.960 | pass |
| Half-year season | r_1 | 0.720 | 0.718 | 0.719 | -0.002 | 0.016 | 0.930 | pass |
| Half-year season | r_13 | 0.534 | 0.532 | 0.532 | -0.002 | 0.026 | 0.930 | pass |
| Half-year season | r_52 | 0.460 | 0.458 | 0.460 | -0.002 | 0.030 | 0.920 | pass |
| Half-year season | r_156 | 0.422 | 0.421 | 0.425 | -0.002 | 0.035 | 0.910 | pass |
| Half-year season | emp_r_1 | 0.720 | 0.719 | 0.718 | -0.001 | 0.016 | 0.930 | pass |
| Half-year season | emp_r_13 | 0.534 | 0.532 | 0.531 | -0.002 | 0.027 | 0.940 | pass |
| Half-year season | emp_r_52 | 0.460 | 0.457 | 0.456 | -0.003 | 0.033 | 0.920 | pass |
| Half-year season | emp_r_156 | 0.422 | 0.420 | 0.426 | -0.002 | 0.043 | 0.920 | pass |
| One-year drift | share_fixed | 0.320 | 0.317 | 0.324 | -0.003 | 0.051 | 0.950 | pass |
| One-year drift | share_slow | 0.250 | 0.253 | 0.250 | 0.003 | 0.043 | 0.940 | pass |
| One-year drift | share_fast | 0.230 | 0.230 | 0.230 | 0.000 | 0.014 | 0.940 | pass |
| One-year drift | share_error | 0.200 | 0.200 | 0.199 | -0.000 | 0.011 | 0.980 | pass |
| One-year drift | half_life | 52.000 | 54.304 | 52.712 | 2.304 | 15.419 | 0.940 | pass |
| One-year drift | r_1 | 0.720 | 0.720 | 0.723 | 0.000 | 0.013 | 0.980 | pass |
| One-year drift | r_13 | 0.531 | 0.532 | 0.534 | 0.000 | 0.021 | 0.980 | pass |
| One-year drift | r_52 | 0.445 | 0.446 | 0.449 | 0.001 | 0.024 | 0.980 | pass |
| One-year drift | r_156 | 0.351 | 0.353 | 0.356 | 0.002 | 0.031 | 0.970 | pass |
| One-year drift | emp_r_1 | 0.720 | 0.721 | 0.724 | 0.001 | 0.014 | 0.960 | pass |
| One-year drift | emp_r_13 | 0.531 | 0.532 | 0.536 | 0.001 | 0.023 | 0.940 | pass |
| One-year drift | emp_r_52 | 0.445 | 0.446 | 0.451 | 0.001 | 0.028 | 0.950 | pass |
| One-year drift | emp_r_156 | 0.351 | 0.354 | 0.355 | 0.003 | 0.041 | 0.940 | pass |
| No fixed baseline | share_fixed | 0.000 | 0.045 | 0.000 | 0.045 | 0.057 | 0.670 | FAIL |
| No fixed baseline | share_slow | 0.580 | 0.536 | 0.556 | -0.044 | 0.058 | 0.920 | pass |
| No fixed baseline | share_fast | 0.220 | 0.219 | 0.219 | -0.001 | 0.013 | 0.920 | pass |
| No fixed baseline | share_error | 0.200 | 0.200 | 0.200 | 0.000 | 0.011 | 0.920 | pass |
| No fixed baseline | half_life | 115.000 | 104.805 | 105.073 | -10.195 | 18.425 | 0.940 | pass |
| No fixed baseline | r_1 | 0.720 | 0.719 | 0.719 | -0.001 | 0.012 | 0.950 | pass |
| No fixed baseline | r_13 | 0.537 | 0.537 | 0.538 | -0.000 | 0.020 | 0.910 | pass |
| No fixed baseline | r_52 | 0.424 | 0.424 | 0.425 | -0.000 | 0.025 | 0.900 | pass |
| No fixed baseline | r_156 | 0.227 | 0.236 | 0.237 | 0.010 | 0.030 | 0.850 | pass |
| No fixed baseline | emp_r_1 | 0.720 | 0.720 | 0.719 | 0.000 | 0.012 | 0.980 | pass |
| No fixed baseline | emp_r_13 | 0.537 | 0.537 | 0.537 | -0.000 | 0.022 | 0.920 | pass |
| No fixed baseline | emp_r_52 | 0.424 | 0.423 | 0.420 | -0.001 | 0.028 | 0.940 | pass |
| No fixed baseline | emp_r_156 | 0.227 | 0.222 | 0.225 | -0.004 | 0.050 | 0.950 | pass |

### Integer scores 0-12 with a floor (34% zeros)

| world | quantity | truth | mean | median | bias | SD | coverage | result |
|---|---|---|---|---|---|---|---|---|
| Fixed baseline | share_fixed | 0.530 | 0.469 | 0.473 | -0.061 | 0.049 | 0.630 | FAIL |
| Fixed baseline | share_slow | 0.000 | 0.044 | 0.014 | 0.044 | 0.061 | 0.580 | FAIL |
| Fixed baseline | share_fast | 0.270 | 0.254 | 0.264 | -0.016 | 0.046 | 0.940 | pass |
| Fixed baseline | share_error | 0.200 | 0.234 | 0.234 | 0.034 | 0.021 | 0.740 | FAIL |
| Fixed baseline | r_1 | 0.681 | 0.680 | 0.680 | -0.001 | 0.019 | 0.950 | pass |
| Fixed baseline | r_13 | 0.492 | 0.493 | 0.493 | 0.001 | 0.030 | 0.910 | pass |
| Fixed baseline | r_52 | 0.489 | 0.488 | 0.488 | -0.001 | 0.030 | 0.910 | pass |
| Fixed baseline | r_156 | 0.489 | 0.487 | 0.487 | -0.003 | 0.030 | 0.910 | pass |
| Fixed baseline | emp_r_1 | 0.681 | 0.681 | 0.682 | -0.000 | 0.019 | 0.900 | pass |
| Fixed baseline | emp_r_13 | 0.492 | 0.491 | 0.488 | -0.001 | 0.032 | 0.920 | pass |
| Fixed baseline | emp_r_52 | 0.489 | 0.488 | 0.488 | -0.001 | 0.034 | 0.920 | pass |
| Fixed baseline | emp_r_156 | 0.489 | 0.488 | 0.487 | -0.001 | 0.039 | 0.910 | pass |
| Half-year season | share_fixed | 0.420 | 0.374 | 0.375 | -0.046 | 0.034 | 0.700 | FAIL |
| Half-year season | share_slow | 0.160 | 0.160 | 0.159 | -0.000 | 0.017 | 0.970 | pass |
| Half-year season | share_fast | 0.220 | 0.227 | 0.227 | 0.007 | 0.015 | 0.960 | pass |
| Half-year season | share_error | 0.200 | 0.240 | 0.241 | 0.040 | 0.016 | 0.280 | FAIL |
| Half-year season | half_life | 26.000 | 27.350 | 25.932 | 1.350 | 7.631 | 0.970 | pass |
| Half-year season | r_1 | 0.681 | 0.676 | 0.675 | -0.005 | 0.017 | 0.930 | pass |
| Half-year season | r_13 | 0.493 | 0.488 | 0.484 | -0.006 | 0.026 | 0.940 | pass |
| Half-year season | r_52 | 0.421 | 0.415 | 0.415 | -0.006 | 0.030 | 0.930 | pass |
| Half-year season | r_156 | 0.385 | 0.377 | 0.380 | -0.008 | 0.033 | 0.950 | pass |
| Half-year season | emp_r_1 | 0.681 | 0.677 | 0.677 | -0.004 | 0.017 | 0.920 | pass |
| Half-year season | emp_r_13 | 0.493 | 0.487 | 0.489 | -0.006 | 0.029 | 0.940 | pass |
| Half-year season | emp_r_52 | 0.421 | 0.415 | 0.414 | -0.006 | 0.034 | 0.940 | pass |
| Half-year season | emp_r_156 | 0.385 | 0.376 | 0.375 | -0.009 | 0.044 | 0.940 | pass |
| One-year drift | share_fixed | 0.320 | 0.275 | 0.282 | -0.045 | 0.059 | 0.950 | pass |
| One-year drift | share_slow | 0.250 | 0.251 | 0.242 | 0.001 | 0.050 | 0.900 | pass |
| One-year drift | share_fast | 0.230 | 0.236 | 0.235 | 0.006 | 0.014 | 0.960 | pass |
| One-year drift | share_error | 0.200 | 0.238 | 0.237 | 0.038 | 0.013 | 0.320 | FAIL |
| One-year drift | half_life | 52.000 | 52.792 | 50.680 | 0.792 | 18.886 | 0.870 | pass |
| One-year drift | r_1 | 0.681 | 0.678 | 0.678 | -0.004 | 0.014 | 0.990 | pass |
| One-year drift | r_13 | 0.491 | 0.486 | 0.485 | -0.005 | 0.022 | 0.970 | pass |
| One-year drift | r_52 | 0.407 | 0.400 | 0.399 | -0.007 | 0.028 | 0.940 | pass |
| One-year drift | r_156 | 0.317 | 0.310 | 0.310 | -0.007 | 0.037 | 0.960 | pass |
| One-year drift | emp_r_1 | 0.681 | 0.678 | 0.677 | -0.003 | 0.014 | 0.950 | pass |
| One-year drift | emp_r_13 | 0.491 | 0.485 | 0.484 | -0.006 | 0.025 | 0.940 | pass |
| One-year drift | emp_r_52 | 0.407 | 0.399 | 0.402 | -0.007 | 0.032 | 0.940 | pass |
| One-year drift | emp_r_156 | 0.317 | 0.309 | 0.314 | -0.009 | 0.047 | 0.930 | pass |
| No fixed baseline | share_fixed | 0.000 | 0.047 | 0.000 | 0.047 | 0.065 | 0.660 | FAIL |
| No fixed baseline | share_slow | 0.580 | 0.490 | 0.516 | -0.090 | 0.063 | 0.500 | FAIL |
| No fixed baseline | share_fast | 0.220 | 0.227 | 0.226 | 0.007 | 0.015 | 0.930 | pass |
| No fixed baseline | share_error | 0.200 | 0.236 | 0.237 | 0.036 | 0.013 | 0.530 | FAIL |
| No fixed baseline | half_life | 115.000 | 97.375 | 98.816 | -17.625 | 19.940 | 0.880 | pass |
| No fixed baseline | r_1 | 0.681 | 0.679 | 0.677 | -0.003 | 0.014 | 0.940 | pass |
| No fixed baseline | r_13 | 0.496 | 0.493 | 0.491 | -0.003 | 0.022 | 0.910 | pass |
| No fixed baseline | r_52 | 0.386 | 0.384 | 0.379 | -0.003 | 0.028 | 0.910 | pass |
| No fixed baseline | r_156 | 0.202 | 0.209 | 0.208 | 0.007 | 0.035 | 0.870 | pass |
| No fixed baseline | emp_r_1 | 0.681 | 0.680 | 0.680 | -0.001 | 0.015 | 0.930 | pass |
| No fixed baseline | emp_r_13 | 0.496 | 0.494 | 0.495 | -0.002 | 0.024 | 0.910 | pass |
| No fixed baseline | emp_r_52 | 0.386 | 0.384 | 0.383 | -0.002 | 0.030 | 0.900 | pass |
| No fixed baseline | emp_r_156 | 0.202 | 0.200 | 0.204 | -0.002 | 0.049 | 0.910 | pass |

### Can the design tell the four worlds apart?

| world | scores | quantity | share of replicates | result |
|---|---|---|---|---|
| Fixed baseline | continuous | LR test rejects 'no slow part' | 0.060 | pass |
| Fixed baseline | continuous | LR test rejects 'no fixed part' | 1.000 | pass |
| Fixed baseline | continuous | true world has the highest likelihood of the four | 1.000 | pass |
| Fixed baseline | integer 0-12 with floor | LR test rejects 'no slow part' | 0.110 | FAIL |
| Fixed baseline | integer 0-12 with floor | LR test rejects 'no fixed part' | 1.000 | pass |
| Fixed baseline | integer 0-12 with floor | true world has the highest likelihood of the four | 1.000 | pass |
| Half-year season | continuous | LR test rejects 'no slow part' | 1.000 | pass |
| Half-year season | continuous | LR test rejects 'no fixed part' | 1.000 | pass |
| Half-year season | continuous | true world has the highest likelihood of the four | 0.930 | pass |
| Half-year season | integer 0-12 with floor | LR test rejects 'no slow part' | 1.000 | pass |
| Half-year season | integer 0-12 with floor | LR test rejects 'no fixed part' | 1.000 | pass |
| Half-year season | integer 0-12 with floor | true world has the highest likelihood of the four | 0.800 | pass |
| One-year drift | continuous | LR test rejects 'no slow part' | 1.000 | pass |
| One-year drift | continuous | LR test rejects 'no fixed part' | 0.970 | pass |
| One-year drift | continuous | true world has the highest likelihood of the four | 0.930 | pass |
| One-year drift | integer 0-12 with floor | LR test rejects 'no slow part' | 1.000 | pass |
| One-year drift | integer 0-12 with floor | LR test rejects 'no fixed part' | 0.930 | pass |
| One-year drift | integer 0-12 with floor | true world has the highest likelihood of the four | 0.980 | pass |
| No fixed baseline | continuous | LR test rejects 'no slow part' | 1.000 | pass |
| No fixed baseline | continuous | LR test rejects 'no fixed part' | 0.030 | pass |
| No fixed baseline | continuous | true world has the highest likelihood of the four | 1.000 | pass |
| No fixed baseline | integer 0-12 with floor | LR test rejects 'no slow part' | 1.000 | pass |
| No fixed baseline | integer 0-12 with floor | LR test rejects 'no fixed part' | 0.070 | pass |
| No fixed baseline | integer 0-12 with floor | true world has the highest likelihood of the four | 0.910 | pass |

Replicates by simulated world (rows) and the world with the highest likelihood (columns):

| simulated_world | scores | Fixed baseline | Half-year season | One-year drift | No fixed baseline |
|---|---|---|---|---|---|
| Fixed baseline | continuous | 100 | 0 | 0 | 0 |
| Half-year season | continuous | 0 | 93 | 7 | 0 |
| One-year drift | continuous | 0 | 7 | 93 | 0 |
| No fixed baseline | continuous | 0 | 0 | 0 | 100 |
| Fixed baseline | integer 0-12 with floor | 100 | 0 | 0 | 0 |
| Half-year season | integer 0-12 with floor | 0 | 80 | 20 | 0 |
| One-year drift | integer 0-12 with floor | 0 | 2 | 98 | 0 |
| No fixed baseline | integer 0-12 with floor | 0 | 0 | 9 | 91 |

**Yes, with one soft spot.** With continuous scores the two extreme worlds are never confused with each other or with the
middle ones; with integer scores 9% of no-fixed-baseline replicates are assigned to one-year drift. A wrong nested model is rejected in 93% to 100% of replicates. The soft spot is the pair
half-year season / one-year drift: 7% and 7% cross-assignments with continuous scores, and
20% of half-year replicates are assigned to one-year drift with integer scores (the likelihood there is
evaluated at the latent worlds' parameters, which the floor makes slightly wrong). The half-life interval separates
them less often: with continuous scores the interval of a half-year world excludes 52 weeks in 90% of
replicates and that of a one-year world excludes 26 weeks in 87%; with integer scores 75% and 70%.
So the design can say whether a baseline is fixed, drifting or absent, and can place a half-life within roughly a
factor of two, but should not be expected to separate a six-month from a one-year half-life with certainty.

## 6. Known limits

1. All tests use a Gaussian latent score. The real PHQ-4 is more skewed than the simulated integer score may be; the floor results above are for one transform matched to two marginal shares.
2. Shares at or near zero: use the likelihood-ratio test and BIC (section 5, failure 1).
3. Shares of an integer score are observed-score shares; error is about 4 points higher than the latent value (failure 2).
4. The model assumes the same six parameters for everyone, independence between people after removing the week mean, and missingness unrelated to the score. Dropout related to symptoms was not simulated.
5. Each PHQ-4 answer covers the last two weeks, so adjacent weekly answers share recall time. The fast part absorbs this; the model does not separate it from real short-term persistence.
6. Removing a week mean estimated from n people shrinks variance by about 1/n and is not corrected.
7. The corrected decomposition assumes exchangeable weeks inside a term; the fast part of the PHQ-4 violates this, leaving some under-correction of the term level.
8. The self-similarity rate measures distinctiveness, not stability of level (section 3).
9. Recovery used 100 replicates per cell, so a coverage figure has a standard error of about 2 to 5 points.
10. The four-class numbers of the plan could not be checked without the published class shares.

## 7. Running on real data (only after the pre-registration is public)

```python
import sys; sys.path.insert(0, 'src')
from pnstudy import retest, statespace as ss
# pw: person-week table with uid, week, value (one answer per person-week), cohort
curve = retest.retest_bootstrap(pw, gaps=range(1, 157))             # Module B curve, 2,000 draws
fits  = ss.fit_with_nested(pw, by='cohort')                        # shares, half-life, tests
table = fits['full'].summary(gaps=(1, 13, 52, 156))
w     = fits['full'].memory_weights(range(1, 157))                 # memory weights
```

The same calls run on GLOBEM for Modules A and B, since they need only `uid`, `week` and `value`.

## 8. Files

- `src/pnstudy/`: `__init__.py`, `sim.py`, `retest.py`, `statespace.py`, `decompose.py`, `rci.py`, `bootstrap.py`, `forward.py`, `similarity.py`, `pdf_check.py`, `recovery.py`
- `tests/`: eleven `test_*.py` files (`conftest.py` exists as an artifact only, see the note at the top)
- `results/simulation/pdf_table_check.csv` (artifact copy: ../../results/simulation/pdf_table_check.csv)
- `results/simulation/recovery_summary.csv` (artifact copy: ../../results/simulation/recovery_summary.csv)
- `results/simulation/recovery_confusion.csv` (artifact copy: ../../results/simulation/recovery_confusion.csv)
- `results/simulation/recovery_replicates.csv`, one row per simulated replicate (artifact copy: ../../results/simulation/recovery_replicates.csv)
- `results/simulation/four_worlds_retest.png` (artifact copy: ../../results/simulation/four_worlds_retest.png) and its points `four_worlds_retest_points.csv` (../../results/simulation/four_worlds_retest_points.csv)

Regenerate: `python -m pnstudy.pdf_check` and `python -m pnstudy.recovery --reps 100 --workers 4` from the project
root with `src` on the path (about 31 minutes on four cores).
