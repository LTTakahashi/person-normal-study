# Module B (Q2): methods

Project: *Does a personal baseline expire?* Pre-registration https://osf.io/r346m (registered 2026-11-22 21:32 UTC).
This module answers Q2 with the definitions of sections 4-6, the verdict rule of section 7 and the robustness
runs of section 8 that apply to Q2. Data: Nepal et al. 2024 (College Experience Study, doi 10.1145/3643501).

## 1. Order of work

1. `src/pnstudy/module_b.py` and `tests/test_module_b.py` were written and tested on simulated data only
   (`pnstudy.sim`; 19 module tests pass).
2. Every choice the registration leaves open (section 3 below) was fixed before the real run, on simulated data or
   structural counts only (people per set, date ranges, flag counts).
3. The code was frozen at **2026-11-22T21:55:50Z**: `module_b.py` SHA-256
   `972bfad24eaa6a4bdebf0e0a3057e1726e8f427840debb96e52fbbbc18c9bd7b`, `test_module_b.py` SHA-256
   `3f83438ce2096a9cc36f24faf7b9726c999c021332893e4988b9154cc3a4c31f`. The registered library files `retest.py`
   (`a19c26c6...`) and `statespace.py` (`fd68c63e...`) were not edited.
4. The frozen code was run once on the real data (`run_module_b`, 2,000 bootstrap draws, 2,000 sandwich draws).
   No setting was changed afterwards and no second real run was made.

## 2. Data and analysis sets

- Input: `data/derived/person_week.parquet` (column `phq4_total_first`: the first answer of each ISO week, total
  recomputed from the four items, B1-B3) and `data/derived/phq4_answers.parquet` (every answer, for the same-week
  ceiling). Person-level data were read from the project folder and held in memory only.
- B4 analysis set: 218 people with an answer. **Main curves:** the 178 people with
  `flag_person_ge52_answered_weeks` (B4).
- B20: weeks after the cohort's commencement are dropped before any pair is formed (128 answered person-weeks).
- Week index: whole weeks since Monday 2 January 2017 (ISO week start), one calendar for both cohorts.
  A gap of k weeks is the difference of two week indices.

## 3. Decisions made before the real run

| # | Open detail | Decision | Reason |
|---|---|---|---|
| D1 | Pairs at a gap | All pairs of a person's answered weeks exactly k weeks apart, pooled over people (`retest.retest_by_gap`), gaps 1-156; Pearson with Spearman beside it | Section 6; library definition tested in Phase 1 |
| D2 | Anchors | Pooled pairs over the anchor's gaps (1; 12-14; 50-54; 150-162), computed in the same bootstrap call as the curve so all draws are joint | Section 4.4; joint draws are needed for the difference |
| D3 | Values used by the verdict | The model-free pooled **Pearson** anchors; model-implied, Spearman and polychoric anchors are reported beside them | Section 6 names Pearson first; the prediction is about the observed retest curve |
| D4 | Range checks | Unrounded estimate against the closed interval (e.g. 0.50 <= r <= 0.55) | Avoids a rounding choice after seeing the value |
| D5 | r(one term) - r(three years) | Percentile interval of the difference over the 2,000 joint person-bootstrap draws (people resampled, B17) | Section 7, B17 |
| D6 | Bootstrap seed | 20261122 for every bootstrap and every set of sandwich draws | Fixed once |
| D7 | Shared week level mu_t | `statespace.fit_with_nested(week_effect='mean', by='cohort')`: each cohort-week's mean is subtracted (weeks with fewer than 5 answers in the cohort dropped) | B14 defines the shared calendar within cohort; the two cohorts are in different class years in the same calendar week. Tested on simulated data (recovers the one-year-drift world's r(k) within 0.05 and its half-life) |
| D8 | Model anchors | Mean of the model-implied r(k) over each anchor's gaps | Matches the pooled definition of D2 |
| D9 | Slow part "supported by the LR test" | p < 0.05 for full vs 'no slow part' with the library's conservative chi-square(2) reference; BIC reported beside it | Section 7; B17; the library's registered test |
| D10 | Slow part | The model component with the larger phi (phi_a > phi_s imposed by the library); half-life = ln 0.5 / ln phi_a | Section 5 |
| D11 | Memory weights | Best linear prediction of next week's answer from the previous 156 weekly answers (all present) under the fitted full model: summed weight on lags 1, 2-4, 5-13, 14-26, 27-52, 53-104, 105-156; share of the summed weights on answers more than 52 weeks old; weight left on the population mean; predictive r. Intervals from the 2,000 sandwich draws | Same reading as the plan check (pdf_check reading 5: 156 weekly lags is the only history that reproduces the plan's four values) |
| D12 | Same-week ceiling | First vs second answer of every ISO week with two or more answers, items-based totals, post-commencement weeks dropped. Answers carry dates without times, so order is by date, then by row order in the file. Main set (primary) and all of B4; pairs whose two answers fall on different days as an EXPLORATORY row | B2 |
| D13 | One-week r for Module E (B16) | The model-free Pearson retest at gap 1 in the main set (the verdict's one-week anchor) | It is the registered one-week retest of the curve |
| D14 | Ordinal treatment of the floor | Two-step **polychoric** (latent-threshold) correlation of the pooled pairs at each gap: thresholds common to both answers from the pooled marginal, rho by maximum likelihood with a quadrature bivariate-normal CDF; 2,000-draw person bootstrap at the four anchors, with joint draws for the difference | Chosen and tested on simulated floored data (section 4) |
| D15 | Latent shares for the ordinal run | **Not reported.** A least-squares fit of the section-5 curve to the polychoric curve was tried on simulated floored data and was not identified (in the fixed-baseline world it moved variance into a slow part with a 2-week half-life and swapped the slow and fast parts) | Decided before the real run; see section 4 |
| D16 | Completers (B5) | At least one valid sensing week (B12: >= 4 sensing days) among the ten ISO weeks ending with the week holding the cohort's commencement day (13 Jun 2021 and 12 Jun 2022 are Sundays: windows 5 Apr-13 Jun 2021 and 4 Apr-12 Jun 2022) | B5, B12 |
| D17 | Completers' curve | Completers (B5) within the main set, B20 applied | Same footing as the main curve |
| D18 | Gaps before March 2020 | Only weeks with `period == 'pre_remote'` (up to and including the boundary week 9-15 Mar 2020, B9); both answers of a pair inside it. The three-year anchor cannot exist there (the pre-remote stretch is about 132 weeks) and is reported as missing | B9 |
| D19 | Cohorts | Main set split by `cohort` (2017: first record before 1 Sep 2018; 2018 otherwise; B6). The two late starters are both outside the main set (structural count), so the registered "late starters dropped" run is identical to the main run and is not repeated | B6 |
| D20 | Leavers against stayers | All of B4; stayers = completers (D16), leavers = the rest. Answers within each person's first 52 weeks counted from their first answered week; gaps 1-26 each plus gap 1, gaps 12-14 and 1-26 pooled as summary rows; independent person bootstraps per group (stratified), interval of the difference from the difference of draws | Section 8 |
| D21 | State-space fits in the robustness runs | `fit_with_nested` with D7 on the completers, each cohort and the pre-remote weeks. Not for the Spearman or polychoric curves (no likelihood) or the first-year curves (52 weeks cannot identify a slow half-life of 26-104 weeks) | "where it fits" (task) |
| D22 | Minimum pairs | A gap or bin with fewer than 30 pairs gets no correlation (library default); counts are still reported | Library default, registered |

## 4. Choice of the ordinal treatment (simulated data only)

The PHQ-4 total is an integer from 0 to 12 with about a third of answers at 0. On simulated integer scores with this
floor (`sim.PHQ4Transform.from_shares()`: 34% zeros, 71.5% at 3 or less), the Pearson retest reads 0.03 to 0.05 below
the latent retest at every anchor (20 replicates of the 200-person design in each of the four worlds). The polychoric
retest of the same pairs had mean bias between -0.010 and +0.006 at all four anchors in all four worlds:

| world | polychoric bias, 4 anchors | Pearson bias vs latent, 4 anchors |
|---|---|---|
| Fixed baseline | -0.004, -0.006, -0.008, -0.007 | -0.042, -0.045, -0.046, -0.046 |
| Half-year season | -0.001, -0.002, -0.001, -0.004 | -0.039, -0.041, -0.037, -0.040 |
| One-year drift | 0.000, -0.000, 0.002, 0.006 | -0.037, -0.039, -0.034, -0.026 |
| No fixed baseline | -0.005, -0.010, -0.010, -0.002 | -0.044, -0.051, -0.047, -0.026 |

Pearson's bias against the floored-score truth (`sim.transformed_corr`) was within 0.011, so Pearson is right for the
observed score and polychoric for the latent one. The polychoric correlation is unchanged by any monotone recoding of
the score, so the real skew does not matter as long as a bivariate normal latent pair is a fair description. The
bivariate-normal CDF matches scipy to 2e-6 for |rho| up to 0.98 (test). The polychoric curve is therefore the
registered "ordinal model for the floor". The test `test_polychoric_curve_on_floored_study_beats_pearson` keeps this
check in the suite.

## 5. Outputs (aggregate only, results/moduleB/)

| file | content |
|---|---|
| `retest_by_gap.csv` | gap 1-156: Pearson with 95% interval, Spearman with 95% interval, polychoric point estimate, pairs, people |
| `anchors.csv` | the four anchors and r(one term) - r(three years): model-free Pearson (verdict), Spearman, polychoric, state-space implied; predicted range; hit/missed |
| `statespace_fit.csv` | shares, phi_a, phi_s, half-life, model anchors with sandwich intervals; raw parameters |
| `nested_tests.csv` | full model, 'no slow part', 'no stable part': log-likelihood, parameters, BIC, LR, reference, p |
| `memory_weights.csv` | memory weights by stretch, share over 52 weeks, weight on the mean, predictive r |
| `same_week_ceiling.csv` | same-week reliability ceiling |
| `robustness.csv` | every registered robustness run, long format (run, quantity, estimate, lo, hi, pairs, people, status, note) |
| `q2_verdict.md` | verdict with every condition |
| `shelf_life.png` | the figure |

## 6. Known limits

1. Shares are observed-score shares. In the recovery study, with integer scores and a floor the error share read about
   0.04 too high and the stable and slow shares too low; a share whose true value is zero was over-estimated (judged by
   the LR test). A six-month and a one-year half-life were confused in 7% to 20% of simulated studies.
2. The sandwich intervals hold parameters on a boundary fixed (`at_bound` in `nested_tests.csv`).
3. Each PHQ-4 answer covers the past two weeks; adjacent weekly answers share recall time, which the fast part absorbs.
4. The model assumes missingness unrelated to the score. The leavers-against-stayers run checks one consequence.
5. Removing a cohort-week mean estimated from n people shrinks variance by about 1/n (not corrected).
6. The model-free curve keeps the shared calendar in; the state-space model removes it (D7), so the model-implied
   anchors are expected to sit slightly below the model-free ones.

## 7. Results of the single real run (2026-11-22 21:56:09-21:57:09 UTC)

Counts: B4 218 people; main set 178 people, 23,144 answered weeks; completers (B5) 118 (paper: 123), all inside the main set; late starters in the main set: 0.

| anchor | Pearson (verdict) | 95% interval | pairs | people | predicted | check |
|---|---|---|---|---|---|---|
| one_week | 0.776 | 0.729 to 0.816 | 19,288 | 178 | 0.65-0.75 | missed |
| one_term | 0.597 | 0.512 to 0.673 | 50,657 | 178 | 0.50-0.55 | missed |
| one_year | 0.507 | 0.415 to 0.585 | 61,486 | 178 | 0.40-0.50 | missed |
| three_years | 0.346 | 0.245 to 0.437 | 33,910 | 152 | 0.30-0.42 | hit |

r(one term) - r(three years) = 0.251 (95% interval 0.181 to 0.325; 178 people; joint draws). Pairs thin out at three years: 33,910 pairs from 152 people, against 61,486 from 178 at one year.

State-space (week level removed within cohort; 178 people, 23,143 answered weeks): shares fixed 0.327, slow 0.294, fast 0.213, error 0.165; phi_a 0.9861, phi_s 0.686; slow half-life 49.6 weeks (sandwich 95% interval 10.7 to 221.6).
LR 'no slow part' = 239.1, p = 1.2e-52 (BIC 85382.3 full vs 85611.0); LR 'no stable part' = 3.65, p = 0.028, while BIC slightly prefers the model without a stable part (85380.8 vs 85382.3). The stable share is therefore not firmly established; its interval is wide (0.126 to 0.596).
Memory weights (156 weekly lags): 0.397 on last week, 0.262 on weeks 2-4, 0.141 on 5-13; share of the summed weights on answers more than 52 weeks old 0.043 (95% interval 0.023 to 0.153).
Same-week ceiling (main set): r = 0.846 (0.810 to 0.872), 8,092 pairs, 178 people; no same-week pair fell on a single day, so the exploratory different-day row equals the main row.
One-week retest for Module E (B16): model-free Pearson r at gap 1 in the main set = 0.776 (0.729 to 0.816; 178 people; 19,288 pairs).

**Q2 verdict: UNDETERMINED** (see q2_verdict.md). Figure: shelf_life.png. The simulated curves in the figure are the Phase 1 continuous-score studies (one study of 200 people per world), so they sit about 0.04 above what an integer floored score would show at the same latent world.
