# Exploratory track "expiry" (Amendment 2, N4 and N5): methods

Amendment 2: https://osf.io/rf97d, registered 2026-11-27T00:54:32Z, SHA-256
`2431c8cdba107d944c6afbced142364ca625d6637f1bbe4bc7cc6924ca6c589f`. Sections 1 to 3 apply. Both analyses are EXPLORATORY.
Code: `src/pnstudy/explore_expiry.py`. Tests: `tests/test_explore_expiry.py`.
Every decision below was fixed on simulated data. No real table was opened while this track was built.
The real run is made once, by the lead, with the frozen code.

## What is computed

**N4. Expiry ages.** A baseline is the mean of a person's valid values in L consecutive calendar weeks.
It ends g weeks before a target week. The slope of the target value on the baseline mean is estimated over all
(person, target week) pairs. The expiry age A(L) is the first gap at which the slope is below 0.5 for four gaps in a row.
L is 1, 4, 8 and 13. g runs from 1 to 156.
Series: the first-of-week PHQ-4 total and the six weekly features. Each is run with the shared calendar removed (B14, primary)
and kept (beside).

**N5. Headroom.** On the scored part of Module F, three predictors of the first answer of a week are compared.
(i) is the EWM level of earlier answers. (ii) is the one-step forecast of the section 5 model. (iii) is a second answer
given in the same ISO week. The deciding quantity is r(iii) minus r of the better of (i) and (ii).

## Analysis sets

- N4, PHQ-4: Module B's main set (`flag_person_ge52_answered_weeks`, B4), post-commencement weeks dropped (B20).
- N4, features: Module C's main set (C1): the main set without the platform switchers.
- N5: Module F's panel: the main set, B20 applied, one answer per ISO week (the first; B2, B3).

Structural counts to expect on the real tables, from the registered methods files: 178 people in the main set;
166 in Module C's set (149 iOS-only, 17 Android-only); 218 in the B14 pool. The registered Module F table
(`results/moduleF/fit_details.csv`, k = 1, offset 0) gives 13,636 fitting rows, 9,330 scored rows and an EWM weight of 0.40.
The N5 run uses the same code path, so `run_info.csv` should show the same three values.

## Decisions fixed before the real run

### General

| # | Detail left open | Decision | Reason |
|---|---|---|---|
| G1 | Loading | `pd.read_parquet` with the union of `module_c.PW_COLS` and `module_f.PW_COLS`, with `module_c.PD_COLS`, and with four answer columns (uid, date, week_start, phq4_total) | The same reads as `module_c.main`, `module_f.main` and the Module B run. Real dtypes (Int8, Int16, object, datetime) pass through code that already handled them |
| G2 | Bootstrap | 2,000 draws that resample people, seed 20261122. Draws are multinomial counts over people (`module_c.draw_matrix`), applied to per-person sums. One draw matrix per person set. 95% percentile intervals (the `bootstrap.percentile_interval` definition) | B17. This is the vectorised form of `pnstudy.bootstrap`. People are resampled, never weeks |
| G3 | Blank rule | A row has blank statistics if it rests on fewer than 10 people or on fewer than 30 pairs. Counts stay. A `blank` flag and a `blank_reason` are written | Amendment 1.4. The 30-pair minimum is the library default (Module B D22, Module C C8) |
| G4 | Output guard | Before a table is written the code refuses: an identifier column, a 32-character hex string, a missing `n_people` column, a statistic on fewer than 10 people | Rule 4 of the task; Module C C9 |
| G5 | Input check | SHA-256 of the three parquet files is compared with the registered build. A mismatch stops the run before anything is computed. `--simulate` skips the check | Rule 4 of the task |
| G6 | Simulator | `simulate_tables` writes the three tables with the real 62, 17 and 12 columns and dtypes. Series come from `sim.simulate_panel` (one `sim.World` per series), the 0-12 floor from `sim.PHQ4Transform`, term fields from `module_e.sim_calendar` on a synthetic term table. Each cohort has a shared slow wave. Android weeks carry an offset. Ids are random 32-character hex strings | The `--simulate` run goes through the same parquet loader as the real run. Hex ids exercise the leak guard |
| G7 | Threads | `OMP_NUM_THREADS=2`. Results do not depend on it | Shared machine |

### N4

| # | Detail left open | Decision | Reason |
|---|---|---|---|
| N4-1 | Sets | PHQ-4: Module B's main set, one stratum. Features: Module C's main set, pooled within platform (C2). A PHQ-4 row on Module C's set is written beside; it does not enter the rule | "In the main sets of Modules B and C". The PHQ-4 is not a sensor value, so Module B does not stratify it. The extra row shows the PHQ-4 on the same people as the features |
| N4-2 | Values | `module_c.build_frame`: B12 valid weeks, B13 distance (weekly mean of log(1 + metres), days above 40,075 km missing), B20. Shared calendar removed with `module_c.remove_calendar` (B14: leave-one-out mean of the other B4 students in the same cohort and week, at least 20 others). "Kept" is the same frame without that step | Registered Module C preparation (C4 to C6) |
| N4-3 | Baseline window | Calendar weeks t-g-L+1 to t-g for target week t. The baseline is the mean of the valid weeks in it | "L consecutive weeks ending g weeks before a target week" |
| N4-4 | "At least half valid" | At least ceil(L/2) valid weeks: 1, 2, 4 and 7 for L = 1, 4, 8 and 13 | Half of 13 is 6.5; the next whole number is taken |
| N4-5 | Slope | Least-squares slope, with an intercept, of the target value on the baseline mean, pooled over all (person, target week) pairs. For the features the co-moments are taken about each platform's own means and summed (C2) | "Estimated across people". A fixed platform level would pose as a baseline. Test: a 3-SD platform offset gives a naive slope above 0.7 and a within-platform slope under 0.08 |
| N4-6 | The 0.5 statement | `var_ratio` = Var(target - baseline) / Var(target) is written beside the slope. It is below 1 exactly when the slope is above 0.5 | Var(y - x) - Var(y) = Var(x)(1 - 2 slope). Tested on raw simulated pairs at every gap |
| N4-7 | Weighting | Every pair counts once. A person with more valid weeks gives more pairs | Same as the registered retest curves (Module B D1) |
| N4-8 | Expiry age | The first gap g with slope < 0.5 at g, g+1, g+2 and g+3. A slope of exactly 0.5 is not below. The last possible start is gap 153. If there is none the value is "beyond 156" | Amendment text |
| N4-9 | Blank gap inside the curve | A blank slope does not count as below 0.5, so it breaks a run. `last_gap_evaluated` reports the largest gap with a slope | A slope that is not shown cannot support an expiry |
| N4-10 | Interval of the age | The age is computed in each bootstrap draw from that draw's slope curve. "Beyond 156" is coded 157. The bounds are the 2.5th and 97.5th percentile without interpolation: the lower bound is rounded down to a drawn age, the upper bound up. The gaps that are blank are fixed from the full sample | Amendment text. Ages are whole weeks and "beyond 156" has no number, so interpolation is not defined. Rounding outward keeps the interval at least as wide |
| N4-11 | Rule | At L = 4 with B14 removed. Supports: upper bound for locations visited < 26 and for distance < 26, and lower bound for the PHQ-4 > 26. Counts against: lower bound for either place feature > 26, or upper bound for the PHQ-4 < 26. Otherwise not settled. All comparisons are strict | Amendment text |
| N4-12 | Rule when a row cannot be read | Not settled if one of the three rows is blank, or if its slope curve cannot be read up to gap 29 | An age of 26 needs gaps 26 to 29 |
| N4-13 | Calendar kept | The same rule is applied to the series without B14 and printed beside. It does not decide | "And, beside it, without" |
| N4-14 | Runs not made | No completers, cohort, pre-remote or median-distance runs | The amendment asks for none |

### N5

| # | Detail left open | Decision | Reason |
|---|---|---|---|
| N5-1 | Scored part | `module_b.prepare_long` (main set, B20), `module_f.build_panel`, `module_f.split_masks(KS)`. Fitting part: the first floor(0.6 n) answered weeks of a person. Scored part: the rest, with rank at least 26 | Module F, F4 |
| N5-2 | Predictor (i) | `module_f.run_schedule(k = 1, offset 0, sensing = False)`. The level after the previous answered week. Weight from the grid 0.05 to 1.00 by squared error on the fitting targets | Module F, F6 and F7, unchanged code |
| N5-3 | Predictor (ii), fit | `statespace.fit_statespace` on the fitting-part answers of all main-set people, once, with default starts, `week_effect=None`, `robust=False`. Values are centred on the cohort's mean over the fitting parts | "Parameters fitted on the fitting parts only". No sandwich covariance is needed |
| N5-4 | Predictor (ii), shared level mu_t | Replaced by a constant per cohort: the mean of that cohort's fitting-part answers. The same constant is used in the fit and in the forecast | The level of a scored week is not known from earlier answers. See deviation 1. On simulated data this choice forecast better than a fit with cohort-week means (table below) |
| N5-5 | Predictor (ii), forecast | `kalman_one_step`, written here: a Kalman filter on the state (stable, slow, fast) with the fitted parameters held fixed. Between two answers g weeks apart it uses the exact g-step transition. The forecast for a week uses all earlier first answers of the person, from the fitting and the scored part | The library exposes no one-step forecast. Tested against `statespace.memory_weights`, a brute-force conditional mean and `statespace.kalman_loglik` |
| N5-6 | History used by (i) and (ii) | First-of-week answers of earlier weeks only | B2. Both history predictors get the same information |
| N5-7 | Predictor (iii) | `module_b.same_week_pairs`: first and second answer of an ISO week, ordered by date and then by file row; post-commencement weeks dropped. Kept only on scored weeks of the same people. The target is the first answer; the predictor is the second | B2; Module B D12 |
| N5-8 | r and R-squared | r is the Pearson correlation pooled over the scored weeks of all people. R-squared is r squared. A skill R-squared, 1 - sum (y - prediction)^2 / sum (y - mean y)^2, is written beside | The amendment treats r(iii) as a share of variance. The skill value also charges a wrong level or scale |
| N5-9 | Better of (i) and (ii) | The one with the higher Pearson r on the fitting-part targets (answers with an earlier answer). Ties go to the EWM. The choice is held fixed in the bootstrap | "Chosen on the fitting part". The reported quantity is r |
| N5-10 | Deciding quantity | r(iii) on scored weeks with a same-week pair, minus r(better) on all scored weeks. Paired interval from joint draws. Supports: upper bound < 0.10. Counts against: lower bound > 0.10. Otherwise, or if the row is blank, not settled | Amendment text |
| N5-11 | Reported beside | The same difference with both terms on scored weeks that have a pair. The difference for (i) and for (ii) alone. The headroom r(iii) - R-squared(better), on both sets of weeks. r(ii) - r(i) | Amendment: "the same comparison restricted to weeks that have a same-week pair"; task: headroom |
| N5-12 | Intervals | The EWM weight, the state-space parameters and the choice in N5-9 are fitted once. The bootstrap resamples people's (prediction, target) pairs with all three held fixed | Memory limit; task. The intervals leave out refitting variance |

## Outputs

`--out/N4_expiry/`: `slope_by_gap.csv` (9,984 rows: 8 series x 2 calendar treatments x 4 lengths x 156 gaps),
`expiry_ages.csv` (64 rows), `n4_verdict.md`. `--out/N5_headroom/`: `predictors.csv`, `differences.csv`, `n5_verdict.md`.
`run_info.csv` is written at `--out` and copied into both subfolders. It holds start, end, module SHA-256, n_boot, seed,
the SHA-256 of each input table, set sizes, and the fitted N5 values that the bootstrap holds fixed.
Every table row has an interval and `n_people`. No file has an identifier.

## Checks on simulated data (frozen code)

29 tests in `tests/test_explore_expiry.py`. All 29 passed in 25 s. Bootstrap draws in tests: 200 or fewer.

| Check | What was planted | Result |
|---|---|---|
| (a) planted effect, N4 | Locations visited and distance are stable traits; 45 simulated people per cohort, 77 in the feature set | Both ages "beyond 156" (interval "beyond 156" to "beyond 156"); PHQ-4 age 1 (1 to 2); rule: counts against the reading |
| (a) planted effect, N5 | A week-specific state that a same-week answer shares and history cannot forecast | r(iii) - r(better) = 0.340 (0.294 to 0.406), 88 people; rule: counts against the reading |
| (b) no effect, N4 | Place features are fast change and error; the PHQ-4 has a large stable part; 75 people in the feature set, 87 for the PHQ-4 | Locations visited 2 (2 to 3); distance 2 (1 to 2); PHQ-4 "beyond 156" (62 to "beyond 156"); rule: supports the reading |
| (b) no effect, N5 | History close to the ceiling | r(iii) - r(better) = 0.024 (0.006 to 0.049), 87 people; rule: supports the reading |
| (c) forward-only, N4 | Later weeks changed | The baseline ending at week j does not change. A pair at gap g joins the baseline that ends g weeks before the target (hand-built case) |
| (c) forward-only, N5 | The last quarter of every person's answers changed | EWM weight and all six state-space parameters identical; every prediction up to the first changed week identical; later predictions differ |
| (d) no identifier, small cells | Few people stay long, so long gaps rest on fewer than 10 people; 6 people with pairs in N5 | Statistics blank where n_people < 10; no simulated id in any written file; the guard refuses a uid column, a hex id and a small-cell statistic |
| (e) entry point | `--simulate` end to end | Returns 0; all files written; verdict files carry the rule and the deciding numbers. Simulated tables with unregistered hashes are refused without `--simulate` |
| 0.5 rule | Random pairs with slopes from 0.05 to 1.2; a panel at every gap and length | Var(target - baseline) < Var(target - population mean) exactly when slope > 0.5, in every case |
| Slope against theory | Stable 0.30, slow 0.45 (half-life 26 weeks), error 0.25; 300 people, 200 weeks, complete | Largest gap between estimated and model slope: 0.019, 0.018, 0.017, 0.018 for L = 1, 4, 8, 13. Model ages 31, 56, 64, 70; estimates 29 (22 to 35), 53 (40 to 68), 60 (46 to 85), 65 (48 to 118) |
| Kalman forecast | Uneven gaps, 12 answers | Equal to `memory_weights` within 5e-16; log-likelihood equal to `kalman_loglik` within 4e-15 |
| Scored part | Independent count from the tables | Scored weeks and scored weeks with a pair equal the independent counts; r(iii) equals the plain correlation on those weeks |

Choice N5-4, checked on simulated data (220 people, floored scores, scored weeks; r of the forecast with the first answer):

| World | Shared wave SD | EWM | State-space, constant level (chosen) | State-space fitted on cohort-week residuals |
|---|---|---|---|---|
| reading | 0.3 | 0.7709 | 0.7807 | 0.7784 |
| reading | 0.8 | 0.7878 | 0.7957 | 0.7750 |
| against | 0.3 | 0.4271 | 0.4590 | 0.4562 |
| against | 0.8 | 0.4915 | 0.5168 | 0.4285 |

One `--simulate` run with the frozen code (220 simulated people, 2,000 draws, "reading" world) is saved as
`sim_outputs_expiry.tar.gz`. It gave: N4 supports the reading (locations visited 2, interval 2 to 2; distance 2, interval
1 to 2; PHQ-4 "beyond 156", interval 112 to "beyond 156"); N5 supports the reading (0.035, interval 0.022 to 0.053).
These are simulated numbers. They say nothing about the study.

## Known limits

- The expiry age is unstable when a slope curve stays close to 0.5 over many gaps. Its interval is then wide. In the simulated
  PHQ-4 at L = 1 the slope stays between 0.459 and 0.512 from gap 40 to gap 104, and the age is 50 with interval 20 to 119.
- A baseline with missing weeks is noisier than a full one. The slope is then lower than for complete windows.
- Long gaps rest on people with long follow-up only.
- N5 compares r(iii) with r(better), as the amendment states. r(iii) is a reliability, which bounds R-squared, not r.
  In the simulated "reading" world the deciding difference is 0.035 while the R-squared headroom is 0.219 (0.195 to 0.250).
  Both are written; the rule uses the first.
- The N5 intervals hold the fits fixed. They show which people are scored, not refitting variance.
- The EWM and the state-space forecast are chosen between on in-sample fitting-part values.

## Freeze

Code frozen 2026-11-27T01:39:04Z. No change after that.

| File | SHA-256 |
|---|---|
| `src/pnstudy/explore_expiry.py` | `81082340cf635944e90acdd2fe7df02cd3c055b08bbd29e7ad3ddefdae0b5c80` |
| `tests/test_explore_expiry.py` | `d8d0eda08b87efabdba3ad8b4eeab47d57b8150f21f988e2be28dc756428cc5c` |

The tests, the `--simulate` run and the numbers above were produced after the freeze, with these files.
`run_info.csv` of the real run must show the same module SHA-256.

## Command for the real run

```
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH=<repo>/src
python -m pnstudy.explore_expiry --derived <repo>/data/derived --out <repo>/results/exploratory/expiry --n-boot 2000
```

`--derived` must hold `person_week.parquet`, `person_day.parquet`, `phq4_answers.parquet` and `calendar_terms.csv`.
The calendar file is hashed for the record only; N4 and N5 do not read it.
Give this track its own `--out` folder, so that another track's `run_info.csv` does not replace this one.

Expected cost: under 1 minute and under 450 MB peak memory. Basis: the full-size simulated run (220 people, 39,091
person-weeks, 239,608 sensing days, 2,000 draws, 2 threads) took 17 s inside the program (19 s wall) with a peak of 406 MB,
simulation included. The real tables are smaller. The run was not timed on the real tables.
