# Exploratory N6 (case-crossover): methods

*Do abrupt rises in the PHQ-4 come with a sensing alarm, against the person's own matched weeks?*
Amendment 2 to the pre-registration: https://osf.io/rf97d (registered 2026-11-27T00:54:32Z, SHA-256 `2431c8cdba107d944c6afbced142364ca625d6637f1bbe4bc7cc6924ca6c589f`), section 3, analysis N6. **Exploratory.** It changes no registered verdict.

Code: `src/pnstudy/explore_crossover.py` ([file]({{artifact:9f1d1864-49bd-4606-8d79-568c377c8d90}})). Tests: `tests/test_explore_crossover.py` ([file]({{artifact:77febace-7734-4fa1-a9a6-0238151a4813}})).
Deviations: [deviations.md]({{artifact:49809b40-4e92-4286-8d6d-682dabfacfc5}}). Simulated outputs: [sim_outputs_crossover.tar.gz]({{artifact:d83f802e-5a3f-4f4d-8724-ec4215f85f44}}).
Every choice below (X1 to X28) was fixed in code and tested on simulated data. This track never opened the real tables. The real run is made once, by the lead, with the frozen code.

## What is computed

1. Analysis frame. Module E's frame (`module_e.prepare`) on the main set, with the term order and the position in the term added.
2. Event weeks. An answered week whose first answer is a reliable rise over the person's previous answered week, at most two weeks earlier (B16 formula).
3. Control weeks. For each event, the same person's answered weeks in a different term, same phase, position within one, that are not event weeks. At most four, the nearest in time. Events with no control are dropped and counted.
4. Exposure. The two-SD alarm (B15, either direction) on each of the six features, in the event or control week ("same week") and in the calendar week before it ("week before").
5. Model. Conditional logistic regression, one stratum per event, one model per feature and timing: 12 odds ratios.
6. Intervals. 2,000 bootstrap draws that resample people with all their strata. Percentile 95% and 99.6% intervals.
7. Gate. The models run only with at least 100 kept events from at least 30 people. Otherwise only the counts are written.
8. Verdict. Written by the code from the computed intervals.

## Data and analysis set

- Inputs: `person_week.parquet`, `person_day.parquet`, `phq4_answers.parquet`, `calendar_terms.csv`. The three parquet files are hashed and compared with the registered SHA-256 values. On a mismatch the real run stops before reading any row.
- Loading: `pandas.read_parquet` with a column list, as in Modules C to F. `person_week`: `module_e.PW_COLUMNS` plus `week_of_term`. `person_day`: `module_e.PD_COLUMNS`. Term dates: the build script's `load_calendar`.
- Analysis set: the people with at least 52 answered weeks (B4 main set; 178 in the real tables). Weeks after commencement are dropped (B20).
- PHQ-4: the first answer of each ISO week, `phq4_total_first` (B2, B3).
- Features: as Module E prepares them. Valid week by B12. Distance is the weekly mean of log(1 + metres) after the B13 cap, rebuilt from `person_day`.

## Decisions fixed before the real run

| # | Detail left open | Decision | Reason |
|---|---|---|---|
| X1 | Analysis set | Main set only (at least 52 answered weeks), through `module_e.prepare(main_only=True)` | The registered SD (2.5305) and the registered retest are defined on this set |
| X2 | SD of B16 | `module_e.between_person_sd` on the run's frame: SD (ddof = 1) of all pre-remote first-of-week answers, pooled. Computed at run time and written to `run_info.csv` | The registered definition. On the real tables it should print 2.5305 |
| X3 | r of B16 | 0.7758127774047915 (`module_e.R_ONE_WEEK`) | The registered one-week retest |
| X4 | Previous answered week | The person's latest earlier week with an answer. The gap must be 1 or 2 ISO weeks. A week with a longer gap, or a person's first answer, is not evaluable and cannot be an event | Amendment: "at most two weeks earlier" |
| X5 | Reliable rise | RCI strictly above 1.96, with `pnstudy.rci.rci` | B16 |
| X6 | Which weeks can be controls | Any answered week of the person that is not an event week. Weeks that are not evaluable (X4) and weeks next to an event are allowed | Amendment wording: "answered weeks ... that are not event weeks" |
| X7 | Different term | The `term` label differs (B10). A break week carries the term before it. No season rule: a fall event can take a spring control | The amendment sets none |
| X8 | Position in the term | In-term and exam weeks: `week_of_term` from the table. Break weeks have no `week_of_term`; their position is 1 for the first break week of that term's break, 2 for the second, and so on, counted on the calendar file with the build script's own rule (`week_calendar`). A control needs the same `term_phase` and a position within one | The task asked for a logged rule where `week_of_term` is empty. It is empty in break weeks only (see deviations, item 2). Breaks last 2 weeks (3 after summer 2019), or 6 after a fall term (4 after fall 2020) |
| X9 | Nearest in time | Smallest number of weeks between the two week starts, before or after the event. Ties go to the earlier week. At most four | Amendment: "the nearest in time". The tie rule makes the choice reproducible |
| X10 | Controls and missing exposure | Controls are chosen once per event, not once per feature. In each model a control with an unknown exposure is left out. A stratum is left out, and counted, if the event's exposure is unknown or no control has a known one | The amendment defines controls without reference to the exposure |
| X11 | Shared controls | One week can be a control for several events of the same person | Each event gets its own nearest weeks. The person bootstrap covers the dependence |
| X12 | Alarm | The registered `pnstudy.rci.two_sd_alarm` on Module E's weekly values: more than 2 SD (ddof = 1) from the mean, at least 4 valid weeks, either direction, no SD floor | B15, as Module E used it |
| X13 | "Previous term" | The calendar term just before the week's term, in the order of the calendar file. If the person has no valid week of the feature in that term, the week is not evaluable. The library function alone would reach back to an older term | B15 says previous term. A baseline a year old is a different question |
| X14 | Week before | The calendar week just before the event or control week. Its alarm is judged against its own previous term. No row, or no valid value, gives an unknown exposure | Amendment: "in the week before" |
| X15 | Point estimate | `statsmodels` ConditionalLogit (its Newton method, zero start), one group per event, on the strata where the exposure varies. Strata without variation are dropped and counted (`n_events_no_variation`) | They add nothing to the conditional likelihood. A test shows the estimate is the same with them in |
| X16 | Bootstrap | `pnstudy.bootstrap.person_bootstrap`, 2,000 draws, seed 20261122. Each draw takes as many people as the analysis set holds, with replacement, each with all their strata. People without events are in the pool. Events, control sets and the SD are held fixed. All statistics share the same draws | B17. Amendment: "resamples people with all their strata" |
| X17 | Fitting a draw | Each draw maximises the same conditional likelihood by Newton iteration on counts of stratum types (members, exposed members, event exposed or not: 20 types) | 48,000 ConditionalLogit fits would take over an hour. Tested equal to ConditionalLogit (to 1e-7 on the log odds ratio) and to a brute-force maximum (to 1e-5) |
| X18 | Separation and empty draws | If the event is exposed in every informative stratum, or in none, no finite estimate exists. The point estimate is then reported as infinite or zero, with a flag. Such a draw counts as an infinite (or zero) odds ratio and is tallied in `n_draws_separated`. A draw with no informative stratum cannot be fitted; it is left out and tallied in `n_draws_not_fitted` | Task: handle and count them |
| X19 | Percentiles | `bootstrap.percentile_interval` when all draws are finite. If a draw is infinite, the lower bound is the largest draw at or below the percentile and the upper bound the smallest at or above it | No arithmetic on infinity |
| X20 | Wide interval | Level 0.996: percentiles 0.2 and 99.8 of the same draws | Amendment: "widened to 99.6% for 12 comparisons" |
| X21 | "Lie between 0.5 and 2.0" | Lower bound at least 0.5 and upper bound at most 2.0, on unrounded numbers | Closed range, as in Module F |
| X22 | "Excludes 1" | Lower bound of the 99.6% interval above 1, or upper bound below 1 | - |
| X23 | Both rules met | "Counts against" stands | The falsifier takes precedence, as fixed for Q5 in Module E |
| X24 | A model without an interval | The verdict cannot be "supports". "Counts against" is still possible from the other models. Otherwise "not settled" | "Supports" needs all 12 intervals |
| X25 | Gate | At least 100 events with a control, from at least 30 people with such an event. If not met: verdict "not run: too few events"; only `n6_counts.csv`, the verdict file and `run_info.csv` are written | Amendment |
| X26 | Cells under 10 people | An odds-ratio row rests on the people with at least one stratum where the exposure varies (`n_people`). An alarm-share row rests on the people with a used stratum. A count row rests on the people in its denominator. Under 10, every statistic of the row is blank and the note says so | Amendment 1.4; task rule 4 |
| X27 | Alarm shares | Share of event weeks, and of control weeks, with an alarm, over the strata used in that model. A control week matched to two events counts twice | Matches what the model sees |
| X28 | Direction of controls and rule of work 2 | Controls come from before and after the event. Thresholds are forward-only: the alarm baseline is the previous term. The B16 SD and r are the registered constants | The amendment asks for the nearest weeks and sets no direction. A two-sided reference set also guards against a time trend in the alarm rate |

One addition, not in the amendment: a sensitivity run with an exact week of term (see deviations, item 1). It is labelled and is not used by the verdict.

## Outputs (aggregate only, in `<out>/N6_crossover/`)

- `n6_odds_ratios.csv`: 12 rows. Odds ratio, 95% and 99.6% intervals, people, events used, events with variation, events dropped for no variation or unknown exposure, control weeks, controls per event, alarm share in event and control weeks, bootstrap counts (not fitted, separated), and the two rule flags.
- `n6_alarm_shares.csv`: 24 rows. Alarm share with its interval, by feature, timing and week type.
- `n6_counts.csv`: 11 rows. Events per person, share of events dropped, event rate, controls per event, share of events by phase, each with an interval, the people count and the raw numerator and denominator.
- `n6_sensitivity_exact_week.csv`: the 12 odds ratios with an exact week of term. Not used by the verdict.
- `n6_verdict.md`: the verdict, the gate counts, the rule, the deciding numbers and the tables. Written by the code.
- `run_info.csv`: start, end, module SHA-256, n_boot, seed, SHA-256 of each input, the B16 SD, two aggregate input checks, versions, peak memory.
- No file has an ID column. The code refuses to write a table that has one, or that holds a statistic on fewer than 10 people.

## Checks on simulated data (frozen code)

Test file: 29 tests, 29 passed, 0 failed, 80 seconds (2026-11-27T04:20Z, at the frozen hash). Bootstrap draws in tests: 200 or fewer.
The replicate study below is `python -m pnstudy.explore_crossover --sim-checks --n-boot 2000 --sim-reps 10`, run 2026-11-27T01:46Z to 01:54Z at the frozen hash. Its table is `sim_checks/sim_checks.csv` in the tar file.

| Required check | Test | Result |
|---|---|---|
| (a) A planted effect is recovered and the rule returns "counts against" | `test_planted_odds_ratio_2_is_recovered_and_counts_against`, `test_planted_effect_in_the_week_before_is_found_at_that_timing` | Passed. Replicate study A (odds ratio 2 on sleep, same week; 120 people; about 470 events): geometric mean 2.14 over 10 replicates (range 1.77 to 2.63). 10 of 10 95% intervals and 10 of 10 99.6% intervals lie above 1. 10 of 10 verdicts are "counts against" |
| (b) With no effect the rule returns "supports" | `test_no_effect_supports_the_reading`, `test_no_effect_at_the_real_size_supports_in_at_least_9_of_10_replicates` | Passed. Replicate study B (178 people, about 130 answered weeks each, chance rises only, no link): all 12 intervals inside 0.5 to 2.0 in 9 of 10 replicates. Verdicts: 9 "supports", 1 "counts against" (a chance exclusion of 1 at 99.6%) |
| Calendar confound | `test_calendar_confound_is_removed_by_matching_but_not_without_it` | Passed. Replicate study D (sedentary time +5 SD and rise odds x6 in every exam week, no within-person link): matched odds ratio 1.00 (range 0.76 to 1.30), 10 of 10 intervals include 1. Unmatched odds ratio 3.82 (3.20 to 4.26) |
| (c) Forward-only where required | `test_alarm_thresholds_and_events_use_earlier_weeks_only` | Passed. Changing every later feature value and answer leaves earlier alarms and events unchanged. A week is never in its own baseline. The B16 SD reads pre-remote answers only |
| (d) No ID column; cells under 10 blank | `test_rows_under_ten_people_are_blank_and_no_id_is_written`, `test_gate_too_few_events_writes_counts_only` | Passed. A feature known for 6 people gives blank rows and blocks "supports". Too few events gives "not run: too few events" and counts only |
| (e) `--simulate` runs end to end | `test_simulate_entry_point_runs_end_to_end` | Passed. The written verdict equals the rule applied to the written table |

Other tests: registered library hashes; real dtypes of the simulated tables; break positions on the calendar; events, alarms and controls against brute-force passes; tie rule; Newton solver against ConditionalLogit and a brute-force maximum; separation; intervals with infinite draws; the bootstrap equals a hand replay of `person_bootstrap`'s draws; the verdict rule on constructed tables; refusal on a hash mismatch.

Further replicate results (10 replicates each, 2,000 draws):

| Study | Setting | Result |
|---|---|---|
| C | No effect, 178 people, about 300 events | "Supports" in 2 of 10. "Not settled" in 7. "Counts against" in 1 |
| C | No effect, 178 people, about 150 events | "Supports" in 0 of 10. "Not settled" in 10 |
| E | Sedentary time +5 SD and rise odds x6 in week 5 of every term, no within-person link | Matched odds ratio 2.79 (2.08 to 3.84); 0 of 10 intervals include 1. Exact-week sensitivity 1.07 (0.80 to 1.57). Unmatched 3.53 |

One `--simulate` run (178 simulated people, no link, 2,000 draws): 564 events, 559 kept from 158 people, verdict "supports the reading". Two runs gave byte-identical tables.

## Known limits

- **A match within one week leaves room for the calendar.** A calendar effect confined to a single week of term is not removed (study E). Exam weeks and break weeks are matched on their phase and are safe (study D). The exact-week sensitivity run is written beside the main table for this reason. If the main result is "counts against" and the sensitivity run is not, the calendar is the likely cause.
- **"Supports" needs many events.** With no effect at all, the rule returned "supports" in 9 of 10 runs at about 500 to 600 events (one run had 1,420), in 2 of 10 at about 300, and in 0 of 10 at about 150. The simulated alarm rate was about 19% of control weeks. With fewer events or rarer alarms, "not settled" is the expected result even if nothing is there.
- **False "counts against".** One of ten no-effect runs gave it. The nominal rate for 12 intervals at 99.6% is at most 5%. Ten runs cannot separate 5% from 10%. With 2,000 draws each 99.6% bound rests on four or five draws.
- The simulated event rate (2.8% of evaluable weeks) and alarm rate come from the simulator, not from the data. The real counts decide the power.
- The integer score makes the event rule a step function. A rise must exceed 1.96 x SD x 0.670 points. At the registered SD of 2.5305 that is 3.32 points, so a rise of 4 or more. Below an SD of 2.286 a rise of 3 would count. One simulated replicate fell there (SD 2.25) and had 1,420 kept events.
- The bootstrap holds events, control sets and the SD fixed. It reflects which people are in the sample.
- Control weeks need not be evaluable (X6). A control can be a high week that follows a long gap.
- Each model has one exposure. Alarms in neighbouring weeks are correlated, so an effect in one timing can show weakly in the other.
- Term and phase are calendar facts, not enrolment (as in Module E).
- A person's first term with data has no alarm, so events there have an unknown exposure.

## Freeze

Frozen 2026-11-27T01:46:17Z. No code change after that time.

| File | SHA-256 |
|---|---|
| `src/pnstudy/explore_crossover.py` | `66e2c3ac2f49b36fff2c1e4210d0d262787936284f14eef50451da78acb4fc86` |
| `tests/test_explore_crossover.py` | `e973923a959a8caa47f2687a01fa0349a120dc599926b382368b90eb8062dea4` |

## Real run

```
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PYTHONPATH=<repo>/src python -m pnstudy.explore_crossover --derived <folder with person_week.parquet, person_day.parquet, phq4_answers.parquet, calendar_terms.csv> --out <output folder> --n-boot 2000
```

- The module only reads from `--derived`. It writes six files to `<output folder>/N6_crossover/`.
- It stops with a message, and writes nothing, if a parquet file does not match its registered hash.
- Expected time: under 1 minute. The simulated run of the same size took 17 seconds on a busy machine.
- Expected peak memory: about 350 MB (343 MB in the simulated run). The code uses one thread for almost all of the time.
- Check `run_info.csv` after the run: the B16 SD should read 2.5305, and the calendar and first-answer checks should read 0.
