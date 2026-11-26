# Module D (Q4) — methods

Pre-registration https://osf.io/r346m (registered 2026-11-22 21:32 UTC): Q4 (section 3), B4, B5, B6, B10, B12, B13, B14, B17, B19, B20 (section 4.2),
six features (4.3), Module D analysis (section 6), Q4 verdict rule (section 7), robustness runs and limit 5 (section 8).
Code: `src/pnstudy/module_d.py`; tests: `tests/test_module_d.py`. Data source: Nepal et al., 2024 (doi 10.1145/3643501).

Part 1 (this section, up to "Real run") was written before the real-data run. Nothing in it was changed afterwards.

## What is computed

For each of the six features (sleep duration, phone-unlock time, number of unlocks, sedentary time, distance travelled,
locations visited), paired with the PHQ-4 total (first answer of the ISO week, items summed; B2, B3), on person-weeks where both are
present, each variable is split into

    v_itw = mu + P_i (person's mean) + T_it (term's departure from the person's mean) + W_itw (week's departure from its term)

with `pnstudy.decompose.three_level` (SHA-256 `447fcbf1…` as registered). Terms are the person_week `term` column (B10: Registrar
calendar, the phase holding most of a week's days, break weeks belong to the term before). Reported per level: variance shares of the
feature and of the PHQ-4 and the level-specific correlation, **descriptive** (exact sample split) and **moment-corrected** (unbalanced
nested ANOVA/ANCOVA; lower-level carry-over subtracted). The verdict uses the moment-corrected values. Everything is done before and
after removing the shared calendar (B14), applied to both the feature and the PHQ-4.

For speed in the bootstrap, `module_d.fast_three_level` recomputes the same quantities on integer codes; a test shows it equals
`decompose.three_level` to 1e-10 (unbalanced data, one-week terms, duplicated people).

## Decisions fixed before the real run

| ID | Decision | Reason |
|---|---|---|
| D1 | Rows: the main set (`flag_person_ge52_answered_weeks`, 178 people), B20 weeks dropped, weeks with a PHQ-4 answer and a valid week for that feature. Each feature has its own row set. | Task and B4 |
| D2 | B12: `flag_week_ge4_sensing_days` and a feature value; for distance and locations visited also at least 4 days with that feature (distance days counted after the B13 cap). | B12 wording |
| D3 | B13: distance rebuilt from person_day (the stored weekly mean is uncapped raw metres): days above 40,075 km set missing, weekly mean of log(1 + metres); the weekly median in the registered sensitivity run. | B13; the table recipe states the stored column is not capped |
| D4 | B14: `decompose.remove_shared_calendar(..., cohort, ISO week, min_others=20)` (library default is 5). Pool: for each variable, all of its valid weeks among the B4 people (218), B20 weeks dropped, not only the rows paired with the other variable. The calendar is computed once and held fixed in the bootstrap. In the iOS-only run it is recomputed within the iOS-only people. | B14 says "other students"; the broadest valid pool gives the least noisy calendar; within-platform for the platform run (B19) |
| D5 | Criterion 4 (term-level link falls by at least half after B14) compares after-B14 with before-B14 computed on the same rows (those with both B14-adjusted values). Criteria 1-3 use all rows before B14. | Like-for-like comparison; B14 can drop weeks with fewer than 20 others |
| D6 | Bootstrap: 2,000 draws resampling people (B17), percentile 95% intervals; one set of draws per feature shared by the three calendar states; seed 20261122 + 101 x feature index. A person drawn twice counts as two people with separate person-terms. | B17 |
| D7 | Rank version (section 8 "rank correlations"): each variable replaced by its average rank over the rows of that state, then the same decomposition (Spearman-type level correlations). Ranks computed once, held fixed in the bootstrap. | Chosen before the run, as the task requires; keeps the three-level structure |
| D8 | Verdict reading. "Strongest features": the two with the largest absolute moment-corrected between-person r before B14 removal. "In size" = absolute value. Every range is decided on the point estimate; intervals are reported beside it. "Falls by at least half" = abs(after) <= 0.5 x abs(before, matched rows). A criterion that cannot be evaluated (a corrected variance <= 0 gives r NaN) counts as not met, both for held and for wrong. If the held conditions and the wrong condition are both met for both features, the falsifier takes precedence and the verdict is "failed". | Section 7 does not say how to treat ties or conflicts; the conservative reading is fixed here |
| D9 | Robustness runs (rank, completers B5, each cohort, iOS-only people, B13 median for distance) use the two features selected in the main run and apply the same rule. They are reported as robustness and do not change the verdict. | Section 8 |
| D10 | Completers: `module_b.completers` (B5, as in Module B D16). Cohorts: `cohort` column (B6). The late-starter sensitivity run (B6) is not repeated if no late starter is in the main set (Module B D19 found none; the run records the count). | B5, B6 |
| D11 | iOS-only: people with `platform_group == "ios_only"` (B19 weekly mode; switchers excluded). | "Platform within iOS only" (task) |

## Simulation evidence (before the real run)

Simulator `module_d.simulate_inputs` (no real data): each variable = shared cohort-term calendar + person + person-term + week parts
with chosen correlations at each level; 178 people, 200 weeks, 11-week terms, 80% answered weeks, 90% sensing weeks; 40 replicates per world
(`module_d.recovery_study`; outputs `results/moduleD/simulation_recovery_*.csv`).

Findings:
1. The moment-corrected level correlations recover the latent values; the descriptive term-level value carries week-level covariance.
   Example, week-link world (latent 0.2 / 0.05 / 0.2): corrected term r 0.043, descriptive 0.089.
2. A strong shared calendar biases the **before-B14** corrected between-person r downward (latent 0.20: mean 0.173; after B14 0.196).
   Cause: the calendar is crossed with people, not nested in them, so the nested correction subtracts calendar variance that
   person means do not contain. The registered rule reads the between-person r before B14, so this bias applies to the verdict.
3. The between-person r has a replicate SD of about 0.07 with 178 people. That is large next to the 0.10-0.30 range.
4. Operating characteristics of the registered rule (share of 40 replicates): plan-like world with a weak calendar (0.25 / 0 / 0, calendar term r 0.5)
   held 0.55, undetermined 0.45; strong calendar (term link larger than between-person) undetermined 1.0; week-link world failed 1.0;
   personal term link 0.3 undetermined 1.0; null world failed 0.10, held 0.025, undetermined 0.875. In the null world, "failed" arises
   when a near-zero term-level r falls below a near-zero week-level r by chance.
5. Coverage of 95% percentile intervals after B14 (20 replicates, 200 draws): 0.85-1.00 across worlds and levels.

Limits: the corrected values assume exchangeable weeks inside a term. The PHQ-4's fast autoregressive part (Module B) leaves some
week covariance in the term component. The PHQ-4 is an integer score with a floor.

## Real run (written after the run; part 1 above is unchanged)

Code frozen 2026-11-22T23:15:05Z (`module_d.py` SHA-256 `2154f7a903d7cdc79b422d693d5d70f61265ed6d6c8e61582dee68132e68c4c6`).
Single run 2026-11-22 23:15:10 to 23:21:42 UTC, peak memory 260 MB, launched from a script that writes aggregates only.
Structural counts: 218 B4 people, 178 in the main set, 0 late starters in the main set, 118 completers in the main set.
Answered main-set weeks: 23,144 (23,092 with a B14 calendar). Paired rows: 22,952 person-weeks for sleep and the phone and activity features,
18,946 for distance (177 people) and 19,005 for locations visited.

**Selection (D8):** the two largest absolute between-person corrected correlations before B14 are sleep duration (-0.118) and locations visited (-0.094).

**Verdict: undetermined.** Held fails: locations visited misses the 0.10-0.30 range, its term-level r (-0.186) exceeds its between-person r in size,
and its week-level r is 0.054. For sleep duration the term-level r grows in size after B14 (-0.036 to -0.072 on matched rows). Wrong fails:
the condition holds for sleep (week 0.050 against term 0.035 in size) but not for locations visited (week 0.054 against term 0.186).
All five robustness runs give undetermined.

Full tables: `results/moduleD/q4_verdict.md`, `three_level.csv`, `variance_shares.csv`, `robustness.csv`, `derived_quantities.csv`, `three_scale_map.png`.
