# N5 verdict: headroom, out of sample (Amendment 2, exploratory)

**Verdict: supports the reading.** The upper bound is below 0.10.

Rule (Amendment 2, N5). The quantity is r(iii) minus r of the better of (i) and (ii), the better one chosen on the fitting part. Supports the reading: the upper bound is below 0.10. Counts against the reading: the lower bound is above 0.10. Any other result is not settled.

## Deciding numbers

- r(iii) - r(better): 0.038 (95% interval 0.011 to 0.067).
- People with a scored same-week pair: 177. Scored weeks with a pair: 2696. Scored weeks for the history predictor: 9330.
- Better of (i) and (ii) on the fitting part: statespace_one_step (Pearson r on fitting-part targets: EWM 0.7821, state-space 0.7927).
- EWM weight chosen on the fitting part: 0.40.
- State-space parameters fitted on the fitting parts only: var_u = 6.506e-06, var_a = 3.756, var_s = 1.733, var_e = 0.9844, phi_a = 0.9937, phi_s = 0.7064 (178 people, 13814 answers; converged: True; at bound: var_u).

## Predictors

| Predictor | weeks | r (95% interval) | R-squared = r squared | skill R-squared | weeks | people |
|---|---|---|---|---|---|---|
| ewm_level | all_scored_weeks | 0.811 (0.761 to 0.852) | 0.659 (0.580 to 0.726) | 0.652 (0.569 to 0.722) | 9330 | 178 |
| ewm_level | scored_weeks_with_pair | 0.832 (0.772 to 0.873) | 0.692 (0.596 to 0.762) | 0.687 (0.584 to 0.759) | 2696 | 177 |
| statespace_one_step | all_scored_weeks | 0.819 (0.770 to 0.858) | 0.670 (0.592 to 0.736) | 0.670 (0.592 to 0.735) | 9330 | 178 |
| statespace_one_step | scored_weeks_with_pair | 0.838 (0.780 to 0.877) | 0.703 (0.608 to 0.770) | 0.702 (0.607 to 0.769) | 2696 | 177 |
| same_week_second_answer | scored_weeks_with_pair | 0.857 (0.811 to 0.891) | 0.734 (0.657 to 0.795) | 0.711 (0.617 to 0.783) | 2696 | 177 |

## Differences (paired person bootstrap)

| Quantity | estimate (95% interval) | people | decides |
|---|---|---|---|
| r(iii) - r(better of i and ii); history scored on all scored weeks | 0.038 (0.011 to 0.067) | 177 | yes |
| r(iii) - r(better of i and ii); both on scored weeks with a same-week pair | 0.018 (0.000 to 0.045) | 177 | no |
| r(iii) - r(ewm_level); history on all_scored_weeks | 0.045 (0.019 to 0.075) | 177 | no |
| r(iii) - r(ewm_level); history on scored_weeks_with_pair | 0.024 (0.005 to 0.054) | 177 | no |
| r(iii) - r(statespace_one_step); history on all_scored_weeks | 0.038 (0.011 to 0.067) | 177 | no |
| r(iii) - r(statespace_one_step); history on scored_weeks_with_pair | 0.018 (0.000 to 0.045) | 177 | no |
| headroom: r(iii) as the largest R-squared - R-squared(better of i and ii); all scored weeks | 0.186 (0.145 to 0.235) | 177 | no |
| headroom: r(iii) as the largest R-squared - R-squared(better of i and ii); scored weeks with a pair | 0.154 (0.115 to 0.211) | 177 | no |
| r(statespace_one_step) - r(ewm_level); all scored weeks | 0.007 (0.005 to 0.011) | 178 | no |

Notes.
- (iii) is the correlation of the first and second answer of the same ISO week, on scored weeks only. It is the reliability of one answer, the largest R-squared any predictor of a single answer can reach. The headroom rows set it against the R-squared of the history predictor.
- The state-space model and the EWM weight are fitted once. The bootstrap resamples people with both held fixed, so the intervals leave out refitting variance.
- Every scored prediction uses only answers from earlier weeks of the same person.

## Run record

- data: real tables (registered build)
- amendment: https://osf.io/rf97d (SHA-256 2431c8cdba107d944c6afbced142364ca625d6637f1bbe4bc7cc6924ca6c589f)
- started_utc: 2026-11-27T04:25:38Z
- finished_utc: 2026-11-27T04:25:55Z
- seconds: 16.9
- peak_memory_mb: 336.6
- module_sha256: 81082340cf635944e90acdd2fe7df02cd3c055b08bbd29e7ad3ddefdae0b5c80
- n_boot: 2000
- seed: 20261122
- registered_hash_check: passed
- sha256_person_week.parquet: a3f959e6801084da742f463d82119bf423eeba448bb6596f25eb3ec383f7103b
- sha256_person_day.parquet: 56311df8a21a26deb51d4f7142bd05a385a583dc0f57b6cb76a274ddebcdc62a
- sha256_phq4_answers.parquet: de3900409b579154ce1691cf136ceee032b2907affa8ecbc6ecd5a3c201092a6
- sha256_calendar_terms.csv: 3016bcf8df0dfb768c2b9fd9907d54f4294eff9184a6b5f0859b2b13f7a9f39b
- python: 3.11.17
- numpy: 2.4.6
- pandas: 2.3.3
