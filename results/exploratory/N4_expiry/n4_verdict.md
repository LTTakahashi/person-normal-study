# N4 verdict: expiry ages for multi-week baselines (Amendment 2, exploratory)

**Verdict: supports the reading.** Both place-feature upper bounds are below 26 weeks and the PHQ-4 lower bound is above 26 weeks.

Rule (Amendment 2, N4, at L = 4, shared calendar removed by B14). Supports the reading: the upper bounds for locations visited and for distance are below 26 weeks, and the lower bound for the PHQ-4 is above 26 weeks. Counts against the reading: the lower bound for either place feature is above 26 weeks, or the upper bound for the PHQ-4 is below 26 weeks. Any other result is not settled.

The expiry age A(L) is the first gap at which the slope of the target week on the baseline mean is below 0.5 for 4 consecutive gaps (gaps 1 to 156). Intervals are the 2.5th and 97.5th percentile of the ages over 2000 person-bootstrap draws; "beyond 156" counts as larger than any number.

## Deciding numbers

| Series | A(4), weeks | 95% interval | draws beyond 156 | people | slope at gap 1 | gap 13 | gap 26 | gap 52 |
|---|---|---|---|---|---|---|---|---|
| Locations visited | 6 | 5 to 8 | 0.000 | 165 | 0.791 (0.766 to 0.813) | 0.357 (0.289 to 0.416) | 0.298 (0.239 to 0.354) | 0.196 (0.092 to 0.283) |
| Distance travelled | 11 | 7 to 21 | 0.000 | 165 | 0.805 (0.770 to 0.830) | 0.480 (0.404 to 0.537) | 0.448 (0.375 to 0.504) | 0.367 (0.290 to 0.421) |
| PHQ-4 total (Module B main set) | beyond 156 | 85 to beyond 156 | 0.910 | 178 | 0.874 (0.839 to 0.903) | 0.755 (0.675 to 0.820) | 0.715 (0.627 to 0.789) | 0.674 (0.563 to 0.766) |

## Beside: shared calendar kept (does not decide)

The same rule on the series without B14 gives: supports the reading (both place-feature upper bounds are below 26 weeks and the PHQ-4 lower bound is above 26 weeks).

| Series | A(4), weeks | 95% interval | draws beyond 156 | people | slope at gap 1 | gap 13 | gap 26 | gap 52 |
|---|---|---|---|---|---|---|---|---|
| Locations visited | 15 | 7 to 17 | 0.000 | 165 | 0.856 (0.848 to 0.864) | 0.510 (0.482 to 0.537) | 0.428 (0.393 to 0.463) | 0.181 (0.120 to 0.235) |
| Distance travelled | 9 | 7 to 14 | 0.000 | 165 | 0.835 (0.809 to 0.855) | 0.446 (0.375 to 0.502) | 0.414 (0.351 to 0.464) | 0.158 (0.068 to 0.227) |
| PHQ-4 total (Module B main set) | beyond 156 | 78 to beyond 156 | 0.834 | 178 | 0.871 (0.835 to 0.900) | 0.746 (0.663 to 0.812) | 0.709 (0.621 to 0.783) | 0.660 (0.554 to 0.748) |

## All expiry ages

| Series | calendar | L | A(L), weeks | 95% interval | people | last gap read |
|---|---|---|---|---|---|---|
| PHQ-4 total (Module B main set) | removed_B14 | 1 | beyond 156 | 25 to beyond 156 | 178 | 156 |
| PHQ-4 total (Module B main set) | removed_B14 | 4 | beyond 156 | 85 to beyond 156 | 178 | 156 |
| PHQ-4 total (Module B main set) | removed_B14 | 8 | beyond 156 | beyond 156 to beyond 156 | 178 | 156 |
| PHQ-4 total (Module B main set) | removed_B14 | 13 | beyond 156 | beyond 156 to beyond 156 | 178 | 156 |
| Sleep duration | removed_B14 | 1 | 8 | 5 to 17 | 166 | 156 |
| Sleep duration | removed_B14 | 4 | 15 | 8 to 52 | 166 | 156 |
| Sleep duration | removed_B14 | 8 | 30 | 9 to 120 | 166 | 156 |
| Sleep duration | removed_B14 | 13 | 37 | 10 to beyond 156 | 166 | 156 |
| Phone-unlock time | removed_B14 | 1 | 142 | 31 to beyond 156 | 166 | 156 |
| Phone-unlock time | removed_B14 | 4 | beyond 156 | 100 to beyond 156 | 166 | 156 |
| Phone-unlock time | removed_B14 | 8 | beyond 156 | 134 to beyond 156 | 166 | 156 |
| Phone-unlock time | removed_B14 | 13 | beyond 156 | 140 to beyond 156 | 166 | 156 |
| Number of unlocks | removed_B14 | 1 | 52 | 34 to 79 | 166 | 156 |
| Number of unlocks | removed_B14 | 4 | 75 | 42 to 129 | 166 | 156 |
| Number of unlocks | removed_B14 | 8 | 89 | 52 to beyond 156 | 166 | 156 |
| Number of unlocks | removed_B14 | 13 | 123 | 57 to beyond 156 | 166 | 156 |
| Sedentary time | removed_B14 | 1 | 14 | 8 to 19 | 166 | 156 |
| Sedentary time | removed_B14 | 4 | 36 | 25 to 55 | 166 | 156 |
| Sedentary time | removed_B14 | 8 | 43 | 32 to beyond 156 | 166 | 156 |
| Sedentary time | removed_B14 | 13 | 53 | 35 to beyond 156 | 166 | 156 |
| Distance travelled | removed_B14 | 1 | 5 | 3 to 6 | 165 | 156 |
| Distance travelled | removed_B14 | 4 | 11 | 7 to 21 | 165 | 156 |
| Distance travelled | removed_B14 | 8 | 35 | 11 to 39 | 165 | 156 |
| Distance travelled | removed_B14 | 13 | 38 | 31 to beyond 156 | 165 | 156 |
| Locations visited | removed_B14 | 1 | 4 | 3 to 5 | 166 | 156 |
| Locations visited | removed_B14 | 4 | 6 | 5 to 8 | 165 | 156 |
| Locations visited | removed_B14 | 8 | 7 | 6 to 10 | 165 | 156 |
| Locations visited | removed_B14 | 13 | 9 | 6 to 14 | 165 | 156 |
| PHQ-4 total (Module C main set, within platform; beside) | removed_B14 | 1 | beyond 156 | 19 to beyond 156 | 166 | 156 |
| PHQ-4 total (Module C main set, within platform; beside) | removed_B14 | 4 | beyond 156 | 84 to beyond 156 | 166 | 156 |
| PHQ-4 total (Module C main set, within platform; beside) | removed_B14 | 8 | beyond 156 | 152 to beyond 156 | 166 | 156 |
| PHQ-4 total (Module C main set, within platform; beside) | removed_B14 | 13 | beyond 156 | beyond 156 to beyond 156 | 166 | 156 |
| PHQ-4 total (Module B main set) | kept | 1 | 86 | 18 to beyond 156 | 178 | 156 |
| PHQ-4 total (Module B main set) | kept | 4 | beyond 156 | 78 to beyond 156 | 178 | 156 |
| PHQ-4 total (Module B main set) | kept | 8 | beyond 156 | 147 to beyond 156 | 178 | 156 |
| PHQ-4 total (Module B main set) | kept | 13 | beyond 156 | beyond 156 to beyond 156 | 178 | 156 |
| Sleep duration | kept | 1 | 7 | 4 to 14 | 166 | 156 |
| Sleep duration | kept | 4 | 13 | 8 to 40 | 166 | 156 |
| Sleep duration | kept | 8 | 27 | 8 to 103 | 166 | 156 |
| Sleep duration | kept | 13 | 36 | 9 to beyond 156 | 166 | 156 |
| Phone-unlock time | kept | 1 | 74 | 21 to 142 | 166 | 156 |
| Phone-unlock time | kept | 4 | 134 | 58 to beyond 156 | 166 | 156 |
| Phone-unlock time | kept | 8 | 139 | 84 to beyond 156 | 166 | 156 |
| Phone-unlock time | kept | 13 | 151 | 98 to beyond 156 | 166 | 156 |
| Number of unlocks | kept | 1 | 36 | 29 to 43 | 166 | 156 |
| Number of unlocks | kept | 4 | 41 | 33 to 53 | 166 | 156 |
| Number of unlocks | kept | 8 | 43 | 35 to 57 | 166 | 156 |
| Number of unlocks | kept | 13 | 46 | 35 to 62 | 166 | 156 |
| Sedentary time | kept | 1 | 13 | 8 to 18 | 166 | 156 |
| Sedentary time | kept | 4 | 29 | 24 to 32 | 166 | 156 |
| Sedentary time | kept | 8 | 31 | 27 to 37 | 166 | 156 |
| Sedentary time | kept | 13 | 33 | 28 to 39 | 166 | 156 |
| Distance travelled | kept | 1 | 6 | 5 to 7 | 165 | 156 |
| Distance travelled | kept | 4 | 9 | 7 to 14 | 165 | 156 |
| Distance travelled | kept | 8 | 13 | 8 to 26 | 165 | 156 |
| Distance travelled | kept | 13 | 25 | 12 to 30 | 165 | 156 |
| Locations visited | kept | 1 | 7 | 6 to 7 | 166 | 156 |
| Locations visited | kept | 4 | 15 | 7 to 17 | 165 | 156 |
| Locations visited | kept | 8 | 23 | 15 to 26 | 165 | 156 |
| Locations visited | kept | 13 | 25 | 22 to 28 | 165 | 156 |
| PHQ-4 total (Module C main set, within platform; beside) | kept | 1 | 114 | 17 to beyond 156 | 166 | 156 |
| PHQ-4 total (Module C main set, within platform; beside) | kept | 4 | beyond 156 | 68 to beyond 156 | 166 | 156 |
| PHQ-4 total (Module C main set, within platform; beside) | kept | 8 | beyond 156 | 131 to beyond 156 | 166 | 156 |
| PHQ-4 total (Module C main set, within platform; beside) | kept | 13 | beyond 156 | beyond 156 to beyond 156 | 166 | 156 |

Sets: n4_people_b4_pool = 218, n4_people_moduleB_main = 178, n4_people_moduleC_main = 166, n4_people_moduleC_ios = 149, n4_people_moduleC_android = 17.
The PHQ-4 row on Module C's set is reported beside the deciding row and does not enter the rule.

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
