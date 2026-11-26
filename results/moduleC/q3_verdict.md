# Q3 verdict (Module C)

**Verdict: UNDETERMINED** - held pattern not met (Sleep duration on the wrong side) and at least one feature more than 0.05 below the PHQ-4.

Rule (registration section 7, Q3): held if at one year (gaps 50-54 pooled) sedentary time, distance and locations visited each have a retest below the PHQ-4's and sleep, unlock time and number of unlocks each at or above it; wrong if no feature's one-year retest is more than 0.05 below the PHQ-4's; otherwise undetermined. Point estimates decide; if both conditions hold the falsification rule wins (decision C-V1).

Main set: 166 people (main set without the platform switchers), pooled within-platform Pearson after B13 and B14; PHQ-4 on the same people, pairs rule and calendar removal. Intervals: 2,000-draw person bootstrap, joint draws for the difference.

| Feature | r feature (95% CI) | r PHQ-4 (95% CI) | feature - PHQ-4 (95% CI) | side |
|---|---|---|---|---|
| Sleep duration | 0.275 (0.169 to 0.387) | 0.507 (0.404 to 0.588) | -0.232 (-0.372 to -0.070) | below |
| Phone-unlock time | 0.510 (0.429 to 0.574) | 0.507 (0.404 to 0.588) | +0.003 (-0.118 to +0.130) | at or above |
| Number of unlocks | 0.554 (0.462 to 0.623) | 0.507 (0.404 to 0.588) | +0.046 (-0.079 to +0.167) | at or above |
| Sedentary time | 0.349 (0.285 to 0.404) | 0.507 (0.404 to 0.588) | -0.158 (-0.266 to -0.041) | below |
| Distance travelled | 0.222 (0.168 to 0.261) | 0.507 (0.404 to 0.588) | -0.285 (-0.382 to -0.177) | below |
| Locations visited | 0.149 (0.071 to 0.212) | 0.507 (0.404 to 0.588) | -0.358 (-0.469 to -0.238) | below |

Features more than 0.05 below the PHQ-4: 4 of 6.

## Robustness runs (reported, not deciding)

| Run | verdict under the same rule | reason |
|---|---|---|
| completers (B5) | undetermined | held pattern not met (Sleep duration, Phone-unlock time on the wrong side) and at least one feature more than 0.05 below the PHQ-4 |
| cohort 2017 (B6) | undetermined | held pattern not met (Sleep duration, Phone-unlock time, Number of unlocks on the wrong side) and at least one feature more than 0.05 below the PHQ-4 |
| cohort 2018 (B6) | undetermined | held pattern not met (Sleep duration on the wrong side) and at least one feature more than 0.05 below the PHQ-4 |
| pre-remote weeks only (B9) | undetermined | held pattern not met (Sleep duration on the wrong side) and at least one feature more than 0.05 below the PHQ-4 |
| distance weekly median (B13) | undetermined | held pattern not met (Sleep duration on the wrong side) and at least one feature more than 0.05 below the PHQ-4 |

## Run

- started: 2026-11-22 22:46:21 UTC
- finished: 2026-11-22 22:47:01 UTC
- n_boot: 2000
- seed: 20261122
- n_people_main_within: 166
- n_people_ios: 149
- n_people_android: 17
- n_people_switchers: 12
- n_people_completers: 106
- n_people_cohort_2017: 79
- n_people_cohort_2018: 87
- n_people_b4_pool: 218
- valid_weeks_sleep_duration: 30872
- resid_weeks_sleep_duration: 30817
- valid_weeks_unlock_duration_ep_0: 30872
- resid_weeks_unlock_duration_ep_0: 30817
- valid_weeks_unlock_num_ep_0: 30872
- resid_weeks_unlock_num_ep_0: 30817
- valid_weeks_act_still_ep_0: 30872
- resid_weeks_act_still_ep_0: 30817
- valid_weeks_loc_dist_ep_0: 24682
- resid_weeks_loc_dist_ep_0: 24645
- valid_weeks_loc_visit_num_ep_0: 24756
- resid_weeks_loc_visit_num_ep_0: 24719
- valid_weeks_phq4: 24277
- resid_weeks_phq4: 24216
- distance_days_above_cap: 49
- module_c_sha256: 4d5375927824f5f9913b21c5bbe7aa34f25836dc83f70dc29754a88b5e279439

Limit (registration section 8, item 6): the self-similarity rate stays near 1 under pure drift; it measures distinctiveness, not stability of level.
