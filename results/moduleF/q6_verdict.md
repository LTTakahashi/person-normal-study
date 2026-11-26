# Q6 verdict: how many questionnaires can sensing save?

**Verdict: UNDETERMINED** (pre-registration section 7, Q6): neither rule is met (missed: loss4_in_0.02_0.03).

Analysis set: 178 people with at least 52 answered weeks (B4) and a scored target week; post-commencement weeks dropped (B20); label PHQ-4 total (first answer of the ISO week) >= 3 (B8). Answers thinned to one every k answered weeks, every phase offset run and averaged. Fitting part: first 60% of each person's answered weeks; scored part: the last 40%. Intervals: 2,000-draw person bootstrap, joint draws for every quantity (B17).

## Conditions of the rule (point estimates, closed ranges; 95% joint-draw intervals)

| condition | value | result |
|---|---|---|
| loss(4) = BA(weekly) - BA(every 4) in 0.02-0.03 | 0.030 [0.022, 0.039] | missed |
| loss(13) in 0.03-0.06 | 0.057 [0.046, 0.068] | hit |
| recovery(13) < 0.25 (held rule) | -0.166 [-0.272, -0.078] | hit |
| recovery(13) > 0.5 (we are wrong) | -0.166 [-0.272, -0.078] | no |
| interval of loss(13) includes zero (recovery undefined) | 0.057 [0.046, 0.068] | no |

## Balanced accuracy by answer budget (main run)

| k | prompts per year | BA without sensing | BA with sensing | sensing gain |
|---|---|---|---|---|
| 1 | 38.7 | 0.835 [0.814, 0.856] | 0.833 [0.812, 0.855] | -0.002 [-0.005, 0.001] |
| 2 | 19.3 | 0.817 [0.793, 0.841] | 0.818 [0.794, 0.841] | 0.001 [-0.003, 0.004] |
| 4 | 9.7 | 0.805 [0.779, 0.830] | 0.800 [0.773, 0.827] | -0.005 [-0.008, -0.002] |
| 8 | 4.8 | 0.790 [0.763, 0.817] | 0.785 [0.756, 0.812] | -0.006 [-0.010, -0.002] |
| 13 | 3.0 | 0.779 [0.750, 0.807] | 0.769 [0.741, 0.797] | -0.009 [-0.014, -0.005] |
| 26 | 1.5 | 0.756 [0.727, 0.784] | 0.748 [0.720, 0.776] | -0.007 [-0.013, -0.002] |

## Robustness runs (k = 1, 4, 13)

| run | status | people | loss(4) | loss(13) | recovery(13) |
|---|---|---|---|---|---|
| completers_B5 | registered | 118 | 0.030 [0.020, 0.039] | 0.056 [0.043, 0.071] | -0.182 [-0.322, -0.064] |
| cohort_2017 | registered | 87 | 0.027 [0.016, 0.038] | 0.052 [0.036, 0.068] | -0.148 [-0.326, -0.027] |
| cohort_2018 | registered | 91 | 0.027 [0.016, 0.039] | 0.057 [0.041, 0.072] | -0.249 [-0.458, -0.111] |
| pre_remote_weeks | registered | 178 | 0.036 [0.025, 0.048] | 0.073 [0.058, 0.088] | -0.019 [-0.139, 0.086] |
| distance_weekly_median_B13 | registered | 178 | 0.030 [0.022, 0.039] | 0.057 [0.046, 0.068] | -0.158 [-0.275, -0.064] |
| shared_calendar_removed_B14 | EXPLORATORY | 178 | 0.030 [0.022, 0.039] | 0.057 [0.046, 0.068] | -0.086 [-0.169, -0.010] |

## Run record

- module_f.py sha256: 0d8ede6e0538f6a395f1b37dc7ad7c30b6229cdd00e4e5ead7fc5f03cdcb7485
- real run start (UTC): 2026-11-22T22:43:41Z
- real run end (UTC): 2026-11-22T22:44:43Z
- people in main set scored: 178
- completers (B5) in main set: 118
- bootstrap: 2000 person draws, seed 20261122
