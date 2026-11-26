# Q5 verdict: when the context moves, does a deviation keep its meaning?

Pre-registration https://osf.io/r346m, section 7 (Q5). Main set: people with >= 52 answered weeks (178 people), weeks after commencement dropped (B20).

Real-data run: started 2026-11-22T22:43:52Z, finished 2026-11-22T22:44:07Z; module_e.py sha256 2ef8de876754e0e26e25f9a52c971a7336b3635323091aff92ae01a87fb0e720; input hashes match the registration: True; n_boot 2000, seed 20261122, r(one week) 0.7758127774047915.

**Verdict: HELD**

| Component | Rule | Estimate | 95% interval | People | Met |
|---|---|---|---|---|---|
| Share flagged on >= 1 place-and-movement feature (spring 2020) | > 0.60 | 0.966 (142/147) | 0.932 to 0.993 | 147 | yes |
| Share with a reliable rise (any spring RCI > 1.96) | < 0.25 | 0.245 (36/147) | 0.178 to 0.318 | 147 | yes |
| Features with max/min absolute period slope >= 2 | >= 4 of 6 | 5 of 6 | - | 178 | yes |
| Features whose three period differences all have intervals including 0 (falsifier) | >= 4 of 6 | 1 of 6 | - | 178 | no |

Held conditions met: yes; falsifier met: no (if both were met the falsifier would take precedence; rule fixed before the run).

## Period slopes per feature (main set)

| Feature | Pre-remote | Remote | Post-return | max/min | All 3 differences include 0 |
|---|---|---|---|---|---|
| Sleep duration | -0.090 (-0.126 to -0.054; n=178) | -0.055 (-0.096 to -0.016; n=171) | 0.011 (-0.057 to 0.079; n=71) | 8.53 | no |
| Phone-unlock time | -0.007 (-0.044 to 0.032; n=178) | 0.100 (0.058 to 0.141; n=171) | -0.035 (-0.120 to 0.064; n=71) | 13.36 | no |
| Number of unlocks | 0.071 (0.038 to 0.105; n=178) | -0.022 (-0.075 to 0.032; n=171) | 0.012 (-0.064 to 0.078; n=71) | 6.11 | no |
| Sedentary time | 0.109 (0.079 to 0.141; n=178) | 0.072 (0.037 to 0.107; n=171) | 0.126 (0.056 to 0.192; n=71) | 1.75 | yes |
| Distance travelled | -0.136 (-0.177 to -0.098; n=177) | -0.027 (-0.058 to 0.005; n=147) | -0.107 (-0.232 to -0.008; n=48) | 5.06 | no |
| Locations visited | 0.098 (0.069 to 0.131; n=177) | -0.029 (-0.098 to 0.043; n=148) | -0.039 (-0.140 to 0.058; n=48) | 3.40 | no |

Slopes are PHQ-4 points per one SD of the feature's departure from the person's term mean (the SD is a fixed constant per feature, so ratios and interval signs equal those of the raw slopes). Intervals: 2,000-draw person bootstrap, joint draws across periods.

## No-change floors (simulated data, section 8 limit 7)

- Per-week floor for a 10-week baseline (analytic, iid normal): 0.089 (the registered 8.9%).
- Matched to the main common set (147 people, their valid-week counts), between-feature correlation 0.0, AR(1) phi 0.0: share flagged on >= 1 place feature with no change = 0.812 (2.5-97.5% of replicates 0.755 to 0.871); per-week rate 0.092.
- Matched to the main common set (147 people, their valid-week counts), between-feature correlation 0.0, AR(1) phi 0.3: share flagged on >= 1 place feature with no change = 0.852 (2.5-97.5% of replicates 0.803 to 0.898); per-week rate 0.118.
- Matched to the main common set (147 people, their valid-week counts), between-feature correlation 0.3, AR(1) phi 0.0: share flagged on >= 1 place feature with no change = 0.798 (2.5-97.5% of replicates 0.735 to 0.857); per-week rate 0.092.
- Matched to the main common set (147 people, their valid-week counts), between-feature correlation 0.3, AR(1) phi 0.3: share flagged on >= 1 place feature with no change = 0.841 (2.5-97.5% of replicates 0.789 to 0.898); per-week rate 0.117.
- Matched to the main common set (147 people, their valid-week counts), between-feature correlation 0.6, AR(1) phi 0.0: share flagged on >= 1 place feature with no change = 0.760 (2.5-97.5% of replicates 0.694 to 0.816); per-week rate 0.092.
- Matched to the main common set (147 people, their valid-week counts), between-feature correlation 0.6, AR(1) phi 0.3: share flagged on >= 1 place feature with no change = 0.804 (2.5-97.5% of replicates 0.748 to 0.864); per-week rate 0.117.
- Reliable-rise rate with no change (four simulated worlds, r1 = 0.776, 12 spring answers): 0.238 to 0.263.

## Registered robustness runs (verdict components)

| Run | People | Alarm share (place) | Rise share | Features ratio >= 2 | Features all diffs include 0 | Verdict by rule |
|---|---|---|---|---|---|---|
| main | 178 | 0.966 (142/147) | 0.245 (36/147) | 5 | 1 | held |
| B4 (all with an answer) | 218 | 0.966 (144/149) | 0.242 (36/149) | 5 | 1 | held |
| completers (B5) | 118 | 0.964 (106/110) | 0.245 (27/110) | 5 | 2 | held |
| cohort 2017 | 87 | 0.945 (69/73) | 0.192 (14/73) | 0 | 0 | undetermined |
| cohort 2018 | 91 | 0.986 (73/74) | 0.297 (22/74) | 6 | 1 | undetermined |
| distance weekly median (B13) | 178 | 0.966 (142/147) | 0.245 (36/147) | 5 | 1 | held |

Cohort 2017 has no post-return weeks before its commencement (13 Jun 2021), so its post-return slopes are empty and its period components cannot be evaluated.

EXPLORATORY rows (not registered) are labelled in the CSV files: B14-adjusted slopes and y1 restricted to pre-remote weeks.
