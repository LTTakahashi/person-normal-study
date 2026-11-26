# Q4 verdict (Module D): who, which term, or which week?

**Verdict: UNDETERMINED** under the registered rule (section 7, Q4).

Analysis set: main set of 178 people (>= 52 answered weeks, B4), post-commencement weeks dropped (B20), person-weeks with a PHQ-4 answer and a valid feature week (B12; distance per B13). Intervals: 2,000-draw person bootstrap (B17), percentile 95%. Verdict uses moment-corrected correlations.

Reading fixed before the real run: the two features with the largest |moment-corrected between-person r| before B14 removal are the 'strongest'; 'in size' = absolute value; ranges decided on point estimates; the fall after B14 is measured on the rows with both B14-adjusted values; if held and wrong conditions both hold, the falsifier wins.

Selected features: sleep duration (sleep_duration), locations visited (loc_visit_num_ep_0).

## Criteria (hit / missed)

| Feature | Criterion | Value | Result |
|---|---|---|---|
| sleep duration | between-person \|r\| in 0.10-0.30 | 0.118 | hit |
| sleep duration | term-level \|r\| smaller than between-person \|r\| | 0.035 | hit |
| sleep duration | week-level \|r\| under 0.05 | 0.050 | hit |
| sleep duration | term-level \|r\| falls by at least half after B14 (matched rows) | -1.014 | missed |
| sleep duration | WRONG condition: week-level \|r\| >= term-level \|r\| | 0.014 | hit |
| locations visited | between-person \|r\| in 0.10-0.30 | 0.094 | missed |
| locations visited | term-level \|r\| smaller than between-person \|r\| | 0.186 | missed |
| locations visited | week-level \|r\| under 0.05 | 0.054 | missed |
| locations visited | term-level \|r\| falls by at least half after B14 (matched rows) | 0.877 | hit |
| locations visited | WRONG condition: week-level \|r\| >= term-level \|r\| | -0.133 | missed |

Held conditions met for both: False. Wrong conditions met for both: False.

## Moment-corrected correlations of the selected features

| Feature | State | Level | r_adj | 95% interval | People | Person-weeks |
|---|---|---|---|---|---|---|
| sleep duration | before_B14 | person | -0.118 | [-0.259, 0.025] | 178 | 22952 |
| sleep duration | before_B14 | term | -0.035 | [-0.115, 0.033] | 178 | 22952 |
| sleep duration | before_B14 | week | -0.050 | [-0.068, -0.032] | 178 | 22952 |
| sleep duration | after_B14 | person | -0.115 | [-0.250, 0.021] | 178 | 22878 |
| sleep duration | after_B14 | term | -0.072 | [-0.146, -0.008] | 178 | 22878 |
| sleep duration | after_B14 | week | -0.019 | [-0.036, -0.002] | 178 | 22878 |
| sleep duration | before_B14_matched | person | -0.117 | [-0.259, 0.026] | 178 | 22878 |
| sleep duration | before_B14_matched | term | -0.036 | [-0.116, 0.033] | 178 | 22878 |
| sleep duration | before_B14_matched | week | -0.050 | [-0.069, -0.032] | 178 | 22878 |
| locations visited | before_B14 | person | -0.094 | [-0.321, 0.129] | 178 | 19005 |
| locations visited | before_B14 | term | -0.186 | [-0.252, -0.120] | 178 | 19005 |
| locations visited | before_B14 | week | 0.054 | [0.034, 0.073] | 178 | 19005 |
| locations visited | after_B14 | person | -0.102 | [-0.319, 0.097] | 178 | 18947 |
| locations visited | after_B14 | term | 0.023 | [-0.039, 0.085] | 178 | 18947 |
| locations visited | after_B14 | week | -0.021 | [-0.039, -0.002] | 178 | 18947 |
| locations visited | before_B14_matched | person | -0.096 | [-0.323, 0.127] | 178 | 18947 |
| locations visited | before_B14_matched | term | -0.186 | [-0.252, -0.119] | 178 | 18947 |
| locations visited | before_B14_matched | week | 0.053 | [0.034, 0.073] | 178 | 18947 |

## Derived quantities (main run)

| Feature | Quantity | Estimate | 95% interval | People |
|---|---|---|---|---|
| sleep duration | fall in \|term-level r_adj\| after B14 (1 - after/before, matched rows) | -1.014 | [-25.367, 0.649] | 178 |
| sleep duration | \|week r_adj\| - \|term r_adj\| (before B14) | 0.014 | [-0.067, 0.056] | 178 |
| sleep duration | \|person r_adj\| - \|term r_adj\| (before B14) | 0.083 | [-0.042, 0.223] | 178 |
| locations visited | fall in \|term-level r_adj\| after B14 (1 - after/before, matched rows) | 0.877 | [0.392, 0.991] | 178 |
| locations visited | \|week r_adj\| - \|term r_adj\| (before B14) | -0.133 | [-0.203, -0.061] | 178 |
| locations visited | \|person r_adj\| - \|term r_adj\| (before B14) | -0.093 | [-0.216, 0.156] | 178 |

## Robustness runs (registered, section 8; same two features)

- rank (Spearman-type): rule gives **undetermined**
- completers (B5): rule gives **undetermined**
- cohort 2017: rule gives **undetermined**
- cohort 2018: rule gives **undetermined**
- iOS-only people (B14 within iOS): rule gives **undetermined**

Limit (section 8, item 5): descriptive level correlations carry lower-level covariance; the corrected values assume exchangeable weeks within a term, so the PHQ-4's week-to-week autocorrelation leaves some under-correction. PHQ-4 is an integer score with a floor.
