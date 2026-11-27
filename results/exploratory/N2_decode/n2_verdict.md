# N2. What the features decode

Status: EXPLORATORY (Amendment 2, https://osf.io/rf97d, registered 2026-11-27T00:54:32Z). Written by `pnstudy.explore_ladder`.

Rule (amendment N2): supports the reading if the lower bound of each AUC interval is above 0.70. Counts against it if the upper bound of either is below 0.60. Anything else is not settled. The rule uses the two registered targets, all platforms together (each person is on one platform), and the model chosen by inner validation on the training folds.

**Result: supports the reading** (the lower bound of each interval is above 0.70).

| Target | Platform | Model | AUC (95% interval) | people | weeks | weeks in class 1 | in rule |
|---|---|---|---|---|---|---|---|
| break_vs_in_term | within_platform | lr | 0.7936 (0.7807 to 0.8064) | 165 | 19347 | 4879 | no |
| break_vs_in_term | within_platform | gbt | 0.8135 (0.8011 to 0.8250) | 165 | 19347 | 4879 | no |
| break_vs_in_term | within_platform | selected | 0.8135 (0.8011 to 0.8250) | 165 | 19347 | 4879 | yes |
| break_vs_in_term | ios | lr | 0.8056 (0.7930 to 0.8175) | 148 | 16983 | 4289 | no |
| break_vs_in_term | ios | gbt | 0.8210 (0.8100 to 0.8319) | 148 | 16983 | 4289 | no |
| break_vs_in_term | ios | selected | 0.8210 (0.8100 to 0.8319) | 148 | 16983 | 4289 | no |
| break_vs_in_term | android | lr | 0.7197 (0.6810 to 0.7587) | 17 | 2364 | 590 | no |
| break_vs_in_term | android | gbt | 0.6884 (0.6402 to 0.7301) | 17 | 2364 | 590 | no |
| break_vs_in_term | android | selected | 0.7197 (0.6810 to 0.7587) | 17 | 2364 | 590 | no |
| remote_vs_pre_remote | within_platform | lr | 0.9033 (0.8903 to 0.9158) | 165 | 19837 | 6667 | no |
| remote_vs_pre_remote | within_platform | gbt | 0.9132 (0.9018 to 0.9239) | 165 | 19837 | 6667 | no |
| remote_vs_pre_remote | within_platform | selected | 0.9132 (0.9018 to 0.9239) | 165 | 19837 | 6667 | yes |
| remote_vs_pre_remote | ios | lr | 0.9086 (0.8964 to 0.9206) | 148 | 17488 | 5644 | no |
| remote_vs_pre_remote | ios | gbt | 0.9187 (0.9095 to 0.9275) | 148 | 17488 | 5644 | no |
| remote_vs_pre_remote | ios | selected | 0.9187 (0.9095 to 0.9275) | 148 | 17488 | 5644 | no |
| remote_vs_pre_remote | android | lr | 0.8746 (0.8257 to 0.9185) | 17 | 2349 | 1023 | no |
| remote_vs_pre_remote | android | gbt | 0.8457 (0.7903 to 0.8956) | 17 | 2349 | 1023 | no |
| remote_vs_pre_remote | android | selected | 0.8564 (0.7981 to 0.9048) | 17 | 2349 | 1023 | no |
| break_vs_term_incl_exam | within_platform | lr | 0.7895 (0.7766 to 0.8022) | 165 | 21210 | 4879 | no |
| break_vs_term_incl_exam | within_platform | gbt | 0.8074 (0.7960 to 0.8186) | 165 | 21210 | 4879 | no |
| break_vs_term_incl_exam | within_platform | selected | 0.8074 (0.7960 to 0.8186) | 165 | 21210 | 4879 | no |

People are held out: five folds by person. 165 people and 21210 weeks with all six features valid. Intervals: 2000-draw bootstrap that resamples people within the pooled held-out predictions, seed 20261122, percentile 95%.
