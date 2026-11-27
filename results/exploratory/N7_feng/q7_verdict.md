# N7. The released Feng code on identical samples (exploratory, Amendment 2)

**Result by the amendment's rule: not settled.**

Test samples: 5171 from 120 people. Intervals: 95%, person bootstrap, 2000 draws.

## Deciding quantities

| Quantity | Accuracy difference | Macro-F1 difference |
|---|---|---|
| Q7.1 best no-sensor minus best released model | 0.0880 [0.0538, 0.1275] | 0.1334 [0.0858, 0.1987] |
| Q7.2 original features minus constant features, best released model | 0.0116 [-0.0064, 0.0318] | -0.0102 [-0.0435, 0.0317] |
| Q7.3 original features minus date fields, best released model | 0.0019 [-0.0232, 0.0298] | 0.0105 [-0.0781, 0.1089] |
| beside: last minus best released model | 0.0725 [0.0371, 0.1109] | 0.1244 [0.0821, 0.1991] |
| beside: id_only minus best released model | -0.0077 [-0.0261, 0.0086] | 0.0137 [-0.0264, 0.0463] |
| beside: always_normal minus best released model | -0.0975 [-0.1448, -0.0552] | -0.3202 [-0.3820, -0.1795] |

- Best no-sensor predictor (chosen on validation): `ewm`, accuracy 0.7378 [0.7010, 0.7744].
- Best released model (highest test accuracy): `original|id|LogisticRegression|w14`, accuracy 0.6498 [0.5948, 0.7001].
- Rule: supports if the Q7.1 interval lies above -0.02 and the Q7.2 and Q7.3 intervals lie below +0.02; counts against if the Q7.1 interval lies wholly below -0.02, or the Q7.2 or Q7.3 interval lies wholly above 0.
- Parts: Q7.1 supports True, against False; Q7.2 supports False, against False; Q7.3 supports False, against False.

## Beside the rule: every released model, not only the best

The rule's model is chosen on the test set, which favours its score on the original features. The table counts, over all released runs, how the same paired differences fall.

| Identity | Compared with | Runs | Interval wholly above 0 | Interval wholly below +0.02 | Median accuracy difference |
|---|---|---|---|---|---|
| with | constant features | 20 | 2 | 4 | 0.0106 |
| with | dates features | 20 | 2 | 10 | -0.0020 |
| without | constant features | 12 | 0 | 6 | -0.0010 |
| without | dates features | 12 | 0 | 6 | -0.0004 |

## The file against the paper (counts only)

| Quantity | File | Paper | Match |
|---|---|---|---|
| users | 120 | 215 | NO |
| samples | 24778 | 24778 | yes |
| feature columns | 35 | 35 | yes |
| samples per user, minimum | 61 | 61 | yes |
| samples per user, maximum | 432 | 432 | yes |
| lowest-class share, all samples | 0.624627 | 0.6246 | yes |
| test samples | 5171 | 5171 | yes |
| test samples, class 0 | 2856 | 2856 | yes |
| test samples, class 1 | 1639 | 1639 | yes |
| test samples, class 2 | 438 | 438 | yes |
| test samples, class 3 | 238 | 238 | yes |
| train samples | 17038 |  |  |
| validation samples | 2569 |  |  |
| users whose split is in time order | 120 |  |  |
| days per sample, minimum | 14 | 14 | yes |
| days per sample, maximum | 14 | 14 | yes |

## Run

- started (UTC): 2026-11-27 05:54:58.668043+00:00
- n_boot: 2000
- seed: 20261122
- explore_feng.py sha256: 5b3bd95b4a66c7cf2cdbc754dce4e8a2a249e1ea991ed0bd1f544c9581d5bb63
- input file sha256: 8b1a314adbfa882a2ec66e55c60bbc9fa753d6a5f956d11ba4c61587a55f0093
- prediction sets: constant/noid/seed42, constant/id/seed42, dates/noid/seed42, dates/id/seed42, original/noid/seed42, original/id/seed42, original/id/seed43, original/id/seed44, original/id/seed45, original/id/seed46
- finished (UTC): 2026-11-27 05:56:54.971355+00:00
