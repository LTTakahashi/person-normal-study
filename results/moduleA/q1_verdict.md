# Q1 verdict, both tasks: **HELD**

Updated 2026-11-26 with the Gala task (Amendment 1, OSF https://osf.io/92kws, registered 2026-11-26T18:31:45Z; amendment SHA-256 1004f21f1b776bb6c8fc8c0f9e39ec6e3f70cfa87ab61cfed247c4c32b19651e). Rule (Amendment 1, section 4): Q1 is held if held on both tasks, wrong if the falsifier is met on either, otherwise undetermined.

| Task | Verdict (primary 0-2 cut-points) | Best no-sensor accuracy [95%] | Published target | Published minus ours [95%] | People | Sample |
|---|---|---|---|---|---|---|
| Feng et al. 2026 (pooled accuracy, test split) | HELD | 0.7176 [0.6832, 0.7522] (EWM) | 0.6662 (MLP, with user ID); held if >= 0.6462 | -0.0514 [-0.0860, -0.0170] | 213 | matched (213 of 215 users) |
| Gala et al. 2026 (user-averaged accuracy) | HELD | 0.7641 [0.7372, 0.7909] (EWM) | 0.777 (generic XGBoost: sensing + own last 4 PHQ-4); held if >= 0.757 | 0.0129 [-0.0139, 0.0398] | 121 | matched (121 of 121 users) |

- Feng: the ID-only half (median share of the user-ID gain recovered, 0.7622 [0.3364, 1.0365]) holds on its point estimate. It applies to Feng only (Amendment 1, section 3).
- Gala: held on the point estimate; the interval of our score (lower bound 0.7372) reaches below the 0.757 threshold, and the gap to 0.777 has an interval that includes zero.
- On the 0-3 cut-points (beside, not deciding) both tasks are also held.
- Gala details: `results/moduleA/gala/q1_gala_verdict.md`. The Feng section below is unchanged from 22 Nov 2026.

---

# Q1 verdict: the label exam on the Feng et al. (2026) task

Run: 2026-11-22, once, after the pre-registration (https://osf.io/r346m, registered 2026-11-22 21:32 UTC) and after all code passed its simulated-data tests (code frozen 21:54:43 UTC).
Task: Feng et al. 2026 (arXiv 2601.03603v2) only. The Gala et al. task is deferred by A1 and was not built.
Intervals: 2,000-draw person bootstrap (people resampled, never samples), percentile 95%, seed 20261122.

## Verdict (primary cut-points 0-2 / 3-5 / 6-8 / 9-12): **HELD**

| Section 7 condition | Value | 95% interval | People | Result |
|---|---|---|---|---|
| Best no-sensor accuracy >= 0.6462 | 0.7176 (EWM, chosen on validation) | [0.6832, 0.7522] | 213 | hit |
| Median over 9 reconcilable Feng models of the ID-gain ratio >= 2/3 | 0.7622 | [0.3364, 1.0365] | 213 | hit (point estimate; the interval reaches below 2/3) |
| Wrong if 0.6662 - best > 0.03 with interval excluding zero | -0.0514 | [-0.0860, -0.0170] | 213 | not met (the difference is negative: no-sensor is higher) |

The best no-sensor predictor is above Feng's highest published accuracy with a user ID (MLP, 0.6662) by 0.0514, and the interval of the difference lies wholly below zero.
The ratio part holds on its point estimate, as the registered rule states; its bootstrap interval (0.34 to 1.04) is wide and includes values below two thirds, so that half of the prediction is weakly supported.

Sample status: **matched** on the registered criterion for the primary cut-points (24,824 samples, +0.19% against 24,778; lowest-class share 0.6327 against 0.6246, +0.81 pp), but with 213 users against 215 and a minimum of 5 samples per user against 61 (see sample_match.csv and deviations.md).

## Test-set scores, primary cut-points (213 people, 5,156 test samples)

| Predictor | Accuracy [95%] | Macro-F1 [95%] | People | Samples | Validation accuracy |
|---|---|---|---|---|---|
| EWM of past answers (best on validation) | 0.7176 [0.6832, 0.7522] | 0.6026 [0.5368, 0.6510] | 213 | 5156 | 0.7310 |
| Last answer | 0.7035 [0.6721, 0.7365] | 0.5932 [0.5395, 0.6338] | 213 | 5156 | 0.7176 |
| User ID only | 0.6268 [0.5742, 0.6777] | 0.4407 [0.3341, 0.5094] | 213 | 5156 | 0.6678 |
| Everyone else, previous ISO week | 0.4069 [0.3763, 0.4381] | 0.2182 [0.2024, 0.2342] | 213 | 5156 | 0.4114 |
| Everyone else, target week (NOT available at forecast time) | 0.4168 [0.3880, 0.4480] | 0.2236 [0.2084, 0.2391] | 213 | 5156 | 0.4160 |
| Always Normal (check) | 0.5456 [0.4838, 0.6031] | 0.1765 [0.1630, 0.1881] | 213 | 5156 | 0.5656 |
| Reference sensing model, L2 logistic (A5) | 0.7151 [0.6811, 0.7494] | 0.5639 [0.4948, 0.6084] | 213 | 5156 | 0.7197 |

Validation selection (fit on train, scored on validation): EWM 0.7310, last answer 0.7176, ID only 0.6678, everyone else previous week 0.4114. EWM weight lambda = 0.3 (train) and 0.3 (train + validation).
Test predictors were refitted on train + validation, as Feng's released code does. No prediction needed the fallback (0 filled for every predictor).

**Always-Normal check.** Our test split: accuracy 0.5456, macro-F1 0.1765; Feng's printed always-Normal (Table 3 zero-shot rows): 0.5523 and 0.1779. Our test split is 54.56% Normal against the derived 55.23%.

**Paired comparison with our reference sensing model (A4 ii, beside the verdict).** Sensing (L2 logistic, chosen on validation over gradient-boosted trees: validation accuracy 0.7197 against 0.7185) minus EWM: accuracy -0.0025 [-0.0159, +0.0107], macro-F1 -0.0388 [-0.0689, -0.0054], 213 people. Adding the six weekly features to the carried-forward baseline did not raise accuracy, and it lowered macro-F1.
Robustness (B13, distance as weekly median): sensing minus EWM accuracy -0.0043 [-0.0182, +0.0098], macro-F1 -0.0483 [-0.0756, -0.0168].

**Secondary target (implied without-ID scores, Table 2 minus Table 4).** Over the nine reconcilable models, implied without-ID accuracy is 0.3124 to 0.5573 and macro-F1 0.1804 to 0.3043. Our best no-sensor accuracy exceeds every one of them (by 0.1603 to 0.4052), and our ID-only macro-F1 (0.4407) exceeds every one of them (by 0.1364 to 0.2603). Per-model ratios are in id_gain_ratio.csv.

## Beside it: 0-3 / 4-6 / 7-9 / 10-12 cut-points (registered robustness run, B7)

Verdict on this set: **HELD** (not deciding). Best no-sensor = EWM, accuracy 0.7653 [0.7329, 0.7968]; median ID-gain ratio 0.9106 [0.3491, 1.2667]; 213 people.
The sample is **APPROXIMATE** under this set: its lowest-class share is 0.7229, 9.8 pp from Feng's 0.6246. The 0-2 rule gives 0.6327; so Feng's printed counts come from the 0-2 cut-points used in their released code, not the 0-3 cut-points printed in their text.

| Predictor | Accuracy [95%] | Macro-F1 [95%] | People | Samples | Validation accuracy |
|---|---|---|---|---|---|
| EWM of past answers (best on validation) | 0.7653 [0.7329, 0.7968] | 0.6089 [0.4917, 0.6706] | 213 | 5156 | 0.7687 |
| Last answer | 0.7477 [0.7132, 0.7795] | 0.6000 [0.5197, 0.6507] | 213 | 5156 | 0.7453 |
| User ID only | 0.7151 [0.6657, 0.7608] | 0.4779 [0.3373, 0.5671] | 213 | 5156 | 0.7248 |
| Everyone else, previous ISO week | 0.6387 [0.5800, 0.6934] | 0.1981 [0.1863, 0.2084] | 213 | 5156 | 0.6594 |
| Everyone else, target week (NOT available at forecast time) | 0.6406 [0.5822, 0.6959] | 0.1977 [0.1865, 0.2082] | 213 | 5156 | 0.6623 |
| Always Normal (check) | 0.6447 [0.5847, 0.7008] | 0.1960 [0.1845, 0.2060] | 213 | 5156 | 0.6669 |
| Reference sensing model, L2 logistic (A5) | 0.7587 [0.7235, 0.7915] | 0.5501 [0.4490, 0.6078] | 213 | 5156 | 0.7700 |

## What this does and does not show

- Feng's published models use two weeks of phone sensing plus a user ID. On a rebuilt version of their sample and split, a weighted mean of the person's own earlier PHQ-4 answers, which uses no sensing at all, scores higher in accuracy and macro-F1.
- Our own sensing model, given the same carried-forward answer plus six sensing deviations, gains nothing in accuracy over that baseline.
- The comparison with Feng's numbers rests on a rebuilt sample, not their file: 213 rather than 215 users, and an inclusion rule chosen to match their counts (deviations.md, D1). Their published score is treated as fixed (A4); the interval covers only our own score.
- The ID-only half of the prediction holds on its point estimate only. Its interval is wide because ID-only macro-F1 varies strongly across people.

Files: sample_match.csv, label_exam.csv, id_gain_ratio.csv, label_exam.png (aggregate only).
