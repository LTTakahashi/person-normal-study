# Does a personal baseline expire? Results of the four-year audit of the College Experience Study

Luiz Takahashi · results compiled 26 Nov 2026
Pre-registration: [osf.io/r346m](https://osf.io/r346m), registered 22 Nov 2026 21:32 UTC ([text](../prereg/preregistration.md)).
Amendment 1 (the Gala et al. task): [osf.io/92kws](https://osf.io/92kws), registered 26 Nov 2026 18:31 UTC ([text](../prereg/amendment_01_gala.md)).
Decision log: [amendments.md](../prereg/amendments.md).
Data: College Experience Study (Nepal et al., 2024, Proc. ACM IMWUT 8(1), doi 10.1145/3643501), public release on Kaggle.

## In brief

A person's own past answers predict next week's PHQ-4 as well as or better than the published sensing models on both benchmark tasks.
That baseline does go stale: the PHQ-4 retest keeps falling over three years.
The phone's place-and-movement readings go stale faster than the answers.
Sensing between questionnaires did not make up for asking less often; it slightly lowered accuracy.

Of the six registered predictions:

- **Q1** held on both benchmark tasks.
- **Q5** held by its rule, but that rule proved a weak test.
- **Q2, Q3, Q4 and Q6** are undetermined: each missed part of its stated pattern, and none met its "we are wrong" condition.

Every verdict below follows the rules written in section 7 of the registration, applied to the numbers as computed.

## Scorecard

| Q | Question | Verdict | Deciding numbers (95% intervals; people) |
|---|---|---|---|
| Q1 | Does the label pass the same exam? | **held** (Feng held; Gala held on the point estimate) | Feng: best no-sensor 0.7176 [0.6832, 0.7522] vs published 0.6662 (213). Gala: 0.7641 [0.7372, 0.7909] vs bar 0.757 (121) |
| Q2 | How long does the PHQ-4 baseline last? | undetermined | r(term) − r(3 yr) = 0.251 [0.181, 0.325]; anchors above range at 1 week, term and year (178) |
| Q3 | Do the phone's baselines expire faster? | undetermined | Place features below the PHQ-4 at one year as predicted; sleep also below (−0.232) (166) |
| Q4 | Who, which term, or which week? | undetermined | Term-level links vanish after removing the calendar; the two selected features miss on detail (178) |
| Q5 | Does a deviation keep its meaning? | held, weak test | Slopes differ ≥ 2-fold across periods for 5 of 6 features; the alarm and rise parts are not informative (147–178) |
| Q6 | How many questionnaires can sensing save? | undetermined | 4-week loss 0.0301 misses 0.02–0.03 by 0.00013; sensing recovery −0.166 [−0.272, −0.078] (178) |

The full table is in the scorecard CSV saved with this report.

## Q1. The label exam

![Feng task: no-sensor predictors against Feng et al.'s published scores](moduleA/label_exam.png)

**Feng task** ([verdict](moduleA/q1_verdict.md)). Feng et al. (2026) predict next week's PHQ-4 class from a week of sensing.

- **Own history beats the published sensing scores.** The weighted mean of a person's own past answers scores 0.7176 accuracy on the rebuilt test split, against Feng's best model with a user identity at 0.6662. The last answer alone scores 0.7035.
- **Our sensing model adds nothing.** Fitted on the same split, it changes accuracy by −0.0025 [−0.0159, 0.0107] and lowers macro-F1 by 0.0388.
- **The user-ID half holds, but weakly.** A model given only the user ID recovers a median 0.76 of the gain Feng report for adding user identity, with a wide interval [0.34, 1.04].
- **The rebuilt sample matches on the registered rule** (24,824 samples against 24,778; 63.3% in the lowest class against 62.5%). It has 213 users instead of 215 and a minimum of 5 samples per user instead of 61.
- **Feng's cut-points are 0–2.** Only cut-points of 0–2 / 3–5 / 6–8 / 9–12 reproduce the published class shares, although the paper prints 0–3.

![Gala task: no-sensor predictors against Gala et al.'s published scores](moduleA/gala/label_exam_gala.png)

**Gala task** ([verdict](moduleA/gala/q1_gala_verdict.md)). Gala et al.'s best population model (0.777) uses five activity scores and the person's last four answers.

- **Own history nearly matches it.** The weighted mean of those same past answers alone scores 0.7641 [0.7372, 0.7909] user-averaged accuracy over 121 users. That clears the registered bar of 0.757 on the point estimate, but the interval reaches below it.
- **Spread over Gala-style splits.** Across 200 random 89/32 user splits the mean is 0.7670 (SD 0.0237).
- **Their Markov model could not be reproduced.** Our exploratory rebuild scores 0.749, against their 0.708.

## Q2. The PHQ-4 shelf life

![PHQ-4 retest by gap against the four simulated worlds](moduleB/shelf_life.png)

[Verdict](moduleB/q2_verdict.md). The retest falls from 0.776 at one week to 0.597 at one term, 0.507 at one year and 0.346 at three years (178 people; 152 at three years).

- **The curve keeps falling.** The drop from one term to three years is 0.251 [0.181, 0.325], so the baseline is not fixed.
- **The model finds a slow part.** It holds 29% of the variance and has a half-life of 49.6 weeks, but that interval is wide, 10.7–221.6 weeks. The slow part is strongly supported (likelihood-ratio p = 1.2e−52). The stable part is not secure: p = 0.028, while BIC slightly prefers a model without it.
- **The prediction missed on short gaps.** The one-week, one-term and one-year anchors came out above their predicted ranges; short-gap reliability is higher than the published sources suggested.
- **Old answers carry little weight.** Answers more than a year old get 4.3% of the weight when predicting next week.

## Q3. The phone's clocks

![Six sensor features against the PHQ-4, retest by gap](moduleC/shelf_life_features.png)

[Verdict](moduleC/q3_verdict.md). At one year, with the shared calendar removed and within platform (166 people), the PHQ-4 retest is 0.507.

- **Place and movement fall well below it, as predicted.** Locations visited is 0.358 lower, distance 0.285 lower and sedentary time 0.158 lower. The March 2020 closure cut the retest of locations by 0.512 and of distance by 0.392.
- **Phone use tracks the PHQ-4.** Unlock time is +0.003 and number of unlocks +0.046.
- **Sleep, predicted to stay above, falls below** (−0.232 [−0.372, −0.070]). Its rank-based difference is only −0.062, which suggests a few extreme weekly sleep values drive the Pearson result.

## Q4. Who, term or week

![Correlation of each feature with the PHQ-4 at three levels](moduleD/three_scale_map.png)

[Verdict](moduleD/q4_verdict.md). Before removing the shared calendar, four features show term-level links with the PHQ-4 of 0.17–0.20 in size: sedentary time, distance, locations and unlock time. After removing it, those links shrink to 0.01–0.07 (distance −0.008, sedentary 0.017, locations 0.023, unlock time 0.071). Most of the term-level signal is what all students share in a given week.

- **Week-level links are small.** All are under 0.07 in size.
- **Between-person links are near zero** except for sleep (−0.118) and locations (−0.094).
- **Why the verdict is undetermined:** the two selected features miss parts of the registered pattern.

## Q5. Context shifts

![Spring 2020 alarm against reliable rise, and slopes by period and switch](moduleE/context_shifts.png)

[Verdict](moduleE/q5_verdict.md). The rule is met, but two of its three parts do not discriminate.

- **The alarm part.** The registered alarm bar (60% of students) lies below what this design gives with no change at all (76–85%). The observed 96.6% is above that no-change range, so the spring 2020 shift was real, but crossing the registered bar shows nothing.
- **The reliable-rise part.** The share with a reliable rise (24.5%) passes "fewer than 25%" by one person and equals the rate expected from noise (24–26%).
- **The slope part carries the evidence.** In 5 of 6 features the within-person slope from sensor deviation to symptom change differs at least twofold across pre-remote, remote and return periods, often changing sign. Post-return slopes rest on one cohort (71 people; 48 for location features).

## Q6. The label budget

![Balanced accuracy against PHQ-4 answers kept per person-year](moduleF/label_budget.png)

[Verdict](moduleF/q6_verdict.md). Asking less often costs a little accuracy, and sensing does not win it back.

- **Weekly asking** scores balanced accuracy 0.835 (an answer is "positive" at PHQ-4 total ≥ 3).
- **Every 4 weeks** costs 0.030 [0.022, 0.039]. This misses the predicted range 0.02–0.03 by 0.00013, which is why the verdict is undetermined.
- **Every 13 weeks** costs 0.057, inside its predicted range.
- **Sensing between answers lowered accuracy** at every spacing; at 13 weeks by 0.0094 [0.0046, 0.0141]. That drop is larger than noise features produce in simulation.

## What this means

In the plan's terms:

- **The curve keeps falling, so a baseline needs an expiry date.** Results that use one should state its age.
- **The place-and-movement baselines expire fastest,** so deviation alarms built on them fire on context and need re-anchoring at term changes, moves and closures.
- **Sensing recovered nothing from asking less,** which points to sparse asking with sensing used for context, not as a stand-in for symptoms.

On the plan's five reporting rules:

1. **Report the baseline's age.** Supported: a one-term-old PHQ-4 baseline already retests 0.18 lower than a one-week-old one.
2. **Report the no-sensor scores.** Supported: on both published tasks they match or beat the sensing models.
3. **Show the memory curve.** Answers more than a year old deserve about 4% of the weight.
4. **Mark context changes.** Supported for place and movement features; phone-use features were stable.
5. **Budget labels as calibration.** One answer a term costs about 0.06 balanced accuracy here, and sensing did not reduce that cost.

## Limits

1. **One college.** Two cohorts at one selective college; results are claimed for this cohort only.
2. **Approximate benchmark samples.** Both rebuilt samples meet their registered match rules but are approximate in shape (Feng: 213 of 215 users). After the registered runs, the data file distributed with Feng et al. turned out to hold 120 users, not the 215 printed, with the printed sample count and class shares; all 120 are in the Gala sample ([results/posthoc/benchmark_coverage](posthoc/benchmark_coverage/coverage.md), post hoc). The rebuilt sample of 213 is therefore broader than the file the published scores came from. N7 (exploratory, Amendment 2) reruns the comparison on that file with the released code; past answers lead there by 0.088 [0.054, 0.128] ([results/exploratory](exploratory/README.md#n7-the-released-feng-code-on-its-own-data-file)).
3. **Floor effects.** Variance shares are observed-score shares; with a floored score the error share reads about 0.04 too high (simulation).
4. **Calendar removal not applied in Modules E and F.** Their registered text does not invoke it; calendar-removed versions are reported there as exploratory.
5. **Not done.** The GLOBEM replication (Module G) has not been run. The code for it is packaged with this report and tested on simulated data only.
6. **Three-year gaps contain the pandemic** (added by Amendment 2). The study runs from September 2017 to mid 2022, so every three-year gap contains the March 2020 closure. The registered run restricted to weeks before the closure has no three-year pairs. In that run the retest is 0.551 at one term and 0.461 at one year. The fall of the PHQ-4 retest beyond one year cannot be separated from the pandemic with this dataset.

## Exploratory analyses after the registered results (Amendment 2)

Seven analyses were registered on 27 Nov 2026 as Amendment 2 ([osf.io/rf97d](https://osf.io/rf97d)), after every result above had been read. They ask what the six features add beyond the person's identity, the calendar and the person's own answers. They are exploratory and change none of the verdicts above. Their report is [exploratory/README.md](exploratory/README.md).

In brief: the PHQ-4 baseline outlasts the study, while place baselines expire within 6 to 11 weeks (N4). Past answers come within 0.04 in r of a second answer from the same week (N5). The features decode who the person is and where the calendar stands, and dates in their place do as well (N1, N2). On the samples whose class changes, every predictor is right less than 40% of the time (N3). Within a person, an unusual week of phone-estimated sleep goes with a sharp PHQ-4 rise in the same week, odds ratio 1.54 [1.20, 1.96] (N6). Rerun on the authors' own file, the released Feng code comes within 0.02 of the printed accuracy in 26 of 32 runs, and past answers beat its best model by 0.088 [0.054, 0.128] on the same samples (N7).

## Process record

- **Run order.** Every module was tested on simulated data, frozen, and run once on the real data after its registration. The one exception is Module E, which ran twice with identical code and seed; the first run's outputs were deleted unread.
- **Change log.** Every operational choice the registration left open, and every departure, is in each module's `methods.md` and `deviations.md` and in the decision log.
- **Participant-data handling.** On two occasions during the analysis (ten files in Phase 1, four in Phase 3), the analysis software automatically copied participant-level working files into its local artifact store. The store stays on the analyst's machine. All copies were deleted, and no participant data left the machine. A final scan of all 197 stored files found none. This repository contains no participant-level data ([data statement](../data/README.md)).
- **Tests.** The full suite (324 tests, simulated data only) passes; run it with `make test`.
- **Supporting documents.** [Stage 0 checks](../docs/stage0/stage0_verification.md) · [benchmark specifications](../docs/benchmarks/benchmark_specs.md) · [analysis library](../docs/methods/methods_code.md).
