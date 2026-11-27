# Critical assessment: what this study does and does not show

First written 26 Nov 2026, after all registered analyses were complete. Revised 27 Nov 2026, after the exploratory analyses of Amendment 2 ([osf.io/rf97d](https://osf.io/rf97d)) and two post hoc descriptions. This document reads the results against the aims of the original plan. It is not part of the registration. Every number is taken from a committed result table, named beside it.

## Summary

The study set out to show that a personal baseline has a measurable shelf life, and that personalization therefore moves the generalization problem from across people to across time.

The evidence now gives a different answer. The person's own answers keep a usable baseline for years. What expires within weeks is the phone's picture of the person, and that picture carries mostly who the person is and where the calendar stands. The registered and exploratory results agree on this from several sides:

- the six features add nothing measurable to a person's own answers;
- dates do as well as the features;
- the features decode the calendar and the person;
- the published sensing models, rerun on their own data, score what identity alone scores;
- the only within-person trace of symptoms is small and concurrent.

The problem in this dataset is not that the personal baseline goes stale. It is that these sensors measure context.

## The plan's three claims

| Claim in the plan (21 Nov 2026) | Evidence | Standing |
|---|---|---|
| A baseline has a shelf life, and it can be measured | Registered: PHQ-4 retest 0.776 at one week, 0.507 at one year, 0.346 at three years; half-life 49.6 weeks [10.7, 221.6] ([anchors.csv](../results/moduleB/anchors.csv)). Exploratory N4: a 4-week PHQ-4 baseline stays better than the group mean beyond three years (expiry age > 156 weeks [85, > 156]) ([expiry_ages.csv](../results/exploratory/N4_expiry/expiry_ages.csv)) | **Revised.** The PHQ-4 baseline decays but does not expire within three years. Measured as the gap at which it stops beating the group mean, its shelf life is longer than the study. |
| The person's answers and the phone's readings expire on two clocks | N4: locations visited 6 weeks [5, 8], distance 11 [7, 21], sleep 15 [8, 52], against > 156 for the PHQ-4 | **Supported, and dated.** Place features expire within one to three months, even with the shared calendar removed. Sedentary time lasts 36 weeks [25, 55] and unlock count 75 [42, 129]. Only unlock time (> 156 [100, > 156]) lasts as long as the PHQ-4. |
| Personalization moves the generalization problem from people to time | No stale-against-refreshed model comparison was run. N1 to N3 and N6 show there is little sensor skill that could age: features add −0.003 [−0.009, +0.003] accuracy to the person's own answers (N1) | **Not tested as stated, and its premise fails here.** With no sensor skill beyond identity and history, there is nothing for time to erode. |

On the third claim: the predictive analyses (Modules A and F, and N1 and N3) are forward in time. Each fits on a person's earlier weeks and scores later ones. None varies the age of the fitted model. The plan's wording, "a model trained on the first-year student fails on the senior", was therefore never tested. The results make the test moot for these features. After the shared calendar is removed, week-level links between each feature and the PHQ-4 are all under 0.07 in size ([three_level.csv](../results/moduleD/three_level.csv)). A mapping this weak leaves little that could go stale.

## What is worth keeping

1. **The label exam (Q1).** On the Feng task, a weighted mean of a person's own past answers scores 0.7176 accuracy [0.6832, 0.7522], and the last answer alone 0.7035, against the best published score of 0.6662. A predictor that knows only who the person is scores 0.6268 [0.5742, 0.6777]; that interval contains the best published score. The published models without user identity are implied to score 0.31 to 0.56, against 0.5456 for always predicting the lowest class ([label_exam.csv](../results/moduleA/label_exam.csv), [id_gain_ratio.csv](../results/moduleA/id_gain_ratio.csv)). On the Gala task, the best published model (sensing plus the last four answers) is ahead of past answers alone by 0.0129 [−0.0139, 0.0398] ([label_exam_gala.csv](../results/moduleA/gala/label_exam_gala.csv)).
2. **Sensing saved no questionnaires (Q6).** Weekly asking gives a balanced accuracy of 0.835. Asking every 13 weeks costs 0.057 and every 26 weeks 0.080 [0.067, 0.093]. Adding sensing between answers changed the 13-week score by −0.0094 [−0.0141, −0.0046] ([label_budget.csv](../results/moduleF/label_budget.csv)).
3. **The calendar explains the term-level links (Q4).** Term-level links of 0.17 to 0.20 shrink to 0.01 to 0.07 once what all students share in a given week is removed ([three_level.csv](../results/moduleD/three_level.csv)).
4. **The long-gap retest curves (Q2, Q3).** Retest by gap from one week to three years, for a symptom scale and six sensing features, is rare descriptive data: most public sensing datasets cover about ten weeks per person-year ([retest_by_gap.csv](../results/moduleB/retest_by_gap.csv), [retest_by_gap_features.csv](../results/moduleC/retest_by_gap_features.csv)).
5. **The practical cost of a stale answer is modest.** When answers arrive weekly, those more than a year old carry 4.3% of the predictive weight [2.3%, 15.3%] ([memory_weights.csv](../results/moduleB/memory_weights.csv)). Together with item 2, this means the baseline decays slowly: asking only once every 26 weeks, so that the latest answer is up to half a year old, still gives a balanced accuracy of 0.756, against 0.835 for weekly asking.

Items 1 to 3 say the same thing from three sides. In this dataset, with these six features, what predicts a student's next PHQ-4 is that student's own answer history and the calendar.

## What Amendment 2 and the post hoc descriptions add

All exploratory ([results/exploratory/README.md](../results/exploratory/README.md)); written and registered after the registered results were read.

6. **Past answers are close to the ceiling (N5).** They forecast next week at r = 0.819 [0.770, 0.858]. A second answer from the same week reaches r = 0.857 [0.811, 0.891]. In variance, 0.186 [0.145, 0.235] is left, and it is in the present week.
7. **The features encode who and when (N1, N2, registered Module C).** Dates in place of the features change accuracy by −0.008 [−0.020, +0.003]. The features decode break weeks (AUC 0.814) and the remote period (AUC 0.913) on held-out people. They also match the same person's own week over anyone else's in 94.6% of weeks.
8. **Benchmark accuracy is accuracy on weeks that do not change (N3).** 30% of Feng test samples change class. On them every predictor is right less than 40% of the time. On the other 70%, the EWM of past answers is right 90% of the time.
9. **Within a person, one weak and concurrent trace (N6, with a post hoc follow-up).** An unusual sleep week goes with a sharp PHQ-4 rise in the same week: odds ratio 1.54 [1.20, 1.96]. Post hoc, the association holds for long and short sleep. Low travel goes with rises and high travel against them. Nothing leads the rise by a week. As an alarm it is nearly useless: a rise follows a sleep alarm in 4.6% of weeks, against a base rate of 3.45%.
10. **The two benchmarks are one group of students (post hoc).** Feng's distributed data file holds 120 users, not the 215 printed, and all 120 are in the Gala sample (121). They gave 2.5 times as many answers as the other 98 students (222 against 89 per person), at the same symptom level (mean PHQ-4 2.43 against 2.51).
11. **The published sensing models are identity models (N7).** The code released with Feng et al., run unmodified on their own file, comes within 0.02 of the printed accuracy in 26 of 32 runs ([reproduction_check.csv](../results/exploratory/N7_feng/reproduction_check.csv)). The six that miss are logistic regression (0.23 above print without identity, 0.03 above with it) and the MLP (0.03 below its printed 0.6662, the paper's best). On the same 5,171 test samples, past answers beat its best model by 0.088 [0.054, 0.128] ([paired_differences.csv](../results/exploratory/N7_feng/paired_differences.csv)). Without the identity input, its models score 0.505 to 0.562, against 0.552 for always predicting Normal. With identity, the best scores 0.650 against 0.642 for ID only, and the features add +0.012 [−0.006, +0.032] over constant features ([scores.csv](../results/exploratory/N7_feng/scores.csv)).

## Limits

1. **Q1 is a replication, not a discovery.** DeMasi, Kording and Recht (2017) reviewed wellbeing-prediction studies, found that most did not compare against a per-person baseline, and showed on the StudentLife dataset that learned models were only slightly better than one. Q1 repeats that warning on two 2026 benchmarks, with intervals.
2. **The three-year anchor is confounded with the pandemic.** The study runs from September 2017 to mid 2022, so every three-year gap contains March 2020. The registered run restricted to weeks before the closure has no three-year pairs. In that run the retest is 0.551 at one term and 0.461 at one year, and the half-life interval is 6.2 to 733 weeks ([robustness.csv](../results/moduleB/robustness.csv)). The fall beyond one year therefore cannot be separated from the pandemic with this dataset. The closure also accounts for much of the place-feature result: it cut the retest of locations by 0.512 and of distance by 0.392 ([jumps.csv](../results/moduleC/jumps.csv)).
3. **Q1 compares a rebuilt split with printed scores.** The rebuilt Feng sample has 213 users, not 215, and its cut-points were inferred from class shares. N7 repeats the comparison like for like, on the authors' own file of 120 users with their released code, and past answers lead by more there. But N7 is exploratory; the registered verdict rests on the rebuilt sample.
4. **Four "undetermined" verdicts mostly reflect how the rules were written.** The registered rules required point estimates to fall inside narrow ranges, jointly. Q6 missed its range by 0.00013. Q2 missed because short-gap reliability was higher than predicted, which does not bear on the claim. Rules stated on intervals and directional contrasts would have been more informative.
5. **Q5 is uninformative.** Its alarm threshold (60% of students) lies below what the design gives with no change at all (76% to 85%), and its reliable-rise share (24.5%) equals the rate expected from noise. Its slope comparison rests on slopes near zero.
6. **"Sensing does not help" is conditional.** It rests on six weekly features and two untuned models, as registered. It does not show that richer sensing or stronger models cannot help.
7. **Accuracy rewards stability.** On the Gala task, per-user accuracy of the best no-sensor predictor correlates −0.81 [−0.88, −0.72] with the spread of that user's PHQ-4 scores (exploratory; [label_exam_gala.csv](../results/moduleA/gala/label_exam_gala.csv)). Every predictor here, and in the benchmarks, does well on people who do not change. Neither benchmark scores the prediction of change, the clinically relevant case. N3 does, and every predictor is right on fewer than 40% of the samples whose class changes.
8. **Retest correlation is a population quantity.** It describes how the ranking of students changes with the gap. It does not give any one person's baseline an expiry date.
9. **One cohort.** Two entering classes at one selective college, aged about 18 to 22, during a pandemic.
10. **Amendment 2 is exploratory.** Its analyses were chosen after the registered results were read. Its rules are stated on intervals, which avoids the point-estimate problem in item 4, but its predictions were not blind.
11. **N3's registered quantity is confounded with model form.** It compares a fitted classifier with a cut EWM level. The contrast that differs only in the six features (+0.001 [−0.012, +0.014] on change samples) is the one to read.
12. **The post hoc results are description.** The follow-up of N6 computed 39 odds ratios after seeing the N6 result: 12 by direction, 12 by timing and 15 by calendar period ([odds_ratios.csv](../results/posthoc/N6_followup/odds_ratios.csv)). About two would exclude 1 by chance at the 95% level.
13. **The sleep signal is a phone estimate.** The dataset infers sleep from phone sensors (Chen et al., 2013; error about ±32 minutes, Nepal et al., 2024). N6 shows that a week of unusual phone-estimated sleep goes with a symptom rise. It does not show that sleep itself changed.

## What was done, and what remains

The 26 Nov version of this document proposed three follow-ups. All three became analyses of Amendment 2 and have been run:

1. **The released Feng code on the identical split** became N7. Its rule returned "not settled": past answers lead clearly, and the features' gain has an interval from −0.006 to +0.032.
2. **Change weeks and per-person lift** became N3.
3. **A stale-against-refreshed model test** was dropped. N1, N3 and N6 found no sensor skill that could age.

What remains:

- A replication on GLOBEM under its own registration, with the targets listed in [docs/globem/README.md](globem/README.md).
- Richer sensing than the six registered features, which this study does not test.
- A dataset without a pandemic in the middle, to date the PHQ-4 decay beyond one year.

The pandemic confound in item 2 of Limits cannot be removed with public data known to us. In GLOBEM (collections from 2018 to 2021), only gaps between the 2018 and 2019 collections avoid March 2020.

## References

- Chen Z, Lin M, Chen F, Lane ND, Cardone G, Wang R, Li T, Chen Y, Choudhury T, Campbell AT (2013). Unobtrusive sleep monitoring using smartphones. *Pervasive Computing Technologies for Healthcare (PervasiveHealth)*.
- DeMasi O, Kording K, Recht B (2017). Meaningless comparisons lead to false optimism in medical machine learning. *PLoS ONE* 12(9): e0184604. https://doi.org/10.1371/journal.pone.0184604
- Feng et al. (2026). arXiv:2601.03603; UMAP '26, https://doi.org/10.1145/3774935.3812715
- Gala et al. (2026). IEEE/ACM CHASE, https://doi.org/10.1109/CHASE69719.2026.00011
- Nepal S, et al. (2024). Capturing the College Experience. *Proc. ACM IMWUT* 8(1). https://doi.org/10.1145/3643501
- Xu X, et al. (2022). GLOBEM Dataset: Multi-Year Datasets for Longitudinal Human Behavior Modeling Generalization. arXiv:2211.02733
