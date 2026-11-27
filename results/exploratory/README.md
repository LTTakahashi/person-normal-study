# Exploratory results: what sensing adds (Amendment 2)

**Status: exploratory.** Amendment 2 ([osf.io/rf97d](https://osf.io/rf97d)) was registered on 2026-11-27 at 00:54:32 UTC, after every registered result (Modules A to F) had been read. Its analyses were chosen with that knowledge. Each module was frozen before its one run on the real tables (freeze times and hashes in [docs/provenance.md](../../docs/provenance.md), section 7). No registered verdict changes. Sections marked **post hoc** are not in Amendment 2 either; they are description.

All intervals are 95% intervals from 2,000 bootstrap draws that resample people, unless a row says otherwise. Rows resting on fewer than 10 people are blank in the tables.

## In brief

The registered study asked whether a personal baseline expires. Amendment 2 asked what the phone adds once identity, the calendar and the person's own answers are accounted for. The answer changes how the benchmark scores should be read.

1. **The person's answers are a baseline that lasts.** A 4-week PHQ-4 baseline is still a better reference than the group after three years (N4; the interval of its expiry age runs from 85 weeks to beyond 156). Past answers forecast next week at r = 0.819, against r = 0.857 for a second answer given in the same week (N5). Little is left for any predictor.
2. **The phone's readings are a baseline that expires, and they encode who and when.** Place baselines expire in 6 to 11 weeks (N4). The six features decode break weeks and the remote period on held-out people (AUC 0.81 and 0.91; N2). Dates in their place do as well (N1).
3. **Benchmark accuracy is accuracy on weeks that do not change.** 30% of Feng test samples change class. On those, every predictor is right less than 40% of the time. On the other 70%, past answers are right 90% of the time (N3).
4. **Within a person, one weak and concurrent trace.** An unusual sleep week goes with a sharp PHQ-4 rise in the same week (odds ratio 1.54 [1.20, 1.96]; N6). It does not lead the rise, and as an alarm it is nearly useless (post hoc).
5. **The published sensing models are identity models.** Run on the authors' own file, the released code comes within 0.02 of the printed accuracy in 26 of 32 runs. Past answers beat its best model by 0.088 [0.054, 0.128] on the same samples. Without the identity input the models score at the level of always predicting Normal; with it, at the level of ID only (N7).
6. **The two 2026 benchmarks rest on one group of students (post hoc).** The distributed Feng file holds 120 users, not the 215 printed. All 120 are in the Gala sample. They gave 2.5 times as many answers as the other students, at the same symptom level.

## The seven analyses

| | Question | Result | Deciding numbers |
|---|---|---|---|
| [N1](#n1-dates-in-place-of-the-features) | Do the features add anything beyond dates and past answers? | supports the reading | features − dates: −0.008 [−0.020, +0.003] accuracy |
| [N2](#n2-what-the-features-decode) | Do the features carry the calendar? | supports the reading | AUC break 0.814, remote 0.913 |
| [N3](#n3-weeks-where-the-class-changes) | How do predictors do where the class changes? | counts against (registered rule); no feature gain | sensing − EWM +0.040 [+0.017, +0.063]; features only +0.001 [−0.012, +0.014] |
| [N4](#n4-how-long-a-baseline-stays-usable) | How long does a baseline stay usable? | supports the reading | PHQ-4 > 156 weeks; locations 6 weeks |
| [N5](#n5-how-much-is-left-for-any-predictor) | How close are past answers to the ceiling? | supports the reading | r 0.819 against ceiling 0.857 |
| [N6](#n6-sensor-alarms-in-weeks-with-a-sharp-rise) | Do alarms come with sharp rises within a person? | counts against, through sleep | sleep odds ratio 1.535 [1.197, 1.956] |
| [N7](#n7-the-released-feng-code-on-its-own-data-file) | Does Q1 hold on identical samples, and what do the released models' features add? | not settled (Q7.1 supports; Q7.2, Q7.3 open) | EWM − best released +0.088 [+0.054, +0.128]; features − constant +0.012 [−0.006, +0.032] |

"Supports the reading" means the result agrees with the reading that sensing adds nothing beyond identity, calendar and answer history. The rules are in the amendment and in each `*_verdict.md`.

## N1. Dates in place of the features

[Verdict](N1_dates/n1_verdict.md) · [scores](N1_dates/n1_scores.csv) · methods: [docs/exploratory/ladder](../../docs/exploratory/ladder/methods.md)

**Question.** On the Feng task, do the six features add anything to the registered sensing model beyond the calendar and the person's past answers?

**Measure.** The registered reference sensing model is refitted three ways on the registered sample and split (213 people, 5,156 test samples): (a) as registered, with the six feature deviations and the EWM level; (b) with date fields (term phase, week of term, break days, remote period) in place of the features; (c) with the EWM level alone.

**Result: supports the reading.**

| Variant | Inputs | Accuracy (95% interval) | Macro-F1 |
|---|---|---|---|
| (a) | six features + EWM level (registered) | 0.7151 [0.6811, 0.7494] | 0.5639 |
| (b) | dates + EWM level | 0.7232 [0.6896, 0.7570] | 0.5912 |
| (c) | EWM level alone | 0.7180 [0.6840, 0.7524] | 0.5641 |

- **(a) minus (b): −0.0081 [−0.0204, +0.0029]. (a) minus (c): −0.0029 [−0.0090, +0.0031].** Both intervals lie below +0.02. The features add nothing measurable, and the dates do at least as well.
- **Check.** Variant (a) reproduces the registered sensing row exactly (0.7151).

## N2. What the features decode

[Verdict](N2_decode/n2_verdict.md) · [AUC](N2_decode/n2_auc.csv)

**Question.** Do the six weekly features, each as a deviation from the person's own mean, carry the calendar?

**Measure.** Two classifiers on held-out people (five folds by person; 165 people, weeks with all six features valid): break week against in-term week, and remote period against pre-remote.

**Result: supports the reading.**

- **Break against term: AUC 0.814 [0.801, 0.825].**
- **Remote against pre-remote: AUC 0.913 [0.902, 0.924].**
- The registered self-similarity result (Module C) gives the third part: the six-feature vector is nearer to the same person's own earlier week than to anyone else's in 94.6% of weeks one week apart, and 74.2% three years apart.

So the features know who the person is and where the calendar stands, much better than they know the person's symptoms (week-level links under 0.07; Q4).

## N3. Weeks where the class changes

[Verdict](N3_change/n3_verdict.md) · [accuracy by part](N3_change/n3_accuracy_by_part.csv) · [per-person lift](N3_change/n3_person_lift.csv)

**Question.** The benchmarks score accuracy over all test samples. How do the predictors do on the samples that matter clinically, those where the class differs from the person's last known answer?

**Result: counts against the reading by the registered rule. The comparison that isolates the features shows no gain.**

| Feng task, 0-2 cut-points | Change samples (30%) | Stay samples (70%) | All |
|---|---|---|---|
| Always Normal | 0.313 | 0.644 | 0.546 |
| ID only | **0.397** | 0.724 | 0.627 |
| Last answer | 0.000 | 1.000 | 0.704 |
| EWM of past answers | 0.287 | **0.899** | 0.718 |
| Sensing model (a) | 0.326 | 0.879 | 0.715 |

1,529 of 5,156 test samples (29.7% [26.4%, 32.8%]) are change samples, from 179 people. On the Gala task, 22.8% are.

- **Benchmark accuracy is mostly accuracy on weeks that do not change.** Every predictor is right on fewer than 40% of change samples. The best on them is ID only (0.397), which always predicts the person's usual class.
- **The registered quantity.** Sensing minus EWM on change samples is +0.0399 [+0.0166, +0.0629], so the rule returns "counts against". On stay samples the same difference is −0.0204 [−0.0367, −0.0058], and over all samples −0.0025.
- **What causes it.** The registered quantity compares a fitted classifier with the EWM level cut into a class. Model (a) minus model (c) differs only in the six features. On change samples it is +0.0013 [−0.0117, +0.0144]. The simulations had warned of this: in worlds with no sensor signal, the registered quantity averaged +0.014 and returned "counts against" in 1 of 5 worlds, while (a) minus (c) stayed at zero ([docs/exploratory/ladder/deviations.md](../../docs/exploratory/ladder/deviations.md)). The shift trades accuracy on stay samples for accuracy on change samples. It is a property of the classifier, not of the sensors.
- **Per-person lift over ID only:** EWM +0.083 [+0.051, +0.116]; 34.7% of people gain over ID only, and the rest tie or lose.

![Accuracy on change and stay samples, and the paired differences that isolate the features](fig_change_weeks.png)

*Figure: (a) N3, Feng task, 0-2 cut-points, 5,156 test samples from 213 people; a "week" here is one test sample, the class of one answer. (b) Paired differences in accuracy: grey, the registered quantity (sensing model minus EWM); dark, model (a) minus (c), which differs only in the six features; green, (a) minus (b), features against dates. Whiskers: 95% intervals.*

## N4. How long a baseline stays usable

[Verdict](N4_expiry/n4_verdict.md) · [ages](N4_expiry/expiry_ages.csv) · [curves](N4_expiry/slope_by_gap.csv) · methods: [docs/exploratory/expiry](../../docs/exploratory/expiry/methods.md)

**Question.** After how many weeks does comparing a person with their own past stop being better than comparing them with everyone else?

**Measure.** Take a baseline of L weeks that ends g weeks before a target week. Regress the target week on the baseline mean, across people. A deviation from the baseline is less variable than a deviation from the group mean exactly when this slope is above 0.5. The expiry age is the first gap at which the slope stays below 0.5 for four gaps in a row. The shared calendar is removed (B14); the version without that step is reported beside it.

**Result: supports the reading.**

| Series | Expiry age, 4-week baseline | 1-week baseline | 13-week baseline | People |
|---|---|---|---|---|
| Locations visited | **6 weeks** [5, 8] | 4 [3, 5] | 9 [6, 14] | 165 |
| Distance travelled | **11 weeks** [7, 21] | 5 [3, 6] | 38 [31, > 156] | 165 |
| Sleep duration | 15 weeks [8, 52] | 8 [5, 17] | 37 [10, > 156] | 166 |
| Sedentary time | 36 weeks [25, 55] | 14 [8, 19] | 53 [35, > 156] | 166 |
| Number of unlocks | 75 weeks [42, 129] | 52 [34, 79] | 123 [57, > 156] | 166 |
| Phone-unlock time | > 156 weeks [100, > 156] | 142 [31, > 156] | > 156 [140, > 156] | 166 |
| PHQ-4 total | **> 156 weeks** [85, > 156] | > 156 [25, > 156] | > 156 [> 156, > 156] | 178 |

Intervals are the 2.5th and 97.5th percentiles of the age over 2,000 person-bootstrap draws.

- **The PHQ-4 baseline does not expire within three years.** For a 4-week baseline, the slope is 0.874 at one week, 0.674 [0.563, 0.766] at one year and 0.642 [0.440, 0.842] at three years. In 91% of bootstrap draws it never falls below 0.5.
- **The place baselines expire within one to three months.** For locations visited, the slope is 0.357 [0.289, 0.416] at 13 weeks and 0.196 at one year. A longer baseline barely helps: 9 weeks with a 13-week baseline.
- **This sharpens Q2 and Q3.** The registered retest correlation of the PHQ-4 falls steadily (Q2). That decline is real, but it never reaches the point where the person's own past stops being the better reference. The phone's place baselines reach that point within a term.

![Slope of the target week on a 4-week baseline, by gap; and the share of variance of one weekly answer that past answers reach](fig_expiry_headroom.png)

*Figure: (a) N4, shared calendar removed, 165 to 178 people; bands are 95% person-bootstrap intervals for the PHQ-4 and locations visited. Fewer people contribute beyond two years (88 to 144 at 156 weeks), and the distance curve is noisy there. (b) N5: the forecast R² of the one-step state-space forecast on all 9,330 scored weeks; the ceiling is the correlation of two answers in the same ISO week (2,696 scored weeks with a pair, 177 people). Whiskers: 95% intervals.*

## N5. How much is left for any predictor

[Verdict](N5_headroom/n5_verdict.md) · [predictors](N5_headroom/predictors.csv) · [differences](N5_headroom/differences.csv)

**Question.** How close do a person's past answers come to the best possible forecast of next week's PHQ-4?

**Measure.** On the scored part of Module F (the last 40% of each person's weeks), three predictors of the week's first answer: the EWM level of past answers; the one-step forecast of the registered state-space model, fitted on the earlier weeks only; and a second answer given in the same week. Two answers in the same week share the week's true state, so their correlation is the reliability of one answer. It is also the largest share of variance that any predictor of a single answer can explain.

**Result: supports the reading.**

- **Past answers come within 0.04 in r of a second answer from the same week.** The state-space forecast reaches r = 0.819 [0.770, 0.858]. A second answer in the same week reaches r = 0.857 [0.811, 0.891]. The difference is 0.038 [0.011, 0.067], and 0.018 [0.000, 0.045] on the same weeks.
- **In variance, 0.19 is left, and it is in the present week.** Past answers explain 0.670 [0.592, 0.736] of the variance of one answer. The reliability ceiling is 0.857. The gap of 0.186 [0.145, 0.235] is the part of this week's true state that the past does not predict. The remaining 0.14 is error in the answer itself.
- **Consequence.** A sensor cannot improve a forecast that is already at its ceiling. It could only help read the present week: what changed since the last answer. That is where N6 looks.

## N6. Sensor alarms in weeks with a sharp rise

[Verdict](N6_crossover/n6_verdict.md) · [odds ratios](N6_crossover/n6_odds_ratios.csv) · [counts](N6_crossover/n6_counts.csv) · methods: [docs/exploratory/crossover](../../docs/exploratory/crossover/methods.md)

**Question.** Within a person, do sensor alarms come with sharp rises in the PHQ-4 more often than in that person's comparable weeks?

**Measure.** A rise week is a week whose answer is a reliable rise (B16: more than 3.32 points) over the previous answered week, at most two weeks before. Each is matched with up to four of the same person's answered weeks in other terms, at the same phase and week of term (within one). The exposure is the registered two-SD alarm (B15), in either direction, in the rise week or the week before. Conditional logistic regression gives one odds ratio per feature and timing.

**Result: counts against the reading, through one feature.**

- **Events.** 737 rise weeks (3.4% of evaluable weeks), 736 with controls, from 138 people, with 2,919 control weeks.
- **Sleep in the same week.** Odds ratio 1.535 [1.197, 1.956]; its 99.6% interval [1.087, 2.165] excludes 1. With controls at the exact week of term (a sensitivity run that is not in the amendment): 1.589 [1.229, 2.071].
- **Nothing else.** The other 11 odds ratios lie between 0.823 and 1.269. All their 95% intervals lie inside 0.5 to 2.0. Sleep in the week before: 1.171 [0.894, 1.494].

![Odds ratios of an alarm in rise weeks against the same person's matched weeks](fig_crossover.png)

*Figure: (a) the 12 registered odds ratios. (b) post hoc: the same-week alarm split into unusually high and unusually low values. Grey band: 0.5 to 2.0, the amendment's "supports" range. 95% intervals from 2,000 draws that resample people. 736 rise weeks with controls, 138 people.*

## Post hoc follow-up of the sleep signal

[Tables](../posthoc/N6_followup/followup.md) · script: [scripts/posthoc/n6_followup.py](../../scripts/posthoc/n6_followup.py)

**Not registered and not in Amendment 2.** These questions were chosen after the N6 result was read, so the numbers are description, not tests. The script computed 39 odds ratios: 12 by direction, 12 by timing and 15 by calendar period. About two would exclude 1 by chance at the 95% level. Eleven of the 39 intervals exclude 1. Five are the N6 sleep result split by calendar period, five are direction splits, and one is a timing split; one in twelve timing splits is about what chance gives.

1. **Sleep departs in both directions.** Unusually long sleep 1.565 [1.105, 2.148]; unusually short sleep 1.428 [0.988, 1.971].
2. **Mobility has a direction that the two-sided alarm hides.** Unusually low distance travelled goes with rises (1.474 [1.079, 2.026]). Unusually high distance goes against them (0.601 [0.389, 0.870]). The registered alarm counts both directions as one exposure, and its odds ratio for distance is 1.002.
3. **The signal is concurrent, not leading.** A sleep alarm one week after the rise: 1.017 [0.794, 1.260]. Two weeks before: 1.037 [0.797, 1.307].
4. **It holds across the calendar.** In term 1.395 [1.027, 1.821]; before the March 2020 closure 1.541 [1.093, 2.105]; after it 1.527 [1.040, 2.194]. Exam weeks rest on 29 informative rise weeks (2.950 [1.387, 6.110]).
5. **As an alarm it is nearly useless.** Over 19,742 evaluable weeks, 3.45% are rise weeks. A sleep alarm flags 13.2% of weeks and catches 17.5% [14.4%, 20.5%] of rises. After a sleep alarm, a rise follows in 4.6% [3.6%, 5.6%] of weeks, 1.32 times the base rate. An alarm on any of the six features flags 58.2% of weeks, and a rise follows in 3.6%, 1.05 times the base rate [0.98, 1.11].

**Reading.** Within a person, the sensor carries a small, concurrent trace of symptom change: disrupted sleep and reduced travel in the week the PHQ-4 jumps. It is too weak to act on as an alarm. It is consistent with N5, which puts the only room for a sensor in the present week.

The sleep feature is not measured sleep. The dataset estimates it from the phone's own sensors with the method of Chen et al. (2013), with an error of about ±32 minutes (Nepal et al., 2024). A week of unusual "sleep" can also be a week in which the phone lay unused, dark and still for longer or shorter than usual.

## N7. The released Feng code on its own data file

[Verdict](N7_feng/q7_verdict.md) · [scores](N7_feng/scores.csv) · [paired differences](N7_feng/paired_differences.csv) · [every released model](N7_feng/attribution_all_models.csv) · [reproduction](N7_feng/reproduction_check.csv) · [seeds](N7_feng/dl_seed_sensitivity.csv) · methods: [docs/exploratory/feng](../../docs/exploratory/feng/methods.md)

**Question.** The registered Q1 compared the no-sensor predictors on a rebuilt sample with scores printed in the paper. Does the comparison hold when the released code and the no-sensor predictors are scored on the same test samples, from the file the authors distribute? And do the features add anything to the released models beyond a constant or the date?

**Measure.** The code released with Feng et al. (commit `6d66e959`) was run unmodified on their 35-feature file: 120 users, 5,171 test samples. The six machine-learning models ran with and without the user-identity input, and the four deep models with it, each with the 7-day and 14-day windows. The deep models also ran with four more seeds. The code was then run on two copies of the file in which only the feature columns differ: every feature constant, and the features replaced by date fields. The no-sensor predictors were computed on the same test samples from the file's own user, date, score and split columns. Three paired differences decide the result. Q7.1 is the best no-sensor predictor (chosen on validation) minus the best released model (chosen on test). Q7.2 is the best released model with its original features minus the same model with constant features. Q7.3 is the same with date fields in place of the features.

**Result: not settled by the amendment's rule.** Q7.1 supports the reading. Q7.2 and Q7.3 have intervals that reach past +0.02 on one side and below 0 on the other.

| Same 5,171 test samples, 120 people | Accuracy (95% interval) | Macro-F1 |
|---|---|---|
| EWM of past answers (chosen on validation) | **0.7378** [0.7010, 0.7744] | 0.6315 |
| Last answer | 0.7223 [0.6858, 0.7580] | 0.6225 |
| Best released model (logistic regression, identity, 14 days) | 0.6498 [0.5948, 0.7001] | 0.4981 |
| ID only | 0.6420 [0.5849, 0.6983] | 0.5118 |
| Always Normal | 0.5523 [0.4818, 0.6200] | 0.1779 |
| *Printed in the paper: best model (MLP)* | *0.6662* | *0.5439* |

- **The released code reproduces most of the paper, not all of it.** The file matches the paper on every count except users (section 3 of the methods). 26 of 32 model, window and identity cells come within 0.02 of the printed accuracy. Six miss: logistic regression without identity scores 0.540 and 0.545 against a printed 0.312; with identity, 0.647 and 0.650 against 0.615; the MLP scores 0.638 and 0.637 against 0.6662. The printed best, the MLP at 0.6662, is not reached: over five seeds the MLP scores 0.633 to 0.643.
- **Past answers beat every released model on identical samples.** Q7.1: +0.088 [+0.054, +0.128]. The last answer alone is ahead by 0.073 [0.037, 0.111]. The best released model is level with ID only: ID only minus best, −0.008 [−0.026, +0.009].
- **Without identity, the released models score at the level of always predicting Normal.** The 12 runs without the identity input score 0.505 to 0.562, against 0.552 for always Normal. With constant features and no identity they score exactly 0.552. With constant features and identity, the best of them scores exactly what ID only scores, 0.642.
- **With identity, the features add about one point, and not clearly.** For the best model, original minus constant features is +0.012 [−0.006, +0.032], and original minus dates is +0.002 [−0.023, +0.030]. Over all 20 runs with identity, the median gain over constant features is +0.011, and 2 of 20 intervals lie wholly above 0 (LSTM-Attention, both windows). Over dates the median is −0.002. The best model with dates in place of the features (LightGBM, 7 days, 0.6631) scores above the best model with the features.

![The released Feng models against past answers, and what their features add over a constant or the date](fig_feng_released.png)

*Figure: N7, same 5,171 test samples from 120 people, 0-2 cut-points. (a) Accuracy of each released model with its original features, with (filled) and without (open) the identity input; circles 7-day, squares 14-day windows. Lines: no-sensor predictors on the same samples; band: 95% interval of the EWM. (b, c) Paired accuracy differences of the same model and window, original features minus constant features or minus date fields; grey band ±0.02. Deep models need the identity input and appear only in (b). Whiskers: 95% person-bootstrap intervals.*

**Reading.** Q1's verdict holds like for like, with a larger margin: past answers lead the published best by 0.051 in Q1 and lead the rerun best by 0.088 in N7. What the released models score comes from the identity input. Without it they score at the level of always predicting Normal. With it they score what ID only scores, plus at most a point or two from the features, which dates match.

The rule's result rests on one model chosen on the test set. The simulations had warned that this choice favours the original features. The count over every released run, beside the rule, is the more informative summary.

## Who is in the benchmark samples (post hoc)

[Description](../posthoc/benchmark_coverage/coverage.md) · [counts](../posthoc/benchmark_coverage/sample_counts.csv) · [in against out](../posthoc/benchmark_coverage/in_vs_out.csv) · script: [scripts/posthoc/benchmark_coverage.py](../../scripts/posthoc/benchmark_coverage.py)

**Not registered.** Written after the Feng file was found to hold fewer users than printed.

- **The distributed Feng file holds 120 users.** The paper prints 215. Its other counts match the file: 24,778 samples, 62.46% in the lowest class, 5,171 test samples.
- **The two benchmarks are the same students.** All 120 are in the Gala sample (121 people under definition b) and in the main study set of 178. 97 of the 218 students with answers are in neither benchmark.
- **They answer more, not differently.** Mean PHQ-4 2.43 inside the Feng file against 2.51 outside (difference −0.08 [−0.56, +0.39]). Answers per person: 222 against 89. Share who completed the study: 0.81 against 0.21.

The registered Q1 used a rebuilt sample of 213 users and compared it with printed scores. N7 used the file itself and scored both sides on the same samples. Both put past answers ahead: by 0.051 against the printed best in Q1, and by 0.088 [0.054, 0.128] against the rerun best in N7.

## Limits of Amendment 2

1. **Exploratory.** The analyses were chosen after the registered results were read. The rules are on intervals, but the predictions were not blind.
2. **N3's registered quantity is confounded with model form.** Read the (a) − (c) contrast, which differs only in the six features.
3. **N6's matching window.** Controls within one week of term do not remove a calendar effect confined to a single week of term. The exact-week sensitivity run gives the same sleep result.
4. **Post hoc results are description.** 39 odds ratios were computed after N6 was read; about two would exclude 1 by chance.
5. **The pandemic.** Gaps beyond one year cross March 2020 (N4). Post hoc, the sleep association is similar before and after the closure.
6. **Six features.** The conclusions concern the six registered weekly features. Richer sensing is not tested here.
7. **N7 rests on the released code and file as distributed.** The file holds 120 users where the paper prints 215, and the 5-feature setting could not be run because its file is not in the archive. The rule picks the best released model on the test set; the count over every run is reported beside it.

## Files

- Per analysis: `N1_dates/`, `N2_decode/`, `N3_change/`, `N4_expiry/`, `N5_headroom/`, `N6_crossover/`, `N7_feng/`; each has a `*_verdict.md` and its tables.
- [ladder_verdicts.md](ladder_verdicts.md): N1 to N3 against their rules.
- Methods and declared deviations: [docs/exploratory/](../../docs/exploratory/).
- Figures: [fig_change_weeks.png](fig_change_weeks.png), [fig_expiry_headroom.png](fig_expiry_headroom.png), [fig_crossover.png](fig_crossover.png), [fig_feng_released.png](fig_feng_released.png).
- Code: `src/pnstudy/explore_*.py`, `scripts/feng/`, `scripts/posthoc/`. `make exploratory-expiry exploratory-crossover exploratory-ladder posthoc` re-runs everything that needs only the Kaggle data. `make exploratory-feng` (N7) and `make posthoc-coverage` also need the Feng data file, and N7 needs the released code (see [scripts/feng](../../scripts/feng/)).

## References

- Chen Z, Lin M, Chen F, Lane ND, Cardone G, Wang R, Li T, Chen Y, Choudhury T, Campbell AT (2013). Unobtrusive sleep monitoring using smartphones. *Pervasive Computing Technologies for Healthcare (PervasiveHealth)*.
- Feng et al. (2026). arXiv:2601.03603; UMAP '26, https://doi.org/10.1145/3774935.3812715. Code: https://github.com/KaiDF/Study_MentalHealth_Forecasting (commit `6d66e959`).
- Gala et al. (2026). IEEE/ACM CHASE, https://doi.org/10.1109/CHASE69719.2026.00011
- Nepal S, et al. (2024). Capturing the College Experience. *Proc. ACM IMWUT* 8(1). https://doi.org/10.1145/3643501
