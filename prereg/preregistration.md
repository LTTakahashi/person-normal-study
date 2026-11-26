# Does a personal baseline expire? Pre-registration for a four-year audit of the College Experience Study

**Author:** Luiz Takahashi
**Drafted:** 2026-11-22 18:32 UTC
**Status:** frozen draft for public posting. No analysis listed in section 6 has been run on the real data.
**Source plan:** "Does a personal baseline expire? Plan for a four-year audit of the College Experience Study", 21 Nov 2026.

## 1. What this document fixes

Six questions about how long a person's own baseline stays true, each with a prediction and a result that would prove it wrong.
The predictions in section 3 are copied word for word from the plan of 21 Nov 2026.
Sections 4 to 7 fix the definitions, analyses and verdict rules needed to test them.
Section 8 lists every change from the plan, all made before any outcome was computed.

## 2. Data, and what has been seen

**Data.** The public College Experience Study dataset (Nepal et al., 2024, Proc. ACM IMWUT 8(1), doi 10.1145/3643501), downloaded from Kaggle.
Archive SHA-256: `5acb29a6374cdc47f80d9b6c07bf0ef2d6d98562ed88eea004458c8afdcd7805`.
Only the demographics, survey and daily-sensing files are read. The raw call, SMS, app and unlock logs are never extracted or read.

**Analysis tables.** Built by `src/pnstudy/data/build_person_week.py` (SHA-256 `54609b666d7d313e44ca927a2746dfb6358bc7a94d613968134639300756a667`); the build is deterministic.

| Table | Rows | SHA-256 |
|---|---|---|
| `person_week.parquet` | 31,818 person-weeks, 220 IDs | `a3f959e6801084da742f463d82119bf423eeba448bb6596f25eb3ec383f7103b` |
| `person_day.parquet` | 216,065 person-days | `56311df8a21a26deb51d4f7142bd05a385a583dc0f57b6cb76a274ddebcdc62a` |
| `phq4_answers.parquet` | 35,348 answers, 218 IDs | `de3900409b579154ce1691cf136ceee032b2907affa8ecbc6ecd5a3c201092a6` |

**Computed on the real data so far (structure only).** Counts of people, rows and columns; date ranges; coverage and missingness;
the number of answers per person and per week; the marginal distribution of PHQ-4 totals (33.9% are 0; 62.4% are 2 or less; 71.5% are 3 or less);
weekly averages of six sensing features stored in the table; platform counts; value ranges of the sensing columns.

**Not computed on the real data.** Any retest or auto-correlation; any correlation between PHQ-4 answers at different times;
any within- or between-person variance share; any association between a sensing feature and the PHQ-4; any predictor or model score.

**Simulation.** All analysis code in section 9 was tested on simulated data only (82 tests pass; recovery study of 100 replicates per world and score type).

## 3. Questions, predictions and what would prove us wrong (verbatim from the plan)

### Q1. Does the label pass the same exam?

Score predictors that use no sensing on the two published tasks, with the same splits and metrics. The predictors are the person's last answer, a weighted mean of their past answers, the average of everyone else that week, and a model given only the user ID.

**We predict:** the best no-sensor predictor lands within 0.02 accuracy of the published sensing models on each task, or above them. The ID-only model recovers at least two thirds of the macro-F1 gain reported for adding a user ID.

**We are wrong if:** a sensing model beats the best no-sensor predictor by more than 0.03, with a 95% interval that excludes zero.

### Q2. How long does the PHQ-4 baseline last?

Compute the retest correlation for every gap from one week to three years. Fit a model with a stable part, a slow part, a fast part and error.

**We predict:** the curve keeps falling after one term. It is about 0.7 at one week, 0.50 to 0.55 at one term, 0.40 to 0.50 at one year and 0.30 to 0.42 at three years. A slow part with a half-life between six months and two years holds at least 15% of the variance.

**We are wrong if:** the curve is flat within 0.05 from one term to three years. Then the baseline is fixed, and that number is good news for personalization.

### Q3. Do the phone's baselines expire faster than the person's?

Draw the same curve for six features fixed in advance: sleep duration, phone-unlock time, number of unlocks, sedentary time, distance travelled and locations visited. First remove what all students share in a given week.

**We predict:** the three place-and-movement features fall below the PHQ-4's one-year retest, with jumps at term changes, March 2020 and operating-system releases. Sleep and phone-use features stay above it.

**We are wrong if:** no feature falls more than 0.05 below the PHQ-4 curve at one year. Then there is one clock, not two.

### Q4. Who, which term, or which week?

Split each feature and the PHQ-4 into three levels: the person's four-year mean, each term's departure from it, and each week's departure from its term. Correlate feature and PHQ-4 at each level.

**We predict:** for the strongest features the link is 0.1 to 0.3 between people, smaller between a person's terms, and under 0.05 between weeks inside a term. At least half of the term-level link disappears once the shared calendar is removed.

**We are wrong if:** the week-level link is as large as the term-level link. Then week-by-week sensing works, and the plan says so.

### Q5. When the context moves, does a deviation keep its meaning?

Three tests use the context changes the data already contains.
1. Set an alarm on pre-pandemic data: a weekly value more than two standard deviations from the person's previous-term mean. Count students flagged in spring 2020 and students whose PHQ-4 rose by a reliable amount.
2. Fit the within-person slope from sensor deviation to PHQ-4 change three times: before, during and after the remote period.
3. Repeat test 2 around ordinary switches: term to break, and on campus to away.

**We predict:** the alarm flags more than 60% of students on at least one movement feature, while fewer than 25% show a reliable rise. The slopes differ by a factor of two or more across the three periods.

**We are wrong if:** the slopes agree within their intervals across periods. Then a deviation means the same thing in any context.

### Q6. How many questionnaires can sensing save?

Thin each person's answers to one every 2, 4, 8, 13 and 26 weeks. Carry the baseline forward, with and without sensing between answers.

**We predict:** with no sensing, one answer a month costs 0.02 to 0.03 balanced accuracy against weekly asking, and one answer a term costs 0.03 to 0.06. Sensing between answers recovers less than a quarter of the loss at one answer a term.

**We are wrong if:** sensing recovers more than half of that loss. That would be the first measured case for sensing as a baseline extender, and it becomes the headline.

## 4. Definitions

### 4.1 Decisions on the published benchmarks

| ID | Decision |
|---|---|
| A1 | Q1 is registered on the Feng et al. (2026, arXiv 2601.03603v2) task. Gala et al. (2026, IEEE/ACM CHASE, doi 10.1109/CHASE69719.2026.00011) was available as an abstract only. Its task will be added by a dated amendment before its sample is built. |
| A2 | Feng's sample is rebuilt from the archive. The authors' processed person-level file is not downloaded. Targets printed in the paper: 215 users; 24,778 samples; 62.46% in the lowest class. Target derived from the paper's tables, conditional on its stated 20% test split: 5,171 test samples with class counts 2,856 / 1,639 / 438 / 238. |
| A3 | "The published sensing models" are Feng's models with a user embedding (Table 2): highest accuracy 0.6662; best macro-F1 0.5808 at accuracy 0.6416. Scores implied without the user embedding (Table 2 minus Table 4; accuracy 0.3124 to 0.5573; derived, not printed) are a secondary target. |
| A4 | The Q1 verdict uses the published point score minus our no-sensor score, with an interval from a 2,000-draw person bootstrap of our score; the published score is treated as fixed. A paired comparison against our own reference sensing model on the same split is reported beside it. |
| A5 | Reference sensing models, fixed in advance and tested forward only: an L2-penalised logistic regression and a gradient-boosted tree model. Inputs are the six weekly features as deviations from the person's baseline window, plus the carried-forward baseline. Sensing is credited with the better of the two, chosen on earlier weeks. |

### 4.2 Table definitions

| ID | Definition | Rule |
|---|---|---|
| B1 | Week | ISO calendar week, Monday start |
| B2 | Week with two or more answers | The first answer stands for the week. Same-week pairs are analysed apart, as a ceiling on reliability |
| B3 | PHQ-4 total | Sum of the four items for every row (182 stored totals differ from the sum, by 1 to 6 points) |
| B4 | Analysis set | The 218 IDs with a PHQ-4 answer. Main curves use the 178 with at least 52 answered weeks |
| B5 | Completers | IDs with at least one valid sensing week in the last ten weeks before their cohort's commencement. The count is reported against the paper's 123 |
| B6 | Cohort | By first record, split at 1 Sep 2018 (106 and 112 among the 218). Two late starters are flagged and dropped in a sensitivity run |
| B7 | Classes for Module A | 0-2 / 3-5 / 6-8 / 9-12 primary; 0-3 / 4-6 / 7-9 / 10-12 reported beside it |
| B8 | Yes/no label | PHQ-4 total of 3 or more |
| B9 | Periods | Pre-remote up to the week of 9-15 Mar 2020 (flagged as a boundary week); remote from 16 Mar 2020; post-return from 13 Sep 2021 |
| B10 | Term and phase | Calendar facts from the Dartmouth Registrar. A week takes the phase holding most of its days; a break week belongs to the term before it |
| B11 | On-campus week | A day is on campus if the maximum distance from campus is 5 miles or less, or any time is logged at a labelled campus place. A week is on campus if at least half of its known days are. Weeks with unknown status are left out of on/off contrasts |
| B12 | Valid week | At least four sensing days. For distance and locations visited, at least four days with that feature |
| B13 | Distance | Days above 40,075 km are set to missing. Weekly mean of log(1 + metres). Weekly median as a sensitivity run |
| B14 | Shared calendar | Leave-one-out mean of the other students in the same cohort and week, requiring at least 20 others |
| B15 | Two-SD alarm | A weekly value more than two of the person's own standard deviations (weekly values, previous term, at least four weeks) from their previous-term mean |
| B16 | Reliable rise | RCI = (y2 - y1) / (SD x sqrt(2 x (1 - r))) > 1.96, with y1 the last answer of winter term 2020, y2 each spring 2020 answer, SD the between-person SD of pre-remote first answers, and r the one-week retest from Module B. A student counts if any spring answer exceeds 1.96 |
| B17 | Intervals | Model-free quantities: 2,000-draw bootstrap that resamples people, never weeks. State-space fit: person-clustered sandwich intervals; a share near zero is judged by a likelihood-ratio test and BIC |
| B18 | Operating-system releases | Tested on release dates alone (no version field exists). Android 12 by its AOSP date, 4 Oct 2021. Android 12L is not counted |
| B19 | Platform | Weekly mode of the daily flag. Module C is run within platform. The 14 platform switchers are exploratory |
| B20 | Weeks after commencement | Dropped (189 person-weeks) |
| B21 | Day boundary and time zone | As given in the files |

### 4.3 Six features, fixed

Sleep duration (`sleep_duration`), phone-unlock time (`unlock_duration_ep_0`), number of unlocks (`unlock_num_ep_0`),
sedentary time (`act_still_ep_0`), distance travelled (`loc_dist_ep_0`) and locations visited (`loc_visit_num_ep_0`).
These are the six analysed by the study team in 2020 (Huckins et al., 2020, J Med Internet Res 22(6):e20185).
"Place-and-movement features" means sedentary time, distance travelled and locations visited. Anything else is labelled exploratory.

### 4.4 Gap anchors

One week = a gap of exactly 1 week. One term = gaps of 12 to 14 weeks pooled. One year = 50 to 54 weeks. Three years = 150 to 162 weeks.

## 5. Measurement model

Each weekly score is a shared calendar level plus a stable trait, a slow part, a fast part and error:
y_it = mu_t + u_i + a_it + s_it + e_it, with a_it = phi_a a_i,t-1 + eta_it and s_it = phi_s s_i,t-1 + zeta_it.
The retest at a gap of k weeks is r(k) = (var_u + var_a phi_a^k + var_s phi_s^k) / (var_u + var_a + var_s + var_e).
The half-life of the slow part is ln 0.5 / ln phi_a. The model is fitted by maximum likelihood in state-space form, which skips missing weeks.

## 6. Analyses

**Module A (Q1).** Rebuild Feng's samples (a 14-day window ending at a PHQ-4 answer; the first 7 days are the input at test time) and the per-user chronological 70/10/20 split by samples.
Check users, samples and class shares against the A2 targets before any score is computed.
The rebuild counts as matched if the sample count is within 2% of 24,778 and the lowest-class share within 1 percentage point of 62.46%; otherwise the comparison is labelled approximate.
Score four predictors that use no sensing: the person's last answer; an exponentially weighted mean of their past answers, with the weight chosen on earlier data; the leave-one-out mean of everyone else that week; and a model given only the user ID.
The "best no-sensor predictor" is chosen on the validation part, not the test part. Metrics are accuracy and macro-F1, pooled over test samples.

**Module B (Q2).** Retest correlation of first-of-week totals for every gap from 1 to 156 weeks (Pearson; Spearman beside it), then the model of section 5.
Outputs: the curve, variance shares, the half-life, and the weight each stretch of the past deserves when predicting a later week.

**Module C (Q3).** The same curve for the six features after B13 and B14, within platform, drawn over the PHQ-4 curve.
The PHQ-4 comparison curve is computed on the same people with the shared calendar removed in the same way.
Jumps: the retest of week pairs four weeks apart that straddle a term change, 16 Mar 2020 or an operating-system release, against pairs that do not.
Self-similarity: for each gap, the rate of students whose feature profile is nearer their own older profile than the median classmate's current one. Rates only.

**Module D (Q4).** Each feature and the PHQ-4 split into the person's four-year mean, each term's departure from it, and each week's departure from its term.
Variance shares and the correlation at each level, before and after B14. Descriptive and moment-corrected values are both reported; verdicts use the moment-corrected values.

**Module E (Q5).** Test 1: alarm thresholds (B15) set from each person's winter 2020 term and applied to their spring 2020 weeks; reliable rise by B16; both as shares of students with valid data in both terms.
Test 2: the within-person slope of the PHQ-4's departure from the person's term mean on the feature's departure from the person's term mean, fitted separately in the three periods of B9.
Test 3: the same slope in term weeks against break weeks, and on-campus weeks against away weeks (B11).

**Module F (Q6).** Each person's answers thinned to one every 2, 4, 8, 13 and 26 answered weeks. The label is B8.
Without sensing, the prediction for a week is the exponentially weighted mean of the retained answers before that week, cut at a threshold.
With sensing, the A5 models also receive, for each of the six features, the mean of the two weeks ending at the target week minus the mean of the four weeks ending at the latest retained answer, and the number of weeks since that answer.
Weights, thresholds and models are fitted on the first 60% of each person's weeks, pooled over people, and scored on the last 40%.
Output: balanced accuracy against prompts per year, with and without sensing.

**Module G.** Modules A and B on GLOBEM, run locally once access is granted. Not part of this registration's verdicts.

## 7. Verdict rules

Each prediction is reported as held, failed or undetermined, with its estimate, 95% interval and number of people. Every numeric range in a prediction is also reported individually as hit or missed.

| Q | Held | We are wrong |
|---|---|---|
| Q1 | The best no-sensor accuracy is 0.6462 or more (within 0.02 of 0.6662, or above). For the ID-only model, the share of the user-ID macro-F1 gain recovered, (F1 of ID-only minus F1 without ID) / (F1 with ID minus F1 without ID), has a median of two thirds or more over Feng's nine reconcilable models | 0.6662 minus the best no-sensor accuracy exceeds 0.03 and its 95% interval excludes zero |
| Q2 | r(one term) minus r(three years) has a 95% interval lying wholly above 0.05; the four anchor values fall in 0.65-0.75, 0.50-0.55, 0.40-0.50 and 0.30-0.42; the fitted slow part has a half-life of 26 to 104 weeks, a share of 0.15 or more, and is supported by the likelihood-ratio test | The 95% interval of r(one term) minus r(three years) lies wholly within -0.05 to 0.05 |
| Q3 | At one year, sedentary time, distance and locations visited each have a retest below the PHQ-4's, and sleep, unlock time and number of unlocks each have a retest at or above it | No feature's one-year retest is more than 0.05 below the PHQ-4's |
| Q4 | For the two features with the largest between-person correlation with the PHQ-4: that correlation is 0.1 to 0.3 in size; the term-level correlation is smaller; the week-level correlation is under 0.05; and the term-level correlation falls by at least half after B14 | For both of those features the week-level correlation is at least as large as the term-level correlation |
| Q5 | More than 60% of students are flagged on at least one place-and-movement feature and fewer than 25% show a reliable rise; and for at least four of the six features the largest period slope is at least twice the smallest in size | For at least four of the six features, all three pairwise differences between period slopes have 95% intervals that include zero |
| Q6 | Without sensing, balanced accuracy falls by 0.02 to 0.03 from weekly asking to one answer every 4 weeks and by 0.03 to 0.06 to one every 13 weeks; sensing recovers less than a quarter of the 13-week loss | Sensing recovers more than half of the 13-week loss. If the interval of the 13-week loss includes zero, the recovery share is undefined and Q6 is undetermined |

## 8. Robustness runs, limits and changes from the plan

**Robustness runs (all registered).** Rank correlations and an ordinal model for the floor; the completers (B5); each cohort separately; gaps that end before March 2020; leavers against stayers on their early curves; both sets of class cut-points (B7); the weekly median for distance (B13).

**Limits known from simulation.**
1. Retest by gap and the half-life are recovered with bias of 0.012 or less.
2. With integer scores and a floor, the error share reads about 0.04 too high and the stable and slow shares too low. Q2's shares are observed-score shares.
3. A share whose true value is zero is over-estimated, so such shares are judged by the likelihood-ratio test.
4. A six-month and a one-year half-life are confused in 7% to 20% of simulated studies. The design places a half-life within about a factor of two.
5. Descriptive level correlations in Module D carry over between levels; moment-corrected values are reported beside them.
6. The self-similarity rate stays near 1 under pure drift. It measures distinctiveness, not stability of level.
7. With no change at all, the two-SD alarm fires in 8.9% of weeks. That rate is reported as the floor.
8. The recovery study simulated missingness at random and dropout unrelated to the score.

**Changes from the plan of 21 Nov 2026, all made before any outcome was computed.**
1. The plan's statement that Feng's six strongest models score 0.62 to 0.67 without user identity was a misreading; those are scores with a user embedding (A3).
2. The gap between 71.5% and about 62% in the lowest class is a cut-point difference (3 or less against 2 or less), not a different sample (B7). Plan rule 3 is applied with that understanding.
3. The Gala task is deferred to an amendment (A1). Three numbers the plan quotes from that paper are unverified.
4. Feng's split is by samples, not weeks. The paper's derived test split is 55.2% in the lowest class.
5. Stored-total mismatches span 1 to 6 points. The files hold 220 IDs, 218 with an answer; the paper's 215 matches no set in the files.
6. The simulation script named in the plan was not available and was rebuilt; 34 of the plan's 36 simulated numbers reproduce within 0.02.
7. Verdict rules (section 7), gap anchors (4.4) and the Module E and F details (section 6) were written for this registration; the plan gave the predictions but not these operational rules.

**Amendments.** Any later departure is recorded with its date and reason in `prereg/amendments.md` before the affected analysis is run.

## 9. Code

The analysis library `pnstudy` (retest, state-space fit, decomposition, reliable change, bootstrap, forward testing, self-similarity) is fixed at the file hashes below.
SHA-256 of this manifest: `60ee62788357d4186453d9410330fbf0084a51fd4e19988700f1bd94b1a34935`.
The Module A sample builder, the A5 sensing models and the module runner scripts are not yet written. They will follow this document, be tested on simulated data first, and then be run once on the real data.

```
ae71325c1a3ef1af0f5dd1864725c4144a935c33d9a300c8ad7c88f02d3caf36  src/pnstudy/bootstrap.py
54609b666d7d313e44ca927a2746dfb6358bc7a94d613968134639300756a667  src/pnstudy/data/build_person_week.py
965267d2038b453443194e3d3d04d0a55ff757c6ecbe3a598ec302a9a444401a  src/pnstudy/data/__init__.py
447fcbf1656fb53423023e028a1ac554f793d2458df27a87de6d0fdf3ebc86d4  src/pnstudy/decompose.py
095e2930918452917832acfc731c867b5d78336f12139675b87cfa49943c3bca  src/pnstudy/forward.py
91bb961ab8d98bdfa55d486a30bfe8b2abb8b59d12871a91d9e3ba46a1eff0fe  src/pnstudy/__init__.py
5ac448e5871a164406e39a29b458d46db6d10a8c89b2d55e61c1b684373ed762  src/pnstudy/pdf_check.py
caedd91c9e66f29b4779af4ca604164d5ced5097ace25cf3f00d0fba5022ec76  src/pnstudy/rci.py
ecb3b079c11219adf0bd9827c4aeebedeaa1a54204a1cba0f95537a498b722a7  src/pnstudy/recovery.py
a19c26c6b136919b892a82d59708ee3c3bbea6b4fdebed769f2061041fa17608  src/pnstudy/retest.py
9499f0718c1ca982265f29aac1889a58bd35690bf2dcb7c31439e3401910a83e  src/pnstudy/similarity.py
af9d00144cd1ce6f78ddc5a746e1172c8990d123a0d63af4213567ceaedd4e3c  src/pnstudy/sim.py
fd68c63ebdaf66c9809b1551406fd481a051245fc16c69e138b47c01027daf57  src/pnstudy/statespace.py
cd5a1f8035ba62ea627acbe80d173b7070acacdc76e830ea17c2dcb45389c23a  tests/test_bootstrap.py
b0b8623fa79739c8e7d55200a2883728c3efa2dbc7ca2609d32158b7586d8b5c  tests/test_decompose.py
c5bcdc3bbd351b54ba933382614daaa7d56eaa53b7ee49f30620a4357185e6d9  tests/test_forward.py
83d29d4e39cf71a46aeb8947d4656c1d1555068ff824e573ac602deea2f7742a  tests/test_integration.py
567bd882f17a58652510cb8f9b2944da4809e22b77633a9b4103df0879ce46af  tests/test_pdf_check.py
4508ac3f49c41a27a9dd8a7a9ce51c60feb428dda5e071e5f34339467d5b0c0a  tests/test_rci.py
7993c81e66249387daa06d889a97193417d93b1ac3ac2d9fb101ad9ba982f047  tests/test_recovery_smoke.py
2c714bd767e15ca082c377fb540d8679e8c5611360a5f198e0adc46a0d18f6de  tests/test_retest.py
c617e6e433fc6f2798faf502fe7487092230a7edb8828c6b78a0fec4e3cdcc96  tests/test_similarity.py
f8a1cbe76336b000135decc59b4d4ef741dbe1ac7d7470acd7d1e61023d674a8  tests/test_sim.py
c4bb5bb01de719f840d051285206b9298d1d7c3203c7da5ca3f43a34eeddefb2  tests/test_statespace.py
```

## 10. Rules of work

1. Code is tested on simulated data first, then run once on the real data.
2. Every model and threshold is fitted on weeks earlier than the weeks it is tested on.
3. Every number carries an interval and a count of people.
4. Results against the plan are reported with the same weight as results for it.
5. Code and the table recipe are public. No raw rows are posted. No attempt is made to identify anyone, and the data is not joined with outside person-level sources.
6. Anything public cites Nepal et al., 2024.
