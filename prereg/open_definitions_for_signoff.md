# Open definitions for sign-off before pre-registration

Project: *Does a personal baseline expire?* Phase 2, step 1. Written 22 Nov 2026 from the Phase 1 outputs.
No retest correlation, variance share, sensor-symptom association or model score has been computed on the real data.
Every count below is a structural count from the files or a number printed in a paper.

Sources: [stage0_verification.md]({{artifact:8a56075b-fdf6-4684-8277-01af196b6e66}}), [derivation_rules.md]({{artifact:f21389f4-da50-42b9-8d23-d9eaeca7ecc4}}), [benchmark_specs.md]({{artifact:5495504c-c9c6-4cfa-9ba1-033352282d61}}),
[plan_claims_check.csv]({{artifact:0be6b6c6-0346-42e8-a142-bfa739b32691}}), [methods_code.md]({{artifact:f203a2bc-9e8f-4dc0-a566-30955bc4a09f}}), [recovery_summary.csv]({{artifact:f21b8fa8-89e6-4738-afb1-79a451f0eb35}}), [pdf_table_check.csv]({{artifact:cfc8a081-1aef-4408-a227-b83a1eff5b59}}).

## A. Decisions that change what is registered (yours to make)

| ID | Question | Proposed | Why it matters |
|---|---|---|---|
| A1 | Gala et al. 2026 was read as an abstract only (IEEE/ACM CHASE 2026, doi 10.1109/CHASE69719.2026.00011, closed access). Its sample, split, Markov inputs and three plan numbers (121 users, 0.708, -0.85 to -0.89) are unverified. | Register Q1 on the Feng task now. Add the Gala task by a dated amendment once you supply the PDF and before its sample is built. | Neither Gala task can be rebuilt from the abstract. |
| A2 | Feng's sample-building script is not public. The authors' processed sample file (with the split column) is on Google Drive; it holds person-level rows. | Rebuild from the archive and match the printed targets (215 users; 24,778 samples; 62.46% Normal; derived test set 5,171). Do not download the authors' file. | The project's data rules exclude outside person-level sources. If the rebuild misses the targets, Module A is labelled approximate. |
| A3 | Q1 says the best no-sensor predictor lands within 0.02 accuracy of "the published sensing models". Plan p.14 read Feng's Table 2 (accuracy 0.62-0.67) as scores without user identity; they are scores WITH a user embedding. Implied without-ID accuracy is 0.31-0.56 (derived: Table 2 minus Table 4). | Keep the Q1 text verbatim. Name the comparison targets: primary = Feng's with-user-ID models (best macro-F1 0.5808 at accuracy 0.6416; highest accuracy 0.6662); secondary = implied without-ID models. | The with-ID models are the stronger target and the ones the prediction was written against. |
| A4 | Q1's falsifier needs a 95% interval on "sensing minus no-sensor". Published papers give point scores only. | Two readings, both registered: (i) published point score minus our no-sensor score, interval from a 2,000-draw person bootstrap of our score (published score treated as fixed); (ii) paired difference against our own reference sensing model on the same split. Reading (i) decides the verdict; (ii) is reported beside it. | Without a rule fixed now, the falsifier is not testable. |
| A5 | The plan names no sensing model for Q1 (ii) or Q6. | Two models fixed in advance, forward-tested, no tuning on test weeks: an L2 logistic regression and a gradient-boosted tree model, both on the six weekly features as deviations from the person's baseline window plus the carried-forward baseline. Sensing is credited with the better of the two, chosen on earlier weeks. | Q6 predicts sensing recovers little; crediting sensing with its better model is the conservative choice against our own prediction. |

## B. Proposed defaults (approve as a block or amend any line)

| ID | Definition | Proposed default | Basis |
|---|---|---|---|
| B1 | Week unit | ISO calendar week, Monday start | Only unit that reproduces the plan's 178 and 136 people (Sunday start gives 181 and 140) |
| B2 | Week with two or more answers (35.1% of 24,405 answered person-weeks) | First answer of the week; same-week pairs analysed apart as a reliability ceiling | Plan rule 1 |
| B3 | PHQ-4 total | Recomputed from the four items for all rows | Plan rule 2. Note: 15 of the 182 mismatches are 4-6 points, not 1-3 |
| B4 | Analysis set | The 218 uid with a PHQ-4 answer; main curves on the 178 with at least 52 answered weeks | Two uid have no answer, no demographics and at most 30 sensing days |
| B5 | Completers | uid with at least one valid sensing week in the last ten weeks before their cohort's commencement; the count is reported against the paper's 123 | The files hold no completion field |
| B6 | Cohort | First record, split at 1 Sep 2018 (106 / 112 among the 218); two late starters flagged and dropped in a sensitivity run | First-answer rule gives 105 / 113; one person differs |
| B7 | Class cut-points for Module A | 0-2 / 3-5 / 6-8 / 9-12 primary; 0-3 / 4-6 / 7-9 / 10-12 reported beside it | Papers print 0-3, their released code uses 0-2; 62.4% of all answers have total <= 2 against the published 62.46%, and 71.5% have total <= 3 |
| B8 | Yes/no label (Q6 and the simulation's 38% positive) | PHQ-4 total >= 3 | 37.6% of answers, matching the plan's 38% |
| B9 | Periods | Nepal et al.: pre-remote to the week of 9-15 Mar 2020 (flagged boundary week), remote from 16 Mar 2020, post-return from 13 Sep 2021 | Same cuts as the dataset paper |
| B10 | Term and phase | Calendar facts; a week takes the phase holding most of its days; a break week belongs to the term before it | The files hold no enrolment field, so an off-term is visible only through the on-campus flag |
| B11 | On-campus week | Day on campus if maximum distance from campus <= 5 miles or any time at a labelled campus place; week on campus if at least half of the known days are; unknown weeks (19.5% of sensing weeks, 37.5% post-return) are left out of on/off contrasts, not imputed | Paper's radius; thresholds of 2-50 km move 170-313 of 25,582 weeks |
| B12 | Valid week | At least four sensing days (plan); for distance and locations visited, at least four days with that feature | 30,925 weeks pass the general rule; 24,735 have four or more distance days |
| B13 | Distance outliers | Days above 40,075 km (49 person-days) set to missing; weekly mean of log(1 + metres); weekly median as a sensitivity run | Maximum is 1.2e9 m; 2,942 days above 1,000 km are kept as possible travel |
| B14 | Shared calendar | Leave-one-out mean of the other students in the same cohort and ISO week, requiring at least 20 others | Plan method note |
| B15 | Two-SD alarm (Q5) | Person's previous-term mean and their own SD of weekly values in that term (at least four weeks) | Simulation: with no change at all this alarm fires in 8.9% of weeks, so that rate is reported as the floor |
| B16 | Reliable rise (Q5) | y1 = last answer of winter term 2020, y2 = each spring 2020 answer; SD = between-person SD of pre-remote first answers; r = one-week retest from Module B; a student counts if any spring answer exceeds 1.96 | Plan formula, single scores. An alternative on term means would need its own retest; say if you prefer it |
| B17 | Intervals | Model-free quantities: 2,000-draw person bootstrap. State-space fit: person-clustered sandwich intervals, with likelihood-ratio tests and BIC for any share near zero | A 2,000-draw bootstrap of the fit takes hours (about 7 s per fit); sandwich coverage was the one tested |
| B18 | Operating-system releases | Tested on release dates alone; Android 12 by its AOSP date (4 Oct 2021); 12L not counted | No version field; 5 of 11 Android days rest on a secondary source |
| B19 | Platform | Weekly mode of the daily flag; Module C within platform; 14 switchers exploratory | Plan rule 4 |
| B20 | Weeks after commencement (189 person-weeks) | Dropped | Outside the study's design period |
| B21 | Day boundary and time zone | As given in the files | Not documented in the archive |

## C. Corrections to the plan PDF found in Phase 1

1. p.14: "Feng et al. report 0.62 to 0.67 for their six strongest models without user identity" is a misreading; see A3.
2. p.3: Feng's split is by samples (a 14-day window ending at an answer), not weeks; test uses the first 7 days. The derived test set is 55.2% Normal, so the simulation's 0.63 for "always normal" does not apply to it; an always-Normal predictor scores accuracy 0.5523 and macro-F1 0.1779 on that split (printed, Table 3 zero-shot rows).
3. p.5 and plan rule 3: the gap between 71.5% and "about 62%" in the 0-3 class is a cut-point difference (total <= 3 against total <= 2), not evidence of a different sample.
4. p.5: stored-total mismatches range 1-6 points; the multi-answer share is 27.5% in 2022 (below the stated 30-41%); the median share of weeks answered is 74.4% under ISO weeks.
5. p.2, p.5: 215 enrolled matches no uid set in the files (220 in sensing and survey, 218 with an answer, 216 in demographics).
6. Sources: Gala et al. 2026 is IEEE/ACM CHASE 2026, pp. 37-48, not only an NCSU report. Three of its numbers in the plan are unverified.
7. p.13-14: two simulated numbers (four-class repeat-last 0.66, modal-of-eight 0.68) were not reproduced (0.637, 0.656); they depend on class shares the plan does not print. The other 34 of 36 reproduce within 0.02.

## D. Limits from the simulation that the pre-registration should state

1. Retest by gap and the half-life are recovered without material bias (|bias| <= 0.012; coverage 0.85-0.99; 100 replicates per world and score type).
2. With integer, floored scores the error share reads about 0.04 too high and the fixed and slow shares too low. Q2's "slow part holds at least 15%" is therefore judged on observed-score shares, and this bias is stated beside it.
3. A share whose true value is zero is over-estimated (bias +0.036 to +0.047, coverage 0.58-0.67); such shares are judged by the likelihood-ratio test, not by their interval.
4. A six-month and a one-year half-life are confused in 7% (continuous) to 20% (integer) of replicates. The design places a half-life within about a factor of two.
5. The descriptive person/term/week correlations of Module D leak between levels; both descriptive and moment-corrected values are reported.
6. The self-similarity rate of Module C stays near 1 under pure drift; it measures distinctiveness, not stability of level.
7. Recovery runs used missingness completely at random and dropout unrelated to the score; informative dropout was not simulated.
