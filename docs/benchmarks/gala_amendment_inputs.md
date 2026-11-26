# Gala et al. 2026: inputs for the Q1 amendment

Prepared by the Benchmarks track on 22 Nov 2026 from the full text of Gala et al., *From Detection to Forecasting* (2026 IEEE/ACM CHASE, pp. 37-48, doi 10.1109/CHASE69719.2026.00011). Pages 1-9 (the whole body) were read line by line; the reference pages were searched by keyword. This track opened no dataset file. Figures attributed to Stage 0 come from the Data track's notes, not from work done here. This document states facts and open points only; it proposes no verdict thresholds.

## Class shares printed by Gala (for the Methods track)

| class | printed range | share of PHQ-4 reports, 121 users |
|---|---|---|
| Normal | 0-3 | 62.87% |
| Mild | 4-6 | 26.03% |
| Moderate | 7-9 | 7.24% |
| Severe | 10-12 | 3.87% |

Source: Sec. III-B1, p. 6. The four printed values sum to 100.01%. They are shares of PHQ-4 reports, not of windowed samples, and class counts are not printed. As proportions: 0.6287 / 0.2603 / 0.0724 / 0.0387.

## The Gala settings and what each one is given

| id | setting | published accuracy | user identity | personal PHQ-4 history | sensing | where |
|---|---|---|---|---|---|---|
| G1 | Generic population models, no fine-tuning (RQ2) | Linear Reg. 0.772; Ridge Reg. 0.772; ElasticNet 0.772; Neural Network 0.773; RandomForest 0.757; XGBoost 0.777; PatchTST 0.753 | no (test users held out of training) | YES: last four PHQ-4 values are inputs | yes: five activity scores at the last four observations | Table II p.7 |
| G1b | Generic models fine-tuned online on the target user (RQ2) | Linear Reg. 0.732; Ridge Reg. 0.732; ElasticNet 0.734; Neural Network 0.728; PatchTST 0.752 | no explicit ID; the model is adapted to the person | YES: inputs, plus online updates on the person's data | yes | Table II p.7 |
| G1c | Similarity-based models, no fine-tuning (RQ2) | Linear Reg. 0.591; Ridge Reg. 0.591; ElasticNet 0.596; Neural Network 0.511; RandomForest 0.594; XGBoost 0.579; PatchTST 0.753 | no | YES: inputs | yes | Table II p.7 |
| G1d | Similarity-based models, fine-tuned (RQ2) | Linear Reg. 0.596; Ridge Reg. 0.596; ElasticNet 0.596; Neural Network 0.594; PatchTST 0.754 | no explicit ID; adapted to the person | YES | yes | Table II p.7 |
| G2 | Single-user Markov model on value (RQ1) | 0.708 (min 0.409, max 1.000) | one model per person | YES: the only input | NO | Fig. 3 p.6 |
| G3 | Single-user Markov model on delta (RQ1) | 0.682 (min 0.306, max 1.000) | one model per person | YES: the only input | NO | Fig. 3 p.6 |
| G4 | Single-user PatchTST (RQ1) | 0.744 (min 0.395, max 1.000) | one model per person | YES | yes | Fig. 3 p.6 |
| G5 | Two-stage versions of the above (RQ3) | Single-user PatchTST 0.668; Generic XGBoost 0.687; Generic RandomForest 0.689; Generic Linear Reg. 0.688; Generic Ridge Reg. 0.689; Generic ElasticNet 0.689; Generic Two-Layer NN 0.688; Generic PatchTST 0.665; Similarity FT Linear Reg. 0.661; Similarity FT Ridge Reg. 0.661; Similarity FT ElasticNet 0.662; Similarity FT Neural Net 0.662; Similarity FT PatchTST 0.660 | as the one-stage model | stage 1: yes; stage 2 sees forecast activity scores only | yes | Fig. 5 p.7 |

All accuracies are averaged within each user, then across users (and, for the cross-validated settings, across folds). The paper reports no macro-F1 and no balanced accuracy.

Three facts bear on a no-sensor comparison.

- **G2 and G3 are already no-sensor predictors.** They see only the person's own PHQ-4 history.
- **G1 is not a sensing-only score.** Its inputs include the person's last four PHQ-4 values, and the paper has no version with those inputs removed.
- **An always-Normal predictor would score about 0.60 on this metric.** The similarity-based ElasticNet rows predict Normal almost always (Normal recall 0.990) and score 0.596. This is an inference from Table II.

## Rebuild recipe from the College Experience archive

Nothing below needs data from outside the archive. File and column names are those recorded by the Data track in Stage 0.

### Steps common to every Gala setting

1. **PHQ-4 answers.** From `EMA/general_ema.csv` take the person identifier, the day and the PHQ-4 total (`phq4_score`), dropping answers without a total.
2. **Records.** The paper does not define a record. Build each candidate and carry all of them to step 3:
   - (a) every PHQ-4 answer;
   - (b) every PHQ-4 answer that has a row in `Sensing/sensing.csv` for the same person and day (the I-HOPE lineage's inner join);
   - (c) as (b), after the lineage's exclusions (rows with more than 1,000 minutes of unlock time; people whose PHQ-4 or unlock values never vary);
   - (d) the first answer in each ISO week (the project's pre-registered weekly rule); one record per week is what the paper's "three years of weeks" remark assumes.
3. **Inclusion.** Keep people with at least 160 records. The target is 121 people.
4. **Order.** Sort each person's records by day.
5. **Classes.** Label each record under both rules: the printed one (0-3 / 4-6 / 7-9 / 10-12) and the lineage-code one (0-2 / 3-5 / 6-8 / 9-12).
6. **Windows.** Slide a window of five consecutive records with a stride of one. The first four records are the input and the fifth is the target, so a person with n records yields n - 4 samples.

### G2 and G3: single-user Markov models

1. Work through each person's sequence in time order, using only that person's earlier values.
2. For the value model, estimate the probability of the next value given the previous k values (k equal to the window size) from the person's history so far, and update after every new answer.
3. Start forecasting once a full window of values exists. If the current context has not occurred before, forecast the previous value.
4. For the delta model, apply the same scheme to differences between consecutive values and add the forecast change to the previous value.
5. Score each person by the share of correct class forecasts, then report the mean, minimum and maximum across people.
6. For the variability relation, correlate each person's accuracy with the standard deviation of that person's PHQ-4 scores.

### G1: generic population models

1. Build the five activity scores for every record (next subsection).
2. Form samples as in the common steps; each of the four input records carries five activity scores and the PHQ-4 value.
3. Impute missing values with the median and normalise inputs.
4. Split people, not samples: train on 89 people and test on 32, five times, with a fixed seed.
5. Fit the seven models (linear, ridge and ElasticNet regression, a two-layer neural network, random forest, XGBoost, PatchTST) to predict the fifth record.
6. Average accuracy within each test person, then across the fold's people, then across folds.

A no-sensor comparison on G1 needs only the common steps, the fold rule and the metric. The activity scores are needed only to re-run the published sensing models.

### The five activity scores

Gala uses I-HOPE's scores and does not describe their computation. I-HOPE's released code, read earlier as code cells only, does the following. It is a procedure, not data, and every input is an archive sensing column.

1. Start from records with a PHQ-4 total; set missing feature values to 0.
2. Form the ratio features (a count divided by a duration, 0 when the duration is 0).
3. For each activity category and each person, standardise that category's features within the person, count how many are above the person's mean, fit a random forest (random state 42) of that count on the features and keep the feature importances.
4. Average the importances over people to get one weight per feature and category.
5. Scale each feature to 0-1 over all rows, then take the weighted sum per category.

PHQ-4 is not used in building the scores. The scaling and the weights use all rows of all people.

### The 35 features and the scores they feed (I-HOPE's published list)

| # | feature (archive sensing column or ratio of two) | activity scores it feeds |
|---|---|---|
| 1 | act_on_bike_ep_0 | Leisure, Me Time |
| 2 | act_on_foot_ep_0 | Leisure, Me Time, Social Time |
| 3 | act_running_ep_0 | Leisure, Me Time |
| 4 | act_still_ep_0 | Me Time, Sleep |
| 5 | act_walking_ep_0 | Leisure, Me Time, Social Time |
| 6 | audio_convo_duration_ep_0 | Leisure, Phone Time, Social Time |
| 7 | (call_in_num + call_out_num) / (call_in_duration + call_out_duration) | Leisure, Phone Time |
| 8 | loc_food_audio_voice | Social Time |
| 9 | loc_home_audio_voice | Me Time, Phone Time, Sleep |
| 10 | loc_social_audio_voice | Leisure, Phone Time, Social Time |
| 11 | loc_other_dorm_audio_voice | Leisure, Social Time |
| 12 | loc_self_dorm_audio_voice | Me Time, Phone Time |
| 13 | loc_study_audio_voice | Me Time, Social Time |
| 14 | loc_food_convo_duration | Social Time |
| 15 | loc_home_convo_duration | Me Time, Phone Time, Sleep |
| 16 | loc_other_dorm_convo_duration | Leisure, Social Time |
| 17 | loc_social_convo_duration | Leisure, Social Time |
| 18 | loc_study_convo_duration | Me Time, Social Time |
| 19 | loc_self_dorm_convo_duration | Me Time, Phone Time |
| 20 | loc_home_dur | Me Time, Sleep |
| 21 | loc_leisure_dur | Leisure, Social Time |
| 22 | loc_other_dorm_dur | Social Time |
| 23 | loc_self_dorm_dur | Me Time, Sleep |
| 24 | loc_social_dur | Social Time |
| 25 | loc_study_dur | Me Time, Social Time |
| 26 | loc_workout_dur | Leisure, Me Time |
| 27 | loc_home_unlock_num / loc_home_unlock_duration | Leisure, Me Time, Phone Time |
| 28 | loc_other_dorm_unlock_num / loc_other_dorm_unlock_duration | Leisure, Social Time, Phone Time |
| 29 | loc_self_dorm_unlock_num / loc_self_dorm_unlock_duration | Me Time, Phone Time |
| 30 | loc_social_unlock_num / loc_social_unlock_duration | Phone Time, Social Time |
| 31 | loc_study_unlock_num / loc_study_unlock_duration | Me Time, Phone Time, Sleep |
| 32 | sleep_duration | Sleep |
| 33 | sleep_end - sleep_start | Sleep |
| 34 | unlock_num_ep_0 / unlock_duration_ep_0 | Phone Time |
| 35 | sleep_heathkit_dur | Sleep |

## Targets a rebuild must hit

| quantity | target | status and source |
|---|---|---|
| people kept (at least 160 records) | 121 | stated, Sec. II-C1 p.4 |
| samples per person | at least 156 | stated, Sec. II-C1 p.4 |
| training samples per fold (89 people) | about 20,000 | stated, Sec. II-C1 p.4 |
| samples per training person; all 121 people | about 225; roughly 27,191 | computed here from the line above |
| class shares of PHQ-4 reports | 62.87% / 26.03% / 7.24% / 3.87% | stated, Sec. III-B1 p.6 |
| always-Normal accuracy (user-averaged) | about 0.60 | inferred from Table II p.7 |
| Markov on value: mean / min / max accuracy | 0.708 / 0.409 / 1.000 | stated, Fig. 3 p.6 |
| Markov on delta: mean / min / max accuracy | 0.682 / 0.306 / 1.000 | stated, Fig. 3 p.6 |
| accuracy against PHQ-4 standard deviation (value / delta / PatchTST) | -0.886 / -0.854 / -0.889 | stated, Table I p.6 |
| I-HOPE lineage size, for choosing the record definition | 35,289 data points, 217 people, 121 with at least 160 | stated in I-HOPE (arXiv 2503.08002), Sec. 2-3 |
| archive size, for the same purpose | 35,348 PHQ-4 answers from 218 people | Data track Stage 0 notes |

The counts, shares and user totals are structural targets. The Markov accuracies and the correlations are model scores on real data.

## Ambiguities that block an exact rebuild, ranked

| rank | ambiguity | tasks affected | why it matters | how to narrow it |
|---|---|---|---|---|
| 1 | What a 'record' is, and what happens when a week has several answers. | G1-G5 | Decides which people pass the 160-record rule, how many samples each has, and what 'next observation' means. The paper treats 156 samples as three years of weeks, which assumes one record a week; the I-HOPE lineage instead counts every PHQ-4 answer that has a sensing row on the same day. Stage 0 notes put the share of answered weeks holding two or more answers at 27.5% in 2022 and within 30-41% in the other years. | Count people with at least 160 records under each candidate definition; the one that gives 121 is the likely rule. |
| 2 | Class cut-points. | G1-G5 | The paper prints Normal 0-3 / Mild 4-6 / Moderate 7-9 / Severe 10-12. The I-HOPE lineage code uses 0-2 / 3-5 / 6-8 / 9-12. Stage 0 notes: 62.4% of all answers are <= 2 and 71.5% are <= 3. Every class share and every accuracy depends on this. | Compute the four shares for the rebuilt 121 people under both rules and compare with 62.87 / 26.03 / 7.24 / 3.87. |
| 3 | Details of the Markov model. | G2, G3 | Not stated: whether the state is the class or the raw score; whether the context is 5 or 4 previous values; how a forecast is chosen from the transition probabilities and how ties break; which forecast is the first one scored; whether forecasts made by the repeat-last fallback count. With a long context most contexts are new, so the model may behave much like repeat-last. | Implement the variants and see which reproduces mean 0.708, minimum 0.409 and maximum 1.000. |
| 4 | How the five folds are built. | G1, G1b-d, G5 | Each fold tests on 32 users and trains on 89, but five disjoint folds of 121 people cannot each hold 32. The seed is not given. User-averaged accuracy over a different user draw will differ. | Cannot be closed from the paper; report the spread over repeated random 89/32 draws. |
| 5 | Coding of PHQ-4 inside the population models. | G1, G1b-d | Not stated whether the raw score or the class enters as input and is predicted, nor how a regression output is turned into a class. | Try both; affects the sensing models, not a no-sensor comparison. |
| 6 | Gaps in time. | G1-G5 | Windows use consecutive observations; nothing says whether a missing week breaks a window. Long gaps make 'next week' a longer horizon for some samples. | Decide a rule and report the share of samples whose input-to-target gap exceeds one week. |
| 7 | How the activity scores are computed. | G1, G1b-d, G4, G5 | Gala takes them from I-HOPE without describing the computation or saying whether they were recomputed. The I-HOPE code scales features over all rows and weights them by population-mean random-forest importances; exact values depend on that code path and its random state. | Needed only to re-run the published sensing models. |
| 8 | Scope of imputation and scaling. | G1, G1b-d | Median imputation and normalisation use statistics 'across all users', which appears to include test users. | Minor for accuracy; note as a leak if reproduced. |
| 9 | Averaging of per-class metrics and the variability measure. | G1, G2-G4 | Per-class precision, recall and F1 are presumably user-averaged like accuracy, which leaves them undefined for users without that class. The standard deviation in Table I is of 'PHQ-4 scores'; raw score or class index is not stated. | Affects only the secondary comparisons. |
| 10 | Model settings. | G1, G4 | Hyperparameters of the regressors and of PatchTST are not listed. | Affects re-running the sensing models only. |

For the Markov settings (G2, G3) only ranks 1, 2, 3 and 6 apply, plus rank 9 for the variability relation. The population setting (G1) is affected by every rank except 3.

## What the paper does not contain

- No last-value, majority or other naive baseline is named.
- No ablation removes the PHQ-4 inputs from the population models, or the activity scores from them.
- No class counts, no total sample count and no per-user table.
- No code, data or split files are mentioned.
