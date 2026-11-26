# Amendment 1 to the pre-registration at https://osf.io/r346m: the Gala et al. 2026 task in Q1

**Author:** Luiz Takahashi
**Written:** 2026-11-22 21:53 UTC
**Registered document:** `preregistration.md`, SHA-256 `787410d6b4eede94a97257cc15fbe4d348668f9edefcac9b67a34ed719e8c5bd`, registered 2026-11-22 21:32 UTC.
**Why:** decision A1 of the registration deferred the Gala task until the paper could be read. The full paper (Gala et al., *From Detection to Forecasting*,
2026 IEEE/ACM CHASE, pp. 37-48, doi 10.1109/CHASE69719.2026.00011) was read on 22 Nov 2026.
**What has been seen:** the paper only. No Gala sample has been built and no Gala-task score has been computed on the real data.
Module A on the Feng task and Module B started after the registration, as registered; no number from them informs this amendment.

## 1. What the paper fixes

1. **Sample.** People with at least 160 PHQ-4 records (121 people). The paper does not define a record.
2. **Samples.** A window of five consecutive records with stride one: four input records, the fifth is the target.
3. **Classes.** Printed as 0-3 / 4-6 / 7-9 / 10-12. Class shares of reports: 62.87 / 26.03 / 7.24 / 3.87%.
4. **Metric.** Accuracy averaged within each user, then across users (and folds). No macro-F1 is reported.
5. **Published sensing models (the comparison target).** The generic population models without fine-tuning (Table II). The best is XGBoost at 0.777. Their inputs are five activity scores at each of the four input records **and the person's own four previous PHQ-4 values**. Test users are held out of training (five folds, 89 train / 32 test users).
6. **Published no-sensor models.** The single-user Markov model on value (0.708) and on delta (0.682) use only the person's own past PHQ-4 values.

## 2. Sample rebuild

1. Candidate record definitions, all from the archive: (a) every PHQ-4 answer; (b) every answer with a daily-sensing row for the same person and day; (c) (b) after the I-HOPE lineage exclusions (unlock time above 1,000 minutes on that day; people whose PHQ-4 or unlock values never vary); (d) the first answer of each ISO week.
2. The definition is chosen on structural counts only: the one giving exactly 121 people with at least 160 records. If none or several do, the one with people closest to 121 is chosen, and ties go to the class shares closest to the printed ones.
3. Windows follow record order whether or not weeks are missing between records. The share of samples whose last input record is more than 7 days before the target is reported.
4. **Match rule.** The rebuild counts as matched if it keeps 118 to 124 people and its lowest-class share under the primary cut-points (B7: 0-2) is within 1 percentage point of 62.87%. Otherwise every Gala-task result is labelled APPROXIMATE.
5. **Cut-points.** B7 applies unchanged: 0-2 / 3-5 / 6-8 / 9-12 decides, and 0-3 / 4-6 / 7-9 / 10-12 is reported beside it.

## 3. Predictors and scoring

The forecast for a target record may use only records up to and including the fourth input record, from the person's whole history.

1. **Last answer:** the class of the fourth input record.
2. **Weighted mean of past answers:** the exponentially weighted mean of all earlier records, cut into a class. The weight is chosen on the other 120 users (leave-one-user-out).
3. **Everyone else that week:** the leave-one-out mean of other students' answers in the ISO week of the fourth input record. A version using the target record's week is reported beside it, labelled as not available at forecast time.
4. **ID-only:** the person's running modal class over all earlier records. Gala's population setting has no training period per person, so the modal class is computed online.

The best no-sensor predictor is chosen separately for each user: it is the predictor with the highest user-averaged accuracy over the other 120 users.

**Metric and interval.** Per-user accuracy over all of that user's samples, averaged over users. The 95% interval comes from a 2,000-draw bootstrap that resamples users. As a check of Gala's fold design, the mean and spread over 200 random 89/32 user splits are reported.

**Reported beside the verdict (not deciding it):**

1. Our scores against Gala's Markov models (0.708, 0.682) and single-user PatchTST (0.744).
2. Always-Normal under this metric, against the inferred figure of about 0.60.
3. An exploratory reimplementation of the Markov model on value, to see whether 0.708 is reproduced.
4. Exploratory: the correlation of per-user accuracy with per-user PHQ-4 standard deviation, against Gala's -0.886 / -0.854 / -0.889.

The Gala task needs no sensing model of our own. The ID-only part of the Q1 prediction ("recovers at least two thirds of the macro-F1 gain reported for adding a user ID") applies to the Feng task only, because Gala reports no user-ID experiment.

## 4. Verdict rules

**Gala task.**

- **Held** if the best no-sensor user-averaged accuracy is 0.757 or more (within 0.02 of 0.777, or above).
- **Wrong** if 0.777 minus that accuracy exceeds 0.03 and its 95% interval excludes zero; the published score is treated as fixed.
- **Undetermined** otherwise.

**Q1 as a whole.** The prediction says "on each task".

- **Held** if it holds on both the Feng and the Gala task.
- **Wrong** if the falsifier is met on either task.
- **Undetermined** otherwise.

Each task's verdict is reported separately as well.

**Note for readers.** Gala's best model also sees the person's own recent answers, so the Gala comparison asks whether adding sensing to a model that already has the person's history beats history alone. The Feng comparison asks whether sensing plus a user identity beats history alone.

## 5. Unchanged

Everything else in the registration stands, including Feng's verdict rules, definitions A2 to A5 and B1 to B21, and the rules of work.
