# Amendment 2 to the pre-registration at https://osf.io/r346m: exploratory analyses of what sensing adds

**Author:** Luiz Takahashi
**Written:** 2026-11-27 00:31 UTC
**Registered documents:** `preregistration.md`, SHA-256 `787410d6b4eede94a97257cc15fbe4d348668f9edefcac9b67a34ed719e8c5bd`, registered 2026-11-22 21:32 UTC (https://osf.io/r346m). Amendment 1, `amendment_01_gala.md`, SHA-256 `1004f21f1b776bb6c8fc8c0f9e39ec6e3f70cfa87ab61cfed247c4c32b19651e`, registered 2026-11-26 18:31 UTC (https://osf.io/92kws).

**Status: exploratory.** Every registered analysis (Modules A to F, both Q1 tasks) was completed and read before this amendment was written. Each prediction below was written with those results in view. The six registered verdicts are final. Nothing here changes them.

**Why.** The registered results point to a question the registration did not ask: what the six sensing features add beyond who the person is, where the calendar stands, and the person's own answer history. Two weaknesses of the registered work are also addressed. Q1 compared a rebuilt sample with printed scores, not with the published code on the same samples. Several verdict rules required point estimates to fall in narrow ranges, which made four verdicts "undetermined" for reasons unrelated to their claims.

**What has been seen.** All registered results. A table of quantities derived from the committed result tables (`results/derived/derived_from_tables.csv`, SHA-256 `ab43e23fbcbe3591d649872580afd63c676fbf6151a1e538044fd4dabb241497`). The code released with Feng et al. (github.com/KaiDF/Study_MentalHealth_Forecasting, commit `6d66e959c24ba9925c2c111c4afa2d44b150ac36`), read and run on simulated data only. No new quantity has been computed on the real data since the registered runs and their reproduction on 26 Nov 2026, which gave the same numbers.

## 1. Conventions

1. Definitions B1 to B21, the six features (section 4.3), the bootstrap (B17: 2,000 draws that resample people), the seed 20261122 and the rules of work (section 10) apply unchanged.
2. Every rule below is stated on a 95% interval, not on a point estimate. Each analysis names the result that supports the reading in section 2 and the result that counts against it. Any other result is reported as "not settled".
3. Each analysis is built and tested on simulated data with a known answer, frozen, and run once on the real data. A choice this text leaves open is fixed on simulated data before the real run and logged in that analysis's methods file.
4. Outputs are aggregates over people. No published cell rests on fewer than 10 people.
5. All seven analyses are reported whatever their outcome. No adjustment is made across analyses; N6 adjusts within itself.

## 2. The reading under test

In this dataset the six features carry who the person is and where the calendar stands. Next week's PHQ-4 is predicted by the person's own answer history, close to the limit set by the reliability of a single answer. What the sensor itself adds beyond identity, calendar and history is a small residual, expected to be indistinguishable from zero.

## 3. Analyses

### N1. Dates in place of features (Feng task)

**What.** The registered reference sensing model (A5; Module A methods, M13) is refitted three ways on the registered Feng sample and split: (a) as registered, with the six feature deviations and the EWM level; (b) with dates in place of the features (term phase, week of term and break status by B10; period by B9), and the EWM level; (c) with the EWM level alone. Model classes, selection on validation and refitting are as registered. Scores are on the test split, under both cut-point sets (B7).
**Quantities.** Paired person-bootstrap differences in accuracy and macro-F1: (a) minus (b), and (a) minus (c).
**Supports the reading:** both accuracy intervals lie below +0.02. **Counts against it:** either accuracy interval lies wholly above 0.

### N2. What the features decode

**What.** From the six weekly features alone (B12, B13; within platform, B19; each as a deviation from the person's own mean), two classifiers are fitted with people held out (five folds by person): break week against in-term week (B10), and remote period against pre-remote (B9). Models are the A5 logistic and gradient-boosted models. The registered self-similarity result (Module C) already gives identity.
**Quantities.** Area under the ROC curve on held-out people, with person-bootstrap intervals.
**Supports:** the lower bound of each interval is above 0.70. **Counts against:** the upper bound of either is below 0.60.

### N3. Change samples and per-person lift (both tasks)

**What.** Test samples are split into change samples (the true class differs from the class of the person's last answer available at the forecast time) and stay samples. For always-Normal, ID-only, last answer, EWM and, on the Feng task, the reference sensing model, accuracy is reported on each part, with the share of change samples. Per-person lift is each person's accuracy minus that of their ID-only predictor; its mean and the share of people with positive lift are reported.
**Quantity.** On the Feng task, the paired difference in accuracy on change samples, sensing minus EWM.
**Supports:** the interval lies below +0.03. **Counts against:** the interval lies wholly above 0.

### N4. Expiry ages for multi-week baselines

**What.** Series: the first-of-week PHQ-4 total (B2, B3) and the six weekly features, in the main sets of Modules B and C. For a baseline of L consecutive weeks (L = 1, 4, 8, 13; at least half of them valid) ending g weeks before a target week, the slope of the target value on the baseline mean is estimated across people, with the shared calendar removed (B14) and, beside it, without. A deviation from the baseline is less variable than a deviation from the population mean exactly when this slope is above 0.5. The expiry age A(L) is the first gap at which the slope stays below 0.5 for four consecutive gaps, for gaps of 1 to 156 weeks. Its interval is the percentile range of the ages across bootstrap draws; "beyond 156" is a possible value.
**Supports (at L = 4):** the upper bounds for locations visited and for distance are below 26 weeks, and the lower bound for the PHQ-4 is above 26 weeks. **Counts against:** the lower bound for either place feature is above 26 weeks, or the upper bound for the PHQ-4 is below 26 weeks.

### N5. Headroom, out of sample

**What.** On the scored part of Module F (F4: the last 40% of each person's answered weeks, main set), three predictors of the first answer of the target week are compared: (i) the EWM level from past answers, with its weight chosen on the fitting part (F7, weekly asking); (ii) the one-step forecast of the section 5 model, with parameters fitted on the fitting parts only; (iii) a second answer given in the same week (same-week pairs, B2). The correlation in (iii) is the reliability of one answer, which is the largest R² any predictor of a single answer can reach.
**Quantities.** r and R² of each; the paired difference r(iii) minus r of the better of (i) and (ii), chosen on the fitting part; and the same comparison restricted to weeks that have a same-week pair.
**Supports:** the upper bound of that difference is below 0.10. **Counts against:** its lower bound is above 0.10.

### N6. Abrupt rises against the person's own matched weeks (case-crossover)

**What.** An event week is an answered week whose first answer is a reliable rise (B16's formula, with the registered SD and one-week retest) over the person's previous answered week, at most two weeks earlier. Control weeks are the same person's answered weeks in a different term, with the same term phase and a week of term within one (B10), that are not event weeks; at most four per event, the nearest in time. Events with no control are dropped and counted. The exposure is the two-SD alarm (B15, either direction) on each feature, in the event week and, separately, in the week before. Conditional logistic regression, one stratum per event, gives an odds ratio per feature and timing. Intervals come from a bootstrap that resamples people with all their strata. The analysis is run only if there are at least 100 events from at least 30 people; otherwise only the counts are reported.
**Supports:** all 12 intervals (six features, two timings) lie between 0.5 and 2.0. **Counts against:** any interval, widened to 99.6% for 12 comparisons, excludes 1.

### N7. The released Feng code on identical samples

**What.**

1. **Code.** The released code at the commit above, unmodified, under scikit-learn 1.6.1 (its logistic regression does not run under version 1.9.1, which the rest of this study uses). A driver (`scripts/feng/run_released.py`) calls the released entry points and keeps their per-sample predictions. Two accommodations change no computation: a function that the deep-learning entry point imports from a module that does not export it is supplied from the module that defines it, and the `--device` option, which the released trainers do not accept, is not passed.
2. **Data, primary.** The processed data file that Feng et al. distribute with their code, if the author obtains it. Before any score is computed, its counts are compared with the paper: 215 users and 24,778 samples as printed, and the test split derived from its tables (5,171 samples in classes of 2,856, 1,639, 438 and 238).
3. **Data, fallback.** The registered rebuilt sample and split, written in the released code's input format (`pnstudy.feng_adapter`) with the six registered features. Every result on the fallback is labelled APPROXIMATE.
4. **Runs.** The six classical models with and without a user identity, and the four deep models (the released deep-learning code always uses a user embedding), with released defaults, seed 42 and test windows of 7 and 14 days. The deep models are repeated with seeds 43 to 46 as a sensitivity run.
5. **Reproduction check.** Each model's score is set beside its printed score. This decides nothing.
6. **Ladder on the same test samples.** Always-Normal, ID-only, last answer and EWM are computed from the same file's user, date, score and split columns, by Module A's registered definitions (M4 to M8).
7. **Attribution.** The same models and settings are rerun with only the feature columns changed: (a) the original features; (b) every feature set to a constant, which leaves identity only; (c) the features replaced by date fields for each day (term phase, week of term, period, day of week).

**Quantities.** Paired person-bootstrap differences in accuracy and macro-F1 on the test samples. Q7.1: the best no-sensor predictor minus the released model with the highest test accuracy. Choosing that model on the test set favours the released models. Q7.2: (a) minus (b) for that model. Q7.3: (a) minus (c) for that model.
**Supports:** the Q7.1 accuracy interval lies above −0.02, and the Q7.2 and Q7.3 accuracy intervals lie below +0.02. **Counts against:** the Q7.1 interval lies wholly below −0.02, or the Q7.2 or Q7.3 interval lies wholly above 0.

## 4. Not done

1. The half-life of the slow part is not pursued further. N4 replaces it with an age that can be acted on.
2. Q5 is not re-analysed. Its registered rule could not separate change from no change.
3. No comparison of a stale sensing model with a refreshed one is run. The registered results give no sensing skill that could age.
4. No new sensing features or larger sensing models are built.
5. The GLOBEM replication remains unrun. It needs its own registration.

## 5. Reporting

The seven analyses are reported in a separate section of the results report, marked exploratory. The table of registered verdicts is not changed. One limit is added to the report: every three-year gap in this dataset contains March 2020, so the fall of the PHQ-4 retest beyond one year cannot be separated from the pandemic.

## 6. Unchanged

Everything else in the registration and in Amendment 1 stands.
