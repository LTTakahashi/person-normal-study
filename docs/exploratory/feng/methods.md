# N7. The released Feng code on identical samples: methods

Exploratory analysis N7 of Amendment 2 (https://osf.io/rf97d, registered 2026-11-27T00:54:32Z). Contract: section 3, N7, of `prereg/amendment_02_exploratory.md`. Rules of work and definitions as in the registration.

## 1. What is computed

1. The data file that Feng et al. distribute with their code is checked against the paper on counts alone.
2. The code released with the paper is run, unmodified, on that file. Its per-sample predictions on the test split are kept.
3. The no-sensor ladder (always-Normal, ID-only, last answer, EWM) is computed on the same test samples from the file's own user, date, score and split columns.
4. The released code is run again on two more versions of the file in which only the feature columns differ: every feature constant, and the features replaced by date fields.
5. Accuracy and macro-F1 of every predictor are reported with person-bootstrap intervals. Three paired differences decide the result by the amendment's rule.

## 2. Inputs

| Item | Value |
|---|---|
| Data file | `healthcare_data.csv` from the archive the authors link in their README (`healcare_data.zip`, SHA-256 `9c2fa84d6d90dcfeb0826c4a9b001f83a407473547826dc79972f3badad19ab5`). File SHA-256 `8b1a314adbfa882a2ec66e55c60bbc9fa753d6a5f956d11ba4c61587a55f0093`. Obtained by the author on 27 Nov 2026. It is participant-level and is not in this repository. |
| Released code | github.com/KaiDF/Study_MentalHealth_Forecasting at commit `6d66e959c24ba9925c2c111c4afa2d44b150ac36`. It carries no licence, so it is not copied here. |
| Calendar | `data/derived/calendar_terms.csv` (registrar dates), for the date fields only. |
| Environment | Python 3.11, scikit-learn 1.6.1, PyTorch 2.14.1 (CPU), xgboost 3.2.0, lightgbm 4.7.0, numpy 2.4.6, pandas 2.3.3. |

The archive holds only the 35-feature file. The 5-feature file named in the released code is not in it, so only the 35-feature setting is run.

## 3. The file against the paper (counts only, before any score)

Checked on 27 Nov 2026 at about 01:05 UTC, before any score was computed.

| Quantity | File | Paper |
|---|---|---|
| Samples | 24,778 | 24,778 |
| Users | **120** | **215** |
| Samples per user | 61 to 432 | 61 to 432 |
| Lowest-class share (0-2 cut-points) | 0.6246 | 0.6246 |
| Test samples | 5,171 | 5,171 (derived) |
| Test samples by class | 2,856 / 1,639 / 438 / 238 | same (derived) |
| Train / validation samples | 17,038 / 2,569 | not printed |
| Days per sample | 14 (eval_day − 13 to eval_day) | 14 |
| Feature columns | 35 | 35 |
| Users whose split is in time order | 120 of 120 | chronological split |

Every count matches except the number of users. The published analysis sample has 120 users. The paper's 215 is therefore not the size of the analysis sample. The registered rebuild in Module A (213 users, as few as 5 samples each) met its registered match rule on totals but was a different set of people. N7 uses the authors' own file, so this difference does not affect it.

## 4. Decisions

| ID | Decision | Choice | Reason |
|---|---|---|---|
| G1 | Cut-points | 0-2 / 3-5 / 6-8 / 9-12 only | The released code hard-codes them (B7 primary). The 0-3 set cannot be applied to the released models. |
| G2 | Person's history for the ladder | The file's own samples of that person | Amendment text ("from the same file's user, date, score and split columns"). Answers without a full 14-day sensing window are not in the file, so the ladder sees less history than Module A's did. |
| G3 | Forecast time, last answer, EWM weight, ID-only, fitting and refit | Module A's registered functions, unchanged (M4 to M9): forecast time = eval_day − 7 days; weight fitted on train for the validation step and on train + validation for the test step; ID-only = modal class of the fitting samples | Amendment text. `explore_feng.ladder` calls `module_a.last_answer_at`, `ewm_levels_at`, `loo_week_predictions` and `_no_sensor_predictions`. A test shows it equals `module_a.run_label_exam`. |
| G4 | Best no-sensor predictor | Highest validation accuracy among last, EWM, everyone-else-previous-week and ID-only; ties by macro-F1 | M9, registered. |
| G5 | Released runs | Classical models: `run_ml.py --models all`, with and without `--one-hot`. Deep models: `run_dl.py --models all --test-windows 7,14 --seed 42`. All other settings are the released defaults | Amendment text. The classical script scores windows of 7 to 14 days; only 7 and 14 are kept. |
| G6 | Test windows | 7 days: the model sees eval_day − 13 to eval_day − 7, the same forecast time as the ladder. 14 days: the model sees up to eval_day, seven days more than the ladder | Both are reported. Both are candidates for "the best released model", which favours the released models. |
| G7 | Best released model | The run with the highest test accuracy over all models, both identity settings and both windows, original features, seed 42; ties by macro-F1 | Amendment text. It is chosen on the test set. This favours the released models in Q7.1. In Q7.2 and Q7.3 it favours the original features, which works against the reading. |
| G8 | Constant features | Every feature column set to 0 in the file | Leaves the user identity as the only input that varies. |
| G9 | Date fields | For each row's day, from the registrar calendar: in term, exam period or break (three 0/1 columns); week of term (1 = the ISO week of the first day of classes; 0 in a break); remote period and post-return period (B9; two 0/1 columns); day of week (seven 0/1 columns). 13 columns | Amendment text. Day-level phases are used because the file is daily; B10's weekly rule is for the weekly table. |
| G10 | Q7.2 and Q7.3 counterpart | The same model, identity setting, window and seed on the other version of the file | Amendment text. |
| G11 | Intervals | 2,000-draw bootstrap that resamples people, seed 20261122; paired differences score both predictors on the same draws (`bootstrap.paired_difference`) | B17. |
| G12 | Seeds of the deep models | 42 decides. Seeds 43 to 46 on the original features are reported as mean, minimum and maximum | Amendment text. |
| G13 | Reproduction check | Our accuracy and macro-F1 beside the printed ones (with identity: Table 2; without: Table 2 minus Table 4), for both windows; "within 0.02" is flagged | The paper's window for each printed cell is not stated here, so both are shown. Decides nothing. |
| G14 | Beside the rule | For every released run, the paired difference from its constant-feature and date-field counterparts (`attribution_all_models.csv`), with counts of intervals above 0 and below +0.02 | Free of the choice made on the test set in G7. Added after the simulation in section 5 showed the effect of that choice. Decides nothing. |
| G15 | Accommodations for the released code | (i) `dl_pipeline.evaluation` lacks `write_results_csv`, which `run_dl.py` imports; it is supplied from `ml_pipeline.evaluation`. (ii) `--device` is not passed. (iii) scikit-learn 1.6.1 | Stated in the amendment. No computation changes. |
| G16 | Order of runs and stopped runs | Thirteen configurations, each run once. A configuration stopped before it ends writes no predictions and is repeated; the run log records every start and exit | The machine stopped processes for lack of memory during the timing runs on simulated data. |
| G17 | Outputs | Aggregates only, each with the number of people. Per-sample predictions and the copies of the input file stay in a private work folder | Rules of work; the file is participant-level. |

## 5. Simulation checks (before the freeze)

All on simulated files in the released input format (`scripts/feng/simulate_input.py`). The simulated features carry a per-user offset (identity) and a shared seasonal term. With `signal = 0` they carry nothing else about the score.

1. **Unit tests** (`tests/test_explore_feng.py`, 11 tests, all pass): the ladder equals Module A's label exam; the last answer is forward-only; date fields follow the registrar calendar; the two versions of the file change only feature columns; misaligned predictions are refused; the rule returns each of its three results on constructed intervals; planted predictions give "counts against" when features help and never when they do not; outputs hold no user ID.
2. **Released code, features with real signal** (`signal = 1`, 60 users, two classical models and one deep model): Q7.2 = 0.128 [0.075, 0.179]. Result: counts against the reading. The rule detects features that carry information.
3. **Released code, features without signal** (`signal = 0`, 60 users, all ten models, 2,000 draws): Q7.1 = −0.009 [−0.047, 0.033]; Q7.2 = 0.008 [−0.006, 0.024]; Q7.3 = 0.030 [−0.003, 0.076]. Result: not settled. The same predictions scored with 100 draws gave "counts against" (Q7.3 lower bound 0.002). The cause is G7: the model is chosen on the test set from 32 runs, which lifts its score on the original features. Over all runs with a user identity, 0 of 20 intervals against constant features lie above 0, and the median difference is −0.006. Without a user identity, 11 of 12 lie above 0 (median +0.119): the features stand in for the identity.
4. **All ten released models run on all three versions of the file** without a warning or failure.
5. **Run time**, on a simulated file of the real size (120 users, 24,247 samples), with a user identity: decision tree 26 s, random forest 49 s, XGBoost 47 s, LightGBM 233 s, logistic regression 960 s, SVM 1,307 s, the four deep models together 363 s. Peak memory 0.5 to 0.8 GB.

Reading of check 3: on a sample of this size the rule can return "counts against" from the test-set choice alone. G14's table is reported beside the rule for that reason.

## 6. Freeze

Frozen 2026-11-27T04:23:04Z, before any score on the real file:

| File | SHA-256 |
|---|---|
| `src/pnstudy/explore_feng.py` | `5b3bd95b4a66c7cf2cdbc754dce4e8a2a249e1ea991ed0bd1f544c9581d5bb63` |
| `scripts/feng/run_released.py` | `31f863220b8d0a06a68b7413abe6f368b91721a9042adf905879fb12b289c4ce` |
| `scripts/feng/run_n7.py` | `4f755064a365e8bb3ae556f9366ded249886cbf40ebf5756bfd58c128b9b0034` |

## 7. Command for the real run

```bash
python scripts/feng/run_n7.py --data <healthcare_data.csv> --code <clone of the released code> \
    --calendar data/derived/calendar_terms.csv --work <private folder> --out results/exploratory/N7_feng
```

Outputs in `results/exploratory/N7_feng/`: `q7_verdict.md`, `scores.csv`, `paired_differences.csv`, `attribution_all_models.csv`, `reproduction_check.csv`, `dl_seed_sensitivity.csv`, `ladder_validation.csv`, `structure.csv`, `run_info.csv`.
