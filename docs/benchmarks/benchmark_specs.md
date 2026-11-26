# Published benchmarks on the College Experience Study: split and scoring specifications

Track: Benchmarks (Phase 1). Built 22 Nov 2026 from papers and released code only. The dataset and archive were not opened. Tables behind this document: `docs/benchmarks/benchmark_specs.csv` (one row per task and item) and `docs/benchmarks/plan_claims_check.csv`.

## What matters for the audit

1. **Feng's main table already includes the user ID.** Table 2 reports each model at its best setting, and the text says every method did better with personalization. The scores without a user ID are Table 2 minus Table 4: accuracy 0.31 to 0.56 and macro-F1 0.16 to 0.30. The plan's "0.62 to 0.67 without user identity" (page 14) is a misreading and needs rewriting.
2. **An always-Normal score for Feng's test split is in the paper.** Two zero-shot LLM rows predict Normal for every sample: accuracy 0.5523, macro-F1 0.1779. Without a user ID, only three of ten ML/DL models exceed that accuracy, each by less than 0.01.
3. **The test split is not the full sample.** Normal is 62.5% of all samples but 55.2% of the test split (derived: 5,171 test samples). A simulated baseline using 62% will not match.
4. **The class cut-points are in doubt.** Both papers print 0-3 / 4-6 / 7-9 / 10-12; all three released code bases use 0-2 / 3-5 / 6-8 / 9-12.
5. **Gala's best population score uses the person's own recent PHQ-4 answers.** The 0.777 accuracy (generic XGBoost, tested on users held out of training) comes from models whose inputs are five activity scores and the PHQ-4 value at each of the four previous observations. The paper has no version without the PHQ-4 inputs.
6. **Gala's Markov model is itself a no-sensor predictor.** It uses only the person's own past PHQ-4 values and scores 0.708 mean accuracy across 121 users; per-user accuracy correlates -0.886 with the standard deviation of that user's PHQ-4. Details for the Q1 amendment are in `docs/benchmarks/gala_amendment_inputs.md`.

## Sources and read depth

| key | citation | url_or_doi | read_depth | code_released |
|---|---|---|---|---|
| Feng 2026 | Feng K, Sun Z, Lee RK-W, Jiang X, Theng Y-L, Ding Y. A Comparative Study of Traditional Machine Learning, Deep Learning, and Large Language Models for Mental Health Forecasting using Smartphone Sensing Data. arXiv:2601.03603v2, 13 Jan 2026 (formatted for Proc. ACM IMWUT; no journal DOI assigned in the file). | https://arxiv.org/abs/2601.03603 | FULL TEXT, v2, 26 pages, every page; v1 checked for the code link only | Yes: github.com/KaiDF/Study_MentalHealth_Forecasting (code read at commit 6d66e959; processed data on Google Drive, not downloaded). Anonymised link in v1 expired (HTTP 410). |
| Feng 2026 short version | Feng K, Sun Z, Lee RK-W, Jiang X, Theng Y-L, Ding Y. Personalization Matters: Benchmarking ML, DL and LLMs for Mental Health Forecasting from Smartphone Sensing Data. Proc. 34th ACM UMAP, 2026, pp. 528-531. | https://doi.org/10.1145/3774935.3812715 | NOT READ. The open-access route for this DOI returned a file byte-identical to the arXiv preprint. | - |
| Gala 2026 | Gala JK, Sprigler A, Malaviya PR, Shen E, Zhao Y, Ding Y, Shen X. From Detection to Forecasting: An Empirical Study of College Student Mental Health Using Smartphone Sensing. 2026 IEEE/ACM CHASE, pp. 37-48. (Plan cites it as NCSU technical report TR-2026-1.) | https://doi.org/10.1109/CHASE69719.2026.00011 | FULL TEXT (12-page IEEE PDF supplied by the user on 22 Nov 2026). Body, pages 1-9, read line by line; reference pages 10-12 searched by keyword. | None mentioned in the paper; no repository found by the earlier GitHub search. |
| Nepal 2024 | Nepal S, Liu W, Pillai A, Wang W, Vojdanovski V, Huckins JF, Rogers C, Meyer ML, Campbell AT. Capturing the College Experience: A Four-Year Mobile Sensing Study of Mental Health, Resilience and Behavior of College Students during the Pandemic. Proc. ACM IMWUT 8(1), Article 39, 2024. | https://doi.org/10.1145/3643501 | FULL TEXT (PubMed Central text). Sections 3, 4, 8, 10, 11 and Tables 1, 2, 4-7 read; Sections 5-7 and 9 not read line by line. Figures and the body of Table 3 (EMA items) are absent from the text file. | Dataset on Kaggle (not opened by this track). |
| Huckins 2020 | Huckins JF, daSilva AW, Wang W, Hedlund E, Rogers C, Nepal SK, Wu J, Obuchi M, Murphy EI, Meyer ML, Wagner DD, Holtzheimer PE, Campbell AT. Mental Health and Behavior of College Students During the Early Phases of the COVID-19 Pandemic: Longitudinal Smartphone and Ecological Momentary Assessment Study. J Med Internet Res 22(6):e20185, 2020. | https://doi.org/10.2196/20185 | FULL TEXT (PubMed Central text). Methods, Results and Tables 2-3 read; Introduction and Discussion not read line by line. | - |
| I-HOPE 2025 (added) | Roy Chowdhury M, Xuan W, Sen S, Zhao Y, Ding Y. Predicting and Understanding College Student Mental Health with Interpretable Machine Learning. Proc. ACM/IEEE CHASE 2025, pp. 257-268. Read as arXiv:2503.08002v3. | https://doi.org/10.1145/3721201.3721372 | FULL TEXT extracted (12 pages); dataset, label and baseline passages read; rest searched by keyword. | Yes: github.com/roycmeghna/I-HOPE (data-prep notebook, code cells only). Its input comes from github.com/bill-wei-xuan/Unlocking-MentalHealth (code cells only). Data files in both repositories not downloaded. |

Status marks used below: **stated** (in the paper or released code, location given), **inferred** (derived here from stated material), **not stated** (looked for and absent).

## Task 1. Feng main task (Table 2)

| item | value | status | location | note |
|---|---|---|---|---|
| prediction target | PHQ-4 severity class of the sample's PHQ-4 response (4 classes) | stated | Sec. 1 p.3; Sec. 3.1 p.6 |  |
| horizon | 7 days at test time (T = 7 days of sensing, delta = 7 days); in training the model sees the full 14 days up to the label (delta = 0) | stated | Sec. 5.1.3 p.12 | Train/test inputs differ: 14-day window in training, first 7 days only in testing. |
| number of classes | 4 (Normal, Mild, Moderate, Severe) | stated | Sec. 3.1 p.6 |  |
| class cut-points (paper text) | Normal 0-3, Mild 4-6, Moderate 7-9, Severe 10-12 | stated | Sec. 3.1 p.6 | Paper says this follows I-HOPE; I-HOPE Table 1 prints the same ranges. |
| class cut-points (released code) | Normal 0-2, Mild 3-5, Moderate 6-8, Severe 9-12 (function score_to_label on column eval_score) | stated | ml_pipeline/data.py and dl_pipeline/data.py | CONFLICT with the paper text. I-HOPE and Xuan et al. code use the same 0-2/3-5/6-8/9-12 rule. Which rule produced the published counts is not established. |
| input window | 14 consecutive daily feature vectors per sample; test uses the first 7 (rows sorted by day, head(7)) | stated | Sec. 3.1 p.6, Sec. 5.1.3 p.12; ml_pipeline/data.py _aggregate_subset |  |
| input features | 35 daily features selected in I-HOPE (activity, conversation/audio by place, time at places, unlock ratios by place, sleep); optional 5 aggregated categories; daily or weekly-averaged steps | stated | Sec. 4.2 p.8; data/README.md |  |
| ML input form | mean of each feature over the window (statistical aggregation); standardised with a scaler fit on training rows | stated | Sec. 4.3.1 p.9; ml_pipeline/preprocessing.py |  |
| unit of a sample | one (uid, eval_day) pair = one PHQ-4 response date with its preceding sensing window | inferred | ml_pipeline/data.py groups by uid, eval_day | Paper only says a sample is two weeks of sensing paired with a PHQ-4 level. The script that builds the sample file is not in the repository. |
| weekly label when a week has several answers | not stated; code keys samples by response date, not by week, so no weekly collapsing is visible | not stated | - | Table 1 max of 432 samples for one participant exceeds the number of weeks in the study, which suggests several samples per week for some people. |
| inclusion filters | none stated (no minimum weeks, sensing days or coverage rule given) | not stated | - | Table 1 minimum is 61 samples per participant; whether that is a filter or an outcome is not said. |
| missing sensing days | not stated in paper; DL code pads short windows by repeating the last day and masks them (column window_len exists) | inferred | dl_pipeline/preprocessing.py | I-HOPE lineage code fills missing feature values with 0. |
| number of users | 215 | stated | Table 1 p.6 |  |
| number of samples | 24,778 (min 61, max 432, 'avg' 206 per participant) | stated | Table 1 p.6 | 24,778 / 215 = 115.2, so the printed average of 206 is inconsistent with the total. |
| class counts, full sample | Normal 15,477; Mild 6,524; Moderate 1,795; Severe 982 | stated | Table 1 p.6 |  |
| class shares, full sample | Normal 62.46%; Mild 26.33%; Moderate 7.24%; Severe 3.96% | inferred | computed from Table 1 | Paper text gives 62% Normal and 7% Moderate (Sec. 4.5 p.11). |
| split fractions | 70% train / 10% validation / 20% test | stated | Sec. 5.1.1 pp.11-12 |  |
| split unit and order | within each user, chronological: earliest 70% of that user's samples train, next 10% validate, last 20% test | stated | Sec. 5.1.1 p.12 | Split labels are pre-computed in the data file (column split); the rounding rule is not in the released code. |
| data used for the final fit | train + validation (first 80% of each user's samples) after tuning on train vs validation | stated | ml_pipeline/models/base.py train_and_evaluate; preprocessing.py final_train | Paper does not mention the refit. |
| test-set size | 5,171 samples (20.87% of 24,778) | inferred | derived here from Tables 1-3 and the stated 20% split; not printed in the paper | Derived, not printed. The printed recalls alone do not fix the size. N = 5,171 follows from three constraints together: the recalls, the printed accuracies and all-Normal precision, and the stated 20% test split, which rules out the exact multiples N = 10,342 and N = 15,513. See the class-count row. |
| class counts, test set | Normal 2,856; Mild 1,639; Moderate 438; Severe 238 | inferred | derived here from Tables 1-3 and the stated 20% split; not printed in the paper | Derived, not printed. Recalls alone allow 5,947 Normal values, 4 Mild (1,639; 3,278; 4,917; 5,083), 4 Moderate (438; 876; 1,314; 1,752) and 4 Severe (238; 476; 714; 952), bounded by the Table 1 class totals. Adding the all-Normal precision 0.5523 and the 37 printed non-zero accuracies of Tables 2-3 (tolerance 0.0001) leaves three combinations: this one and its exact doubles and triples. The stated 20% test split selects this one (20.87% of 24,778; the others are 41.74% and 62.61%). Conditional on that split statement. One printed accuracy (Transformer 0.6416) is off by 0.000055, slightly beyond rounding; the other 36 are within rounding. |
| class shares, test set | Normal 55.23%; Mild 31.70%; Moderate 8.47%; Severe 4.60% | inferred | derived from Tables 2-3 | Normal share is 55.2% in the test split against 62.5% overall: later weeks are more symptomatic. |
| metrics | per-class precision, recall, F1; accuracy; macro-F1 | stated | Sec. 5.1.2 p.12 |  |
| metric averaging | pooled over all test samples (not averaged per user); macro-F1 = unweighted mean of the four class F1 values (scikit-learn f1_score average='macro') | stated | ml_pipeline/evaluation.py | Tables 2 and 4 satisfy macro-F1 = mean of class F1 to 0.0001. |
| balanced accuracy | not reported; equals mean of the four class recalls, which can be computed from Table 2 | not stated | - |  |
| configuration behind Table 2 | each model at its best setting over feature form, personalization and loss; text says every method did better with personalization | stated | Sec. 5.2 p.12 | So the ML/DL rows of Table 2 are WITH user ID. Per-model feature form and loss are not tabulated. |
| best macro-F1 | 0.5808 (Transformer, focal loss, with user embedding); accuracy 0.6416 | stated | Table 2 p.13; Table 5 p.19 |  |
| best accuracy | 0.6662 (MLP); macro-F1 0.5439 | stated | Table 2 p.13 |  |
| LLM rows in Table 2 | few-shot in-context learning; the example is a labelled sample from the same user's training data (similarity- or recency-selected) | stated | Sec. 5.2 p.12; Sec. 4.3.3 p.10; llm_pipeline/ICL_llm.py | The few-shot prompt therefore contains one of the person's own past PHQ-4 classes. |
| no-sensor baseline reported | none named; but zero-shot Qwen3-4B and Qwen3-14B predict Normal for every test sample: accuracy 0.5523, macro-F1 0.1779 | inferred | Table 3 p.14 | This is the always-Normal score on the published test split. |
| released code | public: github.com/KaiDF/Study_MentalHealth_Forecasting (last push 2026-02-01, no licence file); the anonymised link in arXiv v1 has expired | stated | - | arXiv v2 dropped the link from Sec. 4.3.3. |
| released split file | repository README points to a Google Drive file holding the processed CSVs (with the split column) | stated | README.md | NOT downloaded: participant-level derived data from an outside source. |

## Task 2. Feng user-ID contrast (Table 4)

| item | value | status | location | note |
|---|---|---|---|---|
| prediction target, horizon, classes, window, sample, split, metrics | same as the main task | stated | Sec. 5.6 p.18 |  |
| what changes | user-aware mode adds the user's identity: one-hot uid column (ML), learned user embedding concatenated at each time step (DL), uid written into the prompt (LLM, LoRA fine-tuning only) | stated | Sec. 4.4 p.11; ml_pipeline/preprocessing.py one_hot_uid | The identity carries no behaviour; with a per-user chronological split every test user is seen in training. |
| what Table 4 reports | differences (with user ID minus without), not scores | stated | Sec. 5.6 p.18; Table 4 caption p.19 |  |
| which table is the with-ID score | Table 2 (ML and DL rows). Without-ID score = Table 2 minus Table 4 | inferred | Tables 2 and 4 | Tested here: Table 2 + Table 4 gives 22 impossible cells (>1) across all ten models; Table 2 - Table 4 is valid for nine of ten models. |
| macro-F1 gain, ten ML/DL models | 0.1144 (Decision Tree) to 0.3635 (MLP) | stated | Table 4 p.19; Sec. 5.6 p.18 |  |
| accuracy gain, ten ML/DL models | 0.0300 to 0.3026 | stated | Table 4 p.19 |  |
| macro-F1 change, LLM (LoRA) rows | Qwen3-4B +0.0552; Qwen3-8B +0.0454; Qwen3-14B -0.0377 | stated | Table 4 p.19 | Base scores for these rows are not recoverable: Table 3 LoRA rows are a different configuration. |
| implied without-ID accuracy, ten models | 0.3124 to 0.5573 | inferred | Table 2 minus Table 4 | Always-Normal accuracy on the same test set is 0.5523; implied without-ID accuracy exceeds it for Random Forest (0.5573), XGBoost (0.5552), LightGBM (0.5529) only. |
| implied without-ID macro-F1, ten models | 0.1594 to 0.3043 | inferred | Table 2 minus Table 4 | Always-Normal macro-F1 is 0.1779. |
| internal consistency | Decision Tree row cannot be reconciled: Table 2 minus Table 4 gives negative Moderate recall/F1 and negative Severe precision/recall/F1 | inferred | Tables 2 and 4 | Other nine models reconcile in every cell, including the F1 identity. |

### Feng scores, ten ML/DL models

| model | with ID: acc | with ID: macro-F1 | gain: acc | gain: macro-F1 | without ID (implied): acc | without ID (implied): macro-F1 | with ID: balanced acc |
|---|---|---|---|---|---|---|---|
| Random Forest | 0.6190 | 0.4053 | +0.0617 | +0.1779 | 0.5573 | 0.2274 | 0.3894 |
| Decision Tree | 0.5699 | 0.2738 | +0.0300 | +0.1144 | 0.5399 | 0.1594 | 0.3036 |
| XGBoost | 0.6401 | 0.4437 | +0.0849 | +0.1746 | 0.5552 | 0.2691 | 0.4235 |
| LightGBM | 0.6436 | 0.4534 | +0.0907 | +0.1491 | 0.5529 | 0.3043 | 0.4339 |
| SVM | 0.6565 | 0.4914 | +0.1435 | +0.2241 | 0.5130 | 0.2673 | 0.4665 |
| Logistic Regression | 0.6150 | 0.5003 | +0.3026 | +0.2504 | 0.3124 | 0.2499 | 0.5613 |
| MLP | 0.6662 | 0.5439 | +0.1166 | +0.3635 | 0.5496 | 0.1804 | 0.5015 |
| TCN | 0.6515 | 0.5456 | +0.2746 | +0.2899 | 0.3769 | 0.2557 | 0.5269 |
| LSTM+Attention | 0.6430 | 0.5147 | +0.1076 | +0.2894 | 0.5354 | 0.2253 | 0.4841 |
| Transformer | 0.6416 | 0.5808 | +0.1947 | +0.2943 | 0.4469 | 0.2865 | 0.5754 |

With-ID values are printed in Table 2 and gains in Table 4. Without-ID values are the difference, computed here. Balanced accuracy is the mean of the four printed recalls, computed here. The Decision Tree without-ID figures are unreliable (see below).

### Feng scores, LLM rows of Table 2 (few-shot, no user ID in the prompt)

| model | acc | macro-F1 | balanced acc |
|---|---|---|---|
| Qwen3-4B | 0.5954 | 0.4419 | 0.4388 |
| Qwen3-8B | 0.5958 | 0.4415 | 0.4350 |
| Qwen3-14B | 0.5974 | 0.4414 | 0.4359 |
| GPT-4.1 | 0.5970 | 0.4411 | 0.4368 |

### Feng sample composition

| class | full sample (Table 1) | full share | test split (derived) | test share | train+validation (derived) | train+val share |
|---|---|---|---|---|---|---|
| Normal | 15,477 | 62.46% | 2,856 | 55.23% | 12,621 | 64.37% |
| Mild | 6,524 | 26.33% | 1,639 | 31.70% | 4,885 | 24.91% |
| Moderate | 1,795 | 7.24% | 438 | 8.47% | 1,357 | 6.92% |
| Severe | 982 | 3.96% | 238 | 4.60% | 744 | 3.79% |
| total | 24,778 | 100% | 5,171 | 100% | 19,607 | 100% |

**How the test counts were obtained.** The paper prints none of them; they are derived here in three steps.

1. *Recalls alone.* A class count must turn all 42 printed recalls (14 rows of Table 2, 28 of Table 3) into whole numbers of hits after four-decimal rounding. Bounded above by the Table 1 class totals, this leaves 5,947 possible Normal counts, 4 Mild (1,639; 3,278; 4,917; 5,083), 4 Moderate (438; 876; 1,314; 1,752) and 4 Severe (238; 476; 714; 952). The recalls alone therefore do not determine the counts.
2. *Accuracy and one precision.* Two more printed quantities depend on the class mix: the Normal precision of the all-Normal zero-shot rows (0.5523, which equals the Normal count divided by N) and the 37 non-zero accuracies of Tables 2 and 3. Requiring both to hold within 0.0001 leaves three combinations: 2,856 / 1,639 / 438 / 238 (N = 5,171) and its exact doubles and triples (N = 10,342 and N = 15,513). Ratios cannot separate a solution from its multiples.
3. *The stated split.* The paper says the test set is the last 20% of each user's samples. N = 5,171 is 20.87% of 24,778; the multiples would be 41.74% and 62.61%. Only the first is compatible.

The counts are therefore pinned down, but conditionally: on the paper's 20% split statement, on the Table 1 totals and on a 0.0001 tolerance. One printed accuracy (Transformer, 0.6416) differs from the value the counts imply by 0.000055, slightly more than rounding allows (0.00005); the other 36 are within rounding. Treat the counts as a derived rebuild target, not a published fact.

Always-Normal on this test split: accuracy 0.5523, macro-F1 0.1779, balanced accuracy 0.2500.

## Task 3. Gala population models

| item | value | status | location | note |
|---|---|---|---|---|
| dataset | College Experience Study; 215 students, 2017-2022; passive sensing plus weekly surveys | stated | Sec. I p.1; Sec. II-B p.4 |  |
| prediction target | PHQ-4 severity category at the next observation (the fifth observation of a 5-observation window); the same model also outputs the five activity scores | stated | Sec. II-C1 p.4; Sec. II-C3 p.5 |  |
| horizon | one observation ahead; samples are generated with a one-week stride, and the paper calls the task next-week forecasting | stated | Sec. I p.1; Sec. II-C1 p.4 | The calendar gap between the last input and the target is not stated when weeks are missing or a week has several answers. |
| class cut-points and number of classes | 4 classes: Normal 0-3, Mild 4-6, Moderate 7-9, Severe 10-12 (said to follow I-HOPE) | stated | Sec. II-B2 p.4 | Same printed rule as Feng and I-HOPE; the I-HOPE lineage code uses 0-2 / 3-5 / 6-8 / 9-12. Stage 0 notes of the Data track: 62.4% of all PHQ-4 answers are <= 2 and 71.5% are <= 3, so the printed 62.87% Normal fits the 0-2 rule better. Not confirmed for the 121-user subset. |
| input window | the previous 4 observations (window size N = 5, training ratio 0.8) | stated | Sec. II-C1 p.4; Fig. 1 p.4 |  |
| input features | at each of the 4 prior observations: five I-HOPE activity scores (Leisure, Me Time, Phone Time, Sleep, Social Time; each 0-1) and the PHQ-4 score; 24 values in all | stated | Sec. II-B1 p.4; Sec. II-C1 p.4; Sec. II-A2 p.3 | The count of 24 is computed here (4 x 6). The 35 raw features were tried and performed worse. |
| personal label history as input | YES: the target person's own last four PHQ-4 values are model inputs | stated | Sec. II-C1 p.4 | So the 0.777 score is not a sensing-only score. |
| user identity as input | none; test users are held out of training (user-level split) | stated | Sec. II-C1 p.4 |  |
| coding of PHQ-4 as input and as model output | not stated whether the raw 0-12 score or the category enters and leaves the regressors, nor how a regression output becomes a class | not stated | - | Models are regressors; category labels are said to be used for training and evaluation (Sec. II-B2 p.4). |
| unit of an observation ('record') | not defined in the paper | not stated | - | Likely the I-HOPE data point (a PHQ-4 answer joined to that day's sensing row), because the same 160-record rule gives the same 121 people in I-HOPE. Inferred, not confirmed. |
| weekly label rule | not stated; nothing says how several answers in one week are handled | not stated | - | Paper equates 156 windowed samples with three years of weeks, which assumes one record per week. |
| gaps between observations | not stated; windows are formed from consecutive observations 'based on timestamps' | not stated | Sec. II-C1 p.4 |  |
| inclusion filters | participants with at least 160 records | stated | Sec. II-C1 p.4 |  |
| number of users | 121 | stated | Sec. II-C1 p.4; Sec. III-B1 p.6 |  |
| number of samples | at least 156 per user after windowing; about 20,000 training samples per fold from 89 users | stated | Sec. II-C1 p.4 | Computed here: about 225 per training user, so roughly 27,191 samples over 121 users. The total is not printed. |
| class shares | Normal 62.87%; Mild 26.03%; Moderate 7.24%; Severe 3.87% of PHQ-4 reports across the 121 users | stated | Sec. III-B1 p.6 | Printed values sum to 100.01%. Class counts are not printed. Shares are of reports, not of windowed samples. |
| split fractions and order | five-fold cross-validation at the user level with a fixed random seed; each fold tests on 32 users and trains generic models on the other 89 | stated | Sec. II-C1 p.4 | 5 x 32 = 160 exceeds 121, so the folds as described cannot be a disjoint partition; not explained. Seed value not given. |
| per-person chronological split | no: a test user's whole history is test data; nothing of that user is in training | inferred | Sec. II-C1 p.4 |  |
| missing values and scaling | missing values imputed with the median; inputs normalised with statistics computed across all users | stated | Sec. II-C1 pp.4-5 | 'All users' appears to include test users. |
| class imbalance handling | oversampling the Severe class was tried and did not improve accuracy | stated | Sec. III-B1 pp.6-7 |  |
| metrics | accuracy; precision, recall and F1 per class | stated | Sec. III-B1 p.6; Table II p.7 | Macro-F1 and balanced accuracy are not reported. |
| metric averaging | test results averaged within each user, then across users in a fold, then across folds | stated | Sec. II-C1 p.4 | A user-averaged accuracy, unlike Feng's pooled accuracy. |
| best published score | accuracy 0.777 (generic XGBoost regressor, no fine-tuning) | stated | Table II p.7; Sec. III-B1 p.6 |  |
| always-Normal reference under this metric | about 0.60: the similarity-based ElasticNet rows predict Normal almost always (Normal recall 0.990) and score accuracy 0.596 | inferred | Table II p.7 | Lower than the 62.87% Normal share because accuracy is averaged per user. |
| activity-score construction | five scores computed by I-HOPE's method from 35 raw features; Gala does not describe the computation | stated | Sec. II-B1 p.4 | I-HOPE released code (read earlier, code cells only): features min-max scaled over all rows, weighted by population-mean random-forest importances; the importances do not use PHQ-4. Whether Gala recomputed the scores is not stated. |
| released code or split files | none mentioned anywhere in the paper | not stated | - | Keyword search of all 12 pages; no repository was searched or downloaded in this pass. |

### Gala scores, population and similarity-based models (Table II)

| training data | model | fine-tuned on target user | accuracy | F1 Normal | F1 Mild | F1 Moderate | F1 Severe | recall Normal | recall Severe | mean class F1 (computed) | mean class recall (computed) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| generic (all training users) | Linear Reg. | no | 0.772 | 0.880 | 0.638 | 0.430 | 0.457 | 0.872 | 0.344 | 0.6012 | 0.5788 |
| generic (all training users) | Linear Reg. | yes | 0.732 | 0.758 | 0.401 | 0.129 | 0.089 | 0.813 | 0.083 | 0.3442 | 0.3480 |
| generic (all training users) | Ridge Reg. | no | 0.772 | 0.880 | 0.638 | 0.430 | 0.456 | 0.872 | 0.342 | 0.6010 | 0.5782 |
| generic (all training users) | Ridge Reg. | yes | 0.732 | 0.758 | 0.401 | 0.128 | 0.089 | 0.813 | 0.083 | 0.3440 | 0.3480 |
| generic (all training users) | ElasticNet | no | 0.772 | 0.880 | 0.641 | 0.429 | 0.450 | 0.870 | 0.334 | 0.6000 | 0.5772 |
| generic (all training users) | ElasticNet | yes | 0.734 | 0.768 | 0.356 | 0.089 | 0.064 | 0.848 | 0.064 | 0.3193 | 0.3360 |
| generic (all training users) | Neural Network | no | 0.773 | 0.885 | 0.622 | 0.397 | 0.508 | 0.893 | 0.461 | 0.6030 | 0.5892 |
| generic (all training users) | Neural Network | yes | 0.728 | 0.865 | 0.519 | 0.335 | 0.369 | 0.931 | 0.303 | 0.5220 | 0.4965 |
| generic (all training users) | RandomForest | no | 0.757 | 0.876 | 0.623 | 0.390 | 0.275 | 0.871 | 0.182 | 0.5410 | 0.5278 |
| generic (all training users) | XGBoost | no | 0.777 | 0.884 | 0.638 | 0.425 | 0.434 | 0.889 | 0.322 | 0.5953 | 0.5695 |
| generic (all training users) | PatchTST | no | 0.753 | 0.772 | 0.416 | 0.124 | 0.042 | 0.814 | 0.034 | 0.3385 | 0.3440 |
| generic (all training users) | PatchTST | yes | 0.752 | 0.765 | 0.439 | 0.145 | 0.060 | 0.787 | 0.050 | 0.3522 | 0.3535 |
| similarity-based (most similar training user) | Linear Reg. | no | 0.591 | 0.686 | 0.029 | 0.005 | 0.005 | 0.967 | 0.004 | 0.1813 | 0.2500 |
| similarity-based (most similar training user) | Linear Reg. | yes | 0.596 | 0.691 | 0.026 | 0.009 | 0.005 | 0.975 | 0.004 | 0.1828 | 0.2530 |
| similarity-based (most similar training user) | Ridge Reg. | no | 0.591 | 0.687 | 0.028 | 0.006 | 0.003 | 0.969 | 0.002 | 0.1810 | 0.2512 |
| similarity-based (most similar training user) | Ridge Reg. | yes | 0.596 | 0.691 | 0.026 | 0.006 | 0.004 | 0.976 | 0.003 | 0.1818 | 0.2517 |
| similarity-based (most similar training user) | ElasticNet | no | 0.596 | 0.694 | 0.002 | 0.000 | 0.000 | 0.990 | 0.000 | 0.1740 | 0.2478 |
| similarity-based (most similar training user) | ElasticNet | yes | 0.596 | 0.694 | 0.002 | 0.000 | 0.000 | 0.990 | 0.000 | 0.1740 | 0.2480 |
| similarity-based (most similar training user) | Neural Network | no | 0.511 | 0.546 | 0.252 | 0.048 | 0.014 | 0.620 | 0.024 | 0.2150 | 0.2670 |
| similarity-based (most similar training user) | Neural Network | yes | 0.594 | 0.617 | 0.332 | 0.103 | 0.046 | 0.609 | 0.047 | 0.2745 | 0.2950 |
| similarity-based (most similar training user) | RandomForest | no | 0.594 | 0.623 | 0.288 | 0.041 | 0.014 | 0.710 | 0.013 | 0.2415 | 0.2915 |
| similarity-based (most similar training user) | XGBoost | no | 0.579 | 0.618 | 0.291 | 0.037 | 0.008 | 0.696 | 0.007 | 0.2385 | 0.2832 |
| similarity-based (most similar training user) | PatchTST | no | 0.753 | 0.772 | 0.439 | 0.135 | 0.056 | 0.788 | 0.046 | 0.3505 | 0.3530 |
| similarity-based (most similar training user) | PatchTST | yes | 0.754 | 0.777 | 0.435 | 0.146 | 0.057 | 0.800 | 0.046 | 0.3537 | 0.3545 |

Accuracy and the per-class values are averaged within each user, then across users, then across folds. The last two columns are plain means of the printed class F1 and class recall values, computed here; they are not the authors' macro-F1 or balanced accuracy. Random forest and XGBoost have no fine-tuned rows.

### Gala scores, one-stage against two-stage (Figure 5)

| model | one-stage accuracy | two-stage accuracy |
|---|---|---|
| Single-user PatchTST | 0.744 | 0.668 |
| Generic XGBoost | 0.777 | 0.687 |
| Generic RandomForest | 0.757 | 0.689 |
| Generic Linear Reg. | 0.772 | 0.688 |
| Generic Ridge Reg. | 0.772 | 0.689 |
| Generic ElasticNet | 0.772 | 0.689 |
| Generic Two-Layer NN | 0.773 | 0.688 |
| Generic PatchTST | 0.753 | 0.665 |
| Similarity FT Linear Reg. | 0.596 | 0.661 |
| Similarity FT Ridge Reg. | 0.596 | 0.661 |
| Similarity FT ElasticNet | 0.596 | 0.662 |
| Similarity FT Neural Net | 0.594 | 0.662 |
| Similarity FT PatchTST | 0.754 | 0.660 |

## Task 4. Gala per-user Markov model

| item | value | status | location | note |
|---|---|---|---|---|
| setting | single-user: one model per person, trained only on that person's own data and updated as data arrive | stated | Sec. II-A1 p.2 |  |
| models in this setting | Markov model on value; Markov model on delta; PatchTST | stated | Sec. II-A1 pp.2-3 |  |
| model inputs (Markov on value) | only the person's own previous observed values of the mental-health state; no sensing input | inferred | Sec. II-A1 pp.2-3; Sec. III-C p.7 | Text: transitions over observed values of the user's mental status. PatchTST is called the only single-user model that produces activity scores, so the Markov models carry PHQ-4 alone. |
| value coding | not stated whether the state is the 4-class category or the raw 0-12 score | not stated | - | Evaluation is on categories (Sec. II-B2 p.4). |
| state definition and order | order-k chain, p(y_t \| y_t-1 ... y_t-k), with k set to the sliding-window size N | stated | Sec. II-A1 pp.2-3 | N = 5 in the RQ2 setup; whether the chain conditions on 5 or on 4 previous values is ambiguous. |
| prediction rule | transition probabilities are updated continuously; forecasts start once N observations exist; if the current context was never seen, the previous value is repeated | stated | Sec. II-A1 p.3 | How the forecast is taken from the probabilities (for example the most frequent next state, and tie-breaking) is not stated. |
| Markov on delta | same scheme on differences between consecutive values; repeats the previous value when no match exists | stated | Sec. II-A1 p.3 |  |
| single-user PatchTST | past 8 weeks as input, 2-week patches shifted by 1 week; updates and evaluation start after a 15-step warm-up | stated | Sec. II-A1 p.3 | Uses activity scores as well as PHQ-4 (inferred from Sec. III-C p.7). |
| prediction target and horizon | the person's next PHQ-4 category, one observation ahead | inferred | Sec. II-A1 p.2; Sec. II-B2 p.4 |  |
| users and samples | 121 users; number of forecasts per user not printed | stated | Sec. III-A1 p.5 | Each user has at least 160 records by the inclusion rule. |
| split | none; forecasts are made online within each person's own sequence | inferred | Sec. II-A1 p.2 | No held-out period is described. |
| metric | accuracy per user; mean, minimum and maximum across the 121 users are reported | stated | Sec. III-A1 p.5; Fig. 3 p.6 |  |
| published score (Markov on value) | mean accuracy 0.708 (min 0.409, max 1.000) | stated | Fig. 3 p.6; Sec. III-A1 p.5 |  |
| published score (Markov on delta) | mean accuracy 0.682 (min 0.306, max 1.000) | stated | Fig. 3 p.6; Sec. III-A1 p.5 |  |
| published score (single-user PatchTST) | mean accuracy 0.744 (min 0.395, max 1.000) | stated | Fig. 3 p.6; Sec. III-A1 p.5 |  |
| relation of per-user accuracy to PHQ-4 variability | Pearson correlation between a user's accuracy and the standard deviation of that user's PHQ-4 scores: -0.886 (Markov on value), -0.854 (Markov on delta), -0.889 (PatchTST); all p < 0.01 | stated | Table I p.6; Sec. III-A1 p.6 | Computed across the 121 users. The text says scores; whether the raw score or the class index was used is not stated. |
| use of sensing | none in the two Markov models | inferred | Sec. III-C p.7 |  |
| personal label history as input | yes: the model is built entirely from the person's own past PHQ-4 values | stated | Sec. II-A1 p.2 |  |

### Gala scores, single-user models (Figure 3 and Table I)

| single-user model | inputs | mean accuracy | min | max | correlation of accuracy with SD of PHQ-4 | p-value |
|---|---|---|---|---|---|---|
| Markov on value | own past PHQ-4 only | 0.708 | 0.409 | 1.000 | -0.886 | 1.881e-41 |
| Markov on delta | own past PHQ-4 differences only | 0.682 | 0.306 | 1.000 | -0.854 | 1.499e-35 |
| PatchTST | own past activity scores and PHQ-4 | 0.744 | 0.395 | 1.000 | -0.889 | 2.937e-42 |

## Check of the numbers quoted in the plan (pages 2, 3 and 14)

| claim | plan_value | paper_value | match | source_location | note |
|---|---|---|---|---|---|
| Feng: input and horizon | one week of sensing predicts next week's PHQ-4 class | test: first 7 days of a 14-day window predict the class at day 14 (T=7, delta=7); training uses all 14 days | partial | Feng 2026 (arXiv 2601.03603v2) Sec. 5.1.3 p.12 | True at test time only. A sample is a 14-day window ending at a PHQ-4 response. |
| Feng: split | each person's first 70% of weeks train, last 20% test | per user, earliest 70% of samples train, next 10% validate, last 20% test | yes | Feng 2026 (arXiv 2601.03603v2) Sec. 5.1.1 p.12 | Units are samples, not weeks. Released code refits on train+validation (80%) before testing. |
| Feng: best macro-F1 | 0.58 | 0.5808 (Transformer) | yes | Feng 2026 (arXiv 2601.03603v2) Table 2 p.13 | This score is WITH a user embedding and focal loss. |
| Feng: accuracy of best model | 0.64 | 0.6416 (Transformer); highest accuracy in the table is 0.6662 (MLP) | yes | Feng 2026 (arXiv 2601.03603v2) Table 2 p.13 | 0.64 is the accuracy of the best-macro-F1 model, not the best accuracy. |
| Feng: no last-value or majority baseline reported | none reported | no named baseline; zero-shot Qwen3-4B/14B rows predict Normal for all test samples: accuracy 0.5523, macro-F1 0.1779 | partial | Feng 2026 (arXiv 2601.03603v2) Table 3 p.14 | An always-Normal score on the published test split can be read off Table 3. |
| Feng: user ID raises macro-F1 | +0.11 to +0.36 across ten models | +0.1144 to +0.3635 across 6 ML + 4 DL models | yes | Feng 2026 (arXiv 2601.03603v2) Table 4 p.19 | Three LLM rows (-0.0377 to +0.0552) are outside the ten. |
| Feng: six strongest models without user identity | 0.62 to 0.67 | no without-ID score lies in that range. Table 2 accuracies (WITH user ID) are 0.6150 to 0.6662 for nine of ten models; implied without-ID accuracy is 0.3124 to 0.5573, macro-F1 0.1594 to 0.3043 | no | Feng 2026 (arXiv 2601.03603v2) Sec. 5.2 p.12; Tables 2 and 4 | The plan read Table 2 as the no-identity scores. The comparison on plan p.14 needs rewriting. |
| Class share used in the plan's simulation | about 62% of samples in the 0-3 class; shares attributed to Gala | Feng Table 1: 15,477 / 24,778 = 62.46% Normal. I-HOPE Fig. 1: 21,989 / 35,289 = 62.31%. Gala: 62.87% Normal, 26.03% Mild, 7.24% Moderate, 3.87% Severe of PHQ-4 reports across 121 users | yes | Feng 2026 (arXiv 2601.03603v2) Table 1 p.6; I-HOPE Table 1/Fig. 1 p.2; Gala 2026 (full text) Sec. III-B1 p.6 | 62% is confirmed for Gala, Feng and I-HOPE. All three papers print the Normal class as 0-3, but the released Feng and I-HOPE code labels Normal as 0-2, and Stage 0 notes give 62.4% of all answers <= 2 against 71.5% <= 3. So 'the 0-3 class' in the plan is probably the 0-2 class. Feng's TEST split is 55.2% Normal. |
| Gala: number of users | 121 | 121 users remain after keeping participants with at least 160 records | yes | Gala 2026 (full text) Sec. II-C1 p.4; Sec. III-A1 p.5 | Same rule and count as I-HOPE (121 students with >= 160 data points). 'Record' is not defined. |
| Gala: best population model accuracy | 0.777 | 0.777, generic XGBoost regressor without fine-tuning | yes | Gala 2026 (full text) Table II p.7; abstract | The model's inputs include the person's own last four PHQ-4 values, so this is not a sensing-only score. Accuracy is averaged per user. |
| Gala: per-user Markov model accuracy | 0.708 | 0.708 mean accuracy across 121 users for the Markov model on value (min 0.409, max 1.000); Markov on delta 0.682; single-user PatchTST 0.744 | yes | Gala 2026 (full text) Fig. 3 p.6; Sec. III-A1 p.5 | The Markov model uses only the person's own past PHQ-4 values (no sensing). |
| Gala: correlation of per-user accuracy with PHQ-4 variability | -0.85 to -0.89 | -0.886 (Markov on value), -0.854 (Markov on delta), -0.889 (PatchTST): Pearson correlation with the standard deviation of each user's PHQ-4 scores | yes | Gala 2026 (full text) Table I p.6 | The range covers three single-user models, one of which (PatchTST) also uses sensing. |
| Nepal: PHQ-4 before the pandemic | 2.42 | 2.42 (model intercept, SE 0.31) | yes | Nepal 2024 (doi 10.1145/3643501) Table 7 |  |
| Nepal: PHQ-4 change in remote period | +0.75 | +0.75 (text 0.750) | yes | Nepal 2024 (doi 10.1145/3643501) Table 7; Sec. 8.2 |  |
| Nepal: PHQ-4 after return to campus | +0.57 above pre-pandemic | +0.57 (text 0.574) | yes | Nepal 2024 (doi 10.1145/3643501) Table 7; Sec. 8.2 |  |
| Nepal: unlock time in remote period | +33.85 min | +33.85 min | yes | Nepal 2024 (doi 10.1145/3643501) Table 7; Sec. 8.1 |  |
| Nepal: unlock time after return | within 2.53 min of pre-pandemic | +2.53 min | yes | Nepal 2024 (doi 10.1145/3643501) Table 7; Sec. 8.1 |  |
| Nepal: distance travelled | fell and stayed as low after return | -38.79 during, -40.45 after (the latter .05 <= p <= .10) | yes | Nepal 2024 (doi 10.1145/3643501) Table 7; Sec. 8.1 | Text gives miles; Huckins 2020 defines distance in metres. |
| Nepal: recruited | 217 | 217 | yes | Nepal 2024 (doi 10.1145/3643501) Sec. 3.2 | Huckins 2020 reports 219 consented and 217 after two exclusions for the same study. |
| Nepal: enrolled | 215 | 215 after two exclusions | yes | Nepal 2024 (doi 10.1145/3643501) Sec. 3.2 |  |
| Nepal: at least three years of data | 186 | 186 | yes | Nepal 2024 (doi 10.1145/3643501) Sec. 3.3 |  |
| Nepal: sensing up to graduation | 123 | 123 (62 from cohort 2021, 61 from cohort 2022) | yes | Nepal 2024 (doi 10.1145/3643501) Sec. 3.6 |  |
| Nepal: sensing coverage | 1,104 days per person, 90% complete | 1104 days, 90% | yes | Nepal 2024 (doi 10.1145/3643501) Sec. 3.6 | EMA: 130 weeks answered on average, 75% completeness. |
| Nepal: missing data | about 20% location, 22% steps | about 20% location, 12% audio, 22% steps | yes | Nepal 2024 (doi 10.1145/3643501) Sec. 3.6 |  |
| Nepal: OS versions | six new iOS, seven new Android; Android 10 on 3 Sep 2019 | same | yes | Nepal 2024 (doi 10.1145/3643501) Sec. 3.6 |  |
| Nepal: calendar | four ten-week terms; remote teaching from March 2020 | four ten-week terms; During-COVID period 13 Mar 2020 to 12 Sep 2021; return 13 Sep 2021 to 15 Jun 2022 | yes | Nepal 2024 (doi 10.1145/3643501) Sec. 4; Sec. 8 |  |
| Nepal: cohorts | class of 2021 enrolled Sep 2017; class of 2022 Sep 2018; study to June 2022 | same | yes | Nepal 2024 (doi 10.1145/3643501) Sec. 4; Sec. 8 |  |
| Huckins: sensing features analysed | the plan's six | unlock duration, unlock number, sedentary time, sleep duration, number of locations visited, distance travelled | yes | Huckins 2020 (doi 10.2196/20185) Methods; Table 3 |  |

## The two items the plan flags

### (i) Feng's personalization table

Table 4 prints differences (with user ID minus without). Four tests were run on the printed numbers.

- Table 2 plus Table 4 gives 22 impossible cells (values above 1) across all ten ML/DL models. The Severe-precision column fails for 8 of 10 models and Normal recall for 6. For Random Forest, MLP and LSTM the Severe entries in Table 4 are identical to those in Table 2.
- Table 2 minus Table 4 gives valid precision, recall and F1 in every cell for nine of ten models.
- Table 4's accuracy column equals the class-share-weighted sum of its recall differences for all ten models (largest gap 0.0001).
- Macro-F1 equals the mean of the class F1 values in both tables (largest gap 0.0001).

**Correct reading:** Table 2 is the with-ID table; without-ID scores are Table 2 minus Table 4. The Severe columns "do not match" under the additive reading because several models never identify a Severe case without the user ID, so the gain equals the whole score. The plan does not say which column its author saw; the Severe columns are the ones that fail most visibly, so that is the likely one, but this is a judgement.

**What stays unresolved:** the Decision Tree row. Table 2 minus Table 4 gives negative Moderate recall and F1 and negative Severe precision, recall and F1 for that model, so its two rows come from different runs or contain an error. The three LLM rows of Table 4 (LoRA) have no matching base rows.

### (ii) Inputs of Gala's Markov model

**Resolved from the full text.** The single-user "Markov model on value" takes only the person's own previous PHQ-4 values. It estimates transition probabilities for the next value given the previous k values, with k set to the sliding-window size, updates them as each new answer arrives, starts forecasting once a full window exists, and repeats the previous value when the current context has not been seen before (Sec. II-A1, pp. 2-3). It has no sensing input: the paper calls PatchTST the only single-user model that produces activity scores (Sec. III-C, p. 7). The "no sensing" reading is an inference from those two passages; the paper does not say it in one sentence.

A second variant, "Markov on delta", runs the same scheme on week-to-week differences. Mean accuracy across 121 users is 0.708 for the value model and 0.682 for the delta model.

Still not stated: whether the state is the four-class category or the raw 0-12 score, whether k is 5 or 4, and how a forecast is chosen from the transition probabilities.

## Huckins 2020: sensing features analysed

The sensing model (Table 3) uses unlock duration, unlock number, sedentary time, sleep duration, number of locations visited and distance travelled. **These are the plan's six features.** The first analysis (Table 2) models sedentary time with depression and anxiety. Sleep duration and distance travelled were not associated with the news measure.

Three measurement facts from the Methods bear on Modules C and E. Unlock sampling changed in September 2018, from one minute in every ten to one minute in every three. A location needs three GPS samples within 30 metres, and distance is in metres. Coverage was 19.7 of 24 hours for location and 22.3 of 24 for the other streams. Huckins reports 219 consented and 217 retained; Nepal reports 217 recruited and 215 retained.

## Ambiguities that block an exact rebuild, ranked

| rank | ambiguity | why it moves shares or scores | how to close it |
|---|---|---|---|
| 1 | Class cut-points: paper text versus released code. | Feng (Sec. 3.1) and I-HOPE (Table 1) print Normal 0-3, Mild 4-6, Moderate 7-9, Severe 10-12. Feng's code, I-HOPE's code and the Xuan et al. code all label 0-2, 3-5, 6-8, 9-12. The two rules move every PHQ-4 score of 3, 6 and 9 into a different class, so they change all four class shares and every score. | Stage 0 may settle it with marginal counts only: on a rebuilt sample, which rule gives 62.46% Normal (full) and 55.23% Normal (last 20%)? |
| 2 | What a Gala 'record' is. | The paper keeps people with at least 160 records and windows consecutive records, but never defines a record or says what happens when a week has several answers. The definition decides which 121 people are kept, how many samples each has and what 'next' means. The other Gala ambiguities are ranked in `docs/benchmarks/gala_amendment_inputs.md`. | Count people with at least 160 records under each candidate definition and compare with 121 and with the printed class shares. |
| 3 | What a Feng sample is, and how many a person contributes. | The script that builds the sample file is not released. Code keys samples by (uid, eval_day); the paper gives 24,778 samples, min 61 and max 432 per person and a printed average of 206, while 24,778 / 215 = 115.2. A maximum of 432 cannot come from one label per week. How several answers in one week are handled is not stated. | Stage 0 can count PHQ-4 responses per person and per week and compare with 24,778 / 61 / 432. |
| 4 | Inclusion filters for Feng. | None are stated, yet every one of 215 users has at least 61 samples. A 14-day sensing requirement, a minimum-sample rule or a missing-data rule could each change who is kept. | Compare user and sample counts under candidate rules with Table 1. |
| 5 | Split mechanics. | The 70/10/20 split is per user and chronological, but the rounding rule is not given and the split column is pre-computed. The derived test set is 5,171 samples (20.87%), not 20.00%, which a per-user rounding rule would produce. | Target for the rebuild: N_test = 5,171 with class counts 2,856 / 1,639 / 438 / 238. |
| 6 | Which configuration each Table 2 row uses. | Table 2 mixes each model's best feature form, loss and personalization. Only the DL loss choice can be traced (Table 5). This matters for re-running models, not for no-sensor baselines. | For Module A, compare against the with-ID and implied without-ID columns separately. |
| 7 | Missing-day and missing-value handling. | Not stated in Feng. DL code pads short windows; the I-HOPE lineage fills missing features with 0, drops rows with unlock time above 1,000 minutes and drops users whose PHQ-4 never varies. | Affects sensing models and, through user exclusion, possibly the sample. |
| 8 | Decision Tree row and Table 3 accuracy cells. | Decision Tree cannot be reconciled between Tables 2 and 4. Five Table 3 rows print accuracy 0.0000 where their recalls imply 0.31 to 0.60. | Do not use the Decision Tree without-ID figures; recompute Table 3 accuracies from recalls if needed. |
| 9 | Paper version. | The 4-page UMAP 2026 version was not read; its numbers may differ from arXiv v2. | Low priority. |

## Rebuild targets for Module A

A rebuilt Feng sample should reproduce, before any score is compared: 215 users; 24,778 samples; class counts 15,477 / 6,524 / 1,795 / 982; minimum 61 and maximum 432 samples per user; a last-20% split of 5,171 samples with class counts 2,856 / 1,639 / 438 / 238. All of these are counts and marginal shares.

For the I-HOPE lineage (Gala states the same rule, at least 160 records, and the same 121 people, but does not define a record): the I-HOPE paper reports 35,289 data points without missing values for 217 people, class counts 21,989 / 9,534 / 2,512 / 1,254, and 121 people with at least 160 data points. The released notebooks build a data point by inner-joining daily sensing rows to PHQ-4 answers on person and day; they also drop rows with unlock time above 1,000 minutes and people whose PHQ-4 or unlock values never vary. Whether these steps yield exactly 35,289 is untested.

## Third-party repository files that must not be downloaded into the project

Some repositories used here ship participant-level content. Only code was read for this document. None of the files below belongs in the project folder or in the artifact store.

| repository | file | what it carries | status |
|---|---|---|---|
| github.com/roycmeghna/I-HOPE | `DataPrep/Ihope_dataprep.ipynb` | **Stored cell outputs with participant-level rows** (uid/day previews, per-uid counts): 17 of 42 code cells have stored output, 11 mention uid, 5 are rendered tables | confirmed; do not download |
| github.com/roycmeghna/I-HOPE | `Prediction/Code/ihope_pred_kfold copy.ipynb` | not inspected; treat as carrying participant-level outputs | unknown; do not download |
| github.com/roycmeghna/I-HOPE | `Prediction/Data/df2.csv`, `DF_Scores_Imp.csv`, `CHASE_Labeled.csv` | derived data files; the code builds `df2` with a uid column | do not download |
| github.com/bill-wei-xuan/Unlocking-MentalHealth | `notebooks/DigitalWellbeing.ipynb` | code only: 0 of 89 code cells have stored output (checked 22 Nov 2026; a later commit could differ) | no participant rows found; still not needed in the project |
| github.com/bill-wei-xuan/Unlocking-MentalHealth | `Data/general_ema.csv`, `steps.csv`, `covid_ema.csv`, `demographics.csv` | copies of participant-level dataset files | do not download |
| github.com/KaiDF/Study_MentalHealth_Forecasting | Google Drive file linked from `README.md` | processed participant-level samples with the split column | not downloaded; the user's decision |
| github.com/KaiDF/Study_MentalHealth_Forecasting | repository itself | Python source and Markdown only; no notebooks, no data files | safe to read |

## Not done

- Gala 2026: reference pages (10-12) searched by keyword only; no Gala model was re-run.
- Feng UMAP 2026 short version: not read.
- Feng's processed data file (Google Drive) and the data files in the I-HOPE and Xuan repositories: not downloaded.
- Notebook outputs in the I-HOPE and Xuan repositories: not read (code cells only).
- No model was re-run and no dataset file was opened.
