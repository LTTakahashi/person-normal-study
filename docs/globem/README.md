# Running Modules A and B on GLOBEM (Module G, replication)

GLOBEM's PhysioNet data use agreement forbids sharing access with online tools, so this run is done by you, on your own machine, with the GLOBEM files never leaving it.
The code reads the files, computes, and writes **aggregate tables only**. None of its output contains a participant ID or a row per person, so the outputs can be shared.

## What it computes

1. **Module B (Q2 on a second dataset).** The PHQ-4 retest correlation by gap in weeks, from each person's first answer of each ISO week (rule B2).
   - Gaps of 1 to 9 weeks within each 10-week study.
   - Year-over-year bins of 48-56, 100-108 and 150-160 weeks, which only returning participants can fill.
   - Each gap gets a 2,000-draw bootstrap that resamples people.
   - Then the stable + slow + fast + error state-space model (section 5 of the registration), with each dataset's week mean removed.
   - It also counts returning participants. Those counts decide whether the year-over-year bins are informative.
2. **Module A (Q1 on a second dataset).** The no-sensor predictors (last answer, weighted mean of past answers, everyone else's previous-week mean, ID-only, majority class), scored two ways:
   - on GLOBEM's weekly depression label (`dep_weekly.csv`, column `dep`);
   - on the PHQ-4 total in four classes (0-2 / 3-5 / 6-8 / 9-12, as in the College Experience run).
   - The split is per person and chronological: the first 70% of a person's answered weeks train, the next 10% validate, the last 20% test. For a returning participant, the test weeks therefore fall in a later year.
   - Scores are accuracy, balanced accuracy and macro-F1, with person-bootstrap intervals.

What it does **not** do: re-run GLOBEM's published sensing models, or reproduce its evaluation protocols (single-dataset within-user, leave-one-dataset-out and so on). To compare with the published GLOBEM numbers, copy the balanced accuracies from Xu et al. (2022) for the protocol that matches the chronological split. Our run does not reproduce those numbers and must not be read as doing so.

## How to run

The code is the `pnstudy` package in this project (`src/pnstudy`); the GLOBEM part is `src/pnstudy/globem.py`.
It needs Python 3.11 with numpy, pandas, scipy, statsmodels and scikit-learn.

```bash
cd person-normal-study
# 1. dry run on simulated GLOBEM-shaped data (no real data involved), about 5 s
PYTHONPATH=src python -m pnstudy.globem --simulate --out /tmp/globem_dry --n-boot 200
# 2. tests (simulated data only)
PYTHONPATH=src python -m pytest tests/test_globem.py -q -p no:cacheprovider
# 3. the real run: point --root at GLOBEM's data_raw folder holding INS-W_1 ... INS-W_4
PYTHONPATH=src python -m pnstudy.globem --root /path/to/GLOBEM/data_raw --out results/moduleG
```

Expected input layout, from GLOBEM's `data_raw/README.md`:

```
data_raw/INS-W_1/SurveyData/ema.csv          pid, date, ... PHQ-4 columns ...
data_raw/INS-W_1/SurveyData/dep_weekly.csv   pid, date, dep
... INS-W_2, INS-W_3, INS-W_4 alike
```

**PHQ-4 columns.** GLOBEM's code names `phq4_anxiety_EMA` among the EMA columns, but its documentation does not give the full PHQ-4 column set. The script detects, in order:

1. a total column (`phq4_EMA`, `phq4`, `phq4_total`);
2. one anxiety and one depression subscale column (`phq4_anxiety_EMA` and `phq4_depression_EMA`);
3. the four items.

If none matches, the run stops and lists every column containing "phq". Then pass the right ones with `--phq4-cols colA,colB`. `globem_run_info.json` records which columns were used, per dataset.

**Returning participants.** The person key is GLOBEM's `pid` as given. `globem_counts.csv` reports how many pids appear in two or more datasets.
If GLOBEM gives a returning person a different pid each year, that count will be 0 and the year-over-year bins will be empty. In that case the mapping in GLOBEM's `data/additional_user_setup/overlapping_pids.json` would be needed; the script does not read it.

## Outputs (in `--out`)

| File | Content |
|---|---|
| `globem_counts.csv` | people, answered weeks, people per dataset, returning people |
| `globem_retest_by_gap.csv` | retest by gap with 95% intervals, pairs and people; anchors labelled |
| `globem_retest_by_dataset.csv` | one-week and four-week retest within each dataset |
| `globem_statespace_fit.csv`, `globem_nested_tests.csv` | variance shares, half-life, likelihood-ratio tests |
| `globem_label_exam.csv` | no-sensor predictors on `dep_weekly` and on PHQ-4 classes |
| `globem_run_info.json` | PHQ-4 columns used, draw count, seed |

Rows resting on fewer than 10 people are dropped. The writer refuses any table with a `pid` or `uid` column.

## Status

- **Tested on simulated data only:** 10 tests pass, and a full dry run takes 4 s. It has never been run on GLOBEM data.
- **Not pre-registered.** The plan names GLOBEM as the replication, but the predictions registered at osf.io/r346m are about the College Experience Study. A GLOBEM run should get its own short registration, or an amendment, before the real run, stating which predictions it tests.

## Targets from Amendment 2 for a GLOBEM registration

The exploratory results of Amendment 2 ([results/exploratory](../../results/exploratory/README.md)) give predictions that GLOBEM can test. GLOBEM's studies run about ten weeks a year, so only short-gap versions are testable. The code above does not compute these yet. A GLOBEM registration should state them before any GLOBEM score is seen.

| Prediction from the College Experience Study | Value there | Testable in GLOBEM? |
|---|---|---|
| With a 1-week baseline, the place features (locations visited, distance) expire within six weeks, and the PHQ-4 baseline does not expire within the study (N4) | locations 4 weeks [3, 5]; distance 5 [3, 6]; PHQ-4 > 156 [25, > 156] | Yes, within each 10-week study |
| Replacing the sensing features with date fields changes the accuracy of a model that also has the past answers by less than +0.02 (N1) | −0.008 [−0.020, +0.003] | Yes |
| On weeks whose class differs from the last answer, a model with features beats the same model without them by less than +0.03 (N3, the contrast isolating the features) | +0.001 [−0.012, +0.014] | Yes |
| Past answers come within 0.10 in r of a second answer in the same week (N5) | 0.038 [0.011, 0.067] | Only if two answers fall in one week |
| Within a person, sensor alarms are not more common in weeks of a sharp PHQ-4 rise, except concurrent sleep disruption (N6) | sleep, same week, odds ratio 1.54 [1.20, 1.96] | Only for returning participants, who supply matched weeks in other years; probably too few events |
| The benchmark sample is the high-compliance part of the cohort (post hoc) | Feng's 120 users are 120 of Gala's 121 | Yes: compare who meets each published sample rule |
