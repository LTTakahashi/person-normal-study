# Data

## Source

The College Experience Study dataset: smartphone sensing and weekly surveys from Dartmouth undergraduates in two cohorts, September 2017 to June 2022.

- Paper: Nepal, S., Liu, W., Pillai, A., Wang, W., Vojdanovski, V., Huckins, J. F., Rogers, C., Meyer, M. L., & Campbell, A. T. (2024). Capturing the College Experience: A Four-Year Mobile Sensing Study of Mental Health, Resilience and Behavior of College Students during the Pandemic. *Proc. ACM IMWUT*, 8(1). https://doi.org/10.1145/3643501
- Download: https://www.kaggle.com/datasets/subigyanepal/college-experience-dataset

**The data are not included in this repository.** Download the archive from Kaggle yourself, agree to its terms, and place it at the repository root as `archive.zip`.

| File | Bytes | SHA-256 |
|---|---|---|
| `archive.zip` (Kaggle download used for every registered run) | 371,330,278 | `5acb29a6374cdc47f80d9b6c07bf0ef2d6d98562ed88eea004458c8afdcd7805` |

If your download has a different hash, the dataset has changed since this study, and results may differ.

## Terms of use (summary)

This is a summary in our own words; the binding text is on the Kaggle page. Users must:

- use the data only for academic, research or educational purposes;
- make no attempt to re-identify participants, and stop and report if it happens by accident;
- keep the data safe from misuse and report breaches to the dataset provider;
- cite Nepal et al. (2024).

This repository follows those terms. It publishes only code and aggregate results. It contains no participant identifiers and no rows about any one person. Every published table rests on groups of at least 10 people; rows below that threshold show counts only, with the statistics blanked. No outside person-level data were joined to the dataset.

## What the code reads

`src/pnstudy/data/build_person_week.py` streams these members out of the archive:

- `Demographics/`
- `EMA/` (the general and COVID surveys)
- `Sensing/` (the daily and hourly sensing files and step counts)

It reads only 22 of the 651 daily sensing columns. The raw logs in `Raw Sensing/` (calls, SMS, running apps, unlocks) are never read: the build script stops with an error if asked for any of them.

## Analysis tables (built locally, not committed)

`make data` rebuilds them in about 15 s into `data/derived/`. The build is deterministic. These are the hashes recorded in the pre-registration (section 2):

| Table | Rows | SHA-256 |
|---|---|---|
| `person_week.parquet` | 31,818 person-weeks, 220 IDs | `a3f959e6801084da742f463d82119bf423eeba448bb6596f25eb3ec383f7103b` |
| `person_day.parquet` | 216,065 person-days | `56311df8a21a26deb51d4f7142bd05a385a583dc0f57b6cb76a274ddebcdc62a` |
| `phq4_answers.parquet` | 35,348 answers, 218 IDs | `de3900409b579154ce1691cf136ceee032b2907affa8ecbc6ecd5a3c201092a6` |

The runners for Modules B and E refuse to run if the tables do not match these hashes. Column definitions and derivation rules are in [`docs/stage0/table_recipe.md`](../docs/stage0/table_recipe.md) and [`docs/stage0/derivation_rules.md`](../docs/stage0/derivation_rules.md).

## Public reference files (committed)

| File | Content | Sources |
|---|---|---|
| `derived/calendar_terms.csv` | Dartmouth term dates 2017–2022 and the March 2020 and September 2021 events | Dartmouth Registrar pages and five-year calendars, one URL per row |
| `derived/os_releases.csv` | iOS and Android major release dates, September 2017 to June 2022 | Release pages, one URL per row; five Android dates rely on a secondary source, as marked in the file |

## Benchmark file used by analysis N7 (not committed)

Analysis N7 of Amendment 2 runs the code released with Feng et al. (2026) on the processed data file those authors link from their code's README (`healcare_data.zip`, holding `healthcare_data.csv`). That file is derived from the same College Experience Study data. It has one row per participant, evaluation day and day, so it is participant-level.

- It is not in this repository and is not redistributed. Obtain it from the link in the released code's README, under the dataset's terms.
- SHA-256 of the archive used: `9c2fa84d6d90dcfeb0826c4a9b001f83a407473547826dc79972f3badad19ab5`; of `healthcare_data.csv`: `8b1a314adbfa882a2ec66e55c60bbc9fa753d6a5f956d11ba4c61587a55f0093`.
- Only aggregate results of N7 are committed (`results/exploratory/N7_feng/`). The copies of the file with constant features or date fields, and the per-sample predictions, stay in a private work folder outside the repository.
- The released code itself carries no licence and is not copied here. N7 uses it unmodified at commit `6d66e959c24ba9925c2c111c4afa2d44b150ac36` (see `docs/exploratory/feng/methods.md`).
