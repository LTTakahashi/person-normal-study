# Does a personal baseline expire?

**A pre-registered four-year audit of the College Experience Study**

Luiz Takahashi · Washington State University

[![tests](https://github.com/LTTakahashi/person-normal-study/actions/workflows/tests.yml/badge.svg)](https://github.com/LTTakahashi/person-normal-study/actions/workflows/tests.yml)
Pre-registration [osf.io/r346m](https://osf.io/r346m) · Amendment 1 [osf.io/92kws](https://osf.io/92kws) · Code MIT · Text and results CC BY 4.0

## Abstract

Mobile-sensing studies of mental health compare each person with their own baseline ("their normal"). They rarely say how old that baseline is or how long it stays valid. We measured this shelf life in the public College Experience Study (Nepal et al., 2024): four years (2017–2022) of weekly PHQ-4 answers and daily smartphone sensing from Dartmouth students, 220 of whom appear in our analysis table. We tested six predictions registered before any outcome was computed:

1. Q1 asks whether a person's own past answers predict the next PHQ-4 as well as the published sensing models.
2. Q2 asks how fast the PHQ-4 baseline decays.
3. Q3 asks whether six sensing baselines decay faster.
4. Q4 asks whether the sensor–symptom link lives at the person, term or week scale.
5. Q5 asks whether a deviation keeps its meaning across context changes.
6. Q6 asks how many questionnaires sensing can save.

A no-sensor predictor matched or beat the published sensing models on both benchmark tasks (Q1 held). The PHQ-4 baseline kept going stale over three years: the retest correlation fell from 0.776 at one week to 0.346 at three years (Q2). The place and movement baselines went stale faster than the answers. The phone-use baselines did not (Q3). Sensing used between questionnaires did not make up for asking less often; it slightly lowered accuracy (Q6). Four of the six predictions are *undetermined* under the registered rules. Each missed part of its predicted pattern, and none met its "we are wrong" condition. Each verdict is reported as the registered rule returns it.

## Registered predictions and verdicts

| Q | Question | Verdict | Deciding numbers (95% person-bootstrap intervals) | People |
|---|---|---|---|---|
| Q1 | Does the label pass the same exam? | **held** on both tasks | Feng task: best no-sensor 0.7176 [0.6832, 0.7522] vs published 0.6662. Gala task: 0.7641 [0.7372, 0.7909] vs bar 0.757 (held on the point estimate) | 213 / 121 |
| Q2 | How long does the PHQ-4 baseline last? | undetermined | r(term) − r(3 yr) = 0.251 [0.181, 0.325]; anchors 0.776 / 0.597 / 0.507 / 0.346 | 178 |
| Q3 | Do the phone's baselines expire faster? | undetermined | One-year retest minus the PHQ-4's 0.507: locations −0.358, distance −0.285, sedentary −0.158, sleep −0.232, unlock time +0.003, unlocks +0.046 | 166 |
| Q4 | Who, which term, or which week? | undetermined | Term-level links of 0.17–0.20 shrink to 0.01–0.07 once the shared calendar is removed | 178 |
| Q5 | Does a deviation keep its meaning? | held, weak test | Period slopes differ ≥ 2-fold for 5 of 6 features; the alarm and reliable-rise parts do not separate change from no change | 147–178 |
| Q6 | How many questionnaires can sensing save? | undetermined | Loss from asking every 4 weeks 0.0301 [0.0222, 0.0386] (range 0.02–0.03 missed by 0.00013); sensing recovery −0.166 | 178 |

The full scorecard is [results/prediction_scorecard.csv](results/prediction_scorecard.csv). The narrative report, with every figure and its limits, is [results/report.md](results/report.md).

<p align="center">
  <img src="results/moduleB/shelf_life.png" width="49%" alt="PHQ-4 retest correlation by gap in weeks">
  <img src="results/moduleC/shelf_life_features.png" width="49%" alt="Retest correlation by gap for the six sensing features">
</p>

*Left: PHQ-4 retest correlation by gap (Q2). Right: the same curve for the six sensing features (Q3).*

## How the study was run

The order of the steps can be checked against the commit history and the timestamps on OSF.

1. **Structure only (Stage 0).** Before registration, only counts, dates, coverage and answer distributions were computed on the real data ([docs/stage0/](docs/stage0/stage0_verification.md)).
2. **Registration.** The protocol was registered on OSF on 22 Nov 2026 at 21:32 UTC. It includes the six predictions, their decision rules and their "we are wrong" conditions. Its SHA-256 is in [prereg/preregistration_sha256.txt](prereg/preregistration_sha256.txt).
3. **Simulation first.** Each module was built and tested on simulated data with known answers ([docs/methods/methods_code.md](docs/methods/methods_code.md)), then frozen.
4. **One real run per module.** Each frozen module ran once on the real data. Module E ran twice with identical code and seed. The first run's outputs were deleted unread (see [docs/moduleE/deviations.md](docs/moduleE/deviations.md)).
5. **One amendment.** The second benchmark task (Gala et al., 2026) was added by Amendment 1. The amendment was written on 22 Nov and registered at [osf.io/92kws](https://osf.io/92kws) on 26 Nov 2026 at 18:31 UTC. The Gala sample was first built at 18:39 UTC, after the registration.
6. **Every open choice logged.** Each module has its own `methods.md` and `deviations.md` under [docs/](docs/). Every choice the registration left open, and every departure from it, is listed there and in [prereg/amendments.md](prereg/amendments.md).

[docs/provenance.md](docs/provenance.md) records the integrity checks. It shows that the registered files match their registered hashes and that the analysis code matches its freeze hashes. It also gives the result of re-running every module from this repository.

## Reproducing the results

The participant data are not in this repository (see [Data](#data)). Everything else runs without them.

```bash
git clone https://github.com/LTTakahashi/person-normal-study.git
cd person-normal-study
python -m venv .venv && . .venv/bin/activate      # Python 3.11 (or: conda env create -f environment.yml)
make install            # pinned dependencies, then the package itself
make test               # full test suite, simulated data only
make verify-protocol    # SHA-256 of the registered protocol files
make globem-dry         # GLOBEM replication code on simulated data
make simulations       # simulation-only outputs, no participant data
```

With the Kaggle archive downloaded to `archive.zip` at the repository root:

```bash
make data               # rebuild data/derived/*.parquet; hashes must match data/README.md
make reproduce          # data + Modules A, A-Gala, B, C, D, E, F into results/
```

`make reproduce` takes about ten minutes on a 12-core laptop. It stops if the archive or the rebuilt tables differ from the hashes in [data/SHA256SUMS](data/SHA256SUMS), which are the hashes the analysis ran on. [docs/provenance.md](docs/provenance.md) lists the outputs that are regenerated byte-identically, those that differ only in run timestamps, and the few that were run-time documents and are not regenerated.

## Repository map

```
prereg/          registered protocol, Amendment 1, decision log, open definitions, hashes (byte-identical to OSF)
src/pnstudy/     analysis library; one module per registered question (module_a.py ... module_f.py)
  data/          builds the person-day and person-week tables from the Kaggle archive
scripts/         runners for the real-data runs (A, B, E) and for the simulation-only outputs
tests/           test suite on simulated data
results/         aggregate tables, figures and verdicts per module; report.md; prediction_scorecard.csv
  simulation/    simulation-only checks of the methods
docs/            stage0/ data checks · benchmarks/ published targets · methods/ library notes
                 moduleA-F/ methods and deviations · globem/ replication guide · provenance.md
data/            data statement; small public reference tables (calendar) under data/derived/
```

## Data

The College Experience Study is distributed on Kaggle by its authors (Nepal et al., 2024) under their own terms of use. This repository contains **no participant-level data**. That means no answers, no sensing records, no per-person rows and no participant IDs. Every file under `results/` is an aggregate over people. Table cells based on fewer than 10 people are left blank. [data/README.md](data/README.md) gives the archive hash, the files the code reads and the hashes of the derived tables. It also summarises the terms of use and how this repository complies with them.

## Replication on GLOBEM (not run)

[src/pnstudy/globem.py](src/pnstudy/globem.py) repeats Modules A and B on the GLOBEM datasets (Xu et al., 2022). Its [guide](docs/globem/README.md) explains how to run it locally under the PhysioNet data use agreement. The code is tested on simulated data only. **No GLOBEM result exists yet.** Any GLOBEM run should be registered separately before it is done.

## Citation

Please cite this work with [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button), together with the dataset:

> Nepal, S., Liu, W., Pillai, A., Wang, W., Vojdanovski, V., Huckins, J. F., Rogers, C., Meyer, M. L., & Campbell, A. T. (2024). Capturing the College Experience: A Four-Year Mobile Sensing Study of Mental Health, Resilience and Behavior of College Students during the Pandemic. *Proc. ACM IMWUT*, 8(1). https://doi.org/10.1145/3643501

## Licence

Code (`src/`, `scripts/`, `tests/`) is released under the [MIT License](LICENSE). Text, figures and aggregate results (`prereg/`, `docs/`, `results/`) are released under [CC BY 4.0](LICENSE-docs). The data themselves remain under the dataset's own terms.
