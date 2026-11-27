# Provenance and reproduction record

This document records how the files in this repository relate to the registration and to the single real-data run of each module. It also reports what happened when every module was re-run from this repository. All checks below can be repeated. `python scripts/verify_registration.py` runs sections 1–3 without the data, and CI runs it on every push. `make reproduce` repeats section 4 when the Kaggle archive is present.

## 1. Timeline (UTC)

| Time | Event | Record |
|---|---|---|
| 2026-11-21 | Study plan written (not in this repository; the registration supersedes it, and section 8 of the registration lists every change from the plan) | — |
| before 2026-11-22 21:32 | Stage 0: only structure computed on the real data (counts, dates, coverage, answer distributions); library built and tested on simulated data | [stage0/](stage0/stage0_verification.md), [methods/](methods/methods_code.md) |
| 2026-11-22 18:32 | Registration text hashed | [prereg/preregistration_sha256.txt](../prereg/preregistration_sha256.txt) |
| 2026-11-22 21:32:14 | Registration public on OSF: [osf.io/r346m](https://osf.io/r346m) | OSF |
| 2026-11-22 21:53 | Amendment 1 (Gala task) written and hashed; no Gala sample built | [prereg/amendments.md](../prereg/amendments.md) |
| 2026-11-22 21:54:43 | Module A frozen; one real run at 21:55 | [moduleA/methods.md](moduleA/methods.md) |
| 2026-11-22 21:55:50 | Module B frozen; one real run | [moduleB/methods.md](moduleB/methods.md) |
| 2026-11-22 22:43:07 | Module F frozen; real run 22:43:41 | [moduleF/deviations.md](moduleF/deviations.md) |
| 2026-11-22 22:43:52 | Module E real run (an accidental first execution of identical code at 22:43:08 was deleted unread) | [moduleE/deviations.md](moduleE/deviations.md) |
| 2026-11-22 22:46:02 | Module C frozen; one real run 22:46:19 | [moduleC/methods.md](moduleC/methods.md) |
| 2026-11-22 23:15:05 | Module D frozen; one real run 23:15:12 | [moduleD/methods.md](moduleD/methods.md) |
| 2026-11-26 18:31:45 | Amendment 1 public on OSF: [osf.io/92kws](https://osf.io/92kws) | OSF |
| 2026-11-26 18:39:40 | Gala task frozen; one real run 18:39:54 | [results/moduleA/gala/q1_gala_verdict.md](../results/moduleA/gala/q1_gala_verdict.md) |
| 2026-11-26 | Repository assembled; every module re-run from it (section 4) | this document |

The git history of this repository starts on 2026-11-26. It was built from the analysis folder at that date, and its commit dates are the dates the commits were made, not back-dated. The record of *when* each step happened is the timestamps above. Each has a source: OSF (for the registrations) or a file hash fixed at freeze time.

## 2. Registered files

| File | SHA-256 | Registered |
|---|---|---|
| `prereg/preregistration.md` | `787410d6b4eede94a97257cc15fbe4d348668f9edefcac9b67a34ed719e8c5bd` | OSF r346m |
| `prereg/amendment_01_gala.md` | `1004f21f1b776bb6c8fc8c0f9e39ec6e3f70cfa87ab61cfed247c4c32b19651e` | OSF 92kws |
| `prereg/open_definitions_for_signoff.md` | `e3eed6139b59ce4c188119852daf86a7219e1550b2daa42804208149feb1fddc` | attached to r346m |
| `prereg/amendments.md` | `91b267af84a441662819193fcf4d181f0d7ae10976a8a734a5835eb4f9c2fd7d` | attached to 92kws |

These files are byte-identical to the registered copies. They are kept that way, so links inside them that point into the analysis workspace (`{{artifact:<id>}}`) are left as registered. [prereg/README.md](../prereg/README.md) maps each such link to its path in this repository.

The data the analysis ran on is fixed by the hashes in [data/SHA256SUMS](../data/SHA256SUMS): the Kaggle archive and the three tables built from it. A rebuild from the archive reproduced all three tables byte for byte on 2026-11-26.

## 3. Code

**Registered library.** Section 9 of the registration lists 24 files (library modules and their tests) with their hashes. The listing itself hashes to the registered `60ee6278…`. All 24 files in this repository match.

**Module freezes.** Every module was frozen before its single real run. The freeze hash was written into its methods document or verdict file at that time. All files match their freeze hashes with one exception:

- `src/pnstudy/module_b.py`: the run version is `972bfad2…`, the current version `27f3af4a…`. After the run, a review found that three output labels had "2,000 draws" written into the text. The labels would therefore have been wrong in any run with a different number of draws. The change takes the label from the draw counts actually used and records them in the output. No computation changed, and the registered run used 2,000 draws, so its saved labels are correct. A test for the labels was added to `tests/test_module_b.py`. The git history holds the run version and the change as two separate commits.

**Runners.** The registered runs were driven by short scripts that called the frozen module functions. The Module E driver was kept and is in [scripts/provenance/run_module_e_real.py](../scripts/provenance/run_module_e_real.py). The others were not kept. [scripts/](../scripts/) holds portable runners that make the same calls (`run_module_a.py`, `run_module_b.py`, `run_module_e.py`). Modules C, D and F and the Gala task are run through their own command-line entry points (`python -m pnstudy.module_c` and so on; see the [Makefile](../Makefile)). Three runners also repeat presentation steps that the original drivers applied after computing:

- `run_module_a.py` rebuilds the verdict and comparison rows in `label_exam.csv` and the registered-match rows in `sample_match.csv`. It takes them from the values `module_a.run_all` computes.
- `run_module_b.py` removes a leading "; " from the `note` text in `robustness.csv`.
- `run_module_e.py` merges run-log count cells below 10 (rule R2), as was done to the saved log.

## 4. Reproduction from this repository (2026-11-26)

Every module was re-run from the files in this repository on the rebuilt tables, in a clean directory, with the pinned environment. Each output was compared with the saved result.

**Identical bytes.**

| Module | Files |
|---|---|
| A, Feng task | `label_exam.csv`, `sample_match.csv`, `id_gain_ratio.csv` |
| A, Gala task | `label_exam_gala.csv`, `sample_match.csv`, `record_definition_counts.csv`, `split_spread.csv` |
| B | `anchors.csv`, `memory_weights.csv`, `nested_tests.csv`, `retest_by_gap.csv`, `same_week_ceiling.csv`, `statespace_fit.csv`, `robustness.csv` (with the runner's note clean-up) |
| C | `anchors_features.csv`, `jumps.csv`, `one_year_vs_phq4.csv`, `retest_by_gap_features.csv`, `self_similarity.csv`, `shelf_life_features.png` |
| D | `three_level.csv`, `variance_shares.csv`, `robustness.csv`, `derived_quantities.csv`, `q4_verdict.md`, `simulation_recovery_estimates.csv`, `simulation_recovery_verdicts.csv`, `simulation_recovery_coverage.csv` |
| E | `alarm_vs_rise.csv`, `alarm_floor_sim.csv`, `slopes_by_period.csv`, `slopes_switches.csv`, `slope_differences.csv` |
| F | `label_budget.csv`, `fit_details.csv`, `recovery.csv`, `sim_budget_check.csv` |
| Simulation | `pdf_table_check.csv`, `recovery_summary.csv`, `recovery_confusion.csv` |

**Same content, different bytes.**

| File | Difference |
|---|---|
| `moduleC/q3_verdict.md`, `moduleE/q5_verdict.md`, `moduleF/q6_verdict.md`, `moduleD/run_info.csv`, `moduleE/run_log.md` | Run timestamps and peak memory only. The saved `run_log.md` also records the accidental first execution. |
| `simulation/recovery_replicates.csv` | Wall-clock `seconds` per replicate only; the other 68 columns of all 800 replicates are identical. |
| `moduleB/q2_verdict.md` | The saved file has an added section, "Notes (written after the run, from the saved tables)". The generated part is identical. |
| `moduleB/shelf_life.png`, `moduleE/context_shifts.png` | Same data and layout. The saved figures were drawn with the project's figure style (font sizes, axis lines), so the bytes differ. |

**Not regenerated by any script.** These files were written during the analysis from the tables above, and the code that drew them was not kept. Their numbers can be checked against the committed tables they were drawn from.

| File | Drawn from |
|---|---|
| `moduleA/q1_verdict.md`, `moduleA/label_exam.png` | `label_exam.csv`, `sample_match.csv`, `id_gain_ratio.csv` |
| `moduleA/gala/q1_gala_verdict.md`, `moduleA/gala/label_exam_gala.png` | `label_exam_gala.csv`, `sample_match.csv`, `split_spread.csv` |
| `moduleD/three_scale_map.png` | `three_level.csv` ([moduleD/deviations.md](moduleD/deviations.md), item 9) |
| `moduleF/label_budget.png` | `label_budget.csv` |
| `moduleF/sim_sensing_check.csv` | a simulated-data check run with `module_f` functions ([moduleF/methods.md](moduleF/methods.md)) |
| `simulation/four_worlds_retest.png`, `simulation/four_worlds_retest_points.csv` | one simulated study per world ([methods/methods_code.md](methods/methods_code.md)) |
| `results/report.md`, `results/prediction_scorecard.csv` | compiled from the module outputs |

Two output files of the Gala entry point are new in the re-run and were not part of the saved results: `run_meta.csv` and `structural_choice.txt`.

No reproduced number differs from a saved number.

**Environment.** The comparison above was run in the conda environment of [environment.yml](../environment.yml), the environment of the registered runs. It was then repeated from a clean export of this repository: a fresh virtual environment built from [requirements.txt](../requirements.txt) (pip wheels), then `make reproduce`. All checksums passed, every verdict was the same, and 226 tests passed. In that run, Module B's `anchors.csv`, `memory_weights.csv`, `nested_tests.csv`, `statespace_fit.csv` and `robustness.csv` differ from the saved tables after the sixth significant digit (largest relative difference 6 × 10⁻⁶). The cause is the different linear-algebra build in the pip wheels, which changes the optimizer's last steps. `moduleC/shelf_life_features.png` is pixel-identical but encoded differently. For byte-identical results, use the conda environment.

## 5. Records written during the analysis

The documents under `docs/module*/` and `docs/benchmarks/` are the analysis records, kept as written at the time.

**Use of AI.** The work was split as follows.

- **The author** set the research question and the study plan, wrote and posted the pre-registration and its amendments on OSF, made or approved every analysis decision and every operational choice the registration left open, and reviewed the results before publication.
- **An AI-assisted scientific computing environment** wrote the analysis code (the `pnstudy` package, the module and benchmark runners, and the tests), ran the analyses, and drafted the analysis records and this repository's documentation. One coordinating session handled data checks, registration support and synthesis. Separate sessions each built and ran one module or benchmark.

The author is responsible for all content. Some records use the working vocabulary of that environment:

- **"the lead"** is the coordinating session.
- **"artifact store"** and **"workspace"** are the analysis software's local file store, on the analyst's machine.
- **"safety screen"** is the command filter of that environment (see [moduleE/deviations.md](moduleE/deviations.md), item 1).

Every analysis decision, and every operational choice the registration left open, is recorded in those documents.

## 6. Participant data

No participant-level data is in this repository or its history. This was checked before publication: every file and every commit was scanned for participant IDs from the dataset, per-person rows and table cells below 10 people. Module C writes blank statistics for the 232 rows where fewer than 10 people contribute.

## 7. Amendment 2: exploratory analyses (27 Nov 2026)

Amendment 2 ([osf.io/rf97d](https://osf.io/rf97d)) was written after every registered result had been read. Its seven analyses are exploratory by its own text, and none changes a registered verdict.

| Time (UTC) | Event | Record |
|---|---|---|
| 2026-11-27 00:31 | Amendment 2 written; SHA-256 `2431c8cd…` | [prereg/amendment_02_exploratory.md](../prereg/amendment_02_exploratory.md) |
| 2026-11-27 00:54:32 | Amendment 2 public on OSF; the registered file matches the hash | OSF, [prereg/README.md](../prereg/README.md) |
| 2026-11-27 about 01:05 | The data file distributed with Feng et al. checked against the paper, counts only (section 3 of [exploratory/feng/methods.md](exploratory/feng/methods.md)) | no score computed |
| 2026-11-27 01:39:04 | N4 and N5 code frozen (`explore_expiry.py` `81082340…`) | [exploratory/expiry/methods.md](exploratory/expiry/methods.md) |
| 2026-11-27 01:46:17 | N6 code frozen (`explore_crossover.py` `66e2c3ac…`) | [exploratory/crossover/methods.md](exploratory/crossover/methods.md) |
| 2026-11-27 04:23:04 | N7 code frozen (`explore_feng.py` `5b3bd95b…`, `run_n7.py` `4f755064…`, `run_released.py` `31f86322…`) | [exploratory/feng/methods.md](exploratory/feng/methods.md) |
| 2026-11-27 04:24:35 | N7 real run started: the released code on the three versions of the file, 13 configurations | `run_info.csv` in [results/exploratory/N7_feng](../results/exploratory/N7_feng/) |
| 2026-11-27 04:25:38 to 04:25:55 | N4 and N5: one real run | [results/exploratory/N4_expiry/run_info.csv](../results/exploratory/N4_expiry/run_info.csv) |
| 2026-11-27 04:30:07 to 04:30:31 | N6: one real run | [results/exploratory/N6_crossover/run_info.csv](../results/exploratory/N6_crossover/run_info.csv) |
| 2026-11-27 04:40:07 | Post hoc follow-up of N6 (not registered): one run | [results/posthoc/N6_followup](../results/posthoc/N6_followup/followup.md) |
| 2026-11-27 04:50:11 | N1 to N3 code frozen (`explore_ladder.py` `fdd8fa9c…`) | [exploratory/ladder/methods.md](exploratory/ladder/methods.md) |
| 2026-11-27 04:52:22 | Post hoc description of who is in the benchmark samples (not registered): one run | [results/posthoc/benchmark_coverage](../results/posthoc/benchmark_coverage/coverage.md) |
| 2026-11-27 05:22:16 to 05:24:05 | N1 to N3: one real run | [results/exploratory/N1_dates/run_info.csv](../results/exploratory/N1_dates/run_info.csv) |
| 2026-11-27 05:54:57 | N7: the last of the 13 configurations finished | `run_info.csv` in [results/exploratory/N7_feng](../results/exploratory/N7_feng/run_info.csv) |
| 2026-11-27 05:54:58 to 05:56:54 | N7: the one analysis run | [results/exploratory/N7_feng/q7_verdict.md](../results/exploratory/N7_feng/q7_verdict.md) |
| 2026-11-27 06:12 | Clean export of the repository: 324 tests pass on simulated data; `scripts/verify_registration.py` reports 0 failures | [scripts/verify_registration.py](../scripts/verify_registration.py) |

**How the code was built.** Each of N1 to N6 was built by a separate session that worked on simulated data only and never had access to the participant tables. The coordinating session ran each frozen module once on the real tables. N7 and the two post hoc scripts were written by the coordinating session, tested on simulated data, and then run once. `python scripts/verify_registration.py` checks every exploratory module against its freeze hash.

**Deviations declared by the builders** are in each analysis's `deviations.md`. Two bear on the reading of results:

- N3's registered quantity compares a fitted classifier with a cut EWM level. In simulations with no sensor signal it returned "counts against" in 1 of 5 worlds. A contrast that differs only in the six features is reported beside it.
- N6's match "within one week of term" does not remove a calendar effect confined to a single week of term. A sensitivity run with exact matching is reported beside it.

**Participant data.** The released Feng code, the copies of its data file and the per-sample predictions stayed in a private work folder outside the repository. Every committed output of Amendment 2 was scanned for participant IDs, for 8-character prefixes of IDs and for cells resting on fewer than 10 people before it was committed.
