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

The documents under `docs/module*/` and `docs/benchmarks/` are the analysis records, kept as written at the time. The analysis was done with an AI-assisted scientific computing environment. One coordinating session handled data checks, registration and synthesis, and separate sessions each built and ran one module or benchmark. Some records use that working vocabulary:

- **"the lead"** is the coordinating session.
- **"artifact store"** and **"workspace"** are the analysis software's local file store, on the analyst's machine.
- **"safety screen"** is the command filter of that environment (see [moduleE/deviations.md](moduleE/deviations.md), item 1).

Every analysis decision, and every operational choice the registration left open, is recorded in those documents and was approved by the author.

## 6. Participant data

No participant-level data is in this repository or its history. This was checked before publication: every file and every commit was scanned for participant IDs from the dataset, per-person rows and table cells below 10 people. Module C writes blank statistics for the 232 rows where fewer than 10 people contribute.
