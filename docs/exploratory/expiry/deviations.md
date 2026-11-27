# Exploratory track "expiry" (Amendment 2, N4 and N5): deviations from the amendment and from the task

Amendment 2: https://osf.io/rf97d (2026-11-27T00:54:32Z). Code frozen 2026-11-27T01:39:04Z
(`src/pnstudy/explore_expiry.py`, SHA-256 `81082340cf635944e90acdd2fe7df02cd3c055b08bbd29e7ad3ddefdae0b5c80`).
Every item below was decided on simulated data, before the freeze. The real run had not been made when this file was written.
Readings of text that the amendment leaves open are in `methods.md`; this file lists departures and additions.

| # | What | Amendment or task | Done | Magnitude and reason |
|---|---|---|---|---|
| 1 | N5, predictor (ii): the shared level mu_t | "The one-step forecast of the section 5 model". Section 5 has a shared calendar level mu_t. Module B removed it as a cohort-week mean (D7) | mu_t is replaced by one constant per cohort, the mean of that cohort's fitting-part answers, in the fit and in the forecast (methods N5-3, N5-4) | The level of a scored week cannot be taken from earlier answers. A cohort-week mean would use other people's answers of the target week. On simulated data the constant-level forecast had the higher r in four of four cases, by 0.002 to 0.088 |
| 2 | N5 intervals | B17: person bootstrap | People's (prediction, target) pairs are resampled with the EWM weight, the state-space parameters and the choice of the better predictor held fixed | Asked by the task (memory limit). The intervals leave out refitting variance |
| 3 | N4, interval of the age | "The percentile range of the ages across bootstrap draws" | 2.5th and 97.5th percentile without interpolation; lower bound rounded down to a drawn age, upper bound up | "Beyond 156" has no number, so interpolation is not defined. The interval is at least as wide as an interpolated one |
| 4 | Blank rule | "No published cell rests on fewer than 10 people" | A row is also blank with fewer than 30 pairs | Library default (Module B D22, Module C C8). Stricter than the amendment |
| 5 | N4 rule, unreadable rows | Not stated | Not settled if one of the three rule rows is blank or its curve cannot be read up to gap 29 | A verdict needs the three ages |
| 6 | Bootstrap function | `pnstudy.bootstrap` | `module_c.draw_matrix` (multinomial counts over people) applied to per-person sums; intervals by the `bootstrap.percentile_interval` definition | Same resampling of people, vectorised, as the task's pointer asks. `bootstrap.person_bootstrap` loops over draws and would be slow for 9,984 curve rows |
| 7 | Additions, N4 | Not asked | A PHQ-4 row on Module C's set (within platform); `var_ratio` with its interval; the rule applied to the calendar-kept series | Reported beside. None enters the rule |
| 8 | Additions, N5 | Not asked | A skill R-squared beside r squared; r(iii) minus r of (i) and of (ii) alone; r(ii) - r(i) | Reported beside. None enters the rule |
| 9 | Robustness runs | Not asked | None (no completers, cohort, pre-remote or median-distance run) | The amendment lists none for N4 or N5 |
| 10 | `run_info.csv` | One file | One at `--out`, one copy in each of `N4_expiry/` and `N5_headroom/` | Another track that writes to the same `--out` would replace the root file |
| 11 | Entry point options | `--derived`, `--out`, `--n-boot`, `--simulate` | Also `--sim-seed`, `--sim-people`, `--sim-scenario` (used only with `--simulate`) | Tests and the planted-effect checks need them |
| 12 | Real data | Run once by the lead | Not run in this track. Expected time and memory come from a simulated run of the same size | Task rule 1 |
| 13 | Library files | No edit of registered or frozen files | None edited. Two files added: `src/pnstudy/explore_expiry.py`, `tests/test_explore_expiry.py`. No package installed | - |
