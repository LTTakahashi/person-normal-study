# Module D (Q4) — deviations and departures

Registration: https://osf.io/r346m. Code frozen 2026-11-22T23:15:05Z (`src/pnstudy/module_d.py` SHA-256
`2154f7a903d7cdc79b422d693d5d70f61265ed6d6c8e61582dee68132e68c4c6`; `tests/test_module_d.py`
`71e254d56063118306ac6f3c27b872c180b005baff30543859f74dc0271ff660`). Single real run 2026-11-22 23:15:10 to 23:21:42 UTC.
No setting was changed after the real run, and the run was not repeated.

| # | Item | Registered or task wording | What was done | Reason |
|---|---|---|---|---|
| 1 | Operational details left open | Section 6 gives no detail on pools, matching, ties or ranks | Decisions D1-D11 (methods.md), fixed and tested on simulated data before the run | R1 |
| 2 | Late-starter sensitivity run (B6) | "Two late starters are flagged and dropped in a sensitivity run" | Not repeated: 0 late starters in the main set (structural count from the run), so the run equals the main run | Same finding as Module B D19 |
| 3 | Ordinal model for the floor (section 8) | "Rank correlations and an ordinal model for the floor" | Rank (Spearman-type) decomposition only (D7); no three-level ordinal model | The registration specifies no ordinal three-level model; inventing one would be an unregistered analysis |
| 4 | Other section 8 runs | Gaps before March 2020; leavers against stayers; B7 cut-points | Not run | These concern retest curves (Modules B, C) or the classes of Module A, not the three-level split |
| 5 | Distance weekly median (B13) | Registered in section 8; not in the task's list | Run for distance only (registered robustness) | Section 8 lists it, and distance is one of the six features |
| 6 | Bootstrap engine | `decompose.three_level` | Point estimates and draws come from `module_d.fast_three_level`, which a test shows equals `decompose.three_level` to 1e-10 | Runtime: about 150,000 decompositions |
| 7 | Shared-calendar noise in intervals | B17 (resample people) | The B14 calendar is computed once and held fixed across draws, so the intervals leave out the noise of estimating the calendar (D4) | Leave-one-out means of a resample with duplicated people are ill-defined |
| 8 | B14 minimum | 20 others | `remove_shared_calendar(..., min_others=20)` passed explicitly | The library default is 5. This is not a bug, but a caller who relies on the default departs from B14 |
| 9 | Figure code | — | `three_scale_map.png` drawn in an interactive kernel from the aggregate `three_level.csv` only (figure-style helpers are not importable from scripts). It is not part of `module_d.py` | Presentation only; no analysis choice |
| 10 | Extra aggregate outputs | Five files named in the task | Also `derived_quantities.csv` (intervals for the verdict quantities), `run_info.csv` (structural counts, times, hash), `simulation_recovery_*.csv` (simulation only) | Transparency |
| 11 | Pre-freeze full test suite | Test before freezing | Module tests 17/17 passed before freezing. The full suite was stopped at a 1,700 s limit under CPU contention from parallel tracks, with 111 passed and 0 failed. After the real run a full-suite run against the folder's src was started. At the lead's request it was stopped with 51 passed and 0 failed, because three tracks were running the suite at once. The full suite is left to the lead. test_module_d.py run alone against the folder copy: 17 passed, 0 failed | Shared machine |
| 12 | Borderline range check | "under 0.05" | Sleep duration week-level corrected r = -0.0498 counts as a hit (decided on the point estimate, D8); its 95% interval is [-0.068, -0.032] | Reported as is; it does not change the verdict |

Labelled exploratory: none. Every number in `results/moduleD/` comes from the registered Module D analysis or a registered section 8 robustness run.
The exceptions are the simulation files, which contain no real data.
