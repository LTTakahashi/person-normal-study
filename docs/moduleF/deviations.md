# Module F (Q6): deviations from the pre-registration and from the task

Pre-registration https://osf.io/r346m (2026-11-22 21:32 UTC). Code frozen 2026-11-22T22:43:07Z
(`src/pnstudy/module_f.py`, SHA-256 `0d8ede6e0538f6a395f1b37dc7ad7c30b6229cdd00e4e5ead7fc5f03cdcb7485`); single real run
2026-11-22T22:43:41Z to 22:44:43Z. Every item below was decided before that run unless marked "after the run". No
choice was changed after an outcome was seen, and the real data were not re-run.

| # | What | Registered / asked | Done | Magnitude and reason |
|---|---|---|---|---|
| 1 | Thinning phase | Open | All k offsets run and averaged (methods F2) | Fixed before the run, as the task asked |
| 2 | Choosing the better A5 model "on the fitting part" | A5: chosen on earlier weeks | Inner split of the fitting part (first 2/3 / last 1/3 of each person's fitting weeks); chosen model refitted on the whole fitting part and used with its inner-select cut-point (F14) | Choice and cut-point come from out-of-sample predictions; the refit gives sensing all fitting data |
| 3 | Probability output of the A5 models | `sensing_models.predict` returns classes only | `module_f._proba` reads `predict_proba` from the fitted estimator, with the same input handling (it calls the private `sensing_models._lr_matrix`) | Balanced accuracy needs a cut-point other than 0.5 (about 37% positive). No library file edited (R6) |
| 4 | Shared calendar (B14) | Listed in the task's analysis-set paragraph; not in the Module F text of section 6 | Main run without B14; one run with B14 labelled EXPLORATORY | Section 6 and A5 define the inputs as person-baseline deviations |
| 5 | Robustness runs | Section 8 | Completers (B5), each cohort, pre-remote weeks, distance weekly median (B13), at k = 1, 4, 13 only. Rank/ordinal, leavers/stayers and B7 cut-points not run | The verdict uses k = 1, 4, 13. The runs left out do not apply to a binary label scored by balanced accuracy |
| 6 | Pre-remote run | "Gaps that end before March 2020" | Only `period == pre_remote` weeks (boundary week included, B9), re-split 60/40 within them, scored targets of rank >= 26 | Same reading as Module B deviation 3. 178 people fitted; those with fewer than 27 pre-remote answered weeks have no scored week |
| 7 | Intervals | B17 | Person bootstrap of scored confusion counts with lam, cut-points and models held fixed | Refitting 54 schedules x 2,000 draws was not run; the intervals leave out refitting variance |
| 8 | Prompts per year | "against prompts per year" | Realised retained answers per person-year (38.7 at k = 1), 52/k beside it | Answered weeks are thinned (registration wording), so weekly asking means about 74% of calendar weeks |
| 9 | Verdict when neither rule is met | Section 7 lists held / failed / undetermined | Undetermined (F18). A wholly negative loss(13) would also leave recovery undefined | Follows Module B's convention; fixed before the run |
| 10 | Rounding at a range edge (after the run, reporting only) | Closed ranges | loss(4) = 0.03013 is reported as missing 0.02-0.03; the verdict table prints 0.030 at three decimals | F18 fixed unrounded comparison before the run. The miss is 0.00013, far inside the interval (0.022 to 0.039). Reported as is |
| 11 | Library files | R6 | No other library file edited. No library bug found | - |
| 12 | Extra outputs | Task output list | `fit_details.csv` (pooled lam, cut-points and model chosen per run, k and offset), `sim_budget_check.csv`, `sim_sensing_check.csv` | Aggregate or simulated only |
