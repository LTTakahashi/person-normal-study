# Module F (Q6): methods

Pre-registration https://osf.io/r346m (registered 2026-11-22 21:32 UTC): Q6 (section 3), A5 (4.1), B2-B5, B8, B9,
B12-B14, B17, B20 (4.2), the six features (4.3), Module F (section 6), the Q6 rule (section 7), robustness runs (section 8).
Code: `src/pnstudy/module_f.py`; tests: `tests/test_module_f.py`. All decisions below (F1-F20) were fixed in code and
tested on simulated data before the single real-data run. None was changed after a real-data number was seen.

## Analysis set

178 people with at least 52 answered weeks (`flag_person_ge52_answered_weeks`, B4 main set). Post-commencement weeks
dropped (B20). One answer per ISO week: the first, total recomputed from the items (B2, B3). Label: total >= 3 (B8).

## Decisions fixed before the real run

| # | Detail left open | Decision | Reason |
|---|---|---|---|
| F1 | Thinning unit | One retained answer every k ANSWERED weeks (ranks 0..n-1 of the person's answered weeks), k in 1, 2, 4, 8, 13, 26 | Registration text: "one every 2, 4, 8, 13 and 26 answered weeks" |
| F2 | Thinning phase | Every offset p = 0..k-1 is run (retained ranks p, p+k, ...); balanced accuracy is computed per offset on the identical scored set and AVERAGED over the k offsets | Removes the arbitrary choice of a first prompt; every answered week has the same chance of being retained |
| F3 | Target weeks | Every answered week (retained or not). The prediction uses only retained answers of lower rank, i.e. strictly earlier weeks | Matches the plan's simulated reading (accuracy averaged over the 1..k weeks since the latest answer) and keeps the target set identical across k |
| F4 | Fitting and scored parts | Per person: first floor(0.6 n) answered weeks = fitting part; the rest = scored part (`forward.chronological_split` rounding). A scored target must also have rank >= 26 (= max k), so that every k and offset has an earlier retained answer | Identical scored set for all k, offsets and both methods. In the main set this removes no scored week (n >= 52 implies floor(0.6 n) >= 31) |
| F5 | History before the scored part | Retained answers from the fitting part are used as history for scored targets | Forward-only: they precede the targets |
| F6 | EWM | Level starts at the first retained answer; m <- m + lam (x - m) after each retained answer; no time decay | Registration: "exponentially weighted mean of the retained answers" |
| F7 | EWM weight | lam in 0.05, 0.10, ..., 1.00 (the `forward.choose_lambda` grid), chosen per k and offset by the squared error of the PHQ-4 total over the fitting targets at the horizons the thinned schedule produces | Same principle as Module A (decision 3: error at the forecast horizon) |
| F8 | No-sensing cut-point | Predict 'yes' when the level >= t; t maximises balanced accuracy over the fitting targets (candidates: every observed level and +inf; ties to the lowest t) | The scored metric is balanced accuracy |
| F9 | Sensing inputs | Six feature changes: mean of the valid weeks t-1..t minus mean of the valid weeks a-3..a (a = week of the latest retained answer), each NaN if its window holds no valid week; plus t - a (weeks) and the no-sensing EWM level (same lam) | Registration section 6 and task. Feature order puts the six changes first, as `sensing_models` expects for its missing indicators |
| F10 | Valid feature week (B12) | Sleep, unlock time, unlocks, sedentary: >= 4 sensing days (`flag_week_ge4_sensing_days`). Locations visited: >= 4 days with the feature. Distance: >= 4 days with a value after the B13 cap | B12 |
| F11 | Distance (B13) | Daily values above 40,075 km set to missing, log(1 + metres) per day, weekly mean over valid days (recomputed from `person_day`) | B13 |
| F12 | Shared calendar (B14) | NOT applied in the main run; applied in one run labelled EXPLORATORY | The Module F text (section 6) and A5 define the inputs as person-baseline deviations without B14; B14 is named for Modules C and D |
| F13 | Models | `sensing_models.fit_lr` and `fit_gbt` unchanged (A5 settings, no tuning). Probabilities taken from the fitted estimators with the same input handling as `sensing_models.predict` | A5; R6 (no library edit) |
| F14 | Choosing the better model "on the fitting part" | Per person, the fitting part is split into inner-train (first floor(2/3 nfit) answered weeks) and inner-select (the rest). Both models fitted on inner-train; each gets the probability cut-point maximising balanced accuracy on inner-select; the model with the higher inner-select balanced accuracy is chosen (ties: LR). The chosen model is refitted on the whole fitting part and scored with its inner-select cut-point | A5: "chosen on earlier weeks". Selection and cut-point come from out-of-sample predictions; the refit gives sensing all fitting data (the conservative side against our own prediction) |
| F15 | Score | Balanced accuracy pooled over all scored target weeks of all people, per offset, then averaged over offsets | Registration: balanced accuracy against prompts per year |
| F16 | Intervals | 2,000-draw person bootstrap (seed 20261122) of the per-person confusion counts with fitted models held fixed; ONE weight matrix per run, so loss(4), loss(13), gains and recovery are joint draws; percentile intervals | B17; people resampled, never weeks |
| F17 | Prompts per year | Retained answers per 52 weeks of each person's follow-up (first to last answered week), averaged over people and offsets; 52/k reported beside it | Answered weeks, not calendar weeks, are thinned (F1), so the realised rate is below 52/k |
| F18 | Verdict order | (1) loss(13) interval includes zero or lies wholly below zero -> recovery undefined -> undetermined; (2) recovery(13) > 0.5 -> failed; (3) loss(4) in [0.02, 0.03] and loss(13) in [0.03, 0.06] and recovery(13) < 0.25 -> held; (4) otherwise undetermined. Closed ranges on unrounded point estimates | Section 7; "neither rule met = undetermined" follows Module B's convention. A wholly negative loss(13) also leaves the share undefined |
| F19 | Robustness runs | Section 8 runs that apply to Module F: completers (B5, `module_b.completers`), each cohort alone, pre-remote weeks only (period `pre_remote`, re-split 60/40 within them, as Module B deviation 3), distance as weekly median (B13). Each re-fits everything within the run, for k = 1, 4, 13 (the k in the rule). A run with fewer than 10 scorable people is not run | Rank/ordinal, leavers/stayers and B7 cut-points do not apply to a binary B8 label scored by balanced accuracy |
| F20 | Threads | `OMP_NUM_THREADS=2` for the run (shared machine); results do not depend on it (GBT `random_state=0`, deterministic) | Resource sharing |

## Checks on simulated data (before the real run)

1. Plan's simulated label-budget numbers (no sensing; `module_f.sim_plan_check`): complete Gaussian panels of the four
   worlds (400 people, 160 weeks), label = score above its 62nd percentile (the plan's 38% positive), Module F's
   no-sensing pipeline at k = 1, 4, 13. The lowest and highest world are compared with the plan's ranges
   (0.78-0.79, 0.75-0.77, 0.72-0.75) at `pdf_check.TOL` = 0.02. Result: table `sim_budget_check.csv`.
2. Sensing pipeline: floored integer PHQ-4-like scores (One-year drift world, 150-178 people, 160-170 weeks, 25% of
   weeks unanswered, 10% of feature-weeks missing). With pure-noise features the recovery share at k = 13 is near zero;
   with one feature tracking the time-varying part of the score it exceeds one half and the rule returns "failed".
3. Unit tests: cut-point search against brute force; EWM levels against `forward.ewm_predict`; each prediction equals
   the EWM of exactly the retained answers of lower rank; future answers do not change earlier predictions; the scored
   set is identical across k, offsets and methods; bootstrap point estimates equal the pooled balanced accuracy;
   B12/B13 feature rules; B14 leave-one-out with the 20-others rule; the verdict rule on constructed tables; an
   end-to-end run of `run_module_f` on synthetic tables shaped like the real ones.

## Known limits

- The bootstrap holds the fitted lam, cut-points and models fixed; it reflects which people are scored, not refitting
  variance.
- Pure-noise features change balanced accuracy only a little in simulation (`sim_sensing_check.csv`, 150 people,
  One-year drift, floored). The sensing gain is +0.0009 (-0.0027 to 0.0046) at k = 1, -0.0002 (-0.0032 to 0.0032) at
  k = 4 and -0.0025 (-0.0054 to 0.0005) at k = 13. Every one of these intervals includes zero. A small negative gain on
  real data is therefore not, by itself, evidence of harm from sensing; one larger than these values goes beyond what
  pure noise produced in simulation.
- The plan's simulated numbers use the best linear predictor over 52 weeks; Module F uses an EWM. The simulated
  check shows how close the two are.

## Results of the simulated checks (frozen code, before the real run)

- Plan numbers (`sim_budget_check.csv`): 6 of 6 within 0.02. Lowest / highest world: weekly 0.7656 / 0.7848
  (plan 0.78 / 0.79); every 4 weeks 0.7380 / 0.7620 (0.75 / 0.77); every 13 weeks 0.7116 / 0.7457 (0.72 / 0.75).
- Sensing (`sim_sensing_check.csv`, 150 people, One-year drift, floored): noise features give recovery(13) -0.038
  (-0.086 to 0.008); a signal feature gives 0.779 (0.649 to 0.937) and the rule returns "failed".

## Notes written after the real run (from the saved tables)

- In every run and offset the logistic regression was chosen over the tree model (`fit_details.csv`).
- Sensing lowered balanced accuracy at every k except k = 2 (gain +0.0007, -0.0026 to 0.0040). The real drop is
  LARGER than the simulated pure-noise drop. At k = 13 the real gain is -0.0094 (-0.0141 to -0.0046; 178 people),
  against -0.0025 (-0.0054 to 0.0005; 150 simulated people). At k = 4 it is -0.0046 (-0.0077 to -0.0015) against
  -0.0002 (-0.0032 to 0.0032). The real intervals at k = 4, 8, 13 and 26 exclude zero, whereas every simulated
  noise-feature interval includes it. So on these data the A5 sensing models made the carried-forward prediction
  slightly worse, by more than fitting pure noise did in simulation. The comparison is descriptive: the two
  intervals come from different samples (real people against one simulated study), and no test of their difference
  was registered.
- Few scored weeks had no feature window at all (about 0.5%), so missing sensing does not explain the result.

Correction (wording only, after reviewer finding e989250a; nothing recomputed): an earlier version of this file called
the real sensing drop "about the noise-feature floor" and quoted a noise-feature cost of "-0.002 to -0.006". That range
came from an unsaved development run made before the code freeze. Both passages now use the saved
`sim_sensing_check.csv` values, which show the real drop to be larger than the simulated noise-feature drop.
