# Module C (Q3): methods

Pre-registration https://osf.io/r346m (sections 3 Q3, 4.2 B4/B12-B14/B17-B20, 4.3, 4.4, 6 Module C, 7 Q3, 8).
Code: `src/pnstudy/module_c.py`; tests: `tests/test_module_c.py` (simulated data only).
This section (decisions C1-C14 and C-V1) was written, and the code tested on simulated data, BEFORE the single real-data run.
Every decision rests on the registration text, simulated data, or structural counts of the tables only: people per platform group, cohort and main-set flag; dtypes; missing platform flags; mixed weeks.

## Structural counts used to fix the design (no outcome involved)

Main set (>= 52 answered weeks, B4): 178 people, of whom 149 are iOS-only, 17 Android-only (7 in cohort 2017, 10 in cohort 2018) and 12 platform switchers.
The weekly platform flag is missing only in 33 person-weeks, all without sensing. Mixed-platform weeks occur only among switchers (5 weeks).

## Decisions

| ID | Decision | Reason |
|---|---|---|
| C1 | **People.** Main curves and the verdict use the main set without the switchers: 166 people (149 iOS-only + 17 Android-only). The 12 switchers in the main set are a separate EXPLORATORY run | B4 main set; B19 makes switchers exploratory |
| C2 | **Within platform (B19).** Each person-week has a platform stratum: the person's platform for non-switchers; for switchers the weekly platform, with unknown and mixed weeks excluded. A pair counts only if both weeks have the same stratum. The statistic is the **pooled within-platform correlation**: co-moments about each platform's own pair means at that gap, summed over platforms (with one platform this is the ordinary Pearson). iOS-only and Android-only curves are reported separately; the pooled curve decides | A fixed iOS/Android level difference would otherwise pose as a stable trait. Simulation: a 3-SD Android offset inflates a naive pooled one-year retest by more than 0.2, while the within-platform value stays within 0.06 of the truth (`test_platform_offset_handled_within_platform`) |
| C3 | **PHQ-4 comparison curve.** Same people, same stratum rule, same pooled within-platform statistic and the same B14 removal applied to `phq4_total_first`. For non-switchers, a PHQ-4 week without sensing takes the person's platform, so it is not dropped | "computed on the same people with the shared calendar removed in the same way" (section 6) |
| C4 | **Valid feature week (B12).** At least 4 sensing days (`flag_week_ge4_sensing_days`). Distance also needs at least 4 days with a distance at or below the cap, and locations visited at least 4 days with a value. Sleep, unlock time, unlocks and sedentary time use the weekly mean in the table | B12 |
| C5 | **Distance (B13).** Recomputed from `person_day`: days above 40,075,000 m set to missing, then the weekly mean of log(1 + metres) over the remaining days (`person_week.loc_dist_ep_0_mean` is uncapped and untransformed). The weekly median is a robustness run | B13; derivation rule 15 of Stage 0 |
| C6 | **Shared calendar (B14).** Each value minus the leave-one-out mean of the OTHER students in the same cohort and ISO week who have a valid value, via `decompose.remove_shared_calendar(min_others=20)`. The pool is every B4 student (218) on any platform, after B20. Rows with fewer than 20 others are set to missing | B14 wording ("other students in the same cohort and week"). A platform-specific pool is impossible for Android (at most 10 per cohort) |
| C7 | **Bootstrap (B17).** 2,000 draws resampling people (multinomial counts), seed 20261122. One draw matrix per person set is shared by the six features and the PHQ-4, so feature-minus-PHQ-4 differences use joint draws. 95% percentile intervals. Spearman: ranks within platform computed once on the full pair sample, then resampled, as in `retest.retest_bootstrap` | B17; library convention |
| C8 | **Gaps and anchors.** Single gaps 1-156; anchors as pooled bins 1, 12-14, 50-54 and 150-162 (4.4). A gap or bin with fewer than 30 pairs gets no correlation (library default) | 4.4; Module B D22 |
| C9 | **Disclosure.** Any aggregate row resting on fewer than 10 contributing people is blanked (counts kept). Output writers refuse a uid column or any 32-character hex string | Rule R2 of the task |
| C10 | **Jumps.** Gap exactly 4 weeks, on the C1 panel, after B14. A pair (week t, week t+4) **straddles** an event if week t ends before the event day and week t+4 starts on or after it. It **touches** an event if the day falls anywhere from the start of week t to the end of week t+4. Events: (a) term change = `classes_begin` of every term in `calendar_terms.csv` after the first (20 dates, summer terms included); (b) 16 Mar 2020; (c) operating-system releases from `os_releases.csv` for the pair's own platform: iOS 11-15; Android 8.1, 9, 10, 11 and 12 (AOSP date 4 Oct 2021), with 12L not counted. The comparison set is pairs that touch no event of any type. Pairs that touch without straddling are in neither set. The categories overlap (a pair can straddle two kinds of event). Each category minus the comparison set, with joint draws, Pearson (Spearman beside) | Section 6; B18. Tested: a person-specific level that resets at term starts gives an interval wholly below 0; with no reset the interval covers 0 |
| C11 | **Self-similarity.** `similarity.self_similarity_rate` on the six B14 residual features of the C1 people, complete profiles only. Each feature is z-scored within platform over complete-profile weeks (then `standardize=False`). Classmates are the same cohort. Library defaults: distance to the median classmate, at least 5 classmates, at least 1 eligible week. A person counts as self-nearer if more than half of their eligible weeks are. Gaps 1-156. Rates and counts only. Switchers are not included | Section 6; limit 6 (rate stays near 1 under pure drift: it measures distinctiveness) |
| C12 | **Robustness runs (registered, reported, not deciding).** Spearman beside every Pearson; completers (B5, `module_b.completers`) within the C1 people; each cohort (B6); pre-remote weeks only (B9, `period == 'pre_remote'`, Module B D18: no three-year anchor exists there); distance weekly median (B13). Each gives the anchors, the one-year differences with joint draws and the Q3 rule applied | Section 8 |
| C13 | **Late starters.** Both are outside the main set (Module B D19), so the "late starters dropped" run equals the main run and is not repeated | B6 |
| C14 | **Section 8 runs that do not apply to Module C.** The ordinal (polychoric) model for the PHQ-4 floor; both B7 class cut-point sets; leavers against stayers. See deviations.md | Q1/Q2-specific |
| C-V1 | **Verdict precedence.** Point estimates of the pooled within-platform Pearson at the one-year anchor decide. "Wrong": every feature has r(PHQ-4) - r(feature) <= 0.05. "Held": all three place-and-movement features < r(PHQ-4) and sleep, unlock time and number of unlocks each >= r(PHQ-4). **If both hold, the result is FAILED**: the falsification rule wins because "no feature more than 0.05 below" is the registered refutation ("one clock, not two"). Neither: undetermined. Any missing one-year value: undetermined | Section 7 leaves the overlap open; fixed here before the run |

## Simulation tests (19, all on simulated data)

The tests cover:
- the within-platform statistic against hand calculation;
- identity bootstrap draws;
- event straddle and touch rules for Monday and mid-week events;
- the 12L exclusion;
- every verdict branch, including the precedence rule and the exact 0.05 boundary;
- B12/B13/B20/B4 preparation;
- the 20-others rule;
- recovery of a known one-year-drift curve under a shared calendar;
- recovery under a platform offset;
- the switcher pair rule;
- jump detection and its null;
- self-similarity in a stable world (rate > 0.9) and a noise world (person-week rate 0.4-0.6);
- suppression below 10 people;
- refusal of identifiers in output;
- end-to-end runs whose verdict comes out held and failed when built that way.

A full-size dress rehearsal on simulated data (178 people, 2,000 draws, gaps 1-156) took 45 s with a peak resident memory of 0.29 GiB.

A note on the shared calendar: a week-to-week shared level adds variance without cross-week covariance, so leaving it in attenuates the pooled retest. A slow shared trend inflates it. B14 removes both.

## Results of the single real-data run (appended after the run; decisions above unchanged)

Code frozen 2026-11-22 22:46:02 UTC (module_c.py SHA-256 `4d5375927824f5f9913b21c5bbe7aa34f25836dc83f70dc29754a88b5e279439`). Single run 22:46:19 to 22:47:04 UTC, 44 s, peak resident memory 0.31 GiB. The run was not repeated.

**Verdict Q3: UNDETERMINED.** Sleep duration's one-year retest is below the PHQ-4's, so the held pattern fails. Four features are more than 0.05 below the PHQ-4, so the wrong condition fails too.

One year (gaps 50-54), pooled within-platform Pearson, 166 people:

| Feature | r | 95% CI | minus PHQ-4 | 95% CI |
|---|---|---|---|---|
| Sleep duration | 0.275 | 0.169 to 0.387 | -0.232 | -0.372 to -0.070 |
| Phone-unlock time | 0.510 | 0.429 to 0.574 | +0.003 | -0.118 to +0.130 |
| Number of unlocks | 0.554 | 0.462 to 0.623 | +0.046 | -0.079 to +0.167 |
| Sedentary time | 0.349 | 0.285 to 0.404 | -0.158 | -0.266 to -0.041 |
| Distance travelled | 0.222 | 0.168 to 0.261 | -0.285 | -0.382 to -0.177 |
| Locations visited | 0.149 | 0.071 to 0.212 | -0.358 | -0.469 to -0.238 |
| PHQ-4 total | 0.507 | 0.404 to 0.588 | | |

**Prediction parts.**
- The three place-and-movement features below the PHQ-4: hit.
- Sleep at or above the PHQ-4: missed.
- Unlock time and unlocks at or above it: hit (unlock time by +0.003).
- Jumps at term changes, March 2020 and operating-system releases: on 4-week pairs after B14, all three place-and-movement features have a lower retest across each kind of event than across no event, with 95% intervals below zero. The largest drops come at 16 Mar 2020: distance -0.392 (-0.509 to -0.275), locations -0.512 (-0.625 to -0.400). Sleep and the two phone-use features also drop at term changes and releases.
- The PHQ-4 shows no jump with an interval excluding zero: term change -0.024 (-0.055 to 0.001); March 2020 +0.004; releases -0.038.
- Release dates in September lie close to fall term starts, and the categories overlap by design (C10).

**Self-similarity.** The share of people nearer their own older profile than the median classmate's current one is 1.000 (165 of 165) at every gap from 1 to 13 except gap 8 (164 of 165, 0.994), 0.974 at 52 weeks (156 people), 0.904 at 104 (135) and 0.876 at 156 (89). By limit 6 this measures distinctiveness, not stability of level.

**Robustness (not deciding).** The completers (106), each cohort (79, 87), pre-remote weeks and the weekly median for distance all give undetermined. Sleep is below the PHQ-4 in every run. In cohort 2018 sleep is still below, by -0.082 (-0.284 to 0.140).
