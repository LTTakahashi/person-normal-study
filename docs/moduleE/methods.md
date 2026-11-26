# Module E (Q5): methods

*When the context moves, does a deviation keep its meaning?* Pre-registration https://osf.io/r346m (registered 2026-11-22 21:32 UTC): sections 3 (Q5), 4.2 (B2-B4, B9-B17, B20), 4.3, 6 (Module E), 7 (Q5 rule) and 8 (robustness runs, limit 7).
Code: `src/pnstudy/module_e.py` (sha256 `2ef8de876754e0e26e25f9a52c971a7336b3635323091aff92ae01a87fb0e720`) and `tests/test_module_e.py` (sha256 `999adce3fdec68356c15a0e4531a9afdd3f1a6538369ce362578b0cb9f3f0bf9`).
The driver is `results/moduleE/run_module_e_real.py` (sha256 `85fb3efa8131dc886384bb16627b06f9f301c28e41208405df9ab0df0ec672ae`).
The code was last edited at 2026-11-22T22:41:58Z, and its 17 tests passed at that hash.
The real-data run reported here took place 22:43:52Z to 22:44:07Z. An accidental first execution with the same hashes is described in [deviations.md](deviations.md), item 1.

## Data and analysis sets

- Inputs: `person_week.parquet` and `person_day.parquet`. Their SHA-256 values are checked against section 2 at run time. Only the needed columns are loaded. The real run peaked at 299 MB.
- Main set: the 178 people with at least 52 answered weeks (`flag_person_ge52_answered_weeks`). B4 (218 people with an answer) is reported beside it. Weeks after commencement are dropped (B20).
- PHQ-4: the first answer of each ISO week (`phq4_total_first`; B2, B3).
- Valid feature week (B12): at least 4 sensing days. Distance and locations visited also need at least 4 days with that feature.
- Distance (B13): days above 40,075 km (or negative) are set to missing. The weekly value is the mean of log(1 + metres) over the remaining days, rebuilt from `person_day`. The weekly median is a robustness run. The day count used for B12 is the count after capping.
- Periods (B9): `period` column. Pre-remote runs through the boundary week of 9-15 Mar 2020, which is included (as in Module B).
- Term and phase (B10): `term` and `term_phase` columns. A break belongs to the term before it.
- On campus (B11): `on_campus` 1 or 0. Unknown weeks are excluded from the on/away contrast only.

## Test 1: pre-pandemic alarm against reliable rise

- Alarm (B15): for each person and feature, the baseline is the person's valid weeks with term = 2020W and period = pre_remote. These are the ten ISO weeks starting 6 Jan to 9 Mar 2020.
  - The baseline mean and SD (ddof = 1) need at least four weeks.
  - The two post-closure break weeks (16 and 23 Mar 2020) are excluded, so the alarm is set on pre-pandemic data.
  - The alarm is applied to every valid week with term = 2020S: 12 ISO weeks from 30 Mar to 15 Jun 2020, covering classes, exams and the two break weeks.
  - A person is flagged if any such week lies more than 2 SD from the baseline mean.
  - Implemented with the registered `pnstudy.rci.two_sd_alarm` (`baseline_term` mode).
- Reliable rise (B16): RCI = (y2 - y1) / (SD x sqrt(2(1 - r))).
  - y1 is the person's last first-of-week answer with term = 2020W (B10, so the break weeks to 29 Mar count).
  - y2 is each first-of-week answer with term = 2020S.
  - SD is the SD (ddof = 1) of all pre-remote first-of-week answers of the run's people, pooled over people and weeks. This is the scale of Module B's pooled retest. The main-set value is 2.5305.
  - r = 0.7758127774047915, Module B's unrounded gap-1 Pearson on the 178.
  - A person counts if any spring RCI exceeds 1.96. Reliable falls (RCI < -1.96) are reported beside the rises.
- Shares, primary ("common") set: students evaluable for both measures. That means at least 4 baseline weeks and at least 1 spring week on at least one place-and-movement feature, plus a winter-2020 answer and at least one spring-2020 answer. Main set: 147 people.
  - Shares on each measure's own evaluable set are reported beside it, as is the place summary restricted to people evaluable on all three place features.
  - Per-feature shares and the share of spring person-weeks flagged are also reported.
- No-change floor (section 8, limit 7): simulated data only. The analytic per-week rate for a baseline of n weeks is P(|t_{n-1}| > 2 / sqrt(1 + 1/n)), which gives 0.089 for n = 10, the registered 8.9%. Two further simulations follow.
  - A design grid: 10-week baseline, 2-week gap, 12 target weeks, three features, between-feature correlation 0/0.3/0.6, AR(1) phi 0/0.3/0.6, 20,000 people.
  - A floor matched to the main common set's own counts of valid baseline and target weeks per person and place feature. Valid weeks are placed at random positions, with 200 replicates.
  - The no-change reliable-rise rate comes from the four section-5 worlds (r1 = 0.776, 12 spring answers, continuous and integer scores).

## Test 2: slopes by period

- Within each person and term (B10 term, all phases), keep the weeks with both an answer and a valid feature value.
  - dy = PHQ-4 minus the person-term mean.
  - dx = feature minus the person-term mean.
- The slope in a period is pooled OLS through the origin: sum(dx * dy) / sum(dx^2) over the period's rows. Larger and more variable person-terms carry more weight.
- Intervals: 2,000 person-bootstrap draws (B17). Each draw is a multinomial weight vector over people, applied to each person's sums, so the three periods, their pairwise differences and all features share the same draws.
- Slopes are also shown per one SD of dx (one constant per feature over the run). This rescaling leaves ratios and the sign of each interval unchanged. `slope_differences.csv` is in raw units.
- Only 2020W straddles two periods: its two remote break weeks keep the departure from the whole-term mean.

## Test 3: switches

The same departures and estimator are used.

- Term against break: term weeks are in_term + exam.
- On campus against away: on_campus = 1 against 0.
- Differences come from joint draws.

## Verdict (section 7, Q5)

- Held if all three hold:
  - the common-set share flagged on at least one place-and-movement feature is > 0.60;
  - the common-set reliable-rise share is < 0.25;
  - for at least 4 of 6 features, max |period slope| >= 2 x min |period slope| (point estimates).
- Wrong if, for at least 4 of 6 features, all three pairwise period differences have 95% intervals that include 0.
- If both conditions were met, the falsifier would take precedence. This was fixed before the run.
- Otherwise undetermined.

## Robustness runs

These are the section-8 runs that apply to Module E:

- the completers (B5; 118 people, main set);
- each cohort (2017: 87; 2018: 91);
- the weekly median of distance (B13).

B4 (218) is reported beside them. EXPLORATORY (not registered):

- slopes after removing the B14 shared calendar (leave-one-out cohort-week mean, at least 20 others) from PHQ-4 and every feature before term demeaning;
- the reliable rise with y1 restricted to pre-remote weeks.

## Data protection

- Every real-data computation ran in a bash-launched process that wrote only aggregate CSV and MD files.
- Person-level frames stayed in memory. The figure was drawn afterwards from the aggregate CSVs.
- Every table cell rests on at least 10 people. Slope cells with fewer than 10 contributing people are suppressed by the code.

## Reading the result (written after the run; no analysis changed)

- By the registered rule Q5 **held**. The place-feature alarm share was 0.966 (142/147; interval 0.932-0.993). The reliable-rise share was 0.245 (36/147; 0.178-0.318). Five of six features had max/min period slope >= 2. The falsifier was met for 1 of 6 features (sedentary time).
- The alarm component carries little information about meaning. With no change at all, this design flags 0.76-0.85 of the common set on at least one place feature (matched floor), already above the 0.60 threshold. The observed share does exceed the matched floor's replicate range. Spring per-week flag rates (0.58-0.83 for the place features, against a per-week floor of 0.09-0.12) show a large real shift: sedentary time up, distance and locations visited down.
- The rise component is met by one person. 37/147 would be 0.252, and the interval contains 0.25. The single-score RCI over 12 spring answers gives 0.24-0.26 with no change in the simulated worlds, so the observed share cannot be told apart from noise. The own-set share (0.268) and cohort 2018 (0.297) miss the threshold.
- The ratio component counts point estimates. Several smallest slopes are near zero with intervals spanning zero (phone-unlock time pre-remote, number of unlocks remote, sleep post-return), which inflates the ratios. The stronger evidence is that five of six features have at least one period difference whose interval excludes zero, often with a sign change (locations visited: +0.098 per SD pre-remote, -0.029 remote).
- In the EXPLORATORY B14 run the pre-remote locations slope turns negative (-0.036), so part of the period contrast reflects the shared calendar.
