# N6 verdict: abrupt rises against the person's own matched weeks (case-crossover)

Amendment 2 (https://osf.io/rf97d), section 3, analysis N6. **Exploratory.** It does not change any registered verdict.

Data: real tables. Analysis set: people with at least 52 answered weeks, weeks after commencement dropped (B4, B20): 178 people.

**Verdict: counts against the reading**

## Gate

- Rule: at least 100 event weeks with a control, from at least 30 people.
- Event weeks found: 737. With at least one control: 736, from 138 people. Dropped for having no control: 1.
- Gate met: yes.
- Reliable rise: RCI > 1.96 with SD = 2.5305 (between-person SD of pre-remote first answers) and r = 0.7758 (registered one-week retest). That is a rise of more than 3.32 points over the previous answered week.

## Rule and deciding numbers

- Supports the reading: all 12 95% intervals lie between 0.5 and 2.0.
- Counts against the reading: any interval, widened to 99.6% for 12 comparisons, excludes 1.
- Otherwise: not settled. If both rules are met, "counts against" stands.
- Models with an interval: 12 of 12.
- 95% intervals inside 0.5 to 2.0: 12 of 12.
- 99.6% intervals that exclude 1: 1 of 12.
- Lowest 95% lower bound: 0.623 (Distance travelled, week before).
- Highest 95% upper bound: 1.956 (Sleep duration, same week).

## Odds ratios

| Feature | Timing | Odds ratio | 95% interval | 99.6% interval | People | Events used | Events with variation | Alarm share, event weeks | Alarm share, control weeks | Inside 0.5-2.0 | 99.6% excludes 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Sleep duration | same week | 1.535 | 1.197 to 1.956 | 1.087 to 2.165 | 100 | 674 | 315 | 0.171 | 0.119 | yes | yes |
| Phone-unlock time | same week | 1.035 | 0.794 to 1.329 | 0.697 to 1.451 | 111 | 674 | 370 | 0.174 | 0.169 | yes | no |
| Number of unlocks | same week | 1.269 | 0.983 to 1.636 | 0.853 to 1.847 | 124 | 674 | 441 | 0.257 | 0.215 | yes | no |
| Sedentary time | same week | 0.928 | 0.724 to 1.176 | 0.636 to 1.304 | 107 | 674 | 351 | 0.165 | 0.176 | yes | no |
| Distance travelled | same week | 1.002 | 0.760 to 1.320 | 0.682 to 1.456 | 101 | 536 | 293 | 0.194 | 0.195 | yes | no |
| Locations visited | same week | 1.070 | 0.851 to 1.355 | 0.749 to 1.538 | 105 | 536 | 346 | 0.263 | 0.250 | yes | no |
| Sleep duration | week before | 1.171 | 0.894 to 1.494 | 0.785 to 1.746 | 100 | 661 | 311 | 0.148 | 0.127 | yes | no |
| Phone-unlock time | week before | 1.174 | 0.911 to 1.466 | 0.800 to 1.627 | 116 | 661 | 365 | 0.191 | 0.165 | yes | no |
| Number of unlocks | week before | 1.071 | 0.828 to 1.382 | 0.698 to 1.540 | 118 | 661 | 431 | 0.234 | 0.222 | yes | no |
| Sedentary time | week before | 1.066 | 0.820 to 1.377 | 0.707 to 1.560 | 114 | 661 | 375 | 0.186 | 0.176 | yes | no |
| Distance travelled | week before | 0.823 | 0.623 to 1.055 | 0.560 to 1.194 | 101 | 524 | 288 | 0.168 | 0.194 | yes | no |
| Locations visited | week before | 1.213 | 0.931 to 1.553 | 0.819 to 1.730 | 111 | 526 | 356 | 0.279 | 0.240 | yes | no |

An odds ratio above 1 means an alarm is more common in the event week than in the person's own matched weeks. "People" counts those with at least one event whose exposure differs within the stratum; only they inform the odds ratio. Rows resting on fewer than 10 people are blank.
Intervals: 2000 bootstrap draws that resample people with all their strata, seed 20261122, percentile. Draws that could not be fitted: 0 in total (left out). Draws with separation: 0 in total (counted as an infinite odds ratio).

## Sensitivity run: exact week of term (not in Amendment 2; not used by the verdict)

Controls must have the same position in the term as the event, not a position within one. A calendar effect that is confined to one week of term can pass a match within one; it cannot pass an exact match.
Events with a control: 731, from 138 people; control weeks: 2805.

| Feature | Timing | Odds ratio | 95% interval | 99.6% interval | People | Events used | Inside 0.5-2.0 | 99.6% excludes 1 |
|---|---|---|---|---|---|---|---|---|
| Sleep duration | same week | 1.589 | 1.229 to 2.071 | 1.095 to 2.318 | 105 | 671 | no | yes |
| Phone-unlock time | same week | 0.918 | 0.722 to 1.145 | 0.632 to 1.256 | 112 | 671 | yes | no |
| Number of unlocks | same week | 1.196 | 0.946 to 1.514 | 0.835 to 1.694 | 125 | 671 | yes | no |
| Sedentary time | same week | 0.933 | 0.736 to 1.180 | 0.672 to 1.287 | 112 | 671 | yes | no |
| Distance travelled | same week | 0.961 | 0.763 to 1.211 | 0.698 to 1.346 | 103 | 533 | yes | no |
| Locations visited | same week | 0.922 | 0.745 to 1.130 | 0.656 to 1.270 | 110 | 533 | yes | no |
| Sleep duration | week before | 1.102 | 0.848 to 1.385 | 0.756 to 1.566 | 103 | 659 | yes | no |
| Phone-unlock time | week before | 1.041 | 0.846 to 1.261 | 0.771 to 1.420 | 110 | 659 | yes | no |
| Number of unlocks | week before | 1.005 | 0.806 to 1.246 | 0.702 to 1.394 | 120 | 659 | yes | no |
| Sedentary time | week before | 1.112 | 0.851 to 1.470 | 0.725 to 1.644 | 111 | 659 | yes | no |
| Distance travelled | week before | 0.855 | 0.671 to 1.090 | 0.591 to 1.202 | 100 | 522 | yes | no |
| Locations visited | week before | 1.129 | 0.883 to 1.435 | 0.792 to 1.596 | 111 | 524 | yes | no |

## Counts

| Quantity | Estimate | 95% interval | People | Numerator | Denominator |
|---|---|---|---|---|---|
| event weeks per person in the analysis set | 4.140 | 3.472 to 4.815 | 178 | 737 | 178 |
| event weeks with a control, per person in the analysis set | 4.135 | 3.472 to 4.803 | 178 | 736 | 178 |
| share of people with an event that has a control | 0.775 | 0.719 to 0.837 | 178 | 138 | 178 |
| share of event weeks dropped for having no control | 0.001 | 0.000 to 0.004 | 138 | 1 | 737 |
| share of evaluable answered weeks that are event weeks | 0.034 | 0.028 to 0.039 | 178 | 737 | 21807 |
| control weeks per kept event | 3.966 | 3.945 to 3.984 | 138 | 2919 | 736 |
| kept events per person with a kept event | 5.333 | 4.590 to 6.102 | 138 | 736 | 138 |
| share of kept events in in-term weeks | 0.742 | 0.713 to 0.768 | 138 | 546 | 736 |
| share of kept events in exam weeks | 0.096 | 0.078 to 0.116 | 138 | 71 | 736 |
| share of kept events in break weeks | 0.162 | 0.140 to 0.183 | 138 | 119 | 736 |
| share of kept events with four controls | 0.978 | 0.966 to 0.989 | 138 | 720 | 736 |

## Run record

- analysis: N6 case-crossover (Amendment 2, https://osf.io/rf97d), exploratory
- mode: real tables
- start_utc: 2026-11-27T04:30:07Z
- end_utc: 2026-11-27T04:30:31Z
- module_sha256: 66e2c3ac2f49b36fff2c1e4210d0d262787936284f14eef50451da78acb4fc86
- n_boot: 2000
- seed: 20261122
- sha256 person_week.parquet: a3f959e6801084da742f463d82119bf423eeba448bb6596f25eb3ec383f7103b
- sha256 person_day.parquet: 56311df8a21a26deb51d4f7142bd05a385a583dc0f57b6cb76a274ddebcdc62a
- sha256 phq4_answers.parquet: de3900409b579154ce1691cf136ceee032b2907affa8ecbc6ecd5a3c201092a6
- sha256 calendar_terms.csv: 3016bcf8df0dfb768c2b9fd9907d54f4294eff9184a6b5f0859b2b13f7a9f39b
- inputs match the registered hashes: True
- B16 SD: 2.530478
- B16 r (one week): 0.7758127774047915
- reliable rise: more than this many points: 3.3211
- people in the analysis set: 178
- calendar check: rows: 29497
- calendar check: term_differs_from_calendar: 0
- calendar check: phase_differs_from_calendar: 0
- calendar check: week_of_term_differs_from_calendar: 0
- calendar check: rows_without_position: 0
- first-answer check: answered_weeks_person_week: 24405
- first-answer check: answered_weeks_answers_table: 24405
- first-answer check: weeks_in_one_table_only: 0
- first-answer check: first_answer_differs: 0
- versions: python 3.11.17, numpy 2.4.6, pandas 2.3.3, statsmodels 0.15.0
- peak_rss_mb: 274
