# Stage 0 verification: the plan's structural counts, recomputed

Date: 2026-11-22. Input: `archive.zip` (SHA-256 `5acb29a6374cdc47f80d9b6c07bf0ef2d6d98562ed88eea004458c8afdcd7805`).
Code: `src/pnstudy/data/build_person_week.py` (function `stage0_counts`), which wrote `stage0_counts.csv`.
The same numbers were also computed with separate code written before the script; both agree.

Scope: structure only (counts, dates, coverage, missingness, marginal answer distributions). No retest correlation,
variance share, sensor-symptom association or model score was computed. Only `Readme.md`, `Demographics/`, `EMA/` and
`Sensing/` were opened; `Raw Sensing/` was not unpacked or read (its file names were listed, nothing more).

## 1. Plan value against recomputed value

19 of 22 checks reproduce the plan (pages 4-5, "What the files hold"). Three do not, in full:

| Quantity | Plan PDF | Recomputed | Match | Definition used |
|---|---|---|---|---|
| People in demographics | 216 | 216 | yes | distinct uid in Demographics/demographics.csv |
| Person-days in daily sensing | 216,065 | 216,065 | yes | rows of Sensing/sensing.csv (one per uid x day; no duplicates) |
| Columns in daily sensing | 651 | 651 | yes | header fields of Sensing/sensing.csv |
| First calendar date | 2017-09-07 | 2017-09-07 | yes | earliest day over sensing.csv and general_ema.csv |
| Last calendar date | 2022-07-04 | 2022-07-04 (last sensing day 2022-06-15; last PHQ-4 answer 2022-07-02) | yes | latest day over sensing.csv and general_ema.csv rows; the last general_ema row carries no PHQ-4 |
| Answered PHQ-4 rows, all four items present | 35,348 | 35,348 (rows with any item: 35,348) | yes | rows of general_ema.csv with phq4-1..phq4-4 all non-missing |
| Stored totals differing from the item sum: count | 182 | 182 | yes | answered rows where phq4_score != phq4-1 + phq4-2 + phq4-3 + phq4-4 |
| Stored totals differing from the item sum: size | 1 to 3 points | 1 to 6 points (167 differ by 1-3, 15 by 4-6); in 89 people | NO | absolute difference stored minus recomputed, over the mismatching rows |
| Answered weeks holding two or more answers | 30% to 41%, falling over the years | overall 35.1% of 24,405 answered person-weeks; by calendar year 2017: 41.3%, 2018: 40.9%, 2019: 36.4%, 2020: 31.4%, 2021: 30.3%, 2022: 27.5% | NO | ISO weeks (Monday start) with >= 1 answer; share with >= 2; year = calendar year of the week's Monday |
| Median share of weeks answered per person | 75% | 74.4% (alternative denominator, days between first and last answer / 7: 75.3%) | NO | per person: answered ISO weeks / ISO weeks from first to last answered week inclusive; median over 218 people |
| People with any PHQ-4 answer | 218 | 218 | yes | distinct uid with >= 1 answered row |
| People with >= 52 answered weeks | 178 | 178 | yes | answered ISO weeks per uid >= 52 |
| People with >= 104 answered weeks | 136 | 136 | yes | answered ISO weeks per uid >= 104 |
| People starting in fall 2017 | 105 | 105 (first answer before 1 Sep 2018); 104 strictly in Sep-Dec 2017 | yes | first PHQ-4 answer date per uid, split at 1 Sep 2018 |
| People starting in fall 2018 | 113 | 113 (first answer on or after 1 Sep 2018); 112 strictly in Sep-Dec 2018 | yes | first PHQ-4 answer date per uid, split at 1 Sep 2018 |
| Platform: iPhone only | 185 | 185 | yes | uid with is_ios = 1 on every sensing day |
| Platform: Android only | 21 | 21 | yes | uid with is_ios = 0 on every sensing day |
| Platform: switched | 14 (once or twice) | 14 (13 switched 1x, 1 switched 2x); groups sum to 220 | yes | uid with both is_ios values; switches = day-to-day changes of is_ios |
| Sleep, phone use and stillness present | every day | non-missing on sleep_duration 100.0%, unlock_duration_ep_0 100.0%, unlock_num_ep_0 100.0%, act_still_ep_0 100.0% of person-days; zero-valued on sleep_duration 0.04%, unlock_duration_ep_0 1.73%, unlock_num_ep_0 1.73%, act_still_ep_0 0.00%; quality_activity = 0 on 1.65% | yes | share of sensing person-days with a non-missing value |
| Distance and locations visited present | about 80% of days | loc_dist_ep_0 79.9%, loc_visit_num_ep_0 80.9% of person-days | yes | share of sensing person-days with a non-missing value |
| Share of answers equal to 0 | 34% | 33.9% (recomputed total); 33.9% (stored total) | yes | answered rows with total = 0 / all answered rows |
| Share of answers in the 0 to 3 class | 71.5% | 71.5% with total <= 3 (stored: 71.5%); 62.4% with total <= 2 | yes | answered rows with recomputed total <= 3 / all answered rows; total <= 2 shown because the usual PHQ-4 'normal' band is 0-2 |

### The three that differ

1. **Size of the stored-total mismatches.** The count (182 rows) reproduces. The size does not: the plan says the stored
   total differs from the item sum by 1 to 3 points, but 15 of the 182 rows differ by 4 to 6 points. The mismatching
   rows come from 89 people. In the person-week table 179 answered weeks hold a mismatching answer, and in
   118 of them it is the week's first answer. All totals in the tables are recomputed from the four items; the stored
   total is kept alongside (`phq4_score_stored`).
2. **Weeks holding two or more answers.** The plan says 30% to 41%, falling over the years. By calendar year the share
   is 41.3% (2017), 40.9%, 36.4%, 31.4%, 30.3% (2021) and 27.5% (2022, 839 answered weeks). The range and the fall
   reproduce for 2017 to 2021; 2022 lies below the stated range. Overall 35.1% of 24,405 answered person-weeks.
   The share depends on the week definition: Sunday-start weeks give 28.5% overall, weeks counted from each person's
   first answer give 41.3%.
3. **Median share of weeks answered.** The plan says 75%. With ISO weeks from a person's first to last answered week
   the median is 74.4%. Dividing answered weeks by the number of days between first and last answer over 7 gives 75.3%.
   The plan does not state its denominator.

### Notes on checks that reproduce

- **Last date.** 4 July 2022 is the last row of the general survey file; that row carries no PHQ-4. The last PHQ-4
  answer is 2 July 2022 and the last sensing day is 15 June 2022.
- **"Present every day".** Sleep, unlock time, unlock count and still time are non-missing on every sensing row. They
  are not always informative: unlock time and count are 0 on 1.73% of person-days (3,736 days) and
  `quality_activity` is 0 on 1.65% (3,561 days). `quality_loc` is 0 on 19.1% of person-days.
- **The 0 to 3 class.** 71.5% of answers have a total of 3 or less. 62.4% have a total of 2 or less. The plan compares
  71.5% with "about 62% in the published task samples"; the usual PHQ-4 "normal" band is 0 to 2. The class boundary of
  the published tasks should be confirmed before that gap is read as a sample difference.
- **Cohort starts.** 105 and 113 reproduce when the first PHQ-4 answer is split at 1 September 2018. Strictly inside
  September to December the counts are 104 (2017) and 112 (2018); one person first answers in January 2018 and one in
  March 2019.
- **Week definition matters for the thresholds.** 178 people with at least 52 answered weeks and 136 with at least 104
  reproduce with ISO weeks. Sunday-start weeks give 181 and 140; weeks counted from each person's first answer give
  177 and 134.

Marginal distribution of the recomputed PHQ-4 total over all 35,348 answers (percent):

| Total | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| % | 33.9 | 14.8 | 13.7 | 9.2 | 14.1 | 3.7 | 3.0 | 1.8 | 2.4 | 0.9 | 0.8 | 0.4 | 1.4 |

## 2. Reconciling the people counts: 215, 216, 218, 220

Counts of uid-set overlaps between files. No uid is listed anywhere in this document.

| Set | Plan PDF | Recomputed | Reconciled | Definition used |
|---|---|---|---|---|
| uid with a daily-sensing row (the platform groups 185 + 21 + 14) | 220 | 220 | yes | distinct uid in Sensing/sensing.csv |
| uid with a row in the general survey file | not stated | 220; the same 220 uid as daily sensing | yes | distinct uid in EMA/general_ema.csv; most rows carry no answer |
| uid with at least one PHQ-4 answer | 218 | 218; 2 sensing uid have no PHQ-4 answer | yes | uid with a row holding all four items |
| uid in demographics | 216 | 216; all 216 have a PHQ-4 answer; 2 PHQ-4 uid and 4 sensing uid have no demographics row | yes | distinct uid in Demographics/demographics.csv |
| uid in neither demographics nor the PHQ-4 set | not stated | 2; both have 30 or fewer sensing days (3 of 220 uid have 30 or fewer) | yes | set difference; record length = number of sensing days |
| uid in iPhone step counts / COVID survey | not stated | 198 / 181; all are among the 220 | yes | distinct uid in Sensing/steps.csv and EMA/covid_ema.csv |
| Union of uid over all files | not stated | 220 | yes | union of the six uid sets |
| Enrolled participants (paper: 217 recruited, 215 enrolled) | 215 | no file holds exactly 215 uid and there is no enrolment field; nearest set is demographics (216) | NO | cannot be derived from the files without identifying people; not attempted |

| uid in both | demographics | general_ema_rows | phq4_answer | sensing | steps | covid_ema |
|---|---|---|---|---|---|---|
| demographics | 216 | 216 | 216 | 216 | 195 | 180 |
| general_ema_rows | 216 | 220 | 218 | 220 | 198 | 181 |
| phq4_answer | 216 | 218 | 218 | 218 | 197 | 181 |
| sensing | 216 | 220 | 218 | 220 | 198 | 181 |
| steps | 195 | 198 | 197 | 198 | 198 | 163 |
| covid_ema | 180 | 181 | 181 | 181 | 163 | 181 |

How the four numbers relate:

- **220** is every uid in the files. Daily sensing and the general survey file hold the same 220 uid, which is why
  the platform groups (185 + 21 + 14) sum to 220.
- **218 = 220 - 2.** Two uid have sensing rows but never answered a PHQ-4. Both have 30 or fewer sensing days and
  neither has a demographics row. This is the pattern the paper describes for the two recruits it excluded (one
  incompatible phone, one withdrawal in the first week; 217 recruited, 215 enrolled). The files cannot confirm that
  these are those two people.
- **216 = 218 - 2.** Two further uid answered the PHQ-4 and have sensing data but no demographics row. All 216 uid in
  demographics have a PHQ-4 answer.
- **215** (the paper's enrolled count) does not correspond to any uid set in the files, and no file holds an enrolment
  field. The demographics file is one larger. The paper's cohort sizes are 104 and 113 (217 recruited). By first record
  the files give 107 and 113 over all 220 uid and 106 and 112 over the 218 with a PHQ-4 answer (the two uid without an
  answer fall one in each cohort). By the date of the first PHQ-4 answer the 218 split 105 and 113. Neither rule gives
  104 and 113. Resolving it would require matching records to people, which the data rules forbid; it is left open.

Practical consequence: analyses of the PHQ-4 have at most 218 people; analyses that need demographics have 216; the
two uid without a PHQ-4 answer contribute sensing-only rows and fail every answered-weeks rule.

## 3. Other structural facts found on the way

- The general survey file has 217,155 rows, one per uid and day; 35,348 carry a PHQ-4, 3,829 carry other content only,
  and 177,978 are empty. There is at most one PHQ-4 answer per person and day.
- 59 PHQ-4 answers fall on a day with no sensing row; 33 answered person-weeks have no sensing day at all.
- `loc_dist_ep_0` has extreme values: maximum 1.21e+09 m; 49 person-days exceed the Earth's
  circumference (40,075 km) and 76 exceed 20,000 km (median 5,848 m, 99th percentile 2,051,552 m).
  These days sit in 48 person-weeks. Nothing was removed; a weekly mean that includes such a day is dominated by it.
- `loc_home_dur` and the sum of campus-place durations can exceed 24 hours in a day; place categories overlap.
- The archive holds 267 files (258 csv, 8 txt, 1 md): no license file and no brain-imaging file.
