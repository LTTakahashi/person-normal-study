# Table recipe: person-week, person-day and PHQ-4 answer tables

Date: 2026-11-22. This is the public recipe. The tables themselves hold person-level rows and stay in
`data/derived/`; they are never attached to a report, posted or committed to a public repository.

## How to rebuild

```
python src/pnstudy/data/build_person_week.py --archive archive.zip --out data/derived
```

- Input 1: `archive.zip`, the Kaggle download of the College Experience Dataset
  (371,330,278 bytes; SHA-256 `5acb29a6374cdc47f80d9b6c07bf0ef2d6d98562ed88eea004458c8afdcd7805`).
- Input 2: `data/derived/calendar_terms.csv` (Dartmouth term dates and events; SHA-256 `3016bcf8df0dfb768c2b9fd9907d54f4294eff9184a6b5f0859b2b13f7a9f39b`).
- Environment: Python 3.11.17, pandas 2.3.3, numpy 2.4.6, pyarrow 26.0.1.
- Cost: about 15 seconds, 0.4 GiB peak memory. The 522 MB daily sensing file is read in 20,000-row chunks, keeping 22
  of its 651 columns, straight from the zip; nothing is unpacked to disk.
- Members opened: `Sensing/sensing.csv`, `Sensing/steps.csv` (uid only), `EMA/general_ema.csv`, `EMA/covid_ema.csv`
  (uid only), `Demographics/demographics.csv` (uid only). The script raises an error on any member under `Raw Sensing/`.
- The build is deterministic: two runs of the final script gave byte-identical files.

| Output | Rows | Columns | People | SHA-256 of this build |
|---|---|---|---|---|
| `person_week.parquet` | 31,818 | 62 | 220 | `a3f959e6801084da742f463d82119bf423eeba448bb6596f25eb3ec383f7103b` |
| `person_day.parquet` | 216,065 | 17 | 220 | `56311df8a21a26deb51d4f7142bd05a385a583dc0f57b6cb76a274ddebcdc62a` |
| `phq4_answers.parquet` | 35,348 | 12 | 218 | `de3900409b579154ce1691cf136ceee032b2907affa8ecbc6ecd5a3c201092a6` |
| `stage0_counts.csv`, `stage0_people_overlap.csv`, `build_summary.csv` | aggregate counts only | | | |

Script SHA-256: `54609b666d7d313e44ca927a2746dfb6358bc7a94d613968134639300756a667`.

## Steps the script takes

1. Read the slim sensing columns, the general survey file and the uid sets of the other files.
2. Person-day table: parse `day` (YYYYMMDD), add `week_start`, the campus-place hours, the on-campus day flag and the
   platform-switch day marker.
3. PHQ-4 answers: keep rows with all four items, recompute the total and the two subscales, flag stored totals that
   differ.
4. Person-week table: for each uid and ISO week take the first answer, the mean and the count of answers; average each
   of the six features over the days that have a value and count those days; take the weekly platform; apply the
   on-campus week rule; then add the person-level fields (cohort, platform group, answered-weeks flags) and the
   calendar fields (term, phase, period, class year).
5. Keep every uid and week with at least one PHQ-4 answer or one sensing day. Nothing is deleted; inclusion rules are
   flag columns.
6. Self-checks: one row per uid and week; subscales add up to the total; totals within 0 to 12; every week has a term.
7. Write the tables and the aggregate Stage 0 counts.

The script computes no correlation, variance share or model score. The rules behind each derived field are in
`docs/stage0/derivation_rules.md`; the Stage 0 check is in `docs/stage0/stage0_verification.md`.

## Checks made on this build

- Row counts agree with an independent recomputation (separate code, written before the script): 24,405 answered person-weeks,
  31,785 person-weeks with sensing, 31,818 in the union, 35,348 answers, 216,065 sensing days.
- Weekly feature means and the first and mean PHQ-4 totals equal the independent recomputation exactly.
- 33 answered weeks have no sensing day; 7,413 sensing weeks have no answer.
- Sensing days per week: 0 days: 33, 1 days: 243, 2 days: 338, 3 days: 279, 4 days: 375, 5 days: 310, 6 days: 421, 7 days: 29,819.

## The six pre-fixed features

| Feature | Column in the archive | Unit |
|---|---|---|
| Sleep duration | `sleep_duration` | hours |
| Phone-unlock time | `unlock_duration_ep_0` | seconds, full day |
| Number of unlocks | `unlock_num_ep_0` | count, full day |
| Sedentary time | `act_still_ep_0` | seconds, full day |
| Distance travelled | `loc_dist_ep_0` | metres, full day |
| Locations visited | `loc_visit_num_ep_0` | count, full day |

## Column dictionary: `person_week.parquet`

One row per uid and ISO week with any PHQ-4 answer or any sensing day.

| # | Column | Type | Non-missing | Meaning |
|---|---|---|---|---|
| 1 | `uid` | object | 31,818 | Dataset participant ID (the only identifier used). |
| 2 | `week_start` | datetime64[ns] | 31,818 | Monday of the ISO week. |
| 3 | `iso_year` | int16 | 31,818 | ISO year of the week. |
| 4 | `iso_week` | int8 | 31,818 | ISO week number (1-53). |
| 5 | `study_week` | int16 | 31,818 | Weeks since the person's first week with any PHQ-4 answer or sensing day (0 = first week). |
| 6 | `cohort` | int16 | 31,818 | 2017 or 2018: first record before / on or after 1 Sep 2018 (class of 2021 / 2022). |
| 7 | `cohort_fit` | object | 31,818 | fall_window if the first record lies in Sep-Dec of the cohort year, else outside_fall_window. |
| 8 | `class_year` | int8 | 31,818 | Academic year of study, 1-4; 5 = past the fourth year. Changes in the week holding the first day of fall classes. |
| 9 | `acad_year` | object | 31,818 | Academic year label, e.g. 2019-20 (fall to the following summer). |
| 10 | `term` | object | 31,818 | Calendar term, year + F/W/S/X (X = summer). A break week carries the term before it. |
| 11 | `term_season` | object | 31,818 | fall, winter, spring or summer. |
| 12 | `term_phase` | object | 31,818 | in_term, exam or break: the phase holding most of the week's days. |
| 13 | `week_of_term` | Int16 | 24,333 | 1 = ISO week holding the first day of classes; empty in break weeks. |
| 14 | `days_in_term` | int8 | 31,818 | Days of the week (0-7) between first and last day of classes. |
| 15 | `days_exam` | int8 | 31,818 | Days of the week between the day after classes end and the end of the exam period. |
| 16 | `days_break` | int8 | 31,818 | Days of the week outside any term. |
| 17 | `period` | object | 31,818 | pre_remote (before 16 Mar 2020), remote, post_return (from 13 Sep 2021). |
| 18 | `period_boundary_week` | bool | 31,818 | True for the week of 9-15 Mar 2020. |
| 19 | `post_commencement` | bool | 31,818 | True if the week starts after the cohort's commencement (13 Jun 2021 / 12 Jun 2022). |
| 20 | `is_ios` | Int8 | 31,785 | Weekly platform: more frequent daily value (1 = iPhone, 0 = Android); empty without sensing. |
| 21 | `is_ios_mixed_week` | bool | 31,818 | True if the week holds both platform values. |
| 22 | `platform_switch` | bool | 31,818 | True in the week holding the first day on the other platform. |
| 23 | `platform_group` | object | 31,818 | Person-level: ios_only, android_only or switcher. |
| 24 | `n_platform_switches` | int8 | 31,818 | Person-level number of platform changes (0-2). |
| 25 | `has_phq4` | bool | 31,818 | True if the week has at least one PHQ-4 answer. |
| 26 | `n_phq4_answers` | int16 | 31,818 | Number of PHQ-4 answers in the week (0-6). |
| 27 | `date_first_answer` | datetime64[ns] | 24,405 | Date of the week's first answer. |
| 28 | `phq4_total_first` | Int8 | 24,405 | PHQ-4 total (0-12) of the first answer, recomputed from the four items. |
| 29 | `phq4_anx_first` | Int8 | 24,405 | Anxiety subscale (items 1 + 2, 0-6) of the first answer. |
| 30 | `phq4_dep_first` | Int8 | 24,405 | Depression subscale (items 3 + 4, 0-6) of the first answer. |
| 31 | `phq4_total_mean_week` | float64 | 24,405 | Mean recomputed total over the week's answers. |
| 32 | `phq4_score_stored_first` | Int16 | 24,405 | Total as stored in the file (phq4_score) for the first answer. |
| 33 | `stored_total_mismatch` | bool | 31,818 | True if any answer of the week has a stored total different from the item sum. |
| 34 | `stored_total_mismatch_first` | bool | 31,818 | True if the first answer's stored total differs from the item sum. |
| 35 | `has_sensing` | bool | 31,818 | True if the week has at least one sensing day. |
| 36 | `n_sensing_days` | int8 | 31,818 | Days in the week with any of the six features present (0-7). |
| 37 | `sleep_duration_mean` | float64 | 31,785 | Weekly mean of sleep_duration (hours). |
| 38 | `unlock_duration_ep_0_mean` | float64 | 31,785 | Weekly mean of phone-unlock time (seconds per day). |
| 39 | `unlock_num_ep_0_mean` | float64 | 31,785 | Weekly mean of the number of unlocks per day. |
| 40 | `act_still_ep_0_mean` | float64 | 31,785 | Weekly mean of still (sedentary) time (seconds per day). |
| 41 | `loc_dist_ep_0_mean` | float64 | 26,022 | Weekly mean of distance travelled (metres per day); not capped. |
| 42 | `loc_visit_num_ep_0_mean` | float64 | 27,199 | Weekly mean of locations visited per day. |
| 43 | `n_days_sleep_duration` | int8 | 31,818 | Days with a sleep value. |
| 44 | `n_days_unlock_duration_ep_0` | int8 | 31,818 | Days with an unlock-time value. |
| 45 | `n_days_unlock_num_ep_0` | int8 | 31,818 | Days with an unlock-count value. |
| 46 | `n_days_act_still_ep_0` | int8 | 31,818 | Days with a still-time value. |
| 47 | `n_days_loc_dist_ep_0` | int8 | 31,818 | Days with a distance value. |
| 48 | `n_days_loc_visit_num_ep_0` | int8 | 31,818 | Days with a locations-visited value. |
| 49 | `quality_activity_mean` | float64 | 31,785 | Weekly mean of quality_activity (hours of activity data per day, max 24). |
| 50 | `quality_loc_mean` | float64 | 31,785 | Weekly mean of quality_loc (hours of location data per day, max 24). |
| 51 | `n_days_quality_activity_gt0` | int8 | 31,818 | Days with quality_activity > 0. |
| 52 | `n_days_quality_loc_gt0` | int8 | 31,818 | Days with quality_loc > 0. |
| 53 | `on_campus` | Int8 | 25,582 | 1 if at least half of the days with location evidence are on-campus days, 0 if fewer, empty if none. |
| 54 | `on_campus_share` | float64 | 25,582 | on_campus_days / on_campus_known_days. |
| 55 | `on_campus_days` | int8 | 31,818 | Days within 5 miles of campus all day or with time at a campus place. |
| 56 | `on_campus_known_days` | int8 | 31,818 | Days with location evidence (on or off). |
| 57 | `within_5mi_all_day_days` | int8 | 31,818 | Days whose maximum distance from campus is at most 5 miles. |
| 58 | `flag_week_ge4_sensing_days` | bool | 31,818 | Inclusion flag: n_sensing_days >= 4. |
| 59 | `n_answered_weeks_person` | int16 | 31,818 | Person-level number of weeks with a PHQ-4 answer. |
| 60 | `flag_person_ge52_answered_weeks` | bool | 31,818 | Inclusion flag: person has >= 52 answered weeks. |
| 61 | `flag_person_ge104_answered_weeks` | bool | 31,818 | Inclusion flag: person has >= 104 answered weeks. |
| 62 | `in_demographics` | bool | 31,818 | True if the uid has a row in the demographics file (gender and race are not copied into the table). |

## Column dictionary: `person_day.parquet`

One row per uid and day of daily sensing.

| # | Column | Type | Non-missing | Meaning |
|---|---|---|---|---|
| 1 | `uid` | object | 216,065 | Dataset participant ID. |
| 2 | `day` | datetime64[ns] | 216,065 | Calendar date of the sensing row. |
| 3 | `week_start` | datetime64[ns] | 216,065 | Monday of the ISO week. |
| 4 | `is_ios` | int8 | 216,065 | 1 = iPhone, 0 = Android (daily flag from the file). |
| 5 | `platform_switch_day` | bool | 216,065 | True on the first day on the other platform. |
| 6 | `sleep_duration` | float64 | 216,065 | Sleep duration, hours. |
| 7 | `unlock_duration_ep_0` | float64 | 216,065 | Phone-unlock time, seconds, full day. |
| 8 | `unlock_num_ep_0` | int64 | 216,065 | Number of unlocks, full day. |
| 9 | `act_still_ep_0` | int64 | 216,065 | Still time, seconds, full day. |
| 10 | `loc_dist_ep_0` | float64 | 172,565 | Distance travelled, metres, full day. |
| 11 | `loc_visit_num_ep_0` | float64 | 174,881 | Locations visited, full day. |
| 12 | `quality_activity` | int64 | 216,065 | Hours of activity data (max 24). |
| 13 | `quality_loc` | int64 | 216,065 | Hours of location data (max 24). |
| 14 | `loc_max_dis_from_campus_ep_0` | float64 | 170,439 | Largest distance from campus during the day, metres. |
| 15 | `campus_place_hours` | float64 | 215,213 | Sum of time at the nine labelled campus places, hours (categories overlap; can exceed 24). |
| 16 | `on_campus_day` | Int8 | 170,439 | 1 on campus at some point, 0 away all day, empty without location evidence. |
| 17 | `within_5mi_all_day` | Int8 | 170,439 | 1 if the maximum distance is at most 5 miles, 0 if above, empty if missing. |

## Column dictionary: `phq4_answers.parquet`

One row per answered PHQ-4 (all answers, including second and later answers within a week).

| # | Column | Type | Non-missing | Meaning |
|---|---|---|---|---|
| 1 | `uid` | object | 35,348 | Dataset participant ID. |
| 2 | `date` | datetime64[ns] | 35,348 | Date of the answer (at most one per person and day). |
| 3 | `week_start` | datetime64[ns] | 35,348 | Monday of the ISO week. |
| 4 | `phq4_1` | int8 | 35,348 | Item 1, nervous or anxious (0-3). |
| 5 | `phq4_2` | int8 | 35,348 | Item 2, cannot stop worrying (0-3). |
| 6 | `phq4_3` | int8 | 35,348 | Item 3, down or depressed (0-3). |
| 7 | `phq4_4` | int8 | 35,348 | Item 4, little interest or pleasure (0-3). |
| 8 | `phq4_anx` | int8 | 35,348 | Items 1 + 2. |
| 9 | `phq4_dep` | int8 | 35,348 | Items 3 + 4. |
| 10 | `phq4_total` | int8 | 35,348 | Sum of the four items (recomputed). |
| 11 | `phq4_score_stored` | float64 | 35,348 | Total as stored in the file. |
| 12 | `stored_total_mismatch` | bool | 35,348 | True if the stored total differs from the item sum. |

## Source

Nepal S, Liu W, Pillai A, Wang W, Vojdanovski V, Huckins JF, Rogers C, Meyer ML, Campbell AT. 2024. Capturing the
College Experience: A Four-Year Mobile Sensing Study of Mental Health, Resilience, and Behavior of College Students
during the Pandemic. Proc. ACM Interact. Mob. Wearable Ubiquitous Technol. 8(1), Article 38.
https://doi.org/10.1145/3643501
