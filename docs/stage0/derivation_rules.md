# Derivation rules for calendar and context fields

Date: 2026-11-22. Applies to `data/derived/person_week.parquet` and `person_day.parquet`, built by
`src/pnstudy/data/build_person_week.py`. All counts below were produced by that build.

The archive holds no term, cohort, class-year, on-campus or operating-system-version field. Each one is derived as
described here. Every rule is a choice the plan does not fix; section 9 lists them for the pre-registration.
Constants live at the top of the build script.

## 1. Week

- A week is an ISO calendar week, Monday to Sunday. `week_start` is the Monday; `iso_year` and `iso_week` are stored.
- `study_week` is 0 in the person's first week with any PHQ-4 answer or any sensing day, and counts ISO weeks from there.
- The table has one row per uid and week with at least one PHQ-4 answer or at least one sensing day: 31,818 rows,
  220 uid, 252 distinct weeks from 2017-09-04 to 2022-06-27.

## 2. Academic calendar (`data/derived/calendar_terms.csv`)

Source. Dartmouth Registrar "Key Dates Academic Calendar" pages, one per academic year
(`https://www.dartmouth.edu/reg/calendar/academic/17-18.html` to `21-22.html`, and `22_23.html` for summer 2022).
On 2026-11-22 these URLs redirect to the Registrar's home page, and the live Registrar site lists calendars from 2023-24
on. The dates were therefore taken from the page text that a web search returned for those URLs. They were
cross-checked against four Dartmouth "Five Year Calendar" PDFs fetched directly from `www.dartmouth.edu/cse/leftcol/`
(issued Aug 2017, Sep 2018, Aug 2019, Feb 2020): 105 of 122 entries agree to the day. The 17 that differ are projections
made at least a year ahead and later revised (winter 2019, spring 2020), or the pandemic changes to fall 2020 exams
and winter 2021, which the Registrar pages mark as revised. Weekdays printed on the Registrar pages match the dates.
No date was guessed and no term field is empty.

| Term | Season | Classes begin | Classes end | Exams begin | Exam period ends |
|---|---|---|---|---|---|
| 2017X | summer | 2017-06-22 | 2017-08-23 | 2017-08-26 | 2017-08-29 |
| 2017F | fall | 2017-09-11 | 2017-11-14 | 2017-11-17 | 2017-11-22 |
| 2018W | winter | 2018-01-03 | 2018-03-06 | 2018-03-09 | 2018-03-13 |
| 2018S | spring | 2018-03-26 | 2018-05-30 | 2018-06-01 | 2018-06-05 |
| 2018X | summer | 2018-06-21 | 2018-08-22 | 2018-08-25 | 2018-08-28 |
| 2018F | fall | 2018-09-12 | 2018-11-13 | 2018-11-16 | 2018-11-21 |
| 2019W | winter | 2019-01-03 | 2019-03-06 | 2019-03-09 | 2019-03-13 |
| 2019S | spring | 2019-03-25 | 2019-05-29 | 2019-05-31 | 2019-06-04 |
| 2019X | summer | 2019-06-20 | 2019-08-21 | 2019-08-24 | 2019-08-27 |
| 2019F | fall | 2019-09-16 | 2019-11-19 | 2019-11-22 | 2019-11-27 |
| 2020W | winter | 2020-01-06 | 2020-03-06 | 2020-03-09 | 2020-03-13 |
| 2020S | spring | 2020-03-30 | 2020-06-03 | 2020-06-05 | 2020-06-09 |
| 2020X | summer | 2020-06-25 | 2020-08-26 | 2020-08-29 | 2020-09-01 |
| 2020F | fall | 2020-09-14 | 2020-11-17 | 2020-11-30 | 2020-12-04 |
| 2021W | winter | 2021-01-07 | 2021-03-10 | 2021-03-13 | 2021-03-17 |
| 2021S | spring | 2021-03-29 | 2021-06-02 | 2021-06-04 | 2021-06-08 |
| 2021X | summer | 2021-06-24 | 2021-08-25 | 2021-08-28 | 2021-08-31 |
| 2021F | fall | 2021-09-13 | 2021-11-16 | 2021-11-19 | 2021-11-24 |
| 2022W | winter | 2022-01-04 | 2022-03-08 | 2022-03-11 | 2022-03-15 |
| 2022S | spring | 2022-03-28 | 2022-06-01 | 2022-06-03 | 2022-06-07 |
| 2022X | summer | 2022-06-23 | 2022-08-24 | 2022-08-27 | 2022-08-30 |

Events in the same file (`row_type = event`):

| Date | Label | Source |
|---|---|---|
| 2020-03-12 | remote_spring_announced | https://home.dartmouth.edu/news/2020/03/classes-shifted-remote-instruction-covid-19-precaution |
| 2020-03-13 | paper_pre_covid_end | https://doi.org/10.1145/3643501 |
| 2020-03-17 | remote_full_spring_announced | https://home.dartmouth.edu/news/2020/03/provost-all-spring-term-classes-be-conducted-remotely |
| 2020-03-30 | first_remote_classes | https://www.dartmouth.edu/reg/calendar/academic/19-20.html |
| 2020-04-20 | remote_summer_announced | https://home.dartmouth.edu/news/2020/04/provost-summer-classes-will-continue-remotely |
| 2021-06-13 | commencement_class_of_2021 | https://www.dartmouth.edu/reg/calendar/academic/20-21.html |
| 2021-08-01 | full_access_level | https://www.dartmouth.edu/osp/about/news_updates/research_covid.php |
| 2021-09-13 | return_in_person_classes | https://www.dartmouth.edu/reg/calendar/academic/21-22.html |
| 2022-06-12 | commencement_class_of_2022 | https://www.dartmouth.edu/reg/calendar/academic/21-22.html |

Day phases.

- `in_term`: first to last day of classes.
- `exam`: the day after classes end to the last day of the final examination period (includes pre-examination break days).
- `break`: every other day. A break belongs to the term before it.

Week fields.

- `term_phase` is the phase that holds most of the week's seven days; ties go exam, then in_term, then break.
  `days_in_term`, `days_exam` and `days_break` store the day counts so the rule can be changed.
- `term` is the term of those days, written as year plus F, W, S or X (X = summer), for example `2019F`.
  `term_season` is fall, winter, spring or summer.
- `week_of_term` is 1 in the ISO week holding the first day of classes; empty in break weeks.
- Result: 173 in-term weeks, 21 exam weeks and 58 break weeks. Each term gives 9 in-term weeks and 1 exam
  week, except fall 2020 (3 exam-phase weeks: classes ended 17 Nov, exams ran 30 Nov to 4 Dec).

Limits. The calendar says what the college was doing, not what a given student was doing. Dartmouth students choose
which terms to attend, and the files hold no enrolment field. Summer weeks are in-term by the calendar although
usually only second-year students attend ("sophomore summer": summer 2019 for the 2017 cohort; summer 2020 for the
2018 cohort was taught remotely).

## 3. Period: `pre_remote`, `remote`, `post_return`

- `pre_remote`: `week_start` before 16 March 2020.
- `remote`: `week_start` from 16 March 2020 to 6 September 2021.
- `post_return`: `week_start` on or after 13 September 2021 (first day of in-person fall classes, a Monday).
- `period_boundary_week` marks the week of 9 to 15 March 2020 (169 person-weeks). It is labelled `pre_remote`,
  holds Dartmouth's 12 March announcement and the paper's 13 March cut, and can be dropped in sensitivity runs.

These cuts follow Nepal et al. 2024, who use Pre-COVID (September 2017 to 13 March 2020), During-COVID (13 March 2020
to 12 September 2021, "when classes were remote") and Return to campus (13 September 2021 to 15 June 2022). Dartmouth's
own dates: remote spring announced 12 March 2020, whole term remote announced 17 March, first remote classes
30 March 2020, "full access" level 1 August 2021, in-person fall classes 13 September 2021.
Result: 132 / 78 / 42 calendar weeks and 18,413 / 10,843 / 2,562 person-weeks.

## 4. Cohort

- `cohort` = 2017 if the person's first record (earliest general-survey row or sensing day) is before 1 September 2018,
  otherwise 2018. The 2017 cohort is the class of 2021; the 2018 cohort is the class of 2022.
- `cohort_fit` = `fall_window` if that first record lies in September to December of the cohort year, otherwise
  `outside_fall_window`.

| Cohort | People | In the fall window | Outside it |
|---|---|---|---|
| 2017 | 107 | 106 | 1 (first record January 2018) |
| 2018 | 113 | 112 | 1 (first record March 2019) |

Two people fit neither fall window. Among the 218 people with a PHQ-4 answer the `cohort` column gives 106 / 112; the two
uid with no PHQ-4 answer fall one in each cohort (1 and 1). The plan's 105 / 113 comes from a different rule, the date of
the first PHQ-4 answer split at 1 September 2018 (105 / 113): 1 person has a first record before that date but a first
PHQ-4 answer after it. The paper reports 104 and 113.

## 5. Class year and academic year

- `acad_year` (for example `2019-20`) changes in the ISO week that holds the first day of fall classes. The first study
  week (4 to 10 September 2017) is counted in 2017-18.
- `class_year` = academic-year start minus cohort plus 1, never below 1. The summer after a year stays in that year.
  Values above 4 mean the person is past the fourth academic year.
- `post_commencement` marks weeks after the cohort's commencement (13 June 2021; 12 June 2022): 189 person-weeks.

Person-weeks by class year and cohort:

| Class year | Cohort 2017 | Cohort 2018 |
|---|---|---|
| 1 | 4,573 | 5,008 |
| 2 | 4,544 | 4,518 |
| 3 | 3,965 | 4,025 |
| 4 | 2,623 | 2,521 |
| 5 | 41 | 0 |

People with at least one row, by academic year and cohort:

| Academic year | Cohort 2017 | Cohort 2018 |
|---|---|---|
| 2017-18 | 106 | 0 |
| 2018-19 | 94 | 113 |
| 2019-20 | 90 | 106 |
| 2020-21 | 80 | 98 |
| 2021-22 | 2 | 75 |

## 6. On-campus flag

Inputs, both from the daily sensing file: `loc_max_dis_from_campus_ep_0` (largest distance from campus during the day,
metres) and the time at nine labelled campus places (food, health, leisure, other dorm, own dorm, social, study,
workout, worship). `loc_home_dur` is left out because it means the family home when the student is away.

Day rule (`on_campus_day` in the person-day table).

- 1 if the day's maximum distance from campus is at most 8,046.72 m (5 miles, the radius Nepal et al. use), or if any
  time was logged at a labelled campus place.
- 0 if the maximum distance is above 5 miles and no time was logged at a campus place.
- Empty if there is no distance value and no campus-place time (no location evidence).
- `within_5mi_all_day` stores the distance test alone, which is the paper's rule applied to the daily maximum.

| Person-days | Campus-place time > 0 | No campus-place time |
|---|---|---|
| Max distance <= 5 miles | 74,424 (on) | 4,093 (on) |
| Max distance > 5 miles | 9,093 (on: travel or day trip) | 82,829 (off) |
| No distance value | 0 | 45,626 (unknown) |

The two signals agree on 92.3% of the days that have a distance value. The distance distribution is bimodal
(41% of values at or under 1 km, 50% over 50 km), so the flag is not sensitive to the radius.

Week rule (`on_campus` in the person-week table).

- `on_campus_known_days` = days with a 0 or 1; `on_campus_days` = days with a 1; `on_campus_share` = their ratio.
- `on_campus` = 1 if the share is at least 0.5, 0 if below, empty if the week has no day with location evidence.
- Of the known weeks, 10,865 have no on-campus day, 11,042 have only on-campus days, and 3,675 are mixed.

Coverage. The flag is known for 25,582 of 31,785 person-weeks with sensing (80.5%); 13,094 of them (51.2%) are
on campus. Coverage falls over the study: 88.4% pre-remote, 71.2% remote, 62.5% post-return.

Share of known weeks that are on campus (context check; no symptom data involved):

| Period | In term | Exam | Break |
|---|---|---|---|
| pre_remote | 77.4% of 10,921 | 77.7% of 1,307 | 11.8% of 4,052 |
| remote | 29.1% of 5,291 | 21.8% of 788 | 14.4% of 1,630 |
| post_return | 94.2% of 1,088 | 86.7% of 113 | 20.2% of 392 |

Sensitivity of the week flag to the radius (25,582 known weeks):

| Radius | On-campus weeks | Weeks that change against 5 miles |
|---|---|---|
| 2 km | 12,824 | 270 |
| 5 km | 12,920 | 174 |
| 8.05 km | 13,094 | 0 |
| 20 km | 13,264 | 170 |
| 50 km | 13,407 | 313 |

## 7. Platform and operating-system releases

- `is_ios` (week) = the more frequent daily value in the week; a tie takes the last day. `is_ios_mixed_week` marks weeks
  holding both values (5 weeks).
- `platform_switch` marks the week holding the first day on the other platform (15 weeks in 14 people; 13 people
  switched once and 1 twice). `platform_group` (ios_only 185, android_only 21, switcher 14) and `n_platform_switches`
  are person-level.
- There is no version field. `data/derived/os_releases.csv` lists the major releases between September 2017 and
  June 2022 so that release-date jumps can be tested on dates alone. It is not joined into the tables.

| Platform | Version | Release date | Basis of the date | Source |
|---|---|---|---|---|
| iOS | 11 | 2017-09-19 | primary | https://www.apple.com/newsroom/2017/09/ios-11-available-tomorrow/ |
| iOS | 12 | 2018-09-17 | primary | https://www.apple.com/newsroom/2018/09/ios-12-is-available-today/ |
| iOS | 13 | 2019-09-19 | primary | https://www.apple.com/newsroom/2019/09/apple-introduces-dual-camera-iphone-11/ |
| iOS | 14 | 2020-09-16 | primary | https://www.apple.com/newsroom/2020/09/ios-14-is-available-today/ |
| iOS | 15 | 2021-09-20 | primary | https://www.apple.com/newsroom/2021/09/ios-15-is-available-today/ |
| Android | 8.1 | 2017-12-05 | primary page; day from secondary | https://android-developers.googleblog.com/2017/12/welcoming-android-81-oreo-and-android.html |
| Android | 9 | 2018-08-06 | primary page; day from secondary | https://android-developers.googleblog.com/2018/08/introducing-android-9-pie.html |
| Android | 10 | 2019-09-03 | primary page; day from the study paper | https://android-developers.googleblog.com/2019/09/welcoming-android-10.html |
| Android | 11 | 2020-09-08 | primary | https://android-developers.googleblog.com/2020/09/android11-final-release.html |
| Android | 12 | 2021-10-04 | primary page; day from secondary | https://android-developers.googleblog.com/2021/10/android-12-is-live-in-aosp.html |
| Android | 12L | 2022-03-07 | primary page; day from secondary | https://android-developers.googleblog.com/2022/03/second-preview-android-13.html |

For the 5 rows marked other than "primary", the primary page announces the release but the page text retrieved
carried no explicit day; the day comes from the secondary source named in the `source_note` column. The Pixel rollout
date of Android 12 was not found on a primary page and is left out. A release date is when an update became
available, not when a participant's phone installed it.

## 8. Survey and sensing fields

- PHQ-4 totals are recomputed from the four items (0 to 3 each). Anxiety = items 1 + 2; depression = items 3 + 4.
  Each item asks about the last two weeks.
- A week's primary value is its first answer by date (`phq4_total_first`, `phq4_anx_first`, `phq4_dep_first`,
  `date_first_answer`); `phq4_total_mean_week` is the mean over the week's answers; `n_phq4_answers` is their number.
- `stored_total_mismatch` is true if any answer of the week has a stored total different from the item sum;
  `stored_total_mismatch_first` refers to the first answer. `phq4_score_stored_first` keeps the stored value.
- Weekly sensing values are plain means over the days with a value. `n_days_<feature>` counts those days.
  `n_sensing_days` counts days with any of the six features. No value is capped, transformed or removed.
- Inclusion rules are flags, never filters: `flag_week_ge4_sensing_days` (30,925 of 31,818 weeks),
  `flag_person_ge52_answered_weeks` (178 people), `flag_person_ge104_answered_weeks` (136 people).
  24,106 of 24,405 answered weeks have at least 4 sensing days.

## 9. Definitions the plan does not fix (for the pre-registration)

1. Week unit: ISO calendar week (Monday start). The plan's thresholds (178 people with >= 52 answered weeks, 136 with >= 104) reproduce only with this unit; Sunday-start weeks give 181 and 140, person-relative 7-day blocks give 177 and 134.
2. Which answer stands for a week with two or more answers (35.1% of answered weeks): the first answer is stored as the primary value, the weekly mean alongside; the plan does not say first, last or mean.
3. PHQ-4 total: recomputed from the four items for all rows. 182 stored totals differ, 15 of them by 4-6 points (the plan says 1-3). Whether the published benchmarks used the stored total is not known; the stored value is kept.
4. Denominator of 'share of weeks answered': first-to-last answered ISO week gives a median of 74.4%; days between first and last answer / 7 gives 75.3% (plan: 75%). Neither covers weeks after a person's last answer.
5. Cohort: assigned from the first record (survey-file row or sensing day), split at 1 Sep 2018 (107 / 113 of 220 uid; 106 / 112 of the 218 with a PHQ-4 answer). Splitting by the first PHQ-4 answer date instead gives the plan's 105 / 113; 1 person differs between the two rules. Two people start outside Sep-Dec (Jan 2018, Mar 2019) and are assigned by the split but flagged. The paper reports 104 / 113.
6. Who counts as a participant: 220 uid in the files, 218 with a PHQ-4 answer, 216 with demographics, 215 enrolled per the paper. Two uid have no PHQ-4, no demographics and <= 30 sensing days. The pre-registration should name the analysis set (suggested: the 218, with the answered-weeks flags).
7. Class year: increments in the ISO week holding the first day of fall classes; the summer after a year belongs to that year; class_year 5 = after the fourth academic year (41 person-weeks). 189 person-weeks fall after the cohort's commencement (flag post_commencement); keep or drop is not fixed.
8. Term and phase are calendar facts, not enrolment: the files hold no D-Plan, so an off-term cannot be told from an on-term except through the on-campus flag. Summer weeks are 'in_term' by the calendar although only sophomores are normally enrolled.
9. Term phase of a week: the phase holding most of its seven days (ties: exam > in_term > break). 'exam' runs from the day after classes end to the end of the examination period, so it includes pre-examination break days and, in fall 2020, the gap of 18-29 Nov before exams on 30 Nov-4 Dec. A break week belongs to the term before it.
10. Period boundaries follow Nepal et al. 2024: pre-remote up to the week of 9-15 Mar 2020 (flagged as a boundary week; it holds the 12 Mar announcement and the paper's 13 Mar cut), remote from 16 Mar 2020, post-return from 13 Sep 2021. Alternatives: first remote classes on 30 Mar 2020; 'full access' on 1 Aug 2021. Part of the cohort was back on campus under remote teaching from fall 2020.
11. On-campus day: daily maximum distance from campus <= 5 miles (8,047 m, the paper's radius) or any time at a labelled campus place. Week: on campus if >= half of the days with location evidence are on-campus days. Thresholds of 2-50 km change 170-313 of 25,582 weeks.
12. On-campus flag coverage: known for 80.5% of person-weeks with sensing (88.4% pre-remote, 71.2% remote, 62.5% post-return). How weeks with unknown status enter Module E (drop, impute from neighbours, or separate class) is not fixed.
13. Valid sensing day: any of the six features non-missing, which is true of every sensing row. Stricter options are stored but not applied: quality_activity > 0 (fails on 1.65% of days), unlock time > 0 (fails on 1.73%), quality_loc > 0 (fails on 19.1%).
14. Minimum days per feature per week: the plan's rule is >= 4 sensing days per week (flag). Distance and locations visited are missing on about 20% of days, so a week can pass with fewer than 4 location days: 30,925 weeks pass the rule, 24,735 have >= 4 distance days. A per-feature minimum is not fixed.
15. Outliers: loc_dist_ep_0 reaches 1.2e9 m; 49 person-days exceed the Earth's circumference and 2,942 exceed 1,000 km. No cap, winsorising or transform has been applied; weekly means include these days. A rule (cap, log, or median) is needed before Modules C-F.
16. Weekly platform: mode of the daily flag (5 mixed weeks; ties take the last day). platform_switch marks the week holding the first day on the new platform (15 weeks, 14 people).
17. Operating-system releases can only be tested 'on dates alone': the release date is when an update became available, not when a phone installed it. For Android 12 the AOSP date (4 Oct 2021) is recorded; the Pixel rollout date and other makers' dates are not. 12L is a feature drop; counting it as a release is a choice.
18. The 0-3 class: 71.5% of answers have a total <= 3 and 62.4% a total <= 2. The class boundary used by the published tasks (Feng et al., Gala et al.) must be confirmed before Module A fixes its classes.
19. Day boundary and time zone of `day` are not documented in the archive; dates are used as given.
20. Study-week index is 0 in the first ISO week with any PHQ-4 answer or sensing day; 33 answered weeks have no sensing and 7,413 sensing weeks have no answer.
