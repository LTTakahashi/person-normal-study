#!/usr/bin/env python
"""Rebuild the person-by-week and person-by-day tables of the College Experience Study.

Project: "Does a personal baseline expire?" (four-year audit of Nepal et al. 2024,
Proc. ACM IMWUT 8(1), doi:10.1145/3643501).

Usage
-----
    python build_person_week.py --archive /path/to/archive.zip --out data/derived \
        [--calendar data/derived/calendar_terms.csv]

Writes into --out
    person_week.parquet    one row per uid x ISO week with any PHQ-4 answer or any sensing day
    person_day.parquet     one row per uid x day of daily sensing (slim columns)
    phq4_answers.parquet   one row per answered PHQ-4 (all answers, not only the week's first)
    stage0_counts.csv      aggregate structural counts (no person-level rows)
    build_summary.csv      aggregate row/column/people counts of the three tables

Rules built into this script
----------------------------
* Only Readme.md, Demographics/, EMA/ and Sensing/ members of the archive are opened.
  Any member under "Raw Sensing/" (call, SMS, running_apps, unlock logs) raises an error.
* STRUCTURE ONLY. The script computes counts, dates, coverage and weekly averages. It computes
  no correlation, no variance share, no model score (pre-registration gate).
* Nothing is deleted. Inclusion rules are stored as flag columns.
* person_week / person_day / phq4_answers hold person-level rows: keep them in the project
  folder; never post them or attach them to a report.
* Only the dataset's own uid is used; no outside person-level source is joined.
"""
from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- constants
FEATURES = {  # pre-fixed in the plan (the six features the study team analysed in 2020)
    "sleep_duration": "sleep duration, hours",
    "unlock_duration_ep_0": "phone-unlock time, seconds, full day",
    "unlock_num_ep_0": "number of unlocks, full day",
    "act_still_ep_0": "sedentary (still) time, seconds, full day",
    "loc_dist_ep_0": "distance travelled, metres, full day",
    "loc_visit_num_ep_0": "locations visited, full day",
}
FEATS = list(FEATURES)
CAMPUS_PLACES = [  # labelled campus places; loc_home_dur is left out (it is the family home when away)
    "loc_food_dur", "loc_health_dur", "loc_leisure_dur", "loc_other_dorm_dur", "loc_self_dorm_dur",
    "loc_social_dur", "loc_study_dur", "loc_workout_dur", "loc_worship_dur",
]
CAMPUS_DIST = "loc_max_dis_from_campus_ep_0"
QUALITY = ["quality_activity", "quality_loc"]
SENSING_USECOLS = ["uid", "day", "is_ios"] + FEATS + [CAMPUS_DIST] + QUALITY + CAMPUS_PLACES
PHQ_ITEMS = ["phq4-1", "phq4-2", "phq4-3", "phq4-4"]  # 1-2 anxiety, 3-4 depression, 0-3 each

ON_CAMPUS_RADIUS_M = 8046.72          # 5 miles, the radius used by Nepal et al. 2024 (section 7)
ON_CAMPUS_WEEK_SHARE = 0.5            # week is on campus if >= half of its known days are
COHORT_SPLIT = pd.Timestamp("2018-09-01")
PERIOD_REMOTE_FROM = pd.Timestamp("2020-03-16")   # first Monday after 13 March 2020 (paper boundary)
PERIOD_BOUNDARY_WEEK = pd.Timestamp("2020-03-09")  # week holding 12/13 March 2020
PERIOD_RETURN_FROM = pd.Timestamp("2021-09-13")   # fall 2021 classes begin, in person (a Monday)
MIN_SENSING_DAYS_WEEK = 4
ALLOWED_PREFIXES = ("Readme.md", "Demographics/", "EMA/", "Sensing/")
FORBIDDEN_PREFIX = "Raw Sensing/"

# Stage 0 values reported in the plan PDF (pages 4-5), kept here so the check is reproducible.
PDF = {
    "demographics_people": "216", "person_days": "216,065", "sensing_columns": "651",
    "date_first": "2017-09-07", "date_last": "2022-07-04", "phq4_rows": "35,348",
    "mismatch_n": "182", "mismatch_range": "1 to 3 points", "multi_answer_weeks": "30% to 41%, falling over the years",
    "median_share_weeks": "75%", "people_any": "218", "people_ge52": "178", "people_ge104": "136",
    "start_fall_2017": "105", "start_fall_2018": "113", "ios_only": "185", "android_only": "21",
    "switched": "14 (once or twice)", "always_present": "every day", "loc_present": "about 80% of days",
    "share_zero": "34%", "share_0_3": "71.5%",
}


# --------------------------------------------------------------------------- reading
def _open(z: zipfile.ZipFile, member: str):
    """Open one archive member, refusing anything under Raw Sensing/."""
    if member.startswith(FORBIDDEN_PREFIX) or not member.startswith(ALLOWED_PREFIXES):
        raise PermissionError(f"member not allowed by the data rules: {member!r}")
    return z.open(member)


def monday(d):
    """Monday of the ISO week holding each date."""
    d = pd.to_datetime(d)
    if isinstance(d, pd.Timestamp):
        return (d - pd.Timedelta(days=d.weekday())).normalize()
    return (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.normalize()


def read_archive(archive: Path, chunksize: int = 20000) -> dict:
    out = {}
    with zipfile.ZipFile(archive) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        out["n_archive_files"] = len(names)
        out["n_license_like_names"] = sum(any(k in n.lower() for k in ("licen", "terms", "copying")) for n in names)
        with _open(z, "Sensing/sensing.csv") as f:
            header = io.TextIOWrapper(f, encoding="utf-8").readline().rstrip("\r\n").split(",")
        out["n_sensing_columns"] = len(header)
        missing = [c for c in SENSING_USECOLS if c not in header]
        if missing:
            raise KeyError(f"sensing.csv lacks expected columns: {missing}")
        parts = []
        with _open(z, "Sensing/sensing.csv") as f:
            for ch in pd.read_csv(f, usecols=SENSING_USECOLS, chunksize=chunksize, dtype={"uid": str}):
                parts.append(ch[SENSING_USECOLS])
        out["sensing"] = pd.concat(parts, ignore_index=True)
        with _open(z, "EMA/general_ema.csv") as f:
            out["ema"] = pd.read_csv(f, dtype={"uid": str})
        with _open(z, "Demographics/demographics.csv") as f:
            out["demo_uids"] = set(pd.read_csv(f, usecols=["uid"], dtype={"uid": str}).uid)
        with _open(z, "Sensing/steps.csv") as f:
            out["steps_uids"] = set(pd.read_csv(f, usecols=["uid"], dtype={"uid": str}).uid)
        with _open(z, "EMA/covid_ema.csv") as f:
            out["covid_uids"] = set(pd.read_csv(f, usecols=["uid"], dtype={"uid": str}).uid)
    return out


def load_calendar(path: Path):
    cal = pd.read_csv(path, dtype=str).fillna("")
    terms = cal[cal.row_type == "term"].copy()
    for c in ["classes_begin", "classes_end", "exam_begin", "exam_end"]:
        terms[c] = pd.to_datetime(terms[c])
    terms = terms.sort_values("classes_begin").reset_index(drop=True)
    assert (terms.classes_begin < terms.classes_end).all() and (terms.classes_end < terms.exam_end).all()
    assert (terms.exam_end.iloc[:-1].values < terms.classes_begin.iloc[1:].values).all(), "terms overlap"
    events = cal[cal.row_type == "event"].copy()
    events["event_date"] = pd.to_datetime(events["event_date"])
    return terms, events


# --------------------------------------------------------------------------- derivations
def derive_person_day(sen: pd.DataFrame) -> pd.DataFrame:
    d = sen.copy()
    d["day"] = pd.to_datetime(d["day"].astype(str), format="%Y%m%d")
    assert not d.duplicated(["uid", "day"]).any(), "duplicate uid-day rows in sensing"
    d["week_start"] = monday(d["day"])
    d["campus_place_hours"] = d[CAMPUS_PLACES].sum(axis=1, min_count=1)
    at_place = d["campus_place_hours"] > 0
    near = d[CAMPUS_DIST] <= ON_CAMPUS_RADIUS_M
    far = d[CAMPUS_DIST] > ON_CAMPUS_RADIUS_M
    # 1 = on campus at some point of the day; 0 = away all day; <NA> = no location evidence
    on = pd.Series(pd.NA, index=d.index, dtype="Int8")
    on[at_place | near] = 1
    on[far & ~at_place] = 0
    d["on_campus_day"] = on
    strict = pd.Series(pd.NA, index=d.index, dtype="Int8")   # the paper's rule on the daily maximum
    strict[near] = 1
    strict[far] = 0
    d["within_5mi_all_day"] = strict
    d["any_feature_present"] = d[FEATS].notna().any(axis=1)
    d = d.sort_values(["uid", "day"]).reset_index(drop=True)
    prev = d.groupby("uid")["is_ios"].shift(1)
    d["platform_switch_day"] = prev.notna() & (prev != d["is_ios"])
    d["is_ios"] = d["is_ios"].astype("int8")
    keep = ["uid", "day", "week_start", "is_ios", "platform_switch_day"] + FEATS + QUALITY + [
        CAMPUS_DIST, "campus_place_hours", "on_campus_day", "within_5mi_all_day", "any_feature_present"]
    return d[keep]


def derive_phq4(ema: pd.DataFrame) -> pd.DataFrame:
    e = ema.copy()
    e["date"] = pd.to_datetime(e["day"].astype(str), format="%Y%m%d")
    any_item = e[PHQ_ITEMS].notna().any(axis=1)
    all_item = e[PHQ_ITEMS].notna().all(axis=1)
    a = e.loc[all_item, ["uid", "date"] + PHQ_ITEMS + ["phq4_score"]].copy()
    a.attrs["n_rows_any_item"] = int(any_item.sum())
    a.attrs["n_rows_all_items"] = int(all_item.sum())
    assert not a.duplicated(["uid", "date"]).any()
    assert a[PHQ_ITEMS].isin([0, 1, 2, 3]).all().all(), "PHQ-4 item outside 0-3"
    a = a.rename(columns={"phq4-1": "phq4_1", "phq4-2": "phq4_2", "phq4-3": "phq4_3", "phq4-4": "phq4_4",
                          "phq4_score": "phq4_score_stored"})
    items = ["phq4_1", "phq4_2", "phq4_3", "phq4_4"]
    a[items] = a[items].astype("int8")
    a["phq4_anx"] = (a.phq4_1 + a.phq4_2).astype("int8")
    a["phq4_dep"] = (a.phq4_3 + a.phq4_4).astype("int8")
    a["phq4_total"] = (a.phq4_anx + a.phq4_dep).astype("int8")      # RECOMPUTED from the four items
    a["stored_total_mismatch"] = a.phq4_score_stored != a.phq4_total
    a["week_start"] = monday(a["date"])
    a = a.sort_values(["uid", "date"]).reset_index(drop=True)
    return a[["uid", "date", "week_start"] + items + ["phq4_anx", "phq4_dep", "phq4_total",
                                                       "phq4_score_stored", "stored_total_mismatch"]]


def week_calendar(week_starts: pd.DatetimeIndex, terms: pd.DataFrame) -> pd.DataFrame:
    """Term, phase and week-of-term for each ISO week (calendar only, not enrolment)."""
    ws = pd.DatetimeIndex(sorted(set(week_starts)))
    days = pd.date_range(ws.min(), ws.max() + pd.Timedelta(days=6), freq="D")
    term = np.full(len(days), "", dtype=object)
    phase = np.full(len(days), "break", dtype=object)
    for _, r in terms.iterrows():
        after = days >= r.classes_begin
        term[after] = r.term                       # the latest term begun; a break belongs to the term before it
        phase[after & (days <= r.classes_end)] = "in_term"
        phase[(days > r.classes_end) & (days <= r.exam_end)] = "exam"   # reading days + exam period
        phase[days > r.exam_end] = "break"
    dd = pd.DataFrame({"day": days, "term": term, "phase": phase})
    assert (dd.term != "").all(), "calendar does not cover the first study days"
    dd["week_start"] = monday(dd["day"])
    cnt = dd.pivot_table(index="week_start", columns="phase", values="day", aggfunc="count", fill_value=0)
    for c in ["in_term", "exam", "break"]:
        if c not in cnt:
            cnt[c] = 0
    # modal phase; ties broken exam > in_term > break
    score = cnt[["exam", "in_term", "break"]].to_numpy() + np.array([0.2, 0.1, 0.0])
    cnt["term_phase"] = np.array(["exam", "in_term", "break"])[score.argmax(axis=1)]
    modal_term = (dd.merge(cnt["term_phase"].reset_index(), on="week_start")
                    .query("phase == term_phase").groupby("week_start").term.agg(lambda s: s.mode().iloc[0]))
    cnt["term"] = modal_term
    cnt = cnt.rename(columns={"in_term": "days_in_term", "exam": "days_exam", "break": "days_break"}).reset_index()
    for c in ["days_in_term", "days_exam", "days_break"]:
        cnt[c] = cnt[c].astype("int8")
    season = dict(zip(terms.term, terms.season))
    cnt["term_season"] = cnt.term.map(season)
    first_week = {r.term: monday(r.classes_begin) for _, r in terms.iterrows()}
    wot = (cnt.week_start - cnt.term.map(first_week)).dt.days // 7 + 1
    cnt["week_of_term"] = wot.where(cnt.term_phase != "break").astype("Int16")
    falls = terms[terms.season == "fall"].sort_values("classes_begin")
    bounds = [monday(d) for d in falls.classes_begin]
    years = [d.year for d in falls.classes_begin]
    idx = np.searchsorted(np.array(bounds, dtype="datetime64[ns]"), cnt.week_start.values, side="right") - 1
    idx = np.clip(idx, 0, None)                    # the few days before the first fall term join that year
    cnt["acad_year_start"] = np.array(years)[idx]
    cnt["acad_year"] = [f"{y}-{str(y + 1)[-2:]}" for y in cnt.acad_year_start]
    cnt["period"] = np.where(cnt.week_start < PERIOD_REMOTE_FROM, "pre_remote",
                             np.where(cnt.week_start < PERIOD_RETURN_FROM, "remote", "post_return"))
    cnt["period_boundary_week"] = cnt.week_start == PERIOD_BOUNDARY_WEEK
    return cnt[["week_start", "term", "term_season", "term_phase", "week_of_term", "days_in_term", "days_exam",
                "days_break", "acad_year", "acad_year_start", "period", "period_boundary_week"]]


def build_person_week(pday: pd.DataFrame, phq: pd.DataFrame, terms: pd.DataFrame, events: pd.DataFrame,
                      demo_uids: set, ema_first: pd.Series) -> pd.DataFrame:
    # ---- survey side: one row per uid x week with >= 1 answer
    g = phq.groupby(["uid", "week_start"], sort=True)
    first = g.first()
    sv = pd.DataFrame({
        "n_phq4_answers": g.size().astype("int16"),
        "date_first_answer": first["date"],
        "phq4_total_first": first["phq4_total"],
        "phq4_anx_first": first["phq4_anx"],
        "phq4_dep_first": first["phq4_dep"],
        "phq4_score_stored_first": first["phq4_score_stored"],
        "phq4_total_mean_week": g["phq4_total"].mean(),
        "stored_total_mismatch_first": first["stored_total_mismatch"],
        "stored_total_mismatch": g["stored_total_mismatch"].any(),
    })
    # ---- sensing side: one row per uid x week with >= 1 sensing day
    gs = pday.groupby(["uid", "week_start"], sort=True)
    se = gs[FEATS].mean().add_suffix("_mean")
    se = se.join(gs[FEATS].count().astype("int8").add_prefix("n_days_"))
    se["n_sensing_days"] = gs["any_feature_present"].sum().astype("int8")
    se["n_sensing_rows"] = gs.size().astype("int8")
    se["quality_activity_mean"] = gs["quality_activity"].mean()
    se["quality_loc_mean"] = gs["quality_loc"].mean()
    se["n_days_quality_activity_gt0"] = gs["quality_activity"].agg(lambda s: (s > 0).sum()).astype("int8")
    se["n_days_quality_loc_gt0"] = gs["quality_loc"].agg(lambda s: (s > 0).sum()).astype("int8")
    ios_mean = gs["is_ios"].mean()
    ios_last = gs["is_ios"].last()
    se["is_ios"] = np.where(ios_mean > 0.5, 1, np.where(ios_mean < 0.5, 0, ios_last)).astype("int8")
    se["is_ios_mixed_week"] = (ios_mean > 0) & (ios_mean < 1)
    se["platform_switch"] = gs["platform_switch_day"].any()
    oc = pday.assign(_on=pday.on_campus_day.astype("float"), _strict=pday.within_5mi_all_day.astype("float"))
    go = oc.groupby(["uid", "week_start"], sort=True)
    se["on_campus_known_days"] = go["_on"].count().astype("int8")
    se["on_campus_days"] = go["_on"].sum().astype("int8")
    se["within_5mi_all_day_days"] = go["_strict"].sum().astype("int8")
    share = se.on_campus_days / se.on_campus_known_days.where(se.on_campus_known_days > 0)
    se["on_campus_share"] = share
    oc_flag = pd.Series(pd.NA, index=se.index, dtype="Int8")
    oc_flag[share.notna() & (share >= ON_CAMPUS_WEEK_SHARE)] = 1
    oc_flag[share.notna() & (share < ON_CAMPUS_WEEK_SHARE)] = 0
    se["on_campus"] = oc_flag

    pw = sv.join(se, how="outer").reset_index()
    assert not pw.duplicated(["uid", "week_start"]).any()
    pw["n_phq4_answers"] = pw.n_phq4_answers.fillna(0).astype("int16")
    for c in ["n_sensing_days", "n_sensing_rows", "on_campus_known_days", "on_campus_days", "within_5mi_all_day_days",
              "n_days_quality_activity_gt0", "n_days_quality_loc_gt0"] + [f"n_days_{f}" for f in FEATS]:
        pw[c] = pw[c].fillna(0).astype("int8")
    for c in ["phq4_total_first", "phq4_anx_first", "phq4_dep_first", "is_ios"]:
        pw[c] = pw[c].astype("Int8")
    pw["phq4_score_stored_first"] = pw["phq4_score_stored_first"].astype("Int16")
    for c in ["stored_total_mismatch", "stored_total_mismatch_first", "is_ios_mixed_week", "platform_switch"]:
        pw[c] = pw[c].astype("boolean").fillna(False).astype(bool)
    pw["has_phq4"] = pw.n_phq4_answers > 0
    pw["has_sensing"] = pw.n_sensing_days > 0

    # ---- person-level fields
    first_sens = pday.groupby("uid").day.min()
    first_any = pd.concat([first_sens, ema_first], axis=1).min(axis=1)      # earliest survey-file row or sensing day
    per = pd.DataFrame({"first_record_date": first_any})
    per["cohort"] = np.where(per.first_record_date < COHORT_SPLIT, 2017, 2018).astype("int16")
    m, y = per.first_record_date.dt.month, per.first_record_date.dt.year
    per["cohort_fit"] = np.where((m >= 9) & (y == per.cohort), "fall_window", "outside_fall_window")
    ios = pday.groupby("uid").is_ios
    per["platform_group"] = np.where(ios.min() == 1, "ios_only", np.where(ios.max() == 0, "android_only", "switcher"))
    per["platform_group"] = per.platform_group.where(per.index.isin(ios.min().index))
    per["n_platform_switches"] = pday.groupby("uid").platform_switch_day.sum().astype("int8")
    per["n_answered_weeks_person"] = pw[pw.has_phq4].groupby("uid").size()
    per["n_answered_weeks_person"] = per.n_answered_weeks_person.fillna(0).astype("int16")
    per["flag_person_ge52_answered_weeks"] = per.n_answered_weeks_person >= 52
    per["flag_person_ge104_answered_weeks"] = per.n_answered_weeks_person >= 104
    per["in_demographics"] = per.index.isin(demo_uids)
    per["first_week_start"] = pw.groupby("uid").week_start.min()
    per.index.name = "uid"
    pw = pw.merge(per.reset_index(), on="uid", how="left")
    pw["study_week"] = ((pw.week_start - pw.first_week_start).dt.days // 7).astype("int16")   # 0 = first week on record
    assert (pw.study_week >= 0).all()

    # ---- calendar fields
    cal = week_calendar(pd.DatetimeIndex(pw.week_start.unique()), terms)
    pw = pw.merge(cal, on="week_start", how="left")
    pw["class_year"] = (pw.acad_year_start - pw.cohort + 1).clip(lower=1).astype("int8")
    comm = {2017: events.loc[events.event_label == "commencement_class_of_2021", "event_date"].iloc[0],
            2018: events.loc[events.event_label == "commencement_class_of_2022", "event_date"].iloc[0]}
    pw["post_commencement"] = pw.week_start > pw.cohort.map(comm)
    iso = pw.week_start.dt.isocalendar()
    pw["iso_year"], pw["iso_week"] = iso.year.astype("int16"), iso.week.astype("int8")
    pw["flag_week_ge4_sensing_days"] = pw.n_sensing_days >= MIN_SENSING_DAYS_WEEK

    cols = (["uid", "week_start", "iso_year", "iso_week", "study_week",
             "cohort", "cohort_fit", "class_year", "acad_year", "term", "term_season", "term_phase", "week_of_term",
             "days_in_term", "days_exam", "days_break", "period", "period_boundary_week", "post_commencement",
             "is_ios", "is_ios_mixed_week", "platform_switch", "platform_group", "n_platform_switches",
             "has_phq4", "n_phq4_answers", "date_first_answer", "phq4_total_first", "phq4_anx_first", "phq4_dep_first",
             "phq4_total_mean_week", "phq4_score_stored_first", "stored_total_mismatch", "stored_total_mismatch_first",
             "has_sensing", "n_sensing_days"]
            + [f"{f}_mean" for f in FEATS] + [f"n_days_{f}" for f in FEATS]
            + ["quality_activity_mean", "quality_loc_mean", "n_days_quality_activity_gt0", "n_days_quality_loc_gt0",
               "on_campus", "on_campus_share", "on_campus_days", "on_campus_known_days", "within_5mi_all_day_days",
               "flag_week_ge4_sensing_days", "n_answered_weeks_person", "flag_person_ge52_answered_weeks",
               "flag_person_ge104_answered_weeks", "in_demographics"])
    pw = pw[cols].sort_values(["uid", "week_start"]).reset_index(drop=True)
    # self-checks
    assert (pw.has_phq4 | pw.has_sensing).all(), "row without answer or sensing day"
    a = pw[pw.has_phq4]
    assert ((a.phq4_anx_first + a.phq4_dep_first) == a.phq4_total_first).all()
    assert a.phq4_total_first.between(0, 12).all() and a.phq4_total_mean_week.between(0, 12).all()
    assert pw.term.notna().all() and pw.class_year.between(1, 6).all()
    return pw


# --------------------------------------------------------------------------- Stage 0 counts
def stage0_counts(raw: dict, pday: pd.DataFrame, phq: pd.DataFrame, pw: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(quantity, pdf_value, recomputed, match, definition):
        rows.append(dict(quantity=quantity, pdf_value=pdf_value, recomputed=str(recomputed), match=bool(match),
                         definition=definition))

    ema = raw["ema"]
    ema_dates = pd.to_datetime(ema.day.astype(str), format="%Y%m%d")
    n_demo = len(raw["demo_uids"])
    add("People in demographics", PDF["demographics_people"], n_demo, n_demo == 216,
        "distinct uid in Demographics/demographics.csv")
    add("Person-days in daily sensing", PDF["person_days"], f"{len(pday):,}", len(pday) == 216065,
        "rows of Sensing/sensing.csv (one per uid x day; no duplicates)")
    add("Columns in daily sensing", PDF["sensing_columns"], raw["n_sensing_columns"], raw["n_sensing_columns"] == 651,
        "header fields of Sensing/sensing.csv")
    d0 = min(pday.day.min(), ema_dates.min()).date()
    d1 = max(pday.day.max(), ema_dates.max()).date()
    add("First calendar date", PDF["date_first"], d0, str(d0) == PDF["date_first"],
        "earliest day over sensing.csv and general_ema.csv")
    add("Last calendar date", PDF["date_last"],
        f"{d1} (last sensing day {pday.day.max().date()}; last PHQ-4 answer {phq.date.max().date()})",
        str(d1) == PDF["date_last"], "latest day over sensing.csv and general_ema.csv rows; the last general_ema row "
        "carries no PHQ-4")
    n_all, n_any = phq.attrs["n_rows_all_items"], phq.attrs["n_rows_any_item"]
    add("Answered PHQ-4 rows, all four items present", PDF["phq4_rows"], f"{n_all:,} (rows with any item: {n_any:,})",
        n_all == 35348 and n_any == n_all, "rows of general_ema.csv with phq4-1..phq4-4 all non-missing")
    diff = (phq.phq4_score_stored - phq.phq4_total)[phq.stored_total_mismatch]
    absd = diff.abs().astype(int).value_counts().sort_index()
    add("Stored totals differing from the item sum: count", PDF["mismatch_n"], len(diff), len(diff) == 182,
        "answered rows where phq4_score != phq4-1 + phq4-2 + phq4-3 + phq4-4")
    add("Stored totals differing from the item sum: size", PDF["mismatch_range"],
        f"1 to {int(absd.index.max())} points ({int(absd[absd.index <= 3].sum())} differ by 1-3, "
        f"{int(absd[absd.index > 3].sum())} by 4-{int(absd.index.max())}); in {phq.uid[phq.stored_total_mismatch].nunique()} people",
        int(absd.index.max()) <= 3, "absolute difference stored minus recomputed, over the mismatching rows")
    wk = pw[pw.has_phq4]
    by_year = wk.groupby(wk.week_start.dt.year).n_phq4_answers.agg(lambda s: (s >= 2).mean())
    txt = ", ".join(f"{y}: {100 * v:.1f}%" for y, v in by_year.items())
    add("Answered weeks holding two or more answers", PDF["multi_answer_weeks"],
        f"overall {100 * (wk.n_phq4_answers >= 2).mean():.1f}% of {len(wk):,} answered person-weeks; by calendar year {txt}",
        by_year.min() >= 0.295 and by_year.max() < 0.415 and by_year.is_monotonic_decreasing,
        "ISO weeks (Monday start) with >= 1 answer; share with >= 2; year = calendar year of the week's Monday")
    pp = wk.groupby("uid").agg(n=("week_start", "size"), lo=("week_start", "min"), hi=("week_start", "max"))
    span = (pp.hi - pp.lo).dt.days // 7 + 1
    med = (pp.n / span).median()
    dspan = phq.groupby("uid").date.agg(lambda s: (s.max() - s.min()).days + 1)
    med_alt = (pp.n / (dspan / 7)).median()
    add("Median share of weeks answered per person", PDF["median_share_weeks"],
        f"{100 * med:.1f}% (alternative denominator, days between first and last answer / 7: {100 * med_alt:.1f}%)",
        round(100 * med) == 75,
        "per person: answered ISO weeks / ISO weeks from first to last answered week inclusive; median over 218 people")
    add("People with any PHQ-4 answer", PDF["people_any"], len(pp), len(pp) == 218, "distinct uid with >= 1 answered row")
    add("People with >= 52 answered weeks", PDF["people_ge52"], int((pp.n >= 52).sum()), (pp.n >= 52).sum() == 178,
        "answered ISO weeks per uid >= 52")
    add("People with >= 104 answered weeks", PDF["people_ge104"], int((pp.n >= 104).sum()), (pp.n >= 104).sum() == 136,
        "answered ISO weeks per uid >= 104")
    fp = phq.groupby("uid").date.min()
    b17, b18 = int((fp < COHORT_SPLIT).sum()), int((fp >= COHORT_SPLIT).sum())
    strict17 = int(((fp.dt.year == 2017) & (fp.dt.month >= 9)).sum())
    strict18 = int(((fp.dt.year == 2018) & (fp.dt.month >= 9)).sum())
    add("People starting in fall 2017", PDF["start_fall_2017"],
        f"{b17} (first answer before 1 Sep 2018); {strict17} strictly in Sep-Dec 2017", b17 == 105,
        "first PHQ-4 answer date per uid, split at 1 Sep 2018")
    add("People starting in fall 2018", PDF["start_fall_2018"],
        f"{b18} (first answer on or after 1 Sep 2018); {strict18} strictly in Sep-Dec 2018", b18 == 113,
        "first PHQ-4 answer date per uid, split at 1 Sep 2018")
    ios = pday.groupby("uid").is_ios
    n_ios, n_and = int((ios.min() == 1).sum()), int((ios.max() == 0).sum())
    nsw = pday.groupby("uid").platform_switch_day.sum()
    sw = nsw[nsw > 0].astype(int).value_counts().sort_index()
    add("Platform: iPhone only", PDF["ios_only"], n_ios, n_ios == 185, "uid with is_ios = 1 on every sensing day")
    add("Platform: Android only", PDF["android_only"], n_and, n_and == 21, "uid with is_ios = 0 on every sensing day")
    add("Platform: switched", PDF["switched"],
        f"{int((nsw > 0).sum())} ({', '.join(f'{v} switched {k}x' for k, v in sw.items())}); groups sum to {ios.ngroups}",
        (nsw > 0).sum() == 14 and nsw.max() <= 2, "uid with both is_ios values; switches = day-to-day changes of is_ios")
    nn = pday[FEATS].notna().mean()
    always = ["sleep_duration", "unlock_duration_ep_0", "unlock_num_ep_0", "act_still_ep_0"]
    zero = (pday[always] == 0).mean()
    add("Sleep, phone use and stillness present", PDF["always_present"],
        "non-missing on " + ", ".join(f"{c} {100 * nn[c]:.1f}%" for c in always) + " of person-days; zero-valued on "
        + ", ".join(f"{c} {100 * zero[c]:.2f}%" for c in always)
        + f"; quality_activity = 0 on {100 * (pday.quality_activity == 0).mean():.2f}%",
        bool((nn[always] == 1).all()), "share of sensing person-days with a non-missing value")
    add("Distance and locations visited present", PDF["loc_present"],
        f"loc_dist_ep_0 {100 * nn['loc_dist_ep_0']:.1f}%, loc_visit_num_ep_0 {100 * nn['loc_visit_num_ep_0']:.1f}% of person-days",
        abs(nn["loc_dist_ep_0"] - 0.8) < 0.02 and abs(nn["loc_visit_num_ep_0"] - 0.8) < 0.02,
        "share of sensing person-days with a non-missing value")
    t = phq.phq4_total
    s = phq.phq4_score_stored
    add("Share of answers equal to 0", PDF["share_zero"],
        f"{100 * (t == 0).mean():.1f}% (recomputed total); {100 * (s == 0).mean():.1f}% (stored total)",
        round(100 * (t == 0).mean()) == 34, "answered rows with total = 0 / all answered rows")
    add("Share of answers in the 0 to 3 class", PDF["share_0_3"],
        f"{100 * (t <= 3).mean():.1f}% with total <= 3 (stored: {100 * (s <= 3).mean():.1f}%); "
        f"{100 * (t <= 2).mean():.1f}% with total <= 2", round(100 * (t <= 3).mean(), 1) == 71.5,
        "answered rows with recomputed total <= 3 / all answered rows; total <= 2 shown because the usual PHQ-4 "
        "'normal' band is 0-2")
    return pd.DataFrame(rows)


def people_overlap(raw: dict, pday: pd.DataFrame, phq: pd.DataFrame) -> pd.DataFrame:
    """Counts of uid-set overlaps between files (never uid lists)."""
    S = {"demographics": raw["demo_uids"], "general_ema_rows": set(raw["ema"].uid), "phq4_answer": set(phq.uid),
         "sensing": set(pday.uid), "steps": raw["steps_uids"], "covid_ema": raw["covid_uids"]}
    rows = []
    for a, sa in S.items():
        for b, sb in S.items():
            rows.append(dict(set_a=a, set_b=b, n_a=len(sa), n_b=len(sb), n_both=len(sa & sb), n_a_not_b=len(sa - sb)))
    rows.append(dict(set_a="union_of_all_files", set_b="", n_a=len(set.union(*S.values())), n_b=0, n_both=0, n_a_not_b=0))
    # record-length notes, as counts only (n_a = size of the group, n_both = members with <= 30 sensing days)
    sd = pday.groupby("uid").size()
    short = set(sd[sd <= 30].index)
    groups = {"sensing_all": S["sensing"], "sensing_not_in_demographics": S["sensing"] - S["demographics"],
              "sensing_without_phq4_answer": S["sensing"] - S["phq4_answer"],
              "sensing_neither_demographics_nor_phq4": S["sensing"] - S["demographics"] - S["phq4_answer"]}
    for name, grp in groups.items():
        rows.append(dict(set_a=name, set_b="le_30_sensing_days", n_a=len(grp), n_b=len(short), n_both=len(grp & short),
                         n_a_not_b=len(grp - short)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--archive", required=True, type=Path, help="path to the Kaggle archive.zip")
    ap.add_argument("--out", required=True, type=Path, help="output directory (e.g. data/derived)")
    ap.add_argument("--calendar", type=Path, default=None, help="calendar_terms.csv (default: <out>/calendar_terms.csv)")
    args = ap.parse_args(argv)
    cal_path = args.calendar or (args.out / "calendar_terms.csv")
    if not cal_path.exists():
        alt = Path(__file__).resolve().parents[3] / "data" / "derived" / "calendar_terms.csv"
        cal_path = alt if alt.exists() else cal_path
    terms, events = load_calendar(cal_path)
    args.out.mkdir(parents=True, exist_ok=True)

    raw = read_archive(args.archive)
    pday = derive_person_day(raw["sensing"])
    del raw["sensing"]
    phq = derive_phq4(raw["ema"])
    ema_first = pd.to_datetime(raw["ema"].day.astype(str), format="%Y%m%d").groupby(raw["ema"].uid).min()
    pw = build_person_week(pday, phq, terms, events, raw["demo_uids"], ema_first)

    s0 = stage0_counts(raw, pday, phq, pw)
    ov = people_overlap(raw, pday, phq)
    day_out = pday.drop(columns=["any_feature_present"])
    pw.to_parquet(args.out / "person_week.parquet", index=False)
    day_out.to_parquet(args.out / "person_day.parquet", index=False)
    phq.to_parquet(args.out / "phq4_answers.parquet", index=False)
    s0.to_csv(args.out / "stage0_counts.csv", index=False)
    ov.to_csv(args.out / "stage0_people_overlap.csv", index=False)
    summ = pd.DataFrame([
        dict(table="person_week.parquet", rows=len(pw), columns=pw.shape[1], people=pw.uid.nunique()),
        dict(table="person_day.parquet", rows=len(day_out), columns=day_out.shape[1], people=day_out.uid.nunique()),
        dict(table="phq4_answers.parquet", rows=len(phq), columns=phq.shape[1], people=phq.uid.nunique()),
    ])
    summ.to_csv(args.out / "build_summary.csv", index=False)
    print(summ.to_string(index=False))
    print(f"stage0 checks: {int(s0.match.sum())} of {len(s0)} match the plan PDF")
    return 0


if __name__ == "__main__":
    sys.exit(main())
