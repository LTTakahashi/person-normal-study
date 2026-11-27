"""POST HOC follow-up of N6 (Amendment 2). Not registered, not in Amendment 2. Chosen on 27 Nov 2026 after the N6
result was read: in N6, the only alarm whose 99.6% interval excluded 1 was the sleep alarm in the event week.

The questions are descriptive and are fixed here before they are computed:
  PH1  Direction. Is the same-week association carried by unusually long sleep (z > 2) or unusually short sleep
       (z < -2)? The same question is asked for every feature.
  PH2  Timing. Is there an association with an alarm one week AFTER the event week, or two weeks before?
  PH3  Where. Is the same-week sleep association present in each term phase (in term, exam, break) and in each
       period (before the March 2020 closure; after it)?
  PH4  Use as an alarm. Over all evaluable answered weeks, how often does a same-week alarm on sleep (and on any
       of the six features) accompany a reliable rise, and how often does a rise follow an alarm?

Everything reuses the frozen N6 code (pnstudy.explore_crossover, SHA-256 66e2c3ac...) unchanged: the analysis
frame, the events, the matched controls, the conditional likelihood and the person bootstrap. Only the exposure
vectors and the subsets of events differ. Outputs are aggregates with a count of people; no cell rests on fewer
than 10 people.

Usage:  python scripts/posthoc/n6_followup.py --derived data/derived --out results/posthoc/N6_followup
"""
from __future__ import annotations

import argparse
import hashlib
import os
import time

import numpy as np
import pandas as pd

from pnstudy import bootstrap as bs
from pnstudy import explore_crossover as xc
from pnstudy import module_e as me
from pnstudy import rci as rcimod

FROZEN_N6 = "66e2c3ac2f49b36fff2c1e4210d0d262787936284f14eef50451da78acb4fc86"
LABEL = "POST HOC (not registered; not in Amendment 2)"
REGISTERED = {"person_week.parquet": "a3f959e6801084da742f463d82119bf423eeba448bb6596f25eb3ec383f7103b",
              "person_day.parquet": "56311df8a21a26deb51d4f7142bd05a385a583dc0f57b6cb76a274ddebcdc62a",
              "phq4_answers.parquet": "de3900409b579154ce1691cf136ceee032b2907affa8ecbc6ecd5a3c201092a6"}
LABELS = dict(zip(xc.FEATURES, ["Sleep duration", "Phone-unlock time", "Number of unlocks", "Sedentary time",
                                "Distance travelled", "Locations visited"]))


def directional_alarms(frame: pd.DataFrame):
    """As xc.alarm_flags, but returning the high (z > 2) and low (z < -2) alarms separately."""
    ucode = pd.factorize(frame["uid"])[0].astype(np.int64)
    term = frame["term_idx"].to_numpy(float)
    rows = np.arange(len(frame))
    hi, lo, anyal = {}, {}, {}
    for f in xc.FEATURES:
        v = frame[f].to_numpy(float)
        ok = np.isfinite(v) & np.isfinite(term)
        h, l, a_ = (np.full(len(frame), np.nan) for _ in range(3))
        if ok.sum():
            d = pd.DataFrame({"uid": ucode[ok], "row": rows[ok], "term": term[ok].astype(np.int64), "value": v[ok]})
            a = rcimod.two_sd_alarm(d, value="value", uid="uid", week="row", term="term", n_sd=xc.N_SD,
                                    min_weeks=xc.MIN_BASE_WEEKS)
            if len(a):
                have = set((d["uid"].to_numpy() * 1000 + d["term"].to_numpy()).tolist())
                prev = a["uid"].to_numpy().astype(np.int64) * 1000 + a["term"].to_numpy().astype(np.int64) - 1
                a = a[np.fromiter((p in have for p in prev.tolist()), bool, len(a))]
                r = a["row"].to_numpy().astype(int)
                h[r] = a["alarm_high"].to_numpy().astype(float)
                l[r] = a["alarm_low"].to_numpy().astype(float)
                a_[r] = a["alarm"].to_numpy().astype(float)
        hi[f], lo[f], anyal[f] = h, l, a_
    return hi, lo, anyal


def shift_weeks(frame: pd.DataFrame, x: np.ndarray, k: int) -> np.ndarray:
    """Value of ``x`` k calendar weeks later (k > 0) or earlier (k < 0) for the same person; NaN if no such row."""
    key = pd.Series(np.arange(len(frame)), index=pd.MultiIndex.from_arrays([frame["uid"].to_numpy(), frame["week_no"].to_numpy()]))
    target = pd.MultiIndex.from_arrays([frame["uid"].to_numpy(), frame["week_no"].to_numpy() + k])
    pos = key.reindex(target).to_numpy()
    out = np.full(len(frame), np.nan)
    ok = ~np.isnan(pos)
    out[ok] = x[pos[ok].astype(int)]
    return out


def subset_match(match: dict, keep_event: np.ndarray) -> dict:
    """Matched sets restricted to the events with keep_event True (indexed like match['event_row'])."""
    new_index = -np.ones(len(match["event_row"]), int)
    new_index[keep_event] = np.arange(int(keep_event.sum()))
    kc = keep_event[match["ctrl_stratum"]]
    return dict(event_row=match["event_row"][keep_event], ctrl_row=match["ctrl_row"][kc],
                ctrl_stratum=new_index[match["ctrl_stratum"][kc]], dropped_row=np.zeros(0, int))


def odds_ratios(frame, ev, match, slots: dict, n_boot: int, seed: int) -> pd.DataFrame:
    """Up to 12 exposures through the frozen N6 machinery. ``slots`` maps a label to an exposure vector; labels are
    placed in the 12 (feature, timing) slots of the N6 person table and read back by position."""
    labels = list(slots)
    assert 1 <= len(labels) <= len(xc._MODELS)
    filler = np.full(len(frame), np.nan)
    expo = {key: (slots[labels[i]] if i < len(labels) else filler) for i, key in enumerate(xc._MODELS)}
    T, stats = xc.person_table(frame, ev, match, expo)
    est, draws = xc.bootstrap_draws(T, n_boot, seed)
    names = xc._STAT_NAMES
    rows = []
    for i, lab in enumerate(labels):
        f, t = xc._MODELS[i]
        j = names.index(f"log_or|{f}|{t}")
        je, jc = names.index(f"share_event_alarm|{f}|{t}"), names.index(f"share_control_alarm|{f}|{t}")
        st = stats[i]
        inf = st["informative"]
        people = int(pd.Series(frame["uid"].to_numpy()[match["event_row"][inf]]).nunique()) if inf.any() else 0
        lo95, hi95 = xc.interval(draws[:, j], 0.95)
        lo996, hi996 = xc.interval(draws[:, j], 0.996)
        rows.append(dict(exposure=lab, odds_ratio=float(np.exp(est[j])), lo95=float(np.exp(lo95)), hi95=float(np.exp(hi95)),
                         lo996=float(np.exp(lo996)), hi996=float(np.exp(hi996)),
                         alarm_share_event_weeks=float(est[je]), alarm_share_control_weeks=float(est[jc]),
                         events_used=int(st["used"].sum()), events_informative=int(inf.sum()), n_people=people,
                         n_people_with_events=int(pd.Series(frame["uid"].to_numpy()[match["event_row"]]).nunique()),
                         n_boot=n_boot, status=LABEL))
    return pd.DataFrame(rows)


def detection_table(frame, ev, alarms: dict, n_boot: int, seed: int) -> pd.DataFrame:
    """PH4: over evaluable answered weeks with a known same-week alarm: base rate of rises, sensitivity
    P(alarm | rise), false-alarm rate P(alarm | no rise), positive predictive value P(rise | alarm), and lift."""
    evaluable = ev["evaluable"].to_numpy() & ev["answered"].to_numpy()
    rows = []
    for name, x in alarms.items():
        ok = evaluable & np.isfinite(x)
        d = pd.DataFrame({"uid": frame["uid"].to_numpy()[ok], "rise": ev["event"].to_numpy()[ok].astype(float),
                          "alarm": x[ok]})

        def stat(t):
            r, a = t["rise"].to_numpy(), t["alarm"].to_numpy()
            n_r, n_a = r.sum(), a.sum()
            sens = (a * r).sum() / n_r if n_r else np.nan
            fa = (a * (1 - r)).sum() / (len(r) - n_r) if len(r) > n_r else np.nan
            ppv = (a * r).sum() / n_a if n_a else np.nan
            base = r.mean()
            return {"base_rate_of_rises": base, "alarm_rate": a.mean(), "sensitivity": sens, "false_alarm_rate": fa,
                    "positive_predictive_value": ppv, "lift_ppv_over_base_rate": ppv / base if base else np.nan}
        tab = bs.person_bootstrap(d, stat, n_boot=n_boot, seed=seed)
        for q, r in tab.iterrows():
            rows.append(dict(alarm=name, quantity=q, estimate=r["estimate"], lo=r["lo"], hi=r["hi"],
                             n_people=int(r["n_people"]), n_weeks=len(d), n_rises=int(d["rise"].sum()),
                             n_alarms=int(d["alarm"].sum()), n_boot=n_boot, status=LABEL))
    return pd.DataFrame(rows)


def blank_small(tab: pd.DataFrame, cols, people="n_people") -> pd.DataFrame:
    t = tab.copy()
    small = pd.to_numeric(t[people], errors="coerce") < xc.MIN_GROUP
    t.loc[small, [c for c in cols if c in t]] = np.nan
    return t


def _f(x, k=3):
    return "" if pd.isna(x) else f"{x:.{k}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--derived", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=xc.N_BOOT)
    ap.add_argument("--simulated", action="store_true", help="the --derived folder holds simulated tables (no hash check)")
    a = ap.parse_args(argv)
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    n6_sha = hashlib.sha256(open(xc.__file__, "rb").read()).hexdigest()
    if n6_sha != FROZEN_N6:
        raise SystemExit(f"explore_crossover.py is not the frozen N6 code ({n6_sha[:12]})")
    hashes = {n: hashlib.sha256(open(os.path.join(a.derived, n), "rb").read()).hexdigest()
              for n in ("person_week.parquet", "person_day.parquet", "phq4_answers.parquet")}
    if not a.simulated and hashes != REGISTERED:
        raise SystemExit("input tables differ from the registered build")
    tb = xc.load_tables(a.derived)
    frame, _ = xc.analysis_frame(tb["person_week"], tb["person_day"], tb["terms"], main_only=True)
    del tb
    sd = me.between_person_sd(frame)
    ev = xc.find_events(frame, sd, xc.R_ONE_WEEK)
    match = xc.match_controls(frame, ev)
    hi, lo, anyal = directional_alarms(frame)
    # the directional split must add back to the registered N6 alarm
    reg = xc.alarm_flags(frame)
    for f in xc.FEATURES:
        both = np.isfinite(reg[f])
        assert np.array_equal(np.isfinite(anyal[f]), both) and np.array_equal(anyal[f][both], reg[f][both])
    S = ["odds_ratio", "lo95", "hi95", "lo996", "hi996", "alarm_share_event_weeks", "alarm_share_control_weeks"]

    ph1 = odds_ratios(frame, ev, match, {**{f"{LABELS[f]}: high (z > 2), same week": hi[f] for f in xc.FEATURES},
                                         **{f"{LABELS[f]}: low (z < -2), same week": lo[f] for f in xc.FEATURES}},
                      a.n_boot, xc.SEED)
    ph1.insert(0, "question", "PH1 direction")
    ph2 = odds_ratios(frame, ev, match, {**{f"{LABELS[f]}: any alarm, week after": shift_weeks(frame, anyal[f], 1) for f in xc.FEATURES},
                                         **{f"{LABELS[f]}: any alarm, two weeks before": shift_weeks(frame, anyal[f], -2) for f in xc.FEATURES}},
                      a.n_boot, xc.SEED)
    ph2.insert(0, "question", "PH2 timing")
    ph_event_phase = frame["phase"].to_numpy(float)[match["event_row"]]
    ph_event_period = frame["period"].to_numpy()[match["event_row"]]
    parts = []
    s = "sleep_duration"
    for label, keep in (("in-term weeks", ph_event_phase == 0), ("exam weeks", ph_event_phase == 1),
                        ("break weeks", ph_event_phase == 2), ("before 16 Mar 2020", ph_event_period == "pre_remote"),
                        ("from 16 Mar 2020", ph_event_period != "pre_remote")):
        m = subset_match(match, keep)
        if len(m["event_row"]) < xc.MIN_EVENTS // 4:
            continue
        t = odds_ratios(frame, ev, m, {f"Sleep duration: any alarm, same week, {label}": anyal[s],
                                       f"Sleep duration: high, same week, {label}": hi[s],
                                       f"Sleep duration: low, same week, {label}": lo[s]}, a.n_boot, xc.SEED)
        parts.append(t)
    ph3 = pd.concat(parts, ignore_index=True)
    ph3.insert(0, "question", "PH3 where")
    ors = blank_small(pd.concat([ph1, ph2, ph3], ignore_index=True), S)

    any6 = np.nanmax(np.vstack([anyal[f] for f in xc.FEATURES]), axis=0)
    any6[np.all(np.isnan(np.vstack([anyal[f] for f in xc.FEATURES])), axis=0)] = np.nan
    det = detection_table(frame, ev, {"sleep duration, any direction": anyal[s], "sleep duration, low (z < -2)": lo[s],
                                      "sleep duration, high (z > 2)": hi[s], "any of the six features": any6},
                          a.n_boot, xc.SEED)
    det = blank_small(det, ["estimate", "lo", "hi"])
    os.makedirs(a.out, exist_ok=True)
    for tab, name in ((ors, "odds_ratios.csv"), (det, "alarm_use.csv")):
        xc.check_aggregate(tab, [c for c in tab.columns if c in S + ["estimate", "lo", "hi"]])
        tab.to_csv(os.path.join(a.out, name), index=False, float_format="%.4f")

    L = ["# N6 follow-up: the sleep signal (POST HOC)", "",
         "**Post hoc.** Not registered and not in Amendment 2. Chosen after the N6 result was read, because the sleep "
         "alarm in the event week was the only N6 alarm whose 99.6% interval excluded 1. Read these numbers as description, "
         "not as tests.", "",
         f"Same events, controls and model as N6: {len(match['event_row'])} events with controls, B16 SD {sd:.4f}. "
         f"Intervals: {a.n_boot} person-bootstrap draws.", ""]
    for q, title in (("PH1 direction", "## PH1. Direction of the alarm, same week"), ("PH2 timing", "## PH2. Alarms one week after and two weeks before"),
                     ("PH3 where", "## PH3. The sleep association by term phase and by period")):
        L += [title, "", "| Exposure | Odds ratio | 95% interval | Alarm share, events | Alarm share, controls | Informative events | People |", "|---|---|---|---|---|---|---|"]
        for r in ors[ors["question"] == q].itertuples():
            L.append(f"| {r.exposure} | {_f(r.odds_ratio)} | {_f(r.lo95)} to {_f(r.hi95)} | {_f(r.alarm_share_event_weeks)} | "
                     f"{_f(r.alarm_share_control_weeks)} | {r.events_informative} | {r.n_people} |")
        L.append("")
    L += ["## PH4. The alarm as a detector of reliable rises (all evaluable answered weeks)", "",
          "| Alarm | Quantity | Estimate | 95% interval | Weeks | Rises | Alarms | People |", "|---|---|---|---|---|---|---|---|"]
    for r in det.itertuples():
        L.append(f"| {r.alarm} | {r.quantity.replace('_', ' ')} | {_f(r.estimate, 4)} | {_f(r.lo, 4)} to {_f(r.hi, 4)} | {r.n_weeks} | {r.n_rises} | {r.n_alarms} | {r.n_people} |")
    L += ["", "## Run", "", f"- started {t0}, finished {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
          f"- frozen N6 code: {n6_sha}", f"- this script: {hashlib.sha256(open(__file__, 'rb').read()).hexdigest()}"]
    L += [f"- input {k}: {v}" for k, v in (hashes or {}).items()]
    with open(os.path.join(a.out, "followup.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("written:", sorted(os.listdir(a.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
