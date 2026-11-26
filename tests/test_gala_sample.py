import numpy as np
import pandas as pd
import pytest

from pnstudy import gala_sample as gs


@pytest.fixture(scope="module")
def simdata():
    return gs.simulate_inputs(np.random.default_rng(3), n_people=30, n_weeks=200)


def test_definitions_nest_and_differ(simdata):
    A, P = simdata
    n = {d: len(gs.make_records(A, P, d)) for d in gs.DEFINITIONS}
    assert n["a"] == len(A)
    assert n["c"] <= n["b"] <= n["a"]
    assert n["d"] < n["a"]                       # second answers in a week are dropped
    # (b): every record has a sensing row on the same day
    b = gs.make_records(A, P, "b")
    keys = set(zip(P.uid, pd.to_datetime(P.day).dt.normalize()))
    assert all(k in keys for k in zip(b.uid, b.date))


def test_definition_c_exclusions(simdata):
    A, P = simdata
    c = gs.make_records(A, P, "c")
    m = c.merge(P.assign(date=pd.to_datetime(P.day).dt.normalize())[["uid", "date", "unlock_duration_ep_0"]],
                on=["uid", "date"])
    assert (m.unlock_duration_ep_0 <= gs.UNLOCK_MAX_SECONDS).all()
    const = sorted(A.uid.unique())[0]           # simulated person with a constant total
    assert const in set(gs.make_records(A, P, "b").uid) and const not in set(c.uid)
    assert (c.groupby("uid").total.nunique() > 1).all()


def test_definition_d_first_of_iso_week():
    d0 = pd.Timestamp("2019-01-07")             # Monday
    A = pd.DataFrame({"uid": ["x"] * 4, "date": [d0 + pd.Timedelta(days=k) for k in (2, 5, 6, 7)],
                      "phq4_total": [3, 9, 1, 4]})
    d = gs.make_records(A, pd.DataFrame(columns=["uid", "day", "unlock_duration_ep_0"]), "d")
    assert d.total.tolist() == [3.0, 4.0]       # Wed of week 1, Mon of week 2


def test_keep_people_and_windows(simdata):
    A, P = simdata
    k = gs.keep_people(gs.make_records(A, P, "a"), min_records=160)
    n = k.groupby("uid").size()
    assert (n >= 160).all()
    t = gs.window_targets(k)
    assert t.sum() == (n - 4).sum()             # n - 4 samples per person
    assert (k.groupby("uid").idx.min() == 0).all()


def test_counts_and_selection_rule(simdata):
    A, P = simdata
    c = gs.definition_counts(A, P, min_records=160)
    assert set(c.definition) == set(gs.DEFINITIONS)
    assert "uid" not in c.columns
    for cs in gs.CUTSETS:
        s = c[[f"share{j}_{cs}" for j in range(4)]].sum(axis=1)
        assert np.allclose(s, 1.0)
    # exact match wins; otherwise closest; ties by shares
    fake = pd.DataFrame({"definition": list("abcd"), "people_ge160": [130, 121, 119, 123],
                         "share_distance_primary_0-2": [0.0, 0.5, 0.1, 0.1]})
    assert gs.select_definition(fake)[0] == "b"
    fake.loc[1, "people_ge160"] = 125
    assert gs.select_definition(fake)[0] in ("c", "d")
    fake.loc[3, "share_distance_primary_0-2"] = 0.05
    assert gs.select_definition(fake)[0] == "d"     # 119 and 123 tie on distance 2; d has closer shares
    fake2 = fake.assign(people_ge160=[121, 121, 100, 100], **{"share_distance_primary_0-2": [0.3, 0.2, 0, 0]})
    assert gs.select_definition(fake2)[0] == "b"     # several exact: shares decide


def test_match_rule_boundaries():
    assert gs.match_status(121, 0.6287)
    assert gs.match_status(118, 0.6187) and gs.match_status(124, 0.6387)
    assert not gs.match_status(117, 0.6287)
    assert not gs.match_status(121, 0.6400)
