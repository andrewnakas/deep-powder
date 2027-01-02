from datetime import date

import numpy as np
import pandas as pd

from dpow import QCOLS
from dpow.models import netmodel


class Fake:
    def __init__(self, v):
        self.v = v

    def predict(self, X):
        return {"nn_q50": np.full(len(X), self.v)}


MODELS = [{"learner": "nn", "feats": ["nbmx_ctr", "gone"], "ratio": {"a": 1.0}, "model": Fake(v)} for v in (4.0, 8.0)]


def frame():
    k = pd.MultiIndex.from_product([["a", "b", "f"], [24, 48]], names=["station_id", "horizon_h"]).to_frame(index=False)
    p = k.assign(snowfall_in=3.0, **{c: 3.0 for c in QCOLS})
    X = k.assign(gefs_snow_q50=3.0)
    nbm = k[k.station_id != "b"].assign(nbmx_ctr=5.0, round_date=date(2026, 12, 22))
    return p, X, nbm


def test_shadow_only_logs(monkeypatch):
    monkeypatch.setattr(netmodel, "SERVE", frozenset())
    p, X, nbm = frame()
    out, info = netmodel.apply(p, X, "observers", date(2026, 12, 22), {"f"}, nbm, MODELS)
    pd.testing.assert_frame_equal(out[p.columns], p)
    assert out.set_index("station_id").loc["a", "net_in"].tolist() == [5.0, 5.0]  # mean of 4, 8 and ours
    assert out[out.station_id.isin(["b", "f"])].net_in.isna().all()  # no NBM; featured
    assert out.set_index("station_id").loc["a", "nn_in"].tolist() == [6.0, 6.0]  # the nets alone: 4 and 8
    assert out[out.station_id.isin(["b", "f"])].nn_in.isna().all()
    assert info == {"rows": 2, "learners": ["nn", "nn"], "served": False}


def test_served_moves_only_network_rows(monkeypatch):
    monkeypatch.setattr(netmodel, "SERVE", frozenset({"observers"}))
    p, X, nbm = frame()
    out, _ = netmodel.apply(p, X, "observers", date(2026, 12, 22), {"f"}, nbm, MODELS)
    a = out[out.station_id == "a"]
    assert (a.snowfall_in == 5).all() and (a.p50 == 5).all() and (a.p90 >= 5).all() and (a.p10 <= 5).all()
    pd.testing.assert_frame_equal(out[out.station_id != "a"][p.columns], p[p.station_id != "a"])


def test_no_bundle_or_no_nbm_is_a_no_op():
    p, X, nbm = frame()
    for n, m in ((nbm, []), (pd.DataFrame(), MODELS), (nbm.assign(nbmx_ctr=np.nan), MODELS)):
        out, info = netmodel.apply(p, X, "observers", date(2026, 12, 22), {"f"}, n, m)
        assert info is None and out.net_in.isna().all()
        pd.testing.assert_frame_equal(out[p.columns], p)


def test_a_league_of_its_own_uses_the_learners_alone_everywhere():
    p, X, nbm = frame()
    out, info = netmodel.apply(p, X, "nohrsc", date(2026, 12, 22), {"f"}, nbm, MODELS)
    # mean of 4 and 8: featured too, and "b", which NBM does not cover
    assert (out.snowfall_in == 6).all() and out.net_in.notna().all() and info["served"]


def test_alps_learners_stand_in_only_where_the_main_stack_was_not_trained(monkeypatch):
    p, X, _ = frame()
    d = date(2026, 12, 22)
    out, info = netmodel.apply(p, X, "alps", d, {"f"}, None, MODELS, {"a"})
    # "b" is new: mean of 4 and 8, without ours; no NBM needed, nothing served yet
    assert out[out.station_id == "b"].net_in.tolist() == [6.0, 6.0] and not info["served"]
    assert out[out.station_id.isin(["a", "f"])].net_in.isna().all()
    pd.testing.assert_frame_equal(out[p.columns], p)
    # no ensemble at a row, or no word on who was trained: no say
    out, info = netmodel.apply(p, X.assign(gefs_snow_q50=np.nan), "alps", d, {"f"}, None, MODELS, {"a"})
    assert info is None and out.net_in.isna().all()
    assert netmodel.apply(p, X, "alps", d, {"f"}, None, MODELS, None)[1] is None
    monkeypatch.setattr(netmodel, "SERVE", frozenset({"alps"}))
    out, _ = netmodel.apply(p, X, "alps", d, {"f"}, None, MODELS, {"a"})
    assert (out[out.station_id == "b"].snowfall_in == 6).all()
    pd.testing.assert_frame_equal(out[out.station_id != "b"][p.columns], p[p.station_id != "b"])


def test_stations_learners_stand_in_only_where_the_main_stack_was_not_trained():
    p, X, nbm = frame()
    d = date(2026, 12, 22)
    out, info = netmodel.apply(p, X, "stations", d, {"f"}, nbm, MODELS, {"a"})
    # "b" is new and outside NBM's cells: the learners alone all the same
    assert out[out.station_id == "b"].net_in.tolist() == [6.0, 6.0] and info["served"]
    assert out[out.station_id.isin(["a", "f"])].net_in.isna().all()
    assert (out[out.station_id == "b"].snowfall_in == 6).all()
    pd.testing.assert_frame_equal(out[out.station_id != "b"][p.columns], p[p.station_id != "b"])
    # no NBM anywhere is an outage: no say
    out, info = netmodel.apply(p, X, "stations", d, {"f"}, nbm.assign(nbmx_ctr=np.nan), MODELS, {"a"})
    assert info is None and out.net_in.isna().all()


def test_a_served_league_never_borrows_another_leagues_models(tmp_path, monkeypatch):
    import pickle

    from dpow import store

    monkeypatch.setattr(store, "MODELS", tmp_path)
    (tmp_path / "net__observers.pkl").write_bytes(pickle.dumps([{"learner": "q50"}]))
    assert netmodel.load("observers") and netmodel.load("nohrsc") is None


def test_blank_columns_are_withheld_from_that_learner_only():
    seen = []

    class Look(Fake):
        def predict(self, X):
            seen.append(X["gone"].tolist())
            return super().predict(X)

    p, X, nbm = frame()
    X = X.assign(gone=7.0)
    m = [{**MODELS[0], "model": Look(4.0), "blank": ["gone", "never_there"]}, {**MODELS[1], "model": Look(8.0)}]
    netmodel.apply(p, X, "nohrsc", date(2026, 12, 22), {"f"}, nbm, m)
    assert np.isnan(seen[0]).all() and seen[1] == [7.0] * 6
