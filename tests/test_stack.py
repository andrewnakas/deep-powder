from datetime import date, timedelta

import numpy as np
import pandas as pd

from dpow.models import stack

IDX = ["station_id", "horizon_h"]


def _setup(monkeypatch, tmp_path, n_rounds, ours_scale, base_scale):
    """Truth is t; we forecast ours_scale * t, the baseline base_scale * t."""
    rng = np.random.default_rng(1)
    truth, bases = [], {}
    (tmp_path / "stations").mkdir()
    for i in range(n_rounds):
        d = date(2026, 11, 1) + timedelta(days=i)
        t = pd.DataFrame({"station_id": [f"S{k}" for k in range(20)], "horizon_h": 24,
                          "truth_in": rng.gamma(1.0, 3.0, 20)})
        truth.append(t.assign(round_date=d))
        # model_in is deliberately absurd: the fit must read raw_in
        t.assign(raw_in=ours_scale * t.truth_in, model_in=40.0, snowfall_in=40.0).drop(columns="truth_in").to_csv(
            tmp_path / "stations" / f"{d.isoformat()}.csv", index=False)
        bases[d] = {"baseline-wpc": t.assign(snowfall_in=base_scale * t.truth_in).set_index(IDX)[["snowfall_in"]]}
    monkeypatch.setattr(stack, "HISTORY", tmp_path)
    monkeypatch.setattr(stack, "_featured", lambda league: set())
    monkeypatch.setattr(stack, "resolved_rounds", lambda league: pd.concat(truth, ignore_index=True))
    monkeypatch.setattr(stack, "_baselines", lambda league, d: bases.get(d, {}))


def test_blend_weight_is_learned_from_the_models_own_output(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, n_rounds=10, ours_scale=0.6, base_scale=1.4)  # the truth is halfway between
    cfg = stack.fit("stations", date(2026, 12, 1))
    assert cfg["partner"] == "baseline-wpc" and cfg["w"] == 0.5 and cfg["rounds"] == 10


def test_stays_off_without_enough_rounds(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, n_rounds=stack.MIN_ROUNDS - 1, ours_scale=0.6, base_scale=1.4)
    assert stack.fit("stations", date(2026, 12, 1)) is None


def test_stays_off_when_no_partner_helps(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, n_rounds=10, ours_scale=1.0, base_scale=1.4)  # we are already right
    assert stack.fit("stations", date(2026, 12, 1)) is None


def _pred():
    ids = ["F1", "N1", "N2", "N3"]
    q = {"p10": 0.0, "p25": 0.0, "p75": 0.1, "p90": 0.5}
    return pd.DataFrame({"station_id": ids, "horizon_h": 24, "snowfall_in": [2.0, 0.0, 4.0, 1.0],
                         "p50": [2.0, 0.0, 4.0, 1.0], "prob_6in": 0.1, "tier": "s1", **q})


def _partners(monkeypatch, **cols):
    base = {f"baseline-{k}": pd.DataFrame({"station_id": list(v), "horizon_h": 24, "snowfall_in": list(v.values())})
            .set_index(IDX) for k, v in cols.items()}
    monkeypatch.setattr(stack, "_baselines", lambda league, d: base)
    monkeypatch.setattr(stack, "_featured", lambda league: {"F1"})
    monkeypatch.setattr(stack, "fit", lambda league, d: None)


def test_network_blend_leaves_featured_rows_untouched(monkeypatch):
    _partners(monkeypatch, consensus={"F1": 9.0, "N1": 3.0, "N2": 7.0}, nbm={"N1": 6.0})
    p = _pred()
    out, info = stack.apply(p, "stations", date(2026, 12, 22))
    pd.testing.assert_frame_equal(out[out.station_id == "F1"], p[p.station_id == "F1"])
    got = out.set_index("station_id")["snowfall_in"]
    assert got["N1"] == 2.0  # half of (2*3 + 6) / 3
    assert got["N2"] == 5.5  # no NBM row: the consensus takes its share
    assert got["N3"] == 1.0  # no partner at all: ours
    assert info["fixed_rows"] == 2 and list(out.station_id) == list(p.station_id)


def test_stations_the_model_was_trained_on_keep_more_of_ours(monkeypatch):
    _partners(monkeypatch, consensus=dict.fromkeys(["F1", "N1", "N2", "N3"], 6.0))
    p = _pred()
    for league, unknown in (("alps", 0.8), ("stations", 0.5), ("nohrsc", 1 / 3)):
        out, _ = stack.apply(p, league, date(2026, 12, 22), known={"F1", "N1"})
        w = np.array([0.0, 0.25, unknown, unknown])
        if league == "nohrsc":  # its own models: the split does not apply
            w[:] = 1 / 3
        np.testing.assert_allclose(out.snowfall_in, (1 - w) * p.snowfall_in + w * 6.0)
    out, _ = stack.apply(p, "alps", date(2026, 12, 22), known={"F1", "N1"})
    pd.testing.assert_frame_equal(out[out.station_id == "F1"], p[p.station_id == "F1"])


def test_nohrsc_keeps_two_thirds_of_ours_everywhere(monkeypatch):
    _partners(monkeypatch, consensus=dict.fromkeys(["F1", "N1", "N2", "N3"], 6.0))
    p = _pred()
    out, info = stack.apply(p, "nohrsc", date(2026, 12, 22))
    assert info["fixed_rows"] == len(p)
    np.testing.assert_allclose(out.snowfall_in, (2 * p.snowfall_in + 6.0) / 3)


def test_alaska_leans_on_the_consensus_in_nohrsc_only(monkeypatch):
    p = _pred()
    p["station_id"] = p["station_id"].replace("N1", "N1:AK:NOHRSC")
    _partners(monkeypatch, consensus=dict.fromkeys(p.station_id, 6.0))
    ak = p.station_id == "N1:AK:NOHRSC"
    out, _ = stack.apply(p, "nohrsc", date(2026, 12, 22))
    np.testing.assert_allclose(out[ak].snowfall_in, (p[ak].snowfall_in + 5 * 6.0) / 6)
    np.testing.assert_allclose(out[~ak].snowfall_in, (2 * p[~ak].snowfall_in + 6.0) / 3)
    out, _ = stack.apply(p, "observers", date(2026, 12, 22))
    np.testing.assert_allclose(out[ak].snowfall_in, (p[ak].snowfall_in + 6.0) / 2)


def test_blended_median_survives_the_schema_step(monkeypatch):
    from dpow.predict import sanitize

    _partners(monkeypatch, consensus={"N1": 3.0})
    out, _ = stack.apply(_pred(), "alps", date(2026, 12, 22))
    assert sanitize(out).set_index("station_id").loc["N1", "snowfall_in"] == 1.5


def test_leagues_without_a_fixed_blend_keep_the_learned_layer(monkeypatch):
    _partners(monkeypatch, consensus={"N1": 3.0})
    p = _pred()
    out, info = stack.apply(p, "japan", date(2026, 12, 22))
    assert info is None and out is p


def test_network_feature_sample_is_fixed_and_skips_featured():
    from dpow.predict import network_sample

    ids = [f"S{i}" for i in range(200)]
    a = network_sample(ids * 3, {"S1", "S2"}, n=20)
    assert len(a) == 20 and not a & {"S1", "S2"}
    assert a == network_sample(list(reversed(ids)), {"S1", "S2"}, n=20)


def test_nohrsc_odds_follow_the_served_forecast():
    p = pd.DataFrame({"horizon_h": [24, 24, 24, 24, 48], "snowfall_in": [0.0, 3.0, 6.0, 40.0, 6.0], "prob_6in": 0.3})
    got = stack.odds(p, "nohrsc").prob_6in
    np.testing.assert_allclose(got[:4], [0.001, 0.186, 0.613, 0.995], atol=0.001)
    assert got[4] == 0.3 and got[:4].is_monotonic_increasing
    pd.testing.assert_frame_equal(stack.odds(p, "stations"), p)


def test_ranges_widen_and_the_forecast_does_not_move(monkeypatch):
    monkeypatch.setitem(stack.SPREAD, "resorts-na", 1.3)
    p = pd.DataFrame({"station_id": ["A", "B"], "horizon_h": [24, 24], "snowfall_in": [4.0, 0.0], "p10": [1.0, 0.0],
                      "p25": [2.0, 0.0], "p50": [4.0, 0.0], "p75": [6.0, 0.0], "p90": [9.0, 1.0],
                      "prob_6in": [0.3, 0.01]})
    out = stack.spread(p, "resorts-na")
    assert np.allclose(out["p75"], [6.6, 0.0]) and np.allclose(out["p90"], [10.5, 1.3])
    same = ["snowfall_in", "p10", "p25", "p50", "prob_6in"]
    assert out[same].equals(p[same]) and stack.spread(p, "stations").equals(p)


def test_a_low_resort_blend_is_scaled_by_its_own_past_rounds(monkeypatch):
    days = [date(2026, 12, 1) + timedelta(days=i) for i in range(20)]
    h = pd.DataFrame([dict(station_id=s, horizon_h=24, round_date=d, snowfall_in=4.0, truth_in=6.0)
                      for d in days for s in ("a", "b", "c")])
    seen = []
    monkeypatch.setattr(stack.online, "our_history", lambda lg, before: seen.append(before) or h)
    # the partner knows station a only: there the past blend is half its 2.0
    monkeypatch.setattr(stack, "_baselines", lambda lg, d: {stack.NBM: pd.DataFrame(
        {"snowfall_in": [2.0]}, index=pd.MultiIndex.from_tuples([("a", 24)], names=["station_id", "horizon_h"]))})
    past = stack.past_blends("resorts-na", date(2026, 12, 26)).set_index(["round_date", "station_id"])["snowfall_in"]
    assert past[days[0], "a"] == 3.0 and past[days[0], "b"] == 4.0  # no factor known yet
    assert 4.0 < past[days[-1], "b"] <= 6.0  # the factor of the rounds resolved by then
    assert past[days[-1], "a"] == (past[days[-1], "b"] + 2.0) / 2
    pred = pd.DataFrame({"station_id": ["a"], "horizon_h": [24], "snowfall_in": [5.0], "prob_6in": [0.4],
                         "p10": [1.0], "p25": [3.0], "p50": [5.0], "p75": [7.0], "p90": [9.0]})
    out, f = stack.rescale(pred, "resorts-na", date(2026, 12, 26))
    assert 1.0 < f <= 1.5 and seen[-1] == date(2026, 12, 26)
    assert out["snowfall_in"][0] == out["p50"][0] and abs(out["p90"][0] - 9.0 * f) < 0.01
    assert out["prob_6in"][0] == 0.4
    same, none = stack.rescale(pred, "stations", date(2026, 12, 26))
    assert none is None and same is pred
