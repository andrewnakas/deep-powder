import numpy as np
import pandas as pd

from dpow import scorecard


def _df():
    rng = np.random.default_rng(0)
    n = 400
    y = rng.gamma(1.0, 4.0, n)
    return pd.DataFrame({
        "league": "stations", "station_id": [f"S{i % 40}" for i in range(n)], "horizon_h": 24,
        "round_date": [i // 40 for i in range(n)], "truth_in": y, "climo_p50": 1.0,
        "dp": y * 0.5, "ref": y * 0.8, "featured": [i % 40 < 4 for i in range(n)]})


def test_groups_split_the_full_set():
    d = _df()
    sizes = {g: len(scorecard.group(d, g)) for g in scorecard.GROUPS}
    assert sizes == {"featured": 40, "network": 360, "full": 400}


def test_gain_has_the_sign_of_the_better_forecast():
    p, lo, hi = scorecard.gain_ci(_df(), "ref", "dp")
    assert lo <= p <= hi and lo > 0


def test_big_days_counts_every_event_once():
    d = _df()
    b = scorecard.big_days(d, "dp")
    assert b["hit"] + b["miss"] == b["n"] == int((d.truth_in >= 6).sum()) and b["false"] == 0 and b["bias"] < 0


def test_card_uses_identical_rows():
    d = _df()
    d.loc[:99, "ref"] = np.nan
    assert set(scorecard.card(d, ["dp", "ref"]).query("group == 'full'")["n"]) == {300}
