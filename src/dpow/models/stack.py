"""Stacking on the public baselines (never on other competitors).

PowderBench's baselines (`baseline-*`: NBM, HRRR, WPC percentiles, NDFD
forecaster grids, model consensus, ...) are merged into each round a few
hours before the cutoff, so our later update passes can see them. From our
own resolved rounds this layer learns, per league:

- the single baseline partner that best complements our model, and
- a blend weight w (on a grid) for p50, minimising MAE on past rounds.

It only switches on with enough history (MIN_ROUNDS) and a real gain
(MIN_GAIN), and only where the partner covers the station. The partner is
capped at our own p90 (`capped`), in the fit and when applied: it may move us
inside the range our model allows, not drag a confident dry forecast to a
foot of snow (WPC, 2026-11-05, Colorado at 72 h: half of that cost a round). Quantiles are
blended when the partner has them (WPC); otherwise ours are rescaled by the
p50 change. P(>=6") blends the same way where the partner reports it.

That layer is tuned on the featured stations, where it rarely helps. The other
stations have no multi-model input of ours, and there the public consensus is
the better forecast of the two, so they get a fixed half-and-half blend
(`FIXED`). Measured on the rounds of 2026-11-17..12-18 (`scorecard`, pooled
skill, 90% interval over rounds): stations +4.4 [3.2, 5.6], observers +2.7
[1.6, 3.7], alps +9.0 [6.2, 12.2], resorts-na +3.8 [1.5, 6.1]. The weight is
not refitted: one learned from a few rounds lost half the gain in the alps.
It hurts in nordic, japan and world, which keep the learned layer alone.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .. import QCOLS, ROOT, pb_checkout
from ..contract import stations
from ..truth import resolved_rounds
from . import online

HISTORY = ROOT / "history"
SKIP = ("baseline-zeros", "baseline-climatology", "baseline-persistence")
LOOKBACK = 40
MIN_ROUNDS = 8
MIN_GAIN = 0.02
GRID = np.round(np.arange(0.0, 0.81, 0.1), 2)  # partner weight; ours keeps >= 0.2

# league -> logistic (intercept, log1p, log1p^2) of the served 24 h median,
# for P(6 in+). In nohrsc the main stack's own odds lost to the base rate.
# These, fitted on earlier rounds only, cut its Brier score by 19% [12, 31]
# over 13 rounds (2026-12-05..17) and beat the base rate by the same.
ODDS = {"nohrsc": (-7.0469, 4.4221, -0.2903)}

# league -> how far p75 and p90 are moved away from the median. Empty: resorts-na
# had 1.3 until its blend was scaled (RESCALE), which widens the range by itself.
# With both, pinball loss was 0.9% worse than before the scaling; with the
# scaling alone it is 1.8% [0.6, 2.7] better (31 rounds).
SPREAD: dict[str, float] = {}

# Leagues whose finished blend is scaled a second time, by the factor its own
# past rounds call for. The online layer lifts our half only, and in resorts-na
# the blend still came to 67% of the snow reported. Walking forward over 31
# rounds (2026-11-21..12-21) this took pooled skill from 40.4 to 42.7, +2.3
# [1.1, 3.4] (resampling whole weeks: [0.7, 3.3], no week lost), and the miss on
# days of 6 in+ from 6.00 to 5.42 in. Dry days pay for it: 0.32 to 0.36 in.
RESCALE = frozenset({"resorts-na"})
RESOLVE_LAG = 5  # days before a round's truth is known, for replaying past blends

CONSENSUS, NBM = "baseline-consensus", "baseline-nbm"
FIXED_W = 0.5
# the network models (netmodel.ALONE) already see the public GEM, GFS and UKMO
FIXED_WS = {"nohrsc": 1 / 3}
# nohrsc in Alaska, without NBM: 17 rounds, skill 15.4 (weight chosen with the
# scored round left out) against 13.2 for the consensus and 6.6 at one third
ALASKA_W = {"nohrsc": 5 / 6}
# Network stations by whether the main stack was trained on them (its
# station_ratio has them), 2026-11-17..12-22, gain over one half everywhere:
# trained on, a quarter: stations +1.2 [0.9, 1.7], observers +1.3 [0.7, 2.0],
# alps +1.4 [0.4, 2.2]. Not trained on: only the alps gain from more (three in
# four of them have no published truth; our raw forecast there runs far too high).
# A station moves group by itself once a retrain includes it.
KNOWN_W = {"stations": 0.25, "observers": 0.25, "alps": 0.25}
UNKNOWN_W = {"alps": 0.8}
# league -> (partners and their shares, every station or the network only).
# A partner without a row hands its share to the others.
FIXED: dict[str, tuple[dict[str, float], bool]] = {
    "stations": ({CONSENSUS: 2.0, NBM: 1.0}, False),
    "observers": ({CONSENSUS: 1.0}, False),
    "alps": ({CONSENSUS: 1.0}, False),
    "resorts-na": ({NBM: 1.0}, True),
    "nohrsc": ({CONSENSUS: 1.0}, True),
}


def _baselines(league: str, d: date) -> dict[str, pd.DataFrame]:
    out = {}
    for p in sorted((pb_checkout() / "data" / "submissions" / league / d.isoformat()).glob("baseline-*.csv")):
        if p.stem in SKIP:
            continue
        try:
            out[p.stem] = pd.read_csv(p).set_index(["station_id", "horizon_h"])
        except Exception:
            continue
    return out


def capped(base: pd.Series, p50: pd.Series, p90: pd.Series) -> pd.Series:
    """The partner's value, no higher than our own p90 (or p50 if larger)."""
    p90 = p90.reindex(base.index)
    hi = np.maximum(p90, p50.reindex(base.index).fillna(0.0))  # no stored p90: no cap
    return base.where(hi.isna(), np.minimum(base, hi))


def _raw_p90(ours: pd.DataFrame) -> pd.Series:
    """History stores p90 after post-processing; undo that round's overall
    scaling so it sits next to `raw_in`."""
    ok = ours["raw_in"] > 0.1
    f = float((ours.loc[ok, "snowfall_in"] / ours.loc[ok, "raw_in"]).median()) if ok.sum() > 5 else 1.0
    return ours["p90"] / (f if np.isfinite(f) and f > 0 else 1.0)


def _featured(league: str) -> set[str]:
    st = stations(league)
    return set(st.index[st["featured"]])


def fit(league: str, before: date) -> dict | None:
    tr = resolved_rounds(league)
    tr = tr[tr["round_date"] < before]
    # the headline board is scored on the featured stations, so that is where
    # the partner and the weight are chosen (network rows outnumber them 7:1)
    feat = _featured(league)
    if feat:
        tr = tr[tr["station_id"].isin(feat)]
    rows = []
    for d in sorted(tr["round_date"].unique())[-LOOKBACK:]:
        h = HISTORY / league / f"{d.isoformat()}.csv"
        if not h.exists():
            continue
        ours = pd.read_csv(h)
        if "raw_in" not in ours:
            continue
        if feat:  # the network rows are blended differently (FIXED): not our scaling
            ours = ours[ours["station_id"].isin(feat)]
        t = tr[tr["round_date"] == d].set_index(["station_id", "horizon_h"])["truth_in"]
        # the model's own output, before the online layer: that layer's early
        # version scaled five stations rounds by 4x, and a weight learned from
        # those rows would describe that bug, not the model
        ours = ours.assign(q90=_raw_p90(ours) if "p90" in ours else np.nan).set_index(["station_id", "horizon_h"])
        o = ours["raw_in"]
        for name, b in _baselines(league, d).items():
            j = pd.concat([o.rename("ours"), b["snowfall_in"].rename("base"), t.rename("truth")],
                          axis=1).dropna()
            j["base"] = capped(j["base"], j["ours"], ours["q90"])
            if len(j):
                rows.append(j.assign(partner=name, round=d))
    if not rows:
        return None
    df = pd.concat(rows)
    best = None
    for name, g in df.groupby("partner"):
        if g["round"].nunique() < MIN_ROUNDS:
            continue
        mae0 = (g["ours"] - g["truth"]).abs().mean()
        maes = [((1 - w) * g["ours"] + w * g["base"] - g["truth"]).abs().mean() for w in GRID]
        i = int(np.argmin(maes))
        gain = 1 - maes[i] / mae0 if mae0 else 0.0
        if GRID[i] > 0 and gain >= MIN_GAIN and (best is None or gain > best["gain"]):
            best = {"partner": name, "w": float(GRID[i]), "gain": float(gain), "rounds": int(g["round"].nunique())}
    return best


def apply(pred: pd.DataFrame, league: str, d: date,
          known: set[str] | None = None) -> tuple[pd.DataFrame, dict | None]:
    """The fixed blend where the league has one, the learned layer elsewhere.
    `known`: the stations the main stack was trained on, when there is one."""
    if league not in FIXED:
        return apply_learned(pred, league, d)
    pred = pred.reset_index(drop=True)
    shares, everyone = FIXED[league]
    net = pd.Series(True, index=pred.index) if everyone else ~pred["station_id"].isin(_featured(league))
    out, info = apply_fixed(pred[net], league, d, shares, known)
    if net.all():
        return out, info
    kept, learned = apply_learned(pred[~net], league, d)
    kept.index = pred.index[~net]
    return pd.concat([out, kept]).sort_index()[pred.columns], {**(learned or {}), **info}


def odds(pred: pd.DataFrame, league: str) -> pd.DataFrame:
    """P(6 in+) from the forecast as served, in the leagues of `ODDS`."""
    if league not in ODDS:
        return pred
    a, b, c = ODDS[league]
    x = np.log1p(pred["snowfall_in"].clip(lower=0))
    p = 1 / (1 + np.exp(-(a + b * x + c * x**2)))
    return pred.assign(prob_6in=pred["prob_6in"].where(pred["horizon_h"] != 24, p))


def spread(pred: pd.DataFrame, league: str) -> pd.DataFrame:
    """Wider p75 and p90 in the leagues of `SPREAD`; the median and the rest stay."""
    if league not in SPREAD:
        return pred
    m, k = pred["snowfall_in"], SPREAD[league]
    return pred.assign(**{c: (m + k * (pred[c] - m).clip(lower=0)).clip(upper=200) for c in ("p75", "p90")})


def past_blends(league: str, before: date) -> pd.DataFrame:
    """What today's settings would have sent for our resolved rounds: the
    online factor known at the time, then the half with the partners."""
    h = online.our_history(league, before)
    if h.empty:
        return h
    shares, w, out = FIXED[league][0], FIXED_WS.get(league, FIXED_W), []
    for d, g in h.groupby("round_date"):
        own = g["snowfall_in"] * online.factor(h[h["round_date"] <= d - timedelta(days=RESOLVE_LAG)])
        base, key = _baselines(league, d), pd.MultiIndex.from_frame(g[["station_id", "horizon_h"]])
        tot, wsum = np.zeros(len(g)), np.zeros(len(g))
        for name, share in shares.items():
            if name in base:
                v = pd.to_numeric(base[name]["snowfall_in"], errors="coerce").reindex(key).to_numpy()
                tot, wsum = tot + np.nan_to_num(v) * share, wsum + np.isfinite(v) * share
        out.append(g.assign(snowfall_in=np.where(wsum > 0, (1 - w) * own + w * tot / np.where(wsum > 0, wsum, 1), own)))
    return pd.concat(out, ignore_index=True)


def rescale(pred: pd.DataFrame, league: str, d: date) -> tuple[pd.DataFrame, float | None]:
    """The finished blend times its own factor (`RESCALE`); the odds stay."""
    if league not in RESCALE:
        return pred, None
    f = online.factor(past_blends(league, d))
    print(f"stack {league}: blend x{f:.2f}", flush=True)
    return pred.assign(**{c: (pred[c] * f).clip(0, 200) for c in ("snowfall_in", *QCOLS)}), round(f, 3)


def apply_fixed(pred: pd.DataFrame, league: str, d: date, shares: dict[str, float],
                known: set[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Half ours (or FIXED_WS, KNOWN_W, UNKNOWN_W), half the partners' weighted mean, at the rows they cover."""
    w = FIXED_WS.get(league, FIXED_W)
    ak = pred["station_id"].str.contains(":AK:", regex=False).to_numpy(bool)
    ws = np.full(len(pred), w)
    if known:
        ws = np.where(pred["station_id"].isin(known), KNOWN_W.get(league, w), UNKNOWN_W.get(league, w))
    ws = np.where(ak & (league in ALASKA_W), ALASKA_W.get(league, w), ws)
    base = _baselines(league, d)
    key = pd.MultiIndex.from_frame(pred[["station_id", "horizon_h"]])
    tot, wsum = np.zeros(len(pred)), np.zeros(len(pred))
    used = []
    for name, share in shares.items():
        if name not in base:
            continue
        v = pd.to_numeric(base[name]["snowfall_in"], errors="coerce").reindex(key).to_numpy()
        ok = np.isfinite(v)
        tot[ok] += share * v[ok]
        wsum[ok] += share
        used.append(name)
    has = (wsum > 0) & pred["snowfall_in"].notna().to_numpy()
    info = {"fixed": "+".join(used) or None, "fixed_w": round(w, 3), "fixed_rows": int(has.sum()),
            "fixed_mean_w": round(float(ws[has].mean()), 3) if has.any() else None}
    p = pred.copy()
    if has.any():
        old = p.loc[has, "snowfall_in"]
        new = (1 - ws[has]) * old + ws[has] * tot[has] / wsum[has]
        ratio = (new / old.where(old > 0.05)).clip(0.5, 2.0).fillna(1.0)
        # the median must stay the median: the schema step sorts the
        # quantiles, and would otherwise put our old p75 in its place
        for c in ("p10", "p25"):
            p.loc[has, c] = np.minimum(p.loc[has, c] * ratio, new)
        for c in ("p75", "p90"):
            p.loc[has, c] = np.maximum(p.loc[has, c] * ratio, new)
        p.loc[has, "snowfall_in"] = p.loc[has, "p50"] = new
    print(f"stack {league}: fixed {info['fixed']} mean w={info['fixed_mean_w']}, "
          f"{int(has.sum())} of {len(p)} rows", flush=True)
    return p, info


def apply_learned(pred: pd.DataFrame, league: str, d: date) -> tuple[pd.DataFrame, dict | None]:
    cfg = fit(league, d)
    if not cfg:
        return pred, None
    base = _baselines(league, d).get(cfg["partner"])
    if base is None:
        return pred, {**cfg, "applied": 0}
    w = cfg["w"]
    p = pred.set_index(["station_id", "horizon_h"]).copy()
    b = base.reindex(p.index).copy()
    for c in ("snowfall_in", *QCOLS):
        if c in b:
            b[c] = capped(b[c], p["snowfall_in"], p["p90"])
    has = b["snowfall_in"].notna()
    new50 = (1 - w) * p["snowfall_in"] + w * b["snowfall_in"]
    if all(c in b for c in QCOLS):
        for c in QCOLS:
            ok = has & b[c].notna()
            p.loc[ok, c] = (1 - w) * p.loc[ok, c] + w * b.loc[ok, c]
    else:
        ratio = (new50 / p["snowfall_in"].where(p["snowfall_in"] > 0.05)).clip(0.5, 2.0).fillna(1.0)
        for c in QCOLS:
            p.loc[has, c] = p.loc[has, c] * ratio[has]
    p.loc[has, "snowfall_in"] = new50[has]
    p.loc[has, "p50"] = new50[has]
    if "prob_6in" in b:
        ok = has & b["prob_6in"].notna() & p["prob_6in"].notna()
        p.loc[ok, "prob_6in"] = (1 - w) * p.loc[ok, "prob_6in"] + w * b.loc[ok, "prob_6in"]
    print(f"stack {league}: {cfg['partner']} w={w} (gain {cfg['gain']:.1%} over {cfg['rounds']} rounds), "
          f"{int(has.sum())} rows", flush=True)
    return p.reset_index(), {**cfg, "applied": int(has.sum())}
