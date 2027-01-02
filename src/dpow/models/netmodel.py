"""A second opinion for the network stations: models fitted for the sites that
never get the multi-model Open-Meteo block, with the National Blend's site
cells (nbmx.py) as input.

The main stack is fitted, weighted and gated on the featured stations. These
learners are fitted at equal weight with that block blanked, so they see in
training what a network row has live. The forecast is the plain mean of the
main stack and every learner in the bundle. Featured rows are never touched:
there every such mix scored worse than the stack alone.

Leagues in `SERVE` get the mean as our forecast, before the fixed blend with
the public baselines. Any other league with a bundle only logs it (`net_in` in
history/), so a change can be watched on live rounds before it counts.
A row without NBM keeps the main stack's number, except in an `ALONE` league:
in Alaska, which NBM's cells do not cover, the learners score far above it.

The alps have no NBM (`NO_NBM`). Their main stack knew 142 of the 706 stations
with published truth and forecasts far too much snow at whole networks it never
saw, so there the learners, fitted on every station, stand in for it alone
(`UNSEEN`) at the stations it was not trained on, and have no say at the rest.
Pooled skill over winters 2022-24, each held out: 36.1 against 24.4 for the
median model on the old sample. In winter 2025, scored once: 44.6 against 39.9
for the same two learners on the old sample, +4.6 [2.5, 7.4], though the miss on
days of 6 in+ was 5.78 in against 5.68. On 24 live rounds (2026-11-17..12-23), blended
half and half with the consensus, at stations new to the main stack: +3.2
[2.1, 4.0] over the forecast we sent; where it was trained they gained nothing.
To serve them, set `stack.UNKNOWN_W["alps"]` to that half in the same change:
its 0.8 was chosen for the main stack's output.

Stations and observers were refitted the same way, on every station with
published truth instead of the old sample. In winter 2025, scored once, at
network stations: stations 36.7 to 38.9, +2.3 [1.8, 2.7] (+3.2 [2.6, 3.8] at
sites the old sample never had); observers 34.1 to 37.6, +3.5 [2.7, 4.1]. The
miss on days of 6 in+ fell in both (4.66 to 4.19 in and 4.56 to 4.03 in). In
the stations league the learners stand alone at sites the main stack was not
trained on; in observers they are averaged with it.

nohrsc has its own learners since 2027-01-01, fitted on every nohrsc station as
well as stations and observers (before, the observers' learners were used
there). Winters 2023 and 2024, each held out, at sites only nohrsc has: 32.3 to
35.3, +2.9 [2.5, 3.5]. This season replayed, 28 rounds (2026-12-01..28), public
blend included: 31.9 to 34.3, +2.4 [1.6, 3.2], better in 23; featured stations
+2.8 [1.6, 3.8]. Miss on days of 6 in+ 5.01 to 4.78 in; 24 h days of 6 in+
called 52 to 67, false alarms 20 to 30. nohrsc had no GFS block in training, so
the bundle names those columns in `blank` and they are dropped live too: +0.5
[0.1, 0.9] of that gain.
"""

from __future__ import annotations

import pickle
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .. import PROXY_LEAGUE, QCOLS, league_code

# Leagues whose bundle is served, not only logged. Network rows, public blend
# included, against the forecast served before, this season replayed: stations
# 38.2 to 40.1, +1.9 [1.5, 2.4], better in 28 of 29 rounds; observers 34.4 to
# 37.1, +2.7 [1.9, 3.5], 23 of 24. Live trial, stations, rounds 2026-12-23..26:
# +2.5 [1.7, 3.3]. Featured rows never change. Empty the set to go back.
SERVE: frozenset[str] = frozenset({"stations", "observers"})
# leagues forecast by the learners alone, at every station: the main stack
# scores below the public consensus there
ALONE: frozenset[str] = frozenset({"nohrsc"})
KEY = ["station_id", "horizon_h"]
REFS = ("gefs_snow_q50", "ecens_snow_q50")
NEED = "nbmx_ctr"
NO_NBM: frozenset[str] = frozenset({"alps"})  # fitted without NBM's site cells
UNSEEN: frozenset[str] = frozenset({"alps", "stations"})  # the learners alone, where the main stack was not trained
# public baselines that carry the models of the featured stations' block
PUBLIC = {"baseline-gem": "snow__gem_seamless", "baseline-gfs": "snow__gfs_seamless",
          "baseline-ukmo": "snow__ukmo_seamless"}


def path(league: str) -> Path:
    from .. import store

    return store.MODELS / f"net__{league}.pkl"


def load(league: str) -> list[dict] | None:
    """[{learner, feats, ratio, model, n, blank?}, ...] or None when there is no bundle.

    A served (`ALONE`) league has its own file and never borrows another's: the
    observers bundle is only logged, so it is swapped freely, and nohrsc once
    changed with it unseen. No file there means no forecast, not another model."""
    p = path(league)
    return pickle.loads(p.read_bytes()) if p.exists() else None


def _public(X: pd.DataFrame, league: str, d: date) -> pd.DataFrame:
    from .stack import _baselines

    base = _baselines(league, d)
    key = pd.MultiIndex.from_frame(X[KEY])
    for name, col in PUBLIC.items():
        if name in base:
            v = pd.to_numeric(base[name]["snowfall_in"], errors="coerce").reindex(key).to_numpy(float)
            X[col] = np.where(np.isfinite(v), v, X[col] if col in X else np.nan)
        elif col not in X:
            X[col] = np.nan
    p = X[list(PUBLIC.values())]
    return X.assign(pub_mean=p.mean(axis=1), pub_max=p.max(axis=1), pub_n=p.notna().sum(axis=1).astype("float32"))


def predict(models: list[dict], X: pd.DataFrame, league: str, d: date) -> pd.DataFrame:
    """One column per learner, on X's rows. A learner's `blank` columns are
    withheld from it: inputs its league has live but did not have in training."""
    X = X.reset_index(drop=True).copy()
    X["league_code"] = league_code(PROXY_LEAGUE.get(league, league))
    X["ref_snow"] = X[[c for c in REFS if c in X]].median(axis=1)
    if any("pub_mean" in m["feats"] for m in models):
        X = _public(X, league, d)
    out = {}
    for i, m in enumerate(models):
        Z = X.drop(columns=m.get("blank", []), errors="ignore")
        Z = Z.assign(stn_ratio=Z["station_id"].map(pd.Series(m["ratio"])))
        Z = pd.concat([Z, pd.DataFrame(np.nan, index=Z.index, columns=[c for c in m["feats"] if c not in Z])], axis=1)
        if m["learner"] == "nn":
            v = m["model"].predict(Z)["nn_q50"]
        else:
            import lightgbm as lgb

            v = lgb.Booster(model_str=m["model"]).predict(Z[m["feats"]].astype("float32"))
        out[f"{i}_{m['learner']}"] = np.clip(np.asarray(v, float), 0, 200)
    return pd.DataFrame(out, index=X.index)


def apply(pred: pd.DataFrame, X: pd.DataFrame, league: str, d: date, featured: set[str],
          nbm: pd.DataFrame | None, models: list[dict] | None = None,
          known: set[str] | None = None) -> tuple[pd.DataFrame, dict | None]:
    """Adds `net_in` (NaN where this layer has no say), `nn_in` (the neural net
    alone, logged so the two can be compared later) and, in a served league,
    puts it in place of the median at those rows. `known`: the stations the
    main stack was trained on (an `UNSEEN` league needs it)."""
    pred = pred.reset_index(drop=True).assign(net_in=np.nan, nn_in=np.nan)
    models = load(league) if models is None else models
    if not models or (league not in NO_NBM and (nbm is None or not len(nbm))):
        return pred, None
    if league not in ALONE and league not in NO_NBM and not nbm[NEED].notna().any():
        return pred, None  # an outage, not a site outside NBM's cells
    if league in UNSEEN and not known:
        return pred, None
    if league not in ALONE:
        X = X[~X["station_id"].isin(featured)]
    X = X.drop(columns=[c for c in X if c.startswith("nbmx_")])
    if league in UNSEEN:
        X = X[~X["station_id"].isin(known)]
    if league not in NO_NBM:
        X = X.merge(nbm.drop(columns="round_date", errors="ignore"), on=KEY, how="left")
    if league in UNSEEN:  # a row needs one of the ensembles, as for the main stack
        X = X[X[[c for c in REFS if c in X]].notna().any(axis=1)].reset_index(drop=True)
    elif league not in ALONE:
        X = X[X[NEED].notna()].reset_index(drop=True)
    if X.empty:
        return pred, None
    ours = pred.set_index(KEY)["snowfall_in"].reindex(pd.MultiIndex.from_frame(X[KEY])).to_numpy(float)
    P = predict(models, X, league, d)
    nn = P[[c for c in P if c.endswith("_nn")]].mean(axis=1).to_numpy()
    P = P.to_numpy()
    mean = pd.Series((P if league in ALONE or league in UNSEEN else np.column_stack([P, ours])).mean(axis=1),
                     index=pd.MultiIndex.from_frame(X[KEY]))
    v = mean.reindex(pd.MultiIndex.from_frame(pred[KEY])).to_numpy()
    has = np.isfinite(v)
    pred["net_in"] = v
    pred["nn_in"] = pd.Series(nn, index=mean.index).reindex(pd.MultiIndex.from_frame(pred[KEY])).to_numpy()
    served = league in SERVE or league in ALONE
    if served and has.any():
        old, new = pred.loc[has, "snowfall_in"], pd.Series(v[has], index=pred.index[has])
        ratio = (new / old.where(old > 0.05)).clip(0.5, 2.0).fillna(1.0)
        for c in [c for c in QCOLS if c != "p50"]:
            side = np.minimum if int(c[1:]) < 50 else np.maximum
            pred.loc[has, c] = side(pred.loc[has, c] * ratio, new)
        pred.loc[has, "snowfall_in"] = pred.loc[has, "p50"] = new
    return pred, {"rows": int(has.sum()), "learners": [m["learner"] for m in models], "served": served}
