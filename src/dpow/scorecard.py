"""How we do at every station, not only the featured ones.

The headline board scores the featured stations. This card scores three groups
of the same resolved rounds: `featured`, `network` (every other station) and
`full`. Each comparison uses identical rows (every forecast present, with truth
and climatology), and differences carry a 90% interval from resampling whole
rounds, because the stations of one round share a storm.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import POWDER_IN, QCOLS, ROOT, pb_checkout
from .contract import stations
from .metrics import board, pinball, pooled
from .truth import resolved_rounds

HISTORY = ROOT / "history"
IDX = ["station_id", "horizon_h"]
GROUPS = ("featured", "network", "full")
BIG = (6.0, 10.0)
REFS = ("baseline-consensus", "baseline-nbm")


def live_frame(league: str, begin: date, end: date, refs: tuple[str, ...] = REFS) -> pd.DataFrame:
    """One row per (round, station, horizon) we forecast that has resolved:
    our columns (raw_in, dp = what we sent, quantiles, prob_6in), one column
    per reference, truth_in, climo_p50 and featured."""
    tr = resolved_rounds(league)
    if tr.empty:
        return pd.DataFrame()
    sub = pb_checkout() / "data" / "submissions" / league
    feat = stations(league)["featured"]
    out = []
    for d, t in tr.groupby("round_date"):
        h = HISTORY / league / f"{d.isoformat()}.csv"
        c = sub / d.isoformat() / "baseline-climatology.csv"
        if not (begin <= d <= end and h.exists() and c.exists()):
            continue
        ours = pd.read_csv(h).set_index(IDX)
        if "raw_in" not in ours:
            continue
        keep = [x for x in ("raw_in", *QCOLS, "prob_6in") if x in ours]
        j = ours[keep].assign(dp=ours["snowfall_in"])
        j = j.join(t.set_index(IDX)["truth_in"], how="inner")
        j["climo_p50"] = pd.read_csv(c).set_index(IDX)["snowfall_in"].reindex(j.index)
        for name in refs:
            p = sub / d.isoformat() / f"{name}.csv"
            j[name] = pd.read_csv(p).set_index(IDX)["snowfall_in"].reindex(j.index) if p.exists() else np.nan
        out.append(j.reset_index().assign(round_date=d))
    if not out:
        return pd.DataFrame()
    df = pd.concat(out, ignore_index=True).dropna(subset=["truth_in", "climo_p50"])
    df["league"] = league
    df["featured"] = df["station_id"].map(feat).fillna(False).astype(bool)
    return df


def group(df: pd.DataFrame, name: str) -> pd.DataFrame:
    return df if name == "full" else df[df["featured"] == (name == "featured")]


def big_days(d: pd.DataFrame, col: str, inches: float = POWDER_IN) -> dict:
    """24 h days at or over `inches`: error and bias on the days it fell, and
    hits, misses and false alarms of the forecast crossing the same line."""
    g = d[d["horizon_h"] == 24].dropna(subset=[col])
    y, f = g["truth_in"] >= inches, g[col] >= inches
    e = (g[col] - g["truth_in"])[y]
    hit, miss, false = int((y & f).sum()), int((y & ~f).sum()), int((~y & f).sum())
    n = hit + miss + false
    return {"n": int(y.sum()), "mae": float(e.abs().mean()) if len(e) else None,
            "bias": float(e.mean()) if len(e) else None,
            "hit": hit, "miss": miss, "false": false, "csi": hit / n if n else None}


def gain_ci(d: pd.DataFrame, new: str, old: str, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Pooled skill of `new` minus `old` on identical rows, with a 90%
    interval from resampling rounds (point, low, high)."""
    g = d.dropna(subset=[new, old])
    e = pd.DataFrame({"n": (g[new] - g["truth_in"]).abs(), "o": (g[old] - g["truth_in"]).abs(),
                      "r": (g["climo_p50"] - g["truth_in"]).abs(), "k": g["round_date"]}).groupby("k").sum()
    if not len(e) or e["r"].sum() <= 0:
        return (np.nan,) * 3
    a = e.to_numpy()
    s = a[np.random.default_rng(seed).integers(0, len(a), (n, len(a)))].sum(axis=1)
    s = s[s[:, 2] > 0]
    lo, hi = np.percentile(100 * (s[:, 1] - s[:, 0]) / s[:, 2], [5, 95])
    t = a.sum(axis=0)
    return float(100 * (t[1] - t[0]) / t[2]), float(lo), float(hi)


def card(df: pd.DataFrame, cols: list[str], by: tuple[str, ...] = ()) -> pd.DataFrame:
    """One line per league, group (and any extra keys) and forecast column."""
    rows = []
    for key, part in df.groupby(["league", *by]):
        key = key if isinstance(key, tuple) else (key,)
        for name in GROUPS:
            g = group(part, name).dropna(subset=cols)
            if g.empty:
                continue
            for c in cols:
                r = dict(zip(("league", *by), key), group=name, forecast=c, n=len(g),
                         stations=g["station_id"].nunique(), rounds=g["round_date"].nunique(),
                         pooled=pooled(g, c), board=board(g, c))
                for x in BIG:
                    b = big_days(g, c, x)
                    r.update({f"n{x:.0f}": b["n"], f"mae{x:.0f}": b["mae"], f"bias{x:.0f}": b["bias"],
                              f"hit{x:.0f}": b["hit"], f"false{x:.0f}": b["false"], f"csi{x:.0f}": b["csi"]})
                if c == "dp":
                    r["pinball"] = pinball(g)
                rows.append(r)
    return pd.DataFrame(rows)


def recent(leagues: list[str], days: int = 60, refs: tuple[str, ...] = REFS) -> pd.DataFrame:
    end = date.today()
    fr = [live_frame(lg, end - timedelta(days=days), end, refs) for lg in leagues]
    fr = [f for f in fr if len(f)]
    return pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()
