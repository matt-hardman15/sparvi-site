"""DEF-PROFILE in the backtest harness: the test registered in cfb/defense/registration.yml before anything was
fitted. Does a defender's profile carry over a change of team better than his plain rate does?

Fold (outcome season t): the profile has no fitted weights (each season's values come from that season's lines and
plays alone, with the settings chosen on outcome seasons 2017 to 2024), so fit only reads the settings and records the
label-permutation seed.
  predict   as of February 1 of season t: the season t-1 profile. For every regular and every component graded at his
            position: point = his opponent-adjusted, shrunk rate; last_season = his raw rate; adjusted_only = his
            adjusted rate before shrinkage (reported, not a baseline). Each standardized within component and
            position, which changes no rank inside a cell. entity_id = "<athlete id>:<component>"; `player` is the
            bootstrap block.
  outcome   the season t profile: the opponent-adjusted (not shrunk) rate, standardized within component and position
            among regulars in both seasons, for those of them whose team in season t differs from season t-1.
  secondary reported, never gated (the registration's `reported_not_gated`): the same comparison for every regular,
            by position and by component, adjustment alone, split-half reliability adjusted against raw, and whether
            a player's game still follows the offense he faced after adjustment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest import metrics
from cfb.defense import engine as G

WITHIN = ["fold", "component", "position"]
_SEEN: dict = {}          # the clean run's frames for `secondary`, which the runner gives only the scored rows


def _z(d: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = d.copy()
    for c in cols:
        out[c] = out.groupby(["component", "pos"])[c].transform(lambda v: (v - v.mean()) / v.std() if len(v) > 1 and v.std() > 0 else 0.0)
    return out


def fit(loader, fold, permute_seed: int | None = None) -> dict:
    return {"settings": G.load_settings(), "permute_seed": permute_seed}


def predict(fitted, loader, fold) -> pd.DataFrame:
    t, settings, seed = fold.test_season, fitted["settings"], fitted["permute_seed"]
    x = G.games(loader, t - 1, fold.decision_date, settings, seed)
    ros = G.roster(loader, t - 1, fold.decision_date)
    prof = G.table(x, ros, G.conferences(loader, t - 1, fold.decision_date), t - 1, settings)
    p = prof[prof["regular"] & prof["graded"] & prof["raw"].notna() & prof["shrunk"].notna()]
    p = _z(p, ["shrunk", "raw", "adj"])
    out = pd.DataFrame({"entity_id": p["pid"] + ":" + p["component"], "point": p["shrunk"], "last_season": p["raw"],
                        "adjusted_only": p["adj"], "player": p["pid"], "component": p["component"], "position": p["pos"],
                        "team_prev": p["team"]}).reset_index(drop=True)
    if seed is None and loader.poison is None:
        _SEEN[t] = {"pred": out, "games": x, "roster": ros, "settings": settings}
    return out


def pairs(loader, fold) -> pd.DataFrame:
    """Every regular in both seasons and each of his graded components: the season-t outcome and whether he moved."""
    t, settings = fold.test_season, G.load_settings()
    prev = G.season_profile(loader, t - 1, fold.resolve_after, settings)
    cur = G.season_profile(loader, t, fold.resolve_after, settings)
    return G.movers(prev, cur, settings, every=True)


def outcome(loader, fold) -> pd.DataFrame:
    d = pairs(loader, fold)
    if fold.test_season in _SEEN:
        _SEEN[fold.test_season]["pairs"] = d
    m = d[d["mover"]]
    return pd.DataFrame({"entity_id": m["entity_id"], "y": m["y"]}).reset_index(drop=True)


def _vs(df: pd.DataFrame, a: str = "point", b: str = "last_season") -> dict:
    x, y = metrics.score_in(df, "spearman_r", a, "y", WITHIN), metrics.score_in(df, "spearman_r", b, "y", WITHIN)
    return {"n": int(len(df)), "players": int(df["player"].nunique()), a: round(x, 4), b: round(y, 4), "edge": round(x - y, 4)}


def secondary(df: pd.DataFrame) -> dict:
    out = {"movers_adjustment_alone": _vs(df, "adjusted_only"),
           "by_position": {p: _vs(d) for p, d in df.groupby("position")},
           "by_component": {k: _vs(d) for k, d in df.groupby("component")}}
    every, rel, tracks = [], {}, {}
    for t, seen in sorted(_SEEN.items()):
        if "pairs" not in seen:
            continue
        e = seen["pred"].merge(seen["pairs"][["entity_id", "y", "mover"]], on="entity_id").assign(fold=t)
        every.append(e)
        for k in G.COMPONENTS:
            raw, adj = G.split_half(seen["games"], seen["roster"], k, adjusted=False), G.split_half(seen["games"], seen["roster"], k)
            rel[k] = {p: {"raw": round(raw[p][0], 3), "adjusted": round(adj[p][0], 3), "players": raw[p][1]} for p in raw if p in adj}
            r, a = G.tracks_offense(seen["games"], k, seen["settings"])
            tracks[k] = {"raw": round(r, 4), "adjusted": round(a, 4)}
        out["predictor_season"] = t - 1
    if every:
        e = pd.concat(every, ignore_index=True)
        out["every_regular"] = _vs(e)
        out["stayers"] = _vs(e[~e["mover"]])
        out["split_half"], out["tracks_offense"] = rel, tracks
    return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in out.items()}
