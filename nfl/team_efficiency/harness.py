"""The NFL rating in the backtest harness (A5-port): what models/nfl/team_efficiency/backtest.py runs.

Fold (season t): the forecast is the published one. The penalties are the tested version's own (its record's
`lambda` and `lambda_schedule`, chosen on seasons before the registered test season), the margin line (home field and
a slope on the rating gap) is fit on the seasons before t, and each regular-season game of t from week MIN_WEEK + 1 on
is forecast from ratings on that season's plays through the week before. Rows are games; the bootstrap resamples weeks.

Everything is read through the harness's loader: plays from the play-by-play tables by the rule of the dbt model
`stg_nfl_plays` (tests/test_football.py holds the two equal play for play), games from the same tables, and the
neutral-site flag and the closing line from the schedule table. The closing line is an aggregate benchmark in
`secondary` only: never an input, never shown per game.

Baselines: `home` (home field alone), `raw` (raw EPA/play), `adjusted` (the schedule-corrected numbers the site shows).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from football.common.filters import nfl_garbage_time
from nfl.team_efficiency import adjusted as A
from sparvi import registry

MODEL = "nfl_team_efficiency"
PBP = ["season", "week", "game_id", "play_id", "season_type", "posteam", "defteam", "home_team", "away_team", "home_score",
       "away_score", "qtr", "wp", "epa", "pass", "rush", "two_point_attempt", "qb_kneel", "qb_spike"]
LINES = {"point": ["d_ridge"], "home": [], "raw": ["d_raw"], "adjusted": ["d_adj"]}


def penalties() -> tuple[float, tuple[float, float]]:
    """The tested version's forecast penalty and schedule penalties, from its version record."""
    m = registry.get(MODEL)
    rec = json.loads((m.dir / "versions" / f"{m.version}.json").read_text(encoding="utf-8"))["metrics"]
    return rec["lambda"], tuple(rec["lambda_schedule"])


def _pbp(loader, seasons, as_of) -> pd.DataFrame:
    p = pd.concat([loader.load(f"pbp_{s}", as_of, columns=PBP) for s in seasons], ignore_index=True)
    return p[p["season_type"] == "REG"]


def plays_of(p: pd.DataFrame) -> pd.DataFrame:
    """The efficiency plays of regular-season play-by-play rows, as `stg_nfl_plays` keeps them: passes and runs with an
    EPA and both teams named; no two-point tries, kneel-downs or spikes."""
    zero = lambda c: p[c].fillna(0) == 0  # noqa: E731
    keep = (p["posteam"].notna() & p["defteam"].notna() & ((p["pass"] == 1) | (p["rush"] == 1)) & p["epa"].notna()
            & zero("two_point_attempt") & zero("qb_kneel") & zero("qb_spike"))
    d = p[keep]
    out = pd.DataFrame({"season": d["season"].astype(int), "week": d["week"].astype(int), "game_id": d["game_id"], "play_id": d["play_id"],
                        "offense": d["posteam"], "defense": d["defteam"], "is_home": (d["posteam"] == d["home_team"]).astype(int),
                        "is_pass": (d["pass"] == 1).to_numpy(), "is_garbage": nfl_garbage_time(d["qtr"], d["wp"]), "epa": d["epa"].astype(float)})
    return out.sort_values(["season", "week", "game_id", "play_id"]).reset_index(drop=True)


def games_of(p: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """One row per regular-season game on file with a final score: teams and margin from the play-by-play rows, the
    neutral-site flag and the closing line (home team favored by that many points) from the schedule."""
    g = p.groupby("game_id", sort=True).agg(season=("season", "first"), week=("week", "first"), home_team=("home_team", "first"),
                                            away_team=("away_team", "first"), home_score=("home_score", "first"),
                                            away_score=("away_score", "first")).reset_index()
    g = g[g["home_score"].notna() & g["away_score"].notna()]
    s = sched.drop_duplicates("game_id").set_index("game_id")
    g = g.assign(season=g["season"].astype(int), week=g["week"].astype(int), margin=(g["home_score"] - g["away_score"]).astype(float),
                 home_site=(g["game_id"].map(s["location"]) != "Neutral").astype(int), line=g["game_id"].map(s["spread_line"]).astype(float))
    return g[["season", "week", "game_id", "home_team", "away_team", "home_site", "margin", "line"]].reset_index(drop=True)


def gaps(loader, seasons, as_of) -> pd.DataFrame:
    """Each next-week game of `seasons` as known on `as_of`, with the rating gaps from plays through the week before."""
    # Kept on the loader that served the rows (a fit is deterministic), never across loaders: the future-poisoning
    # test's loader serves other rows and must build its own.
    if not hasattr(loader, "_nfl_rating_gaps"):
        loader._nfl_rating_gaps = {}
    _GAPS = loader._nfl_rating_gaps
    key = (tuple(seasons), pd.Timestamp(as_of))
    if key not in _GAPS:
        p = _pbp(loader, seasons, as_of)
        sched = loader.load("schedules", as_of, columns=["game_id", "location", "spread_line"])
        lam, lam_s = penalties()
        base = A.variant(plays_of(p), A.SEARCH_GT, "all")
        _GAPS[key] = A.predictions(base, games_of(p, sched), lam, list(seasons), lam_s)
    return _GAPS[key].copy()


def line_fit(train: pd.DataFrame, cols: list[str]) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(train[["home_site", *cols]].to_numpy(float), train["margin"].to_numpy(float), rcond=None)
    return coef


def fit(loader, fold, permute_seed: int | None = None) -> dict:
    tr = gaps(loader, fold.train_seasons, fold.train_until)
    if permute_seed is not None:      # the label-permutation leakage test: the training games' margins shuffled
        tr["margin"] = np.random.default_rng(permute_seed).permutation(tr["margin"].to_numpy())
    return {k: line_fit(tr, cols) for k, cols in LINES.items()}


def predict(fitted: dict, loader, fold) -> pd.DataFrame:
    te = gaps(loader, [fold.test_season], fold.decision_date)
    out = pd.DataFrame({"entity_id": te["game_id"].to_numpy(), "week_block": (te["season"] * 100 + te["week"]).to_numpy(),
                        "week": te["week"].to_numpy(), "line": te["line"].to_numpy()})
    for k, cols in LINES.items():
        out[k] = te[["home_site", *cols]].to_numpy(float) @ fitted[k]
    return out


def outcome(loader, fold) -> pd.DataFrame:
    p = _pbp(loader, [fold.test_season], fold.resolve_after)
    g = games_of(p, loader.load("schedules", fold.resolve_after, columns=["game_id", "location", "spread_line"]))
    return pd.DataFrame({"entity_id": g["game_id"].to_numpy(), "y": g["margin"].to_numpy(float)})


def secondary(df: pd.DataFrame) -> dict:
    """Reported with the run, never gated: the closing line's error on the games that have one (an aggregate), and the
    rating's error by part of the season."""
    err = lambda d, c: round(float((d["y"] - d[c]).abs().mean()), 4)  # noqa: E731
    cl = df[df["line"].notna()]
    part = pd.cut(df["week"], [0, 9, 13, 99], labels=["weeks 4 to 9", "weeks 10 to 13", "weeks 14 on"])
    out = {"by_part_of_season": {str(k): {"games": int(len(g)), "rating": err(g, "point"), "home": err(g, "home")}
                                 for k, g in df.groupby(part, observed=True)}}
    if len(cl):
        out["closing_line_benchmark"] = {"games": int(len(cl)), "share_of_games": round(len(cl) / len(df), 4),
                                         "margin_mae": {"line": err(cl, "line"), "rating": err(cl, "point"), "home": err(cl, "home")}}
    return out
