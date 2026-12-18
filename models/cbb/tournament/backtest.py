"""The NCAA tournament game forecasts in the backtest harness (REV-8, PLAN-march-madness §4).

Fold (season t, the year it ends): the published spread and the seed baseline's slope are fit on the seasons before t,
read as of the October 31 before t starts. Season t's tournament games are then forecast each from that season's games
before its own day (model.walk), on a neutral court, with the ratings alone (cbb/tournament/game.py).

Rows: one per NCAA tournament game of season t, First Four included. `point` is the home-listed team's chance to win;
`seed` is the baseline's. y: whether the home-listed team won.
"""
from __future__ import annotations

import pandas as pd

from cbb.ratings import model as M
from cbb.ratings import scoring as S
from cbb.tournament import game as G


def _seasons(fold) -> list[int]:
    return [int(s) for s in fold.train_seasons]


def fit(loader, fold) -> dict:
    seasons = _seasons(fold)                         # the first only seeds the next one's prior
    g = M.load_games(loader, seasons, fold.train_until)
    f = M.walk(g, seasons[1:], M.PUBLISHED)
    t = pd.concat([G.ncaa_games(loader, s, fold.train_until) for s in seasons[1:]], ignore_index=True)
    return {"margin_sd": S.fixed_from(f)["margin_sd"], "seed_slope": G.seed_fit(t["seed_diff"], t["home_won"]),
            "fit_games": int(len(f)), "fit_tournament_games": int(len(t))}


def predict(fitted, loader, fold) -> pd.DataFrame:
    t = int(fold.test_season)
    g = M.load_games(loader, [*_seasons(fold), t], fold.decision_date)
    walk = M.walk(g, [t], M.PUBLISHED)
    games = G.ncaa_games(loader, t, fold.decision_date)
    first_four = games["day"].isin(sorted(games["day"].unique())[:2])
    return pd.DataFrame({"entity_id": games["game_id"].to_numpy(),
                         "point": G.ratings_chance(walk, games, fitted["margin_sd"]),
                         "seed": G.seed_chance(fitted["seed_slope"], games["seed_diff"]),
                         "date": games["day"].to_numpy(),
                         "round": ["First Four" if x else "Bracket" for x in first_four]})


def outcome(loader, fold) -> pd.DataFrame:
    games = G.ncaa_games(loader, int(fold.test_season), fold.resolve_after)
    return pd.DataFrame({"entity_id": games["game_id"].to_numpy(), "y": games["home_won"].to_numpy()})


def secondary(df: pd.DataFrame) -> dict:
    """Reported with the run, never gated: accuracy of each, and the forecasts' calibration."""
    y = df["y"].to_numpy()
    acc = lambda p: float(((p > 0.5) == (y == 1)).mean())  # noqa: E731
    return {"games": int(len(df)), "accuracy": {"ratings": acc(df["point"].to_numpy()), "seed": acc(df["seed"].to_numpy())},
            "calibration": S.calibration(df["point"].to_numpy(), y)}
