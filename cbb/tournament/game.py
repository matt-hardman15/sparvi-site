"""A tournament game's chance (REV-8, card models/cbb/tournament): the published team rating's margin on a neutral
court, made a chance with the published spread. The ratings alone, without the daily forecast's second stage: on the
2022-2025 tournaments the second stage added nothing (cbb/tournament/output/development.json), and the ratings alone
can forecast any pair of teams, which a bracket's later rounds and a conference's remaining games need.

Also the registered baseline: the better seed's chance by seed difference, one logistic slope fit on earlier
tournaments.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from cbb.ratings import model as M

GAME_COLS = ["id", "status", "tournament", "startDate", "homeTeamId", "awayTeamId", "homePoints", "awayPoints", "homeSeed", "awaySeed"]
EPS = 1e-6


def ncaa_games(loader, season: int, as_of) -> pd.DataFrame:
    """The season's finished NCAA tournament games: day, both teams, seeds (seed_diff > 0: the home-listed team is the
    better seed) and whether the home-listed team won."""
    g = loader.load(f"cbb_games_{season}", as_of, columns=GAME_COLS).drop_duplicates("id")
    g = g[g["tournament"].eq("NCAA") & g["status"].eq("final")].copy()
    g["day"] = M.game_day(g["startDate"])
    g["home_won"] = (g["homePoints"] > g["awayPoints"]).astype(int)
    g["seed_diff"] = (g["awaySeed"] - g["homeSeed"]).astype(float)
    return g.rename(columns={"id": "game_id"})[["game_id", "day", "home_won", "seed_diff", "homeTeamId", "awayTeamId"]].reset_index(drop=True)


def log_loss(p, y) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def seed_fit(seed_diff, home_won) -> float:
    """The slope a of P(home-listed team wins) = 1 / (1 + exp(-a * seed_diff)); no intercept (neutral sites)."""
    x, y = np.asarray(seed_diff, float), np.asarray(home_won, float)
    keep = x != 0
    return float(minimize_scalar(lambda a: float(log_loss(1 / (1 + np.exp(-a * x[keep])), y[keep]).sum()),
                                 bounds=(0, 2), method="bounded").x)


def seed_chance(a: float, seed_diff) -> np.ndarray:
    return 1 / (1 + np.exp(-a * np.asarray(seed_diff, float)))


def ratings_chance(walk: pd.DataFrame, games: pd.DataFrame, sd: float) -> np.ndarray:
    """The home-listed team's chance in each of `games` from its morning forecast in `walk` (model.walk rows), with the
    sign turned where the walk's home side is the other team."""
    w = walk.set_index("game_id")
    m = w.reindex(games["game_id"])
    if m["pred_margin"].isna().any():
        raise ValueError(f"{int(m['pred_margin'].isna().sum())} tournament games have no forecast")
    margin = np.where(m["home"].to_numpy() == games["homeTeamId"].to_numpy(), 1.0, -1.0) * m["pred_margin"].to_numpy(float)
    return M.win_probability(margin, sd)
