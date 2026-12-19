"""The title-race simulation with the ratings' uncertainty (CBB-RACE-UNC; candidate 1.1.0 of cbb_conf_race).

As cbb/tournament/race.py (1.0.0), except that each simulation gives every team one offset to its rating, drawn once and
kept for all its games left: normal, standard deviation TAU / sqrt(1 + g / G0) points of neutral-court margin, g the
team's counted games before the day. Chosen on 2022-2025 only (cbb/tournament/race_unc_develop.py, leave one season out:
the same setting in three of four folds). race.py is unchanged until the candidate's test passes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr

from cbb.ratings import model as M
from cbb.tournament import race as R

TAU, G0 = 5.0, 15.0


def simulate(x: pd.DataFrame, on: pd.Timestamp, teams: list, margin: np.ndarray, games_before: np.ndarray, sd: float,
             rng, tau: float = TAU, g0: float = G0, sims: int = R.SIMS) -> np.ndarray:
    """Title chances for one conference on day `on`. margin: the ratings' home margin of each game left, in `x`'s order;
    games_before: each team's counted games before `on`, in `teams`' order. Only the schedule of games left is read."""
    ix = {t: i for i, t in enumerate(teams)}
    played, left = x[x["day"] < on], x[x["day"] >= on]
    games = np.zeros(len(teams))
    for col in ("homeTeamId", "awayTeamId"):
        np.add.at(games, x[col].map(ix).to_numpy(), 1)
    w0 = np.zeros(len(teams))
    for r in played.itertuples():
        w0[ix[r.homeTeamId] if r.home_won else ix[r.awayTeamId]] += 1
    h, a = left["homeTeamId"].map(ix).to_numpy(), left["awayTeamId"].map(ix).to_numpy()
    off = rng.standard_normal((len(teams), sims)) * (tau / np.sqrt(1 + np.asarray(games_before, float) / g0))[:, None]
    home_wins = rng.random((len(left), sims)) < ndtr((np.asarray(margin, float)[:, None] + off[h] - off[a]) / sd)
    wins = np.repeat(w0[:, None], sims, axis=1)
    for k in range(len(left)):
        wins[h[k]] += home_wins[k]
        wins[a[k]] += ~home_wins[k]
    return R.shares(wins, games).mean(axis=1)


def rows(g: pd.DataFrame, cg: pd.DataFrame, season: int, sd: float) -> pd.DataFrame:
    """race.rows' rows (same ids, the same coin and leader baselines) with the candidate's chance as `point`."""
    gs, teams, prior = R.priors(g, season, np.r_[cg["homeTeamId"].to_numpy(), cg["awayTeamId"].to_numpy()])
    rng = np.random.default_rng(R.SEED)
    out = []
    for on in pd.date_range(f"{season}-{R.FIRST}", f"{season}-{R.LAST}", freq="W-MON"):
        r = M.fit_ratings(gs, on, teams, prior, M.PUBLISHED)
        before = gs[gs["date"] < on]
        n_games = pd.Series(np.r_[before["home"], before["away"]]).value_counts()
        for c, x in cg.groupby("homeConference"):
            left = x[x["day"] >= on]
            if left.empty:
                continue
            d = pd.DataFrame({"game_id": left["id"].to_numpy(), "home": left["homeTeamId"].to_numpy(),
                              "away": left["awayTeamId"].to_numpy(), "neutral": left["neutralSite"].fillna(False).to_numpy(bool)})
            t = sorted(set(x["homeTeamId"]) | set(x["awayTeamId"]))
            p = simulate(x, on, t, M.forecast(r, teams, d)["pred_margin"].to_numpy(), np.array([float(n_games.get(k, 0)) for k in t]), sd, rng)
            day = on.strftime("%Y-%m-%d")
            out.append(pd.DataFrame({"entity_id": [f"{season}|{c}|{day}|{k}" for k in t], "candidate": p}))
    return pd.concat(out, ignore_index=True)
