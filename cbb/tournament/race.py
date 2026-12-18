"""Conference title races (CBB-CONF-RACE, card models/cbb/conf_race): each team's chance to finish first in its
conference's regular season, from simulating the conference games left.

A game's chance is the published team rating's forecast (model.fit_ratings on the season's games before the day the
chances are made, home court where it applies) made a chance with the published spread. Teams level on the best
conference winning percentage share the title (each 1/k), in the simulations and in the outcome. Conference games are
the source's conference games of type STD between two teams of the same conference; conference tournaments (TRNMNT)
are not part of the race. Only the schedule of the games left is read, never their results.

Baselines: `coin`, the same simulation with every game left a coin flip (the standings and the schedule alone);
`leader`, the title shared among the teams level on the best winning percentage that morning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cbb.ratings import model as M

SIMS, SEED = 5000, 7
FIRST, LAST = "01-01", "03-10"      # the Mondays the chances are made, by the US game day
COLS = ["id", "status", "startDate", "neutralSite", "conferenceGame", "gameType", "homeTeamId", "awayTeamId",
        "homeConference", "awayConference", "homePoints", "awayPoints"]


def conference_games(loader, season: int, as_of) -> pd.DataFrame:
    g = loader.load(f"cbb_games_{season}", as_of, columns=COLS).drop_duplicates("id")
    g = g[g["conferenceGame"].fillna(False).astype(bool) & g["gameType"].eq("STD") & g["status"].eq("final")
          & g["homeConference"].eq(g["awayConference"])].copy()
    g["day"] = M.game_day(g["startDate"])
    g["home_won"] = (g["homePoints"] > g["awayPoints"]).astype(int)
    return g.sort_values(["day", "id"]).reset_index(drop=True)


def shares(wins: np.ndarray, games: np.ndarray) -> np.ndarray:
    """wins: teams x sims; games: each team's conference games. Each sim's title share (1/k among those level on the best
    winning percentage)."""
    pct = wins / np.maximum(games, 1)[:, None]
    top = np.isclose(pct, pct.max(axis=0, keepdims=True))
    return top / top.sum(axis=0, keepdims=True)


def race(conf: pd.DataFrame, on: pd.Timestamp, p_home: np.ndarray | None, rng) -> tuple[list, np.ndarray, np.ndarray]:
    """(teams, title chance, current-leader share) for one conference on day `on`. p_home: the chance of each game left,
    in `conf`'s order (None: coin flips). The results of games on or after `on` are never read."""
    teams = sorted(set(conf["homeTeamId"]) | set(conf["awayTeamId"]))
    ix = {t: i for i, t in enumerate(teams)}
    played, left = conf[conf["day"] < on], conf[conf["day"] >= on]
    games = np.zeros(len(teams))
    for col in ("homeTeamId", "awayTeamId"):
        np.add.at(games, conf[col].map(ix).to_numpy(), 1)
    w0, g0 = np.zeros(len(teams)), np.zeros(len(teams))
    for x in played.itertuples():
        h, a = ix[x.homeTeamId], ix[x.awayTeamId]
        g0[h] += 1
        g0[a] += 1
        w0[h if x.home_won else a] += 1
    pct0 = np.where(g0 > 0, w0 / np.maximum(g0, 1), 0.0)
    lead = np.isclose(pct0, pct0.max()) if g0.sum() else np.ones(len(teams), bool)
    p = np.full(len(left), 0.5) if p_home is None else np.asarray(p_home, float)
    home_wins = rng.random((len(left), SIMS)) < p[:, None]
    wins = np.repeat(w0[:, None], SIMS, axis=1)
    h_ix, a_ix = left["homeTeamId"].map(ix).to_numpy(), left["awayTeamId"].map(ix).to_numpy()
    for k in range(len(left)):
        wins[h_ix[k]] += home_wins[k]
        wins[a_ix[k]] += ~home_wins[k]
    return teams, shares(wins, games).mean(axis=1), lead / lead.sum()


def final_shares(conf: pd.DataFrame) -> dict:
    t, share, _ = race(conf, conf["day"].max() + pd.Timedelta(days=1), None, np.random.default_rng(SEED))
    return dict(zip(t, share, strict=True))


def priors(g: pd.DataFrame, season: int, extra=()) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """The season's games, teams and prior, carried from the first season in `g` as model.walk does (the first season
    only seeds; each season's prior is the one before's final ratings). `extra`: teams to rate in `season` beyond those
    with a counted game (a conference team whose games all lack possessions keeps its prior)."""
    first = g[g["season"] == g["season"].min()]
    league = {"mu": float(np.r_[first["home_eff"], first["away_eff"]].mean()), "hca": 0.0, "mu_t": float(first["tempo"].mean())}
    prev, prev_teams = None, None
    for s in sorted(g["season"].unique()):
        gs = g[g["season"] == s]
        teams = M.teams_of(gs) if s != season else np.unique(np.r_[M.teams_of(gs), np.asarray(extra, "int64")]).astype("int64")
        prior = M.season_prior(prev, prev_teams, teams, M.PUBLISHED.carry, league)
        if s == season:
            return gs, teams, prior
        prev, prev_teams = M.fit_ratings(gs, gs["date"].max() + pd.Timedelta(days=1), teams, prior, M.PUBLISHED), teams
    raise ValueError(f"season {season} is not in the games")


def rows(g: pd.DataFrame, cg: pd.DataFrame, season: int, sd: float) -> pd.DataFrame:
    """One row per team, conference and Monday with games left: the title chance (`point`), the baselines and the
    outcome (`y`, the final share). `g`: model.load_games rows from a seed season through `season`."""
    gs, teams, prior = priors(g, season, np.r_[cg["homeTeamId"].to_numpy(), cg["awayTeamId"].to_numpy()])
    rng = np.random.default_rng(SEED)
    final = {c: final_shares(x) for c, x in cg.groupby("homeConference")}
    out = []
    for on in pd.date_range(f"{season}-{FIRST}", f"{season}-{LAST}", freq="W-MON"):
        r = M.fit_ratings(gs, on, teams, prior, M.PUBLISHED)
        for c, x in cg.groupby("homeConference"):
            left = x[x["day"] >= on]
            if left.empty:
                continue
            d = pd.DataFrame({"game_id": left["id"].to_numpy(), "home": left["homeTeamId"].to_numpy(),
                              "away": left["awayTeamId"].to_numpy(), "neutral": left["neutralSite"].fillna(False).to_numpy(bool)})
            t, model, leader = race(x, on, M.win_probability(M.forecast(r, teams, d)["pred_margin"].to_numpy(), sd), rng)
            _, coin, _ = race(x, on, None, rng)
            day = on.strftime("%Y-%m-%d")
            out.append(pd.DataFrame({"entity_id": [f"{season}|{c}|{day}|{k}" for k in t], "point": model, "coin": coin,
                                     "leader": leader, "y": [final[c][k] for k in t], "block": f"{season}|{c}",
                                     "season": season, "conf": c, "on": day, "month": on.strftime("%b"),
                                     "games_left": len(left)}))
    return pd.concat(out, ignore_index=True)
