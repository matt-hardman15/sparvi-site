"""Development numbers for the conference title races (CBB-CONF-RACE, under the cbb_tournament card), before a test is
registered.

    python -m cbb.tournament.race_develop    # writes cbb/tournament/output/race_development.json (aggregates only)

For each development season and each Monday from January 1 to March 10 (the US game day), every conference with
regular-season conference games still to play: each team's chance to finish first, from N simulations of the games left.
A game's chance is the ratings' forecast that morning (the season's games before the Monday, home court where it
applies) with the published spread. Teams level on the best conference winning percentage share the title (each gets
1/k), in the simulations and in the outcome. Conference games are those the source marks conference games of type STD;
conference tournaments (TRNMNT) are not part of the race.

Baselines: `coin`, the same simulation with every game a coin flip (the standings and the schedule alone), and `leader`,
the title shared among the teams level on the best winning percentage that morning (all teams when none has played).
Measure: the Brier score of the title chances over a conference's teams, per conference and Monday. Intervals
resample conference-seasons (2,000 draws, seed 7): a conference's Mondays move together.

Seasons 2022 to 2025 through the development loader (refuses 2026 and later). 2021 only seeds 2022's prior.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from cbb.ratings import model as M
from cbb.ratings import scoring as S
from cbb.ratings.develop import AS_OF, DevLoader
from cbb.tournament.history import SEASONS, SEED_SEASON
from sparvi.config import ROOT

OUT = ROOT / "cbb" / "tournament" / "output" / "race_development.json"
SIMS, SEED, BOOT = 5000, 7, 2000
COLS = ["id", "status", "startDate", "neutralSite", "conferenceGame", "gameType", "homeTeamId", "awayTeamId",
        "homeConference", "awayConference", "homePoints", "awayPoints"]


def conference_games(loader, season: int) -> pd.DataFrame:
    g = loader.load(f"cbb_games_{season}", AS_OF, columns=COLS).drop_duplicates("id")
    g = g[g["conferenceGame"].fillna(False).astype(bool) & g["gameType"].eq("STD") & g["status"].eq("final")
          & g["homeConference"].eq(g["awayConference"])].copy()
    g["day"] = M.game_day(g["startDate"])
    g["home_won"] = (g["homePoints"] > g["awayPoints"]).astype(int)
    return g.reset_index(drop=True)


def shares(wins: np.ndarray, games: np.ndarray) -> np.ndarray:
    """wins: teams x sims; games: teams. Each sim's title share per team (1/k among those level on the best pct)."""
    pct = wins / np.maximum(games, 1)[:, None]
    best = pct.max(axis=0, keepdims=True)
    top = np.isclose(pct, best)
    return top / top.sum(axis=0, keepdims=True)


def race(conf: pd.DataFrame, on: pd.Timestamp, p_home: np.ndarray | None, rng) -> tuple[list, np.ndarray, np.ndarray]:
    """(teams, chance per team, current-leader share per team) for one conference on Monday `on`. p_home: the chance of
    each game left (None: coin flips)."""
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
    leader = lead / lead.sum()
    p = np.full(len(left), 0.5) if p_home is None else p_home
    home_wins = rng.random((len(left), SIMS)) < p[:, None]
    wins = np.repeat(w0[:, None], SIMS, axis=1)
    h_ix, a_ix = left["homeTeamId"].map(ix).to_numpy(), left["awayTeamId"].map(ix).to_numpy()
    for k in range(len(left)):
        wins[h_ix[k]] += home_wins[k]
        wins[a_ix[k]] += ~home_wins[k]
    return teams, shares(wins, games).mean(axis=1), leader


def build(loader) -> dict:
    g = M.load_games(loader, [SEED_SEASON, *SEASONS], pd.Timestamp(AS_OF))
    first = g[g["season"] == SEED_SEASON]
    league = {"mu": float(np.r_[first["home_eff"], first["away_eff"]].mean()), "hca": 0.0, "mu_t": float(first["tempo"].mean())}
    walk = M.walk(g, SEASONS, M.PUBLISHED)
    rng = np.random.default_rng(SEED)
    rows, prev, prev_teams = [], None, None
    for s in sorted(g["season"].unique()):
        gs = g[g["season"] == s]
        if s in SEASONS:
            cg = conference_games(loader, int(s))
            teams = np.unique(np.r_[M.teams_of(gs), cg["homeTeamId"].to_numpy(), cg["awayTeamId"].to_numpy()]).astype("int64")
        else:
            teams = M.teams_of(gs)
        prior = M.season_prior(prev, prev_teams, teams, M.PUBLISHED.carry, league)
        if s in SEASONS:
            before = walk[walk["season"] < s] if s > SEASONS[0] else None
            final = {}
            for c, x in cg.groupby("homeConference"):
                t, share, _ = race(x, x["day"].max() + pd.Timedelta(days=1), None, rng)
                final[c] = dict(zip(t, share, strict=True))
            for on in pd.date_range(f"{s}-01-01", f"{s}-03-10", freq="W-MON"):
                sd = S.fixed_from(before if before is not None else walk[(walk["season"] == s) & (walk["date"] < on)])["margin_sd"]
                r = M.fit_ratings(gs, on, teams, prior, M.PUBLISHED)
                for c, x in cg.groupby("homeConference"):
                    left = x[x["day"] >= on]
                    if left.empty:
                        continue
                    d = pd.DataFrame({"game_id": left["id"].to_numpy(), "home": left["homeTeamId"].to_numpy(),
                                      "away": left["awayTeamId"].to_numpy(), "neutral": left["neutralSite"].fillna(False).to_numpy(bool)})
                    p = M.win_probability(M.forecast(r, teams, d)["pred_margin"].to_numpy(), sd)
                    t, model, leader = race(x, on, p, rng)
                    _, coin, _ = race(x, on, None, rng)
                    y = np.array([final[c][k] for k in t])
                    brier = lambda q, y=y: float(((q - y) ** 2).sum())  # noqa: E731
                    rows.append({"season": int(s), "conf": c, "on": on.strftime("%Y-%m-%d"), "month": on.strftime("%b"),
                                 "games_left": int(len(left)), "teams": len(t),
                                 "model": brier(model), "coin": brier(coin), "leader": brier(leader),
                                 "p_champion": float((model * y).sum())})
        prev, prev_teams = M.fit_ratings(gs, gs["date"].max() + pd.Timedelta(days=1), teams, prior, M.PUBLISHED), teams
    return summarize(pd.DataFrame(rows))


def interval(d: pd.DataFrame, col: str) -> list[float]:
    rng = np.random.default_rng(SEED)
    blocks = [x[col].to_numpy() for _, x in d.groupby(["season", "conf"])]
    means = []
    for _ in range(BOOT):
        pick = rng.integers(0, len(blocks), len(blocks))
        means.append(np.concatenate([blocks[i] for i in pick]).mean())
    return [round(float(np.quantile(means, 0.05)), 4), round(float(np.quantile(means, 0.95)), 4)]


def summarize(d: pd.DataFrame) -> dict:
    d = d.assign(model_minus_coin=d["model"] - d["coin"], model_minus_leader=d["model"] - d["leader"])
    part = lambda x: {"races": int(len(x)), **{k: round(float(x[k].mean()), 4) for k in ("model", "coin", "leader", "p_champion")}}  # noqa: E731
    return {"seasons": SEASONS, "sims": SIMS, "conference_seasons": int(d.groupby(["season", "conf"]).ngroups), **part(d),
            "model_minus_coin": {"mean": round(float(d["model_minus_coin"].mean()), 4), "ci90": interval(d, "model_minus_coin")},
            "model_minus_leader": {"mean": round(float(d["model_minus_leader"].mean()), 4), "ci90": interval(d, "model_minus_leader")},
            "by_season": {str(k): part(x) for k, x in d.groupby("season")},
            "by_month": {k: part(x) for k, x in d.groupby("month", sort=False)}}


def main() -> None:
    doc = build(DevLoader())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    sys.exit(main())
