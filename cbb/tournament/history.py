"""How teams rated like each one have done in past NCAA tournaments (REV-8 Part A, PLAN-march-madness §3 item 1).

    python -m cbb.tournament.history      # writes cbb/tournament/output/history.json (aggregates only)

For each tournament of SEASONS: every team's rank by the published team rating's net rating (cbb_team_rating, the
PUBLISHED settings, each season's prior from the season before, as model.walk reaches it) on the morning of the
tournament's first game, from that season's counted games before it. Then each main-bracket team's wins, by rank band,
and how often the better-rated team and the better seed won a main-bracket game.

Seasons: 2022 to 2025, through the development loader, which refuses every table of 2026 or later. The 2026 tournament
is the registered test of the coming tournament model (PLAN-march-madness §4), so nothing here reads it. 2021 only seeds
2022's prior. The First Four (the games of the tournament's first two game days) is left out of the wins and the game
counts: the bands describe the 64-team bracket. Only aggregates are written.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from cbb.ratings import model as M
from cbb.ratings.develop import AS_OF, DevLoader
from sparvi.config import ROOT

OUT = ROOT / "cbb" / "tournament" / "output" / "history.json"
SEED_SEASON, SEASONS = 2021, [2022, 2023, 2024, 2025]
BANDS = [(1, 4), (5, 8), (9, 16), (17, 32), (33, 50), (51, 100), (101, 400)]
GAME_COLS = ["id", "status", "tournament", "startDate", "homeTeamId", "awayTeamId", "homePoints", "awayPoints", "homeSeed", "awaySeed"]


def ncaa_games(loader, season: int) -> pd.DataFrame:
    g = loader.load(f"cbb_games_{season}", AS_OF, columns=GAME_COLS).drop_duplicates("id")
    g = g[g["tournament"].eq("NCAA") & g["status"].eq("final")].copy()
    g["day"] = M.game_day(g["startDate"])
    days = sorted(g["day"].unique())
    g["first_four"] = g["day"].isin(days[:2])
    if int(g["first_four"].sum()) != 4 or int((~g["first_four"]).sum()) != 63:
        raise SystemExit(f"{season}: expected 4 First Four and 63 bracket games, found {int(g['first_four'].sum())} and {int((~g['first_four']).sum())}")
    return g.sort_values(["day", "id"]).reset_index(drop=True)


def selection_ranks(g: pd.DataFrame, season: int, on: pd.Timestamp, prior: dict, teams: np.ndarray) -> dict[int, int]:
    """Each team's rank by net rating (offense plus defense) from the season's counted games before `on`."""
    r = M.fit_ratings(g[g["season"] == season], on, teams, prior, M.PUBLISHED)
    net = pd.Series(r["off"] + r["def"], index=teams)
    return {int(t): int(k) for t, k in net.rank(ascending=False, method="min").items()}


def build(loader) -> dict:
    g = M.load_games(loader, [SEED_SEASON, *SEASONS], pd.Timestamp(AS_OF))
    first = g[g["season"] == SEED_SEASON]
    league = {"mu": float(np.r_[first["home_eff"], first["away_eff"]].mean()), "hca": 0.0, "mu_t": float(first["tempo"].mean())}
    teams_rows, games_rows, prev, prev_teams = [], [], None, None
    for s in sorted(g["season"].unique()):
        gs = g[g["season"] == s]
        teams = M.teams_of(gs)
        prior = M.season_prior(prev, prev_teams, teams, M.PUBLISHED.carry, league)
        if s in SEASONS:
            t = ncaa_games(loader, int(s))
            on = t["day"].min()
            rank = selection_ranks(g, int(s), on, prior, teams)
            bracket = t[~t["first_four"]]
            wins: dict[int, int] = {}
            for x in bracket.itertuples():
                h, a = int(x.homeTeamId), int(x.awayTeamId)
                wins.setdefault(h, 0), wins.setdefault(a, 0)
                win, lose = (h, a) if x.homePoints > x.awayPoints else (a, h)
                wins[win] += 1
                hs, as_ = x.homeSeed, x.awaySeed
                games_rows.append({"season": int(s), "rated_right": bool(rank[win] < rank[lose]) if win in rank and lose in rank else None,
                                   "seed_right": (None if pd.isna(hs) or pd.isna(as_) or hs == as_
                                                  else bool((hs if win == h else as_) < (as_ if win == h else hs)))})
            missing = [k for k in wins if k not in rank]
            if missing:
                raise SystemExit(f"{s}: bracket teams without a rating: {missing}")
            teams_rows += [{"season": int(s), "team": k, "rank": rank[k], "wins": w} for k, w in wins.items()]
        prev, prev_teams = M.fit_ratings(gs, gs["date"].max() + pd.Timedelta(days=1), teams, prior, M.PUBLISHED), teams
    tr, gr = pd.DataFrame(teams_rows), pd.DataFrame(games_rows)
    bands = []
    for lo, hi in BANDS:
        b = tr[(tr["rank"] >= lo) & (tr["rank"] <= hi)]
        if b.empty:
            continue
        n = len(b)
        bands.append({"lo": lo, "hi": hi, "teams": n, "won_one": int((b["wins"] >= 1).sum()), "sweet16": int((b["wins"] >= 2).sum()),
                      "final4": int((b["wins"] >= 4).sum()), "titles": int((b["wins"] >= 6).sum()), "mean_wins": round(float(b["wins"].mean()), 2)})
    rated, seeded = gr["rated_right"].dropna().astype(int), gr["seed_right"].dropna().astype(int)
    return {"seasons": SEASONS, "bracket_teams": len(tr), "bracket_games": len(gr), "bands": bands,
            "higher_rated_won": int(rated.sum()), "rated_games": len(rated),
            "better_seed_won": int(seeded.sum()), "seeded_games": len(seeded),
            "model": "cbb_team_rating", "settings": "PUBLISHED", "loader": "DevLoader (refuses 2026 and later)"}


def main() -> None:
    doc = build(DevLoader())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in doc.items() if k != "bands"}))
    for b in doc["bands"]:
        print(b)


if __name__ == "__main__":
    sys.exit(main())
