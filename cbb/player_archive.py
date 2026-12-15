"""Past seasons' player lines for the basketball player pages (CBB-PLAYERS).

    python -m cbb.player_archive            # every past season on file ([cbb] history_first to the season before this one)

Writes site/data/cbb/archive/players_<season>.json, one file a finished season, in the shape of team_players.json
(cbb/export_site_data.py `team_players`: each player's games, starts and season totals, by team) with each team's
name beside it. Only players with a page's worth of minutes that season (export `PAGE_MINUTES`) are kept. Season
totals only: no game's line is published.

Past seasons are pulled once by hand (CBB-HIST) and the daily job does not hold them, so this is run by hand on a
machine that does, once a season after it ends. A finished season's file does not change; never delete one.
"""
from __future__ import annotations

import pandas as pd

from backtest.asof import Loader
from cbb import export_site_data as X
from sparvi.config import ROOT, cbb
from sparvi.io import SchemaError, write_json

OUT = ROOT / "site" / "data" / "cbb" / "archive"
MIN_TEAMS, MIN_PLAYERS = 300, 2000          # a Division I season: about 360 teams, and over 3,000 players at 100 minutes


def season_document(loader, season: int) -> dict:
    after = pd.Timestamp(f"{season}-10-01")              # every game of the season is known and before this day
    teams = X.team_list(loader, season, after)
    by_team = X.team_players(loader, season, after, teams, after)
    k_min = X.PLAYER_FIELDS.index("min")
    kept = {str(t): [p for p in ps if p[k_min] >= X.PAGE_MINUTES] for t, ps in by_team.items()}
    kept = {t: ps for t, ps in kept.items() if ps}
    n = sum(len(ps) for ps in kept.values())
    if len(kept) < MIN_TEAMS or n < MIN_PLAYERS:
        raise SchemaError(f"cbb player archive {season}: {len(kept)} teams and {n} players, not a Division I season")
    names = {str(r.id): r.school for r in teams.itertuples() if str(r.id) in kept}
    return {"season": season, "label": f"{season - 1}–{str(season)[2:]}", "fields": X.PLAYER_FIELDS, "names": names, "teams": kept}


def main() -> None:
    cfg, loader = cbb(), Loader()
    for season in cfg.history_seasons:
        doc = season_document(loader, season)
        write_json(OUT / f"players_{season}.json", doc)
        print(f"cbb player archive {season}: {sum(len(ps) for ps in doc['teams'].values()):,} players on {len(doc['teams'])} teams")


if __name__ == "__main__":
    main()
