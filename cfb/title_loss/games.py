"""Find a season's conference championship games from the schedule alone.

The current season's games file carries no game notes (the pull keeps a fixed list of columns), so the games cannot be
found by name. They are the games between two teams of one conference in the first week after the regular season's
last full week. A conference that also plays a postponed game that week (the MAC in 2022) keeps its neutral-site
game, or its later one. cfb/title_loss/analysis.py requires this rule to give exactly the named games in every
season whose notes exist, so a season the rule gets wrong stops the build."""
from __future__ import annotations

import pandas as pd

FULL_WEEK = 20      # a week with at least this many same-conference games is part of the regular season proper
MIN_GAMES = 7       # fewer same-conference games than this in the following week: the title games are not scheduled yet


def by_schedule(games: pd.DataFrame) -> pd.DataFrame:
    """The season's conference championship games, one row a conference; empty until they are on the schedule."""
    g = games[(games["seasonType"] == "regular") & games["homeConference"].notna()
              & (games["homeConference"] == games["awayConference"])]
    per_week = g.groupby("week").size()
    full = per_week[per_week >= FULL_WEEK]
    later = per_week.index[per_week.index > full.index.max()] if len(full) else []
    if not len(later):
        return g.iloc[0:0]
    t = g[g["week"] == min(later)]
    t = (t.sort_values(["neutralSite", "startDate", "id"], ascending=[False, False, True])
          .drop_duplicates("homeConference").sort_values("id"))
    return t if len(t) >= MIN_GAMES else g.iloc[0:0]
