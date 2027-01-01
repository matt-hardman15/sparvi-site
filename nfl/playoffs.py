"""The NFL playoffs page's data (NFL-PLAYOFFS): the field, every playoff game and what the team ratings expect of the
games not yet played. Called by nfl/export_site_data.py; writes nothing itself.

The field comes from the schedule. The source lists a round's games once its matchups are set, so the page follows the
bracket a round at a time and never works out seeding or tiebreakers. The one team a conference's wild-card round
does not show is its top seed, which has a bye. It is the team with the conference's best record among those not
playing that round: any team with a record as good is in the playoffs too, and so is playing.

A game not yet played gets the matchup tool's own arithmetic (nfl/team_efficiency/matchup.py `expected`) from the
regular season's ratings: the home team's margin, its 80% range and each side's chance. The Super Bowl is at a neutral
site. A team's rating rank is the matchup tool's; its offense and defense ranks are its team page's (opponent-adjusted
EPA per play), so the two pages never disagree. A played game is its result; no forecast is shown for it afterwards.
"""
from __future__ import annotations

import pandas as pd

from nfl.team_efficiency.matchup import expected

ROUNDS = ["WC", "DIV", "CON", "SB"]
NAMES = {"WC": "Wild-card round", "DIV": "Divisional round", "CON": "Conference championships", "SB": "Super Bowl"}
FIELD = 14


def records(sched: pd.DataFrame, season: int) -> dict[str, dict]:
    """Each team's regular-season wins, losses and ties from the games with a score."""
    g = sched[(sched["season"] == season) & (sched["game_type"] == "REG") & sched["home_score"].notna() & sched["away_score"].notna()]
    out: dict[str, dict] = {}
    for r in g.itertuples():
        for me, mine, theirs in ((r.home_team, r.home_score, r.away_score), (r.away_team, r.away_score, r.home_score)):
            rec = out.setdefault(me, {"w": 0, "l": 0, "t": 0})
            rec["w" if mine > theirs else "l" if mine < theirs else "t"] += 1
    return out


def share(rec: dict) -> float:
    n = rec["w"] + rec["l"] + rec["t"]
    return (rec["w"] + 0.5 * rec["t"]) / n if n else 0.0


def byes(wild: pd.DataFrame, rec: dict[str, dict], conf: dict[str, str]) -> list[str]:
    """The top seed of each conference: its best record among the teams not in the wild-card round."""
    playing = set(wild["home_team"]) | set(wild["away_team"])
    out = []
    for c in sorted(set(conf.values())):
        rest = sorted((t for t in conf if conf[t] == c and t not in playing and t in rec), key=lambda t: -share(rec[t]))
        if not rest:
            continue
        if len(rest) > 1 and share(rec[rest[0]]) == share(rec[rest[1]]):
            raise ValueError(f"{c}: {rest[0]} and {rest[1]} share the best record among teams not in the wild-card round, so the bye is not known")
        out.append(rest[0])
    return out


def unit_ranks(week: dict) -> tuple[dict[str, int], dict[str, int]]:
    """Each team's offense and defense rank in opponent-adjusted EPA per play at the season's latest week, garbage time
    out: the ranks its team page shows (nfl/team_pages.py), from the same file (team_week_<season>.json)."""
    last = len(week["weeks"]) - 1
    off = {t["id"]: t["series"]["no_gt"]["off_epa_adj"][last] for t in week["teams"]}
    dfn = {t["id"]: t["series"]["no_gt"]["def_epa_adj"][last] for t in week["teams"]}
    by_off, by_def = sorted(off, key=lambda t: -off[t]), sorted(dfn, key=lambda t: dfn[t])
    return {t: i for i, t in enumerate(by_off, 1)}, {t: i for i, t in enumerate(by_def, 1)}


def document(sched: pd.DataFrame, mu: dict, teams: list[dict], week: dict) -> dict | None:
    """playoffs.json for the matchup tool's season, or None while the schedule lists no playoff game of it."""
    season = mu["season"]
    post = sched[(sched["season"] == season) & sched["game_type"].isin(ROUNDS)].sort_values(["gameday", "game_id"])
    if post.empty:
        return None
    rating = {t["id"]: t for t in mu["teams"]}
    off_rank, def_rank = unit_ranks(week)
    conf = {t["id"]: t["conf"] for t in teams}
    rec = records(sched, season)
    games, out_in = [], {}
    for r in post.itertuples():
        played = pd.notna(r.home_score) and pd.notna(r.away_score)
        site = "n" if r.game_type == "SB" else "a"
        g = {"round": r.game_type, "date": str(r.gameday)[:10], "home": r.home_team, "away": r.away_team, "site": site, "played": bool(played)}
        if played:
            g |= {"home_points": int(r.home_score), "away_points": int(r.away_score)}
            out_in[r.home_team if r.home_score < r.away_score else r.away_team] = r.game_type
        else:
            x = expected(rating[r.home_team], rating[r.away_team], site, mu["line"])
            g |= {"margin": round(x["margin"], 1), "lo80": round(x["lo80"], 1), "hi80": round(x["hi80"], 1), "p_home": round(x["p_a"], 3)}
        games.append(g)
    field = list(dict.fromkeys([t for g in games for t in (g["home"], g["away"])] + byes(post[post["game_type"] == "WC"], rec, conf)))
    final = next((g for g in games if g["round"] == "SB" and g["played"]), None)
    rows = [{"id": t, "conf": conf[t], **rec[t], "net": rating[t]["net"], "rank": rating[t]["rank"],
             "off_rank": off_rank[t], "def_rank": def_rank[t], "bye": all(t not in (g["home"], g["away"]) for g in games if g["round"] == "WC"),
             "out": out_in.get(t)} for t in field]
    rows.sort(key=lambda t: (t["rank"], t["id"]))
    return {"season": season, "through_week": mu["through_week"], "line": mu["line"], "rounds": [r for r in ROUNDS if any(g["round"] == r for g in games)],
            "games": games, "teams": rows,
            "champion": None if final is None else final["home"] if final["home_points"] > final["away_points"] else final["away"]}
