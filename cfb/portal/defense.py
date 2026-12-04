"""Defenders on the portal board, as a listing (BOARD-DEFENSE; Matt, Dec 3 and Dec 4 2026).

What each portal entrant at a defensive position did last season: the source's season totals (tackles, solo tackles,
tackles for loss, sacks, quarterback hurries, passes defended, interceptions), his team's games, size, level,
experience and where he is going. A listing of what he did, never a model: no ranking, projection, fit or percentile.

Why only a listing. The source has season totals for defenders and no snap counts or usage, and the play-by-play names
a defender only on sacks, pass breakups and interceptions. So a rate here is per game his team played, not per snap he
played, and a starter cannot be told from a rotation player. A defensive back's counts need the most care: a good
corner is thrown at less, so few passes defended can mean he was avoided. The page says both.

Groups, in the order Matt set on Dec 4: edge, defensive backs (corners and safeties), linebackers, defensive line. The
group is the portal entry's position. Entrants are the source's portal entries linked to a roster by name and school;
the players who have only announced are not listed yet (the announcements table covers the four offensive positions).

    rows(L, t, as_of) -> list of dicts, one a defender
"""
from __future__ import annotations

import pandas as pd

from cfb.fit import data as D
from cfb.fit import labels as LB
from cfb.fit import model as M
from cfb.fit.portal import link

GROUPS = {"EDGE": ("EDGE",), "DB": ("CB", "S"), "LB": ("LB",), "DL": ("DL",)}       # the listing's order (Matt, Dec 4 2026)
GROUP_OF = {pos: g for g, ps in GROUPS.items() for pos in ps}
# The source's season totals, as the listing names them.
STATS = {("defensive", "TOT"): "tkl", ("defensive", "SOLO"): "solo", ("defensive", "TFL"): "tfl", ("defensive", "SACKS"): "sack",
         ("defensive", "QB HUR"): "hur", ("defensive", "PD"): "pd", ("interceptions", "INT"): "int"}
HALVES = ("tkl", "tfl", "sack")              # the source credits half a tackle or sack: one decimal; the rest are whole


def entrants(L, t: int, as_of) -> pd.DataFrame:
    """Portal entrants for season t at a defensive position, filed by as_of and linked to a season t-1 (or t-2) roster
    id; one row a player (his first entry), with the listing's group."""
    as_of = pd.Timestamp(as_of)
    p = M.portal(L, t, as_of)
    cols = ["player_id", "group", "position", "origin", "destination", "transferDate", "firstName", "lastName"]
    p = p[p["position"].isin(GROUP_OF)]
    if p.empty:
        return pd.DataFrame(columns=cols)
    filed = pd.to_datetime(p["transferDate"], utc=True, errors="coerce").dt.tz_localize(None)
    p = p[(filed <= as_of).to_numpy()].assign(season=t)
    rosters = {s: M.season(L, s, as_of)["roster"] for s in (t - 2, t - 1)}
    p = link(p, rosters)
    p = p[p["player_id"].notna()].copy()
    p["group"] = p["position"].map(GROUP_OF)
    p = p.sort_values(["player_id", "transferDate"]).drop_duplicates("player_id", keep="first")
    return p[cols].reset_index(drop=True)


def totals(L, s: int, as_of, ids: set[str]) -> dict[str, dict]:
    """player -> his season-s totals under the listing's names, summed over his teams where he has lines for two. A
    player with no defensive line in the source has no entry (the page shows a dash, not zeros)."""
    name = f"players_stats_{s}"
    if name not in L.tables:
        return {}
    st = L.load(name, as_of, columns=["playerId", "category", "statType", "stat"])
    st = st[st["playerId"].astype(str).isin(ids)]
    key = pd.Series(list(zip(st["category"], st["statType"], strict=True)), index=st.index).map(STATS)
    st = st[key.notna().to_numpy()].assign(key=key.dropna().to_numpy())
    out: dict[str, dict] = {}
    for (pid, k), v in st.groupby([st["playerId"].astype(str), "key"])["stat"].sum().items():
        out.setdefault(pid, {})[k] = round(float(v), 1) if k in HALVES else int(round(float(v)))
    return out


def team_games(L, s: int, as_of) -> pd.Series:
    """team -> games it had completed in season s by as_of."""
    g = L.load(f"games_{s}", as_of, columns=["homeTeam", "awayTeam", "homePoints", "awayPoints"])
    g = g[g["homePoints"].notna() & g["awayPoints"].notna()]
    return pd.concat([g["homeTeam"], g["awayTeam"]]).value_counts()


def rows(L, t: int, as_of) -> list[dict]:
    """One dict a defender in the window: who he is, where from and to, last season's totals and his team's games.

    The listing is the live board's and nothing else's, so the loader is marked live here (model.live): last season is
    still in progress when a window opens, and it is read as of the day. The export builds this before the board, which
    is what used to mark the loader; the first run on main stopped on that (Dec 4 2026)."""
    as_of = pd.Timestamp(as_of)
    L = M.live(L)
    e = entrants(L, t, as_of)
    if e.empty:
        return []
    s = t - 1
    cut = as_of if M.done(s) > as_of else M.done(s)
    prev = M.season(L, s, as_of)
    ros = prev["roster"].assign(pid=prev["roster"]["id"].astype(str)).drop_duplicates("pid").set_index("pid")
    rosters = {y: M.season(L, y, as_of)["roster"] for y in range(M.FIRST_SEASON, t)}
    exp = D.experience(s, rosters, M.recruits(L, s, as_of))
    ids = set(e["player_id"].astype(str))
    tot, games = totals(L, s, cut, ids), team_games(L, s, cut)
    out = []
    for r in e.itertuples():
        pid = str(r.player_id)
        team = ros["team"].get(pid) or r.origin
        ht, wt = (ros["height"].get(pid), ros["weight"].get(pid)) if pid in ros.index else (None, None)
        filed = pd.Timestamp(r.transferDate)
        out.append({
            "id": pid, "name": f"{r.firstName or ''} {r.lastName or ''}".strip(), "grp": r.group, "pos": r.position, "from": team,
            "lvl": LB.tier(team, s, prev["conf"]),
            "ht": None if ht is None or pd.isna(ht) or not 62 <= ht <= 84 else int(ht),
            "wt": None if wt is None or pd.isna(wt) or not 140 <= wt <= 400 else int(wt),
            "exp": int(exp.get(pid, 1)),
            # His team's games, for the per-game view. Not for an FCS team: the games table holds only its games against
            # FBS opponents, so a count from it would be two or three and every rate several times too high.
            "g": None if LB.tier(team, s, prev["conf"]) == "FCS" else (int(games.get(team, 0)) or None), **tot.get(pid, {}),
            "dest": None if pd.isna(r.destination) else r.destination,
            "entered": None if pd.isna(filed) else str(filed.date())})
    order = {g: i for i, g in enumerate(GROUPS)}
    return sorted(out, key=lambda d: (order[d["grp"]], d["name"], d["id"]))          # by name: the listing ranks nobody
