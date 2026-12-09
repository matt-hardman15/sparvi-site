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
since DEF-ANNOUNCED (Matt, Dec 7 2026) with the players who have said they will transfer and have no portal entry yet,
as on the offense's board: the site's loader adds them to the entries (board.with_announced), and each row says which
he is (`st`: "portal" or "announced", with the day he announced in `ann`). The ledger's lists hold no defenders.

Since DEF-PAGES (Matt, Dec 5 2026) each defender also carries what his page needs: his season lines for the last
HISTORY seasons, and his share of his team's tackles and of its disruption (tackles for loss, passes defended,
interceptions) last season. A share says how much of the defense's recorded work was his. It is still a count from
the box score, not playing time, and it ranks nobody: the listing stays in name order.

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
HISTORY = 5                                  # season lines on a defender's page
# Position rooms, by the position the season statistics give a defender (cfb/portal/defense_open.py says why the front
# is one room). The listing's four groups are the portal entry's; this is where each falls.
ROOMS = {"DL": ("DL", "DE", "DT", "NT", "EDGE"), "LB": ("LB",), "DB": ("DB", "CB", "S")}
ROOM_OF = {pos: r for r, ps in ROOMS.items() for pos in ps}
ROOM_OF_GROUP = {"EDGE": "DL", "DL": "DL", "LB": "LB", "DB": "DB"}
KEYS = tuple(dict.fromkeys(STATS.values()))


def _fmt(k: str, v) -> float | int:
    return round(float(v), 1) if k in HALVES else int(round(float(v)))


def lines(L, s: int, cut) -> pd.DataFrame:
    """One row a player and team with a defensive line in season s, as of cut: pid, team, the position the statistics
    give him, his room (None for a player listed at an offensive or kicking position), the listing's totals, and
    `hav`, his disruption count (tackles for loss, passes defended and interceptions)."""
    cols = ["pid", "team", "position", "room", *KEYS, "hav"]
    name = f"players_stats_{s}"
    if name not in L.tables:
        return pd.DataFrame(columns=cols)
    st = L.load(name, cut, columns=["playerId", "team", "position", "category", "statType", "stat"])
    key = pd.Series(list(zip(st["category"], st["statType"], strict=True)), index=st.index).map(STATS)
    st = st[key.notna().to_numpy()].assign(key=key.dropna().to_numpy(), pid=lambda d: d["playerId"].astype(str))
    if st.empty:
        return pd.DataFrame(columns=cols)
    w = (st.pivot_table(index=["pid", "team"], columns="key", values="stat", aggfunc="sum").reindex(columns=list(KEYS)).fillna(0.0))
    w["position"] = st.groupby(["pid", "team"])["position"].first()
    w = w.reset_index()
    w["room"] = w["position"].map(ROOM_OF)
    w["hav"] = w["tfl"] + w["pd"] + w["int"]
    return w[cols]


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


def seasons(L, t: int, as_of, ids: set[str]) -> dict[str, list[dict]]:
    """player -> his season lines, oldest first, for the HISTORY seasons before window t: season, team, level, his
    team's games (None for an FCS team, as in the listing) and the listing's totals. A season at two teams is two
    lines. A season still being played is read as of the board's date."""
    as_of = pd.Timestamp(as_of)
    out: dict[str, list[dict]] = {i: [] for i in ids}
    for s in range(max(M.FIRST_SEASON, t - HISTORY), t):
        cut = as_of if M.done(s) > as_of else M.done(s)
        w = lines(L, s, cut)
        w = w[w["pid"].isin(ids)]
        if w.empty:
            continue
        conf, games = M.season(L, s, as_of)["conf"], team_games(L, s, cut)
        for r in w.sort_values(["pid", "tkl"], ascending=[True, False]).itertuples():
            lvl = LB.tier(r.team, s, conf)
            out[r.pid].append({"season": s, "team": r.team, "lvl": lvl, "g": None if lvl == "FCS" else (int(games.get(r.team, 0)) or None),
                               **{k: _fmt(k, getattr(r, k)) for k in KEYS}})
    return out


def team_shares(L, s: int, cut) -> dict[tuple[str, str], tuple[float | None, float | None]]:
    """(player, team) -> his share of that team's tackles and of its disruption in season s, over every player with a
    defensive line there. None where the team has none of that kind on record."""
    w = lines(L, s, cut)
    out = {}
    tk, hv = w.groupby("team")["tkl"].transform("sum"), w.groupby("team")["hav"].transform("sum")
    for pid, team, a, at, b, bt in zip(w["pid"], w["team"], w["tkl"], tk, w["hav"], hv, strict=True):
        out[(pid, team)] = (round(float(a / at), 3) if at > 0 else None, round(float(b / bt), 3) if bt > 0 else None)
    return out


def listed_as(first_name, last_name, added: dict[str, str], first: dict[str, str]) -> tuple[bool, dict]:
    """(whether the source's entries lack him, his status fields). `added` and `first` are the loader's
    (board.UpcomingLoader): the players it added from the announcements with the tracker's status for each, and the day
    each announced. "announced" only for a player the tracker has not seen enter; one it has seen enter before the
    source did is a portal entry with no filing date yet."""
    from cfb.portal.board import _full
    key = _full(first_name, last_name)
    if added.get(key) == "announced":
        return True, {"st": "announced", "ann": first.get(key)}
    return key in added, {"st": "portal"}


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
    hist, shares = seasons(L, t, as_of, ids), team_shares(L, s, cut)
    # Status, as on the board (PORTAL-ANNOUNCED): the loader says who it added from the announcements and when each
    # announced. A loader that adds nobody (the ledger's, a test's) has neither, and every row is a portal entry.
    added, first = getattr(L, "added", {}), getattr(L, "first_announced", {})
    out = []
    for r in e.itertuples():
        pid = str(r.player_id)
        team = ros["team"].get(pid) or r.origin
        ht, wt = (ros["height"].get(pid), ros["weight"].get(pid)) if pid in ros.index else (None, None)
        filed = pd.Timestamp(r.transferDate)
        unfiled, status = listed_as(r.firstName, r.lastName, added, first)
        if unfiled:                           # not in the source's entries: the date on his row is the day he announced
            filed = pd.NaT
        fcs = LB.tier(team, s, prev["conf"]) == "FCS"
        # His share of his team's recorded work. Not for an FCS team. This comment used to say an FCS team's statistics
        # are only its games against FBS opponents; that is true of the games table, not of the statistics (Dec 9 2026:
        # the 100 FCS teams with a game against FBS on record have a median of 804 tackles, a whole season's, and FBS
        # teams 794; 29 other teams outside FBS have under 250). A share would be right for most and wrong for those 29,
        # and nothing in the record says which is which, so none is given.
        tsh, hsh = (None, None) if fcs else shares.get((pid, team), (None, None))
        out.append({
            "id": pid, "name": f"{r.firstName or ''} {r.lastName or ''}".strip(), "grp": r.group, "room": ROOM_OF_GROUP[r.group],
            "pos": r.position, "from": team,
            "lvl": LB.tier(team, s, prev["conf"]),
            "ht": None if ht is None or pd.isna(ht) or not 62 <= ht <= 84 else int(ht),
            "wt": None if wt is None or pd.isna(wt) or not 140 <= wt <= 400 else int(wt),
            "exp": int(exp.get(pid, 1)),
            # His team's games, for the per-game view. Not for an FCS team: the games table holds only its games against
            # FBS opponents, so a count from it would be two or three and every rate several times too high.
            "g": None if fcs else (int(games.get(team, 0)) or None), **tot.get(pid, {}),
            **({} if tsh is None else {"tsh": tsh}), **({} if hsh is None else {"hsh": hsh}),
            "seasons": hist.get(pid, []),
            "dest": None if pd.isna(r.destination) else r.destination,
            "entered": None if pd.isna(filed) else str(filed.date()),
            **status})
    order = {g: i for i, g in enumerate(GROUPS)}
    return sorted(out, key=lambda d: (order[d["grp"]], d["name"], d["id"]))          # by name: the listing ranks nobody
