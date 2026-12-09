"""Kickers and punters on the portal board, as a listing (ST-PAGES; Matt, Dec 9 2026).

What each portal entrant listed as a kicker or a punter did: the source's season totals for kicking (field goals made
and attempted, the longest, extra points made and attempted, points) and punting (punts, yards, the longest, inside
the 20, touchbacks), with his size, level, experience and where he is going. A record of what he did, never a model:
no ranking, projection, fit or percentile, so the file carries no version and waits on no scored table.

Beside the players the file has two rates for last season over every FBS team (`numbers`): the share of field goals
made and the yards a punt, which a page sets his own beside. They are totals over teams, not a ranking of anyone.

What the record cannot say. It has no distance for any kick but the longest, so a rate is not adjusted for how far he
was asked to kick; no net punting, hang time or returns allowed; no kickoffs; nothing on the snap, the hold or the
weather. A season's attempts are few, which the page says with the count. The source does not say how many of its
games a team outside FBS has on record: some FCS kickers have a whole season's line (an Ivy League team that plays
nobody in FBS among them, Dec 9 2026), so a line is read as what is on record and the page says it may not be all.

Long snappers have no statistics in the source and are left out.

Its own module and file (specialists_<window>.json), written by its own step of the daily job after the board, so that
cfb/portal/export.py (the fit card's code) does not change with it. It reads only the tables every pull keeps, so any
machine with the raw data can write it.

    rows(L, t, as_of) -> list of dicts, one a kicker or punter
    document(L, t, as_of, urls) -> the whole file
    python -m cfb.portal.specialists [--window T] [--as-of YYYY-MM-DD]
"""
from __future__ import annotations

import argparse

import pandas as pd

from cfb.fit import data as D
from cfb.fit import labels as LB
from cfb.fit import model as M
from cfb.fit.portal import link
from cfb.portal import defense as DF

POSITIONS = ("K", "P")                       # the portal entry's position, in the listing's order
# The source's season totals, as the listing names them. Rates (the share made, yards a punt) are worked out where
# they are shown, from these counts.
STATS = {("kicking", "FGM"): "fgm", ("kicking", "FGA"): "fga", ("kicking", "LONG"): "fgl", ("kicking", "XPM"): "xpm",
         ("kicking", "XPA"): "xpa", ("kicking", "PTS"): "pts", ("punting", "NO"): "pn", ("punting", "YDS"): "pyd",
         ("punting", "LONG"): "pl", ("punting", "In 20"): "in20", ("punting", "TB"): "tb"}
KEYS = tuple(dict.fromkeys(STATS.values()))
KICKING, PUNTING = ("fgm", "fga", "fgl", "xpm", "xpa", "pts"), ("pn", "pyd", "pl", "in20", "tb")
LONGEST = ("fgl", "pl")                      # a longest, not a count: the larger of two lines, never their sum
HISTORY = 5                                  # season lines on a page
# A longest the game allows. The source has a few that it does not (Dec 9 2026, every line from 2014 to 2026: a longest
# field goal of 92 yards, and 7 lines with a longest and no field goal made); such a longest is left out, the counts kept.
LONGEST_FG, LONGEST_PUNT = (18, 70), (1, 99)


def lines(L, s: int, cut) -> pd.DataFrame:
    """One row a player and team with a kicking or punting line in season s, as of cut: pid, team and the listing's
    totals. A kind he has no line for is missing (NaN), not zero: a punter did not go 0 for 0 on field goals."""
    cols = ["pid", "team", *KEYS]
    name = f"players_stats_{s}"
    if name not in L.tables:
        return pd.DataFrame(columns=cols)
    st = L.load(name, cut, columns=["playerId", "team", "category", "statType", "stat"])
    key = pd.Series(list(zip(st["category"], st["statType"], strict=True)), index=st.index).map(STATS)
    st = st[key.notna().to_numpy()].assign(key=key.dropna().to_numpy(), pid=lambda d: d["playerId"].astype(str))
    if st.empty:
        return pd.DataFrame(columns=cols)
    w = st.pivot_table(index=["pid", "team"], columns="key", values="stat", aggfunc="max").reindex(columns=list(KEYS))
    return w.reset_index()[cols]


def _line(r) -> dict:
    """A line's totals as whole numbers, leaving out a kind with nothing in it: kicking needs an attempt of either
    sort, punting a punt. A longest is kept only where there is one and the game allows it: a field goal made and a
    length inside LONGEST_FG, a punt inside LONGEST_PUNT."""
    def have(k):
        v = getattr(r, k)
        return 0 if pd.isna(v) else int(round(float(v)))
    out = {}
    if have("fga") or have("xpa"):
        fgl = have("fgm") > 0 and LONGEST_FG[0] <= have("fgl") <= LONGEST_FG[1]
        out.update({k: have(k) for k in KICKING if k != "fgl" or fgl})
    if have("pn"):
        pl = LONGEST_PUNT[0] <= have("pl") <= LONGEST_PUNT[1]
        out.update({k: have(k) for k in PUNTING if k != "pl" or pl})
    return out


def entrants(L, t: int, as_of, positions: tuple[str, ...] = POSITIONS) -> pd.DataFrame:
    """Portal entrants for season t listed at one of `positions` (a kicker or a punter; the linemen's listing passes
    its own), filed by as_of and linked to a season t-1 (or t-2) roster id; one row a player (his first entry)."""
    as_of = pd.Timestamp(as_of)
    p = M.portal(L, t, as_of)
    cols = ["player_id", "position", "origin", "destination", "transferDate", "firstName", "lastName"]
    p = p[p["position"].isin(positions)]
    if p.empty:
        return pd.DataFrame(columns=cols)
    filed = pd.to_datetime(p["transferDate"], utc=True, errors="coerce").dt.tz_localize(None)
    p = p[(filed <= as_of).to_numpy()].assign(season=t)
    p = link(p, {s: M.season(L, s, as_of)["roster"] for s in (t - 2, t - 1)})
    p = p[p["player_id"].notna()].copy()
    p = p.sort_values(["player_id", "transferDate"]).drop_duplicates("player_id", keep="first")
    return p[cols].reset_index(drop=True)


def seasons(L, t: int, as_of, ids: set[str]) -> dict[str, list[dict]]:
    """player -> his season lines, oldest first, for the HISTORY seasons before window t: season, team, level, his
    team's games (None for an FCS team, as for defenders) and the totals he has. A season at two teams is two lines. A
    season still being played is read as of the board's date."""
    as_of = pd.Timestamp(as_of)
    out: dict[str, list[dict]] = {i: [] for i in ids}
    for s in range(max(M.FIRST_SEASON, t - HISTORY), t):
        cut = as_of if M.done(s) > as_of else M.done(s)
        w = lines(L, s, cut)
        w = w[w["pid"].isin(ids)]
        if w.empty:
            continue
        conf, games = M.season(L, s, as_of)["conf"], DF.team_games(L, s, cut)
        for r in w.sort_values(["pid", "team"]).itertuples():
            tot = _line(r)
            if not tot:
                continue
            lvl = LB.tier(r.team, s, conf)
            out[r.pid].append({"season": s, "team": r.team, "lvl": lvl, "g": None if lvl == "FCS" else (int(games.get(r.team, 0)) or None), **tot})
    return out


def fbs_rates(L, s: int, as_of) -> dict:
    """Season s over every FBS team, as of as_of: field goals and extra points made and attempted, punts and their
    yards. The page works the two rates out from these."""
    cut = pd.Timestamp(as_of) if M.done(s) > pd.Timestamp(as_of) else M.done(s)
    w = lines(L, s, cut)
    w = w[w["team"].isin(set(L.load(f"teams_{s}", as_of, columns=["school"])["school"]))]
    tot = {k: int(round(float(w[k].fillna(0).sum()))) for k in ("fgm", "fga", "xpm", "xpa", "pn", "pyd")}
    return {"season": s, **tot, "kickers": int((w["fga"].fillna(0) > 0).sum()), "punters": int((w["pn"].fillna(0) > 0).sum())}


def rows(L, t: int, as_of) -> list[dict]:
    """One dict a kicker or punter in the window: who he is, where from and to, and his season lines. The loader is
    marked live, as for the defenders' listing: last season is still in progress when a window opens."""
    as_of = pd.Timestamp(as_of)
    L = M.live(L)
    e = entrants(L, t, as_of)
    if e.empty:
        return []
    s = t - 1
    prev = M.season(L, s, as_of)
    ros = prev["roster"].assign(pid=prev["roster"]["id"].astype(str)).drop_duplicates("pid").set_index("pid")
    exp = D.experience(s, {y: M.season(L, y, as_of)["roster"] for y in range(M.FIRST_SEASON, t)}, M.recruits(L, s, as_of))
    hist = seasons(L, t, as_of, set(e["player_id"].astype(str)))
    added, first = getattr(L, "added", {}), getattr(L, "first_announced", {})
    out = []
    for r in e.itertuples():
        pid = str(r.player_id)
        team = ros["team"].get(pid) or r.origin
        ht, wt = (ros["height"].get(pid), ros["weight"].get(pid)) if pid in ros.index else (None, None)
        filed = pd.Timestamp(r.transferDate)
        unfiled, status = DF.listed_as(r.firstName, r.lastName, added, first)
        if unfiled:
            filed = pd.NaT
        out.append({
            "id": pid, "name": f"{r.firstName or ''} {r.lastName or ''}".strip(), "pos": r.position, "from": team,
            "lvl": LB.tier(team, s, prev["conf"]),
            "ht": None if ht is None or pd.isna(ht) or not 62 <= ht <= 84 else int(ht),
            "wt": None if wt is None or pd.isna(wt) or not 140 <= wt <= 400 else int(wt),
            "exp": int(exp.get(pid, 1)), "seasons": hist.get(pid, []),
            "dest": None if pd.isna(r.destination) else r.destination,
            "entered": None if pd.isna(filed) else str(filed.date()), **status})
    order = {p: i for i, p in enumerate(POSITIONS)}
    return sorted(out, key=lambda d: (order[d["pos"]], d["name"], d["id"]))          # by name: the listing ranks nobody


def document(L, t: int, as_of, urls) -> dict:
    """site/data/cfb/portal/specialists_<t>.json, whole: the rows, each with his estimated seasons left (the board's
    rule, a count confirmed by hand in its place) and his page's path from the registry at `urls` (the one registry,
    which only grows), and last season's FBS rates."""
    from cfb.portal import eligibility as EL
    from cfb.portal import players as P
    from cfb.portal.export import seasons_left
    known = EL.confirmed(t)
    out = [EL.apply({**r, **({} if seasons_left(r["exp"], t) is None else {"left": seasons_left(r["exp"], t)})}, known) for r in rows(L, t, as_of)]
    reg = P.register_urls(urls, out)
    out = [{**r, "url": reg[r["id"]][-1]} for r in out]
    return {"window": t, "as_of": str(pd.Timestamp(as_of).date()), "positions": list(POSITIONS), "numbers": fbs_rates(M.live(L), t - 1, as_of),
            "players": out}


def export(t: int, as_of) -> int:
    """Writes the window's file and returns how many players it lists."""
    from cfb.portal import board as B
    from cfb.portal.export import OUT
    from sparvi.io import write_json
    doc = document(B.UpcomingLoader(t), t, as_of, OUT.parent / "player_urls.json")
    write_json(OUT / f"specialists_{t}.json", doc)
    return len(doc["players"])


def main() -> int:
    from cfb.portal.export import windows
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int)
    ap.add_argument("--as-of")
    a = ap.parse_args()
    day = pd.Timestamp(a.as_of) if a.as_of else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    t = a.window or max(w for w, _ in windows(day))
    print(f"kickers and punters, {t} window as of {day.date()}: {export(t, day)} players")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
