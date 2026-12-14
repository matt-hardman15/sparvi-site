"""Offensive linemen on the portal board, as a listing (OL-PAGES; Matt, Dec 9 2026).

The source has no statistics for an offensive lineman: no snaps, starts, pressures allowed or grades. So this is who
each portal entrant listed as a tackle or an interior lineman is, from the rosters: his size, level, experience,
seasons left, where he is going, and each season he was on a roster (team, level, and his listed height and weight
that season). A record, never a model: nothing is ranked, projected or fitted,
so the file carries no version and waits on no scored table.

What the record cannot say: whether he started or played at all, at which spot on the line, or how well. A listed
weight is the school's, not a measurement. The pages say so. Two roster fields are left out because they do not hold
up (Dec 9 2026, the 2027 window's 73 linemen): the class year (95 of 165 roster lines say first year, and a player can
be a senior two seasons running) and the position (159 of 165 say "OL").

Declared for the draft (Matt, Dec 14 2026): the file's `declared` names the offensive linemen at FBS programs on the
declarations table (ingest/cfb/declared.py): name, the position the tracker gives, program and day. A fact about who
is leaving a line, with no share beside it, because there is nothing to take a share of. One who is on the listing
itself (in the portal too) is not repeated. A machine without the table writes none.

Its own module and file (linemen_<window>.json), written by its own step of the daily job after the kickers and
punters, so that cfb/portal/export.py (the fit card's code) does not change with it. It reads only the tables every
pull keeps, so any machine with the raw data can write it.

    rows(L, t, as_of) -> list of dicts, one a lineman
    document(L, t, as_of, urls) -> the whole file
    python -m cfb.portal.linemen [--window T] [--as-of YYYY-MM-DD]
"""
from __future__ import annotations

import argparse

import pandas as pd

from cfb.fit import data as D
from cfb.fit import labels as LB
from cfb.fit import model as M
from cfb.portal import defense as DF
from cfb.portal import specialists as SP

POSITIONS = ("OT", "IOL")                    # the portal entry's position, in the listing's order
HISTORY = 5                                  # roster seasons on a page
HEIGHT, WEIGHT = (66, 84), (200, 420)        # a listed size a lineman can have, in inches and pounds; outside it, left out
DRAFT_POSITIONS = ("OT", "OG", "G", "T", "C", "OL", "IOL")     # an offensive lineman, as a draft tracker lists one


def _size(ht, wt) -> dict:
    out = {}
    if ht is not None and not pd.isna(ht) and HEIGHT[0] <= ht <= HEIGHT[1]:
        out["ht"] = int(ht)
    if wt is not None and not pd.isna(wt) and WEIGHT[0] <= wt <= WEIGHT[1]:
        out["wt"] = int(wt)
    return out


def seasons(L, t: int, as_of, ids: set[str]) -> dict[str, list[dict]]:
    """player -> his roster lines, oldest first, for the HISTORY seasons before window t: season, team, level and his
    listed size that season."""
    as_of = pd.Timestamp(as_of)
    out: dict[str, list[dict]] = {i: [] for i in ids}
    for s in range(max(M.FIRST_SEASON, t - HISTORY), t):
        b = M.season(L, s, as_of)
        r = b["roster"].assign(pid=b["roster"]["id"].astype(str))
        r = r[r["pid"].isin(ids)].sort_values(["pid", "team"]).drop_duplicates(["pid", "team"])
        for x in r.itertuples():
            out[x.pid].append({"season": s, "team": x.team, "lvl": LB.tier(x.team, s, b["conf"]), **_size(x.height, x.weight)})
    return out


def rows(L, t: int, as_of) -> list[dict]:
    """One dict a lineman in the window: who he is, where from and to, and his roster lines. The loader is marked
    live, as for the other listings: last season is still in progress when a window opens."""
    as_of = pd.Timestamp(as_of)
    L = M.live(L)
    e = SP.entrants(L, t, as_of, POSITIONS)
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
        size = _size(ros["height"].get(pid), ros["weight"].get(pid)) if pid in ros.index else {}
        filed = pd.Timestamp(r.transferDate)
        unfiled, status = DF.listed_as(r.firstName, r.lastName, added, first)
        if unfiled:
            filed = pd.NaT
        out.append({
            "id": pid, "name": f"{r.firstName or ''} {r.lastName or ''}".strip(), "pos": r.position, "from": team,
            "lvl": LB.tier(team, s, prev["conf"]), "ht": size.get("ht"), "wt": size.get("wt"),
            "exp": int(exp.get(pid, 1)), "seasons": hist.get(pid, []),
            "dest": None if pd.isna(r.destination) else r.destination,
            "entered": None if pd.isna(filed) else str(filed.date()), **status})
    order = {p: i for i, p in enumerate(POSITIONS)}
    return sorted(out, key=lambda d: (order[d["pos"]], d["name"], d["id"]))          # by name: the listing ranks nobody


def declared(L, t: int, as_of, listed: list[dict]) -> list[dict]:
    """The offensive linemen at FBS programs who have declared for the draft and are not among `listed` (the file's
    rows): {"name", "pos", "from", "day"}, by program and name."""
    name = f"players_declared_{t}"
    tab = (getattr(L, "tables", None) or {}).get(name)
    if tab is None or not tab[1].path.exists():
        return []
    from ingest.cfb.declared import leaving, name_key
    d = leaving(L.load(name, as_of))
    fbs = set(M.season(M.live(L), t - 1, as_of)["conf"])
    have = {(r["from"], name_key(r["name"])) for r in listed}
    out = []
    for r in d.sort_values(["school", "name"]).itertuples():
        pos = str(r.position or "").upper()
        if pos in DRAFT_POSITIONS and r.school in fbs and (r.school, name_key(r.name)) not in have:
            out.append({"name": r.name, "pos": pos, "from": r.school, "day": None if pd.isna(r.announced) else str(r.announced)})
    return out


def document(L, t: int, as_of, urls) -> dict:
    """site/data/cfb/portal/linemen_<t>.json, whole: the rows, each with his estimated seasons left (the board's
    rule, a count confirmed by hand in its place) and his page's path from the registry at `urls` (the one registry,
    which only grows)."""
    from cfb.portal import eligibility as EL
    from cfb.portal import players as P
    from cfb.portal.export import seasons_left
    known = EL.confirmed(t)
    out = [EL.apply({**r, **({} if seasons_left(r["exp"], t) is None else {"left": seasons_left(r["exp"], t)})}, known) for r in rows(L, t, as_of)]
    reg = P.register_urls(urls, out)
    out = [{**r, "url": reg[r["id"]][-1]} for r in out]
    went = declared(L, t, as_of, out)
    return {"window": t, "as_of": str(pd.Timestamp(as_of).date()), "positions": list(POSITIONS), "players": out,
            **({"declared": went} if went else {})}


def export(t: int, as_of) -> int:
    """Writes the window's file and returns how many players it lists."""
    from cfb.portal import board as B
    from cfb.portal.export import OUT
    from sparvi.io import write_json
    doc = document(B.UpcomingLoader(t), t, as_of, OUT.parent / "player_urls.json")
    write_json(OUT / f"linemen_{t}.json", doc)
    return len(doc["players"])


def main() -> int:
    from cfb.portal.export import windows
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int)
    ap.add_argument("--as-of")
    a = ap.parse_args()
    day = pd.Timestamp(a.as_of) if a.as_of else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    t = a.window or max(w for w, _ in windows(day))
    print(f"offensive linemen, {t} window as of {day.date()}: {export(t, day)} players")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
