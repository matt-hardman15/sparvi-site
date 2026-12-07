"""A program's need lists for defenders (DEF-NEED; PLAN-defense.md "Need lists"; Matt, Dec 7 2026: decisions N1 to N5).

A rule, not a model: nothing is fitted and nothing is forecast, so there is no card and no test of an outcome. It
matches what a program is losing with what a portal defender produced last season, and it is never scheme fit: the
record has no fronts, coverages or alignments. Every number it uses is already in the defenders' file, the openings
(cfb/portal/defense_open.py) and the profile (cfb_defender_profile, experimental; its standing is printed wherever a
list is shown).

    rooms      a program's three rooms, most lost first: the share of last season's tackles credited to players
               expected to leave (the openings)
    who        portal entrants with a profile (the profile's minimums) at a position in the room, by the position
               the profile compares him at; not a player the program is losing, not one committed somewhere else
    tiers      by level, each labelled and never mixed: players who last played at the program's level or above, then
               one level below, then two. Nothing tested says how production carries up a level, and the profile was
               never checked for players from below FBS
    order      inside a tier, by production above a backup at his own level: disruption plays, and for linebackers
               tackles (the profile's two headline values, decision D3). No blend and no weights. Ties by id
    left       seasons left is shown and can be filtered; it never changes the order

Inside a tier the order is the same for every program. What a program changes is which rooms come first, who is a
step up, and who is left out. So the file carries one order a room (`need.order`) and each program's level, and a
program's list is made from those by `program_lists`, here and by the page in the same few steps.

    head(rows)                    -> the file's `need`: the order a room, and what the rule is
    program_lists(doc, team)      -> [(room, share of tackles leaving, [{"id", "tier"}, ...]), ...], rooms in order
"""
from __future__ import annotations

ROOM = {"EDGE": "DL", "IDL": "DL", "LB": "LB", "CB": "DB", "S": "DB", "DB": "DB"}     # the profile's position -> the room
BY = {"DL": "dab", "LB": "tab", "DB": "dab"}                                         # what orders a room's players
LEVEL = {"FCS": 0, "G5": 1, "Power": 2}
SHOWN = 15                                                                           # lines of a room a page opens with


def eligible(r: dict) -> str | None:
    """The room a listed defender can be on a need list for: he has a profile with enough plays. None otherwise."""
    pr = r.get("prof")
    return ROOM.get(pr["pos"]) if pr and pr.get("reg") else None


def head(rows: list[dict]) -> dict:
    """The file's `need`. `order[room]`: every eligible player's id, most production above a backup first (a player
    with no such value, from a position and level with too few backups, comes last); ties by id."""
    order: dict[str, list[str]] = {room: [] for room in BY}
    for r in rows:
        room = eligible(r)
        if room:
            order[room].append(r["id"])
    by = {r["id"]: r for r in rows}

    def key(room):
        return lambda i: (by[i]["prof"].get(BY[room]) is None, -(by[i]["prof"].get(BY[room]) or 0.0), i)
    return {"by": BY, "shown": SHOWN, "order": {room: sorted(ids, key=key(room)) for room, ids in order.items()}}


def tier(program_level: str, player_level: str) -> int:
    """0: he last played at the program's level or above; 1: one level below; 2: two below."""
    return max(0, LEVEL[program_level] - LEVEL[player_level])


def program_lists(doc: dict, team: str) -> list[tuple[str, float | None, list[dict]]]:
    """A program's lists from the defenders' file: its rooms, the one losing the largest share of its tackles first (a
    room with no tackles on record last, then in the file's order), each with every eligible player in tier and then
    rule order."""
    P = next(p for p in doc["programs"] if p["team"] == team)
    by = {r["id"]: r for r in doc["players"]}
    rooms = sorted(doc["rooms"], key=lambda room: (-(P["open"].get(room, {}).get("tkl", -1.0)), doc["rooms"].index(room)))
    out = []
    for room in rooms:
        rows = []
        for i in doc["need"]["order"][room]:
            r = by[i]
            if r["from"] == team or (r.get("dest") and r["dest"] != team):
                continue
            rows.append({"id": i, "tier": tier(P["lvl"], r["lvl"])})
        rows.sort(key=lambda x: x["tier"])                      # stable: the rule's order is kept inside a tier
        out.append((room, P["open"].get(room, {}).get("tkl"), rows))
    return out
