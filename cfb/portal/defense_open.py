"""A program's defensive openings (DEF-PAGES; Matt, Dec 5 2026): how much of last season's defensive production is
credited to players who are leaving, by position room. The defense's counterpart of the offense's role availability
(cfb/fit/model.py `availability`), made the same way and with no model of the players themselves.

For each FBS program and room, two shares of last season's work:

    tkl   tackles: the leaving players' share of the room's total tackles
    hav   disruption: their share of the room's tackles for loss, passes defended and interceptions

Leaving means: a portal entry filed by the board's date (certain), or, for a player past his third season on a roster,
the rate at which such players have been gone the next season (mostly eligibility running out), by room and seasons of
experience, measured on the five seasons before. An underclassman who has not entered the portal counts as returning,
as on offense (model.UNDERCLASS and the reasons given there). Early NFL entries are not predicted, but one that has
been announced is counted (Matt, Dec 14 2026): a defender on the declarations table (ingest/cfb/declared.py, which the
returning rooms read too) leaves in full, whatever his class, and a room's record says how much of its opening that
is (`tkl_d`, `hav_d`) and the program's who (`declared`). A declaration links to the one defender with a line at that
school whose name is the same once case, punctuation and a Jr. or III are set aside; two such players, or none, link
nobody. A machine without the table counts none.

Rooms, not the listing's four groups. The season statistics carry a position for every defender, and it does not
split the front the way a portal entry does: most linemen are just "DL", and an edge player is "DL", "DE", "LB" or
"EDGE" depending on his school. So the front is one room here (line and edge together), with linebackers and defensive
backs. A portal entrant listed as an edge player counts in the room his school's statistics put him in.

What a share is not. The record has no snap counts, so a share is of what was credited in the box score, not of time
on the field: a room's tackles go disproportionately to whoever the offense ran at, and a corner who was avoided has
little to his name. Leave rates need a player to have had a line the next season at the same program, so a returning
player who was hurt or did not record a statistic counts as gone, as on offense.

    openings(L, t, as_of) -> (programs, numbers)
    document(L, t, as_of, left, urls) -> the whole defenders' file, as the board's export writes it
    profiled(L, t, as_of, rows) -> the rows with last season's profile (DEF-PROFILE), and what the file says of it
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cfb.fit import data as D
from cfb.fit import labels as LB
from cfb.fit import model as M
from cfb.fit.portal import link
from cfb.portal import defense as DF


def document(L, t: int, as_of, left, urls) -> dict:
    """site/data/cfb/portal/defense_<t>.json, whole: the listing's rows (defense.rows), each with his estimated seasons
    left (`left(exp)`, the export's rule), his page's path from the registry at `urls` (the offense's registry, which
    only grows) and, since DEF-PROFILE, last season's profile (`prof`, cfb/defense/publish.py; the file's `profile` says
    what it is and how the model stands); and every FBS program's openings. The export calls this and writes what it
    returns.

    The profile reads the per-game box-score lines, which are research tables. A machine without them (a pull request's
    runner, the weekly refresh) returns the published file as it is, once that file has a profile: a listing is never
    written back without one. The daily portal job (SPARVI_REQUIRE_SCORED=1) stops instead."""
    import json
    import os
    from pathlib import Path

    from cfb.defense import publish as DP
    from cfb.portal import players as P
    have = DP.available(L, t)
    if not have:
        if os.environ.get("SPARVI_REQUIRE_SCORED") == "1":
            raise RuntimeError(f"defenders, {t} window: the box-score tables the profile reads are not here (python -m ingest.cfb.seed restore-research)")
        f = Path(urls).parent / "portal" / f"defense_{t}.json"
        if f.exists():
            old = json.loads(f.read_text(encoding="utf-8"))
            if old.get("profile"):
                print(f"defenders, {t} window: kept as published (no box-score tables here)")
                return old
    from cfb.portal import eligibility as EL
    known = EL.confirmed(t)                 # seasons left confirmed by hand replace the estimate (BOARD-ELIG)
    rows = [EL.apply({**r, **({} if left(r["exp"]) is None else {"left": left(r["exp"])})}, known) for r in DF.rows(L, t, as_of)]
    reg = P.register_urls(urls, rows)
    rows = [{**r, "url": reg[r["id"]][-1]} for r in rows]
    programs, numbers = openings(L, t, as_of)
    doc = {"window": t, "as_of": str(pd.Timestamp(as_of).date()), "groups": list(DF.GROUPS), "rooms": list(DF.ROOMS), "numbers": numbers,
           "announced": sum(1 for r in rows if r.get("st") == "announced")}       # DEF-ANNOUNCED: listed, and not in the portal yet
    if have:
        from cfb.portal import defense_need as DN
        doc["profile"], rows = profiled(L, t, as_of, rows)
        doc["need"] = DN.head(rows)             # DEF-NEED: the order a room's players are listed in for any program
    return {**doc, "players": rows, "programs": programs}


def profiled(L, t: int, as_of, rows: list[dict]) -> tuple[dict, list[dict]]:
    """(the file's `profile`, the rows each with his `prof` where he has one). The model's state and reason come from
    its card through the gate: it is experimental, and the pages print the reason."""
    from backtest.gate import require_passing
    from cfb.defense import publish as DP
    from sparvi import registry
    st = require_passing(DP.MODEL)
    recs, head = DP.build(M.live(L), t, as_of, {r["id"] for r in rows})
    head = {"model": registry.stamp(DP.MODEL)["label"], "state": st["state"], "reason": st.get("reason"), **head}
    return head, [{**r, **({"prof": recs[r["id"]]} if r["id"] in recs else {})} for r in rows]


MIN_SHARE = 0.05         # leave rates are measured on players with at least this share of a room's tackles (as on offense)
DEFAULT_RATE = 0.2       # a room and experience never seen (as on offense)


def workload(L, s: int, cut) -> pd.DataFrame:
    """One row a defender and team in season s who has a room: his totals and his shares of the room's tackles and of
    its disruption. A room with none of either has no share (NaN), not zero."""
    w = DF.lines(L, s, cut)
    w = w[w["room"].notna()].copy()
    for k in ("tkl", "hav"):
        tot = w.groupby(["team", "room"])[k].transform("sum")
        w[f"{k}_sh"] = np.where(tot > 0, w[k] / tot.where(tot > 0), np.nan)
    return w.reset_index(drop=True)


def _fbs(L, s: int, as_of) -> set[str]:
    return set(L.load(f"teams_{s}", as_of, columns=["school"])["school"])


def _links(L, s: int, as_of) -> set[str]:
    """The player ids with a portal entry for season s filed by as_of (every position: a defender is leaving whatever
    his entry calls him)."""
    as_of = pd.Timestamp(as_of)
    p = M.portal(L, s, min(as_of, M.done(s))).assign(season=s)
    if p.empty:                                   # no portal records before 2021
        return set()
    filed = pd.to_datetime(p["transferDate"], utc=True, errors="coerce").dt.tz_localize(None)
    p = link(p[(filed <= as_of).to_numpy()], {y: M.season(L, y, as_of)["roster"] for y in (s - 2, s - 1)})
    return set(p["player_id"].dropna().astype(str))


def _exp(L, s: int, as_of) -> pd.Series:
    return D.experience(s, {y: M.season(L, y, as_of)["roster"] for y in range(M.FIRST_SEASON, s + 1)}, M.recruits(L, s, as_of))


def _declarations(L, t: int, as_of) -> pd.DataFrame | None:
    """The declarations the board acts on for season t (the tracker's and hand rows that say declared), or None where
    the table is not on this machine."""
    name = f"players_declared_{t}"
    tab = (getattr(L, "tables", None) or {}).get(name)
    if tab is None or not tab[1].path.exists():
        return None
    from ingest.cfb.declared import leaving
    return leaving(L.load(name, as_of))


def _names(L, s: int, as_of) -> dict[str, str]:
    ro = M.season(L, s, as_of)["roster"]
    full = (ro["firstName"].fillna("") + " " + ro["lastName"].fillna("")).str.strip()
    return dict(zip(ro["id"].astype(str), full, strict=True))


def declared(L, t: int, as_of, w: pd.DataFrame) -> dict[str, tuple[str, str | None]]:
    """pid -> (his name, the day he declared) for the defenders of `w` (workload rows) who have declared for the draft."""
    d = _declarations(L, t, as_of)
    if d is None or not len(d) or w.empty:
        return {}
    from ingest.cfb.declared import name_key
    names = _names(L, t - 1, as_of)
    x = w.assign(name=w["pid"].map(names))
    x = x[x["name"].notna() & (x["name"] != "")]
    by = x.assign(key=x["name"].map(name_key)).groupby(["team", "key"])["pid"].agg(lambda s: sorted(set(s)))
    out = {}
    for r in d.sort_values(["school", "name"]).itertuples():
        ids = by.get((r.school, name_key(r.name)), [])
        if len(ids) == 1:
            out[ids[0]] = (names[ids[0]], None if pd.isna(r.announced) else str(r.announced))
    return out


def leave_rates(L, t: int, as_of) -> tuple[dict[tuple[str, int], float], int]:
    """(P(gone next season, not through the portal | room, experience), players it was measured on), from the
    LEAVE_SEASONS transitions before season t, at programs in FBS in both seasons."""
    as_of = pd.Timestamp(as_of)
    rows = []
    for h in range(t - M.LEAVE_SEASONS, t):
        if h - 1 < M.FIRST_SEASON:
            continue
        w = workload(L, h - 1, M.done(h - 1))
        both = _fbs(L, h - 1, as_of) & _fbs(L, h, as_of)
        x = w[w["team"].isin(both) & ~w["pid"].isin(_links(L, h, as_of)) & (w["tkl_sh"] >= MIN_SHARE)]
        nxt = DF.lines(L, h, min(as_of, M.done(h)))
        nxt = set(zip(nxt["team"], nxt["pid"], strict=True))
        e = _exp(L, h - 1, as_of)
        rows.append(pd.DataFrame({"group": x["room"].to_numpy(), "exp": x["pid"].map(e).fillna(1).clip(1, 6).astype(int).to_numpy(),
                                  "gone": [(tm, p) not in nxt for tm, p in zip(x["team"], x["pid"], strict=True)]}))
    d = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame({"group": [], "exp": [], "gone": []})
    return (M.leave_rates_by_group(d) if len(d) else {}), int(len(d))


def openings(L, t: int, as_of) -> tuple[list[dict], dict]:
    """(one dict an FBS program, the numbers the page quotes). A program: {"team", "conf", "lvl" (Power or G5: what its
    need lists compare a player's level with, DEF-NEED), "open": {room: {"tkl", "hav",
    "tkl_p", "hav_p", "n"}}}: the shares leaving, the part of each that is portal entries filed so far, and how many
    of the room's players had a line last season. A room with no tackles on record is left out. A room a player has
    declared for the draft from also has "tkl_d" and "hav_d" (the part that is declarations; a declared player who
    is in the portal too counts as the portal's), and his program "declared": [name, room, his share of the room's
    tackles, the day], largest share first.

    Who is expected to leave: a portal entry or a declaration counts in full. Otherwise, from the 2027 window, a player
    counts in full once his five-year clock has run out and not at all while he has a season left (M.clock_leave; the
    numbers carry `clock_years`). Before it, a player past his third season counted at the rate such players had been
    gone the next season (leave_rates)."""
    as_of = pd.Timestamp(as_of)
    L = M.live(L)
    s = t - 1
    cut = as_of if M.done(s) > as_of else M.done(s)
    clock = M.clock_applies(t)                    # from the 2027 window: the five-year clock, not past leave rates (BOARD-FIVE-YEAR)
    p_leave, n_rates = ({}, 0) if clock else leave_rates(L, t, as_of)
    w = workload(L, s, cut)
    w = w[w["team"].isin(_fbs(L, s, as_of))].copy()
    w["portal"] = w["pid"].isin(_links(L, t, as_of))
    dec = declared(L, t, as_of, w)
    w["draft"] = w["pid"].isin(set(dec)) & ~w["portal"]
    ex = w["pid"].map(_exp(L, s, as_of)).fillna(1).clip(1, 6).astype(int)
    rate = [M.clock_leave(x) if clock else 0.0 if x <= M.UNDERCLASS else p_leave.get((r, x), p_leave.get(("*", x), DEFAULT_RATE))
            for r, x in zip(w["room"], ex, strict=True)]
    w["p"] = np.where(w["portal"] | w["draft"], 1.0, rate)
    conf = M.season(L, s, as_of)["conf"]
    out = []
    for team, g in w.groupby("team"):
        rooms = {}
        for room in DF.ROOMS:
            r = g[g["room"] == room]
            if r.empty or not r["tkl"].sum() > 0:
                continue
            rec = {"n": int(len(r))}
            for k in ("tkl", "hav"):
                sh = r[f"{k}_sh"]
                if sh.notna().any():
                    rec[k] = round(float(min(1.0, (sh * r["p"]).sum())), 3)
                    rec[f"{k}_p"] = round(float(min(1.0, sh.where(r["portal"], 0.0).sum())), 3)
                    if r["draft"].any():
                        rec[f"{k}_d"] = round(float(min(1.0, sh.where(r["draft"], 0.0).sum())), 3)
            rooms[room] = rec
        if rooms:
            went = g[g["draft"] & g["room"].isin(set(rooms))].sort_values(["tkl_sh", "pid"], ascending=[False, True])
            went = [[dec[r.pid][0], r.room, None if pd.isna(r.tkl_sh) else round(float(r.tkl_sh), 3), dec[r.pid][1]] for r in went.itertuples()]
            out.append({"team": team, "conf": conf.get(team), "lvl": LB.tier(team, s, conf), "open": rooms,
                        **({"declared": went} if went else {})})
    numbers = {"clock_years": M.CLOCK_YEARS if clock else None, "underclass": M.UNDERCLASS, "leave_seasons": M.LEAVE_SEASONS, "leave_min_share": MIN_SHARE, "leave_players": n_rates,
               "declared": sum(len(x.get("declared", [])) for x in out),
               "leave_rates": {room: {str(x): round(p_leave[(room, x)], 2) for x in range(M.UNDERCLASS + 1, 7) if (room, x) in p_leave}
                               for room in DF.ROOMS}}
    return out, numbers
