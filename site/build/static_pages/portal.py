"""Static first paint for the college football transfer portal tools (TRAFFIC-2): the default views of
site/cfb/tools/portal-board.qmd, portal-defense.qmd, portal-compare.qmd and portal-compare-defense.qmd, from
site/data/cfb/portal.

The compare page's rows are not a mirror of its script's table: that table has a column per player and a header cell on
every row, and is drawn from the two players' own pages. Its static rows are the same two players, one row each, with
the board's values for them (`mirror=False`). The defenders' compare page is handled the same way, from the defenders' file."""
from __future__ import annotations

from static_tools import DASH, ROWS, Static, esc, integer, link, load, num, pct, signed

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
POS = {"QB": "Quarterbacks", "RB": "Running backs", "WR": "Wide receivers", "TE": "Tight ends"}
LVL = {"Power": "Power", "G5": "Group of Five", "FCS": "FCS"}
LVL_RANK = {"Power": 2, "G5": 1, "FCS": 0}
GRP = {"EDGE": "Edge", "DB": "Defensive backs", "LB": "Linebackers", "DL": "Defensive line"}
DEF_LVL = {"Power": "Power", "G5": "Group of Five", "FCS": "FCS or below"}


def _teams() -> dict:
    return {t["id"]: t for t in load("cfb/teams.json")}


def _team(teams: dict, name) -> str:
    """A link for a program with a page, the plain name for any other. The scripts link a current program's view of a
    board (`Sparvi.cfbProgramLink`, an address with a query); the static rows keep the team page, because a link in
    static content never carries a query (tests/test_static_tools.py). The cell's text is the same either way."""
    return link(f"/cfb/teams/{teams[name]['slug']}/", esc(name)) if name in teams else esc(name)


def _player(r: dict) -> str:
    """`Sparvi.cfbPlayerLink`: a link once the player has a page path."""
    name = f"<strong>{esc(r['name'])}</strong>"
    return link(f"/cfb/players/{r['url']}/", name) if r.get("url") else name


def _day(d) -> str:
    return f"{MONTHS[int(d[5:7]) - 1][:3]} {int(d[8:10])}" if d else ""


def _n(v) -> str:
    """A number as JavaScript prints it in a template (74.0 is 74)."""
    return str(int(v)) if v == int(v) else repr(v)


def _htwt(r: dict) -> str:
    ht, wt = r.get("ht"), r.get("wt")
    feet = f"{int(ht // 12)}'{_n(ht % 12)}\"" if ht else DASH
    return esc(f"{feet} / {DASH if wt is None else _n(wt)}")


def _left(r: dict) -> str:
    v = r.get("left")
    return DASH if v is None else f"{integer(v)} ✓" if r.get("left_by") else "?" if v == 0 else integer(v)


def _win_name(w: dict) -> str:
    return f"{MONTHS[int(w['opens'][5:7]) - 1]} {w['opens'][:4]} window" if w.get("opens") else f"{w['window']} season"


def board() -> Static:
    """Default view: the newest window with entrants, quarterbacks, no program; sorted by level, then players at the backup minimum, then
    value over replacement (the page's own order: portal-board.qmd, the Level column's sort value)."""
    index, teams = load("cfb/portal/index.json"), _teams()
    w = next((x for x in index["windows"] if x["players"] != 0), index["windows"][0])
    b = load(f"cfb/portal/board_{w['window']}.json")
    everyone = b["players"]
    qbs = sorted((r for r in everyone if r["pos"] == "QB"), key=lambda r: LVL_RANK.get(r["lvl"], -1) * 1e7 + (1e6 if r.get("floor") else 0) + (r.get("vor") or 0), reverse=True)
    counts = ", ".join(f"{sum(r['pos'] == k for r in everyone)} {POS[k].lower()}" for k in POS)
    before = bool(w.get("opens")) and w["as_of"][:7] < w["opens"]
    announced = (f" {b['announced']} of them have said they will transfer and are not in the portal yet"
                 + (f"; the window opens in {MONTHS[int(w['opens'][5:7]) - 1]}." if before else ".")) if b.get("announced") else ""
    top = qbs[0]
    summary = (f"The board for the {esc(_win_name(w))} lists {len(everyone)} players: {counts}.{announced} "
               f"It opens on the quarterbacks, in order of the level each played at last season (Power conferences, Group of Five, FCS) "
               f"and by value over replacement inside each level, with players under the backup minimum after the rest of their level. The first of the {len(qbs)} is {_player(top)} of {_team(teams, top['from'])} "
               f"({esc(LVL.get(top['lvl'], top['lvl']))}), at {signed(top['vor'])}. Value over replacement measures a player against backups "
               f"at his own level, so it does not compare levels. Statistics are from the {int(w['window']) - 1} season.")
    cols = [("Player", "l"), ("From", "l"), ("Status", "l"), ("Level", "l"), ("Ht / wt", "l"), ("Yrs", ""), ("Left (est.)", ""), ("Share", ""),
            ("Adj EPA/play", ""), ("Value over repl.", ""), ("Charted yards", ""), ("Tier", ""), ("Strengths", "l"), ("Destination", "l")]
    rows = [[_player(r), _team(teams, r["from"]),
             esc(f"Announced {_day(r.get('ann'))}" if r.get("st") == "announced" else "In the portal" + (f" {_day(r['entered'])}" if r.get("entered") else "")),
             esc(LVL.get(r["lvl"], r["lvl"])), _htwt(r), integer(r.get("exp")), _left(r), pct(r.get("share")),
             DASH if r.get("epa") is None or r.get("epa_pct") is None else signed(r["epa"], 3), signed(r.get("vor")), integer(r.get("yds")),
             integer(r.get("tier")), esc(", ".join(r["str"])) or DASH, _team(teams, r["dest"]) if r.get("dest") else DASH] for r in qbs[:ROWS]]
    if not any(r.get("left") is not None for r in everyone):       # a window before the eligibility rule has no estimate
        at = [c[0] for c in cols].index("Left (est.)")
        cols, rows = cols[:at] + cols[at + 1:], [r[:at] + r[at + 1:] for r in rows]
    return Static(summary, b["as_of"], cols, rows, asof_label="As of",
                  caption=f"The first {len(rows)} of {len(qbs)} quarterbacks. The full board, the other positions and each program's lists load with the page.")


def _stat(r: dict, key: str, d: int = 0) -> str:
    v = r.get(key)
    return DASH if v is None else num(v, d) if d else integer(v)


def defense() -> Static:
    """Default view: the newest window that lists defenders, the edge group, season totals, in name order."""
    index, teams = load("cfb/portal/index.json"), _teams()
    w = next(x for x in index["windows"] if x.get("defenders") is not None)
    d = load(f"cfb/portal/defense_{w['window']}.json")
    everyone = d["players"]
    edge = sorted((r for r in everyone if r["grp"] == "EDGE"), key=lambda r: r["name"])
    counts = ", ".join(f"{GRP[g].lower()} {sum(r['grp'] == g for r in everyone)}" for g in d["groups"])
    no_line = sum(r.get("tkl") is None for r in edge)
    prof = d.get("profile")
    ann = sum(r.get("st") == "announced" for r in everyone)
    summary = (f"{len(everyone)} defenders are in the transfer portal or have said they will transfer, for the {esc(_win_name(w))}"
               + (f"; {ann} of them have announced and are not in the portal yet" if ann else "") + f". By position: {counts}. "
               f"For each the page lists what the record says he did in the {int(w['window']) - 1} season: tackles, tackles for loss, sacks, "
               f"hurries, passes defended and interceptions. It is a list in name order, not a ranking, and it opens on the {len(edge)} edge players"
               + (f"; {no_line} of them {'has' if no_line == 1 else 'have'} no defensive statistics on record. " if no_line else ". ")
               + (f"The percentile profile in the page's Profile view is {esc(prof['state'])}. " if prof else "")
               + "There is no projection or fit for defenders.")
    tsh = any(r.get("tsh") is not None for r in everyone)
    cols = [("Player", "l"), ("Pos", "l"), ("From", "l"), ("Level", "l"), ("Ht / wt", "l"), ("Yrs", ""), ("Left (est.)", ""), ("Team games", ""),
            ("Tackles", ""), ("Solo", ""), ("TFL", ""), ("Sacks", ""), ("Hurries", ""), ("PD", ""), ("INT", "")] \
        + ([("Team tkl %", "")] if tsh else []) + [("Destination", "l"), ("Status", "l")]
    rows = [[_player(r), esc(r.get("pos") or DASH), _team(teams, r["from"]), esc(DEF_LVL.get(r["lvl"], r["lvl"])), _htwt(r), integer(r.get("exp")),
             _left(r), integer(r.get("g")), _stat(r, "tkl", 1), _stat(r, "solo"), _stat(r, "tfl", 1), _stat(r, "sack", 1), _stat(r, "hur"),
             _stat(r, "pd"), _stat(r, "int")] + ([pct(r.get("tsh"))] if tsh else [])
            + [_team(teams, r["dest"]) if r.get("dest") else DASH,
               esc((f"Announced {_day(r.get('ann'))}" if r.get("st") == "announced" else f"In the portal {_day(r.get('entered'))}").strip())]
            for r in edge[:ROWS]]
    return Static(summary, d["as_of"], cols, rows, asof_label="As of",
                  caption=f"The first {len(rows)} of {len(edge)} edge players, in name order. The other positions and each program's defensive openings load with the page.")


def compare() -> Static:
    """Default view: the newest window with entrants, quarterbacks, and the page's two starting players: the first two
    quarterbacks with a page in the board file's own order (the script's `starters`), which is not a ranking."""
    index, teams = load("cfb/portal/index.json"), _teams()
    w = next((x for x in index["windows"] if x["players"] != 0), index["windows"][0])
    b = load(f"cfb/portal/board_{w['window']}.json")
    pool = [r for r in b["players"] if r["pos"] == "QB" and r.get("url")]
    two = pool[:2]
    if len(two) < 2:
        raise ValueError("portal-compare: fewer than two quarterbacks with a page")
    with_page = sum(1 for r in b["players"] if r.get("url"))
    names = " and ".join(f"{_player(r)} of {_team(teams, r['from'])}" for r in two)
    summary = (f"The page sets up to three players of one position from the {esc(_win_name(w))}'s board side by side: last season's "
               f"production, the profile, strengths, similar players and fit. {with_page} of the board's {len(b['players'])} players have a page "
               f"to compare, {len(pool)} of them quarterbacks. It opens on two quarterbacks, {names}; they are the first two in the board's "
               f"file, not a ranking. Choose others above the table, or tick players on the board.")
    cols = [("Player", "l"), ("From", "l"), ("Level", "l"), ("Ht / wt", "l"), ("Yrs", ""), ("Share", ""), ("Adj EPA/play", ""),
            ("Value over repl.", ""), ("Charted yards", "")]
    rows = [[_player(r), _team(teams, r["from"]), esc(LVL.get(r["lvl"], r["lvl"])), _htwt(r), integer(r.get("exp")), pct(r.get("share")),
             DASH if r.get("epa") is None or r.get("epa_pct") is None else signed(r["epa"], 3), signed(r.get("vor")), integer(r.get("yds"))]
            for r in two]
    return Static(summary, b["as_of"], cols, rows, asof_label="As of", mirror=False,
                  caption="Value over replacement measures a player against backups at his own level, so it does not compare levels.")


def compare_defense() -> Static:
    """Default view: the newest window that lists defenders, the edge group, and the page's two starting players (the
    script's `starters`): the first two edge-listed players in the front's need-list order, which is production above a
    backup at his own level; in a file with no need lists, the first two by name."""
    index, teams = load("cfb/portal/index.json"), _teams()
    w = next(x for x in index["windows"] if x.get("defenders") is not None)
    d = load(f"cfb/portal/defense_{w['window']}.json")
    pool = {r["id"]: r for r in d["players"] if r["grp"] == "EDGE" and r.get("url")}
    two = [pool[i] for i in (d.get("need") or {}).get("order", {}).get("DL", []) if i in pool][:2]
    by_need = len(two) == 2
    if not by_need:
        two = sorted(pool.values(), key=lambda r: r["name"])[:2]
    if len(two) < 2:
        raise ValueError("portal-compare-defense: fewer than two edge players with a page")
    with_page = sum(1 for r in d["players"] if r.get("url"))
    prof = d.get("profile")
    names = " and ".join(f"{_player(r)} of {_team(teams, r['from'])}" for r in two)
    summary = (f"The page sets up to three defenders from the {esc(_win_name(w))}'s portal list side by side: who each is, his counts in the "
               f"{int(w['window']) - 1} season, and where the file has them his percentile profile and what he made above a backup. "
               f"{with_page} of the list's {len(d['players'])} defenders have a page to compare, {len(pool)} of them edge players. "
               f"It opens on two edge players, {names}"
               + ("; they made the most disruption plays above a backup at their own level among edge players, which does not compare levels. "
                  if by_need else "; they are the first two by name, not a ranking. ")
               + (f"The profile is {esc(prof['state'])}. " if prof else "")
               + "Choose others above the table, and a program to see where each stands on its need lists.")
    value = by_need and all((r.get("prof") or {}).get("dab") is not None for r in two)
    cols = [("Player", "l"), ("From", "l"), ("Level", "l"), ("Ht / wt", "l"), ("Yrs", ""), ("Tackles", ""), ("TFL", ""), ("Sacks", ""), ("PD", "")] \
        + ([("Disruption vs backup", "")] if value else [])
    rows = [[_player(r), _team(teams, r["from"]), esc(DEF_LVL.get(r["lvl"], r["lvl"])), _htwt(r), integer(r.get("exp")), _stat(r, "tkl", 1),
             _stat(r, "tfl", 1), _stat(r, "sack", 1), _stat(r, "pd")] + ([signed(r["prof"]["dab"])] if value else []) for r in two]
    return Static(summary, d["as_of"], cols, rows, asof_label="As of", mirror=False,
                  caption="Counts are from the box score and are not adjusted. The profile and the need lists are described on the portal defenders list.")


PAGES = {"cfb/tools/portal-board.html": board, "cfb/tools/portal-defense.html": defense, "cfb/tools/portal-compare.html": compare,
         "cfb/tools/portal-compare-defense.html": compare_defense}
