"""A program's transfer portal page (PORTAL-PROGRAM; Matt, Dec 9 2026): /cfb/portal/<slug>/, one static page for every
current FBS program, with its offense and its defense together, and /cfb/portal/, the list of them.

It brings to one address what was in three places: who is leaving the program and who has committed to it (the team
page's block, cfb_players.team_portal), what opens at each offensive position, its returning room and the entrants who
fit it (the offense board's view of a program), and what its defense is losing (the defenders' list's view of one).
Everything is written into the page from the files the portal job commits; nothing is computed here but what a
sentence needs. The boards keep what only a script can do (ordering by projected yards, filters, the need lists,
choosing players to compare), and every section links the board's view of the program for it.

A page's address has no query, so static content can link it; every program name on a portal page comes here
(`Sparvi.cfbProgramLink`, cfb_players.build, static_pages/portal.py).

    build(data) -> [{path, title, h1, desc, body, og, noindex}]      # written by player_pages.py, as player pages are
"""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

import cfb_players as cp

PREFIX = "cfb/portal/"
POS_HEAD = {"QB": "Quarterbacks", "RB": "Running backs", "WR": "Wide receivers", "TE": "Tight ends"}
ROOM = {"DL": "Front (line and edge)", "LB": "Linebackers", "DB": "Defensive backs"}       # as the defenders' list names a program's rooms
FIT_SHOWN = 5             # entrants named at a position; the board's view of the program has the whole list
DESC_MIN, DESC_MAX = 120, 155
PASSED = "has a passing backtest on record"
e = cp.e


JUMP = "<!--jump-->"
JUMPS = {"moves": "Leaving and committed", "offense": "Offense", "line": "Offensive line", "defense": "Defense"}


def pct(v, d: int = 1) -> str:
    return f"{100 * v:.{d}f}%"


def href(slug: str) -> str:
    return f"/{PREFIX}{slug}/"


def board_href(team: str, pos: str | None = None) -> str:
    return f"/cfb/tools/portal-board.html?prog={quote(team, safe=cp.JS_SAFE)}" + (f"&pos={pos}" if pos and pos != "QB" else "")


def defense_href(team: str) -> str:
    return f"{cp.DEF_LIST}?prog={quote(team, safe=cp.JS_SAFE)}"


def title(team: str) -> str:
    """The longest of these that fits the title budget; a program's name and 'transfer portal' always lead."""
    for t in (f"{team} transfer portal: openings, fits and departures", f"{team} transfer portal: openings and fits",
              f"{team} transfer portal tracker", f"{team} transfer portal"):
        if len(t) <= cp.TITLE_BUDGET:
            return t
    return f"{team} transfer portal"


def description(team: str, window: str, leaving: int, arriving: int) -> str:
    """One sentence in the description's length range, from the counts."""
    moved = (f"{cp.count(leaving, 'player')} leaving and {arriving} committed" if leaving or arriving else "nobody leaving or committed yet")
    tries = [f"{team} transfer portal, {window}: {moved}, what opens at each position on offense and defense, its returning room and the entrants who fit.",
             f"{team} transfer portal, {window}: {moved}, what opens at each position, its returning room and the entrants who fit.",
             f"{team} transfer portal, {window}: {moved}, what opens at each position and the entrants who fit.",
             f"{team} transfer portal, {window}: {moved}, openings by position and the entrants who fit."]
    for d in tries:
        if DESC_MIN <= len(d) <= DESC_MAX:
            return d
    return min(tries, key=lambda d: abs(len(d) - DESC_MAX) if len(d) > DESC_MAX else DESC_MIN - len(d))[:DESC_MAX]


def open_text(pos: str, open_: float | None, portal: float | None, clock: int | None = None) -> str:
    """How much of last season's work at the position is expected to open (the offense board's sentence). `clock`: the
    years of the eligibility clock when the file's openings count a player not in the portal by it (the programs file's
    `open_clock`, BOARD-FIVE-YEAR), else None: then they count players in their later seasons at past leave rates."""
    rest, back = (("players out of eligibility by Sparvi's estimate", "players with a season left") if clock
                  else ("players in their later seasons", "underclassmen"))
    what = f"{cp.WORK[pos]} at {pos}"
    if open_ is None:
        return f"No estimate of what opens at {pos}."
    if portal is None:
        return f"Expected to open up: about {pct(open_)} of last season's {what}."
    if portal < 0.005:
        if open_ < 0.005:
            return f"No one at {pos} has entered the portal so far, and last season's {what} went to {back}, who count as returning."
        return f"No one at {pos} has entered the portal so far. Expected to open up anyway: about {pct(open_)} of last season's {what}, from {rest}."
    return f"Expected to open up: about {pct(open_)} of last season's {what}: {pct(portal)} from portal entries filed so far, the rest from {rest}."


def defense_text(o: dict | None) -> str:
    """What a room is losing (the defenders' list's sentence)."""
    if not o or o.get("tkl") is None:
        return "no tackles on record"
    parts = ([f"{pct(o['tkl_p'])} through the portal so far"] if (o.get("tkl_p") or 0) >= 0.005 else []) \
        + ([f"{pct(o['tkl_d'])} to the NFL draft"] if (o.get("tkl_d") or 0) >= 0.005 else [])
    via = f" ({', '.join(parts)})" if parts else ""
    return f"about {pct(o['tkl'])} of its tackles{via}" + ("" if o.get("hav") is None else f" and {pct(o['hav'])} of its disruption")


def state_of(label: str, state: str, reason: str | None) -> str:
    return f"{e(label)}, which is {e(state)}" + (f": {e(reason)}" if reason else f" (this version {PASSED})")


def room_html(team: str, pos: str, rooms: dict | None) -> str:
    """The program's returning room at a position: last season's players who are not on the board (in a file of shares
    given that a player is back, those taken to be back), by projected share, and its committed recruits by name (never a
    rating)."""
    if not rooms:
        return ""
    room = (rooms["programs"].get(team) or {}).get(pos) or {"players": [], "more": 0, "signees": []}
    back = bool(rooms.get("given_back"))
    n = len(room["players"]) + room["more"]
    out = [f"<p><strong>Returning room</strong>: {cp.count(n, 'player')} from last season's roster "
.rstrip() + ("." if back else f" who {'has' if n == 1 else 'have'} not entered the portal.")]
    if room["players"]:
        rows = [[e(r[1]) + (" *" if back and len(r) > 6 and r[6] == 1 else ""), pct(r[2], 0), f'{pct(r[3], 0)} <span class="muted">({pct(r[4], 0)}–{pct(r[5], 0)})</span>']
                for r in room["players"]]
        out.append("</p>" + cp._table(["Player", "Last season's share", f"Projected share ({pct(rooms['range_level'], 0)} range)"], rows, left=1))
        notes = []
        if room["more"]:
            notes.append(f"The first {len(room['players'])} by projected share; {room['more']} more follow.")
        if back and room.get("out"):
            notes.append(f"{cp.count(room['out'], 'player')} out of eligibility by the estimate {'is' if room['out'] == 1 else 'are'} not listed.")
        if back and room.get("scaled") is not None:
            notes.append(f"The projections added to more than {pct(rooms['scale_above'], 0)} of the work and are scaled down to {pct(rooms['scale_above'], 0)}.")
        if notes:
            out.append(f'<p class="caption">{" ".join(notes)}</p>')
    else:
        out.append("</p>")
    if room.get("declared"):
        who = ", ".join(f"{e(r[1])} ({pct(r[2], 0)} last season)" for r in room["declared"])
        out.append(f"<p>Declared for the NFL draft, so not counted as back: {who}.</p>")
    if rooms.get("recruit_class") is not None and room["signees"]:
        out.append(f"<p>Committed {'recruit' if len(room['signees']) == 1 else 'recruits'} ({rooms['recruit_class']} class): "
                   f"{e(', '.join(room['signees']))}.</p>")
    return "".join(out)


def fit_html(P: dict, pos: str, board: dict, by_id: dict, team_link) -> str:
    """The first entrants at the position by fit at this program, each linked to his page."""
    rows = []
    for x in (P.get("fit") or {}).get(pos) or []:
        r = by_id.get(x[0])
        if r is None:
            continue
        share = "—" if len(x) < 6 or x[3] is None else f'{pct(x[3], 0)} <span class="muted">({pct(x[4], 0)}–{pct(x[5], 0)})</span>'
        who = cp.e(r["name"]) if not r.get("url") else f'<a href="/{cp.PREFIX}{r["url"]}/">{cp.e(r["name"])}</a>'
        rows.append([str(len(rows) + 1), who + (' <span class="muted">(committed elsewhere)</span>' if r.get("dest") and r["dest"] != P["team"] else ""),
                     team_link(r.get("from")), share, e(x[1] or "—")])
        if len(rows) == FIT_SHOWN:
            break
    total = len((P.get("fit") or {}).get(pos) or [])
    more = (f'<a href="{e(board_href(P["team"], pos))}">{"All " + str(total) if total > len(rows) else "These"} at {pos} on the offense board</a>.')
    if not rows:
        return f'<p><strong>Entrants who fit</strong>: none listed at {pos} yet. {more}</p>'
    head = ["Fit", "Player", "From", f"Projected share here ({pct(board['fit']['range_level'], 0)} range)" if board.get("fit") else "Projected share here",
            "Old offense vs. this one"]
    return "<p><strong>Entrants who fit</strong>, best fit first:</p>" + cp._table(head, rows, left=3) + f'<p class="caption">{more}</p>'


def declared_line(names: list[str], what: str) -> str:
    """The sentence naming a program's players who have declared for the draft (defenders, or offensive linemen)."""
    return f'<p class="muted">Declared for the NFL draft, so counted as leaving{what}: {e(", ".join(names))}.</p>' if names else ""


OL_NAME = {"OT": "Tackle", "IOL": "Interior"}
NO_LINE_STATS = ("The record has no statistics for offensive linemen: no snaps, starts, pressures allowed or grades. So nothing here is ranked, "
                 "and no share of the line is given. A listed size is the school's, not a measurement.")


def line_html(team: str, linemen: dict | None, team_link) -> str:
    """The program's offensive line in the portal (Matt, Dec 14 2026): the linemen listed as leaving it and those
    committed to it, from the linemen's file, each with what the rosters say of him and nothing else, and the linemen
    who have declared for the draft. On every program's page, also when nobody is listed, so the section is where a
    reader looks. Tackles first and by name, as the file has them: the listing ranks nobody."""
    if not linemen:
        return ""
    ps = linemen.get("players") or []
    out_, in_ = [p for p in ps if p["from"] == team], [p for p in ps if p.get("dest") == team]

    def who(p: dict) -> str:
        return f'<a href="/{cp.PREFIX}{e(p["url"])}/">{e(p["name"])}</a>' + (' <span class="muted">(announced)</span>' if p.get("st") == "announced" else "")

    def size(p: dict) -> str:
        return ", ".join(x for x in (cp.height(p.get("ht")), f"{p['wt']} lb" if p.get("wt") else None) if x) or "—"

    def left(p: dict) -> str:
        return "—" if p.get("left") is None else str(p["left"])
    out = ['<h2 id="line">Offensive line: in the portal and committed</h2>']
    said = [cp.count(len(out_), f"offensive lineman from {e(team)} is", f"offensive linemen from {e(team)} are") + " in the transfer portal" if out_
            else f"No offensive lineman from {e(team)} is in the transfer portal",
            (cp.count(len(in_), "has", "have") + " committed to it") if in_ else ("none has committed to it" if not out_ else "none has committed to it so far")]
    out.append(f"<p>{said[0]}, and {said[1]}{'' if in_ or out_ else ', so far'}.</p>")
    if out_:
        out.append("<p><strong>In the portal</strong></p>" + cp._table(
            ["Player", "Position", "Listed size", "Seasons left", "Committed to"],
            [[who(p), OL_NAME.get(p["pos"], e(p["pos"])), e(size(p)), left(p), team_link(p.get("dest"))] for p in out_]))
    if in_:
        out.append("<p><strong>Committed</strong></p>" + cp._table(
            ["Player", "Position", "From", "Level", "Listed size", "Seasons left"],
            [[who(p), OL_NAME.get(p["pos"], e(p["pos"])), team_link(p["from"]), e(cp.LEVEL.get(p["lvl"], p["lvl"])), e(size(p)), left(p)] for p in in_], left=3))
    out.append(declared_line([f"{v['name']} ({v['pos']})" for v in linemen.get("declared", []) if v["from"] == team], ""))
    out.append(f'<p class="caption">{NO_LINE_STATS} <a href="/{cp.PREFIX}">Every portal player</a>, offensive linemen among them.</p>')
    return "".join(out)


# REV-18 (Dec 21 2026): what every program's page said in the same words is said once, on the list of programs
# (`reading`), and each page links it. What stays on a page is what is about that page: its own numbers, each model's
# state (a page that shows a model's number says whether it is tested), and what the page cannot tell a reader.
READ = f"/{PREFIX}#read"
TESTED = f"/{PREFIX}#tested"
OPENINGS = ["An opening counts portal entries so far, plus players in their fourth season or later at the rate such players usually leave.",
            "Each counts by his share of last season's work. Underclassmen count only if they enter the portal, and early NFL entries aren't predicted."]
DEFENSE_READ = ("Each defensive figure is a share of last season's tackles, or disruption, credited to players expected to leave. "
                "That counts portal entries so far, players who have declared for the NFL draft, and players in their later seasons at the rate they usually "
                "leave. Disruption is tackles for loss, passes defended and interceptions together.")
# The same two notes where the file's openings go by the eligibility clock (BOARD-FIVE-YEAR): no rate, and it is an estimate.
OPENINGS_CLOCK = ["An opening counts portal entries so far, plus players whose {years} years to play have run out by Sparvi's estimate. "
                  "A player with a season left who is not in the portal counts as returning.",
                  "Each counts by his share of last season's work. The estimate is the seasons since a player first enrolled, so a junior-college "
                  "year or a waiver can be missed: confirm a player's eligibility with the school. Early NFL entries aren't predicted."]
DEFENSE_READ_CLOCK = ("Each defensive figure is a share of last season's tackles, or disruption, credited to players expected to leave. "
                      "That counts portal entries so far, players who have declared for the NFL draft, and players whose {years} years to play have run "
                      "out by Sparvi's estimate. Disruption is tackles for loss, passes defended and interceptions together.")


def openings(clock: int | None) -> list[str]:
    return [s.format(years=clock) for s in OPENINGS_CLOCK] if clock else OPENINGS


def defense_read(defense: dict | None) -> str:
    clock = ((defense or {}).get("numbers") or {}).get("clock_years")
    return "" if not defense else DEFENSE_READ_CLOCK.format(years=clock) if clock else DEFENSE_READ
AT = {"QB": "quarterback", "RB": "running back", "WR": "wide receiver", "TE": "tight end"}
ROOM_AT = {"DL": "up front", "LB": "at linebacker", "DB": "at defensive back"}
SMALL = 0.005                # a share that prints as 0.0% or 0.1% is not called an opening


def room_reading(rooms: dict | None) -> list[str]:
    """What a returning room lists and what a projected share in it is: the same for every program, so on the list's page."""
    if not rooms:
        return []
    if rooms.get("given_back"):
        out = ["A returning room lists last season's players who have eligibility left by Sparvi's estimate and are not in the portal.",
               "Each projected share is his share if he is back. It allows for injury and losing the job, so a player who keeps his role will usually have more."]
    else:
        out = ["A returning room lists last season's players who are not in the portal. Each projected share allows for leaving, injury and losing the job."]
    if rooms.get("recruit_class") is not None:
        out.append("Recruits have no share because the model reads college seasons.")
    return out + ["Returning players and entrants are projected by two different models, so their shares don't add up."]


def room_notes(team: str, rooms: dict | None) -> list[str]:
    """What is particular to this program's rooms: an asterisk, if one is used."""
    if not rooms:
        return []
    mine = (rooms["programs"].get(team) or {}).values()
    out = []
    if rooms.get("given_back") and any(len(r) > 6 and r[6] == 1 for room in mine for r in room["players"]):
        out.append(f"An asterisk marks a player the estimate gives {rooms['flag_at']} season left, or has no answer for: confirm his eligibility with the school.")
    return out          # the model's state is in the line above the rooms (`body`)


def reading(rooms: dict | None, defense: dict | None, board: dict | None = None, clock: int | None = None) -> str:
    """The list page's sections on how to read a program's page and, with the board, on how its models were tested (each
    model's state with the reason its card gives, or what its passing test covers)."""
    parts = [" ".join(openings(clock)), " ".join(room_reading(rooms)), defense_read(defense)]
    tested = ""
    if board:
        records = [f"The fit list is from {state_of(board['model'], board['model_state'], board.get('model_reason'))}."]
        if rooms:
            records.append(f"A returning player's projected share is from {state_of(rooms['model'], rooms['state'], rooms.get('reason'))}.")
        tested = '<h2 id="tested">How the models were tested</h2>' + "".join(f"<p>{x}</p>" for x in records)
    return tested + ('<h2 id="read">How to read a program\'s page</h2>' + "".join(f"<p>{e(x)}</p>" for x in parts if x)
            + '<p>The <a href="/cfb/tools/portal-board.html#method">offense board\'s notes</a> say how each number is made and how each model was '
            "tested. Nothing on these pages covers health, makeup, academics or money, and no recruiting ratings are shown.</p>")


def standings(programs: list[dict], leaving: dict[str, int], defense: dict | None) -> dict[str, dict]:
    """{team: where it stands among the programs on the board}: for its count of players leaving, its largest opening on
    offense and its largest loss on defense, the value and how many of the other programs it is above (`below`: strictly
    fewer or smaller, so ties never claim a rank)."""
    opens = {P["team"]: {k: v for k, v in (P.get("open") or {}).items() if v is not None} for P in programs}
    rooms = {D["team"]: {r: o["tkl"] for r, o in (D.get("open") or {}).items() if o and o.get("tkl") is not None}
             for D in (defense or {}).get("programs") or []}
    out = {}
    for P in programs:
        team = P["team"]
        s: dict = {"n": len(programs), "leaving": (leaving.get(team, 0), sum(v < leaving.get(team, 0) for k, v in leaving.items() if k != team))}
        if opens[team]:
            pos = max(POS_HEAD, key=lambda k: opens[team].get(k, -1.0))
            v = opens[team][pos]
            s["offense"] = (pos, v, sum(o[pos] < v for k, o in opens.items() if k != team and pos in o), sum(pos in o for k, o in opens.items() if k != team))
        if rooms.get(team):
            r = max(rooms[team], key=lambda k: rooms[team][k])
            v = rooms[team][r]
            s["defense"] = (r, v, sum(o[r] < v for k, o in rooms.items() if k != team and r in o), sum(r in o for k, o in rooms.items() if k != team))
        out[team] = s
    return out


def among(below: int, others: int) -> str:
    return "more than at any other program" if below == others and others else f"more than at {below:,} of the other {others:,} programs"


def standing_text(team: str, s: dict | None) -> str:
    """A paragraph on where the program stands among the programs on the board, from its own numbers."""
    if not s:
        return ""
    out = []
    n, below = s["leaving"]
    if n:
        others = s["n"] - 1
        out.append(f"It has {cp.count(n, 'player')} listed as leaving, "
                   + ("more than any other program." if below == others and others else f"more than {below:,} of the other {others:,} programs."))
    if "offense" in s:
        pos, v, below, others = s["offense"]
        out.append("Little of last season's offense is expected to open so far." if v < SMALL else
                   f"Its largest expected opening on offense is at {AT[pos]}: about {pct(v)} of last season's {cp.WORK[pos]}, {among(below, others)}.")
    if "defense" in s:
        r, v, below, others = s["defense"]
        out.append("Little of last season's defense is expected to leave so far." if v < SMALL else
                   f"On defense its largest expected loss is {ROOM_AT.get(r, 'in one room')}: about {pct(v)} of that room's tackles, {among(below, others)}.")
    return f'<p id="standing"><strong>Among the {s["n"]:,} programs on the board.</strong> {e(" ".join(out))}</p>' if out else ""


def body(P: dict, slug: str, head: dict, board: dict, by_id: dict, rooms: dict | None, defense: dict | None, moved: dict | None, team_link,
         linemen: dict | None = None, standing: dict | None = None) -> str:
    team, window = P["team"], cp.window_label(head["opens"])
    leaving, arriving = (moved or {}).get("leaving", 0), (moved or {}).get("arriving", 0)
    style = P.get("style") or {}
    lead = (f"<p>{e(team)} ({e(P['conf'])}) has "
            + (f"{cp.count(leaving, 'player') if leaving else 'no player'} listed as leaving and {f'{arriving:,}' if arriving else 'none'} committed to it"
               if leaving or arriving else "nobody listed as leaving and nobody committed to it so far")
            + f". This is the {e(window.replace(' window', ''))} transfer portal window, as of {e(cp.long_day(head['as_of']))}."
            + (f" Last season's offense was {e(style['run_pass'])}, with a {e(style['spread'])}." if style.get("run_pass") and style.get("spread") else "")
            + "</p>")
    nav = (f'<p class="note"><a href="/cfb/teams/{slug}/">{e(team)} team page</a> (ratings and results) · '
           f'<a href="{e(board_href(team))}">Offense board for {e(team)}</a> · '
           + (f'<a href="{e(defense_href(team))}">Defenders\' list for {e(team)}</a> · ' if defense else "")
           + f'<a href="/{PREFIX}">Every program</a> · <a href="/cfb/transfer-portal-losses/">What every program has lost so far</a> · '
           f'<a href="/{cp.PREFIX}">Every portal player</a></p>')
    out = [JUMP, lead, standing_text(team, standing), nav, '<h2 id="moves">Leaving and committed</h2>']
    if moved and (moved.get("leaving_html") or moved.get("arriving_html")):
        out.append((moved.get("leaving_html") or "") + (moved.get("arriving_html") or ""))
        out.append(f'<p class="caption">{e(moved["who"])}, in the portal or announced.</p>')
    else:
        out.append(f"<p>No {e(team)} player is listed as leaving, and none has committed to it, so far.</p>")

    out.append('<h2 id="offense">Offense: openings, returning room and fits</h2>')
    # Each model's name, version and state stay on the page; its test record is on the list's page (REV-18b, the owner's decision of Dec 21 2026).
    models = f"The fit list is from {e(board['model'])}, which is {e(board['model_state'])}." + (
        f" A returning player's projected share is from {e(rooms['model'])}, which is {e(rooms['state'])}." if rooms else "")
    own = room_notes(team, rooms)
    out.append(f'<p class="muted">{models} <a href="{TESTED}">How each model was tested</a>. {e(" ".join(own))}{" " if own else ""}'
               f'<a href="{READ}">How an opening, a returning room and a projected share are counted</a>.</p>')
    for pos, name in POS_HEAD.items():
        out.append(f'<h3 id="{pos.lower()}">{name}</h3>')
        out.append(f"<p>{e(open_text(pos, (P.get('open') or {}).get(pos), (P.get('open_portal') or {}).get(pos), P.get('open_clock')))}</p>")
        out.append(room_html(team, pos, rooms))
        out.append(fit_html(P, pos, board, by_id, team_link))
    out.append(line_html(team, linemen, team_link))

    if defense:
        D = next((x for x in defense.get("programs") or [] if x["team"] == team), None)
        out.append('<h2 id="defense">Defense: what each room is losing</h2>')
        if D:
            order = sorted(defense.get("rooms") or list(ROOM), key=lambda r: -((D["open"].get(r) or {}).get("tkl") or 0))
            out.append('<ul class="team-index">' + "".join(
                f"<li><strong>{e(ROOM.get(r, r))}</strong>: {e(defense_text(D['open'].get(r)))}.</li>" for r in order) + "</ul>")
            out.append(declared_line([f"{v[0]} ({ROOM.get(v[1], v[1]).lower()})" for v in D.get("declared", [])], ""))
            out.append(f'<p class="caption">Shares of last season\'s tackles and disruption; <a href="{READ}">how they are counted</a>. '
                       + (f'<a href="{e(defense_href(team))}">The portal defenders listed against these openings</a>, room by room'
                          if defense.get("need") else f'<a href="{e(defense_href(team))}">{e(team)} on the defenders\' list</a>')
                       + ". They are matched by production only, because the record has no fronts, coverages or alignments.</p>")
        else:
            out.append(f'<p>No defensive openings are on file for {e(team)}. <a href="{cp.DEF_LIST}">The defenders\' list</a> has every portal defender.</p>')

    out.append('<h2 id="read">How to read this page</h2>')
    out.append(f'<p><a href="{READ}">How to read a program\'s page</a> says how the openings, rooms and shares are counted, and the '
               '<a href="/cfb/tools/portal-board.html#method">offense board\'s notes</a> say how each number is made and how each model was tested. '
               "Nothing here covers health, makeup, academics or money. No recruiting ratings are shown. "
               'Data provided by <a href="https://collegefootballdata.com">CollegeFootballData.com</a>.</p>')
    page = "".join(x for x in out if x)
    # The way down the page, first under the title (PORTAL-HUB-PHONE): on a phone the first link was on the second screen.
    # A whole path, as every link on the page is; only the sections this page has.
    jump = "".join(f'<a class="btn" href="{href(slug)}#{k}">{e(v)}</a>' for k, v in JUMPS.items() if f'<h2 id="{k}">' in page)
    return page.replace(JUMP, f'<p class="portal-jump" id="pp-jump">{jump}</p>', 1)


def build(data: Path) -> list[dict]:
    """Every program's page for the newest window with entrants, and the list of programs. Nothing without the board's
    files for that window."""
    idx = data / "portal" / "index.json"
    if not idx.exists():
        return []
    open_ = [w["window"] for w in json.loads(idx.read_text(encoding="utf-8"))["windows"] if w.get("players")]
    if not open_:
        return []
    t = max(open_)
    load = lambda name: json.loads((data / "portal" / name).read_text(encoding="utf-8")) if (data / "portal" / name).exists() else None  # noqa: E731
    board, programs = load(f"board_{t}.json"), load(f"programs_{t}.json")
    if not board or not programs:
        return []
    rooms, defense, linemen = load(f"rooms_{t}.json"), load(f"defense_{t}.json"), load(f"linemen_{t}.json")
    teams = {x["id"]: x for x in json.loads((data / "teams.json").read_text(encoding="utf-8"))}
    by_id = {r["id"]: r for r in board["players"]}
    moved = cp.team_portal(data)
    here = {p["team"]: teams[p["team"]]["slug"] for p in programs["programs"] if p["team"] in teams}

    def team_link(team: str | None) -> str:
        if not team:
            return "—"
        if team in here:
            return f'<a href="{href(here[team])}">{e(team)}</a>'
        return f'<a href="/cfb/teams/{teams[team]["slug"]}/">{e(team)}</a>' if team in teams else e(team)

    window = cp.window_label(board["opens"])
    clock = (programs.get("numbers") or {}).get("open_clock")          # how this file's openings count a player not in the portal
    for P in programs["programs"]:
        P["open_clock"] = clock
    listed = [P for P in programs["programs"] if P["team"] in here]
    stand = standings(listed, {P["team"]: (moved.get(here[P["team"]]) or {}).get("leaving", 0) for P in listed}, defense)
    pages = []
    for P in sorted(programs["programs"], key=lambda p: p["team"]):
        if P["team"] not in here:
            continue
        slug, m = here[P["team"]], moved.get(here[P["team"]]) or {}
        pages.append({"path": f"{PREFIX}{slug}", "title": title(P["team"]), "h1": f"{P['team']} in the transfer portal",
                      "desc": description(P["team"], window, m.get("leaving", 0), m.get("arriving", 0)), "noindex": False,
                      "body": body(P, slug, board, board, by_id, rooms, defense, m, team_link, linemen, stand.get(P["team"])),
                      "og": {"title": f"{P['team']} transfer portal", "kicker": "College football · Transfer portal", "sub": f"{P['conf']} · {window}",
                             "stats": [("Leaving", str(m.get("leaving", 0))), ("Committed", str(m.get("arriving", 0)))]}})
    if not pages:
        return []
    rows = "".join(f'<tr><td data-c="{e(P["conf"])}"><a href="{href(here[P["team"]])}">{e(P["team"])}</a></td><td>{e(P["conf"])}</td>'
                   f'<td>{(moved.get(here[P["team"]]) or {}).get("leaving", 0)}</td><td>{(moved.get(here[P["team"]]) or {}).get("arriving", 0)}</td></tr>'
                   for P in sorted(programs["programs"], key=lambda p: p["team"]) if P["team"] in here)
    n = len(pages)
    pages.append({"path": PREFIX.rstrip("/"), "title": "College football transfer portal by program", "h1": "Transfer portal by program",
                  "desc": (f"The transfer portal for each of {n} FBS programs: who is leaving, who has committed, what opens at every position "
                           "and the entrants who fit."),
                  "noindex": False,
                  "og": {"title": "Transfer portal by program", "kicker": "College football", "sub": f"{n} FBS programs · {window}"},
                  # One opening paragraph: the sentence above it (the description) already says what a program's page holds.
                  "body": ('<div class="controls portal-jump" id="pg-find"></div>'
                           f"<p>The {e(window)}, as of {e(cp.long_day(board['as_of']))}. Each program's page also has its returning room. "
                           f'<a href="/{cp.PREFIX}">Every portal player</a> · '
                           '<a href="/cfb/tools/portal-board.html">Offense board</a> · '
                           '<a href="/cfb/transfer-portal-losses/">What every program has lost so far</a> · '
                           f'<a href="{cp.DEF_LIST}">Defense board</a></p>'
                           '<div class="s-table-wrap"><table class="s-table static lefts" id="programs"><thead><tr>'
                           '<th>Program</th><th>Conference</th><th>Leaving</th><th>Committed</th></tr></thead>'
                           f"<tbody>{rows}</tbody></table></div>"
                           '<script defer src="/assets/js/program-find.js"></script>' + reading(rooms, defense, board, clock))})
    return pages
