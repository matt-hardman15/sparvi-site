"""What each FBS program has lost to the transfer portal so far (PORTAL-WINDOW-ARTICLE): the numbers behind the article
at /cfb/transfer-portal-losses/, rebuilt from the committed portal files on every deploy, so the article moves with the
daily portal job.

Reads the newest window's programs_<window>.json (each program's `open_portal`: the share of last season's quarterback
dropbacks, running back carries, wide receiver targets and tight end targets held by its players with a filed portal
entry; a player who has only said he will transfer is not counted) and teams.json. Called by player_pages.py after render:

    document(data) -> dict | None     what docs/data/cfb/portal/losses.json holds (the article's explorer reads it)
    fill(page, doc) -> str            the article's page with its finding and its four written sections filled in

Power: the ACC, Big Ten, Big 12 and SEC, and Notre Dame (cfb/fit/labels.py's rule); every other FBS program is Group
of Five. A program "lost its quarterback" when players in the portal had at least half of last season's dropbacks.
Since REV-22 (Dec 23 2026) the article also says where the losses sit: by position (how many programs have lost any, and at
least half, of each kind of work), by conference (a table of averages; a conference with fewer than MIN_CONF programs is
counted in its level but has no row), and by room (programs that have lost at least half at two or more positions, and
the programs that have lost nothing). Every statement of direction is written only when the file has that direction.
Sentences are written by rule from the file. Standard library only (Quarto post-render).
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from cfb_players import e, long_day

PATH = "cfb/transfer-portal-losses"
DATA_PATH = "data/cfb/portal/losses.json"
SLOTS = {"finding": '<div id="pl-finding"></div>', "levels": '<div id="pl-levels"></div>', "positions": '<div id="pl-positions"></div>',
         "confs": '<div id="pl-confs"></div>', "rooms": '<div id="pl-rooms"></div>'}
POS = ["QB", "RB", "WR", "TE"]
WORK = {"QB": "dropbacks", "RB": "carries", "WR": "wide receiver targets", "TE": "tight end targets"}
POWER = {"ACC", "Big Ten", "Big 12", "SEC"}
POWER_TEAMS = {"Notre Dame"}
LEVEL = {"Power": "Power-conference programs", "G5": "Group of Five programs"}
LOST_QB = 0.5
HALF = 0.5              # "at least half" of a position's work, the quarterback rule applied to every position
MIN_CONF = 4            # a conference with fewer programs has no row in the table (two independents are not a conference)
NAME = {"QB": "quarterback", "RB": "running back", "WR": "wide receiver", "TE": "tight end"}


def level(team: str, conf: str) -> str:
    return "Power" if conf in POWER or team in POWER_TEAMS else "G5"


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def document(data: Path) -> dict | None:
    idx = data / "portal" / "index.json"
    if not idx.exists():
        return None
    open_ = [w["window"] for w in json.loads(idx.read_text(encoding="utf-8"))["windows"] if w.get("players")]
    if not open_:
        return None
    w = max(open_)
    f = data / "portal" / f"programs_{w}.json"
    if not f.exists():
        return None
    P = json.loads(f.read_text(encoding="utf-8"))
    teams = {t["id"]: t for t in json.loads((data / "teams.json").read_text(encoding="utf-8"))}
    rows = []
    for p in sorted(P["programs"], key=lambda p: p["team"]):
        if p["team"] not in teams:
            continue
        op = p.get("open_portal") or {}
        rows.append({"team": p["team"], "slug": teams[p["team"]]["slug"], "conf": p["conf"], "level": level(p["team"], p["conf"]),
                     **{k: round(float(op.get(k) or 0), 3) for k in POS}})
    if not rows:
        return None
    levels = {}
    for lv in LEVEL:
        g = [r for r in rows if r["level"] == lv]
        if g:
            levels[lv] = {"n": len(g), "any": sum(1 for r in g if any(r[k] > 0 for k in POS)),
                          "qb_lost": sum(1 for r in g if r["QB"] >= LOST_QB),
                          "mean": {k: round(sum(r[k] for r in g) / len(g), 3) for k in POS}}
    board = data / "portal" / f"board_{w}.json"
    as_of = json.loads(board.read_text(encoding="utf-8"))["as_of"] if board.exists() else None
    positions = {}
    for k in POS:
        some = [r[k] for r in rows if r[k] > 0]
        positions[k] = {"any": len(some), "half": sum(1 for x in some if x >= HALF),
                        "median": round(statistics.median(some), 3) if some else None}
    confs = []
    for c in sorted({r["conf"] for r in rows}):
        g = [r for r in rows if r["conf"] == c]
        if len(g) >= MIN_CONF:
            mean = {k: round(sum(r[k] for r in g) / len(g), 3) for k in POS}
            confs.append({"conf": c, "level": g[0]["level"], "n": len(g), "mean": mean, "all": round(sum(mean.values()) / len(POS), 4),
                          "qb_lost": sum(1 for r in g if r["QB"] >= LOST_QB)})
    confs.sort(key=lambda c: (-c["all"], c["conf"]))
    return {"window": w, "as_of": as_of, "lost_qb": LOST_QB, "half": HALF, "programs": rows, "levels": levels,
            "positions": positions, "conferences": confs}


def finding(doc: dict) -> str:
    rows, L = doc["programs"], doc["levels"]
    n, hit = len(rows), sum(1 for r in rows if any(r[k] > 0 for k in POS))
    qb = sum(1 for r in rows if r["QB"] >= doc["lost_qb"])
    when = f"As of {long_day(doc['as_of'])}" if doc.get("as_of") else "So far"
    s = (f"{when}, {hit} of {n} FBS programs have lost part of last season's offense to the {doc['window']} transfer portal, "
         f"and {qb} have lost quarterbacks who took at least half of their dropbacks.")
    if "Power" in L and "G5" in L:
        p, g = L["Power"], L["G5"]
        more = sum(g["mean"][k] > p["mean"][k] for k in POS)
        if more == len(POS):
            s += (f" On average, Group of Five programs have lost more at every position: {g['qb_lost']} of {g['n']} have lost their quarterback, "
                  f"against {p['qb_lost']} of {p['n']} Power-conference programs.")
        elif more == 0:
            s += (f" On average, Power-conference programs have lost more at every position: {p['qb_lost']} of {p['n']} have lost their quarterback, "
                  f"against {g['qb_lost']} of {g['n']} Group of Five programs.")
        else:
            s += (f" {g['qb_lost']} of {g['n']} Group of Five programs have lost their quarterback, against {p['qb_lost']} of "
                  f"{p['n']} Power-conference programs.")
    return f"<p>{e(s)}</p>"


def levels_html(doc: dict) -> str:
    L = doc["levels"]
    out = []
    for lv, name in LEVEL.items():
        if lv in L:
            m = L[lv]["mean"]
            out.append(f"<li><strong>{e(name)}</strong> ({L[lv]['n']}): on average, players with a portal entry had "
                       + ", ".join(f"{pct(m[k])} of last season's {WORK[k]}" for k in POS[:-1]) + f" and {pct(m['TE'])} of its {WORK['TE']}.</li>")
    top = max(doc["programs"], key=lambda r: (r["QB"] + r["RB"] + r["WR"] + r["TE"], r["team"]))
    lead = (f'<p><a href="/cfb/portal/{e(top["slug"])}/">{e(top["team"])}</a> has lost the most across the four positions so far: '
            + ", ".join(f"{pct(top[k])} of its {WORK[k]}" for k in POS[:-1]) + f" and {pct(top['TE'])} of its {WORK['TE']}.</p>")
    return lead + '<ul class="team-index">' + "".join(out) + "</ul>"


def have(n: int) -> str:
    return f"{n} program has" if n == 1 else f"{n} programs have"


def positions_html(doc: dict) -> str:
    """How many programs have lost any, and at least half, of each position's work. The sentence that calls quarterback
    the largest is written only when more programs have lost half at quarterback than at each other position."""
    P = doc["positions"]
    half = {k: P[k]["half"] for k in POS}
    rest = (f"{half['RB']} that have lost half of their {WORK['RB']}, {half['WR']} half of their {WORK['WR']} and "
            f"{half['TE']} half of their {WORK['TE']}")
    if all(half["QB"] > half[k] for k in POS[1:]):
        s = (f"A loss at quarterback is the largest kind. {have(half['QB'])} lost at least half of last season's "
             f"{WORK['QB']}, against {rest}.")
    else:
        s = f"{have(half['QB'])} lost at least half of last season's {WORK['QB']}, {rest}."
    items = "".join(
        f"<li><strong>{e(POS_PLURAL[k])}:</strong> {have(P[k]['any'])} lost some of their {WORK[k]}"
        + (f"; half of those have lost {pct(P[k]['median'])} or more.</li>" if P[k]["any"] else ".</li>") for k in POS)
    return f'<p>{e(s)}</p><ul class="team-index">{items}</ul>'


POS_PLURAL = {"QB": "Quarterbacks", "RB": "Running backs", "WR": "Wide receivers", "TE": "Tight ends"}


def confs_html(doc: dict) -> str:
    """A table of each conference's averages, most lost first, with a sentence naming the two ends when they differ."""
    C = doc["conferences"]
    if not C:
        return ""
    lead = ""
    if len(C) >= 2 and C[0]["all"] > C[-1]["all"]:
        a, b = C[0], C[-1]
        lead = (f"<p>{e(a['conf'])} programs have lost the most on average across the four positions, and {e(b['conf'])} programs the "
                f"least: {a['qb_lost']} of {a['n']} {e(a['conf'])} programs have lost their quarterback, against {b['qb_lost']} of "
                f"{b['n']} {e(b['conf'])} programs.</p>")
    head = "".join(f'<th title="{e(POS_PLURAL[k])}">{k}</th>' for k in POS)
    body = "".join(
        f"<tr><td class=l>{e(c['conf'])}</td><td>{c['n']}</td>" + "".join(f"<td>{pct(c['mean'][k])}</td>" for k in POS)
        + f"<td>{c['qb_lost']}</td></tr>" for c in C)
    return (lead + '<div class="s-table-wrap"><table class="s-table static" id="pl-conf-table"><thead><tr><th class=l>Conference</th>'
            f"<th>Teams</th>{head}<th>QB lost</th></tr></thead><tbody>{body}</tbody></table></div>"
            '<p class="caption">Each cell is the average, over a conference\'s programs, of the share of last season\'s work held by '
            "players now in the portal: dropbacks for quarterbacks, carries for running backs, targets for wide receivers and tight "
            f"ends. QB lost is the number of its programs that have lost their quarterback. Conferences with fewer than {MIN_CONF} "
            "programs are not shown. Most lost first.</p>")


def rooms_html(doc: dict) -> str:
    """Programs that have lost at least half at two or more positions, by name, and the count that have lost nothing."""
    rows, h = doc["programs"], doc["half"]
    multi = sorted((r for r in rows if sum(r[k] >= h for k in POS) >= 2), key=lambda r: (-sum(r[k] for k in POS), r["team"]))
    none = sum(1 for r in rows if not any(r[k] > 0 for k in POS))
    if multi:
        names = "; ".join(
            f'<a href="/cfb/portal/{e(r["slug"])}/">{e(r["team"])}</a> (' + ", ".join(f"{pct(r[k])} of its {WORK[k]}" for k in POS if r[k] >= h) + ")"
            for r in multi)
        s = (f"<p>{have(len(multi))} lost at least half of last season's work at two or more of the four "
             f"positions: {names}.</p>")
    else:
        s = "<p>No program has lost at least half of last season's work at two or more of the four positions.</p>"
    return s + (f"<p>{none} of {len(rows)} programs have lost nothing at these four positions so far.</p>")


def fill(page: str, doc: dict | None) -> str:
    """The article with its slots written in; without a window's data, a sentence saying so."""
    if doc is None:
        none = "<p>No program has a player in the transfer portal for the coming window yet.</p>"
        page = page.replace(SLOTS["finding"], none, 1)
        for k in SLOTS:
            page = page.replace(SLOTS[k], "", 1)
        return page
    for k in SLOTS:
        if SLOTS[k] not in page:
            raise SystemExit(f"cfb_losses: the article has no {k} slot")
    written = {"finding": finding, "levels": levels_html, "positions": positions_html, "confs": confs_html, "rooms": rooms_html}
    for k, make in written.items():
        page = page.replace(SLOTS[k], f'<div id="pl-{k}">{make(doc)}</div>', 1)
    return page
