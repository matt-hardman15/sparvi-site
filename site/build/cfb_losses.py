"""What each FBS program has lost to the transfer portal so far (PORTAL-WINDOW-ARTICLE): the numbers behind the article
at /cfb/transfer-portal-losses/, rebuilt from the committed portal files on every deploy, so the article moves with the
daily portal job.

Reads the newest window's programs_<window>.json (each program's `open_portal`: the share of last season's quarterback
dropbacks, running back carries, wide receiver targets and tight end targets held by its players with a filed portal
entry; a player who has only said he will transfer is not counted) and teams.json. Called by player_pages.py after render:

    document(data) -> dict | None     what docs/data/cfb/portal/losses.json holds (the article's explorer reads it)
    fill(page, doc) -> str            the article's page with its finding and level paragraph written in

Power: the ACC, Big Ten, Big 12 and SEC, and Notre Dame (cfb/fit/labels.py's rule); every other FBS program is Group
of Five. A program "lost its quarterback" when players in the portal had at least half of last season's dropbacks.
Sentences are written by rule from the file. Standard library only (Quarto post-render).
"""
from __future__ import annotations

import json
from pathlib import Path

from cfb_players import e, long_day

PATH = "cfb/transfer-portal-losses"
DATA_PATH = "data/cfb/portal/losses.json"
SLOTS = {"finding": '<div id="pl-finding"></div>', "levels": '<div id="pl-levels"></div>'}
POS = ["QB", "RB", "WR", "TE"]
WORK = {"QB": "dropbacks", "RB": "carries", "WR": "wide receiver targets", "TE": "tight end targets"}
POWER = {"ACC", "Big Ten", "Big 12", "SEC"}
POWER_TEAMS = {"Notre Dame"}
LEVEL = {"Power": "Power-conference programs", "G5": "Group of Five programs"}
LOST_QB = 0.5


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
    return {"window": w, "as_of": as_of, "lost_qb": LOST_QB, "programs": rows, "levels": levels}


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


def fill(page: str, doc: dict | None) -> str:
    """The article with its slots written in; without a window's data, a sentence saying so."""
    if doc is None:
        none = "<p>No program has a player in the transfer portal for the coming window yet.</p>"
        return page.replace(SLOTS["finding"], none, 1).replace(SLOTS["levels"], "", 1)
    for k in SLOTS:
        if SLOTS[k] not in page:
            raise SystemExit(f"cfb_losses: the article has no {k} slot")
    return (page.replace(SLOTS["finding"], f'<div id="pl-finding">{finding(doc)}</div>', 1)
                .replace(SLOTS["levels"], f'<div id="pl-levels">{levels_html(doc)}</div>', 1))
