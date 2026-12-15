"""NFL draft picks by program (CFB-DRAFT): /cfb/draft/, and the draft section of every football team page.

Reads site/data/cfb/draft.json (cfb/draft/export.py: counts by program, and its first-round picks by name) and teams.json. Called by
player_pages.py after render:

    build(data)    -> [{path, title, h1, desc, body, og}]     the one page, /cfb/draft/
    sections(data) -> {team page slug: html}                  put in the slot site/cfb/teams/_team.qmd leaves (SLOT)

Sentences are written by rule from the file. Standard library only (Quarto post-render).
"""
from __future__ import annotations

import json
from pathlib import Path

from cfb_players import _table, e, ordinal

PATH = "cfb/draft"
SLOT = '<div id="team-draft"></div>'            # in site/cfb/teams/_team.qmd
GROUP_NAME = {"QB": "quarterbacks", "RB": "running backs", "WR": "wide receivers", "TE": "tight ends", "OL": "offensive linemen",
              "DL": "defensive linemen and edge rushers", "LB": "linebackers", "DB": "defensive backs", "ST": "kickers, punters and snappers"}
LEADERS = 5               # programs named for each position group on the draft page
RECENT = 5                # drafts given by year on a team page; the rest are in the total
CREDIT = 'Data provided by <a href="https://collegefootballdata.com">CollegeFootballData.com</a>.'
GROUPING = ("A position is the one the pick was listed at when drafted: tackles, guards and centers are offensive linemen; defensive tackles, "
            "ends and edge rushers are one group; fullbacks count with running backs.")


def load(data: Path) -> tuple[dict | None, dict[str, dict]]:
    """(the draft file or None, {team id: its teams.json row})."""
    f = data / "draft.json"
    if not f.exists():
        return None, {}
    return json.loads(f.read_text(encoding="utf-8")), {t["id"]: t for t in json.loads((data / "teams.json").read_text(encoding="utf-8"))}


def plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def team_link(team: str, teams: dict) -> str:
    return f'<a href="/cfb/teams/{teams[team]["slug"]}/">{e(teams[team]["name"])}</a>'


def most_group(doc: dict, r: dict) -> tuple[str, int]:
    """The position group with the most of a program's picks (the earlier group in the file's order on a tie)."""
    k = max(range(len(doc["groups"])), key=lambda i: (r["by_group"][i], -i))
    return doc["groups"][k], r["by_group"][k]


def team_sentence(doc: dict, r: dict, name: str, n: int) -> str:
    span = f"the NFL drafts of {doc['first']} to {doc['last']}"
    if not r["total"]:
        return f"No {name} player was picked in {span}."
    tied = sum(1 for x in doc["programs"] if x["rank"] == r["rank"]) > 1
    g, k = most_group(doc, r)
    alone = sorted(r["by_group"])[-2] < k                # a largest group only if no other group has as many
    first, last = r["first_round"], r["by_year"][-1]
    return (f"{name} had {plural(r['total'], 'player')} picked in {span}, {'tied for ' if tied else ''}{ordinal(r['rank'])} of the {n} programs "
            f"with a page here: {'none' if not first else first} in the first round. "
            + (f"Its largest group was {GROUP_NAME[g]} ({k}). " if alone and k > 1 else "")
            + f"In the {doc['last']} draft it had {'no picks' if not last else plural(last, 'pick')}.")


def section(doc: dict, r: dict, name: str, n: int) -> str:
    """A team page's draft section: the sentence, picks by position group, and the last few drafts by year."""
    out = [f'<div class="explorer" id="team-draft"><h3>NFL draft picks, {doc["first"]} to {doc["last"]}</h3>', f"<p>{e(team_sentence(doc, r, name, n))}</p>"]
    if r["total"]:
        years = doc["years"][-RECENT:]
        out.append(_table(["By position", *doc["groups"], "Total"], [["Picks", *(str(x) for x in r["by_group"]), str(r["total"])]], left=1))
        out.append(_table(["By draft", *(str(y) for y in years)], [["Picks", *(str(x) for x in r["by_year"][-RECENT:])]], left=1))
    if r.get("first_picks"):
        out.append("<h4>First-round picks</h4>" + _table(["Draft", "Pick", "Player", "Position"],
                                                         [[str(y), str(k), e(name), e(g)] for y, k, name, g in r["first_picks"]], left=1))
    out.append(f'<p class="caption">Counts of players picked from this program, by the college the draft lists. {GROUPING} '
               f'<a href="/{PATH}/">Every program\'s draft picks</a>. {CREDIT}</p></div>')
    return "".join(out)


def sections(data: Path) -> dict[str, str]:
    doc, teams = load(data)
    if not doc:
        return {}
    n = len(doc["programs"])
    return {teams[r["team"]]["slug"]: section(doc, r, teams[r["team"]]["name"], n) for r in doc["programs"] if r["team"] in teams}


def build(data: Path) -> list[dict]:
    doc, teams = load(data)
    if not doc:
        return []
    rows, n, span = doc["programs"], len(doc["programs"]), f"{doc['first']} to {doc['last']}"
    top, firsts = rows[0], max(rows, key=lambda r: (r["first_round"], r["total"]))
    with_pick = sum(1 for r in rows if r["total"])
    summary = (f"{team_link(top['team'], teams)} had the most players picked in the NFL drafts of {span}: {top['total']}, "
               f"{top['first_round']} of them in the first round. "
               + (f"{team_link(firsts['team'], teams)} had the most first-round picks ({firsts['first_round']}). " if firsts is not top else "")
               + f"Of the {doc['picks']:,} picks in those {len(doc['years'])} drafts, {doc['picks'] - doc['elsewhere']:,} came from the {n} programs with a "
               f"page here, and {with_pick} of those programs had at least one.")
    head = ["", "Program", "Picks", "Round 1", "Rounds 1–3", *doc["groups"], str(doc["last"])]
    table = [[str(r["rank"]), team_link(r["team"], teams), str(r["total"]), str(r["first_round"]), str(sum(r["by_round"][:3])),
              *(str(x) for x in r["by_group"]), str(r["by_year"][-1])] for r in rows]
    lead = []
    for i, g in enumerate(doc["groups"]):
        best = sorted(rows, key=lambda r: (-r["by_group"][i], r["rank"], r["team"]))[:LEADERS]
        lead.append([e(GROUP_NAME[g][0].upper() + GROUP_NAME[g][1:]), ", ".join(f"{team_link(r['team'], teams)} {r['by_group'][i]}" for r in best if r["by_group"][i])])
    body = (f'<p class="page-summary">{summary}</p>'
            '<p class="note"><a href="/cfb/tools/team-ratings.html">Team ratings</a> · <a href="/cfb/players/">Transfer portal</a> · '
            '<a href="/cfb/">College football</a></p>'
            '<h2 id="positions">Most picks by position</h2>' + _table(["Position", f"Most picks, {span}"], lead)
            + '<h2 id="programs">Every program</h2>' + _table(head, table)
            + f'<p class="note">Players picked in the NFL drafts of {span}, counted for the college the draft lists (a transfer counts for his last '
            f"school). {doc['elsewhere']} picks came from elsewhere: smaller colleges, and players from outside college football. Programs level on picks share a rank and are listed by "
            f"first-round picks. {GROUPING} The last column is the {doc['last']} draft alone. {CREDIT}</p>")
    return [{"path": PATH, "title": f"NFL draft picks by college, {span}", "h1": "NFL draft picks by college",
             "desc": f"How many players each FBS program had picked in the NFL drafts of {span}: totals, first-round picks and picks by position, "
                     "with the leaders.",
             "body": body,
             "og": {"title": "NFL draft picks by college", "kicker": f"College football · {span}", "sub": "Every FBS program's picks, by round and position.",
                    "stats": [(top["team"], str(top["total"])), ("Drafts", str(len(doc["years"])))]}}]
