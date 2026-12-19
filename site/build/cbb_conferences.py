"""Static college basketball conference pages (CBB-CONF; PLAN-seo S2). Called by player_pages.py, which owns the shell.

- /cbb/conferences/<slug>/: one page per Division I conference: its standings (record against conference members and
  overall), each team's ratings with Division I ranks, and where the conference stands among conferences.
- /cbb/conferences/: every conference by its teams' average net rating.

Reads site/data/cbb (ratings.json, team_games.json, meta.json; written by cbb/export_site_data.py): nothing new is
exported for these pages. A conference record counts the final games the source marks as conference games (two
members can meet in a game that does not count, as Kansas and Houston did in November 2026); a conference's own
tiebreakers are not applied and the page says so. The source marks conference tournament games the same way.
Summaries are built by rule. Standard library only (Quarto post-render).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import cbb_leaders as cl
import cbb_races as cr
import cbb_teams as ct
from cbb_teams import TITLE_BUDGET, e, long_day, ordinal, sgn

PREFIX = "cbb/conferences/"
# The source's name for a conference -> (the name people search for, its full name where that differs). A conference
# not listed here keeps the source's name, so a new one gets a page without a change here. A page's address comes from
# the first name and never changes once published.
NAMES = {
    "A-10": ("Atlantic 10", None), "ACC": ("ACC", "Atlantic Coast Conference"), "ASUN": ("ASUN", "Atlantic Sun Conference"),
    "Am. East": ("America East", None), "American": ("American", "American Conference"), "CAA": ("CAA", "Coastal Athletic Association"),
    "CUSA": ("Conference USA", None), "Horizon": ("Horizon League", None), "Ivy": ("Ivy League", None), "MAC": ("MAC", "Mid-American Conference"),
    "MEAC": ("MEAC", "Mid-Eastern Athletic Conference"), "MVC": ("Missouri Valley", "Missouri Valley Conference"),
    "Metro": ("MAAC", "Metro Atlantic Athletic Conference"), "NEC": ("NEC", "Northeast Conference"), "OVC": ("Ohio Valley", "Ohio Valley Conference"),
    "Patriot": ("Patriot League", None), "SEC": ("SEC", "Southeastern Conference"), "SWAC": ("SWAC", "Southwestern Athletic Conference"),
    "SoCon": ("SoCon", "Southern Conference"), "Summit": ("Summit League", None), "UAC": ("UAC", "United Athletic Conference"),
    "WCC": ("WCC", "West Coast Conference"),
}


def name(conf: str) -> str:
    return NAMES.get(conf, (conf, None))[0]


def slug(conf: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name(conf).lower()).strip("-")


def path(conf: str) -> str:
    return PREFIX + slug(conf)


def link(conf: str, text: str | None = None) -> str:
    return f'<a href="/{path(conf)}/">{e(text or name(conf))}</a>'


def conference_records(teams: list[dict], games: dict) -> dict[int, tuple[int, int]]:
    """{team id: (wins, losses)} in final conference games: against a member of the team's own conference, and marked a
    conference game by the source (a row written before the export carried the mark counts on membership alone)."""
    conf = {t["id"]: t["conf"] for t in teams}
    out = {}
    for t in teams:
        mine = [g for g in games.get(str(t["id"]), []) if g[4] == "final" and g[1] is not None and conf.get(g[1]) == t["conf"]
                and (len(g) < 8 or g[7])]
        out[t["id"]] = (sum(g[5] > g[6] for g in mine), sum(g[5] < g[6] for g in mine))
    return out


def standings(members: list[dict], rec: dict) -> list[dict]:
    """A conference's teams in standings order: wins minus losses against members, then wins, then net-rating rank."""
    return sorted(members, key=lambda t: (-(rec[t["id"]][0] - rec[t["id"]][1]), -rec[t["id"]][0], t["rank"]))


def conferences(teams: list[dict]) -> list[dict]:
    """Every conference with its teams' average net rating, best first: {conf, teams, avg, rank, top}."""
    by: dict[str, list[dict]] = {}
    for t in teams:
        by.setdefault(t["conf"], []).append(t)
    rows = [{"conf": c, "teams": sorted(ts, key=lambda t: t["rank"]), "avg": sum(t["net"] for t in ts) / len(ts)} for c, ts in by.items()]
    rows.sort(key=lambda r: (-r["avg"], r["conf"]))
    for i, r in enumerate(rows):
        r["rank"], r["top"] = i + 1, r["teams"][0]
    return rows


def _names(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def lead_sentence(order: list[dict], rec: dict, short: str) -> str:
    """Who leads conference play, or that it has not started."""
    if not any(sum(rec[t["id"]]) for t in order):
        return f"No {short} team has played a conference game yet, so the table below is in order of Sparvi Rating."
    first = rec[order[0]["id"]]
    tied = [t for t in order if rec[t["id"]] == first]
    who = _names([t["team"] for t in tied]) if len(tied) <= 3 else f"{len(tied)} teams"
    return f"In conference play, {who} {'leads' if len(tied) == 1 else 'lead'} at {first[0]}–{first[1]}."


def summary(c: dict, n: int, n_conf: int, label: str) -> str:
    short, top, k = name(c["conf"]), c["top"], len(c["teams"])
    inside = sum(1 for t in c["teams"] if t["rank"] <= 100)
    return (f"{top['team']} has the best Sparvi Rating in the {short} in {label}: {sgn(top['net'])} points per 100 possessions against an "
            f"average team, {ordinal(top['rank'])} of {n} in Division I. The conference's {k} teams average {sgn(round(c['avg'], 1))}, "
            f"{ordinal(c['rank'])} of {n_conf} conferences, and {inside} of them {'is' if inside == 1 else 'are'} in the top 100.")


def titles(c: dict, label: str, n_conf: int) -> tuple[str, str]:
    short, top = name(c["conf"]), c["top"]
    opts = [f"{short} basketball standings and ratings, {label}", f"{short} basketball standings, {label}", f"{short} basketball {label}", short]
    title = next(x for x in opts if len(x) <= TITLE_BUDGET)
    lead = f"{short} men's basketball standings for {label}"
    descs = [lead + tail for tail in (
        f": conference and overall records with the Sparvi Rating, offense and defense. {top['team']} rates best ({sgn(top['net'])}).",
        f": conference and overall records and the Sparvi Rating. {top['team']} rates best ({sgn(top['net'])}).",
        f": records and ratings for all {len(c['teams'])} teams. {top['team']} rates best ({sgn(top['net'])}).",
        f": records and ratings for all {len(c['teams'])} teams, and where the conference ranks among the {n_conf} in Division I.")]
    return title, next((x for x in descs if 120 <= len(x) <= 155), descs[-1])


def body(c: dict, rec: dict, every: list[dict], n: int, label: str, through: str, ap_date: str | None, leaders: str = "",
         race: str = "") -> str:
    short, full = name(c["conf"]), NAMES.get(c["conf"], (None, None))[1]
    order = standings(c["teams"], rec)
    rows = [[str(i + 1), f'<a href="/{ct.path(t["slug"])}/">{e(t["team"])}</a>', f"{rec[t['id']][0]}–{rec[t['id']][1]}", f"{t['w']}–{t['l']}",
             sgn(t["net"]), f"{t['rank']}", sgn(t["off"]), sgn(t["def"]), f"{t['tempo']:.1f}", "" if t.get("ap") is None else str(t["ap"])]
            for i, t in enumerate(order)]
    head = ["", "Team", "Conf", "Overall", "Sparvi Rating", "Rank", "Offense", "Defense", "Tempo", "AP"]
    if ap_date is None:
        head, rows = head[:-1], [r[:-1] for r in rows]
    best_off, best_def = min(c["teams"], key=lambda t: t["off_rank"]), min(c["teams"], key=lambda t: t["def_rank"])
    out = [f'<p class="kicker">{e(label)}{" · " + e(full) if full else ""}</p>',
           f'<p class="page-summary">{e(summary(c, n, len(every), label))} {e(lead_sentence(order, rec, short))}</p>',
           '<p class="note"><a href="/cbb/conferences/">All conferences</a> · <a href="/cbb/tools/team-ratings.html">All team ratings</a> · '
           '<a href="/cbb/teams/">All teams</a> · <a href="/cbb/tools/matchup.html">Match two teams up</a></p>',
           '<h2 id="standings">Standings and ratings</h2>',
           ct._table(head, rows),
           f'<p class="note">Through the games of {e(long_day(through))}. In order of conference record (wins minus losses, then wins), then net '
           f"rating. Conf is a team's record in {e(short)} conference games (a game between two members that does not count in the standings is "
           "left out); the conference's own tiebreakers are not applied. "
           f"Rank is the team's place among all {n} Division I teams by Sparvi Rating. The Sparvi Rating (offense plus defense), offense and "
           "defense are points per 100 possessions "
           "better than an average team; tempo is possessions per 40 minutes."
           + (f" AP is the Associated Press Top 25 of {e(long_day(ap_date))}, shown for comparison." if ap_date else "") + "</p>",
           *([race] if race else []),            # the regular-season title race (CBB-CONF-RACE)
           '<h2 id="best">Best offense and defense</h2>',
           f'<p><a href="/{ct.path(best_off["slug"])}/">{e(best_off["team"])}</a> has the conference\'s best offense ({sgn(best_off["off"])}, '
           f'{ordinal(best_off["off_rank"])} in Division I) and <a href="/{ct.path(best_def["slug"])}/">{e(best_def["team"])}</a> its best defense '
           f'({sgn(best_def["def"])}, {ordinal(best_def["def_rank"])}).</p>',
           *([leaders] if leaders else []),      # its top three in points, rebounds and assists (CBB-LEADERS)
           '<h2 id="among">Among conferences</h2>',
           f"<p>By its teams' average Sparvi Rating the {e(short)} is {ordinal(c['rank'])} of {len(every)} conferences.</p>",
           '<ul class="team-index">' + "".join(
               f'<li>{link(x["conf"]) if x["conf"] != c["conf"] else "<strong>" + e(short) + "</strong>"} '
               f'<span class="muted">{ordinal(x["rank"])} · average {sgn(round(x["avg"], 1))}</span></li>' for x in every) + "</ul>",
           '<p class="note">Ratings are refit each morning; <a href="/cbb/tools/team-ratings.html#method">how the ratings work</a>. '
           'Data provided by <a href="https://collegebasketballdata.com">CollegeBasketballData.com</a>.</p>']
    return "\n".join(out)


def build(data: Path) -> list[dict]:
    """Every conference page as {path, title, h1, desc, body, og}, then the index (path 'cbb/conferences')."""
    ratings = json.loads((data / "ratings.json").read_text(encoding="utf-8"))
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    games = json.loads((data / "team_games.json").read_text(encoding="utf-8"))["teams"]
    teams = ratings["teams"]
    n, label, through, ap_date = len(teams), meta["season_label"], ratings["through"], ratings.get("ap_date")
    rec, every = conference_records(teams, games), conferences(teams)
    if len({slug(c["conf"]) for c in every}) != len(every) or not all(slug(c["conf"]) for c in every):
        raise ValueError("cbb conferences: two conferences would share a page address, or one has none")
    pages = []
    players, _, urls = cl.load(data)
    races = cr.load(data)
    for c in every:
        short = name(c["conf"])
        title, desc = titles(c, label, len(every))
        pages.append({"path": path(c["conf"]), "title": title, "h1": f"{short} basketball standings", "desc": desc,
                      "body": body(c, rec, every, n, label, through, ap_date, cl.conference_section(c["teams"], players, urls, short),
                                   cr.conference_section(c["conf"], c["teams"], rec, races, short, data, ct._table)),
                      "og": {"title": f"{short} basketball", "kicker": f"College basketball · {label}", "sub": f"{len(c['teams'])} teams · standings and ratings",
                             "stats": [("Average rating", sgn(round(c["avg"], 1))), ("Rank", f"{c['rank']} of {len(every)}")]}})
    rows = [[str(c["rank"]), link(c["conf"]), str(len(c["teams"])), sgn(round(c["avg"], 1)),
             f'<a href="/{ct.path(c["top"]["slug"])}/">{e(c["top"]["team"])}</a>', sgn(c["top"]["net"]), str(sum(1 for t in c["teams"] if t["rank"] <= 100))]
            for c in every]
    best = every[0]
    pages.append({"path": PREFIX.rstrip("/"), "title": f"College basketball conference rankings, {label}", "h1": "College basketball conferences",
                  "desc": f"All {len(every)} Division I men's basketball conferences in {label}, ranked by their teams' average Sparvi Rating, "
                          "with standings and ratings for each.",
                  "og": {"title": "College basketball conferences", "kicker": f"College basketball · {label}",
                         "sub": f"All {len(every)} conferences by average Sparvi Rating."},
                  "body": f'<p class="page-summary">The {e(name(best["conf"]))} is the strongest of the {len(every)} Division I conferences in {e(label)} '
                          f'by its teams\' average Sparvi Rating ({sgn(round(best["avg"], 1))} points per 100 possessions against an average team), through '
                          f'the games of {e(long_day(through))}. Each conference has a page with its standings and every team\'s ratings.</p>'
                          '<p class="note"><a href="/cbb/tools/team-ratings.html">All team ratings</a> · <a href="/cbb/teams/">All teams</a> · '
                          '<a href="/cbb/tools/matchup.html">Match two teams up</a></p>'
                          + ct._table(["", "Conference", "Teams", "Average Sparvi Rating", "Best team", "Its rating", "In the top 100"], rows)
                          + '<p class="note">An average weighs every member equally, so one strong team does not carry a conference. '
                          'Data provided by <a href="https://collegebasketballdata.com">CollegeBasketballData.com</a>.</p>'})
    return pages
