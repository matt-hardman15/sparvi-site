"""Static college basketball player pages (CBB-PLAYERS; PLAN-seo S2). Called by player_pages.py, which owns the shell.

/cbb/players/<name>-<id>/: one page for every player in the address registry (site/data/cbb/player_urls.json, written by
the export: a player enters it at 100 minutes in a season and never leaves). A page has his line this season, every
earlier season on file (site/data/cbb/archive/players_<season>.json, cbb/player_archive.py), his shooting, and his
team with the teammates who have pages. Season totals and per-game figures only; no game's line.

    build(data) -> (pages [{path, title, h1, desc, body, ld, og}], {an earlier path: the path it redirects to})

Sentences are written by rule. Standard library only (Quarto post-render).
"""
from __future__ import annotations

import json
from pathlib import Path

import cbb_teams as ct
import jsonld
from cbb_teams import F, TITLE_BUDGET, e, long_day, ordinal, per_game, shot_pct

PREFIX = ct.PLAYER_PREFIX
POSITION = {"G": "guard", "PG": "guard", "SG": "guard", "F": "forward", "SF": "forward", "PF": "forward", "C": "center"}
DESC_MIN, DESC_MAX = 120, 155
OG = {"shared": "cbb-player", "title": "College basketball player", "kicker": "College basketball", "sub": "Season-by-season lines for Division I players."}
CREDIT = 'Data provided by <a href="https://collegebasketballdata.com">CollegeBasketballData.com</a>.'


def load(data: Path) -> tuple[dict, dict, list[dict]]:
    """(the registry {id: [paths]}, this season's team_players document or {}, the archive's documents, oldest first)."""
    def read(f: Path):
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    return (read(data / "player_urls.json"), read(data / "team_players.json"),
            [json.loads(f.read_text(encoding="utf-8")) for f in sorted((data / "archive").glob("players_*.json"))])


def label(season: int) -> str:
    return f"{season - 1}–{str(season)[2:]}"


def lines(pid: int, current: dict, archive: list[dict], team_names: dict) -> list[dict]:
    """A player's seasons, oldest first: {season, label, team (id), team_name, row, current}. Two teams in one season
    are two lines."""
    out = []
    for doc in archive:
        for tid, ps in doc["teams"].items():
            out += [{"season": doc["season"], "label": doc["label"], "team": int(tid), "team_name": doc["names"][tid], "row": p, "current": False}
                    for p in ps if p[F["id"]] == pid]
    if current:
        for tid, ps in current["teams"].items():
            out += [{"season": current["season"], "label": label(current["season"]), "team": int(tid),
                     "team_name": team_names.get(int(tid), tid), "row": p, "current": True} for p in ps if p[F["id"]] == pid]
    return sorted(out, key=lambda x: (x["season"], -x["row"][F["min"]]))


def position(p: list) -> str:
    return POSITION.get(p[F["pos"]] or "", "player")


def averages(p: list) -> str:
    return f"{per_game(p, 'pts')} points, {per_game(p, 'reb')} rebounds and {per_game(p, 'ast')} assists"


def summary(name: str, mine: list[dict], lead: list[str]) -> str:
    """What the page says first: his line in his latest season, what he leads his team in, and how far back the page goes."""
    last = mine[-1]
    p, now = last["row"], last["current"]
    s = (f"{name} {'averages' if now else 'averaged'} {averages(p)} in {per_game(p, 'min')} minutes a game for {last['team_name']} in "
         f"{last['label']}, over {p[F['g']]} {'game' if p[F['g']] == 1 else 'games'} ({p[F['gs']]} {'start' if p[F['gs']] == 1 else 'starts'}).")
    if lead:
        s += f" He leads the team in {ct.conf_join(lead) if hasattr(ct, 'conf_join') else _join(lead)} a game."
    seasons = sorted({x["season"] for x in mine})
    schools = list(dict.fromkeys(x["team_name"] for x in mine))
    if len(seasons) > 1:
        s += (f" This page has his {len(seasons)} seasons since {mine[0]['label']}"
              + (f", at {_join(schools)}." if len(schools) > 1 else f", all at {schools[0]}."))
    return s


def _join(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def titles(name: str, mine: list[dict]) -> tuple[list[str], str]:
    """(titles to try, most wanted first; the description)."""
    last = mine[-1]
    team, lab, p = last["team_name"], last["label"], last["row"]
    opts = [x for x in (f"{name} stats, {lab}: {team} basketball", f"{name} stats: {team} basketball", f"{name} stats, {team}, {lab}",
                        f"{name} stats, {team}", f"{name} basketball stats, {lab}", f"{name} basketball stats", name) if len(x) <= TITLE_BUDGET] or [name[:TITLE_BUDGET]]
    lead = f"{name}, {team} {position(p)}: {averages(p)} in {per_game(p, 'min')} minutes a game over {p[F['g']]} games in {lab}."
    descs = [lead + tail for tail in (" Every season's line, with shooting percentages.", " Every season's line and shooting.", " Season by season.", "")]
    descs += [f"{name} ({team}) college basketball stats for {lab}: {averages(p)} a game. Season-by-season lines and shooting.",
              f"{name}: college basketball stats by season, with points, rebounds, assists, minutes and shooting percentages through {lab}."]
    desc = next((x for x in descs if DESC_MIN <= len(x) <= DESC_MAX), None)
    if desc is None:                                   # a very long name: the plainest sentence, cut to fit at a word
        desc = descs[-1] if len(descs[-1]) >= DESC_MIN else descs[-1] + " Updated each morning in season."
        desc = desc if len(desc) <= DESC_MAX else desc[:DESC_MAX].rsplit(" ", 1)[0].rstrip(",:;") + "."
    return opts, desc


def body(name: str, mine: list[dict], lead: list[str], team: dict | None, mates: list[tuple[str, str]], slugs: dict, through: str | None) -> str:
    last = mine[-1]

    def school(x: dict) -> str:
        return f'<a href="/{ct.path(slugs[x["team"]])}/">{e(x["team_name"])}</a>' if x["team"] in slugs else e(x["team_name"])
    per = [[e(x["label"]), school(x), str(x["row"][F["g"]]), str(x["row"][F["gs"]]), *(per_game(x["row"], k) for k in ("min", "pts", "reb", "ast", "stl", "blk", "tov"))]
           for x in mine]
    shots = [[e(x["label"]), school(x), *(c for made, tried in (("fgm", "fga"), ("tpm", "tpa"), ("ftm", "fta"))
                                         for c in (f"{x['row'][F[made]]}–{x['row'][F[tried]]}", shot_pct(x["row"], made, tried)))] for x in mine]
    out = [f'<p class="kicker">{e(last["label"])} · {school(last)} · {e(position(last["row"]).capitalize())}</p>',
           f'<p class="page-summary">{e(summary(name, mine, lead))}</p>',
           f'<p class="note">{school(last)} · <a href="/cbb/tools/team-ratings.html">All team ratings</a> · <a href="/cbb/teams/">All teams</a>'
           + (f' · <a href="/cbb/tools/matchup.html?a={slugs[last["team"]]}">Match {e(last["team_name"])} up</a>' if last["team"] in slugs else "") + "</p>",
           '<h2 id="seasons">Season by season</h2>',
           ct._table(["Season", "Team", "G", "GS", "Min", "Pts", "Reb", "Ast", "Stl", "Blk", "TO"], per),
           '<p class="note">Per game. G is games played and GS games started.'
           + (f" This season runs through the games of {e(long_day(through))} and is updated each morning." if last["current"] and through else "") + "</p>",
           '<h2 id="shooting">Shooting</h2>',
           ct._table(["Season", "Team", "FG", "FG%", "3P", "3P%", "FT", "FT%"], shots),
           f'<p class="note">Made–attempted over the season. A percentage is left out under {ct.MIN_ATTEMPTS} attempts.</p>']
    if team and last["current"]:
        out += [f'<h2 id="team">{e(last["team_name"])} this season</h2>',
                f'<p>{school(last)} is {team["w"]}–{team["l"]} and {ordinal(team["rank"])} of {team["n"]} Division I teams in net rating '
                f'({ct.sgn(team["net"])} points per 100 possessions against an average team).</p>']
        if mates:
            out.append('<ul class="team-index">' + "".join(f'<li><a href="/{PREFIX}{path}/">{e(n)}</a></li>' for n, path in mates) + "</ul>")
    out.append("<p class=\"note\">A player has a page once he has played 100 minutes in a season; a season under 100 minutes is not listed. "
               f"Seasons before 2020–21 are not on file. {CREDIT}</p>")
    return "\n".join(out)


def build(data: Path) -> tuple[list[dict], dict[str, str]]:
    reg, current, archive = load(data)
    if not reg:
        return [], {}
    rf = data / "ratings.json"
    rated = json.loads(rf.read_text(encoding="utf-8"))["teams"] if rf.exists() else []
    slugs, n = {t["id"]: t["slug"] for t in rated}, len(rated)
    team_names = {t["id"]: t["team"] for t in rated}
    by_team = {int(k): v for k, v in (current.get("teams") or {}).items()}
    index: dict[int, list[dict]] = {}                  # one pass over every file, not one a player
    for doc in archive:
        for tid, ps in doc["teams"].items():
            for p in ps:
                index.setdefault(p[F["id"]], []).append({"season": doc["season"], "label": doc["label"], "team": int(tid),
                                                         "team_name": doc["names"][tid], "row": p, "current": False})
    for tid, ps in by_team.items():
        for p in ps:
            index.setdefault(p[F["id"]], []).append({"season": current["season"], "label": label(current["season"]), "team": tid,
                                                     "team_name": team_names.get(tid, str(tid)), "row": p, "current": True})
    leads = {tid: ct.leading(ps) for tid, ps in by_team.items() if ps}
    pages, moved, taken = [], {}, set()
    for key in sorted(reg, key=int):
        pid, paths = int(key), reg[key]
        mine = sorted(index.get(pid, []), key=lambda x: (x["season"], x["row"][F["min"]]))
        if not mine:
            continue                                   # registered, but no line on file any more: nothing true to print
        last = mine[-1]
        name = last["row"][F["name"]]
        lead = [word for k, word in ct.LEADS.items() if last["current"] and leads.get(last["team"], {}).get(k, [None])[F["id"]] == pid] if last["current"] else []
        team = next(({**t, "n": n} for t in rated if t["id"] == last["team"]), None)
        mates = [(p[F["name"]], reg[str(p[F["id"]])][-1]) for p in by_team.get(last["team"], []) if p[F["id"]] != pid and str(p[F["id"]]) in reg] if last["current"] else []
        opts, desc = titles(name, mine)
        title = next((x for x in opts if x not in taken), f"{name[:TITLE_BUDGET - len(key) - 2]} #{key}")
        taken.add(title)
        u = f"{jsonld.BASE}{PREFIX}{paths[-1]}/"
        pages.append({"path": PREFIX + paths[-1], "title": title, "h1": name, "desc": desc,
                      "body": body(name, mine, lead, team, mates, slugs, current.get("through")),
                      "ld": jsonld.profile_page(u, name, list(dict.fromkeys(x["team_name"] for x in mine)), sport="Basketball"),
                      "og": dict(OG)})
        for old in paths[:-1]:
            moved[PREFIX + old] = PREFIX + paths[-1]
    return pages, moved
