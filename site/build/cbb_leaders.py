"""Static college basketball leaders pages (CBB-LEADERS; PLAN-seo S2). Called by player_pages.py, which owns the shell.

- /cbb/leaders/<stat>/: the top 100 Division I players in one statistic this season, each linked to his page and team.
- /cbb/leaders/: every statistic's top five.
- `conference_section`: a conference's top three in points, rebounds and assists, for its page (cbb_conferences.py).

Everything is worked out here from site/data/cbb/team_players.json (season totals, written by the export) and
ratings.json (each team's games): nothing new is exported. A player qualifies for a list by the minimums in STATS, set
against his team's games so a list means the same thing in December and in March; each page prints its minimum.
Sentences are written by rule. Standard library only (Quarto post-render).
"""
from __future__ import annotations

import json
from pathlib import Path

import cbb_teams as ct
from cbb_teams import F, TITLE_BUDGET, e, long_day

PREFIX = "cbb/leaders/"
TOP, INDEX_TOP, CONF_TOP = 100, 5, 3
GAMES_SHARE = 0.75            # of his team's games, to be on any list
CREDIT = 'Data provided by <a href="https://collegebasketballdata.com">CollegeBasketballData.com</a>.'


def _per_game(k: str):
    return lambda p: p[F[k]] / p[F["g"]]


def _pct(made: str, tried: str):
    return lambda p: 100 * p[F[made]] / p[F[tried]] if p[F[tried]] else 0.0


def _efg(p: list) -> float:
    return 100 * (p[F["fgm"]] + 0.5 * p[F["tpm"]]) / p[F["fga"]] if p[F["fga"]] else 0.0


def _ts(p: list) -> float:
    tries = 2 * (p[F["fga"]] + 0.44 * p[F["fta"]])
    return 100 * p[F["pts"]] / tries if tries else 0.0


def _ast_tov(p: list) -> float:
    return p[F["ast"]] / max(p[F["tov"]], 1)


# slug -> the statistic. `need`: (a totals field, how many of it per team game) on top of the games minimum, or None.
# `shown`: the made-attempted pair printed beside a percentage.
STATS = {
    "points": {"name": "Points per game", "title": "scoring leaders", "head": "Pts", "value": _per_game("pts"), "fmt": "{:.1f}", "unit": "points a game", "need": None},
    "rebounds": {"name": "Rebounds per game", "title": "rebounding leaders", "head": "Reb", "value": _per_game("reb"), "fmt": "{:.1f}", "unit": "rebounds a game", "need": None},
    "assists": {"name": "Assists per game", "title": "assist leaders", "head": "Ast", "value": _per_game("ast"), "fmt": "{:.1f}", "unit": "assists a game", "need": None},
    "steals": {"name": "Steals per game", "title": "steals leaders", "head": "Stl", "value": _per_game("stl"), "fmt": "{:.1f}", "unit": "steals a game", "need": None},
    "blocks": {"name": "Blocks per game", "title": "blocks leaders", "head": "Blk", "value": _per_game("blk"), "fmt": "{:.1f}", "unit": "blocks a game", "need": None},
    "three-pointers": {"name": "Three-pointers made per game", "title": "three-pointers made leaders", "head": "3PM", "value": _per_game("tpm"), "fmt": "{:.1f}",
                       "unit": "three-pointers a game", "need": None, "shown": ("tpm", "tpa")},
    "minutes": {"name": "Minutes per game", "title": "minutes leaders", "head": "Min", "value": _per_game("min"), "fmt": "{:.1f}", "unit": "minutes a game", "need": None},
    "field-goal-percentage": {"name": "Field goal percentage", "title": "field goal percentage leaders", "head": "FG%", "value": _pct("fgm", "fga"), "fmt": "{:.1f}%",
                              "unit": "from the field", "need": ("fgm", 4.0), "shown": ("fgm", "fga")},
    "three-point-percentage": {"name": "Three-point percentage", "title": "three-point percentage leaders", "head": "3P%", "value": _pct("tpm", "tpa"), "fmt": "{:.1f}%",
                               "unit": "on threes", "need": ("tpm", 1.5), "shown": ("tpm", "tpa")},
    "free-throw-percentage": {"name": "Free throw percentage", "title": "free throw percentage leaders", "head": "FT%", "value": _pct("ftm", "fta"), "fmt": "{:.1f}%",
                              "unit": "at the line", "need": ("ftm", 2.0), "shown": ("ftm", "fta")},
    "effective-field-goal-percentage": {"name": "Effective field goal percentage", "title": "effective field goal % leaders", "head": "eFG%", "value": _efg, "fmt": "{:.1f}%",
                                        "unit": "effective field goal percentage", "need": ("fgm", 4.0), "shown": ("fgm", "fga"),
                                        "what": "Effective field goal percentage counts a made three as one and a half makes: (field goals + half of threes) / attempts."},
    "true-shooting-percentage": {"name": "True shooting percentage", "title": "true shooting % leaders", "head": "TS%", "value": _ts, "fmt": "{:.1f}%",
                                 "unit": "true shooting percentage", "need": ("fgm", 4.0), "shown": ("fgm", "fga"),
                                 "what": "True shooting percentage is points per shooting chance, free throws included: points / (2 × (field goal attempts + 0.44 × free throw attempts))."},
    "assist-to-turnover-ratio": {"name": "Assist-to-turnover ratio", "title": "assist-to-turnover leaders", "head": "A/TO", "value": _ast_tov, "fmt": "{:.2f}",
                                 "unit": "assists for every turnover", "need": ("ast", 3.0)},
}
CONF_STATS = ("points", "rebounds", "assists")
NEED_WORD = {"fgm": "field goals made", "tpm": "three-pointers made", "ftm": "free throws made", "ast": "assists"}


def _table(head: list[str], rows: list[list[str]], left: tuple = (0, 1)) -> str:
    th = "".join(f"<th{' class=l' if i in left else ''}>{e(h)}</th>" for i, h in enumerate(head))
    tr = "".join("<tr>" + "".join(f"<td{' class=l' if i in left else ''}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="s-table-wrap"><table class="s-table static"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def path(stat: str) -> str:
    return PREFIX + stat


def load(data: Path) -> tuple[dict, list[dict], dict]:
    """(team_players document or {}, the rated teams, {player id: his page's path})."""
    def read(name: str):
        f = data / name
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    return read("team_players.json"), (read("ratings.json") or {}).get("teams", []), {k: v[-1] for k, v in read("player_urls.json").items()}


def pool(doc: dict, teams: list[dict]) -> list[dict]:
    """Every player of a rated team as {p (his row), team (its ratings row), games (the team's games with a result)}."""
    by = {str(t["id"]): t for t in teams}
    return [{"p": p, "team": by[tid], "games": by[tid]["w"] + by[tid]["l"]} for tid, ps in (doc.get("teams") or {}).items() if tid in by
            for p in ps if p[F["g"]] > 0]


def qualifies(x: dict, stat: dict) -> bool:
    p, games = x["p"], x["games"]
    if games < 1 or p[F["g"]] < GAMES_SHARE * games:
        return False
    return stat["need"] is None or p[F[stat["need"][0]]] >= stat["need"][1] * games


def ranked(players: list[dict], stat: dict) -> list[tuple[int, dict, float]]:
    """(rank, player, value), best first; level values share a rank. Ordered within a rank by minutes, then name."""
    rows = sorted(((stat["value"](x["p"]), x) for x in players if qualifies(x, stat)),
                  key=lambda vx: (-round(vx[0], 6), -vx[1]["p"][F["min"]], vx[1]["p"][F["name"]], vx[1]["p"][F["id"]]))
    out, rank = [], 0
    for i, (v, x) in enumerate(rows):
        if i == 0 or stat["fmt"].format(v) != stat["fmt"].format(rows[i - 1][0]):
            rank = i + 1
        out.append((rank, x, v))
    return out


def player_link(x: dict, urls: dict) -> str:
    p = x["p"]
    name = e(p[F["name"]])
    return f'<a href="/{ct.PLAYER_PREFIX}{urls[str(p[F["id"]])]}/">{name}</a>' if str(p[F["id"]]) in urls else name


def team_link(x: dict) -> str:
    return f'<a href="/{ct.path(x["team"]["slug"])}/">{e(x["team"]["team"])}</a>'


def minimum(stat: dict) -> str:
    base = f"at least {GAMES_SHARE:.0%} of his team's games"
    if stat["need"] is None:
        return base
    return f"{base} and {stat['need'][1]:g} {NEED_WORD[stat['need'][0]]} for each game his team has played"


def conference_section(members: list[dict], doc: dict, urls: dict, short: str) -> str:
    """A conference page's leaders: its top three in points, rebounds and assists a game. '' before anyone qualifies."""
    players = pool(doc, members)
    rows = []
    for key in CONF_STATS:
        stat = STATS[key]
        top = ranked(players, stat)[:CONF_TOP]
        if top:
            rows.append([f'<a href="/{path(key)}/">{e(stat["name"])}</a>',
                         "; ".join(f"{player_link(x, urls)} ({e(x['team']['team'])}) {stat['fmt'].format(v)}" for _, x, v in top)])
    if not rows:
        return ""
    return (f'<h2 id="leaders">{e(short)} leaders</h2>' + ct._table(["", "Top three"], rows)
            + f'<p class="note">Players with {minimum(STATS["points"])}. <a href="/{PREFIX}">Division I leaders in every statistic</a>.</p>')


def nav(current: str | None) -> str:
    return ('<p class="note">Leaders: ' + " · ".join(
        f"<strong>{e(s['head'])}</strong>" if k == current else f'<a href="/{path(k)}/">{e(s["head"])}</a>' for k, s in STATS.items())
        + ' · <a href="/cbb/tools/team-ratings.html">Team ratings</a> · <a href="/cbb/conferences/">Conferences</a></p>')


def stat_page(key: str, players: list[dict], urls: dict, label: str, through: str) -> dict | None:
    stat = STATS[key]
    rows = ranked(players, stat)
    if len(rows) < INDEX_TOP:
        return None
    top = rows[:TOP]
    fmt = stat["fmt"].format
    (_, a, av), (_, b, bv) = top[0], top[1]
    summary = (f"{a['p'][F['name']]} of {a['team']['team']} leads Division I in {stat['name'].lower()} in {label} at {fmt(av)}. "
               f"{b['p'][F['name']]} of {b['team']['team']} is next at {fmt(bv)}. {len(rows):,} players qualify.")
    shown = stat.get("shown")
    head = ["", "Player", "Team", "Conf", "G", "Min", *(["Made–att"] if shown else []), stat["head"]]
    table = [[str(r), player_link(x, urls), team_link(x), ct.conf_link(x["team"]["conf"]), str(x["p"][F["g"]]), ct.per_game(x["p"], "min"),
              *([f"{x['p'][F[shown[0]]]}–{x['p'][F[shown[1]]]}"] if shown else []), fmt(v)] for r, x, v in top]
    title = next(t for t in (f"College basketball {stat['title']}, {label}", f"NCAA {stat['title']}, {label}", f"{stat['title'].capitalize()}, {label}") if len(t) <= TITLE_BUDGET)
    desc = (f"The top {len(top)} Division I men's players in {stat['name'].lower()} in {label}, led by {a['p'][F['name']]} of {a['team']['team']} ({fmt(av)})."
            " Updated each morning.")
    if not 120 <= len(desc) <= 155:
        desc = f"Division I men's basketball leaders in {stat['name'].lower()} for {label}: the top {len(top)} players, with team, games and minutes. Updated each morning."
    if not 120 <= len(desc) <= 155:
        desc = f"Division I men's college basketball leaders in {stat['name'].lower()} for the {label} season, updated each morning."[:155]
    body = (f'<p class="kicker">{e(label)} · Division I</p><p class="page-summary">{e(summary)}</p>' + nav(key)
            + f'<h2 id="top">{e(stat["name"])}</h2>' + _table(head, table, left=(1, 2, 3))
            + f'<p class="note">Through the games of {e(long_day(through))}. To be listed a player needs {minimum(stat)}. Players level on the figure shown share a rank. '
            + (e(stat["what"]) + " " if stat.get("what") else "") + (f"Made–att is the season's {NEED_WORD[shown[0]].rsplit(' ', 1)[0]} made and attempted. " if shown else "")
            + f"{CREDIT}</p>")
    return {"path": path(key), "title": title, "h1": f"College basketball {stat['title']}", "desc": desc, "body": body,
            "og": {"title": stat["name"], "kicker": f"College basketball leaders · {label}", "sub": f"{a['p'][F['name']]}, {a['team']['team']}",
                   "stats": [(stat["head"], fmt(av))]}}


def build(data: Path) -> list[dict]:
    """Every statistic's page, then the index (path 'cbb/leaders'). Nothing before the players file exists."""
    doc, teams, urls = load(data)
    if not doc or not teams:
        return []
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    label, through = meta["season_label"], doc["through"]
    players = pool(doc, teams)
    pages = [p for p in (stat_page(k, players, urls, label, through) for k in STATS) if p]
    if not pages:
        return []
    have = {p["path"] for p in pages}
    rows = []
    for k, stat in STATS.items():
        if path(k) in have:
            top = ranked(players, stat)[:INDEX_TOP]
            rows.append([f'<a href="/{path(k)}/">{e(stat["name"])}</a>',
                         "; ".join(f"{player_link(x, urls)} ({e(x['team']['team'])}) {stat['fmt'].format(v)}" for _, x, v in top)])
    lead = ranked(players, STATS["points"])[0]
    pages.append({"path": PREFIX.rstrip("/"), "title": f"College basketball stat leaders, {label}", "h1": "College basketball stat leaders",
                  "desc": f"Division I men's basketball leaders in {label}: points, rebounds, assists, steals, blocks, shooting percentages and efficiency, "
                          "updated each morning.",
                  "og": {"title": "College basketball stat leaders", "kicker": f"College basketball · {label}", "sub": "Division I leaders in every statistic."},
                  "body": f'<p class="page-summary">{e(lead[1]["p"][F["name"]])} of {e(lead[1]["team"]["team"])} leads Division I in scoring at '
                          f'{STATS["points"]["fmt"].format(lead[2])} points a game in {e(label)}. The top five in each statistic are below; each links its top {TOP}.</p>'
                          '<p class="note"><a href="/cbb/tools/team-ratings.html">Team ratings</a> · <a href="/cbb/conferences/">Conferences</a> · '
                          '<a href="/cbb/teams/">All teams</a></p>'
                          + ct._table(["Statistic", "Top five"], rows)
                          + f'<p class="note">Through the games of {e(long_day(through))}. A player needs {minimum(STATS["points"])}; the percentages and the '
                          f"assist-to-turnover ratio also need a minimum number of makes or assists, given on each page. {CREDIT}</p>"})
    return pages
