"""The NFL playoffs (NFL-PLAYOFFS): /nfl/playoffs/, and a playoff section on each playoff team's page.

Reads site/data/nfl/playoffs.json (nfl/playoffs.py, written by the export once the schedule lists the first playoff
games) and teams.json. Called by player_pages.py after render:

    build(data)    -> [{path, title, h1, desc, body, og}]     the one page, /nfl/playoffs/
    sections(data) -> {team page slug: html}                  put in the slot site/nfl/teams/_team.qmd leaves (SLOT)

Sentences are written by rule from the file. Chances, never odds or lines. Standard library only (Quarto post-render).
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

from cfb_players import _table, e, ordinal

PATH = "nfl/playoffs"
SLOT = '<div id="team-playoff"></div>'          # in site/nfl/teams/_team.qmd
NAMES = {"WC": "Wild-card round", "DIV": "Divisional round", "CON": "Conference championships", "SB": "Super Bowl"}
IN = {"WC": "the wild-card round", "DIV": "the divisional round", "CON": "its conference championship game", "SB": "the Super Bowl"}


def load(data: Path) -> tuple[dict | None, dict[str, dict]]:
    f = data / "playoffs.json"
    if not f.exists():
        return None, {}
    return json.loads(f.read_text(encoding="utf-8")), {t["id"]: t for t in json.loads((data / "teams.json").read_text(encoding="utf-8"))}


def pct(p: float) -> str:
    return "under 1%" if p < 0.005 else "over 99%" if p > 0.995 else f"{100 * p:.0f}%"


def link(team: str, teams: dict) -> str:
    t = teams[team]
    return f'<a href="/nfl/teams/{t["slug"]}/">{e(t["name"])}</a>'


def day(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.strftime('%B')} {d.day}"


def signed(x: float) -> str:
    return f"{x:+.1f}".replace("-", "−")


def record(t: dict) -> str:
    return f"{t['w']}–{t['l']}" + (f"–{t['t']}" if t["t"] else "")


def game_text(g: dict, teams: dict) -> str:
    """A game: its result, or what the ratings expect, with the 80% range and each side's chance."""
    home, away = link(g["home"], teams), link(g["away"], teams)
    if g["played"]:
        w, lo = (home, away) if g["home_points"] > g["away_points"] else (away, home)
        return f"{w} beat {lo}, {max(g['home_points'], g['away_points'])}–{min(g['home_points'], g['away_points'])}."
    fav, dog, m, p, lo, hi = favored(g)
    where = "at a neutral site" if g["site"] == "n" else f"at {home}"
    names = {g["home"]: home, g["away"]: away}
    by = f"the two level (80% range {signed(lo)} to {signed(hi)} for {names[fav]})" if level(g) else f"{names[fav]} by {m:.1f} (80% range {signed(lo)} to {signed(hi)})"
    return f"{away} {where}, {day(g['date'])}. The ratings expect {by}; win chance {pct(p)} for {names[fav]}, {pct(1 - p)} for {names[dog]}."


def level(g: dict) -> bool:
    return abs(g["margin"]) < 0.05


def favored(g: dict) -> tuple[str, str, float, float, float, float]:
    """(favorite, other side, its margin, its chance, and the 80% range of its margin) for a game not yet played. The
    home team when the two are level."""
    if g["margin"] >= 0 or level(g):
        return g["home"], g["away"], abs(g["margin"]), g["p_home"], g["lo80"], g["hi80"]
    return g["away"], g["home"], -g["margin"], 1 - g["p_home"], -g["hi80"], -g["lo80"]


def short(team: str, teams: dict) -> str:
    t = teams[team]
    return f'<a href="/nfl/teams/{t["slug"]}/">{e(t["nick"])}</a>'


def game_row(g: dict, teams: dict) -> list[str]:
    """A game as the table's cells: date, the game, its result, what the ratings expect and the favorite's chance. A played
    game shows only its result; one still to come only the expectation."""
    game = f"{short(g['away'], teams)} {'vs.' if g['site'] == 'n' else 'at'} {short(g['home'], teams)}"
    if g["played"]:
        w, lo = (g["home"], g["away"]) if g["home_points"] > g["away_points"] else (g["away"], g["home"])
        return [day(g["date"]), game, f"{e(teams[w]['nick'])} {max(g['home_points'], g['away_points'])}, {e(teams[lo]['nick'])} {min(g['home_points'], g['away_points'])}",
                "", ""]
    fav, _, m, p, lo, hi = favored(g)
    nick = e(teams[fav]["nick"])
    return [day(g["date"]), game, "", f"Level ({signed(lo)} to {signed(hi)} for the {nick})" if level(g) else f"{nick} by {m:.1f} ({signed(lo)} to {signed(hi)})",
            f"{nick} {pct(p)}"]


def status(doc: dict, t: dict) -> str:
    if doc["champion"] == t["id"]:
        return "Won the Super Bowl"
    if t["out"]:
        return f"Lost in {IN[t['out']]}"
    return "First-round bye" if t["bye"] and doc["rounds"] == ["WC"] else "Still in"


def round_table(rows: list[list[str]]) -> str:
    """A round's games. A column no game of the round fills is left out: results before any is played, the expectation
    once all are."""
    head = ["Date", "Game", "Result", "Ratings expect (80% range)", "Win chance"]
    keep = [i for i in range(len(head)) if any(r[i] for r in rows)]
    return _table([head[i] for i in keep], [[r[i] for i in keep] for r in rows], left=len(keep))


def team_sentence(doc: dict, t: dict, teams: dict) -> str:
    name = e(teams[t["id"]]["name"])
    rated = (f"The {name} went {record(t)} and rank {ordinal(t['rank'])} of 32 in the rating the matchup tool uses.")
    if doc["champion"] == t["id"]:
        return f"The {name} won the Super Bowl. " + rated.replace(" rank ", " ranked ")
    if t["out"]:
        g = next(g for g in doc["games"] if g["played"] and g["round"] == t["out"] and t["id"] in (g["home"], g["away"]))
        other = g["away"] if g["home"] == t["id"] else g["home"]
        pts = sorted((g["home_points"], g["away_points"]), reverse=True)
        return f"The {name} lost to the {link(other, teams)} in {IN[t['out']]}, {pts[0]}–{pts[1]}. " + rated.replace(" rank ", " ranked ")
    return rated + (f" As the {e(t['conf'])}'s top seed they sit out the wild-card round." if t["bye"] and doc["rounds"] == ["WC"] else "")


def section(doc: dict, t: dict, teams: dict) -> str:
    nxt = next((g for g in doc["games"] if not g["played"] and t["id"] in (g["home"], g["away"])), None)
    out = [f'<div class="explorer" id="team-playoff"><h3>NFL playoffs, {doc["season"]} season</h3>', f"<p>{team_sentence(doc, t, teams)}</p>"]
    if nxt:
        out.append(f"<p>Next, in {IN[nxt['round']]}: {game_text(nxt, teams)}</p>")
    out.append(f'<p class="caption">Ratings are from the regular season, through week {doc["through_week"]}. '
               f'<a href="/{PATH}/">Every playoff team and game</a>.</p></div>')
    return "".join(out)


def sections(data: Path) -> dict[str, str]:
    """Only while the file is this season's: from the next September it is last season's playoffs, which the page keeps
    and a team's page no longer shows."""
    doc, teams = load(data)
    if not doc or doc["season"] != json.loads((data / "meta.json").read_text(encoding="utf-8"))["season"]:
        return {}
    return {teams[t["id"]]["slug"]: section(doc, t, teams) for t in doc["teams"]}


def hub_card(hub: str, page: dict) -> str:
    """The NFL hub's html with a card for the playoffs page put first among its tool cards. Quarto writes the hub's links
    relative (../nfl/tools/...), so the card it goes before is found by the end of its address."""
    card = (f'<a class="card-link" href="/{page["path"]}/"><span class="kicker">Playoffs</span><h3>{page["h1"]}</h3>'
            "<p>Every playoff team by its rating, each game's result, and the margin and win chance expected for the games still to come.</p></a>\n")
    out, n = re.subn(r'(<a class="card-link" href="[^"]*nfl/tools/team-efficiency\.html">)', lambda m: card + m.group(1), hub, count=1)
    if n != 1:
        raise SystemExit("nfl_playoffs: the NFL hub has no team-efficiency card to put the playoffs card before")
    return out


def summary(doc: dict, teams: dict) -> str:
    if doc["champion"]:
        t = next(t for t in doc["teams"] if t["id"] == doc["champion"])
        return (f"The {link(doc['champion'], teams)} won the Super Bowl after the {doc['season']} season. They ranked {ordinal(t['rank'])} of 32 "
                "in the team rating through the regular season.")
    alive = [t for t in doc["teams"] if not t["out"]]
    best = alive[0]
    todo = [g for g in doc["games"] if not g["played"]]
    s = (f"{len(alive)} teams are still in the NFL playoffs. By the team rating the best of them is the {link(best['id'], teams)}, "
         f"{ordinal(best['rank'])} of 32 through the regular season.")
    if todo:
        close = min(todo, key=lambda g: abs(g["margin"]))
        s += (f" The closest game left on the schedule by the ratings is the {link(close['away'], teams)} "
              f"{'against' if close['site'] == 'n' else 'at'} the {link(close['home'], teams)}: "
              + ("level." if level(close) else f"{abs(close['margin']):.1f} points apart."))
    return s


def build(data: Path) -> list[dict]:
    doc, teams = load(data)
    if not doc:
        return []
    season = doc["season"]
    field = [[link(t["id"], teams), e(t["conf"]), record(t), str(t["rank"]), str(t["off_rank"]), str(t["def_rank"]), status(doc, t)] for t in doc["teams"]]
    rounds = "".join(f'<h3>{NAMES[r]}</h3>' + round_table([game_row(g, teams) for g in doc["games"] if g["round"] == r]) for r in reversed(doc["rounds"]))
    line = doc["line"]
    body = (f'<p class="page-summary">{summary(doc, teams)}</p>'
            '<p class="note"><a href="/nfl/tools/matchup.html">Matchup tool</a> · <a href="/nfl/tools/team-efficiency.html">Team efficiency</a> · '
            '<a href="/nfl/offense-or-defense/">Offense or defense?</a> · <a href="/nfl/fourth-downs/">Fourth-down decisions</a> · <a href="/nfl/">NFL</a></p>'
            '<h2 id="field">The field</h2>'
            + _table(["Team", "Conference", "Record", "Rating rank", "Offense", "Defense", "Status"], field)
            + f'<p class="caption">The {len(doc["teams"])} playoff teams, best rating first. Ranks are among all 32 teams through week {doc["through_week"]} of the '
            "regular season; playoff games do not change them. The rating rank is the <a href=\"/nfl/tools/matchup.html\">matchup tool</a>'s, which the "
            "games below use. Offense and defense are opponent-adjusted EPA per play, as on each team's page. The record is the regular season's.</p>"
            '<h2 id="games">The games</h2>' + rounds
            + '<p class="caption">A played game shows its result only. For a game still to come, the margin is what the two ratings and home field expect, '
            "and the range is where 80% of games with that expectation have finished. A round's games appear once its matchups are set.</p>"
            '<h2 id="how">How the games are worked out</h2>'
            f"<p>Each game uses the same arithmetic as the <a href=\"/nfl/tools/matchup.html\">matchup tool</a>: home field, worth {line['home_points']:.1f} points, "
            f"plus {line['points_per_net'] / 100:.1f} points for each 0.01 of net rating between the two teams. The Super Bowl is at a neutral site, so home field "
            f"is left out. A game's margin is taken as normal around that expectation with a spread of {line['margin_sd']:.1f} points, the size of the "
            "ratings' misses on past regular-season games.</p>"
            '<details class="method"><summary>Method notes</summary>'
            '<p><strong>The rating.</strong> Net EPA per play, adjusted for the opponents each team has faced and pulled toward average when a team '
            'has played few games (<a href="/learn/opponent-adjusted-epa/">how the adjustment works</a>). The offense and defense ranks are the '
            "unshrunk opponent-adjusted EPA per play on each team's page, with garbage time removed, so a team's three ranks need not line up.</p>"
            "<p><strong>The field.</strong> Taken from the schedule, a round at a time. The top seed in each conference does not play in the wild-card "
            "round; it is the team with the conference's best record among those not playing that round.</p>"
            "<p><strong>What it leaves out.</strong> Injuries, a change at quarterback, rest, weather and travel. The rating knows only the regular "
            "season's games, so a team that has changed since is rated on what it was. The spread was measured on regular-season games; playoff games "
            "are too few to measure it on their own.</p>"
            '<p><strong>Data.</strong> Play-by-play and schedules from <a href="https://github.com/nflverse">nflverse</a>. Sparvi is not affiliated '
            "with the NFL or any team.</p></details>")
    alive = sum(1 for t in doc["teams"] if not t["out"])
    best = next((t for t in doc["teams"] if not t["out"]), doc["teams"][0])
    desc = (f"Every {season} NFL playoff team ranked by opponent-adjusted efficiency, each game's result, and the margin "
            "and win chance expected for games still to come.")
    return [{"path": PATH, "title": f"NFL playoffs, {season} season: teams and games rated", "h1": f"NFL playoffs, {season} season",
             "desc": desc, "body": body,
             "og": {"title": "NFL playoffs", "kicker": f"NFL · {season} season", "sub": "Every playoff team and game, by the team ratings.",
                    "stats": [(teams[best["id"]]["nick"], f"{ordinal(best['rank'])} of 32"), ("Teams left", str(alive))]}}]
