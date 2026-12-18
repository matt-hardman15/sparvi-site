"""College Football Playoff chances (CFP-CHANCES): /cfb/playoff/, and a playoff section on each playoff team's page.

Reads site/data/cfb/cfp_bracket.json (cfb/cfp/bracket.py, written by the export once the committee's field is set) and
teams.json. Called by player_pages.py after render:

    build(data)    -> [{path, title, h1, desc, body, og}]     the one page, /cfb/playoff/
    sections(data) -> {team page slug: html}                  put in the slot site/cfb/teams/_team.qmd leaves (SLOT)

Sentences are written by rule from the file. Chances, never odds or lines. Standard library only (Quarto post-render).
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from cfb_players import _table, e, ordinal

PATH = "cfb/playoff"
SLOT = '<div id="team-playoff"></div>'          # in site/cfb/teams/_team.qmd
LONG_ROUND = {"Quarterfinals": "the quarterfinals", "Semifinals": "the semifinals", "Title game": "the title game", "Champion": "win the title"}


def load(data: Path) -> tuple[dict | None, dict[str, dict]]:
    f = data / "cfp_bracket.json"
    if not f.exists():
        return None, {}
    return json.loads(f.read_text(encoding="utf-8")), {t["id"]: t for t in json.loads((data / "teams.json").read_text(encoding="utf-8"))}


def pct(p: float) -> str:
    """A chance as the page prints it: never rounded to a certainty it doesn't have."""
    if p >= 1:
        return "100%"
    if p <= 0:
        return "0%"
    return "less than 1%" if p < 0.005 else "more than 99%" if p > 0.995 else f"{100 * p:.0f}%"


def cell(p: float) -> str:
    return "—" if p <= 0 else "&lt;1%" if p < 0.005 else "&gt;99%" if 0.995 < p < 1 else f"{100 * p:.0f}%"


def link(team: str, teams: dict) -> str:
    t = teams.get(team)
    return f'<a href="/cfb/teams/{t["slug"]}/">{e(team)}</a>' if t else e(team)


def day(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.strftime('%B')} {d.day}, {d.year}"


def when(doc: dict) -> str:
    return f"Through the games of {day(doc['through'])}" if doc["through"] else "Before the first round"


def signed(x: float) -> str:
    return f"{x:+.1f}".replace("-", "−")


def game_text(g: dict, teams: dict) -> str:
    """A known game: its result, or the forecast with its 80% range and each side's chance."""
    a, b = link(g["a"], teams), link(g["b"], teams)
    if g["played"]:
        w, lo = (a, b) if g["a_points"] > g["b_points"] else (b, a)
        hi_pts, lo_pts = max(g["a_points"], g["b_points"]), min(g["a_points"], g["b_points"])
        return f"{w} beat {lo}, {hi_pts}–{lo_pts}."
    fav, dog, m, p = (a, b, g["margin"], g["p_a"]) if g["margin"] >= 0 else (b, a, -g["margin"], 1 - g["p_a"])
    where = {"a": f"at {a}", "b": f"at {b}", "n": "at a neutral site"}[g["site"]]
    lo, hi = (g["lo80"], g["hi80"]) if g["margin"] >= 0 else (-g["hi80"], -g["lo80"])
    return (f"{fav} by {m:.1f} {where} (80% range {signed(lo)} to {signed(hi)}); "
            f"{fav} wins {pct(p)} of the time, {dog} {pct(1 - p)}.")


def team_sentence(doc: dict, t: dict, teams: dict) -> str:
    name, seed = t["team"], t["seed"]
    if doc["champion"] == name:
        return f"{name}, the {ordinal(seed)} seed, won the {doc['season']} College Football Playoff."
    if t["out"]:
        g = next(g for g in doc["games"] if g["played"] and name in (g["a"], g["b"]) and g["name"] == t["out"])
        other = g["b"] if g["a"] == name else g["a"]
        pts = sorted((g["a_points"], g["b_points"]), reverse=True)
        return f"{name}, the {ordinal(seed)} seed, lost to {other} in the {t['out'].lower()}, {pts[0]}–{pts[1]}."
    alive = [(r, p) for r, p in zip(doc["rounds"], t["reach"], strict=True) if 0 < p < 1]
    parts = [f"{pct(p)} to {'reach ' if r != 'Champion' else ''}{LONG_ROUND[r]}" for r, p in alive]
    s = f"{name} is the {ordinal(seed)} seed. "
    if parts:
        s += "From the power rating's forecast of each game, its chances are " + (", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]) + "."
    return s


def section(doc: dict, t: dict, teams: dict) -> str:
    nxt = next((g for g in doc["games"] if not g["played"] and t["team"] in (g["a"], g["b"])), None)
    out = [f'<div class="explorer" id="team-playoff"><h3>College Football Playoff, {doc["season"]}</h3>',
           f"<p>{team_sentence(doc, t, teams)}</p>"]
    if nxt:
        out.append(f"<p>Next, in the {nxt['name'].lower()}: {game_text(nxt, teams)}</p>")
    out.append(f'<p class="caption">{when(doc)}. <a href="/{PATH}/">Every playoff team\'s chances</a>, from the power rating '
               f"({e(doc['model'])}; {e(doc['status'])}).</p></div>")
    return "".join(out)


def sections(data: Path) -> dict[str, str]:
    doc, teams = load(data)
    if not doc:
        return {}
    return {teams[t["team"]]["slug"]: section(doc, t, teams) for t in doc["teams"] if t["team"] in teams}


def summary(doc: dict, teams: dict) -> str:
    if doc["champion"]:
        return f"{link(doc['champion'], teams)} won the {doc['season']} College Football Playoff."
    by = sorted(doc["teams"], key=lambda t: (-t["reach"][3], t["seed"]))
    a, b = by[0], by[1]
    left = sum(1 for t in doc["teams"] if not t["out"])
    return (f"{link(a['team'], teams)}, the {ordinal(a['seed'])} seed, has the best chance to win the {doc['season']} College Football "
            f"Playoff: {pct(a['reach'][3])}, from the power rating's forecast of each game. {link(b['team'], teams)} is next at "
            f"{pct(b['reach'][3])}. " + (f"{when(doc)}, {left} of the 12 teams are still in." if doc["through"] else "Before the first round."))


def build(data: Path) -> list[dict]:
    doc, teams = load(data)
    if not doc:
        return []
    season, rec = doc["season"], doc.get("record") or {}
    head = ["Seed", "Team", "Power rating", *doc["rounds"]]
    rows = [[str(t["seed"]), link(t["team"], teams), signed(t["power"]),
             *(("out" if t["out"] and p <= 0 else cell(p)) for p in t["reach"])] for t in doc["teams"]]
    games = [[e(g["name"]), game_text(g, teams)] for g in doc["games"]]
    past = (f" In the playoff games of {rec['seasons'][0]} to {rec['seasons'][1]}, the team the power rating rated higher at selection "
            f"won {rec['power_right']} of {rec['n']}." if rec.get("n") else "")
    body = (f'<p class="page-summary">{summary(doc, teams)}</p>'
            '<p class="note"><a href="/cfb/tools/team-ratings.html">Team ratings</a> · <a href="/cfb/tools/matchup.html">Matchup tool</a> · '
            '<a href="/cfb/did-the-committee-pick-the-best-12/">Did the committee pick the best 12?</a> · <a href="/cfb/">College football</a></p>'
            '<h2 id="chances">Each team\'s chances</h2>'
            + _table(head, rows)
            + f'<p class="caption">The chance each team reaches each round, and wins the title. Seeds are the committee\'s. {when(doc)}; '
            "a round already reached shows 100%, and a team that has lost shows out. The power rating is in points against an average FBS team on a "
            "neutral field.</p>"
            + ('<h2 id="games">The games</h2>' + _table(["Round", "Game"], games, left=2) if games else "")
            + '<h2 id="how">How the chances are worked out</h2>'
            f"<p>Each game's chance comes from the gap between the two teams' power ratings: the same forecast as the "
            f'<a href="/cfb/tools/matchup.html">matchup tool</a>. A first-round game is at the higher seed\'s stadium, worth '
            f"{doc['home_points']:.1f} points to the home team; later games are at neutral sites. Every path through the bracket is "
            "added up, so the chances are exact for these ratings, not the result of a simulation. A finished game counts as its result.</p>"
            '<details class="method"><summary>Method notes</summary>'
            f"<p><strong>The rating.</strong> {e(doc['model'])} ({e(doc['status'])}). It combines opponent-adjusted efficiency with Elo and "
            f'is explained in <a href="/learn/cfb-power-rating/">how the power rating works</a>.</p>'
            f"<p><strong>The spread.</strong> A game's margin is taken as normal around the ratings' difference, with the spread of the "
            f"rating's next-week misses in its backtest ({doc['margin_sd']:.1f} points). That spread was measured on regular-season games; "
            f"playoff games are too few to measure it on their own.{past}</p>"
            "<p><strong>What it leaves out.</strong> Injuries, opt-outs, a change at quarterback, rest and travel. The rating knows only "
            "the games played so far, so a team that has changed since then is rated on what it was.</p>"
            "<p><strong>Data.</strong> Data provided by "
            '<a href="https://collegefootballdata.com">CollegeFootballData.com</a>.</p></details>')
    fav = max(doc["teams"], key=lambda t: (t["reach"][3], -t["seed"]))
    desc = (f"Each {season} College Football Playoff team's chance to reach the quarterfinals, semifinals and title game "
            "and to win it, from the power rating's forecasts.")
    return [{"path": PATH, "title": f"College Football Playoff {season}: each team's chances", "h1": f"College Football Playoff chances, {season}",
             "desc": desc, "body": body,
             "og": {"title": "College Football Playoff chances", "kicker": f"College football · {season}",
                    "sub": "Each team's chance to reach each round, from the power rating.",
                    "stats": [(fav["team"], pct(fav["reach"][3])), ("Teams left", str(sum(1 for t in doc["teams"] if not t["out"])))]}}]
