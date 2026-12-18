"""Today's college basketball games (HAB-6, PLAN-growth-2027; decision D1): /cbb/today/, one page rewritten each morning.

Reads site/data/cbb/today.json (cbb/export_site_data.py `today_games`): the ledger's own forecasts for the day, as frozen
before tip-off, and the last fully resolved game day's results beside its forecasts. One page, never a page per game
(D10). Each game links both team pages and the matchup tool set to that game. Chances, never odds; no lines.

    build(data) -> [{path, title, h1, desc, body, og}]

Sentences are written by rule from the file. Standard library only (Quarto post-render).
"""
from __future__ import annotations

import datetime
import html
import json
from pathlib import Path

PATH = "cbb/today"


def e(x) -> str:
    return html.escape(str(x), quote=True)


def long_day(iso: str) -> str:
    d = datetime.date.fromisoformat(iso[:10])
    return f"{d.strftime('%A')}, {d.strftime('%B')} {d.day}"


def clock(iso: str) -> str:
    t = datetime.datetime.fromisoformat(iso)
    return f"{t.hour % 12 or 12}:{t.minute:02d} {'p.m.' if t.hour >= 12 else 'a.m.'}"


def team(g: dict, side: str) -> str:
    slug, name = g[f"{side}_slug"], g[side]
    return f'<a href="/cbb/teams/{slug}/">{e(name)}</a>' if slug else e(name)


def matchup(g: dict) -> str:
    """The matchup tool set to this game: team a is the home team (or the first listed on a neutral court)."""
    if not (g["home_slug"] and g["away_slug"]):
        return ""
    site = "n" if g["neutral"] else "a"
    return f'<a href="/cbb/tools/matchup.html?a={g["home_slug"]}&amp;b={g["away_slug"]}&amp;site={site}">Matchup</a>'


def fav(g: dict) -> tuple[str, float, float, float, float]:
    """(side, margin, chance, range low, range high), all from the favorite's side."""
    if g["margin"] >= 0:
        return "home", g["margin"], g["p_home"], g["lo80"], g["hi80"]
    return "away", -g["margin"], 1 - g["p_home"], -g["hi80"], -g["lo80"]


def sg(x: float) -> str:
    return ("+" if x > 0 else "−" if x < 0 else "") + f"{abs(x):.1f}"


def pct(p: float) -> str:
    return "more than 99%" if p > 0.995 else f"{100 * p:.0f}%"


def game_name(g: dict) -> str:
    return f"{team(g, 'away')} {'vs.' if g['neutral'] else 'at'} {team(g, 'home')}"


def _table(head: list[str], rows: list[list[str]], left: int) -> str:
    th = "".join(f"<th{' class=l' if i < left else ''}>{e(h)}</th>" for i, h in enumerate(head))
    tr = "".join("<tr>" + "".join(f"<td{' class=l' if i < left else ''}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="s-table-wrap"><table class="s-table static"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def today_rows(games: list[dict]) -> list[list[str]]:
    rows = []
    for g in games:
        side, m, p, lo, hi = fav(g)
        rows.append([e(clock(g["tip"])), game_name(g), team(g, side), f"{m:.1f}", f"{sg(lo)} to {sg(hi)}", pct(p), f"{g['total']:.0f}", matchup(g)])
    return rows


def score(g: dict) -> str:
    """The ledger's score is home first ("95-69"); the page lists the away team first, so the score follows that order."""
    parts = (g.get("score") or "").split("-")
    if len(parts) != 2 or not all(x.strip().isdigit() for x in parts):
        return ""
    h, a = (int(x) for x in parts)
    if h - a != g["actual"]:
        raise SystemExit(f"cbb_today: game {g['id']}: score {g['score']} does not give the recorded margin {g['actual']}")
    return f"{a}–{h}"


def last_rows(games: list[dict]) -> tuple[list[list[str]], int, float, int]:
    """Rows, how many favorites won, the average miss, and how many results fell inside the 80% range."""
    rows, won, miss, inside = [], 0, 0.0, 0
    for g in games:
        side, m, p, lo, hi = fav(g)
        a = g["actual"] if side == "home" else -g["actual"]          # the favorite's margin
        won += a > 0
        miss += abs(a - m)
        inside += lo <= a <= hi
        rows.append([game_name(g), team(g, side), f"{m:.1f}", pct(p), e(score(g)), sg(a), "yes" if a > 0 else "no"])
    return rows, won, miss / len(games) if games else 0.0, inside


def build(data: Path) -> list[dict]:
    f = data / "today.json"
    if not f.exists():
        return []
    d = json.loads(f.read_text(encoding="utf-8"))
    games, last = d["games"], d["last"]
    n = len(games)
    if n:
        close = min(games, key=lambda g: (abs(g["margin"]), g["tip"], g["id"]))
        big = max(games, key=lambda g: (abs(g["margin"]), g["id"]))
        cs, cm, cp, _, _ = fav(close)
        top = (f"{n} Division I game{'s' if n != 1 else ''} on {e(long_day(d['day']))}, each with the forecast the ratings made this "
               f"morning, before tip-off. The closest is {game_name(close)}: {team(close, cs)} by {cm:.1f} points, a {pct(cp)} chance. "
               f"The widest gap is {game_name(big)}, {team(big, fav(big)[0])} by {fav(big)[1]:.1f}.")
    else:
        top = f"No Division I games between two rated teams on {e(long_day(d['day']))}. The next day's forecasts appear here that morning."
    body = [f'<p class="kicker">College basketball · {e(long_day(d["day"]))}</p>',
            f'<p class="page-summary">{top}</p>',
            '<p class="note"><a href="/cbb/tools/team-ratings.html">Team ratings</a> · <a href="/cbb/tools/matchup.html">Matchup tool</a> · '
            '<a href="/cbb/tools/forecast-record.html">Forecast record</a> · '
            '<a href="/cbb/">College basketball</a></p>']
    if n:
        body += ['<h2 id="games">Today\'s games</h2>',
                 _table(["Tip-off (ET)", "Game", "Favorite", "By", "80% range", "Chance", "Total", ""], today_rows(games), left=3),
                 '<p class="caption">Each game\'s forecast as recorded this morning: the favorite, its expected winning margin in points, the '
                 "range its margin falls in four times in five (negative means it loses), its chance to win, and the expected total points. "
                 "Matchup opens the forecast tool on that game.</p>"]
    if last:
        rows, won, miss, inside = last_rows(last)
        body += [f'<h2 id="results">Results: {e(long_day(d["last_day"]))}</h2>',
                 f"<p>The favorite won {won} of {len(last)} games. The forecasts missed the final margin by {miss:.1f} points on average, and "
                 f"{inside} of {len(last)} results fell inside their 80% range. One day is a small sample: the "
                 '<a href="/cbb/tools/forecast-record.html">forecast record</a> grades every game since the season started.</p>',
                 _table(["Game", "Favorite", "By", "Chance", "Score", "Favorite's margin", "Won"], rows, left=2)]
    body.append('<details class="method"><summary>Method notes</summary>'
                f"<p><strong>The forecasts.</strong> {e(d['model'])}. Every game between two Division I teams is forecast each morning from "
                "the games played before that day, and the forecast is written to a public ledger before tip-off, where it is never changed "
                "and is graded once the result is in. This page shows those recorded forecasts, not new ones.</p>"
                "<p><strong>What they leave out.</strong> Injuries and absences announced after the morning, travel, rest, and anything else "
                "the ratings do not see. A forecast is a chance, not a call: a 70% favorite loses three times in ten.</p>"
                '<p><strong>Data.</strong> Data provided by <a href="https://collegebasketballdata.com">CollegeBasketballData.com</a>.</p></details>')
    day = long_day(d["day"])
    return [{"path": PATH, "title": "College basketball games today: every forecast",
             "h1": "Today's college basketball games",
             "desc": ("Every Division I men's basketball game today with its forecast: the favorite, the expected margin, an 80% range "
                      "and each team's chance to win."),
             "body": "\n".join(body),
             "og": {"title": "Today's college basketball games", "kicker": f"College basketball · {day}",
                    "sub": "Every game's forecast, recorded before tip-off.",
                    "stats": [("Games", str(n)), ("Closest", f"{fav(close)[1]:.1f} pts" if n else "—")]}}]
