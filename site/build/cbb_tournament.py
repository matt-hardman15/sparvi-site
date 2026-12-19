"""The NCAA tournament hub (REV-8 Part A, PLAN-march-madness): /cbb/tournament/, the field the ratings would pick today.

Decision M2 (Matt, Dec 12 2026): before the bracket the hub shows "the teams the ratings would take", labeled as the
ratings' field and not a guess at the committee's. The rule: each conference's best-rated team (standing in for its
champion, who takes the automatic bid), then the best-rated teams left until the field is full. The 2027 tournament has
76 teams (NCAA, May 7 2026; PLAN-growth-2027 §7).

Reads the committed site/data/cbb files (ratings.json, team_games.json, meta.json, and tournament_history.json when it is
there: past tournaments by rating rank, cbb/tournament/history.py) and the model registry's
site/_generated/models.yml. Called by player_pages.py after render:

    build(data)      -> [{path, title, h1, desc, body, og}]   the one page
    field(data)      -> the field as data (also used by cbb_teams.py for each team page's line)
    team_line(f, id) -> the sentence a team page shows, or ""

Sentences are written by rule from the files; nothing is typed by hand but the format's size. Standard library only.
"""
from __future__ import annotations

import datetime
import html
import json
import re
from pathlib import Path

PATH = "cbb/tournament"
FIELD_SIZE = 76            # the 2027 format (NCAA, May 7 2026)
TOP = 50                   # "record against the top 50" of the ratings
BUBBLE_IN, BUBBLE_OUT = 4, 8
WORD = {4: "four", 8: "eight"}


def e(x) -> str:
    return html.escape(str(x), quote=True)


def sgn(v: float) -> str:
    return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.1f}"


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def long_day(iso: str) -> str:
    d = datetime.date.fromisoformat(iso)
    return f"{d.strftime('%B')} {d.day}, {d.year}"


def link(t: dict) -> str:
    return f'<a href="/cbb/teams/{t["slug"]}/">{e(t["team"])}</a>'


def model(data: Path) -> tuple[str, str]:
    f = data.parents[1] / "_generated" / "models.yml"
    text = f.read_text(encoding="utf-8") if f.exists() else ""
    get = lambda k: (re.search(rf'^\s+{k}: "(.*)"$', text, re.M) or [None, ""])[1]  # noqa: E731
    return get("cbb_team_rating"), get("cbb_team_rating_status")


def field(data: Path) -> dict | None:
    """Every team's place: 'leader' (best-rated in its conference), 'at-large' (the k-th at-large team in), 'out'
    (the k-th team out), with its record against the ratings' top 50. None without the files."""
    rf, gf = data / "ratings.json", data / "team_games.json"
    if not (rf.exists() and gf.exists()):
        return None
    ratings = json.loads(rf.read_text(encoding="utf-8"))
    games = json.loads(gf.read_text(encoding="utf-8"))["teams"]
    teams = sorted(ratings["teams"], key=lambda t: (t["rank"], t["team"]))
    top = {t["id"] for t in teams if t["rank"] <= TOP}
    leaders, seen = [], set()
    for t in teams:
        if t["conf"] not in seen:
            seen.add(t["conf"])
            leaders.append(t)
    lead_ids = {t["id"] for t in leaders}
    rest = [t for t in teams if t["id"] not in lead_ids]
    n_at = FIELD_SIZE - len(leaders)
    rows = {}
    for t in teams:
        w = l = 0
        for g in games.get(str(t["id"]), []):
            if g[4] == "final" and g[1] in top:
                w, l = (w + 1, l) if g[5] > g[6] else (w, l + 1)
        rows[t["id"]] = {**t, "top_w": w, "top_l": l}
    for t in leaders:
        rows[t["id"]]["how"] = "leader"
    for k, t in enumerate(rest, 1):
        rows[t["id"]]["how"], rows[t["id"]]["k"] = ("at-large", k) if k <= n_at else ("out", k - n_at)
    return {"season": ratings["season"], "through": ratings["through"], "n_teams": len(teams), "n_conf": len(leaders),
            "n_at": n_at, "teams": rows,
            "field": sorted((r for r in rows.values() if r["how"] != "out"), key=lambda r: (r["rank"], r["team"]))}


def team_line(f: dict | None, team_id: int) -> str:
    """The team page's sentence: in the field (how), or among the first teams out; nothing for the rest."""
    if not f or team_id not in f["teams"]:
        return ""
    r, hub = f["teams"][team_id], '<a href="/cbb/tournament/">the ratings\' NCAA tournament field</a>'
    if r["how"] == "leader":
        what = f"In {hub} today as the best-rated team in the {e(r['conf'])}."
    elif r["how"] == "at-large":
        last = f["n_at"] - r["k"] < BUBBLE_IN
        what = f"In {hub} today as an at-large team" + (", one of the last four in." if last else f", the {ordinal(r['k'])} of {f['n_at']}.")
    elif r["k"] <= BUBBLE_OUT:
        what = f"Just outside {hub} today: the {ordinal(r['k'])} team out."
    else:
        return ""
    return f'<p class="note">{what} The field is the ratings\', not a prediction of the committee\'s.</p>'


def _table(head: list[str], rows: list[list[str]], left: int = 2) -> str:
    th = "".join(f"<th{' class=l' if i < left else ''}>{e(h)}</th>" for i, h in enumerate(head))
    tr = "".join("<tr>" + "".join(f"<td{' class=l' if i < left else ''}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="s-table-wrap"><table class="s-table static"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def _row(r: dict, place: str) -> list[str]:
    return [str(r["rank"]), link(r), e(r["conf"]), f"{r['w']}–{r['l']}", f"{r['top_w']}–{r['top_l']}", sgn(r["net"]), place]


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.0f}%"


def history(data: Path) -> str:
    """The past record by rule: each rank band's main-bracket teams and how far they went; the higher-rated team against
    the better seed. Empty without the file."""
    f = data / "tournament_history.json"
    if not f.exists():
        return ""
    h = json.loads(f.read_text(encoding="utf-8"))
    first, last = h["seasons"][0], h["seasons"][-1]
    band = lambda b: f"{b['lo']}–{b['hi']}" if b["hi"] < 400 else f"{b['lo']} or lower"  # noqa: E731
    rows = [[band(b), str(b["teams"]), f"{b['won_one']} ({pct(b['won_one'], b['teams'])})", f"{b['sweet16']} ({pct(b['sweet16'], b['teams'])})",
             f"{b['final4']} ({pct(b['final4'], b['teams'])})", str(b["titles"])] for b in h["bands"]]
    r, s = h["higher_rated_won"] / h["rated_games"], h["better_seed_won"] / h["seeded_games"]
    than = "about as often as" if abs(r - s) < 0.03 else "more often than" if r > s else "less often than"
    return ('<h2 id="history">How teams rated like these have done</h2>'
            f"<p>In the {first} to {last} tournaments, the team the ratings rated higher on the morning of the first game won "
            f"{h['higher_rated_won']} of {h['rated_games']} games in the 64-team bracket ({pct(h['higher_rated_won'], h['rated_games'])}); "
            f"the better seed won {h['better_seed_won']} of the {h['seeded_games']} with different seeds ({pct(h['better_seed_won'], h['seeded_games'])}). "
            f"The ratings picked winners {than} the committee's seeds. Four tournaments are a small sample: a band of 16 teams "
            "moves by several points with one team's run.</p>"
            + _table(["Rank", "Teams", "Won a game", "Sweet 16", "Final Four", "Titles"], rows, left=1)
            + f'<p class="caption">Every team in the 64-team bracket of the {first} to {last} tournaments ({h["bracket_teams"]}), by its rank '
            "in the ratings on the morning of the tournament's first game, and how far it went. First Four games are not counted. "
            f"The {last + 1} tournament is held back: it is the test of the bracket forecasts coming in March.</p>")


def build(data: Path) -> list[dict]:
    f = field(data)
    if not f:
        return []
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    season, label, through = f["season"], meta["season_label"], f["through"]
    name, status = model(data)
    at = sorted((r for r in f["teams"].values() if r["how"] == "at-large"), key=lambda r: r["k"])
    out = sorted((r for r in f["teams"].values() if r["how"] == "out"), key=lambda r: r["k"])
    last_in, first_out = at[-BUBBLE_IN:], out[:BUBBLE_OUT]
    best, n = f["field"][0], len(f["field"])
    and_list = lambda xs: ", ".join(xs[:-1]) + f" and {xs[-1]}" if len(xs) > 1 else "".join(xs)  # noqa: E731
    summary = (f"If the {season} NCAA tournament field were picked by Sparvi's ratings today, {link(best)} would be the first team in. "
               f"The last {WORD[BUBBLE_IN]} at-large teams in would be {and_list([link(r) for r in last_in])}; the first {WORD[BUBBLE_IN]} out, "
               f"{and_list([link(r) for r in first_out[:BUBBLE_IN]])}. Ratings through {e(long_day(through))}, refit each morning.")
    head = ["Rank", "Team", "Conference", "Record", f"Vs. top {TOP}", "Sparvi Rating", "In as"]
    rows = [_row(r, "Best in conference" if r["how"] == "leader" else "At-large") for r in f["field"]]
    bubble = ([_row(r, f"Last {WORD[BUBBLE_IN]} in") for r in last_in] + [_row(r, f"{ordinal(r['k'])} out") for r in first_out])
    body = (f'<p class="kicker">College basketball · {e(label)}</p>'
            f'<p class="page-summary">{summary}</p>'
            '<p class="note"><a href="/cbb/tools/team-ratings.html">Team ratings</a> · <a href="/cbb/tools/matchup.html">Matchup tool</a> · '
            '<a href="/cbb/conferences/">Conferences</a> · <a href="/cbb/">College basketball</a></p>'
            '<h2 id="bubble">The bubble</h2>'
            + _table(head, bubble)
            + f'<p class="caption">The last {WORD[BUBBLE_IN]} at-large teams in the ratings\' field and the first {WORD[BUBBLE_OUT]} out, in order of '
            "Sparvi Rating. A conference's best-rated team is in whatever its rank, so a team can be out while a lower-rated team is in.</p>"
            f'<h2 id="field">The field: {n} teams</h2>'
            + _table(head, rows)
            + f'<p class="caption">{f["n_conf"]} teams are their conference\'s best-rated team; the other {f["n_at"]} are the best-rated of '
            f"the rest. Rank is the team's place among all {f['n_teams']} Division I teams by Sparvi Rating, the points per 100 possessions it "
            f"is better than an average team. Vs. top {TOP} is its record against teams ranked in the top {TOP} today.</p>"
            + history(data)
            + '<h2 id="how">How the field is chosen</h2>'
            "<p>One team from each conference: the one the ratings rate highest, standing in for the conference's champion, who gets the "
            "automatic bid. Then the best-rated teams left, until the field is full. The committee does not pick this way: it weighs "
            "results, its own NET ranking and other measures, and seeds the field too. This page is what the ratings say about the teams' "
            "strength today, not a forecast of Selection Sunday.</p>"
            '<details class="method"><summary>Method notes</summary>'
            f"<p><strong>The rating.</strong> {e(name)} ({e(status)}). Offense, defense and tempo are fitted to every game between two "
            "Division I teams, with a prior from last season that fades as games are played; the "
            '<a href="/cbb/tools/team-ratings.html#method">ratings page</a> explains it.</p>'
            "<p><strong>What it leaves out.</strong> Conference tournaments, which decide most automatic bids; whether a team is eligible "
            "(a school still moving up to Division I, or under a postseason ban, cannot be picked); injuries; and everything the "
            "committee weighs beyond strength. Early in the season the prior from last season carries much of each rating.</p>"
            "<p><strong>Data.</strong> Data provided by "
            '<a href="https://collegebasketballdata.com">CollegeBasketballData.com</a>.</p></details>')
    desc = (f"The {FIELD_SIZE} teams Sparvi's college basketball ratings would put in the {season} NCAA tournament today: "
            "each conference's best, the at-large teams and the bubble.")
    return [{"path": PATH, "title": f"NCAA tournament {season}: the field by the ratings", "h1": f"The {season} NCAA tournament field, by the ratings",
             "desc": desc, "body": body,
             "og": {"title": "The NCAA tournament field, by the ratings", "kicker": f"College basketball · {label}",
                    "sub": f"The {FIELD_SIZE} teams the ratings would pick today.",
                    "stats": [("First in", best["team"]), ("Last in", last_in[-1]["team"] if last_in else "—")]}}]
