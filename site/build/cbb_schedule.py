"""Static college basketball strength-of-schedule page (CBB-SOS; PLAN-seo S2). Called by player_pages.py, which owns
the shell, and by cbb_teams.py for each team page's line.

- /cbb/strength-of-schedule/: every Division I team's schedule so far and the games it has left, hardest first.
- `team_line`: the same for one team, on its page.

Everything is worked out here from site/data/cbb/ratings.json, team_games.json and meta.json (written by the export):
nothing new is exported. A game's difficulty is the opponent's Sparvi Rating this morning, moved by home court for
where the game is played: `expected` in static_pages/cbb.py gives a margin per 100 possessions of a.net - b.net plus or
minus twice the league's home-court term, and this is the part of that margin that does not depend on the team itself.
An opponent outside Division I has no rating and is left out, and counted. Sentences are written by rule. Standard
library only (Quarto post-render).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cbb_teams as ct
from cbb_teams import TITLE_BUDGET, e, long_day, ordinal, sgn

PATH = "cbb/strength-of-schedule"
MIN_PLAYED = 5                 # rated games played before a team's schedule so far is ranked
HARDER = {"H": -1.0, "A": 1.0, "N": 0.0}       # the home-court term's sign for the team whose schedule this is
PLAYED, LEFT = ("final", "no score"), ("scheduled",)
CREDIT = 'Data provided by <a href="https://collegebasketballdata.com">CollegeBasketballData.com</a>.'


def difficulty(opp: dict, site: str, league: dict) -> float:
    """How hard the game is for any team, in points per 100 possessions: the opponent's net rating, plus home court
    where the opponent hosts and less it where the opponent visits."""
    return opp["net"] + 2 * league["home_court"] * HARDER[site]


def average_team_wins(opp: dict, site: str, league: dict) -> float:
    """The chance an average Division I team (rated zero, at the league's tempo) wins this game, by the matchup tool's rule."""
    margin = -opp["tempo"] * difficulty(opp, site, league) / 100
    return 0.5 * (1 + math.erf(margin / (league["margin_sd"] * math.sqrt(2))))


def _ranked(rows: list[dict], key: str, rank: str) -> None:
    """1 is the hardest. Teams without a value get no rank; ties share the higher place."""
    have = sorted((r for r in rows if r[key] is not None), key=lambda r: -r[key])
    for i, r in enumerate(have):
        r[rank] = have[i - 1][rank] if i and abs(have[i - 1][key] - r[key]) < 1e-9 else i + 1


def schedules(ratings: dict, games: dict, league: dict) -> list[dict]:
    """One row a team: {id, slug, team, conf, w, l, played, so_far, avg_wins, wins, above, unrated, left, ahead,
    rank, left_rank, n}. `played` and `left` count games against rated opponents; `so_far` and `ahead` are their mean
    difficulty (None below MIN_PLAYED played, or with none left); `wins` and `avg_wins` are over the games with a score."""
    by_id = {t["id"]: t for t in ratings["teams"]}
    rows = []
    for t in ratings["teams"]:
        mine = games.get(str(t["id"]), [])
        done = [(by_id[g[1]], g) for g in mine if g[4] in PLAYED and g[1] in by_id]
        todo = [(by_id[g[1]], g) for g in mine if g[4] in LEFT and g[1] in by_id]
        scored = [(o, g) for o, g in done if g[4] == "final"]
        avg = sum(average_team_wins(o, g[3], league) for o, g in scored)
        wins = sum(g[5] > g[6] for _, g in scored)
        rows.append({
            "id": t["id"], "slug": t["slug"], "team": t["team"], "conf": t["conf"], "w": t["w"], "l": t["l"],
            "played": len(done), "scored": len(scored), "unrated": sum(g[4] in PLAYED and g[1] not in by_id for g in mine),
            "so_far": sum(difficulty(o, g[3], league) for o, g in done) / len(done) if len(done) >= MIN_PLAYED else None,
            "avg_wins": avg, "wins": wins, "above": wins - avg if len(done) >= MIN_PLAYED else None,
            "left": len(todo), "ahead": sum(difficulty(o, g[3], league) for o, g in todo) / len(todo) if todo else None,
            "rank": None, "left_rank": None})
    _ranked(rows, "so_far", "rank")
    _ranked(rows, "ahead", "left_rank")
    for r in rows:
        r["n"] = sum(x["rank"] is not None for x in rows)
        r["left_n"] = sum(x["left_rank"] is not None for x in rows)
    return rows


def load(data: Path) -> dict | None:
    """{rows, through, label}, or None before the games file exists."""
    if not (data / "team_games.json").exists():
        return None
    ratings = json.loads((data / "ratings.json").read_text(encoding="utf-8"))
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    games = json.loads((data / "team_games.json").read_text(encoding="utf-8"))["teams"]
    return {"rows": schedules(ratings, games, meta["matchup"]), "through": ratings["through"], "label": meta["season_label"]}


def _place(rank: int) -> str:
    return "hardest" if rank == 1 else f"{ordinal(rank)} hardest"


def team_line(sched: dict | None, t: dict) -> str:
    """The team page's line: its schedule so far and the games left, each with its place in Division I."""
    r = next((x for x in (sched or {}).get("rows", []) if x["id"] == t["id"]), None)
    if r is None or r["rank"] is None:
        return ""
    out = (f'<p>{e(t["team"])} has played the <strong>{_place(r["rank"])}</strong> schedule of {r["n"]} Division I teams: over '
           f'{r["played"]} games, its opponents average {sgn(r["so_far"])} points per 100 possessions against an average team, after home court. '
           f'An average team would have won about {r["avg_wins"]:.1f} of {"them" if r["scored"] == r["played"] else f"the {r['scored']} with a score"}; '
           f'{e(t["team"])} won {r["wins"]}.')
    if r["left_rank"] is not None:
        out += f' Its {r["left"]} games left are the {_place(r["left_rank"])} ({sgn(r["ahead"])}).'
    return out + f' <a href="/{PATH}/">Strength of schedule, every team</a>.</p>'


def _k(v: float | None, lo: float = -100.0) -> str:
    """A sort key the table sorter reads as a number: every value moved to be positive."""
    return f"{(v if v is not None else lo) - lo:09.3f}"


def _cell(text: str, k: str | None = None, left: bool = False) -> str:
    return f"<td{' class=l' if left else ''}{f' data-k={k}' if k else ''}>{text}</td>"


def table(rows: list[dict]) -> str:
    head = ["Rank", "Team", "Conference", "Record", "Schedule so far", "Average team's wins", "Wins above that", "Games left", "Schedule left", "Rank, left"]
    th = "".join(f'<th{' class="l"' if i in (1, 2) else ""}{' class="sorted asc" aria-sort="ascending"' if i == 0 else ""} scope="col">{e(h)}</th>'
                 for i, h in enumerate(head))
    last = max(len(rows), 1) + 1
    tr = "".join(
        "<tr>" + _cell(str(r["rank"]) if r["rank"] else "—", _k(r["rank"] or last, 0))
        + _cell(f'<a href="/{ct.path(r["slug"])}/">{e(r["team"])}</a>', left=True) + _cell(ct.conf_link(r["conf"]), left=True)
        + _cell(f'{r["w"]}–{r["l"]}', _k(r["w"] / max(r["w"] + r["l"], 1), 0))
        + _cell(sgn(r["so_far"]) if r["so_far"] is not None else "—", _k(r["so_far"]))
        + _cell(f'{r["avg_wins"]:.1f} of {r["scored"]}' if r["so_far"] is not None else "—", _k(r["avg_wins"], 0))
        + _cell(sgn(r["above"]) if r["above"] is not None else "—", _k(r["above"]))
        + _cell(str(r["left"]), _k(r["left"], 0))
        + _cell(sgn(r["ahead"]) if r["ahead"] is not None else "—", _k(r["ahead"]))
        + _cell(str(r["left_rank"]) if r["left_rank"] else "—", _k(r["left_rank"] or last, 0)) + "</tr>"
        for r in sorted(rows, key=lambda r: (r["rank"] or last, r["team"])))
    return ('<div class="s-table-wrap"><table class="s-table static sortable" id="sos"><thead><tr>' + th + f"</tr></thead><tbody>{tr}</tbody></table></div>"
            '<script defer src="/assets/js/sort-table.js"></script>')


def conferences(rows: list[dict]) -> str:
    """Each conference's teams' average schedule so far and left, hardest first, with the team that has played the hardest."""
    by: dict[str, list[dict]] = {}
    for r in rows:
        if r["so_far"] is not None:
            by.setdefault(r["conf"], []).append(r)
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    out = []
    for conf, ts in by.items():
        top = max(ts, key=lambda r: r["so_far"])
        left = [r["ahead"] for r in ts if r["ahead"] is not None]
        out.append((mean([r["so_far"] for r in ts]), [ct.conf_link(conf), str(len(ts)), sgn(mean([r["so_far"] for r in ts])),
                                                      sgn(mean(left)) if left else "—",
                                                      f'<a href="/{ct.path(top["slug"])}/">{e(top["team"])}</a> ({sgn(top["so_far"])})']))
    return ct._table(["Conference", "Teams", "Schedule so far", "Schedule left", "Hardest so far"], [r for _, r in sorted(out, key=lambda x: -x[0])])


def _names(rs: list[dict], key: str) -> str:
    parts = [f'<a href="/{ct.path(r["slug"])}/">{e(r["team"])}</a> ({sgn(r[key])})' for r in rs]
    return ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]


def build(data: Path) -> list[dict]:
    """The page as [{path, title, h1, desc, body, og}]; nothing until some team has a ranked schedule."""
    doc = load(data)
    if not doc:
        return []
    rows, label, through = doc["rows"], doc["label"], doc["through"]
    ranked = sorted((r for r in rows if r["rank"] is not None), key=lambda r: r["rank"])
    if len(ranked) < 10:
        return []
    n, hard, easy = len(ranked), ranked[0], ranked[-1]
    ahead = sorted((r for r in rows if r["left_rank"] is not None), key=lambda r: r["left_rank"])
    over = sorted(ranked, key=lambda r: -r["above"])
    unrated = sum(r["unrated"] for r in rows)
    title = f"College basketball strength of schedule {label}"
    summary = (f'{e(hard["team"])} has played the hardest schedule in Division I in {e(label)}: over {hard["played"]} games, its opponents average '
               f'{sgn(hard["so_far"])} points per 100 possessions better than an average team, after home court. {e(easy["team"])} has played the '
               f'easiest ({sgn(easy["so_far"])}).')
    if ahead:
        summary += f' {e(ahead[0]["team"])} has the hardest games left ({sgn(ahead[0]["ahead"])} over {ahead[0]["left"]} games).'
    body = [f'<p class="page-summary">{summary}</p>',
            '<p class="note"><a href="/cbb/tools/team-ratings.html">Team ratings</a> · <a href="/cbb/conferences/">Conferences</a> · '
            '<a href="/cbb/teams/">All teams</a> · <a href="/cbb/tools/matchup.html">Matchup tool</a></p>',
            f"<p>A record means little without the schedule behind it. Each of the {n} teams below is listed with how hard its games have been, "
            "what an average Division I team would have done against the same games in the same buildings, and how hard the games still on its "
            "schedule are. Select a column heading to sort by it.</p>",
            "<h2>The hardest and easiest so far</h2>",
            f"<p><strong>Hardest:</strong> {_names(ranked[:5], 'so_far')}.</p>",
            f"<p><strong>Easiest:</strong> {_names(ranked[:-6:-1], 'so_far')}.</p>",
            f"<p><strong>Most wins above an average team's against the same schedule:</strong> {_names(over[:5], 'above')}. "
            f"<strong>Fewest:</strong> {_names(over[:-6:-1], 'above')}.</p>"]
    if ahead:
        body.append(f"<p><strong>Hardest games left:</strong> {_names(ahead[:5], 'ahead')}. <strong>Easiest:</strong> {_names(ahead[:-6:-1], 'ahead')}.</p>")
    body += ["<h2>Every team</h2>", table(rows),
             "<h2>By conference</h2>",
             "<p>The average over each conference's teams. Before conference play these differ widely; by March the schedule left is mostly "
             "the conference itself.</p>", conferences(rows),
             "<h2>How to read it</h2>",
             '<p><strong>Schedule so far</strong> is the average, over the games a team has played, of the opponent\'s '
             '<a href="/cbb/tools/team-ratings.html">Sparvi Rating</a> this morning (points per 100 possessions better than an average team), '
             "moved by home court for where the game was: a road game is harder than the same opponent at home. A higher number is a harder "
             "schedule, and zero is a schedule of average teams on neutral floors. <strong>Schedule left</strong> is the same over the "
             "regular-season games still listed.</p>"
             "<p><strong>Average team's wins</strong> is how many of those games a team rated exactly average would be expected to have won, "
             'by the same rule the <a href="/cbb/tools/matchup.html">matchup tool</a> uses. <strong>Wins above that</strong> is the team\'s own '
             "wins less that number: what the record is worth once the schedule is taken out of it. It rewards winning the games played and "
             "ignores margins, so it is a measure of what a team has done and not of how good it is; the rating is the better guide to what "
             'comes next (<a href="/cbb/three-point-luck/">three-point luck</a> and close games both move a record).</p>',
             "<h2>What it can't tell you</h2>",
             "<p>Every opponent is rated as it stands today, so a team that has improved or slipped since a game was played counts at its "
             f"current strength. A team is ranked once it has played {MIN_PLAYED} games against rated opponents. Games against teams outside "
             f"Division I have no rating and are left out ({unrated} so far this season), which makes a schedule with several of them look "
             "a little harder than it was. An average hides its spread: two schedules with the same number can be one of steady opponents "
             "and one of a few very good teams among weak ones. The schedule left is the regular season as the source lists it today; "
             "conference tournament games are not in it.</p>",
             f'<p class="note">Through the games of {e(long_day(through))}; remade each morning with the ratings. {CREDIT} '
             "Sparvi is not affiliated with the NCAA, any conference, or any school.</p>"]
    assert len(title) <= TITLE_BUDGET, title
    return [{"path": PATH, "title": title, "h1": "College basketball strength of schedule",
             "desc": f"Strength of schedule for all {n} Division I men's basketball teams in {label}: games played, games left, and wins above an average team's.",
             "og": {"title": "Strength of schedule", "kicker": f"College basketball · {label}", "sub": f"All {n} Division I teams, games played and games left."},
             "body": "\n".join(body)}]
