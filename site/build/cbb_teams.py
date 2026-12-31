"""Static college basketball team pages (CBB-PAGES-1b; PLAN-seo S2). Called by player_pages.py, which owns the shell.

- /cbb/teams/<slug>/: one page per Division I team: its rating and ranks this morning, its results, and the games
  still on its schedule, as plain HTML. Every opponent in Division I links to its own page.
- /cbb/teams/: every team by conference, with its record and net-rating rank.

Reads site/data/cbb (written by cbb/export_site_data.py). No charts and no forecasts here. Summaries are built by
rule (tests/test_team_pages.py checks their numbers are on the page). Standard library only (Quarto post-render).
"""
from __future__ import annotations

import datetime
import html
import json
from pathlib import Path

import jsonld

PREFIX = "cbb/teams/"
PLAYER_PREFIX = "cbb/players/"       # the player pages (cbb_players.py, which imports this module)
SITE_WORD = {"H": "Home", "A": "Away", "N": "Neutral"}
TITLE_BUDGET = 60 - len(" – Sparvi")


def e(x) -> str:
    return html.escape(str(x), quote=True)


def sgn(v: float) -> str:
    return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.1f}"


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def day(iso: str) -> str:
    d = datetime.date.fromisoformat(iso)
    return f"{d.strftime('%b')} {d.day}"


def long_day(iso: str) -> str:
    d = datetime.date.fromisoformat(iso)
    return f"{d.strftime('%B')} {d.day}, {d.year}"


def path(slug: str) -> str:
    return f"{PREFIX}{slug}"


def _table(head: list[str], rows: list[list[str]]) -> str:
    th = "".join(f"<th{' class=l' if i < 2 else ''}>{e(h)}</th>" for i, h in enumerate(head))
    tr = "".join("<tr>" + "".join(f"<td{' class=l' if i < 2 else ''}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="s-table-wrap"><table class="s-table static"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def summary(t: dict, n: int, label: str, through: str) -> str:
    """By rule: record, net rating and rank, then the stronger side of the ball by rank."""
    side = ("offense", t["off"], t["off_rank"]) if t["off_rank"] <= t["def_rank"] else ("defense", t["def"], t["def_rank"])
    return (f"{t['team']} ({t['conf']}) is {t['w']}–{t['l']} in {label} through {long_day(through)}. Its Sparvi Rating is {sgn(t['net'])} "
            f"points per 100 possessions against an average Division I team, {ordinal(t['rank'])} of {n}. "
            f"Its {side[0]} ranks higher: {sgn(side[1])}, {ordinal(side[2])}.")


def rank_line(t: dict, n: int, ap_date: str | None) -> str:
    """The ranks a search for this team's ranking is after, each labeled with whose it is: "AP #19 (Nov 30) · Sparvi
    rating #12 of 365". The source has no NCAA NET ranking, so none is shown."""
    ours = f"Sparvi rating #{t['rank']} of {n}"
    if ap_date is None:
        return ours
    return (f"AP #{t['ap']} ({day(ap_date)})" if t.get("ap") else f"AP: not ranked ({day(ap_date)})") + " · " + ours


def poll_sentence(t: dict, ap_date: str | None) -> str:
    """One sentence, by rule, setting the AP rank beside Sparvi's; empty before the season's first poll."""
    if ap_date is None:
        return ""
    ap, rank = t.get("ap"), t["rank"]
    if not ap:
        return (f"It is not in the AP Top 25 of {long_day(ap_date)}" + (f"; the Sparvi Rating has it {ordinal(rank)}." if rank <= 25 else "."))
    k = abs(ap - rank)
    gap = "the same place" if k == 0 else f"{k} place{'s' if k > 1 else ''} {'higher' if rank < ap else 'lower'}"
    return f"The AP poll of {long_day(ap_date)} ranks it {ordinal(ap)}; the Sparvi Rating has it {ordinal(rank)}, {gap}."


def titles(t: dict, label: str, n: int, ap_date: str | None = None) -> tuple[str, str]:
    """Title: the team and what people search for it (its ranking), then the answer and the season (GSC-2, Dec 2026: lead
    with the search's words, then the number that answers it). The rank is Sparvi's, never the NCAA's NET: the site's
    name follows every title, and the description says whose rating it is. Before a game, the words alone.
    Description: its current numbers."""
    name = t["team"]
    rk = f"{ordinal(t['rank'])} of {n}"
    played = [f"{name} basketball ranking: {rk}, {t['w']}–{t['l']}, {label}", f"{name} basketball ranking: {rk} in {label}",
              f"{name} basketball ranking, {label}: {ordinal(t['rank'])}", f"{name} basketball {label}: {rk}, {t['w']}–{t['l']}", f"{name} basketball {label}: {rk}"] if t["w"] + t["l"] else []
    opts = [*played, f"{name} basketball ranking and ratings, {label}", f"{name} basketball ranking, {label}", f"{name} basketball {label}", name]
    title = next(x for x in opts if len(x) <= TITLE_BUDGET)
    lead = f"{name} is {t['w']}–{t['l']} in {label}: {ordinal(t['rank'])} of {n} in the Sparvi Rating ({sgn(t['net'])})"
    poll = "" if ap_date is None else f", No. {t['ap']} in the AP poll" if t.get("ap") else ", not in the AP Top 25"
    sides = f". Offense {ordinal(t['off_rank'])}, defense {ordinal(t['def_rank'])}" if t["w"] + t["l"] else ""
    descs = [lead + poll + sides + tail for tail in (". Every result and the games still to play.", ". Results and schedule.", ".")] if sides else []
    descs += [lead + poll + tail for tail in (". Offense, defense and tempo, every result and the games still to play.",
                                             ". Ratings, every result and the schedule still to play.", ". Ratings, results and schedule.", ".")]
    descs.append(f"{name} men's basketball {label}: ratings with Division I ranks, tempo, every result so far, and the games still on the schedule.")
    return title, next((x for x in descs if 120 <= len(x) <= 155), descs[-1])


def conf_link(conf: str, text: str | None = None) -> str:
    """A link to the conference's page (cbb_conferences.py, which imports this module: hence the import here)."""
    import cbb_conferences as cc
    return cc.link(conf, text)


PLAYERS_SHOWN = 15            # by minutes; a deeper bench is counted in the note
MIN_ATTEMPTS = 10             # a shooting percentage on fewer tries is left out
F = {k: i for i, k in enumerate(["id", "name", "pos", "g", "gs", "min", "pts", "reb", "ast", "stl", "blk", "tov", "fgm", "fga", "tpm", "tpa", "ftm", "fta"])}


def per_game(p: list, k: str) -> str:
    return f"{p[F[k]] / p[F['g']]:.1f}"


def shot_pct(p: list, made: str, tried: str) -> str:
    return "—" if p[F[tried]] < MIN_ATTEMPTS else f"{100 * p[F[made]] / p[F[tried]]:.1f}%"


LEADS = {"pts": "points", "reb": "rebounds", "ast": "assists"}


def leading(players: list[list]) -> dict[str, list]:
    """{stat: the player who leads the team in it per game}, among players in at least half of the games its busiest
    player has played (so one big night off the bench leads nothing)."""
    need = max(p[F["g"]] for p in players) / 2
    pool = [p for p in players if p[F["g"]] >= need]
    return {k: max(pool, key=lambda p: (p[F[k]] / p[F["g"]], -p[F["id"]])) for k in LEADS}


def leaders(players: list[list]) -> str:
    """One sentence naming who leads the team in points, rebounds and assists a game, among players in at least half
    of the games its busiest player has played (so one big night off the bench leads nothing)."""
    if not players:
        return ""
    top = leading(players)
    said = [(top[k][F["name"]], f"{per_game(top[k], k)} {word}") for k, word in LEADS.items()]
    by: dict[str, list[str]] = {}
    for name, what in said:
        by.setdefault(name, []).append(what)
    join = lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]   # noqa: E731
    return "Per game: " + "; ".join(f"{name} leads the team with {join(xs)}" for name, xs in by.items()) + "."


def players_html(players: list[list] | None, through: str, links: dict | None = None) -> str:
    """The team's players this season (CBB-ROSTER): who leads it, then each player's games, starts and per-game line and
    shooting, most minutes first. Nothing when the file has no players for the team (before its first game)."""
    if not players:
        return ""
    shown = players[:PLAYERS_SHOWN]
    links = links or {}
    who = lambda p: f'<a href="/{PLAYER_PREFIX}{links[str(p[F["id"]])]}/">{e(p[F["name"]])}</a>' if str(p[F["id"]]) in links else e(p[F["name"]])   # noqa: E731
    rows = [[who(p), e(p[F["pos"]] or "—"), str(p[F["g"]]), str(p[F["gs"]]), per_game(p, "min"), per_game(p, "pts"), per_game(p, "reb"),
             per_game(p, "ast"), shot_pct(p, "fgm", "fga"), shot_pct(p, "tpm", "tpa"), shot_pct(p, "ftm", "fta")] for p in shown]
    more = len(players) - len(shown)
    return (f'<h2 id="players">Players</h2><p>{e(leaders(players))}</p>'
            + _table(["Player", "Pos", "G", "GS", "Min", "Pts", "Reb", "Ast", "FG%", "3P%", "FT%"], rows)
            + f'<p class="note">Per game, through {e(long_day(through))}, most minutes first'
            + (f" ({more} more {'has' if more == 1 else 'have'} played)" if more > 0 else "")
            + f". G is games played and GS games started. A shooting percentage is left out under {MIN_ATTEMPTS} attempts. "
            "Season totals from the box scores; a player appears once he has played.</p>")


def opp_link(g: list, slugs: dict) -> str:
    opp, name = g[1], g[2]
    return f'<a href="/{path(slugs[opp])}/">{e(name)}</a>' if opp in slugs else e(name)


WHERE = {"H": ("at home", "a"), "A": ("away", "b"), "N": ("on a neutral court", "n")}


def next_game(t: dict, ahead: list, slugs: dict) -> str:
    """HAB-3: the team's next scheduled game against a Division I team, linking the opponent and the matchup tool set
    to that game (the forecast is the tool's own, so the page and the tool never disagree). Empty when there is none."""
    g = next((g for g in ahead if g[4] == "scheduled" and g[1] in slugs), None)
    if g is None:
        return ""
    where, site = WHERE.get(g[3], WHERE["N"])
    tool = f"/cbb/tools/matchup.html?a={t['slug']}&amp;b={slugs[g[1]]}&amp;site={site}"
    return (f'<p class="next-step"><strong>Next game:</strong> {e(day(g[0]))} against {opp_link(g, slugs)}, {where}. '
            f'<a href="{tool}">The forecast for this game</a></p>')


FORM_MIN = 4              # finished games before a page says anything about its results
STREAK_MIN = 3


def results_line(played: list, slugs: dict, ranks: dict | None) -> str:
    """A paragraph from the team's own results (REV-18d): its record by site, its run of wins or losses when it is
    STREAK_MIN long, and with `ranks` ({team id: today's rank in the Sparvi Rating}) its best win and worst loss by the
    opponent's rank. Only games with a score count. Empty under FORM_MIN of them."""
    done = [g for g in played if g[4] == "final"]
    if len(done) < FORM_MIN:
        return ""
    won = lambda g: g[5] > g[6]  # noqa: E731
    parts = []
    for site, where in (("H", "at home"), ("A", "away"), ("N", "on neutral courts")):
        mine = [g for g in done if g[3] == site]
        if mine:
            parts.append(f"{sum(map(won, mine))}–{sum(not won(g) for g in mine)} {where}")
    out = ["It is " + (parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]) + "."]
    run = 1
    while run < len(done) and won(done[-run - 1]) == won(done[-1]):
        run += 1
    if run >= STREAK_MIN:
        out.append(f"It has {'won' if won(done[-1]) else 'lost'} its last {run}." if run < len(done) else
                   f"It has {'won' if won(done[-1]) else 'lost'} every game.")

    def said(g: list) -> str:
        return (f"{opp_link(g, slugs)} (now {ordinal(ranks[g[1]])} in the Sparvi Rating), {g[5]}–{g[6]} "
                f"{WHERE.get(g[3], WHERE['N'])[0]} on {e(day(g[0]))}")
    rated = [g for g in done if ranks and g[1] in ranks]
    wins, losses = [g for g in rated if won(g)], [g for g in rated if not won(g)]
    if wins:
        only = len(wins) == sum(map(won, done)) == 1
        out.append(f"Its {'only win is' if only else 'best win by the opponent’s rating is'} over {said(min(wins, key=lambda g: ranks[g[1]]))}.")
    if losses:
        only = len(losses) == sum(not won(g) for g in done) == 1
        out.append(f"Its {'only loss is' if only else 'worst loss by the same measure is' if wins else 'worst loss by the opponent’s rating is'} to {said(max(losses, key=lambda g: ranks[g[1]]))}.")
    return '<p class="team-form">' + " ".join(out) + "</p>"


def newyear_line(doc: dict | None, t: dict) -> str:
    """CBB-NONCONF: where the team's record and its rating each place it in its conference, and what a difference that
    large has meant in conference play. `doc` is nonconf.json, absent until the first export after it shipped; its
    table is remade each morning until January 1 and kept from then, so the line says which day it describes."""
    now = (doc or {}).get("now", {})
    row = next((r for r in now.get("teams", []) if r["slug"] == t["slug"]), None)
    if row is None:
        return ""
    when = "On New Year’s morning" if now["frozen"] else f"Through {long_day(now['through'])}"
    was = "ranked" if now["frozen"] else "ranks"
    places = f"{e(when)}, {e(t['team'])}'s record {was} it <strong>{ordinal(row['rec_rank'])}</strong> of {row['of']} in the {e(row['conf'])} and its rating <strong>{ordinal(row['rate_rank'])}</strong>."
    over, _, under = doc["bands"]["fit"]
    link = '<a href="/cbb/nonconference-record/">What January 1 says about conference play</a>.'
    if abs(row["gap"]) < doc["gap"]:
        return f"<p>{places[:-1]}, within {doc['gap'] - 1} places of each other, as for most teams. {link}</p>"
    band, side = (over, "higher") if row["gap"] > 0 else (under, "lower")
    where = "below" if band["d_conf_margin"] < 0 else "above"
    return (f"<p>{places} From {e(doc['fit_label'])}, teams whose record ranked them {doc['gap']} or more places {side} than their rating "
            f"finished {abs(band['d_conf_margin']):.1f} points a game {where} their conference's average in conference play. {link}</p>")


def close_line(doc: dict | None, t: dict) -> str:
    """CBB-CLOSE: the team's record this season in close games, and what past teams with a record like it did in their
    close games afterwards. `doc` is close.json, absent until the first export after it shipped."""
    now = (doc or {}).get("now", {})
    row = next((r for r in now.get("teams", []) if r["slug"] == t["slug"]), None)
    if row is None or row["cw"] + row["cl"] == 0:
        return ""
    n = row["cw"] + row["cl"]
    link = '<a href="/cbb/close-games/">Do close-game records carry over?</a>'
    said = f"Through {long_day(now['through'])}, {e(t['team'])} is <strong>{row['cw']}–{row['cl']}</strong> in games decided by {doc['close']} points or fewer."
    hi, _, lo = doc["bands"]["fit"]
    share = row["cw"] / n
    band = hi if share >= 0.75 else lo if share <= 0.25 else None
    if n < now["min"] or band is None:
        return f"<p>{said} A record in close games has said little about the next one. {link}</p>"
    return (f"<p>{said} From {e(doc['fit_label'])}, teams that had won {100 * band['before']['share']:.0f}% of their close games by February 1 "
            f"won {100 * band['after']['share']:.0f}% of them from then on. {link}</p>")


def body(t: dict, games: list, slugs: dict, mates: list[dict], n: int, label: str, through: str, ap_date: str | None = None,
         players: list[list] | None = None, links: dict | None = None, tournament_line: str = "", race_line: str = "",
         ranks: dict | None = None, newyear: str = "", schedule: str = "") -> str:
    played = [g for g in games if g[4] in ("final", "no score")]
    ahead = [g for g in games if g[4] in ("scheduled", "postponed")]
    out = [f'<p class="kicker">{e(label)} · {conf_link(t["conf"])}</p>',
           f'<p class="rank-line">{e(rank_line(t, n, ap_date))}</p>',
           f'<p class="page-summary">{e(" ".join(x for x in (summary(t, n, label, through), poll_sentence(t, ap_date)) if x))}</p>',
           results_line(played, slugs, ranks),
           schedule,
           next_game(t, ahead, slugs),
           '<p class="note"><a href="/cbb/tools/team-ratings.html">All team ratings</a> · <a href="/cbb/teams/">All teams</a> · '
           '<a href="/cbb/tools/matchup.html?a=' + t["slug"] + '">Match this team up</a> · '
           '<a href="/cbb/tools/team-ratings.html#method">How the ratings work</a></p>',
           "<h2>Ratings</h2>",
           _table(["Measure", "", "Rating", "Rank"],
                  [["Sparvi Rating", "Offense plus defense: points per 100 possessions better than an average team", sgn(t["net"]), f"{t['rank']} of {n}"],
                   ["Offense", "Points scored above average per 100 possessions", sgn(t["off"]), f"{t['off_rank']} of {n}"],
                   ["Defense", "Points prevented above average per 100 possessions", sgn(t["def"]), f"{t['def_rank']} of {n}"],
                   ["Tempo", "Possessions per 40 minutes against an average opponent", f"{t['tempo']:.1f}", "—"]]),
           race_line,
           newyear,
           tournament_line,
           players_html(players, through, links)]
    if played:
        rows = []
        for g in played:
            res = "Score not recorded" if g[4] == "no score" else f"{'W' if g[5] > g[6] else 'L'} {g[5]}–{g[6]}"
            rows.append([e(day(g[0])), opp_link(g, slugs), SITE_WORD[g[3]], res])
        out += [f"<h2>Results ({t['w']}–{t['l']})</h2>", _table(["Date", "Opponent", "Site", "Result"], rows)]
    if ahead:
        rows = [[e(day(g[0])), opp_link(g, slugs), SITE_WORD[g[3]], "Postponed" if g[4] == "postponed" else ""] for g in ahead]
        out += [f"<h2>Still to play ({len(ahead)})</h2>", _table(["Date", "Opponent", "Site", ""], rows),
                '<p class="note">The regular-season schedule as the source lists it today. Conference tournament and postseason '
                "games appear once they are set.</p>"]
    if mates:
        out.append(f'<h2>{e(t["conf"])}</h2><p class="note">{conf_link(t["conf"], "Standings and ratings for the conference")}</p>'
                   '<ul class="team-index">' + "".join(
            f'<li><a href="/{path(m["slug"])}/">{e(m["team"])}</a> <span class="muted">{m["w"]}–{m["l"]} · {ordinal(m["rank"])} in the Sparvi Rating</span></li>'
            for m in mates) + "</ul>")
    if ap_date:
        out.append(f'<p class="note">The AP rank is the Associated Press Top 25 of {e(long_day(ap_date))}, a weekly vote of writers and '
                   "broadcasters; it is shown for comparison and is not part of the rating. Sparvi's rank is this team's place among all "
                   f"{n} Division I teams by Sparvi Rating.</p>")
    out.append(f'<p class="note">Ratings and records run through the games of {e(long_day(through))} and are refit each morning. '
               f"The ratings count games between two Division I teams with possessions recorded ({t['games']} of this team's games so far); "
               "the record counts every game with a score. Opponents outside Division I have no page. "
               'Data provided by <a href="https://collegebasketballdata.com">CollegeBasketballData.com</a>.</p>')
    return "\n".join(out)


def build(data: Path) -> list[dict]:
    """Every team page as {path, title, h1, desc, body, ld, og}, plus the index (path 'cbb/teams')."""
    ratings = json.loads((data / "ratings.json").read_text(encoding="utf-8"))
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    games = json.loads((data / "team_games.json").read_text(encoding="utf-8"))["teams"]
    teams = sorted(ratings["teams"], key=lambda t: t["team"])
    pf = data / "team_players.json"                 # CBB-ROSTER: absent until the first morning's export after it shipped
    players = json.loads(pf.read_text(encoding="utf-8"))["teams"] if pf.exists() else {}
    uf = data / "player_urls.json"                  # CBB-PLAYERS: a player with a page of his own is linked to it
    links = {k: v[-1] for k, v in json.loads(uf.read_text(encoding="utf-8")).items()} if uf.exists() else {}
    n, label, through, ap_date = len(teams), meta["season_label"], ratings["through"], ratings.get("ap_date")
    slugs = {t["id"]: t["slug"] for t in teams}
    ranks = {t["id"]: t["rank"] for t in teams}
    from cbb_tournament import field, team_line          # REV-8: the ratings' tournament field (imports nothing from here)
    tfield = field(data)
    import cbb_conferences as cc                        # CBB-CONF-RACE (both import this module; loaded by now)
    import cbb_races as cr
    races = cr.load(data)
    import cbb_schedule as cs                           # CBB-SOS (imports this module; loaded by now)
    sched = cs.load(data)
    nf = data / "nonconf.json"                      # CBB-NONCONF: absent until the first morning's export after it shipped
    nonconf = json.loads(nf.read_text(encoding="utf-8")) if nf.exists() else None
    cf = data / "close.json"                        # CBB-CLOSE: absent until the first export after it shipped
    close = json.loads(cf.read_text(encoding="utf-8")) if cf.exists() else None
    by_conf: dict[str, list[dict]] = {}
    for t in teams:
        by_conf.setdefault(t["conf"], []).append(t)
    pages = []
    for t in teams:
        title, desc = titles(t, label, n, ap_date)
        mates = sorted((m for m in by_conf[t["conf"]] if m["id"] != t["id"]), key=lambda m: m["rank"])
        u = f"{jsonld.BASE}{path(t['slug'])}/"
        pages.append({"path": path(t["slug"]), "title": title, "h1": f"{t['team']} basketball", "desc": desc,
                      "body": body(t, games.get(str(t["id"]), []), slugs, mates, n, label, through, ap_date, players.get(str(t["id"])), links,
                                   team_line(tfield, t["id"]), cr.team_line(races, t, cc.name(t["conf"]), f"/{cc.path(t['conf'])}/"), ranks,
                                   newyear_line(nonconf, t) + close_line(close, t), schedule=cs.team_line(sched, t)),
                      "ld": jsonld.sports_team(u, t["team"], "Basketball", t["conf"]),
                      "og": {"title": t["team"], "kicker": f"College basketball · {label}", "sub": f"{t['conf']} · {t['w']}–{t['l']}",
                             "stats": [("Sparvi Rating", sgn(t["net"])), ("Rank", f"{t['rank']} of {n}")]}})
    blocks = "".join(
        f"<h2>{conf_link(conf)}</h2><ul class=\"team-index\">" + "".join(
            f'<li><a href="/{path(t["slug"])}/">{e(t["team"])}</a> <span class="muted">{t["w"]}–{t["l"]} · {ordinal(t["rank"])} in the Sparvi Rating</span></li>'
            for t in sorted(ts, key=lambda t: t["rank"])) + "</ul>"
        for conf, ts in sorted(by_conf.items()))
    pages.append({"path": PREFIX.rstrip("/"), "title": f"College basketball teams {label}", "h1": "College basketball teams",
                  "desc": f"Every Division I men's basketball team in {label} by conference, with its record and net-rating rank, "
                          "and a page of ratings and results for each.",
                  "og": {"title": "College basketball teams", "kicker": f"College basketball · {label}",
                         "sub": f"All {n} Division I teams by conference, with ratings and results."},
                  "body": f'<p>All {n} Division I men\'s teams, by conference, in order of Sparvi Rating through {e(long_day(through))}. '
                          'Each team has a page with its ratings and results; the '
                          '<a href="/cbb/tools/team-ratings.html">ratings table</a> compares them all, and each conference has a page of '
                          '<a href="/cbb/conferences/">standings and ratings</a>.</p>' + blocks})
    return pages
