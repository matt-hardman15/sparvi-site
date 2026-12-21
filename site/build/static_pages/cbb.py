"""Static first paint for the college basketball tools (TRAFFIC-2): the default views of
site/cbb/tools/team-ratings.qmd and site/cbb/tools/matchup.qmd, from site/data/cbb."""
from __future__ import annotations

import math

from static_tools import ROWS, Static, esc, integer, link, load, long_date, num, pct, signed, signed_minus
from team_logos import img as logo

Z80 = 1.2815515655446004


def _team(t: dict) -> str:
    return link(f"/cbb/teams/{t['slug']}/", esc(t["team"]))


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _record(t: dict) -> str:
    return f"{t['w']}–{t['l']}"


def ratings() -> Static:
    """Default view: all of Division I, sorted by rank (the file's own order)."""
    d, meta = load("cbb/ratings.json"), load("cbb/meta.json")
    teams = sorted(d["teams"], key=lambda t: t["rank"])
    n, top = len(teams), teams[0]
    best_off = min(teams, key=lambda t: t["off_rank"])
    best_def = min(teams, key=lambda t: t["def_rank"])
    summary = (f"{_team(top)} has the best Sparvi Rating of the {n} Division I men's teams in {esc(meta['season_label'])}: "
               f"{signed_minus(top['net'])} points per 100 possessions against an average team. "
               f"{_team(best_off)} has the best offense ({signed_minus(best_off['off'])}) and {_team(best_def)} the best defense "
               f"({signed_minus(best_def['def'])}). The ratings count {meta['games']:,} games; home court is worth "
               f"{num(meta['home_court_points'])} points of margin.")
    if d.get("ap_date"):
        ranked = [t for t in teams if t.get("ap") is not None]
        both = sum(1 for t in ranked if t["rank"] <= 25)
        one = next((t for t in ranked if t["ap"] == 1), None)
        summary += (f" Of the {len(ranked)} teams in the AP Top 25 of {long_date(d['ap_date'])}, {both} are in the top 25 by Sparvi Rating"
                    + (f"; the AP's No. 1, {_team(one)}, is {_ordinal(one['rank'])}." if one else "."))
    cols = [("Rank", ""), ("Team", "l"), ("Conference", "l"), ("Record", ""), ("AP", ""), ("Sparvi Rating", ""), ("Offense", ""), ("Defense", ""), ("Tempo", ""), ("Games", "")]
    rows = [[str(t["rank"]), logo("cbb", t["slug"]) + _team(t), esc(t["conf"]), _record(t), "" if t.get("ap") is None else str(t["ap"]),
             signed_minus(t["net"]), signed_minus(t["off"]), signed_minus(t["def"]),
             num(t["tempo"]), str(t["games"])] for t in teams[:ROWS]]
    return Static(summary, d["through"], cols, rows, asof_label="Through the games of",
                  caption=f"The top {len(rows)} of {n} teams by Sparvi Rating. The full table, by conference, loads with the page.")


def expected(a: dict, b: dict, site: str, league: dict) -> dict:
    """cbb/ratings/matchup.py `expected`, restated here because build steps use the standard library only
    (tests/test_static_tools.py holds the two equal)."""
    hc = {"a": 1.0, "b": -1.0, "n": 0.0}[site]
    poss = a["tempo"] + b["tempo"] - league["tempo"]
    ea = league["efficiency"] + a["off"] - b["def"] + league["home_court"] * hc
    eb = league["efficiency"] + b["off"] - a["def"] - league["home_court"] * hc
    pa, pb = poss * ea / 100, poss * eb / 100
    margin, sd = pa - pb, league["margin_sd"]
    return {"poss": poss, "a_pts": pa, "b_pts": pb, "margin": margin, "total": pa + pb, "lo80": margin - Z80 * sd, "hi80": margin + Z80 * sd,
            "p_a": 0.5 * (1 + math.erf(margin / (sd * math.sqrt(2))))}


def matchup() -> Static:
    """Default view: the two top-rated teams on a neutral court; the table is those two teams' ratings."""
    d, meta = load("cbb/ratings.json"), load("cbb/meta.json")
    a, b = d["teams"][0], d["teams"][1]
    x = expected(a, b, "n", meta["matchup"])
    fav = a if x["margin"] >= 0 else b
    summary = (f"The two top-rated teams on a neutral court: {_team(a)} {num(x['a_pts'], 0)}, {_team(b)} {num(x['b_pts'], 0)}. "
               f"{esc(fav['team'])} by {num(abs(x['margin']))}, with a total of {num(x['total'])} points over about {num(x['poss'], 0)} possessions. "
               f"{esc(a['team'])} wins {num(100 * x['p_a'], 0)}% of the time and {esc(b['team'])} {num(100 * (1 - x['p_a']), 0)}%. "
               f"Pick any two of the {len(d['teams'])} Division I teams and a site to see the same for them.")
    cols = [("Team", "l"), ("Conference", "l"), ("Record", ""), ("Sparvi Rating", ""), ("Offense", ""), ("Defense", ""), ("Tempo", ""), ("Rank", "")]
    rows = [[_team(t), esc(t["conf"]), _record(t), signed_minus(t["net"]), signed_minus(t["off"]), signed_minus(t["def"]), num(t["tempo"]),
             f"{t['rank']} of {len(d['teams'])}"] for t in sorted((a, b), key=lambda t: t["rank"])]
    return Static(summary, meta["through"], cols, rows, asof_label="From the ratings through")


def _versus(e: dict, name: str) -> str:
    """The page's `versus`: how the forecast's average miss compares with a simpler forecast's, with the range."""
    if e["lo"] is None:
        return f"{num(abs(e['est']), 2)} points {'closer than' if e['est'] >= 0 else 'farther off than'} {name} (one day of games: no range)"
    rng = f"90% range {signed(e['lo'], 2)} to {signed(e['hi'], 2)}"
    if e["lo"] > 0:
        return f"{num(e['est'], 2)} points closer than {name} ({rng})"
    if e["hi"] < 0:
        return f"{num(-e['est'], 2)} points farther off than {name} ({rng})"
    return f"no clear difference from {name} ({signed(e['est'], 2)} points, {rng})"


def record() -> Static:
    """Default view: every slice of the live record, in the file's order."""
    d = load("cbb/graded.json")
    a = d["slices"][0]
    summary = (f"Sparvi recorded a forecast before tip-off for {integer(a['games'])} finished college basketball games in "
               f"{esc(d['season_label'])}, on {a['days']} game days from {long_date(d['first'])}. The forecast margin missed by "
               f"{num(a['mae'])} points on average: {_versus(a['edge_ratings'], 'the ratings alone')}; "
               f"{_versus(a['edge_prior'], "last season's ratings")}; {_versus(a['edge_home'], 'home court alone')}. "
               f"The real margin landed inside the forecast's 80% range in {pct(a['inside80'], 0)} of games, and the team given "
               f"the better chance ({pct(a['p_fav'], 0)} on average) won {pct(a['fav_won'], 0)} of the time.")
    m = d.get("market")
    if m:
        summary += (f" The betting market's closing line missed by {num(m['mae_line'])} points on the {integer(m['games'])} games "
                    f"that had one, against {num(m['mae'])} for the forecast on the same games.")
    cols = [("Games", "l"), ("Count", ""), ("Days", ""), ("Forecast", ""), ("Ratings alone", ""), ("Last season", ""), ("Home court", ""),
            ("In 80% range", ""), ("Favorite won", ""), ("Chance given", ""), ("Total", "")]
    rows = [[esc(s["label"]), integer(s["games"]), integer(s["days"]), num(s["mae"]), num(s["mae_ratings"]), num(s["mae_prior"]), num(s["mae_home"]),
             pct(s["inside80"], 0), pct(s["fav_won"], 0), pct(s["p_fav"], 0), num(s["total_mae"])] for s in d["slices"][:ROWS]]
    return Static(summary, d["through"], cols, rows, asof_label="Graded through",
                  caption="Average misses of the forecast margin, in points; lower is better. Live forecasts only.")


PAGES = {"cbb/tools/team-ratings.html": ratings, "cbb/tools/matchup.html": matchup, "cbb/tools/forecast-record.html": record}
