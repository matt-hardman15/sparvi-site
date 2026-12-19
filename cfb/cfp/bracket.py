"""Each College Football Playoff team's chance to reach each round and to win the title (CFP-CHANCES, Dec 2026).

The 12-team bracket, seeded 1 to 12 in the committee's final order (cfb/cfp/selection.py's field; the five champions
it seeds below the at-large teams are in that order already): seeds 1 to 4 skip the first round; 5 hosts 12, 6 hosts
11, 7 hosts 10, 8 hosts 9; the 8-9 winner meets 1, 5-12 meets 4, 6-11 meets 3 and 7-10 meets 2; the 1 and 4 sides meet
in one semifinal and the 2 and 3 sides in the other. When the data lists a playoff game, its two teams must be the
two this bracket puts there, or the build stops.

Each game's chance is the published power rating's forecast (cfb/adjusted_ratings/matchup.py, the matchup tool's
arithmetic): a normal margin around the ratings' difference, with the spread of the rating's backtest, plus home field
when one team is at home. A first-round game is at the higher seed's stadium; a later one is neutral unless the data
lists it as a home game. A finished game counts as its result. A game in the data must be one whose two teams the
bracket has already brought together: any other (two seeds listed against each other before either has got there) stops
the build. The chances are exact (every path through the bracket
is summed), not simulated, so a rerun on the same data gives the same file.

    document(field, power, games, model, ...) -> dict    the file site/data/cfb/cfp_bracket.json holds
"""
from __future__ import annotations

from datetime import datetime, timedelta

from cfb.adjusted_ratings.matchup import expected

UTC_TO_GAME_DAY = timedelta(hours=6)   # the US game day, as basketball's (cbb/ratings/model.py): kickoff in UTC less six hours


def game_day(start) -> str:
    """The US (Central) day of a kickoff given in UTC: a Friday 7 pm Central game is 01:00 UTC on Saturday, and its day
    is Friday."""
    t = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
    return (t - UTC_TO_GAME_DAY).date().isoformat()

ROUNDS = ["Quarterfinals", "Semifinals", "Title game", "Champion"]     # what a team's `reach` list gives, in order
GAME_ROUNDS = ["First round", "Quarterfinal", "Semifinal", "Title game"]
# The bracket as a tree of seeds: a game is a pair, a seed with a bye stands alone.
BRACKET = (((1, (8, 9)), (4, (5, 12))), ((2, (7, 10)), (3, (6, 11))))


def _round_of(node) -> int:
    """The round a game is played in, counted from the first round (0) to the title game (3)."""
    a, b = node
    depth = lambda x: 0 if isinstance(x, int) else 1 + max(depth(x[0]), depth(x[1]))  # noqa: E731
    return max(depth(a), depth(b))


def document(field: list[str], power: dict[str, float], games: list[dict], model: dict, *, season: int, week: int,
             version: str, status: str, through: str | None, record: dict | None = None) -> dict:
    """`field`: the 12 teams in seed order. `power`: each team's current power rating. `games`: the season's playoff games
    in the data, {'home', 'away', 'neutral', 'completed', 'home_points', 'away_points', 'date'}. `model`: meta.json's
    `power_model` (home field and the margin's spread). `record`: how the power rating's favorite has done in past
    playoff games (selection.py's results)."""
    if len(field) != 12 or len(set(field)) != 12:
        raise ValueError(f"a 12-team field is needed, not {len(field)}")
    seed = {t: i + 1 for i, t in enumerate(field)}
    team = {i + 1: t for i, t in enumerate(field)}
    listed = {frozenset((g["home"], g["away"])): g for g in games}
    for pair in listed:
        if not pair <= set(field):
            raise ValueError(f"a playoff game outside the field: {sorted(pair)}")
    reach = {t: [0.0] * 4 for t in field}
    used, shown = set(), []

    def p_win(a: str, b: str, rnd: int) -> tuple[float, dict]:
        g = listed.get(frozenset((a, b)))
        if g is not None and g.get("completed"):
            won = g["home"] if g["home_points"] > g["away_points"] else g["away"]
            return float(won == a), g
        if g is not None:
            site = "n" if g.get("neutral") else ("a" if g["home"] == a else "b")
        else:
            site = ("a" if seed[a] < seed[b] else "b") if rnd == 0 else "n"
        return expected({"power": power[a]}, {"power": power[b]}, site, model)["p_a"], g or {}

    def win(node) -> dict[str, float]:
        """{team: chance it wins this part of the bracket}."""
        if isinstance(node, int):
            return {team[node]: 1.0}
        rnd = _round_of(node)
        left, right = win(node[0]), win(node[1])
        out = dict.fromkeys([*left, *right], 0.0)
        for a, pa in left.items():
            for b, pb in right.items():
                if pa == 0 or pb == 0:
                    continue
                p, g = p_win(a, b, rnd)
                out[a] += pa * pb * p
                out[b] += pa * pb * (1 - p)
                if pa == 1 and pb == 1:          # both teams known: the game is shown, and a listed game is this one
                    shown.append(_game(a, b, rnd, g, seed, power, model))
                    if g:
                        used.add(frozenset((a, b)))
        for t, p in out.items():
            reach[t][rnd] = p                # winning a round's game reaches the next round (the title game's: champion)
        return out

    win(BRACKET)
    for t in field:                               # a bye reaches the quarterfinals for certain
        if seed[t] <= 4:
            reach[t][0] = 1.0
    stray = set(listed) - used
    if stray:
        raise ValueError(f"playoff games the bracket does not hold: {[sorted(s) for s in stray]}")
    for i, total in enumerate((8, 4, 2, 1)):
        assert abs(sum(r[i] for r in reach.values()) - total) < 1e-9, (ROUNDS[i], total)
    teams = [{"team": t, "seed": seed[t], "power": round(power[t], 2), "reach": [round(x, 4) for x in reach[t]],
              "out": _out(t, shown)} for t in field]
    champ = next((t for t in field if reach[t][3] == 1.0), None)
    return {"season": season, "week": week, "through": through, "model": version, "status": status,
            "home_points": model["home_points"], "margin_sd": model["margin_sd"], "rounds": ROUNDS,
            "teams": teams, "games": sorted(shown, key=lambda g: (g["round"], min(seed[g["a"]], seed[g["b"]]))),
            "champion": champ, "record": record}


def _game(a: str, b: str, rnd: int, g: dict, seed: dict, power: dict, model: dict) -> dict:
    """A game whose two teams are known: the higher seed first, its result when played, else the forecast."""
    if seed[b] < seed[a]:
        a, b = b, a
    out = {"round": rnd, "name": GAME_ROUNDS[rnd], "a": a, "b": b, "date": g.get("date")}
    if g.get("completed"):
        pts = {g["home"]: g["home_points"], g["away"]: g["away_points"]}
        out.update(played=True, a_points=int(pts[a]), b_points=int(pts[b]))
        return out
    if g:
        site = "n" if g.get("neutral") else ("a" if g["home"] == a else "b")
    else:
        site = "a" if rnd == 0 else "n"
    f = expected({"power": power[a]}, {"power": power[b]}, site, model)
    out.update(played=False, site=site, margin=round(f["margin"], 1), lo80=round(f["lo80"], 1), hi80=round(f["hi80"], 1),
               p_a=round(f["p_a"], 4))
    return out


def _out(t: str, shown: list[dict]) -> str | None:
    """The round a team lost in, or None while it is alive."""
    for g in shown:
        if g.get("played") and t in (g["a"], g["b"]):
            lost = (g["a_points"] < g["b_points"]) == (t == g["a"])
            if lost:
                return g["name"]
    return None


def from_export(sel: dict, power, games, model: dict, season: int, version: str, status: str, record: dict | None) -> dict | None:
    """The document from what cfb/export_site_data.py has: selection.py's current season (`sel`), the power rating by
    team and week (`power`, power_team_week.csv), the season's games (the raw games table) and meta.json's power model.
    None until the committee's final 12-team field for this season is set."""
    if sel.get("season") != season or not sel.get("final") or sel.get("field_size") != 12:
        return None
    rows = sorted(sel["rows"], key=lambda r: (r["committee_rank"] is None, r["committee_rank"] or 0))
    field = [r["team"] for r in rows]
    cur = power[power["season"] == season]
    week = int(cur["week"].max())
    now = cur[cur["week"] == week].set_index("team")["power"]
    po = games[(games["seasonType"] == "postseason") & games["homeTeam"].isin(field) & games["awayTeam"].isin(field)]
    listed = [{"home": g.homeTeam, "away": g.awayTeam, "neutral": bool(g.neutralSite), "completed": bool(g.completed),
               "home_points": None if not g.completed else int(g.homePoints), "away_points": None if not g.completed else int(g.awayPoints),
               "date": game_day(g.startDate)} for g in po.sort_values("startDate").itertuples()]
    done = [g["date"] for g in listed if g["completed"]]
    return document(field, {t: float(now[t]) for t in field}, listed, model, season=season, week=week, version=version,
                    status=status, through=max(done) if done else None, record=record)
