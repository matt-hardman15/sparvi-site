"""NFL plausibility tests (see plausibility/common.py).

Published (site/data/nfl): the opponent adjustment moves teams by a non-trivial but bounded amount and averages
zero; its penalty is inside the searched range and recovers most of a known schedule effect in simulation; offense
and defense totals agree; every game is in both teams' logs, mirrored; the fourth-down grid offers no impossible
choice and its labels follow its numbers; team fourth-down totals add up. Build only (the dbt database and the
schedule): no play credits a team that didn't play in the game.
"""
from __future__ import annotations

import os
from pathlib import Path

from plausibility.common import Suite, sd

EFF, GAMES, FOURTH, MATCHUPS = "Team efficiency", "Team pages and game logs", "Fourth-down decisions", "Offense or defense"
MU = "Matchup tool"
TO = "Turnover article"
FORM = "Recent form article"
JAX = "Jacksonville article"
# sd(adjusted - raw) / sd(raw) EPA/play across the 32 teams, at the last week of a season. Below the floor the
# "opponent-adjusted" view is the raw view (Nov 2026, with the forecast penalty: 0.03 on offense, 0.04 on defense;
# with its own penalties the smallest in any season is 0.06, on offense, whose correction comes from the more heavily
# shrunk defenses). Above the ceiling the correction moves teams by more than an NFL schedule can (simulated truth:
# about 0.2).
ADJ_SIZE = (0.05, 0.45)
ADJ_MAX_MOVE = 0.12            # EPA/play: the largest correction for any team from week 4 on
ADJ_FROM_WEEK = 4
SIM_MIN_RECOVERED = 0.5        # share of a known schedule effect recovered over a simulated full season
EPA_RANGE = (-0.6, 0.6)        # season-to-date EPA/play from week 4 on
SR_RANGE = (0.25, 0.65)        # success rate from week 4 on
P_TOL = 2e-4                   # the grid's probabilities are rounded to 4 places
# The conversion model is the seasons' observed rate by yards to go (models/nfl/fourth_conversion), so one more yard
# can look slightly easier by chance (Nov 2026: 4th and 7, 42.7%, vs. 4th and 6, 40.7%). More than this is not noise.
CONVERT_NOISE = 0.03


def _team_weeks(suite: Suite, season: int):
    f = suite.load(f"site/data/nfl/team_week_{season}.json")
    return f["weeks"], {t["id"]: t["series"] for t in f["teams"]}


def efficiency(suite: Suite) -> None:
    meta = suite.load("site/data/nfl/meta.json")
    size_bad, mean_bad, move_bad, range_bad, mirror_bad, sizes = [], [], [], [], [], []
    for season in meta["seasons"]:
        weeks, teams = _team_weeks(suite, season)
        for k, wk in enumerate(weeks):
            for gt in ("no_gt", "all"):
                for side in ("off", "def"):
                    raw = [s[gt][f"{side}_epa"][k] for s in teams.values()]
                    adj = [s[gt][f"{side}_epa_adj"][k] for s in teams.values()]
                    pairs = [(r, a) for r, a in zip(raw, adj, strict=True) if r is not None or a is not None]
                    if any(r is None or a is None for r, a in pairs) or len(pairs) < len(teams) - 4:
                        range_bad.append(f"{season} week {wk}: {side} EPA/play missing (raw without adjusted, or 5+ teams)")
                        continue
                    raw, adj = [r for r, _ in pairs], [a for _, a in pairs]      # a team may not have played yet
                    diff = [a - r for a, r in zip(adj, raw, strict=True)]
                    if wk >= ADJ_FROM_WEEK and abs(sum(diff) / len(diff)) > 0.02:
                        mean_bad.append(f"{season} week {wk} {side}: mean correction {sum(diff) / len(diff):+.4f}")
                    if wk >= ADJ_FROM_WEEK:
                        if max(abs(d) for d in diff) > ADJ_MAX_MOVE:
                            move_bad.append(f"{season} week {wk} {side}: {max(abs(d) for d in diff):.3f}")
                        if not all(EPA_RANGE[0] <= v <= EPA_RANGE[1] for v in raw + adj):
                            range_bad.append(f"{season} week {wk} {side}: EPA/play outside {EPA_RANGE}")
                        sr = [v for v in (s[gt][f"{side}_sr"][k] for s in teams.values()) if v is not None]
                        if not all(SR_RANGE[0] <= v <= SR_RANGE[1] for v in sr):
                            range_bad.append(f"{season} week {wk} {side}: success rate outside {SR_RANGE}")
                    if k == len(weeks) - 1 and wk >= ADJ_FROM_WEEK:
                        ratio = sd(diff) / sd(raw)
                        if gt == "no_gt":
                            sizes.append(ratio)
                        if not ADJ_SIZE[0] <= ratio <= ADJ_SIZE[1]:
                            size_bad.append(f"{season} week {wk} {side} ({gt}): {ratio:.3f}")
                # Every play is one team's offense and another's defense: the league totals must agree.
                tot = {side: sum(s[gt][f"{side}_epa"][k] * s[gt][f"{side}_plays"][k] for s in teams.values()
                                 if s[gt][f"{side}_epa"][k] is not None) for side in ("off", "def")}
                n = sum(s[gt]["off_plays"][k] or 0 for s in teams.values())
                n_def = sum(s[gt]["def_plays"][k] or 0 for s in teams.values())
                if n != n_def or (n and abs(tot["off"] - tot["def"]) / n > 2e-4):
                    mirror_bad.append(f"{season} week {wk} ({gt}): offense {n:,} plays {tot['off']:+.1f} EPA,"
                                      f" defense {n_def:,} plays {tot['def']:+.1f}")
    eg = lambda bad: f"{len(bad)} cases, e.g. {bad[0]}"  # noqa: E731
    suite.check(EFF, "opponent adjustment has a non-trivial, bounded size", not size_bad and bool(sizes),
                eg(size_bad) + f" (allowed {ADJ_SIZE[0]:g} to {ADJ_SIZE[1]:g} of the spread between teams)" if size_bad
                else f"sd(adjusted - raw) is {min(sizes):.2f} to {max(sizes):.2f} of sd(raw) at each season's last week"
                     f" (allowed {ADJ_SIZE[0]:g} to {ADJ_SIZE[1]:g})")
    suite.check(EFF, f"no team's correction exceeds {ADJ_MAX_MOVE:g} EPA/play from week {ADJ_FROM_WEEK} on", not move_bad,
                eg(move_bad) if move_bad else "")
    suite.check(EFF, "the correction averages zero across teams", not mean_bad, eg(mean_bad) if mean_bad else "")
    suite.check(EFF, "EPA/play and success rate are in a possible range", not range_bad, eg(range_bad) if range_bad else "")
    suite.check(EFF, "league offense and defense totals agree (each play counted once on each side)", not mirror_bad,
                eg(mirror_bad) if mirror_bad else "")

    a = meta.get("adjustment", {})
    lam_s, sim = a.get("lambda_schedule"), a.get("simulation_recovered")
    suite.check(EFF, "the schedule correction has its own penalty, lighter than the forecast penalty",
                bool(lam_s) and max(lam_s) < a.get("lambda", 0),
                f"schedule {lam_s[0]} (offenses) and {lam_s[1]} (defenses), forecast {a.get('lambda')}" if lam_s
                else "meta.json has no lambda_schedule: the correction still uses the forecast penalty")
    suite.check(EFF, "in simulation the correction recovers most of a known schedule effect",
                bool(sim) and sim["full_season"] >= SIM_MIN_RECOVERED,
                f"{sim['full_season']:.0%} over a full season, {sim['through_week']:.0%} through this week"
                f" (needs {SIM_MIN_RECOVERED:.0%})" if sim else "no simulation result in meta.json")
    ordered = a.get("mae_ridge", 0) < min(a.get("mae_adjusted", 0), a.get("mae_raw", 0)) and \
        max(a.get("mae_adjusted", 99), a.get("mae_raw", 99)) < a.get("mae_home_only", 0)
    suite.check(EFF, "margin forecasts: shrunk ratings beat adjusted and raw, and all beat home field alone", ordered,
                f"MAE {a.get('mae_ridge', 0):.2f} / {a.get('mae_adjusted', 0):.2f} / {a.get('mae_raw', 0):.2f} /"
                f" {a.get('mae_home_only', 0):.2f}")


def game_logs(suite: Suite) -> None:
    meta = suite.load("site/data/nfl/meta.json")
    ids = {t["id"] for t in suite.load("site/data/nfl/teams.json")}
    bad, dup, n = [], [], 0
    for season in meta["seasons"]:
        logs = suite.load(f"site/data/nfl/team_games_{season}.json")["teams"]
        for team, rows in logs.items():
            wks = [r["week"] for r in rows]
            if len(wks) != len(set(wks)):
                dup.append(f"{season} {team}")
            for r in rows:
                n += 1
                opp = r["opp"]
                if opp not in ids or opp == team:
                    bad.append(f"{season} week {r['week']}: {team} vs. {opp!r}")
                    continue
                m = next((x for x in logs.get(opp, []) if x["week"] == r["week"]), None)
                # The opponent's log has the same game from the other side: scores exchanged, one home team, and
                # this team's offense is the opponent's defense (same plays, same EPA).
                if (m is None or m["opp"] != team or (m["pf"], m["pa"]) != (r["pa"], r["pf"])
                        or (r["home"] and m["home"])
                        or any(r.get(f"off_{k}") != m.get(f"def_{k}") for k in ("epa", "plays", "ng_epa", "ng_plays"))):
                    bad.append(f"{season} week {r['week']}: {team} vs. {opp}")
    suite.check(GAMES, "every game is in both teams' logs, mirrored (scores, home team, offense = opponent's defense)",
                not bad and n > 0, f"{len(bad)} of {n:,} rows, e.g. {bad[0]}" if bad else f"{n:,} team-games")
    suite.check(GAMES, "no team has two games in one week", not dup, f"{len(dup)}, e.g. {dup[0]}" if dup else "")


def fourth_downs(suite: Suite) -> None:
    f = suite.load("site/data/nfl/fourth_downs.json")
    grid, eng = f["grid"], f["engine"]
    fg_max = eng["fg_max_yardline"]
    from nfl.fourth.decide import PUNT_MIN_YARDLINE
    bad = []
    none_ys = [g["y"] for g in grid if g["call"] == "none"]
    called_ys = [g["y"] for g in grid if g["call"] != "none"]
    # "No call" is a stretch of field at the offense's own end, not scattered cells.
    no_call_from = min(none_ys) if none_ys else None
    if none_ys and called_ys and max(called_ys) >= no_call_from:
        bad.append(f"calls and no-calls overlap: a call at the {max(called_ys)}, no call at the {no_call_from}")
    if f.get("no_call_from") is not None and no_call_from != f["no_call_from"]:
        bad.append(f"the file says no call from the {f['no_call_from']} back, the grid stops calling at the {no_call_from}")
    if len(none_ys) > len(grid) / 2:
        bad.append(f"{len(none_ys)} of {len(grid)} situations have no call")
    for g in grid:
        y, t = g["y"], g["t"]
        where = f"4th and {t} at the {y}"
        if g["call"] == "none":      # deep in its own end the chart makes no call: then it must show no numbers either
            if any(g.get(k) is not None for k in ("go", "fg", "punt", "m", "lo", "hi", "kick", "pc", "pf")) or not t <= y <= 99:
                bad.append(f"{where}: no call, but numbers are shown")
            elif no_call_from is not None and y < no_call_from:
                bad.append(f"{where}: no call made closer than the offense's own {100 - no_call_from}")
            continue
        probs = [g[k] for k in ("go", "fg", "punt", "pc", "pf") if g.get(k) is not None]
        kicks = {k: g[k] for k in ("fg", "punt") if g.get(k) is not None}
        if t > y or t < 1 or not 1 <= y <= 99:
            bad.append(f"{where}: more yards to go than yards to the goal line")
        elif any(not 0 <= p <= 1 for p in probs) or g.get("go") is None:
            bad.append(f"{where}: a probability outside 0-1")
        elif (g.get("fg") is not None) != (y <= fg_max):
            bad.append(f"{where}: a field goal is offered only inside the {fg_max:g}")
        elif (g.get("punt") is not None) != (y >= PUNT_MIN_YARDLINE):
            bad.append(f"{where}: a punt is offered only from the {PUNT_MIN_YARDLINE} or farther")
        elif not kicks or g["kick"] not in kicks or kicks[g["kick"]] < max(kicks.values()) - P_TOL:
            bad.append(f"{where}: the best kick isn't the better of the kicks offered")
        elif abs(g["m"] - (g["go"] - kicks[g["kick"]])) > 2 * P_TOL:
            bad.append(f"{where}: margin isn't go minus the best kick")
        elif g["lo"] > g["hi"] or not {"go": g["lo"] >= 0, "kick": g["hi"] <= 0,
                                       "toss-up": g["lo"] <= 0 <= g["hi"]}.get(g["call"], False):
            bad.append(f"{where}: call {g['call']!r} doesn't follow its interval ({g['lo']}, {g['hi']})")
    cells = {(g["y"], g["t"]) for g in grid}
    suite.check(FOURTH, "no impossible decision in the grid (distance, options offered, probabilities, call vs. interval)",
                not bad and len(cells) == len(grid) and len(grid) > 0,
                f"{len(bad)} of {len(grid)} situations, e.g. {bad[0]}" if bad
                else f"{len(grid)} situations" + (f", no call from the offense's own {100 - no_call_from} back" if none_ys else ""))
    # A longer kick (among those offered) is never likelier to be good, and more yards to go is not likelier to be
    # converted beyond the noise in the observed rates.
    mono = []
    by_y = sorted({(g["y"], g["pf"]) for g in grid if g.get("fg") is not None})
    mono += [f"field goal from the {b[0]} ({b[1]}) likelier than from the {a[0]} ({a[1]})"
             for a, b in zip(by_y, by_y[1:], strict=False) if b[1] > a[1] + P_TOL]
    for y in sorted({g["y"] for g in grid}):
        col = sorted((g["t"], g["pc"]) for g in grid if g["y"] == y and g["pc"] is not None)
        mono += [f"at the {y}: 4th and {b[0]} converts more often ({b[1]}) than 4th and {a[0]} ({a[1]})"
                 for a, b in zip(col, col[1:], strict=False) if b[1] > a[1] + CONVERT_NOISE]
    suite.check(FOURTH, "longer kicks and longer conversions are never likelier", not mono,
                f"{len(mono)} cases, e.g. {mono[0]}" if mono else f"kicks offered inside the {fg_max:g}; conversions within {CONVERT_NOISE:g}")

    tb, by_season = [], {}
    for r in f["teams"]:
        ok = (r["clear_go"] + r["clear_kick"] + r["toss"] == r["n"] and r["went_go"] <= r["clear_go"]
              and r["went_kick"] <= r["clear_kick"] and 0 <= r["went"] <= r["n"] and r["cost"] >= 0
              and abs(r["cost"] - r["cost_passive"] - r["cost_aggr"]) < 1e-3
              and (r["rate"] is None or 0 <= r["rate"] <= 1))
        if not ok:
            tb.append(f"{r['season']} {r['team']}")
        s = by_season.setdefault(r["season"], {"n": 0, "clear_go": 0, "clear_kick": 0, "toss": 0, "cost": 0.0})
        for k in s:
            s[k] += r[k]
    for lg in f["league"]:
        s = by_season.get(lg["season"], {})
        if any(s.get(k) != lg[k] for k in ("n", "clear_go", "clear_kick", "toss")) or abs(s["cost"] - lg["cost"]) > 0.01:
            tb.append(f"{lg['season']} league total differs from the sum of its teams")
    suite.check(FOURTH, "team totals are coherent and add up to the league's", not tb and bool(f["teams"]),
                f"{len(tb)}, e.g. {tb[0]}" if tb else f"{len(f['teams'])} team-seasons")
    cb = [f"{c['season']} week {c['week']} {c['team']}" for c in f["costly"]
          if not (c["did"] in ("go", "fg", "punt") and 0 <= c["actual"] <= 1 and c["t"] <= c["y"]
                  and c["actual"] <= max(c["go"], c["kick"]) + P_TOL)]
    suite.check(FOURTH, "each costly call lost win probability against a choice that was available", not cb,
                f"{len(cb)}, e.g. {cb[0]}" if cb else f"{len(f['costly'])} calls")


def matchups(suite: Suite) -> None:
    d = suite.load("site/data/nfl/offense_defense.json")
    rows = []
    for g in d["games"]:
        for unit in ("away_off", "home_off"):
            for split, m in g[unit].items():
                rows.append({"split": split, "side": "off", "v": m["off"], "rank": m["off_rank"]})
                rows.append({"split": split, "side": "def", "v": -m["def"], "rank": m["def_rank"]})   # lower allowed is better
    suite.ranks_match(MATCHUPS, "unit ranks follow the adjusted EPA/play shown", rows, "rank", "v", by=("split", "side"),
                      exact=False)


def attribution(suite: Suite) -> None:
    name = "no team's offense or defense is credited in a game it didn't play"
    db = Path(os.environ.get("FOOTBALL_DB_PATH", suite.path("football/dbt/football.duckdb")))
    sched = suite.path("data/raw/nfl/schedules.parquet")
    if not suite.needs(GAMES, name, db, sched):
        return
    import duckdb
    con = duckdb.connect(str(db), read_only=True)
    try:
        if not con.sql("select 1 from information_schema.tables where table_name = 'stg_nfl_plays'").fetchone():
            suite.not_run(GAMES, name, "not run here: the football database has no NFL plays")
            return
        n, bad, eg = con.sql(f"""
            select count(*), count(*) filter (where s.game_id is null
                       or not ((p.offense = s.home_team and p.defense = s.away_team)
                            or (p.offense = s.away_team and p.defense = s.home_team))), min(p.game_id) filter (
                       where s.game_id is null or p.offense not in (s.home_team, s.away_team)
                          or p.defense not in (s.home_team, s.away_team) or p.offense = p.defense)
            from stg_nfl_plays p left join read_parquet('{sched.as_posix()}') s using (game_id)""").fetchone()
    finally:
        con.close()
    suite.check(GAMES, name, bad == 0 and n > 0,
                f"{bad:,} of {n:,} plays, e.g. game {eg}" if bad else f"{n:,} plays, each between its game's two teams")


PO = "Playoffs page"


def playoff_problems(d: dict, mu: dict, teams: list[dict], week: dict) -> list[str]:
    """What is wrong with playoffs.json against the matchup tool's ratings and the team list: the field is 14 teams, seven
    a conference, each once; every game is between two of them and is a result or a forecast, never both; a forecast is
    the matchup tool's arithmetic for those two ratings; a team is out exactly when it lost a played game; no later
    round has more games than the bracket allows; the champion won the Super Bowl; a team's offense and defense ranks are
    the ones its own page shows."""
    from nfl.playoffs import unit_ranks

    out = []
    off_rank, def_rank = unit_ranks(week)
    conf = {t["id"]: t["conf"] for t in teams}
    rating = {t["id"]: t for t in mu["teams"]}
    ids = [t["id"] for t in d["teams"]]
    if len(ids) != 14 or len(set(ids)) != 14 or sorted(sum(conf[i] == c for i in ids) for c in set(conf.values())) != [7, 7]:
        out.append(f"the field is {len(ids)} teams, not seven from each conference once")
    allowed = {"WC": 6, "DIV": 4, "CON": 2, "SB": 1}
    lost = {}
    for g in d["games"]:
        name = f"{g['away']} at {g['home']} ({g['round']})"
        if g["home"] not in ids or g["away"] not in ids or g["home"] == g["away"]:
            out.append(f"{name}: not a game between two teams of the field")
            continue
        if g["played"] == ("margin" in g) or g["played"] != ("home_points" in g):
            out.append(f"{name}: a game is a result or a forecast, never both or neither")
            continue
        if g["played"]:
            if g["home_points"] == g["away_points"]:
                out.append(f"{name}: a playoff game cannot end level")
            lost[g["home"] if g["home_points"] < g["away_points"] else g["away"]] = g["round"]
        else:
            want = d["line"]["points_per_net"] * (rating[g["home"]]["net"] - rating[g["away"]]["net"]) + (0 if g["site"] == "n" else d["line"]["home_points"])
            if abs(g["margin"] - want) > 0.06 or not g["lo80"] < g["margin"] < g["hi80"] or (g["p_home"] > 0.5) != (g["margin"] > 0):
                out.append(f"{name}: the forecast is not the matchup tool's for these ratings ({g['margin']} against {want:.1f})")
        if (g["site"] == "n") != (g["round"] == "SB"):
            out.append(f"{name}: only the Super Bowl is at a neutral site")
    for r, n in allowed.items():
        if sum(g["round"] == r for g in d["games"]) > n:
            out.append(f"more than {n} games in round {r}")
    for t in d["teams"]:
        if t["out"] != lost.get(t["id"]):
            out.append(f"{t['id']}: shown as out in {t['out']} but its games say {lost.get(t['id'])}")
        if t["rank"] != rating[t["id"]]["rank"]:
            out.append(f"{t['id']}: its rating rank differs from the matchup tool's")
        if (t["off_rank"], t["def_rank"]) != (off_rank[t["id"]], def_rank[t["id"]]):
            out.append(f"{t['id']}: its offense or defense rank differs from its team page's")
    if sum(t["bye"] for t in d["teams"]) != 2:
        out.append("not exactly two teams with a first-round bye")
    final = next((g for g in d["games"] if g["round"] == "SB" and g["played"]), None)
    champ = None if final is None else final["home"] if final["home_points"] > final["away_points"] else final["away"]
    if d["champion"] != champ:
        out.append(f"the champion is {d['champion']} but the Super Bowl says {champ}")
    return out


def playoffs(suite: Suite) -> None:
    if not (suite.root / "site/data/nfl/playoffs.json").exists():       # absent until the first season's playoff games are listed
        return
    d = suite.load("site/data/nfl/playoffs.json")
    problems = playoff_problems(d, suite.load("site/data/nfl/matchup.json"), suite.load("site/data/nfl/teams.json"),
                                suite.load(f"site/data/nfl/team_week_{d['season']}.json"))
    suite.check(PO, "The playoff field, its games and their forecasts agree with the schedule's results and the matchup tool", not problems, "; ".join(problems[:3]))


def run(suite: Suite) -> None:
    efficiency(suite)
    game_logs(suite)
    attribution(suite)
    fourth_downs(suite)
    matchups(suite)
    matchup_tool(suite)
    turnovers(suite)
    recent_form(suite)
    jax_field(suite)
    playoffs(suite)


def turnover_problems(d: dict, last_week: int, teams: list[dict]) -> list[str]:
    """What is wrong with the turnover article's file (NFL-TURNOVERS). Bounds: NFL teams have averaged 1.2 to 1.3
    giveaways a game on passes and runs since 2016 (so 0.8 to 1.8 for a league average, and under 3.5 a game for a
    team); a turnover has cost 3.9 expected points; the most a team's results have leaned on turnovers this season is
    3.4 points a game (so 6 at most); a share kept is a share."""
    bad = []
    rows, ids = d["teams"], {t["id"]: t["name"] for t in teams}
    if not (len(rows) == len({r["id"] for r in rows}) and {r["id"] for r in rows} <= set(ids) and len(rows) >= 30):
        bad.append(f"{len(rows)} teams, not one row for each of the league's")
    if sum(r["take"] for r in rows) != sum(r["give"] for r in rows):
        bad.append(f"takeaways ({sum(r['take'] for r in rows)}) and giveaways ({sum(r['give'] for r in rows)}) do not add up to the same number")
    if sum(r["games"] for r in rows) != 2 * d["games"] or sum(r["w"] for r in rows) != sum(r["l"] for r in rows):
        bad.append("team games are not two a game, or wins do not equal losses")
    if not (1 <= d["through_week"] <= last_week and all(r["games"] <= d["through_week"] for r in rows)):
        bad.append(f"through week {d['through_week']} with the site through week {last_week}")
    lg = d["league"]
    if not (0.8 <= lg["take"] <= 1.8 and abs(lg["take"] - lg["give"]) < 0.002 and 3.0 <= d["cost"] <= 5.0):
        bad.append(f"league rates {lg} at {d['cost']} points a turnover")
    for r in rows:
        ok = (ids.get(r["id"]) == r["name"] and r["w"] + r["l"] + r["t"] == r["games"] >= 1 and 0 <= r["take_int"] <= r["take"] and 0 <= r["give_int"] <= r["give"]
              and r["take"] <= 3.5 * r["games"] and r["give"] <= 3.5 * r["games"]
              and abs(r["take_pg"] - r["take"] / r["games"]) < 0.001 and abs(r["give_pg"] - r["give"] / r["games"]) < 0.001 and abs(r["fade"]) <= 6
              and abs(r["expected"]) <= abs(r["take_pg"] - r["give_pg"]) + 0.3)
        gap = (r["take_pg"] - lg["take"]) - (r["give_pg"] - lg["give"])
        if not ok or (abs(gap) > 0.3 and r["fade"] * gap <= 0):
            bad.append(f"{r['id']}: {r}")
    if [r["fade"] for r in rows] != sorted((r["fade"] for r in rows), reverse=True):
        bad.append("teams are not listed most helped first")
    for c in d["cuts"]:
        for side in ("take", "give", "margin"):
            x = c[side]
            if not all(-0.5 <= v <= 1 for v in (x["fit"], x["check"])) or not (x["fit_ci90"][0] <= x["fit"] <= x["fit_ci90"][1] and x["check_ci90"][0] <= x["check"] <= x["check_ci90"][1]):
                bad.append(f"after {c['cut']} games, {side}: {x}")
    if d["show_cut"] not in [c["cut"] for c in d["cuts"]] or not (d["m"]["take"] > 0 and d["m"]["give"] > 0):
        bad.append("the cut shown is not one of the cuts, or the rule's games are not positive")
    F = {k: i for i, k in enumerate(d["history"]["fields"])}
    hist = d["history"]["rows"]
    if not (len(hist) >= 250 and len({(r[F["season"]], r[F["team"]]) for r in hist}) == len(hist)
            and all(0 <= r[i] <= 4 for r in hist for i in range(2, 6)) and all(r[F["season"]] < d["season"] for r in hist)):
        bad.append("the past seasons' rows are not one a team-season of completed seasons, with rates a team could have")
    return bad


def form_problems(d: dict, season: int, last_week: int, teams: list[dict], games: dict | None = None) -> list[str]:
    """What is wrong with the recent-form article's file (NFL-FORM). `games`: the season's per-game file, to recount
    each team's numbers from; `season`, `last_week`: where the site is (the table is the season before's until every
    team has played more than four games). Bounds (Dec 2026): after ten games no team since 2016 has been beyond 0.29 net EPA per
    play over its season or 0.46 over four games (so 0.4 and 0.7), and none has finished a season more than 22 points
    a game from even (so 30); the season's number has gone with the rest of a season at 0.4 to 0.55 at every cut and
    the weights have missed by 5.5 points a game (so correlations of 0.2 to 0.8 and misses of 3 to 9); the weights give
    3.8 points a game for 0.1 of net EPA per play (so 2 to 6), and the gap's weight is a small part of that."""
    bad = []
    rows, ids = d["teams"], {t["id"]: t["name"] for t in teams}
    n = d["recent"]
    if not (len(rows) == len({r["id"] for r in rows}) and {r["id"] for r in rows} <= set(ids) and len(rows) >= 30):
        bad.append(f"{len(rows)} teams, not one row for each of the league's")
    if not ((d["season"] == season and 1 <= d["through_week"] <= last_week) or (d["season"] == season - 1 and 17 <= d["through_week"] <= 18)):
        bad.append(f"{d['season']} through week {d['through_week']} with the site at week {last_week} of {season}")
    if sum(r["w"] for r in rows) != sum(r["l"] for r in rows) or abs(sum(r["margin"] * r["games"] for r in rows)) > 0.5:
        bad.append("wins do not equal losses, or the league's scoring margins do not add up to zero")
    w = d["weights"]
    if not (20 <= w["all"][1] <= 60 and 0 < w["recent"][1] < w["all"][1] and 20 <= w["both"][1] <= 60 and abs(w["both"][2]) < 0.5 * w["both"][1]
            and all(abs(x[0]) < 1 for x in w.values())):
        bad.append(f"the weights are not ones a point margin could follow: {w}")
    for r in rows:
        ok = (ids.get(r["id"]) == r["name"] and r["w"] + r["l"] + r["t"] == r["games"] > n and r["games"] <= d["through_week"]
              and abs(r["all"]) <= 0.4 and abs(r["recent"]) <= 0.7 and abs(r["gap"] - (r["recent"] - r["all"])) < 0.0002
              and abs(r["margin"]) <= 30 and abs(r["recent_margin"]) <= 45 and 1 <= r["from_week"] <= d["through_week"] - n + 1
              and abs(r["exp"] - (w["both"][0] + w["both"][1] * r["all"] + w["both"][2] * r["gap"])) < 0.06
              and abs(r["exp_recent"] - (w["recent"][0] + w["recent"][1] * r["recent"])) < 0.06)
        if ok and games is not None:
            g = sorted((x for x in games[r["id"]] if x["week"] <= d["through_week"]), key=lambda x: x["week"])      # the file may be a refresh behind the log
            net = lambda gs: (sum(x["off_epa"] * x["off_plays"] for x in gs) / sum(x["off_plays"] for x in gs)      # noqa: E731
                              - sum(x["def_epa"] * x["def_plays"] for x in gs) / sum(x["def_plays"] for x in gs))
            ok = (len(g) == r["games"] and abs(net(g) - r["all"]) < 0.0002 and abs(net(g[-n:]) - r["recent"]) < 0.0002
                  and g[-n]["week"] == r["from_week"] and sum(x["pf"] > x["pa"] for x in g) == r["w"])
        if not ok:
            bad.append(f"{r['id']}: {r}")
    if [r["gap"] for r in rows] != sorted((r["gap"] for r in rows), reverse=True):
        bad.append("teams are not listed furthest above their season first")
    for part in ("fit", "check"):
        x = d[part]
        if not (0.2 <= x["r_recent"] <= 0.8 and 0.2 <= x["r_all"] <= 0.8 and x["r_all_ci90"][0] <= x["r_all"] <= x["r_all_ci90"][1]
                and x["r_recent_ci90"][0] <= x["r_recent"] <= x["r_recent_ci90"][1] and x["r_diff_ci90"][0] <= x["r_diff"] <= x["r_diff_ci90"][1]
                and abs(x["r_diff"] - (x["r_all"] - x["r_recent"])) < 0.0002 and x["slope_gap_ci90"][0] <= x["slope_gap"] <= x["slope_gap_ci90"][1]
                and 0.03 <= x["gap_sd"] <= 0.2 and x["rows"] >= x["team_seasons"] >= 60):
            bad.append(f"{part}: {x}")
    for c in d["cuts"]:
        if not all(0.1 <= c[part][k] <= 0.8 for part in ("fit", "check") for k in ("r_all", "r_recent")):
            bad.append(f"after {c['cut']} games: {c}")
    t = d["test"]
    if not (3 <= t["all"] <= 9 and 3 <= t["recent"] <= 9 and 3 <= t["both"] <= 9 and t["all"] < t["league"] <= 12
            and all(t[k]["ci90"][0] <= t[k]["est"] <= t[k]["ci90"][1] for k in ("recent_vs_all", "both_vs_all", "all_vs_league"))
            and abs(t["recent_vs_all"]["est"] - (t["recent"] - t["all"])) < 0.002 and abs(t["both_vs_all"]["est"] - (t["both"] - t["all"])) < 0.002):
        bad.append(f"the test's misses: {t}")
    if d["show_cut"] not in [c["cut"] for c in d["cuts"]]:
        bad.append("the cut shown is not one of the cuts")
    F = {k: i for i, k in enumerate(d["history"]["fields"])}
    hist = d["history"]["rows"]
    if not (len(hist) >= 250 and len({(r[F["season"]], r[F["team"]]) for r in hist}) == len(hist) and all(r[F["season"]] < season for r in hist)
            and all(abs(r[F["all"]]) <= 0.4 and abs(r[F["recent"]]) <= 0.7 and abs(r[F["rest"]]) <= 30 for r in hist)):
        bad.append("the past seasons' rows are not one a team-season of completed seasons, with numbers a team could have")
    return bad


def field_problems(d: dict, teams: list[dict]) -> list[str]:
    """What is wrong with the Jacksonville article's table of the field (REV-22): each team's share of the resamples in
    which it was first or in the top three, and the 90% range of its rank and of its net EPA per play. Bounds: over a
    season no team since 2016 has been beyond 0.3 net EPA per play either way, and eight or nine resampled games reach
    0.5 at the top of a range, so 0.7 is not football; a share is a count of resamples over their number; a team's own
    number is inside its range; and a range of ranks starts at first exactly when the team was first in at least 5%."""
    ids = {t["id"] for t in teams}
    rows, n = d.get("teams") or [], d.get("samples") or 0
    bad = []
    if not (n > 0 and 1 <= d.get("week", 0) <= 18 and 2 <= len(rows) <= len(ids)):
        return ["the table has no resamples, no week or no teams"]
    if len({r["team"] for r in rows}) != len(rows) or not all(r["team"] in ids and r["name"] for r in rows):
        bad.append("a team is listed twice or is not an NFL team")
    if not all(1 <= r["games"] <= d["week"] for r in rows):
        bad.append("a team has more games than weeks")
    if not all(0 <= r["p_first"] <= r["p_top3"] <= 1 and abs(r["p_first"] * n - round(r["p_first"] * n)) < 1e-6 for r in rows):
        bad.append("a share is not a count of resamples, or a team is first more often than it is in the top three")
    if not 0.5 < sum(r["p_first"] for r in rows) <= 1 + 1e-9 or sum(r["p_top3"] for r in rows) > 3 + 1e-9:
        bad.append("the chances of first do not add to one, or the top three hold more than three teams")
    if [r["p_first"] for r in rows] != sorted((r["p_first"] for r in rows), reverse=True):
        bad.append("the teams are not in order of their chance")
    if not all(-0.7 <= r["net_lo"] <= r["net"] <= r["net_hi"] <= 0.7 for r in rows):
        bad.append("a team's number is outside its own range, or beyond 0.7 EPA per play")
    if not all(1 <= r["rank_lo"] <= r["rank_hi"] <= len(ids) and (r["rank_lo"] == 1) == (r["p_first"] >= 0.05) for r in rows):
        bad.append("a range of ranks is not one the league has, or does not agree with the team's chance of first")
    return bad


def jax_field(suite: Suite) -> None:
    if not suite.path("site/data/nfl/jax_field.json").exists():       # written by the first export after REV-22's pipeline half
        return
    d = suite.load("site/data/nfl/jax_field.json")
    bad = field_problems(d, suite.load("site/data/nfl/teams.json"))
    suite.check(JAX, "Each team's chance of first is a share of the resamples, the chances add up, and every range holds its team's own number",
                not bad, bad[0] if bad else f"{len(d['teams'])} teams, {d['samples']:,} resamples as of week {d['week']}")


def recent_form(suite: Suite) -> None:
    if not suite.path("site/data/nfl/recent_form.json").exists():       # written by the first export after NFL-FORM shipped
        return
    d = suite.load("site/data/nfl/recent_form.json")
    meta = suite.load("site/data/nfl/meta.json")
    bad = form_problems(d, meta["season"], meta["last_week"], suite.load("site/data/nfl/teams.json"),
                        suite.load(f"site/data/nfl/team_games_{d['season']}.json")["teams"])
    suite.check(FORM, "Each team's season and last four games recount from its game log, the expected margins follow the weights, and every correlation and miss is one football allows",
                not bad, bad[0] if bad else f"{len(d['teams'])} teams through week {d['through_week']} of {d['season']}")


def turnovers(suite: Suite) -> None:
    if not suite.path("site/data/nfl/turnovers.json").exists():       # written by the first export after NFL-TURNOVERS shipped
        return
    d = suite.load("site/data/nfl/turnovers.json")
    bad = turnover_problems(d, suite.load("site/data/nfl/meta.json")["last_week"], suite.load("site/data/nfl/teams.json"))
    suite.check(TO, "Turnover counts add up, every rate is one a team could have, and no result leans on turnovers by more than six points a game",
                not bad, bad[0] if bad else f"{len(d['teams'])} teams through week {d['through_week']}")


# -- Matchup tool ------------------------------------------------------------------------------------------------------
def matchup_tool(suite: Suite) -> None:
    d = suite.load("site/data/nfl/matchup.json")
    line, rows = d["line"], d["teams"]
    ids = [r["id"] for r in rows]
    suite.check(MU, "One rating per team in the matchup tool", len(ids) == len(set(ids)) == 32, f"{len(ids)} teams")
    # Home field has been worth about 1.5 to 2.5 points and a typical game misses by 10 to 11: outside these the line is not a fit of NFL margins.
    ok = 0.5 <= line["home_points"] <= 4 and 10 <= line["margin_sd"] <= 17 and line["points_per_net"] > 0
    suite.check(MU, "The margin line is NFL-sized (home field 0.5 to 4 points, spread 10 to 17, a better rating adds points)", ok, str(line))
    bad = [r["id"] for r in rows if abs(r["net"] - (r["off"] - r["def"])) > 0.00011]
    suite.check(MU, "A team's net rating is its offense less what its defense allows", not bad, f"e.g. {bad[0]}" if bad else "")
    suite.ranks_match(MU, "Rank follows the net rating in the matchup tool", rows, "rank", "net")
    gap = line["points_per_net"] * (max(r["net"] for r in rows) - min(r["net"] for r in rows))
    suite.within(MU, "The best team is a 3 to 30 point favorite over the worst on a neutral field", gap, 3, 30, ".1f", "points")
    suite.check(MU, "The matchup tool is through the same week as the rest of the NFL pages",
                d["through_week"] == suite.load("site/data/nfl/meta.json")["last_week"], f"week {d['through_week']}")
