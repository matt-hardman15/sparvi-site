"""Plausibility tests for the college basketball pages (CBB-PAGES-1): can the published ratings be true?

Published tests only (they read site/data/cbb). Bounds are from the 2026-27 ratings as first published and from what
the quantities are: a net rating is points per 100 possessions against an average Division I team, so across all of
Division I it averages about zero, and no team is 80 points per 100 possessions from average.
"""
from __future__ import annotations

from datetime import date

from plausibility.common import Suite, sd, wmean

DATA = "site/data/cbb"
RATINGS = "Basketball team ratings"
TEAMS = "Basketball team pages"
MATCHUP = "Basketball matchup tool"
THREES = "Three-point luck article"
LINES = "Basketball matchup tool lines"
TEMPO = "Tempo article"
HOME = "Home court article"
NEWYEAR = "New Year's article"
CLOSE = "Close-games article"
TODAY = "Today's basketball games"
RECORD = "Basketball forecast record"
TOURNEY = "NCAA tournament hub"
RACES = "Conference title races"


PLAYER_FIELDS = ["id", "name", "pos", "g", "gs", "min", "pts", "reb", "ast", "stl", "blk", "tov", "fgm", "fga", "tpm", "tpa", "ftm", "fta"]
# Bounds from the game: 40 minutes and overtimes (the most in one game through Dec 7 2026 was 50), and a season average no
# player holds (the most points in one game through Dec 7 2026 was 46).
PLAYER_MAX = {"min": 46, "pts": 42, "reb": 22, "ast": 16}
PLAYER_MAX_FROM = 5           # games before the per-game bounds apply: one game can be a 46-point game
GAME_MAX = {"min": 70, "pts": 80, "reb": 40, "ast": 30}       # what no player has done in one game
# The source's own lines: in the six finished seasons on file, 5 of about 22,700 players with 100 minutes had points that
# are not their makes added up (two in 2021-22, three in 2024-25). A few are the source's and are shown as given; many
# would mean the columns are not what they were.
POINTS_OFF_SHARE = 0.005


def player_problems(doc: dict, rows: list[dict], games: dict) -> tuple[list[str], int]:
    """(what is wrong with the team pages' players file, players checked). One row a player and team, most minutes first;
    a line a player could have: starts within games, makes within tries, threes within all shots, per-game figures inside
    the game's limits (a season's from his fifth
    game, one game's before); points that are the makes added up (two a field goal, one more a three, one a free throw)
    for all but a few players (the source has a few such lines);
    a team's players score no more than the team has in its final games, and most of it; a team with five final games
    has at least five players."""
    bad, n, off = [], 0, []
    if doc.get("fields") != PLAYER_FIELDS:
        return [f"fields are {doc.get('fields')}"], 0
    F = {k: i for i, k in enumerate(PLAYER_FIELDS)}
    known = {str(r["id"]): r for r in rows}
    for tid, ps in doc["teams"].items():
        team = known.get(tid, {}).get("team", tid)
        if tid not in known:
            bad.append(f"{tid} is not a rated team")
            continue
        order = [(-p[F["min"]], p[F["name"]], p[F["id"]]) for p in ps]
        if order != sorted(order) or len({p[F["id"]] for p in ps}) != len(ps):
            bad.append(f"{team}: players are not one row each, most minutes first")
        for p in ps:
            n += 1
            v = dict(zip(PLAYER_FIELDS, p, strict=True)) if len(p) == len(PLAYER_FIELDS) else None
            if (v is None or not v["name"] or v["g"] < 1 or not 0 <= v["gs"] <= v["g"] or v["min"] < 1
                    or any(v[k] < 0 for k in PLAYER_FIELDS[5:]) or v["fgm"] > v["fga"] or v["tpm"] > v["tpa"] or v["ftm"] > v["fta"]
                    or v["tpa"] > v["fga"] or v["tpm"] > v["fgm"]
                    or any(v[k] / v["g"] > (top if v["g"] >= PLAYER_MAX_FROM else GAME_MAX[k]) for k, top in PLAYER_MAX.items())):
                bad.append(f"{team}: {p}")
            elif v["pts"] != 2 * v["fgm"] + v["tpm"] + v["ftm"]:
                off.append(f"{team}: {p}")
        final = [g for g in games.get(tid, []) if g[4] == "final"]
        scored, mine = sum(g[5] for g in final), sum(p[F["pts"]] for p in ps)
        # Most, not all: the source has no player lines for a few games (11 of 3,600 team-games through Dec 7 2026; the
        # team furthest short that day had 81% of its points on its players' lines after nine games).
        if mine > scored or (len(final) >= 5 and (len(ps) < 5 or mine < 0.7 * scored)):
            bad.append(f"{team}: {len(ps)} players with {mine} points against {scored} in {len(final)} final games")
    if len(off) > max(3, POINTS_OFF_SHARE * n):
        bad.append(f"{len(off)} of {n} players' points are not their makes added up, e.g. {off[0]}")
    return bad, n


def run(suite: Suite) -> None:
    d, meta = suite.load(f"{DATA}/ratings.json"), suite.load(f"{DATA}/meta.json")
    rows = d["teams"]
    ids = [r["id"] for r in rows]
    suite.check(RATINGS, "One row per Division I team", len(ids) == len(set(ids)) and 300 <= len(ids) <= 400 and len(ids) == meta["teams"],
                f"{len(ids)} teams")
    bad = [r["team"] for r in rows if abs(r["net"] - (r["off"] + r["def"])) > 0.11]
    suite.check(RATINGS, "Net rating is offense plus defense", not bad, f"e.g. {bad[0]}" if bad else f"{len(rows)} teams")
    suite.ranks_match(RATINGS, "Rank follows the net rating", rows, "rank", "net", exact=False)      # ratings are published rounded
    m = wmean([r["net"] for r in rows])
    suite.within(RATINGS, "The average Division I team's net rating is near zero", m, -4, 4, ".2f", "mean")
    s = sd([r["net"] for r in rows])
    # The spread was 15.0 points per 100 possessions on Nov 25 2026 (about six games a team, on top of last season's
    # ratings). Under 4 would mean the ratings were flattened toward league average; over 25, that they were not shrunk.
    suite.within(RATINGS, "Net ratings spread like team strength does (4 to 25 points per 100 possessions)", s, 4, 25, ".1f", "sd")
    far = [r["team"] for r in rows if abs(r["net"]) > 80 or abs(r["off"]) > 60 or abs(r["def"]) > 60]
    suite.check(RATINGS, "No team is implausibly far from average", not far, f"e.g. {far[0]}" if far else f"largest net {max(abs(r['net']) for r in rows):.1f}")
    off = [r["team"] for r in rows if not 55 <= r["tempo"] <= 82]
    suite.check(RATINGS, "Every team's tempo is between 55 and 82 possessions", not off, f"e.g. {off[0]}" if off else f"league {meta['league_tempo']}")
    short = [r["team"] for r in rows if r["w"] + r["l"] < r["games"] or min(r["w"], r["l"], r["games"]) < 0]
    suite.check(RATINGS, "No team has more rated games than games played", not short, f"e.g. {short[0]}" if short else "")
    games = suite.load(f"{DATA}/team_games.json")["teams"]
    slugs = [r.get("slug") for r in rows]
    suite.check(TEAMS, "Every team has its own page address", all(slugs) and len(set(slugs)) == len(slugs), f"{len(set(slugs))} addresses")
    bad = [r["team"] for r in rows
           if (r["w"], r["l"]) != (sum(g[4] == "final" and g[5] > g[6] for g in games.get(str(r["id"]), [])),
                                   sum(g[4] == "final" and g[5] < g[6] for g in games.get(str(r["id"]), [])))]
    suite.check(TEAMS, "Every team's record is the results listed on its page", not bad, f"e.g. {bad[0]}" if bad else f"{len(rows)} teams")
    odd = [r["team"] for r in rows for g in games.get(str(r["id"]), [])
           if g[4] == "final" and not (10 <= min(g[5], g[6]) and max(g[5], g[6]) <= 180)]      # seen through Nov 24 2026: 17 to 143
    suite.check(TEAMS, "Every final score is a basketball score (10 to 180 points a side)", not odd, f"e.g. {odd[0]}" if odd else "")
    if suite.path(f"{DATA}/team_players.json").exists():          # CBB-ROSTER: written by the first export after it shipped
        tp = suite.load(f"{DATA}/team_players.json")
        pb, n_p = player_problems(tp, rows, games)
        suite.check(TEAMS, "Every player's season line is one he could have, and a team's players score what the team scored",
                    not pb and tp.get("through") == d["through"], pb[0] if pb else f"{n_p:,} players through {tp.get('through')}")
        if suite.path(f"{DATA}/player_urls.json").exists():
            ub = player_url_problems(suite.load(f"{DATA}/player_urls.json"), tp)
            suite.check(TEAMS, "Every player with 100 minutes has a page address of his own", not ub, ub[0] if ub else "")
        if suite.path(f"{DATA}/player_bio.json").exists():        # CBB-BIO: written by the first export after it shipped
            bio = suite.load(f"{DATA}/player_bio.json")
            bb = bio_problems(bio, tp)
            suite.check(TEAMS, "A player's height, weight, jersey and hometown are ones a player could have", not bb,
                        bb[0] if bb else f"{len(bio['players']):,} players")
    ids = {r["id"] for r in rows}
    lost = [r["team"] for r in rows for g in games.get(str(r["id"]), []) if g[1] is not None and g[1] not in ids]
    suite.check(TEAMS, "Every linked opponent is a team with a page", not lost, f"e.g. {lost[0]}" if lost else "")
    mu = meta.get("matchup") or {}
    ok = all(k in mu for k in ("efficiency", "tempo", "home_court", "margin_sd")) and 90 <= mu["efficiency"] <= 120 \
        and 60 <= mu["tempo"] <= 76 and 7 <= mu["margin_sd"] <= 16
    suite.check(MATCHUP, "The league terms are basketball-sized (efficiency 90 to 120, tempo 60 to 76, margin spread 7 to 16)", ok, str(mu))
    if ok:
        a, b = rows[0], rows[len(rows) // 2]
        poss = a["tempo"] + b["tempo"] - mu["tempo"]
        pa = poss * (mu["efficiency"] + a["off"] - b["def"]) / 100
        pb = poss * (mu["efficiency"] + b["off"] - a["def"]) / 100
        suite.check(MATCHUP, "The top team is expected to beat a middle team on a neutral court, by a basketball score",
                    pa > pb and 40 <= pb <= pa <= 130, f"{a['team']} {pa:.0f}, {b['team']} {pb:.0f}")
    suite.within(RATINGS, "Home court is worth between 1 and 6 points", meta["home_court_points"], 1, 6, ".1f", "points")
    suite.check(RATINGS, "The model's version and state are published", meta.get("model", {}).get("state") in ("validated", "experimental")
                and bool(meta.get("model", {}).get("version")), str(meta.get("model", {}).get("state")))
    ap_poll(suite, d, rows)
    if suite.path(f"{DATA}/today.json").exists():                  # HAB-6: written by every export since it shipped
        today(suite, d)
    three_point(suite, {r["id"]: r for r in rows})
    if suite.path(f"{DATA}/lines.json").exists():                  # REV-8 M3: written by every export since it shipped
        lines(suite, d)
    tempo(suite)
    home_court(suite, rows)
    if suite.path(f"{DATA}/nonconf.json").exists():               # CBB-NONCONF: written by the first export after it shipped
        bad = nonconf_problems(suite.load(f"{DATA}/nonconf.json"), rows)
        suite.check(NEWYEAR, "The correlations recount from the published points, every difference is one a conference allows, and this season's table is a ranking",
                    not bad, bad[0] if bad else f"{len(suite.load(f'{DATA}/nonconf.json')['points']):,} team-seasons")
    if suite.path(f"{DATA}/close.json").exists():                 # CBB-CLOSE: written by the first export after it shipped
        bad = close_problems(suite.load(f"{DATA}/close.json"), rows, suite.load(f"{DATA}/team_games.json"))
        suite.check(CLOSE, "The correlation and the bands recount from the published points, and each team's close-game record recounts from its games",
                    not bad, bad[0] if bad else f"{len(suite.load(f'{DATA}/close.json')['points']):,} team-seasons")
    if suite.path(f"{DATA}/tournament_history.json").exists():      # REV-8: written once from past seasons
        tournament(suite)
    races(suite, d)


RACE_NAMES = ("Each conference's title chances are shares between 0 and 1 that add to one",
              "Each race's teams are rated members of that conference",
              "The races are from the same morning as the ratings",
              "A race with no games left gives the title to the teams with the best record, shared equally",
              "The title model's version and state are published")


def races(suite: Suite, ratings: dict) -> None:
    """The conference title races (CBB-CONF-RACE, cbb/export_site_data.py conference_races). Written by the daily export
    from the morning it shipped; until then not run. Chances are rounded to four places, so a conference's add to one
    within 0.005 (at most 20 teams). A finished race has no simulation left in it: its chances are the final shares."""
    if not suite.path(f"{DATA}/races.json").exists():      # committed data, not a build product: never left out as build-only
        for n in RACE_NAMES:
            suite.not_run(RACES, n, f"not run here: needs {DATA}/races.json (the daily export writes it)")
        return
    r = suite.load(f"{DATA}/races.json")
    conf_of = {str(t["id"]): t["conf"] for t in ratings["teams"]}
    sums = [c for c, x in r["conferences"].items()
            if not (abs(sum(x["chance"].values()) - 1) <= 0.005 and all(0 <= v <= 1 for v in x["chance"].values()) and x["left"] >= 0)]
    suite.check(RACES, RACE_NAMES[0], not sums and len(r["conferences"]) >= 25,
                f"e.g. {sums[0]}" if sums else f"{len(r['conferences'])} conferences")
    stray = [f"{k} in {c}" for c, x in r["conferences"].items() for k in x["chance"] if conf_of.get(k) != c]
    suite.check(RACES, RACE_NAMES[1], not stray, f"e.g. {stray[0]}" if stray else "")
    import datetime
    gap = (datetime.date.fromisoformat(r["on"]) - datetime.date.fromisoformat(ratings["through"])).days
    suite.check(RACES, RACE_NAMES[2], 0 <= gap <= 4, f"{r['on']} against {ratings['through']}")
    done = [c for c, x in r["conferences"].items() if x["left"] == 0
            and len({v for v in x["chance"].values() if v > 0}) > 1]
    suite.check(RACES, RACE_NAMES[3], not done, f"e.g. {done[0]}" if done else "")
    m = r.get("model", {})
    suite.check(RACES, RACE_NAMES[4], m.get("model") == "cbb_conf_race" and m.get("state") in ("validated", "experimental")
                and bool(m.get("version")), str(m))


def tournament(suite: Suite) -> None:
    """The hub's past record (REV-8, cbb/tournament/history.py). Each tournament's 64-team bracket has 32 first-round
    winners, 16 Sweet 16 teams, 4 Final Four teams and one champion, so the bands' counts must close. Bounds: in the
    2022-2025 tournaments the higher-rated team won 71% of bracket games and the better seed 72%. Below 55% would put the
    ratings near a coin flip; above 85% would be far beyond what their game forecasts claim (the favorite of a close
    tournament game is not an 85% favorite): either means a broken rank or a swapped result."""
    h = suite.load(f"{DATA}/tournament_history.json")
    n, b = len(h["seasons"]), h["bands"]
    closes = (h["bracket_teams"] == sum(x["teams"] for x in b) == 64 * n and sum(x["won_one"] for x in b) == 32 * n
              and sum(x["sweet16"] for x in b) == 16 * n and sum(x["final4"] for x in b) == 4 * n and sum(x["titles"] for x in b) == n)
    suite.check(TOURNEY, "Each past bracket's rounds add up (64, 32, 16, 4 and 1 a tournament)", closes, f"{n} tournaments")
    nested = [x["lo"] for x in b if not x["teams"] >= x["won_one"] >= x["sweet16"] >= x["final4"] >= x["titles"] >= 0]
    tiled = all(b[i]["hi"] + 1 == b[i + 1]["lo"] for i in range(len(b) - 1)) and b[0]["lo"] == 1
    suite.check(TOURNEY, "Rank bands start at 1 without gaps, and no band goes further than it started", not nested and tiled,
                f"e.g. band from {nested[0]}" if nested else f"{len(b)} bands")
    suite.check(TOURNEY, "The best-rated band wins more tournament games than the lowest", b[0]["mean_wins"] > b[-1]["mean_wins"],
                f"{b[0]['mean_wins']} against {b[-1]['mean_wins']}")
    r, s = h["higher_rated_won"] / h["rated_games"], h["better_seed_won"] / h["seeded_games"]
    suite.check(TOURNEY, "The higher-rated team and the better seed each win 55% to 85% of bracket games",
                0.55 <= r <= 0.85 and 0.55 <= s <= 0.85 and h["rated_games"] == 63 * n, f"{r:.3f} and {s:.3f}")


PAGE_MINUTES = 100            # cbb/export_site_data.py: the minutes at which a player gets a page


def player_url_problems(reg: dict, doc: dict) -> list[str]:
    """What is wrong with the player pages' addresses (CBB-PLAYERS): every player with a page's worth of minutes this
    season has one; an address is the player's name and his id, and no two players share one."""
    bad = []
    k_id, k_name, k_min = (PLAYER_FIELDS.index(k) for k in ("id", "name", "min"))
    for ps in doc["teams"].values():
        bad += [f"{p[k_name]} has {p[k_min]} minutes and no address" for p in ps if p[k_min] >= PAGE_MINUTES and str(p[k_id]) not in reg]
    seen: dict[str, str] = {}
    for pid, paths in reg.items():
        if not paths or len(set(paths)) != len(paths):
            bad.append(f"player {pid}: addresses {paths}")
        for path in paths:
            if not path.endswith(f"-{pid}") or not all(c.isdigit() or "a" <= c <= "z" or c == "-" for c in path) or path in seen:
                bad.append(f"player {pid}: address {path!r}" + (f" is also player {seen[path]}'s" if path in seen else ""))
            seen[path] = pid
    return bad


BIO_FIELDS = ["jersey", "height", "weight", "hometown"]
# Inches and pounds. The roster of Dec 9 2026 ran 65 to 93 inches (a 7-foot-9 player is real) and 140 to 330 pounds.
BIO_HEIGHT, BIO_WEIGHT, BIO_SHARE = (60, 94), (125, 360), 0.85


def bio_problems(bio: dict, doc: dict) -> list[str]:
    """What is wrong with the player pages' roster facts (CBB-BIO): only players with a page this season have a row;
    a height and weight a player could have, a jersey of one or two digits, a hometown that is a place's name; and
    most players with a page have a row (98.7% matched their roster row on Dec 9 2026)."""
    if bio.get("fields") != BIO_FIELDS or bio.get("season") != doc.get("season"):
        return [f"fields are {bio.get('fields')} for season {bio.get('season')}"]
    k_id, k_min = PLAYER_FIELDS.index("id"), PLAYER_FIELDS.index("min")
    paged = {str(p[k_id]) for ps in doc["teams"].values() for p in ps if p[k_min] >= PAGE_MINUTES}
    bad = []
    for pid, v in bio["players"].items():
        ok = pid in paged and isinstance(v, list) and len(v) == len(BIO_FIELDS) and any(x is not None for x in v)
        if ok:
            jersey, height, weight, home = v
            ok = ((jersey is None or (isinstance(jersey, str) and jersey.isdigit() and len(jersey) <= 2))
                  and (height is None or (isinstance(height, int) and BIO_HEIGHT[0] <= height <= BIO_HEIGHT[1]))
                  and (weight is None or (isinstance(weight, int) and BIO_WEIGHT[0] <= weight <= BIO_WEIGHT[1]))
                  and (home is None or (isinstance(home, str) and 2 <= len(home) <= 60 and home == home.strip() and not any(c.isdigit() or c in "<>" for c in home))))
        if not ok:
            bad.append(f"player {pid}: {v}")
    if paged and len(set(bio["players"]) & paged) < BIO_SHARE * len(paged):
        bad.append(f"{len(set(bio['players']) & paged)} of {len(paged)} players with a page have roster facts")
    return bad


def ap_poll(suite: Suite, d: dict, rows: list[dict]) -> None:
    """The AP rank shown beside Sparvi's (TRAFFIC-3): a real Top 25, dated, and not far from the ratings."""
    ranked = sorted(r["ap"] for r in rows if r.get("ap") is not None)
    if d.get("ap_date") is None:
        suite.check(RATINGS, "No AP rank is shown without a poll date", not ranked, f"{len(ranked)} ranked teams")
        return
    # A Top 25 has 25 places; ties at the bottom have made it 26, and a ranked team outside Division I's rated teams
    # would make it fewer. Ranks run 1 to 25 with none skipped at the top.
    suite.check(RATINGS, "The AP poll is a Top 25 (23 to 27 ranked teams, ranks 1 to 25, a single No. 1)",
                23 <= len(ranked) <= 27 and ranked[0] == 1 and ranked.count(1) == 1 and ranked[-1] <= 25, f"{len(ranked)} ranked, {ranked[:3]}…{ranked[-1:]}")
    gap = (date.fromisoformat(d["through"]) - date.fromisoformat(d["ap_date"])).days
    # Polls come out on Mondays through the season and once after the title game; the ratings run through yesterday.
    suite.check(RATINGS, "The AP poll's date is not after the ratings' date by more than two days", gap >= -2, f"{d['ap_date']} against {d['through']}")
    inside = sum(1 for r in rows if r.get("ap") is not None and r["rank"] <= 75)
    # On Dec 6 2026 every one of the AP's 25 was in the rating's top 60. Fewer than 15 in the top 75 would mean the
    # ranks were joined to the wrong teams.
    suite.check(RATINGS, "Most AP-ranked teams are in the rating's top 75", inside >= 15, f"{inside} of {len(ranked)}")


def lines(suite: Suite, ratings: dict) -> None:
    """The sportsbook lines the matchup tool shows (REV-8 M3). In the two books' lines of 2021-2027 (12,509 rows, measured
    Dec 18 2026) the largest spread was 49.5 points and totals ran 120 to 192; the bounds leave room on both. A line must
    be for a scheduled game of the next three days, between two rated teams, once each."""
    li = suite.load(f"{DATA}/lines.json")
    ids = {r["id"] for r in ratings["teams"]}
    import datetime
    start = datetime.date.fromisoformat(li["as_of"])
    bad = [g["id"] for g in li["games"] if not (abs(g["spread"]) <= 60 and (g["total"] is None or 90 <= g["total"] <= 220)
                                                 and 0 <= (datetime.date.fromisoformat(g["day"]) - start).days <= 2
                                                 and g["home_id"] in ids and g["away_id"] in ids and g["home_id"] != g["away_id"]
                                                 and g["book"] in ("Draft Kings", "Bovada"))]
    once = len({g["id"] for g in li["games"]}) == len(li["games"])
    suite.check(LINES, "Each line is basketball-sized, for a coming game between two rated teams, once", not bad and once,
                f"e.g. game {bad[0]}" if bad else f"{len(li['games'])} games")
    gap = (start - datetime.date.fromisoformat(ratings["through"])).days
    suite.check(LINES, "The lines are from the same morning as the ratings", 0 <= gap <= 4, f"{li['as_of']} against {ratings['through']}")


def tempo(suite: Suite) -> None:
    """The tempo article's file (CBB-TEMPO), past seasons only. Bounds: a Division I game has about 68 possessions (the
    fifths' averages ran 63 to 73 in 2021-22 to 2024-25); the ratings' forecast margin misses by 11 to 12 points (SD) in
    every season since 2021-22; an underdog by 20 or more points per 100 possessions won 4% to 7% of the time, and by 0
    to 5 about 43% to 48%."""
    d = suite.load(f"{DATA}/tempo.json")
    parts = [d["fit"], d["check"]]
    suite.check(TEMPO, "Five fifths and five gap bands in each part, slowest first",
                all(len(x["spread"]) == 5 and len(x["bands"]) == 5 and [r["poss"] for r in x["spread"]] == sorted(r["poss"] for r in x["spread"])
                    for x in parts), f"{[len(x['spread']) for x in parts]}")
    odd = [r for x in parts for r in x["spread"] if not (55 <= r["poss"] <= 80 and 9 <= r["sd"] <= 14 and r["ci90"][0] < r["sd"] < r["ci90"][1])]
    suite.check(TEMPO, "The spread of results is basketball-sized (9 to 14 points at 55 to 80 possessions), inside its interval", not odd,
                f"e.g. {odd[0]}" if odd else "10 fifths")
    cells = [(b["from"], k, b[k]) for x in parts for b in x["bands"] for k in ("slow", "mid", "fast")]
    bad = [c[:2] for c in cells if not (0 <= c[2]["ci90"][0] <= c[2]["rate"] <= c[2]["ci90"][1] <= 0.6 and 0 <= c[2]["rule"] <= 0.5 and c[2]["games"] >= 100)]
    suite.check(TEMPO, "Every underdog win rate is a rate under 60%, inside its interval, from at least 100 games", not bad,
                f"e.g. {bad[0]}" if bad else f"{len(cells)} cells")
    order = [[(b["slow"]["rate"] + b["mid"]["rate"] + b["fast"]["rate"]) / 3 for b in x["bands"]] for x in parts]
    suite.check(TEMPO, "Underdogs win less often the further behind they are", all(o == sorted(o, reverse=True) for o in order),
                str([[round(v, 3) for v in o] for o in order]))
    suite.check(TEMPO, "Slow games are slower than fast ones", all(x["slow_poss"] < x["fast_poss"] for x in parts),
                str([(x["slow_poss"], x["fast_poss"]) for x in parts]))
    r = d["rule"]
    suite.check(TEMPO, "The rule's spread is near the fixed one at the reference pace, and grows with pace (power 0 to 1)",
                abs(r["s0"] - r["sd_fixed"]) < 0.5 and 0 < r["b"] < 1 and 9 <= r["sd_fixed"] <= 14, str(r))
    curves = d["curves"]
    flat = [c["from"] for c in curves if not (len(c["rule"]) == len(c["fixed"]) == len(d["curve_poss"])
                                             and all(0 <= v <= 0.5 for v in c["rule"] + c["fixed"]))]
    suite.check(TEMPO, "Each band's curves give the underdog a chance under 50% at every pace", not flat, f"e.g. {flat[0]}" if flat else f"{len(curves)} bands")
    suite.check(TEMPO, "The slow-against-fast difference is a few points at most, inside its interval",
                all(x["ci90"][0] <= x["slow_minus_fast"] <= x["ci90"][1] and abs(x["slow_minus_fast"]) < 0.1 for x in parts),
                str([x["slow_minus_fast"] for x in parts]))


def _corr(x: list[float], y: list[float]) -> float:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    return sxy / (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5


def close_problems(d: dict, rows: list[dict], games: dict) -> list[str]:
    """What is wrong with the close-games article's file (CBB-CLOSE). Bounds: on its first run (2021-22 to 2025-26) a
    close record's correlation with later close games was 0.08, so one over 0.3 is not this comparison; a counted team
    had 4 to 16 close games before February 1 and 3 to 12 after, so 3 to 25 and 3 to 20; a rating is within 60 points per
    100 possessions of average. `rows`: this morning's ratings; `games`: team_games.json."""
    bad = []
    pts, check = d["points"], d["check"]
    if any(len(p) != 6 or not (0 <= p[1] <= 1 and 0 <= p[3] <= 1 and d["min_close_before"] <= p[2] <= 25
                               and d["min_close_after"] <= p[4] <= 20 and abs(p[5]) <= 60) for p in pts):
        bad.append("a team-season has a share outside 0 to 1, or more or fewer close games than a counted team can have")
    seasons = sorted({p[0] for p in pts})
    if seasons != [s["season"] for s in d["seasons"]] or check != seasons[-1] or sum(s["teams"] for s in d["seasons"]) != len(pts):
        bad.append("the points are not one a team for the seasons listed")
    m = {x["key"]: x for x in d["measures"]}
    if list(m) != ["close", "record", "rating"]:
        return bad + ["the measures are not the three the article names"]
    for part, pick in (("fit", lambda p: p[0] != check), ("check", lambda p: p[0] == check)):
        own = [p for p in pts if pick(p)]
        x = m["close"][part]
        if not (-0.2 <= x["ci90_close"][0] <= x["r_close"] <= x["ci90_close"][1] <= 0.3):
            bad.append(f"{part}: the close record's correlation is outside its interval, or one this comparison could not give")
        if abs(_corr([p[1] for p in own], [p[3] for p in own]) - x["r_close"]) > 0.01:
            bad.append(f"{part}: the correlation does not recount from the points")
        if abs(_corr([p[5] for p in own], [p[3] for p in own]) - m["rating"][part]["r_close"]) > 0.01:
            bad.append(f"{part}: the rating's correlation does not recount from the points")
        hi, mid, lo = d["bands"][part]
        for band, keep in ((hi, lambda p: p[1] >= 0.75), (mid, lambda p: 0.25 < p[1] < 0.75), (lo, lambda p: p[1] <= 0.25)):
            use = [p for p in own if keep(p)]
            after = sum(p[4] for p in use)
            if len(use) != band["teams"] or after != band["after"]["games"] or sum(p[2] for p in use) != band["before"]["games"] \
                    or abs(sum(p[3] * p[4] for p in use) - band["after"]["wins"]) > 1.5 or not 0.3 < band["after"]["share"] < 0.7:
                bad.append(f"{part}: the band '{band['band']}' does not recount from the points")
    now = d["now"]
    teams = now["teams"]
    by_slug = {r["slug"]: r for r in rows}
    if len({t["slug"] for t in teams}) != len(teams) or len(teams) != len(rows) or any(t["slug"] not in by_slug for t in teams):
        return bad + ["this season's table is not one row for each rated team"]
    f = {k: i for i, k in enumerate(games["fields"])}
    for t in teams:
        r = by_slug[t["slug"]]
        w = lost = 0
        for g in games["teams"].get(str(r["id"]), []):
            if g[f["status"]] == "final" and g[f["opp"]] is not None and g[f["pf"]] is not None and g[f["pa"]] is not None:
                diff = g[f["pf"]] - g[f["pa"]]
                w, lost = w + (0 < diff <= d["close"]), lost + (-d["close"] <= diff < 0)
        if (t["cw"], t["cl"]) != (w, lost) or t["cw"] > r["w"] or t["cl"] > r["l"]:
            bad.append(f"{t['team']}: its close-game record does not recount from its games")
            break
    if now["through"] != games["through"]:
        bad.append("this season's table is not from the same morning as the games")
    return bad


def nonconf_problems(d: dict, rows: list[dict]) -> list[str]:
    """What is wrong with the New Year's article's file (CBB-NONCONF). Bounds: on its first run (2021-22 to 2025-26) the
    four correlations ran 0.50 to 0.79, so one under 0.2 or over 0.95 is not this comparison; a team's record sat within
    0.62 of its conference's average share of games won, its scoring margin within 31 points, its rating within 30 points
    per 100 possessions and its conference margin within 24 points a game (so 1, 45, 60 and 35). Every column is a
    difference from a conference's average, so each season's values average zero. `rows`: this morning's ratings."""
    bad = []
    keys = ["record", "margin", "rating", "prior"]
    if [m["key"] for m in d["measures"]] != keys:
        return ["the four measures are not the four the article names"]
    for m in d["measures"]:
        for part in ("fit", "check"):
            x = m[part]
            if not (0.2 <= x["ci90"][0] <= x["r"] <= x["ci90"][1] <= 0.95 and x["n"] >= 200 and 0 < x["r_win"] < 0.95):
                bad.append(f"{m['label']} ({part}): a correlation outside its interval, or one this comparison could not give")
    pts, check = d["points"], d["check"]
    limit = [None, 1, 45, 60, 60, 35]
    if any(len(p) != 6 or any(p[i] is not None and abs(p[i]) > limit[i] for i in range(1, 6)) or p[5] is None for p in pts):
        bad.append("a team-season is further from its conference's average than a team can be")
    seasons = sorted({p[0] for p in pts})
    if seasons != [s["season"] for s in d["seasons"]] or check != seasons[-1] or sum(s["teams"] for s in d["seasons"]) != len(pts):
        bad.append("the points are not one a team for the seasons listed")
    for s in seasons:
        own = [p for p in pts if p[0] == s]
        if any(abs(sum(p[i] for p in own) / len(own)) > lim for i, lim in ((1, 0.01), (2, 0.2), (3, 0.2), (5, 0.2))):
            bad.append(f"{s}: the differences from each conference's average do not average zero")
    for part, pick in (("fit", lambda p: p[0] != check), ("check", lambda p: p[0] == check)):
        own = [p for p in pts if pick(p)]
        for i, m in enumerate(d["measures"], start=1):
            use = [p for p in own if p[i] is not None]
            if len(use) != m[part]["n"] or abs(_corr([p[i] for p in use], [p[5] for p in use]) - m[part]["r"]) > 0.01:
                bad.append(f"{m['label']} ({part}): the correlation does not recount from the points")
    now = d["now"]
    teams = now["teams"]
    by_slug = {r["slug"]: r for r in rows}
    if len({t["slug"] for t in teams}) != len(teams) or len(teams) < 200 or any(t["slug"] not in by_slug for t in teams):
        bad.append("this season's table repeats a team, lists one without a rating, or lists too few")
    if not now["frozen"] and any((t["w"], t["l"], t["conf"]) != (by_slug[t["slug"]]["w"], by_slug[t["slug"]]["l"], by_slug[t["slug"]]["conf"])
                                 for t in teams if t["slug"] in by_slug):
        bad.append("this season's table does not carry the records the ratings page shows")
    confs: dict[str, list[dict]] = {}
    for t in teams:
        confs.setdefault(t["conf"], []).append(t)
    for c, ts in confs.items():
        n = len(ts)
        if (any(t["of"] != n or not (1 <= t["rec_rank"] <= n and 1 <= t["rate_rank"] <= n) for t in ts) or abs(sum(t["gap"] for t in ts)) > 1e-6
                or sorted(t["rate_rank"] for t in ts)[0] != 1 or min(t["rec_rank"] for t in ts) != 1 or any(abs(t["gap"]) >= n for t in ts)):
            bad.append(f"{c}: the two orders are not rankings of the same teams")
    if [t["gap"] for t in teams] != sorted((t["gap"] for t in teams), reverse=True):
        bad.append("this season's table is not in order")
    return bad


def home_court(suite: Suite, rows: list[dict]) -> None:
    """The home court article's file (CBB-HOME), past seasons only. Bounds: published estimates of Division I home court
    run about 2.5 to 4 points; here every season from 2020-21 to 2025-26 was between 2.7 and 3.4, conferences 1.5 to 4.5
    and crowd bands 2.1 to 3.5 (so 0.5 to 6 for any split of at least 200 games); a neutral floor has no edge. A team's
    measured edge ran -2.4 to 12.0 with a standard error near 2; its best estimate ran 1.7 to 5.3, and the 90% ranges 0.0 to 7.0."""
    d = suite.load(f"{DATA}/home_court.json")
    splits = [(k, r) for k in ("seasons", "crowds", "conferences") for r in d[k]] + [("kinds", r) for r in d["kinds"][:2]]
    odd = [(k, r["label"]) for k, r in splits if not (r["games"] >= 200 and 0.5 <= r["ci90"][0] <= r["edge"] <= r["ci90"][1] <= 6)]
    suite.check(HOME, "Every split's home edge is half a point to six, inside its interval, from at least 200 games", not odd,
                f"e.g. {odd[0]}" if odd else f"{len(splits)} splits")
    suite.check(HOME, "The league's edge is about three points and every season is near it",
                2.5 <= d["league"] <= 3.6 and all(abs(r["edge"] - d["league"]) < 1 for r in d["seasons"]) and len(d["seasons"]) >= 6,
                f"{d['league']} with seasons {[r['edge'] for r in d['seasons']]}")
    n = d["kinds"][2]
    suite.check(HOME, "The listed home team has no edge on a neutral floor", n["label"] == "Neutral floors" and abs(n["edge"]) < 0.6 and n["ci90"][0] < 0 < n["ci90"][1], str(n))
    crowd = [r["crowd"] for r in d["crowds"]]
    suite.check(HOME, "Crowd bands run from the smallest crowd to the largest, each a crowd a college arena holds",
                crowd == sorted(crowd) and len(set(crowd)) == len(crowd) and 100 <= crowd[0] and crowd[-1] <= 25000, str(crowd))
    confs = [r["label"] for r in d["conferences"]]
    suite.check(HOME, "Conferences are listed once each, largest edge first",
                len(set(confs)) == len(confs) >= 25 and [r["edge"] for r in d["conferences"]] == sorted((r["edge"] for r in d["conferences"]), reverse=True),
                f"{len(confs)} conferences")
    teams = d["teams"]
    known = {r["slug"]: r for r in rows}
    bad = [t["team"] for t in teams if not (t["slug"] in known and known[t["slug"]]["team"] == t["team"] and min(t["home_games"], t["road_games"]) >= d["min_games"]
                                            and -6 <= t["raw"] <= 14 and 1 <= t["se"] <= 3.5 and -1.5 <= t["lo"] < t["edge"] < t["hi"] <= 8.5)]
    suite.check(HOME, "Every listed team has a page, enough games, and an edge a building could have", not bad and len({t["slug"] for t in teams}) == len(teams) >= 300,
                f"e.g. {bad[0]}" if bad else f"{len(teams)} teams")
    pulled = [t["team"] for t in teams if not (abs(t["edge"] - d["league"]) <= abs(t["raw"] - d["league"]) + 0.01 and (t["edge"] - d["league"]) * (t["raw"] - d["league"]) >= -0.01)]
    suite.check(HOME, "A best estimate sits between the measured edge and the league's", not pulled, f"e.g. {pulled[0]}" if pulled else "")
    suite.check(HOME, "Teams are listed by best estimate, largest first", [t["edge"] for t in teams] == sorted((t["edge"] for t in teams), reverse=True), "")


def three_point(suite: Suite, rated: dict) -> None:
    """The three-point article's file (CBB-3PT). Bounds: Division I teams make about a third of their threes (33.6% to
    34.0% in each of the five past seasons, 33.0% through Dec 6 2026); a team's season rate has run from the low 20s to
    the high 40s early in a season; the largest points-a-game figure after eight games in 2021-22 to 2024-25 was 10.8."""
    d = suite.load(f"{DATA}/three_point.json")
    rows = d["teams"]
    ids = [r["id"] for r in rows]
    suite.check(THREES, "One row per rated team", len(ids) == len(set(ids)) and 300 <= len(ids) <= 400 and set(ids) <= set(rated),
                f"{len(ids)} teams")
    # The export writes this file and the ratings in one run. A pull request can carry one a day older than the other
    # until the next morning's run; more than three days apart means the article's file has stopped updating.
    ratings_through = suite.load(f"{DATA}/ratings.json")["through"]
    apart = abs((date.fromisoformat(d["through"]) - date.fromisoformat(ratings_through)).days)
    suite.check(THREES, "The three-point file is as recent as the ratings (within three days)", apart <= 3, f"{d['through']} against {ratings_through}")
    name = "Each team's net-rating rank is the ratings page's"
    if apart == 0:
        bad = [r["team"] for r in rows if r["rank"] != rated[r["id"]]["rank"] or (r["w"], r["l"]) != (rated[r["id"]]["w"], rated[r["id"]]["l"])]
        suite.check(THREES, name, not bad, f"e.g. {bad[0]}" if bad else f"{len(rows)} teams")
    else:
        suite.not_run(THREES, name, f"not run here: the two files are from different mornings ({d['through']}, {ratings_through})")
    suite.within(THREES, "The league makes about a third of its threes (29% to 38%)", d["league"], 0.29, 0.38, ".3f", "rate")
    mean = wmean([r["own"] for r in rows], [r["att"] * r["games"] for r in rows])
    suite.check(THREES, "Teams' own rates average to the league rate", abs(mean - d["league"]) < 0.005, f"{mean:.3f} against {d['league']:.3f}")
    odd = [r["team"] for r in rows if not (0.12 <= r["own"] <= 0.60 and 0.12 <= r["opp"] <= 0.60 and 8 <= r["att"] <= 45 and 8 <= r["opp_att"] <= 45)]
    suite.check(THREES, "Every team's rates and attempts are basketball-sized", not odd, f"e.g. {odd[0]}" if odd else f"{len(rows)} teams")
    # The expected rate sits between the league rate and the team's rate so far, inside its own range.
    between = lambda lo, x, hi: min(lo, hi) - 0.0011 <= x <= max(lo, hi) + 0.0011  # noqa: E731
    bad = [r["team"] for r in rows for s in ("own", "opp")
           if not (between(d["league"], r[f"{s}_exp"], r[s]) and r[f"{s}_lo"] < r[f"{s}_exp"] < r[f"{s}_hi"] and r[f"{s}_hi"] - r[f"{s}_lo"] < 0.12)]
    suite.check(THREES, "Each expected rate is between the league rate and the rate so far, inside its range", not bad,
                f"e.g. {bad[0]}" if bad else f"{len(rows)} teams")
    # Points a game: the sign follows the gap (own above expected helps, opponents above expected hurts), and the size is
    # three points for each make above the expected rate.
    def redo(r, s):
        return (1 if s == "own" else -1) * 3 * (r[s] - r[f"{s}_exp"]) * r["att" if s == "own" else "opp_att"]
    bad = [r["team"] for r in rows if abs(r["fade"] - (r["fade_own"] + r["fade_opp"])) > 0.011
           or any(abs(r[f"fade_{s}"] - redo(r, s)) > 0.25 for s in ("own", "opp"))]
    suite.check(THREES, "Points a game follow from the rates and attempts shown", not bad, f"e.g. {bad[0]}" if bad else f"{len(rows)} teams")
    big = max(abs(r["fade"]) for r in rows)
    suite.within(THREES, "No team has more than 16 points a game from three-point luck", big, 0, 16, ".1f", "largest")
    suite.within(THREES, "Across teams the points a game average near zero", wmean([r["fade"] for r in rows]), -0.75, 0.75, ".2f", "mean")
    order = [r["fade"] for r in rows]
    suite.check(THREES, "Teams are listed from most helped to most hurt", order == sorted(order, reverse=True), f"{order[0]} to {order[-1]}")
    h = d["history"]
    kept = h["kept"]
    suite.check(THREES, "A team keeps part of its own gap and less of its opponents' (both between 0 and 60%)",
                all(0 <= kept["opp"][k] < kept["own"][k] <= 0.6 for k in ("fit", "check")), str(kept))
    suite.check(THREES, "The past seasons' chart has a point per team-season, in percentage points",
                len(h["rows"]) >= 1500 and all(len(x) == 5 and max(abs(v) for v in x[1:]) <= 30 for x in h["rows"])
                and {x[0] for x in h["rows"]} == {*h["fit"], h["check"]}, f"{len(h['rows'])} points")
    suite.check(THREES, "Shooting luck in a team's results lowered its margin against forecast in past seasons",
                all(-1 < h["margin_slope"][k] < 0 for k in ("fit", "check")), str(h["margin_slope"]))
    record(suite, ratings_through)


def record(suite: Suite, ratings_through: str) -> None:
    """The live record (CBB-PAGES-2, site/data/cbb/graded.json): averages over the ledger's graded games."""
    d = suite.load(f"{DATA}/graded.json")
    by = {s["key"]: s for s in d["slices"]}
    a = by["all"]
    parts = {g: [s for s in d["slices"] if s["group"] == g] for g in ("month", "type")}
    ok = (a["games"] == d["games"] and d["games"] + d["pending"] + d["voided"] == d["forecasts"]
          and all(sum(s["games"] for s in v) == d["games"] for v in parts.values())
          and sum(c["games"] for c in d["calibration"]) == d["games"] and sum(x["games"] for x in d["by_day"]) == d["games"]
          and len(d["by_day"]) == d["days"] == a["days"] and all(1 <= s["days"] <= s["games"] for s in d["slices"]))
    suite.check(RECORD, "Every graded game is counted once in each breakdown", ok, f"{d['games']} games on {d['days']} days, {d['pending']} pending")
    # An average over all games is the games-weighted average of its parts (the file is rounded to three decimals).
    bad = [f"{g}/{k}" for g, v in parts.items() for k in ("mae", "mae_ratings", "mae_prior", "mae_home", "inside80", "fav_won", "total_mae")
           if abs(wmean([s[k] for s in v], [s["games"] for s in v]) - a[k]) > 0.002]
    suite.check(RECORD, "The months and the game types each average to the overall record", not bad, f"e.g. {bad[0]}" if bad else "seven measures")
    last = d["by_day"][-1]
    suite.check(RECORD, "The running record ends at the overall record, on the last graded day",
                last["date"] == d["through"] and d["by_day"][0]["date"] == d["first"] and last["to_date"]["games"] == d["games"]
                and all(abs(last["to_date"][k] - a[k]) < 1e-9 for k in ("mae", "mae_ratings", "mae_prior", "mae_home"))
                and [x["date"] for x in d["by_day"]] == sorted({x["date"] for x in d["by_day"]}), f"{d['first']} to {d['through']}")
    bad = [s["key"] for s in d["slices"] if not (all(0 <= s[k] <= 1 for k in ("inside80", "fav_won")) and 0.5 <= s["p_fav"] <= 1
                                                  and min(s[k] for k in ("mae", "mae_ratings", "mae_prior", "mae_home", "total_mae")) > 0)]
    suite.check(RECORD, "Shares are shares, a favorite has at least an even chance, and no forecast is perfect", not bad,
                f"e.g. {bad[0]}" if bad else f"{len(d['slices'])} slices")
    # The difference from a baseline is the two averages' difference, and its range holds it.
    bad = [f"{s['key']}/{b}" for s in d["slices"] for b in ("ratings", "prior", "home")
           if abs(s[f"edge_{b}"]["est"] - (s[f"mae_{b}"] - s["mae"])) > 0.002
           or (s[f"edge_{b}"]["lo"] is not None and not s[f"edge_{b}"]["lo"] <= s[f"edge_{b}"]["est"] <= s[f"edge_{b}"]["hi"])
           or ((s[f"edge_{b}"]["lo"] is None) != (s["days"] < 2))]
    suite.check(RECORD, "Each comparison is the difference of the two averages shown, inside its range", not bad, f"e.g. {bad[0]}" if bad else "")
    bad = [c for c in d["calibration"] if c["games"] and not (c["lo"] - 0.0006 <= c["predicted"] <= c["hi"] + 0.0006 and 0 <= c["won"] <= 1)]
    suite.check(RECORD, "Each group of favorites holds chances from its own band", not bad, f"{bad[0]}" if bad else f"{len(d['calibration'])} bands")
    # The registered backtest missed by 9.1 points over a season and the closing line by 8.8 on the development seasons;
    # the card calls anything under 8.0 over a season too good to be true. A hundred games move the average by about a
    # point, so 6.5 to 13 holds a short honest record and not a leak or a broken forecast.
    name, cover = "The forecast's average miss is basketball-sized (6.5 to 13 points)", "The 80% range holds between 65% and 92% of results"
    if a["games"] >= 100:
        suite.within(RECORD, name, a["mae"], 6.5, 13, ".2f", "miss")
        suite.within(RECORD, cover, a["inside80"], 0.65, 0.92, ".3f", "share")
    else:
        for n in (name, cover):
            suite.not_run(RECORD, n, f"not run here: {a['games']} graded games, under 100")
    m = d["market"]
    suite.check(RECORD, "The closing line's average is over graded games only, and is a line's (7 to 12 points)",
                m is None or (d["thin"] <= m["games"] <= d["games"] and 7 <= m["mae_line"] <= 12
                              and abs(m["forecast_minus_line"]["est"] - (m["mae"] - m["mae_line"])) < 0.002),
                "no line average shown" if m is None else f"{m['games']} games, {m['mae_line']}")
    # Forecasts are resolved the morning after. A pull request can carry a record a few days older than the ratings;
    # more than a week apart during a season means games have stopped being graded.
    apart = (date.fromisoformat(ratings_through) - date.fromisoformat(d["through"])).days
    suite.check(RECORD, "The record is graded up to within a week of the ratings", -1 <= apart <= 7, f"{d['through']} against {ratings_through}")


def today(suite: Suite, ratings: dict) -> None:
    """/cbb/today/ (HAB-6): the ledger's morning forecasts. Each 80% range must hold its own forecast, a chance must be a
    chance, and the file must be from the ratings' morning: its day is the day after the ratings' last games, or a few
    days on over a break (the export writes both in one run)."""
    t = suite.load(f"{DATA}/today.json")
    gap = (pd_date(t["day"]) - pd_date(ratings["through"])).days
    suite.check(TODAY, "Today's games are from the same morning as the ratings", 0 <= gap <= 4, f"{t['day']} against {ratings['through']}")
    bad = [g["id"] for g in t["games"] + t["last"] if not (g["lo80"] <= g["margin"] <= g["hi80"] and 0 <= g["p_home"] <= 1
                                                             and (g["p_home"] > 0.5) == (g["margin"] > 0) and 90 <= g["total"] <= 200)]
    suite.check(TODAY, "Each game's range holds its forecast, and the chance favors the same team", not bad,
                f"e.g. game {bad[0]}" if bad else f"{len(t['games'])} today, {len(t['last'])} resolved")
    off = [g["id"] for g in t["last"] if abs(g["actual"]) > 80 or not g["score"]]
    suite.check(TODAY, "Every resolved game has a basketball score", not off and (t["last_day"] or "") < t["day"],
                f"e.g. game {off[0]}" if off else str(t["last_day"]))


def pd_date(s: str):
    import datetime
    return datetime.date.fromisoformat(s[:10])
