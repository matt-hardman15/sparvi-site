"""College football plausibility tests (see plausibility/common.py).

Published (site/data/cfb, cfb/adjusted_ratings/output/metrics.json, site/data/status): ranks follow the power rating,
the rating is centered and equals its two published parts, the blend weights on the page are the fitted ones, the
opponent adjustment has a sensible size, each game is in both teams' logs with the same score, every score-gap game
has a decision, and the portal board's windows are coherent. Build only (the dbt database): no play credits a team
that didn't play in the game.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from plausibility.common import Suite, sd

RATINGS, GAMES, PBP, PORTAL = "Team ratings", "Team pages and game logs", "Play-by-play integrity", "Portal board"
MU = "Matchup tool"
GT = "no_gt"
ADJ_SIZE = (0.10, 1.00)        # sd(adjusted - raw) / sd(raw) EPA/play across FBS teams, end of season
PART_MIN_SHARE = 0.05          # each part of the blend moves teams by at least this share of the rating's spread
PARTS_TOL = 0.11               # power vs. pw_epa + pw_elo, each rounded to a tenth of a point
DECISIONS = {"keep", "repair_teams", "repair_scores", "keep_no_score", "exclude"}
CLASSES = {"swapped", "over", "under"}


def _weeks(suite: Suite):
    """(season, week, rows) for every season file: one dict per FBS team with the week's values."""
    meta = suite.load("site/data/cfb/meta.json")
    for season in meta["seasons"]:
        f = suite.load(f"site/data/cfb/team_week_{season}.json")
        for k, wk in enumerate(f["weeks"]):
            rows = []
            for t in f["teams"]:
                s = t["series"][GT]
                rows.append({"team": t["id"], **{fld: (s[fld][k] if fld in s else None) for fld in f["fields"]}})
            yield season, wk, rows


def _corr(a: list[float], b: list[float]) -> float:
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    den = sd(a) * sd(b) * len(a)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True)) / den if den else 0.0


def ratings(suite: Suite) -> None:
    meta = suite.load("site/data/cfb/meta.json")
    pm = meta.get("power_model", {})
    b_net, b_elo = pm.get("points_per_net_epa"), pm.get("points_per_elo")
    suite.check(RATINGS, "blend weights are published and positive", bool(b_net and b_elo and b_net > 0 and b_elo > 0),
                f"{b_net:.2f} points per 1.00 net EPA/play, {b_elo:.4f} per Elo point" if b_net and b_elo else "missing from meta.json")
    mfile = suite.path("cfb/adjusted_ratings/output/metrics.json")
    if mfile.exists() and b_net and b_elo:
        fit = json.loads(mfile.read_text(encoding="utf-8"))["power_model"]
        same = all(abs(fit[k] - pm[k]) < 1e-9 for k in ("points_per_net_epa", "points_per_elo", "home_points"))
        suite.check(RATINGS, "published blend weights are the fitted ones", same,
                    "" if same else f"meta.json {pm} vs. metrics.json {fit}")
        prose = suite.path("site/_generated/cfb.yml").read_text(encoding="utf-8")
        want = [f'pm_net: "{fit["points_per_net_epa"]:.1f}"', f'pm_elo: "{fit["points_per_elo"]:.4f}"']
        suite.check(RATINGS, "blend weights printed on the page are the fitted ones", all(w in prose for w in want),
                    ", ".join(want))

    bad_rank, bad_center, bad_parts, n_weeks, n_rows = [], [], [], 0, 0
    part_share, implied_r, adj_size = [], [], {"off": [], "def": []}
    last = {}
    for season, wk, rows in _weeks(suite):
        last[season] = (wk, rows)
        rated = [r for r in rows if r.get("power") is not None and r.get("rank") is not None]
        if not rated:
            continue
        n_weeks += 1; n_rows += len(rated)
        # Ranks follow the rating: published power is rounded to a tenth and the rank comes from the unrounded value,
        # so the test is that a higher shown rating never has a worse rank, ranks start at 1, and a rank is one more
        # than the number of teams ranked above (ties share a rank: 1, 2, 2, 4).
        by_rank = sorted(rated, key=lambda r: r["rank"])
        for i, r in enumerate(by_rank):
            above = sum(x["rank"] < r["rank"] for x in rated)
            if r["rank"] != above + 1 or (i and r["power"] > by_rank[i - 1]["power"]):
                bad_rank.append(f"{season} week {wk}: {r['team']} power {r['power']} rank {r['rank']}")
                break
        m = sum(r["power"] for r in rated) / len(rated)
        if abs(m) > 0.1:
            bad_center.append(f"{season} week {wk}: mean {m:+.2f}")
        if all(r.get("pw_epa") is not None and r.get("pw_elo") is not None for r in rated):
            worst = max(abs(r["power"] - r["pw_epa"] - r["pw_elo"]) for r in rated)
            if worst > PARTS_TOL:
                bad_parts.append(f"{season} week {wk}: off by {worst:.2f}")
    suite.check(RATINGS, "power ranks follow the power rating (ranked on the unrounded value; ties share a rank)", not bad_rank and n_rows > 0,
                f"{len(bad_rank)} weeks, e.g. {bad_rank[0]}" if bad_rank else f"{n_rows:,} team-weeks in {n_weeks} weeks")
    suite.check(RATINGS, "power rating is centered on the average FBS team every week", not bad_center,
                f"{len(bad_center)} weeks, e.g. {bad_center[0]}" if bad_center else f"{n_weeks} weeks within 0.1 points of zero")

    # The two parts, end of each season. Where the files carry them: they sum to the rating. Always: the Elo part
    # implied by the published weight leaves an EPA part that is the efficiency rating (it tracks net adjusted EPA
    # per play), and neither part is negligible.
    for season, (_wk, rows) in last.items():
        rated = [r for r in rows if all(r.get(k) is not None for k in ("power", "elo", "off_epa_adj", "def_epa_adj"))]
        if len(rated) < 20 or not b_elo:
            continue
        mean_elo = sum(r["elo"] for r in rated) / len(rated)
        elo_part = [r["pw_elo"] if r.get("pw_elo") is not None else b_elo * (r["elo"] - mean_elo) for r in rated]
        epa_part = [r["pw_epa"] if r.get("pw_epa") is not None else r["power"] - e for r, e in zip(rated, elo_part, strict=True)]
        spread = sd([r["power"] for r in rated])
        part_share.append((min(sd(epa_part), sd(elo_part)) / spread, season))
        implied_r.append((_corr(epa_part, [r["off_epa_adj"] - r["def_epa_adj"] for r in rated]), season))
        for side in ("off", "def"):
            raw = [r[f"{side}_epa"] for r in rated if r.get(f"{side}_epa") is not None]
            diff = [r[f"{side}_epa_adj"] - r[f"{side}_epa"] for r in rated if r.get(f"{side}_epa") is not None]
            adj_size[side].append((sd(diff) / sd(raw), season))
    if not bad_parts:
        suite.check(RATINGS, "power rating equals its EPA part plus its Elo part", bool(part_share),
                    f"{len(part_share)} seasons; where the two parts aren't in a file yet they follow from the published weights")
    else:
        suite.check(RATINGS, "power rating equals its EPA part plus its Elo part", False, f"{len(bad_parts)} weeks, e.g. {bad_parts[0]}")
    lo_r = min(implied_r, default=(0, None))
    suite.check(RATINGS, "the EPA part of the power rating is the efficiency rating", lo_r[0] >= 0.95,
                f"correlation with net adjusted EPA/play at least {lo_r[0]:.3f} (lowest: {lo_r[1]}; expected 0.95 or more)")
    lo_s = min(part_share, default=(0, None))
    suite.check(RATINGS, "neither part of the blend is negligible", lo_s[0] >= PART_MIN_SHARE,
                f"smaller part's spread is at least {lo_s[0]:.0%} of the rating's (lowest: {lo_s[1]}; expected {PART_MIN_SHARE:.0%} or more)")
    for side, label in (("off", "offense"), ("def", "defense")):
        v = adj_size[side]
        lo, hi = min(v, default=(0, None)), max(v, default=(0, None))
        suite.check(RATINGS, f"opponent adjustment of {label} EPA/play has a non-trivial, bounded size",
                    bool(v) and ADJ_SIZE[0] <= lo[0] and hi[0] <= ADJ_SIZE[1],
                    f"sd(adjusted − raw) is {lo[0]:.0%} ({lo[1]}) to {hi[0]:.0%} ({hi[1]}) of sd(raw) across FBS teams, end of season"
                    f" (allowed {ADJ_SIZE[0]:.0%} to {ADJ_SIZE[1]:.0%})")

    gaps = meta.get("poll_gaps")
    if gaps and meta["season"] in last:
        f = suite.load(f"site/data/cfb/team_week_{meta['season']}.json")
        k = f["weeks"].index(gaps["week"]) if gaps["week"] in f["weeks"] else None
        rank = {t["id"]: t["series"][GT]["rank"][k] for t in f["teams"]} if k is not None else {}
        bad = [r["team"] for r in gaps["rows"] if rank.get(r["team"]) != r["power"] or r["gap"] != r["power"] - r["ap"]]
        suite.check(RATINGS, "AP-vs-power gaps use the published power ranks", not bad and k is not None,
                    f"{len(bad)} teams, e.g. {bad[0]}" if bad else f"{len(gaps['rows'])} ranked teams, week {gaps['week']}")


def game_logs(suite: Suite) -> None:
    """Every game between two FBS teams is in both teams' logs, same week, with the scores mirrored: a team is never
    shown in a game its opponent didn't play."""
    meta = suite.load("site/data/cfb/meta.json")
    bad, n, too_many = [], 0, []
    for season in meta["seasons"]:
        logs = suite.load(f"site/data/cfb/team_games_{season}.json")["teams"]
        for team, rows in logs.items():
            if len(rows) > 16:
                too_many.append(f"{season} {team}: {len(rows)} games")
            for g in rows:
                if g["opp"] == team:
                    bad.append(f"{season} week {g['week']}: {team} plays itself")
                if g["opp"] not in logs:
                    continue
                n += 1
                mirror = [x for x in logs[g["opp"]] if x["week"] == g["week"] and x["opp"] == team
                          and x.get("pf") == g.get("pa") and x.get("pa") == g.get("pf")]
                if not mirror or (g.get("home") and mirror[0].get("home")):
                    bad.append(f"{season} week {g['week']}: {team} vs {g['opp']}")
    suite.check(GAMES, "every FBS-vs-FBS game is in both teams' logs with the same score", not bad and n > 0,
                f"{len(bad)} of {n:,} team-games, e.g. {bad[0]}" if bad else f"{n:,} team-games")
    suite.check(GAMES, "no team has more games in a season than a season holds", not too_many,
                too_many[0] if too_many else "16 at most")


def pbp(suite: Suite) -> None:
    listed = suite.load("site/data/status/cfb.json").get("score_gaps", [])
    f = suite.path("site/data/status/cfb_pbp_integrity.json")
    if not f.exists():
        suite.check(PBP, "every score-gap game has a documented decision", not listed, f"{len(listed)} games listed, no decision table")
        return
    t = json.loads(f.read_text(encoding="utf-8"))
    by_id = {g["id"]: g for g in t["games"]}
    allowed = DECISIONS | (set() if t.get("built") else {"pending"})
    missing = [g for g in listed if g["id"] not in by_id]
    undecided = [g for g in t["games"] if g.get("decision") not in allowed or g.get("class") not in CLASSES
                 or (g["class"] != "swapped" and g["decision"] in ("repair_teams", "repair_scores", "keep_no_score", "pending"))]
    pending = sum(g["decision"] == "pending" for g in t["games"])
    counts = {}
    for g in t["games"]:
        counts[g["decision"]] = counts.get(g["decision"], 0) + 1
    detail = (f"{len(missing)} listed games without a decision, e.g. {missing[0]['id']}" if missing else
              f"{len(undecided)} games with no valid decision, e.g. {undecided[0]['id']}" if undecided else
              f"{len(t['games'])} games: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))
              + (f" ({pending} swapped games are repaired at the next build)" if pending else ""))
    suite.check(PBP, "every score-gap game has a documented decision", not missing and not undecided and bool(t.get("rule")), detail)
    swapped_listed = [g for g in t["games"] if g["class"] == "swapped"]
    wrong = [g["id"] for g in swapped_listed if g["decision"] == "keep"]
    suite.check(PBP, "no game with home and away exchanged is used as it came", not wrong,
                f"{len(wrong)} games, e.g. {wrong[0]}" if wrong
                else f"{len(swapped_listed)} swapped games; the repair is in the pipeline and takes effect at the next build (the ratings shown still use them as they came)" if pending
                else f"{len(swapped_listed)} swapped games, each repaired or its running score ignored")

    # Build only: the plays themselves.
    name = "no team's offense or defense is credited in a game it didn't play"
    db = Path(os.environ.get("FOOTBALL_DB_PATH", suite.path("football/dbt/football.duckdb")))
    raw = suite.path("data/raw/cfb")
    if not suite.needs(PBP, name, db, raw):
        return
    import duckdb
    con = duckdb.connect(str(db), read_only=True)
    try:
        if not con.sql("select 1 from information_schema.tables where table_name = 'stg_cfb_plays'").fetchall():
            suite.not_run(PBP, name, "not run here: the football database has no college plays")
            return
        g = f"read_parquet('{(raw / 'games_*.parquet').as_posix()}')"
        n, bad, eg = con.sql(f"""
            select count(*), count(*) filter (where g.id is null or p.offense = p.defense
                     or not ((p.offense = g.homeTeam and p.defense = g.awayTeam) or (p.offense = g.awayTeam and p.defense = g.homeTeam))),
                   min(p.game_id) filter (where g.id is null or p.offense = p.defense
                     or not ((p.offense = g.homeTeam and p.defense = g.awayTeam) or (p.offense = g.awayTeam and p.defense = g.homeTeam)))
            from stg_cfb_plays p left join {g} g on g.id = p.game_id""").fetchone()
        suite.check(PBP, name, bad == 0 and n > 0, f"{bad:,} of {n:,} plays, e.g. game {eg}" if bad else f"{n:,} plays, each between its game's two teams")
    finally:
        con.close()


RANGE_HELD = 0.15
# Defenders' season counts (BOARD-DEFENSE): above anything a college season has held. The FBS records are about 190
# tackles, 24 sacks and 14 interceptions in a season; the bounds leave room and still catch a column read as another.
DEF_MAX = {"tkl": 220, "sack": 30, "int": 16}
# A sack is a tackle for loss, but the source's season lines do not always say so: in its 2016 to 2026 files 77 of
# 89,867 defenders' seasons credit more sacks than tackles for loss (20 of 7,652 in 2017, the most; 3 of 12,458 in 2026,
# by up to eight sacks). On Dec 22 2026 one such entrant (half a sack, no tackle for loss) stopped the board for a day
# (PORTAL-SACK-TFL). So the rule is a share of the listing, not every row: a few is the source, many is a column read
# as another.
DEF_SACK_OVER_TFL = 0.01
# A defender's share of his team's tackles or of its disruption (DEF-PAGES). Among the Dec 5 2026 entrants from FBS teams
# the largest were 15.6% of a team's tackles and 12.5% of its disruption; a team's leading tackler is rarely above a
# sixth of its total. The bound leaves room for a star and still catches a share taken within a room or a partial schedule.
DEF_SHARE_MAX = 0.4
DEF_ROOMS = {"EDGE": "DL", "DL": "DL", "LB": "LB", "DB": "DB"}
DEF_MIN_PROGRAMS = 100          # openings are for every FBS program (about 135)
# A defender's profile (DEF-PROFILE, cfb_defender_profile). Calibrated on the Dec 6 2026 trial (174 entrants, 125 with a
# profile): the largest "above a backup" figures were 10.5 disruption plays and 75.8 tackles, on at most 739 plays
# faced in 11 games; an adjusted rate was never under half or over twice the raw one (the engine's own limit); no
# count in the profile was above the same player's season total. The bounds leave room for a full season with bowls
# and still catch a rate left as a fraction, a count taken for a rate, or another player's line.
DEF_PROF_PARTS = ["tkl", "tfl", "hav", "sack", "hur", "pd", "int"]
DEF_PROF_NEVER = {"hur", "int"}          # counts at every position (the registration and its amendment)
DEF_PROF_MAX = {"dab": 40.0, "tab": 150.0, "plays": 1400, "g": 16}
DEF_LEVELS = {"FCS": 0, "G5": 1, "Power": 2}


DEF_NEED_ROOM = {"EDGE": "DL", "IDL": "DL", "LB": "LB", "CB": "DB", "S": "DB", "DB": "DB"}
DEF_NEED_BY = {"DL": "dab", "LB": "tab", "DB": "dab"}


def defender_need_problems(d: dict, window: int) -> tuple[list[str], int]:
    """(what is wrong with a defenders' file's need lists, how many players they order). The rule (cfb/portal/
    defense_need.py), checked from the file alone: a room's order holds exactly the players with a profile at a position
    in that room, each once; it runs from the most production above a backup to the least, a player with no such value
    last; every program names the level its lists compare with, and it is an FBS level."""
    N, out = d["need"], []
    by = {r["id"]: r for r in d["players"]}
    if N.get("by") != DEF_NEED_BY or set(N.get("order", {})) != set(d["rooms"]) or not (5 <= N.get("shown", 0) <= 50):
        return [f"{window}: need lists are described as by {N.get('by')}, rooms {sorted(N.get('order', {}))}, {N.get('shown')} shown"], 0
    n = 0
    for room, ids in N["order"].items():
        want = {r["id"] for r in d["players"] if (r.get("prof") or {}).get("reg") and DEF_NEED_ROOM.get(r["prof"]["pos"]) == room}
        if len(ids) != len(set(ids)) or set(ids) != want:
            out.append(f"{window}: the {room} order has {len(ids)} players ({len(set(ids))} different) and {len(want)} have a profile there")
            continue
        n += len(ids)
        k = DEF_NEED_BY[room]
        v = [by[i]["prof"].get(k) for i in ids]
        seen_none = False
        for a, b, i in zip(v, v[1:] + [None], ids, strict=True):
            if a is None:
                seen_none = True
            elif seen_none or (b is not None and b > a):
                out.append(f"{window}: the {room} order is not by {k}, most first, at {by[i]['name']}")
                break
    bad = [p["team"] for p in d["programs"] if p.get("lvl") not in ("G5", "Power")]
    if bad:
        out.append(f"{window}: {len(bad)} programs have no FBS level for their need lists, e.g. {bad[0]}")
    return out, n


def defender_profile_problems(d: dict, window: int) -> tuple[list[str], int]:
    """(what is wrong with a defenders' file's profile, how many players have one). The file says what the model is and
    how it stands; a player under the minimums has only his position and plays; a regular has every part of his game
    with a count inside his season total, a rate that is his count over the plays, an adjusted rate within the engine's
    limit, and a percentile exactly for the parts graded at his position; a percentile within his level only beside one
    among everyone, on every graded part or none, from a group the file describes and that is large enough; what he
    made above a backup and his similar seasons are ones the method can produce; the file's own counts hold."""
    P, out, n = d["profile"], [], 0
    if (not str(P.get("model", "")).startswith("CFB defender profile v") or P.get("state") not in ("experimental", "validated")
            or (P["state"] == "experimental" and not P.get("reason")) or P.get("season") != window - 1 or not P.get("games_through")
            or not str(P["games_through"]).startswith((str(window - 1), str(window)))):
        out.append(f"{window}: the profile is described as {dict((k, P.get(k)) for k in ('model', 'state', 'season', 'games_through'))}")
    for k in DEF_PROF_NEVER:
        if any(k in v for v in P["graded"].values()):
            out.append(f"{window}: {k} is graded")
    pools = P.get("level_regulars") or {}
    for key, v in pools.items():
        pos, _, lvl = key.partition("|")
        if pos not in P["positions"] or lvl not in DEF_LEVELS or v < P.get("min_level_pool", 0) or v > (P.get("regulars") or {}).get(pos, v):
            out.append(f"{window}: the profile counts {v} regulars at {key}")
    reg = under = 0
    for r in d["players"]:
        pr = r.get("prof")
        if pr is None:
            continue
        n += 1
        who = f"{window}: {r['name']} ({r['grp']})"
        if pr["pos"] not in P["positions"] or not (1 <= pr["g"] <= DEF_PROF_MAX["g"]) or not (1 <= pr["plays"] <= DEF_PROF_MAX["plays"]) \
                or pr["reg"] != (pr["plays"] >= P["min_plays"] and pr["g"] >= P["min_games"]):
            out.append(f"{who} has a profile at {pr['pos']} on {pr['plays']} plays in {pr['g']} games, regular {pr['reg']}")
            break
        if not pr["reg"]:
            under += 1
            if set(pr) - {"pos", "plays", "g", "reg"}:
                out.append(f"{who} is under the minimums and carries {sorted(set(pr) - {'pos', 'plays', 'g', 'reg'})}")
                break
            continue
        reg += 1
        c = pr.get("c") or []
        graded = set(P["graded"][pr["pos"]])
        bad = [x["k"] for x in c] != DEF_PROF_PARTS
        for x in ([] if bad else c):
            bad = bad or not (0 < x["n"] <= pr["plays"]) or x["ct"] < 0 or abs(x["raw"] - 100 * x["ct"] / x["n"]) > 0.011 \
                or not (0.5 * x["raw"] - 0.02 <= x["adj"] <= 2 * x["raw"] + 0.02) or (("pct" in x) != (x["k"] in graded)) \
                or ("pct" in x and (not (1 <= x["pct"] <= 99) or not x.get("shr", 0) > 0)) \
                or (x["k"] != "hav" and r.get(x["k"]) is not None and x["ct"] > r[x["k"]] + 0.11)
        if not bad:
            by = {x["k"]: x for x in c}
            bad = not (by["pd"]["n"] == by["int"]["n"] <= by["sack"]["n"] == by["hur"]["n"] <= by["tkl"]["n"] == pr["plays"])
        own = [x["k"] for x in c if "lp" in x]
        bad = bad or any(not (1 <= x["lp"] <= 99) or "pct" not in x for x in c if "lp" in x) or ("lvl" in pr) != bool(own) \
            or (bool(own) and (sorted(own) != sorted(x["k"] for x in c if "pct" in x) or f"{pr['pos']}|{pr['lvl']}" not in pools))
        bad = bad or abs(pr.get("dab", 0)) > DEF_PROF_MAX["dab"] or abs(pr.get("tab", 0)) > DEF_PROF_MAX["tab"] or ("tab" in pr and pr["pos"] != "LB")
        sim = pr.get("sim") or []
        bad = bad or len(sim) > P["n_similar"] or any(
            x["id"] == r["id"] or not x.get("name") or not (P["similar_seasons"][0] <= x["season"] <= P["similar_seasons"][1])
            or DEF_LEVELS.get(x["lvl"], -1) < DEF_LEVELS[r["lvl"]] for x in sim)
        if bad:
            out.append(f"{who} has the profile {pr}")
            break
    if (reg, under) != (P.get("with_profile"), P.get("under_minimum")) and not out:
        out.append(f"{window}: {reg} with a profile and {under} under the minimums; the file says {P.get('with_profile')} and {P.get('under_minimum')}")
    return out, n

PROJ_REBUILT_FROM = (2, 0, 0)  # the projection version whose yards on the board are rebuilt from the fit model's share
PROJ_RANGE_FROM = (1, 2, 4)   # the projection version from which a range always holds its projection (PROJ-RANGE)
VALUE_MAX = 400        # index points: four average starters' production in one player


ROOM_GROUPS = ("QB", "RB", "WR", "TE")


def room_problems(doc: dict, board: dict, programs: dict) -> tuple[list[str], int]:
    """(what is wrong with a window's returning rooms, how many players they show). The rule (cfb/portal/room.py): a
    room for every program on the board at every position; at most `top` players, each with a name, shares inside 0 to
    1 and a range that holds his projection, in order of projected share; nobody who is on the board (a program's room
    never holds a player it is losing); recruits by name only, in name order; and the model's standing stated. A
    player who declared for the draft (PORTAL-DECLARED) is listed once, with a name, a share and a day, is not in the
    room and not on the board, and the file's count is the rooms' count."""
    bad, n, w = [], 0, doc.get("window")
    n_declared, seen_declared = 0, set()
    if doc.get("state") != "validated" and not doc.get("reason"):
        bad.append(f"{w}: the share model is {doc.get('state')} and the file gives no reason")
    if not (0.5 <= (doc.get("range_level") or 0) <= 0.95) or not (0.5 <= (doc.get("range_held") or 0) <= 1.0):
        bad.append(f"{w}: the range's level or how often it held is missing or out of bounds")
    if doc.get("window") != board.get("window") or doc.get("as_of") != board.get("as_of"):
        bad.append(f"{w}: rooms as of {doc.get('as_of')} beside a board as of {board.get('as_of')}")
    on_board = {str(p["id"]) for p in board["players"]}
    teams = {p["team"] for p in programs["programs"]}
    if set(doc["programs"]) != teams:
        bad.append(f"{w}: rooms for {len(doc['programs'])} programs, the board has {len(teams)}")
    top = doc.get("top") or 0
    for team, rooms in doc["programs"].items():
        if tuple(rooms) != ROOM_GROUPS:
            bad.append(f"{w} {team}: rooms for {list(rooms)}")
            continue
        for g, room in rooms.items():
            rows = room["players"]
            n += len(rows)
            where = f"{w} {team} {g}"
            if len(rows) > top or room["more"] < 0 or (room["more"] and len(rows) < top):
                bad.append(f"{where}: {len(rows)} shown and {room['more']} more, with {top} shown at most")
            for pid, name, last, proj, lo, hi, *flag in rows:
                if doc.get("given_back") and flag not in ([0], [1]):
                    bad.append(f"{where}: {name} has no eligibility flag (0 or 1)")
                if str(pid) in on_board:
                    bad.append(f"{where}: {name} is on the board and in the room he is leaving")
                if not str(name or "").strip():
                    bad.append(f"{where}: a player with no name")
                if None in (last, proj, lo, hi) or not (0 <= last <= 1 and 0 <= lo <= proj <= hi <= 1):
                    bad.append(f"{where}: {name} has share {last}, projected {proj} in {lo} to {hi}")
            proj = [r[3] for r in rows if r[3] is not None]
            if proj != sorted(proj, reverse=True):
                bad.append(f"{where}: not in order of projected share")
            # The shares of one team's work at one position: the players shown cannot hold much more than all of it.
            # A file of shares given that a player is back scales a room to one (room.py SCALE_ABOVE, a rounding's room
            # beside it); an older file's projections were each a forecast on its own and were not scaled.
            most = (doc.get("scale_above") or 1.0) + ROOM_ROUNDING if doc.get("given_back") else ROOM_SUM_MAX
            if sum(proj) > most:
                bad.append(f"{where}: the projected shares shown add to {sum(proj):.2f}")
            if doc.get("given_back") and (room.get("out", 0) < 0 or (room.get("scaled") is not None and not 0 < room["scaled"] < 1)):
                bad.append(f"{where}: {room.get('out')} left out and a scale of {room.get('scaled')}")
            shown = {str(r[0]) for r in rows}
            for entry in room.get("declared", []):
                n_declared += 1
                pid, name, last, day = (list(entry) + [None] * 4)[:4]
                dated = day is None or (isinstance(day, str) and len(day) == 10 and day[:4].isdigit() and day <= str(doc.get("as_of")))
                if (len(entry) != 4 or not str(name or "").strip() or last is None or not 0 <= last <= 1 or not dated
                        or str(pid) in shown or str(pid) in on_board or str(pid) in seen_declared):
                    bad.append(f"{where}: {name} is listed as declared for the draft with share {last} on {day}, in the room, on the "
                               "board or twice")
                seen_declared.add(str(pid))
            s = room["signees"]
            if any(not isinstance(x, str) or not x.strip() for x in s) or s != sorted(set(s)):
                bad.append(f"{where}: recruits not a list of distinct names in name order")
    if n_declared != doc.get("declared", 0) or doc.get("declared_unlinked", 0) < 0:
        bad.append(f"{w}: the file counts {doc.get('declared')} declared players and its rooms list {n_declared}")
    return bad, n


# Calibrated on the first rooms scored (the board of Dec 8 2026, dev-cfb run 47996713208; 138 programs): the shown
# shares of a room added to 0.67 at the median quarterback room and 0.94 at the 95th percentile, 1.19 at the largest;
# running backs 0.91 at the largest, wide receivers 0.76, tight ends 0.26. Each share is a forecast on its own, so a
# room can pass 1; one near 1.5 would mean the model had stopped spreading a team's work across its players.
ROOM_SUM_MAX = 1.4
ROOM_ROUNDING = 0.01    # eight shares rounded to three places, after a room is scaled to one
# Kickers and punters (ST-PAGES). The rates over every FBS team, 2014 to 2026 in the season tables (Dec 9 2026): field
# goals made 72% to 78% a season and yards a punt 40.9 to 43.0 over every team in them. The longest kicks are the builder's own limits.
SP_FG_RATE = (0.65, 0.85)
SP_PUNT_AVG = (38.0, 47.0)
SP_LONG = {"fgl": (18, 70), "pl": (1, 99)}
SP_KICKING, SP_PUNTING = ("fgm", "fga", "xpm", "xpa", "pts"), ("pn", "pyd", "in20", "tb")


def specialist_problems(d: dict, window: int, urls: dict) -> tuple[list[str], int]:
    """(what is wrong with a specialists' file, players checked). One row a kicker or punter, kickers first and by name
    inside each (the listing ranks nobody), each with the path the registry holds; a season line is whole counts a
    season can hold, made within attempted, a longest only with a kick that could have it, and never both kinds
    empty; a player who has only announced has no filing date; the FBS rates are a real season's."""
    bad = []
    ps = d["players"]
    if d["positions"] != ["K", "P"] or d["window"] != window:
        bad.append(f"{window}: positions {d['positions']} in a file for window {d['window']}")
    order = [(d["positions"].index(r["pos"]) if r["pos"] in d["positions"] else 9, r["name"], r["id"]) for r in ps]
    if order != sorted(order) or len({r["id"] for r in ps}) != len(ps) or any(o[0] == 9 for o in order):
        bad.append(f"{window}: kickers and punters are not one row a player, kickers first and then by name")
    for r in ps:
        if (urls.get(str(r["id"])) or [None])[-1] != r.get("url"):
            bad.append(f"{window}: {r['name']}'s page path {r.get('url')} is not the registry's")
        if r.get("st", "portal") not in ("portal", "announced") or (r.get("st") == "announced" and (r.get("entered") or r.get("dest"))):
            bad.append(f"{window}: {r['name']} is {r.get('st')} with filing date {r.get('entered')} and destination {r.get('dest')}")
        if r.get("left") is not None and not 0 <= r["left"] <= 5:
            bad.append(f"{window}: {r['name']} has {r['left']} seasons left")
        for x in r["seasons"]:
            kick, punt = any(k in x for k in SP_KICKING), any(k in x for k in SP_PUNTING)
            vals = [x[k] for k in (*SP_KICKING, *SP_PUNTING, *SP_LONG) if k in x]
            ok = (window - 5 <= x["season"] < window and (kick or punt) and all(isinstance(v, int) and v >= 0 for v in vals)
                  and (not kick or (all(k in x for k in SP_KICKING) and x["fgm"] <= x["fga"] <= 60 and x["xpm"] <= x["xpa"] <= 130
                                    and x["fga"] + x["xpa"] > 0 and x["pts"] >= 3 * x["fgm"] + x["xpm"]))
                  and (not punt or (all(k in x for k in SP_PUNTING) and 0 < x["pn"] <= 130))
                  and ("fgl" not in x or (kick and x["fgm"] > 0)) and ("pl" not in x or punt)
                  and all(lo <= x[k] <= hi for k, (lo, hi) in SP_LONG.items() if k in x)
                  and (x["lvl"] != "FCS" or x["g"] is None) and (x["g"] is None or 1 <= x["g"] <= 17))
            if not ok:
                bad.append(f"{window}: {r['name']}'s {x['season']} line at {x['team']} is not a season's kicking or punting: {x}")
                break
    n = d["numbers"]
    if not (n["season"] == window - 1 and n["fgm"] <= n["fga"] and n["xpm"] <= n["xpa"] and n["fga"] and n["pn"]
            and SP_FG_RATE[0] <= n["fgm"] / n["fga"] <= SP_FG_RATE[1] and SP_PUNT_AVG[0] <= n["pyd"] / n["pn"] <= SP_PUNT_AVG[1]
            and 100 <= n["kickers"] <= 400 and 100 <= n["punters"] <= 400):
        bad.append(f"{window}: the FBS rates are not a season's: {n}")
    return bad, len(ps)


OL_HEIGHT, OL_WEIGHT = (66, 84), (200, 420)      # a listed size a lineman can have (cfb/portal/linemen.py leaves out anything else)


def rooms_index_matches(about: dict | None, doc: dict) -> bool:
    """Whether the rooms index describes the model as the window's file does. The index carries everything in the file
    except its programs, the players left out, and the two counts of draft declarations (cfb/portal/room.py `export`).
    On Dec 14 2026 this compared the counts too, and stopped the first board that had them."""
    return about == {k: v for k, v in doc.items() if k not in ("programs", "left_out", "declared", "declared_unlinked")}


def lineman_problems(d: dict, window: int, urls: dict) -> tuple[list[str], int]:
    """(what is wrong with a linemen's file, players checked). One row an offensive lineman, tackles first and by name
    inside each (the listing ranks nobody), each with the path the registry holds; a roster line is a season of the
    page's five at a team, once a season and team, in order, with a size a lineman can have; a player who has only
    announced has no filing date; and no row carries a statistic, a grade or a rank, because the source has none."""
    bad = []
    ps = d["players"]
    if d["positions"] != ["OT", "IOL"] or d["window"] != window:
        bad.append(f"{window}: positions {d['positions']} in a file for window {d['window']}")
    order = [(d["positions"].index(r["pos"]) if r["pos"] in d["positions"] else 9, r["name"], r["id"]) for r in ps]
    if order != sorted(order) or len({r["id"] for r in ps}) != len(ps) or any(o[0] == 9 for o in order):
        bad.append(f"{window}: offensive linemen are not one row a player, tackles first and then by name")
    went = d.get("declared", [])
    listed = {(r["from"], r["name"]) for r in ps}
    if ("declared" in d and not went) or [(v.get("from"), v.get("name")) for v in went] != sorted((v.get("from"), v.get("name")) for v in went) \
            or any(set(v) != {"name", "pos", "from", "day"} or not v["name"] or not v["from"] or (v["from"], v["name"]) in listed for v in went):
        bad.append(f"{window}: declared linemen are not a name, a position, a program and a day each, by program and name, and off the listing: {went}")
    allowed = {"id", "name", "pos", "from", "lvl", "ht", "wt", "exp", "left", "left_by", "seasons", "dest", "entered", "st", "ann", "url"}

    def size(x: dict) -> bool:
        return ((x.get("ht") is None or (isinstance(x["ht"], int) and OL_HEIGHT[0] <= x["ht"] <= OL_HEIGHT[1]))
                and (x.get("wt") is None or (isinstance(x["wt"], int) and OL_WEIGHT[0] <= x["wt"] <= OL_WEIGHT[1])))
    for r in ps:
        if (urls.get(str(r["id"])) or [None])[-1] != r.get("url"):
            bad.append(f"{window}: {r['name']}'s page path {r.get('url')} is not the registry's")
        if r.get("st", "portal") not in ("portal", "announced") or (r.get("st") == "announced" and (r.get("entered") or r.get("dest"))):
            bad.append(f"{window}: {r['name']} is {r.get('st')} with filing date {r.get('entered')} and destination {r.get('dest')}")
        if r.get("left") is not None and not 0 <= r["left"] <= 5:
            bad.append(f"{window}: {r['name']} has {r['left']} seasons left")
        if set(r) - allowed or not size(r):
            bad.append(f"{window}: {r['name']}'s row has {sorted(set(r) - allowed) or 'a size no lineman has'}")
        keys = [(x["season"], x["team"]) for x in r["seasons"]]
        if keys != sorted(set(keys)) or any(not window - 5 <= x["season"] < window or set(x) - {"season", "team", "lvl", "ht", "wt"} or not size(x)
                                              or x["lvl"] not in ("Power", "G5", "FCS") for x in r["seasons"]):
            bad.append(f"{window}: {r['name']}'s roster lines are not one a season and team, in order, of the last five: {r['seasons']}")
    return bad, len(ps)


def portal(suite: Suite) -> None:
    idx = suite.load("site/data/cfb/portal/index.json")["windows"]
    years = [w["window"] for w in idx]
    suite.check(PORTAL, "windows are listed once each, newest first", years == sorted(set(years), reverse=True) and bool(years), str(years))
    bad, unopened = [], []
    for w in idx:
        b = suite.load(f"site/data/cfb/portal/board_{w['window']}.json")
        if not (len(b["players"]) == w["players"] == b["entrants"]):
            bad.append(f"{w['window']}: index says {w['players']} entrants, the board has {len(b['players'])}")
        if w["players"] == 0:
            # An empty window is one that hasn't opened: it must say when it opens, and that can't be before its build date.
            if not w.get("opens") or w["opens"] < w["as_of"][:7]:
                unopened.append(f"{w['window']}: no entrants as of {w['as_of']}, opens {w.get('opens', 'not stated')}")
        for p in b["players"]:
            if (p.get("epa_pct") is not None and not 0 <= p["epa_pct"] <= 100) or (p.get("share") is not None and not 0 <= p["share"] <= 1):
                bad.append(f"{w['window']}: {p['name']} has percentile {p.get('epa_pct')} and share {p.get('share')}")
                break
    suite.check(PORTAL, "entrant counts match the boards, and shares and percentiles are in range", not bad,
                bad[0] if bad else ", ".join(f"{w['window']}: {w['players']:,} entrants" for w in idx))
    # Announced players (PORTAL-ANNOUNCED): no portal record has them, so they have an announcement date on or before
    # the board's date, no filing date and no destination; the counts agree; a finished window has none left.
    odd = []
    for w in idx:
        b = suite.load(f"site/data/cfb/portal/board_{w['window']}.json")
        ann = [p for p in b["players"] if p.get("st") == "announced"]
        if not (len(ann) == b.get("announced", 0) == w.get("announced", 0)):
            odd.append(f"{w['window']}: the index says {w.get('announced', 0)} announced, the board {b.get('announced', 0)}, its rows {len(ann)}")
        for p in ann:
            if not p.get("ann") or p["ann"] > b["as_of"] or p.get("entered") or p.get("dest"):
                odd.append(f"{w['window']}: {p['name']} is 'announced' with date {p.get('ann')}, filed {p.get('entered')}, destination {p.get('dest')}")
                break
        if ann and w["as_of"][:7] > f"{w['window']}-02":
            odd.append(f"{w['window']}: {len(ann)} players still only 'announced' as of {w['as_of']}, after the window")
    suite.check(PORTAL, "announced players have a date, no filing and no destination, and the counts agree", not odd,
                odd[0] if odd else ", ".join(f"{w['window']}: {w.get('announced', 0)} announced" for w in idx))
    # Similar players (BOARD-READ): a level is Power, G5 or FCS, and a board that states levels states one for every
    # similar player it names with a team (a board written before levels were added has none). A board written under
    # BOARD-SIMILAR-LEVEL says so in `similar_from`, and then none comes from below the entrant's own level.
    lv, n_lv, order = [], 0, {"FCS": 0, "G5": 1, "Power": 2}
    for w in idx:
        b = suite.load(f"site/data/cfb/portal/board_{w['window']}.json")
        sims = [(p, s) for p in b["players"] for s in p.get("sim", [])]
        stated = [s for _, s in sims if s.get("lvl") is not None]
        ruled = b.get("similar_from") == "own level or above"
        n_lv += len(stated)
        for p, s in sims:
            if (s.get("lvl") is not None and s["lvl"] not in order) or (stated and s.get("team") and s.get("lvl") is None) \
                    or (ruled and order.get(s.get("lvl"), -1) < order.get(p.get("lvl"), 0) and order.get(p.get("lvl"), 0) > 0):
                lv.append(f"{w['window']}: {p['name']} ({p.get('lvl')}) has similar player {s.get('name')} ({s.get('team')} {s.get('season')}) at level {s.get('lvl')}")
                break
    suite.check(PORTAL, "every similar player's level is Power, G5 or FCS, none is left out, and none is below the entrant's own level", not lv,
                lv[0] if lv else f"{n_lv:,} similar players with a level")
    # Seasons left (BOARD-EXPORT): an estimate from seasons in college, so it is the rule's years minus `exp`, never
    # below zero, on every row of a window under the five-year rule and on none before it.
    from cfb.portal import eligibility as EL
    el, n_el, n_hand = [], 0, 0
    for w in idx:
        b = suite.load(f"site/data/cfb/portal/board_{w['window']}.json")
        known = EL.confirmed(w["window"])       # counts confirmed by hand: the board may differ from the estimate only by these
        num = suite.load(f"site/data/cfb/portal/programs_{w['window']}.json")["numbers"]
        years, first = num.get("elig_years"), num.get("elig_from")
        if not (isinstance(years, int) and isinstance(first, int)):
            el.append(f"{w['window']}: the eligibility rule is not stated (years {years}, from {first})")
            continue
        for p in b["players"]:
            want = max(0, years - p["exp"]) if w["window"] >= first else None
            if p.get("left_by") is not None:
                n_hand += 1
                if p["left_by"] != "hand" or want is None or known.get(p["id"]) != p.get("left"):
                    el.append(f"{w['window']}: {p['name']} has {p.get('left')} seasons left marked {p['left_by']!r}, which the hand-kept table does not give")
                    break
                continue
            n_el += want is not None
            if p.get("left") != want or ("left" in p) != (want is not None):
                el.append(f"{w['window']}: {p['name']} has {p.get('left')} seasons left after {p['exp']} in college (expected {want})")
                break
    suite.check(PORTAL, "seasons left is the eligibility clock minus seasons in college, only in windows under the rule", not el,
                el[0] if el else f"{n_el:,} players with an estimate, {n_hand} confirmed by hand")
    # Value index (BOARD-VALUE): only on a board that states its scale, only for players who reached the backup minimum
    # (the others have no projection); the range holds the index; nobody is several starters at once (VALUE_MAX: the
    # best season on record is about three times an average starter's); and the index over seasons left is the
    # index times the discounted count of his seasons left.
    vb, n_v = [], 0
    for w in idx:
        b = suite.load(f"site/data/cfb/portal/board_{w['window']}.json")
        v = b.get("value")
        if v and not (all(v["ref"].get(g, 0) > 0 for g in ("QB", "RB", "WR", "TE")) and 0 < v.get("discount", 0) <= 1 and v["ref"]["QB"] > v["ref"]["RB"] > v["ref"]["TE"]):
            vb.append(f"{w['window']}: the value scale is {v}")
        for p in b["players"]:
            has = "val" in p
            n_v += has
            if has and not (v and p.get("floor") and 0 <= p["val_lo"] <= p["val"] <= p["val_hi"] <= VALUE_MAX):
                vb.append(f"{w['window']}: {p['name']} has value index {p['val']} ({p.get('val_lo')} to {p.get('val_hi')}), backup minimum {p.get('floor')}")
                break
            if "val_all" in p:
                want = round(p["val"] * sum(v["discount"] ** k for k in range(p["left"]))) if has and v and "left" in p else None
                if want is None or abs(p["val_all"] - want) > 1:
                    vb.append(f"{w['window']}: {p['name']} has {p['val_all']} over {p.get('left')} seasons left from an index of {p.get('val')} (expected {want})")
                    break
    suite.check(PORTAL, "the value index is on a stated scale, inside its range, and its total over seasons left adds up", not vb,
                vb[0] if vb else f"{n_v:,} players with an index")
    # The served fit's lists (CFBM-PUBLISH): a board that says its fit list is a projected share gives every listed
    # player a share inside its range, both inside 0 and 1, in the list's order; a board that does not say so carries
    # no share; and a window from the first served one on is such a board. The range's stated hold rate is one a
    # range of that level could have (RANGE_HELD: within 0.15 of the level; the first table held 0.8 by construction
    # on its own rows and is measured on rows it was not made from).
    sv, n_sv = [], 0
    for w in idx:
        b = suite.load(f"site/data/cfb/portal/board_{w['window']}.json")
        pr = suite.load(f"site/data/cfb/portal/programs_{w['window']}.json")
        fit, first = b.get("fit"), pr["numbers"].get("served_from")
        if isinstance(first, int) and w["window"] >= first and not fit:
            sv.append(f"{w['window']}: a window from {first} on, and its board does not say its fit list is a projected share")
        if fit and not (fit.get("kind") == "share" and 0 < fit.get("range_level", 0) < 1 and abs(fit.get("range_held", -1) - fit["range_level"]) <= RANGE_HELD
                        and fit.get("range_rows", 0) > 0 and isinstance(fit.get("unscored"), int)):
            sv.append(f"{w['window']}: the fit list's description is {fit}")
        for g in pr["programs"]:
            for name in ("fit", "fit_floor"):
                for pos, lst in g.get(name, {}).items():
                    if not fit:
                        if any(len(x) != 3 for x in lst):
                            sv.append(f"{w['window']}: {g['team']} {pos} carries a share on a board that does not describe one")
                        continue
                    n_sv += len(lst)
                    ok = all(len(x) == 6 and all(isinstance(v, (int, float)) for v in x[3:]) and 0 <= x[4] <= x[3] <= x[5] <= 1 for x in lst)
                    if not ok or any(a[3] < b_[3] for a, b_ in zip(lst, lst[1:], strict=False)):
                        sv.append(f"{w['window']}: {g['team']} {pos} {name} list is not shares inside their ranges in order")
    suite.check(PORTAL, "a fit list ranked by projected share gives each player a share inside its range, in order, and says how the range has held", not sv,
                sv[0] if sv else (f"{n_sv:,} listed shares" if n_sv else "no window is ranked by projected share yet"))
    # Projected yards (PROJ-RANGE): a listed projection sits inside its own range, and the range does not go below zero.
    # On a board made by projection PROJ_RANGE_FROM or later: before it, the top of the range could sit under the
    # projection (125 of 9,916 rows on the board of Dec 5 2026, every one a projection under 100 yards).
    pj, n_pj, older = [], 0, []
    for w in idx:
        b = suite.load(f"site/data/cfb/portal/board_{w['window']}.json")
        ver = re.search(r"v(\d+)\.(\d+)\.(\d+)", b.get("proj_model") or "")
        if not ver or tuple(map(int, ver.groups())) < PROJ_RANGE_FROM:
            older.append(str(w["window"]))
            continue
        for g in suite.load(f"site/data/cfb/portal/programs_{w['window']}.json")["programs"]:
            for pos, lst in g.get("proj", {}).items():
                n_pj += len(lst)
                if any(not 0 <= x[2] <= x[1] <= x[3] for x in lst):
                    pj.append(f"{w['window']}: {g['team']} {pos} lists a projection outside its range")
    suite.check(PORTAL, "a listed yards projection sits inside its own range", not pj,
                pj[0] if pj else f"{n_pj:,} listed projections" + (f"; made before the rule: {', '.join(older)}" if older else ""))
    # Yards rebuilt from the fit model's share (cfb_player_projection 2.0.0, CFBM-PUBLISH (2)): a board made by that
    # version says so and how its range has held (the same RANGE_HELD as the share's); the share beside a listed
    # projection is the fit list's share for the same player at the same program, and the yards beside his name on the
    # fit list are the projection list's. A board that describes rebuilt yards is one whose fit list is a share.
    ry, n_ry = [], 0
    for w in idx:
        b = suite.load(f"site/data/cfb/portal/board_{w['window']}.json")
        ver = re.search(r"v(\d+)\.(\d+)\.(\d+)", b.get("proj_model") or "")
        d = b.get("proj")
        if ver and tuple(map(int, ver.groups())) >= PROJ_REBUILT_FROM and not d:
            ry.append(f"{w['window']}: made by {b['proj_model']}, and its board does not say how its yards are made")
        if not d:
            continue
        if not (d.get("kind") == "rebuilt" and b.get("fit") and 0 < d.get("range_level", 0) < 1 and d.get("range_rows", 0) > 0
                and abs(d.get("range_held", -1) - d["range_level"]) <= RANGE_HELD and isinstance(d.get("unprojected"), int)):
            ry.append(f"{w['window']}: the yards' description is { {k: v for k, v in d.items() if k != 'test'} }")
            continue
        for g in suite.load(f"site/data/cfb/portal/programs_{w['window']}.json")["programs"]:
            for pos, lst in g.get("proj", {}).items():
                both = [{x[0]: x for x in g.get(k, {}).get(pos, [])} for k in ("fit", "fit_floor")]      # each list is held to it
                for x in lst:
                    ys = [f[x[0]] for f in both if x[0] in f]
                    if not 0 <= x[4] <= 1 or any(len(y) < 4 or y[3] != x[4] or y[2] != x[1] for y in ys):
                        ry.append(f"{w['window']}: {g['team']} {pos}: a listed projection and the fit list disagree on a player's share or yards")
                    n_ry += bool(ys)
    suite.check(PORTAL, "yards rebuilt from the fit model's share carry that share, and the board says how their range has held", not ry,
                ry[0] if ry else (f"{n_ry:,} players on both of a program's lists" if n_ry else "no window's yards are rebuilt from the fit model's share yet"))
    # Defenders (BOARD-DEFENSE): a listing of season counts. Every count is one a season can hold and the counts agree
    # with each other (solo tackles within total tackles, sacks within tackles for loss); a per-game divisor is a real
    # season's games and is absent for FCS teams, whose schedules the games table does not hold; groups are the four
    # in the set order, in name order inside each (the listing ranks nobody); the index states the count.
    dv, n_dv = [], 0
    for w in idx:
        path = f"site/data/cfb/portal/defense_{w['window']}.json"
        if not suite.path(path).exists():
            if w.get("defenders") is not None:
                dv.append(f"{w['window']}: the index counts {w['defenders']} defenders and there is no file")
            continue
        d = suite.load(path)
        if d["groups"] != ["EDGE", "DB", "LB", "DL"] or w.get("defenders") != len(d["players"]):
            dv.append(f"{w['window']}: groups {d['groups']}, {len(d['players'])} defenders, the index says {w.get('defenders')}")
        order = [(d["groups"].index(r["grp"]), r["name"], r["id"]) for r in d["players"] if r["grp"] in d["groups"]]
        if order != sorted(order) or len(order) != len(d["players"]) or len({r["id"] for r in d["players"]}) != len(d["players"]):
            dv.append(f"{w['window']}: defenders are not one row a player, by group and then name")
        # DEF-ANNOUNCED: a player who has only announced has the day he did, no filing date and no destination; the
        # file's count is its rows'; nobody is still only "announced" a month after the window opens.
        ann = [r for r in d["players"] if r.get("st") == "announced"]
        if len(ann) != d.get("announced", 0) or any(r.get("st", "portal") not in ("portal", "announced") for r in d["players"]):
            dv.append(f"{w['window']}: {len(ann)} defenders are marked announced and the file says {d.get('announced', 0)}")
        for r in d["players"]:
            if (r.get("st") == "announced") != ("ann" in r) or (r.get("st") == "announced" and (
                    not r["ann"] or r["ann"] > d["as_of"] or r.get("entered") or r.get("dest"))):
                dv.append(f"{w['window']}: {r['name']} is {r.get('st')} with announcement {r.get('ann')}, filed {r.get('entered')}, destination {r.get('dest')}")
                break
        if ann and w.get("opens") and d["as_of"][:7] > w["opens"]:
            dv.append(f"{w['window']}: {len(ann)} defenders still only 'announced' as of {d['as_of']}, after the window")
        over = sum(1 for r in d["players"] if r.get("sack") is not None and r.get("tfl") is not None and r["sack"] > r["tfl"])
        if over > DEF_SACK_OVER_TFL * len(d["players"]):
            dv.append(f"{w['window']}: {over} of {len(d['players'])} defenders have more sacks than tackles for loss")
        for r in d["players"]:
            n_dv += 1
            c = {k: r.get(k) for k in ("tkl", "solo", "tfl", "sack", "hur", "pd", "int")}
            have = {k: v for k, v in c.items() if v is not None}
            bad = (any(v < 0 for v in have.values()) or have.get("tkl", 0) > DEF_MAX["tkl"] or have.get("sack", 0) > DEF_MAX["sack"]
                   or have.get("int", 0) > DEF_MAX["int"] or have.get("solo", 0) > have.get("tkl", 1e9)
                   or (r.get("g") is not None and not (1 <= r["g"] <= 16)) or (r["lvl"] == "FCS" and r.get("g") is not None)
                   or r["lvl"] not in ("Power", "G5", "FCS") or any(k in r for k in ("rank", "fit", "proj", "pct")))
            if bad:
                dv.append(f"{w['window']}: {r['name']} ({r['grp']}, {r['lvl']}) has {have} in {r.get('g')} team games")
                break
    suite.check(PORTAL, "defenders are a listing: one row a player by group and name, with season counts a season can hold and no rank", not dv,
                dv[0] if dv else (f"{n_dv:,} defenders" if n_dv else "no window lists defenders yet"))
    # Defenders' pages and a program's defensive openings (DEF-PAGES), in files written since then. A player: his room
    # is his group's, his page path is the registry's, his shares of the team's work are ones one player can hold and
    # absent for an FCS team, his season lines are in order, before the window, hold counts a season can hold, and
    # last season's add up to the row's own tackles. A program: once, with shares between nothing and everything and
    # the portal's part inside the whole.
    reg = suite.load("site/data/cfb/player_urls.json") if suite.path("site/data/cfb/player_urls.json").exists() else {}
    dp, n_dp = [], 0
    for w in idx:
        path = f"site/data/cfb/portal/defense_{w['window']}.json"
        if not suite.path(path).exists():
            continue
        d = suite.load(path)
        if "programs" not in d:
            if any("seasons" in r or "tsh" in r for r in d["players"]):
                dp.append(f"{w['window']}: defenders carry page fields and the file has no programs")
            continue
        if d.get("rooms") != ["DL", "LB", "DB"]:
            dp.append(f"{w['window']}: rooms are {d.get('rooms')}")
        every = [x for r in d["players"] for x in r.get("seasons") or []]
        over = sum(1 for x in every if x["sack"] > x["tfl"])
        if over > DEF_SACK_OVER_TFL * len(every):
            dp.append(f"{w['window']}: {over} of {len(every)} season lines have more sacks than tackles for loss")
        for r in d["players"]:
            n_dp += 1
            lines = r.get("seasons")
            last = [x for x in lines or [] if x["season"] == w["window"] - 1]
            bad = (r.get("room") != DEF_ROOMS.get(r["grp"]) or (reg.get(r["id"]) or [None])[-1] != r.get("url") or lines is None
                   or any(not (0 <= r[k] <= DEF_SHARE_MAX) for k in ("tsh", "hsh") if r.get(k) is not None)
                   or (r["lvl"] == "FCS" and (r.get("tsh") is not None or r.get("hsh") is not None))
                   or [x["season"] for x in lines] != sorted(x["season"] for x in lines) or any(x["season"] >= w["window"] for x in lines)
                   or any(x["tkl"] < 0 or x["tkl"] > DEF_MAX["tkl"] or x["sack"] > DEF_MAX["sack"] or x["int"] > DEF_MAX["int"] or x["solo"] > x["tkl"]
                          or (x.get("g") is not None and not (1 <= x["g"] <= 16)) for x in lines)
                   or (r.get("tkl") is not None and abs(sum(x["tkl"] for x in last) - r["tkl"]) > 0.11))
            if bad:
                dp.append(f"{w['window']}: {r['name']} ({r['grp']}, room {r.get('room')}, {r.get('url')}) has shares {r.get('tsh')}, {r.get('hsh')} and lines {lines}")
                break
        teams = [x["team"] for x in d["programs"]]
        if len(set(teams)) != len(teams) or len(teams) < DEF_MIN_PROGRAMS:
            dp.append(f"{w['window']}: {len(teams)} programs with defensive openings, {len(set(teams))} distinct")
        for x in d["programs"]:
            for room, o in x["open"].items():
                if (room not in d.get("rooms", []) or o.get("n", 0) < 1 or "tkl" not in o
                        or any(not (0 <= o[f"{k}_p"] <= o[k] + 1e-9 <= 1 + 1e-9) for k in ("tkl", "hav") if k in o)
                        # the portal's part and the draft's (a declared player, Dec 14 2026) are different players: together within the whole
                        or any(not (0 <= o[f"{k}_d"] and o[f"{k}_p"] + o[f"{k}_d"] <= o[k] + 2e-3) for k in ("tkl", "hav") if f"{k}_d" in o)
                        or ("tkl_d" in o) != any(v[1] == room for v in x.get("declared", []))):
                    dp.append(f"{w['window']}: {x['team']} {room} opening is {o} with declared {x.get('declared')}")
                    break
            if any(len(v) != 4 or not v[0] or v[1] not in x["open"] or (v[2] is not None and not 0 <= v[2] <= 1) for v in x.get("declared", [])):
                dp.append(f"{w['window']}: {x['team']} lists as declared {x['declared']}")
        if d.get("numbers", {}).get("declared", 0) != sum(len(x.get("declared", [])) for x in d["programs"]):
            dp.append(f"{w['window']}: the file counts {d['numbers'].get('declared')} declared defenders and lists another number")
    suite.check(PORTAL, "a defender's page fields and a program's defensive openings hold together: rooms, paths, shares one player can hold, season lines that add up", not dp,
                dp[0] if dp else (f"{n_dp:,} defenders" if n_dp else "no window has defenders' pages yet"))
    # A defender's profile (DEF-PROFILE), in files written since then.
    pf, n_pf = [], 0
    for w in idx:
        path = f"site/data/cfb/portal/defense_{w['window']}.json"
        if suite.path(path).exists() and suite.load(path).get("profile"):
            bad, n = defender_profile_problems(suite.load(path), w["window"])
            pf, n_pf = pf + bad, n_pf + n
        elif suite.path(path).exists() and any("prof" in r for r in suite.load(path)["players"]):
            pf.append(f"{w['window']}: defenders carry a profile and the file does not say what it is")
    suite.check(PORTAL, "a defender's profile holds together: who has one, rates that are his counts over the plays, percentiles only where graded, and the model's standing stated", not pf,
                pf[0] if pf else (f"{n_pf:,} defenders" if n_pf else "no window has defenders' profiles yet"))
    nd, n_nd = [], 0
    for w in idx:
        path = f"site/data/cfb/portal/defense_{w['window']}.json"
        if suite.path(path).exists() and suite.load(path).get("need"):
            if not suite.load(path).get("profile"):
                nd.append(f"{w['window']}: need lists and no profile to order them by")
                continue
            bad, n = defender_need_problems(suite.load(path), w["window"])
            nd, n_nd = nd + bad, n_nd + n
    suite.check(PORTAL, "a program's need lists for defenders follow the stated rule: who is on a room's list, in what order, and against which level", not nd,
                nd[0] if nd else (f"{n_nd:,} defenders ordered" if n_nd else "no window has need lists for defenders yet"))
    # Returning rooms (CFBM-PUBLISH 4, cfb_player_share), in the windows that have them.
    rp, n_rp = [], 0
    ridx = "site/data/cfb/portal/rooms_index.json"
    for t in (suite.load(ridx)["windows"] if suite.path(ridx).exists() else []):
        doc = suite.load(f"site/data/cfb/portal/rooms_{t}.json")
        if not rooms_index_matches(suite.load(ridx).get("about", {}).get(str(t)), doc):
            rp.append(f"{t}: the rooms index does not describe the model as the window's file does")
        bad, n = room_problems(suite.load(f"site/data/cfb/portal/rooms_{t}.json"), suite.load(f"site/data/cfb/portal/board_{t}.json"),
                               suite.load(f"site/data/cfb/portal/programs_{t}.json"))
        rp, n_rp = rp + bad, n_rp + n
    suite.check(PORTAL, "a program's returning room holds together: nobody who is on the board, shares and ranges inside 0 to 1 and in order, recruits by name only, and the model's standing stated", not rp,
                rp[0] if rp else (f"{n_rp:,} players shown" if n_rp else "no window has returning rooms yet"))
    # Kickers and punters (ST-PAGES), in the windows that have a file.
    sp, n_sp = [], 0
    urls_f = "site/data/cfb/player_urls.json"
    for w in idx:
        path = f"site/data/cfb/portal/specialists_{w['window']}.json"
        if suite.path(path).exists():
            b, n = specialist_problems(suite.load(path), w["window"], suite.load(urls_f) if suite.path(urls_f).exists() else {})
            sp, n_sp = sp + b, n_sp + n
    suite.check(PORTAL, "kickers' and punters' lines are a season's kicking and punting, in name order, beside FBS rates a season could produce", not sp,
                sp[0] if sp else (f"{n_sp:,} kickers and punters" if n_sp else "no window lists kickers and punters yet"))
    # Offensive linemen (OL-PAGES), in the windows that have a file.
    ol, n_ol = [], 0
    for w in idx:
        path = f"site/data/cfb/portal/linemen_{w['window']}.json"
        if suite.path(path).exists():
            b, n = lineman_problems(suite.load(path), w["window"], suite.load(urls_f) if suite.path(urls_f).exists() else {})
            ol, n_ol = ol + b, n_ol + n
    suite.check(PORTAL, "offensive linemen are listed by name with roster lines a lineman could have, and nothing that reads as a statistic or a grade", not ol,
                ol[0] if ol else (f"{n_ol:,} offensive linemen" if n_ol else "no window lists offensive linemen yet"))
    suite.check(PORTAL, "a window with no entrants is labeled with when it opens", not unopened,
                unopened[0] if unopened else ", ".join(f"{w['window']} opens {w['opens']}" for w in idx if w["players"] == 0) or "every window has entrants")


def portal_players(suite: Suite) -> None:
    """The records behind the player pages (CFB-PLAYER-PAGES), for every window that has them: the board's players and
    no others, each with the page path the registry holds; nobody listed at the program he is leaving; season lines a
    football season could produce."""
    idx = suite.load("site/data/cfb/portal/index.json")["windows"]
    have = [w["window"] for w in idx if suite.path(f"site/data/cfb/portal/players_{w['window']}.json").exists()]
    who, own, lines, n = [], [], [], 0
    reg = suite.load("site/data/cfb/player_urls.json") if suite.path("site/data/cfb/player_urls.json").exists() else {}
    fc, n_fc = [], 0
    for t in have:
        board = suite.load(f"site/data/cfb/portal/board_{t}.json")
        b = board["players"]
        recs = suite.load(f"site/data/cfb/portal/players_{t}.json")["players"]
        newest = t == max(have)
        # The profile's forecast (CFBM-PUBLISH 3): a projected percentile sits inside its range and inside 0 and 100, only
        # on a component that had a percentile last season, and only on a board that describes the forecast (which
        # then says how its range has held, RANGE_HELD as for the fit's); a described forecast is on some player.
        hp = board.get("profile")
        if hp and not (0 < hp.get("range_level", 0) < 1 and abs(hp.get("range_held", -1) - hp["range_level"]) <= RANGE_HELD and hp.get("range_rows", 0) > 0
                       and hp.get("model") and hp.get("state")):
            fc.append(f"{t}: the forecast's description is {hp}")
        seen = 0
        for r in recs:
            for c in r.get("profile", []):
                if "proj" not in c:
                    continue
                seen += 1
                if not hp or c.get("pct") is None or not (0 <= c["proj_lo"] <= c["proj"] <= c["proj_hi"] <= 100):
                    fc.append(f"{t}: {r['name']} {c['label']}: projected {c['proj']} ({c.get('proj_lo')} to {c.get('proj_hi')}), last season {c.get('pct')}")
                    break
        n_fc += seen
        if hp and recs and not seen:
            fc.append(f"{t}: the board describes a forecast and no player carries one")
        if [r["id"] for r in recs] != [r["id"] for r in b]:
            who.append(f"{t}: {len(recs):,} records for {len(b):,} board players")
        for r in recs:
            n += 1
            # His path is the registry's current one in the newest window. An older window is not rebuilt, and a player
            # in both whose name the source changed has moved since (first seen Dec 4 2026: a "Jr." dropped between
            # the 2026 and 2027 windows); there his path must still be one of his own, which redirects.
            mine = reg.get(r["id"], [])
            if not r.get("url") or r["url"] not in (mine[-1:] if newest else mine):
                who.append(f"{t}: {r['name']} has path {r.get('url')}, the registry {reg.get(r['id'])}")
            if r["from"] in [x[0] for x in r.get("best", [])]:
                own.append(f"{t}: {r['name']} has {r['from']}, the program he is leaving, among his landing spots")
            seasons = [x["season"] for x in r["seasons"]]
            if seasons != sorted(set(seasons)) or any(x >= t for x in seasons):
                lines.append(f"{t}: {r['name']} has seasons {seasons}")
            for x in r["seasons"]:
                ps, ru, rc = x.get("pass") or {}, x.get("rush") or {}, x.get("rec") or {}
                # Single-season FBS records: about 6,000 passing yards, 2,600 rushing, 2,100 receiving.
                if (ps.get("cmp", 0) > ps.get("att", 0) or ps.get("yds", 0) > 6500 or ru.get("yds", 0) > 3000 or rc.get("yds", 0) > 2500
                        or (x.get("share") is not None and not 0 <= x["share"] <= 1)
                        or (x.get("epa_pct") is not None and not 0 <= x["epa_pct"] <= 100)):
                    lines.append(f"{t}: {r['name']} {x['season']}: {ps} {ru} {rc} share {x.get('share')}")
    if not have:
        suite.check(PORTAL, "player records match the board and the page registry", True, "no window has player records yet")
        return
    suite.check(PORTAL, "player records match the board and the page registry", not who,
                who[0] if who else f"{n:,} players in {len(have)} window(s)")
    suite.check(PORTAL, "no player has the program he is leaving among his landing spots", not own, own[0] if own else "")
    suite.check(PORTAL, "player season lines are in order and within what a season can hold", not lines, lines[0] if lines else "")
    suite.check(PORTAL, "a projected percentile sits inside its range, on a board that says how the range has held", not fc,
                fc[0] if fc else (f"{n_fc:,} projected components" if n_fc else "no window carries the profile's forecast yet"))
    # GSC-1: a player who leaves the board keeps his page. Every registered player has one from the board, a kept page
    # from the archive of those who left, or an exclusion that says where his address goes; a kept record carries none
    # of what was only for a player in the portal, and a status the data supports.
    from cfb.portal import departed as DP
    arch_f = "site/data/cfb/portal/departed.json"
    arch = suite.load(arch_f) if suite.path(arch_f).exists() else {}
    kept = DP.problems(suite.path("site/data/cfb"), arch)
    suite.check(PORTAL, KEPT, not kept,
                kept[0] if kept else f"{len(arch.get('players', [])):,} kept after leaving the board, {len(arch.get('excluded', {})):,} excluded")


KEPT = "every registered player keeps a page: on the board, kept after he left it, or excluded with where his address goes"
LINKS_FROM = 2027     # the first window the name-only links were reviewed for (PORTAL-LINK); earlier boards are as published
LINKS_SAID = 8       # how many unreviewed players a failure names: one a run made a day with two cost two runs (Dec 9 2026)
LINKS = "Nobody is listed as transferring on the strength of his name alone, unless someone has checked him"


def portal_links(suite: Suite) -> None:
    """PORTAL-LINK (Dec 8 2026). An entry that cannot be placed at its own school is linked to the one roster player in
    the country with that name, which is right when the two sources spell a school differently and wrong when the
    entry is another man (that day: an SE Louisiana running back shown for a Purdue edge, Iowa's quarterback for a
    Division II receiver). Every player on the board, the defenders' list, the kickers' and punters' or the linemen's who is linked that way must be covered by
    a row of `cfb/portal/link_reviewed.csv`. Build only: it needs the entries and rosters, which are raw tables."""
    from cfb.portal import board as B
    from cfb.portal import links as LK
    wins = [w for w in suite.load("site/data/cfb/portal/index.json")["windows"] if w["window"] >= LINKS_FROM and w["players"]]
    loaders = {w["window"]: B.UpcomingLoader(w["window"]) for w in wins}
    if not suite.needs(PORTAL, LINKS, *[p for t, L in loaders.items() for p in LK.tables(L, t)]):
        return
    rev, bad, said, kept_out = LK.reviewed(), [], [], []
    for w in wins:
        t = w["window"]
        published = {str(p["id"]) for p in suite.load(f"site/data/cfb/portal/board_{t}.json")["players"]}
        for kind in ("defense", "specialists", "linemen"):            # every file a page is made from
            if suite.path(f"site/data/cfb/portal/{kind}_{t}.json").exists():
                published |= {str(p["id"]) for p in suite.load(f"site/data/cfb/portal/{kind}_{t}.json")["players"]}
        rows = LK.by_name_alone(loaders[t], t, w["as_of"])
        b, n = LK.unreviewed(rows, published, rev)
        bad += [f"{t}: {x}" for x in b]
        kept_out += [f"{t}: {x}" for x in LK.held(rows, rev)]
        said.append(f"{t}: {n} of {len(published):,} players linked by name alone, each reviewed")
    # PORTAL-LINK-HOLD (Dec 11 2026): an unreviewed link is left out by the link itself, so the board keeps refreshing
    # and the players waiting for a review are listed here. A published one means the hold failed: that still stops it.
    wait = (f"; {len(kept_out)} held until reviewed (add a row to cfb/portal/link_reviewed.csv): {'; '.join(kept_out[:LINKS_SAID])}"
            if kept_out else "; none held")
    suite.check(PORTAL, LINKS, not bad, f"{len(bad)} not reviewed: {'; '.join(bad[:LINKS_SAID])}" if bad
                else ((", ".join(said) or "no window to check yet") + wait))


def matchup_tool(suite: Suite) -> None:
    meta = suite.load("site/data/cfb/meta.json")
    pm = meta.get("power_model", {})
    # A typical FBS game misses a good forecast by 12 to 13 points (root mean square about 16); home field is 2 to 3.
    ok = pm.get("margin_sd") is not None and 12 <= pm["margin_sd"] <= 20 and 1 <= pm.get("home_points", 0) <= 5
    suite.check(MU, "The margin's spread and home field are college-football-sized (spread 12 to 20 points, home 1 to 5)", ok,
                f"spread {pm.get('margin_sd')}, home {pm.get('home_points')}")
    wk = suite.load(f"site/data/cfb/team_week_{meta['season']}.json")
    slugs = {t["id"] for t in suite.load("site/data/cfb/teams.json")}
    rated = [(t["id"], t["series"][GT]["power"][-1]) for t in wk["teams"] if t["series"][GT]["power"][-1] is not None]
    lost = [n for n, _ in rated if n not in slugs]
    suite.check(MU, "Every team in the matchup tool has a team page", len(rated) >= 100 and not lost, f"e.g. {lost[0]}" if lost else f"{len(rated)} teams")
    if rated:
        gap = max(p for _, p in rated) - min(p for _, p in rated)
        suite.within(MU, "The best team is a 25 to 80 point favorite over the worst on a neutral field", gap, 25, 80, ".1f", "points")


DRAFT = "NFL draft picks by college"
DRAFT_FILE = "site/data/cfb/draft.json"


def draft_problems(doc: dict, team_ids: list[str]) -> list[str]:
    """What is wrong with the draft counts (CFB-DRAFT). One row for every team page; each program's picks by draft, by
    round and by position add up to its total; first-round picks are its round-one count; ranks follow the totals;
    the programs' picks and the picks from elsewhere are every pick; a draft has 240 to 270 picks (253 to 262 in the
    drafts of 2015 to 2026) and no program has more than 20 in one (the most through 2026 was 15); the only players named
    are a program's first-round picks, one for each it is counted with, in a first round's range of picks."""
    bad = []
    rows, years = doc["programs"], doc["years"]
    if sorted(r["team"] for r in rows) != sorted(team_ids):
        bad.append("the programs are not the team pages, one row each")
    if years != list(range(doc["first"], doc["last"] + 1)) or len(doc["groups"]) != 9:
        bad.append("the drafts or the position groups are not as described")
    for r in rows:
        if set(r) != {"team", "total", "first_round", "rank", "by_year", "by_round", "by_group", "first_picks"}:
            bad.append(f"{r.get('team')}: fields {sorted(r)}")
            continue
        if not (sum(r["by_year"]) == sum(r["by_round"]) == sum(r["by_group"]) == r["total"] and len(r["by_year"]) == len(years)
                and len(r["by_round"]) == 7 and len(r["by_group"]) == 9 and r["first_round"] == r["by_round"][0]
                and min(r["by_year"] + r["by_round"] + r["by_group"]) >= 0 and max(r["by_year"]) <= 20):
            bad.append(f"{r['team']}: its counts do not add up or are not a program's")
        fp = r["first_picks"]
        if not (len(fp) == r["first_round"] and all(len(p) == 4 and p[0] in years and 1 <= p[1] <= 33 and str(p[2]).strip() and p[3] in doc["groups"] for p in fp)
                and [(-p[0], p[1]) for p in fp] == sorted((-p[0], p[1]) for p in fp)
                and all(sum(p[0] == y for p in fp) <= r["by_year"][i] for i, y in enumerate(years))):
            bad.append(f"{r['team']}: its named first-round picks are not its first-round picks")
        if r["rank"] != 1 + sum(x["total"] > r["total"] for x in rows):
            bad.append(f"{r['team']}: rank {r['rank']}")
    if [r["total"] for r in rows] != sorted((r["total"] for r in rows), reverse=True):
        bad.append("programs are not listed from most picks to fewest")
    made = sum(r["total"] for r in rows)
    if made + doc["elsewhere"] != doc["picks"] or not 0 <= doc["elsewhere"] <= 0.15 * doc["picks"]:
        bad.append(f"{made} picks from programs and {doc['elsewhere']} from elsewhere against {doc['picks']} in all")
    if not 240 * len(years) <= doc["picks"] <= 270 * len(years):
        bad.append(f"{doc['picks']} picks in {len(years)} drafts")
    slots = [(p[0], p[1]) for r in rows if set(r) >= {"first_picks"} for p in r["first_picks"]]
    if len(slots) != len(set(slots)):
        bad.append("one first-round pick is given to two programs")
    for k in range(len(years)):
        if sum(r["by_year"][k] for r in rows) > 270:
            bad.append(f"more than a draft's picks in {years[k]}")
    return bad


def draft(suite: Suite) -> None:
    if not suite.path(DRAFT_FILE).exists():
        return
    doc = suite.load(DRAFT_FILE)
    bad = draft_problems(doc, [t["id"] for t in suite.load(DRAFT_FILE.replace("draft.json", "teams.json"))])
    suite.check(DRAFT, "Every program's draft counts add up, and the drafts are the size of a draft", not bad,
                bad[0] if bad else f"{doc['picks']:,} picks, {doc['first']} to {doc['last']}")


PLAYOFF = "College Football Playoff chances"
PLAYOFF_FILE = "site/data/cfb/cfp_bracket.json"


def playoff_problems(doc: dict, team_ids: list[str]) -> list[str]:
    """What is wrong with the playoff chances (CFP-CHANCES). Twelve teams seeded 1 to 12, each with a team page; every chance
    between 0 and 1 and none larger than the round before; each round's chances add up to its places (8, 4, 2, 1); a seed
    with a bye reaches the quarterfinals for certain; a team that lost has no chance after; a game not yet played is a
    forecast a favorite wins half the time or more, with its margin inside its 80% range, a range 40 to 60 points wide
    (the spread of a college game); a played game has a winner; a champion only when the title game is played."""
    bad = []
    teams = doc.get("teams", [])
    if sorted(t["seed"] for t in teams) != list(range(1, 13)) or len({t["team"] for t in teams}) != 12:
        return ["the field is not twelve teams seeded 1 to 12"]
    for t in teams:
        r = t["reach"]
        if t["team"] not in team_ids:
            bad.append(f"{t['team']}: no team page")
        if len(r) != 4 or not all(0 <= x <= 1 for x in r) or any(r[i + 1] > r[i] + 1e-9 for i in range(3)):
            bad.append(f"{t['team']}: chances {r}")
        if t["seed"] <= 4 and r[0] != 1:
            bad.append(f"{t['team']}: a bye that does not reach the quarterfinals")
        if t["out"] and any(r[i] > 0 for i in range(["First round", "Quarterfinal", "Semifinal", "Title game"].index(t["out"]), 4)):
            bad.append(f"{t['team']}: a chance after losing in the {t['out'].lower()}")
    for i, places in enumerate((8, 4, 2, 1)):
        if abs(sum(t["reach"][i] for t in teams) - places) > 0.002:
            bad.append(f"{doc['rounds'][i]}: the chances add up to {sum(t['reach'][i] for t in teams):.3f}, not {places}")
    for g in doc.get("games", []):
        if g["played"]:
            if g["a_points"] == g["b_points"]:
                bad.append(f"{g['a']}-{g['b']}: a played game without a winner")
        elif not (0 <= g["p_a"] <= 1 and g["lo80"] <= g["margin"] <= g["hi80"] and 40 <= g["hi80"] - g["lo80"] <= 60
                  and (g["margin"] >= 0) == (g["p_a"] >= 0.5)):
            bad.append(f"{g['a']}-{g['b']}: forecast {g['margin']} ({g['lo80']} to {g['hi80']}), {g['p_a']}")
    final = [g for g in doc.get("games", []) if g["round"] == 3 and g["played"]]
    if bool(doc.get("champion")) != bool(final):
        bad.append("a champion without a played title game, or a played title game without one")
    return bad


def playoff(suite: Suite) -> None:
    if not suite.path(PLAYOFF_FILE).exists():
        return
    doc = suite.load(PLAYOFF_FILE)
    bad = playoff_problems(doc, [t["id"] for t in suite.load(PLAYOFF_FILE.replace("cfp_bracket.json", "teams.json"))])
    suite.check(PLAYOFF, "The playoff chances are a bracket's: each round's add up to its places, and none rises after a round",
                not bad, bad[0] if bad else f"{doc['season']}, {sum(1 for t in doc['teams'] if not t['out'])} teams still in")


CLASSES_FILE = "site/data/cfb/transfer_classes.json"


def transfer_class_problems(d: dict, ids: list[str]) -> list[str]:
    """What is wrong with the transfer-class article's file (TV-1). Bounds: FBS teams averaged 8 to 23 transfers added a
    season in 2022 to 2026 and one program at most took in about 70; a class one standard deviation stronger has gone with
    between -3 and +6 points of rating; final ratings lie within 60 points of average."""
    bad, rows = [], d["teams"]
    if len({r["team"] for r in rows}) != len(rows) or not 125 <= len(rows) <= 145 or not {r["team"] for r in rows} <= set(ids):
        bad.append(f"{len(rows)} teams, not one row for each FBS team")
    for r in rows:
        if not (0 <= r["in_n"] <= 90 and 0 <= r["out_n"] <= 90 and abs(r["power"]) <= 60 and abs(r["change"] - (r["power"] - r["prev"])) < 0.06
                and all(-4 <= r[c] <= 7 and 1 <= r[f"{c}_rank"] <= len(rows) for c in ("in", "out", "hs_prior3"))):
            bad.append(f"{r['team']}: {r}")
    for c in ("in", "out", "hs_prior3"):
        o = [r[c] for r in sorted(rows, key=lambda r: r[f"{c}_rank"])]
        if o != sorted(o, reverse=True) or abs(sum(o) / max(len(o), 1)) > 0.02:
            bad.append(f"{c}: ranks do not follow the class scores, or the scores are not centred on the average team")
    for c in d["classes"]:
        if not (4 <= c["in_n"] <= 45 and 0 < c["in_rated"] <= c["in_n"] and 4 <= c["out_n"] <= 45):
            bad.append(f"class sizes in {c['season']}: {c}")
    for scope, parts in d["relation"].items():
        if parts["fit"]["team_seasons"] + parts["check"]["team_seasons"] != parts["all"]["team_seasons"]:
            bad.append(f"{scope}: the two sets of seasons do not add up to all of them")
        for part, x in parts.items():
            for k in ("in", "out", "hs_prior3", "hs_new"):
                if not (-5 <= x[k]["ci90"][0] <= x[k]["points"] <= x[k]["ci90"][1] <= 9):
                    bad.append(f"{scope}, {part}, {k}: {x[k]}")
    for r in d["programs"]["rows"]:
        if not (r["team"] in ids and d["programs"]["min"] <= r["n"] <= 120 and 0 <= r["won"] <= r["n"] and 0 < r["expected"] < r["n"]):
            bad.append(f"program {r}")
    return bad


def transfer_classes(suite: Suite) -> None:
    if not suite.path(CLASSES_FILE).exists():
        return
    d = suite.load(CLASSES_FILE)
    bad = transfer_class_problems(d, [t["id"] for t in suite.load("site/data/cfb/teams.json")])
    suite.check("Transfer class article", "Class sizes, ranks and ratings agree, and no class is worth more points than a class could be", not bad,
                bad[0] if bad else f"{len(d['teams'])} teams through week {d['seasons']['current_through_week']}")


PRICE_FILE = "site/data/cfb/transfer_price.json"
PRICE = "Transfer price article"


def transfer_price_problems(d: dict, ids: list[str]) -> list[str]:
    """What is wrong with the transfer price article's file (TV-2). Bounds: the best quarterback seasons return about 150
    points over a backup and the best at other positions about 60; survey prices for a starter at these positions have
    run from $200,000 to $3 million; about a quarter of transfers win a role."""
    bad, rows = [], d["players"]
    if len({(r["pid"], r["team"]) for r in rows}) != len(rows) or len(rows) < 200:
        bad.append(f"{len(rows)} named players, or one listed twice")
    for r in rows:
        top = 200 if r["pos"] == "QB" else 80
        if not (r["player"].strip() and r["team"] in ids and r["pos"] in ("QB", "RB", "WR", "TE") and r["level"] in ("Power", "G5") and 0 <= r["share"] <= 1 and -80 <= r["vor"] <= top
                and abs(r["diff"] - (r["vor"] - r["expected"])) < 0.11 and (r["won_role"] or (r["rank"] or 999) <= 50) and not (r["won_role"] and r["share"] == 0)):
            bad.append(f"{r['player']}: {r}")
        if set(r) != {"player", "pid", "pos", "from", "team", "level", "rank", "tier", "won_role", "share", "vor", "expected", "diff"}:
            bad.append(f"{r['player']}: the row carries {sorted(r)}")                  # never a price or a pay figure beside a name
    for part, groups in d["tiers"].items():
        for g, ts in groups.items():
            for t, x in ts.items():
                if x["n"] < d["min"]:
                    bad += [f"{part}, {g}, {t}: an average of {x['n']} players"] if "vor" in x else []
                elif not (x["vor"]["ci90"][0] <= x["vor"]["est"] <= x["vor"]["ci90"][1] and abs(x["vor"]["est"]) <= (70 if g == "QB" else 15) and 0 <= x["won_role"]["est"] <= 0.95):
                    bad.append(f"{part}, {g}, {t}: {x}")
    if sum(x["n"] for ts in d["tiers"]["all"].values() for x in ts.values()) != d["n"]:
        bad.append("the ranking groups do not add up to every transfer")
    for g, x in d["positions"].items():
        for s, p in x["price"].items():
            if not (100_000 <= p["low"] < p["high"] <= 5_000_000 and abs(p["per_million"] - x["vor"]["est"] / ((p["low"] + p["high"]) / 2e6)) < 0.11 and p["ci90"][0] <= p["per_million"] <= p["ci90"][1]):
                bad.append(f"{g}, {s}: {p}")
    for k in ("projected", "last_role"):
        for g, x in d["halves"][k].items():                    # halves of the same ranked players, so near the same size
            if not (x["n_low"] >= 20 and 0 <= x["n_high"] - x["n_low"] <= 25 and abs(x["gap"]["est"] - (x["high"] - x["low"])) < 0.011 and x["gap"]["ci90"][0] <= x["gap"]["est"] <= x["gap"]["ci90"][1]
                    and all(abs(x[c]) <= (70 if g == "QB" else 15) for c in ("high", "low"))):
                bad.append(f"split by {k}, {g}: {x}")
    return bad


def transfer_price(suite: Suite) -> None:
    if not suite.path(PRICE_FILE).exists():
        return
    d = suite.load(PRICE_FILE)
    bad = transfer_price_problems(d, [t["id"] for t in suite.load("site/data/cfb/teams.json")])
    suite.check(PRICE, "Returns, ranks and prices agree, and no pay figure sits beside a player's name", not bad, bad[0] if bad else f"{d['n']:,} transfers, {len(d['players'])} named")


ROSTER_FILE = "site/data/cfb/transfer_roster.json"
ROSTER = "Transfer roster article"


def transfer_roster_problems(d: dict, ids: list[str]) -> list[str]:
    """What is wrong with the roster article's file (TV-4). Bounds: the average team's share of work from transfers grew
    from 8% in 2018 to 45% in 2025; the service academies take none; one standard deviation of work kept or added has gone
    with between 0 and 4 points of rating; the position shares of money are one report's and add to just under 100%."""
    bad, rows, src = [], d["teams"], ("recruited_back", "recruited_new", "transfer_back", "transfer_new")
    if len({r["team"] for r in rows}) != len(rows) or not 125 <= len(rows) <= 145 or not {r["team"] for r in rows} <= set(ids):
        bad.append(f"{len(rows)} teams, not one row for each FBS team")
    if [r["rank"] for r in rows] != list(range(1, len(rows) + 1)) or [r["power"] for r in rows] != sorted((r["power"] for r in rows), reverse=True):
        bad.append("the ranks do not follow the ratings")
    for r in rows:
        if not (abs(sum(r[s] for s in src) - 1) < 0.003 and all(0 <= r[c] <= 1 for c in (*src, "passes", "carries", "catches", "tackles")) and abs(r["power"]) <= 60
                and abs(r["transfer_back"] + r["transfer_new"] - ((r["passes"] + r["carries"] + r["catches"]) / 3 + r["tackles"]) / 2) < 0.003):
            bad.append(f"{r['team']}: {r}")
    if any(r["transfer_back"] + r["transfer_new"] > 0.05 for r in rows if r["team"] in ("Army", "Navy", "Air Force")):
        bad.append("a service academy with transfers")
    for where, x in [(f"{s}, {n}", y) for s, v in d["by_season"].items() for n, y in v.items()] + [(t["tier"], t) for t in d["tiers"]]:
        for u in ("overall", "passes", "carries", "catches", "tackles"):
            if abs(sum(x[u].values()) - 1) > 0.004 or not 0.02 <= x[u]["transfer_back"] + x[u]["transfer_new"] <= 0.75:
                bad.append(f"{where}, {u}: {x[u]}")
    for scope, parts in d["kept"].items():
        if parts["fit"]["team_seasons"] + parts["check"]["team_seasons"] != parts["all"]["team_seasons"]:
            bad.append(f"{scope}: the two sets of seasons do not add up to all of them")
        bad += [f"{scope}, {p}, {k}: {x[k]}" for p, x in parts.items() for k in ("kept", "added") if not -2 <= x[k]["ci90"][0] <= x[k]["points"] <= x[k]["ci90"][1] <= 5]
    bad += [f"{scope}, {g}: {x[g]}" for scope, x in d["rooms"].items() for g in d["money"] if not -0.1 <= x[g]["ci90"][0] <= x[g]["est"] <= x[g]["ci90"][1] <= 0.5]
    if not (90 <= sum(d["money"].values()) <= 100 and all(2 <= v <= 25 for v in d["money"].values())):
        bad.append(f"position shares of money: {d['money']}")
    return bad


def transfer_roster(suite: Suite) -> None:
    if not suite.path(ROSTER_FILE).exists():
        return
    d = suite.load(ROSTER_FILE)
    bad = transfer_roster_problems(d, [t["id"] for t in suite.load("site/data/cfb/teams.json")])
    suite.check(ROSTER, "Each team's work adds up by source, ranks follow ratings, and the academies have no transfers", not bad, bad[0] if bad else f"{len(d['teams'])} teams")


BOWL, BOWL_FILE = "Bowl article", "site/data/cfb/bowl_carry.json"


def bowl_problems(d: dict, teams: list[str]) -> list[str]:
    """What is wrong with the bowl article's file (CFB-BOWL). Bounds: a season has 15 to 45 counted bowls (17 to 41 in
    2014 to 2025; the two beside 2020 were the short ones); bowl teams won 25% to 100% of their regular-season games (the lowest was 30%, in 2020,
    when any team could accept a bowl) and 0% to 100% of the next season's; the winners' lead the next season was 4.3 points of games won on its first run, so one
    outside -5 to 15 is not this comparison; and this season no team has two bowls and every bowl has one winner."""
    bad, pts = [], d["points"]
    if any(len(p) != 4 or not (0.25 <= p[1] <= 1 and 0 <= p[2] <= 1 and p[3] in (0, 1)) for p in pts):
        bad.append("a team-season has a share of games won that a bowl team cannot have")
    last = d["seasons"]["fit_last"]
    for part, own in (("fit", [p for p in pts if p[0] <= last]), ("check", [p for p in pts if p[0] > last])):
        x = d[part]
        w, lo = [p for p in own if p[3] == 1], [p for p in own if p[3] == 0]
        if len(w) != len(lo) or len(w) != x["games"] or len(own) != x["teams"]:
            bad.append(f"{part}: the points are not one winner and one loser a game")
            continue
        gap = sum(p[2] for p in w) / len(w) - sum(p[2] for p in lo) / len(lo)
        fade = sum(p[2] - p[1] for p in own) / len(own)
        if abs(gap - x["gap"]["est"]) > 0.002 or abs(fade - x["fade"]["est"]) > 0.002:
            bad.append(f"{part}: the gap or the fall does not recount from the points")
        if not (-0.05 <= x["gap"]["ci90"][0] <= x["gap"]["est"] <= x["gap"]["ci90"][1] <= 0.15 and x["adjusted"]["ci90"][0] <= x["adjusted"]["est"] <= x["adjusted"]["ci90"][1]):
            bad.append(f"{part}: an estimate outside its interval, or a gap this comparison could not give")
    by = {r["season"]: r["games"] for r in d["by_season"]}
    if sorted(by) != list(range(d["seasons"]["first"], d["seasons"]["check"][1] + 1)) or any(not 15 <= n <= 45 for n in by.values()) \
            or any(sum(1 for p in pts if p[0] == s) != 2 * n for s, n in by.items()):
        bad.append("the seasons are not consecutive with a believable number of bowls each")
    now = d["now"]["teams"]
    names = [t["team"] for t in now]
    if len(set(names)) != len(names) or any(t not in teams for t in names):
        bad.append("this season's table repeats a team or names one without a page")
    by_team = {t["team"]: t for t in now}
    for t in now:
        o = by_team.get(t["opp"])
        if t["pf"] == t["pa"] or t["won"] != (t["pf"] > t["pa"]) or (o and (o["opp"] != t["team"] or o["won"] == t["won"] or (o["pf"], o["pa"]) != (t["pa"], t["pf"]))):
            bad.append(f"{t['team']}: its bowl does not have one winner, or the two sides disagree")
            break
    return bad


def bowl(suite: Suite) -> None:
    if not suite.path(BOWL_FILE).exists():                # written by the first export after CFB-BOWL shipped
        return
    d = suite.load(BOWL_FILE)
    bad = bowl_problems(d, [t["name"] for t in suite.load("site/data/cfb/teams.json")])
    suite.check(BOWL, "The winners' lead and the fall recount from the published points, and this season's bowls each have one winner",
                not bad, bad[0] if bad else f"{len(d['points']):,} team-seasons, {len(d['now']['teams'])} teams with a bowl this season")


POLLS_FILE = "site/data/cfb/polls.json"


def poll_season_problems(doc: dict, n_games: int | None) -> list[str]:
    """What is wrong with the poll comparison's season table (REV-22). The seasons are consecutive, one row each; a season
    has 120 to 260 games with a ranked team from week 5 on (162 to 201 in 2014 to 2025; 2020 was the short one); the poll
    and the power rating each call 60% to 90% of them (69% to 82% in those seasons), since a ranked team mostly beats an
    unranked one; disagreements are no more than a quarter of a season's games (7% to 14%); and the seasons add up to
    the count the article prints."""
    bad, rows = [], doc.get("by_season") or []
    first, last = doc.get("seasons") or [None, None]
    if [r.get("season") for r in rows] != list(range(first or 0, (last or -1) + 1)):
        bad.append("the seasons are not consecutive, one row each")
    for r in rows:
        if not 120 <= r["n"] <= 260:
            bad.append(f"{r['season']}: {r['n']} games")
        if not (0.60 <= r["ap_right"] <= 0.90 and 0.60 <= r["power_right"] <= 0.90):
            bad.append(f"{r['season']}: poll right {r['ap_right']:.3f}, power rating right {r['power_right']:.3f}")
        d, share = r["n_disagree"], r["power_right_when_disagree"]
        if not 0 <= d <= 0.25 * r["n"] or (share is None) != (d == 0) or (share is not None and not 0 <= share <= 1):
            bad.append(f"{r['season']}: {d} disagreements, power rating right in {share}")
    if n_games is not None and sum(r["n"] for r in rows) != n_games:
        bad.append(f"the seasons have {sum(r['n'] for r in rows)} games, the article says {n_games}")
    return bad


def poll_seasons(suite: Suite) -> None:
    doc = suite.load(POLLS_FILE)
    prose = suite.path("site/_generated/cfb.yml").read_text(encoding="utf-8")
    m = re.search(r'pl_n_games: "([\d,]+)"', prose)
    bad = poll_season_problems(doc, int(m[1].replace(",", "")) if m else None)
    suite.check(RATINGS, "The poll comparison's seasons are whole, believable and add up to the article's count", not bad and bool(m),
                bad[0] if bad else f"{len(doc['by_season'])} seasons" if m else "pl_n_games is not in cfb.yml")


def run(suite: Suite) -> None:
    poll_seasons(suite)
    transfer_price(suite)
    transfer_roster(suite)
    bowl(suite)
    ratings(suite)
    draft(suite)
    playoff(suite)
    transfer_classes(suite)
    matchup_tool(suite)
    game_logs(suite)
    pbp(suite)
    portal(suite)
    portal_players(suite)
    portal_links(suite)
