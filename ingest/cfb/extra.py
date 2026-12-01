"""CFBM-D2: the CFBD tables the player-model research uses that the weekly pull does not (probe: ingest/cfb/probe.py,
results in cfb/research/output/probe.json). Past seasons only: `first_season` to the season before the current one.
The current season is the sealed vault season until VAULT-1 and is never requested here.

    python -m ingest.cfb.extra --estimate     # uncached calls needed (no calls)
    python -m ingest.cfb.extra --yes          # fetch every response into the cache (finished seasons: never repeated)
    python -m ingest.cfb.extra --build        # write the tables from the cache (no calls)
    python -m ingest.cfb.extra --check        # every file against contracts/cfb_extra_ingest.yml, plus coverage and linkage

Never run by a workflow. Raw responses stay in data/raw/cfb/cache/, tables in data/raw/cfb/extra/ (not committed).
"""
from __future__ import annotations

import argparse
import functools
import json

import pandas as pd

from ingest.cfb.client import BudgetExhausted, Client
from sparvi.config import RAW, ROOT, cfb

OUT = RAW / "cfb" / "extra"
DETAIL_FIRST = 2025        # pass, rush and punt detail is empty before this season (probe, Nov 30 2026)

# table -> (endpoint, extra parameters). One call a season unless noted.
SEASON = {
    "returning": ("/player/returning", {}),
    "talent": ("/talent", {}),                                    # empty in 2014
    "team_advanced": ("/stats/season/advanced", {}),
    "team_stats": ("/stats/season", {}),
    "team_ppa": ("/ppa/teams", {}),
    "coach_seasons": ("/coaches/seasons", {}),
    "conference_changes": ("/conferences/changes", {}),
    "srs": ("/ratings/srs/expanded", {}),                         # includes FCS programs
    "fpi": ("/ratings/fpi", {}),
    "core": ("/ratings/core", {}),
    "records": ("/records", {}),
    "all_teams": ("/teams", {}),                                  # every division, with classification
    "recruit_teams": ("/recruiting/teams", {}),
    "recruits_juco": ("/recruiting/players", {"classification": "JUCO"}),
    "roster_fcs": ("/roster", {"classification": "fcs"}),
    "games_fcs": ("/games", {"seasonType": "regular", "classification": "fcs"}),
    "games_fcs_post": ("/games", {"seasonType": "postseason", "classification": "fcs"}),
    "game_advanced": ("/stats/game/advanced", {"seasonType": "both"}),
    "game_havoc": ("/stats/game/havoc", {"seasonType": "both"}),
    "game_ppa": ("/ppa/games", {"seasonType": "both"}),
    "drives": ("/drives", {"seasonType": "both"}),
    "player_success": ("/stats/player/success", {"seasonType": "both"}),
}
DETAIL = {                                                        # seasons from DETAIL_FIRST only
    "passing_season": ("/passing/players/season", {}),
    "rushing_season": ("/rushing/players/season", {}),
    "punting_season": ("/punting/players/season", {}),
    "passing_team": ("/passing/teams/season", {}),
    "rushing_team": ("/rushing/teams/season", {}),
    "punting_team": ("/punting/teams/season", {}),
}
WEEK = {                                                          # one call a season, season type and week
    "box_players": ("/games/players", {}),                        # every division's games by default
    "box_teams": ("/games/teams", {}),
    "game_player_ppa": ("/ppa/players/games", {}),
}
DETAIL_WEEK = {
    "passing_plays": ("/passing/plays", {}),
    "rushing_plays": ("/rushing/plays", {}),
    "passing_plays_fcs": ("/passing/plays", {"classification": "fcs"}),
}


def _probed() -> set[str]:
    from ingest.cfb import probe
    return {e for e, _ in probe.REQUESTS}


PROBED = _probed()


def seasons() -> list[int]:
    return list(range(cfb().first_season, cfb().season))


@functools.cache
def weeks(season: int) -> tuple[tuple[str, int], ...]:
    g = pd.read_parquet(RAW / "cfb" / f"games_{season}.parquet", columns=["seasonType", "week"])
    return tuple(sorted({(t, int(w)) for t, w in zip(g["seasonType"], g["week"], strict=True)}))


def requests() -> list[tuple[str, str, dict, int]]:
    """(table, endpoint, params, season) for every response the tables are built from."""
    r = []
    for s in seasons():
        for table, (ep, extra) in SEASON.items():
            if table == "talent" and s < 2015:
                continue
            r.append((table, ep, {"year": s, **extra}, s))
        # /recruiting/groups is not used: it returns several unlabeled rows for one team and position group, and the
        # recruits file (ingest/cfb/players.py) already holds every signee it is summed from.
        r.append(("draft", "/draft/picks", {"year": s + 1}, s))            # the draft after season s
        for table, (ep, extra) in WEEK.items():
            r += [(table, ep, {"year": s, "week": w, "seasonType": t, **extra}, s) for t, w in weeks(s)]
        if s >= DETAIL_FIRST:
            r += [(table, ep, {"year": s, **extra}, s) for table, (ep, extra) in DETAIL.items()]
            for table, (ep, extra) in DETAIL_WEEK.items():
                r += [(table, ep, {"year": s, "week": w, "seasonType": t, **extra}, s) for t, w in weeks(s)]
    return r


def fetch(c: Client) -> int:
    done = 0
    try:
        for i, (_table, ep, params, _s) in enumerate(requests()):
            if not c.cached(ep, params):
                c.get(ep, params, completed=True)
                done += 1
                if done % 25 == 0:
                    print(f"  {done} calls ({i + 1} requests in); left this month {c.remaining}", flush=True)
    except BudgetExhausted as e:
        print(e)
    return done


MIN_BOX_COVERAGE = 0.97        # completed FBS games with a player box score, per season (calibrated Nov 30 2026: see check())
MIN_BOX_AGREE = 0.90           # players whose box-score receiving yards sum to their season total
MIN_DRAFT_LINKED = 0.85        # draft picks from FBS programs whose college athlete id is on a roster we hold


def check() -> bool:
    """The contract for every file on disk, then: box scores cover the FBS schedule, their player ids are the ids the
    season tables use (receiving yards summed by player agree with the season total), and draft picks link to rosters.
    The status file stays with the raw data (data/raw/cfb/extra/_status/): these tables have no page."""
    import ingest.common.checks as common
    from ingest.cfb.extra_tables import SPECS
    common.STATUS = OUT / "_status"
    c = common.Checks("cfb_extra")
    d = RAW / "cfb"
    for f in sorted(OUT.glob("*_[0-9][0-9][0-9][0-9].parquet")):
        name, s = f.stem.rsplit("_", 1)
        if name in SPECS:
            c.table(f.stem, f, name)
    r = lambda p: f"read_parquet('{p.as_posix()}')"  # noqa: E731
    for s in seasons():
        box, games, stats, roster = OUT / f"box_players_{s}.parquet", d / f"games_{s}.parquet", d / "players" / f"stats_{s}.parquet", d / "players" / f"roster_{s}.parquet"
        if box.exists():
            n, hit = c.sql(f"select count(*), count(*) filter (where id in (select distinct gameId from {r(box)})) from {r(games)} where completed")
            c.add(f"box_players_{s}: completed FBS games covered", hit >= MIN_BOX_COVERAGE * n, f"{hit:,} of {n:,} ({hit / max(n, 1):.1%}; bar {MIN_BOX_COVERAGE:.0%})")
            n, hit = c.sql(f"""
                with b as (select athleteId, sum(value) yds from {r(box)} where category = 'receiving' and statType = 'YDS' group by 1),
                     t as (select playerId, sum(stat) yds from {r(stats)} where category = 'receiving' and statType = 'YDS' group by 1 having sum(stat) >= 100)
                select count(*), count(*) filter (where abs(b.yds - t.yds) <= 0.05 * t.yds) from t left join b on b.athleteId = t.playerId""")
            c.add(f"box_players_{s}: receiving yards sum to the season table", hit >= MIN_BOX_AGREE * n,
                  f"{hit:,} of {n:,} players with 100+ yards within 5% ({hit / max(n, 1):.1%}; bar {MIN_BOX_AGREE:.0%})")
        draft = OUT / f"draft_{s}.parquet"
        if draft.exists() and roster.exists():
            n, hit = c.sql(f"select count(*), count(*) filter (where collegeAthleteId in (select id from {r(roster)})) from {r(draft)} "
                           f"where collegeTeam in (select distinct team from {r(roster)})")
            c.add(f"draft_{s}: picks from programs we hold linked to a roster", hit >= MIN_DRAFT_LINKED * n,
                  f"{hit:,} of {n:,} ({hit / max(n, 1):.1%}; bar {MIN_DRAFT_LINKED:.0%})")
    ok = c.finish({"seasons": f"{seasons()[0]}-{seasons()[-1]}"})
    summarize(c)
    return ok


SUMMARY = ROOT / "cfb" / "research" / "output" / "extra_tables.json"


def summarize(c) -> None:
    """Aggregates for the data report (cfb/research/data_report.py): rows by table and season, column counts, the
    coverage and linkage results. No row of the data."""
    import duckdb

    from ingest.cfb.extra_tables import PUBLIC, SPECS, public
    tables = {}
    for name, spec in SPECS.items():
        files = sorted(OUT.glob(f"{name}_[0-9][0-9][0-9][0-9].parquet"))
        if not files:
            continue
        rows = {f.stem.rsplit("_", 1)[1]: c.rows.get(f.stem, 0) for f in files}
        ncol = len(duckdb.sql(f"describe select * from read_parquet('{files[-1].as_posix()}')").fetchall())
        tables[name] = {"description": spec.description, "key": list(spec.key), "columns": ncol, "rows": rows,
                        "public": PUBLIC[public(name)]}
    pick = lambda word: {r["name"].split(":")[0].rsplit("_", 1)[1]: r["detail"] for r in c.results if word in r["name"]}  # noqa: E731
    log = RAW / "cfb" / "_calls.csv"
    calls = None
    if log.exists():
        import pandas as pd
        lg = pd.read_csv(log)
        eps = {ep for _, ep, _, _ in requests()} | {"/recruiting/groups"}
        calls = int((lg["endpoint"].isin(eps | PROBED) & (lg["time_utc"] >= "2026-11-30T21:00")).sum())
    SUMMARY.write_text(json.dumps({
        "seasons": [seasons()[0], seasons()[-1]], "n_checks": len(c.results), "n_failed": sum(not r["ok"] for r in c.results),
        "requests": len(requests()), "calls_logged": calls, "tables": tables,
        "box_coverage": pick("FBS games covered"), "box_agreement": pick("sum to the season table"), "draft_linked": pick("linked to a roster"),
    }, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        raise SystemExit(0 if check() else 1)
    if a.build:
        from ingest.cfb import extra_tables
        extra_tables.build()
        return
    c = Client()
    need = [(t, e, p) for t, e, p, _ in requests() if not c.cached(e, p)]
    by = pd.Series([t for t, _, _ in need]).value_counts().to_dict() if need else {}
    print(f"{len(requests())} requests, {len(need)} not cached: {by}")
    if a.estimate:
        return
    if need and not a.yes:
        raise SystemExit("pass --yes to make these calls")
    print(f"calls made {fetch(c)}; left this month {c.remaining}")


if __name__ == "__main__":
    main()
