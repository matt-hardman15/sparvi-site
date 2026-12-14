"""Snapshot a sport's raw tables to the private R2 bucket (A5a). Run after the data checks pass.

    python -m ingest.snapshot baseball            # skips quietly if R2 isn't configured
    python -m ingest.snapshot nfl --require       # (workflows) fail if R2 isn't configured
    python -m ingest.snapshot baseball --local DIR    # write to a folder instead (dry run)

What each table's `available_at` means is set here (PLAN-backtest §2): the day after the game for
game data; for everything else, when Sparvi first saw the row.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from ingest.common.snapshots import LocalStore, Table, day_after, now_utc, snapshot, store_from_env
from sparvi.config import RAW, baseball, cbb, cfb, nfl


def baseball_tables() -> list[Table]:
    cfg = baseball()
    t = [Table(f"statcast_{lvl}_{s}", RAW / f"statcast_{lvl}_{s}.parquet",
               ("game_pk", "at_bat_number", "pitch_number"), day_after("game_date"))
         for lvl, seasons in (("aaa", cfg.aaa_seasons), ("mlb", cfg.mlb_seasons)) for s in seasons]
    # History seasons (PQ-WINDOW): pulled by hand for model development; a table only where the file exists, so CI
    # and the refresh, which never pull them, are unaffected.
    t += [Table(f"statcast_mlb_{s}", RAW / f"statcast_mlb_{s}.parquet", ("game_pk", "at_bat_number", "pitch_number"),
                day_after("game_date")) for s in cfg.history_seasons if (RAW / f"statcast_mlb_{s}.parquet").exists()]
    t += [Table(f"statcast_aaa_{s}", RAW / f"statcast_aaa_{s}.parquet", ("game_pk", "at_bat_number", "pitch_number"),
                day_after("game_date")) for s in cfg.aaa_history_seasons if (RAW / f"statcast_aaa_{s}.parquet").exists()]
    # Heights are looked up for the batters in whatever seasons are on the machine; one without the history seasons
    # has fewer, which is not a deletion.
    t.append(Table("batter_heights", RAW / "batter_heights.parquet", ("batter",), grow_only=True))
    t.append(Table(f"milb_players_{cfg.season}", RAW / f"milb_players_{cfg.season}.parquet", ("player_id", "level", "team_id")))
    t += [Table(f"aaa_affiliates_{s}", RAW / f"aaa_affiliates_{s}.parquet", ("team_id",)) for s in cfg.aaa_seasons]
    rosters = sorted(RAW.glob("rosters_40man_*.parquet"))       # dated files from pull_rosters.py; newest wins
    if rosters:
        t.append(Table("rosters_40man", rosters[-1], ("player_id",), drop=("snapshot_date",)))
    for kind, key in (("hitting", ("player_id",)), ("fielding", ("player_id", "position"))):   # pull_rosters.py
        f = RAW / f"aaa_{kind}_{cfg.season}.parquet"
        if f.exists():
            t.append(Table(f"aaa_{kind}_{cfg.season}", f, key))
    fa = RAW / f"free_agents_{cfg.season}.parquet"               # pull_free_agents.py, by hand each off-season
    if fa.exists():
        t.append(Table(f"free_agents_{cfg.season}", fa, ("player_id",), drop=("pulled_on",)))
    return t


def _schedule_available(df: pd.DataFrame, ingested: pd.Timestamp) -> pd.Series:
    """A result is known the day after the game; an unplayed game is known when first seen."""
    after = pd.to_datetime(df["gameday"]).dt.normalize() + pd.Timedelta(days=1)
    first_seen = pd.Series(ingested.tz_localize(None).normalize(), index=df.index)
    return after.where(df["home_score"].notna(), first_seen)


def nfl_tables() -> list[Table]:
    cfg = nfl()
    d = RAW / "nfl"
    t = [Table(f"pbp_{s}", d / f"pbp_{s}.parquet", ("game_id", "play_id"), day_after("game_date")) for s in cfg.seasons]
    t += [Table(f"pbp_state_{s}", d / "state" / f"pbp_state_{s}.parquet", ("game_id", "play_id"), day_after("game_date"))
          for s in cfg.seasons]
    t += [Table(f"team_stats_{s}", d / f"team_stats_{s}.parquet", ("season", "team", "season_type")) for s in cfg.seasons]
    # The source's own team codes (ingest/nfl/pull.py normalizes the working copies).
    t.append(Table("schedules", d / "source" / "schedules.parquet", ("game_id",), _schedule_available))
    t.append(Table("teams", d / "source" / "teams.parquet", ("team_abbr",)))
    return t


def _game_available(df: pd.DataFrame, ingested: pd.Timestamp) -> pd.Series:
    """A finished game's result is known the day after; an unplayed game when first seen."""
    after = pd.to_datetime(df["startDate"], utc=True).dt.tz_localize(None).dt.normalize() + pd.Timedelta(days=1)
    first_seen = pd.Series(ingested.tz_localize(None).normalize(), index=df.index)
    return after.where(df["completed"].fillna(False).astype(bool), first_seen)


def _plays_available(games_path):
    """Plays carry no date; take the day after their game's start (from that season's games file). Games between two
    FCS teams aren't in the FBS games file: those plays take the day after the last FBS game of the same season type and
    week (SYSTEM-FIT F0, Nov 15 2026). Snapshots taken before that stored the ingest date for them; snapshots are never
    rewritten, so point-in-time reads from R2 still see those rows as late, while reads from the raw files (the
    backtest workflow's) use this rule."""
    def f(df: pd.DataFrame, ingested: pd.Timestamp) -> pd.Series:
        g = pd.read_parquet(games_path, columns=["id", "startDate", "week", "seasonType"])
        start = pd.to_datetime(g["startDate"], utc=True).dt.tz_localize(None).dt.normalize() + pd.Timedelta(days=1)
        out = df["gameId"].map(dict(zip(g["id"], start, strict=True)))
        if out.isna().any() and {"week", "seasonType"} <= set(df.columns):
            week_end = start.groupby([g["seasonType"], g["week"]]).max()
            by_week = pd.Series(list(zip(df["seasonType"], df["week"], strict=True)), index=df.index).map(week_end.to_dict())
            out = out.fillna(by_week)
        return out.fillna(ingested.tz_localize(None).normalize())
    return f


def _by(when: pd.Timestamp):
    """Season-level data: public by `when` (e.g. the end of that season). Rows seen earlier than that
    (the current season, still changing) are available when first seen."""
    def f(df: pd.DataFrame, ingested: pd.Timestamp) -> pd.Series:
        return pd.Series(min(when, ingested.tz_localize(None).normalize()), index=df.index)
    return f


def _portal_available(df: pd.DataFrame, ingested: pd.Timestamp) -> pd.Series:
    """The day after the entry was filed (transferDate is UTC); entries without a date: when first seen."""
    d = pd.to_datetime(df["transferDate"], utc=True, errors="coerce").dt.tz_localize(None).dt.normalize() + pd.Timedelta(days=1)
    return d.fillna(ingested.tz_localize(None).normalize())


def cfb_player_tables() -> list[Table]:
    from ingest.cfb.players import OUT, recruits_done, seasons
    ss = seasons()
    t = []
    for s in ss["season"]:
        end = _by(pd.Timestamp(s + 1, 1, 31))
        t += [Table(f"players_roster_{s}", OUT / f"roster_{s}.parquet", ("id", "team"), _by(pd.Timestamp(s, 9, 1))),
              # Season-to-date numbers: about half the rows change after every Saturday, so the mass-update guard is off
              # for them (it refused usage, PPA and WEPA every week from Nov 14 to Nov 20 2026; SNAP-GUARD).
              Table(f"players_stats_{s}", OUT / f"stats_{s}.parquet", ("playerId", "team", "category", "statType"), end, restated=True),
              Table(f"players_usage_{s}", OUT / f"usage_{s}.parquet", ("id", "team"), end, restated=True),
              Table(f"players_ppa_{s}", OUT / f"ppa_{s}.parquet", ("id", "team"), end, restated=True),
              Table(f"players_wepa_{s}", OUT / f"wepa_{s}.parquet", ("kind", "athleteId", "team"), end, restated=True)]
    # Portal entries are public the day after they're filed; each pull records new and changed entries
    # (destination, eligibility), which is the record the January board is graded against.
    t += [Table(f"players_portal_{s}", OUT / f"portal_{s}.parquet", ("firstName", "lastName", "origin", "transferDate"),
                _portal_available) for s in ss["portal"]]
    # Announcements ahead of the window (PORTAL-ANNOUNCED): each status is recorded when first seen. The coming window only.
    nxt = ss["portal"][-1]
    t += [Table(f"players_announced_{nxt}", OUT / f"announced_{nxt}.parquet", ("source", "source_id"))]
    # Draft declarations ahead of the same season (PORTAL-DECLARED): recorded when first seen, as the announcements are.
    t += [Table(f"players_declared_{nxt}", OUT / f"declared_{nxt}.parquet", ("source", "source_id"))]
    # A class that is still being recruited is re-ranked by the source in one sweep (the 2027 class on Dec 2 2026, the
    # start of the signing period: 2,370 of 2,942 rows, mostly rankings shifted by newly ranked players), so the
    # mass-update guard is off until the class is final. It had the table refused in the weekly refresh, and it would
    # have stopped the daily portal run, whose snapshot step is not allowed to fail (SNAP-RECRUITS). A finished class is
    # not pulled again and keeps the guard.
    t += [Table(f"players_recruits_{s}", OUT / f"recruits_{s}.parquet", ("id",), _by(pd.Timestamp(s, 2, 15)),
                restated=not recruits_done(s)) for s in ss["recruits"]]
    return t


def _coach_available(df: pd.DataFrame, ingested: pd.Timestamp) -> pd.Series:
    """A season's head coach is public when he's hired for it (SC-3a; 91% of coaching changes are hired by May 1):
    max(hire date, December 1 before the season), so a coach who stays is known once the carousel starts and a
    mid-season hire (an interim) only from his hire date. September 1 when the hire date is missing."""
    start = pd.to_datetime(df["season"].astype(str) + "-09-01")
    carousel = pd.to_datetime((df["season"] - 1).astype(str) + "-12-01")
    hired = pd.to_datetime(df["hire_date"], utc=True, errors="coerce").dt.tz_localize(None).dt.normalize()
    return pd.concat([hired, carousel], axis=1).max(axis=1).where(hired.notna(), start)


def _play_players_available(games_path, plays_path):
    """play_players rows (ingest/cfb/play_players.py) carry game_id; same rule as plays (the day after the game, by
    week for FCS-only games), each game's date taken from the plays file's rows for it."""
    inner = _plays_available(games_path)

    def f(df: pd.DataFrame, ingested: pd.Timestamp) -> pd.Series:
        games = pd.read_parquet(plays_path, columns=["gameId", "week", "seasonType"]).drop_duplicates("gameId")
        when = dict(zip(games["gameId"], inner(games, ingested), strict=True))
        return df["game_id"].map(when).fillna(ingested.tz_localize(None).normalize())
    return f


def _kickoff_next_day(df: pd.DataFrame, ingested: pd.Timestamp) -> pd.Series:
    """The day after the game's kickoff (`startDate`, UTC), as for plays."""
    return pd.to_datetime(df["startDate"], utc=True).dt.tz_localize(None).dt.normalize() + pd.Timedelta(days=1)


def cfb_extra_tables() -> list[Table]:
    """Research tables for the player models (CFBM-D2): past seasons, pulled once by hand (ingest/cfb/extra.py), a table
    only where its file exists, so the refresh and CI are unaffected. Every one is the source's current value for a
    past season, so each takes the date its content was public by, set late where that is uncertain:
    game tables the day after kickoff; end-of-season numbers January 31; anything that describes the season's roster
    or membership September 1; the source's returning production September 1 of the season it is for (it is computed
    from the final roster, so it knows spring departures: not usable for a winter decision about that season); the
    talent composite December 1 of its season; recruiting February 15 as for the recruits table; the draft May 1."""
    from ingest.cfb.extra_tables import OUT, SPECS, public
    out = []
    for f in sorted(OUT.glob("*_[0-9][0-9][0-9][0-9].parquet")):
        name, s = f.stem.rsplit("_", 1)
        s = int(s)
        if name not in SPECS:
            continue
        rule = {"kickoff": _game_available if name == "games_fcs" else _kickoff_next_day,
                "season_start": _by(pd.Timestamp(s, 9, 1)), "talent": _by(pd.Timestamp(s, 12, 1)),
                "signing": _by(pd.Timestamp(s, 2, 15)), "draft": _by(pd.Timestamp(s + 1, 5, 1)),
                "season_end": _by(pd.Timestamp(s + 1, 1, 31))}[public(name)]
        out.append(Table(f"extra_{name}_{s}", f, SPECS[name].key, rule))
    return out


def _season_over(df: pd.DataFrame, ingested: pd.Timestamp) -> pd.Series:
    """January 31 after the row's season: who held a job during a season is public by its end."""
    return pd.to_datetime((df["season"].astype("int64") + 1).astype(str) + "-01-31")


def cfb_tables() -> list[Table]:
    cfg = cfb()
    d = RAW / "cfb"
    notes_unversioned_from = 2026          # games tables: the first season whose recorded rows leave `notes` out
    t = cfb_player_tables() + cfb_extra_tables()
    t.append(Table("coaches", d / "coaches.parquet", ("season", "school", "coach_id"), _coach_available))
    # Offensive coordinators from Wikipedia's team-season pages (ingest/cfb/coordinators.py; CC BY-SA 4.0), pulled by hand:
    # a table only where its file exists. The page is today's revision, so a row is served only once its season is over
    # (CFBM-1d: who coordinated a finished season; never the coming season's coordinator).
    if (d / "coordinators.parquet").exists():
        t.append(Table("coordinators", d / "coordinators.parquet", ("season", "school"), _season_over))
    for s in cfg.seasons:
        # Who was on each play (parsed from the cached play text, PLAYER-ADJ): one row per play x role.
        t.append(Table(f"play_players_{s}", d / "players" / f"play_players_{s}.parquet", ("play_id", "role"),
                       _play_players_available(d / f"games_{s}.parquet", d / f"plays_{s}.parquet")))
        t += [Table(f"plays_{s}", d / f"plays_{s}.parquet", ("id",), _plays_available(d / f"games_{s}.parquet")),
              # `notes` (playoff, bowl and title-game labels) is versioned for the seasons to 2025: their rows have been
              # recorded with it since the first snapshot (Nov 14 2026), so leaving it out changed every row's hash and
              # the guard refused all twelve tables (Dec 6 2026). The 2026 season's rows were recorded without it, so
              # it stays out from there on. Checked against the recorded state both ways before this was written.
              Table(f"games_{s}", d / f"games_{s}.parquet", ("id",), _game_available,
                    drop=("notes",) if s >= notes_unversioned_from else ()),
              Table(f"teams_{s}", d / f"teams_{s}.parquet", ("id",)),
              Table(f"rankings_{s}", d / f"rankings_{s}.parquet", ("season", "seasonType", "week", "poll", "school")),
              # Lines move until kickoff; each version is recorded when first seen. Benchmark only.
              Table(f"lines_{s}", d / f"lines_{s}.parquet", ("game_id", "provider"))]
    return t


def _tipoff_next_day(df: pd.DataFrame, ingested: pd.Timestamp) -> pd.Series:
    """A box score is known the day after the game."""
    return pd.to_datetime(df["startDate"], utc=True).dt.tz_localize(None).dt.normalize() + pd.Timedelta(days=1)


def _cbb_game_available(df: pd.DataFrame, ingested: pd.Timestamp) -> pd.Series:
    """A final game's result is known the day after; any other row (scheduled, postponed) when first seen."""
    first_seen = pd.Series(ingested.tz_localize(None).normalize(), index=df.index)
    return _tipoff_next_day(df, ingested).where(df["status"].eq("final"), first_seen)


def _not_played(df: pd.DataFrame) -> pd.Series:
    """Games still on the schedule. The source sets a coming game's pre-game Elo to each team's current Elo, so every
    game a team has left changes each time it plays: 4,031 of 4,434 scheduled games changed between Nov 27 and Nov 30
    2026, and the mass-update guard refused the table four runs running (SNAP-SCHED). They are recorded like any row;
    the guard counts the games that have started, which should hold still."""
    return df["status"].eq("scheduled")


def _poll_available(df: pd.DataFrame, ingested: pd.Timestamp) -> pd.Series:
    d = pd.to_datetime(df["pollDate"], utc=True, errors="coerce").dt.tz_localize(None).dt.normalize() + pd.Timedelta(days=1)
    return d.fillna(ingested.tz_localize(None).normalize())


def _tipoff(df: pd.DataFrame, ingested: pd.Timestamp) -> pd.Series:
    """A past season's line is taken as known at tip-off (the source keeps one row per game and book, no history)."""
    return pd.to_datetime(df["startDate"], utc=True).dt.tz_localize(None)


def _season_start(season: int):
    """A past season's attribute tables (teams, rosters) are taken as known from its first day. Approximate: the source
    keeps one version, so a mid-season change is already in it."""
    c = cbb()
    first = pd.Timestamp(c.start) - pd.DateOffset(years=c.season - season)
    return lambda df, ingested: pd.Series(first, index=df.index)


def cbb_history_tables() -> list[Table]:
    """Past seasons (CBB-HIST): pulled by hand for model development and backtests; a table only where its file exists,
    so the daily workflow, which never pulls them, is unaffected. No ratings tables: the source overwrites them, so a
    past season's would be end-of-season values. Game data is known the day after tip-off, as in the current season.
    Lines are for scoring forecasts only, never a feature."""
    d, out = RAW / "cbb", []
    for s in cbb().history_seasons:
        f = lambda name, s=s: d / f"{name}_{s}.parquet"  # noqa: E731
        out += [Table(f"cbb_teams_{s}", f("teams"), ("id",), _season_start(s)),
                Table(f"cbb_games_{s}", f("games"), ("id",), _cbb_game_available),
                Table(f"cbb_team_games_{s}", f("team_games"), ("gameId", "teamId"), _tipoff_next_day),
                Table(f"cbb_player_games_{s}", f("player_games"), ("gameId", "teamId", "player_athleteId"), _tipoff_next_day),
                Table(f"cbb_lines_{s}", f("lines"), ("gameId", "provider"), _tipoff),
                Table(f"cbb_rankings_{s}", f("rankings"), ("season", "seasonType", "week", "pollType", "teamId"), _poll_available),
                Table(f"cbb_roster_{s}", f("roster"), ("teamId", "player_id"), _season_start(s)),
                # No dates at the source and the destination is overwritten: taken as known when the next season starts.
                Table(f"cbb_portal_{s}", f("portal"), ("id",), _season_start(s + 1))]
    return [t for t in out if t.path.exists()]


def cbb_tables() -> list[Table]:
    """College basketball (CBB-0a): the current season, then any past seasons on disk (cbb_history_tables). Ratings,
    lines and rosters are overwritten at the source,
    so each version is recorded when first seen; that record is why the pull started before there were any pages
    (The three ratings tables change wholesale every night; at 365 rows they are under the mass-update guard's floor.
    The games table is the whole schedule: the guard leaves out its games not yet played, see _not_played.)"""
    s, d = cbb().season, RAW / "cbb"
    f = lambda name: d / f"{name}_{s}.parquet"  # noqa: E731
    return cbb_history_tables() + [Table(f"cbb_teams_{s}", f("teams"), ("id",)),
            Table(f"cbb_games_{s}", f("games"), ("id",), _cbb_game_available, unsettled=_not_played),
            Table(f"cbb_team_games_{s}", f("team_games"), ("gameId", "teamId"), _tipoff_next_day),
            Table(f"cbb_player_games_{s}", f("player_games"), ("gameId", "teamId", "player_athleteId"), _tipoff_next_day),
            Table(f"cbb_lines_{s}", f("lines"), ("gameId", "provider")),
            Table(f"cbb_rankings_{s}", f("rankings"), ("season", "seasonType", "week", "pollType", "teamId"), _poll_available),
            Table(f"cbb_ratings_adjusted_{s}", f("ratings_adjusted"), ("teamId",)),
            Table(f"cbb_ratings_srs_{s}", f("ratings_srs"), ("teamId",)),
            Table(f"cbb_ratings_elo_{s}", f("ratings_elo"), ("teamId",)),
            Table(f"cbb_roster_{s}", f("roster"), ("teamId", "player_id"))] + \
        ([Table(f"cbb_portal_{s}", f("portal"), ("id",))] if f("portal").exists() else [])     # from the spring window


TABLES = {"baseball": baseball_tables, "nfl": nfl_tables, "cfb": cfb_tables, "cbb": cbb_tables}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sport", choices=sorted(TABLES))
    ap.add_argument("--require", action="store_true", help="fail if R2 isn't configured")
    ap.add_argument("--local", help="write to this folder instead of R2")
    ap.add_argument("--allow-mass-update", action="store_true", help="accept >20%% of a table's rows changing at once")
    ap.add_argument("--only", nargs="+", metavar="TABLE", help="snapshot only these tables (use with --allow-mass-update, so an "
                    "override meant for one table can't record another's)")
    a = ap.parse_args()

    store = LocalStore(a.local) if a.local else store_from_env()
    if store is None:
        print("R2 is not configured (R2_ENDPOINT, R2_BUCKET, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY); no snapshot taken.")
        return 1 if a.require else 0
    ingested = now_utc()
    failed = False
    tables = TABLES[a.sport]()
    if a.only:
        unknown = sorted(set(a.only) - {t.name for t in tables})
        if unknown:
            print(f"not {a.sport} tables: {', '.join(unknown)}")
            return 2
        tables = [t for t in tables if t.name in a.only]
    elif a.allow_mass_update:
        print("--allow-mass-update needs --only TABLE [TABLE ...]: an override is for the tables you have looked at.")
        return 2
    for t in tables:
        if not t.path.exists():
            print(f"  {t.name:<24} missing ({t.path.name}), skipped")
            continue
        try:
            s = snapshot(store, a.sport, t, ingested, allow_mass_update=a.allow_mass_update)
        except Exception as e:                       # keep going: one table's problem shouldn't drop the others
            failed = True
            print(f"  {t.name:<24} FAILED: {e}")
            continue
        what = "first snapshot" if s["baseline"] else ("no change" if not s["files"] else "changes")
        print(f"  {t.name:<24} {s['rows']:>9,} rows  +{s['inserts']:,} ~{s['updates']:,} -{s['deletes']:,}  {what}")
    print(f"{a.sport} snapshot {ingested.isoformat()}: {'with failures' if failed else 'done'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
