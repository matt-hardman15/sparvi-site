"""CFBM-D2: the research tables, built from the cached CFBD responses (ingest/cfb/extra.py fetches them). No calls.

One file per table and season in data/raw/cfb/extra/. Nested responses are flattened (`offense.passingPlays.ppa` ->
`offense_passingPlays_ppa`); a table's columns are the union over its seasons, in one fixed type each, so every season's
file has the same schema (contracts/cfb_extra_ingest.yml, written by `--write-contract` and checked afterwards).

Types: a column named `id` or ending in `Id` is text (athlete ids are text everywhere else in the player data), except
`gameId`, a whole number as in the play-by-play; other numbers are DOUBLE; `season` and `week` are whole numbers.

Game tables carry `startDate` (the game's kickoff, UTC, from the games tables), which the snapshot rule turns into the
day the row became public. Season tables get their date from a rule per table in ingest/snapshot.py.
"""
from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field

import pandas as pd
import yaml

from ingest.cfb import extra
from ingest.cfb.client import cache_path
from sparvi.config import RAW, ROOT

OUT = extra.OUT
CONTRACT = ROOT / "contracts" / "cfb_extra_ingest.yml"
INT_COLS = ("season", "week", "gameId")
DROP_LEAVES = ("logos", "alternateNames", "highlights", "notes", "color", "alternateColor", "twitter", "playText")


@dataclass(frozen=True)
class Spec:
    key: tuple[str, ...]
    description: str
    game: bool = False                     # a row belongs to a game: gets startDate
    drop: tuple[str, ...] = ()             # leaf prefixes left out (see each use)
    rename: dict = field(default_factory=dict)
    first: int | None = None               # first season the source has


SPECS: dict[str, Spec] = {
    # ---- by game ----
    "box_players": Spec(("gameId", "team", "athleteId", "category", "statType"), "Player box scores, every division's games: one row per game, team, player and statistic (the source's text in `stat`, its number in `value`)", game=True),
    "box_teams": Spec(("gameId", "team", "category"), "Team box scores: one row per game, team and statistic", game=True),
    "game_player_ppa": Spec(("season", "seasonType", "week", "team", "opponent", "id"), "The source's average predicted points added by player and game", game=True),
    "game_advanced": Spec(("gameId", "team"), "Team advanced statistics by game (success, explosiveness, line yards, by down type)", game=True),
    "game_havoc": Spec(("gameId", "team"), "Havoc created and allowed by game", game=True),
    "game_ppa": Spec(("gameId", "team"), "Team predicted points added by game", game=True),
    "drives": Spec(("id",), "Drives: start, end, result, plays, yards", game=True),
    "games_fcs": Spec(("id",), "Games involving an FCS team, regular season and postseason (the FBS games table holds FBS teams' games only)"),
    "passing_plays": Spec(("playId", "classification"), "Pass attempts with passer and target ids, depth, direction, air yards, yards after catch, completion probability (FBS and FCS offenses)", game=True, first=extra.DETAIL_FIRST),
    "rushing_plays": Spec(("playId",), "Carries with rusher id, direction, rusher and team yards, sacks and kneels flagged", game=True, first=extra.DETAIL_FIRST),
    # ---- by season ----
    "returning": Spec(("season", "team"), "The source's returning production by team"),
    "talent": Spec(("season", "team"), "Team talent composite", rename={"year": "season"}, first=2015),
    "team_advanced": Spec(("season", "team"), "Team advanced statistics by season"),
    "team_stats": Spec(("season", "team", "statName"), "Team season statistics, one row per statistic"),
    "team_ppa": Spec(("season", "team"), "Team predicted points added by season"),
    # The coach's draft picks after the season are left out: they are known only the next spring (the draft table has them).
    "coach_seasons": Spec(("season", "team", "coach_id"), "Head coach seasons: record, splits, poll resume, ratings", drop=("draftFollowingSeason",),
                           rename={"year": "season", "team_school": "team", "team_conference": "conference"}),
    "conference_changes": Spec(("season", "teamId"), "Programs changing conference or division, by the year it takes effect"),
    "srs": Spec(("season", "team"), "Simple rating system, FBS and FCS programs on one scale", rename={"year": "season"}),
    "fpi": Spec(("season", "team"), "FPI and its efficiencies (end of season)", rename={"year": "season"}),
    "core": Spec(("season", "team"), "The source's opponent-relative efficiency rating (end of season)", rename={"year": "season"}),
    "records": Spec(("season", "teamId"), "Team records by split", rename={"year": "season"}),
    "all_teams": Spec(("season", "id"), "Every program in every division with its classification that season"),
    "recruit_teams": Spec(("season", "team"), "Recruiting class rank and points by team", rename={"year": "season"}),
    "recruits_juco": Spec(("id",), "Junior college recruits"),
    "roster_fcs": Spec(("id", "team"), "FCS rosters"),
    "player_success": Spec(("season", "id", "team"), "Success rate by player, passing and rushing"),
    "draft": Spec(("draftYear", "overall"), "NFL draft picks in the draft after the season, with the college athlete id", rename={"year": "draftYear"}),
    "passing_season": Spec(("season", "playerId", "team"), "Passing detail by passer and season", first=extra.DETAIL_FIRST),
    "rushing_season": Spec(("season", "playerId", "team"), "Rushing detail by rusher and season", first=extra.DETAIL_FIRST),
    "punting_season": Spec(("season", "playerId", "team"), "Punting and punt returns by player and season", first=extra.DETAIL_FIRST),
    "passing_team": Spec(("season", "team"), "Passing detail by team, offense and defense", first=extra.DETAIL_FIRST),
    "rushing_team": Spec(("season", "team"), "Rushing detail by team, offense and defense", first=extra.DETAIL_FIRST),
    "punting_team": Spec(("season", "team"), "Punting detail by team", first=extra.DETAIL_FIRST),
}
# When a table's content was public (ingest/snapshot.py turns each into a date). Every file is the source's current
# value for a past season, so the date is set late where it is uncertain.
PUBLIC = {"kickoff": "the day after the game's kickoff",
          "season_end": "January 31 after the season (end-of-season numbers)",
          "season_start": "September 1 of the season",
          "talent": "December 1 of the season",
          "signing": "February 15 of the class year, as for the recruits table",
          "draft": "May 1 after the season"}
_WHEN = {"returning": "season_start", "conference_changes": "season_start", "all_teams": "season_start", "roster_fcs": "season_start",
         "talent": "talent", "recruit_teams": "signing", "recruits_juco": "signing", "draft": "draft", "games_fcs": "kickoff"}


def public(table: str) -> str:
    """The rule (a key of PUBLIC) for a table."""
    return "kickoff" if SPECS[table].game else _WHEN.get(table, "season_end")


MERGED = {"games_fcs_post": "games_fcs", "passing_plays_fcs": "passing_plays"}      # request table -> file it joins


def _load(endpoint: str, params: dict):
    p = cache_path(endpoint, params)
    return json.loads(gzip.decompress(p.read_bytes())) if p.exists() else None


def _name(*parts: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", "_".join(parts)).strip("_")


def flatten(row: dict, drop: tuple[str, ...] = (), prefix: str = "") -> dict:
    out = {}
    for k, v in row.items():
        if k in DROP_LEAVES or (not prefix and k in drop):
            continue
        name = _name(prefix, k) if prefix else _name(k)
        if isinstance(v, dict):
            out.update(flatten(v, (), name))
        elif isinstance(v, list):
            out[name] = ",".join(map(str, v)) if v and not isinstance(v[0], dict) else None
        else:
            out[name] = v
    return out


def _box_players(raw: list[dict]) -> list[dict]:
    rows = []
    for g in raw:
        for t in g.get("teams", []):
            for c in t.get("categories", []):
                for ty in c.get("types", []):
                    for a in ty.get("athletes", []):
                        rows.append({"gameId": g["id"], "team": t.get("team"), "conference": t.get("conference"),
                                     "homeAway": t.get("homeAway"), "athleteId": a.get("id"), "athlete": a.get("name"),
                                     "category": c.get("name"), "statType": ty.get("name"), "stat": a.get("stat")})
    return rows


def _box_teams(raw: list[dict]) -> list[dict]:
    return [{"gameId": g["id"], "teamId": t.get("teamId"), "team": t.get("team"), "conference": t.get("conference"),
             "homeAway": t.get("homeAway"), "points": t.get("points"), "category": s.get("category"), "stat": s.get("stat")}
            for g in raw for t in g.get("teams", []) for s in t.get("stats", [])]


def _rows(table: str, raw, spec: Spec) -> list[dict]:
    if table == "box_players":
        return _box_players(raw)
    if table == "box_teams":
        return _box_teams(raw)
    return [flatten(r, spec.drop) for r in raw]


def _is_id(col: str) -> bool:
    return col != "gameId" and (col == "id" or col.endswith(("Id", "_id")))


def _id_text(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)


def season_frame(table: str, season: int) -> pd.DataFrame | None:
    """One table's rows for a season as the source gave them (objects, not yet typed). None when nothing is cached."""
    spec = SPECS[table]
    parts, seen = [], False
    for req_table, ep, params, s in extra.requests():
        if s != season or MERGED.get(req_table, req_table) != table:
            continue
        raw = _load(ep, params)
        if raw is None:
            return None                                    # a response is missing: the table is not complete
        seen = True
        df = pd.DataFrame(_rows(table, raw, spec))
        if not len(df):
            continue
        for k in ("seasonType", "week"):                   # the request's own period, where the response does not say
            if k in params and k not in df.columns and req_table in extra.WEEK | extra.DETAIL_WEEK:
                df[k] = params[k]
        if table in ("passing_plays", "games_fcs"):
            df["classification" if table == "passing_plays" else "pulledAs"] = params.get("classification", "fbs")
        parts.append(df)
    if not seen:
        return None
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    df = df.rename(columns=spec.rename)
    if table == "draft":
        df["season"] = season
    if "season" not in df.columns:
        df["season"] = season
    if table == "games_fcs":
        df = df.drop(columns=["pulledAs"]).drop_duplicates("id")
    if table in ("box_players", "box_teams"):
        df["value"] = pd.to_numeric(df["stat"], errors="coerce")
        df["stat"] = df["stat"].map(lambda v: None if v is None else str(v))
    return df


def game_dates(season: int) -> pd.DataFrame:
    """Kickoff by game id for a season: the FBS games table and the FCS games responses."""
    g = pd.read_parquet(RAW / "cfb" / f"games_{season}.parquet", columns=["id", "seasonType", "week", "startDate", "homeTeam", "awayTeam"])
    f = season_frame("games_fcs", season)
    if f is not None and len(f):
        g = pd.concat([g, f[["id", "seasonType", "week", "startDate", "homeTeam", "awayTeam"]]], ignore_index=True)
    return g.drop_duplicates("id")


def with_dates(table: str, df: pd.DataFrame, season: int) -> pd.DataFrame:
    """Add `startDate`. A game in neither games table (lower divisions) takes the latest kickoff of its season type and
    week; a row with no week, the season's last kickoff."""
    g = game_dates(season)
    if table == "game_player_ppa":                         # no game id in the source: the team's game that week
        sides = pd.concat([g.rename(columns={"homeTeam": "team", "awayTeam": "opponent"}),
                           g.rename(columns={"awayTeam": "team", "homeTeam": "opponent"})], ignore_index=True)
        sides = sides.drop_duplicates(["seasonType", "week", "team", "opponent"])
        df = df.merge(sides[["seasonType", "week", "team", "opponent", "id", "startDate"]].rename(columns={"id": "gameId"}),
                      on=["seasonType", "week", "team", "opponent"], how="left")
    else:
        gid = "id" if table == "games_fcs" else "gameId"
        df = df.merge(g[["id", "startDate"]].rename(columns={"id": gid}), on=gid, how="left") if gid != "id" else df
    if df["startDate"].isna().any() and {"seasonType", "week"} <= set(df.columns):
        wk = g.groupby(["seasonType", "week"])["startDate"].max().rename("wkDate").reset_index()
        df = df.merge(wk, on=["seasonType", "week"], how="left")
        df["startDate"] = df["startDate"].fillna(df.pop("wkDate"))
    df["startDate"] = df["startDate"].fillna(g["startDate"].max())
    return df


def _typed(frames: dict[int, pd.DataFrame], spec: Spec) -> dict[int, pd.DataFrame]:
    """The same columns and one type a column in every season's frame."""
    cols: list[str] = []
    for df in frames.values():
        cols += [c for c in df.columns if c not in cols]
    allv = pd.concat([df.reindex(columns=cols) for df in frames.values()], ignore_index=True) if frames else pd.DataFrame(columns=cols)
    # A nested object that is missing for some rows leaves an always-empty column of its own name beside its fields.
    cols = [c for c in cols if not (allv[c].isna().all() and any(o.startswith(c + "_") for o in cols))]
    kinds = {}
    for c in cols:
        v = allv[c].dropna()
        if c in INT_COLS:
            kinds[c] = "int"
        elif _is_id(c):
            kinds[c] = "text"
        elif len(v) and v.map(lambda x: isinstance(x, bool)).all():
            kinds[c] = "bool"
        elif len(v) and v.map(lambda x: isinstance(x, int | float) and not isinstance(x, bool)).all():
            kinds[c] = "num"
        else:
            kinds[c] = "text"
    out = {}
    for s, df in frames.items():
        df = df.reindex(columns=cols)
        for c, k in kinds.items():
            if k == "int":
                df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
            elif k == "num":
                df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
            elif k == "bool":
                df[c] = df[c].astype("boolean")
            elif _is_id(c):
                df[c] = df[c].map(_id_text).astype("string")
            else:
                df[c] = df[c].map(lambda x: None if x is None or (isinstance(x, float) and pd.isna(x)) else str(x)).astype("string")
        key = [k for k in spec.key if k in df.columns]
        # The source repeats some rows (exact copies in the player-game values; a second, emptier row for a few
        # programs in the ratings): of the rows sharing a key, the most complete one is kept.
        df = df.iloc[df.isna().sum(axis=1).to_numpy().argsort(kind="stable")]
        out[s] = df.drop_duplicates(key).sort_values(key, kind="stable").reset_index(drop=True)
    return out


def build(tables: list[str] | None = None) -> dict[str, int]:
    OUT.mkdir(parents=True, exist_ok=True)
    n = {}
    for table, spec in SPECS.items():
        if tables and table not in tables:
            continue
        frames = {}
        for s in extra.seasons():
            if spec.first and s < spec.first:
                continue
            df = season_frame(table, s)
            if df is None:
                print(f"  {table}_{s}: not every response is cached; skipped")
                continue
            if not len(df):
                continue                                   # the source has nothing for this season: no file
            if spec.game:
                df = with_dates(table, df, s)
            frames[s] = df
        for s, df in _typed(frames, spec).items():
            df.to_parquet(OUT / f"{table}_{s}.parquet", index=False)
            n[table] = n.get(table, 0) + len(df)
        print(f"{table}: {len(frames)} seasons, {n.get(table, 0):,} rows", flush=True)
    return n


DUCK = {"int64": "BIGINT", "Int64": "BIGINT", "float64": "DOUBLE", "boolean": "BOOLEAN", "bool": "BOOLEAN", "string": "VARCHAR", "object": "VARCHAR"}


def write_contract() -> None:
    """The contract from the files as built. Run once when a table is added; afterwards the checks hold pulls to it."""
    import duckdb
    tables = {}
    for table, spec in SPECS.items():
        files = sorted(OUT.glob(f"{table}_[0-9][0-9][0-9][0-9].parquet"))
        if not files:
            continue
        cols = {r[0]: r[1] for r in duckdb.sql(f"describe select * from read_parquet('{files[-1].as_posix()}')").fetchall()}
        tables[table] = {"description": spec.description, "files": f"cfb/extra/{table}_{{season}}.parquet",
                         "key": list(spec.key), "min_rows": 1, "max_null": {k: 0 for k in spec.key}, "columns": cols}
    head = ("# Ingest contract for the CFB research tables (CFBM-D2): ingest/cfb/extra.py pulls them by hand for past seasons,\n"
            "# ingest/cfb/extra_tables.py builds them, `python -m ingest.cfb.extra --check` holds every file to this schema.\n"
            "# Written by `python -m ingest.cfb.extra_tables --write-contract` from the files as first built (Nov 30 2026);\n"
            "# a source change after that fails the check, and is accepted by regenerating this file in the same PR.\n")
    CONTRACT.write_text(head + yaml.safe_dump({"tables": tables}, sort_keys=False, width=1000), encoding="utf-8")
    print(f"wrote {CONTRACT.relative_to(ROOT)}: {len(tables)} tables")


if __name__ == "__main__":
    import sys
    if "--write-contract" in sys.argv:
        write_contract()
    else:
        build([a for a in sys.argv[1:] if not a.startswith("-")] or None)
