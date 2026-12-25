"""The rest of the field in "Is Jacksonville the best team in football?" (REV-22).

The article's resampling (analysis.py, step 2) recorded two numbers: how often Jacksonville came out first and how
often it led San Francisco. This script reruns the same 2,000 resamples and keeps what they say about every team:
its chance of first, its chance of the top three, the range of its rank and of its net EPA per play, and the range
of the gap between Jacksonville and San Francisco.

The article is frozen at its week, so this reads the plays as they stood when it was written, not today's: the
private snapshot of the season's plays as of AS_OF (`ingest/common/asof.py`), built into a temporary database by
the football dbt project. The resampling reads unadjusted game totals, so no ratings version enters it. Before
anything is written the run must give the article's two published numbers exactly (`results.json`); a run that
doesn't is refused.

Run once by hand with the snapshot credentials (never by a build): `python -m nfl.jacksonville.field`.
Writes output/field.json: team aggregates only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from nfl.jacksonville.analysis import BOOT, PUB_SEASON, PUB_WEEK, RIVAL, SEED, TEAM
from sparvi.config import ROOT, cfb

AS_OF = "2026-11-13T23:59:00"        # the day the article was written; the snapshot taken that day is the first
OUT = Path(__file__).parent / "output"
LO, HI = 0.05, 0.95                  # the 90% ranges


def team_games(games: pd.DataFrame) -> pd.DataFrame:
    """int_nfl_team_games rows (team x game x side) -> one row a team and game, as analysis.py shapes them."""
    g = games.pivot_table(index=["season", "week", "game_id", "team"], columns="side", values=["plays", "epa_sum"]).reset_index()
    g.columns = ["season", "week", "game_id", "team", "def_epa", "off_epa", "def_plays", "off_plays"]
    return g


def resample(g: pd.DataFrame, boot: int = BOOT, seed: int = SEED) -> pd.DataFrame:
    """Net EPA per play of every team in every resample (resamples x teams). The draws are analysis.py's
    `bootstrap_ranks`, in its order: the same generator, teams in sorted order within each resample."""
    rng = np.random.default_rng(seed)
    by_team = {t: x.reset_index(drop=True) for t, x in g.groupby("team")}
    nets = np.empty((boot, len(by_team)))
    for i in range(boot):
        for j, x in enumerate(by_team.values()):
            s = x.iloc[rng.integers(0, len(x), len(x))]
            nets[i, j] = s["off_epa"].sum() / s["off_plays"].sum() - s["def_epa"].sum() / s["def_plays"].sum()
    return pd.DataFrame(nets, columns=list(by_team))


def summarize(g: pd.DataFrame, nets: pd.DataFrame, team: str = TEAM, rival: str = RIVAL) -> dict:
    """What the resamples say about each team, and about the pair the article is about."""
    first = nets.idxmax(axis=1)
    rank = nets.rank(axis=1, ascending=False, method="min")
    tot = g.groupby("team")[["off_epa", "off_plays", "def_epa", "def_plays"]].sum()
    net = tot["off_epa"] / tot["off_plays"] - tot["def_epa"] / tot["def_plays"]
    n_games = g.groupby("team").size()
    teams = [{
        "team": t, "games": int(n_games[t]), "net": float(net[t]),
        "net_lo": float(nets[t].quantile(LO)), "net_hi": float(nets[t].quantile(HI)),
        "p_first": float((first == t).mean()), "p_top3": float((rank[t] <= 3).mean()),
        # Ranks that occurred (the nearest one at each end), not a value between two ranks.
        "rank_lo": int(np.quantile(rank[t], LO, method="inverted_cdf")), "rank_hi": int(np.quantile(rank[t], HI, method="inverted_cdf")),
    } for t in nets.columns]
    teams.sort(key=lambda r: (-r["p_first"], -r["net"], r["team"]))
    gap = nets[team] - nets[rival]
    return {
        "samples": int(len(nets)),
        "p_first": float((first == team).mean()), "p_ahead_of_rival": float((nets[team] > nets[rival]).mean()),
        "p_pair_first": float(first.isin([team, rival]).mean()),
        "gap": float(net[team] - net[rival]), "gap_lo": float(gap.quantile(LO)), "gap_hi": float(gap.quantile(HI)),
        "teams": teams,
    }


def plays_as_written(store) -> tuple[pd.DataFrame, dict]:
    """The season's plays as the snapshots held them on the article's day."""
    from ingest.common.asof import read_asof
    return read_asof(store, "nfl", f"pbp_{PUB_SEASON}", pd.Timestamp(AS_OF))


def games_from(plays: pd.DataFrame, work: Path) -> pd.DataFrame:
    """The football dbt project's team-game totals for these plays, in a database of their own."""
    raw = work / "raw"
    (raw / "nfl").mkdir(parents=True)
    plays.to_parquet(raw / "nfl" / f"pbp_{PUB_SEASON}.parquet", index=False)
    db = work / "football.duckdb"
    c = cfb()
    env = {**os.environ, "SPARVI_RAW_DIR": raw.as_posix(), "FOOTBALL_DB_PATH": db.as_posix(), "DBT_PROFILES_DIR": "."}
    dbt_vars = json.dumps({"nfl_season": PUB_SEASON, "nfl_first_season": PUB_SEASON, "cfb_season": c.season, "cfb_first_season": c.first_season})
    subprocess.run([sys.executable, "-m", "dbt.cli.main", "run", "--select", "stg_nfl_plays", "int_nfl_weeks", "int_nfl_team_games",
                    "--vars", dbt_vars], cwd=ROOT / "football" / "dbt", env=env, check=True)
    con = duckdb.connect(str(db), read_only=True)
    try:
        return con.sql(f"""select season, week, game_id, team, side, plays, epa_sum from int_nfl_team_games
                           where gt = 'no_gt' and season = {PUB_SEASON} and week <= {PUB_WEEK}
                           order by game_id, team, side""").df()
    finally:
        con.close()


def main() -> None:
    from ingest.common.snapshots import store_from_env
    store = store_from_env()
    if store is None:
        raise SystemExit("The snapshot store is not configured (R2_* in the environment or .env): nothing written.")
    published = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    plays, meta = plays_as_written(store)
    was = published["provenance"]["data"][f"pbp_{PUB_SEASON}.parquet"]
    if len(plays) != was["rows"] or str(plays["game_date"].max())[:10] != was["last_game"]:
        raise SystemExit(f"The snapshot as of {AS_OF} is not the file the article read ({len(plays):,} rows against {was['rows']:,}).")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        g = team_games(games_from(plays, Path(d)))
    res = summarize(g, resample(g))
    pb = published["bootstrap"]
    if (res["p_first"], res["p_ahead_of_rival"], res["samples"]) != (pb["p_first"], pb["p_ahead_of_rival"], pb["samples"]):
        raise SystemExit(f"The resampling does not give the article's numbers ({res['p_first']}, {res['p_ahead_of_rival']} against "
                         f"{pb['p_first']}, {pb['p_ahead_of_rival']}): nothing written.")
    by_week = g.groupby("week")["game_id"].nunique()
    out = {"season": PUB_SEASON, "week": PUB_WEEK, "team": TEAM, "rival": RIVAL, "seed": SEED,
           "as_of": meta["as_of"], "first_snapshot": meta["first_snapshot"], "rows": int(len(plays)),
           "last_game": was["last_game"],
           # The article's week had begun, not ended: how many of its games were in the data.
           "week_games": int(by_week.get(PUB_WEEK, 0)), "weeks_complete": int(by_week.index[by_week.index < PUB_WEEK].max()),
           "range": [LO, HI], **res}
    (OUT / "field.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "teams"}, indent=2))
    for r in out["teams"][:10]:
        print(r)


if __name__ == "__main__":
    main()
