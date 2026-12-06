"""CFBM-1a: the research loader's seal and strict dates, and the feature store's invariance to later data.
A small made-up league (no CFBD data): four teams, two finished seasons and one later season that no feature may see."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest.asof import Loader
from cfb.research import store
from cfb.research.loader import SEAL, NotAResearchTable, ResearchLoader, VaultSealed
from ingest import snapshot as S
from ingest.common.snapshots import Table
from sparvi.config import ROOT

TEAMS = {"Alpha": "SEC", "Bravo": "SEC", "Charlie": "Sun Belt", "Delta": "Sun Belt"}
POS = ["QB", "RB", "WR", "WR", "TE", "LB"]


def _season(d: Path, s: int, rng: np.random.Generator) -> dict[str, Table]:
    teams = list(TEAMS)
    ros = pd.DataFrame([{"season": s, "id": f"{i}{j}", "team": t, "position": POS[j], "firstName": "a", "lastName": "b",
                         "height": 70.0 + j, "weight": 200.0, "recruitIds": None}
                        for i, t in enumerate(teams, 1) for j in range(len(POS))])
    games, plays, who, box = [], [], [], []
    gid = s * 100
    played = dict.fromkeys(teams, 0)
    pairs = [(a, b) for a in teams for b in teams if a < b]
    for w, (home, away) in enumerate(pairs + pairs, 1):
        gid += 1
        start = pd.Timestamp(s, 9, 1) + pd.Timedelta(days=7 * w)
        games.append({"id": gid, "season": s, "week": w, "seasonType": "regular", "startDate": start.strftime("%Y-%m-%dT17:00:00.000Z"),
                      "completed": True, "neutralSite": False, "conferenceGame": TEAMS[home] == TEAMS[away],
                      "homeTeam": home, "homeConference": TEAMS[home], "homeClassification": "fbs", "homePoints": 21.0,
                      "awayTeam": away, "awayConference": TEAMS[away], "awayClassification": "fbs", "awayPoints": 14.0})
        for off, de in ((home, away), (away, home)):
            ids = ros.loc[ros["team"] == off, "id"].tolist()
            played[off] += 1
            for k in range(30):
                pid = f"{gid}{off[0]}{k}"
                is_pass = k % 2 == 0
                plays.append({"season": s, "week": w, "seasonType": "regular", "id": pid, "gameId": gid, "offense": off, "defense": de,
                              "offenseScore": 7.0, "defenseScore": 7.0, "period": 1 + k % 4, "down": 1.0 + k % 3, "distance": 10.0,
                              "yardline": 40.0, "yardsToGoal": 60.0 - k, "yardsGained": float(rng.integers(-2, 15)),
                              "playType": "Pass Reception" if is_pass else "Rush", "ppa": float(rng.normal(0.1, 1.0))})
                if is_pass:
                    who += [{"play_id": pid, "role": "passer", "player_id": ids[0], "game_id": gid},
                            {"play_id": pid, "role": "target", "player_id": ids[2 + k % 3], "game_id": gid}]
                else:
                    who.append({"play_id": pid, "role": "rusher", "player_id": ids[1 if k % 4 else 0], "game_id": gid})
            for j, a in enumerate(ids):
                if j == 5 and played[off] % 2:            # the linebacker misses every other game of his team's
                    continue
                cat, typ = (("defensive", "TOT") if j == 5 else ("passing", "YDS") if j == 0 else ("rushing", "YDS") if j == 1 else ("receiving", "YDS"))
                v = float(rng.integers(0, 90))
                box.append({"gameId": gid, "team": off, "athleteId": a, "category": cat, "statType": typ, "stat": str(int(v)), "value": v,
                            "seasonType": "regular", "week": w, "season": s, "startDate": games[-1]["startDate"]})
            box.append({"gameId": gid, "team": off, "athleteId": ids[0], "category": "passing", "statType": "C/ATT", "stat": "12/20",
                        "value": np.nan, "seasonType": "regular", "week": w, "season": s, "startDate": games[-1]["startDate"]})
    files = {"games": pd.DataFrame(games), "plays": pd.DataFrame(plays), "play_players": pd.DataFrame(who), "players_roster": ros,
             "extra_box_players": pd.DataFrame(box), "teams": pd.DataFrame({"school": teams, "conference": list(TEAMS.values())})}
    paths = {k: d / f"{k}_{s}.parquet" for k in files}
    for k, df in files.items():
        df.to_parquet(paths[k], index=False)
    return {f"games_{s}": Table(f"games_{s}", paths["games"], ("id",), S._game_available),
            f"plays_{s}": Table(f"plays_{s}", paths["plays"], ("id",), S._plays_available(paths["games"])),
            f"play_players_{s}": Table(f"play_players_{s}", paths["play_players"], ("play_id", "role"),
                                       S._play_players_available(paths["games"], paths["plays"])),
            f"players_roster_{s}": Table(f"players_roster_{s}", paths["players_roster"], ("id", "team"), S._by(pd.Timestamp(s, 9, 1))),
            f"extra_box_players_{s}": Table(f"extra_box_players_{s}", paths["extra_box_players"], ("gameId", "athleteId"), S._kickoff_next_day),
            f"teams_{s}": Table(f"teams_{s}", paths["teams"], ("school",))}


def _league(d: Path, seasons, seed: int = 0) -> dict[str, tuple[str, Table]]:
    rng = np.random.default_rng(seed)
    out = {}
    for s in seasons:
        out.update({k: ("cfb", t) for k, t in _season(d, s, rng).items()})
    return out


def _ctx(tables, poison=None) -> store.Ctx:
    L = ResearchLoader(poison=poison)
    L.tables = tables
    return store.Ctx(loader=L, cache_dir=None)


@pytest.fixture
def first_2022(monkeypatch):
    monkeypatch.setattr(store, "first_season", lambda: 2022)


# ---- the loader ------------------------------------------------------------------------------------------------------
def test_nothing_is_read_after_the_seal():
    L = ResearchLoader()
    for name in ("plays_2026", "players_stats_2025", "teams_2026"):
        with pytest.raises(VaultSealed):
            L.load(name, SEAL + pd.Timedelta(days=1))
    with pytest.raises(VaultSealed):
        L.load("plays_2014", "2027-02-01")


def test_lines_and_announcements_are_never_served():
    L = ResearchLoader()
    for name in ("lines_2024", "players_announced_2027"):
        with pytest.raises(NotAResearchTable):
            L.load(name, "2025-02-01")


def test_a_season_still_in_progress_is_not_served_as_it_stands_today(tmp_path):
    """The standard loader calls a current-season table 'public when first seen'; read on the seal date that would be
    the vault season's numbers as they are now. The research loader goes by the rule date alone."""
    f = tmp_path / "stats.parquet"
    pd.DataFrame({"playerId": ["1", "2"], "stat": [900.0, 20.0]}).to_parquet(f)
    t = Table("players_stats_2026", f, ("playerId",), S._by(pd.Timestamp(2027, 1, 31)))
    plain, strict = Loader(), ResearchLoader()
    plain.tables = strict.tables = {"players_stats_2026": ("cfb", t)}
    assert len(plain.load("players_stats_2026", SEAL)) == 2
    assert len(strict.load("players_stats_2026", SEAL)) == 0


def test_rows_without_a_date_are_never_served(tmp_path):
    f = tmp_path / "games.parquet"
    pd.DataFrame({"id": [1, 2], "startDate": ["2025-09-06T17:00:00.000Z", "2025-09-13T17:00:00.000Z"], "completed": [True, False]}).to_parquet(f)
    L = ResearchLoader()
    L.tables = {"games_2025": ("cfb", Table("games_2025", f, ("id",), S._game_available))}
    assert L.load("games_2025", "2026-02-01")["id"].tolist() == [1]           # the unplayed game has no result date


def test_undated_tables_follow_a_written_rule_or_are_refused(tmp_path):
    f = tmp_path / "t.parquet"
    pd.DataFrame({"school": ["A"]}).to_parquet(f)
    L = ResearchLoader()
    L.tables = {n: ("cfb", Table(n, f, ("school",))) for n in ("teams_2025", "rankings_2025", "coordinators")}
    assert len(L.load("teams_2025", "2025-01-01")) == 1 and len(L.load("teams_2025", "2024-12-31")) == 0
    assert len(L.load("rankings_2025", "2026-02-01")) == 1 and len(L.load("rankings_2025", "2026-01-31")) == 0
    with pytest.raises(NotAResearchTable):
        L.load("coordinators", "2025-01-01")


# ---- the store -------------------------------------------------------------------------------------------------------
def test_features_do_not_change_when_later_data_does(tmp_path, first_2022):
    """Build the features for 2024 from seasons 2022 and 2023; then rewrite everything dated after the decision date
    (a different 2024 season, and every later row scrambled inside the loader). Every feature must be identical."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    clean = _league(a, (2022, 2023), seed=0)
    _league(b, (2022, 2023), seed=0)
    later = {**_league(b, (2022, 2023), seed=0), **_league(b, (2024,), seed=99)}

    def scramble(df, avail, as_of):
        df = df.copy()
        late = (avail > as_of).to_numpy()
        for c in df.select_dtypes("number").columns:
            df[c] = df[c].astype("float64")
            df.loc[late, c] = -9999.0
        return df

    x = store.build(2024, _ctx(clean))
    y = store.build(2024, _ctx(later, poison=scramble))
    assert x.shape[1] > 500
    pd.testing.assert_frame_equal(x, y)


def test_a_block_reads_nothing_dated_after_its_season(tmp_path, first_2022):
    ctx = _ctx(_league(tmp_path, (2022, 2023)))
    store.load_groups()
    for b in store.BLOCKS:
        store.season_block(ctx, b, 2022)
    assert max(s.as_of for s in ctx.loader.served) == store.block_date(2022)
    assert max(s.max_available_at for s in ctx.loader.served if s.max_available_at is not None) <= store.block_date(2022)


def test_blocks_add_up(tmp_path, first_2022):
    ctx = _ctx(_league(tmp_path, (2022, 2023)))
    store.load_groups()
    box, games, role = (store.season_block(ctx, b, 2023) for b in ("box", "games", "role"))
    raw = pd.read_parquet(tmp_path / "extra_box_players_2023.parquet")
    want = raw[(raw["category"] == "receiving") & (raw["statType"] == "YDS")].groupby("athleteId")["value"].sum()
    got = box.loc[want.index, "box_receiving_yds"]
    assert np.allclose(got.to_numpy(), want.to_numpy())
    assert (box.loc[box["box_passing_att"] > 0, "box_passing_cmp"] / box.loc[box["box_passing_att"] > 0, "box_passing_att"]).round(2).eq(0.6).all()
    lb = games.loc[[i for i in games.index if i.endswith("5")]]              # the linebacker: every other game
    assert (lb["games_played"] == 3).all() and (lb["games_missed"] == 3).all() and (lb["games_longest_gap"] == 1).all()
    assert (lb["games_team_games"] == 6).all() and (lb["games_missed_at_end"] == 0).all()
    assert (games["games_played"] <= games["games_team_games"]).all()
    assert (games["games_box_coverage"] == 1.0).all() and (games["games_team_schedule"] == 6).all()
    assert role["role_dropback_season_share"].dropna().eq(1.0).all()          # one passer a team
    team = {i: i[0] for i in role.index}
    assert role["role_target_season_share"].groupby(team).sum().round(6).eq(1.0).all()


def test_games_are_counted_against_the_games_that_have_a_box_score(tmp_path, first_2022):
    """A team whose box scores cover two of its six games: its players are not shown as missing the other four."""
    tables = _league(tmp_path, (2022, 2023))
    f = tmp_path / "extra_box_players_2023.parquet"
    box = pd.read_parquet(f)
    keep = sorted(box.loc[box["team"] == "Delta", "gameId"].unique())[:2]
    box[(box["team"] != "Delta") | box["gameId"].isin(keep)].to_parquet(f, index=False)
    store.load_groups()
    games = store.season_block(_ctx(tables), "games", 2023)
    qb = games.loc["40"]                                           # Delta's quarterback
    assert qb["games_played"] == 2 and qb["games_team_games"] == 2 and qb["games_team_schedule"] == 6
    assert qb["games_missed"] == 0 and round(qb["games_box_coverage"], 4) == round(2 / 6, 4)


def test_units_are_defined_by_what_was_public(tmp_path, first_2022):
    u = store.units(_ctx(_league(tmp_path, (2022, 2023, 2024))), 2024)
    assert len(u) == 24 and set(u["last_season"]) == {2023}
    assert u["group"].value_counts().to_dict() == {"WR": 8, "QB": 4, "RB": 4, "TE": 4, "LB": 4}


def test_feature_code_reads_only_through_the_loader():
    """No direct file read in a feature group: the loader is the only door (and the seal is on it)."""
    for f in (ROOT / "cfb" / "research" / "groups").glob("*.py"):
        assert not re.search(r"read_parquet|read_csv|open\(|RAW\b", f.read_text(encoding="utf-8")), f.name


def test_the_invariance_test_can_fail(tmp_path, first_2022, monkeypatch):
    """A leak on purpose: read each season's block a year late, so the block for 2023 is built as of February 2025 and
    the target season's own games fall inside its window. Later data must then change the features, or the test above
    proves nothing."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    clean = _league(a, (2022, 2023), seed=0)
    later = {**_league(b, (2022, 2023), seed=0), **_league(b, (2024,), seed=99)}
    # The leak: a 2024 game filed under the 2023 season's tables (as a late addition to that file would be).
    plays = pd.read_parquet(b / "plays_2023.parquet")
    games = pd.read_parquet(b / "games_2023.parquet")
    g = games.iloc[[0]].assign(id=999999, startDate="2024-10-05T17:00:00.000Z", week=13)
    p = plays[plays["gameId"] == games["id"].iloc[0]].assign(gameId=999999, week=13, ppa=5.0)
    p["id"] = "x" + p["id"]
    who = pd.read_parquet(b / "play_players_2023.parquet")
    w = who[who["game_id"] == games["id"].iloc[0]].assign(game_id=999999)
    w["play_id"] = "x" + w["play_id"]
    pd.concat([games, g]).to_parquet(b / "games_2023.parquet", index=False)
    pd.concat([plays, p]).to_parquet(b / "plays_2023.parquet", index=False)
    pd.concat([who, w]).to_parquet(b / "play_players_2023.parquet", index=False)
    honest = store.build(2024, _ctx(later))
    pd.testing.assert_frame_equal(store.build(2024, _ctx(clean)), honest)      # dated October 2024: not served in February
    monkeypatch.setattr(store, "block_date", lambda s: pd.Timestamp(s + 2, 2, 1))
    leaky = store.build(2024, _ctx(later))
    assert not leaky.equals(honest)


def test_the_catalog_holds_names_and_shares_only(tmp_path, first_2022):
    from cfb.research import features_build as FB
    x = store.build(2024, _ctx(_league(tmp_path, (2022, 2023))))
    d = FB.describe(x, 2024)
    assert d["rows"] == 24 and d["skill_rows"] == 20 and d["features"] == x.shape[1] - 4
    assert {r["block"] for r in d["by_block"] if r["group"] == "own"} == {"prof", "box", "games", "role", "vol", "split"}
    assert {n.split("_")[0] for n in d["names"]} == {"own", "who", "ctx", "home", "nov"}   # none of the source's tables, no portal
    assert set(d) == {"rows", "features", "skill_rows", "positions", "empty_features", "by_block", "names"}     # nothing by player
    assert set(d["by_block"][0]) == {"group", "block", "suffix", "n", "filled", "filled_skill"}


def test_forgetting_season_inputs_changes_no_feature(tmp_path, first_2022):
    tables = _league(tmp_path, (2022, 2023))
    ctx = _ctx(tables)
    x = store.build(2024, ctx)
    held = set(ctx._memo)
    assert ctx.release(before=2024, over=0) > 0
    gone = held - set(ctx._memo)
    assert ("box", 2023) in gone and ("box", 2022) in gone
    assert not any(k[0] == "block" for k in gone)                        # blocks stay: they are what the inputs were for
    assert ctx.release(before=2024) == 0 and store.Ctx().release(before=2024) == 0
    pd.testing.assert_frame_equal(store.build(2024, ctx), x)
    pd.testing.assert_frame_equal(store.build(2024, _ctx(tables)), x)


def test_every_situation_has_its_split_columns(tmp_path, first_2022):
    """A situation whose label does not match the data would leave no column and no error (the Group of Five split
    did, until a test for the next group caught the label)."""
    ctx = _ctx(_league(tmp_path, (2022, 2023)))
    store.load_groups()
    sp = store.season_block(ctx, "split", 2023)
    for situation in ("home", "away", "conf", "nonconf", "vs_power", "vs_g5", "vs_strong_def", "vs_weak_def", "q4", "third_down", "season_half2"):
        assert f"split_carry_{situation}_epa" in sp.columns, situation


def test_a_block_is_rebuilt_when_the_code_it_runs_changes_and_only_then(monkeypatch):
    import cfb.research.groups.own as O
    store.load_groups()
    role, box, vol = (store.BLOCKS[b].version for b in ("role", "box", "vol"))
    assert role == store._code_version(O.role) and len({role, box, vol}) == 3
    monkeypatch.setattr(O, "STARTER", {**O.STARTER, "carry": (0.4, 0.2)})          # a constant the role block reads
    assert store._code_version(O.role) != role and store._code_version(O.box) == box
    monkeypatch.undo()
    monkeypatch.setattr(O, "MIN_GAME_OPPS", 6)                                     # read by the volatility block alone
    assert store.BLOCKS["role"].version == role and store.BLOCKS["vol"].version != vol
