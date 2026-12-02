"""Append-only raw snapshots and as-of reads (A5a), on a local folder standing in for R2."""
import pandas as pd
import pytest

from ingest.common.asof import read_asof
from ingest.common.snapshots import LocalStore, SnapshotExists, Table, day_after, snapshot

T0 = pd.Timestamp("2026-05-01T12:00:00", tz="UTC")     # first snapshot
T1 = pd.Timestamp("2026-05-10T12:00:00", tz="UTC")     # second snapshot (a revision)


def games(rows):
    return pd.DataFrame(rows, columns=["game_pk", "pitch", "game_date", "speed"])


@pytest.fixture()
def setup(tmp_path):
    path = tmp_path / "raw.parquet"
    store = LocalStore(tmp_path / "bucket")
    t = Table("statcast_test", path, ("game_pk", "pitch"), day_after("game_date"))
    games([(1, 1, "2026-04-01", 94.0), (1, 2, "2026-04-01", 95.0), (2, 1, "2026-04-20", 88.0)]).to_parquet(path, index=False)
    s0 = snapshot(store, "baseball", t, T0)
    return store, t, path, s0


def test_first_snapshot_and_no_change(setup):
    store, t, path, s0 = setup
    assert s0["baseline"] and s0["inserts"] == 3 and len(s0["files"]) == 1
    s = snapshot(store, "baseball", t, T0 + pd.Timedelta(days=1))
    assert not s["files"] and (s["inserts"], s["updates"], s["deletes"]) == (0, 0, 0)
    assert len(store.get("snapshots/baseball/statcast_test/manifest.jsonl").decode().splitlines()) == 1


def test_revision_insert_delete_and_asof(setup):
    store, t, path, _ = setup
    # Source revises one pitch's speed, adds a game, and drops a pitch.
    games([(1, 1, "2026-04-01", 94.5), (2, 1, "2026-04-20", 88.0), (3, 1, "2026-05-08", 90.0)]).to_parquet(path, index=False)
    s1 = snapshot(store, "baseball", t, T1)
    assert (s1["inserts"], s1["updates"], s1["deletes"]) == (1, 1, 1)

    before, meta = read_asof(store, "baseball", "statcast_test", pd.Timestamp("2026-05-05"))
    assert meta["revision_safe"]
    assert before.set_index(["game_pk", "pitch"])["speed"].to_dict() == {(1, 1): 94.0, (1, 2): 95.0, (2, 1): 88.0}

    after, _ = read_asof(store, "baseball", "statcast_test", pd.Timestamp("2026-05-11"))
    assert after.set_index(["game_pk", "pitch"])["speed"].to_dict() == {(1, 1): 94.5, (2, 1): 88.0, (3, 1): 90.0}


def test_available_at_hides_games_not_yet_published(setup):
    store, *_ = setup
    df, _ = read_asof(store, "baseball", "statcast_test", pd.Timestamp("2026-05-01T13:00"))
    assert set(df["game_pk"]) == {1, 2}
    df, _ = read_asof(store, "baseball", "statcast_test", pd.Timestamp("2026-04-20T12:00"))   # game 2 is known on 4/21
    assert set(df["game_pk"]) == {1}


def test_history_before_the_first_snapshot_is_not_revision_safe(setup):
    store, *_ = setup
    df, meta = read_asof(store, "baseball", "statcast_test", pd.Timestamp("2026-04-15"))
    assert not meta["revision_safe"] and set(df["game_pk"]) == {1}


def test_snapshot_files_are_never_overwritten(setup):
    store, t, path, _ = setup
    games([(1, 1, "2026-04-01", 99.0), (1, 2, "2026-04-01", 95.0), (2, 1, "2026-04-20", 88.0)]).to_parquet(path, index=False)
    with pytest.raises(SnapshotExists):
        snapshot(store, "baseball", t, T0)       # same stamp as the first snapshot


def test_mass_change_is_refused(tmp_path):
    path, store = tmp_path / "r.parquet", LocalStore(tmp_path / "b")
    t = Table("big", path, ("game_pk", "pitch"))
    games([(g, 1, "2026-04-01", 90.0) for g in range(2000)]).to_parquet(path, index=False)
    snapshot(store, "baseball", t, T0)
    games([(g, 1, "2026-04-01", 91.0 if g < 600 else 90.0) for g in range(2000)]).to_parquet(path, index=False)
    with pytest.raises(RuntimeError, match="allow-mass-update"):
        snapshot(store, "baseball", t, T1)            # 600 of 2,000 rows (30%) at once
    assert snapshot(store, "baseball", t, T1, allow_mass_update=True)["updates"] == 600


def test_small_tables_may_change_wholesale(setup):
    store, t, path, _ = setup
    games([(1, 1, "2026-04-01", 1.0), (1, 2, "2026-04-01", 2.0), (2, 1, "2026-04-20", 3.0)]).to_parquet(path, index=False)
    assert snapshot(store, "baseball", t, T1)["updates"] == 3


def test_dropped_columns_are_not_versioned(tmp_path):
    path = tmp_path / "r.parquet"
    store = LocalStore(tmp_path / "b")
    t = Table("rosters", path, ("player_id",), drop=("snapshot_date",))
    pd.DataFrame({"player_id": [1, 2], "snapshot_date": "2026-11-11", "org": ["A", "B"]}).to_parquet(path, index=False)
    snapshot(store, "baseball", t, T0)
    pd.DataFrame({"player_id": [1, 2], "snapshot_date": "2026-11-18", "org": ["A", "B"]}).to_parquet(path, index=False)
    assert not snapshot(store, "baseball", t, T1)["files"]


def test_duplicate_keys_are_refused(tmp_path):
    path = tmp_path / "r.parquet"
    games([(1, 1, "2026-04-01", 94.0), (1, 1, "2026-04-01", 95.0)]).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        snapshot(LocalStore(tmp_path / "b"), "baseball", Table("x", path, ("game_pk", "pitch")), T0)


def test_head_coach_is_public_when_hired():
    """SC-3a: a season's head coach becomes available at his hire date, not before Dec 1 of the year before (a coach who
    stays); a mid-season hire only from his hire date; without a hire date, at the season's first game."""
    from ingest.snapshot import _coach_available
    d = pd.DataFrame({"season": [2024, 2024, 2024, 2024],
                      "hire_date": ["2023-12-03T00:00:00.000Z", "2015-01-01T00:00:00.000Z", None, "2024-10-10T00:00:00.000Z"]})
    got = _coach_available(d, pd.Timestamp("2026-01-01", tz="UTC")).tolist()
    assert got == [pd.Timestamp("2023-12-03"), pd.Timestamp("2023-12-01"), pd.Timestamp("2024-09-01"), pd.Timestamp("2024-10-10")]


def test_grow_only_tables_keep_rows_a_pull_did_not_need(tmp_path):
    """Batter heights (PQ-WINDOW): a machine without the history seasons looks up fewer batters. That is not a
    deletion, and when the full file is snapshotted again nothing is re-inserted."""
    path, store = tmp_path / "h.parquet", LocalStore(tmp_path / "b")
    t = Table("heights", path, ("batter",), grow_only=True)
    full = pd.DataFrame({"batter": [1, 2, 3, 4], "height_in": [70, 72, 74, 76]})
    full.to_parquet(path, index=False)
    snapshot(store, "baseball", t, T0)
    full.iloc[:2].to_parquet(path, index=False)                       # a pull that only needed two of them
    s1 = snapshot(store, "baseball", t, T1)
    assert (s1["inserts"], s1["updates"], s1["deletes"]) == (0, 0, 0) and not s1["files"]
    full.assign(height_in=[70, 72, 74, 77]).to_parquet(path, index=False)   # the full file again, one value revised
    s2 = snapshot(store, "baseball", t, T1 + pd.Timedelta(days=1))
    assert (s2["inserts"], s2["updates"], s2["deletes"]) == (0, 1, 0)
    df, _ = read_asof(store, "baseball", "heights", T1 + pd.Timedelta(days=2))
    assert sorted(df["batter"]) == [1, 2, 3, 4]


def test_history_season_is_restored_from_snapshots_in_pull_order(tmp_path, monkeypatch):
    """PQ-TEST-2: a machine that never pulled a history season gets the file the pull would have written."""
    from ingest.baseball import history
    from ingest.baseball.pull import ORDER
    from sparvi.config import baseball

    season = baseball().history_seasons[-1]
    rows = pd.DataFrame({"game_date": ["2023-04-02", "2023-04-01", "2023-04-01", "2023-04-01"], "game_pk": [9, 5, 5, 3],
                         "at_bat_number": [1, 2, 1, 1], "pitch_number": [1, 1, 2, 1], "release_speed": [90.0, 91.0, 92.0, 93.0]})
    src = tmp_path / "src.parquet"
    rows.to_parquet(src, index=False)
    store = LocalStore(tmp_path / "bucket")
    snapshot(store, "baseball", Table(f"statcast_mlb_{season}", src, ("game_pk", "at_bat_number", "pitch_number"),
                                      day_after("game_date")), T0)
    raw = tmp_path / "raw"
    assert history.restore([season], store=store, raw=raw) == 0
    got = pd.read_parquet(raw / f"statcast_mlb_{season}.parquet")
    pd.testing.assert_frame_equal(got, rows.sort_values(ORDER, kind="stable").reset_index(drop=True))
    # A season already on the machine is left alone (no store needed); a season the site shows is refused.
    assert history.restore([season], store=None, raw=raw) == 0
    assert history.restore([baseball().season], store=store, raw=raw) == 2


def test_season_to_date_tables_are_not_refused(tmp_path):
    """SNAP-GUARD: a season-to-date table changes in most rows after every round of games. The guard refused three
    college football player tables every week from Nov 14 to Nov 20 2026, so nothing was recorded for them."""
    path, store = tmp_path / "r.parquet", LocalStore(tmp_path / "b")
    t = Table("usage", path, ("game_pk", "pitch"), restated=True)
    games([(g, 1, "2026-04-01", 90.0) for g in range(2000)]).to_parquet(path, index=False)
    snapshot(store, "cfb", t, T0)
    games([(g, 1, "2026-04-01", 91.0 if g < 1200 else 90.0) for g in range(2000)]).to_parquet(path, index=False)
    assert snapshot(store, "cfb", t, T1)["updates"] == 1200
    from ingest.snapshot import cfb_player_tables
    kinds = {t.name.rsplit("_", 1)[0]: t.restated for t in cfb_player_tables()}
    assert all(kinds[k] for k in ("players_stats", "players_usage", "players_ppa", "players_wepa"))
    assert not kinds["players_roster"], "tables that should hold still keep the guard"


def test_a_recruiting_class_keeps_the_guard_once_it_is_final():
    """SNAP-RECRUITS: the source re-ranks a class that is still being recruited in one sweep (the 2027 class on Dec 2
    2026: 2,370 of 2,942 rows), which had it refused. Only a class still being pulled is exempt."""
    from ingest.cfb.players import recruits_done, seasons
    from ingest.snapshot import cfb_player_tables
    restated = {t.name: t.restated for t in cfb_player_tables() if t.name.startswith("players_recruits_")}
    assert restated == {f"players_recruits_{s}": not recruits_done(s) for s in seasons()["recruits"]}
    assert not all(restated.values()) and any(restated.values()), "finished classes keep the guard; the coming class does not"


def test_games_not_yet_played_are_left_out_of_the_guard(tmp_path):
    """SNAP-SCHED: a schedule's coming games are rewritten by the source every day (their pre-game Elo follows each
    team's current Elo), which had the basketball games table refused on every run from Nov 28 2026. They are recorded
    but not counted; a mass change among the games already played is still refused."""
    from ingest.snapshot import _not_played, cbb_tables
    path, store = tmp_path / "r.parquet", LocalStore(tmp_path / "b")
    t = Table("cbb_games", path, ("id",), unsettled=_not_played)

    def sched(elo_coming, elo_final, played=1000):
        return pd.DataFrame({"id": range(4000), "status": ["final"] * played + ["scheduled"] * (4000 - played),
                             "elo": [elo_final] * played + [elo_coming] * (4000 - played)})
    sched(1500.0, 1500.0).to_parquet(path, index=False)
    snapshot(store, "cbb", t, T0)
    sched(1510.0, 1500.0).to_parquet(path, index=False)                 # all 3,000 coming games move: recorded
    s = snapshot(store, "cbb", t, T1)
    assert s["updates"] == 3000 and len(read_asof(store, "cbb", "cbb_games", T1)[0].query("elo == 1510")) == 3000
    sched(1520.0, 1490.0).to_parquet(path, index=False)                 # and so do the 1,000 games already played
    with pytest.raises(RuntimeError, match="1,000 of 1,000 rows changed at once"):
        snapshot(store, "cbb", t, T1 + pd.Timedelta(days=1))
    sched(1520.0, 1500.0, played=1150).to_parquet(path, index=False)    # a day's games finishing is under the floor
    assert snapshot(store, "cbb", t, T1 + pd.Timedelta(days=2))["updates"] == 3000
    from sparvi.config import cbb
    assert [x.name for x in cbb_tables() if x.unsettled is not None] == [f"cbb_games_{cbb().season}"],         "only the current season's games table has rows that are expected to move"


def test_a_dropped_column_is_named_when_every_row_changes(tmp_path):
    """SNAP-GUARD: the pull stopped keeping a column, every row hashed differently, and the refusal read like 888
    revisions (games_2026, Nov 15-20 2026). The message now says which columns changed."""
    path, store = tmp_path / "r.parquet", LocalStore(tmp_path / "b")
    t = Table("games", path, ("game_pk", "pitch"))
    g = games([(g, 1, "2026-04-01", 90.0) for g in range(2000)])
    g.assign(notes="x").to_parquet(path, index=False)
    snapshot(store, "cfb", t, T0)
    g.to_parquet(path, index=False)
    with pytest.raises(RuntimeError, match=r"dropped: notes; added: none.*--only games"):
        snapshot(store, "cfb", t, T1)
    assert snapshot(store, "cfb", t, T1, allow_mass_update=True)["updates"] == 2000


def test_an_override_names_its_tables(monkeypatch, capsys):
    """--allow-mass-update turns the guard off for everything it touches, so it must be told which tables."""
    import sys

    import ingest.snapshot as cli
    monkeypatch.setattr(cli, "store_from_env", lambda: object())
    monkeypatch.setattr(sys, "argv", ["snapshot", "cfb", "--allow-mass-update"])
    assert cli.main() == 2 and "--only" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["snapshot", "cfb", "--allow-mass-update", "--only", "no_such_table"])
    assert cli.main() == 2 and "no_such_table" in capsys.readouterr().out
