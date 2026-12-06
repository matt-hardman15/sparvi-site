"""CFBM-D1/D2: the research tables' builders and their snapshot dates, on made-up rows (no CFBD data, no calls)."""
from __future__ import annotations

import pandas as pd
import pytest

from ingest.cfb import extra, probe
from ingest.cfb import extra_tables as T


def test_flatten_names_nested_fields_and_drops_what_is_not_data():
    row = {"team": "A", "offense": {"passingPlays": {"ppa": 0.2}, "plays": 60}, "locations": {"deep left": {"attempts": 3}},
           "logos": ["x"], "lineScores": [7, 3], "teams": [{"a": 1}], "draftFollowingSeason": {"totalPicks": 4}}
    f = T.flatten(row, drop=("draftFollowingSeason",))
    assert f == {"team": "A", "offense_passingPlays_ppa": 0.2, "offense_plays": 60, "locations_deep_left_attempts": 3,
                 "lineScores": "7,3", "teams": None}


def test_box_scores_become_one_row_per_player_and_statistic():
    raw = [{"id": 9, "teams": [{"team": "A", "conference": "X", "homeAway": "home", "points": 21, "categories": [
        {"name": "receiving", "types": [{"name": "YDS", "athletes": [{"id": "11", "name": "p", "stat": "88"}]},
                                        {"name": "REC", "athletes": [{"id": "11", "name": "p", "stat": "6"}]}]},
        {"name": "passing", "types": [{"name": "C/ATT", "athletes": [{"id": "12", "name": "q", "stat": "20/31"}]}]}]}]}]
    rows = T._box_players(raw)
    assert len(rows) == 3
    assert {(r["athleteId"], r["category"], r["statType"], r["stat"]) for r in rows} == {
        ("11", "receiving", "YDS", "88"), ("11", "receiving", "REC", "6"), ("12", "passing", "C/ATT", "20/31")}


def test_every_season_gets_the_same_columns_and_types():
    spec = T.Spec(("season", "playerId"), "t")
    frames = {2024: pd.DataFrame({"season": [2024], "playerId": [5.0], "yards": [3], "flag": [True]}),
              2025: pd.DataFrame({"season": [2025, 2025], "playerId": [7, 8], "yards": [1.5, None], "depth": [9, 2], "name": ["a", None]})}
    out = T._typed(frames, spec)
    assert list(out[2024].columns) == list(out[2025].columns)
    assert {s: {c: str(t) for c, t in df.dtypes.items()} for s, df in out.items()}[2024] == \
        {"season": "Int64", "playerId": "string", "yards": "float64", "flag": "boolean", "depth": "float64", "name": "string"}
    assert out[2024]["playerId"].tolist() == ["5"]            # an id read as a number is written without a decimal point


def test_of_rows_sharing_a_key_the_most_complete_is_kept():
    spec = T.Spec(("season", "team"), "t")
    df = pd.DataFrame({"season": [2025, 2025, 2025], "team": ["A", "A", "B"], "classification": [None, "fcs", "fbs"], "rating": [1.0, 1.0, 2.0]})
    out = T._typed({2025: df}, spec)[2025]
    assert out["classification"].tolist() == ["fcs", "fbs"]


def test_an_always_empty_parent_column_is_dropped():
    spec = T.Spec(("season", "playerId"), "t")
    df = pd.DataFrame({"season": [2025, 2025], "playerId": ["1", "2"], "punting": [None, None], "punting_punts": [3, None]})
    assert "punting" not in T._typed({2025: df}, spec)[2025].columns


def test_no_request_is_for_the_current_season():
    """The current season is the sealed vault season: the research pull never asks for it."""
    from sparvi.config import cfb
    assert max(extra.seasons()) == cfb().season - 1
    try:
        reqs = extra.requests()
    except FileNotFoundError:
        pytest.skip("no games tables on this machine")
    assert all(s < cfb().season for *_, s in reqs)
    assert all(p.get("year", 0) <= cfb().season for _, ep, p, _ in reqs if ep != "/draft/picks")
    assert not [1 for _, ep, p, _ in reqs if ep != "/draft/picks" and p.get("year") == cfb().season]


def test_the_current_season_is_asked_for_only_after_its_opening(tmp_path, monkeypatch):
    """CFBM-PULL-2026: `--current` is refused until every card records the opening; then the season is requested for
    the weeks played, without a draft that has not been held, and never from the cache."""
    import yaml

    from sparvi.config import cfb
    season = cfb().season

    def cards(accesses, opened):
        for card in ("player_profile", "player_projection", "system_fit"):
            d = tmp_path / "models" / "cfb" / card
            d.mkdir(parents=True, exist_ok=True)
            vault = {"accesses": accesses, **({"opened": [{"which": "first"}]} if opened else {})}
            (d / "card.yml").write_text(yaml.safe_dump({"backtest": {"vault": vault}}), encoding="utf-8")
    monkeypatch.setattr(extra, "CURRENT", False)
    cards(0, False)
    assert not extra.opened(tmp_path)
    with pytest.raises(extra.Sealed):
        extra.with_current(tmp_path)
    assert extra.CURRENT is False and max(extra.seasons()) == season - 1
    cards(1, False)
    assert not extra.opened(tmp_path)                       # a count without the opening's record is not an opening
    cards(1, True)
    extra.with_current(tmp_path)
    assert max(extra.seasons()) == season
    games = pd.DataFrame({"seasonType": ["regular", "regular", "postseason"], "week": [1, 2, 1], "completed": [True, False, None]})
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: games)
    extra.weeks.cache_clear()
    assert extra.weeks(season) == (("regular", 1),)        # only a week with a finished game
    assert extra.weeks(season - 1) == (("postseason", 1), ("regular", 1), ("regular", 2))
    reqs = [r for r in extra.requests() if r[3] == season]
    assert reqs and not [1 for t, *_ in reqs if t == "draft"]
    assert {p.get("week") for t, _, p, _ in reqs if t == "box_players"} == {1}
    extra.weeks.cache_clear()

    class C:
        calls: list = []
        remaining = 0

        def cached(self, ep, params):
            return True                                     # everything is in the cache

        def get(self, ep, params, completed):
            self.calls.append((params.get("year"), completed))
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: games)
    c = C()
    n = extra.fetch(c)
    extra.weeks.cache_clear()
    assert n == len(reqs) and {y for y, _ in c.calls} == {season} and not any(done for _, done in c.calls)


def test_snapshot_dates_for_the_research_tables(tmp_path, monkeypatch):
    """A game row is public the day after kickoff; a season table on its rule's date, never earlier."""
    from ingest import snapshot
    monkeypatch.setattr(T, "OUT", tmp_path)
    pd.DataFrame({"gameId": [1], "team": ["A"], "startDate": ["2024-09-01T02:30:00.000Z"]}).to_parquet(tmp_path / "game_advanced_2024.parquet")
    for name in ("returning", "talent", "team_advanced", "draft", "recruit_teams", "roster_fcs"):
        pd.DataFrame({"season": [2024], "team": ["A"]}).to_parquet(tmp_path / f"{name}_2024.parquet")
    tables = {t.name: t for t in snapshot.cfb_extra_tables()}
    now = pd.Timestamp("2026-11-30", tz="UTC")
    when = {n: pd.to_datetime(t.available_at(pd.read_parquet(t.path), now)).iloc[0] for n, t in tables.items()}
    assert when == {"extra_game_advanced_2024": pd.Timestamp("2024-09-02"), "extra_returning_2024": pd.Timestamp("2024-09-01"),
                    "extra_talent_2024": pd.Timestamp("2024-12-01"), "extra_team_advanced_2024": pd.Timestamp("2025-01-31"),
                    "extra_draft_2024": pd.Timestamp("2025-05-01"), "extra_recruit_teams_2024": pd.Timestamp("2024-02-15"),
                    "extra_roster_fcs_2024": pd.Timestamp("2024-09-01")}


def test_probe_description_holds_no_values():
    d = probe.describe([{"playerId": 4, "player": "Some Name", "season": 2025, "locations": {"deep": {"attempts": 0}}},
                        {"playerId": 5, "player": None, "season": 2025, "locations": {"deep": {"attempts": 2}}}])
    assert d["rows"] == 2 and d["seasons"] == {"2025": 2}
    assert d["fields"]["player"] == {"type": "str", "filled": 0.5}
    assert d["fields"]["locations.deep.attempts"] == {"type": "int", "filled": 1.0, "nonzero": 0.5}
    assert "Some Name" not in str(d)
