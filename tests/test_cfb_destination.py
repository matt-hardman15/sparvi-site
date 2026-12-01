"""CFBM-1d: the "home" and "dst" feature groups on made-up rows: who is back on a decision date, the room and the
arrivals, the program a portal entry names, what earlier moves came to, and invariance to later data.

The made-up league (tests/test_cfb_store.py): on each team player 0 throws every pass, player 1 takes every carry and
players 2, 3 and 4 share the targets evenly. Into 2024, Alpha's back (11) enters the portal in December for Bravo,
Alpha's first receiver (12) enters in April with no program named, and Alpha's passer (10) is drafted."""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest
from test_cfb_context import COACHES, LINE, _tables, _team_tables
from test_cfb_groups import _more
from test_cfb_store import _ctx, _league

from cfb.research import store
from cfb.research.groups import context as C
from cfb.research.groups import destination as D
from ingest import snapshot as S
from ingest.common.snapshots import Table


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(store, "first_season", lambda: 2022)
    monkeypatch.setattr(C, "first_season", lambda: 2022)
    monkeypatch.setattr(D, "first_season", lambda: 2022)


def _build(tables, decision="05-01", poison=None, t=2024):
    ctx = _ctx(tables, poison)
    ctx.decision = decision
    return ctx, store.build(t, ctx, groups=["home", "dst"])


def test_who_is_back_depends_on_the_day(tmp_path, small):
    tables = _tables(tmp_path)
    (cf, feb), (cm, may) = _build(tables, "02-01"), _build(tables)
    of, om = D.outlook(cf, 2024).loc["Alpha"], D.outlook(cm, 2024).loc["Alpha"]
    # The back filed in December: gone on both days. The receiver filed in April and the passer was drafted in April.
    assert of[["carry_back_share", "carry_portal_share", "carry_open_share", "carry_top_is_back"]].tolist() == [0, 1, 1, 0]
    assert of["target_back_share"] == pytest.approx(1.0) and om["target_back_share"] == pytest.approx(2 / 3)
    assert of[["dropback_back_share", "dropback_drafted_share"]].tolist() == [1, 0] and om[["dropback_back_share", "dropback_drafted_share"]].tolist() == [0, 1]
    assert om["team_portal"] == 2 and of["team_portal"] == 1 and om["team_drafted"] == 1
    # The second receiver, who stays: the work coming back without him, and the player ahead of him who left.
    assert feb.loc["13", "home_target_others_back_share"] == pytest.approx(2 / 3) and may.loc["13", "home_target_others_back_share"] == pytest.approx(1 / 3)
    assert feb.loc["13", ["home_target_rank", "home_target_ahead_back", "home_target_ahead_left"]].tolist() == [2, 1, 0]
    assert may.loc["13", ["home_target_ahead_back", "home_target_ahead_left"]].tolist() == [0, 1]
    assert may.loc["13", "home_target_ahead_left_share"] == pytest.approx(1 / 3) and may.loc["13", "home_target_other_top_back_share"] == pytest.approx(1 / 3)
    # Bravo's back sees the arrival at his position on both days, with the carries he brings.
    for x in (feb, may):
        assert x.loc["21", ["home_room_in", "home_room_in_prev_n", "home_room_in_stars_max"]].tolist() == [1, 90, 4]
        assert x.loc["13", "home_room_in"] == 0 and x.loc["21", "home_carry_others_back_share"] == 0
    assert may.loc["13", ["home_room_n", "home_room_back", "home_room_portal"]].tolist() == [2, 1, 1]              # two receivers listed WR


def test_the_coming_head_coach(tmp_path, small):
    tables = _tables(tmp_path)
    (_, feb), (_, may) = _build(tables, "02-01"), _build(tables)
    a, b, c = "10", "20", "30"
    # Bravo's hire in December is known on both days, Charlie's in June on neither.
    for x in (feb, may):
        assert x.loc[a, ["home_next_coach_known", "home_next_coach_new"]].tolist() == [1, 0]
        assert x.loc[b, ["home_next_coach_known", "home_next_coach_new"]].tolist() == [1, 1]
        assert x.loc[c, "home_next_coach_known"] == 0 and np.isnan(x.loc[c, "home_next_coach_new"])
        assert np.isnan(x.loc[b, "home_next_coach_hc_seasons"]) and x.loc[a, "home_next_coach_hc_seasons"] == 2
    assert may.loc[b, "home_next_coach_days_since_hire"] == 147 and feb.loc[b, "home_next_coach_days_since_hire"] == 57
    assert np.isnan(may.loc[a, "home_next_coach_days_since_hire"]) and not [c for c in may.columns if c.endswith("_coach")]


def test_the_program_a_portal_entry_names(tmp_path, small):
    ctx, x = _build(_tables(tmp_path))
    back, recv, stays = "11", "12", "13"
    assert x.loc[back, "dst_known"] == 1 and x.loc[recv, "dst_known"] == 0 and np.isnan(x.loc[stays, "dst_known"])
    assert x.loc[[recv, stays], "dst_carry_back_share"].isna().all()
    # Bravo's own back took every carry there and is back: no opening, and the two had the same share of their teams' work.
    assert x.loc[back, ["dst_carry_back_share", "dst_carry_open_share", "dst_carry_share_vs_back_top", "dst_carry_ahead_back"]].tolist() == [1, 0, 0, 0]
    assert x.loc[back, ["dst_room_in", "dst_room_in_others", "dst_room_n"]].tolist() == [1, 0, 1]
    assert x.loc[back, ["dst_class_change", "dst_g5_to_power", "dst_same_team", "dst_next_coach_new"]].tolist() == [0, 0, 0, 1]
    # The program's last season, and its difference from the one he leaves.
    assert x.loc[back, ["dst_tm_off_plays", "dst_tm_off_plays_diff"]].tolist() == [180, 0]
    assert x.loc[back, "dst_tline_line_yards"] == LINE["Bravo"] and x.loc[back, "dst_tline_line_yards_diff"] == pytest.approx(LINE["Bravo"] - LINE["Alpha"])
    # Any pair can be asked for, in the order given; staying put is a pair too.
    p = D.pair(ctx, 2024, pd.DataFrame({"player_id": ["31", "11", "11"], "team": ["Alpha", "Alpha", "Bravo"]}))
    assert p.index.tolist() == [0, 1, 2] and p["dst_same_team"].tolist() == [0, 1, 0]
    assert p.loc[0, ["dst_class_from", "dst_class_to", "dst_class_change", "dst_g5_to_power"]].tolist() == [2, 3, 1, 1]
    assert p.loc[1, "dst_tm_off_plays_diff"] == 0 and p.loc[0, "dst_carry_open_share"] == 1          # Alpha's back has left
    pd.testing.assert_series_equal(p.loc[2], x.loc[back, p.columns], check_names=False)


def test_what_earlier_moves_came_to(tmp_path, small, monkeypatch):
    tables = _tables(tmp_path)
    real = C.team_in

    def moved(ctx, s):                                  # Charlie's second receiver of 2022 plays 2023 at Alpha (as 13)
        t = real(ctx, s).copy()
        if s == 2022:
            t["13"] = "Charlie"
        return t
    monkeypatch.setattr(C, "team_in", moved)
    ctx = _ctx(tables)
    m = D.movers(ctx, 2023)
    assert m[["player_id", "from", "to", "pg", "from_class", "to_class", "hit"]].values.tolist() == [["13", "Charlie", "Alpha", "WR", "g5", "power", 1.0]]
    assert m.loc[0, "share_after"] == pytest.approx(5 / 15) and not len(D.movers(ctx, 2022))            # five of fifteen passes a game
    p = D.pair(ctx, 2024, pd.DataFrame({"player_id": ["33", "33", "30"], "team": ["Alpha", "Bravo", "Alpha"]}))
    assert p.loc[0, ["dst_rec_n", "dst_rec_recent_n", "dst_rec_hit_rate", "dst_rec_team_recent_n"]].tolist() == [1, 1, 1, 1]
    assert p.loc[0, ["dst_move_n", "dst_move_hit_rate"]].tolist() == [1, 1] and p.loc[1, "dst_move_n"] == 1          # the same two levels
    assert np.isnan(p.loc[1, "dst_rec_n"]) and np.isnan(p.loc[2, "dst_move_n"])                # no record at Bravo; none for a passer
    assert p.loc[0, "dst_rec_coach_n"] == 1 and np.isnan(p.loc[1, "dst_rec_coach_n"])          # Alpha's coach had him; Bravo's is new
    # A move is an outcome of its season: the target season's own moves are not in its features.
    assert "dst_move_n" not in D.pair(ctx, 2023, pd.DataFrame({"player_id": ["33"], "team": ["Alpha"]})).columns


def test_a_record_counts_what_it_says():
    m = pd.DataFrame({"to": ["A", "A", "A", "B"], "pg": ["WR", "WR", "RB", "WR"], "share_before": [0.1, np.nan, 0.2, 0.3],
                      "share_after": [0.3, 0.0, 0.2, 0.1], "eff_before": [0.1, np.nan, 0.0, 0.2], "eff_after": [0.3, np.nan, 0.1, np.nan],
                      "hit": [1.0, 0.0, 1.0, 0.0]})
    r = D._record(m, ["to", "pg"], "rec_")
    assert r.loc[("A", "WR")].tolist() == pytest.approx([2, 0.15, 0.5, 0.1, 0.2, 1])
    assert r.loc[("B", "WR"), ["rec_n", "rec_share_change"]].tolist() == pytest.approx([1, -0.2]) and np.isnan(r.loc[("B", "WR"), "rec_eff_change"])


def test_home_and_dst_do_not_change_when_later_data_does(tmp_path, small):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    coaches = [(y, sch, c, g + 5 if y == 2024 else g, h) for (y, sch, c, g, h) in COACHES] + [(2025, "Alpha", 9, 6, "2024-12-03")]
    base = {**_league(b, (2022, 2023)), **_league(b, (2024,), seed=99)}
    later = _team_tables(b, _more(b, base, (2022, 2023, 2024)), (2022, 2023, 2024), coaches=coaches)
    # The class signed in February 2024 is public on the day in both worlds.
    clean = _tables(a)
    f = a / "players_recruits_2024.parquet"
    shutil.copy(later["players_recruits_2024"][1].path, f)
    clean["players_recruits_2024"] = ("cfb", Table("players_recruits_2024", f, ("id",), S._by(pd.Timestamp(2024, 2, 15))))

    def scramble(df, avail, as_of):
        df = df.copy()
        late = (avail > as_of).to_numpy()
        for c in df.select_dtypes("number").columns:
            df[c] = df[c].astype("float64")
            df.loc[late, c] = -9999.0
        return df

    for day in ("02-01", "05-01"):
        _, x = _build(clean, day)
        _, y = _build(later, day, poison=scramble)
        pd.testing.assert_frame_equal(x, y)
    assert x.loc["13", "home_room_class"] == 6                 # the made-up class lists everyone as a receiver


def test_groups_that_read_the_day_say_so():
    store.load_groups()
    assert {n for n, g in store.GROUPS.items() if g.dated} == {"who", "home", "dst"}
