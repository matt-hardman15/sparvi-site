"""CFBM-1c: the "ctx" feature group on made-up rows: the opponent adjustment, leave-one-out teammates, the ladder of
shares, team blocks reaching a player through his team, the head coach's seasons at the program, and invariance to later data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_cfb_groups import _more
from test_cfb_store import TEAMS, _ctx, _league

from cfb.research import store
from cfb.research.groups import context as C
from ingest import snapshot as S
from ingest.common.snapshots import Table

LINE = {"Alpha": 3.5, "Bravo": 3.0, "Charlie": 2.5, "Delta": 2.0}
#          season, school, coach, games, hired
COACHES = [(2022, "Alpha", 1, 6, "2020-12-01"), (2023, "Alpha", 1, 6, "2020-12-01"), (2024, "Alpha", 1, 6, "2020-12-01"),
           (2022, "Bravo", 2, 6, "2018-01-05"), (2023, "Bravo", 2, 6, "2018-01-05"), (2024, "Bravo", 3, 6, "2023-12-05"),
           (2022, "Charlie", 4, 6, "2021-12-10"), (2023, "Charlie", 4, 6, "2021-12-10"), (2024, "Charlie", 5, 6, "2024-06-10"),
           (2022, "Delta", 6, 4, "2019-12-01"), (2022, "Delta", 7, 2, "2022-10-20"), (2023, "Delta", 7, 6, "2022-10-20"),
           (2024, "Delta", 7, 6, "2022-10-20")]
#          season, school, coordinators
COORDS = [(2022, "Alpha", "Ann A"), (2023, "Alpha", "Ann A"), (2022, "Bravo", "Bob B"), (2023, "Bravo", "Cy C; Di D"),
          (2022, "Charlie", "Cy C"), (2023, "Charlie", None), (2023, "Delta", "Dee D"), (2024, "Alpha", "Zed Z"), (2024, "Delta", "Dee D")]


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(store, "first_season", lambda: 2022)
    monkeypatch.setattr(C, "first_season", lambda: 2022)


def _team_tables(d, tables: dict, seasons, coaches=COACHES, seed: int = 0) -> dict:
    """The source's team tables by game and season, and the head coaches (one table for every season)."""
    rng = np.random.default_rng(seed + 9)
    out = dict(tables)

    def add(name, df, key, rule):
        f = d / f"{name}.parquet"
        df.to_parquet(f, index=False)
        out[name] = ("cfb", Table(name, f, key, rule))

    for s in seasons:
        g = pd.read_parquet(out[f"games_{s}"][1].path)
        adv, hav, box, drv = [], [], [], []
        for r in g.itertuples():
            for team, opp in ((r.homeTeam, r.awayTeam), (r.awayTeam, r.homeTeam)):
                row = {"gameId": r.id, "team": team, "opponent": opp, "startDate": r.startDate}
                adv.append(row | {f"offense_{c}": LINE[team] + float(rng.normal(0, 0.2)) for c in C.ADV.values()} | {"offense_lineYards": LINE[team]})
                hav.append(row | {f"offense_{c}": 0.1 + float(rng.uniform(0, 0.05)) for c in C.HAVOC.values()})
                for cat, stat, val in (("sacks", "2", 2.0), ("tacklesForLoss", "5", 5.0), ("qbHurries", "3", 3.0), ("rushingAttempts", "30", 30.0),
                                       ("completionAttempts", "12-18", np.nan)):
                    box.append({"gameId": r.id, "team": team, "category": cat, "stat": stat, "value": val, "startDate": r.startDate})
                for k in range(4):
                    drv.append({"gameId": r.id, "offense": team, "defense": opp, "plays": 3.0 + k, "yards": 10.0 * k, "startYardsToGoal": 75.0,
                                "driveResult": ("PUNT", "TD", "FG", "INT")[k], "elapsed_minutes": 2.0, "elapsed_seconds": 0.0, "startDate": r.startDate})
        end = S._by(pd.Timestamp(s + 1, 1, 31))
        add(f"extra_game_advanced_{s}", pd.DataFrame(adv), ("gameId", "team"), S._kickoff_next_day)
        add(f"extra_game_havoc_{s}", pd.DataFrame(hav), ("gameId", "team"), S._kickoff_next_day)
        add(f"extra_box_teams_{s}", pd.DataFrame(box), ("gameId", "team", "category"), S._kickoff_next_day)
        add(f"extra_drives_{s}", pd.DataFrame(drv).assign(id=lambda x: np.arange(len(x))), ("id",), S._kickoff_next_day)
        teams = list(TEAMS)
        add(f"extra_srs_{s}", pd.DataFrame({"team": teams, "rating": [10.0, 5.0, -5.0, -10.0]}), ("team",), end)
        add(f"extra_talent_{s}", pd.DataFrame({"team": teams, "talent": [900.0, 800.0, 0.0, 500.0]}), ("team",), S._by(pd.Timestamp(s, 12, 1)))
        add(f"extra_team_advanced_{s}", pd.DataFrame({"season": s, "team": teams, "offense_ppa": rng.normal(0.1, 0.1, 4)}), ("team",), end)
        add(f"extra_team_stats_{s}", pd.DataFrame({"team": np.repeat(teams, 2), "statName": ["games", "sacks"] * 4,
                                                   "statValue": [6.0, 12.0] * 4}), ("team", "statName"), end)
        add(f"extra_records_{s}", pd.DataFrame({"team": teams, "total_games": 6.0, "total_wins": [5.0, 4.0, 2.0, 1.0], "expectedWins": [4.5, 3.5, 0.0, 1.5],
                                                "conferenceGames_games": 2.0, "conferenceGames_wins": 1.0, "homeGames_games": 3.0, "homeGames_wins": 2.0,
                                                "awayGames_games": 3.0, "awayGames_wins": 1.0, "postseason_games": 0.0}), ("team",), end)
        cs = [(c, sch, g_, g_ // 2) for (y, sch, c, g_, _) in coaches if y == s]
        add(f"extra_coach_seasons_{s}", pd.DataFrame(cs, columns=["coach_id", "team", "games", "wins"]).assign(
            coach_id=lambda x: x["coach_id"].astype(str), season=s, spOverall=1.0), ("team", "coach_id"), end)
    add("coaches", pd.DataFrame(coaches, columns=["season", "school", "coach_id", "games", "hire_date"]).assign(
        hire_date=lambda x: x["hire_date"] + "T05:00:00.000Z", coach=lambda x: "Coach " + x["coach_id"].astype(str)),
        ("season", "school", "coach_id"), S._coach_available)
    add("coordinators", pd.DataFrame(COORDS, columns=["season", "school", "oc_all"]), ("season", "school"), S._season_over)
    return out


def _tables(d, seasons=(2022, 2023), **kw):
    return _team_tables(d, _more(d, _league(d, seasons), seasons), seasons, **kw)


def _group(tables, t=2024, decision="05-01", poison=None):
    ctx = _ctx(tables, poison)
    ctx.decision = decision
    return ctx, store.build(t, ctx, groups=["ctx"])


def test_the_two_way_fit_recovers_known_effects():
    teams = list("ABCDE")
    off = dict(zip(teams, [0.3, 0.1, 0.0, -0.1, -0.3], strict=True))
    de = dict(zip(teams, [-0.2, 0.2, 0.0, 0.1, -0.1], strict=True))
    rows = [(a, b, 1.0 + off[a] + de[b]) for a in teams for b in teams if a != b for _ in range(20)]
    o, d = C.two_way([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], ridge=1e-9)
    assert np.allclose(o.reindex(teams), list(off.values()), atol=1e-6) and np.allclose(d.reindex(teams), list(de.values()), atol=1e-6)
    # The ridge shrinks toward no effect and keeps the order.
    o2, _ = C.two_way([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], ridge=200.0)
    assert (o2.reindex(teams).abs() < o.reindex(teams).abs() + 1e-12).all() and list(o2.sort_values().index) == list(o.sort_values().index)


def test_the_ladder_ranks_players_and_names_the_one_ahead():
    n = pd.DataFrame({"player_id": ["a", "b", "c", "x"], "offense": ["T", "T", "T", "U"], "n": [60, 30, 10, 5]})
    lad = C._ladder(n, ["offense"], "", 0.25)
    assert lad.loc[["a", "b", "c"], "rank"].tolist() == [1, 2, 3] and lad.loc["b", "share"] == pytest.approx(0.3)
    assert lad.loc["b", ["ahead_share", "behind_share", "gap_to_first", "in_rotation"]].tolist() == pytest.approx([0.6, 0.1, 0.3, 2.0])
    assert np.isnan(lad.loc["a", "ahead_share"]) and np.isnan(lad.loc["c", "behind_share"]) and np.isnan(lad.loc["x", "ahead_share"])
    assert lad.loc["x", ["rank", "share", "hhi"]].tolist() == [1, 1, 1]


def test_a_teammates_number_leaves_the_player_out(tmp_path, small):
    ctx, x = _group(_tables(tmp_path))
    ev = C.player_events(ctx, 2023)
    mine = ev[(ev["opp"] == "target") & (ev["player_id"] == "12")]
    drops = ev[(ev["opp"] == "dropback") & (ev["player_id"] == "10")]
    others = drops[~drops["play_id"].isin(mine["play_id"])]
    assert x.loc["12", "ctx_cqb_passer_epa_loo_l1"] == pytest.approx(others["epa"].mean())
    assert x.loc["12", "ctx_cqb_passer_n_loo_l1"] == len(others) and x.loc["12", "ctx_cqb_passers_l1"] == 1
    # The other receivers' targets, for his efficiency against theirs.
    tg = ev[(ev["opp"] == "target") & (ev["offense"] == "Alpha")]
    rest = tg[tg["player_id"] != "12"]
    assert x.loc["12", "ctx_cmates_target_mates_epa_l1"] == pytest.approx(rest["epa"].mean())
    assert x.loc["12", "ctx_cmates_target_epa_vs_mates_l1"] == pytest.approx(mine["epa"].mean() - rest["epa"].mean())
    # The passer's side: three receivers share his throws evenly; his own number is not in his receivers'.
    assert x.loc["10", "ctx_cqb_receivers_l1"] == 3 and x.loc["10", "ctx_cqb_top_receiver_share_l1"] == pytest.approx(1 / 3)
    assert np.isnan(x.loc["10", "ctx_cqb_receiver_epa_loo_l1"])          # no receiver was thrown to by anyone else


def test_a_team_block_reaches_each_player_through_his_team(tmp_path, small):
    ctx, x = _group(_tables(tmp_path))
    assert (x["ctx_tm_off_plays_l1"] == 180).all() and (x["ctx_tm_off_plays_l2"] == 180).all()          # thirty plays, six games
    assert "ctx_tm_off_plays_l3" not in x.columns
    for team, i in (("Alpha", "1"), ("Delta", "4")):
        mates = [f"{i}{j}" for j in range(6)]
        assert (x.loc[mates, "ctx_tline_line_yards_l1"] == LINE[team]).all()
        assert x.loc[mates, "ctx_tsrc_srs_rating_l1"].nunique() == 1
    # The opponents' box scores: two sacks on eighteen attempts a game.
    assert x["ctx_tline_sack_allowed_rate_l1"].iloc[0] == pytest.approx(2 / 20) and x["ctx_tline_hurry_allowed_rate_l1"].iloc[0] == pytest.approx(3 / 20)
    assert x["ctx_tline_tfl_allowed_rate_l1"].iloc[0] == pytest.approx(5 / 50)
    # A talent or an expected-wins figure of zero is the source having none.
    assert x.loc["30", ["ctx_tsrc_talent_talent_l1", "ctx_tsrc_rec_expected_wins_l1"]].isna().all() and x.loc["10", "ctx_tsrc_talent_talent_l1"] == 900
    assert (x["ctx_same_team_2_back"] == 1).all() and x.loc["10", "ctx_tm_off_pass_rate_l1"] == pytest.approx(0.5)
    assert x.loc["10", "ctx_tsrc_stat_sacks_pg_l1"] == 2 and x.loc["10", "ctx_tm_off_drv_score_rate_l1"] == 0.5
    # An adjusted line number has the opposing fronts taken out: every front here is the same, so nothing moves the order.
    order = x.drop_duplicates("ctx_tline_line_yards_l1").sort_values("ctx_tline_line_yards_l1")
    assert order["ctx_tline_line_yards_adj_l1"].is_monotonic_increasing


def test_how_a_program_uses_each_position(tmp_path, small):
    """CFBM-1f: the share of a program's carries and targets that goes to each position group, and how the work is
    spread inside a group, from the plays themselves."""
    from cfb.research.groups import context as C
    ctx, x = _group(_tables(tmp_path))
    b = store.season_block(ctx, "tuse", 2023)
    ev = C.player_events(ctx, 2023)
    team = "Alpha"
    for opp, groups in C.USE.items():
        d = ev[(ev["opp"] == opp) & (ev["offense"] == team)]
        if not len(d):
            continue
        shares = [b.loc[team, f"tuse_{opp}_{pg.lower()}_share"] for pg in groups]
        assert sum(shares) <= 1 + 1e-9                                       # the groups named are part of the whole
        for pg, share in zip(groups, shares, strict=True):
            g = d[d["pg"] == pg]
            assert share == pytest.approx(len(g) / len(d))
            if len(g):
                top = g.groupby("player_id").size().max() / len(g)
                assert b.loc[team, f"tuse_{opp}_{pg.lower()}_top"] == pytest.approx(top)
                assert b.loc[team, f"tuse_{opp}_{pg.lower()}_hhi"] <= top + 1e-9      # one player holding it all: both are 1
            else:
                assert np.isnan(b.loc[team, f"tuse_{opp}_{pg.lower()}_top"]) and b.loc[team, f"tuse_{opp}_{pg.lower()}_players"] == 0
    assert not [c for c in b.columns if "_dropback_rb_" in c or "_target_qb_" in c]      # pairs outside the map are left out
    # It reaches a player through his team, like every team block.
    col = next(c for c in x.columns if c.startswith("ctx_tuse_") and c.endswith("_share_l1"))
    mates = [f"1{j}" for j in range(6)]
    assert x.loc[mates, col].nunique() == 1


def test_the_head_coach(tmp_path, small):
    _, may = _group(_tables(tmp_path))
    a, d = "10", "40"
    # Seasons at the program count from the hire, not from the first row held; an interim who took over is a change.
    assert may.loc[a, ["ctx_tcoach_tenure_l1", "ctx_tcoach_tenure_l2", "ctx_tcoach_first_year_l1"]].tolist() == [2, 1, 0]
    assert may.loc[d, ["ctx_tcoach_changed_in_season_l2", "ctx_tcoach_coaches_l2", "ctx_tcoach_changed_in_season_l1"]].tolist() == [1, 2, 0]
    assert may.loc[d, "ctx_tcoach_main_games_share_l2"] == pytest.approx(4 / 6) and may.loc[d, "ctx_tcoach_tenure_l1"] == 1
    assert may.loc[d, ["ctx_tcoach_hc_seasons_l1", "ctx_tcoach_hc_games_l1"]].tolist() == [1, 2]              # his interim games


def test_the_offensive_coordinator(tmp_path, small):
    _, x = _group(_tables(tmp_path))
    a, b, c, d = "10", "20", "30", "40"
    assert x.loc[a, ["ctx_tcoord_known_l1", "ctx_tcoord_tenure_l1", "ctx_tcoord_new_l1", "ctx_tcoord_tenure_l2"]].tolist() == [1, 1, 0, 0]
    # Bravo's new pair: one of them coordinated Charlie the season before.
    assert x.loc[b, ["ctx_tcoord_new_l1", "ctx_tcoord_n_l1", "ctx_tcoord_schools_before_l1", "ctx_tcoord_seasons_before_l1"]].tolist() == [1, 2, 1, 1]
    assert x.loc[c, "ctx_tcoord_known_l1"] == 0 and np.isnan(x.loc[c, "ctx_tcoord_tenure_l1"])
    assert x.loc[d, "ctx_tcoord_known_l1"] == 1 and np.isnan(x.loc[d, "ctx_tcoord_new_l1"])          # no page for the season before
    assert np.isnan(x.loc[a, "ctx_tcoord_new_l2"])                                                    # the table's first season
    assert not [k for k in x.columns if "tcoord" in k and "Zed" in str(x[k].iloc[0])]


def test_context_does_not_change_when_later_data_does(tmp_path, small):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    clean = _tables(a)
    # Later: a played 2024 season with its own tables, 2024 coaches credited with different games, and a 2025 hire.
    coaches = [(y, sch, c, g + 5 if y == 2024 else g, h) for (y, sch, c, g, h) in COACHES] + [(2025, "Alpha", 9, 6, "2024-12-03")]
    base = {**_league(b, (2022, 2023)), **_league(b, (2024,), seed=99)}
    later = _team_tables(b, _more(b, base, (2022, 2023, 2024)), (2022, 2023, 2024), coaches=coaches)

    def scramble(df, avail, as_of):
        df = df.copy()
        late = (avail > as_of).to_numpy()
        for c in df.select_dtypes("number").columns:
            df[c] = df[c].astype("float64")
            df.loc[late, c] = -9999.0
        return df

    _, x = _group(clean)
    _, y = _group(later, poison=scramble)
    pd.testing.assert_frame_equal(x, y)


def test_a_block_key_follows_the_helpers_it_borrows():
    store.load_groups()
    before = {b: store.BLOCKS[b].version for b in ("cqb", "tm", "cline", "prof")}
    assert store.BLOCKS["tm"].index == "team" and store.BLOCKS["cqb"].index == "player_id"
    import inspect
    src = inspect.getsource
    try:                                              # cqb and tm read own.profile_long: a change there is a change to them
        inspect.getsource = lambda f: src(f) + ("# changed" if getattr(f, "__name__", "") == "profile_long" else "")
        after = {b: store.BLOCKS[b].version for b in before}
    finally:
        inspect.getsource = src
    assert after["cqb"] != before["cqb"] and after["tm"] != before["tm"] and after["prof"] != before["prof"]
    assert after["cline"] == before["cline"]          # the line block does not use it
