"""The Jacksonville article's "rest of the field" (REV-22): the resampling is the article's own, draw for draw; the
committed file agrees with the article's published numbers; the claims the section makes are refused when they stop
holding; and the standing test fails on a doctored copy of the published table."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

import plausibility.nfl as pn
from nfl.jacksonville import analysis as A
from nfl.jacksonville import export as E
from nfl.jacksonville import field as F
from sparvi.config import ROOT
from sparvi.io import StaleProse

OUT = ROOT / "nfl" / "jacksonville" / "output"


def _games(seed: int = 3, teams=("JAX", "SF", "KC", "CHI", "NYJ"), strength=(0.25, 0.24, 0.10, 0.05, -0.30), n: int = 8) -> pd.DataFrame:
    """Team x game rows as analysis.py shapes them: plays and EPA sums on each side of the ball."""
    rng = np.random.default_rng(seed)
    rows = []
    for t, s in zip(teams, strength, strict=True):
        for k in range(n):
            op, dp = int(rng.integers(55, 70)), int(rng.integers(55, 70))
            rows.append((2026, k + 1, f"g{k:02d}_{t}", t, dp * rng.normal(-s / 2, 0.12), op * rng.normal(s / 2, 0.12), dp, op))
    return pd.DataFrame(rows, columns=["season", "week", "game_id", "team", "def_epa", "off_epa", "def_plays", "off_plays"])


def test_the_resamples_are_the_articles_own_draw_for_draw():
    g = _games()
    was = A.bootstrap_ranks(g)
    res = F.summarize(g, F.resample(g))
    assert (res["p_first"], res["p_ahead_of_rival"], res["samples"]) == (was["p_first"], was["p_ahead_of_rival"], was["samples"])


def test_every_resample_has_one_first_and_the_ranges_hold_each_teams_number():
    g = _games()
    res = F.summarize(g, F.resample(g, boot=400))
    rows = {r["team"]: r for r in res["teams"]}
    assert sum(r["p_first"] for r in rows.values()) == pytest.approx(1)
    assert sum(r["p_top3"] for r in rows.values()) == pytest.approx(3)
    assert [r["p_first"] for r in res["teams"]] == sorted((r["p_first"] for r in res["teams"]), reverse=True)
    for r in rows.values():
        assert r["net_lo"] <= r["net"] <= r["net_hi"] and 1 <= r["rank_lo"] <= r["rank_hi"] <= 5 and r["games"] == 8
    assert rows["NYJ"]["p_first"] == 0 and rows["NYJ"]["rank_lo"] >= 4            # far the worst team is never first
    assert res["p_pair_first"] >= rows["JAX"]["p_first"] + rows["SF"]["p_first"] - 1e-12
    assert res["gap"] == pytest.approx(rows["JAX"]["net"] - rows["SF"]["net"]) and res["gap_lo"] < res["gap"] < res["gap_hi"]


def test_a_team_that_wins_every_resample_is_first_in_all_of_them():
    g = _games(strength=(0.9, 0.0, 0.0, 0.0, -0.3))
    res = F.summarize(g, F.resample(g, boot=200))
    me = next(r for r in res["teams"] if r["team"] == "JAX")
    assert me["p_first"] == 1 and (me["rank_lo"], me["rank_hi"]) == (1, 1) and res["p_ahead_of_rival"] == 1 and res["gap_lo"] > 0


def test_team_games_puts_each_side_in_its_column():
    raw = pd.DataFrame([(2026, 1, "g1", "JAX", "off", 60, 9.0), (2026, 1, "g1", "JAX", "def", 62, -3.0)],
                       columns=["season", "week", "game_id", "team", "side", "plays", "epa_sum"])
    g = F.team_games(raw).iloc[0]
    assert (g["off_plays"], g["off_epa"], g["def_plays"], g["def_epa"]) == (60, 9.0, 62, -3.0)


def _committed():
    return json.loads((OUT / "field.json").read_text(encoding="utf-8")), json.loads((OUT / "results.json").read_text(encoding="utf-8"))


def test_the_committed_file_is_the_articles_resampling():
    field, published = _committed()
    E.check(field, published)                                                    # raises if any claim fails
    assert field["p_first"] == published["bootstrap"]["p_first"]
    assert field["p_ahead_of_rival"] == published["bootstrap"]["p_ahead_of_rival"]
    assert field["rows"] == published["provenance"]["data"]["pbp_2026.parquet"]["rows"]
    me = next(t for t in field["teams"] if t["team"] == "JAX")
    assert me["net"] == pytest.approx(published["net_raw"], abs=1e-6) and me["games"] == published["games"]
    assert len(field["teams"]) == 32


def test_the_numbers_print_what_the_file_holds():
    field, published = _committed()
    names = {t["team"]: f"the {t['team']}" for t in field["teams"]}
    n = E.numbers(field, published, names)
    assert all(isinstance(v, str) and v for v in n.values())
    by = {t["team"]: t for t in field["teams"]}
    assert n["jax_field_pair"] == "80%" and n["jax_field_net"] == f"{by['JAX']['net']:+.3f}"
    assert by["JAX"]["p_top3"] == 0.745 and n["jax_field_top3"] == "75%"          # a half goes up, as the page's table rounds it
    assert [E.pct(x) for x in (0.0435, 0.004, 0.005, 1.0)] == ["4%", "0%", "1%", "100%"]
    assert n["jax_field_others"] == str(sum(t["p_first"] > 0 for t in field["teams"]) - 2)
    table = E.table(field, published, names)
    assert int(n["jax_field_shown"]) == len(table["teams"]) and all(t["p_first"] >= E.SHOWN for t in table["teams"])
    assert [t["team"] for t in table["teams"]][:2] == ["JAX", "SF"]
    assert (n["jax_field_range"], n["jax_field_min_share"], table["range_pct"], table["min_share"]) == ("90%", "1%", 90, 0.01)


def test_a_claim_that_stops_holding_is_refused():
    field, published = _committed()

    def team(x, t):
        return next(r for r in x["teams"] if r["team"] == t)
    doctored = {
        "another resampling": lambda x: x.update(p_first=0.5),
        "another week": lambda x: x.update(week=11),
        "another Jacksonville": lambda x: team(x, "JAX").update(net=0.2),
        "a week that had ended": lambda x: x.update(week_games=14),
        "a week that began on a Sunday": lambda x: x.update(last_game="2026-11-15"),
        "a third contender": lambda x: (team(x, "CHI").update(p_first=0.2), team(x, "SF").update(p_first=0.2235)),
        "San Francisco first more often": lambda x: (team(x, "SF").update(p_first=0.4205), team(x, "JAX").update(p_first=0.38)),
        "Jacksonville the steadier of the two": lambda x: team(x, "JAX").update(net_hi=0.3),
        "a gap the resamples agree on": lambda x: x.update(gap_lo=0.001),
        "a low end above the third team": lambda x: team(x, "JAX").update(net_lo=0.2),
    }
    for what, change in doctored.items():
        x = copy.deepcopy(field)
        change(x)
        with pytest.raises(StaleProse):
            E.check(x, published)
        assert what


def test_the_standing_test_passes_the_table_and_fails_a_doctored_copy():
    field, published = _committed()
    teams = [{"id": t["team"]} for t in field["teams"]]
    d = E.table(field, published, {t["team"]: t["team"] for t in field["teams"]})
    assert pn.field_problems(d, teams) == []
    doctored = {
        "no resamples": lambda x: x.update(samples=0),
        "a team that is not in the league": lambda x: x["teams"][2].update(team="LON"),
        "a team listed twice": lambda x: x["teams"][3].update(team=x["teams"][2]["team"]),
        "twelve games in ten weeks": lambda x: x["teams"][0].update(games=12),
        "a share that is not a count": lambda x: x["teams"][0].update(p_first=0.42051),
        "first more often than top three": lambda x: x["teams"][1].update(p_top3=0.1),
        "chances of first above one": lambda x: x["teams"][1].update(p_first=0.9, p_top3=0.95),
        "teams out of order": lambda x: x["teams"].reverse(),
        "a number outside its range": lambda x: x["teams"][0].update(net=0.6),
        "a net of 0.9 EPA per play": lambda x: x["teams"][0].update(net_hi=0.9),
        "a range of ranks that ends before it starts": lambda x: x["teams"][4].update(rank_lo=20),
        "never first at the low end, though first 42% of the time": lambda x: x["teams"][0].update(rank_lo=2),
    }
    for what, change in doctored.items():
        x = copy.deepcopy(d)
        change(x)
        assert pn.field_problems(x, teams), what
