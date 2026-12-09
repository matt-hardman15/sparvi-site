"""SHARE-EARLY (cfb/research/share_early.py): the pieces that turn a scored reading into what is reported. Made-up
players only; the readings themselves are made on a runner."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cfb.research import share_early as SE

FLOORS = {"QB": (0.5, 0.25), "WR": (0.2, 0.12)}
BASE = ["continues", "three_season", "translated"]


def reading_rows(seed: int = 0, teams: int = 30) -> pd.DataFrame:
    """Rooms of five quarterbacks and seven receivers. What happens follows a hidden strength; the prediction sees it
    more clearly than last season's share does."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(teams):
        for seg, n, top in (("QB", 5, 0.8), ("WR", 7, 0.3)):
            strength = np.sort(rng.random(n))[::-1]
            stay = (rng.random(n) < 0.7).astype(float)
            y = top * strength ** 2 * stay
            for k in range(n):
                rows.append({"entity": f"{seg}{t}_{k}", "segment": seg, "team": f"Team {t:02d}", "y": float(y[k]), "stay": float(stay[k]),
                             "prediction": float(0.6 * top * strength[k] ** 2 + rng.normal(0, 0.02)),
                             "share_l1": float(np.clip(top * strength[k] ** 2 + rng.normal(0, 0.15), 0, 1))})
    d = pd.DataFrame(rows)
    return d.assign(season=2025, continues=d["share_l1"], three_season=d["share_l1"] * 0.9, translated=d["share_l1"])


def test_roles_follow_last_seasons_share_and_the_positions_cuts():
    d = pd.DataFrame({"segment": ["QB", "QB", "QB", "WR", "WR", "WR"], "share_l1": [0.5, 0.25, 0.24, 0.2, 0.12, 0.0]})
    assert list(SE.roles(d, FLOORS)) == ["starter", "rotation", "other", "starter", "rotation", "other"]


def test_the_level_table_sets_projected_beside_actual_for_those_who_stayed():
    d = reading_rows()
    lv = SE.level(d, FLOORS)
    assert set(lv) == {"QB", "WR"}
    st = d[(d["segment"] == "QB") & (d["share_l1"] >= 0.5)]
    cell = lv["QB"]["starter"]
    assert cell["n"] == len(st) and cell["actual"] == pytest.approx(st["y"].mean(), abs=1e-4)
    assert cell["stayed"] == pytest.approx(st["stay"].mean(), abs=1e-4)
    kept = st[st["stay"] == 1]
    assert cell["who_stayed"]["n"] == len(kept) and cell["who_stayed"]["actual"] == pytest.approx(kept["y"].mean(), abs=1e-4)
    # Who left had no share at the team he left in this made-up season; who stayed had more than the cell's mean.
    assert cell["who_did_not"]["actual"] == 0 and cell["who_stayed"]["actual"] > cell["actual"]
    # A projection is shown between 0 and 1, and its mean is taken that way.
    over = d.assign(prediction=5.0)
    assert SE.level(over, FLOORS)["QB"]["all"]["projected"] == 1.0
    # A cell under ten players is left out.
    assert "starter" not in SE.level(d[d["team"] == "Team 00"], FLOORS).get("QB", {})


def test_a_rooms_order_is_scored_inside_the_room_on_the_players_the_page_lists():
    d = reading_rows()
    r = SE.rooms(d, shown=8, boot=200)
    assert set(r) == {"QB", "WR"} and r["QB"]["rooms"] == 30 and r["QB"]["players"] == 150
    # The prediction orders a room better than last season's share here, by construction.
    assert r["QB"]["order_model"] > r["QB"]["order_last_season"] and r["QB"]["edge"]["ci90"][0] > 0
    assert r["QB"]["edge"]["est"] == pytest.approx(r["QB"]["order_model"] - r["QB"]["order_last_season"], abs=2e-4)
    # Only the first `shown` by projected share are ordered: with three shown, a room has three players.
    assert SE.rooms(d, shown=3, boot=50)["WR"]["players"] == 90
    # A room under the minimum is not scored, and fewer than ten rooms give no figure.
    assert SE.rooms(d[d["team"].isin(["Team 00", "Team 01"])], boot=50) == {}
    two = d[d.groupby(["team", "segment"]).cumcount() < 2]
    assert SE.rooms(two, boot=50) == {}
    # The same rooms give the same interval (a fixed seed).
    assert SE.rooms(d, boot=200) == r
    # The player listed first: what was projected for him and what he had.
    one = d[d["segment"] == "QB"].sort_values(["team", "prediction"], ascending=[True, False]).groupby("team").head(1)
    assert r["QB"]["listed_first"]["actual"] == pytest.approx(one["y"].mean(), abs=1e-4)
    assert r["QB"]["listed_first"]["projected"] == pytest.approx(one["prediction"].clip(0, 1).mean(), abs=1e-4)


def test_how_often_the_range_held_and_how_wide_it_was():
    d = reading_rows()
    table = {"QB": {"edges": [0.1, 0.3], "bands": [{"n": 1, "lo": -1.0, "hi": 1.0}] * 3},
             "WR": {"edges": [0.1, 0.2], "bands": [{"n": 1, "lo": 0.0, "hi": 0.0}] * 3}}
    h = SE.held(d, table, FLOORS)
    wr = d[d["segment"] == "WR"]
    exact = float((wr["y"] == wr["prediction"].clip(0, 1)).mean())
    # A range of the whole scale holds everything; a range of no width holds only an exact prediction.
    assert h["by_position"]["QB"] == 1.0 and h["by_position"]["WR"] == pytest.approx(exact, abs=1e-4)
    assert h["rows"] == len(d) and set(h["by_role"]) <= set(SE.ROLES)
    # A position the table lacks has no range and is not counted.
    assert SE.held(d, {"QB": table["QB"]}, FLOORS)["rows"] == int((d["segment"] == "QB").sum())


def test_a_reading_is_scored_as_the_component_test_scores_and_the_report_is_written_from_the_record():
    d = reading_rows()
    table = {s: {"edges": [0.1, 0.3], "bands": [{"n": 1, "lo": -0.2, "hi": 0.3}] * 3} for s in ("QB", "WR")}
    listed = pd.Series(True, index=d.index)
    r = SE.reading(d, BASE, 2025, FLOORS, {"from_earlier_seasons": table, "published": table}, listed)
    assert "passed" not in r and r["rows_scored"] == len(d) and set(r["baselines"]) == set(BASE)
    assert r["within"] > r["baselines"]["continues"]["within"] and r["baselines"]["continues"]["edge"]["ci90"][0] > 0
    same = {"here": SE.component(d[["entity", "segment", "prediction", *BASE, "y"]], BASE, 2025)}
    same["may"] = same["here"]
    view = {**r, "rows": len(d), "entered_by_the_date": 4, "entries_naming_a_program": 1, "not_in_the_may_reading": 0, "may_rows_not_here": 2,
            "rank_correlation_with_may_within_position": 0.95, "on_the_same_rows": same}
    record = {"season": 2025, "trials": 40, "seed": 1, "shown": 8, "fbs_programs": 30, "starter_floors": {k: list(v) for k, v in FLOORS.items()},
              "tables": {"from_earlier_seasons": "a", "published": "b"},
              "refit": {"as_of": "2024-12-03", "selected": [1, 2, 3], "same_trials_as_may": False, "games": {"last": "2024-11-30"}},
              "may": {**r, "selected": [2, 17, 21], "rehearsal_on_record_within": 0.5626},
              "dates": {"2024-12-03": {v: view for v in SE.VIEWS}, "2024-12-20": {v: view for v in SE.VIEWS}}}
    t = {"seasons": [2022, 2023, 2024], "rows": 100, "held_out": {"all": 0.79}}
    text = SE.report(record, t)
    assert text.startswith("# The share model read in December, scored on 2025") and "not the same three" in text
    assert text.count("| 2024-12-20 | no destination known |") >= 3 and f"{r['within']:.4f}" in text
    # Without the table from earlier seasons the report still writes, with the published table's column alone.
    record["tables"] = {"published": "b"}
    assert "Table from earlier seasons" not in SE.report(record, None)
