"""CBB-PAGES-2: the live record is the ledger's resolved forecasts and nothing else, and its arithmetic is checked by hand."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from cbb import graded as G
from sparvi.config import ROOT


def forecast(game, day, point, base, p_home, total=140.0, kind="non-conference", neutral=False, version="1.0.0", half=12.0):
    return {"forecast_id": f"cbb-game-2027-{game}", "model_version": version, "entity_type": "game", "target": "home_margin",
            "point": point, "lo80": point - half, "hi80": point + half, "baselines": dict(zip(G.BASELINES, base, strict=True)),
            "detail": {"game_day": day, "game_type": kind, "neutral": neutral, "p_home": p_home, "total": total}}


def result(game, home, away, status="scored"):
    return {"forecast_id": f"cbb-game-2027-{game}", "status": status, "actual": home - away, "sample": f"{home}-{away}"}


FORECASTS = [
    forecast(1, "2026-11-28", 5.0, (4.0, 0.0, 3.0), 0.70),                               # home by 10: misses 5, 6, 10, 7
    forecast(2, "2026-11-28", -3.0, (-1.0, 2.0, 3.0), 0.40),                             # away by 5: misses 2, 4, 7, 8
    forecast(3, "2026-12-02", 8.0, (9.0, 12.0, 3.0), 0.80, kind="conference"),           # away by 6: misses 14, 15, 18, 9
    forecast(4, "2026-12-02", 0.0, (1.0, 1.0, 0.0), 0.50, kind="conference", neutral=True),   # home by 20, outside the range
    forecast(5, "2026-12-03", 2.0, (2.0, 2.0, 3.0), 0.55),                               # not played yet
    forecast(6, "2026-12-02", 1.0, (1.0, 1.0, 3.0), 0.52),                               # voided
]
RESULTS = [result(1, 80, 70), result(2, 60, 65), result(3, 70, 76), result(4, 90, 70), result(6, 0, 0, status="void")]


def test_only_scored_forecasts_are_graded_and_the_counts_say_what_was_left_out():
    d = G.frame(FORECASTS, RESULTS)
    assert list(d["id"]) == [f"cbb-game-2027-{g}" for g in (1, 2, 3, 4)]
    doc = G.document(FORECASTS, RESULTS, 2027)
    G.check(doc)
    assert (doc["games"], doc["days"], doc["forecasts"], doc["pending"], doc["voided"]) == (4, 2, 6, 1, 1)
    assert (doc["first"], doc["through"], doc["versions"]) == ("2026-11-28", "2026-12-02", ["1.0.0"])
    assert [(s["key"], s["group"], s["games"]) for s in doc["slices"]] == [
        ("all", "all", 4), ("2026-11", "month", 2), ("2026-12", "month", 2), ("non-conference", "type", 2), ("conference", "type", 2)]
    assert doc["slices"][1]["label"] == "November 2026" and all(s["thin"] for s in doc["slices"])


def test_the_averages_are_the_ones_worked_by_hand():
    a = G.document(FORECASTS, RESULTS, 2027)["slices"][0]
    assert (a["mae"], a["mae_ratings"], a["mae_prior"], a["mae_home"]) == (10.25, 11.0, 13.5, 11.0)      # (5+2+14+20)/4, ...
    assert a["edge_ratings"]["est"] == 0.75 and a["edge_prior"]["est"] == 3.25                            # baseline's miss minus ours
    assert a["edge_ratings"]["lo"] <= 0.75 <= a["edge_ratings"]["hi"]
    assert a["bias"] == pytest.approx((5 - 10 + -3 + 5 + 8 + 6 + 0 - 20) / 4)                             # forecast minus result
    assert a["inside80"] == 0.5                                                                           # games 1 and 2
    # favorites: home (.70) won; away (.60) won; home (.80) lost; an even forecast counts as the home side, which won
    assert a["fav_won"] == 0.75 and a["p_fav"] == pytest.approx((0.7 + 0.6 + 0.8 + 0.5) / 4)
    assert a["total_mae"] == pytest.approx((10 + 15 + 6 + 20) / 4)
    nov = G.document(FORECASTS, RESULTS, 2027)["slices"][1]
    assert nov["mae"] == 3.5 and nov["edge_home"] == {"est": 4.0, "lo": None, "hi": None}                 # one day: no range


def test_calibration_groups_by_the_favorites_chance_and_the_running_record_ends_at_the_whole():
    doc = G.document(FORECASTS, RESULTS, 2027)
    assert [(c["lo"], c["games"], c["won"]) for c in doc["calibration"]] == [(0.5, 1, 1.0), (0.6, 1, 1.0), (0.7, 1, 1.0), (0.8, 1, 0.0), (0.9, 0, None)]
    assert [(x["date"], x["games"], x["to_date"]["games"], x["to_date"]["mae"]) for x in doc["by_day"]] == [
        ("2026-11-28", 2, 2, 3.5), ("2026-12-02", 2, 4, 10.25)]


def test_a_score_that_does_not_give_the_margin_stops_the_grading():
    bad = [*RESULTS[:3], {**RESULTS[3], "sample": "70-90"}]
    with pytest.raises(ValueError, match="does not give its margin"):
        G.frame(FORECASTS, bad)


def test_the_line_is_two_averages_over_games_that_had_one_and_nothing_under_the_minimum():
    f = [forecast(g, f"2026-12-{1 + g % 5:02d}", 4.0, (4.0, 4.0, 3.0), 0.6) for g in range(100, 100 + G.THIN + 10)]
    r = [result(g, 70 + (g % 7), 66) for g in range(100, 100 + G.THIN + 10)]
    lines = pd.DataFrame({"game_id": range(100, 100 + G.THIN), "close_margin": 2.0})
    m = G.document(f, r, 2027, lines)["market"]
    d = G.frame(f, r)
    d = d[d["id"].str.rsplit("-", n=1).str[-1].astype(int) < 100 + G.THIN]       # the games with a line; the last ten have none
    assert m["games"] == G.THIN and m["share"] == round(G.THIN / (G.THIN + 10), 3)
    assert m["mae_line"] == round(float((d["margin"] - 2.0).abs().mean()), 3) and m["mae"] == round(float((d["margin"] - 4.0).abs().mean()), 3)
    e = m["forecast_minus_line"]
    assert e["est"] == pytest.approx(m["mae"] - m["mae_line"], abs=0.002) and e["lo"] <= e["est"] <= e["hi"]
    assert set(m) == {"games", "days", "share", "mae_line", "mae", "forecast_minus_line"}                 # nothing per game
    assert G.document(f, r, 2027, lines.head(G.THIN - 1))["market"] is None
    assert G.document(f, r, 2027)["market"] is None


def test_the_committed_record_is_the_ledgers():
    """The published file's counts and overall averages are what the committed ledger gives (the line's averages need
    the private lines table and are not recomputed here)."""
    from sparvi import ledger
    doc = json.loads((ROOT / "site/data/cbb/graded.json").read_text(encoding="utf-8"))
    f, r = ledger.read("cbb", doc["season"])
    made = {x["forecast_id"]: x for x in f}
    upto = [x for x in r if made[x["forecast_id"]]["detail"]["game_day"] <= doc["through"]]
    again = G.document(f, upto, doc["season"])
    assert (again["games"], again["days"], again["first"], again["through"]) == (doc["games"], doc["days"], doc["first"], doc["through"])
    assert again["slices"] == doc["slices"] and again["calibration"] == doc["calibration"] and again["by_day"] == doc["by_day"]
    text = json.dumps(doc)
    assert "entity_name" not in text and "sample" not in text and " vs. " not in text and " at " not in text     # no game is named
