"""HAB-6: /cbb/today/ shows the ledger's own morning forecasts, unchanged, and the last fully resolved day's results."""
from __future__ import annotations

import json
import re
import sys

import pandas as pd

from cbb.export_site_data import today_games
from sparvi import ledger
from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "site" / "build"))
import cbb_today as ctd  # noqa: E402

DATA = ROOT / "site" / "data" / "cbb"


def doc():
    return json.loads((DATA / "today.json").read_text(encoding="utf-8"))


def test_the_file_is_the_ledgers_forecasts_unchanged():
    d = doc()
    season = int(json.loads((DATA / "meta.json").read_text(encoding="utf-8"))["season"])
    forecasts, resolutions = ledger.read("cbb", season)
    by_id = {int(f["entity_id"]): f for f in forecasts if f.get("target") == "home_margin"}
    for g in d["games"] + d["last"]:
        f = by_id[g["id"]]
        assert (g["margin"], g["lo80"], g["hi80"], g["p_home"]) == (f["point"], f["lo80"], f["hi80"], f["detail"]["p_home"])
    assert all(by_id[g["id"]]["detail"]["game_day"] == d["day"] for g in d["games"])
    assert [g["tip"] for g in d["games"]] == sorted(g["tip"] for g in d["games"])
    res = {r["forecast_id"] for r in resolutions}
    day = [f for f in forecasts if f["detail"].get("game_day") == d["last_day"]]
    assert d["last_day"] < d["day"] and all(f["forecast_id"] in res for f in day)       # every game of that day is resolved


def test_rebuilding_the_file_for_its_day_gives_the_same_games():
    d = doc()
    slugs = {t["id"]: t["slug"] for t in json.loads((DATA / "ratings.json").read_text(encoding="utf-8"))["teams"]}
    season = int(json.loads((DATA / "meta.json").read_text(encoding="utf-8"))["season"])
    again = today_games(season, pd.Timestamp(d["day"]), slugs)
    assert [g["id"] for g in again["games"]] == [g["id"] for g in d["games"]] and again["last_day"] >= d["last_day"]


def test_the_page_reads_the_favorite_and_the_score_the_right_way_round():
    (p,) = ctd.build(DATA)
    assert len(p["title"]) <= 60 - len(" – Sparvi") and 120 <= len(p["desc"]) <= 155
    assert "odds" not in p["body"].lower() and "spread" not in p["body"].lower()
    for g in doc()["games"]:
        side, m, chance, lo, hi = ctd.fav(g)
        assert m >= 0 and chance >= 0.5 and lo <= m <= hi
    for g in doc()["last"]:
        a, h = (int(x) for x in ctd.score(g).split("–"))
        assert h - a == g["actual"]
    assert len(set(re.findall(r'href="(/[^"#?]*)', p["body"]))) >= 3
    assert p["body"].count("/cbb/tools/matchup.html?a=") == sum(1 for g in doc()["games"] if g["home_slug"] and g["away_slug"])


def test_a_day_without_games_says_so(tmp_path):
    d = {**doc(), "games": []}
    (tmp_path / "today.json").write_text(json.dumps(d), encoding="utf-8")
    (p,) = ctd.build(tmp_path)
    assert "No Division I games" in p["body"] and 'id="games"' not in p["body"]
    assert ctd.build(tmp_path / "none") == []
