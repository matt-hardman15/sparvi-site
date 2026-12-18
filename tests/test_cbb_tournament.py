"""REV-8 Part A: the ratings' NCAA tournament field (/cbb/tournament/) follows its rule on the committed data, and each team
page's line agrees with it."""
from __future__ import annotations

import json
import re
import sys

import pytest

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "site" / "build"))
import cbb_teams as ct  # noqa: E402
import cbb_tournament as ctn  # noqa: E402

DATA = ROOT / "site" / "data" / "cbb"


@pytest.fixture(scope="module")
def f():
    return ctn.field(DATA)


def test_one_team_a_conference_then_the_best_of_the_rest(f):
    teams = list(f["teams"].values())
    confs = {t["conf"] for t in teams}
    leaders = [t for t in teams if t["how"] == "leader"]
    assert len(f["field"]) == ctn.FIELD_SIZE and len(leaders) == len(confs) == f["n_conf"]
    for t in leaders:          # the best-rated team in its conference
        assert t["rank"] == min(x["rank"] for x in teams if x["conf"] == t["conf"])
    at = [t for t in teams if t["how"] == "at-large"]
    out = [t for t in teams if t["how"] == "out"]
    assert len(at) == ctn.FIELD_SIZE - len(leaders) == f["n_at"]
    assert max(t["rank"] for t in at) < min(t["rank"] for t in out)       # no team out is rated above an at-large team
    assert sorted(t["k"] for t in at) == list(range(1, len(at) + 1))


def test_record_against_the_top_50_counts_finished_games_only(f):
    games = json.loads((DATA / "team_games.json").read_text(encoding="utf-8"))["teams"]
    top = {t["id"] for t in f["teams"].values() if t["rank"] <= ctn.TOP}
    for t in list(f["teams"].values())[:40]:
        g = [x for x in games.get(str(t["id"]), []) if x[4] == "final" and x[1] in top]
        assert t["top_w"] + t["top_l"] == len(g) and t["top_w"] == sum(x[5] > x[6] for x in g)
        assert t["top_w"] <= t["w"] and t["top_l"] <= t["l"]


def test_the_page_names_its_rule_and_fits_the_site_rules():
    (p,) = ctn.build(DATA)
    assert len(p["title"]) <= 60 - len(" – Sparvi") and 120 <= len(p["desc"]) <= 155
    assert "not a forecast of Selection Sunday" in p["body"] and "odds" not in p["body"].lower()
    assert "College basketball team rating v" in p["body"]
    links = set(re.findall(r'href="(/[^"#?]*)', p["body"]))
    assert len(links) >= 3
    slugs = {t["slug"] for t in json.loads((DATA / "ratings.json").read_text(encoding="utf-8"))["teams"]}
    for u in links:
        if u.startswith("/cbb/teams/"):
            assert u.split("/")[3] in slugs


def test_each_team_page_states_its_place_by_the_same_rule(f):
    pages = {p["path"].split("/")[-1]: p["body"] for p in ct.build(DATA)}
    for t in f["teams"].values():
        b = pages[t["slug"]]
        has = 'href="/cbb/tournament/"' in b
        if t["how"] == "leader":
            assert has and f"best-rated team in the {t['conf']}" in b
        elif t["how"] == "at-large":
            assert has and "as an at-large team" in b
        else:
            assert has == (t["k"] <= ctn.BUBBLE_OUT)


def test_no_files_no_page(tmp_path):
    assert ctn.field(tmp_path) is None and ctn.build(tmp_path) == [] and ctn.team_line(None, 1) == ""


def test_the_past_record_is_whole_and_leaves_the_test_season_alone():
    """REV-8: the history covers every main-bracket team of 2022 to 2025 once and never reads 2026, the coming tournament
    model's registered test (cbb/tournament/history.py reads through the development loader)."""
    h = json.loads((DATA / "tournament_history.json").read_text(encoding="utf-8"))
    n = len(h["seasons"])
    assert max(h["seasons"]) < 2026 and h["bracket_teams"] == 64 * n and h["bracket_games"] == 63 * n == h["rated_games"]
    b = h["bands"]
    assert sum(x["teams"] for x in b) == 64 * n and sum(x["won_one"] for x in b) == 32 * n
    assert sum(x["sweet16"] for x in b) == 16 * n and sum(x["final4"] for x in b) == 4 * n and sum(x["titles"] for x in b) == n
    src = (ROOT / "cbb" / "tournament" / "history.py").read_text(encoding="utf-8")
    assert "DevLoader()" in src and "Loader()" not in src.replace("DevLoader()", "")
    (p,) = ctn.build(DATA)
    assert 'id="history"' in p["body"] and f"won {h['higher_rated_won']} of {h['rated_games']} games" in p["body"]
