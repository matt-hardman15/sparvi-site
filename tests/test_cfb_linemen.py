"""Offensive linemen on the portal board (OL-PAGES): the listing's data on synthetic tables, never real data, and the
pages made from it."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "site" / "build"))
import cfb_players as CP  # noqa: E402

from cfb.portal import linemen as OL  # noqa: E402


def _roster(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["id", "team", "position", "year", "height", "weight"])


# ---- the listing -----------------------------------------------------------------------------------------------------
def test_roster_lines_are_one_a_season_and_team_with_a_size_only_where_a_lineman_could_have_it(monkeypatch):
    """A line is the season, the team, its level and the listed size; a size no lineman has (a height in centimeters, a
    weight of zero) is left out and the line kept; the roster's class year and position are not carried."""
    rosters = {2025: _roster([("1", "Alpha State", "OL", 1, 77, 290), ("2", "Gamma", "OL", 4, 190, 0)]),
               2026: _roster([("1", "Alpha State", "OL", 1, 77, 305), ("1", "Alpha State", "OL", 1, 77, 305), ("9", "Gamma", "QB", 2, 74, 210)])}
    monkeypatch.setattr(OL.M, "season", lambda L, s, as_of: {"roster": rosters.get(s, _roster([])), "conf": {}})
    monkeypatch.setattr(OL.LB, "tier", lambda team, s, conf: "FCS" if team == "Gamma" else "G5")
    got = OL.seasons(object(), 2027, "2026-12-04", {"1", "2"})
    assert got["1"] == [{"season": 2025, "team": "Alpha State", "lvl": "G5", "ht": 77, "wt": 290},
                        {"season": 2026, "team": "Alpha State", "lvl": "G5", "ht": 77, "wt": 305}]
    assert got["2"] == [{"season": 2025, "team": "Gamma", "lvl": "FCS"}]


def test_the_listing_marks_its_loader_live_asks_for_linemen_and_is_empty_without_entrants(monkeypatch):
    seen = {}

    class L:
        pass

    def entrants(L, t, as_of, positions):
        seen.update(live=getattr(L, "_fit_live", False), positions=positions)
        return pd.DataFrame()
    monkeypatch.setattr(OL.SP, "entrants", entrants)
    assert OL.rows(L(), 2027, "2026-12-04") == [] and seen == {"live": True, "positions": ("OT", "IOL")}


def test_the_file_gives_each_player_a_path_and_seasons_left(tmp_path, monkeypatch):
    from cfb.portal import eligibility as EL
    rows = [{"id": "1", "name": "Otto Wall", "pos": "OT", "exp": 3, "seasons": []}, {"id": "2", "name": "Gus Pull", "pos": "IOL", "exp": 4, "seasons": []}]
    monkeypatch.setattr(OL, "rows", lambda L, t, as_of: rows)
    monkeypatch.setattr(EL, "confirmed", lambda t: {"2": 2})
    urls = tmp_path / "player_urls.json"
    urls.write_text(json.dumps({"900": ["avery-stone-900"]}), encoding="utf-8")
    doc = OL.document(object(), 2027, "2026-12-04", urls)
    assert doc["window"] == 2027 and doc["as_of"] == "2026-12-04" and doc["positions"] == ["OT", "IOL"] and "numbers" not in doc
    a, b = doc["players"]
    assert (a["left"], a.get("left_by"), a["url"]) == (2, None, "otto-wall-1") and (b["left"], b["left_by"], b["url"]) == (2, "hand", "gus-pull-2")
    assert json.loads(urls.read_text(encoding="utf-8")) == {"1": ["otto-wall-1"], "2": ["gus-pull-2"], "900": ["avery-stone-900"]}     # the registry only grows


# ---- the pages -------------------------------------------------------------------------------------------------------
def _tackle(**kw) -> dict:
    d = {"id": "800", "name": "Otto Wall", "pos": "OT", "from": "Alpha State", "lvl": "G5", "ht": 77, "wt": 305, "exp": 3, "left": 2, "dest": None,
         "entered": "2026-12-02", "st": "portal", "url": "otto-wall-800",
         "seasons": [{"season": 2025, "team": "Alpha State", "lvl": "G5", "ht": 77, "wt": 290},
                     {"season": 2026, "team": "Alpha State", "lvl": "G5", "ht": 77, "wt": 305}]}
    d.update(kw)
    return d


def _guard(**kw) -> dict:
    d = {"id": "801", "name": "Gus Pull", "pos": "IOL", "from": "Gamma", "lvl": "FCS", "ht": None, "wt": None, "exp": 4, "left": 1, "left_by": "hand",
         "dest": "Alpha State", "entered": "2026-12-03", "st": "portal", "url": "gus-pull-801",
         "seasons": [{"season": 2026, "team": "Gamma", "lvl": "FCS"}]}
    d.update(kw)
    return d


def _site(tmp_path: Path, linemen: list[dict], window: int = 2027) -> Path:
    from test_cfb_player_pages import _player
    from test_cfb_player_pages import _site as base
    data = base(tmp_path, [_player()])
    (data / "portal" / "index.json").write_text(json.dumps({"windows": [{"window": 2027, "as_of": "2026-12-04", "opens": "2027-01", "players": 4}]}), encoding="utf-8")
    (data / "portal" / f"linemen_{window}.json").write_text(json.dumps(
        {"window": window, "as_of": "2026-12-04", "positions": ["OT", "IOL"], "players": linemen}), encoding="utf-8")
    return data


def _numbers(text: str) -> set[str]:
    return {x.rstrip(",.") for x in re.findall(r"\d[\d,]*\.?\d*", text)}


def test_the_summary_takeaway_title_and_description_say_who_he_is_and_that_there_are_no_statistics():
    p = {**_tackle(), "window": 2027}
    s = CP.ol_summary(p)
    assert s == ("Otto Wall is an offensive tackle from Alpha State (Group of Five), listed at 6'5\", 305 pounds. He entered the transfer portal on "
                 "December 2, 2026. He has been on Alpha State's roster in 2025 and 2026. The record has no statistics for offensive linemen.")
    t = CP.ol_takeaway(p)
    assert t == ("The record has no statistics for an offensive lineman, so this page cannot say how he played. His listed weight went from 290 "
                 "pounds in 2025 to 305 in 2026, and he has 2 seasons left by an estimate.")
    assert _numbers(t) <= {"290", "2025", "305", "2026", "2"}
    same = {**p, "seasons": [{**x, "wt": 305} for x in p["seasons"]]}                        # no change: the size itself
    assert "how he played. He is listed at 6'5\", 305 pounds, and he has 2 seasons left by an estimate." in CP.ol_takeaway(same)
    g = {**_guard(), "window": 2027}
    assert CP.ol_takeaway(g) == "The record has no statistics for an offensive lineman, so this page cannot say how he played. He has committed to Alpha State."
    bare = {**g, "dest": None, "left": None}                                                 # nothing else on record: the first sentence alone
    assert CP.ol_takeaway(bare) == "The record has no statistics for an offensive lineman, so this page cannot say how he played."
    assert "Gus Pull is an interior offensive lineman from Gamma (FCS)." in CP.ol_summary(g)        # no size: none said
    title, desc = CP.ol_titles(p, False, True)
    assert title == "Otto Wall transfer portal: size and status" and "stats" not in title and 120 <= len(desc) <= 155 and "6 ft 5 in, 305 pounds" in desc
    assert CP.ol_titles(p, False, False)[0] == "Otto Wall, Alpha State OT: 2027 transfer portal"
    assert 120 <= len(CP.ol_titles(g, True, True)[1]) <= 155 and CP.ol_titles(g, True, True)[0].startswith("Gus Pull (Gamma) transfer portal")
    two = {**p, "seasons": [{"season": 2024, "team": "Gamma", "lvl": "FCS"}, *p["seasons"]]}
    assert "on a roster in 3 seasons on record, at Gamma and Alpha State" in CP.ol_summary(two)


def test_a_lineman_gets_a_page_of_his_rosters_with_no_grade_and_a_row_with_no_compare_tick(tmp_path):
    data = _site(tmp_path, [_tackle(), _guard()])
    pages = {p["path"]: p for p in CP.build(data)}
    a, b = pages["cfb/players/otto-wall-800"], pages["cfb/players/gus-pull-801"]
    assert a["h1"] == "Otto Wall" and not a["noindex"] and b["noindex"]                      # one roster line and no size: not indexed
    body = a["body"]
    assert "<h2>Rosters by season</h2>" in body and "Listed weight" in body and "290 lb" in body and "305 lb" in body
    assert "no snaps, starts, pressures allowed or run-blocking figures" in body and "nothing here is ranked, projected or compared" in body
    assert "percentile" not in body and "Compare" not in body and 'href="/cfb/players/?side=o"' in body
    assert body.count('href="/cfb/') >= 4 and "Seasons left (estimate)" in body and "Seasons left (from a public report)" in b["body"]
    assert a["og"]["stats"] == [("Height", "6'5\""), ("Weight", "305 lb")] and b["og"]["stats"] == []
    idx = pages["cfb/players"]["body"]
    assert '<tr data-side="o" data-cmp="0" data-cur="1" data-path="otto-wall-800">' in idx and '<td data-k="04">OT</td>' in idx and '<td data-k="05">IOL</td>' in idx
    assert "1 quarterbacks, running backs, receivers and tight ends, and 2 offensive linemen in the" in idx
    assert idx.count('data-cmp="0"') == 2                                                    # the skill players' rows keep their tick
    js = (ROOT / "site" / "assets" / "js" / "portal-index.js").read_text(encoding="utf-8")
    assert 'r.dataset.cmp === "0"' in js


def test_a_team_page_lists_its_linemen_after_the_rest_of_the_offense_and_says_so(tmp_path):
    data = _site(tmp_path, [_tackle(), _guard()])
    (data / "teams.json").write_text(json.dumps([{"id": "Alpha State", "slug": "alpha-state"}, {"id": "Beta Tech", "slug": "beta-tech"},
                                                 {"id": "Gamma", "slug": "gamma"}]), encoding="utf-8")
    b = CP.team_sections(data)
    a = b["alpha-state"]
    assert "Leaving (2)" in a and "Committed here (1)" in a and a.index("Sam O") < a.index("Otto Wall")
    assert '<a href="/cfb/players/otto-wall-800/">Otto Wall</a> <span class="muted">OT</span>' in a
    assert "receivers and tight ends and offensive linemen only" in a and "Leaving (1)" in b["gamma"]
    (data / "portal" / "defense_2027.json").write_text(json.dumps({"window": 2027, "as_of": "2026-12-04", "groups": ["LB"], "players": [
        {"id": "900", "name": "Avery Stone", "grp": "LB", "room": "LB", "pos": "LB", "from": "Alpha State", "lvl": "G5", "seasons": [], "dest": None}]}), encoding="utf-8")
    a = CP.team_sections(data)["alpha-state"]
    assert "receivers and tight ends, offensive linemen and defenders only" in a and a.index("Otto Wall") < a.index("Avery Stone")
    assert CP.redirects(data) == {} or all("otto-wall-800" not in k for k in CP.redirects(data))


# ---- the standing test -----------------------------------------------------------------------------------------------
def test_the_standing_test_passes_a_real_looking_file_and_fails_each_doctored_one():
    from plausibility import cfb as PC
    doc = {"window": 2027, "as_of": "2026-12-04", "positions": ["OT", "IOL"], "players": [_tackle(), _guard()]}
    urls = {"800": ["o-wall-800", "otto-wall-800"], "801": ["gus-pull-801"]}
    assert PC.lineman_problems(doc, 2027, urls) == ([], 2)

    def line(**kw) -> dict:
        t = _tackle()
        return {**doc, "players": [{**t, "seasons": [t["seasons"][0], {**t["seasons"][1], **kw}]}, _guard()]}
    doctored = {
        "a weight no lineman has": line(wt=150), "a height in centimeters": line(ht=196), "half a pound": line(wt=305.5),
        "a season outside the page's": line(season=2020), "a statistic on a roster line": line(snaps=640), "a level there is not": line(lvl="D2"),
        "the same season and team twice": {**doc, "players": [_tackle(seasons=[_tackle()["seasons"][1]] * 2), _guard()]},
        "seasons out of order": {**doc, "players": [_tackle(seasons=_tackle()["seasons"][::-1]), _guard()]},
        "a grade on the row": {**doc, "players": [_tackle(grade=71.5), _guard()]}, "a size on the row no lineman has": {**doc, "players": [_tackle(wt=150), _guard()]},
        "guards before tackles": {**doc, "players": doc["players"][::-1]}, "one player twice": {**doc, "players": [_tackle(), _tackle(), _guard()]},
        "another position": {**doc, "players": [_tackle(pos="TE"), _guard()]}, "a path the registry does not hold": {**doc, "players": [_tackle(url="o-wall-800"), _guard()]},
        "announced and filed": {**doc, "players": [_tackle(st="announced", ann="2026-12-01"), _guard()]}, "nine seasons left": {**doc, "players": [_tackle(left=9), _guard()]},
        "another window's file": {**doc, "window": 2026},
        "a statistic on a declared lineman": {**doc, "declared": [{"name": "Dan Draft", "pos": "OG", "from": "Alpha", "day": None, "snaps": 700}]},
        "a declared lineman who is on the listing": {**doc, "declared": [{"name": _tackle()["name"], "pos": "OT", "from": _tackle()["from"], "day": None}]},
        "declared linemen out of order": {**doc, "declared": [{"name": "Zed", "pos": "C", "from": "Beta", "day": None},
                                                              {"name": "Dan Draft", "pos": "OG", "from": "Alpha", "day": None}]},
        "an empty list of declared linemen": {**doc, "declared": []},
    }
    for what, d in doctored.items():
        assert PC.lineman_problems(d, 2027, urls)[0], what


class _Path:
    def exists(self):
        return True


class _Table:
    path = _Path()


class _DeclaredLoader:
    def __init__(self, rows):
        self.rows, self.tables = rows, {"players_declared_2027": ("cfb", _Table())}

    def load(self, name, as_of, columns=None):
        return pd.DataFrame(self.rows, columns=["season", "source", "source_id", "name", "position", "school", "class_year", "status", "announced"])


def test_declared_linemen_are_named_by_program_with_no_statistic_and_never_twice(monkeypatch):
    """Dec 14 2026: the file names the offensive linemen at FBS programs who have declared for the draft. Not a player at
    another position, not one who is only returning, not one at a school outside FBS, and not one the listing already has."""
    from plausibility import cfb as PC
    monkeypatch.setattr(OL.M, "live", lambda loader: loader)
    monkeypatch.setattr(OL.M, "season", lambda loader, s, as_of: {"conf": {"Alpha": "SEC", "Beta": "MAC"}})
    rows = [(2027, "pfn", "1", "Dan Draft", "OG", "Beta", "JR", "declared", "2026-12-10"), (2027, "pfn", "2", "Cy Center", "c", "Alpha", "JR", "declared", None),
            (2027, "pfn", "3", "Wes Wideout", "WR", "Alpha", "JR", "declared", "2026-12-09"), (2027, "pfn", "4", "Stan Stays", "OT", "Alpha", "JR", "returning", None),
            (2027, "pfn", "5", "Fred Fcs", "OT", "Gamma", "SR", "declared", None), (2027, "pfn", "6", "OTTO WALL JR.", "OT", "Alpha", "JR", "declared", None),
            (2027, "nfl", "7", "Ned Nfl", "OT", "Alpha", "JR", "declared", None)]
    listed = [{"id": "800", "name": "Otto Wall", "from": "Alpha"}]
    went = OL.declared(_DeclaredLoader(rows), 2027, pd.Timestamp("2026-12-14"), listed)
    assert went == [{"name": "Cy Center", "pos": "C", "from": "Alpha", "day": None}, {"name": "Dan Draft", "pos": "OG", "from": "Beta", "day": "2026-12-10"}]
    assert OL.declared(type("L", (), {"tables": {}})(), 2027, pd.Timestamp("2026-12-14"), listed) == []          # no table on this machine
    doc = {"window": 2027, "as_of": "2026-12-14", "positions": ["OT", "IOL"], "players": [_tackle(), _guard()], "declared": went}
    assert PC.lineman_problems(doc, 2027, {"800": ["o-wall-800", "otto-wall-800"], "801": ["gus-pull-801"]}) == ([], 2)
