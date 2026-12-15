"""College basketball conference pages (CBB-CONF): one page per conference with its standings and ratings, valid metadata,
records that follow from the published games, and links only to pages that exist."""
from __future__ import annotations

import json
import re
import sys

import pytest

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "site" / "build"))
import cbb_conferences as cc  # noqa: E402
import cbb_teams as ct  # noqa: E402

DATA = ROOT / "site" / "data" / "cbb"


@pytest.fixture(scope="module")
def built():
    teams = json.loads((DATA / "ratings.json").read_text(encoding="utf-8"))["teams"]
    return cc.build(DATA), teams, json.loads((DATA / "team_games.json").read_text(encoding="utf-8"))["teams"]


def test_one_page_per_conference_and_an_index(built):
    pages, teams, _ = built
    confs = {t["conf"] for t in teams}
    assert [p["path"] for p in pages][-1] == "cbb/conferences" and len(pages) == len(confs) + 1
    assert {p["path"] for p in pages[:-1]} == {cc.path(c) for c in confs} and len({cc.slug(c) for c in confs}) == len(confs)
    for c in confs:
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", cc.slug(c)), c
    index = pages[-1]["body"]
    assert len(re.findall(r'<a href="/cbb/conferences/[a-z0-9-]+/">', index)) == len(confs)


def test_metadata_fits_the_site_rules(built):
    pages, _, _ = built
    for p in pages:
        assert 0 < len(p["title"]) <= ct.TITLE_BUDGET, p["title"]
        assert 120 <= len(p["desc"]) <= 155, (p["path"], len(p["desc"]))
        assert p["h1"] and p["og"]["title"]
    assert len({p["title"] for p in pages}) == len(pages) == len({p["desc"] for p in pages}) == len({p["h1"] for p in pages})
    team_titles = {p["title"] for p in ct.build(DATA)}
    assert not team_titles & {p["title"] for p in pages}


def test_every_team_is_on_its_conference_page_once_with_its_numbers(built):
    pages, teams, games = built
    by_path = {p["path"]: p for p in pages}
    rec = cc.conference_records(teams, games)
    for t in teams:
        body = by_path[cc.path(t["conf"])]["body"]
        row = re.findall(rf'<tr><td class=l>\d+</td><td class=l><a href="/cbb/teams/{t["slug"]}/">[^<]+</a></td>(.*?)</tr>', body)
        assert len(row) == 1, t["team"]
        cells = re.findall(r"<td>(.*?)</td>", row[0])
        assert cells[:6] == [f"{rec[t['id']][0]}–{rec[t['id']][1]}", f"{t['w']}–{t['l']}", ct.sgn(t["net"]), str(t["rank"]), ct.sgn(t["off"]), ct.sgn(t["def"])], t["team"]
    for p in pages:
        assert len(re.findall(r'href="/cbb/', p["body"])) >= 3                       # internal links (PLAN-seo)


def test_every_link_is_to_a_page_that_is_built(built):
    pages, _, _ = built
    have = {"/" + p["path"] + "/" for p in pages} | {"/" + p["path"] + "/" for p in ct.build(DATA)}
    for p in [*pages, *ct.build(DATA)]:
        for href in re.findall(r'href="(/cbb/(?:teams|conferences)/[^"#?]*)"', p["body"]):
            assert href in have, (p["path"], href)
    team = next(p for p in ct.build(DATA) if p["path"] == "cbb/teams/duke")
    assert team["body"].count('href="/cbb/conferences/acc/"') == 2               # the line under the title and the conference's heading


def test_conference_wins_equal_conference_losses(built):
    _, teams, games = built
    rec = cc.conference_records(teams, games)
    for conf in {t["conf"] for t in teams}:
        ids = [t["id"] for t in teams if t["conf"] == conf]
        assert sum(rec[i][0] for i in ids) == sum(rec[i][1] for i in ids), conf


def _t(i, team, conf, rank, net, **kw):
    return {"id": i, "slug": team.lower(), "team": team, "conf": conf, "rank": rank, "net": net, "off": net / 2, "def": net / 2, "off_rank": rank,
            "def_rank": rank, "tempo": 68.0, "w": 3, "l": 1, "games": 4, "ap": None, **kw}


def test_records_count_only_final_games_between_members_and_standings_follow_them():
    teams = [_t(1, "Alpha", "X", 1, 20.0), _t(2, "Beta", "X", 2, 10.0), _t(3, "Gamma", "X", 3, 5.0), _t(4, "Delta", "Y", 4, 0.0)]
    g = lambda opp, st, pf, pa: ["2026-12-01", opp, "o", "H", st, pf, pa]            # noqa: E731
    games = {"1": [g(2, "final", 60, 70), g(4, "final", 90, 50), g(3, "scheduled", None, None), g(None, "final", 99, 40)],
             "2": [g(1, "final", 70, 60), g(3, "final", 66, 65)], "3": [g(2, "final", 65, 66), g(1, "scheduled", None, None)], "4": [g(1, "final", 50, 90)]}
    rec = cc.conference_records(teams, games)
    assert rec == {1: (0, 1), 2: (2, 0), 3: (0, 1), 4: (0, 0)}
    order = cc.standings(teams[:3], rec)
    assert [t["team"] for t in order] == ["Beta", "Alpha", "Gamma"]                  # level on record: the better rating first
    assert cc.lead_sentence(order, rec, "X") == "In conference play, Beta leads at 2–0."
    # Two members can meet in a game that is not a conference game (the source's mark, the row's eighth value): it is left out.
    marked = {"1": [[*g(2, "final", 60, 70), False], [*g(3, "final", 80, 70), True]], "2": [[*g(1, "final", 70, 60), False]], "3": [[*g(1, "final", 70, 80), True]]}
    assert cc.conference_records(teams[:3], marked) == {1: (1, 0), 2: (0, 0), 3: (0, 1)}
    none = {t["id"]: (0, 0) for t in teams}
    assert "has played a conference game yet" in cc.lead_sentence(cc.standings(teams[:3], none), none, "X")
    tie = {1: (1, 0), 2: (1, 0), 3: (1, 0), 5: (1, 0)}
    four = [*teams[:3], _t(5, "Eps", "X", 9, 1.0)]
    assert cc.lead_sentence(cc.standings(four, tie), tie, "X") == "In conference play, 4 teams lead at 1–0."
    assert cc.lead_sentence(cc.standings(teams[:2], tie), tie, "X") == "In conference play, Alpha and Beta lead at 1–0."


def test_conferences_rank_by_average_net_and_an_unlisted_one_keeps_its_name():
    teams = [_t(1, "Alpha", "New League", 1, 20.0), _t(2, "Beta", "New League", 9, -10.0), _t(3, "Gamma", "Metro", 3, 6.0)]
    every = cc.conferences(teams)
    assert [(c["conf"], c["rank"], c["top"]["team"]) for c in every] == [("Metro", 1, "Gamma"), ("New League", 2, "Alpha")]
    assert cc.name("New League") == "New League" and cc.path("New League") == "cbb/conferences/new-league"
    assert cc.name("Metro") == "MAAC" and cc.path("Metro") == "cbb/conferences/maac" and cc.path("A-10") == "cbb/conferences/atlantic-10"
    assert "5.0" in cc.summary(every[1], 365, 2, "2026–27") and "2nd of 2 conferences" in cc.summary(every[1], 365, 2, "2026–27")
