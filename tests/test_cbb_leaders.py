"""College basketball leaders pages (CBB-LEADERS): who qualifies, how a list is ranked, valid metadata, and links only
to pages that exist. The lists are worked out at build time from the players file the standing test bounds."""
from __future__ import annotations

import json
import re
import sys

import pytest

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "site" / "build"))
import cbb_conferences as cc  # noqa: E402
import cbb_leaders as cx  # noqa: E402
import cbb_teams as ct  # noqa: E402

DATA = ROOT / "site" / "data" / "cbb"
F = ct.F


def row(pid, name, g, minutes, pts, **kw):
    r = [0] * len(F)
    r[F["id"]], r[F["name"]], r[F["pos"]], r[F["g"]], r[F["min"]], r[F["pts"]] = pid, name, "G", g, minutes, pts
    for k, v in kw.items():
        r[F[k]] = v
    return r


def one(pid, name, g, minutes, pts, games=10, **kw):
    return {"p": row(pid, name, g, minutes, pts, **kw), "team": {"id": 1, "team": "Alpha", "slug": "alpha", "conf": "ACC"}, "games": games}


def test_a_player_qualifies_on_his_teams_games_and_the_statistics_minimum():
    pts, fg = cx.STATS["points"], cx.STATS["field-goal-percentage"]
    assert cx.qualifies(one(1, "A", 8, 200, 100), pts) and not cx.qualifies(one(1, "A", 7, 200, 100), pts)      # 75% of ten games
    assert not cx.qualifies(one(1, "A", 0, 0, 0, games=0), pts)
    assert cx.qualifies(one(1, "A", 10, 200, 100, fgm=40, fga=50), fg) and not cx.qualifies(one(1, "A", 10, 200, 100, fgm=39, fga=40), fg)   # four makes a team game


def test_ranking_is_best_first_and_level_figures_share_a_rank():
    players = [one(1, "Cy", 10, 300, 200), one(2, "Al", 10, 310, 251), one(3, "Bo", 10, 320, 251), one(4, "Di", 2, 60, 90), one(5, "Ed", 10, 100, 2004)]
    got = [(r, x["p"][F["name"]], round(v, 2)) for r, x, v in cx.ranked(players, cx.STATS["points"])]
    assert got == [(1, "Ed", 200.4), (2, "Bo", 25.1), (2, "Al", 25.1), (4, "Cy", 20.0)]      # Di has too few games; Bo before Al on minutes


def test_the_efficiency_figures_are_the_standard_ones():
    p = row(1, "A", 10, 300, 130, fgm=40, fga=100, tpm=20, tpa=50, ftm=30, fta=40, ast=30, tov=0)
    assert cx._efg(p) == pytest.approx(50.0) and cx._ts(p) == pytest.approx(100 * 130 / (2 * (100 + 0.44 * 40)))
    assert cx._ast_tov(p) == 30 and cx._efg(row(1, "A", 1, 1, 0)) == 0 and cx._ts(row(1, "A", 1, 1, 0)) == 0


@pytest.fixture(scope="module")
def built():
    return cx.build(DATA)


def test_one_page_a_statistic_and_an_index(built):
    if not (DATA / "team_players.json").exists():
        assert built == []
        return
    assert [p["path"] for p in built] == [*(cx.path(k) for k in cx.STATS), "cbb/leaders"]
    for p in built[:-1]:
        n = p["body"].count("<tr>") - 1
        assert 5 <= n <= cx.TOP and "To be listed a player needs" in p["body"] and "CollegeBasketballData.com" in p["body"], p["path"]
        ranks = [int(x) for x in re.findall(r"<tr><td>(\d+)</td>", p["body"])]
        assert ranks[0] == 1 and ranks == sorted(ranks) and len(ranks) == n, p["path"]
    assert all(f'href="/{cx.path(k)}/"' in built[-1]["body"] for k in cx.STATS)


def test_metadata_fits_the_site_rules(built):
    for p in built:
        assert 0 < len(p["title"]) <= ct.TITLE_BUDGET, p["title"]
        assert 120 <= len(p["desc"]) <= 155, (len(p["desc"]), p["desc"])
        assert p["h1"] and "<h1" not in p["body"] and len(re.findall(r'href="/[^"]+"', p["body"])) >= 3
    assert len({p["title"] for p in built}) == len(built) and len({p["desc"] for p in built}) == len(built)


def test_links_go_only_to_pages_that_exist(built):
    if not built:
        return
    teams = json.loads((DATA / "ratings.json").read_text(encoding="utf-8"))["teams"]
    urls = json.loads((DATA / "player_urls.json").read_text(encoding="utf-8")) if (DATA / "player_urls.json").exists() else {}
    known = ({f"/{ct.path(t['slug'])}/" for t in teams} | {f"/{cc.path(t['conf'])}/" for t in teams} | {f"/{p['path']}/" for p in built}
             | {f"/{ct.PLAYER_PREFIX}{v[-1]}/" for v in urls.values()}
             | {"/cbb/tools/team-ratings.html", "/cbb/conferences/", "/cbb/teams/"})
    for p in built:
        for href in re.findall(r'href="(/[^"]+)"', p["body"]):
            assert href in known, (p["path"], href)


def test_a_conference_page_names_its_leaders(built):
    if not built:
        return
    acc = next(p for p in cc.build(DATA) if p["path"] == cc.path("ACC"))["body"]
    assert '<h2 id="leaders">ACC leaders</h2>' in acc and acc.index('id="leaders"') < acc.index('id="among"')
    part = acc[acc.index('id="leaders"'):acc.index('id="among"')]
    assert all(f'href="/{cx.path(k)}/"' in part for k in cx.CONF_STATS) and part.count("; ") == len(cx.CONF_STATS) * (cx.CONF_TOP - 1)
    assert cx.conference_section([], {}, {}, "ACC") == ""
