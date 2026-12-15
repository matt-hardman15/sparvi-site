"""College basketball team pages (CBB-PAGES-1b): one page per team with its numbers on it, valid metadata, and links
only to pages that exist."""
from __future__ import annotations

import json
import re
import sys

import pytest

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "site" / "build"))
import cbb_teams as ct  # noqa: E402

DATA = ROOT / "site" / "data" / "cbb"


@pytest.fixture(scope="module")
def built():
    ratings = json.loads((DATA / "ratings.json").read_text(encoding="utf-8"))
    return ct.build(DATA), ratings["teams"], json.loads((DATA / "team_games.json").read_text(encoding="utf-8"))["teams"]


def test_one_page_per_team_and_an_index(built):
    pages, teams, _ = built
    paths = [p["path"] for p in pages]
    assert len(paths) == len(set(paths)) == len(teams) + 1 and "cbb/teams" in paths
    assert {p["path"] for p in pages[:-1]} == {f"cbb/teams/{t['slug']}" for t in teams}
    for t in teams:
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", t["slug"]), t["slug"]
    index = pages[-1]["body"]
    assert len(re.findall(r'<li><a href="/cbb/teams/[a-z0-9-]+/">', index)) == len(teams)


def test_metadata_fits_the_site_rules(built):
    pages, _, _ = built
    for p in pages:
        assert len(p["title"]) <= ct.TITLE_BUDGET, p["title"]
        assert 120 <= len(p["desc"]) <= 155, (p["path"], len(p["desc"]))
        assert p["h1"] and p["og"]["title"]
    assert len({p["title"] for p in pages}) == len(pages) and len({p["desc"] for p in pages}) == len(pages)


def test_summary_numbers_and_results_are_on_the_page(built):
    pages, teams, games = built
    by_path = {p["path"]: p for p in pages}
    n = len(teams)
    for t in teams:
        body = by_path[f"cbb/teams/{t['slug']}"]["body"]
        s = ct.summary(t, n, "x", "2026-11-24")
        for want in (f"{t['w']}–{t['l']}", ct.sgn(t["net"]), ct.ordinal(t["rank"])):
            assert want in s and want in body, (t["team"], want)
        for k in ("net", "off", "def"):
            assert f"<td>{ct.sgn(t[k])}</td>" in body
        g = games[str(t["id"])]
        won, lost = sum(x[4] == "final" and x[5] > x[6] for x in g), sum(x[4] == "final" and x[5] < x[6] for x in g)
        assert (won, lost) == (t["w"], t["l"]), t["team"]                      # the record is the results listed
        assert body.count("<td>W ") == won and body.count("<td>L ") == lost
        assert len(re.findall(r'href="/cbb/', body)) >= 3                       # internal links (PLAN-seo)


def test_every_link_goes_to_a_page_that_exists(built):
    pages, teams, _ = built
    import cbb_conferences as cc
    known = ({f"/cbb/teams/{t['slug']}/" for t in teams} | {"/cbb/teams/", "/cbb/tools/team-ratings.html", "/cbb/tools/team-ratings.html#method"}
             | {"/" + c["path"] + "/" for c in cc.build(DATA)})                    # CBB-CONF: each team links its conference's page
    for p in pages:
        for href in re.findall(r'href="(/[^"]*)"', p["body"]):
            assert href in known or re.fullmatch(r"/cbb/tools/matchup\.html\?a=[a-z0-9-]+", href), (p["path"], href)
        assert "<script" not in p["body"]


def test_a_game_without_a_score_or_a_non_division_i_opponent_is_shown_plainly():
    t = {"id": 1, "slug": "a", "team": "A & M", "conf": "X", "w": 1, "l": 0, "games": 1, "net": 2.0, "off": 1.5, "def": 0.5, "tempo": 68.0,
         "rank": 1, "off_rank": 1, "def_rank": 2}
    games = [["2026-11-03", None, "Small <College>", "H", "no score", None, None], ["2026-11-05", 2, "B", "N", "final", 70, 60],
             ["2026-12-01", 2, "B", "A", "postponed", None, None]]
    body = ct.body(t, games, {1: "a", 2: "b"}, [], 2, "2026–27", "2026-11-24")
    assert "Score not recorded" in body and "Small &lt;College&gt;" in body and "<a" not in body.split("Small")[1][:40]
    assert "W 70–60" in body and "Neutral" in body and "Postponed" in body and "A &amp; M" in body


def test_titles_name_the_team_its_ranking_and_the_season(built):
    pages, teams, _ = built
    label = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))["season_label"]
    by_path = {p["path"]: p for p in pages}
    for t in teams:
        p = by_path[f"cbb/teams/{t['slug']}"]
        assert p["title"].startswith(t["team"]) and label in p["title"], p["title"]
        assert p["desc"].startswith(t["team"]) and f"{t['w']}–{t['l']}" in p["desc"] and ct.ordinal(t["rank"]) in p["desc"], p["desc"]
    with_ranking = sum("ranking" in by_path[f"cbb/teams/{t['slug']}"]["title"] for t in teams)
    assert with_ranking >= 0.9 * len(teams), with_ranking                    # only the longest names fall back


def test_ap_rank_is_shown_beside_sparvis_and_labeled(built):
    """TRAFFIC-3: each team page carries the AP rank with its poll date beside Sparvi's rank, and one sentence comparing them."""
    pages, teams, _ = built
    ap_date = json.loads((DATA / "ratings.json").read_text(encoding="utf-8")).get("ap_date")
    assert ap_date and sum(t.get("ap") is not None for t in teams) >= 23
    by_path, n = {p["path"]: p for p in pages}, len(teams)
    for t in teams:
        p = by_path[f"cbb/teams/{t['slug']}"]
        line = re.search(r'<p class="rank-line">(.*?)</p>', p["body"]).group(1)
        assert f"Sparvi rating #{t['rank']} of {n}" in line and ct.day(ap_date) in line
        assert (f"AP #{t['ap']} " in line) if t.get("ap") else ("AP: not ranked" in line), line
        assert (f"No. {t['ap']} in the AP poll" in p["desc"]) if t.get("ap") else ("not in the AP Top 25" in p["desc"] or "AP" not in p["desc"])
        assert ct.poll_sentence(t, ap_date) and ct.e(ct.poll_sentence(t, ap_date)) in p["body"]
        assert "NET" not in p["title"] and "NET #" not in p["body"]             # the source has no NCAA NET ranking: none is claimed


def test_poll_sentence_by_rule():
    d = "2026-11-30"
    assert ct.poll_sentence({"ap": 4, "rank": 1}, d) == "The AP poll of November 30, 2026 ranks it 4th; Sparvi's net rating has it 1st, 3 places higher."
    assert ct.poll_sentence({"ap": 2, "rank": 3}, d).endswith("has it 3rd, 1 place lower.")
    assert ct.poll_sentence({"ap": 5, "rank": 5}, d).endswith("has it 5th, the same place.")
    assert ct.poll_sentence({"ap": None, "rank": 11}, d) == "It is not in the AP Top 25 of November 30, 2026; Sparvi's net rating has it 11th."
    assert ct.poll_sentence({"ap": None, "rank": 80}, d) == "It is not in the AP Top 25 of November 30, 2026."
    assert ct.poll_sentence({"ap": 3, "rank": 2}, None) == "" and ct.rank_line({"ap": 3, "rank": 2}, 365, None) == "Sparvi rating #2 of 365"
    assert ct.rank_line({"ap": 19, "rank": 12}, 365, d) == "AP #19 (Nov 30) · Sparvi rating #12 of 365"


def test_pages_build_before_the_first_poll(tmp_path):
    """No poll yet (October): no AP rank, no sentence, and the metadata still fits."""
    import shutil
    for f in DATA.glob("*.json"):
        shutil.copy(f, tmp_path / f.name)
    r = json.loads((tmp_path / "ratings.json").read_text(encoding="utf-8"))
    r["ap_date"] = None
    for t in r["teams"]:
        t["ap"] = None
    (tmp_path / "ratings.json").write_text(json.dumps(r), encoding="utf-8")
    for p in ct.build(tmp_path)[:-1]:
        assert "AP" not in p["body"].split("<h2>")[0] and "AP" not in p["desc"] and 120 <= len(p["desc"]) <= 155 and len(p["title"]) <= ct.TITLE_BUDGET
