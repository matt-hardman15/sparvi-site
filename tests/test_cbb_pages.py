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
             | {"/" + c["path"] + "/" for c in cc.build(DATA)}                     # CBB-CONF: each team links its conference's page
             | {"/cbb/tournament/"})                                               # REV-8: a team in or near the ratings' field
    import cbb_schedule as cs
    known |= {"/" + c["path"] + "/" for c in cs.build(DATA)}                       # CBB-SOS: each team's schedule line links the page
    known |= {"/cbb/nonconference-record/", "/cbb/close-games/"}                                          # CBB-NONCONF: each team's New Year's line links the article
    known |= {"/" + c["path"] + "/#race" for c in cc.build(DATA)}                  # CBB-CONF-RACE: the title race on its conference's page
    urls = DATA / "player_urls.json"                 # CBB-PLAYERS: a player with a page is linked from his team's table
    if urls.exists():
        known |= {f"/cbb/players/{v[-1]}/" for v in json.loads(urls.read_text(encoding="utf-8")).values()}
    for p in pages:
        for href in re.findall(r'href="(/[^"]*)"', p["body"]):
            assert href in known or re.fullmatch(r"/cbb/tools/matchup\.html\?a=[a-z0-9-]+(&amp;b=[a-z0-9-]+&amp;site=[abn])?", href), (p["path"], href)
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
    assert ct.poll_sentence({"ap": 4, "rank": 1}, d) == "The AP poll of November 30, 2026 ranks it 4th; the Sparvi Rating has it 1st, 3 places higher."
    assert ct.poll_sentence({"ap": 2, "rank": 3}, d).endswith("has it 3rd, 1 place lower.")
    assert ct.poll_sentence({"ap": 5, "rank": 5}, d).endswith("has it 5th, the same place.")
    assert ct.poll_sentence({"ap": None, "rank": 11}, d) == "It is not in the AP Top 25 of November 30, 2026; the Sparvi Rating has it 11th."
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


# ---- CBB-ROSTER: the players on a team page ----
FIELDS = ["id", "name", "pos", "g", "gs", "min", "pts", "reb", "ast", "stl", "blk", "tov", "fgm", "fga", "tpm", "tpa", "ftm", "fta"]


def _player(**kw) -> list:
    base = {"id": 1, "name": "Al <Ace>", "pos": "G", "g": 10, "gs": 10, "min": 320, "pts": 172, "reb": 41, "ast": 55, "stl": 12, "blk": 2, "tov": 20,
            "fgm": 60, "fga": 130, "tpm": 22, "tpa": 61, "ftm": 30, "fta": 36}
    return [{**base, **kw}[k] for k in FIELDS]


def test_the_players_table_gives_each_players_line_per_game_and_leaves_thin_percentages_out():
    big = _player(id=2, name="Bo Big", pos=None, min=250, pts=90, reb=95, ast=10, fgm=40, fga=70, tpm=0, tpa=2, ftm=10, fta=9 + 1)
    sub = _player(id=3, name="Cy Sub", g=2, gs=0, min=9, pts=14, reb=1, ast=9, fgm=6, fga=7, tpm=2, tpa=3, ftm=0, fta=0)
    h = ct.players_html([_player(), big, sub], "2026-12-06")
    assert h.startswith('<h2 id="players">Players</h2><p>Per game: Al &lt;Ace&gt; leads the team with 17.2 points and 5.5 assists; '
                        "Bo Big leads the team with 9.5 rebounds.</p>")                      # Cy Sub's 7.0 points in two games lead nothing
    assert ("<td class=l>Al &lt;Ace&gt;</td><td class=l>G</td><td>10</td><td>10</td><td>32.0</td><td>17.2</td><td>4.1</td><td>5.5</td>"
            "<td>46.2%</td><td>36.1%</td><td>83.3%</td>") in h
    row = h[h.index("Bo Big"):h.index("Cy Sub")]
    assert "<td>—</td>" in row and "57.1%" in row and "100.0%" in row and row.count("—") == 2      # no position, and 2 threes tried is too few
    assert "through December 6, 2026" in h and "left out under 10 attempts" in h and "more" not in h.split("most minutes first")[1][:20]
    many = [_player(id=k, name=f"P{k:02d}", min=400 - k) for k in range(1, 19)]
    assert ct.players_html(many, "2026-12-06").count("<tr>") == 1 + ct.PLAYERS_SHOWN and "(3 more have played)" in ct.players_html(many, "2026-12-06")
    assert ct.players_html([], "2026-12-06") == "" and ct.players_html(None, "2026-12-06") == ""


def test_a_team_page_has_its_players_between_the_ratings_and_the_results():
    t = {"id": 7, "slug": "alpha", "team": "Alpha", "conf": "ACC", "w": 1, "l": 0, "games": 1, "net": 5.0, "off": 3.0, "def": 2.0, "tempo": 68.0,
         "rank": 10, "off_rank": 12, "def_rank": 9, "ap": None}
    games = [["2026-11-10", None, "Beta", "H", "final", 80, 70]]
    b = ct.body(t, games, {}, [], 365, "2026–27", "2026-12-06", None, [_player()])
    assert b.index("<h2>Ratings</h2>") < b.index('<h2 id="players">Players</h2>') < b.index("<h2>Results (1–0)</h2>")
    assert "Players</h2>" not in ct.body(t, games, {}, [], 365, "2026–27", "2026-12-06", None, None)       # no file yet: the page as before


def test_the_export_adds_up_each_players_games_before_the_day():
    import pandas as pd

    from cbb import export_site_data as X
    cols = ["gameId", "teamId", "startDate", "player_athleteId", "player_name", "player_position", "player_starter", *X._PLAYER_SUMS.values()]

    def line(game, day, team, pid, name, pos, start, minutes, pts, fgm, fga, tpm, tpa, ftm, fta):
        v = dict.fromkeys(cols, 0.0)
        v.update(gameId=game, teamId=team, startDate=f"{day}T23:00:00.000Z", player_athleteId=pid, player_name=name, player_position=pos,
                 player_starter=start, player_minutes=minutes, player_points=pts, player_fieldGoals_made=fgm, player_fieldGoals_attempted=fga,
                 player_threePointFieldGoals_made=tpm, player_threePointFieldGoals_attempted=tpa, player_freeThrows_made=ftm,
                 player_freeThrows_attempted=fta)
        return v
    rows = [line(1, "2026-11-10", 7, 11, "Al Ace", "G", True, 30.0, 20, 7, 15, 2, 6, 4, 5), line(2, "2026-11-14", 7, 11, "Al Ace", "G", None, 34.4, 12, 5, 11, 1, 4, 1, 2),
            line(1, "2026-11-10", 7, 12, "Bo Big", "", False, 12.0, 4, 2, 3, 0, 0, 0, 0), line(1, "2026-11-10", 7, 13, "Dee Dnp", "F", False, 0.0, 0, 0, 0, 0, 0, 0, 0),
            line(3, "2026-12-07", 7, 11, "Al Ace", "G", True, 35.0, 30, 10, 20, 5, 9, 5, 5),          # the day itself: not counted yet
            line(1, "2026-11-10", 99, 55, "Not D1", "G", True, 30.0, 9, 3, 9, 1, 2, 2, 2)]

    class L:
        def load(self, name, as_of, columns=None):
            assert name == "cbb_player_games_2027"
            return pd.DataFrame(rows + rows[:1])[columns]                                      # a repeated line is counted once
    out = X.team_players(L(), 2027, pd.Timestamp("2026-12-09"), pd.DataFrame({"id": [7, 8]}), pd.Timestamp("2026-12-07"))
    assert out == {7: [[11, "Al Ace", "G", 2, 1, 64, 32, 0, 0, 0, 0, 0, 12, 26, 3, 10, 5, 7], [12, "Bo Big", None, 1, 0, 12, 4, 0, 0, 0, 0, 0, 2, 3, 0, 0, 0, 0]], 8: []}


def test_the_next_game_links_its_opponent_and_the_matchup_set_to_that_game():
    """HAB-3: the first scheduled game against a Division I team; none when the next opponents are outside it."""
    t = {"id": 1, "slug": "a", "team": "A", "conf": "X"}
    ahead = [["2026-12-20", None, "Small College", "H", "scheduled", None, None], ["2026-12-22", 2, "B", "A", "postponed", None, None],
             ["2026-12-28", 2, "B", "A", "scheduled", None, None]]
    line = ct.next_game(t, ahead, {1: "a", 2: "b"})
    assert line.startswith('<p class="next-step"><strong>Next game:</strong> Dec 28 against <a href="/cbb/teams/b/">B</a>, away.')
    assert 'href="/cbb/tools/matchup.html?a=a&amp;b=b&amp;site=b"' in line
    assert ct.next_game(t, ahead[:2], {1: "a", 2: "b"}) == ""


def test_a_team_page_says_its_record_by_site_its_run_and_its_best_and_worst_result():
    """REV-18d: from the team's own results, with each opponent's rank as it stands. Games without a score don't count,
    a run under three isn't called one, and a team with one loss has an only loss, not a worst one."""
    g = [["2026-11-03", 2, "Beta <U>", "H", "final", 80, 70, False], ["2026-11-07", 3, "Gamma", "A", "final", 60, 75, False],
         ["2026-11-10", 9, "Nowhere", "H", "final", 90, 50, False], ["2026-11-14", 4, "Delta", "N", "final", 70, 65, False],
         ["2026-11-18", 2, "Beta <U>", "A", "final", 71, 66, False], ["2026-11-21", 4, "Delta", "H", "no score", None, None, False]]
    line = ct.results_line(g, {2: "beta", 3: "gamma", 4: "delta"}, {2: 40, 3: 7, 4: 12})
    assert line.startswith('<p class="team-form">It is 2–0 at home, 1–1 away and 1–0 on neutral courts. It has won its last 3. ')
    assert ('Its best win by the opponent’s rating is over <a href="/cbb/teams/delta/">Delta</a> (now 12th in the Sparvi Rating), 70–65 on a neutral court on Nov 14.'
            in line)
    assert 'Its only loss is to <a href="/cbb/teams/gamma/">Gamma</a> (now 7th in the Sparvi Rating), 60–75 away on Nov 7.</p>' in line
    assert "Nowhere" not in line                                             # an opponent outside Division I has no rank
    assert ct.results_line(g[:3], {}, {}) == ""                              # under four finished games
    plain = ct.results_line(g, {}, None)
    assert "best win" not in plain and "It has won its last 3." in plain     # no ranks: the record and the run only
    lost = [[d, 2, "Beta", "A", "final", 50, 60, False] for d in ("2026-11-03", "2026-11-05", "2026-11-08", "2026-11-11")]
    assert "It is 0–4 away. It has lost every game. Its worst loss by the opponent’s rating is to" in ct.results_line(lost, {2: "beta"}, {2: 40})
    pages = [p for p in ct.build(DATA) if p["path"] != "cbb/teams"]
    assert sum('class="team-form"' in p["body"] for p in pages) > 0.9 * len(pages)


def test_newyear_line_says_where_record_and_rating_place_a_team():
    """CBB-NONCONF: nothing without the file or the team; the band's own number and direction; the day it describes."""
    band = lambda m: {"d_conf_margin": m}  # noqa: E731
    doc = {"gap": 3, "fit_label": "2021–22 to 2024–25", "bands": {"fit": [band(-1.87), band(-0.13), band(2.58)]},
           "now": {"through": "2026-12-28", "frozen": False, "teams": [
               {"slug": "alpha", "conf": "Big A", "rec_rank": 1, "rate_rank": 12, "of": 14, "gap": 9.5},
               {"slug": "beta", "conf": "Big A", "rec_rank": 9, "rate_rank": 2, "of": 14, "gap": -7.0},
               {"slug": "gamma", "conf": "Big A", "rec_rank": 4, "rate_rank": 5, "of": 14, "gap": 1.0}]}}
    a = ct.newyear_line(doc, {"slug": "alpha", "team": "Alpha"})
    assert "Through December 28, 2026" in a and "<strong>1st</strong> of 14 in the Big A" in a and "<strong>12th</strong>" in a
    assert "3 or more places higher" in a and "1.9 points a game below" in a and "/cbb/nonconference-record/" in a
    b = ct.newyear_line(doc, {"slug": "beta", "team": "Beta"})
    assert "3 or more places lower" in b and "2.6 points a game above" in b
    g = ct.newyear_line(doc, {"slug": "gamma", "team": "Gamma"})
    assert "<strong>5th</strong>, within 2 places of each other" in g and "points a game" not in g
    doc["now"]["frozen"] = True
    assert ct.newyear_line(doc, {"slug": "alpha", "team": "Alpha"}).startswith("<p>On New Year’s morning, Alpha's record ranked it")
    assert ct.newyear_line(None, {"slug": "alpha", "team": "Alpha"}) == "" and ct.newyear_line(doc, {"slug": "new", "team": "New"}) == ""


def test_close_line_gives_the_record_and_what_a_record_like_it_has_meant():
    """CBB-CLOSE: a team's close-game record with the article's finding for teams like it; nothing without a close game."""
    band = lambda b, a: {"before": {"share": b}, "after": {"share": a}}  # noqa: E731
    doc = {"close": 5, "fit_label": "2021–22 to 2024–25", "bands": {"fit": [band(0.828, 0.543), band(0.502, 0.497), band(0.173, 0.475)]},
           "now": {"through": "2026-12-30", "min": 3, "teams": [{"slug": "alpha", "cw": 5, "cl": 1}, {"slug": "beta", "cw": 0, "cl": 4},
                                                              {"slug": "gamma", "cw": 2, "cl": 2}, {"slug": "delta", "cw": 2, "cl": 0}, {"slug": "none", "cw": 0, "cl": 0}]}}
    a = ct.close_line(doc, {"slug": "alpha", "team": "Alpha"})
    assert a.startswith("<p>Through December 30, 2026, Alpha is <strong>5–1</strong> in games decided by 5 points or fewer.")
    assert "had won 83% of their close games by February 1 won 54% of them from then on" in a and 'href="/cbb/close-games/"' in a
    assert "had won 17% of their close games by February 1 won 48%" in ct.close_line(doc, {"slug": "beta", "team": "Beta"})
    for slug in ("gamma", "delta"):                                    # in between, or too few close games to place
        line = ct.close_line(doc, {"slug": slug, "team": slug})
        assert "has said little about the next one" in line and "February 1" not in line
    assert ct.close_line(doc, {"slug": "none", "team": "None"}) == "" and ct.close_line(None, {"slug": "alpha", "team": "Alpha"}) == ""
    assert ct.close_line(doc, {"slug": "new", "team": "New"}) == ""
