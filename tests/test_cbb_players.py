"""College basketball player pages (CBB-PLAYERS): who gets an address, what a page says, and that an address is kept."""
from __future__ import annotations

import json
import re
import sys

from cbb import export_site_data as X
from plausibility import cbb as suite_cbb
from sparvi.config import ROOT
from sparvi.urls import update_registry

sys.path.insert(0, str(ROOT / "site" / "build"))
import cbb_players as cq  # noqa: E402
import cbb_teams as ct  # noqa: E402

FIELDS = X.PLAYER_FIELDS


def player(**kw) -> list:
    base = {"id": 11, "name": "Al Ace", "pos": "G", "g": 10, "gs": 10, "min": 320, "pts": 172, "reb": 41, "ast": 55, "stl": 12, "blk": 2, "tov": 20,
            "fgm": 60, "fga": 130, "tpm": 22, "tpa": 61, "ftm": 30, "fta": 36}
    return [{**base, **kw}[k] for k in FIELDS]


def site(tmp_path, registry=None, archive=True):
    """A data folder with one rated team (Alpha, id 7), three of its players, and last season's file."""
    d = tmp_path / "cbb"
    (d / "archive").mkdir(parents=True)
    team = {"id": 7, "slug": "alpha", "team": "Alpha", "conf": "ACC", "w": 8, "l": 2, "rank": 12, "net": 21.5}
    (d / "ratings.json").write_text(json.dumps({"through": "2026-12-12", "teams": [team, {**team, "id": 8, "slug": "beta", "team": "Beta", "rank": 40}]}), encoding="utf-8")
    now = [player(), player(id=12, name="Bo Big", pos="C", min=250, pts=90, reb=95, ast=10, fgm=40, fga=70, tpm=0, tpa=2, ftm=10, fta=10),
           player(id=13, name="Cy Sub", pos=None, g=4, gs=0, min=30, pts=8, reb=3, ast=2, fgm=3, fga=9, tpm=2, tpa=5, ftm=0, fta=0)]
    (d / "team_players.json").write_text(json.dumps({"season": 2027, "through": "2026-12-12", "fields": FIELDS, "teams": {"7": now}}), encoding="utf-8")
    if archive:
        (d / "archive" / "players_2026.json").write_text(json.dumps({"season": 2026, "label": "2025–26", "fields": FIELDS, "names": {"8": "Beta", "9": "Old School"},
            "teams": {"8": [player(g=30, gs=2, min=400, pts=180, reb=60, ast=70, fgm=70, fga=160, tpm=20, tpa=70, ftm=20, fta=30)],
                      "9": [player(id=99, name="Gone Guy", g=31, gs=31, min=900, pts=400, fgm=150, fga=330, tpm=40, tpa=110, ftm=60, fta=80)]}}), encoding="utf-8")
    reg = registry if registry is not None else update_registry(d / "player_urls.json", X.page_players({"7": now}))
    (d / "player_urls.json").write_text(json.dumps(reg), encoding="utf-8")
    return d


def test_a_player_has_an_address_from_100_minutes_and_keeps_it():
    teams = {"7": [player(), player(id=12, name="Bo Big", min=100), player(id=13, name="Cy Sub", min=99)]}
    assert X.page_players(teams) == {11: "Al Ace", 12: "Bo Big"}
    doc = {"teams": teams}
    reg = {"11": ["al-ace-11"], "12": ["bo-big-12"]}
    assert suite_cbb.player_url_problems(reg, doc) == []
    for what, bad in {"a player with the minutes and no address": {"11": ["al-ace-11"]}, "an address without his id": {**reg, "12": ["bo-big"]},
                      "an address listed twice": {**reg, "12": ["bo-big-12", "bo-big-12"]}, "no address": {**reg, "12": []},
                      "a capital letter": {**reg, "12": ["Bo-big-12"]}}.items():
        assert suite_cbb.player_url_problems(bad, doc), what


def test_a_page_has_his_seasons_his_team_and_the_teammates_with_pages(tmp_path):
    pages, moved = cq.build(site(tmp_path))
    assert [p["path"] for p in pages] == ["cbb/players/al-ace-11", "cbb/players/bo-big-12"] and moved == {}      # Cy Sub: 30 minutes, no page
    al = pages[0]
    assert al["title"] == "Al Ace stats, 2026–27: Alpha basketball" and al["h1"] == "Al Ace" and 120 <= len(al["desc"]) <= 155
    b = al["body"]
    assert ("Al Ace averages 17.2 points, 4.1 rebounds and 5.5 assists in 32.0 minutes a game for Alpha in 2026–27, over 10 games (10 starts). "
            "He leads the team in points and assists a game. This page has his 2 seasons since 2025–26, at Beta and Alpha.") in b
    seasons = b[b.index('id="seasons"'):b.index('id="shooting"')]
    assert seasons.count("<tr>") == 3 and seasons.index("2025–26") < seasons.index("2026–27")
    assert '<td class=l><a href="/cbb/teams/beta/">Beta</a></td><td>30</td><td>2</td><td>13.3</td><td>6.0</td>' in seasons
    assert "<td>60–130</td><td>46.2%</td><td>22–61</td><td>36.1%</td><td>30–36</td><td>83.3%</td>" in b
    assert "Alpha</a> is 8–2 and 12th of 2 Division I teams" in b and '<li><a href="/cbb/players/bo-big-12/">Bo Big</a></li>' in b and "Cy Sub" not in b
    assert len(re.findall(r'href="/cbb/', b)) >= 3 and al["ld"]["mainEntity"]["affiliation"][0]["sport"] == "Basketball"
    bo = pages[1]["body"]
    assert "He leads the team in rebounds a game." in bo and "This page has his" not in bo and "<td>0–2</td><td>—</td>" in bo
    html = ct.players_html(json.loads((tmp_path / "cbb" / "team_players.json").read_text(encoding="utf-8"))["teams"]["7"], "2026-12-12",
                           {"11": "al-ace-11", "12": "bo-big-12"})
    assert '<a href="/cbb/players/al-ace-11/">Al Ace</a>' in html and "<td class=l>Cy Sub</td>" in html


def test_a_changed_spelling_keeps_the_old_address_as_a_redirect_and_a_departed_player_keeps_his_page(tmp_path):
    reg = {"11": ["al-ase-11", "al-ace-11"], "12": ["bo-big-12"], "99": ["gone-guy-99"], "500": ["nobody-500"]}
    pages, moved = cq.build(site(tmp_path, registry=reg))
    assert moved == {"cbb/players/al-ase-11": "cbb/players/al-ace-11"}
    assert [p["path"] for p in pages] == ["cbb/players/al-ace-11", "cbb/players/bo-big-12", "cbb/players/gone-guy-99"]     # player 500 has no line: no page
    gone = pages[-1]
    assert gone["title"] == "Gone Guy stats, 2025–26: Old School basketball" and "Gone Guy averaged 12.9 points" in gone["body"]
    assert "this season</h2>" not in gone["body"] and "<td class=l>Old School</td>" in gone["body"]      # a school without a page is not linked


def test_titles_are_unique_and_descriptions_fit_for_long_and_shared_names(tmp_path):
    d = site(tmp_path)
    long = "Bartholomew Montgomery-Featherstonehaugh III"
    doc = json.loads((d / "team_players.json").read_text(encoding="utf-8"))
    doc["teams"]["7"] += [player(id=21, name="Al Ace", min=200), player(id=22, name=long, min=180)]
    doc["teams"]["8"] = [player(id=23, name="Al Ace", min=150)]
    (d / "team_players.json").write_text(json.dumps(doc), encoding="utf-8")
    (d / "player_urls.json").write_text(json.dumps(update_registry(d / "player_urls.json", X.page_players(doc["teams"]))), encoding="utf-8")
    pages, _ = cq.build(d)
    assert len(pages) == 5 and len({p["title"] for p in pages}) == 5
    for p in pages:
        assert 0 < len(p["title"]) <= ct.TITLE_BUDGET and 120 <= len(p["desc"]) <= 155, (p["title"], len(p["desc"]), p["desc"])


def test_no_registry_means_no_pages(tmp_path):
    d = site(tmp_path)
    (d / "player_urls.json").unlink()
    assert cq.build(d) == ([], {})


def test_the_committed_archive_holds_whole_seasons_of_lines_a_player_could_have():
    files = sorted((ROOT / "site" / "data" / "cbb" / "archive").glob("players_*.json"))
    assert len(files) >= 6
    k = {f: i for i, f in enumerate(FIELDS)}
    for f in files:
        doc = json.loads(f.read_text(encoding="utf-8"))
        assert doc["fields"] == FIELDS and f.name == f"players_{doc['season']}.json" and set(doc["teams"]) == set(doc["names"])
        rows = [p for ps in doc["teams"].values() for p in ps]
        assert len(doc["teams"]) >= 300 and len(rows) >= 3000, f.name
        for p in rows:
            assert (p[k["min"]] >= X.PAGE_MINUTES and 0 <= p[k["gs"]] <= p[k["g"]] <= 45 and p[k["fgm"]] <= p[k["fga"]] and p[k["tpm"]] <= p[k["tpa"]]
                    and p[k["ftm"]] <= p[k["fta"]] and p[k["tpm"]] <= p[k["fgm"]] and p[k["min"]] / p[k["g"]] <= 46 and p[k["pts"]] / p[k["g"]] <= 42), (f.name, p)
        off = sum(p[k["pts"]] != 2 * p[k["fgm"]] + p[k["tpm"]] + p[k["ftm"]] for p in rows)
        assert off <= 0.01 * len(rows), (f.name, off)                               # the source's totals: a few lines do not add up, and are shown as given


def test_roster_facts_and_advanced_figures(tmp_path):
    """CBB-BIO: the facts line prints only what the roster gives; the advanced figures are the standard ones, and usage
    is a share of the team's possessions that five equal players would each have at 20%."""
    assert cq.bio_line({"jersey": "21", "height": 83, "weight": 250, "hometown": "Manassas, VA"}) == "Height 6-11 · Weight 250 lb · Hometown Manassas, VA · No. 21"
    assert cq.bio_line({"jersey": None, "height": 72, "weight": None, "hometown": None}) == "Height 6-0" and cq.bio_line(None) == "" and cq.bio_line({}) == ""
    F = ct.F

    def row(pid, **kw):
        r = [0] * len(F)
        r[F["id"]], r[F["name"]] = pid, f"P{pid}"
        for k, v in kw.items():
            r[F[k]] = v
        return r
    five = [row(i, g=10, min=400, pts=130, reb=50, ast=30, tov=10, fgm=40, fga=100, tpm=20, tpa=50, ftm=30, fta=40) for i in range(5)]
    assert cq.usage(five[0], five) == "20.0%" and cq.usage(row(9), five) == ""
    a = cq.advanced(five[0], five)
    assert a == ["50.0%", f"{100 * 130 / (2 * 117.6):.1f}%", "20.0%", "50.0%", "40.0%", "3.00", "13.0", "5.0", "3.0"]
    assert cq.advanced(five[0], None)[2] == "—" and cq.advanced(row(1, g=1, min=5, fga=3, fgm=3, pts=6), None)[:2] == ["—", "—"]
    (tmp_path / "player_bio.json").write_text('{"season": 2027, "fields": ["jersey", "height", "weight", "hometown"], "players": {"7": ["3", 75, null, "Ames, IA"]}}', encoding="utf-8")
    assert cq.load_bio(tmp_path, 2027) == {"7": {"jersey": "3", "height": 75, "weight": None, "hometown": "Ames, IA"}}
    assert cq.load_bio(tmp_path, 2028) == {} and cq.load_bio(tmp_path / "none", 2027) == {}      # last season's roster is never printed


def test_the_export_takes_roster_facts_only_from_a_players_own_row():
    import pandas as pd

    fields = X.PLAYER_FIELDS
    def line(pid, name, minutes):
        r = [0] * len(fields)
        r[fields.index("id")], r[fields.index("name")], r[fields.index("min")] = pid, name, minutes
        return r
    roster = pd.DataFrame([
        {"player_id": 1, "teamId": 10, "player_name": "Al Ace", "player_jersey": "21", "player_height": 83.0, "player_weight": 250.0,
         "player_hometown_city": "Manassas", "player_hometown_state": "VA", "player_hometown_country": None},
        {"player_id": 2, "teamId": 10, "player_name": "Bo Bell", "player_jersey": "NA", "player_height": None, "player_weight": 0.0,
         "player_hometown_city": "Poitiers", "player_hometown_state": None, "player_hometown_country": "France"},
        {"player_id": 3, "teamId": 99, "player_name": "Cy Cole", "player_jersey": "4", "player_height": 75.0, "player_weight": 190.0,      # another team's row
         "player_hometown_city": "Ames", "player_hometown_state": "IA", "player_hometown_country": None},
        {"player_id": 4, "teamId": 10, "player_name": "Someone Else", "player_jersey": "5", "player_height": 75.0, "player_weight": 190.0,  # another man's row
         "player_hometown_city": "Ames", "player_hometown_state": "IA", "player_hometown_country": None},
        {"player_id": 5, "teamId": 10, "player_name": "Ed Earl", "player_jersey": "7", "player_height": 75.0, "player_weight": 190.0,       # too few minutes
         "player_hometown_city": "Ames", "player_hometown_state": "IA", "player_hometown_country": None},
        {"player_id": 6, "teamId": 10, "player_name": "Fy Fox", "player_jersey": None, "player_height": None, "player_weight": None,        # nothing to print
         "player_hometown_city": None, "player_hometown_state": "IA", "player_hometown_country": None}])

    class Loader:
        def load(self, name, as_of, columns=None):
            assert name == "cbb_roster_2027" and "player_dateOfBirth" not in columns
            return roster[columns]
    teams = {10: [line(2, "Bo Bell", 300), line(1, "Al Ace", 250), line(3, "Cy Cole", 200), line(4, "Di Dunn", 150), line(5, "Ed Earl", 99), line(6, "Fy Fox", 120)]}
    assert X.player_bio(Loader(), 2027, None, teams) == {"1": ["21", 83, 250, "Manassas, VA"], "2": [None, None, None, "Poitiers, France"]}


def test_the_standing_test_fails_on_a_doctored_facts_file():
    fields = X.PLAYER_FIELDS
    def line(pid, minutes):
        r = [0] * len(fields)
        r[fields.index("id")], r[fields.index("name")], r[fields.index("min")] = pid, f"P{pid}", minutes
        return r
    doc = {"season": 2027, "teams": {"10": [line(i, 300) for i in range(1, 11)] + [line(50, 20)]}}
    good = {"season": 2027, "fields": suite_cbb.BIO_FIELDS, "players": {str(i): [str(i), 70 + i, 180 + i, "Ames, IA"] for i in range(1, 10)}}
    assert suite_cbb.bio_problems(good, doc) == [] and suite_cbb.BIO_FIELDS == X.BIO_FIELDS
    doctored = {
        "another season's roster": lambda d: d.update(season=2026),
        "other fields": lambda d: d.update(fields=["jersey", "height", "weight", "hometown", "born"]),
        "a player without a page": lambda d: d["players"].update({"50": ["1", 75, 190, "Ames, IA"]}),
        "a 9-foot player": lambda d: d["players"]["1"].__setitem__(1, 108),
        "a height in feet": lambda d: d["players"]["1"].__setitem__(1, 6.5),
        "a 90-pound player": lambda d: d["players"]["1"].__setitem__(2, 90),
        "a three-digit jersey": lambda d: d["players"]["1"].__setitem__(0, "100"),
        "a hometown with a number in it": lambda d: d["players"]["1"].__setitem__(3, "Ames, IA 50010"),
        "a row of nothing": lambda d: d["players"].update({"1": [None, None, None, None]}),
        "a date of birth": lambda d: d["players"]["1"].append("2005-01-01"),
        "most players missing": lambda d: [d["players"].pop(str(i)) for i in range(1, 4)],
    }
    for what, change in doctored.items():
        d = json.loads(json.dumps(good))
        change(d)
        assert suite_cbb.bio_problems(d, doc), what
