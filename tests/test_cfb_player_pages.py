"""CFB-PLAYER-PAGES: the portal board's player pages, on a synthetic board (no real player data)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "site" / "build"))
import cfb_players as CP  # noqa: E402

from cfb.portal import players as P  # noqa: E402


def _player(**kw) -> dict:
    p = {"id": "101", "name": "Sam O'Neal Jr.", "pos": "QB", "from": "Alpha State", "lvl": "G5", "ht": 76.0, "wt": 218.0, "exp": 3, "share": 0.912,
         "epa": 0.231, "epa_pct": 81.0, "vor": 41.7, "yds": 2890.0, "tier": 2, "floor": True, "str": ["Success rate", "Sack rate"],
         "sim": [{"name": "Pat Example", "team": "Beta Tech", "season": 2024, "lvl": "FCS"}, {"name": "Old File", "team": "Gamma", "season": 2023}], "dest": None, "best": [["Beta Tech", 2410], ["Gamma", None]],
         "entered": "2026-12-03", "st": "portal", "ann": None,
         "seasons": [{"season": 2024, "team": "Alpha State", "lvl": "G5", "pass": {"att": 120, "cmp": 71, "yds": 804, "td": 5, "int": 4}, "pos": "QB",
                      "share": 0.31, "plays": 141, "epa": -0.02, "epa_pct": 33.0, "vor": -3.1, "yds": 760},
                     {"season": 2025, "team": "Alpha State", "lvl": "G5", "pass": {"att": 402, "cmp": 261, "yds": 3104, "td": 24, "int": 9},
                      "rush": {"car": 61, "yds": 188, "td": 3}, "pos": "QB", "share": 0.912, "plays": 455, "epa": 0.231, "epa_pct": 81.0, "vor": 41.7,
                      "yds": 2890}],
         "profile": [{"id": "qb_epa", "label": "EPA per dropback", "n": 455, "value": 0.231, "pct": 81, "unit": "epa"},
                     {"id": "qb_success", "label": "Success rate", "n": 455, "value": 0.4712, "pct": 77, "unit": "rate"},
                     {"id": "qb_ypa", "label": "Yards per attempt", "n": 402, "value": 7.72, "pct": 64, "unit": "yards"},
                     {"id": "qb_long", "label": "3rd/4th-and-long conversion", "n": 12, "value": 0.25, "pct": None, "unit": "rate"}]}
    p.update(kw)
    return p


def _site(tmp_path: Path, players: list[dict]) -> Path:
    data = tmp_path / "cfb"
    (data / "portal").mkdir(parents=True)
    (data / "teams.json").write_text(json.dumps([{"id": "Alpha State", "slug": "alpha-state"}, {"id": "Beta Tech", "slug": "beta-tech"}]), encoding="utf-8")
    (data / "portal" / "index.json").write_text(json.dumps({"windows": [{"window": 2027, "as_of": "2026-12-04", "opens": "2027-01"}]}), encoding="utf-8")
    head = {"as_of": "2026-12-04", "model": "cfb_system_fit 9.9.9", "model_state": "experimental", "proj_model": "cfb_player_projection 9.9.9",
            "proj_state": "experimental", "tier_rules": {"1": "one", "2": "Group of Five starter", "3": "three", "4": "four"}}
    (data / "portal" / "board_2027.json").write_text(json.dumps({**head, "players": []}), encoding="utf-8")
    (data / "portal" / "players_2027.json").write_text(json.dumps({"window": 2027, "as_of": "2026-12-04", "players": players}), encoding="utf-8")
    return data


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d[\d,]*\.?\d*", text.replace("−", "-")))


def test_every_number_in_a_summary_is_in_the_pages_tables(tmp_path):
    players = [_player(), _player(id="102", name="Lee Catch", pos="WR", ann="2026-11-30", entered="2026-12-02", floor=False, epa_pct=None,
                                  seasons=[{"season": 2025, "team": "Beta Tech", "lvl": "Power", "rec": {"rec": 9, "yds": 131, "td": 1}, "pos": "WR",
                                            "share": 0.041, "plays": 14, "epa": 0.61, "epa_pct": None, "vor": 0.4, "yds": 131}], profile=[], best=[],
                                  sim=[], str=[], dest="Alpha State", **{"from": "Beta Tech", "lvl": "Power"})]
    pages = {p["path"]: p for p in CP.build(_site(tmp_path, players))}
    assert set(pages) == {"cfb/players/sam-o-neal-jr-101", "cfb/players/lee-catch-102", "cfb/players"}
    for p in players:
        page = pages[f"cfb/players/{CP.path_for(p)}"]
        body = page["body"]
        summary = re.search(r'<p class="page-summary">(.*?)</p>', body, re.S).group(1)
        tables = "".join(re.findall(r"<table.*?</table>", body, re.S))
        text = re.sub(r"<[^>]+>", " ", tables)
        said = _numbers(re.sub(r"&[a-z#0-9]+;", " ", summary))
        missing = {n for n in said if n not in _numbers(text) and n.rstrip(".") not in _numbers(text)}
        assert not missing, (p["name"], missing, summary)
        assert len(page["title"]) <= CP.TITLE_BUDGET and 120 <= len(page["desc"]) <= 155, (page["title"], len(page["desc"]))
        assert body.count("<a href=\"/") >= 3 and "CollegeFootballData.com" in body
    q, w = pages["cfb/players/sam-o-neal-jr-101"], pages["cfb/players/lee-catch-102"]
    assert not q["noindex"] and w["noindex"]                                   # under the backup minimum: a page, not indexed
    assert "81st percentile of quarterbacks" in q["body"] and "too few plays for a percentile" in w["body"]
    assert "experimental" in q["body"] and "cfb_system_fit 9.9.9" in q["body"]   # the labels and versions travel with the projection
    assert '<a href="/cfb/teams/beta-tech/">Beta Tech</a>' in q["body"] and "Gamma" in q["body"]      # a program with no page is plain text
    assert "Beta Tech 2024, FCS)" in q["body"] and "(Gamma 2023)" in q["body"]     # a similar player's level; an older file has none
    assert "3rd/4th-and-long" not in q["body"]                                 # no percentile: not among the bars
    assert "entered the transfer portal on December 2, 2026 and has committed to Alpha State" in w["body"]
    assert "November 30, 2026" in w["body"]                                    # the day he announced, in the table
    said = CP.status_sentence(_player(st="announced", ann="2026-11-30", entered=None))
    assert said == "He said on November 30, 2026 that he will transfer and is not in the portal yet."
    assert "Sam O&#x27;Neal Jr." in pages["cfb/players"]["body"] and pages["cfb/players"]["body"].count("<tr data-side=") == 2
    # BOARD-COMPARE: each page links to the comparison with its own path and carries its record as data: the row, the
    # seasons, only the profile components the page shows, and nothing that could close the block early.
    for p in players:
        path = CP.path_for(p)
        b = pages[f"cfb/players/{path}"]["body"]
        assert f'href="/cfb/tools/portal-compare.html?p={path}"' in b and b.count('id="player-data"') == 1
        raw = re.search(r'<script type="application/json" id="player-data">(.*?)</script>', b, re.S).group(1)
        rec = json.loads(raw)
        assert "<" not in raw and rec["id"] == p["id"] and rec["name"] == p["name"] and rec["seasons"] == p["seasons"]
        assert rec["as_of"] and rec["opens"] and all(c["pct"] is not None for c in rec["profile"])
        assert [c["id"] for c in rec["profile"]] == [c["id"] for c in p["profile"] if c.get("pct") is not None]
    # BOARD-VALUE: a player with an index shows it with its range and what it is; one without shows nothing of it.
    with_val = CP.body({**players[0], "val": 104, "val_lo": 61, "val_hi": 152}, {"as_of": "2026-12-04", "opens": "2027-01", "model": "m", "model_state": "experimental",
                                                                                       "proj_model": "p", "proj_state": "experimental", "tier_rules": {"2": "x"}},
                       lambda t: t or "", lambda x: x["name"])
    assert ">Value index</td>" in with_val and "104 <span class=\"muted\">(61–152)</span>" in with_val and "is not a price" in with_val
    assert "Value index" not in pages[f"cfb/players/{CP.path_for(players[0])}"]["body"]
    assert CP.data_block({**players[0], "name": "A </script><b>"}, {"as_of": "2026-12-02", "opens": "2027-01"}, lambda x: None).count("</script>") == 1


def test_the_title_description_and_takeaway_are_made_from_his_own_numbers(tmp_path):
    """GROWTH-2: a player in the newest window is titled in the search's words; his description leads with last season's
    line; and the takeaway's every number is in the page's tables, different for different records."""
    low = _player(id="103", name="Ray Low", epa_pct=20.0, str=[], best=[["Gamma", None]], dest="Beta Tech", **{"from": "Beta Tech"})
    low["seasons"] = [{**low["seasons"][-1], "epa_pct": 20.0, "team": "Beta Tech", "lvl": "Power"}]
    thin = _player(id="104", name="Ty Thin", seasons=[], profile=[], best=[], str=[], floor=False)
    pages = {p["path"]: p for p in CP.build(_site(tmp_path, [_player(), low, thin]))}
    q, lo, th = (pages[f"cfb/players/{CP.path_for(p)}"] for p in (_player(), low, thin))
    assert q["title"] == "Sam O'Neal Jr. transfer portal: stats and best fits"
    assert q["desc"] == ("Sam O'Neal Jr. (QB, Alpha State) in the transfer portal: 3,104 passing yards and 24 touchdowns in 2025, 81st percentile "
                         "in efficiency. Stats and best fits.") and 120 <= len(q["desc"]) <= 155
    take = {k: re.search(r'<p class="takeaway"><strong>Takeaway.</strong> (.*?)</p>', p["body"], re.S).group(1) for k, p in (("q", q), ("lo", lo), ("th", th))}
    assert take["q"] == ("In 2025 his efficiency per play was better than most quarterbacks with enough plays (81st percentile after adjusting "
                         "for opponents). That was on 91.2% of Alpha State&#x27;s dropbacks at the Group of Five level. His strongest area was success rate. "
                         "The fit model ranked Beta Tech as his top landing spot, projecting 2,410 yards there.")
    assert take["lo"] == ("In 2025 his efficiency per play was below most quarterbacks with enough plays (20th percentile after adjusting for "
                          "opponents). That was on 91.2% of Beta Tech&#x27;s dropbacks. He has committed to Beta Tech, which was not among the programs "
                          "the fit model ranked highest for him.")
    assert take["th"] == "He has no plays on record to rank him against other quarterbacks."
    for key, page in (("q", q), ("lo", lo)):
        text = re.sub(r"<[^>]+>", " ", "".join(re.findall(r"<table.*?</table>", page["body"], re.S)))
        said = _numbers(re.sub(r"&[a-z#0-9]+;", " ", take[key]))
        assert not {n for n in said if n not in _numbers(text) and n.rstrip(".") not in _numbers(text)}, (key, said)
        assert all(len(x.split()) <= 30 for x in take[key].split(". ")) and "—" not in take[key]      # short sentences, no dash
    assert CP.lower_first("EPA per dropback") == "EPA per dropback" and CP.lower_first("Sack rate") == "sack rate"
    # A committed player whose program the fit model had ranked: said so.
    assert "one of the programs the fit model ranked highest for him" in CP.takeaway({**_player(), "dest": "Beta Tech"})
    # The index is one table a script can sort: school order first, position by its place on the field, not the alphabet.
    idx = pages["cfb/players"]["body"]
    assert 'class="s-table static lefts sortable paged"' in idx and '<script defer src="/assets/js/sort-table.js">' in idx
    assert [re.sub(r"<[^>]+>", "", c) for c in re.findall(r"<th[^>]*>(.*?)</th>", idx)] == ["Player", "Position", "School", "Level", "Window", "Committed to"]
    assert re.findall(r'<td data-k="(\d\d)">QB</td>', idx) == ["00"] * 3 and idx.index("Sam O&#x27;Neal") < idx.index("Ray Low")


def test_projected_yards_carry_the_typical_miss_and_no_range(tmp_path):
    """Matt, Dec 7 2026: no range beside projected yards; one sentence on the average miss at his position, from the
    board's own file. A board whose file has no test says nothing."""
    data = _site(tmp_path, [_player()])
    plain = {p["path"]: p for p in CP.build(data)}[f"cfb/players/{CP.path_for(_player())}"]["body"]
    assert "Treat a projection as a rough guide" not in plain
    f = data / "portal" / "board_2027.json"
    board = json.loads(f.read_text(encoding="utf-8"))
    board["proj"] = {"test": {"season": 2026, "positions": {"QB": {"mae": 664.3, "mean": 920.0}, "RB": {"mae": 227.4, "mean": 287.1}}}}
    f.write_text(json.dumps(board), encoding="utf-8")
    body = {p["path"]: p for p in CP.build(data)}[f"cfb/players/{CP.path_for(_player())}"]["body"]
    assert ("In its one test on a season it was not built on (the 2026 regular season), it missed quarterbacks&#x27; yards by an "
            "average of 664. They averaged 920." in body.replace("'", "&#x27;"))
    spots = body[body.index("Best landing spots"):]
    assert "2,410" in spots and not re.search(r"\d[\d,]*\s*(–|to)\s*\d[\d,]*\s*yards", spots)       # the number, never a range of yards
    assert CP.typical_miss({**_player(), "pos": "TE"}, {"proj": board["proj"]}) == ""               # no test for his position: nothing


def test_the_newest_window_is_a_players_page_and_paths_never_change(tmp_path):
    data = _site(tmp_path, [_player()])
    idx = json.loads((data / "portal" / "index.json").read_text(encoding="utf-8"))
    idx["windows"].append({"window": 2026, "as_of": "2026-05-01", "opens": "2026-01"})
    (data / "portal" / "index.json").write_text(json.dumps(idx), encoding="utf-8")
    (data / "portal" / "board_2026.json").write_text((data / "portal" / "board_2027.json").read_text(encoding="utf-8"), encoding="utf-8")
    old = [_player(tier=4), _player(id="77", name="Old Timer")]
    (data / "portal" / "players_2026.json").write_text(json.dumps({"window": 2026, "as_of": "2026-05-01", "players": old}), encoding="utf-8")
    players, _ = CP.load(data)
    assert [(p["id"], p["window"], p["tier"]) for p in players] == [("101", 2027, 2), ("77", 2026, 2)]      # 101 from the newer board (2026 has him at tier 4)
    # The registry: the first path is kept, a new name adds one, and nobody is ever dropped.
    reg_file = data / "player_urls.json"
    assert P.register_urls(reg_file, [_player()]) == {"101": ["sam-o-neal-jr-101"]}
    reg = P.register_urls(reg_file, [_player(name="Samuel O'Neal"), _player(id="77", name="Old Timer")])
    assert reg == {"101": ["sam-o-neal-jr-101", "samuel-o-neal-101"], "77": ["old-timer-77"]}
    assert P.register_urls(reg_file, []) == reg
    page = next(p for p in CP.build(data) if p["h1"] == "Sam O'Neal Jr.")
    assert page["path"] == "cfb/players/samuel-o-neal-101"                      # the registry's current path, not one made up here
    # His old path redirects to it (an older window's board still links it); a registered player with no records
    # anywhere has no page, so his path goes to the index.
    P.register_urls(reg_file, [_player(id="5", name="Gone Now")])
    assert CP.redirects(data) == {"cfb/players/sam-o-neal-jr-101": "cfb/players/samuel-o-neal-101", "cfb/players/gone-now-5": "cfb/players"}
    for name in ("Sam O'Neal Jr.", "José Núñez", "D'Andre St. John III", "  "):
        assert CP.slug(name) == P.slug(name)


def test_a_team_page_lists_who_is_leaving_and_who_has_committed_there(tmp_path):
    """The block player_pages.py writes into a rendered team page: the newest window with entrants, and only it."""
    lee = _player(id="102", name="Lee Catch", pos="WR", dest="Alpha State", **{"from": "Beta Tech"})
    data = _site(tmp_path, [_player(), lee])
    idx = data / "portal" / "index.json"
    idx.write_text(json.dumps({"windows": [{"window": 2027, "as_of": "2026-12-04", "opens": "2027-01", "players": 2}]}), encoding="utf-8")
    (data / "portal" / "programs_2027.json").write_text(json.dumps({"programs": [{"team": "Alpha State"}]}), encoding="utf-8")
    b = CP.team_sections(data)
    assert set(b) == {"alpha-state", "beta-tech"}
    a, t = b["alpha-state"], b["beta-tech"]
    assert "January 2027 window" in a and "Leaving (1)" in a and "Committed here (1)" in a and "December 4, 2026" in a
    assert '<a href="/cfb/players/lee-catch-102/">Lee Catch</a> <span class="muted">WR, from <a href="/cfb/teams/beta-tech/">Beta Tech</a>' in a
    assert "portal-board.html?prog=Alpha%20State" in a and "?prog=" not in t      # Beta Tech is not a program on the board
    assert "Leaving (1)" in t and "Committed here" not in t and 'to <a href="/cfb/teams/alpha-state/">Alpha State</a>' in t
    assert a.count('id="team-portal"') == 1                                   # the block takes the slot's id
    # A newer window with entrants but no records yet: last window's players are not shown as in the portal now.
    idx.write_text(json.dumps({"windows": [{"window": 2028, "as_of": "2027-12-04", "opens": "2028-01", "players": 5},
                                           {"window": 2027, "as_of": "2026-12-04", "opens": "2027-01", "players": 2}]}), encoding="utf-8")
    assert CP.team_sections(data) == {}


def test_the_forecast_section_appears_only_with_a_described_forecast_and_quotes_the_boards_numbers(tmp_path):
    """CFBM-PUBLISH 3: a player's page shows the profile's forecast beside last season's percentile when the board file
    describes the forecast and his components carry one; every number in the note is the file's."""
    p = _player()
    base = [dict(c) for c in p["profile"]]
    assert CP.forecast_section(p, {"as_of": "2026-12-04"}, "quarterbacks", p["seasons"][-1]) == []          # no description: no section
    hp = {"model": "CFB player profile v9.9.9", "state": "experimental", "reason": "one season", "range_level": 0.8, "range_rows": 12345,
          "range_seasons": [2022, 2023, 2024, 2025], "range_held": 0.77}
    assert CP.forecast_section(p, {"profile": hp}, "quarterbacks", p["seasons"][-1]) == []                  # described, but he has no forecast
    with_pct = [c for c in base if c.get("pct") is not None]
    p["profile"] = [{**with_pct[0], "proj": 61, "proj_lo": 30, "proj_hi": 88}, *base[1:]]
    html = "".join(CP.forecast_section(p, {"profile": hp}, "quarterbacks", p["seasons"][-1]))
    assert f"Projected for {p['seasons'][-1]['season'] + 1}" in html and "<strong>61st</strong>" in html and "30th to 88th" in html
    assert "12,345 player-components" in html and "77% of the time" in html and "80% range" in html and "2022 to 2025" in html
    assert "CFB player profile v9.9.9 (experimental: one season)" in html and "Most of what a player does next season is not in it" in html
    assert "one test" not in html[:html.index("<details")]                                                   # said of a validated model only
    assert html.count("<tr>") == 2                                                                           # the header and his one forecast


def test_a_validated_model_says_what_its_test_covers_and_fixed_text_follows_the_state():
    """VALIDATED-COVERS: a validated model's file carries no reason, so the page prints what the card says its test covers
    (`backtest.covers`), and only for a file made by the card's current version. A page says "Experimental." of the
    landing spots only when its board's file gives both models as experimental."""
    from sparvi import registry
    label = registry.stamp("cfb_player_profile")["label"]
    said = registry.get("cfb_player_profile").card["backtest"]["covers"]
    assert CP.covers("cfb_player_profile", label) == said and CP.covers("cfb_player_profile", "CFB player profile v0.0.1") is None
    # Each portal model that can be given as validated says what its validation covers: the limits must not drop off the pages.
    for name in ("cfb_system_fit", "cfb_player_projection", "cfb_player_profile", "cfb_player_share"):
        card = registry.get(name).card
        assert card["backtest"].get("covers") == card["experimental"], name      # one text, in both places (the card says so)
    p = _player()
    with_pct = [c for c in p["profile"] if c.get("pct") is not None]
    p["profile"] = [{**with_pct[0], "proj": 61, "proj_lo": 30, "proj_hi": 88}]
    hp = {"model": label, "state": "validated", "reason": None, "range_level": 0.8, "range_rows": 12345,
          "range_seasons": [2022, 2023, 2024, 2025], "range_held": 0.77}
    html = "".join(CP.forecast_section(p, {"profile": hp}, "quarterbacks", p["seasons"][-1]))
    assert f"{label} (validated: {CP.e(said)}). " in html and "None" not in html
    # WORDS-1: the plain sentence stands in view and the record is in the fold. The sentence is true only while the card says
    # this: if a check below fails, rewrite the sentence in forecast_section.
    top, rest = html.split("<details", 1)
    assert "The method beat last season's numbers in its one test, on a season it had not seen." in top and CP.e(said) in rest and CP.e(said) not in top
    flat = " ".join(said.split())
    assert "one clean test" in flat and "last season alone" in flat and "each edge's 90% interval above zero" in flat and "most of what a player does next season is not in it" in flat
    old = "".join(CP.forecast_section(p, {"profile": {**hp, "model": "CFB player profile v0.0.1"}}, "quarterbacks", p["seasons"][-1]))
    assert "CFB player profile v0.0.1 (validated). " in old and "one test" not in old
    head = {"as_of": "2026-12-04", "opens": "2027-01", "model": "m", "model_state": "validated", "proj_model": "p", "proj_state": "validated",
            "tier_rules": {"2": "x"}}
    q = {**p, "best": [["Beta Tech", 900]]}
    link, name = (lambda t: t or ""), (lambda x: x["name"])
    assert '<p class="note">Programs with an opening' in CP.body(q, head, link, name)
    assert '<p class="note">Experimental. Programs with an opening' in CP.body(q, {**head, "model_state": "experimental", "proj_state": "experimental"}, link, name)


def test_a_built_page_reads_the_forecast_and_the_fit_lists_kind_from_the_board_file(tmp_path):
    """build, from files: the section above reached no page at first, because the board file's description of the
    forecast was not carried into what a page is built from (found on the live pages, Dec 5 2026). The same for the
    landing spots' sentence, which describes the list the board's model makes."""
    p = _player()
    first = next(c for c in p["profile"] if c.get("pct") is not None)
    first.update(proj=61, proj_lo=30, proj_hi=88)
    data = _site(tmp_path, [p])
    old = next(x for x in CP.build(data) if x["h1"] == p["name"])["body"]
    assert "Projected for" not in old and ("Best landing spots" not in old or "than a typical entrant" in old)
    f = data / "portal" / "board_2027.json"
    board = json.loads(f.read_text(encoding="utf-8"))
    board["profile"] = {"model": "CFB player profile v9.9.9", "state": "experimental", "reason": "one season", "range_level": 0.8, "range_rows": 12345,
                        "range_seasons": [2022, 2023, 2024, 2025], "range_held": 0.77}
    board["fit"] = {"kind": "share"}
    f.write_text(json.dumps(board), encoding="utf-8")
    new = next(x for x in CP.build(data) if x["h1"] == p["name"])["body"]
    assert "Projected for" in new and "<strong>61st</strong>" in new and "12,345 player-components" in new
    assert "Best landing spots" not in new or ("share of the work for him beats his own average" in new and "typical entrant" not in new)


def _defender(**kw) -> dict:
    d = {"id": "900", "name": "Avery Stone", "grp": "LB", "room": "LB", "pos": "LB", "from": "Alpha State", "lvl": "G5", "ht": 74, "wt": 231, "exp": 3, "left": 2,
         "g": 12, "tkl": 88.5, "solo": 41, "tfl": 9.5, "sack": 3.0, "hur": 4, "pd": 2, "int": 1, "tsh": 0.118, "hsh": 0.097, "dest": None,
         "entered": "2026-12-02", "url": "avery-stone-900",
         "seasons": [{"season": 2025, "team": "Alpha State", "lvl": "G5", "g": 13, "tkl": 31.0, "solo": 14, "tfl": 2.0, "sack": 0.0, "hur": 1, "pd": 0, "int": 0},
                     {"season": 2026, "team": "Alpha State", "lvl": "G5", "g": 12, "tkl": 88.5, "solo": 41, "tfl": 9.5, "sack": 3.0, "hur": 4, "pd": 2, "int": 1}]}
    d.update(kw)
    return d


def test_a_defenders_title_description_and_takeaway_are_his_own(tmp_path):
    """GROWTH-2 for defenders: the title in the search's words ("stats and profile": he has no fit list), a description
    that leads with last season's counts, and a takeaway that says what the experimental profile rates highest, or that
    there is none, with every number from his record."""
    graded = _defender(prof={"pos": "LB", "plays": 700, "g": 12, "reg": True, "lvl": "G5", "c": [
        {"k": "tkl", "n": 700, "ct": 88.5, "raw": 12.6, "adj": 12.1, "shr": 11.0, "pct": 91, "lp": 93},
        {"k": "tfl", "n": 700, "ct": 9.5, "raw": 1.36, "adj": 1.3, "shr": 1.1, "pct": 70, "lp": 72},
        {"k": "hav", "n": 700, "ct": 12.5, "raw": 1.79, "adj": 1.7, "shr": 1.5, "pct": 66, "lp": 60},
        {"k": "hur", "n": 300, "ct": 4.0, "raw": 1.33, "adj": 1.33}]})
    assert CP.def_takeaway({**graded, "window": 2027}) == (
        "An experimental profile of his 2026 season rates him above most linebackers for tackles (91st percentile) and tackles for loss "
        "(70th percentile). He was credited with 11.8% of Alpha State's tackles. He has 2 seasons left by an estimate.")
    flat = {**graded, "window": 2027, "dest": "Beta Tech", "prof": {**graded["prof"], "c": [{**c, "pct": 40} if "pct" in c else c for c in graded["prof"]["c"]]}}
    assert CP.def_takeaway(flat) == (
        "An experimental profile of his 2026 season rates no part of his game above most linebackers. His highest mark is the 40th percentile "
        "for tackles. He was credited with 11.8% of Alpha State's tackles. He has committed to Beta Tech.")
    assert CP.def_takeaway({**_defender(), "window": 2027, "left": 1, "left_by": "hand"}) == (
        "His page is a record of what he was credited with in 2026, with no profile to rank it. He was credited with 11.8% of Alpha State's "
        "tackles. He has 1 season left.")
    assert CP.def_takeaway({**_defender(seasons=[], tkl=None, tsh=None, left=None), "window": 2027}) == "He has no defensive statistics on record for 2026 to rank him by."
    # An entry's edge rusher whom the profile ranks among linebackers (his school's roster) says so in both sentences.
    edge = {**graded, "window": 2027, "pos": "EDGE", "grp": "EDGE"}
    assert CP.def_takeaway(edge).startswith("An experimental profile of his 2026 season rates him above most linebackers (his school's roster "
                                            "lists him there) for tackles (91st percentile)")
    assert "91st percentile among linebackers (his school's roster lists him there) for tackles." in CP.def_summary(edge)
    assert "roster lists him there" not in CP.def_summary({**graded, "window": 2027})
    assert CP.def_among({"pos": "CB", "prof": {"pos": "DB"}}) == "defensive backs" and "roster" in CP.def_among({"pos": "S", "prof": {"pos": "LB"}})
    title, desc = CP.def_titles({**_defender(), "window": 2027}, False, True)
    assert title == "Avery Stone transfer portal: stats and profile"
    assert desc == "Avery Stone, Alpha State linebacker, in the transfer portal: 88.5 tackles, 9.5 for loss and 3 sacks in 2026. Season stats, size, level and profile."
    assert CP.def_titles({**_defender(), "window": 2026}, False)[0] == "Avery Stone 2026 transfer portal profile and stats"     # an earlier window keeps its year
    data = _site(tmp_path, [_player()])
    (data / "portal" / "defense_2027.json").write_text(json.dumps({"window": 2027, "as_of": "2026-12-04", "groups": ["LB"], "players": [_defender()]}), encoding="utf-8")
    pages = {p["path"]: p for p in CP.build(data)}
    assert '<p class="takeaway"><strong>Takeaway.</strong> His page is a record' in pages["cfb/players/avery-stone-900"]["body"]
    idx = pages["cfb/players"]["body"]
    assert idx.index("Sam O&#x27;Neal") < idx.index("Avery Stone") and '<td data-k="08">LB</td>' in idx     # same school: the offense first


def test_a_defender_gets_a_page_of_his_season_lines_with_no_grade(tmp_path):
    """DEF-PAGES: defenders in the defenders' file get the same kind of page: summary by rule (every number on the page),
    his season lines, his share of the team's work, and no percentile, projection or fit. A thin line is noindex; a file
    written before defenders had pages gives none; the index lists them; a defender's old path redirects, not to the index."""
    data = _site(tmp_path, [_player()])
    thin = _defender(id="901", name="Cole Reserve", grp="DB", room="DB", pos="CB", tkl=4.0, solo=3, tfl=0.0, sack=0.0, hur=0, pd=1, int=0, tsh=0.006, hsh=None,
                     dest="Beta Tech", seasons=[{"season": 2026, "team": "Alpha State", "lvl": "G5", "g": 12, "tkl": 4.0, "solo": 3, "tfl": 0.0, "sack": 0.0, "hur": 0, "pd": 1, "int": 0}])
    blank = _defender(id="902", name="No Line", grp="EDGE", room="DL", pos="EDGE", tkl=None, solo=None, tfl=None, sack=None, hur=None, pd=None, int=None, tsh=None,
                      hsh=None, seasons=[], lvl="FCS", g=None, **{"from": "Gamma"})
    f = data / "portal" / "defense_2027.json"
    f.write_text(json.dumps({"window": 2027, "as_of": "2026-12-04", "groups": ["EDGE", "DB", "LB", "DL"], "players": [{k: v for k, v in _defender().items() if k != "seasons"}]}),
                 encoding="utf-8")
    assert {p["path"] for p in CP.build(data)} == {"cfb/players/sam-o-neal-jr-101", "cfb/players"}            # the listing's older file: no pages
    f.write_text(json.dumps({"window": 2027, "as_of": "2026-12-04", "groups": ["EDGE", "DB", "LB", "DL"], "players": [_defender(), thin, blank]}), encoding="utf-8")
    pages = {p["path"]: p for p in CP.build(data)}
    assert {"cfb/players/avery-stone-900", "cfb/players/cole-reserve-901", "cfb/players/no-line-902"} <= set(pages)
    for d in (_defender(), thin, blank):
        page = pages[f"cfb/players/{CP.path_for(d)}"]
        body = page["body"]
        summary = re.search(r'<p class="page-summary">(.*?)</p>', body, re.S).group(1)
        text = re.sub(r"<[^>]+>", " ", "".join(re.findall(r"<table.*?</table>", body, re.S)))
        said = _numbers(re.sub(r"&[a-z#0-9]+;", " ", summary))
        missing = {n for n in said if n not in _numbers(text) and n.rstrip(".") not in _numbers(text)}
        assert not missing, (d["name"], missing, summary)
        assert len(page["title"]) <= CP.TITLE_BUDGET and 120 <= len(page["desc"]) <= 155, (page["title"], len(page["desc"]))
        assert body.count('<a href="/') >= 3 and "CollegeFootballData.com" in body and "not a grade" in body
        assert not any(w in body for w in ("percentile", "Projected", "Best landing spots", "Value index", "fit model"))
    a, t, b = pages["cfb/players/avery-stone-900"], pages["cfb/players/cole-reserve-901"], pages["cfb/players/no-line-902"]
    assert not a["noindex"] and t["noindex"] and b["noindex"]                     # under ten tackles, or no line: a page, not indexed
    assert "credited with 88.5 tackles, 9.5 for loss, 3 sacks, 2 passes defended, 1 interception for Alpha State" in a["body"]
    assert "That was 11.8% of Alpha State&#x27;s tackles." in a["body"] and "<td>88.5</td>" in a["body"] and "<td>31</td>" in a["body"]
    assert "portal-defense.html?grp=LB" in a["body"] and "Seasons left (estimate)" in a["body"]
    assert 'href="/cfb/tools/portal-compare-defense.html?p=avery-stone-900"' in a["body"]         # DEF-COMPARE
    assert "thrown away from" not in a["body"] and "throw away from a good" in t["body"]                       # the caution is the defensive backs'
    assert "has committed to Beta Tech" in t["body"] and "He has no defensive statistics on record for 2026." in b["body"]
    assert "Avery Stone" in pages["cfb/players"]["body"] and "3 defenders" in pages["cfb/players"]["body"]
    assert CP.dnum(3.0) == "3" and CP.dnum(9.5) == "9.5" and CP.dnum(None) == "—"
    # One id on both lists keeps the offensive page; a defender's earlier path goes to his page, never to the index.
    f.write_text(json.dumps({"window": 2027, "as_of": "2026-12-04", "groups": ["EDGE", "DB", "LB", "DL"], "players": [_defender(), _defender(id="101")]}), encoding="utf-8")
    assert sum(p["path"] == "cfb/players/sam-o-neal-jr-101" for p in CP.build(data)) == 1
    P.register_urls(data / "player_urls.json", [_defender(name="A. Stone")])
    P.register_urls(data / "player_urls.json", [_defender()])
    assert CP.redirects(data)["cfb/players/a-stone-900"] == "cfb/players/avery-stone-900"


def test_a_defender_with_enough_plays_gets_his_profile_and_the_models_standing(tmp_path):
    """DEF-PROFILE: a file that describes the profile gives a regular his percentiles, the table they are made from, what
    he made above a backup and his similar seasons, with the card's reason printed; a player under the minimums is told
    why he has none; every number in the summary is on the page."""
    data = _site(tmp_path, [_player()])
    head = {"model": "CFB defender profile v1.1.0", "state": "experimental", "reason": "its registered test was not passed", "season": 2026,
            "games_through": "2026-11-29", "min_plays": 300, "min_games": 6, "front_cut": 270, "regulars": {"LB": 1314, "S": 547, "EDGE": 830},
            "starters": {"LB": 2, "S": 2, "EDGE": 2}, "value_seasons": [2022, 2026], "similar_seasons": [2024, 2026], "n_similar": 3,
            "level_regulars": {"LB|G5": 465}, "min_level_pool": 30}

    def part(k, n, ct, adj, pct=None):
        return {"k": k, "n": n, "ct": ct, "raw": round(100 * ct / n, 2), "adj": adj,
                **({} if pct is None else {"shr": adj - 0.1, "pct": pct, "lp": pct + 6})}
    prof = {"pos": "LB", "plays": 742, "g": 11, "reg": True, "dab": 4.2, "tab": -3.5, "lvl": "G5",
            "c": [part("tkl", 742, 80.0, 10.5, 71), part("tfl", 742, 9.5, 1.2, 83), part("hav", 742, 12.5, 1.6, 64), part("sack", 351, 3.0, 0.8, 41),
                  part("hur", 351, 4.0, 1.1), part("pd", 322, 2.0, 0.6), part("int", 322, 1.0, 0.3)],
            "sim": [{"id": "901", "name": "Cole Reserve", "team": "Alpha State", "season": 2026, "lvl": "G5"},
                    {"id": "777", "name": "Old Timer", "team": "Beta Tech", "season": 2024, "lvl": "Power"}]}
    star = _defender(prof=prof)
    thin = _defender(id="901", name="Cole Reserve", grp="DB", room="DB", pos="S", prof={"pos": "S", "plays": 120, "g": 3, "reg": False})
    none = _defender(id="902", name="No Weight", grp="DL", room="DL", pos="DL")
    (data / "portal" / "defense_2027.json").write_text(json.dumps({"window": 2027, "as_of": "2026-12-06", "groups": ["EDGE", "DB", "LB", "DL"],
                                                                   "profile": head, "players": [star, thin, none]}), encoding="utf-8")
    pages = {p["path"]: p for p in CP.build(data)}
    a, t, n = (pages[f"cfb/players/{CP.path_for(d)}"]["body"] for d in (star, thin, none))
    assert "<h2>2026 profile</h2>" in a and "among 1,314 linebackers" in a and "83rd · 1.10" in a and "Highest: tackles for loss (83rd), tackles (71st)." in a
    assert "<td>not graded</td>" in a and a.count("not graded</td>") == 3 and "351 dropbacks" in a and "<td>10.78</td>" in a        # hurries, passes defended, interceptions
    assert "Disruption plays above a backup" in a and "+4.2" in a and "−3.5" in a and "top 2 linebackers by tackles" in a and "2022 to 2026" in a
    assert '<a href="/cfb/players/cole-reserve-901/">Cole Reserve</a> (Alpha State 2026, Group of Five)' in a and "Old Timer (Beta Tech 2024, Power conference)" in a
    assert "CFB defender profile v1.1.0 (experimental: its registered test was not passed)." in a and "has not passed its test" in a and "not a grade" not in a
    assert "against his own schedule" in a                                         # he played outside the Power conferences
    # 1.2.0: the same ranking within his level, in a column of its own, with the size of that group.
    assert "<th>Within his level</th>" in a.replace(' class="r"', "").replace(' class="l"', "") or "Within his level</th>" in a
    assert "<td>83rd</td><td>89th</td>" in re.sub(r'<td[^>]*>', "<td>", a) and "among the 465 linebackers with enough plays who played at his level (Group of Five)" in a
    old = dict(star, prof={**prof, "c": [{k: v for k, v in c.items() if k != "lp"} for c in prof["c"]]})
    old["prof"].pop("lvl")
    (data / "portal" / "defense_2027.json").write_text(json.dumps({"window": 2027, "as_of": "2026-12-06", "groups": ["EDGE", "DB", "LB", "DL"],
                                                                   "profile": {k: v for k, v in head.items() if k != "level_regulars"},
                                                                   "players": [old, thin, none]}), encoding="utf-8")
    b = {p["path"]: p for p in CP.build(data)}[f"cfb/players/{CP.path_for(star)}"]["body"]
    assert "Within his level" not in b and "<h2>2026 profile</h2>" in b            # a file from before it has no such column
    # The test never covered players from below FBS, and their backups are nearly all from one season: his page says both.
    assert "has not been checked for players from his level" not in a and "almost all this last season" not in a
    low = _defender(prof=prof, lvl="FCS")
    (data / "portal" / "defense_2027.json").write_text(json.dumps({"window": 2027, "as_of": "2026-12-06", "groups": ["EDGE", "DB", "LB", "DL"],
                                                                   "profile": head, "players": [low, thin, none]}), encoding="utf-8")
    c = {p["path"]: p for p in CP.build(data)}[f"cfb/players/{CP.path_for(low)}"]["body"]
    assert "has not been checked for players from his level" in c and "almost all this last season" in c
    assert "highest mark is the 83rd percentile among linebackers for tackles for loss" in a
    summary = re.search(r'<p class="page-summary">(.*?)</p>', a, re.S).group(1)
    text = re.sub(r"<[^>]+>", " ", "".join(re.findall(r"<table.*?</table>", a, re.S)))
    assert not {x for x in _numbers(re.sub(r"&[a-z#0-9]+;", " ", summary)) if x not in _numbers(text) and x.rstrip(".") not in _numbers(text)}
    assert "a line in 3 games" in t and "under the 300 plays and 6 games a percentile needs" in t and "pbars" not in t and "not a grade" in t
    assert "He has no profile for 2026" in n and "Above a backup" not in n


def test_a_defender_who_has_only_announced_says_so_on_his_page(tmp_path):
    """DEF-ANNOUNCED: no filing date to state, so the page gives the day he said he would transfer and that he is not
    in the portal yet; a player with a portal entry reads as before."""
    data = _site(tmp_path, [_player()])
    said = _defender(st="announced", ann="2026-12-03", entered=None)
    filed = _defender(id="901", name="Cole Reserve", url="cole-reserve-901", st="portal")
    (data / "portal" / "defense_2027.json").write_text(json.dumps({"window": 2027, "as_of": "2026-12-06", "groups": ["EDGE", "DB", "LB", "DL"],
                                                                   "announced": 1, "players": [said, filed]}), encoding="utf-8")
    pages = {p["path"]: p for p in CP.build(data)}
    a, b = (pages[f"cfb/players/{CP.path_for(d)}"]["body"] for d in (said, filed))
    assert "He said on December 3, 2026 that he will transfer and is not in the portal yet." in a and "He entered the transfer portal" not in a
    assert "Said he will transfer; not in the portal yet" in a and "<td>December 3, 2026</td>" in re.sub(r"<td[^>]*>", "<td>", a)
    assert "He entered the transfer portal on December 2, 2026." in b and "not in the portal yet" not in b


def test_a_program_with_nobody_moving_says_so_and_its_title_names_the_portal(tmp_path):
    """Every program on the board has a block; a current team's page with a block is retitled, and its description
    keeps the rating sentence and adds the block's counts."""
    data = _site(tmp_path, [_player()])
    (data / "teams.json").write_text(json.dumps([
        {"id": "Alpha State", "slug": "alpha-state", "name": "Alpha State", "seasons": [2025, 2026]},
        {"id": "Beta Tech", "slug": "beta-tech", "name": "Beta Tech", "seasons": [2025, 2026]},
        {"id": "Gamma", "slug": "gamma", "name": "Gamma", "seasons": [2025, 2026]},
        {"id": "Old U", "slug": "old-u", "name": "Old U", "seasons": [2025]}]), encoding="utf-8")
    (data / "meta.json").write_text(json.dumps({"seasons": [2025, 2026]}), encoding="utf-8")
    (data / "portal" / "index.json").write_text(json.dumps({"windows": [{"window": 2027, "as_of": "2026-12-04", "opens": "2027-01", "players": 1}]}),
                                                encoding="utf-8")
    (data / "portal" / "programs_2027.json").write_text(json.dumps({"programs": [{"team": "Beta Tech"}, {"team": "Old U"}]}), encoding="utf-8")
    b = CP.team_sections(data)
    assert set(b) == {"alpha-state", "beta-tech", "old-u"}                       # Gamma: no one moving, not on the board
    assert "No Beta Tech player is listed as leaving" in b["beta-tech"] and "portal-board.html?prog=Beta%20Tech" in b["beta-tech"]
    assert "<li>" not in b["beta-tech"] and "Leaving (1)" in b["alpha-state"]
    heads = CP.team_heads(data)
    # Beta Tech is on the board, so it has a portal page of its own (PORTAL-PROGRAM) and its team page keeps its
    # ratings title; its block links that page first. Old U left FBS: its title stays too.
    assert heads == {"alpha-state": ("Alpha State transfer portal and 2026 power rating", 1, 0)}
    assert b["beta-tech"].index('href="/cfb/portal/beta-tech/"') < b["beta-tech"].index("portal-board.html?prog=Beta%20Tech")
    assert "/cfb/portal/" not in b["alpha-state"]
    old = "Alpha State (Sun Belt) through week 14 of 2026: 8–5, power rating +5.5, 38th of 138 FBS teams. Offense, defense, polls and every game by week."
    new = CP.team_description(old, 1, 2)
    assert new.startswith(old.split(". ")[0] + ". Transfer portal: 1 player leaving, 2 committed.") and 120 <= len(new) <= 155
    assert "Transfer portal: its openings" in CP.team_description(old, 0, 0)
    assert CP.team_description("Short.", 1, 0) == "Short."                     # nothing fits: the page keeps what it had
    page = ('<head><title>Alpha State football 2026: power rating by week – Sparvi</title>\n<meta name="description" content="A &amp; B. Tail.">\n'
            '<meta property="og:title" content="Alpha State football 2026: power rating by week">\n<meta property="og:description" content="A &amp; B. Tail.">'
            '<meta name="twitter:title" content="Alpha State football 2026: power rating by week"></head>')
    out = CP.retitle(page, "Alpha State transfer portal", lambda d: d.replace("Tail", "Portal > all"))
    assert "<title>Alpha State transfer portal – Sparvi</title>" in out and out.count('content="Alpha State transfer portal"') == 2
    assert out.count('content="A &amp; B. Portal &gt; all."') == 2 and "power rating by week" not in out
    long = "Bartholomew Fitzgerald-Montana"
    assert CP.team_title("Florida International", 2031) == "Florida International transfer portal, 2031 rating"
    assert CP.team_title(long, 2031) == f"{long} portal, 2031 rating"


def test_every_current_teams_new_title_and_description_fit_and_are_unique():
    """On the committed data: each retitled page's title fits the site's limit and starts with the team, each
    description built from the team's own one is 120 to 155 characters, and no two teams share either."""
    from cfb import team_summary as S
    from sparvi.config import cfb
    data = ROOT / "site" / "data" / "cfb"
    teams = json.loads((data / "teams.json").read_text(encoding="utf-8"))
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    last = meta["seasons"][-1]
    L = S.League(json.loads((data / f"team_week_{last}.json").read_text(encoding="utf-8")),
                 json.loads((data / f"team_games_{last}.json").read_text(encoding="utf-8")), teams)
    heads = CP.team_heads(data)
    titles, descs = set(), set()
    for t in teams:
        if t["slug"] not in heads:
            continue
        title, leaving, arriving = heads[t["slug"]]
        seasons = [s for s in t["seasons"] if s in meta["seasons"]]
        desc = CP.team_description(S.page_description(L, t, last, seasons[0], cfb().season, last), leaving, arriving)
        assert title.startswith(t["name"]) and len(title) <= CP.TITLE_BUDGET and str(last) in title and "portal" in title, title
        assert 120 <= len(desc) <= 155 and "ransfer portal" in desc, desc
        titles.add(title)
        descs.add(desc)
    assert len(titles) == len(descs) == len(heads) and (not heads or len(heads) > 100)


def test_a_team_page_lists_its_defenders_too_and_links_its_defensive_openings(tmp_path):
    """DEF-TEAM: defenders join the same two lists, after the offense and front to back; a team with only defenders
    moving gets a block; a program on the defenders' file links its openings; a defenders' file for another window adds
    nobody."""
    data = _site(tmp_path, [_player()])
    idx = data / "portal" / "index.json"
    idx.write_text(json.dumps({"windows": [{"window": 2027, "as_of": "2026-12-04", "opens": "2027-01", "players": 4}]}), encoding="utf-8")
    lb = _defender()                                                                       # leaving Alpha State, uncommitted
    cb = _defender(id="901", name="Cole Corner", url="cole-corner-901", pos="CB", grp="DB", room="DB", dest="Alpha State", **{"from": "Beta Tech"})
    edge = _defender(id="902", name="Zed Rush", url="zed-rush-902", pos="EDGE", grp="EDGE", room="DL", st="announced", ann="2026-12-03", entered=None)
    both = _defender(id="101", name="Sam O'Neal Jr.")                                      # also on the offense's records: once
    doc = {"window": 2027, "as_of": "2026-12-04", "groups": ["EDGE", "DB", "LB", "DL"], "players": [lb, cb, edge, both],
           "programs": [{"team": "Alpha State", "lvl": "G5"}], "need": {"by": {}, "shown": 15, "order": {}}}
    f = data / "portal" / "defense_2027.json"
    f.write_text(json.dumps(doc), encoding="utf-8")
    b = CP.team_sections(data)
    a, t = b["alpha-state"], b["beta-tech"]
    assert "Leaving (3)" in a and "Committed here (1)" in a and a.count("Sam O") == 1
    assert a.index("Sam O") < a.index("Zed Rush") < a.index("Avery Stone") < a.index("Cole Corner")
    assert '<a href="/cfb/players/zed-rush-902/">Zed Rush</a> <span class="muted">EDGE</span>' in a
    assert '<a href="/cfb/players/cole-corner-901/">Cole Corner</a> <span class="muted">CB, from <a href="/cfb/teams/beta-tech/">Beta Tech</a>' in a
    assert "tight ends and defenders only" in a and "portal-defense.html?prog=Alpha%20State" in a and "listed against them by rule" in a
    assert "Leaving (1)" in t and "portal-defense.html?prog=" not in t                      # only a defender moving: still a block
    pages = {p["path"] for p in CP.build(data)}
    assert {"cfb/players/zed-rush-902", "cfb/players/avery-stone-900", "cfb/players/cole-corner-901"} <= pages   # every link has a page
    doc.pop("need")
    f.write_text(json.dumps(doc), encoding="utf-8")
    assert "defensive openings</a>." in CP.team_sections(data)["alpha-state"]
    f.rename(data / "portal" / "defense_2026.json")                                        # an older window's defenders are not in the portal now
    idx.write_text(json.dumps({"windows": [{"window": 2027, "as_of": "2026-12-04", "opens": "2027-01", "players": 4},
                                           {"window": 2026, "as_of": "2026-01-20", "opens": "2026-01", "players": 4}]}), encoding="utf-8")
    b = CP.team_sections(data)
    assert "Leaving (1)" in b["alpha-state"] and "defenders" not in b["alpha-state"] and "beta-tech" not in b
