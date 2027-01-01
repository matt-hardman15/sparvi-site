"""Kickers and punters on the portal board (ST-PAGES): the listing's data on synthetic tables, never real data, and the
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

from cfb.portal import players as P  # noqa: E402
from cfb.portal import specialists as SP  # noqa: E402

DAY = pd.Timestamp("2026-12-04")


def _stats(rows: list[tuple]) -> pd.DataFrame:
    """(player, team, category, statType, stat) rows as the season statistics hold them."""
    return pd.DataFrame(rows, columns=["playerId", "team", "category", "statType", "stat"])


class _Loader:
    def __init__(self, stats: pd.DataFrame, teams: list[str]):
        self.stats, self.teams, self.tables = stats, teams, {"players_stats_2026": None}

    def load(self, name, as_of, columns=None):
        df = pd.DataFrame({"school": self.teams}) if name.startswith("teams_") else self.stats
        return df[columns] if columns else df


KICKER = [("1", "A", "kicking", k, v) for k, v in (("FGM", 15.0), ("FGA", 19.0), ("LONG", 54.0), ("XPM", 33.0), ("XPA", 34.0), ("PTS", 78.0), ("PCT", 0.789))]
PUNTER = [("2", "A", "punting", k, v) for k, v in (("NO", 52.0), ("YDS", 2290.0), ("LONG", 61.0), ("In 20", 18.0), ("TB", 4.0), ("YPP", 44.0))]
BOTH = [("3", "B", "kicking", k, v) for k, v in (("FGM", 0.0), ("FGA", 0.0), ("LONG", 0.0), ("XPM", 2.0), ("XPA", 2.0), ("PTS", 2.0))] + \
       [("3", "B", "punting", k, v) for k, v in (("NO", 10.0), ("YDS", 400.0), ("LONG", 55.0), ("In 20", 0.0), ("TB", 0.0))]
OTHER = [("4", "C", "kicking", k, v) for k, v in (("FGM", 5.0), ("FGA", 10.0), ("LONG", 40.0), ("XPM", 9.0), ("XPA", 10.0), ("PTS", 24.0))] + \
        [("5", "A", "rushing", "YDS", 80.0)]


def test_a_line_holds_only_the_kind_he_has_and_a_longest_only_when_there_is_one():
    """specialists.lines and _line: a row a player and team; a punter has no kicking line (not 0 for 0); a kicker who
    made no field goal has no longest; the source's own rates (PCT, YPP) are not kept; a rusher has no row."""
    L = _Loader(_stats(KICKER + PUNTER + BOTH + OTHER), ["A", "B"])
    w = SP.lines(L, 2026, DAY)
    assert sorted(w["pid"]) == ["1", "2", "3", "4"] and list(w.columns) == ["pid", "team", *SP.KEYS]
    got = {r.pid: SP._line(r) for r in w.itertuples()}
    assert got["1"] == {"fgm": 15, "fga": 19, "fgl": 54, "xpm": 33, "xpa": 34, "pts": 78}
    assert got["2"] == {"pn": 52, "pyd": 2290, "pl": 61, "in20": 18, "tb": 4}
    assert got["3"] == {"fgm": 0, "fga": 0, "xpm": 2, "xpa": 2, "pts": 2, "pn": 10, "pyd": 400, "pl": 55, "in20": 0, "tb": 0}
    assert SP.lines(_Loader(_stats([]), []), 2025, DAY).empty                       # a season with no table
    assert set(SP.KICKING) | set(SP.PUNTING) == set(SP.KEYS) and SP.POSITIONS == ("K", "P")


def test_the_fbs_rates_are_totals_over_fbs_teams_only(monkeypatch):
    """specialists.fbs_rates: made and attempted, punts and yards over the teams in FBS that season; team C is not."""
    from cfb.fit import model as M
    monkeypatch.setattr(M, "done", lambda s: pd.Timestamp(f"{s + 1}-02-01"))
    L = _Loader(_stats(KICKER + PUNTER + BOTH + OTHER), ["A", "B"])
    assert SP.fbs_rates(L, 2026, DAY) == {"season": 2026, "fgm": 15, "fga": 19, "xpm": 35, "xpa": 36, "pn": 62, "pyd": 2690, "kickers": 1, "punters": 2}


def test_the_listing_marks_its_loader_live_and_is_empty_without_entrants(monkeypatch):
    """As for the defenders' listing: in December last season is not complete, so rows marks the loader before it reads."""
    seen = {}

    class L:
        pass

    def entrants(L, t, as_of):
        seen["live"] = getattr(L, "_fit_live", False)
        return pd.DataFrame()
    monkeypatch.setattr(SP, "entrants", entrants)
    assert SP.rows(L(), 2027, "2026-12-04") == [] and seen["live"] is True


def test_the_file_gives_each_player_a_path_seasons_left_and_a_confirmed_count_in_its_place(tmp_path, monkeypatch):
    """specialists.document: the rows with the board's estimate of seasons left (a count confirmed by hand replaces it),
    each registered in the one registry of paths, and last season's FBS rates."""
    from cfb.portal import eligibility as EL
    rows = [{"id": "1", "name": "Kit Boot", "pos": "K", "exp": 3, "seasons": []}, {"id": "2", "name": "Pat Hang", "pos": "P", "exp": 4, "seasons": []}]
    monkeypatch.setattr(SP, "rows", lambda L, t, as_of: rows)
    monkeypatch.setattr(SP, "fbs_rates", lambda L, s, as_of: {"season": s})
    monkeypatch.setattr(EL, "confirmed", lambda t: {"2": 2})
    urls = tmp_path / "player_urls.json"
    urls.write_text(json.dumps({"900": ["avery-stone-900"]}), encoding="utf-8")

    class L:
        pass
    doc = SP.document(L(), 2027, "2026-12-04", urls)
    assert doc["window"] == 2027 and doc["as_of"] == "2026-12-04" and doc["positions"] == ["K", "P"] and doc["numbers"] == {"season": 2026}
    a, b = doc["players"]
    assert (a["left"], a.get("left_by"), a["url"]) == (2, None, "kit-boot-1") and (b["left"], b["left_by"], b["url"]) == (2, "hand", "pat-hang-2")
    assert json.loads(urls.read_text(encoding="utf-8")) == {"1": ["kit-boot-1"], "2": ["pat-hang-2"], "900": ["avery-stone-900"]}     # the registry only grows


# ---- the pages -------------------------------------------------------------------------------------------------------
NUMBERS = {"season": 2026, "fgm": 2260, "fga": 2990, "xpm": 6420, "xpa": 6600, "pn": 7100, "pyd": 305300, "kickers": 170, "punters": 160}


def _kicker(**kw) -> dict:
    d = {"id": "700", "name": "Kit Boot", "pos": "K", "from": "Alpha State", "lvl": "G5", "ht": 72, "wt": 185, "exp": 3, "left": 2, "dest": None,
         "entered": "2026-12-02", "st": "portal", "url": "kit-boot-700",
         "seasons": [{"season": 2025, "team": "Alpha State", "lvl": "G5", "g": 13, "fgm": 4, "fga": 7, "fgl": 41, "xpm": 12, "xpa": 12, "pts": 24},
                     {"season": 2026, "team": "Alpha State", "lvl": "G5", "g": 12, "fgm": 15, "fga": 19, "fgl": 54, "xpm": 33, "xpa": 34, "pts": 78}]}
    d.update(kw)
    return d


def _punter(**kw) -> dict:
    d = {"id": "701", "name": "Pat Hang", "pos": "P", "from": "Gamma", "lvl": "FCS", "ht": 75, "wt": 205, "exp": 4, "left": 1, "left_by": "hand",
         "dest": "Alpha State", "entered": "2026-12-03", "st": "portal", "url": "pat-hang-701",
         "seasons": [{"season": 2026, "team": "Gamma", "lvl": "FCS", "g": None, "pn": 9, "pyd": 405, "pl": 61, "in20": 3, "tb": 1}]}
    d.update(kw)
    return d


def _site(tmp_path: Path, specialists: list[dict], window: int = 2027) -> Path:
    from test_cfb_player_pages import _player
    from test_cfb_player_pages import _site as base
    data = base(tmp_path, [_player()])
    (data / "portal" / "index.json").write_text(json.dumps({"windows": [{"window": 2027, "as_of": "2026-12-04", "opens": "2027-01", "players": 4}]}), encoding="utf-8")
    (data / "portal" / f"specialists_{window}.json").write_text(json.dumps(
        {"window": window, "as_of": "2026-12-04", "positions": ["K", "P"], "numbers": NUMBERS, "players": specialists}), encoding="utf-8")
    return data


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d[\d,]*\.?\d*", text))


def test_the_summary_takeaway_title_and_description_are_made_from_his_own_numbers():
    head = {"numbers": NUMBERS}
    k, p = {**_kicker(), "window": 2027}, {**_punter(), "window": 2027}
    assert CP.sp_summary(k) == ("Kit Boot is a kicker from Alpha State (Group of Five), 6'0\", 185 pounds. He entered the transfer portal on December 2, 2026. "
                                "In 2026 he made 15 of 19 field goals (78.9%) with a long of 54 and 33 of 34 extra points for Alpha State.")
    assert CP.sp_takeaway(k, head) == ("He made 78.9% of his field goals in 2026 at the Group of Five level, above the 75.6% that FBS teams made. "
                                       "That was 19 attempts, so one kick is 5.3 points of his rate. He has 2 seasons left by an estimate.")
    assert CP.sp_summary(p).endswith("has committed to Alpha State. In 2026 he punted 9 times for 405 yards (45.0 a punt), 3 of them inside the 20 for Gamma.")
    assert CP.sp_takeaway(p, head) == ("He averaged 45.0 yards a punt in 2026 at the FCS level, above the 43.0 that FBS teams averaged, on 9 punts. "
                                       "He has committed to Alpha State.")
    # The comparison is of the rates as printed: two that print alike are the same, and one under is below.
    same = {**k, "seasons": [{**k["seasons"][-1], "fgm": 756, "fga": 1000}]}
    assert "75.6% of his field goals in 2026 at the Group of Five level, the same as the 75.6% that FBS teams made" in CP.sp_takeaway(same, head)
    # A handful of kicks is a count, never a rate: in the takeaway, the summary and the description.
    few = {**k, "lvl": "Power", "seasons": [{"season": 2026, "team": "Alpha State", "lvl": "Power", "g": 12, "fgm": 0, "fga": 1, "xpm": 0, "xpa": 0, "pts": 0}]}
    assert CP.sp_takeaway(few, head) == "He made 0 of 1 field goal in 2026, too few for a rate to say anything. He has 2 seasons left by an estimate."
    assert "In 2026 he made 0 of 1 field goal for Alpha State." in CP.sp_summary(few) and ": 0 of 1 field goal in 2026. " in CP.sp_titles(few, False, True)[1]
    two = {**p, "seasons": [{**p["seasons"][-1], "pn": 2, "pyd": 93}]}
    assert CP.sp_takeaway(two, head).startswith("He punted 2 times in 2026 at the FCS level, too few for an average to say anything. ")
    assert "he punted 2 times for 93 yards, 3 of them" in CP.sp_summary(two) and ": 2 punts in 2026. " in CP.sp_titles(two, False, True)[1]
    assert ", below the 75.6% " in CP.sp_takeaway({**k, "seasons": [{**k["seasons"][-1], "fgm": 10}]}, head)
    only_xp = {**k, "left": None, "seasons": [{"season": 2026, "team": "Alpha State", "lvl": "G5", "g": 12, "fgm": 0, "fga": 0, "xpm": 2, "xpa": 2, "pts": 2}]}
    assert CP.sp_takeaway(only_xp, head) == "He attempted no field goal in 2026 and made 2 of 2 extra points."
    none = {**k, "seasons": [], "left": None}
    assert CP.sp_takeaway(none, head) == "He has no kicking or punting statistics on record for 2026 to go by."
    assert CP.sp_summary(none).endswith("He has no kicking or punting statistics on record for 2026.")
    title, desc = CP.sp_titles(k, False, True)
    assert title == "Kit Boot transfer portal: stats and status"
    assert desc == ("Kit Boot, Alpha State kicker, in the transfer portal: 15 of 19 field goals (78.9%) in 2026. Kicking and punting by season, size, "
                    "level and seasons left.")
    assert CP.sp_titles({**k, "window": 2026}, False)[0] == "Kit Boot 2026 transfer portal profile and stats"         # an earlier window keeps its year
    assert CP.sp_titles(p, True, True)[0] == "Pat Hang (Gamma) transfer portal: stats and status"
    for x in (k, p, none, only_xp, few, two, {**k, "name": "Bartholomew Featherstonehaugh-Wolstenholme III", "from": "Middle Tennessee State"}):
        t, d = CP.sp_titles(x, False, True)
        assert len(t) <= CP.TITLE_BUDGET and 120 <= len(d) <= 155, (t, len(d), d)


def test_a_kicker_and_a_punter_each_get_a_page_of_their_season_lines_with_no_grade(tmp_path):
    """ST-PAGES: a page each from the specialists' file: every number in the summary and the takeaway is in the page's
    tables or its notes, the FBS rate is beside his, nothing is ranked or projected, a thin line is noindex, the index
    lists them, and an earlier path redirects to the page."""
    thin = _kicker(id="702", name="Few Kicks", url="few-kicks-702",
                   seasons=[{"season": 2026, "team": "Alpha State", "lvl": "G5", "g": 12, "fgm": 1, "fga": 2, "fgl": 33, "xpm": 3, "xpa": 3, "pts": 6}])
    blank = _punter(id="703", name="No Line", url="no-line-703", seasons=[], dest=None)
    data = _site(tmp_path, [_kicker(), _punter(), thin, blank])
    pages = {p["path"]: p for p in CP.build(data)}
    for d in (_kicker(), _punter(), thin, blank):
        page = pages[f"cfb/players/{d['url']}"]
        body = page["body"]
        said = "".join(re.findall(r'<p class="(?:page-summary|takeaway)">(.*?)</p>', body, re.S))
        rest = re.sub(r"<[^>]+>", " ", "".join(re.findall(r"<table.*?</table>", body, re.S)) + "".join(re.findall(r'<p class="note">.*?</p>', body, re.S)))
        have = _numbers(rest) | {"6", "0", "3"}                                     # his height, said in feet and inches
        missing = {n.rstrip(".") for n in _numbers(re.sub(r"&[a-z#0-9]+;", " ", said))} - {n.rstrip(".") for n in have} - {"5.3"}   # 100 / attempts
        assert not missing, (d["name"], missing, said)
        assert len(page["title"]) <= CP.TITLE_BUDGET and 120 <= len(page["desc"]) <= 155, (page["title"], len(page["desc"]))
        assert body.count('<a href="/') >= 3 and "CollegeFootballData.com" in body and "not a grade" in body
        assert not any(w in body for w in ("percentile", "Projected", "Best landing spots", "Value index", "fit model", "experimental"))
    k, p, t, b = (pages[f"cfb/players/{u}"] for u in ("kit-boot-700", "pat-hang-701", "few-kicks-702", "no-line-703"))
    assert not k["noindex"] and t["noindex"] and b["noindex"] and p["noindex"]      # under ten kicks and punts, or no line: a page, not indexed
    assert "<td>15 of 19</td><td>78.9%</td><td>54</td><td>33 of 34</td><td>78</td>" in k["body"] and "<td>4 of 7</td><td>57.1%</td>" in k["body"]
    assert "FBS teams made 2,260 of 2,990 field goals (75.6%) and 6,420 of 6,600 extra points (97.3%), over 170 players" in k["body"]
    assert "Kicking by season" in k["body"] and "Punting by season" not in k["body"] and "Seasons left (estimate)" in k["body"]
    assert "<td>9</td><td>405</td><td>45.0</td><td>61</td><td>3</td><td>1</td>" in p["body"] and "Kicking by season" not in p["body"]
    assert "FBS teams averaged 43.0 yards a punt over 7,100 punts by 160 players" in p["body"]
    assert "may not be his whole season" not in k["body"] and "The source does not say how many of an FCS team's games its line holds" in p["body"]
    assert "Seasons left (from a public report)" in p["body"] and '<a href="/cfb/teams/alpha-state/">Alpha State</a>' in p["body"]
    assert "He has no kicking or punting statistics on record in the seasons shown." in b["body"]
    assert k["og"]["stats"] == [("Field goals", "15/19"), ("Made", "78.9%")] and p["og"]["stats"] == [("Punts", "9"), ("Yards a punt", "45.0")]
    idx = pages["cfb/players"]
    assert "Kit Boot" in idx["body"] and "4 kickers and punters" in idx["body"] and '<td data-k="11">K</td>' in idx["body"] and '<td data-k="12">P</td>' in idx["body"]
    assert 120 <= len(idx["desc"]) <= 155 and "kicker and punter" in idx["desc"]
    # A player with a page already keeps it; an earlier path goes to his page, never to the index.
    data2 = _site(tmp_path / "two", [_kicker(), _kicker(id="101")])
    assert sum(p["path"] == "cfb/players/sam-o-neal-jr-101" for p in CP.build(data2)) == 1
    P.register_urls(data / "player_urls.json", [_kicker(name="K. Boot")])
    P.register_urls(data / "player_urls.json", [_kicker()])
    assert CP.redirects(data)["cfb/players/k-boot-700"] == "cfb/players/kit-boot-700"


def test_a_team_page_lists_its_kickers_and_punters_after_everyone_else(tmp_path):
    """The team block: kickers and punters join the two lists last, a team with only one of them moving gets a block,
    the caption says who is covered, and a file for another window adds nobody."""
    data = _site(tmp_path, [_kicker(), _punter()])
    (data / "teams.json").write_text(json.dumps([{"id": "Alpha State", "slug": "alpha-state"}, {"id": "Beta Tech", "slug": "beta-tech"},
                                                 {"id": "Gamma", "slug": "gamma"}]), encoding="utf-8")
    b = CP.team_sections(data)
    a = b["alpha-state"]
    assert "Leaving (2)" in a and "Committed here (1)" in a and a.index("Sam O") < a.index("Kit Boot")
    assert '<a href="/cfb/players/kit-boot-700/">Kit Boot</a> <span class="muted">K</span>' in a
    assert '<a href="/cfb/players/pat-hang-701/">Pat Hang</a> <span class="muted">P, from <a href="/cfb/teams/gamma/">Gamma</a>' in a
    assert "receivers and tight ends and kickers and punters only" in a and "Leaving (1)" in b["gamma"]
    (data / "portal" / "defense_2027.json").write_text(json.dumps({"window": 2027, "as_of": "2026-12-04", "groups": ["LB"], "players": [
        {"id": "900", "name": "Avery Stone", "grp": "LB", "room": "LB", "pos": "LB", "from": "Alpha State", "lvl": "G5", "seasons": [], "dest": None}]}), encoding="utf-8")
    a = CP.team_sections(data)["alpha-state"]
    assert "receivers and tight ends, defenders, kickers and punters only" in a and a.index("Avery Stone") < a.index("Kit Boot")
    (data / "portal" / "specialists_2027.json").rename(data / "portal" / "specialists_2026.json")
    (data / "portal" / "index.json").write_text(json.dumps({"windows": [{"window": 2027, "as_of": "2026-12-04", "opens": "2027-01", "players": 4},
                                                                        {"window": 2026, "as_of": "2026-01-20", "opens": "2026-01", "players": 4}]}), encoding="utf-8")
    b = CP.team_sections(data)
    assert "Kit Boot" not in b["alpha-state"] and "tight ends and defenders only" in b["alpha-state"] and "gamma" not in b


# ---- the standing tests ----------------------------------------------------------------------------------------------
def test_the_longest_kick_is_kept_only_where_the_game_allows_one():
    """The source has a longest field goal of 92 yards and longests with no field goal made: left out, the counts kept."""
    far = [("1", "A", "kicking", k, v) for k, v in (("FGM", 3.0), ("FGA", 4.0), ("LONG", 92.0), ("XPM", 1.0), ("XPA", 1.0), ("PTS", 10.0))]
    none = [("2", "A", "kicking", k, v) for k, v in (("FGM", 0.0), ("FGA", 2.0), ("LONG", 41.0), ("XPM", 0.0), ("XPA", 0.0), ("PTS", 0.0))]
    punt = [("3", "A", "punting", k, v) for k, v in (("NO", 4.0), ("YDS", 160.0), ("LONG", 0.0), ("In 20", 1.0), ("TB", 0.0))]
    got = {r.pid: SP._line(r) for r in SP.lines(_Loader(_stats(far + none + punt), ["A"]), 2026, DAY).itertuples()}
    assert got["1"] == {"fgm": 3, "fga": 4, "xpm": 1, "xpa": 1, "pts": 10} and "fgl" not in got["2"] and got["3"] == {"pn": 4, "pyd": 160, "in20": 1, "tb": 0}


def test_the_standing_test_passes_a_real_looking_file_and_fails_each_doctored_one():
    from plausibility import cfb as PC
    doc = {"window": 2027, "as_of": "2026-12-04", "positions": ["K", "P"], "numbers": NUMBERS, "players": [_kicker(), _punter()]}
    urls = {"700": ["k-boot-700", "kit-boot-700"], "701": ["pat-hang-701"]}
    assert PC.specialist_problems(doc, 2027, urls) == ([], 2)

    def line(i: int, **kw) -> dict:
        ps = [dict(x) for x in doc["players"]]
        ps[i] = {**ps[i], "seasons": [*ps[i]["seasons"][:-1], {**ps[i]["seasons"][-1], **kw}]}
        return {**doc, "players": ps}
    doctored = {
        "more made than attempted": line(0, fgm=20), "a longest no field goal has": line(0, fgl=92), "points under the kicks made": line(0, pts=70),
        "half a kick": line(0, xpm=32.5), "a season outside the page's": line(0, season=2020), "an FCS team with a games count": line(1, g=11),
        "a punting line with no punts": line(1, pn=0), "a longest punt past the field": line(1, pl=120),
        "punters before kickers": {**doc, "players": doc["players"][::-1]}, "one player twice": {**doc, "players": [_kicker(), _kicker(), _punter()]},
        "another position": {**doc, "players": [_kicker(pos="LS"), _punter()]}, "a path the registry does not hold": {**doc, "players": [_kicker(url="k-boot-700"), _punter()]},
        "announced and filed": {**doc, "players": [_kicker(st="announced", ann="2026-12-01"), _punter()]}, "nine seasons left": {**doc, "players": [_kicker(left=9), _punter()]},
        "an FBS rate no season has": {**doc, "numbers": {**NUMBERS, "fgm": 2900}}, "punts that average 60": {**doc, "numbers": {**NUMBERS, "pyd": 426000}},
        "last season's rates for another season": {**doc, "numbers": {**NUMBERS, "season": 2025}}, "another window's file": {**doc, "window": 2026},
    }
    for what, d in doctored.items():
        assert PC.specialist_problems(d, 2027, urls)[0], what


def test_the_players_index_is_the_portals_one_page(tmp_path):
    """PORTAL-HOME: the index says what is on the list by side for the newest window, marks every row with its side, its
    window and its page (what the filters and the compare ticks read), links the two views by program, and loads its
    script. An older window's players are counted apart."""
    from test_cfb_player_pages import _defender, _player
    data = _site(tmp_path, [_kicker(), _punter()])
    (data / "portal" / "defense_2027.json").write_text(json.dumps({"window": 2027, "as_of": "2026-12-04", "groups": ["LB"], "players": [_defender()]}), encoding="utf-8")
    (data / "portal" / "index.json").write_text(json.dumps({"windows": [{"window": 2027, "as_of": "2026-12-04", "opens": "2027-01", "players": 4},
                                                                        {"window": 2026, "as_of": "2026-01-20", "opens": "2026-01", "players": 1}]}), encoding="utf-8")
    old = {"as_of": "2026-01-20", "model": "m", "model_state": "experimental", "proj_model": "p", "proj_state": "experimental", "tier_rules": {"2": "x"}}
    (data / "portal" / "board_2026.json").write_text(json.dumps({**old, "players": []}), encoding="utf-8")
    (data / "portal" / "players_2026.json").write_text(json.dumps({"window": 2026, "as_of": "2026-01-20", "players": [_player(id="55", name="Old Timer")]}), encoding="utf-8")
    # A program on the board has a transfer portal page of its own (PORTAL-PROGRAM): the menu and the list go there.
    (data / "portal" / "programs_2027.json").write_text(json.dumps({"programs": [{"team": "Alpha State"}]}), encoding="utf-8")
    built = {p["path"]: p for p in CP.build(data)}
    idx = built["cfb/players"]
    body = idx["body"]
    assert idx["h1"] == "Transfer portal" and idx["title"] == "College football transfer portal players" and 120 <= len(idx["desc"]) <= 155
    assert ("as of December 4, 2026: 1 quarterbacks, running backs, receivers and tight ends, 1 defender, and 2 kickers and punters in the "
            'January 2027 window, and <a href="/cfb/players/earlier-windows/">1 from earlier windows</a>.') in body
    assert '<tr data-side="o" data-cur="1" data-path="sam-o-neal-jr-101">' in body and '<tr data-side="d" data-cur="1" data-path="avery-stone-900">' in body
    assert '<tr data-side="k" data-cur="1" data-path="kit-boot-700">' in body
    # PORTAL-INDEX-WEIGHT: an earlier window's rows are not in the index (a quarter of a 1.2 MB page was rows it hid). They
    # have a page of their own, which the index links and names for its script, so every player's page is a static link away.
    assert 'data-cur="0"' not in body and "old-timer-55" not in body and '<table class="s-table static lefts sortable paged" id="players" data-earlier="/cfb/players/earlier-windows/">' in body
    # PORTAL-INDEX-PHONE: the way to the list is under the title, before the cards; the list draws its first rows and the
    # script adds the rest (one number in the builder, the script and the stylesheet); a row's first cell names its school,
    # which a narrow screen draws under the name. The earlier windows' page is the plain table.
    assert body.index('id="pf-jump"><a class="btn" href="#pf">') < body.index("portal-ways")
    assert body.index('classList.add("pf-js")') < body.index('<table class="s-table static lefts sortable paged"')
    step = CP.INDEX_STEP
    css = (ROOT / "site" / "assets" / "css" / "sparvi.css").read_text(encoding="utf-8")
    pjs = (ROOT / "site" / "assets" / "js" / "portal-index.js").read_text(encoding="utf-8")
    assert f"tbody tr:nth-child(n+{step + 1})" in css and f"var STEP = {step}," in pjs and "table.paged tr.later { display: none; }" in css
    assert re.search(r'data-path="sam-o-neal-jr-101"><td data-s="[^"]+"><a href="/cfb/players/sam-o-neal-jr-101/">', body)
    assert "pf-js" not in built["cfb/players/earlier-windows"]["body"] and "paged" not in built["cfb/players/earlier-windows"]["body"]
    old_page = built["cfb/players/earlier-windows"]
    assert old_page["title"] == "Transfer portal players from earlier windows" and len(old_page["title"]) <= 60 and 120 <= len(old_page["desc"]) <= 155
    assert old_page["noindex"] is False and old_page["h1"] == "Earlier transfer portal windows" and old_page["h1"] != idx["h1"]
    assert re.search(r'<tr data-side="o" data-cur="0" data-path="old-timer-55"><td data-s="[^"]+"><a href="/cfb/players/old-timer-55/">Old Timer</a></td>', old_page["body"])
    assert "before the January 2027 window: 1 in the January 2026 window." in old_page["body"] and 'data-cur="1"' not in old_page["body"]
    assert 'id="players"><thead>' in old_page["body"] and "sort-table.js" in old_page["body"] and "portal-index.js" not in old_page["body"]
    assert all(h in old_page["body"] for h in ('href="/cfb/players/"', 'href="/cfb/tools/portal-board.html"', 'href="/cfb/portal/"'))
    assert body.index('id="pf"') < body.index('id="cmp"') < body.index('id="players"') and '<script defer src="/assets/js/portal-index.js">' in body
    assert 'href="/cfb/tools/portal-board.html"' in body and 'href="/cfb/tools/portal-defense.html"' in body and 'href="/cfb/teams/"' in body
    # The two boards, named for their side, come first as large cards; then a program's portal page; then the list.
    assert ('<a class="card-link" href="/cfb/tools/portal-board.html"><span class="kicker">In detail</span><h2>Offense board</h2>' in body
            and '<a class="card-link" href="/cfb/tools/portal-defense.html"><span class="kicker">In detail</span><h2>Defense board</h2>' in body)
    assert body.index("portal-ways") < body.index("<h2>By program</h2>") < body.index('<h2 id="every-player">') < body.index('id="pf"')
    assert '<option value="/cfb/portal/alpha-state/">Alpha State: 3 leaving, 1 committed</option>' in body
    assert 'Most movement so far: <a href="/cfb/portal/alpha-state/">Alpha State</a> (4)' in body


def test_the_hub_and_the_navbar_link_the_portal_once_and_every_tool_links_back():
    """PORTAL-HOME (Matt, Dec 9 2026): one way into the portal from the college football page and the navbar; the four
    tools are reached from that page and each says where it is."""
    site = ROOT / "site"
    hub = (site / "cfb" / "index.qmd").read_text(encoding="utf-8")
    assert hub.count('class="card-link" href="/cfb/players/"') == 1 and "/cfb/tools/portal-" not in hub
    nav = (site / "_quarto.yml").read_text(encoding="utf-8")
    assert nav.count("href: /cfb/players/") == 1 and "cfb/tools/portal-" not in nav
    for f in ("portal-board", "portal-defense", "portal-compare", "portal-compare-defense"):
        assert "](/cfb/players/)" in (site / "cfb" / "tools" / f"{f}.qmd").read_text(encoding="utf-8"), f
    # Each board's heading says which side it is.
    assert 'title: "Transfer portal: offense board"' in (site / "cfb" / "tools" / "portal-board.qmd").read_text(encoding="utf-8")
    assert 'title: "Transfer portal: defense board"' in (site / "cfb" / "tools" / "portal-defense.qmd").read_text(encoding="utf-8")
    js = (site / "assets" / "js" / "portal-index.js").read_text(encoding="utf-8")
    assert 'u.set("q"' not in js and "st.text" in js                               # typed text is never put in the address

