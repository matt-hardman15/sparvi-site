"""Search titles: every generated team and player page names its team or player first and carries the season its page
shows; titles and descriptions stay inside the site's limits (site/build/seo.py: 60 characters with the " – Sparvi"
suffix, 120 to 155 for a description); and no two pages share a title, within a generator or across them.

Runs on the committed site/data, with no render. tests/test_site.py repeats the duplicate check on the rendered site.
"""
import importlib.util
import json
import re
import sys
from collections import Counter

import pytest

from cfb import team_summary as cfbs
from nfl import team_summary as nfls
from sparvi.config import ROOT, cfb, nfl
from sparvi.urls import player_path

BUILD = ROOT / "site" / "build"
DATA = ROOT / "site" / "data"
sys.path.insert(0, str(BUILD))
TITLE_MAX = 60 - len(" – Sparvi")
YEAR = re.compile(r"(?<!\d)(?:19|20)\d\d(?!\d)")


def load(name):
    spec = importlib.util.spec_from_file_location(name, BUILD / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read(*parts):
    return json.loads(DATA.joinpath(*parts).read_text(encoding="utf-8"))


def baseball_players():
    """(generator, name the title must start with, season it must carry, title, description) for every player page."""
    sm, pp = load("summarize"), load("player_pages")
    season = read("baseball", "meta.json")["season"]
    players = [read("baseball", "players", f"{i}.json") for i in read("baseball", "players_index.json")]
    n = Counter(p["name"] for p in players)
    out = [("baseball player", p["name"], season, *pp.titles(p, sm.final(p), season, n[p["name"]] > 1)) for p in players]
    return out, players, season


def baseball_teams(players, season):
    bt = load("baseball_teams")
    pages = bt.build(players, DATA / "baseball", season, lambda p: f"/baseball/players/{player_path(p['id'], p['name'])}/")
    return [("baseball team", t["h1"] if t["path"] != "baseball/teams" else "", season, t["title"], t["desc"]) for t in pages]


def nfl_teams():
    season, first = nfl().season, nfl().first_season
    teams = read("nfl", "teams.json")
    L = nfls.League(read("nfl", f"team_week_{season}.json"), read("nfl", f"team_games_{season}.json"), teams)
    return [("nfl team", t["name"], season, nfls.page_title(t["name"], season, L, t["id"]), nfls.page_description(L, t["id"], season, first))
            for t in teams]


def cfb_teams():
    """Each team's page opens on its last FBS season in the data: that is the season its title must carry."""
    teams, meta, leagues, out = read("cfb", "teams.json"), read("cfb", "meta.json"), {}, []
    for t in teams:
        seasons = [s for s in t["seasons"] if s in meta["seasons"]]
        last = seasons[-1]
        if last not in leagues:
            leagues[last] = cfbs.League(read("cfb", f"team_week_{last}.json"), read("cfb", f"team_games_{last}.json"), teams)
        out.append(("cfb team", t["name"], last, cfbs.page_title(t["name"], last, leagues[last], t["id"]),
                    cfbs.page_description(leagues[last], t, last, seasons[0], cfb().season, meta["seasons"][-1])))
    return out


def cfb_players():
    """A portal player's page is about one portal window (its kicker says so): the window of the record it is made from.
    A page in the newest window is of its own kind ("cfb portal now"): its title has no year (GROWTH-2). A page kept
    for a player who left the board (GSC-1) is "cfb kept": its title is his transfer status, with no year."""
    cp = load("cfb_players")
    players, heads = cp.load(DATA / "cfb")
    defenders, dhead = cp.def_load(DATA / "cfb")
    gone, _, _ = cp.dep_load(DATA / "cfb")
    newest = max([*heads, *([dhead["window"]] if dhead else [])])
    reg = json.loads((DATA / "cfb" / "player_urls.json").read_text(encoding="utf-8"))
    window, kept = {}, set()
    # Every kind of record the build makes a page from, each player once and in the build's order; a registered path wins.
    for p in [*players, *defenders, *cp.sp_load(DATA / "cfb")[0], *cp.ol_load(DATA / "cfb")[0], *gone]:
        path = (reg.get(p["id"]) or [p.get("url") or cp.path_for(p)])[-1]
        if path not in window:
            window[path] = p["window"]
            if "gone" in p:
                kept.add(path)
    out = []
    for t in cp.build(DATA / "cfb"):
        if t["path"] == "cfb/players":
            out.append(("cfb player", "", None, t["title"], t["desc"]))
            continue
        path = t["path"].removeprefix(cp.PREFIX)
        w = window[path]
        out.append(("cfb kept" if path in kept else "cfb portal now" if w == newest else "cfb player", t["h1"], w, t["title"], t["desc"]))
    return out


def cbb_players():
    cq = load("cbb_players")
    return [("cbb player", "", None, t["title"], t["desc"]) for t in cq.build(DATA / "cbb")[0]]      # none until the registry is published


def cbb_teams():
    ct = load("cbb_teams")
    if not (DATA / "cbb" / "team_games.json").exists():
        return []
    cc = load("cbb_conferences")
    return ([("cbb team", t["h1"] if t["path"] != "cbb/teams" else "", None, t["title"], t["desc"]) for t in ct.build(DATA / "cbb")]
            + [("cbb conference", "", None, t["title"], t["desc"]) for t in cc.build(DATA / "cbb")]
            + [("cbb leaders", "", None, t["title"], t["desc"]) for t in load("cbb_leaders").build(DATA / "cbb")]
            + [("cbb schedule", "", None, t["title"], t["desc"]) for t in load("cbb_schedule").build(DATA / "cbb")])


@pytest.fixture(scope="module")
def pages():
    bp, players, season = baseball_players()
    return bp + baseball_teams(players, season) + nfl_teams() + cfb_teams() + cfb_players() + cbb_teams() + cbb_players()


def test_every_generator_is_built(pages):
    n = Counter(p[0] for p in pages)
    assert n["baseball player"] > 1500 and n["baseball team"] == 61 and n["nfl team"] == 32 and n["cfb team"] > 130
    assert n["cfb player"] > 200 and n["cfb portal now"] > 200


def test_titles_and_descriptions_fit(pages):
    long = [(kind, title) for kind, _, _, title, _ in pages if not 0 < len(title) <= TITLE_MAX]
    assert not long, long[:5]
    off = [(kind, len(desc), desc) for kind, _, _, _, desc in pages if not 120 <= len(desc) <= 155]
    assert not off, off[:5]
    seen = Counter(desc for _, _, _, _, desc in pages)       # seo.py fails the build on a shared description too
    assert not [d for d, n in seen.items() if n > 1], [d for d, n in seen.items() if n > 1][:3]


def test_no_two_pages_share_a_title(pages):
    seen = Counter(title for _, _, _, title, _ in pages)
    assert not [t for t, n in seen.items() if n > 1], [t for t, n in seen.items() if n > 1][:5]


def test_titles_start_with_the_name_and_carry_the_season(pages):
    checked = 0
    for kind, name, season, title, _ in pages:
        if not name:                                      # an index page
            continue
        assert title.startswith(name), (kind, name, title)
        if kind == "cfb portal now":                      # the newest window's players: the search's words, no year
            assert not YEAR.search(title.removeprefix(name)) and "transfer portal" in title, title
            checked += 1
            continue
        if kind == "cfb kept":                            # a player who left the board: his transfer status, no year
            assert not YEAR.search(title.removeprefix(name)) and "transfer" in title, title
            checked += 1
            continue
        years = {int(y) for y in YEAR.findall(title.removeprefix(name))}
        want = season if isinstance(season, set) else {season} if season else None
        assert years and (want is None or years & want), (kind, title, season)
        checked += 1
    assert checked > 3500


def test_titles_are_plain(pages):
    for _, _, _, title, desc in pages:
        assert "—" not in title + desc and "  " not in title + desc, title
        assert not re.search(r"game-changing|unlock|dive in|leverage|elite|incredible", title + desc, re.I), title


def test_fallbacks_keep_the_name_and_the_season():
    """The longest names take a shorter title, never one without the season."""
    long = "Bartholomew Fitzgerald-Montana"            # 30 characters
    assert nfls.page_title(long, 2031) == f"{long} 2031: EPA by week"
    assert nfls.page_title(long + " Athletic Club", 2031) == f"{long} Athletic Club 2031"
    assert cfbs.page_title("Alabama", 2031) == "Alabama football 2031: power rating by week"
    assert cfbs.page_title("Florida International", 2031) == "Florida International football 2031: power rating"
    assert cfbs.page_title(long, 2031) == f"{long} football 2031"
    cp = load("cfb_players")
    p = {"from": "Alpha State", "pos": "QB", "window": 2031}
    assert cp.portal_title("Sam Lee", {**p, "from": "Ohio"}) == "Sam Lee, Ohio QB: 2031 transfer portal profile"
    assert cp.portal_title("Sam Lee", p) == "Sam Lee 2031 transfer portal profile and stats"
    assert cp.portal_title("Sam Example-Lee", p) == "Sam Example-Lee 2031 transfer portal profile"
    assert cp.portal_title(long, p) == f"{long}: 2031 portal"
    assert cp.portal_title(f"{long} (Alpha State)", p).startswith(long)
    # The newest window (GROWTH-2): the brief's title, then shorter ones that keep the name and "transfer portal".
    assert cp.portal_title("Sam Lee", p, True) == "Sam Lee transfer portal: stats and best fits"
    assert cp.portal_title("Sam Lee", p, True, "profile") == "Sam Lee transfer portal: stats and profile"
    assert cp.portal_title("Sam Example-Lee", p, True) == "Sam Example-Lee transfer portal stats and best fits"
    assert cp.portal_title(long, p, True) == f"{long} transfer portal"
    assert cp.portal_title(f"{long} (Alpha State)", p, True).startswith(long)
    assert all(len(cp.portal_title(w, p, True, what)) <= TITLE_MAX for w in ("Sam Lee", long, long * 2) for what in ("best fits", "profile"))


def test_leaderboard_title_takes_its_year_from_the_config():
    """The year in a hand-written page's title is the season's metadata key, never typed."""
    qmd = (ROOT / "site" / "baseball" / "tools" / "stuff-leaderboard.qmd").read_text(encoding="utf-8")
    title = re.search(r'(?m)^pagetitle: "(.*)"$', qmd).group(1)
    assert "MLB Stuff+ leaderboard {{< meta baseball.season >}}" in title and not YEAR.search(title)
    season = re.search(r'(?m)^  season: "(\d{4})"$', (ROOT / "site" / "_generated" / "baseball.yml").read_text(encoding="utf-8")).group(1)
    shown = title.replace("{{< meta baseball.season >}}", season)
    assert f"MLB Stuff+ leaderboard {season}" in shown and len(shown) <= TITLE_MAX
