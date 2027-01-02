"""PORTAL-PROGRAM (site/build/cfb_programs.py): a program's transfer portal page, offense and defense together, and the
list of programs. The pieces on made-up data, then every page on the committed data."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "site" / "build"))

import cfb_players as CP  # noqa: E402
import cfb_programs as G  # noqa: E402

DATA = ROOT / "site" / "data" / "cfb"


def test_a_title_leads_with_the_program_and_the_portal_and_fits():
    assert G.title("Kansas") == "Kansas transfer portal: openings and fits"          # the longest wording that fits the budget
    assert G.title("Kansas").startswith("Kansas transfer portal") and len(G.title("Kansas")) <= CP.TITLE_BUDGET
    long = "Bartholomew Fitzgerald-Montana State Polytechnic"
    assert G.title(long) == f"{long} transfer portal"                    # nothing shorter keeps both; the name is never cut
    d = G.description("Kansas", "January 2027 window", 9, 0)
    assert d.startswith("Kansas transfer portal, January 2027 window: 9 players leaving and 0 committed") and G.DESC_MIN <= len(d) <= G.DESC_MAX
    assert "nobody leaving or committed yet" in G.description("Kansas", "January 2027 window", 0, 0)
    assert "1 player leaving" in G.description("Kansas", "January 2027 window", 1, 2)


def test_the_openings_are_said_as_the_boards_say_them():
    assert G.open_text("QB", 0.035, 0.0) == ("No one at QB has entered the portal so far. Expected to open up anyway: about 3.5% of last season's "
                                             "dropbacks at QB, from players in their later seasons.")
    assert G.open_text("WR", 0.447, 0.108).startswith("Expected to open up: about 44.7% of last season's targets at WR: 10.8% from portal entries filed so far")
    assert "went to underclassmen, who count as returning" in G.open_text("TE", 0.001, 0.0)
    assert G.open_text("RB", None, None) == "No estimate of what opens at RB."
    # BOARD-FIVE-YEAR: a file whose openings go by the eligibility clock says so, and that it is an estimate.
    assert G.open_text("QB", 0.36, 0.0, 5).endswith("dropbacks at QB, from players out of eligibility by Sparvi's estimate.")
    assert G.open_text("WR", 0.447, 0.108, 5).endswith("the rest from players out of eligibility by Sparvi's estimate.")
    assert "went to players with a season left, who count as returning" in G.open_text("TE", 0.001, 0.0, 5)
    assert G.openings(None) == G.OPENINGS and "whose 5 years to play have run out by Sparvi's estimate" in G.openings(5)[0]
    assert "confirm a player's eligibility with the school" in G.openings(5)[1] and "rate" not in " ".join(G.openings(5))
    assert G.defense_read(None) == "" and G.defense_read({"numbers": {}}) == G.DEFENSE_READ
    assert "whose 5 years to play have run out" in G.defense_read({"numbers": {"clock_years": 5}})
    assert G.defense_text({"tkl": 0.504, "tkl_p": 0.158, "hav": 0.419}) == "about 50.4% of its tackles (15.8% through the portal so far) and 41.9% of its disruption"
    assert G.defense_text({"tkl": 0.611, "tkl_p": 0.0, "hav": None}) == "about 61.1% of its tackles"
    assert G.defense_text(None) == G.defense_text({"tkl": None}) == "no tackles on record"
    # A declared player (Dec 14 2026): the draft's part beside the portal's, or alone.
    assert G.defense_text({"tkl": 0.504, "tkl_p": 0.158, "tkl_d": 0.12, "hav": 0.419}).startswith(
        "about 50.4% of its tackles (15.8% through the portal so far, 12.0% to the NFL draft) and")
    assert G.defense_text({"tkl": 0.2, "tkl_p": 0.0, "tkl_d": 0.2, "hav": None}) == "about 20.0% of its tackles (20.0% to the NFL draft)"
    assert G.declared_line([], "") == "" and G.declared_line(["A <B> (linebackers)", "C D (front)"], "") == (
        '<p class="muted">Declared for the NFL draft, so counted as leaving: A &lt;B&gt; (linebackers), C D (front).</p>')


def test_a_room_names_recruits_and_never_rates_them():
    rooms = {"range_level": 0.8, "recruit_class": 2027,
             "programs": {"Alpha State": {"QB": {"players": [["1", "Sam <Q>", 0.893, 0.401, 0.0, 0.908]], "more": 2, "signees": ["A One", "B Two"]}}}}
    h = G.room_html("Alpha State", "QB", rooms)
    assert "3 players from last season" in h and "Sam &lt;Q&gt;" in h and "89%" in h and "40% <span class=\"muted\">(0%–91%)</span>" in h
    assert "The first 1 by projected share; 2 more follow." in h and "Committed recruits (2027 class): A One, B Two." in h
    assert "star" not in h.lower() and "rating" not in h.lower()
    assert G.room_html("Alpha State", "QB", None) == ""                                    # no rooms file: the section is left out
    assert "0 players from last season" in G.room_html("Alpha State", "RB", rooms)         # a room with nobody listed says so


def test_a_program_is_placed_among_the_programs_by_its_own_numbers():
    """REV-18: where a program stands is counted from the programs on the board. A tie never claims a place, a share too
    small to print is not called an opening, and the paragraph is left out when there is nothing to say."""
    progs = [{"team": "A", "open": {"QB": 0.6, "RB": 0.1, "WR": 0.2, "TE": 0.0}}, {"team": "B", "open": {"QB": 0.6, "RB": 0.3, "WR": 0.1, "TE": 0.0}},
             {"team": "C", "open": {"QB": 0.001, "RB": 0.0, "WR": 0.0, "TE": 0.0}}, {"team": "D", "open": {}}]
    defense = {"programs": [{"team": "A", "open": {"DL": {"tkl": 0.5}, "LB": {"tkl": 0.2}, "DB": {"tkl": None}}}, {"team": "B", "open": {"DL": {"tkl": 0.1}}}]}
    s = G.standings(progs, {"A": 9, "B": 9, "C": 0, "D": 2}, defense)
    assert s["A"]["leaving"] == (9, 2) and s["A"]["offense"] == ("QB", 0.6, 1, 2) and s["A"]["defense"] == ("DL", 0.5, 1, 1)      # B ties it on both counts
    a = G.standing_text("A", s["A"])
    assert a.startswith('<p id="standing"><strong>Among the 4 programs on the board.</strong> It has 9 players listed as leaving, more than 2 of the other 3 programs.')
    assert "largest expected opening on offense is at quarterback: about 60.0% of last season&#x27;s dropbacks, more than at 1 of the other 2 programs." in a
    assert "On defense its largest expected loss is up front: about 50.0% of that room&#x27;s tackles, more than at any other program." in a
    c = G.standing_text("C", s["C"])
    assert "leaving" not in c and "Little of last season&#x27;s offense is expected to open so far." in c and "defense" not in c
    assert "offense" not in s["D"] and "more than 1 of the other 3 programs" in G.standing_text("D", s["D"])
    assert G.standing_text("E", None) == "" and G.standing_text("E", {"n": 4, "leaving": (0, 0)}) == ""


def test_the_reading_notes_are_said_once_on_the_list():
    pages = G.build(DATA)
    idx = next(p for p in pages if p["path"] == "cfb/portal")
    assert '<h2 id="read">' in idx["body"] and G.OPENINGS[0] in idx["body"].replace("&#x27;", "'")
    for p in pages:
        if p is idx:
            continue
        b = p["body"]
        assert G.OPENINGS[0] not in b and "Disruption is tackles for loss" not in b and b.count(f'href="{G.READ}"') >= 2, p["path"]
        assert "No recruiting ratings are shown." in b and "which is " in b, p["path"]              # the limits and each model's state stay on the page
        assert b.count(f'href="{G.TESTED}"') == 1 and "why-state" not in b, p["path"]                # REV-18b: the test record is on the list's page
    board = json.loads((DATA / "portal" / f"board_{max(w['window'] for w in json.loads((DATA / 'portal' / 'index.json').read_text(encoding='utf-8'))['windows'] if w.get('players'))}.json").read_text(encoding="utf-8"))
    assert '<h2 id="tested">' in idx["body"] and CP.e(board["model"]) in idx["body"] and f"which is {board['model_state']}" in idx["body"]
    if board.get("model_reason"):
        assert CP.e(board["model_reason"]) in idx["body"]
    else:
        assert G.PASSED in idx["body"]
        assert 'id="standing"' in b or "nobody listed as leaving" in b, p["path"]


def test_every_program_has_a_page_from_the_committed_data():
    pages = G.build(DATA)
    idx = next(p for p in pages if p["path"] == "cfb/portal")
    progs = [p for p in pages if p is not idx]
    t = max(w["window"] for w in json.loads((DATA / "portal" / "index.json").read_text(encoding="utf-8"))["windows"] if w.get("players"))
    on_file = json.loads((DATA / "portal" / f"programs_{t}.json").read_text(encoding="utf-8"))["programs"]
    slugs = {x["id"]: x["slug"] for x in json.loads((DATA / "teams.json").read_text(encoding="utf-8"))}
    assert {p["path"] for p in progs} == {f"cfb/portal/{slugs[x['team']]}" for x in on_file} and len(progs) > 100
    # Titles and descriptions: unique, in range, the program and the portal first.
    assert len({p["title"] for p in pages}) == len({p["desc"] for p in pages}) == len(pages)
    for p in pages:
        assert len(p["title"]) <= CP.TITLE_BUDGET and G.DESC_MIN <= len(p["desc"]) <= G.DESC_MAX, (p["path"], len(p["title"]), len(p["desc"]))
        assert not p["noindex"] and p["og"]["title"]
    for p in progs:
        team = p["h1"].removesuffix(" in the transfer portal")
        assert p["title"].startswith(f"{team} transfer portal") and p["desc"].startswith(f"{team} transfer portal")
        b = p["body"]
        text = re.sub(r"<[^>]+>", " ", b)
        assert "None" not in text and "null" not in text and "nan" not in text.lower().split() and len(text.split()) >= 300, p["path"]
        # One page: who is moving, the offense position by position, the defense, how to read it.
        ids = re.findall(r'<h[23] id="([a-z]+)"', b)
        assert ids[:6] == ["moves", "offense", "qb", "rb", "wr", "te"] and ids[-1] == "read", (p["path"], ids)
        links = re.findall(r'href="([^"]+)"', b)
        assert all(x.startswith(("/", "https://collegefootballdata.com")) for x in links)
        assert f"/cfb/teams/{p['path'].split('/')[-1]}/" in links and "/cfb/portal/" in links and "/cfb/players/" in links
        assert sum("portal-board.html?prog=" in x for x in links) >= 5                    # the board's view of the program, and of each position
        assert "CollegeFootballData.com" in b and "No recruiting ratings are shown" in b
    # Every entrant named on a page has a page of his own, or is plain text.
    named = {x for p in progs for x in re.findall(r'href="(/cfb/players/[^"/]+/)"', p["body"])}
    reg = json.loads((DATA / "player_urls.json").read_text(encoding="utf-8"))
    known = {f"/cfb/players/{u}/" for v in reg.values() for u in v}
    assert named and named <= known
    # The list of programs links every one of them.
    assert {f"/{p['path']}/" for p in progs} <= set(re.findall(r'href="([^"]+)"', idx["body"]))
    assert idx["h1"] == "Transfer portal by program" and len(progs) == idx["body"].count("<tr><td data-c=")
    # PORTAL-HUB-PHONE: the search's place is first on the list's page and its script is linked; a program's page opens with the way
    # down it, to the sections it has and no other, each a whole path.
    assert idx["body"].startswith('<div class="controls portal-jump" id="pg-find"></div>') and '<script defer src="/assets/js/program-find.js">' in idx["body"]
    assert "A page for each of the" not in idx["body"]                                  # the opening is said once (the description says it)
    for p in progs:
        b, at = p["body"], f"/{p['path']}/"
        assert b.startswith('<p class="portal-jump" id="pp-jump">') and G.JUMP not in b, p["path"]
        jumps = re.findall(r'<a class="btn" href="([^"]+)">', b[:b.index("</p>")])
        assert jumps and jumps == [f"{at}#{k}" for k in G.JUMPS if f'<h2 id="{k}">' in b] and jumps[0] == f"{at}#moves", (p["path"], jumps)


def test_program_links_from_the_portals_pages_come_here():
    js = (ROOT / "site/assets/js/sparvi.js").read_text(encoding="utf-8")
    assert "S.cfbProgramHref = (t) => `/cfb/portal/${t.slug}/`;" in js
    for f in ("portal-board", "portal-defense", "portal-compare", "portal-compare-defense"):
        assert "S.cfbProgramLink(teams, name, esc(name))" in (ROOT / f"site/cfb/tools/{f}.qmd").read_text(encoding="utf-8"), f
    from static_pages import portal as SP
    teams = {"Alpha State": {"slug": "alpha-state", "seasons": [2025, 2026]}, "Old U": {"slug": "old-u", "seasons": [2025]}}
    assert SP._team(teams, "Alpha State") == '<a href="/cfb/portal/alpha-state/">Alpha State</a>'        # a clean address: static rows can link it
    assert SP._team(teams, "Old U") == '<a href="/cfb/teams/old-u/">Old U</a>' and SP._team(teams, "Gamma & Co") == "Gamma &amp; Co"


def test_every_program_gets_an_offensive_line_section_with_no_statistic():
    """Dec 14 2026: the linemen listed as leaving a program and those committed to it, as the rosters describe them, the
    declared ones named, and the sentence that says the record has no statistics. A program with nobody says so."""
    link = lambda t: "—" if not t else f"<a>{t}</a>"                                      # noqa: E731
    row = lambda **kw: {"id": "1", "name": "Otto Wall", "pos": "OT", "from": "Alpha", "lvl": "Power", "ht": 77, "wt": 310, "exp": 3, "left": 2,   # noqa: E731
                        "seasons": [], "url": "otto-wall-1", **kw}
    doc = {"players": [row(), row(id="2", name="Gus <Pull>", pos="IOL", url="gus-pull-2", dest="Beta", left=None, wt=None),
                       row(id="3", name="Al Said", url="al-said-3", **{"from": "Gamma"}, lvl="FCS", dest="Alpha", st="announced")],
           "declared": [{"name": "Dan Draft", "pos": "OG", "from": "Alpha", "day": "2026-12-12"}]}
    a = G.line_html("Alpha", doc, link)
    assert '<h2 id="line">Offensive line: in the portal and committed</h2>' in a
    assert "<p>2 offensive linemen from Alpha are in the transfer portal, and 1 has committed to it.</p>" in a
    assert '<a href="/cfb/players/otto-wall-1/">Otto Wall</a></td><td class=l>Tackle</td><td>6&#x27;5&quot;, 310 lb</td><td>2</td><td>—</td>' in a
    assert "Gus &lt;Pull&gt;</a></td><td class=l>Interior</td><td>6&#x27;5&quot;</td><td>—</td><td><a>Beta</a></td>" in a
    assert 'Al Said</a> <span class="muted">(announced)</span></td><td class=l>Tackle</td><td class=l><a>Gamma</a></td><td>FCS</td>' in a
    assert "Declared for the NFL draft, so counted as leaving: Dan Draft (OG)." in a and G.NO_LINE_STATS in a
    b = G.line_html("Beta", doc, link)
    assert "<p>No offensive lineman from Beta is in the transfer portal, and 1 has committed to it.</p>" in b and "<strong>In the portal</strong>" not in b
    z = G.line_html("Zeta", doc, link)
    assert "<p>No offensive lineman from Zeta is in the transfer portal, and none has committed to it, so far.</p>" in z and "<table" not in z and G.NO_LINE_STATS in z
    assert G.line_html("Alpha", None, link) == ""
    import re
    assert not re.search(r"\d+(\.\d+)?%", a)                                              # no share, rate or grade anywhere in the section
