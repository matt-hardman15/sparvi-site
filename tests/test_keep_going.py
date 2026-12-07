"""The "Keep going" block (TRAFFIC-4), without a rendered site: a small docs/ tree in tmp_path, the links each kind of
page gets and their order, and that a second run writes the same bytes."""
import re
import sys

import pytest

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "site" / "build"))
import keep_going as K  # noqa: E402, N812

MENU = ["cfb/tools/team-ratings.html", "cfb/tools/matchup.html", "cfb/tools/portal-board.html",
        "nfl/tools/team-efficiency.html", "nfl/tools/matchup.html", "baseball/tools/stuff-leaderboard.html", "baseball/tools/triple-a.html"]
NAV = '<nav><a href="/cfb/tools/portal-board.html">Board</a><a href="/about.html">About</a></nav>'


def page(h1, body="", date=None, head=""):
    meta = f'<meta name="dcterms.date" content="{date}">' if date else ""
    return f'<html><head>{meta}{head}</head><body>{NAV}<main>\n<h1 class="title">{h1}</h1>{body}\n</main> <!-- /main -->\n<footer>f</footer></body></html>'


def mentioned(*items):
    return '<section class="mentioned-in"><h2>Mentioned in</h2><ul>' + "".join(f'<li><a href="{u}">{t}</a></li>' for t, u in items) + "</ul></section>"


@pytest.fixture
def docs(tmp_path):
    files = {
        "index.html": page("Home"),
        "about.html": page("About", '<a href="/cfb/tools/matchup.html">m</a>'),
        "learn/epa/index.html": page("EPA", date="2026-11-01"),
        "cfb/index.html": page("College football"),
        "cfb/tools/team-ratings.html": page("Team ratings"),
        "cfb/tools/matchup.html": page("Matchup tool"),
        "cfb/tools/portal-board.html": page("Portal board"),
        "nfl/tools/team-efficiency.html": page("NFL team efficiency"),
        "nfl/tools/matchup.html": page("NFL matchup tool"),
        "baseball/tools/stuff-leaderboard.html": page("Pitch grades"),
        "baseball/tools/triple-a.html": page("Triple-A explorer"),
        # the newest article: a tool link (relative, the way Quarto writes them), two team links, one player link
        "cfb/new/index.html": page("New &amp; notable", '<p><a href="../../cfb/teams/">all</a> <a href="/cfb/teams/alabama/" class="entity-link">Alabama</a> '
                                   '<a href="../../cfb/tools/matchup.html?a=alabama#x">tool</a> <a href="/cfb/teams/georgia/">Georgia</a> '
                                   '<a href="/cfb/teams/alabama/">Alabama</a> <a href="/cfb/players/a-b-1/">A B</a> <a href="/cfb/teams/hidden/">Hidden</a></p>'
                                   '<details class="method">m</details>', date="2026-12-05"),
        "cfb/old/index.html": page("Old article", "<p>No links.</p>", date="2026-10-01"),
        "cfb/older/index.html": page("Older article", date="2026-09-01"),
        "cfb/teams/index.html": page("All teams"),
        "cfb/teams/alabama/index.html": page("Alabama Crimson Tide", "<p>x</p>\n" + mentioned(("New & notable", "/cfb/new/"))),
        "cfb/teams/georgia/index.html": page("Georgia Bulldogs"),
        "cfb/teams/hidden/index.html": page("Hidden", head='<meta name="robots" content="noindex">'),
        "cfb/players/a-b-1/index.html": page("A B", mentioned(("New & notable", "/cfb/new/"))),
        "nfl/only/index.html": page("The only NFL article", '<a href="/nfl/teams/jax/">Jacksonville</a>', date="2026-11-20"),
        "nfl/teams/index.html": page("All NFL teams"),
        "nfl/teams/jax/index.html": page("Jacksonville Jaguars", mentioned(("The only NFL article", "/nfl/only/"))),
        "baseball/one/index.html": page("A baseball article", date="2026-08-01"),
        "baseball/two/index.html": page("An earlier baseball article", date="2026-07-01"),
        "baseball/teams/index.html": page("Clubs"),
        "baseball/teams/aaa/dur/index.html": page("Durham Bulls"),
    }
    for rel, h in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(h, encoding="utf-8", newline="\n")
    return tmp_path


def block(docs, rel):
    h = (docs / rel).read_text(encoding="utf-8")
    navs = re.findall(r'<nav class="keep-going" aria-label="Keep going"><h2>Keep going</h2><ul>(.*?)</ul></nav>', h, re.S)
    assert len(navs) <= 1
    return re.findall(r'<li><span class="kind">(\w+)</span> <a href="([^"]*)">([^<]*)</a></li>', navs[0]) if navs else None


def test_article_tool_then_teams_then_the_newest_other_article(docs):
    K.run(docs, MENU)
    assert block(docs, "cfb/new/index.html") == [
        ("Tool", "/cfb/tools/matchup.html", "Matchup tool"),                 # the first tool link in its own <main>, not the navbar's
        ("Team", "/cfb/teams/alabama/", "Alabama Crimson Tide"),             # in order, once each; never the noindex page or a player
        ("Team", "/cfb/teams/georgia/", "Georgia Bulldogs"),
        ("Article", "/cfb/old/", "Old article")]
    # no tool link and no teams: the sport's first tool, the newest other article, then an older one to reach three
    assert block(docs, "cfb/old/index.html") == [("Tool", "/cfb/tools/team-ratings.html", "Team ratings"),
                                                 ("Article", "/cfb/new/", "New &amp; notable"), ("Article", "/cfb/older/", "Older article")]
    # a sport with one article: the other tools fill the block
    assert block(docs, "nfl/only/index.html") == [("Tool", "/nfl/tools/team-efficiency.html", "NFL team efficiency"),
                                                  ("Team", "/nfl/teams/jax/", "Jacksonville Jaguars"), ("Tool", "/nfl/tools/matchup.html", "NFL matchup tool")]


def test_tool_page_two_related_tools_and_the_newest_article(docs):
    K.run(docs, MENU)
    assert block(docs, "cfb/tools/matchup.html") == [("Tool", "/cfb/tools/portal-board.html", "Portal board"),      # a tie goes to the later tool
                                                     ("Tool", "/cfb/tools/team-ratings.html", "Team ratings"), ("Article", "/cfb/new/", "New &amp; notable")]
    assert block(docs, "cfb/tools/team-ratings.html")[:2] == [("Tool", "/cfb/tools/matchup.html", "Matchup tool"), ("Tool", "/cfb/tools/portal-board.html", "Portal board")]
    # one other tool in the sport: the same kind of tool from the nearest sport fills the second place
    assert block(docs, "nfl/tools/matchup.html") == [("Tool", "/nfl/tools/team-efficiency.html", "NFL team efficiency"),
                                                     ("Tool", "/cfb/tools/matchup.html", "Matchup tool"), ("Article", "/nfl/only/", "The only NFL article")]
    assert block(docs, "nfl/tools/team-efficiency.html")[1] == ("Tool", "/cfb/tools/team-ratings.html", "Team ratings")


def test_team_page_ratings_matchup_and_an_article_mentioned_in_does_not_show(docs):
    K.run(docs, MENU)
    h = (docs / "cfb/teams/alabama/index.html").read_text(encoding="utf-8")
    assert h.count('class="mentioned-in"') == 1 and h.index('class="mentioned-in"') < h.index('class="keep-going"') < h.index("</main>")
    assert block(docs, "cfb/teams/alabama/index.html") == [
        ("Tool", "/cfb/tools/team-ratings.html", "Team ratings"), ("Tool", "/cfb/tools/matchup.html?a=alabama", "Matchup tool"),
        ("Article", "/cfb/old/", "Old article")]                             # /cfb/new/ is already under "Mentioned in"
    assert block(docs, "cfb/teams/georgia/index.html")[2] == ("Article", "/cfb/new/", "New &amp; notable")
    # the NFL tool reads the team code in capitals; every article is already shown, so the team index completes the block
    assert block(docs, "nfl/teams/jax/index.html") == [("Tool", "/nfl/tools/team-efficiency.html", "NFL team efficiency"),
                                                       ("Tool", "/nfl/tools/matchup.html?a=JAX", "NFL matchup tool"), ("Teams", "/nfl/teams/", "All NFL teams")]
    # no matchup tool: the sport's second tool
    assert block(docs, "baseball/teams/aaa/dur/index.html") == [("Tool", "/baseball/tools/stuff-leaderboard.html", "Pitch grades"),
                                                                ("Tool", "/baseball/tools/triple-a.html", "Triple-A explorer"), ("Article", "/baseball/one/", "A baseball article")]


def test_every_block_has_three_to_five_links_that_resolve_and_none_to_itself(docs):
    done = K.run(docs, MENU)
    assert len(done) == 18
    for rel in done:
        links = block(docs, rel)
        hrefs = [u for _, u, _ in links]
        assert 3 <= len(links) <= 5 and len(set(hrefs)) == len(hrefs), rel
        for u in hrefs:
            assert u.startswith("/") and "utm_" not in u
            path = u.split("?")[0].lstrip("/")
            target = path + "index.html" if path.endswith("/") else path
            assert (docs / target).is_file() and target != rel, (rel, u)
            assert "noindex" not in (docs / target).read_text(encoding="utf-8")
        h = (docs / rel).read_text(encoding="utf-8")
        assert h.index("<main") < h.index(K.BEGIN) < h.index(K.END) < h.index("</main>") < h.index("<footer>")
        assert "<details" not in h or h.index("</details>") < h.index(K.BEGIN)


def test_pages_outside_the_rule_are_left_alone(docs):
    out = ["index.html", "about.html", "learn/epa/index.html", "cfb/index.html", "cfb/teams/index.html", "cfb/players/a-b-1/index.html",
           "cfb/teams/hidden/index.html"]
    before = {rel: (docs / rel).read_bytes() for rel in out}
    K.run(docs, MENU)
    for rel in out[:-1]:
        assert (docs / rel).read_bytes() == before[rel], rel
    assert block(docs, "cfb/teams/hidden/index.html")            # a team page that is noindex still gets a block; nothing links to it


def test_a_second_run_writes_the_same_bytes(docs):
    first = K.run(docs, MENU)
    one = {p: p.read_bytes() for p in docs.rglob("*.html")}
    assert K.run(docs, MENU) == first
    assert {p: p.read_bytes() for p in docs.rglob("*.html")} == one
    assert all(b.count(K.BEGIN.encode()) <= 1 for b in one.values())


def test_a_page_that_cannot_reach_three_links_stops_the_build(docs):
    for rel in ("cfb/old/index.html", "cfb/older/index.html", "cfb/tools/team-ratings.html", "cfb/tools/portal-board.html"):
        (docs / rel).unlink()
    with pytest.raises(SystemExit, match="keep_going"):
        K.run(docs, [m for m in MENU if (docs / m).exists()])


def test_the_menu_is_read_from_the_site_config():
    menu = K.menu()
    assert "cbb/teams/index.html" not in menu and {m.split("/")[0] for m in menu} == set(K.SPORTS)
    assert all(any(m == f"{s}/tools/matchup.html" for m in menu) for s in K.MATCHUP_PARAM)
