"""REV-20, HOME-FRONT (site/build/home_today.py): the home page's tools column, from made-up files and from the committed data."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "site" / "build"))

import home_today as H  # noqa: E402


def put(root: Path, rel: str, obj) -> None:
    f = root / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(obj), encoding="utf-8")


def lines(data: Path) -> dict[str, str]:
    return {href: line for _, _, href, line in H.tools(data)}


def test_each_line_from_its_file(tmp_path):
    bare = H.tools(tmp_path)                                                         # no files: every tool, with its standing description
    assert len(bare) == len(H.TOOLS) and [r[3] for r in bare] == [H.e(t[4]) for t in H.TOOLS]
    put(tmp_path, "cbb/today.json", {"day": "2026-12-21", "games": [1], "model": "Sparvi Rating (college basketball team rating) v1.0.0"})
    put(tmp_path, "cbb/ratings.json", {"through": "2026-12-20", "teams": [{"team": "B <U>", "slug": "b", "rank": 2, "net": 30.0},
                                                                         {"team": "A&M", "slug": "a-m", "rank": 1, "net": 48.52}]})
    put(tmp_path, "cfb/cfp_bracket.json", {"through": "2026-12-19", "model": "CFB power rating v1.1.1", "status": "experimental: pending", "champion": None,
                                           "teams": [{"team": "X", "reach": [1, 0.224], "out": None}, {"team": "Y", "reach": [1, 0.4345], "out": None},
                                                     {"team": "Z", "reach": [0, 0.9], "out": "First round"}]})
    put(tmp_path, "cfb/portal/index.json", {"windows": [{"window": 2027, "as_of": "2026-12-21", "players": 1631, "defenders": 898, "opens": "2027-01"},
                                                        {"window": 2028, "as_of": "2027-06-01", "players": 0, "opens": "2028-01"}]})
    put(tmp_path, "nfl/meta.json", {"season": 2026})
    put(tmp_path, "nfl/teams.json", [{"id": "SF", "slug": "sf", "name": "San Francisco 49ers"}, {"id": "KC", "slug": "kc", "name": "Kansas City Chiefs"}])
    put(tmp_path, "nfl/team_week_2026.json", {"weeks": [1, 2], "teams": [
        {"id": "SF", "series": {"no_gt": {"off_epa_adj": [0.0, 0.2], "def_epa_adj": [0.0, -0.049]}}},
        {"id": "KC", "series": {"no_gt": {"off_epa_adj": [0.9, 0.1], "def_epa_adj": [0.0, 0.0]}}}]})
    got = lines(tmp_path)
    assert got["/cbb/today/"] == "1 game on Monday, December 21, each with a forecast recorded before tip-off."
    playoff = got["/cfb/playoff/"]
    assert playoff.startswith("Y wins the title in 43% of simulations and X in 22%, through the games of December 19.")
    assert playoff.endswith('<span class="muted">(CFB power rating v1.1.1, experimental)</span>') and "Z" not in playoff      # a team that is out is not named
    assert got["/cfb/players/"] == "1,631 offensive players and 898 defenders on the boards for the January 2027 window, as of December 21."
    top = got["/cbb/tools/team-ratings.html"]
    assert top.startswith('<a href="/cbb/teams/a-m/">A&amp;M</a> is first through December 20, at +48.5 points') and top.endswith("(Sparvi Rating v1.0.0)</span>")
    nfl = got["/nfl/tools/team-efficiency.html"]
    assert nfl.startswith('The <a href="/nfl/teams/sf/">San Francisco 49ers</a> lead through week 2 of 2026') and nfl.endswith("(+0.249).")
    put(tmp_path, "cbb/today.json", {"day": "2026-12-25", "games": []})
    put(tmp_path, "cfb/cfp_bracket.json", {"through": "2027-01-19", "champion": "Y", "teams": [{"team": "Y", "reach": [1, 1], "out": None}]})
    later = lines(tmp_path)
    assert later["/cfb/playoff/"] == "Y won the title." and later["/cbb/today/"].startswith("Every game today")   # no games that day: the standing line


def test_the_column_from_the_committed_data_is_linked_and_says_no_odds():
    rows = H.tools()
    html = H.block(rows)
    assert html.startswith('<div class="front-tools" id="today"><h2 class="no-anchor front-h">Tools and ratings</h2>') and html.count('class="front-tool"') == len(rows)
    assert len(re.findall(r'<h3 class="no-anchor"><a href="/[a-z]', html)) == len(rows) and "<aside" not in html   # Quarto moves an aside to the margin
    assert "odds" not in html.lower() and "pick" not in html.lower()
    assert H.tools() == rows                                                         # nothing in it comes from the clock
