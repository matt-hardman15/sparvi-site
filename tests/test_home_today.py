"""REV-20 (site/build/home_today.py): the home page's Today block, from made-up files and from the committed data."""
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


def test_each_finding_from_its_file(tmp_path):
    assert H.findings(tmp_path) == [] and H.block([]) == ""                       # no files: no block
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
    games, playoff, portal, top, nfl = H.findings(tmp_path)
    assert games == ('<a href="/cbb/today/">1 college basketball game on Monday, December 21</a>, each with a forecast recorded before tip-off.'
                     ' <span class="muted">(Sparvi Rating v1.0.0)</span>')
    assert playoff.startswith('Y wins the <a href="/cfb/playoff/">College Football Playoff</a> in 43% of simulations and X in 22%, through the games of December 19.')
    assert playoff.endswith('<span class="muted">(CFB power rating v1.1.1, experimental)</span>') and "Z" not in playoff      # a team that is out is not named
    assert portal == '<a href="/cfb/players/">1,631 offensive players and 898 defenders</a> are on the transfer portal boards for the January 2027 window, as of December 21.'
    assert top.startswith('<a href="/cbb/teams/a-m/">A&amp;M</a> has the best Sparvi Rating in college basketball through December 20: +48.5 points')
    assert "v1.0.0" not in top                                                    # the model is named once, on the games line
    assert nfl.startswith('Through week 2 of 2026, the <a href="/nfl/teams/sf/">San Francisco 49ers</a> lead the NFL in') and nfl.endswith("(+0.249).")
    put(tmp_path, "cbb/today.json", {"day": "2026-12-25", "games": [], "model": "Sparvi Rating (college basketball team rating) v1.0.0"})
    put(tmp_path, "cfb/cfp_bracket.json", {"through": "2027-01-19", "champion": "Y", "teams": [{"team": "Y", "reach": [1, 1], "out": None}]})
    later = H.findings(tmp_path)
    assert later[2].endswith('<span class="muted">(Sparvi Rating v1.0.0)</span>')    # with no games line, the rating line names it
    assert len(later) == 4 and later[0] == 'Y won the <a href="/cfb/playoff/">College Football Playoff</a>.'    # no games that day: no line


def test_the_block_from_the_committed_data_is_linked_and_says_no_odds():
    items = H.findings()
    assert len(items) >= 2
    html = H.block(items)
    assert html.startswith('<section id="today" class="today"><h2>Today</h2><ul class="today-list"><li>') and html.count("<li>") == len(items)
    for x in items:
        assert re.search(r'<a href="/[a-z]', x), x
    assert "odds" not in html.lower() and "pick" not in html.lower()
    assert H.findings() == items                                                   # nothing in it comes from the clock
