"""Team logos (LOGOS-1, LOGOS-2): every team page has its file, and the scripts and the build write the same tag."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "site" / "build"))
sys.path.insert(0, str(ROOT / "scripts"))

import pull_logos  # noqa: E402
import team_logos  # noqa: E402


def test_every_team_page_has_its_logo_file():
    """A page asks for /assets/logos/<sport>/<slug>.webp without looking first, so a team without a file is a broken
    image on its row. A new team in site/data: `uv run python scripts/pull_logos.py --sources`."""
    doc = pull_logos.load()
    assert pull_logos.problems(doc) == []
    assert {s: len(pull_logos.teams(s)) for s in doc["teams"]} == {s: len(t) for s, t in doc["teams"].items()}


def test_no_logo_is_loaded_from_another_host():
    """The source addresses stay in the manifest: nothing a browser is sent may name the host they came from."""
    for f in [ROOT / "site" / "assets" / "js" / "sparvi.js", ROOT / "site" / "build" / "team_logos.py", ROOT / "site" / "assets" / "css" / "sparvi.css"]:
        text = f.read_text(encoding="utf-8")
        assert "espncdn" not in text and "mlbstatic" not in text, f.name
    assert team_logos.src("nfl", "kc") == "/assets/logos/nfl/kc.webp"


def test_the_script_and_the_build_write_the_same_tag():
    js = (ROOT / "site" / "assets" / "js" / "sparvi.js").read_text(encoding="utf-8")
    m = re.search(r"S\.teamLogo = \(sport, slug\) => \(slug \? `([^`]+)` : \"\"\);", js)
    assert m, "Sparvi.teamLogo is not where this test reads it"
    assert m.group(1).replace("${sport}", "cfb").replace("${slug}", "alabama") == team_logos.img("cfb", "alabama")
    assert team_logos.img("cfb", "no-such-team") == "" and team_logos.img("cfb", None) == ""


def test_the_heading_takes_the_logo_once():
    page = '<main><h1 class="title">Alabama Crimson Tide</h1><p>x</p></main>'
    once = team_logos.headed(page, "cfb", "alabama")
    assert once.count('<img class="team-mark" src="/assets/logos/cfb/alabama.webp" alt="" width="44" height="44">') == 1
    assert once.index("<img") < once.index("Alabama") and team_logos.headed(once, "cfb", "alabama") == once
    assert team_logos.headed(page, "cfb", "no-such-team") == page


def test_every_team_code_an_article_table_shows_has_a_file():
    """An article's table writes the tag from the code or slug in its row, without looking for the file (LOGOS-2)."""
    import json

    data = ROOT / "site" / "data"
    read = lambda name: json.loads((data / name).read_text(encoding="utf-8"))  # noqa: E731
    want = {("mlb", r["org"]) for r in read("baseball/farm_orgs.json")}
    want |= {("mlb", r["org"]) for f in ("rule5_hitters", "rule5_pitchers") for r in read(f"baseball/{f}.json")}
    alt = read("baseball/altitude.json")["pitchers"]
    want |= {("aaa", r["team"]) for r in alt} | {("mlb", r["org"]) for r in alt if r.get("org")}
    want |= {("nfl", r["team"]) for r in read("nfl/jax_history.json")["seasons"]}
    want |= {("nfl", t["id"]) for t in read("nfl/teams.json")}
    missing = sorted((s, c) for s, c in want if not team_logos.has(s, c.lower()))
    assert not missing, missing
    for name in ("home_court.json", "three_point.json"):
        slugs = {m for m in re.findall(r'"slug": ?"([^"]+)"', (data / "cbb" / name).read_text(encoding="utf-8"))}
        assert slugs and all(team_logos.has("cbb", s) for s in slugs), name


def test_a_baseball_club_heading_takes_its_level_logo():
    page = '<main><h1 class="title">Omaha Storm Chasers</h1></main>'
    assert '<img class="team-mark" src="/assets/logos/aaa/oma.webp"' in team_logos.headed(page, "aaa", "oma")
    assert '<img class="team-mark" src="/assets/logos/mlb/kc.webp"' in team_logos.headed(page, "mlb", "kc")
    assert {len(pull_logos.teams(s)) for s in pull_logos.BASEBALL} == {30}


def test_a_missing_logo_becomes_a_transparent_square():
    import io

    from PIL import Image

    im = Image.open(io.BytesIO(pull_logos.fitted(None))).convert("RGBA")
    assert im.size == (pull_logos.SIZE, pull_logos.SIZE) and im.getchannel("A").getextrema() == (0, 0)
