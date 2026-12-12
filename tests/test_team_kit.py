"""The team share kit (GROWTH-3, site/build/team_kit.py): four files for one college football team, every number from
the committed site data, the chart at a fixed size, links tagged by scripts/utm.py and none of it inside the site.

Runs on the committed site/data/cfb, with no render."""
import importlib.util
import json
import re
import subprocess
import sys

import pytest
from PIL import Image

from cfb.team_summary import power_n, power_rank, power_str
from scripts.utm import tagged
from sparvi.config import ROOT, cfb

spec = importlib.util.spec_from_file_location("team_kit", ROOT / "site" / "build" / "team_kit.py")
TK = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TK)
SEASON = cfb().season


@pytest.fixture(scope="module")
def league():
    return TK.load(TK.DATA, SEASON)


def rated(league):
    teams, wf, L = league
    return [t for t in teams if L.val(t["id"], "power") is not None]


def test_a_kit_is_four_files_and_the_chart_is_1200_by_675(tmp_path, league):
    t = rated(league)[0]
    d = TK.build(t["slug"], out=tmp_path)
    assert sorted(p.name for p in d.iterdir()) == ["chart.png", "embed.html", "finding.txt", "links.txt"]
    assert Image.open(d / "chart.png").size == (1200, 675)
    first = {p.name: p.read_bytes() for p in d.iterdir()}
    TK.build(t["slug"], out=tmp_path)                                  # a rerun on unchanged data changes no file
    assert {p.name: p.read_bytes() for p in d.iterdir()} == first


def test_the_finding_is_two_sentences_of_the_teams_own_numbers(league):
    teams, wf, L = league
    said = set()
    for t in rated(league):
        tid, text = t["id"], TK.finding(L, t, SEASON, wf["weeks"])
        p = TK.path_of(L, tid, wf["weeks"])
        series = [v for v in L.series[tid]["power"] if v is not None]
        assert p["now"] == series[-1] and p["lo"][1] == min(series) and p["hi"][1] == max(series)
        assert text.startswith(f"Through week {L.week} of {SEASON}, {t['name']} is {L.record(tid)} with a power rating of {power_str(p['now'])} points")
        assert f"{power_rank(L, tid)} of {power_n(L)}." in text
        assert len(re.findall(r"\.(?= |$)", text)) == 2 and "—" not in text, text      # two sentences, no em dash
        second = text.split(f"of {power_n(L)}. ")[1]
        if p["move"] == "rise":
            assert f"{abs(p['rise']):.1f} point" in second and f"{power_str(p['lo'][1])} after week {p['lo'][0]}" in second and "low" in second
            assert ("its high for the season" in second) == (p["fall"] == 0)
        elif p["move"] == "fall":
            assert f"{abs(p['fall']):.1f} point" in second and f"{power_str(p['hi'][1])} after week {p['hi'][0]}" in second and "high" in second
            assert ("its low for the season" in second) == (p["rise"] == 0)
        else:
            assert second == "Its rating has not moved all season."
        assert p["rise"] >= 0 and p["fall"] >= 0 and (p["move"] == "rise") == (p["rise"] >= p["fall"] and p["rise"] > 0)
        said.add(text)
    assert len(said) == len(rated(league)) > 130                       # every team's finding is its own


def test_the_week_of_a_low_or_high_is_the_latest_on_a_tie():
    class L:
        series = {"A": {"power": [1.0, 3.0, 1.0, 3.0, 2.0]}}
    p = TK.path_of(L, "A", [1, 2, 3, 4, 5])
    assert p["lo"] == (3, 1.0) and p["hi"] == (4, 3.0) and p["rise"] == 1.0 and p["fall"] == 1.0 and p["move"] == "rise"
    flat = type("F", (), {"series": {"A": {"power": [2.0, 2.0]}}})
    assert TK.path_of(flat, "A", [1, 2])["move"] == "flat"


def test_the_embed_credits_the_team_page_with_a_plain_link(tmp_path, league):
    t = rated(league)[0]
    d = TK.build(t["slug"], out=tmp_path)
    snippet, text = (d / "embed.html").read_text(encoding="utf-8"), (d / "finding.txt").read_text(encoding="utf-8").strip()
    assert snippet.count("<figure>") == 1 and 'src="chart.png"' in snippet and 'width="1200" height="675"' in snippet and "alt=" in snippet
    assert f'<a href="https://sparvi.io/cfb/teams/{t["slug"]}/">' in snippet and "utm_" not in snippet and "<script" not in snippet
    assert text.replace("&", "&amp;") in snippet or text in snippet


def test_the_links_are_the_taggers_own_three(tmp_path, league):
    t = rated(league)[0]
    lines = (TK.build(t["slug"], out=tmp_path) / "links.txt").read_text(encoding="utf-8").splitlines()
    path, campaign = f"/cfb/teams/{t['slug']}/", f"team-kit-{t['slug']}"
    assert lines == [f"outreach: {tagged(path, campaign, 'outreach')}", f"reddit: {tagged(path, campaign, 'reddit')}", f"x: {tagged(path, campaign, 'x')}"]
    assert "utm_source=outreach&utm_medium=email" in lines[0] and "utm_source=reddit&utm_medium=social" in lines[1]
    assert tagged(path, campaign, "x") == tagged(path, campaign)       # X stays the default, as before
    with pytest.raises(ValueError):
        tagged(path, campaign, "newsletter")
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "utm.py"), path, campaign, "reddit"], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == tagged(path, campaign, "reddit")


def test_the_kit_stays_out_of_the_site_and_the_repository():
    assert "team-kit/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert TK.OUT == ROOT / "team-kit" and ROOT / "site" not in TK.OUT.parents and ROOT / "docs" not in TK.OUT.parents
    post = (ROOT / "site" / "_quarto.yml").read_text(encoding="utf-8")
    assert "team_kit" not in post                                      # made on request, never by a render


def test_an_unknown_team_or_one_without_a_rating_is_refused(tmp_path, league):
    with pytest.raises(SystemExit, match="no college football team"):
        TK.build("not-a-team", out=tmp_path)
    teams, _, L = league
    gone = next((t for t in teams if L.val(t["id"], "power") is None), None)
    if gone:
        with pytest.raises(SystemExit, match="no power rating"):
            TK.build(gone["slug"], out=tmp_path)
    assert json.loads((TK.DATA / "teams.json").read_text(encoding="utf-8"))


def test_a_basketball_kit_is_the_team_pages_own_sentences_with_a_plain_credit(tmp_path):
    """GSC-4: a college basketball team's kit, from the files its page is made from; reruns change nothing."""
    ratings, meta = TK.cbb_load()
    t = ratings["teams"][len(ratings["teams"]) // 2]
    d = TK.cbb_build(t["slug"], out=tmp_path)
    assert d.name == f"cbb-{t['slug']}" and sorted(p.name for p in d.iterdir()) == ["chart.png", "embed.html", "finding.txt", "links.txt"]
    assert Image.open(d / "chart.png").size == (1200, 675)
    first = {p.name: p.read_bytes() for p in d.iterdir()}
    TK.cbb_build(t["slug"], out=tmp_path)
    assert {p.name: p.read_bytes() for p in d.iterdir()} == first
    ct = TK.cbb_module()
    text = (d / "finding.txt").read_text(encoding="utf-8").strip()
    assert text.startswith(ct.summary(t, len(ratings["teams"]), meta["season_label"], ratings["through"])) and "—" not in text
    snippet = (d / "embed.html").read_text(encoding="utf-8")
    assert f'<a href="https://sparvi.io/cbb/teams/{t["slug"]}/">' in snippet and "utm_" not in snippet and "alt=" in snippet
    assert all(f"utm_campaign=team-kit-cbb-{t['slug']}" in line for line in (d / "links.txt").read_text(encoding="utf-8").splitlines())
