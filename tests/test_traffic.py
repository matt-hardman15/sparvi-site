"""Traffic measurement (TRAFFIC-1): the campaign-link script, and two rules about the source: no internal link carries
campaign parameters, and nothing links to /me/ (the page that leaves the owner's own browser out of the counts)."""
import re
import subprocess
import sys

import pytest

from scripts.utm import tagged
from sparvi.config import ROOT

SITE = ROOT / "site"
DOCS = ROOT / "docs"


def test_tagged_link():
    assert tagged("/cbb/three-point-luck/", "three-point-luck") == \
        "https://sparvi.io/cbb/three-point-luck/?utm_source=x&utm_medium=social&utm_campaign=three-point-luck"
    # A tool's own view state and fragment are kept; campaign parameters already there are replaced, not doubled.
    assert tagged("/cbb/tools/matchup.html?a=duke&utm_source=old#method", "duke-unc") == \
        "https://sparvi.io/cbb/tools/matchup.html?a=duke&utm_source=x&utm_medium=social&utm_campaign=duke-unc#method"
    assert tagged("https://sparvi.io/about.html", "about").startswith("https://sparvi.io/about.html?utm_source=x")


@pytest.mark.parametrize("path,campaign", [("/x/", "Has Space"), ("/x/", ""), ("x/", "ok"), ("https://example.com/x/", "ok"), ("http://sparvi.io/x/", "ok")])
def test_tagged_refuses(path, campaign):
    with pytest.raises(ValueError):
        tagged(path, campaign)


def test_script_prints_one_url():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "utm.py"), "/nfl/", "week-14"], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "https://sparvi.io/nfl/?utm_source=x&utm_medium=social&utm_campaign=week-14"
    assert subprocess.run([sys.executable, str(ROOT / "scripts" / "utm.py"), "/nfl/"], capture_output=True).returncode != 0


def _sources():
    for pattern in ("**/*.qmd", "**/*.html", "**/*.ejs", "**/*.yml", "build/*.py", "assets/js/*.js"):
        for f in SITE.glob(pattern):
            if "site_libs" not in f.parts and "_site" not in f.parts and not f.name.endswith(".min.js"):
                yield f


def test_no_campaign_parameters_or_links_to_me_in_the_source():
    utm, me = [], []
    for f in _sources():
        text = f.read_text(encoding="utf-8", errors="ignore")
        # A tagged link is a parameter with a value. The Google Analytics loader names the prefix to keep a landing
        # page's own tags when it drops the rest of the query string; that is reading one, not writing one.
        if re.search(r"utm_[a-z]+=", text):
            utm.append(str(f.relative_to(ROOT)))
        if f.parent.name != "me" and re.search(r"""(href=|\]\()["']?/me/""", text):
            me.append(str(f.relative_to(ROOT)))
    assert not utm, f"campaign parameters belong on links posted elsewhere, never in the site: {utm}"
    assert not me, f"/me/ is linked from nowhere: {me}"


@pytest.mark.skipif(not (DOCS / "me" / "index.html").exists(), reason="site not rendered")
def test_me_is_noindex_unlisted_and_unlinked():
    assert '<meta name="robots" content="noindex">' in (DOCS / "me" / "index.html").read_text(encoding="utf-8")
    for sm in DOCS.glob("sitemap*.xml"):
        assert "sparvi.io/me/" not in sm.read_text(encoding="utf-8"), sm.name
    for f in ("index.html", "about.html", "glossary.html", "cbb/index.html", "404.html"):
        assert not re.search(r'href="[^"]*/me/"', (DOCS / f).read_text(encoding="utf-8")), f
