"""site/build/seo.py: clean canonical URLs, and reruns that find the already-rewritten sitemap."""
import importlib.util

from sparvi.config import ROOT

spec = importlib.util.spec_from_file_location("seo", ROOT / "site" / "build" / "seo.py")
seo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seo)


def test_clean_url_drops_index_html():
    assert seo.clean_url("https://sparvi.io/index.html") == "https://sparvi.io/"
    assert seo.clean_url("https://sparvi.io/nfl/teams/kc/index.html") == "https://sparvi.io/nfl/teams/kc/"
    assert seo.clean_url("https://sparvi.io/glossary.html") == "https://sparvi.io/glossary.html"


def test_html_path_accepts_clean_and_raw_urls():
    for loc in ("https://sparvi.io/nfl/teams/kc/", "https://sparvi.io/nfl/teams/kc/index.html"):
        assert seo.html_path(loc) == seo.OUT / "nfl/teams/kc/index.html"
    assert seo.html_path("https://sparvi.io/") == seo.OUT / "index.html"


def test_source_for_maps_to_qmd():
    assert seo.source_for("nfl/teams/kc/index.html") == ROOT / "site" / "nfl/teams/kc/index.qmd"


def test_updated_line_follows_the_lastmod_and_reruns_cleanly():
    """HAB-1: one "Updated" line under the <h1>, from the page's lastmod; rerunning replaces it."""
    page = '<html><head></head><body><h1 class="title">Team efficiency</h1><p>x</p></body></html>'
    once = seo.set_updated(page, "2026-12-18", "nfl/tools/team-efficiency.html")
    assert '</h1>\n<p class="updated">Updated <time datetime="2026-12-18">December 18, 2026</time></p>' in once
    twice = seo.set_updated(once, "2027-01-04", "nfl/tools/team-efficiency.html")
    assert twice.count('class="updated"') == 1 and "January 4, 2027" in twice
    assert seo.set_updated(page, "2026-12-18", "index.html") == page          # never on the home page


def test_updated_line_on_an_article_only_after_it_changes():
    art = '<head><meta name="dcterms.date" content="2026-12-15"></head><h1 class="title">A</h1>'
    assert 'class="updated"' not in seo.set_updated(art, "2026-12-15", "cfb/x/index.html")
    assert "December 18, 2026" in seo.set_updated(art, "2026-12-18", "cfb/x/index.html")
