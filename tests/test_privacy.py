"""The About page's privacy promise, checked on the rendered site: no page loads a script from another host except
the Umami loader in site/_partials/metadata.html, which runs only on sparvi.io and never records search text.
The ad provider's host is allowed only while site/_ads.yml has ads on (enabled, with a publisher id); off, a page
that names it fails here like any other host."""
import re
import sys

import pytest

from sparvi.config import ROOT

DOCS = ROOT / "docs"
pytestmark = pytest.mark.skipif(not (DOCS / "index.html").exists(), reason="site not rendered")
sys.path.insert(0, str(ROOT / "site" / "build"))
import ads  # noqa: E402

ANALYTICS = {"cloud.umami.is"}


def allowed_hosts(cfg: dict) -> set[str]:
    return ANALYTICS | (ads.HOSTS if ads.is_on(cfg) else set())


def test_ad_hosts_are_allowed_only_when_ads_are_on():
    assert allowed_hosts({"enabled": False, "client": "ca-pub-0000000000000000"}) == ANALYTICS
    assert allowed_hosts({"enabled": True, "client": ""}) == ANALYTICS
    assert allowed_hosts({"enabled": True, "client": "ca-pub-0000000000000000"}) == ANALYTICS | {"pagead2.googlesyndication.com"}


def test_no_third_party_scripts():
    allowed = allowed_hosts(ads.load_config())
    bad = []
    for f in DOCS.rglob("*.html"):
        html = f.read_text(encoding="utf-8", errors="ignore")
        hosts = set(re.findall(r'<script[^>]+src="https?://([^/"]+)', html)) | set(re.findall(r'\.src = "https?://([^/"]+)', html))
        bad += [f"{f.relative_to(DOCS)}: {h}" for h in hosts - allowed]
    assert not bad, "\n".join(bad[:20])


def test_umami_loader_is_guarded():
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    assert 'location.hostname !== "sparvi.io"' in html and '"data-do-not-track", "true"' in html
    assert 'track("search", { control: labelOf(el) })' in html, "search events carry the control only, never the text"
