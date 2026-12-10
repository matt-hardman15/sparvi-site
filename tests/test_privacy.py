"""The About page's privacy promise, checked on the rendered site: no page loads a script from another host except
the two loaders in site/_partials/metadata.html. Umami runs only on sparvi.io and never records search text. Google
Analytics (GROWTH-1) runs only on sparvi.io, for analytics alone, without cookies where consent would be needed, and
the About page says it is there.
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

ANALYTICS = {"cloud.umami.is", "www.googletagmanager.com"}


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


def test_outreach_label_is_narrow():
    """Only a visit from an emailed link (medium "outreach") stores a tag, never under Do Not Track, and the About page
    says so."""
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    assert 'q.get("utm_medium") === "outreach" && tag' in html
    assert html.index('navigator.doNotTrack !== "1"') < html.index('localStorage.setItem("sparvi.ref"')
    assert 'umami.identify("outreach-" + ref)' in html
    about = (DOCS / "about.html").read_text(encoding="utf-8")
    assert "link Sparvi emailed you" in about


def ga_block(html: str) -> str:
    """The Google Analytics loader's own script element."""
    blocks = [b for b in re.findall(r"<script>(.*?)</script>", html, re.S) if "googletagmanager.com" in b]
    assert len(blocks) == 1, f"{len(blocks)} Google Analytics blocks"
    return blocks[0]


def test_google_analytics_loader_is_guarded():
    ga = ga_block((DOCS / "index.html").read_text(encoding="utf-8"))
    guard, load = ga.index('location.hostname !== "sparvi.io"'), ga.index("googletagmanager.com")
    assert guard < ga.index("dataLayer") < load, "nothing is set up or loaded before the host check"
    stop = ga.index("navigator.globalPrivacyControl) return;")
    assert stop < ga.index("dataLayer"), "Do Not Track, Global Privacy Control and /me/ stop it before anything runs"
    assert 'navigator.doNotTrack === "1"' in ga[:stop] and 'localStorage.getItem("umami.disabled")' in ga[:stop]
    # Analytics only: the advertising consents are never granted, and the advertising features are off.
    assert ga.count('ad_storage: "denied", ad_user_data: "denied", ad_personalization: "denied"') == 2
    assert not re.search(r'ad_\w+: "granted"', ga) and "gtag(\"consent\", \"update\"" not in ga
    assert "allow_google_signals: false, allow_ad_personalization_signals: false" in ga
    # No cookies where consent would be needed: the regional default covers the EEA, the United Kingdom and Switzerland.
    region = re.search(r'analytics_storage: "denied",\s*region: \[(.*?)\]', ga, re.S)
    codes = set(re.findall(r'"([A-Z]{2})"', region.group(1)))
    eea = set("AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE IS LI NO".split())
    assert codes == eea | {"GB", "CH"}, sorted(codes ^ (eea | {"GB", "CH"}))
    # The address sent is the path and campaign tags, never a tool's choices or anything typed.
    assert "page_location: location.origin + location.pathname" in ga and 'k.indexOf("utm_") === 0' in ga


def test_every_page_carries_the_same_loaders():
    """One loader each, sitewide: a page cannot gain a second tag or another measurement id."""
    home = ga_block((DOCS / "index.html").read_text(encoding="utf-8"))
    for f in ("about.html", "baseball/index.html", "cfb/index.html", "me/index.html"):
        assert ga_block((DOCS / f).read_text(encoding="utf-8")) == home, f
    assert len(set(re.findall(r"G-[A-Z0-9]{8,}", home))) == 1


def test_about_page_says_what_is_loaded():
    about = (DOCS / "about.html").read_text(encoding="utf-8")
    privacy = about[about.index('id="privacy"'):]
    privacy = privacy[:privacy.index("</section>")]
    for words in ("Umami", "Cloudflare Web Analytics", "Google Analytics", "sets cookies", "Do Not Track", "Global Privacy Control",
                  "European Economic Area, the United Kingdom and Switzerland", "no other analytics"):
        assert words in privacy, words
