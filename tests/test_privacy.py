"""The privacy page's promise, checked on the rendered site: no page loads a script from another host except
the two loaders in site/_partials/metadata.html. Umami runs only on sparvi.io and never records search text. Google
Analytics (GROWTH-1) runs only on sparvi.io, for analytics alone, without cookies where consent would be needed, and
the privacy page says it is there.
The ad provider's host is allowed only while site/_ads.yml has ads on (enabled, with a publisher id) or the site is
connected for Google's review (a publisher id, switch off: REV-1); off, a page that names it fails here like any
other host."""
import re
import sys
from urllib.parse import urljoin

import pytest

from sparvi.config import ROOT

DOCS = ROOT / "docs"
pytestmark = pytest.mark.skipif(not (DOCS / "index.html").exists(), reason="site not rendered")
sys.path.insert(0, str(ROOT / "site" / "build"))
import ads  # noqa: E402

ANALYTICS = {"cloud.umami.is", "www.googletagmanager.com"}


def allowed_hosts(cfg: dict) -> set[str]:
    return ANALYTICS | (ads.HOSTS if ads.state(cfg) != "off" else set())


def test_ad_hosts_are_allowed_only_when_ads_are_on():
    assert allowed_hosts({"enabled": False, "client": ""}) == ANALYTICS
    assert allowed_hosts({"enabled": False, "client": "ca-pub-0000000000000000"}) == ANALYTICS | {"pagead2.googlesyndication.com"}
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


def test_a_view_waits_for_a_person():
    """GSC-5: Umami's automatic view is off and the loader sends the view itself, only after a sign of a person and never
    under automation."""
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    assert '"data-auto-track", "false"' in html and "if (!navigator.webdriver && !square) {" in html
    assert '["scroll", "pointermove", "touchstart", "keydown"]' in html and "setTimeout(seen, 3000)" in html
    # PERSON-OWN: the test asks for the page's own framework script, and the page names that script.
    assert "!!window.bootstrap || !document.querySelector('script[src*=\"site_libs/bootstrap/\"]')" in html
    assert re.search(r'<script[^>]*src="[^"]*site_libs/bootstrap/bootstrap\.min\.js"', html)
    # PERSON-OWN-CSS: and for the site's stylesheet, which the page names at an address carrying its version and
    # which says it applied.
    assert 'getPropertyValue("--sparvi-own").trim() === "1"' in html
    assert re.search(r'<link[^>]*href="[^"]*assets/css/sparvi\.css\?v=[0-9a-f]{10}"', html)
    assert re.search(r":root\s*\{[^}]*--sparvi-own:\s*1;", (DOCS / "assets/css/sparvi.css").read_text(encoding="utf-8"))


STUB = """window.__sent = []; window.umami = { track: function () { window.__sent.push(["track"].concat([].slice.call(arguments))); },
  identify: function (x) { window.__sent.push(["identify", x]); } };
var me = document.currentScript; if (!me || me.getAttribute("data-auto-track") !== "false") window.__sent.push(["track"]);"""
# (the stub records Umami's own automatic view unless the loader switched it off, as the real script would)


SQUARE = {"width": 1366, "height": 1366}      # the screen every run of the Singapore scraper has reported (SCRAPER-SCREEN)


def _visit(person: bool, query: str = "", challenged: bool = False, screen: dict | None = None, stored: bool = False):
    """Load the home page as https://sparvi.io/ from docs/, with Umami's script replaced by a stub that records calls.
    `challenged`: the site's framework files answer as the edge answers a data-center browser, with a challenge page.
    `stored`: every file of the site is refused that way except the framework script, which the browser has a copy of."""
    sync_api = pytest.importorskip("playwright.sync_api")
    import os
    with sync_api.sync_playwright() as pw:
        b = pw.chromium.launch(channel=os.environ.get("SPARVI_BROWSER_CHANNEL") or None)
        ctx = b.new_context(**({"screen": screen, "viewport": {"width": 1280, "height": 720}} if screen else {}))
        if person:
            ctx.add_init_script("Object.defineProperty(Navigator.prototype, 'webdriver', { get: () => false });")

        def serve(route):
            from urllib.parse import urlparse
            path = urlparse(route.request.url).path
            if stored and route.request.resource_type != "document" and not path.endswith("/bootstrap.min.js"):
                return route.fulfill(status=403, body="<html>Sorry, you have been blocked</html>", headers={"content-type": "text/html"})
            if challenged and path.startswith("/site_libs/"):
                return route.fulfill(status=403, body="<html>Just a moment...</html>", headers={"content-type": "text/html"})
            f = DOCS / (path.lstrip("/") or "index.html")
            if f.is_dir():
                f = f / "index.html"
            if not f.exists():
                return route.fulfill(status=404, body="")
            kind = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json"}.get(f.suffix, "application/octet-stream")
            route.fulfill(status=200, body=f.read_bytes(), headers={"content-type": kind})

        ctx.route("https://sparvi.io/**", serve)
        ctx.route("https://cloud.umami.is/**", lambda r: r.fulfill(status=200, body=STUB, headers={"content-type": "text/javascript"}))
        ctx.route("https://www.googletagmanager.com/**", lambda r: r.fulfill(status=200, body="", headers={"content-type": "text/javascript"}))
        pg = ctx.new_page()
        pg.goto("https://sparvi.io/" + query, wait_until="load")
        pg.wait_for_function("window.umami !== undefined")
        before = pg.evaluate("window.__sent.slice()")
        if person:
            pg.mouse.wheel(0, 400)
            pg.mouse.move(50, 50)
            pg.mouse.move(80, 90)
        pg.wait_for_timeout(3500)
        after = pg.evaluate("window.__sent.slice()")
        b.close()
    return before, after


def test_a_headless_browser_records_nothing():
    before, after = _visit(person=False)
    assert before == [] and after == []                     # not even after the three seconds


def test_a_browser_whose_framework_files_were_challenged_records_nothing():
    """PERSON-OWN: it hides automation, scrolls, moves the pointer and stays more than three seconds, as the Singapore
    renderers of Dec 14 2026 did; the page's own script never ran, so no view is sent."""
    before, after = _visit(person=True, challenged=True)
    assert before == [] and after == []


def test_a_browser_with_a_stored_framework_script_and_no_stylesheet_records_nothing():
    """PERSON-OWN-CSS: the renders of Dec 31 2026 ran their own copy of the framework script, so PERSON-OWN passed
    them, while the edge refused them the stylesheet and everything else. No view is sent."""
    before, after = _visit(person=True, stored=True)
    assert before == [] and after == []


def test_a_person_scrolling_records_one_view_with_the_outreach_label():
    before, after = _visit(person=True, query="?utm_source=outreach&utm_medium=outreach&utm_content=Test-Tag")
    assert before == []                                     # no view before a sign of a person (well under three seconds)
    assert after == [["identify", "outreach-test-tag"], ["track"]]   # one view, once, after the label


def test_outreach_label_is_narrow():
    """Only a visit from an emailed link (medium "outreach") stores a tag, never under Do Not Track, and the privacy
    page says so."""
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    assert 'q.get("utm_medium") === "outreach" && tag' in html
    assert html.index('navigator.doNotTrack !== "1"') < html.index('localStorage.setItem("sparvi.ref"')
    assert 'umami.identify("outreach-" + ref)' in html
    assert "link Sparvi emailed you" in (DOCS / "privacy" / "index.html").read_text(encoding="utf-8")


def test_the_scrapers_screen_records_nothing_and_another_screen_does():
    """SCRAPER-SCREEN: a browser that scrolls and moves a pointer, with every file of the site served to it, is not
    counted when its screen is 1366 by 1366; the same browser with a laptop's 1366 by 768 is counted once."""
    before, after = _visit(person=True, screen=SQUARE)
    assert before == [] and after == []
    _, after = _visit(person=True, screen={"width": 1366, "height": 768})
    assert after == [["track"]]


def test_google_analytics_is_not_loaded_for_the_scrapers_screen():
    ga = ga_block((DOCS / "index.html").read_text(encoding="utf-8"))
    stop = ga.index("if (window.screen && screen.width === 1366 && screen.height === 1366) return;")
    assert ga.index('location.hostname !== "sparvi.io"') < stop < ga.index("dataLayer"), "before anything is set up or loaded"


def ga_block(html: str) -> str:
    """The Google Analytics loader's own script element."""
    blocks = [b for b in re.findall(r"<script>(.*?)</script>", html, re.S) if "googletagmanager.com" in b]
    assert len(blocks) == 1, f"{len(blocks)} Google Analytics blocks"
    return blocks[0]


def test_google_analytics_loader_is_guarded():
    ga = ga_block((DOCS / "index.html").read_text(encoding="utf-8"))
    guard, load = ga.index('location.hostname !== "sparvi.io"'), ga.index("googletagmanager.com")
    assert guard < ga.index("dataLayer") < load, "nothing is set up or loaded before the host check"
    stop = ga.index("if (off) return;")
    assert stop < ga.index("dataLayer"), "the /me/ switch stops it before anything runs"
    assert 'localStorage.getItem("umami.disabled")' in ga[:stop]
    assert "doNotTrack" not in ga and "globalPrivacyControl" not in ga, "D4 (Dec 12 2026): no longer stopped by those signals"
    # Analytics only: the advertising consents are never granted, and the advertising features are off.
    # With ads on (site/_ads.yml), a page that carries a slot grants them outside the EEA, the United Kingdom and
    # Switzerland (ads.CONSENT_ON); the regional default stays denied.
    with_ads = ads.is_on(ads.load_config()) and ads.CONSENT_ON in ga
    assert ga.count('ad_storage: "denied", ad_user_data: "denied", ad_personalization: "denied"') == (1 if with_ads else 2)
    assert bool(re.search(r'ad_\w+: "granted"', ga)) == with_ads and "gtag(\"consent\", \"update\"" not in ga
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


def test_privacy_page_says_what_is_loaded():
    privacy = (DOCS / "privacy" / "index.html").read_text(encoding="utf-8")
    privacy = privacy[privacy.index("<main"):privacy.rindex("</main>")]
    for words in ("Umami", "Cloudflare Web Analytics", "Google Analytics", "sets cookies", "Do Not Track",
                  "European Economic Area, the United Kingdom and Switzerland", "no other analytics", "AdSense", "It does not stop for a Do Not Track signal"):
        assert words in privacy, words


def test_every_kind_of_page_links_the_privacy_page():
    """One page of each kind, generated pages included: the footer carries the link."""
    for pattern in ("index.html", "about.html", "cfb/index.html", "cfb/teams/*/index.html", "cfb/players/*/index.html", "cfb/portal/*/index.html",
                    "cbb/players/*/index.html", "nfl/teams/*/index.html", "baseball/players/*/index.html"):
        f = next(iter(sorted(DOCS.glob(pattern))), None)
        if f is None:
            continue                                       # a render of some pages only
        html = f.read_text(encoding="utf-8")
        at = "https://sparvi.io/" + f.relative_to(DOCS).as_posix()       # Quarto writes the link relative to the page
        links = {urljoin(at, h) for h in re.findall(r'href="([^"]+)"', html[html.index("<footer"):])}
        assert "https://sparvi.io/privacy/" in links, f.relative_to(DOCS)


# ---- the ad code waits for a person too (REV-2) ----
def _ad_requests(person: bool, switched_off: bool = False, slots: bool = False, own: bool = True, screen: dict | None = None,
                 unstyled: bool = False):
    """A small page as https://sparvi.io/: the rendered site's person test, then the ad code (the review code, or the
    slots' loader with one unit far down the page). Returns the requests made to the ad provider."""
    sync_api = pytest.importorskip("playwright.sync_api")
    import os
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    helper = next(s for s in re.findall(r"<script>.*?</script>", html, re.S) if "window.sparviPerson = " in s)
    # The page names the framework script, as every rendered page does; `own` says whether it ran (PERSON-OWN).
    helper = ('<script defer src="/site_libs/bootstrap/bootstrap.min.js"></script>'
              + ("<script>window.bootstrap = {};</script>" if own else "") + helper)
    if unstyled:       # the page names the site's stylesheet and is answered with something else (PERSON-OWN-CSS)
        helper = '<link rel="stylesheet" href="/assets/css/sparvi.css?v=0000000000">' + helper
    client = "ca-pub-0000000000000000"
    if slots:
        body = '<p style="height:3000px">Text.</p>' + ads.slot("tool_below", "1111111111") + ads.loader(client)
        page = f"<!doctype html><html><head>{helper}</head><body>{body}</body></html>"
    else:
        page = f"<!doctype html><html><head>{helper}{ads.connect_head(client)}</head><body><p style='height:3000px'>Text.</p></body></html>"
    asked = []
    with sync_api.sync_playwright() as pw:
        b = pw.chromium.launch(channel=os.environ.get("SPARVI_BROWSER_CHANNEL") or None)
        ctx = b.new_context(**({"screen": screen, "viewport": {"width": 1280, "height": 720}} if screen else {}))
        if person:
            ctx.add_init_script("Object.defineProperty(Navigator.prototype, 'webdriver', { get: () => false });")
        if switched_off:
            ctx.add_init_script("try { localStorage.setItem('umami.disabled', '1'); } catch (e) {}")
        ctx.route("https://sparvi.io/**", lambda r: r.fulfill(status=200, body=page, headers={"content-type": "text/html"}))

        def provider(route):
            asked.append(route.request.url)
            route.fulfill(status=200, body="", headers={"content-type": "text/javascript"})
        ctx.route("https://pagead2.googlesyndication.com/**", provider)
        pg = ctx.new_page()
        pg.goto("https://sparvi.io/", wait_until="load")
        pg.wait_for_timeout(500)
        early = list(asked)
        if person:
            pg.mouse.move(50, 50)
            pg.mouse.wheel(0, 3000)
        pg.wait_for_timeout(4500)
        b.close()
    return early, asked


@pytest.mark.parametrize("slots", [False, True])
def test_ad_code_makes_no_request_for_an_automated_browser(slots):
    early, asked = _ad_requests(person=False, slots=slots)
    assert early == [] and asked == []                      # not even after the three seconds


@pytest.mark.parametrize("slots", [False, True])
def test_ad_code_makes_no_request_when_the_pages_own_script_never_ran(slots):
    early, asked = _ad_requests(person=True, slots=slots, own=False)
    assert early == [] and asked == []


@pytest.mark.parametrize("slots", [False, True])
def test_ad_code_makes_no_request_when_the_pages_own_stylesheet_never_applied(slots):
    """PERSON-OWN-CSS: the framework script ran (a stored copy would) and the stylesheet the page names did not apply."""
    early, asked = _ad_requests(person=True, slots=slots, unstyled=True)
    assert early == [] and asked == []


@pytest.mark.parametrize("slots", [False, True])
def test_ad_code_makes_no_request_for_the_scrapers_screen(slots):
    # SCRAPER-SCREEN: an ad shown to a render is an invalid impression, the kind an ad account is closed for.
    early, asked = _ad_requests(person=True, slots=slots, screen=SQUARE)
    assert early == [] and asked == []


@pytest.mark.parametrize("slots", [False, True])
def test_ad_code_loads_once_for_a_person(slots):
    # Not asserted: that nothing loads in the first half second. Three seconds in view is itself a sign of a person, and a
    # slow runner can spend that long before the check (the first CI run did). That the library is only ever added inside
    # the person callback is checked on the code itself in tests/test_ads.py.
    _, asked = _ad_requests(person=True, slots=slots)
    assert len(asked) == 1 and "adsbygoogle.js?client=ca-pub-0000000000000000" in asked[0]


@pytest.mark.parametrize("slots", [False, True])
def test_ad_code_makes_no_request_in_a_browser_switched_off_at_me(slots):
    early, asked = _ad_requests(person=True, switched_off=True, slots=slots)
    assert early == [] and asked == []


def test_the_sign_up_form_sends_nothing_until_its_button_and_fits_a_phone():
    """REV-6: on a rendered team page at 390px the form is one plain form that posts to the provider named in
    site/_signup.yml, the page makes no request to that provider on load, and nothing scrolls sideways."""
    import mimetypes
    import os
    from urllib.parse import urlparse

    import signup
    cfg = signup.load_config()
    if not signup.is_on(cfg):
        pytest.skip("the sign-up form is off (site/_signup.yml)")
    pages = sorted(f for f in DOCS.glob("nfl/teams/*/index.html") if "<!-- signup -->" in f.read_text(encoding="utf-8"))
    assert pages, "with the form on, the NFL team pages carry it"
    assert "<!-- signup -->" not in "".join(f.read_text(encoding="utf-8") for f in list(DOCS.glob("baseball/teams/*/index.html"))[:5])
    rel = pages[0].relative_to(DOCS).parent.as_posix() + "/"
    host = urlparse(cfg["action"]).hostname
    sync_api = pytest.importorskip("playwright.sync_api")
    asked = []
    with sync_api.sync_playwright() as pw:
        b = pw.chromium.launch(channel=os.environ.get("SPARVI_BROWSER_CHANNEL") or None)
        ctx = b.new_context(viewport={"width": 390, "height": 844})

        def serve(route):
            u = urlparse(route.request.url)
            if u.hostname != "sparvi.io":
                asked.append(u.hostname)
                return route.abort()
            f = DOCS / u.path.lstrip("/")
            f = f / "index.html" if f.is_dir() else f
            if not f.is_file():
                return route.fulfill(status=404, body="")
            route.fulfill(status=200, body=f.read_bytes(), headers={"content-type": mimetypes.guess_type(f.name)[0] or "application/octet-stream"})
        ctx.route("**/*", serve)
        pg = ctx.new_page()
        pg.goto("https://sparvi.io/" + rel, wait_until="load")
        pg.wait_for_timeout(500)
        form = pg.locator("aside.signup form")
        assert form.count() == 1 and form.get_attribute("action") == cfg["action"] and form.get_attribute("method") == "post"
        assert pg.locator("aside.signup script, aside.signup iframe, aside.signup img").count() == 0
        field = pg.locator(f'aside.signup input[type=email][name="{cfg["email_field"]}"]')
        field.scroll_into_view_if_needed()
        box, button = field.bounding_box(), pg.locator("aside.signup button").bounding_box()
        assert box["x"] >= 0 and box["x"] + box["width"] <= 390 and button["x"] + button["width"] <= 390
        assert box["height"] >= 30 and button["height"] >= 30, "big enough to tap"
        assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "nothing scrolls sideways"
        b.close()
    assert host not in asked, "no request to the email provider before the button is pressed"
