"""Ads on real pages, in a browser (REV-4). The committed switch is off or connected, so this takes a sample of every
page type from the rendered site, runs the ad step on a copy with the switch on, and serves it as https://sparvi.io/
with the ad provider replaced by a stub that fills every unit it is asked for.

The design rule, checked at a phone's width and a desktop's: an ad never moves the page (a unit's box and the page's
length are the same before any ad code runs and after the units fill), never sits in or beside a tool's controls, and
never outweighs the content (units are at most 30% of the content's height on a phone and 50% on a desktop, the
Better Ads lines; at most two units on a phone). A baseball page carries nothing."""
import os
import re
import shutil
import sys
from urllib.parse import urlparse

import pytest

from sparvi.config import ROOT

DOCS = ROOT / "docs"
pytestmark = pytest.mark.skipif(not (DOCS / "index.html").exists(), reason="site not rendered")
sys.path.insert(0, str(ROOT / "site" / "build"))
import ads  # noqa: E402

CLIENT = "ca-pub-0000000000000000"
ON = {"enabled": True, "provider": "adsense", "client": CLIENT, "exclude_sports": ["baseball"],
      "slots": {"article_in_content": "1111111111", "sidebar": "2222222222", "tool_below": "3333333333", "page_in_content": "4444444444"}}
# (glob under docs/, how many): the first few of each kind in name order, so the sample is the same on every run
KINDS = [("index.html", 1), ("glossary.html", 1), ("cfb/index.html", 1), ("nfl/index.html", 1), ("cbb/index.html", 1), ("learn/index.html", 1),
         ("learn/*/index.html", 8), ("cfb/teams/index.html", 1), ("cbb/teams/index.html", 1), ("cfb/teams/*/index.html", 3),
         ("nfl/teams/*/index.html", 2), ("cbb/teams/*/index.html", 3), ("cfb/players/index.html", 1), ("cfb/players/*/index.html", 12),
         ("cfb/portal/index.html", 1), ("cfb/portal/*/index.html", 3), ("cfb/tools/*.html", 12), ("nfl/tools/*.html", 4), ("cbb/tools/*.html", 4),
         ("cfb/*/index.html", 12), ("nfl/*/index.html", 6), ("cbb/*/index.html", 6),
         ("baseball/index.html", 1), ("baseball/tools/*.html", 2), ("baseball/*/index.html", 2), ("baseball/players/*/index.html", 2)]
LIMIT = {390: 0.30, 1280: 0.50}
# the stub: what the provider's library does to a page, as far as layout goes: every unit asked for gets a 300x250 box
STUB = """(function () { function fill() { [].slice.call(document.querySelectorAll("ins.adsbygoogle:not([data-filled])")).forEach(function (i) {
  i.setAttribute("data-filled", "1"); var d = document.createElement("div"); d.style.cssText = "width:100%;height:100%;background:#ccc"; i.appendChild(d); }); }
  window.adsbygoogle = { push: function () { fill(); } }; fill(); })();"""
MEASURE = """() => {
  const main = document.querySelector("main"), all = [...document.querySelectorAll(".ad-slot")];
  const shown = all.filter(e => e.offsetWidth > 0 && getComputedStyle(e).display !== "none");
  const flow = shown.filter(e => !e.closest(".ad-rail"));
  const box = e => { const s = getComputedStyle(e); return e.getBoundingClientRect().height + parseFloat(s.marginTop) + parseFloat(s.marginBottom); };
  const inMain = flow.filter(e => main.contains(e)).reduce((a, e) => a + box(e), 0);
  return { slots: all.length, flow: flow.length, ads: flow.reduce((a, e) => a + e.offsetHeight, 0),
           content: main.getBoundingClientRect().height - inMain,
           boxes: shown.map(e => [e.className.replace(" ad-skip", ""), Math.round(e.getBoundingClientRect().top + scrollY), e.offsetWidth, e.offsetHeight]),
           length: document.documentElement.scrollHeight, wide: document.documentElement.scrollWidth,
           bad: all.filter(e => e.closest(".explorer, .controls, table, figure, nav, details, form")).length,
           filled: document.querySelectorAll("ins.adsbygoogle[data-filled]").length, skipped: document.querySelectorAll(".ad-skip").length };
}"""


def sample() -> list[str]:
    out: list[str] = []
    for pat, n in KINDS:
        for p in sorted(DOCS.glob(pat)):
            rel = p.relative_to(DOCS).as_posix()
            if n and rel not in out and "<main" in p.read_text(encoding="utf-8", errors="ignore"):
                out.append(rel)
                n -= 1
    return out


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """(tmp folder with the sampled pages after the ad step with the switch on, {page: slots placed})."""
    tmp = tmp_path_factory.mktemp("ads_on")
    for rel in sample():
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(DOCS / rel, tmp / rel)
    ads.run(tmp, {**ON, "client": CLIENT}, ads.menu())           # strips what a connected build wrote, then places the slots
    return tmp, {rel: [c for c in re.findall(r'<aside class="ad-slot ([^" ]+)', (tmp / rel).read_text(encoding="utf-8"))] for rel in sample()}


def test_the_sample_covers_every_page_type(site):
    _, placed = site
    with_ads = {r for r, s in placed.items() if s}
    kinds = {"article": "ad-article-in-content", "tool": "ad-tool-below", "page": "ad-page-end", "two": "ad-page-mid", "rail": "ad-sidebar"}
    for name, cls in kinds.items():
        assert any(cls in placed[r] for r in with_ads), f"no sampled page carries {cls} ({name})"
    for prefix in ("cfb/teams/", "cbb/teams/", "nfl/teams/", "cfb/players/", "cfb/tools/portal-", "learn/"):
        assert any(r.startswith(prefix) for r in with_ads), f"no sampled page under {prefix} carries a unit"
    base = [r for r in placed if r.startswith("baseball/")]
    assert len(base) >= 4 and not any(placed[r] for r in base)
    for r in placed:
        h = (site[0] / r).read_text(encoding="utf-8")
        if ads.excluded(r, h, ["baseball"]):
            assert not re.search("ad-slot|adsbygoogle|googlesyndication|google-adsense-account|ads-consent", h), f"{r}: a baseball page carries nothing"


@pytest.mark.parametrize("width,height", [(390, 844), (1280, 800)])
def test_units_never_move_the_page_or_outweigh_it(site, width, height):
    sync_api = pytest.importorskip("playwright.sync_api")
    tmp, placed = site
    asked: list[str] = []

    def serve(route):
        path = urlparse(route.request.url).path.lstrip("/") or "index.html"
        f = tmp / path if (tmp / path).is_file() else DOCS / path
        if f.is_dir():
            f = (tmp / path / "index.html") if (tmp / path / "index.html").is_file() else f / "index.html"
        if not f.is_file():
            return route.fulfill(status=404, body="")
        kind = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml",
                ".png": "image/png", ".woff2": "font/woff2"}.get(f.suffix, "application/octet-stream")
        route.fulfill(status=200, body=f.read_bytes(), headers={"content-type": kind})

    def provider(route):
        asked.append(route.request.url)
        route.fulfill(status=200, body=STUB, headers={"content-type": "text/javascript"})

    problems = []
    with sync_api.sync_playwright() as pw:
        b = pw.chromium.launch(channel=os.environ.get("SPARVI_BROWSER_CHANNEL") or None)
        ctx = b.new_context(viewport={"width": width, "height": height})
        ctx.add_init_script("Object.defineProperty(Navigator.prototype, 'webdriver', { get: () => false });")
        ctx.route("https://sparvi.io/**", serve)
        ctx.route(re.compile(r"^https://(?!sparvi\.io/)(?!pagead2\.googlesyndication\.com/)"),
                  lambda r: r.fulfill(status=200, body="", headers={"content-type": "text/javascript"}))
        ctx.route("https://pagead2.googlesyndication.com/**", provider)
        pg = ctx.new_page()
        for rel, names in placed.items():
            if not names:
                continue
            pg.goto("https://sparvi.io/" + rel, wait_until="load")
            pg.wait_for_timeout(1200)                       # the page's own tool has drawn; no ad code has run (no sign of a person yet)
            before = pg.evaluate(MEASURE)
            if before["filled"]:
                problems.append(f"{rel}: a unit was asked for before any sign of a person")
            pg.mouse.move(40, 40)
            pg.wait_for_timeout(1300)                       # the loader starts a second after the sign
            pg.evaluate("window.scrollTo(0, document.documentElement.scrollHeight)")
            pg.wait_for_timeout(250)
            for y in range(0, before["length"], 600):       # past every unit, so each one in view is asked for
                pg.evaluate(f"window.scrollTo(0, {y})")
                pg.wait_for_timeout(60)
            pg.evaluate("window.scrollTo(0, 0)")
            pg.wait_for_timeout(300)
            after = pg.evaluate(MEASURE)
            if after["boxes"] != before["boxes"] or after["length"] != before["length"]:
                problems.append(f"{rel}: the page moved when the units filled: {before['boxes']} {before['length']} -> {after['boxes']} {after['length']}")
            if after["filled"] + after["skipped"] < after["flow"]:
                problems.append(f"{rel}: {after['flow']} units in the page, {after['filled']} filled and {after['skipped']} left empty on the first screen")
            ratio = after["ads"] / max(1.0, after["content"])
            if ratio > LIMIT[width]:
                problems.append(f"{rel}: units are {ratio:.0%} of the content's height at {width}px (limit {LIMIT[width]:.0%})")
            if width < 768 and after["flow"] > 2:
                problems.append(f"{rel}: {after['flow']} units on a phone")
            if after["bad"]:
                problems.append(f"{rel}: a unit inside a tool, a table, a figure, a list of links or a method note")
            for cls, _top, w, h in after["boxes"]:
                if "ad-sidebar" not in cls and (w > 300 or h != 280):
                    problems.append(f"{rel}: {cls} is {w}x{h}, not the reserved 300x280 box")
            pg.add_style_tag(content=".ad-slot, .ad-rail { display: none !important; }")
            without = pg.evaluate("document.documentElement.scrollWidth")
            if after["wide"] > without:
                problems.append(f"{rel}: the units make the page scroll sideways at {width}px ({after['wide']} against {without})")
        b.close()
    assert not problems, "\n".join(problems[:30])
    assert asked and all("adsbygoogle.js?client=" + CLIENT in u for u in asked)
