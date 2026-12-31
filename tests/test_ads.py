"""Ad slots (TRAFFIC-6), without a rendered site: a small docs/ tree in tmp_path and the switch passed in. Off, the
step changes nothing; on, slots exist only where `allowed` says, in the places the rules give; on then off restores
the bytes. The committed switch is off."""
import re
import sys

import pytest

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "site" / "build"))
import ads as A  # noqa: E402, N812

TOOLS = ["cfb/tools/team-ratings.html", "cfb/tools/matchup.html", "cfb/tools/portal-board.html", "cfb/tools/portal-compare.html",
         "cbb/tools/team-ratings.html", "baseball/tools/triple-a.html", "baseball/farm-systems/index.html"]
CLIENT = "ca-pub-0000000000000000"
ON = {"enabled": True, "provider": "adsense", "client": CLIENT, "exclude_sports": ["baseball"],
      "slots": {"article_in_content": "1111111111", "sidebar": "2222222222", "tool_below": "3333333333", "page_in_content": "4444444444"}}
CONNECTED = {**ON, "enabled": False}                # a publisher id with the switch off: connected for review, no ad
OFF = {**ON, "enabled": False, "client": ""}
NO_CLIENT = {**ON, "client": ""}
KG = '<!-- keep-going --><nav class="keep-going" aria-label="Keep going"><h2>Keep going</h2><ul><li><a href="/cfb/">x</a></li></ul></nav><!-- /keep-going -->\n'
EXPLORER = ('<div class="explorer"><div class="controls" id="c"><label>Team<select><option>a</option></select></label></div>'
            '<div id="t"><div class="s-table-wrap"><table class="s-table"><tbody><tr><td>1</td></tr></tbody></table></div></div>'
            '<p class="caption">What to look for.</p></div>')


def sec(i, body="<p>Text.</p>"):
    return f'<section id="s{i}" class="level2">\n<h2 data-anchor-id="s{i}">Section {i}</h2>\n{body}\n</section>\n'


def page(h1, body="", date=None, head="", kg=True):
    meta = f'<meta name="dcterms.date" content="{date}">' if date else ""
    script = "<script>for (var i = 0; i<n; i++) { if (a < b || c > d) x('<section class=\"level2\">'); }</script>"
    return (f'<html><head>{meta}{head}</head><body><nav><a href="/about.html">About</a></nav>\n<div id="quarto-content">\n'
            f'<main class="content">\n<h1 class="title">{h1}</h1>\n{body}{script}\n{KG if kg else ""}</main> <!-- /main -->\n</div>\n'
            f'<footer>Sparvi · Free and independent.</footer>\n</body></html>')


ARTICLE = ('<div class="finding"><p>Finding.</p></div>\n<div class="so-what"><ul><li>Do this.</li></ul></div>\n'
           + sec(1, EXPLORER) + sec(2) + sec(3) + sec(4, '<details class="method" id="method"><summary>Method</summary>'
                                                         + sec(9) + "</details>"))
ABOUT = page("About Sparvi", "<p>Sparvi is a free, independent sports analytics site. Every page is free to read, with no account and no paywall.</p>\n", kg=False)
PRIVACY = page("Privacy", '<section id="ads" class="level2"><h2>Ads</h2>\n<p>There are no ads on Sparvi, and it uses no ad network.</p>\n</section>\n', kg=False)
NOINDEX = '<meta name="robots" content="noindex">'
LONG = "<p>" + "Words of text. " * 150 + "</p>\n"         # about 1,800 characters: over PAGE_MIN_CHARS, under PAGE_MID_CHARS


def part(i, body=LONG):
    """A headed part of a generated page: an <h2> with no section around it."""
    return f"<h2>Part {i}</h2>\n{body}"


GA = ('<script>gtag("consent", "default", { ad_storage: "denied", ad_user_data: "denied", ad_personalization: "denied", '
      'analytics_storage: "granted" });\ngtag("consent", "default", { ad_storage: "denied", ad_user_data: "denied", '
      'ad_personalization: "denied", analytics_storage: "denied",\n      region: ["AT", "GB", "CH"] });</script>')
PAGES = {
    "index.html": page("Home", sec(1) + sec(2) + sec(3), kg=False),
    "about.html": ABOUT,
    "privacy/index.html": PRIVACY,
    "glossary.html": page("Glossary", sec(1) + sec(2) + sec(3), kg=False),
    "status.html": page("Data status", kg=False),
    "status/index.html": page("Data status", kg=False),
    "staffs/index.html": page("For football staffs", sec(1) + sec(2) + sec(3), kg=False),
    "track-record/index.html": page("Track record", kg=False),
    "me/index.html": page("Me", sec(1) + sec(2) + sec(3), date="2026-12-01", head=NOINDEX, kg=False),
    "learn/epa/index.html": page("EPA", sec(1) + sec(2) + sec(3), date="2026-11-01", kg=False),
    "glossary/data-quality.html": page("Data quality", sec(1) + sec(2) + sec(3), date="2026-11-01", kg=False),
    "alternatives/x/index.html": page("Alternative", sec(1) + sec(2) + sec(3), date="2026-11-01", kg=False),
    "features/x/index.html": page("Feature", sec(1) + sec(2) + sec(3), date="2026-11-01", kg=False),
    "cfb/index.html": page("College football", sec(1) + sec(2) + sec(3), kg=False),
    "cfb/what-a-loss-costs/index.html": page("What a loss costs", ARTICLE, date="2026-12-05"),
    "cfb/short/index.html": page("A short article", sec(1, EXPLORER) + sec(2), date="2026-12-01"),
    "cfb/hidden/index.html": page("A noindex article", ARTICLE, date="2026-12-01", head=NOINDEX),
    "cfb/tools/team-ratings.html": page("Team ratings", "<p>Intro.</p>\n" + EXPLORER + "\n<p>Notes.</p>\n"
                                        '<details class="method"><summary>Method</summary>' + EXPLORER + "</details>\n"),
    "cfb/tools/matchup.html": page("Matchup tool", EXPLORER + "\n<p>Notes.</p>\n", kg=False),
    "cfb/tools/portal-board.html": page("Portal board", EXPLORER),
    "cfb/tools/portal-compare.html": page("Compare portal players", EXPLORER),
    "cfb/teams/index.html": page("Teams", EXPLORER),
    "cfb/teams/alabama/index.html": page("Alabama", sec(1) + sec(2) + sec(3)),
    "cfb/players/a-b-1/index.html": page("A B", sec(1) + sec(2) + sec(3), date="2026-12-01", kg=False),
    "cfb/portal/kansas/index.html": page("Kansas in the transfer portal", sec(1) + sec(2) + sec(3), date="2026-12-01", kg=False),
    "cfb/portal/index.html": page("Transfer portal by program", sec(1) + sec(2) + sec(3), date="2026-12-01", kg=False),
    "cbb/tools/team-ratings.html": page("Basketball ratings", EXPLORER),
    "cbb/teams/index.html": page("Basketball teams", EXPLORER),
    "nfl/teams/jax/index.html": page("Jacksonville Jaguars", sec(1) + sec(2) + sec(3)),
    "baseball/one/index.html": page("A baseball article", ARTICLE, date="2026-08-01"),
    "baseball/farm-systems/index.html": page("Farm systems", ARTICLE, date="2026-07-01"),
    "baseball/tools/triple-a.html": page("Triple-A explorer", EXPLORER),
    "baseball/players/a-b-2/index.html": page("A B", sec(1) + sec(2) + sec(3), kg=False),
    # pages long enough for a unit (REV-4)
    "cfb/teams/texas/index.html": page("Texas", part(1) + part(2) + part(3) + part(4), head=GA),
    "cfb/players/c-d-3/index.html": page("C D", part(1) + part(2), kg=False),
    "learn/long/index.html": page("A long Learn page", sec(1, LONG) + sec(2, LONG) + sec(3, LONG), kg=False),
    "learn/stuff/index.html": page("Stuff+", sec(1, LONG) + sec(2, LONG) + '<script>S.load("/data/baseball/stuff_pitchers.json")</script>', kg=False),
    "cbb/index.html": page("College basketball", sec(1, LONG), head=GA, kg=False),
}
WITH_ADS = {"cfb/what-a-loss-costs/index.html": ["article_in_content", "above_keep_going", "sidebar"],
            "cfb/short/index.html": ["above_keep_going", "sidebar"],
            "cfb/tools/team-ratings.html": ["tool_below"], "cfb/tools/matchup.html": ["tool_below"],
            "cbb/tools/team-ratings.html": ["tool_below"],
            "cfb/tools/portal-board.html": ["tool_below"], "cfb/tools/portal-compare.html": ["tool_below"],
            "cfb/teams/texas/index.html": ["page_mid", "page_end"], "cfb/players/c-d-3/index.html": ["page_end"],
            "learn/long/index.html": ["page_mid", "page_end"], "cbb/index.html": ["page_end"]}
NEVER = {"about.html", "privacy/index.html", "status.html", "status/index.html", "me/index.html", "staffs/index.html", "cfb/hidden/index.html", "learn/stuff/index.html"} \
    | {r for r in PAGES if r.startswith("baseball/")}


@pytest.fixture
def docs(tmp_path):
    for rel, text in PAGES.items():
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(text.encode("utf-8"))
    return tmp_path


def snapshot(docs):
    return {p.relative_to(docs).as_posix(): p.read_bytes() for p in sorted(docs.rglob("*")) if p.is_file()}


def read(docs, rel):
    return (docs / rel).read_text(encoding="utf-8")


def slots(html):
    return re.findall(r'<aside class="ad-slot ([^"]*)" aria-label="Advertisement" data-ad-slot="(\d+)"></aside>', html)


def inside(html, at):
    """The classes and tags open at offset `at` of a page's markup (scripts and comments removed first)."""
    stack = []
    for m in re.finditer(r"<(/?)([a-z0-9]+)\b([^>]*)>", html[:at]):
        if m[2] in A.VOID:
            continue
        if m[1]:
            while stack and stack.pop()[0] != m[2]:
                pass
        else:
            c = re.search(r'class="([^"]*)"', m[3])
            stack.append((m[2], c[1] if c else ""))
    return {t for t, _ in stack} | {c for _, cs in stack for c in cs.split()}


# ---- the committed switch ----
def test_the_committed_switch_is_off():
    cfg = A.load_config()
    assert cfg["enabled"] is False and re.fullmatch(r"(ca-pub-\d{10,20})?", cfg["client"]), \
        "site/_ads.yml must be committed with enabled: false, and a client that is empty or the publisher id (connected for " \
        "review, REV-1). Turning ads on is the owner's decision: if that is what this change does on purpose, edit this test " \
        "in the same commit."
    assert not A.is_on(cfg) and A.state(cfg) in ("off", "connected")
    assert cfg["provider"] == "adsense" and set(cfg["slots"]) == set(A.SLOTS) and not any(cfg["slots"].values())
    assert cfg["exclude_sports"] == ["baseball"], "baseball pages carry no ads and no ad code (MLB's terms)"


def test_config_parser():
    cfg = A.parse('enabled: true   # on\nprovider: adsense\nclient: "ca-pub-12"\nslots:\n  sidebar: "5"\n  tool_below: 6\n# note\nexclude_sports: [baseball, nfl]\n')
    assert cfg == {"enabled": True, "provider": "adsense", "client": "ca-pub-12", "slots": {"sidebar": "5", "tool_below": "6"},
                   "exclude_sports": ["baseball", "nfl"]}
    assert A.parse("exclude_sports: []\n") == {"exclude_sports": []}
    with pytest.raises(ValueError):
        A.parse("slots:\n  a:\n    b: 1\n")
    with pytest.raises(ValueError):
        A.parse("- a\n")


def test_ads_are_on_only_with_the_switch_and_a_client():
    assert A.is_on(ON) and not A.is_on(OFF) and not A.is_on(NO_CLIENT)
    assert not A.is_on({**ON, "enabled": "yes"})
    assert [A.state(c) for c in (ON, CONNECTED, NO_CLIENT, {**ON, "enabled": "yes"}, {**NO_CLIENT, "enabled": False})] == \
        ["on", "connected", "off", "off", "off"]


# ---- which pages ----
@pytest.mark.parametrize("rel", sorted(PAGES))
def test_allowed_page_by_page(rel):
    art = {"article_in_content", "above_keep_going", "sidebar"}
    want = {"cfb/what-a-loss-costs/index.html": art, "cfb/short/index.html": art}
    want.update({r: {"tool_below"} for r in PAGES if "/tools/" in r})
    want.update({r: set() for r in NEVER})
    assert A.allowed(rel, PAGES[rel], tools=TOOLS, exclude_sports=["baseball"]) == want.get(rel, {"page_mid", "page_end"})


def test_allowed_follows_exclude_sports():
    art, tool, farm = "baseball/one/index.html", "baseball/tools/triple-a.html", "baseball/farm-systems/index.html"
    for rel in (art, tool, farm, "baseball/players/a-b-2/index.html"):
        assert A.allowed(rel, PAGES[rel], tools=TOOLS, exclude_sports=["baseball"]) == set()
    assert A.allowed(art, PAGES[art], tools=TOOLS) == {"article_in_content", "above_keep_going", "sidebar"}
    assert A.allowed(tool, PAGES[tool], tools=TOOLS) == {"tool_below"}
    assert A.allowed(farm, PAGES[farm], tools=TOOLS) == {"article_in_content", "above_keep_going", "sidebar"}, "a tool that is an article"
    assert A.allowed("cfb/tools/matchup.html", PAGES["cfb/tools/matchup.html"], tools=TOOLS, exclude_sports=["cfb"]) == set()
    # never, whatever the list says: About, /me/, /status/, a noindex page
    for rel in ("about.html", "privacy/index.html", "me/index.html", "status.html", "status/index.html", "staffs/index.html", "cfb/hidden/index.html"):
        assert A.allowed(rel, PAGES[rel], tools=TOOLS + [rel]) == set(), rel


def test_a_page_that_reads_an_excluded_sports_data_is_that_sports_page():
    """A Learn page about a baseball metric is a baseball page: no ad and no ad code. The preload helper every page
    shares names the folder and no file, and does not count."""
    rel = "learn/stuff/index.html"
    assert A.excluded(rel, PAGES[rel], ["baseball"]) and not A.excluded(rel, PAGES[rel], ["nfl"]) and not A.excluded(rel, PAGES[rel])
    assert A.allowed(rel, PAGES[rel], tools=TOOLS, exclude_sports=["baseball"]) == set()
    assert not A.carries_code(rel, ["baseball"], PAGES[rel])
    helper = 'l.href = "/data/baseball/" + f; document.head.appendChild(l);'
    assert not A.excluded("learn/epa/index.html", helper, ["baseball"])
    assert A.excluded("index.html", 'fetch("data/baseball/meta.json")', ["baseball"])


def test_the_real_tools_menu_pages_carry_one_unit_below_the_tool():
    got = {rel: A.allowed(rel, "", exclude_sports=["baseball"]) for rel in A.menu()}
    assert got and all(s == (set() if r.startswith("baseball/") else {"tool_below"}) for r, s in got.items()), got
    assert A.allowed("cfb/tools/portal-board.html", "") == {"tool_below"}, "the portal boards are tools (REV-4)"
    assert A.allowed("cbb/teams/index.html", "") == {"page_mid", "page_end"}, "the team index is not in the menu: a page, not a tool"


# ---- off ----
@pytest.mark.parametrize("cfg", [OFF, NO_CLIENT], ids=["disabled", "no client"])
def test_off_changes_nothing_and_removes_a_stale_ads_txt(docs, cfg, capsys):
    before = snapshot(docs)
    (docs / "ads.txt").write_text("google.com, pub-1, DIRECT, f08c47fec0942fa0\n", encoding="utf-8")
    assert A.run(docs, cfg, TOOLS) == {}
    assert snapshot(docs) == before, "off: every page byte-identical and no ads.txt"
    assert A.run(docs, cfg, TOOLS) == {} and snapshot(docs) == before
    assert ("WARNING" in capsys.readouterr().out) == (cfg is NO_CLIENT), "enabled without a client says so"


def test_off_keeps_crlf_pages_as_they_are(docs):
    f = docs / "cfb/what-a-loss-costs/index.html"
    f.write_bytes(f.read_bytes().replace(b"\n", b"\r\n"))
    before = snapshot(docs)
    A.run(docs, ON, TOOLS)
    assert b"ad-slot" in f.read_bytes()
    A.run(docs, OFF, TOOLS)
    assert snapshot(docs) == before


# ---- on ----
def test_on_puts_slots_only_on_allowed_pages(docs):
    done = A.run(docs, ON, TOOLS)
    assert done == WITH_ADS
    for rel in PAGES:
        h = read(docs, rel)
        if rel in WITH_ADS:
            assert len(slots(h)) == len(WITH_ADS[rel]) and h.count("<script>\n/* Ads") == 1, rel
        else:
            assert not re.search("ad-slot|adsbygoogle|googlesyndication|ad-rail", h), f"{rel} must never carry ads"
        if rel not in WITH_ADS and rel not in A.COPY_ON:
            assert h == PAGES[rel], rel


def test_article_slots_are_in_the_right_places(docs):
    A.run(docs, ON, TOOLS)
    h = read(docs, "cfb/what-a-loss-costs/index.html")
    assert [(c, u) for c, u in slots(h)] == [("ad-article-in-content", "1111111111"), ("ad-above-keep-going ad-extra", "1111111111"),
                                             ("ad-sidebar", "2222222222")]
    first = '<!-- ads --><aside class="ad-slot ad-article-in-content"'
    assert h.index('<section id="s2"') < h.index(first) < h.index('<section id="s3"'), "after the second section"
    assert h.index(first) + len(first) < h.index('<section id="s3"') and re.search(r'</section>\n<!-- ads --><aside class="ad-slot ad-article-in-content"[^>]*></aside><!-- /ads -->\n<section id="s3"', h)
    assert re.search(r'<!-- ads --><aside class="ad-slot ad-above-keep-going ad-extra"[^>]*></aside><!-- /ads -->\n<!-- keep-going -->', h), "directly above Keep going"
    assert re.search(r'</main><!-- ads --><div class="ad-rail"><aside class="ad-slot ad-sidebar"[^>]*></aside></div><!-- /ads -->', h)
    clean = re.sub(r"<script>.*?</script>|<!--.*?-->", "", h, flags=re.S)
    for m in re.finditer(r'<aside class="ad-slot', clean):
        assert not inside(clean, m.start()) & (A.NO_AD_CLASSES | A.NO_AD_TAGS), "no slot inside a finding, explorer, controls, method note or table"


def test_an_article_with_two_sections_gets_no_in_content_unit(docs):
    A.run(docs, ON, TOOLS)
    h = read(docs, "cfb/short/index.html")
    assert [c for c, _ in slots(h)] == ["ad-above-keep-going", "ad-sidebar"], "and its one unit stays visible on a phone (no ad-extra)"


def test_sections_inside_a_method_note_or_a_script_are_not_counted(docs):
    body = sec(1) + sec(2) + '<details class="method"><summary>Method</summary>' + sec(3) + sec(4) + "</details>"
    (docs / "cfb/short/index.html").write_bytes(page("Two real sections", body, date="2026-12-01").encode("utf-8"))
    A.run(docs, ON, TOOLS)
    assert [c for c, _ in slots(read(docs, "cfb/short/index.html"))] == ["ad-above-keep-going", "ad-sidebar"]


def test_tool_slot_is_below_the_explorer_and_above_keep_going(docs):
    A.run(docs, ON, TOOLS)
    h = read(docs, "cfb/tools/team-ratings.html")
    assert slots(h) == [("ad-tool-below", "3333333333")] and "ad-rail" not in h, "one unit, no sidebar on a full-width tool page"
    assert re.search(r'</details>\n<script>[^\n]*</script>\n<!-- ads --><aside class="ad-slot ad-tool-below"[^>]*></aside><!-- /ads -->\n<!-- keep-going -->', h)
    at = h.index('<aside class="ad-slot')
    assert at > h.rindex('<div class="explorer">') and at > h.rindex("</table>") and at > h.rindex('class="controls"')
    clean = re.sub(r"<script>.*?</script>|<!--.*?-->", "", h, flags=re.S)
    assert not inside(clean, clean.index('<aside class="ad-slot')) & (A.NO_AD_CLASSES | A.NO_AD_TAGS)
    # a tool page without the block: right after its last explorer closes
    m = read(docs, "cfb/tools/matchup.html")
    assert re.search(re.escape(EXPLORER) + r'<!-- ads --><aside class="ad-slot ad-tool-below"[^>]*></aside><!-- /ads -->\n\n<p>Notes', m)


def test_phone_rule_at_most_two_units_a_page_and_one_on_articles_and_tools(docs):
    """The stylesheet hides .ad-extra under 768px and the sidebar rail under 1200px; what is left is one unit on an
    article or a tool page and at most two on any other page."""
    css = (ROOT / "site" / "assets" / "css" / "sparvi.css").read_text(encoding="utf-8")
    assert re.search(r"@media \(max-width: 767\.98px\) \{ \.ad-slot\.ad-extra \{ display: none; \} \}", css)
    assert re.search(r"^\.ad-rail \{ display: none; \}", css, re.M) and "@media (min-width: 1200px)" in css
    assert re.search(r"\.ad-slot \{[^}]*min-height: 280px", css) and re.search(r'\.ad-slot::before \{ content: "Advertisement";[^}]*color: var\(--muted\)', css)
    A.run(docs, ON, TOOLS)
    for rel in WITH_ADS:
        on_phone = [c for c, _ in slots(read(docs, rel)) if "ad-extra" not in c.split() and "ad-sidebar" not in c.split()]
        assert on_phone == ["ad-page-mid", "ad-page-end"] or len(on_phone) == 1, f"{rel}: {on_phone}"


def test_loader(docs):
    A.run(docs, ON, TOOLS)
    h = read(docs, "cfb/what-a-loss-costs/index.html")
    js = re.findall(r"<!-- ads -->(<script>.*?</script>)<!-- /ads -->\n</body>", h, re.S)
    assert len(js) == 1 and h.count("googlesyndication") == 1
    js = js[0]
    assert js.index('if (location.hostname !== "sparvi.io" || !window.sparviPerson) return;') < js.index("function fill") < js.index("IntersectionObserver(") < js.index("querySelectorAll")
    assert js.index("ad-skip") < js.index("io.observe(el)") and "window.innerHeight" in js
    assert f's.src = "https://pagead2.googlesyndication.com/pagead/js/adsbygoogle.js?client={CLIENT}";' in js
    assert "s.async = true;" in js and 's.crossOrigin = "anonymous";' in js
    assert f'"data-ad-client", "{CLIENT}"' in js and 'rootMargin: "200px 0px"' in js
    assert 'getComputedStyle(el).display !== "none"' in js and "!shown(el)) return;" in js, "a slot that is not displayed is never requested"
    assert "ad-skip" in js, "an in-content slot on the first screen is dropped"
    for banned in ("enable_page_level_ads", "data-ad-format", "data-full-width-responsive", "overlays", "vignette", "anchor", "document.write"):
        assert banned not in js and banned not in " ".join(c for c, _ in slots(h)), banned
    assert set(re.findall(r'https?://([^/"]+)', js)) == A.HOSTS, "every host the loader names is in ads.HOSTS (the privacy test's list)"
    assert set(re.findall(r'\.src = "https?://([^/"]+)', h)) == A.HOSTS, "and tests/test_privacy.py's pattern sees it"
    assert "<ins" not in h, "the build writes no ad element: the loader makes one for a slot it requests"


def test_about_and_privacy_copy(docs):
    A.run(docs, ON, TOOLS)
    h = read(docs, "about.html") + read(docs, "privacy/index.html")
    text = re.sub(r"<!--.*?-->", "", h)
    assert ("<p>Sparvi is a free, independent sports analytics site. It is free to read and is paid for by a small number of ads. "
            "An ad never sits inside a tool or beside its controls, and baseball pages carry none.</p>") in text
    assert "gambling" not in text, "D5: the page makes no promise about ad categories"
    assert "doesn’t run ads" not in h and "There are no ads" not in h and "no ad network" not in h
    assert "<p>The ads are served by Google AdSense. Google and" in text
    assert '<a href="https://policies.google.com/technologies/partner-sites">' in text
    # what AdSense requires a privacy policy to say: third-party cookies, ads based on earlier visits, how to opt out
    assert "use cookies to show ads based on your earlier visits to this site and to other sites" in text
    assert '<a href="https://adssettings.google.com">' in text and '<a href="https://www.aboutads.info/choices/">' in text
    assert "Switzerland are shown ads that are not personalized" in text and "consent message" not in text
    assert "ad-slot" not in h and "<script>\n/* Ads" not in h, "neither page carries an ad"


@pytest.mark.parametrize(("rel", "old"), [(r, c[0]) for r, c in zip(A.COPY_ON, A.COPY, strict=True)])
def test_build_fails_when_a_sentence_it_must_replace_is_missing(docs, rel, old):
    (docs / rel).write_bytes(PAGES[rel].replace(old, "Reworded.</p>" if old.endswith("</p>") else "Reworded.").encode("utf-8"))
    with pytest.raises(SystemExit, match=rel):
        A.run(docs, ON, TOOLS)
    A.run(docs, OFF, TOOLS)          # off, a reworded page is not this step's business


def test_the_page_sources_still_have_the_sentences():
    about, privacy = ((ROOT / "site" / f).read_text(encoding="utf-8") for f in ("about.qmd", "privacy/index.qmd"))
    assert "Every page is free to read, with no account and no paywall." in about and "run ads" not in about and "\nThere are no ads on Sparvi, and it uses no ad network.\n" in privacy, \
        "a page was reworded: update ads.COPY, or turning ads on fails the build"


def test_ads_txt(docs):
    A.run(docs, ON, TOOLS)
    assert (docs / "ads.txt").read_bytes() == b"google.com, pub-0000000000000000, DIRECT, f08c47fec0942fa0\n"


@pytest.mark.parametrize("cfg", [{**ON, "client": "pub-123"}, {**ON, "provider": "other"}, {**ON, "slots": {"sidebar": "x\" onload=\""}},
                                 {**ON, "slots": {"popup": "1"}}])
def test_a_bad_config_fails_the_build(docs, cfg):
    with pytest.raises(SystemExit):
        A.run(docs, cfg, TOOLS)


def test_an_empty_unit_id_leaves_that_slot_out(docs):
    done = A.run(docs, {**ON, "slots": {**ON["slots"], "sidebar": ""}}, TOOLS)
    assert done["cfb/what-a-loss-costs/index.html"] == ["article_in_content", "above_keep_going"]


# ---- idempotent, and reversible ----
def test_second_run_writes_the_same_bytes_and_off_restores_the_original(docs):
    original = snapshot(docs)
    A.run(docs, ON, TOOLS)
    on = snapshot(docs)
    assert on != original and "ads.txt" in on
    assert A.run(docs, ON, TOOLS) == WITH_ADS and snapshot(docs) == on, "second run, on"
    A.run(docs, OFF, TOOLS)
    assert snapshot(docs) == original, "on then off restores every byte and removes ads.txt"
    A.run(docs, OFF, TOOLS)
    assert snapshot(docs) == original, "second run, off"


def test_keep_going_rewritten_after_ads_keeps_the_unit_above_it(docs):
    """keep_going.py reruns before this step in a build: it rewrites its block at the end of <main>, and this step puts
    its unit back directly above."""
    A.run(docs, ON, TOOLS)
    f = docs / "cfb/tools/team-ratings.html"
    on = f.read_text(encoding="utf-8")
    f.write_bytes(on.replace(KG, "").replace("</main>", KG + "</main>").encode("utf-8"))
    A.run(docs, ON, TOOLS)
    assert f.read_text(encoding="utf-8") == on


# ---- connected for review (REV-1): the account's code and ads.txt, no ad ----
def test_connected_writes_the_code_and_ads_txt_and_no_slot(docs):
    done = A.run(docs, CONNECTED, TOOLS)
    assert (docs / "ads.txt").read_bytes() == b"google.com, pub-0000000000000000, DIRECT, f08c47fec0942fa0\n"
    meta = f'<meta name="google-adsense-account" content="{CLIENT}">'
    for rel in PAGES:
        h = read(docs, rel)
        assert "ad-slot" not in h and "ad-rail" not in h and "data-ad-client" not in h, f"{rel}: connected shows no ad"
        out = rel.startswith(("baseball/", "me/")) or rel in ("learn/stuff/index.html", "cfb/hidden/index.html")      # a baseball page by its data; a noindex page (REV-15)
        assert (meta in h) == (not out) and (rel in done) == (not out), rel
        if out:
            assert "googlesyndication" not in h and "adsense" not in h.lower(), f"{rel}: no ad code on this page"
            continue
        head = h[:h.index("</head>")]
        assert head.count(meta) == 1 and head.count("adsbygoogle.js?client=" + CLIENT) == 1, f"{rel}: once, in the head"
        code = head[head.index("<!-- ads -->"):]
        guard = code.index('location.hostname !== "sparvi.io" || !window.sparviPerson')
        assert guard < code.index("if (off) return;") < code.index("createElement"), "the guards come before the library"
        assert code.index("sparviPerson(function") < code.index("add();"), "the library waits for a sign of a person"
        assert 'localStorage.getItem("umami.disabled")' in code and "doNotTrack" not in code and "globalPrivacyControl" not in code
        assert "enable_page_level_ads" not in code and "adsbygoogle || []" not in code, "no Auto ads, no ad request"
    assert any(r.startswith("baseball/") for r in PAGES) and any(r.startswith("me/") for r in PAGES)


def test_connected_privacy_page_says_the_script_is_there(docs):
    A.run(docs, CONNECTED, TOOLS)
    text = re.sub(r"<!--.*?-->", "", read(docs, "about.html") + read(docs, "privacy/index.html"))
    assert "Every page is free to read, with no account and no paywall." in text and "run ads" not in text, "the About page says nothing about ads until one is shown"
    assert "no ad network" not in text
    assert ("<p>There are no ads on Sparvi yet. Google AdSense is reviewing the site before any ad is shown. During the "
            "review Google’s ad script loads on most pages (never on a baseball page) and shows nothing.") in text
    # REV-25: Google's required advertising text is on the page before the first ad, in the future tense.
    assert "will use cookies to show ads based on your earlier visits" in text
    assert 'href="https://adssettings.google.com"' in text and 'href="https://www.aboutads.info/choices/"' in text
    assert "Global Privacy Control" not in text


def test_connected_fails_when_the_privacy_sentence_is_missing(docs):
    (docs / "privacy/index.html").write_bytes(PRIVACY.replace(A.COPY[1][0], "Reworded.</p>").encode("utf-8"))
    with pytest.raises(SystemExit, match="privacy/index.html"):
        A.run(docs, CONNECTED, TOOLS)


def test_connected_needs_a_real_publisher_id(docs):
    with pytest.raises(SystemExit, match="publisher id"):
        A.run(docs, {**CONNECTED, "client": 'x"><script>'}, TOOLS)


def test_connected_reruns_to_the_same_bytes_and_every_change_of_state_starts_clean(docs):
    before = snapshot(docs)
    A.run(docs, CONNECTED, TOOLS)
    once = snapshot(docs)
    A.run(docs, CONNECTED, TOOLS)
    assert snapshot(docs) == once and once != before
    A.run(docs, ON, TOOLS)
    on = snapshot(docs)
    assert b"google-adsense-account" not in b"".join(on.values()), "on: the slots' loader, not the review code"
    A.run(docs, CONNECTED, TOOLS)
    assert snapshot(docs) == once
    A.run(docs, OFF, TOOLS)
    assert snapshot(docs) == before, "off restores the bytes the other steps wrote"


def test_the_slots_loader_waits_for_a_person_and_honors_the_me_switch(docs):
    """REV-2: no ad request for an automated browser or the owner's own browser."""
    A.run(docs, ON, TOOLS)
    h = read(docs, "cfb/what-a-loss-costs/index.html")
    code = h[h.rindex("<script>\n/* Ads"):]
    first = code.index("IntersectionObserver")
    assert code.index('location.hostname !== "sparvi.io" || !window.sparviPerson') < code.index('localStorage.getItem("umami.disabled")') \
        < code.index("if (off) return;") < first
    assert "sparviPerson(function () {" in code and code.count("setTimeout(start, 1000)") == 2
    start = code[code.index("sparviPerson(function () {"):]
    assert "setTimeout(start, 1000)" in start, "start runs only inside the person callback"


def test_the_person_test_is_in_every_page_head_before_the_loaders():
    src = (ROOT / "site" / "_partials" / "metadata.html").read_text(encoding="utf-8")
    assert src.count("window.sparviPerson = ") == 1 and src.count("if (!navigator.webdriver && !square) {") == 1
    # SCRAPER-SCREEN: the one test also refuses the scraper's screen, so the visit count and the ad code both do.
    assert src.count("screen.width === 1366 && screen.height === 1366") == 2, "the person test and the Google Analytics loader"
    assert src.index("var square = ") < src.index("if (!navigator.webdriver && !square) {") < src.index("cloud.umami.is")
    assert src.index("window.sparviPerson = ") < src.index("cloud.umami.is") and "sparviPerson(function () { person = true; view(); });" in src


# ---- every other page type (REV-4) ----
def test_a_long_page_gets_a_unit_at_its_end_and_a_second_before_its_third_part(docs):
    A.run(docs, ON, TOOLS)
    h = read(docs, "cfb/teams/texas/index.html")
    assert [c for c, _ in slots(h)] == ["ad-page-mid", "ad-page-end"] and {u for _, u in slots(h)} == {"4444444444"}
    mid, end = h.index('class="ad-slot ad-page-mid"'), h.index('class="ad-slot ad-page-end"')
    assert h.index("<h2>Part 2</h2>") < mid < h.index("<h2>Part 3</h2>"), "before the third headed part"
    assert h[:h.index("<h2>Part 3</h2>")].rstrip().endswith("<!-- /ads -->")
    assert h.index("<h2>Part 4</h2>") < end < h.index("<!-- keep-going -->") and "<!-- /ads -->\n<!-- keep-going -->" in h
    assert "ad-rail" not in h, "no sidebar on these pages"
    h = read(docs, "learn/long/index.html")                # level-2 sections, no Keep going block
    assert [c for c, _ in slots(h)] == ["ad-page-mid", "ad-page-end"]
    assert h.index('class="ad-slot ad-page-mid"') < h.index('<section id="s3"') and '<!-- /ads -->\n<section id="s3"' in h
    assert "<!-- /ads -->\n</main>" in h, "the end unit closes <main> on a page without Keep going"
    for rel in ("cfb/teams/texas/index.html", "learn/long/index.html", "cfb/players/c-d-3/index.html", "cbb/index.html"):
        h = read(docs, rel)
        for m in re.finditer(r'<aside class="ad-slot', h):
            assert not inside(h, m.start()) & (A.NO_AD_CLASSES | A.NO_AD_TAGS), rel


def test_a_page_with_fewer_than_three_parts_or_less_text_gets_one_unit(docs):
    A.run(docs, ON, TOOLS)
    assert [c for c, _ in slots(read(docs, "cfb/players/c-d-3/index.html"))] == ["ad-page-end"], "two parts"
    assert [c for c, _ in slots(read(docs, "cbb/index.html"))] == ["ad-page-end"], "one part"
    two = page("Three short parts", part(1, LONG) + part(2, "<p>Text.</p>") + part(3, "<p>Text.</p>"), kg=False)
    out, placed = A.place(two, {"page_mid", "page_end"}, ON)
    assert placed == ["page_end"], "three parts but under PAGE_MID_CHARS"


def test_a_short_page_gets_no_unit(docs):
    """The content rule: a unit never outweighs the page. The bound is on text, set from heights measured in a browser."""
    A.run(docs, ON, TOOLS)
    for rel in ("index.html", "glossary.html", "cfb/index.html", "cfb/teams/alabama/index.html", "nfl/teams/jax/index.html",
                "cfb/players/a-b-1/index.html", "cfb/portal/kansas/index.html", "track-record/index.html"):
        assert A.allowed(rel, PAGES[rel], tools=TOOLS, exclude_sports=["baseball"]) == {"page_mid", "page_end"}
        assert read(docs, rel) == PAGES[rel], f"{rel}: too short for a unit, untouched"
    scan = A._Scan(page("x", "<p>" + "a b " * 10 + "</p><script>var long = 'not counted not counted';</script><style>p { color: red }</style>", kg=False))
    assert scan.chars == len("x") + 20, "text only: no script, no style, no spaces"
    under = page("Just under", "<p>" + "a" * (A.PAGE_MIN_CHARS - len("Justunder") - 1) + "</p>", kg=False)
    assert A.place(under, {"page_mid", "page_end"}, ON) == (under, [])
    at = under.replace("<p>a", "<p>aa")
    assert A.place(at, {"page_mid", "page_end"}, ON)[1] == ["page_end"]
    assert A.PAGE_MIN_CHARS >= 1500 and A.PAGE_MID_CHARS >= 4000, "lower either only with new browser measurements (REV-4)"


def test_a_page_with_slots_grants_the_ad_consents_outside_europe_and_off_restores_them(docs):
    before = snapshot(docs)
    A.run(docs, ON, TOOLS)
    for rel in ("cfb/teams/texas/index.html", "cbb/index.html"):
        h = read(docs, rel)
        assert h.count(A.CONSENT_ON) == 1 and A.CONSENT_OFF not in h
        assert 'ad_storage: "granted", ad_user_data: "granted", ad_personalization: "granted"' in h
        region = h[h.index(A.CONSENT_ON) + len(A.CONSENT_ON):]
        assert region.count('ad_storage: "denied", ad_user_data: "denied", ad_personalization: "denied", analytics_storage: "denied"') == 1 \
            and "region:" in region, "the regional default follows and stays denied"
    A.run(docs, CONNECTED, TOOLS)
    assert A.CONSENT_ON not in read(docs, "cbb/index.html") and A.CONSENT_OFF in read(docs, "cbb/index.html"), "connected: denied everywhere"
    A.run(docs, OFF, TOOLS)
    assert snapshot(docs) == before


def test_the_build_fails_on_consent_defaults_it_does_not_recognize(docs):
    f = docs / "cbb/index.html"
    f.write_bytes(f.read_bytes().replace(b'ad_storage: "denied", ad_user_data: "denied", ad_personalization: "denied", analytics_storage: "granted"',
                                         b'analytics_storage: "granted", ad_storage: "denied"'))
    with pytest.raises(SystemExit, match="consent defaults"):
        A.run(docs, ON, TOOLS)


def test_the_consent_line_is_the_one_in_the_page_head():
    src = (ROOT / "site" / "_partials" / "metadata.html").read_text(encoding="utf-8")
    assert src.count(A.CONSENT_OFF) == 1, "metadata.html's first consent default changed: update ads.CONSENT_OFF and CONSENT_ON"
    assert src.index(A.CONSENT_OFF) < src.index("region:"), "the regional default must come after it"
