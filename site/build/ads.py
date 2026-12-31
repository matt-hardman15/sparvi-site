"""Ad slots, built and switched off (TRAFFIC-6). Quarto post-render step, after keep_going.py (a page's last unit sits
directly above its "Keep going" block) and before perf.py and seo.py. Standard library only.

The switch is site/_ads.yml. With `enabled: false`, or with no `client`, this step writes nothing: no slot, no script,
no ads.txt, and the About and privacy pages keep their copy. It also takes out anything an earlier run with the switch on left in the
output, so off always means the bytes the other steps wrote.

With the switch on, only the slots below exist. Nothing here turns on Auto ads, anchors, vignettes or any format that
places an ad outside a declared slot (those are account settings, and they stay off there); every unit is a fixed-size
box whose space is reserved in sparvi.css.

  Article (`<sport>/<slug>/index.html` with a dcterms.date, the rule mentions.py and keep_going.py use):
    - `article_in_content`: before the third level-2 section of the body, so after the second. An article with fewer
      than three sections gets none. Sections inside a finding, a so-what box, an explorer, a method note, a table, a
      figure or a nav are not counted and never hold a unit.
    - `above_keep_going`: directly above the "Keep going" block (the `article_in_content` unit id again). When the page
      also has the in-content unit this one carries `ad-extra`, which the stylesheet hides under 768px: a phone shows
      at most one in-content unit.
    - `sidebar`: a sticky unit in the right margin, 160px wide from 1200px and 300px wide from 1480px (the article
      column is 799px, centred: a 300px unit does not fit beside it on a narrower screen).
  Tool page (a page in the Tools menu, `indexable.tool_pages()` without its extra pages):
    - `tool_below`: one unit, directly above "Keep going", which is below the last explorer and the notes under it.
      A page without that block gets it right after its last explorer closes. Never inside an explorer, so never
      between a tool's controls and its table. No sidebar: the tool pages are full width (1135px), with no margin for
      one, and the tool is not made narrower for an ad.
  A tool page that is also an article (the farm-system scores) follows the article rule.
  Every other page that may carry ads (REV-4: home, hubs, indexes, Learn pages, team pages, player pages, a program's
  portal page; `allowed` has the list of pages that never do):
    - `page_end`: one unit directly above "Keep going", or at the end of <main> on a page without that block. Only on
      a page with at least PAGE_MIN_CHARS characters of text.
    - `page_mid`: a second unit before the page's third headed part, on a page with at least three and at least
      PAGE_MID_CHARS characters. Never inside a table, a figure, an explorer or a list of links.
    Both use the `page_in_content` unit id. No sidebar: these pages are not all one width.
  On a page that carries a slot, the Google consent defaults in the head grant the advertising consents outside the EEA,
  the United Kingdom and Switzerland (CONSENT_ON); everywhere else in the site, and with the switch off, they stay denied.

The loader (one inline script on pages with a slot) runs only on sparvi.io, only after a sign of a person (`sparviPerson`,
the visit count's test: never an automated browser; REV-2) and never in a browser switched off at `/me/` (the owner's
own visits make no ad request), asks for a slot only when it is displayed
and within 200px of the viewport, and never asks for an in-content slot that is on the first screen once the page has
loaded (a short tool page on a tall screen): that slot keeps its space and stays empty.

Connected (REV-1): a `client` with `enabled: false`. The site is connected to the AdSense account for Google's review and
shows no ad: no slot anywhere. This step then writes `ads.txt`, and in the head of every page outside the excluded
sports and `/me/` the account's meta tag (what Google's check reads) and a short script that loads the AdSense
library on sparvi.io only, after the page has loaded and there has been a sign of a person (`sparviPerson`, the test
the visit count uses: site/_partials/metadata.html), and never in a browser switched off at `/me/`. Auto ads stay off in the account, so the library has nothing to show. The
privacy page says the script is there.

Run twice, it writes the same bytes; turned off again, it restores the bytes it found.
"""
from __future__ import annotations

import os
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import indexable  # noqa: E402

SITE = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", SITE.parent / "docs"))
if not OUT.is_absolute():
    OUT = SITE / OUT
CONFIG = SITE / "_ads.yml"
SPORTS = ("baseball", "nfl", "cfb", "cbb")
HOSTS = {"pagead2.googlesyndication.com"}            # every host the loader names (tests/test_privacy.py allows them only when on)
BEGIN, END = "<!-- ads -->", "<!-- /ads -->"
BLOCK = re.compile(re.escape(BEGIN) + ".*?" + re.escape(END) + r"\n?", re.S)
KEEP_GOING = "<!-- keep-going -->"                   # keep_going.BEGIN
SLOTS = ("article_in_content", "sidebar", "tool_below", "page_in_content")
NEVER = ("about.html", "privacy/", "404.html", "me/", "me.html", "status/", "status.html", "staffs/", "contact/", "terms/", "standards/")      # with the excluded sports and noindex pages
# A page that is not an article or a tool gets a unit only if it is long enough that the unit does not outweigh it. The
# build cannot measure height, so the rule is on the characters of text in <main>; the bounds were set from heights
# measured in a browser at 390px (REV-4) and tests/test_ads_rendered.py checks the result on rendered pages: units are
# at most 30% of the content's height on a phone and 50% on a desktop (the Better Ads lines).
PAGE_MIN_CHARS = 1500            # under this: no unit
PAGE_MID_CHARS = 4000            # from this, and with three headed sections: a second unit, before the third
# The Google consent defaults (site/_partials/metadata.html) deny the advertising consents everywhere, and AdSense reads
# them. On a page that carries ads they are granted outside the EEA, the United Kingdom and Switzerland; the regional
# default, which follows this line, stays denied.
CONSENT_OFF = ('gtag("consent", "default", { ad_storage: "denied", ad_user_data: "denied", ad_personalization: "denied", '
               'analytics_storage: "granted" });')
CONSENT_ON = ('/* ads-consent */gtag("consent", "default", { ad_storage: "granted", ad_user_data: "granted", '
              'ad_personalization: "granted", analytics_storage: "granted" });/* /ads-consent */')
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
NO_AD_CLASSES = {"finding", "so-what", "explorer", "controls", "mentioned-in", "keep-going", "static-first"}
NO_AD_TAGS = {"details", "table", "figure", "nav", "svg", "form"}

# The sentences ads change: (as rendered today, with ads on), the first on the About page and the second on the privacy
# page (COPY_ON). The About page's sentence says nothing about ads until they are on (Dec 23 2026: "It doesn't run ads or sell
# anything" was read by a reviewer of a site that had applied for them, and /staffs/ sells a service). The build fails if one is missing while ads are on, so a reworded page cannot go
# on saying the site has none.
ABOUT, PRIVACY = "about.html", "privacy/index.html"
COPY_ON = (ABOUT, PRIVACY)
COPY = [
    ("Every page is free to read, with no account and no paywall.",
     "It is free to read and is paid for by a small number of ads. An ad never sits inside a tool or beside its controls, and "
     "baseball pages carry none."),
    ("There are no ads on Sparvi, and it uses no ad network.</p>",
     "The ads are served by Google AdSense. Google and the advertising companies it works with use cookies to show ads based on "
     "your earlier visits to this site and to other sites; Google explains "
     '<a href="https://policies.google.com/technologies/partner-sites">how it uses information from sites that use its services</a>. You can turn personalized ads off in '
     '<a href="https://adssettings.google.com">Google’s ad settings</a>, and for many advertising companies at once at '
     '<a href="https://www.aboutads.info/choices/">aboutads.info</a>. Visitors in the European Economic Area, the United Kingdom and '
     "Switzerland are shown ads that are not personalized. No ad is requested for an automated browser, and there are no ads on "
     "baseball pages.</p>"),
]
# Connected for review, no ads yet: only the privacy page's sentence changes.
CONNECT_COPY = {
    1: "There are no ads on Sparvi yet. Google AdSense is reviewing the site before any ad is shown. During the review Google’s ad "
       "script loads on most pages (never on a baseball page) and shows nothing. Once ads are shown, Google and the advertising "
       "companies it works with will use cookies to show ads based on your earlier visits to this site and to other sites, and "
       'you will be able to turn personalized ads off in <a href="https://adssettings.google.com">Google’s ad settings</a> and, for '
       'many advertising companies at once, at <a href="https://www.aboutads.info/choices/">aboutads.info</a>. Google explains '
       '<a href="https://policies.google.com/technologies/partner-sites">how it uses information from sites that use its services</a>.</p>',
}
NO_CODE = ("me/", "me.html")                         # with the excluded sports' pages, where the connection code never goes
COPY_BLOCK = re.compile(r"<!-- ads-copy (\d+) -->.*?<!-- /ads-copy -->", re.S)


# ---- the switch ----
def _scalar(v: str):
    v = v.strip()
    if v.startswith("[") and v.endswith("]"):
        return [_scalar(x) for x in v[1:-1].split(",") if x.strip()]
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        return v[1:-1]
    return {"true": True, "false": False}.get(v.lower(), v)


def parse(text: str) -> dict:
    """The small part of YAML _ads.yml uses: `key: value`, one level of nested keys, `[a, b]` lists, # comments."""
    out: dict = {}
    parent = None
    for n, raw in enumerate(text.split("\n"), 1):
        line = re.sub(r"(^|\s)#.*$", "", raw).rstrip()
        if not line.strip():
            continue
        m = re.match(r"^(\s*)([A-Za-z_][\w-]*):(?:\s+(.*))?$", line)
        if not m:
            raise ValueError(f"_ads.yml line {n}: not `key: value`: {raw!r}")
        indent, key, value = m[1], m[2], m[3]
        if not indent:
            parent = None
            if value is None:
                out[key] = parent = {}
            else:
                out[key] = _scalar(value)
        elif parent is not None and value is not None:
            parent[key] = _scalar(value)
        else:
            raise ValueError(f"_ads.yml line {n}: nesting deeper than one level: {raw!r}")
    return out


def load_config(path: Path = CONFIG) -> dict:
    cfg = parse(path.read_text(encoding="utf-8"))
    cfg.setdefault("enabled", False)
    cfg.setdefault("client", "")
    cfg.setdefault("slots", {})
    cfg.setdefault("exclude_sports", [])
    return cfg


def is_on(cfg: dict) -> bool:
    """Ads are on only with `enabled: true` and a publisher id. Anything else is off."""
    return cfg.get("enabled") is True and bool(str(cfg.get("client") or "").strip())


def state(cfg: dict) -> str:
    """"on" (ads), "connected" (a publisher id with the switch off: the account's code and ads.txt, no ad) or "off"."""
    if is_on(cfg):
        return "on"
    return "connected" if cfg.get("enabled") is False and str(cfg.get("client") or "").strip() else "off"


def check(cfg: dict) -> None:
    if cfg.get("provider") != "adsense":
        raise SystemExit(f"ads: provider {cfg.get('provider')!r} is not supported (adsense only)")
    if not re.fullmatch(r"ca-pub-\d{10,20}", str(cfg["client"])):
        raise SystemExit(f"ads: client {cfg['client']!r} is not a publisher id (ca-pub- and digits)")
    for name, unit in cfg["slots"].items():
        if name not in SLOTS or not re.fullmatch(r"\d*", str(unit)):
            raise SystemExit(f"ads: slot {name!r}: {unit!r} (known slots: {', '.join(SLOTS)}; a unit id is digits)")


def connect_head(client: str) -> str:
    """What a connected page carries in its head: the account's meta tag, and the library on sparvi.io for a person."""
    return f"""<meta name="google-adsense-account" content="{client}">
<script>
/* AdSense site review (site/build/ads.py, REV-1): the account's library and no ad unit. Auto ads are off in the
   account. Only on sparvi.io, after the page has loaded and there has been a sign of a person (sparviPerson, in the
   page's head: never an automated browser), and never in a browser switched off at /me/. */
(function () {{
  if (location.hostname !== "sparvi.io" || !window.sparviPerson) return;
  var off; try {{ off = localStorage.getItem("umami.disabled"); }} catch (e) {{ off = null; }}
  if (off) return;
  function add() {{
    var s = document.createElement("script");
    s.async = true;
    s.crossOrigin = "anonymous";
    s.src = "https://pagead2.googlesyndication.com/pagead/js/adsbygoogle.js?client={client}";
    document.head.appendChild(s);
  }}
  sparviPerson(function () {{
    if (document.readyState === "complete") add();
    else window.addEventListener("load", add);
  }});
}})();
</script>"""


def carries_code(rel_path: str, exclude_sports=(), html: str = "") -> bool:
    """A connected page carries the account's code unless it belongs to an excluded sport (`excluded`), is `/me/`, or is
    noindex (REV-15: a page kept out of the index is kept out of the review too)."""
    return not excluded(rel_path, html, exclude_sports) and not rel_path.startswith(NO_CODE) \
        and not re.search(r'<meta\s+name="robots"\s+content="[^"]*noindex', html)


def connect(page: str, client: str) -> str:
    if "</head>" not in page:
        return page
    at = page.index("</head>")
    return page[:at] + BEGIN + connect_head(client) + END + "\n" + page[at:]


# ---- which pages ----
def menu() -> list[str]:
    """The Tools menu's pages as output paths (the list keep_going.py uses)."""
    return [p for p in indexable.tool_pages() if p not in indexable.EXTRA_PAGES]


def excluded(rel_path: str, html: str = "", exclude_sports=()) -> bool:
    """A page of an excluded sport: one under its folder, or one that reads its data (a Learn page about a baseball
    metric names a file under `/data/baseball/`; the preload helper every page shares names none). Such a page carries no ad and no ad code."""
    ex = set(exclude_sports)
    return rel_path.split("/")[0] in ex or any(re.search(rf"data/{re.escape(s)}/[\w./-]+\.json", html) for s in ex)


def allowed(rel_path: str, html: str, *, tools: list[str] | None = None, exclude_sports=()) -> set[str]:
    """The slots a page may carry, empty for a page that never carries ads. `rel_path` is the output path
    (`cfb/tools/matchup.html`). The rules, in order (REV-4: every page type that can hold a unit):

      1. Never a page of a sport in `exclude_sports` (_ads.yml), by its folder or by the data it reads (`excluded`).
      2. Never About, the privacy page, `/me/`, `/status/` (and `status.html`), the not-found page or `/staffs/` (Sparvi's own service).
      3. Never a noindex page.
      4. An article (`<sport>/<slug>/index.html` with a dcterms.date; `teams`, `players`, `tools` and `portal` are not
         slugs) may carry article_in_content, above_keep_going and sidebar.
      5. A tool page (a page in the Tools menu, or any `<sport>/tools/` page, the portal boards among them) that is not
         an article may carry tool_below only: one unit, below the tool.
      6. Every other page (home, hubs, indexes, Learn pages, team pages, player pages, a program's portal page) may
         carry page_mid and page_end.
    Where each goes, and when it is left out (a page too short for it), is `place`'s job.
    """
    tools = menu() if tools is None else tools
    parts = rel_path.split("/")
    if excluded(rel_path, html, exclude_sports) or rel_path.startswith(NEVER):
        return set()
    if re.search(r'<meta\s+name="robots"\s+content="[^"]*noindex', html):
        return set()
    sport = parts[0] in SPORTS
    if sport and len(parts) == 3 and parts[2] == "index.html" and parts[1] not in ("teams", "players", "tools", "portal") \
            and '<meta name="dcterms.date" content="' in html:
        return {"article_in_content", "above_keep_going", "sidebar"}
    if rel_path in tools or (sport and len(parts) == 3 and parts[1] == "tools"):
        return {"tool_below"}
    return {"page_mid", "page_end"}


# ---- where on the page ----
class _Scan(HTMLParser):
    """Offsets in a page's <main>: where each level-2 section of the body starts, where each explorer ends, where each
    headed part starts (`heads`: a level-2 section, or an <h2> that is not a section's own heading; generated pages
    have no sections), and where <main> closes; and `chars`, the characters of text in it (scripts and styles left out)."""

    def __init__(self, text: str):
        super().__init__(convert_charrefs=False)
        self.text = text
        self.lines = [0]
        for m in re.finditer("\n", text):
            self.lines.append(m.end())
        self.stack: list[tuple[str, bool]] = []       # (tag, a container no ad may sit in)
        self.in_main = 0
        self.sections: list[int] = []
        self.heads: list[int] = []
        self.chars = 0
        self.main_end: int | None = None
        self._l2_depth = -1                            # stack depth just inside the last level-2 section opened
        self.explorer_ends: list[int] = []
        self._explorers: list[int] = []                # stack depths at which an explorer is open
        self.feed(text)
        self.close()

    def _at(self) -> int:
        line, col = self.getpos()
        return self.lines[line - 1] + col

    def _clean(self) -> bool:
        return not any(no for _, no in self.stack)

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_starttag(self, tag, attrs):
        if tag == "main":
            self.in_main += 1
        if not self.in_main or tag in VOID:
            return
        cls = set((dict(attrs).get("class") or "").split())
        if tag == "section" and "level2" in cls and self._clean():
            self.sections.append(self._at())
            self.heads.append(self._at())
            self._l2_depth = len(self.stack) + 1
        elif tag == "h2" and self._clean() and self._l2_depth != len(self.stack):
            self.heads.append(self._at())
        if tag == "div" and "explorer" in cls:
            self._explorers.append(len(self.stack))
        self.stack.append((tag, tag in NO_AD_TAGS or bool(cls & NO_AD_CLASSES)))

    def handle_endtag(self, tag):
        if not self.in_main or tag in VOID:
            return
        if any(t == tag for t, _ in self.stack):
            while self.stack.pop()[0] != tag:
                pass
            if self._explorers and self._explorers[-1] >= len(self.stack):
                self._explorers = [d for d in self._explorers if d < len(self.stack)]
                if self._clean():                      # not an explorer inside a method note or another explorer
                    self.explorer_ends.append(self.text.index(">", self._at()) + 1)
        if tag == "main":
            self.main_end = self._at()
            self.in_main -= 1

    def handle_data(self, data):
        if self.in_main and not (self.stack and self.stack[-1][0] in ("script", "style")):
            self.chars += len("".join(data.split()))


def slot(name: str, unit: str, extra: str = "") -> str:
    cls = f"ad-slot ad-{name.replace('_', '-')}" + (f" {extra}" if extra else "")
    return f'<aside class="{cls}" aria-label="Advertisement" data-ad-slot="{unit}"></aside>'


def loader(client: str) -> str:
    """The one script: nothing off sparvi.io, fixed-size units only, each asked for when it is displayed and near the
    viewport. No consent code and no banner of our own (REV-3, D3): without a certified consent message Google shows
    visitors in the EEA, the United Kingdom and Switzerland ads that are not personalized, and the
    AdSense script serves it itself. No Auto ads: nothing here sets page-level ads, and they stay off in the account."""
    return f"""<script>
/* Ads (site/build/ads.py). Runs only on sparvi.io, once there has been a sign of a person (sparviPerson, in the page's
   head: never an automated browser), and never in a browser switched off at /me/. Fixed-size units in the slots the
   build wrote, nothing else.
   No consent banner: visitors in the EEA, the United Kingdom and Switzerland get ads that are not personalized. */
(function () {{
  if (location.hostname !== "sparvi.io" || !window.sparviPerson) return;
  var off; try {{ off = localStorage.getItem("umami.disabled"); }} catch (e) {{ off = null; }}
  if (off) return;
  var lib = false;
  function shown(el) {{ return el.offsetWidth > 0 && getComputedStyle(el).display !== "none"; }}
  function fill(el) {{
    if (el.getAttribute("data-ad-done") || !shown(el)) return;
    el.setAttribute("data-ad-done", "1");
    var side = el.classList.contains("ad-sidebar"), ins = document.createElement("ins");
    ins.className = "adsbygoogle";
    ins.style.cssText = "display:inline-block;width:" + (side ? el.offsetWidth : 300) + "px;height:" + (side ? 600 : 250) + "px";
    ins.setAttribute("data-ad-client", "{client}");
    ins.setAttribute("data-ad-slot", el.getAttribute("data-ad-slot"));
    el.appendChild(ins);
    if (!lib) {{
      lib = true;
      var s = document.createElement("script");
      s.async = true;
      s.crossOrigin = "anonymous";
      s.src = "https://pagead2.googlesyndication.com/pagead/js/adsbygoogle.js?client={client}";
      document.head.appendChild(s);
    }}
    (window.adsbygoogle = window.adsbygoogle || []).push({{}});
  }}
  function start() {{
    if (!("IntersectionObserver" in window)) return;
    var io = new IntersectionObserver(function (entries) {{
      entries.forEach(function (e) {{ if (e.isIntersecting) {{ io.unobserve(e.target); fill(e.target); }} }});
    }}, {{ rootMargin: "200px 0px" }});
    [].slice.call(document.querySelectorAll(".ad-slot")).forEach(function (el) {{
      /* no ad above the fold: an in-content slot that sits on the first screen (a short page on a tall screen) keeps
         its space and is never asked for */
      if (!el.classList.contains("ad-sidebar") && shown(el) && el.getBoundingClientRect().top + window.scrollY < window.innerHeight) {{
        el.classList.add("ad-skip");
        return;
      }}
      io.observe(el);
    }});
  }}
  /* after the page has loaded and its tool has drawn: until then an explorer is empty and what is under it sits higher */
  sparviPerson(function () {{
    if (document.readyState === "complete") setTimeout(start, 1000);
    else window.addEventListener("load", function () {{ setTimeout(start, 1000); }});
  }});
}})();
</script>"""


def strip(page: str) -> str:
    """The page without anything this step wrote."""
    page = BLOCK.sub("", page).replace(CONSENT_ON, CONSENT_OFF)
    return COPY_BLOCK.sub(lambda m: COPY[int(m[1])][0], page)


def place(page: str, slots: set[str], cfg: dict) -> tuple[str, list[str]]:
    """`page` (already stripped) with the slots it is allowed and has room for, and the loader. Returns the page and
    the names placed, in page order."""
    units = cfg["slots"]
    inserts: list[tuple[int, str, str]] = []           # (offset, name, html)
    scan = _Scan(page) if slots & {"article_in_content", "tool_below", "page_end"} else None
    kg = page.find(KEEP_GOING)
    if "article_in_content" in slots and units.get("article_in_content") and len(scan.sections) >= 3:
        inserts.append((scan.sections[2], "article_in_content", slot("article_in_content", units["article_in_content"])))
    if "above_keep_going" in slots and units.get("article_in_content") and kg >= 0:
        inserts.append((kg, "above_keep_going", slot("above_keep_going", units["article_in_content"], "ad-extra" if inserts else "")))
    if "tool_below" in slots and units.get("tool_below") and scan.explorer_ends:
        last = scan.explorer_ends[-1]
        inserts.append((kg if kg >= last else last, "tool_below", slot("tool_below", units["tool_below"])))
    if "page_end" in slots and units.get("page_in_content") and scan.main_end is not None and scan.chars >= PAGE_MIN_CHARS:
        if "page_mid" in slots and len(scan.heads) >= 3 and scan.chars >= PAGE_MID_CHARS:
            inserts.append((scan.heads[2], "page_mid", slot("page_mid", units["page_in_content"])))
        inserts.append((kg if 0 <= kg < scan.main_end else scan.main_end, "page_end", slot("page_end", units["page_in_content"])))
    if "sidebar" in slots and units.get("sidebar") and "</main>" in page:
        at = page.rindex("</main>") + len("</main>")
        inserts.append((at, "sidebar", f'<div class="ad-rail">{slot("sidebar", units["sidebar"])}</div>'))
    if not inserts or "</body>" not in page:
        return page, []
    inserts.sort(key=lambda x: x[0])
    inserts.append((page.rindex("</body>"), "", loader(cfg["client"])))
    out, prev = [], 0
    for at, _, html in inserts:
        out += [page[prev:at], BEGIN, html, END, "\n"]
        prev = at
    done = "".join(out) + page[prev:]
    if 'gtag("consent", "default"' in done:
        if done.count(CONSENT_OFF) != 1:
            raise SystemExit("ads: a page with ad slots has Google consent defaults this step does not recognize. The block in "
                             "site/_partials/metadata.html was reworded: update CONSENT_OFF in site/build/ads.py, or the ads on "
                             "that page are never personalized.")
        done = done.replace(CONSENT_OFF, CONSENT_ON)
    return done, [name for _, name, _ in inserts if name]


def reword(page: str, rel: str, connected: bool = False) -> str:
    """The About or privacy page's copy with ads on, or while connected for review. Raises if a sentence it must replace
    is not there."""
    for i, (old, new) in enumerate(COPY):
        if COPY_ON[i] != rel:
            continue
        if connected:
            if i not in CONNECT_COPY:
                continue
            new = CONNECT_COPY[i]
        if page.count(old) != 1:
            raise SystemExit(f"ads: {rel}: expected exactly one {old!r} to replace while ads are on or connected; found {page.count(old)}. "
                             "The page was reworded: update COPY in site/build/ads.py so it cannot say the site has no ads.")
        page = page.replace(old, f"<!-- ads-copy {i} -->{new}<!-- /ads-copy -->")
    return page


def ads_txt(client: str) -> str:
    return f"google.com, {client.removeprefix('ca-')}, DIRECT, f08c47fec0942fa0\n"


def run(out: Path, cfg: dict, tools: list[str]) -> dict[str, list[str]]:
    """Bring every page of `out` to the state the switch asks for; returns {page: slots placed}."""
    on = is_on(cfg)
    if cfg.get("enabled") is True and not on:
        print("ads: WARNING: enabled is true but client is empty in _ads.yml: ads stay off")
    connected = state(cfg) == "connected"
    if on or connected:
        check(cfg)
    done: dict[str, list[str]] = {}
    for f in sorted(out.rglob("*.html")):
        rel = f.relative_to(out).as_posix()
        with open(f, encoding="utf-8", newline="") as fh:
            had = fh.read()
        page = strip(had)
        if on:
            slots = allowed(rel, page, tools=tools, exclude_sports=cfg["exclude_sports"])
            if slots:
                page, placed = place(page, slots, cfg)
                if placed:
                    done[rel] = placed
            if rel in COPY_ON:
                page = reword(page, rel)
        elif connected:
            if carries_code(rel, cfg["exclude_sports"], page):
                page = connect(page, cfg["client"])
                if page is not had and BEGIN in page:
                    done[rel] = []
            if rel in COPY_ON:
                page = reword(page, rel, connected=True)
        if page != had:
            with open(f, "w", encoding="utf-8", newline="") as fh:
                fh.write(page)
    txt = out / "ads.txt"
    if on or connected:
        txt.write_text(ads_txt(cfg["client"]), encoding="utf-8", newline="\n")
    elif txt.exists():
        txt.unlink()
    return done


def main() -> int:
    cfg = load_config()
    done = run(OUT, cfg, menu())
    if is_on(cfg):
        n = sum(len(v) for v in done.values())
        print(f"ads: ON: {n} slots on {len(done)} pages; ads.txt written"
              + (f"; no ads on {', '.join(cfg['exclude_sports'])} pages" if cfg["exclude_sports"] else ""))
    elif state(cfg) == "connected":
        print(f"ads: CONNECTED for review, no ad: the account's code on {len(done)} pages; ads.txt written"
              + (f"; none on {', '.join(cfg['exclude_sports'])} pages" if cfg["exclude_sports"] else ""))
    else:
        print("ads: off (site/_ads.yml): no slots, no script, no ads.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
