"""How much each group of indexed, generated pages says, and how much of it every page of the group says (REV-19).

    python site/build/page_groups.py [docs dir]      # a markdown table, one row per group

AdSense refused the site on Dec 20 2026 for low-value content. Most of its indexed pages were then written from
templates, and nothing measured whether a group of them read as one page many times over. This does, on the rendered
site, for every group of pages a sitemap lists:

- a group is the pages that share their first two path segments (`cfb/players/<x>/`, `cbb/teams/<x>/`), when there are
  MIN_GROUP of them or more;
- a page's text is what stands in its <main> before any script runs (tables included; scripts, styles, navigation, form
  controls and loading placeholders are not text), cut into sentences;
- `identical` is the share of the group's words that are in a sentence found, word for word, on half its pages or more.
  A sentence that carries a page's own number or name is that page's own, which is the point: digits are not masked.

LIMITS holds each group to a floor on its shortest page and on its median page, and a ceiling on `identical`.
tests/test_site.py fails on a group over its limits, and on a group that has none: a new page group is given limits
here, from its own measured values, before a sitemap lists it. The limits are calibrated to the pages as measured (the
date is beside each); loosen one only with the measurement that calls for it in the comment.
"""
from __future__ import annotations

import re
import statistics
import sys
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
BASE = "https://sparvi.io/"
MIN_GROUP = 20
SKIP = {"script", "style", "nav", "select", "option", "button", "label", "template", "noscript", "svg"}
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
BLOCK = {"p", "li", "h1", "h2", "h3", "h4", "tr", "div", "section", "summary", "details", "caption", "ul", "ol", "table", "form"}
WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’%+.,–-]*")

# group: (fewest words on any page, fewest on the median page, largest identical share). Measured on the live site on
# Dec 21 2026, after REV-18; each limit leaves room for a season's ordinary movement, not for a new block of shared text.
# Measured that day (shortest page, median page, identical): baseball/teams 316, 552, 13%; cbb/conferences 777, 830, 51%;
# cbb/teams 857, 934, 26%; cfb/players 308, 1,041, 7%; cfb/portal 1,109, 1,201, 42%; cfb/teams 650, 767, 44%; nfl/teams
# 457, 471, 42%. The floors are well under those because a season's first weeks have few games to list.
LIMITS: dict[str, tuple[int, int, float]] = {
    "baseball/teams": (200, 350, 0.25),
    "cbb/conferences": (500, 550, 0.60),
    "cbb/teams": (300, 450, 0.40),
    "cfb/players": (200, 500, 0.20),
    "cfb/portal": (600, 700, 0.50),
    "cfb/teams": (350, 450, 0.55),
    "nfl/teams": (200, 250, 0.55),
}


class _Main(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.in_main = 0
        self.stack: list[tuple[str, bool]] = []
        self.out: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "main":
            self.in_main += 1
        if not self.in_main or tag in VOID:
            return
        a = dict(attrs)
        cls = (a.get("class") or "").split()
        self.stack.append((tag, tag in SKIP or "loading" in cls or "controls" in cls or a.get("hidden") is not None))
        if tag in BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if not self.in_main or tag in VOID:
            return
        while self.stack:
            t, _ = self.stack.pop()
            if t == tag:
                break
        if tag in BLOCK:
            self.out.append("\n")
        elif tag in ("td", "th"):
            self.out.append(" ")                    # cells of a row are words apart
        if tag == "main":
            self.in_main -= 1

    def handle_data(self, data):
        if self.in_main and not any(s for _, s in self.stack):
            self.out.append(data)


def sentences(html: str) -> list[str]:
    """The page's static text as sentences (a table row, a heading and a list item each end one)."""
    p = _Main()
    p.feed(html)
    out = []
    for block in "".join(p.out).split("\n"):
        for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", block).strip()):
            if WORD.search(s):
                out.append(s)
    return out


def words(s: str) -> int:
    return len(WORD.findall(s))


def measure(pages: list[list[str]]) -> dict:
    """{'pages', 'min_words', 'median_words', 'identical'} for one group, from each page's sentences."""
    seen = Counter()
    for ss in pages:
        seen.update(set(ss))
    counts = [sum(words(s) for s in ss) for ss in pages]
    shared = sum(words(s) for ss in pages for s in ss if 2 * seen[s] >= len(pages))
    return {"pages": len(pages), "min_words": min(counts), "median_words": int(statistics.median(counts)),
            "identical": shared / max(1, sum(counts))}


def group_of(loc: str) -> str | None:
    """`cfb/players` for https://sparvi.io/cfb/players/a-b-1/; None for a page that is not one of a set (two segments or fewer)."""
    parts = [x for x in loc.removeprefix(BASE).split("/") if x]
    return "/".join(parts[:2]) if len(parts) >= 3 else None


def groups(docs: Path) -> dict[str, list[Path]]:
    """{group: its pages' files} for every group of MIN_GROUP pages or more that the sitemaps list."""
    out: dict[str, list[Path]] = {}
    for sm in sorted(docs.glob("sitemap*.xml")):
        if sm.name == "sitemap-index.xml":
            continue
        for loc in re.findall(r"<loc>(.*?)</loc>", sm.read_text(encoding="utf-8")):
            g = group_of(loc)
            if g:
                rel = loc.removeprefix(BASE)
                out.setdefault(g, []).append(docs / (rel + "index.html" if rel.endswith("/") else rel))
    return {g: sorted(set(fs)) for g, fs in sorted(out.items()) if len(set(fs)) >= MIN_GROUP}


def measured(docs: Path) -> dict[str, dict]:
    return {g: measure([sentences(f.read_text(encoding="utf-8")) for f in fs]) for g, fs in groups(docs).items()}


def problems(results: dict[str, dict]) -> list[str]:
    """What is over a limit, and every group without limits."""
    out = []
    for g, m in results.items():
        if g not in LIMITS:
            out.append(f"{g}: {m['pages']} indexed pages and no limits in site/build/page_groups.py LIMITS (measured: shortest page "
                       f"{m['min_words']} words, median {m['median_words']}, identical {m['identical']:.0%})")
            continue
        lo, mid, share = LIMITS[g]
        if m["min_words"] < lo:
            out.append(f"{g}: a page has {m['min_words']} words of static text (floor {lo})")
        if m["median_words"] < mid:
            out.append(f"{g}: the median page has {m['median_words']} words of static text (floor {mid})")
        if m["identical"] > share:
            out.append(f"{g}: {m['identical']:.0%} of its words are in sentences half its pages share (ceiling {share:.0%})")
    return out


def main() -> None:
    docs = Path(sys.argv[1]) if len(sys.argv) > 1 else SITE.parent / "docs"
    print("| Group | Pages | Shortest page (words) | Median page (words) | Identical on half the pages or more |")
    print("|---|---|---|---|---|")
    results = measured(docs)
    for g, m in results.items():
        print(f"| `/{g}/*` | {m['pages']:,} | {m['min_words']:,} | {m['median_words']:,} | {m['identical']:.0%} |")
    for p in problems(results):
        print(p, file=sys.stderr)


if __name__ == "__main__":
    main()
