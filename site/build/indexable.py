"""What a crawler that runs no JavaScript sees on the tool pages (TRAFFIC-2). Standard library only.

    python site/build/indexable.py [docs dir]      # a markdown table, one row per tool-menu page (plans/AUDIT-indexable.md)

`measure(html)` reads a rendered page's <main> as text, the way it stands before any script runs: scripts, styles,
navigation, form controls and "Loading…" placeholders are not content. It reports the words left, whether an as-of date
is among them, the rows of real HTML tables, and the hosts a script fills later (empty elements with an id, or ones
that hold only a loading placeholder). tests/test_site.py holds every tool-menu page to MIN_WORDS and an as-of date.
"""
from __future__ import annotations

import re
import sys
from html.parser import HTMLParser
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
MIN_WORDS = 80
EXTRA_PAGES = ["cbb/teams/index.html"]                 # not in the tool menu, but read like one
SKIP = {"script", "style", "nav", "select", "option", "button", "label", "template", "noscript", "svg"}
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DATE = re.compile(rf"\b(?:{MONTHS})\s+\d{{1,2}},\s+20\d\d\b|\b20\d\d-\d\d-\d\d\b")
WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’%+.,–-]*")


class _Main(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.depth_main = 0          # > 0 inside <main>
        self.stack: list[tuple[str, bool, str | None, int]] = []      # (tag, skipped, host id, text pieces when opened)
        self.text: list[str] = []
        self.rows = 0
        self.tables = 0
        self.hosts: list[str] = []

    def _skipping(self) -> bool:
        return any(s for _, s, _, _ in self.stack)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "main":
            self.depth_main += 1
        if not self.depth_main or tag in VOID:
            return
        cls = (a.get("class") or "").split()
        skip = tag in SKIP or "loading" in cls or "controls" in cls or a.get("hidden") is not None
        self.stack.append((tag, skip, a.get("id") if tag in ("div", "p", "span", "section", "tbody", "table") else None, len(self.text)))
        if not self._skipping():
            self.tables += tag == "table"
            self.rows += tag == "tr"

    def handle_endtag(self, tag):
        if not self.depth_main or tag in VOID:
            return
        while self.stack:
            t, _, host, start = self.stack.pop()
            if t == tag:
                if host and not self._skipping() and not "".join(self.text[start:]).strip():
                    self.hosts.append(host)
                break
        if tag == "main":
            self.depth_main -= 1

    def handle_data(self, data):
        if self.depth_main and not self._skipping():
            self.text.append(data)


def measure(html: str) -> dict:
    """{'words', 'date' (the first as-of date in the static text, or None), 'tables', 'rows', 'hosts'} for one page."""
    p = _Main()
    p.feed(html)
    text = re.sub(r"\s+", " ", " ".join(p.text)).strip()
    d = DATE.search(text)
    return {"words": len(WORD.findall(text)), "date": d.group(0) if d else None, "tables": p.tables, "rows": p.rows,
            "hosts": p.hosts, "text": text}


# Tools that are not in the navbar's menu: the portal's four are reached from its one page, /cfb/players/ (PORTAL-HOME,
# Dec 9 2026). They are still tools to everything that asks (static content, keep-going, ad slots), in the place the
# menu had them: after the page named here.
OFF_MENU = {"cfb/tools/matchup.html": ["cfb/tools/portal-board.html", "cfb/tools/portal-compare.html", "cfb/tools/portal-defense.html",
                                       "cfb/tools/portal-compare-defense.html"]}


def tool_pages() -> list[str]:
    """The tool menu's pages as output paths (from _quarto.yml: every href under the navbar's Tools menu), each followed
    by the tools OFF_MENU puts after it, plus EXTRA_PAGES."""
    lines = (SITE / "_quarto.yml").read_text(encoding="utf-8").split("\n")
    start = next(i for i, ln in enumerate(lines) if ln.strip() == "- text: Tools")
    indent = len(lines[start]) - len(lines[start].lstrip())
    out = []
    for ln in lines[start + 1:]:
        if ln.strip() and len(ln) - len(ln.lstrip()) <= indent:
            break
        m = re.search(r"href:\s*([\w/.-]+\.qmd)", ln)
        if m:
            out.append(m.group(1)[:-4] + ".html")
            out += OFF_MENU.get(out[-1], [])
    missing = [a for a in OFF_MENU if a not in out]
    if missing:
        raise SystemExit(f"indexable.tool_pages: OFF_MENU follows a page the Tools menu no longer has: {missing}")
    return list(dict.fromkeys(out + EXTRA_PAGES))


def main() -> None:
    docs = Path(sys.argv[1]) if len(sys.argv) > 1 else SITE.parent / "docs"
    print("| Page | Words of static content | As-of date | Static table rows | Filled only by JavaScript |")
    print("|---|---|---|---|---|")
    for rel in tool_pages():
        m = measure((docs / rel).read_text(encoding="utf-8"))
        url = "/" + rel.replace("index.html", "")
        print(f"| `{url}` | {m['words']} | {m['date'] or 'none'} | {m['rows']} | {', '.join('#' + h for h in m['hosts']) or 'nothing'} |")


if __name__ == "__main__":
    main()
