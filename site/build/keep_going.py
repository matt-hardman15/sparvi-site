"""A "Keep going" block of 3 to 5 links at the end of every article, tool page and team page (TRAFFIC-4). Quarto
post-render step, after mentions.py (it reads the entity links and "Mentioned in" lists that step wrote) and before
seo.py and linkcheck.py. Standard library only.

Every link comes from what the build already has: the Tools menu in _quarto.yml, the links in a page's own <main>,
each article's date, and each team page's "Mentioned in" list. A link's text is the target page's own <h1>, after a
fixed kind label (Tool, Article, Team, Teams). No numbers, no prose, no images, no tracking parameters.

Pages are the four sport folders only (baseball, nfl, cfb, cbb). Player pages, hubs, indexes and everything outside
the sport folders get no block.

Article (`<sport>/<slug>/index.html` with a dcterms.date, the rule mentions.py uses):
  1. the tool it used: the first link in its <main> to a Tools-menu page; without one, the sport's first tool in the menu;
  2. the team pages it links to, in the order they appear, at most MAX_TEAMS;
  3. the newest other article in the sport;
  then, only to reach MIN: older articles in the sport, then the sport's other tools in menu order.
Tool page (a page in the Tools menu; one that is also an article, the farm-system scores, follows the article rule):
  1. two related tools: the sport's other tools, nearest in the menu first (the later one on a tie); a sport with fewer
     than two others is filled with the same kind of tool from another sport, nearest sport in the menu first (the
     later one on a tie). A tool's kind is "matchup" for a matchup.html and "ratings" for its sport's first tool;
  2. the newest article in the sport;
  then, only to reach MIN: older articles in the sport.
Team page (`nfl|cfb|cbb/teams/<slug>/`, `baseball/teams/<level>/<id>/`):
  1. the sport's ratings tool (its first tool in the menu);
  2. the sport's matchup tool with the team preselected (MATCHUP_PARAM: `?a=`); a sport without one (baseball) gets its
     second tool;
  3. the newest article in the sport that the page's "Mentioned in" list does not already show;
  then, only to reach MIN: the sport's other tools, then the sport's team index.
  The articles that mention a team stay in "Mentioned in", which mentions.py writes just above this block: the block
  never repeats one of them.

Never a link to the page itself, to a page that is missing from the output, or to a noindex page; no page twice in a
block. Run twice, it writes the same bytes: a page already carrying the block is rewritten from its own markers.
"""
from __future__ import annotations

import html
import os
import posixpath
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import indexable  # noqa: E402

SITE = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", SITE.parent / "docs"))
if not OUT.is_absolute():
    OUT = SITE / OUT
SPORTS = ("baseball", "nfl", "cfb", "cbb")
MIN, MAX, MAX_TEAMS = 3, 5, 3
BEGIN, END = "<!-- keep-going -->", "<!-- /keep-going -->"
BLOCK = re.compile(re.escape(BEGIN) + ".*?" + re.escape(END) + r"\n?", re.S)
TEAM = re.compile(r"^(?:baseball/teams/(?:aaa|mlb)/[a-z0-9-]+|(?:nfl|cfb|cbb)/teams/[a-z0-9-]+)/index\.html$")
HREF = re.compile(r'<a\b[^>]*?\shref="([^"]*)"', re.S)
MENTIONED = re.compile(r'<section class="mentioned-in">.*?</section>', re.S)
# The matchup tools read the first team from `?a=` (S.urlState in each sport's tools/matchup.qmd): the NFL's by team
# code (the team page's slug in capitals), the college tools by the team page's slug. Baseball has no matchup tool.
MATCHUP_PARAM = {"nfl": str.upper, "cfb": str, "cbb": str}

Link = tuple[str, str, str]          # (kind label, target as an output path, query string or "")


def menu() -> list[str]:
    """The Tools menu's pages as output paths, in menu order."""
    return [p for p in indexable.tool_pages() if p not in indexable.EXTRA_PAGES]


class Site:
    def __init__(self, out: Path, tools: list[str]):
        self.out = out
        self.tools = [t for t in tools if t.split("/")[0] in SPORTS]
        self._html: dict[str, str | None] = {}
        self.articles: dict[str, list[tuple[str, str, str]]] = {s: [] for s in SPORTS}     # sport -> (date, title, rel), newest first
        for s in SPORTS:
            for page in sorted(out.glob(f"{s}/*/index.html")):
                rel = page.relative_to(out).as_posix()
                d = re.search(r'<meta name="dcterms.date" content="([^"]*)"', self.html(rel))
                if d and self.title(rel):
                    self.articles[s].append((d[1], self.title(rel), rel))
            self.articles[s].sort(reverse=True)

    def html(self, rel: str) -> str | None:
        """The page without any block this step wrote before, or None when there is no such page."""
        if rel not in self._html:
            f = self.out / rel
            self._html[rel] = BLOCK.sub("", f.read_text(encoding="utf-8")) if f.is_file() else None
        return self._html[rel]

    def title(self, rel: str) -> str:
        m = re.search(r"<h1\b[^>]*>(.*?)</h1>", self.html(rel) or "", re.S)
        return html.unescape(re.sub(r"<[^>]+>", "", m[1])).strip() if m else ""

    def linkable(self, rel: str) -> bool:
        h = self.html(rel)
        return bool(h) and 'name="robots" content="noindex' not in h and bool(self.title(rel))

    def main_links(self, rel: str, h: str | None = None) -> list[str]:
        """The internal pages a page's <main> links to, as output paths, in order."""
        h = self.html(rel) if h is None else h
        if "<main" not in h or "</main>" not in h:
            return []
        out = []
        for ref in HREF.findall(h[h.index("<main"):h.index("</main>")]):
            u = urlsplit(html.unescape(ref))
            if u.scheme or u.netloc or not u.path:
                continue
            p = u.path.lstrip("/") if u.path.startswith("/") else posixpath.join(posixpath.dirname(rel), u.path)
            p = posixpath.normpath(p) + ("/" if u.path.endswith("/") else "")
            out.append(p + "index.html" if p.endswith("/") else p)
        return out

    def sport_tools(self, sport: str) -> list[str]:
        return [t for t in self.tools if t.split("/")[0] == sport]

    def kind(self, tool: str) -> str | None:
        own = self.sport_tools(tool.split("/")[0])
        return "matchup" if tool.endswith("/matchup.html") else "ratings" if own and own[0] == tool else None

    # ---- the three rules ----
    def article(self, rel: str) -> list[Link]:
        sport = rel.split("/")[0]
        links = self.main_links(rel)
        tools = self.sport_tools(sport)
        used = next((p for p in links if p in self.tools and p != rel), None) or next((t for t in tools if t != rel), None)
        teams = list(dict.fromkeys(p for p in links if TEAM.match(p) and self.linkable(p)))[:MAX_TEAMS]
        others = [a for _, _, a in self.articles[sport] if a != rel]
        first = ([("Tool", used, "")] if used else []) + [("Team", t, "") for t in teams] + [("Article", a, "") for a in others[:1]]
        fill = [("Article", a, "") for a in others[1:]] + [("Tool", t, "") for t in tools]
        return self.pick(rel, first, fill)

    def related_tools(self, rel: str) -> list[str]:
        sport = rel.split("/")[0]
        own = self.sport_tools(sport)
        i = own.index(rel)
        out = [t for _, _, t in sorted((abs(j - i), -j, t) for j, t in enumerate(own) if j != i)]
        if len(out) < 2 and self.kind(rel):
            s = SPORTS.index(sport)
            for _, _, other in sorted((abs(j - s), -j, o) for j, o in enumerate(SPORTS) if j != s):
                out += [t for t in self.sport_tools(other) if self.kind(t) == self.kind(rel)]
        return out

    def tool(self, rel: str) -> list[Link]:
        arts = [a for _, _, a in self.articles[rel.split("/")[0]]]
        related = [t for t in self.related_tools(rel) if self.linkable(t)]
        first = [("Tool", t, "") for t in related[:2]] + [("Article", a, "") for a in arts[:1]]
        return self.pick(rel, first, [("Article", a, "") for a in arts[1:]])

    def team(self, rel: str) -> list[Link]:
        sport = rel.split("/")[0]
        tools = self.sport_tools(sport)
        matchup = next((t for t in tools if self.kind(t) == "matchup"), None)
        first: list[Link] = [("Tool", t, "") for t in tools[:1]]
        if matchup and sport in MATCHUP_PARAM:
            first.append(("Tool", matchup, "?a=" + MATCHUP_PARAM[sport](rel.split("/")[-2])))
        else:
            first += [("Tool", t, "") for t in tools[1:2]]
        m = MENTIONED.search(self.html(rel))
        shown = set(self.main_links(rel, "<main>" + m[0] + "</main>")) if m else set()
        first += [("Article", a, "") for _, _, a in self.articles[sport] if a not in shown][:1]
        index = posixpath.dirname(posixpath.dirname(rel)) + "/index.html"
        return self.pick(rel, first, [("Tool", t, "") for t in tools] + [("Teams", index, "")])

    def pick(self, rel: str, first: list[Link], fill: list[Link]) -> list[Link]:
        """`first` (the rule's own links), then `fill` only while there are fewer than MIN; at most MAX."""
        out, seen = [], {rel}
        for group, cap in ((first, MAX), (fill, MIN)):
            for kind, target, query in group:
                if len(out) >= cap:
                    break
                if target not in seen and self.linkable(target):
                    seen.add(target)
                    out.append((kind, target, query))
        return out

    def links(self, rel: str) -> list[Link] | None:
        """The block's links for a page, or None for a page that gets no block."""
        parts = rel.split("/")
        if parts[0] not in SPORTS:
            return None
        if any(rel == a for _, _, a in self.articles[parts[0]]):
            return self.article(rel)
        if rel in self.tools:
            return self.tool(rel)
        if TEAM.match(rel):
            return self.team(rel)
        return None

    def block(self, links: list[Link]) -> str:
        li = "".join(f'<li><span class="kind">{kind}</span> <a href="/{target[:-len("index.html")] if target.endswith("/index.html") else target}'
                     f'{html.escape(query)}">{html.escape(self.title(target))}</a></li>' for kind, target, query in links)
        return f'{BEGIN}<nav class="keep-going" aria-label="Keep going"><h2>Keep going</h2><ul>{li}</ul></nav>{END}'


def run(out: Path, tools: list[str]) -> dict[str, list[Link]]:
    """Write the block on every page that gets one; returns {page: its links}. Raises on a page that cannot reach MIN."""
    site = Site(out, tools)
    done: dict[str, list[Link]] = {}
    pages = sorted(p.relative_to(out).as_posix() for s in SPORTS for p in (out / s).rglob("*.html"))
    for rel in pages:
        links = site.links(rel)
        if links is None:
            continue
        if not MIN <= len(links) <= MAX or "</main>" not in site.html(rel):
            raise SystemExit(f"keep_going: {rel}: {len(links)} links (needs {MIN} to {MAX} and a <main>)")
        done[rel] = links
    for rel, links in done.items():                # written after every block is chosen: no page is read half-written
        h = site.html(rel)
        at = h.rindex("</main>")
        (out / rel).write_text(h[:at] + site.block(links) + "\n" + h[at:], encoding="utf-8", newline="\n")
    return done


def main() -> int:
    if os.environ.get("QUARTO_PROJECT_RENDER_ALL") not in (None, "1"):
        return 0
    done = run(OUT, menu())
    n = {k: sum(1 for links in done.values() if len(links) == k) for k in range(MIN, MAX + 1)}
    print(f"keep_going: {len(done)} articles, tool pages and team pages end with a Keep going block "
          f"({', '.join(f'{v} with {k} links' for k, v in n.items() if v)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
