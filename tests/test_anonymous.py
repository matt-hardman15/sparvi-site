"""The site names no owner and links to no source repository (Matt, Dec 10 2026). Checked on everything that writes a
page: the Quarto sources, the partials, the post-render builders and the site's scripts, and on the rendered site when
there is one. A player who shares a surname is data, not the owner, so only the owner's full name and profile are
searched for."""
import re

import pytest

from sparvi.config import ROOT

SITE = ROOT / "site"
DOCS = ROOT / "docs"
FORBIDDEN = re.compile(r"github\.com/matt-hardman15|matt-hardman15\.github\.io|Matt Hardman|Matthew Hardman|"
                       r"linkedin\.com/in/matthew-hardman", re.I)
SOURCES = ("*.qmd", "*.md", "*.html", "*.yml", "*.py", "*.js", "*.css", "*.txt")


def hits(paths) -> list[str]:
    out = []
    for p in paths:
        for n, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if FORBIDDEN.search(line):
                out.append(f"{p.relative_to(ROOT).as_posix()}:{n}")
    return out


def source_files():
    for pattern in SOURCES:
        for p in SITE.rglob(pattern):
            rel = p.relative_to(SITE).parts
            if rel[0] in {".quarto", "data", "_freeze"} or "site_libs" in rel:
                continue
            yield p


def test_no_owner_name_or_repository_link_in_the_site_source():
    bad = hits(source_files())
    assert not bad, f"the owner's name or a link to the source repository: {bad[:20]}"


def test_the_check_finds_what_it_looks_for():
    assert FORBIDDEN.search("[code](https://github.com/matt-hardman15/sparvi-site/tree/main/cfb)")
    assert FORBIDDEN.search("run by Matt Hardman")
    assert not FORBIDDEN.search("Tyler Hardman, 1B") and not FORBIDDEN.search("[nflverse](https://github.com/nflverse)")


def test_no_owner_name_or_repository_link_on_the_rendered_site():
    if not (DOCS / "index.html").exists():
        pytest.skip("no rendered site in docs/")
    bad = hits(p for p in DOCS.rglob("*") if p.suffix in {".html", ".xml", ".txt", ".json"} and p.is_file()
               and "data" not in p.relative_to(DOCS).parts[:1])
    assert not bad, f"rendered pages with the owner's name or a repository link: {bad[:20]}"
