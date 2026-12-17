"""The site names no owner and links to no source repository (Matt, Dec 10 2026). Checked on everything that writes a
page: the Quarto sources, the partials, the post-render builders and the site's scripts, and on the rendered site when
there is one. Comments count: a page's source is public, and until Dec 17 2026 every page carried the owner's first name
in one. A player who shares a name is data, not the owner, so the first name is searched for only where no surname
follows it ("Matt's decision", "Matt, Dec 9", "Matt Dec 7"), and only in files a browser is sent."""
import re
import sys

import pytest

from sparvi.config import ROOT

SITE = ROOT / "site"
DOCS = ROOT / "docs"
FORBIDDEN = re.compile(r"github\.com/matt-hardman15|matt-hardman15\.github\.io|Matt Hardman|Matthew Hardman|"
                       r"linkedin\.com/in/matthew-hardman", re.I)
sys.path.insert(0, str(SITE / "build"))
import public_source  # noqa: E402

FIRST_NAME = public_source.FORBIDDEN["the owner's first name"]
SOURCES = ("*.qmd", "*.md", "*.html", "*.yml", "*.py", "*.js", "*.css", "*.txt")


def hits(paths, *patterns) -> list[str]:
    out = []
    for p in paths:
        for n, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if any(p_.search(line) for p_ in patterns or (FORBIDDEN,)):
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


def test_no_owner_first_name_in_what_a_browser_is_sent():
    """The builders' own docstrings and comments (.py) never leave the repository, so they are not read here."""
    bad = hits((p for p in source_files() if p.suffix != ".py"), FIRST_NAME)
    assert not bad, f"the owner's first name, comments included: {bad[:20]}"


def test_no_owner_first_name_in_the_model_text_pages_print():
    """A card's `experimental` reason and `covers` line go into pages and the board's files as written."""
    from sparvi import registry
    text = {**registry.site_numbers(), **{r["model"]: str(r["experimental"]) for r in registry.site_registry()}}
    bad = [k for k, v in text.items() if FIRST_NAME.search(v) or FORBIDDEN.search(v)]
    assert not bad, f"model text with the owner's name: {bad}"


def test_the_check_finds_what_it_looks_for():
    for text in ("(REV-3, Matt's decision D4)", "once Matt sets one up", "(BOARD-VOR, Matt Dec 7 2026)", "(Matt, Dec 9 2026)"):
        assert FIRST_NAME.search(text), text
    for text in ("Matt Vierling (.262 wOBA)", "Matt O'Neill", "Matt Mayock", "Matthew Boyd", "matt-vezza"):
        assert not FIRST_NAME.search(text), text
    assert FORBIDDEN.search("[code](https://github.com/matt-hardman15/sparvi-site/tree/main/cfb)")
    assert FORBIDDEN.search("run by Matt Hardman")
    assert not FORBIDDEN.search("Tyler Hardman, 1B") and not FORBIDDEN.search("[nflverse](https://github.com/nflverse)")


def test_no_owner_name_or_repository_link_on_the_rendered_site():
    if not (DOCS / "index.html").exists():
        pytest.skip("no rendered site in docs/")
    bad = hits((p for p in DOCS.rglob("*") if p.suffix in {".html", ".xml", ".txt", ".json"} and p.is_file()
               and "data" not in p.relative_to(DOCS).parts[:1]), FORBIDDEN, FIRST_NAME)
    assert not bad, f"rendered pages with the owner's name or a repository link: {bad[:20]}"
