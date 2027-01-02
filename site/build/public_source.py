"""What a browser is sent carries no working notes and no owner's name (ANON-3). Quarto post-render step, after perf.py
and before assets_version.py (which names the site's scripts by their content). Standard library only.

A page's source is as public as its text. Until Dec 17 2026 comments in the page head, on the home page and on the
portal board named the owner and described how the site is run, and one model's note printed the owner's first name.

Two parts. It removes the site's own comments from every page, and from the site's own scripts and stylesheet: HTML
comments, whole-line comments in scripts, CSS comments. Short markers (<!-- ads -->) stay, because later steps and tests
find blocks by them; third-party files are not touched, because their comments carry licenses. Then it searches
everything to be published, the data files included, and fails the build, and so the deploy, on what must never be
there. The message names the file and the rule, not the text: the build log is public too.

Deterministic, and running it twice changes nothing.
"""
from __future__ import annotations

import os
import re
import sys
from collections import Counter
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", SITE.parent / "docs"))
OWN_JS = ("player.js", "portal-index.js", "program-find.js", "sort-table.js", "sparvi.js")
OWN_CSS = ("sparvi.css",)
TEXT = {".html", ".json", ".js", ".css", ".txt", ".xml", ".csv", ".svg", ".webmanifest"}

MONTHS = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
FORBIDDEN = {
    "the owner's name or profile": re.compile(r"matt-hardman15|Matt(?:hew)? Hardman|linkedin\.com/in/matthew-hardman", re.I),
    # A first name with no surname after it: "Matt's decision", "Matt, Dec 9", "Matt Dec 7". Players have a surname.
    "the owner's first name": re.compile(rf"\bMatt\b(?!\s+(?!(?:{MONTHS})[a-z]*\.? \d)[A-Z])"),
    "a note to self": re.compile(r"\b(?:TODO|FIXME)\b"),
    "a planning document or decision": re.compile(r"\b(?:BACKLOG\.md|PLAN-[a-z][\w-]*|(?:decision D|gate G)\d)\b"),
    "a path on somebody's machine": re.compile(r"[A-Za-z]:\\{1,2}Users\\|/home/runner/|PycharmProjects"),
}

# What a text must contain for its rule to be worth running: a plain search is many times faster than a pattern, and
# the site is thousands of pages and some large data files.
NEEDLES = {
    "the owner's name or profile": ("ardman",),
    "the owner's first name": ("Matt",),
    "a note to self": ("TODO", "FIXME"),
    "a planning document or decision": ("BACKLOG.md", "PLAN-", "decision D", "gate G"),
    "a path on somebody's machine": ("Users\\", "/home/runner/", "PycharmProjects"),
}

MARKER = re.compile(r"<!-- /?[a-z][a-z0-9 -]{0,30} -->|<!--/?email_off-->")
# REV-23: the host's edge rewrites an email address into a script-filled placeholder, so a reader that runs no script
# (a crawler, a reviewer's tool) finds no way to write to the site. Its documented switch is this pair of comments.
MAILTO = re.compile(r'(?<!<!--email_off-->)(<a\b[^>]*href="mailto:[^"]+"[^>]*>.*?</a>)', re.S)
EMAIL_OFF = "<!--email_off-->{}<!--/email_off-->"
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
SCRIPT = re.compile(r"(<script\b([^>]*)>)(.*?)(</script>)", re.S | re.I)
JS_LINE = re.compile(r"^[ \t]*//[^\n]*\n", re.M)
JS_BLOCK = re.compile(r"^[ \t]*/\*.*?\*/[ \t]*\n", re.S | re.M)
CSS_COMMENT = re.compile(r"/\*.*?\*/", re.S)


def strip_js(code: str) -> str:
    """Without its whole-line comments. One that follows code on its line stays: telling it from a string needs a parser."""
    return JS_LINE.sub("", JS_BLOCK.sub("", code))


def strip_html(page: str) -> str:
    """The page without the site's comments. A script's text is never searched for HTML comments, nor data for script ones."""
    def outside(text: str) -> str:
        return HTML_COMMENT.sub(lambda m: m.group(0) if MARKER.fullmatch(m.group(0)) else "", text)

    held: list[str] = []                                # the scripts, put back once the comments around them are gone

    def hold(m: re.Match) -> str:
        data = re.search(r"""type=["']application/""", m.group(2))
        held.append(m.group(1) + (m.group(3) if data else strip_js(m.group(3))) + m.group(4))
        return f"\x00{len(held) - 1}\x00"

    bare = outside(SCRIPT.sub(hold, page))
    bare = MAILTO.sub(lambda m: EMAIL_OFF.format(m.group(1)), bare)
    return re.sub(r"\x00(\d+)\x00", lambda m: held[int(m.group(1))], bare)


def rules_broken(text: str) -> list[str]:
    return [rule for rule, pattern in FORBIDDEN.items() if any(x in text for x in NEEDLES[rule]) and pattern.search(text)]


def stripper(rel: Path):
    """How a published file loses its comments, or None for one that keeps its text."""
    if rel.suffix == ".html":
        return strip_html
    if rel.parts[:2] == ("assets", "js") and rel.name in OWN_JS:
        return strip_js
    if rel.parts[:2] == ("assets", "css") and rel.name in OWN_CSS:
        return lambda t: CSS_COMMENT.sub("", t)
    return None


def published(out: Path):
    for f in sorted(out.rglob("*")):
        rel = f.relative_to(out)
        if f.suffix in TEXT and "site_libs" not in rel.parts and f.is_file():
            yield f, rel


def findings(out: Path) -> dict[str, list[str]]:
    """rule -> the published files that break it."""
    bad: dict[str, list[str]] = {}
    for f, rel in published(out):
        for rule in rules_broken(f.read_text(encoding="utf-8", errors="replace")):
            bad.setdefault(rule, []).append(rel.as_posix())
    return bad


def main() -> int:
    if os.environ.get("QUARTO_PROJECT_RENDER_ALL") not in (None, "1") or not (OUT / "assets").exists():
        return 0                                        # quarto preview / single-file renders
    n: Counter = Counter()
    bad: dict[str, list[str]] = {}
    for f, rel in published(OUT):
        text = f.read_text(encoding="utf-8", errors="replace")
        if strip := stripper(rel):
            old, text = text, strip(text)
            if text != old:
                f.write_text(text, encoding="utf-8", newline="\n")
                n["files"] += 1
                n["bytes"] += len(old) - len(text)
        for rule in rules_broken(text):
            bad.setdefault(rule, []).append(rel.as_posix())
    print(f"public_source: comments removed from {n['files']:,} files ({n['bytes'] / 1e6:.1f} million characters)")
    for rule, files in bad.items():
        print(f"public_source: {rule} in {len(files):,} published files, e.g. {', '.join(files[:5])}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
