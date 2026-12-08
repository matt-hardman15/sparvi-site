"""Internal links use the page's canonical address (GROWTH-1). Quarto post-render step, before seo.py. Standard library only.

Quarto writes links to a folder's page as `.../index.html` (the navbar's on every page, and any link written in a
.qmd), and fixes them in the browser with a script. A crawler, or anything else that reads the HTML without running
that script, follows `/cbb/index.html`, so each such page was visited at two addresses: its canonical one and the
`index.html` one. This step rewrites those links in the HTML itself, `x/index.html` to `x/`, keeping any query or fragment.

Only links to this site are touched: relative ones and ones starting with the site's own address. A link to another
site's `index.html` is left alone. Running it twice changes nothing.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", SITE.parent / "docs"))
if not OUT.is_absolute():
    OUT = SITE / OUT
BASE = "https://sparvi.io/"
A_HREF = re.compile(r'(<a\b[^>]*?\shref=")([^"]*)(")')
INDEX = re.compile(r"^(?P<dir>(?:[^?#]*/)?)index\.html(?P<rest>(?:[?#].*)?)$")
ELSEWHERE = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|//)", re.I)


def clean(href: str) -> str:
    """`x/index.html` -> `x/` for a link to this site; anything else unchanged."""
    if ELSEWHERE.match(href) and not href.startswith(BASE):
        return href
    m = INDEX.match(href)
    if not m:
        return href
    return (m["dir"] or "./") + m["rest"]


def clean_page(h: str) -> tuple[str, int]:
    n = 0

    def sub(m: re.Match) -> str:
        nonlocal n
        new = clean(m[2])
        n += new != m[2]
        return m[1] + new + m[3]

    return A_HREF.sub(sub, h), n


def remaining(out: Path = OUT) -> list[str]:
    """Rendered pages that still link to an `index.html` on this site (the test's check)."""
    bad = []
    for f in sorted(out.rglob("*.html")):
        for m in A_HREF.finditer(f.read_text(encoding="utf-8")):
            if clean(m[2]) != m[2]:
                bad.append(f"{f.relative_to(out).as_posix()}: {m[2]}")
                break
    return bad


def main() -> int:
    if os.environ.get("QUARTO_PROJECT_RENDER_ALL") not in (None, "1"):
        return 0
    n_pages = n_links = 0
    for f in sorted(OUT.rglob("*.html")):
        h = f.read_text(encoding="utf-8")
        h2, n = clean_page(h)
        if n:
            f.write_text(h2, encoding="utf-8", newline="\n")
            n_pages += 1
            n_links += n
    print(f"clean_links: {n_links:,} links to index.html rewritten on {n_pages:,} pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
