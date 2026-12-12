"""Non-blocking page scripts (PERF-1). Quarto post-render step, before seo.py. Standard library only.

Quarto loads its site_libs scripts (navbar, Bootstrap, tooltips, listings, clipboard) in <head> as plain
<script src>, which blocks the first paint: Lighthouse put the cost at ~1.5 s per page on mobile. Their setup
code runs on DOMContentLoaded, and deferred scripts run, in order, before that event, so `defer` keeps
behavior and lets the page paint first. Module scripts are already deferred. The chart libraries (d3, Plot,
sparvi.js) are left alone here: tools draw their main content with them (see site/_partials/metadata.html and,
for player and team pages, site/build/player_pages.py).

With site search off (_quarto.yml), Quarto stops writing <meta name="quarto:offset">, which quarto.js still uses
to find listings.json from article pages (their category links). This step adds it back: the path from the page
to the site root.

Quarto also writes one setup script into the end of every page (`quarto-html-after-body`: code-copy buttons, tooltips,
footnote and citation pop-ups), about 19 KB and the same text on every page: a fifth of the published site's bytes on
Dec 12 2026, when the site was at 46% of its host's limit with the January portal window still to come (PORTAL-SCALE).
This step writes that text once, to `site_libs/quarto-after-body.<hash of its text>.js`, and each page loads it with
`defer`: it runs after Quarto's deferred libraries and before DOMContentLoaded, which is the event it waits for. A page
whose script differs from the common one keeps its own, inline.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", SITE.parent / "docs"))
if not OUT.is_absolute():
    OUT = SITE / OUT
SCRIPT = re.compile(r'<script src="([^"]*site_libs/[^"]+\.js)"></script>')
AFTER_BODY = re.compile(r'<script id="quarto-html-after-body" type="application/javascript">(.*?)</script>', re.S)
SHARED = "site_libs/quarto-after-body.{}.js"
LOADED = '<script id="quarto-html-after-body" defer src="/site_libs/quarto-after-body.'


def defer_site_libs(h: str) -> tuple[str, int]:
    return SCRIPT.subn(r'<script defer src="\1"></script>', h)


def after_body(h: str) -> str | None:
    """The text of Quarto's inline setup script on this page, if it has one."""
    m = AFTER_BODY.search(h)
    return m.group(1) if m else None


def shared_name(text: str) -> str:
    return SHARED.format(hashlib.sha256(text.encode("utf-8")).hexdigest()[:10])


def share_after_body(h: str, text: str | None) -> str:
    """The page loading the shared copy of `text` in place of its inline script, when that is the script it carries."""
    if text is None:
        return h
    m = AFTER_BODY.search(h)
    if not m or m.group(1) != text:
        return h
    return h[:m.start()] + f'<script id="quarto-html-after-body" defer src="/{shared_name(text)}"></script>' + h[m.end():]


def ensure_offset(h: str, rel: str) -> str:
    if 'name="quarto:offset"' in h or "<head>" not in h:
        return h
    offset = "../" * rel.count("/") or "./"
    return h.replace("<head>", f'<head>\n<meta name="quarto:offset" content="{offset}">', 1)


def main() -> int:
    if os.environ.get("QUARTO_PROJECT_RENDER_ALL") not in (None, "1"):
        return 0
    pages = sorted(OUT.rglob("*.html"))
    seen: dict[str, int] = {}
    already = 0
    for f in pages:
        h = f.read_text(encoding="utf-8")
        text = after_body(h)
        already += LOADED in h
        if text is not None:
            seen[text] = seen.get(text, 0) + 1
    # The one script nearly every page carries; ties go to the same text on every run. On a second run over the same
    # pages most already load the shared file, and the few that kept their own script keep it.
    common = max(seen, key=lambda t: (seen[t], t)) if seen else None
    if common is not None and seen[common] <= already:
        common = None
    if common is not None:
        (OUT / "site_libs").mkdir(parents=True, exist_ok=True)
        (OUT / shared_name(common)).write_text(common, encoding="utf-8", newline="\n")
    n_pages = n_tags = n_shared = 0
    for f in pages:
        h = f.read_text(encoding="utf-8")
        h2, n = defer_site_libs(ensure_offset(h, f.relative_to(OUT).as_posix()))
        h3 = share_after_body(h2, common)
        n_shared += h3 != h2
        if h3 != h:
            f.write_text(h3, encoding="utf-8", newline="\n")
            n_pages += 1
            n_tags += n
    print(f"perf: deferred {n_tags} Quarto scripts on {n_pages} pages; {n_shared} pages load Quarto's setup script from one file"
          + (f" ({len(common.encode('utf-8')) * n_shared / 1e6:.1f} MB less)" if common is not None else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
