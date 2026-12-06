"""An address for the site's own scripts and stylesheet that changes with their content (ASSET-VERSION). Quarto
post-render step, after perf.py and before seo.py. Standard library only.

The files under assets/js and assets/css are served for four hours under names that never change. A page deployed
with a call to a helper that is new in sparvi.js then ran, for a returning visitor, against the copy of sparvi.js his
browser still held: the portal board was blank for him (Dec 2 2026). Every reference to one of those files, in every
page, gets `?v=<the first ten hex digits of the file's sha256>`: a changed file is a new address, so a page and the
script it was built with always arrive together; an unchanged file keeps its address and stays cached.

Deterministic: the same files give the same pages. Running it twice changes nothing.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", SITE.parent / "docs"))
REF = re.compile(r'((?:src|href)=")([^"?#]*?assets/(js|css)/([^"/?#]+\.(?:js|css)))(?:\?v=[0-9a-f]+)?(")')


def versions(out: Path) -> dict[tuple[str, str], str]:
    """(folder, file name) -> the version of every script and stylesheet the site serves itself."""
    return {(kind, f.name): hashlib.sha256(f.read_bytes()).hexdigest()[:10]
            for kind in ("js", "css") for f in sorted((out / "assets" / kind).glob(f"*.{kind}"))}


def stamp(html: str, ver: dict[tuple[str, str], str]) -> tuple[str, int]:
    """The page with every reference to a known asset carrying its version, and how many were written."""
    n = 0

    def one(m: re.Match) -> str:
        nonlocal n
        v = ver.get((m.group(3), m.group(4)))
        if v is None:
            return m.group(0)
        n += 1
        return f"{m.group(1)}{m.group(2)}?v={v}{m.group(5)}"
    return REF.sub(one, html), n


def main() -> int:
    if os.environ.get("QUARTO_PROJECT_RENDER_ALL") not in (None, "1") or not (OUT / "assets").exists():
        return 0                                        # quarto preview / single-file renders
    ver = versions(OUT)
    pages = refs = 0
    for f in sorted(OUT.rglob("*.html")):
        old = f.read_text(encoding="utf-8")
        new, n = stamp(old, ver)
        if new != old:
            f.write_text(new, encoding="utf-8", newline="\n")
        pages, refs = pages + (n > 0), refs + n
    print(f"assets_version: {refs:,} references in {pages:,} pages carry a version ({', '.join(f'{k[1]} {v}' for k, v in sorted(ver.items()))})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
