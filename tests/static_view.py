"""Compare a tool page's static rows (written by site/build/static_tools.py) with what its script shows on load (TRAFFIC-2).

    uv run python tests/static_view.py <rendered docs dir> [page ...]     # e.g. cbb/tools/team-ratings.html

Standalone, it makes a small site in a temporary folder (the named pages and the scripts and styles from the rendered
docs, with this checkout's site/data), runs the static step on it, opens each page in Chrome and prints any difference.
tests/test_site.py uses `compare` on the fully rendered site.

The rule checked: the static table's columns appear, in order, among the script's columns, and for those columns the
static rows equal the script's first rows cell for cell (text, whitespace collapsed).
"""
from __future__ import annotations

import functools
import http.server
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "site" / "build"))


class _Rows(HTMLParser):
    """Header and body cell text of the table between the static-rows markers."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.head: list[str] = []
        self.rows: list[list[str]] = []
        self.cell: list[str] | None = None
        self.kind = ""

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        if tag in ("th", "td"):
            self.cell, self.kind = [], tag

    def handle_endtag(self, tag):
        if tag in ("th", "td") and self.cell is not None:
            text = " ".join("".join(self.cell).split())
            (self.head if self.kind == "th" else self.rows[-1]).append(text)
            self.cell = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def static_table(html: str) -> tuple[list[str], list[list[str]]]:
    m = re.search(r"<!-- static-rows -->(.*?)<!-- /static-rows -->", html, re.S)
    assert m, "no static rows in the page"
    p = _Rows()
    p.feed(m.group(1))
    return p.head, [r for r in p.rows if r]


def compare(page, url: str, html: str, host: str = "t") -> list[str]:
    """Differences between the static table in `html` and the table the script draws at `url` (an open Playwright page
    is navigated there). Empty when they agree."""
    head, rows = static_table(html)
    page.goto(url, wait_until="networkidle")
    page.wait_for_function(f"!document.querySelector('#{host} table.static-rows') && !!document.querySelector('#{host} table.s-table tbody tr')", timeout=20000)
    js_head = [" ".join(t.split()) for t in page.locator(f"#{host} table.s-table thead th").all_text_contents()]
    js_rows = page.evaluate(f"[...document.querySelectorAll('#{host} table.s-table tbody tr')].map(r => [...r.cells].map(c => c.textContent.replace(/\\s+/g, ' ').trim()))")
    out, at, idx = [], 0, []
    for h in head:
        try:
            at = js_head.index(h, at)
            idx.append(at)
            at += 1
        except ValueError:
            out.append(f"column {h!r} is not among the script's columns after the previous one: {js_head}")
            return out
    if len(rows) > len(js_rows):
        out.append(f"{len(rows)} static rows, {len(js_rows)} drawn by the script")
    for i, (s, j) in enumerate(zip(rows, js_rows, strict=False)):
        want = [j[k] for k in idx]
        if s != want:
            out.append(f"row {i + 1}: static {s} != script {want}")
    return out[:8]


def serve(directory: Path) -> tuple[http.server.ThreadingHTTPServer, str]:
    http.server.SimpleHTTPRequestHandler.log_message = lambda *a: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def main() -> int:
    from playwright.sync_api import sync_playwright
    from static_pages import PAGES
    sys.stdout.reconfigure(encoding="utf-8")          # a Windows console's code page has no true minus sign
    docs = Path(sys.argv[1])
    pages = sys.argv[2:] or sorted(PAGES)
    tmp = Path(tempfile.mkdtemp(prefix="static_view_"))
    for d in ("assets", "site_libs"):
        shutil.copytree(docs / d, tmp / d)
    shutil.copytree(ROOT / "site" / "data", tmp / "data")
    for rel in pages:
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(docs / rel, tmp / rel)
    subprocess.run([sys.executable, str(ROOT / "site" / "build" / "static_tools.py")], check=True, env={**os.environ, "QUARTO_PROJECT_OUTPUT_DIR": str(tmp)})
    srv, base = serve(tmp)
    bad = 0
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel=os.environ.get("SPARVI_BROWSER_CHANNEL") or "chrome")
        p = b.new_page(viewport={"width": 1280, "height": 900})
        for rel in pages:
            html = (tmp / rel).read_text(encoding="utf-8")
            s = PAGES[rel]()
            summary = re.sub(r"<[^>]+>", "", re.search(r"<!-- static-first -->(.*?)<!-- /static-first -->", html, re.S).group(1))
            diffs = compare(p, f"{base}/{rel}", html, s.host) if s.mirror else []
            bad += bool(diffs)
            print(f"\n{rel}: {len(s.rows)} static rows, {'AGREES with the script' if not diffs else 'DIFFERS'}\n  summary: {' '.join(summary.split())}")
            for d in diffs:
                print("  " + d)
        b.close()
    srv.shutdown()
    shutil.rmtree(tmp, ignore_errors=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
