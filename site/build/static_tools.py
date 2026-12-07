"""Static first paint for the tool pages (TRAFFIC-2). Quarto post-render step, after player_pages.py. Standard library only.

A tool page's numbers used to exist only after its script ran: a reader without JavaScript, and a crawler that doesn't
run it, got the prose and an empty explorer. For every page in `static_pages.PAGES` this step writes into the rendered
HTML, from the same committed JSON the page's script loads:

  - a summary of what the page shows right now, two or three sentences with its numbers, ending with the as-of date
    (`<div class="static-first">`, placed just before the page's explorer);
  - the first rows of the page's default view as a real `<table class="s-table">` inside the table's host element.

The page's script then takes the host over as before (`Sparvi.table` replaces its children), so nothing changes for a
reader with JavaScript except that the table is there before the data arrives.

Rules for a builder (site/build/static_pages/*.py):
  - every number comes from site/data or site/_generated; nothing is typed by hand;
  - the rows are the page's default view: the same rows, order and formatting as its script shows on load
    (tests/test_site.py compares the two in a browser);
  - it returns a `Static`; cells and the summary are HTML (escape names with `esc`).
Run twice, it writes the same bytes: a page already carrying the block is rewritten from its own markers.
"""
from __future__ import annotations

import html
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", SITE.parent / "docs"))
if not OUT.is_absolute():
    OUT = SITE / OUT
DATA = SITE / "data"
ROWS = 25
BEGIN, END = "<!-- static-first -->", "<!-- /static-first -->"
TBEGIN, TEND = "<!-- static-rows -->", "<!-- /static-rows -->"
DASH = "—"


@dataclass
class Static:
    summary: str                              # HTML sentences: what the page shows right now, with its numbers
    asof: str                                 # ISO date the numbers run through
    columns: list[tuple[str, str]]            # (label, "l" for a left-aligned column or "")
    rows: list[list[str]]                     # HTML cells, the default view's first rows in its order
    host: str = "t"                           # id of the element the page's script fills with the table
    asof_label: str = "Data through"
    caption: str = ""                         # one line under the table, plain HTML
    mirror: bool = True                       # the rows are the script's own table, cell for cell (the browser test
                                              # compares them); False where the script's table has another shape
    extra: dict = field(default_factory=dict)


# ---- helpers the builders share (each mirrors the page scripts' formatting in assets/js/sparvi.js) ----
def load(rel: str):
    return json.loads((DATA / rel).read_text(encoding="utf-8"))


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def long_date(iso: str) -> str:
    d = date.fromisoformat(iso[:10])
    return f"{d:%B} {d.day}, {d.year}"


def fixed(v: float, d: int) -> str:
    """JavaScript's toFixed: the exact binary value of the number, a half away from zero. Python's format rounds a
    half to even (0.125 gives "0.12", toFixed "0.13"); 1.005 is below the half in binary, so both give "1.00"."""
    q = Decimal(float(v)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    return f"{q:.{d}f}"


_fixed = fixed


def num(v, d: int = 1) -> str:
    return DASH if v is None else _fixed(v, d)


def signed(v, d: int = 1) -> str:
    return DASH if v is None else ("+" if v > 0 else "") + _fixed(v, d)


def signed_minus(v, d: int = 1) -> str:
    """The pages that print a true minus sign (the basketball pages' `sgn`)."""
    return DASH if v is None else ("+" if v > 0 else "−" if v < 0 else "") + _fixed(abs(v), d)


def pct(v, d: int = 1) -> str:
    return DASH if v is None else _fixed(100 * v, d) + "%"


def integer(v) -> str:
    return DASH if v is None else f"{math.floor(v + 0.5):,}"          # Math.round: a half goes up


def link(href: str, label: str) -> str:
    return f'<a href="{esc(href)}">{label}</a>'


# ---- writing ----
def table_html(s: Static) -> str:
    head = "".join(f'<th class="{a}">{esc(label)}</th>' if a else f"<th>{esc(label)}</th>" for label, a in s.columns)
    body = "".join("<tr>" + "".join(f'<td class="{a}">{c}</td>' if a else f"<td>{c}</td>" for c, (_, a) in zip(r, s.columns, strict=True)) + "</tr>"
                   for r in s.rows)
    cap = f'<p class="caption static-caption">{s.caption}</p>' if s.caption else ""
    return f'{TBEGIN}<div class="s-table-wrap"><table class="s-table static-rows"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>{cap}{TEND}'


def summary_html(s: Static) -> str:
    return (f'{BEGIN}<div class="static-first"><p>{s.summary} '
            f'<span class="asof">{esc(s.asof_label)} <time datetime="{esc(s.asof)}">{long_date(s.asof)}</time>.</span></p></div>{END}')


def apply(page: str, s: Static) -> str:
    """`page` (rendered HTML) with the summary before its explorer and the table inside its host. Raises if the page has
    no explorer or no host that is empty or holds only a loading placeholder: a page that changed shape must not
    silently lose its static content."""
    page = re.sub(re.escape(BEGIN) + ".*?" + re.escape(END) + r"\n?", "", page, flags=re.S)
    page = re.sub(re.escape(TBEGIN) + ".*?" + re.escape(TEND), "", page, flags=re.S)
    host = re.compile(r'(<div id="' + re.escape(s.host) + r'"[^>]*>)\s*(?:<div class="loading"[^>]*>[^<]*</div>\s*)?(</div>)')
    m = host.search(page)
    if not m:
        raise ValueError(f"no element with id {s.host!r} that is empty or holds only a loading placeholder")
    at = page.rfind('<div class="explorer"', 0, m.start())
    if at < 0:
        raise ValueError("no explorer before the table's host")
    page = page[:m.end(1)] + table_html(s) + page[m.start(2):]
    return page[:at] + summary_html(s) + "\n" + page[at:]


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from static_pages import PAGES
    n = 0
    for rel, build in sorted(PAGES.items()):
        f = OUT / rel
        if not f.exists():                       # a partial render (one page) leaves the others alone
            continue
        s = build()
        if not (s.rows and s.summary and s.asof) or any(len(r) != len(s.columns) for r in s.rows):
            raise SystemExit(f"static_tools: {rel}: a summary, an as-of date and rows that fit the columns are required")
        f.write_text(apply(f.read_text(encoding="utf-8"), s), encoding="utf-8", newline="\n")
        n += 1
    print(f"static_tools: {n} tool pages carry a summary, an as-of date and their first rows as HTML")
    return 0


if __name__ == "__main__":
    sys.exit(main())
