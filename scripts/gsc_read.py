"""The monthly Search Console read (GSC-6, PLAN-search-console-dec-2026).

Export Search Console's Performance report (Search results, last 28 days) as a zip of CSVs, then:

    python scripts/gsc_read.py plans/search-console/2027-01-08/                 # the unzipped folder
    python scripts/gsc_read.py ~/Downloads/sparvi.io-Performance-on-Search-2027-01-08.zip

It prints the plan's tables: totals; clicks, impressions, CTR and position by page group; the pages and queries ranked
4 to 15 that get no clicks or few; and the old data-quality addresses (TRAFFIC-5) still taking impressions. The export
holds only the top 1,000 rows of each table, so group totals are of those rows. Standard library only; it reads the
export and prints, nothing else.
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import sys
import zipfile
from pathlib import Path
from urllib.parse import urlparse

# Page groups, first match wins. The six of the plan's Finding 2 first, then the rest of the site.
GROUPS = [
    ("/cbb/teams/*", r"^/cbb/teams/[^/]+/"),
    ("/baseball/players/*", r"^/baseball/players/[^/]+/"),
    ("/cfb/teams/*", r"^/cfb/teams/[^/]+/"),
    ("/cfb/players/*", r"^/cfb/players/[^/]+/"),
    ("/baseball/teams/*", r"^/baseball/teams/[^/]+/"),
    ("/nfl/teams/*", r"^/nfl/teams/[^/]+/"),
    ("/cfb/portal/*", r"^/cfb/portal/"),
    ("tools", r"^/[a-z]+/tools/"),
    ("old data-quality (TRAFFIC-5)", r"^/(blog|glossary)(/|$)"),
    ("home and hubs", r"^/([a-z]+/)?$"),
    ("other (articles, learn, indexes)", r""),
]
OLD = "old data-quality (TRAFFIC-5)"


def number(x: str) -> float:
    x = (x or "").strip().replace(",", "").rstrip("%")
    return float(x) if x else 0.0


def read_tables(src: Path) -> dict[str, list[dict]]:
    """{'queries': rows, 'pages': rows} from the export's Queries.csv and Pages.csv, in a folder or the zip itself."""
    files: dict[str, str] = {}
    if src.is_file() and src.suffix == ".zip":
        with zipfile.ZipFile(src) as z:
            for n in z.namelist():
                files[Path(n).name] = z.read(n).decode("utf-8-sig")
    else:
        for f in src.glob("*.csv"):
            files[f.name] = f.read_text(encoding="utf-8-sig")
    out = {}
    for key, name in (("queries", "Queries.csv"), ("pages", "Pages.csv")):
        if name not in files:
            raise SystemExit(f"gsc_read: no {name} in {src}")
        rows = list(csv.DictReader(io.StringIO(files[name])))
        first = next(iter(rows[0])) if rows else ""
        out[key] = [{"key": r[first], "clicks": number(r["Clicks"]), "impr": number(r["Impressions"]), "pos": number(r["Position"])}
                    for r in rows]
    return out


def group_of(url: str) -> str:
    path = urlparse(url).path or "/"
    return next(name for name, rx in GROUPS if re.search(rx, path))


def summarize(rows: list[dict]) -> dict:
    impr, clicks = sum(r["impr"] for r in rows), sum(r["clicks"] for r in rows)
    pos = sum(r["pos"] * r["impr"] for r in rows) / impr if impr else 0.0       # impression-weighted, as Search Console's
    return {"n": len(rows), "impr": impr, "clicks": clicks, "ctr": clicks / impr if impr else 0.0, "pos": pos}


def table(head: list[str], rows: list[list], out) -> None:
    rows = [[str(c) for c in r] for r in rows]
    w = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(head)]
    print("  ".join(h.ljust(w[i]) if i == 0 else h.rjust(w[i]) for i, h in enumerate(head)), file=out)
    for r in rows:
        print("  ".join(c.ljust(w[i]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(r)), file=out)
    print(file=out)


def read(src: Path, out=sys.stdout, top: int = 25) -> dict:
    t = read_tables(src)
    pages, queries = t["pages"], t["queries"]
    total = summarize(pages)
    print(f"Search Console read of {src.resolve().name}: top {len(pages):,} pages and {len(queries):,} queries in the export\n", file=out)
    print(f"Pages in the export: {total['clicks']:,.0f} clicks, {total['impr']:,.0f} impressions, CTR {total['ctr']:.1%}, "
          f"position {total['pos']:.1f}\n", file=out)

    by = {}
    for r in pages:
        by.setdefault(group_of(r["key"]), []).append(r)
    groups = {name: summarize(by[name]) for name, _ in GROUPS if name in by}
    print("By page group", file=out)
    table(["Group", "Pages", "Impressions", "Clicks", "CTR", "Position"],
          [[g, s["n"], f"{s['impr']:,.0f}", f"{s['clicks']:,.0f}", f"{s['ctr']:.1%}", f"{s['pos']:.1f}"] for g, s in groups.items()], out)

    near = lambda r: 4 <= r["pos"] <= 15  # noqa: E731
    gain = sorted((r for r in pages if near(r) and group_of(r["key"]) != OLD and r["clicks"] / max(r["impr"], 1) < 0.02),
                  key=lambda r: -r["impr"])[:top]
    print(f"Pages at position 4-15 with CTR under 2%, by impressions (top {top})", file=out)
    table(["Page", "Impressions", "Clicks", "Position"],
          [[urlparse(r["key"]).path, f"{r['impr']:,.0f}", f"{r['clicks']:,.0f}", f"{r['pos']:.1f}"] for r in gain], out)

    noclick = sorted((r for r in queries if near(r) and r["clicks"] == 0), key=lambda r: (-r["impr"], r["key"]))
    print(f"Queries at position 4-15 with no clicks: {len(noclick):,}, {sum(r['impr'] for r in noclick):,.0f} impressions (top {top})", file=out)
    table(["Query", "Impressions", "Position"], [[r["key"], f"{r['impr']:,.0f}", f"{r['pos']:.1f}"] for r in noclick[:top]], out)

    old = sorted(by.get(OLD, []), key=lambda r: -r["impr"])
    s = summarize(old)
    print(f"Old data-quality addresses (TRAFFIC-5, answer 404): {s['n']} pages, {s['impr']:,.0f} impressions, {s['clicks']:,.0f} clicks", file=out)
    table(["Page", "Impressions", "Clicks", "Position"],
          [[urlparse(r["key"]).path, f"{r['impr']:,.0f}", f"{r['clicks']:,.0f}", f"{r['pos']:.1f}"] for r in old[:top]], out)
    return {"total": total, "groups": groups, "gain": gain, "noclick": noclick, "old": s}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Print the monthly Search Console tables from a Performance export.")
    ap.add_argument("export", type=Path, help="the export's zip, or the folder it was unzipped to")
    ap.add_argument("--top", type=int, default=25, help="rows in each list (default 25)")
    a = ap.parse_args()
    read(a.export, top=a.top)
