"""Published figures for what college football players are paid (TV-2's price table): read from the public pages that
print them, never typed in.

    python -m cfb.transfer_value.collect [--pages DIR] [--refresh]

Nobody publishes what one player was paid. These are the public aggregates:

  commission_revenue_share.csv  College Sports Commission: percentiles of schools' revenue-share payments, by sport and
                                position, for A4 (the four richest conferences), other FBS and FCS, with and without
                                players paid nothing. The commission counts promised performance pay as paid.
  commission_nil.csv            The commission's NIL Go report: percentiles of cleared third-party deals, same cuts.
  survey_bands.csv              Price ranges by position from surveys of general managers and agents (ESPN, CBS Sports).
                                Anonymous sources, each with a reason to shade.
  team_budgets.csv (private)    Never committed: it is a publisher's whole table, so it is written beside the pages
                                folder and only results computed from it may leave. Roster budget estimates by team:
                                The Athletic's report on 68 teams. Its page refuses automated readers, so it is read
                                from a copy saved by hand into --pages as a PDF (any name with 'The Athletic' in it).
                                Bleacher Report's relay of 18 teams is fetched and must agree with it; without the
                                saved copy the relay is all there is.
  opendorse_shares.csv          Opendorse's 2025 report, also from a saved PDF ('College-Football-Wrapped*'): the share
                                of the revenue-share pool by position at the average Power 4 program, and the share
                                of Power 4 players in each income bracket. From its own marketplace and clients.

Each page is fetched once into --pages (default: data/raw/cfb/transfer_value/pages, never committed) and parsed from
there; --refresh fetches again. sources.json records each page's address, when it was last fetched with a change, and
the hash of its parsed rows, so a rerun on unchanged pages changes no file. A page whose layout changed parses to
nothing and stops the run: fix the parser, do not fill the table by hand.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import io
import json
import re
import shutil
import subprocess
import urllib.request
from datetime import date
from pathlib import Path

from sparvi.config import RAW, ROOT

OUT = ROOT / "cfb" / "transfer_value" / "prices"
PAGES = RAW / "cfb" / "transfer_value" / "pages"
AGENT = "Mozilla/5.0 (compatible; research-reader)"

SOURCES = {
    "csc_rev": "https://www.collegesportscommission.org/school-revenue-share-compensation-report/",
    "csc_nil": "https://www.collegesportscommission.org/nil-go-transparency-report/",
    "espn26": "https://www.espn.com/college-football/story/_/id/49568548/college-football-2026-position-cost-transfer-portal",
    "espn25": "https://www.espn.com/college-football/story/_/id/46050629/college-football-2025-position-cost-transfers",
    "cbs26": "https://www.cbssports.com/college-football/news/what-the-transfer-portal-costs-now-position-by-position-price-ranges-amid-a-market-surge",
    "br_sep": "https://bleacherreport.com/articles/25499892-ohio-state-texas-oregon-top-athletics-cfb-roster-spending-estimates-new-report",
    "br_dec": "https://bleacherreport.com/articles/25543667-wild-cfb-stats-reveal-exactly-how-money-impacts-wins-and-latest-estimated-payrolls-cfp-teams",
}
ATHLETIC = "https://www.nytimes.com/athletic/interactive/college-football-nil-spending-budgets/"
OPENDORSE = "https://biz.opendorse.com/wp-content/uploads/2026/01/College-Football-Wrapped-How-NIL-Changed-the-Game-in-2025.pdf"
PCT = {"90th Percentile": 90, "75th Percentile": 75, "50th Percentile": 50, "25th Percentile": 25, "10th Percentile": 10}


def page(name: str, pages: Path, refresh: bool = False) -> str:
    f = pages / f"{name}.html"
    if refresh or not f.exists():
        pages.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(SOURCES[name], headers={"User-Agent": AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            f.write_bytes(r.read())
    return f.read_text(encoding="utf-8", errors="replace")


def text(doc: str) -> str:
    """The page's visible text, one element a line."""
    t = re.sub(r"<script.*?</script>|<style.*?</style>", " ", doc, flags=re.S)
    t = html.unescape(re.sub(r"<[^>]+>", "\n", t)).replace("\xa0", " ")
    return re.sub(r"[ \t]*\n\s*", "\n", t)


def published(doc: str) -> str:
    m = re.search(r'"datePublished"\s*:\s*"(\d{4}-\d{2}-\d{2})', doc) or re.search(r'article:published_time"\s+content="(\d{4}-\d{2}-\d{2})', doc)
    return m.group(1) if m else ""


def dollars(s: str) -> int | None:
    """'$1.5 million', '$750,000', '$49M', '$250K' -> whole dollars. None for a dash or an empty cell."""
    m = re.search(r"\$\s*([\d,]+(?:\.\d+)?)\s*(million|M\b|K\b)?", s)
    if not m:
        return None
    v = float(m.group(1).replace(",", ""))
    return int(round(v * {"million": 1e6, "M": 1e6, "K": 1e3, None: 1}[m.group(2)]))


def span(s: str) -> tuple[int | None, int | None]:
    """A printed range -> (low, high). '> $1 million' and a single figure have no high. '$1.5 and $2 million' style
    is not used by the tables read here; '$1 million-$3 million', '$300,000 to $500,000' and '$49M-$54M' are."""
    parts = re.split(r"\s*(?:-|–|—|\bto\b)\s*(?=>?\s*\$)", s.strip())
    lo = dollars(parts[0])
    hi = dollars(parts[1]) if len(parts) > 1 and not parts[1].lstrip().startswith(">") else None
    if lo is not None and hi is not None and hi < lo:           # '$1-$3 million' never appears; guard anyway
        raise ValueError(f"range reads backwards: {s!r}")
    return lo, hi


def _inline_scripts(doc: str) -> list[str]:
    out = []
    for b in re.findall(r'src="data:text/javascript;base64,([^"]+)"', doc):
        try:
            out.append(base64.b64decode(b + "==").decode("utf-8", "replace"))
        except ValueError:
            continue
    return out + re.findall(r"<script[^>]*>(.*?)</script>", doc, flags=re.S)


def _const(scripts: list[str], name: str):
    for s in scripts:
        i = s.find(name)
        if i >= 0 and "{" in s[i:i + len(name) + 4]:
            return json.JSONDecoder().raw_decode(s[s.find("{", i):])[0]
    return None


def commission_revenue_share(doc: str) -> list[dict]:
    scripts = _inline_scripts(doc)
    sports, tables = _const(scripts, "sportsData"), _const(scripts, "tablesData")
    rows = []
    for gender, by_sport in (sports or {}).items():
        for sport, by_pos in by_sport.items():
            for position, files in by_pos.items():
                for key in sorted(set(files.values())):
                    t = tables[key]
                    cols = [c for c in t["columns"] if c in PCT]
                    if t.get("groups"):                          # rows are 'With $0 (n=..)' / 'Without $0 (n=..)' under each group
                        groups = [g["label"] for g in t["groups"] for _ in range(g["span"])]
                    else:                                        # basketball: one table each way, a conference a row
                        groups = [None] * len(t["rows"])
                    for group, r in zip(groups, t["rows"], strict=True):
                        m = re.match(r"(.*?)\s*\(n=([\d,]+)\)$", r[0])
                        if not m:
                            raise ValueError(f"{key}: row label {r[0]!r}")
                        label = m.group(1)
                        way = label if group else re.search(r"(With|Without) \$0", t["subtitle"]).group(0)
                        for c, cell in zip(cols, r[-len(cols):], strict=True):
                            v = dollars(cell)
                            if v is not None:
                                rows.append({"gender": gender, "sport": sport, "position": position, "group": group or label,
                                             "zeros": "without" if way.startswith("Without") else "with",
                                             "n": int(m.group(2).replace(",", "")), "percentile": PCT[c], "dollars": v, "basis": t["basis"]})
    return rows


def commission_nil(doc: str) -> list[dict]:
    m = None
    for s in [doc, *_inline_scripts(doc)]:
        m = re.search(r'TRANSPARENCY_DATA_B64\s*=\s*"([^"]+)"', s)
        if m:
            break
    if not m:
        return []
    d = json.loads(base64.b64decode(m.group(1)).decode("utf-8"))
    labels = [int(re.search(r"\d+", str(x)).group()) for x in d["percentileLabels"]]
    rows = []
    for sp in d["sports"]:
        for h in sp["horizons"]:
            bands = h["bands"] if "bands" in h else [{"cut": "", "rows": h.get("rows", [])}]
            for b in bands:
                for r in b["rows"]:
                    for p, v in zip(labels, r["values"], strict=True):
                        if v is not None:
                            rows.append({"sport": sp["name"], "position": r["label"], "group": b["cut"], "n": int(r["count"]), "percentile": p,
                                         "dollars": int(round(v)), "start": h.get("start", ""), "end": h.get("end", "")})
    return rows


POSITION = r"(Quarterbacks?|Running backs?|Wide receivers?|Tight ends?|Offensive tackles?|Offensive guard/center|Guards/centers|Interior offensive line|Edge rushers?|EDGE|Defensive tackles?|Linebackers?|Cornerbacks?|Safet(?:y|ies)|Kickers?|Punters?|Long-snappers?|Specialists)"


def espn_typical(doc: str, cycle: int) -> list[dict]:
    """ESPN 2026: a heading line with the position, then 'Typical range: $a-$b'."""
    rows = []
    for m in re.finditer(rf"\n{POSITION}\nTypical range: ([^\n]+)(?=\n)", text(doc)):
        lo, hi = span(m.group(2))
        rows.append({"source": "ESPN", "cycle": cycle, "position": m.group(1), "tier": "typical", "low": lo, "high": hi})
    return rows


def espn_listed(doc: str, cycle: int) -> list[dict]:
    """ESPN 2025: a line 'Position: $a-$b' above each section."""
    rows = []
    for m in re.finditer(rf"\n{POSITION}: (\$[^\n]+)(?=\n)", text(doc)):
        lo, hi = span(m.group(2))
        rows.append({"source": "ESPN", "cycle": cycle, "position": m.group(1), "tier": "typical", "low": lo, "high": hi})
    return rows


def cbs_tiers(doc: str, cycle: int) -> list[dict]:
    """CBS Sports: a position line, then 'High End:', 'Average:' and 'Low End:' (or one 'General range:') with a range each."""
    rows = []
    t = text(doc)
    for m in re.finditer(rf"(?i)\n{POSITION}\n(?=(?:High End|Average|Low End|General range):)", t):
        nxt = re.search(rf"(?i)\n{POSITION}\n(?:High End|General range):", t[m.end():])
        block = t[m.end():m.end() + min(300, nxt.start() if nxt else 300)]
        for tier, label in (("high", "High End"), ("average", "Average"), ("low", "Low End"), ("typical", "General range")):
            k = re.search(rf"(?i){label}:\n([^\n]*\$[^\n]*)", block)
            if k:
                lo, hi = (dollars(k.group(1)), None) if k.group(1).strip().startswith(">") else span(k.group(1))
                rows.append({"source": "CBS Sports", "cycle": cycle, "position": m.group(1), "tier": tier, "low": lo, "high": hi})
    return rows


def relayed_budgets(doc: str, season: int) -> list[dict]:
    """Bleacher Report's relay of The Athletic's estimates: '1. Ohio State: $49M-$54M' or 'Texas: $45 million to $55 million'."""
    rows, seen = [], set()
    for m in re.finditer(r"\n(?:\d+\.\s*)?([A-Z][A-Za-z&.'() ]{2,24}): (\$\d+(?:\.\d+)?\s?(?:M|million)\s?(?:-|to)\s?\$\d+(?:\.\d+)?\s?(?:M|million))\s*(?=\n)", text(doc)):
        team = re.sub(r"\s*\(.*?\)", "", m.group(1)).strip()       # 'Miami (Fla.)' and 'Miami' are one team
        lo, hi = span(m.group(2))
        if team not in seen and lo and hi and 5e6 <= lo <= hi <= 1e8:        # a roster, not one player's deal; the range ends its line
            seen.add(team)
            rows.append({"estimate_by": "The Athletic", "relayed_by": "Bleacher Report", "season": season, "team": team, "low": lo, "high": hi})
    return rows


def saved_pdf(pages: Path, pattern: str) -> str | None:
    """The text of a PDF saved by hand into the pages folder (layout kept), or None when it or pdftotext is not there."""
    found = sorted(pages.glob(pattern))
    if not found or not shutil.which("pdftotext"):
        return None
    return subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(found[-1]), "-"], capture_output=True, check=True).stdout.decode("utf-8", "replace")


def athletic_budgets(txt: str, season: int) -> list[dict]:
    """The Athletic's table: 'Ohio State 6      $49-54M' (the number is the team's ranking and is not kept). One row of
    the print has its range on the line above the team's name."""
    start, end = txt.find("EST. BUDGET"), txt.find("The numbers here refer")
    if start < 0 or end < start:
        return []
    lines = [ln.strip() for ln in txt[start:end].splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("http") and not re.match(r"\d+/\d+/\d+,", ln)]
    rows, k = [], 0
    while k < len(lines):
        m = re.match(r"(?:([A-Z][A-Za-z&.' ]+?)(?: \d+)?\s+)?\$(\d+)-(\d+)M$", lines[k])
        if m:
            team = m.group(1)
            if team is None and k + 1 < len(lines) and re.fullmatch(r"[A-Z][A-Za-z&.' ]+", lines[k + 1]):
                team, k = lines[k + 1], k + 1
            if team is None:
                raise ValueError(f"a budget with no team beside it: {lines[k]!r}")
            rows.append({"estimate_by": "The Athletic", "season": season, "team": team.strip(), "low": int(m.group(2)) * 1_000_000, "high": int(m.group(3)) * 1_000_000})
        k += 1
    return rows


SHARE_POSITIONS = ["QB", "RB", "WR", "TE", "OL", "DL", "LB", "DB", "K/P"]


def opendorse_shares(txt: str, season: int) -> list[dict]:
    """Two lists from one page: the nine position shares of the revenue-share pool, printed in SHARE_POSITIONS' order on
    lines of their own, and the income brackets, each on a line with its dollar bounds."""
    start, end = txt.find("Percentage of Rev-Share Pool Allocated"), txt.find("Data is not representative")
    if start < 0 or end < start:
        return []
    shares, brackets = [], []
    for ln in txt[start:end].splitlines():
        m = re.search(r"(More than \$[\d.]+[KM]|Less than \$[\d.]+[KM]|\$[\d.]+[KM] to \$[\d.]+[KM])\s+(\d+\.\d)%", ln)
        if m:
            brackets.append((m.group(1), float(m.group(2))))
            ln = ln[m.end():]
        shares += [float(v) for v in re.findall(r"(?<![\d$.])(\d{1,2}\.\d)%(?! ?[+-]\d)", ln)]
    if len(shares) != len(SHARE_POSITIONS) or not 99 <= sum(shares) <= 101 or not 99 <= sum(v for _, v in brackets) <= 101:
        raise ValueError(f"position shares {shares} or income brackets {brackets} do not add up to the whole")
    base = {"source": "Opendorse", "season": season, "scope": "Power 4"}
    return ([{**base, "kind": "share of revenue-share pool", "label": p, "percent": v} for p, v in zip(SHARE_POSITIONS, shares, strict=True)]
            + [{**base, "kind": "share of players by income", "label": b, "percent": v} for b, v in brackets])


def write(name: str, rows: list[dict], manifest: dict, urls: list[str], minimum: int, private: Path | None = None) -> None:
    """Write a table to OUT and record it in the manifest; with `private`, write it to that folder and record nothing."""
    if len(rows) < minimum:
        raise SystemExit(f"{name}: {len(rows)} rows parsed, at least {minimum} expected. The page's layout changed: fix the parser.")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    body = buf.getvalue()
    if private:
        private.mkdir(parents=True, exist_ok=True)
        (private / name).write_text(body, encoding="utf-8", newline="\n")
        print(f"{name}: {len(rows)} rows (private)")
        return
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    old = manifest.get(name, {})
    manifest[name] = {"pages": urls, "rows": len(rows), "sha256": digest,
                      "retrieved": old["retrieved"] if old.get("sha256") == digest else date.today().isoformat()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(body, encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=Path, default=PAGES)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    get = lambda n: page(n, a.pages, a.refresh)  # noqa: E731
    mf = OUT / "sources.json"
    manifest = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
    write("commission_revenue_share.csv", commission_revenue_share(get("csc_rev")), manifest, [SOURCES["csc_rev"]], 300)
    write("commission_nil.csv", commission_nil(get("csc_nil")), manifest, [SOURCES["csc_nil"]], 200)
    bands = []
    for name, parse, cycle in (("espn25", espn_listed, 2025), ("cbs26", cbs_tiers, 2026), ("espn26", espn_typical, 2026)):
        doc = get(name)
        got = parse(doc, cycle)
        if len(got) < 10:
            raise SystemExit(f"{name}: {len(got)} ranges parsed, at least 10 expected. The page's layout changed: fix the parser.")
        bands += [{**r, "published": published(doc), "page": SOURCES[name]} for r in got]
    write("survey_bands.csv", bands, manifest, [SOURCES[n] for n in ("espn25", "cbs26", "espn26")], 30)
    relay = []
    for name in ("br_sep", "br_dec"):
        doc = get(name)
        have = {r["team"] for r in relay}
        relay += [{**r, "published": published(doc), "page": SOURCES[name]} for r in relayed_budgets(doc, 2026) if r["team"] not in have]
    report = saved_pdf(a.pages, "*The Athletic*.pdf")
    if report is None:
        print("team budgets: no saved copy of The Athletic's report (or no pdftotext); only the relayed teams are written")
        write("team_budgets.csv", relay, manifest, [SOURCES["br_sep"], SOURCES["br_dec"]], 15, a.pages.parent)
    else:
        full = athletic_budgets(report, 2026)
        by = {r["team"]: (r["low"], r["high"]) for r in full}
        differ = [r["team"] for r in relay if r["team"] in by and by[r["team"]] != (r["low"], r["high"])]
        if differ:
            raise SystemExit(f"team budgets: the saved report and the relay disagree on {differ}")
        full = [{**r, "relayed_by": "", "published": "2026-09-16", "page": ATHLETIC} for r in full]
        full += [r for r in relay if r["team"] not in by]        # a later estimate of a team outside the report's 68
        write("team_budgets.csv", full, manifest, [ATHLETIC, SOURCES["br_sep"], SOURCES["br_dec"]], 60, a.pages.parent)
    od = saved_pdf(a.pages, "College-Football-Wrapped*.pdf")
    if od is None:
        print("opendorse shares: no saved copy of the report (or no pdftotext); the table is left as it is")
    else:
        write("opendorse_shares.csv", [{**r, "page": OPENDORSE} for r in opendorse_shares(od, 2025)], manifest, [OPENDORSE], 15)
    mf.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    for k, v in manifest.items():
        print(f"{k}: {v['rows']} rows")


if __name__ == "__main__":
    main()
