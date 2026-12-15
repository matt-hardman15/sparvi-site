"""The price table's parsers (TV-2) on small pages shaped like the real ones, and the committed tables' sanity. No
network: the run that fetches is `python -m cfb.transfer_value.collect`."""
import base64
import csv
import hashlib
import json

import pytest

from cfb.transfer_value import collect as C


def test_money_and_ranges():
    assert [C.dollars(s) for s in ("$1.5 million", "$750,000", "$49M", "$250K", "> $3.5 million", "-", "")] == [1500000, 750000, 49000000, 250000, 3500000, None, None]
    assert C.span("$1 million-$3 million") == (1000000, 3000000)
    assert C.span("$300,000 to $500,000") == (300000, 500000)
    assert C.span("$49M-$54M") == (49000000, 54000000)
    assert C.span("$800,000 to > $1.5 million") == (800000, None)          # an open top is not a high
    assert C.span("$250,000") == (250000, None)
    with pytest.raises(ValueError):
        C.span("$3 million-$1 million")


def _blob(js: str) -> str:
    return f'<script src="data:text/javascript;base64,{base64.b64encode(js.encode()).decode()}"></script>'


def test_commission_revenue_share_reads_grouped_tables_and_conference_tables():
    sports = {"mens": {"Football": {"Quarterback": {"combined": "qb.svg"}},
                       "Basketball": {"All Positions": {"with": "bb_with.svg", "without": "bb_without.svg"}}}}
    cols = ["Conference", "$0 Amounts", "90th Percentile", "75th Percentile", "50th Percentile", "25th Percentile", "10th Percentile"]
    tables = {"qb.svg": {"title": "Football", "subtitle": "Quarterback", "basis": "Payments in calendar year 2026",
                         "groups": [{"label": "A4", "span": 2}, {"label": "Non-A4 (FCS)", "span": 1}], "columns": cols,
                         "rows": [["With $0 (n=370)", "$1,253,000", "$350,000", "$77,500", "$0", "$0"],
                                  ["Without $0 (n=263)", "$1,637,000", "$621,000", "$200,000", "$59,500", "$22,500"],
                                  ["Without $0 (n=74)", "-", "$26,000", "$15,000", "$5,000", "-"]]},
              "bb_with.svg": {"title": "Men's Basketball", "subtitle": "All Positions · With $0 Amounts", "basis": "b", "groups": None,
                              "columns": [cols[0], *cols[2:]], "rows": [["Big 12 Conference (n=248)", "$579,000", "$285,500", "$100,000", "$4,500", "$0"]]},
              "bb_without.svg": {"title": "Men's Basketball", "subtitle": "All Positions · Without $0 Amounts", "basis": "b", "groups": None,
                                 "columns": [cols[0], *cols[2:]], "rows": [["Big 12 Conference (n=200)", "$600,000", "$300,000", "$120,000", "$20,000", "$5,000"]]}}
    doc = _blob(f"const sportsData={json.dumps(sports)};const tablesData={json.dumps(tables)};const x=1;")
    rows = C.commission_revenue_share(doc)
    get = lambda **k: [r for r in rows if all(r[a] == b for a, b in k.items())]  # noqa: E731
    assert [r["dollars"] for r in get(sport="Football", group="A4", zeros="without")] == [1637000, 621000, 200000, 59500, 22500]
    assert get(group="A4", zeros="with", percentile=50)[0]["n"] == 370
    assert [(r["percentile"], r["dollars"]) for r in get(group="Non-A4 (FCS)")] == [(75, 26000), (50, 15000), (25, 5000)]      # a dash is no row
    assert get(sport="Basketball", zeros="with", percentile=90)[0] | {} == get(sport="Basketball", group="Big 12 Conference", n=248, percentile=90)[0]
    assert get(sport="Basketball", zeros="without", percentile=10)[0]["dollars"] == 5000


def test_commission_nil_reads_the_encoded_table():
    d = {"percentileLabels": ["90th", "75th", "50th", "25th", "10th"],
         "sports": [{"name": "Football", "horizons": [{"start": "2026-01-01", "end": "2026-11-30", "bands": [
             {"cut": "FBS: A4", "rows": [{"label": "Quarterback", "count": 207, "values": [1052428.0000000002, 317775.0, 77625.0, 11100.0, 1570.0]},
                                         {"label": "Punter", "count": 37, "values": [None, None, 2600.0, None, None]}]}]}]}]}
    doc = f'<script>window.TRANSPARENCY_DATA_B64="{base64.b64encode(json.dumps(d).encode()).decode()}";</script>'
    rows = C.commission_nil(doc)
    assert [(r["percentile"], r["dollars"]) for r in rows if r["position"] == "Quarterback"] == [(90, 1052428), (75, 317775), (50, 77625), (25, 11100), (10, 1570)]
    assert [(r["percentile"], r["dollars"], r["n"], r["group"]) for r in rows if r["position"] == "Punter"] == [(50, 2600, 37, "FBS: A4")]
    assert C.commission_nil("<p>nothing here</p>") == []


def test_survey_pages():
    espn26 = "<h2>Quarterbacks</h2><p>Typical range: $1 million-$3 million</p><p>Prose with $4 million to $5 million.</p><h2>Long-snappers</h2><p>Typical range: $10,000-$50,000</p><p>x</p>"
    assert [(r["position"], r["low"], r["high"]) for r in C.espn_typical(espn26, 2026)] == [("Quarterbacks", 1000000, 3000000), ("Long-snappers", 10000, 50000)]
    espn25 = "<p>Offensive tackle: $500,000-$1 million</p><p>Offensive guard/center: $300,000-$700,000</p><p>One GM said $600,000 to $700,000.</p>"
    assert [(r["position"], r["low"], r["high"]) for r in C.espn_listed(espn25, 2025)] == [("Offensive tackle", 500000, 1000000), ("Offensive guard/center", 300000, 700000)]
    cbs = ("<h3>Offensive Tackle</h3><p>High End:</p><p>&gt; $1 million</p><p>Average:</p><p>$500,000 to $1 million</p><p>Low End:</p><p>$300,000 to $500,000</p><p>Prose.</p>"
           "<h3>Cornerback</h3><p>High end:</p><p>$800,000 to &gt; $1 million</p><p>Average:</p><p>$400,000 to $700,000</p><p>Low end:</p><p>$150,000 to $350,000</p>"
           "<h3>Specialists</h3><p>General range:</p><p>$50,000 to $200,000</p><p>Solid starters will be in the $50,000 to $100,000 range.</p>")
    got = [(r["position"], r["tier"], r["low"], r["high"]) for r in C.cbs_tiers(cbs, 2026)]
    assert got == [("Offensive Tackle", "high", 1000000, None), ("Offensive Tackle", "average", 500000, 1000000), ("Offensive Tackle", "low", 300000, 500000),
                   ("Cornerback", "high", 800000, None), ("Cornerback", "average", 400000, 700000), ("Cornerback", "low", 150000, 350000),
                   ("Specialists", "typical", 50000, 200000)]


def test_relayed_budgets_take_a_team_once_and_ignore_prose():
    doc = "<p>1. Ohio State: $49M-$54M</p><p>6. Miami (Fla.): $44M-$50M</p><li>Miami: $44 million to $50 million </li><li>Boise State: $6 million to $10 million </li><p>One player: $2 million to $3 million a year, he said.</p>"
    assert [(r["team"], r["low"], r["high"]) for r in C.relayed_budgets(doc, 2026)] == [("Ohio State", 49000000, 54000000), ("Miami", 44000000, 50000000), ("Boise State", 6000000, 10000000)]


def _rows(name):
    with open(C.OUT / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_the_committed_tables_are_what_the_manifest_says_and_are_believable():
    manifest = json.loads((C.OUT / "sources.json").read_text(encoding="utf-8"))
    for name, m in manifest.items():
        assert hashlib.sha256((C.OUT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == m["sha256"], f"{name} was edited by hand: rerun the collector"
        assert len(_rows(name)) == m["rows"] and all(p.startswith("https://") for p in m["pages"])
    rev = _rows("commission_revenue_share.csv")
    by = {}
    for r in rev:
        by.setdefault((r["gender"], r["sport"], r["position"], r["group"], r["zeros"]), {})[int(r["percentile"])] = int(r["dollars"])
    for key, p in by.items():                                              # percentiles never fall as they rise
        v = [p[k] for k in sorted(p)]
        assert v == sorted(v), key
    qb, ol = by[("mens", "Football", "Quarterback", "A4", "without")], by[("mens", "Football", "Offensive Lineman", "A4", "without")]
    assert 100_000 <= qb[50] <= 500_000 and qb[90] > ol[90] and by[("mens", "Football", "Quarterback", "Non-A4 (FBS)", "without")][50] < qb[50]
    bands = _rows("survey_bands.csv")
    assert {(r["source"], r["cycle"]) for r in bands} == {("ESPN", "2025"), ("ESPN", "2026"), ("CBS Sports", "2026")}
    assert all(10_000 <= int(r["low"]) <= 5_000_000 and (not r["high"] or int(r["high"]) >= int(r["low"])) and r["published"] for r in bands)
    assert "team_budgets.csv" not in manifest and not (C.OUT / "team_budgets.csv").exists()       # a publisher's whole table: private


def test_the_saved_reports():
    athletic = """                    SCHOOL  $10M  $20M  $30M  $40M  $50M            EST. BUDGET
https://archive.example/page                                  5/13
12/15/26, 11:15 AM          Does your college football roster cost $8M or $50M?
                    Ohio State 6                                    $49-54M
                    Texas A&M 9                                     $45-50M
                    Mississippi St.                                 $25-30M
                                                                    $20-24M
                    California
                    Boston College                                  $8-13M
                    The numbers here refer to the amount of money a school had
                    At least 50% (7 teams) $37-41M
"""
    assert [(r["team"], r["low"], r["high"]) for r in C.athletic_budgets(athletic, 2026)] == [
        ("Ohio State", 49000000, 54000000), ("Texas A&M", 45000000, 50000000), ("Mississippi St.", 25000000, 30000000),
        ("California", 20000000, 24000000), ("Boston College", 8000000, 13000000)]
    assert C.athletic_budgets("nothing like the table", 2026) == []
    od = """  + Percentage of Rev-Share Pool Allocated
  QB
  16.9%  Leavitt  Mestemaker
  8.9%
  15.4%
More than $1M  1.5% +5X  Cam  Nick
$999K to $500K 4.4% +7X  TE
  4.5%
$499K to $100K 25.2% +3X  OL
  14.2%
$99K to $50K  16.9% +2X  DL
  13.7%
$49K to $10K  30.5% +2X  LB
  11.9%  Robert  Austin
 Less than $10K 21.5% -3X  DB
  13.0%
*Rev-share allocation data from a tool  K/P  Ashton
30, 2025. NIL compensation data is based on  1.5%
30, 2025. Data is not representative of the latest offers.
"""
    rows = C.opendorse_shares(od, 2025)
    assert [(r["label"], r["percent"]) for r in rows if r["kind"] == "share of revenue-share pool"] == list(zip(C.SHARE_POSITIONS, [16.9, 8.9, 15.4, 4.5, 14.2, 13.7, 11.9, 13.0, 1.5], strict=True))
    assert [(r["label"], r["percent"]) for r in rows if r["kind"] == "share of players by income"][:2] == [("More than $1M", 1.5), ("$999K to $500K", 4.4)]
    with pytest.raises(ValueError):                                       # a share missing: refuse, do not guess which
        C.opendorse_shares(od.replace("  8.9%\n", ""), 2025)


def test_the_committed_shares():
    shares = {r["label"]: float(r["percent"]) for r in _rows("opendorse_shares.csv") if r["kind"] == "share of revenue-share pool"}
    assert list(shares) == C.SHARE_POSITIONS and 99 <= sum(shares.values()) <= 101 and max(shares, key=shares.get) == "QB"
