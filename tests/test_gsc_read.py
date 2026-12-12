"""GSC-6: the monthly Search Console read (scripts/gsc_read.py), on a made-up export in Search Console's format."""
import io
import zipfile

from scripts import gsc_read as G

QUERIES = """﻿Top queries,Clicks,Impressions,CTR,Position
hank brown leaving iowa,0,101,0%,9
cornell basketball,0,102,0%,8.1
sparvi,20,40,50%,1.2
data trust,0,235,0%,35.8
"""
PAGES = """Top pages,Clicks,Impressions,CTR,Position
https://sparvi.io/cbb/teams/syracuse/,6,352,1.7%,8
https://sparvi.io/cbb/teams/cornell/,0,200,0%,10
https://sparvi.io/cfb/players/hank-brown-5089314/,8,461,1.74%,8.2
https://sparvi.io/,30,1000,3%,2
https://sparvi.io/nfl/tools/team-efficiency.html,12,356,3.37%,23.8
https://sparvi.io/glossary/data-trust,0,521,0%,30
https://sparvi.io/blog/best-data-observability-tools,1,"1,600",0.06%,20
https://sparvi.io/cfb/title-game-loss/,5,246,2.03%,5.8
"""


def write(tmp_path, as_zip):
    if as_zip:
        f = tmp_path / "export.zip"
        with zipfile.ZipFile(f, "w") as z:
            z.writestr("Queries.csv", QUERIES)
            z.writestr("Pages.csv", PAGES)
            z.writestr("Dates.csv", "Date,Clicks\n")
        return f
    (tmp_path / "Queries.csv").write_text(QUERIES, encoding="utf-8")
    (tmp_path / "Pages.csv").write_text(PAGES, encoding="utf-8")
    return tmp_path


def test_groups_lists_and_leftovers(tmp_path):
    for as_zip in (False, True):
        out = io.StringIO()
        d = tmp_path / str(as_zip)
        d.mkdir()
        r = G.read(write(d, as_zip), out=out)
        g = r["groups"]
        assert g["/cbb/teams/*"]["n"] == 2 and g["/cbb/teams/*"]["impr"] == 552 and g["/cbb/teams/*"]["clicks"] == 6
        assert abs(g["/cbb/teams/*"]["pos"] - (8 * 352 + 10 * 200) / 552) < 1e-9          # weighted by impressions
        assert g["home and hubs"]["n"] == 1 and g["tools"]["n"] == 1 and g["other (articles, learn, indexes)"]["n"] == 1
        assert r["old"]["n"] == 2 and r["old"]["impr"] == 2121 and r["old"]["clicks"] == 1       # "1,600" read as a number
        assert [x["key"] for x in r["noclick"]] == ["cornell basketball", "hank brown leaving iowa"]   # 4-15, no clicks
        assert [x["key"].split("sparvi.io")[1] for x in r["gain"]] == ["/cfb/players/hank-brown-5089314/", "/cbb/teams/syracuse/",
                                                                       "/cbb/teams/cornell/"]   # under 2% CTR; not the old pages
        text = out.getvalue()
        assert "By page group" in text and "/glossary/data-trust" in text and "cornell basketball" in text
