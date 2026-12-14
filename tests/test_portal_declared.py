"""PORTAL-DECLARED: the draft-declarations reader (ingest/cfb/declared.py). No network: the pages are small hand-built
copies of the sources' shapes."""
import pandas as pd
import pytest
import yaml

from ingest.cfb import declared as D
from sparvi.config import ROOT

HEADS = ["Player", "Status", "PosPosition", "School", "Class", "Announced, sorted descending", "RankPFN Big Board Rank",
         "ScoreProspect Score", "Reason", "Source"]


def tracker(players, year=2027):
    def row(name, slug, kind, pos, school, cls, day):
        who = f'<a href="https://example.test/players/{slug}/draft">{name}</a>' if slug else name
        return (f'<tr><td><div><img alt=""/><div>{who}<div>{kind} · {day}</div><div><span>Reason: </span>Projected first-round pick'
                f"</div></div></div></td><td>{kind}</td><td>{pos}</td><td><span><img alt=\"\"/><span>{school}</span></span></td>"
                f'<td>{cls}</td><td>{day}</td><td><a aria-label="{name}: #9 on the board" href="/board">#9</a></td><td>88.1</td>'
                f'<td>Projected first-round pick</td><td><a href="https://example.test/post">Report</a></td></tr>')
    head = "".join(f'<th scope="col"><button><span>{h}</span></button></th>' for h in HEADS)
    other = "<table><thead><tr><th>Rank</th><th>Player</th><th>School</th></tr></thead><tbody><tr><td>1</td><td>Top Name</td><td>Texas</td></tr></tbody></table>"
    return (f"<html><h1>{year} NFL Draft Declarations</h1>{other}<table><thead><tr>{head}</tr></thead><tbody>"
            + "".join(row(*p) for p in players) + "</tbody></table></html>")


def second(schools, year=2027):
    body = "".join(f"<h4>{s}</h4> <ul>" + "".join(f'<li><a href="https://example.test/x">{p}</a></li>' for p in ps) + "</ul>"
                   for s, ps in schools)
    return f"<html><h4>NOT A SCHOOL</h4><ul><li>Menu, item</li></ul><h2>Prospects who intend to enter the {year} NFL Draft</h2>{body}</html>"


ROWS = [("Al Arm", "al-arm", "Declared", "QB", "Miami (FL)", "RS So.", "Dec. 12, 2026"),
        ("Bo Back Jr.", "", "Declared", "RB", "Troy", "Sr.", "Sept. 3, 2026"),
        ("Cy Stay", "cy-stay", "Returning", "WR", "Rice", "Jr.", "Nov. 30, 2026"),
        ("Di Bowl", "di-bowl", "All-Star Invite", "TE", "Rice", "Sr.", "Dec. 1, 2026")]
CHECK = [("MIAMI", ["Al Arm, QB"]), ("LSU", ["Ed Only, LB"]), ("TEXAS A&M", ["Fy Kick, K"])]


def test_parse_keeps_facts_only_and_maps_statuses():
    rows = D.parse(tracker(ROWS), 2027)
    assert [r["source_id"] for r in rows] == ["al-arm", "bo-back-jr-troy", "cy-stay"], "an all-star invitation is not a decision"
    assert rows[0] == {"season": 2027, "source": "pfn", "source_id": "al-arm", "name": "Al Arm", "position": "QB", "school": "Miami",
                       "class_year": "RS So.", "status": "declared", "announced": "2026-12-12"}
    assert rows[1]["announced"] == "2026-09-03" and rows[2]["status"] == "returning"
    assert set(rows[0]) == set(D.COLUMNS), "no rank, score or reason is kept"
    with pytest.raises(D.SourceChanged, match="unknown status"):
        D.parse(tracker([("X Y", "x-y", "Rumored", "QB", "Troy", "Jr.", "Dec. 1, 2026")]), 2027)
    with pytest.raises(D.SourceChanged, match="different shape"):
        D.parse(tracker([("X Y", "x-y", "Declared", "QB", "Troy", "Jr.", "last week")]), 2027)
    with pytest.raises(D.SourceChanged, match="not the 2028"):
        D.parse(tracker(ROWS), 2028)
    with pytest.raises(D.SourceChanged, match="no declarations table"):
        D.parse("<html>2027 NFL Draft: Attention Required</html>", 2027)


def test_second_list_reads_school_headings_and_names():
    rows = D.parse_check(second(CHECK), 2027)
    assert [(r["name"], r["position"], r["school"]) for r in rows] == [("Al Arm", "QB", "Miami"), ("Ed Only", "LB", "LSU"),
                                                                        ("Fy Kick", "K", "Texas A&M")]
    assert all(r["source"] == "nfl" and r["status"] == "declared" and r["announced"] is None for r in rows)
    with pytest.raises(D.SourceChanged):
        D.parse_check(second(CHECK), 2028)
    with pytest.raises(D.SourceChanged, match="no players"):
        D.parse_check(second([]), 2027)


def test_frame_matches_the_contract():
    spec = yaml.safe_load((ROOT / "contracts" / "cfb_ingest.yml").read_text(encoding="utf-8"))["tables"]["declared"]
    df = D.frame(D.parse(tracker(ROWS), 2027) + D.parse_check(second(CHECK), 2027))
    assert list(df.columns) == list(spec["columns"]) == D.COLUMNS
    assert not df.duplicated(spec["key"]).any() and all(df[c].notna().all() for c in spec["max_null"])


def test_only_the_tracker_and_hand_rows_count_and_the_lists_are_compared():
    df = D.frame(D.parse(tracker(ROWS), 2027) + D.parse_check(second(CHECK), 2027))
    assert list(D.leaving(df)["name"]) == ["Al Arm", "Bo Back Jr."], "a returning player and a name on the second list alone do not count"
    assert D.disagreements(df) == {"tracker_only": ["Bo Back Jr. (Troy)"], "check_only": ["Ed Only (LSU)", "Fy Kick (Texas A&M)"]}
    hand = {"season": 2027, "source": "manual", "source_id": "ed-only-lsu", "name": "Ed Only", "position": "LB", "school": "LSU",
            "class_year": None, "status": "declared", "announced": "2026-12-13"}
    both = D.frame(pd.concat([df, D.frame([hand])], ignore_index=True))
    assert "Ed Only" in set(D.leaving(both)["name"]) and D.disagreements(both)["check_only"] == ["Fy Kick (Texas A&M)"]


def pulled(tmp_path, monkeypatch, pages, hand=None):
    monkeypatch.setattr(D, "OUT", tmp_path)
    monkeypatch.setattr(D, "MANUAL", tmp_path / "declared_manual.csv")
    if hand is not None:
        (tmp_path / "declared_manual.csv").write_text("# note\nseason,source_id,name,position,school,class_year,status,announced\n" + hand,
                                                      encoding="utf-8")

    def get(url):
        page = pages["tracker" if url == D.TRACKER else "check"]
        if isinstance(page, Exception):
            raise page
        return page
    return D.pull(2027, get=get, pause=0)


def test_pull_is_a_union_and_takes_up_a_reversed_decision(tmp_path, monkeypatch):
    s = pulled(tmp_path, monkeypatch, {"tracker": tracker(ROWS), "check": second(CHECK)})
    assert s["error"] is None and s["check_error"] is None and s["declared"] == 2 and s["rows"] == 6
    assert s["tracker_only"] == ["Bo Back Jr. (Troy)"]
    # Al Arm changes his mind; Bo Back leaves the page: Al stops counting, Bo keeps his last row.
    later = [("Al Arm", "al-arm", "Returning", "QB", "Miami (FL)", "RS So.", "Dec. 20, 2026")] + ROWS[2:]
    s = pulled(tmp_path, monkeypatch, {"tracker": tracker(later), "check": second(CHECK)})
    df = pd.read_parquet(tmp_path / "declared_2027.parquet")
    assert list(D.leaving(df)["name"]) == ["Bo Back Jr."] and s["new"] == 0
    assert df.loc[df["source_id"] == "al-arm", "status"].item() == "returning"


def test_a_refused_tracker_keeps_the_table_and_a_refused_second_list_only_drops_the_check(tmp_path, monkeypatch):
    pulled(tmp_path, monkeypatch, {"tracker": tracker(ROWS), "check": second(CHECK)})
    before = pd.read_parquet(tmp_path / "declared_2027.parquet")
    s = pulled(tmp_path, monkeypatch, {"tracker": OSError("403"), "check": second(CHECK)})
    assert "403" in s["error"] and pd.read_parquet(tmp_path / "declared_2027.parquet").equals(before)
    s = pulled(tmp_path, monkeypatch, {"tracker": tracker(ROWS), "check": D.SourceChanged("moved")})
    assert s["error"] is None and "moved" in s["check_error"] and s["declared"] == 2 and s["check_only"] == []


def test_hand_rows_add_correct_and_leave_out(tmp_path, monkeypatch):
    hand = ("2027,gy-hand-rice,Gy Hand,S,Rice,Jr.,declared,2026-12-11\n"
            "2027,pfn:al-arm,,,,,not_listed,\n"
            "2027,pfn:cy-stay,Cyrus Stay,,,,declared,2026-12-14\n"
            "2026,old-row,Old Row,QB,Rice,Sr.,declared,2025-12-11\n")
    s = pulled(tmp_path, monkeypatch, {"tracker": tracker(ROWS), "check": second(CHECK)}, hand)
    df = pd.read_parquet(tmp_path / "declared_2027.parquet")
    assert sorted(D.leaving(df)["name"]) == ["Bo Back Jr.", "Cyrus Stay", "Gy Hand"] and s["declared"] == 3
    assert "al-arm" not in set(df["source_id"]) and "old-row" not in set(df["source_id"])
    # A correction does not wait for the source to answer.
    (tmp_path / "declared_manual.csv").write_text("season,source_id,name,position,school,class_year,status,announced\n"
                                                  "2027,pfn:cy-stay,,,,,not_listed,\n", encoding="utf-8")
    monkeypatch.setattr(D, "MANUAL", tmp_path / "declared_manual.csv")
    s = D.pull(2027, get=lambda url: (_ for _ in ()).throw(OSError("down")), pause=0)
    assert s["error"] and "cy-stay" not in set(pd.read_parquet(tmp_path / "declared_2027.parquet")["source_id"])


def test_committed_hand_file_is_well_formed():
    m = pd.read_csv(D.MANUAL, dtype=str, comment="#")
    assert list(m.columns) == [c for c in D.COLUMNS if c != "source"]
    assert m["status"].isin(["declared", "returning", D.NOT_LISTED]).all()
