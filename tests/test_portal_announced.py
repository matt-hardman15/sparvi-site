"""PORTAL-ANNOUNCED: the announced-transfers reader (ingest/cfb/announced.py) and how the board adds those players to
CFBD's portal entries. No network: the page is a small hand-built copy of the source's shape."""
import json

import pandas as pd
import pytest
import yaml

from cfb.portal import board as B
from cfb.portal import freeze as F
from ingest.cfb import announced as A
from sparvi.config import ROOT


def page(players, count=None):
    lst = [{"player": {"key": k, "firstName": f, "lastName": x, "fullName": f"{f} {x}", "position": {"abbr": pos}},
            "status": {"type": kind, "date": f"{day}T09:00:00", "transferEntered": f"{day}T09:00:00", "transferWithdrawn": gone,
                       "transferredAsset": {"name": school} if school else None},
            "rating": {"rating": 99, "stars": 5}, "nilValue": 1}
           for k, f, x, pos, school, kind, day, gone in players]
    data = {"props": {"pageProps": {"list": lst, "pagination": {"count": len(lst) if count is None else count}}}}
    return f'<html><script id="__NEXT_DATA__" type="application/json">{json.dumps(data)}</script></html>'


QB = [(1, "Al", "Arm", "QB", "Miami (FL)", "Expected", "2026-11-24", None),
      (2, "Bo", "Back", "QB", "Troy", "Entered", "2026-11-25", None),
      (3, "Cy", "Stay", "QB", "Rice", "Expected", "2026-11-20", "2026-11-28T10:00:00"),
      (4, "No", "School", "QB", None, "Expected", "2026-11-20", None)]


def test_parse_keeps_facts_only_and_maps_statuses():
    rows, count = A.parse(page(QB), 2027)
    assert count == 4 and [r["source_id"] for r in rows] == ["1", "2", "3"], "a player with no school to leave is skipped"
    assert rows[0] == {"season": 2027, "source": "on3", "source_id": "1", "firstName": "Al", "lastName": "Arm", "position": "QB",
                       "origin": "Miami", "status": "announced", "announced": "2026-11-24", "withdrawn": None}
    assert [r["status"] for r in rows] == ["announced", "entered", "withdrawn"] and rows[2]["withdrawn"] == "2026-11-28"
    assert set(rows[0]) == set(A.COLUMNS), "no ratings or valuations are kept"
    with pytest.raises(A.SourceChanged, match="unknown status"):
        A.parse(page([(9, "X", "Y", "QB", "Troy", "Rumored", "2026-11-24", None)]), 2027)
    with pytest.raises(A.SourceChanged):
        A.parse("<html>Attention Required</html>", 2027)


def test_frame_matches_the_contract():
    spec = yaml.safe_load((ROOT / "contracts" / "cfb_ingest.yml").read_text(encoding="utf-8"))["tables"]["announced"]
    df = A.frame(A.parse(page(QB), 2027)[0])
    assert list(df.columns) == list(spec["columns"]) and not df.duplicated(spec["key"]).any()
    assert all(df[c].notna().all() for c in spec["max_null"])


def test_pull_is_a_union_that_keeps_the_first_date_and_survives_a_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "OUT", tmp_path)
    monkeypatch.setattr(A, "MANUAL", tmp_path / "none.csv")
    by_pos = {pos: page([]) for pos in A.POSITIONS} | {"QB": page(QB[:2])}      # one request a position, defenders' included
    get = lambda url: by_pos[url.rsplit("=", 1)[1]]  # noqa: E731
    s = A.pull(2027, get=get, pause=0)
    assert (s["rows"], s["new"], s["missed"], s["error"]) == (2, 2, 0, None)
    # The next day: player 1 has entered (the source moves its date), player 2 has scrolled off the page, 5 is new,
    # and the source counts one more than it shows.
    by_pos["QB"] = page([(1, "Al", "Arm", "QB", "Miami (FL)", "Entered", "2026-12-02", None),
                         (5, "Di", "New", "QB", "Rice", "Expected", "2026-12-01", None)], count=4)
    s = A.pull(2027, get=get, pause=0)
    df = pd.read_parquet(tmp_path / "announced_2027.parquet").set_index("source_id")
    assert s["rows"] == 3 and s["new"] == 1 and s["missed"] == 1
    assert df.loc["1", "status"] == "entered" and df.loc["1", "announced"] == "2026-11-24", "the first announcement date is kept"
    assert df.loc["2", "status"] == "entered", "a player no longer on the page keeps his last status"

    def refused(url):
        raise OSError("HTTP Error 403: Forbidden")
    s = A.pull(2027, get=refused, pause=0)
    assert "403" in s["error"] and len(pd.read_parquet(tmp_path / "announced_2027.parquet")) == 3, "the last table is kept"


def test_manual_rows_are_added(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "OUT", tmp_path)
    m = tmp_path / "manual.csv"
    m.write_text("# by hand\nseason,source_id,firstName,lastName,position,origin,status,announced,withdrawn\n"
                 "2027,ed-hand-rice,Ed,Hand,WR,Rice,announced,2026-11-30,\n2026,old,Old,Row,WR,Rice,announced,2025-12-01,\n", encoding="utf-8")
    monkeypatch.setattr(A, "MANUAL", m)
    A.pull(2027, get=lambda url: page([]), pause=0)
    df = pd.read_parquet(tmp_path / "announced_2027.parquet")
    assert df[["source", "source_id", "lastName"]].values.tolist() == [["manual", "ed-hand-rice", "Hand"]]


def _portal(rows):
    return pd.DataFrame(rows, columns=["season", "firstName", "lastName", "position", "origin", "destination", "transferDate",
                                       "rating", "stars", "eligibility"])


def test_announced_players_join_the_entries_once_and_not_after_withdrawing():
    ann = A.frame(A.parse(page(QB + [(6, "Late", "Word", "QB", "Rice", "Expected", "2026-12-05", None)]), 2027)[0])
    cfbd = _portal([(2027, "Bo", "Back", "QB", "Troy", "Rice", "2026-11-26T05:00:00.000Z", 0.9, 4.0, "Immediate")])
    out, added, first = B.with_announced(cfbd, ann, 2027, "2026-11-30")
    assert out["lastName"].tolist() == ["Back", "Arm"], "CFBD's row for a listed player; withdrawn and not-yet-announced left out"
    assert out.loc[0, "destination"] == "Rice" and out.loc[1, "transferDate"] == "2026-11-24T00:00:00.000Z"
    assert pd.isna(out.loc[1, "rating"]) and pd.isna(out.loc[1, "destination"])
    assert added == {"al arm": "announced"} and first["bo back"] == "2026-11-25"
    # Before anyone is in CFBD's file, and with nobody announced.
    assert len(B.with_announced(_portal([]), ann, 2027, "2026-11-30")[0]) == 2
    same, added, _ = B.with_announced(cfbd, ann.iloc[0:0], 2027, "2026-11-30")
    assert same is cfbd and added == {}


def test_the_ledger_board_is_built_without_announced_players(monkeypatch):
    """The site's board lists announced players; the forecast record's lists stay CFBD's entries alone."""
    assert B.UpcomingLoader(2027, announced=False).announced is False and B.UpcomingLoader(2027).announced is True
    from types import SimpleNamespace

    from cfb.portal import export as X
    built = []
    site = {"players": pd.DataFrame({"unfiled": [True, False]}), "programs": []}
    monkeypatch.setattr(X, "windows", lambda day, require_entries=False: [(2027, day)])
    monkeypatch.setattr(X, "export", lambda t, d: {"window": t, "result": site})
    monkeypatch.setattr(X, "write_index", lambda done: None)
    monkeypatch.setattr(F.B, "build", lambda t, d, announced=True: built.append(announced) or {"players": pd.DataFrame(), "programs": []})
    monkeypatch.setattr(F.ledger, "read", lambda *a: ([], None))
    monkeypatch.setattr(F, "records", lambda res, *a: [])
    monkeypatch.setattr(F, "cfb", lambda: SimpleNamespace(season=2026))
    assert F.main() == 0 and built == [False]


def test_a_defender_who_has_only_announced_is_listed_as_announced_with_his_day():
    """DEF-ANNOUNCED: the defenders' list reads the same loader marks as the board. Announced and not yet seen in the
    portal: status and day, no filing date. Seen in the portal by the tracker before the source lists him: a portal
    entry with no filing date. In the source's own entries: a portal entry."""
    from cfb.portal import defense as DF
    added, first = {"al arm": "announced", "ed early": "entered"}, {"al arm": "2026-11-24", "ed early": "2026-11-20", "bo back": "2026-11-25"}
    assert DF.listed_as("Al", "Arm", added, first) == (True, {"st": "announced", "ann": "2026-11-24"})
    assert DF.listed_as("Ed", "Early", added, first) == (True, {"st": "portal"})
    assert DF.listed_as("Bo", "Back", added, first) == (False, {"st": "portal"})
    assert DF.listed_as("Bo", "Back", {}, {}) == (False, {"st": "portal"})               # a loader that adds nobody
    assert set(A.POSITIONS) >= {"QB", "RB", "WR", "TE"} | set(DF.GROUP_OF)               # every listed position is read from the wire


def test_a_hand_row_corrects_or_leaves_out_one_of_the_wires_rows(tmp_path, monkeypatch):
    """Dec 8 2026: the wire's name for a player differed from the roster's and he was linked to another man of that
    name. A hand row naming the wire's id replaces the fields it fills, or leaves the row out; it is never a player of
    its own, it holds on every later pull, and it is applied even when the source refuses."""
    monkeypatch.setattr(A, "OUT", tmp_path)
    monkeypatch.setattr(A, "MANUAL", tmp_path / "none.csv")
    by_pos = {pos: page([]) for pos in A.POSITIONS} | {"QB": page(QB[:2])}
    get = lambda url: by_pos[url.rsplit("=", 1)[1]]  # noqa: E731
    A.pull(2027, get=get, pause=0)
    before = pd.read_parquet(tmp_path / "announced_2027.parquet").set_index("source_id")
    m = tmp_path / "manual.csv"
    m.write_text("season,source_id,firstName,lastName,position,origin,status,announced,withdrawn\n"
                 "2027,on3:1,Albert,,,,,,\n2027,on3:2,,,,,not_listed,,\n2026,on3:1,Wrong,Window,,,,,\n", encoding="utf-8")
    monkeypatch.setattr(A, "MANUAL", m)

    def refused(url):
        raise OSError("HTTP Error 403: Forbidden")
    for g in (refused, get, get):
        s = A.pull(2027, get=g, pause=0)
        df = pd.read_parquet(tmp_path / "announced_2027.parquet").set_index("source_id")
        assert list(df.index) == ["1"] and s["rows"] == 1 and set(df["source"]) == {"on3"}
        assert df.loc["1", "firstName"] == "Albert"
        assert df.loc["1", ["lastName", "position", "origin", "status", "announced"]].tolist() == \
            before.loc["1", ["lastName", "position", "origin", "status", "announced"]].tolist()


def test_the_hand_corrections_on_file_name_a_wire_id_and_a_reason():
    """Every correction row in the committed file is explained in a comment beside it."""
    text = A.MANUAL.read_text(encoding="utf-8")
    rows = pd.read_csv(A.MANUAL, dtype=str, comment="#")
    fixes = rows[rows["source_id"].str.startswith(A.FIX)]
    assert len(fixes) == fixes["source_id"].nunique()
    for i in fixes["source_id"]:
        assert i[len(A.FIX):].isdigit() and f"# {i} " in text, i
