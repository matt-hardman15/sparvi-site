"""PORTAL-LINK: the players linked to a roster by name alone are listed, and the standing test fails while a published
one has not been reviewed (cfb/portal/links.py, plausibility/cfb.py `portal_links`)."""
import json

import pandas as pd

import plausibility.cfb as pc
from cfb.portal import links as LK
from plausibility.common import Suite

T = 2027
REV = pd.DataFrame([["Southeastern State", "SE State", "", "the wire's name for the school"],
                    ["Old School", "New School", "7", "the entry names a school he left"]],
                   columns=["entry_school", "roster_school", "player_id", "reason"])


class FakeLoader:
    """The two tables the listing reads: window T's entries and the rosters of the two seasons before."""
    def __init__(self, portal, rosters):
        self.frames = {f"players_portal_{T}": portal} | {f"players_roster_{s}": r for s, r in rosters.items()}

    def load(self, table, as_of, columns=None):
        return self.frames[table]


def roster(rows):
    return pd.DataFrame(rows, columns=["id", "firstName", "lastName", "team", "position"])


def entries(rows):
    return pd.DataFrame([{"season": T, "firstName": f, "lastName": x, "position": pos, "origin": o, "destination": None,
                          "transferDate": d, "rating": None, "stars": None} for f, x, pos, o, d in rows])


def test_the_listing_is_the_entries_placed_by_name_alone_with_both_schools():
    """A player on his own school's roster is not listed, nor one with no roster player of his name, nor an entry
    filed after the date; the one linked across schools is, with what each source says of him. Since the rule itself
    checks such a link (cfb/fit/portal.py `plausible`), a man at another school and another position is no longer
    linked at all, so he is not listed either."""
    r = roster([[1, "Al", "Adams", "Purdue", "DE"], [2, "Cal", "Smith", "SE State", "DE"], [3, "Hank", "Brown", "Iowa", "QB"],
                [4, "Tim", "Late", "Ohio", "WR"]])
    L = FakeLoader(entries([["Al", "Adams", "EDGE", "Purdue", "2026-12-01T00:00:00.000Z"],
                            ["Cal", "Smith", "EDGE", "Purdue", "2026-12-02T00:00:00.000Z"],
                            ["Hank", "Brown", "WR", "Sioux Falls", "2026-12-03T00:00:00.000Z"],
                            ["No", "Body", "WR", "Sioux Falls", "2026-12-03T00:00:00.000Z"],
                            ["Tim", "Late", "WR", "Ohio U", "2026-12-20T00:00:00.000Z"]]), {T - 2: r.iloc[:0], T - 1: r})
    got = LK.by_name_alone(L, T, "2026-12-08")
    assert got.to_dict("records") == [
        {"player_id": "2", "name": "Cal Smith", "position": "EDGE", "entry_school": "Purdue", "roster_school": "SE State", "roster_position": "DE"}]
    assert LK.by_name_alone(FakeLoader(entries([]).reindex(columns=["season", "firstName", "lastName", "position", "origin", "transferDate"]),
                                       {T - 2: r, T - 1: r}), T, "2026-12-08").empty


def rows(*r):
    return pd.DataFrame(list(r), columns=LK.COLUMNS)


def test_a_published_player_linked_by_name_alone_needs_a_reviewed_row():
    spelled = ["5", "Evan Aubrey", "EDGE", "Southeastern State", "SE State", "DE"]
    moved = ["7", "Reese Mooney", "QB", "Old School", "New School", "QB"]
    wrong = ["9", "Cal Smith", "EDGE", "Purdue", "SE State", "RB"]
    assert LK.unreviewed(rows(spelled, moved), {"5", "7"}, REV) == ([], 2)
    bad, n = LK.unreviewed(rows(spelled, moved, wrong), {"5", "7", "9"}, REV)
    assert n == 3 and len(bad) == 1 and "Cal Smith" in bad[0] and "Purdue" in bad[0] and "SE State" in bad[0]
    assert LK.unreviewed(rows(wrong), {"5"}, REV) == ([], 0)                         # not published: nothing on the site says it
    # a player's row is his alone: another man between the same two schools is not covered by it
    assert len(LK.unreviewed(rows(["8", "Someone Else", "QB", "Old School", "New School", "QB"]), {"8"}, REV)[0]) == 1
    # ... and a school's spellings cover one direction only
    assert len(LK.unreviewed(rows(["5", "Evan Aubrey", "EDGE", "SE State", "Southeastern State", "DE"]), {"5"}, REV)[0]) == 1


def test_every_reviewed_row_on_file_has_two_schools_and_a_reason():
    rev = LK.reviewed()
    assert len(rev) and not rev.duplicated(["entry_school", "roster_school", "player_id"]).any()
    for r in rev.itertuples():
        assert r.entry_school and r.roster_school and r.entry_school != r.roster_school, r
        assert len(r.reason) >= 20 and (not r.player_id or r.player_id.isdigit()), r


def test_the_standing_test_fails_on_an_unreviewed_published_player(tmp_path, monkeypatch):
    """On a copy of the site's files with one board player linked by name alone: covered by the reviewed list it
    passes, not covered it fails and names him, and where the raw tables are missing it is recorded as not run."""
    d = tmp_path / "site/data/cfb/portal"
    d.mkdir(parents=True)
    (d / "index.json").write_text(json.dumps({"windows": [{"window": T, "players": 2, "as_of": "2026-12-08"},
                                                           {"window": 2026, "players": 9, "as_of": "2026-05-01"}]}), encoding="utf-8")
    (d / f"board_{T}.json").write_text(json.dumps({"players": [{"id": "9"}, {"id": "1"}]}), encoding="utf-8")
    (d / f"defense_{T}.json").write_text(json.dumps({"players": [{"id": 5}]}), encoding="utf-8")
    asked = []

    def run(listed, tables=()):
        monkeypatch.setattr(LK, "tables", lambda L, t: list(tables))
        monkeypatch.setattr(LK, "by_name_alone", lambda L, t, as_of: (asked.append((t, as_of)), rows(*listed))[1])
        monkeypatch.setattr(LK, "reviewed", lambda: REV)
        s = Suite("cfb", tmp_path)
        pc.portal_links(s)
        (r,) = s.results
        assert r["name"] == pc.LINKS
        return r

    ok = run([["5", "Evan Aubrey", "EDGE", "Southeastern State", "SE State", "DE"]])
    assert ok["ok"] is True and "1 of 3" in ok["detail"] and asked == [(T, "2026-12-08")]      # the window before LINKS_FROM is not read
    assert "none held" in ok["detail"]
    # PORTAL-LINK-HOLD: an unreviewed link to a player who is not published was left out by the link: listed, not a failure
    held = run([["5", "Evan Aubrey", "EDGE", "Southeastern State", "SE State", "DE"], ["77", "Lou Park", "WR", "Hill U", "Lake U", "WR"]])
    assert held["ok"] is True and "1 held until reviewed" in held["detail"] and "Lou Park" in held["detail"]
    bad = run([["9", "Cal Smith", "EDGE", "Purdue", "SE State", "RB"]])
    assert bad["ok"] is False and "Cal Smith" in bad["detail"]
    assert run([], tables=[tmp_path / "no_such.parquet"])["ok"] is None
