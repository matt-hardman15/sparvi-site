"""GSC-1: a player who leaves the portal board keeps his page (cfb/portal/departed.py, site/build/cfb_players.py), on a
synthetic board (no real player data)."""
from __future__ import annotations

import json
import re

import pytest

from cfb.portal import departed as D
from cfb.portal import players as P
from tests.test_cfb_player_pages import CP, _player, _site


def _board(tmp_path, players):
    data = _site(tmp_path, players)
    P.register_urls(data / "player_urls.json", players)
    return data


def _leave(data, ids):
    f = data / "portal" / "players_2027.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    d["players"] = [p for p in d["players"] if p["id"] not in ids]
    f.write_text(json.dumps(d), encoding="utf-8")


def _archive(tmp_path, before, data, archive=None, wd=None, ex=None):
    a = D.update(before, D.have(data), archive or {}, wd or {}, ex or {})
    (data / "portal" / D.ARCHIVE.name).write_text(json.dumps(a), encoding="utf-8")
    return a


def test_a_player_who_leaves_is_kept_without_the_portal_parts_and_the_archive_only_grows(tmp_path):
    data = _board(tmp_path, [_player(), _player(id="102", name="Stays Put")])
    before = D.have(data)
    _leave(data, {"101"})
    a = _archive(tmp_path, before, data)
    [x] = a["players"]
    assert (x["id"], x["kind"], x["window"], x["status"], x["date"], x["as_of"]) == ("101", "off", 2027, "not_listed", "2026-12-04", "2026-12-04")
    assert not {"best", "sim", "val", "yds"} & set(x["record"]) and all("proj" not in c for c in x["record"]["profile"])
    assert x["record"]["seasons"] == _player()["seasons"] and "fit" not in a["heads"]["off:2027"]
    # A rerun on the same files adds nothing; one who comes back and leaves again gets a second entry, read as his newest.
    assert D.update(D.have(data), D.have(data), a, {}, {}) == a
    again = D.update(before, D.have(data), a, {}, {})
    assert [y["id"] for y in again["players"]] == ["101", "101"] and again["players"][0] == x


def test_withdrew_only_where_a_hand_row_says_so_with_a_date(tmp_path):
    data = _board(tmp_path, [_player(), _player(id="102", name="Pat Example")])
    before = D.have(data)
    _leave(data, {"101", "102"})
    csv = tmp_path / "manual.csv"
    csv.write_text("# a comment\nseason,source_id,firstName,lastName,position,origin,status,announced,withdrawn\n"
                   "2027,,Pat,Example,,,withdrawn,,2026-12-09\n2027,,Sam,O'Neal Jr.,,,withdrawn,,\n", encoding="utf-8")
    a = _archive(tmp_path, before, data, wd=D.withdrawals(csv))
    assert {x["id"]: (x["status"], x["date"]) for x in a["players"]} == {"101": ("not_listed", "2026-12-04"), "102": ("withdrew", "2026-12-09")}


def test_a_wrong_man_is_never_kept_and_his_address_goes_where_the_exclusion_says(tmp_path):
    data = _board(tmp_path, [_player(), _player(id="5", name="Wrong Man")])
    before = D.have(data)
    _leave(data, {"5"})
    a = _archive(tmp_path, before, data, ex={"5": {"to": "cfb/teams/alpha-state", "why": "wrong man"}})
    assert a["players"] == [] and not D.problems(data, a)
    assert CP.redirects(data) == {"cfb/players/wrong-man-5": "cfb/teams/alpha-state"}
    assert not any(p["path"] == "cfb/players/wrong-man-5" for p in CP.build(data))
    # Without the exclusion he would have no page at all, which the check refuses.
    assert D.problems(data, {**a, "excluded": {}}) == ["5 (wrong-man-5) has no page, no archived page and no exclusion"]


def test_many_leaving_at_once_stops_the_run(tmp_path):
    many = [_player(id=str(200 + i), name=f"Player {i}") for i in range(D.MAX_LEFT + 1)]
    data = _board(tmp_path, many)
    before = D.have(data)
    _leave(data, {p["id"] for p in many})
    with pytest.raises(SystemExit, match="--allow-many"):
        D.update(before, D.have(data), {}, {}, {})
    assert len(D.update(before, D.have(data), {}, {}, {}, allow_many=True)["players"]) == len(many)


def test_the_kept_page_is_live_indexable_as_before_and_says_only_what_the_data_supports(tmp_path):
    data = _board(tmp_path, [_player(dest="Beta Tech"), _player(id="102", name="Stays Put")])
    before = D.have(data)
    _leave(data, {"101"})
    _archive(tmp_path, before, data)
    assert CP.redirects(data) == {}                          # his path is his page's, not the index
    pages = {p["path"]: p for p in CP.build(data)}
    page = pages["cfb/players/sam-o-neal-jr-101"]
    assert not page["noindex"] and page["lastmod"] == "2026-12-04" and page["ld"]["dateModified"] == "2026-12-04"
    assert page["title"] == "Sam O'Neal Jr. transfer: committed to Beta Tech" and len(page["title"]) <= CP.TITLE_BUDGET
    assert len(page["desc"]) <= 155 and "no longer listed" in page["desc"]
    text = re.sub(r"<[^>]+>", " ", page["body"])
    summary = re.search(r'<p class="page-summary">(.*?)</p>', page["body"]).group(1)
    assert summary == ("Sam O&#x27;Neal Jr., a quarterback from Alpha State (Group of Five), is no longer listed in the transfer portal. "
                       "He was last listed on December 4, 2026. When last listed, he had committed to Beta Tech.")
    for gone in ("Best landing spots", "Projected", "Value index", "Similar players", "Compare with", "player-data", "withdrew"):
        assert gone not in page["body"]
    for kept in ("Season by season", "3,104", "2025 profile", "EPA per dropback", '<a href="/cfb/teams/beta-tech/">'):
        assert kept in page["body"] or kept in text
    # Every number in the status line is on the page outside it.
    rest = page["body"].replace(summary, "")
    assert all(n in rest for n in re.findall(r"\d[\d,]*", summary))
    # The index links him under its own heading, apart from the players in the portal.
    index = pages["cfb/players"]["body"]
    assert 'id="no-longer-listed"' in index and index.index('href="/cfb/players/sam-o-neal-jr-101/"') > index.index('id="no-longer-listed"')
    # He comes back to the board: the board's page again, and no second page.
    f = data / "portal" / "players_2027.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    d["players"].append(_player())
    f.write_text(json.dumps(d), encoding="utf-8")
    again = [p for p in CP.build(data) if p["path"] == "cfb/players/sam-o-neal-jr-101"]
    assert len(again) == 1 and "Best landing spots" in again[0]["body"]


def test_a_player_whose_page_was_noindex_stays_noindex(tmp_path):
    data = _board(tmp_path, [_player(floor=False), _player(id="102", name="Stays Put")])
    before = D.have(data)
    _leave(data, {"101"})
    _archive(tmp_path, before, data)
    assert next(p for p in CP.build(data) if p["path"] == "cfb/players/sam-o-neal-jr-101")["noindex"]
