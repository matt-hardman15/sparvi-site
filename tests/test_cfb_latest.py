"""GSC-3: the transfer portal day by day (site/build/cfb_latest.py), on a synthetic board (no real player data)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "site" / "build"))

import cfb_latest as CL  # noqa: E402

from cfb.portal import departed as D  # noqa: E402
from cfb.portal import players as P  # noqa: E402
from tests.test_cfb_player_pages import CP, _player, _site  # noqa: E402


def _board(tmp_path, players):
    data = _site(tmp_path, players)
    P.register_urls(data / "player_urls.json", players)
    return data


def test_each_day_lists_who_entered_who_announced_and_who_left_with_links(tmp_path):
    data = _board(tmp_path, [_player(entered="2026-12-03"), _player(id="102", name="Pat Early", entered="2026-12-01"),
                             _player(id="103", name="Wire Only", st="announced", ann="2026-12-04", entered=None),
                             _player(id="104", name="Old Entry", entered="2026-11-01"), _player(id="105", name="Gone Guy", entered="2026-12-02")])
    before = D.have(data)
    f = data / "portal" / "players_2027.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    d["players"] = [p for p in d["players"] if p["id"] != "105"]
    f.write_text(json.dumps(d), encoding="utf-8")
    a = D.update(before, D.have(data), {}, {}, {})
    (data / "portal" / "departed.json").write_text(json.dumps(a), encoding="utf-8")
    [page] = CL.build(data)
    assert page["path"] == "cfb/portal/latest" and not page["noindex"] and len(page["title"]) <= CP.TITLE_BUDGET and 120 <= len(page["desc"]) <= 155
    ev = CL.events(*CL.records(data)[::2])
    assert list(ev)[0] == "2026-12-04" and len(ev) == CL.DAYS                        # the board's day first, 14 days back
    said = {d: [(w, p["id"]) for w, p in v] for d, v in ev.items() if v}
    assert said == {"2026-12-04": [("announced", "103"), ("left", "105")], "2026-12-03": [("entered", "101")],
                    "2026-12-02": [("entered", "105")], "2026-12-01": [("entered", "102")]}   # 104 entered before the 14 days
    body = page["body"]
    for path in ("sam-o-neal-jr-101", "pat-early-102", "wire-only-103", "gone-guy-105"):
        assert f'href="/cfb/players/{path}/"' in body
    assert "old-entry-104" not in body and 'href="/cfb/teams/alpha-state/"' in body and 'href="/cfb/players/"' in body
    assert CL.day_line("2026-12-04", ev["2026-12-04"]) == ("On December 4, 2026, 1 player said he will transfer, and 1 player is no longer listed.")
    # The summary's numbers are on the page: three entries in the 14 days, and one commitment counted, never dated.
    assert "3 players entered the portal" in re.sub(r"<[^>]+>", "", body)
    # Every day's sentence counts what its table lists.
    for d, rows in ev.items():
        n = len(re.findall(r"<tr>", body.split(f'id="d{d}"')[1].split("<h2")[0])) - (1 if rows else 0)
        assert n == len(rows), d


def test_the_players_index_links_the_page(tmp_path):
    data = _board(tmp_path, [_player()])
    index = next(p for p in CP.build(data) if p["path"] == "cfb/players")
    assert 'href="/cfb/portal/latest/"' in index["body"]
