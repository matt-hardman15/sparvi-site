"""A program's returning room on the portal board (CFBM-PUBLISH 4, cfb/portal/room.py): who is in a room, in what order,
what the file says about the model, and that the standing test fails on a doctored file. Made-up players only."""
from __future__ import annotations

import copy
import json

import pandas as pd
import pytest
import yaml

from cfb.portal import room as RM
from plausibility.cfb import ROOM_SUM_MAX, room_problems
from sparvi.config import ROOT

DAY = pd.Timestamp("2026-12-08")


def scored(n_wr: int = 11) -> pd.DataFrame:
    rows = [("q1", "QB", "Alpha", "Ann Starter", 0.71, 0.55, 0.90, 0.80), ("q2", "QB", "Alpha", "Bo Backup", 0.12, 0.02, 0.40, 0.15),
            ("q3", "QB", "Alpha", "Cy Leaving", 0.60, 0.40, 0.85, 0.05), ("q4", "QB", "Alpha", "", 0.30, 0.1, 0.5, 0.0),
            ("q5", "QB", "Lower Division", "Di Elsewhere", 0.90, 0.7, 1.0, 0.9), ("q6", "QB", "Beta", "Ed Over", 1.08, 0.80, 1.0, 0.95),
            ("q7", "QB", "Beta", "Flo Under", -0.03, 0.0, 0.10, 0.0)]
    rows += [(f"w{k}", "WR", "Alpha", f"Wide {k:02d}", 0.20 - 0.015 * k, 0.0, 0.5, 0.2) for k in range(n_wr)]
    d = pd.DataFrame(rows, columns=["player_id", "segment", "team", "name", "prediction", "lo80", "hi80", "share_l1"])
    return d.assign(window=2027, as_of=str(DAY.date()), model_sha256="x")


RECRUITS = pd.DataFrame({"committedTo": ["Alpha", "Alpha", "Alpha", "Alpha", "Lower Division", None],
                         "position": ["QB", "QB", "ATH", "WR", "QB", "QB"],
                         "name": ["Zed Young", "Abe Younger", "Any Athlete", "Wes Wideout", "Not Fbs", "Uncommitted"],
                         "stars": [5, 3, 4, 3, 3, 4], "rating": [0.99, 0.85, 0.9, 0.86, 0.8, 0.9]})


def test_a_room_holds_last_seasons_players_who_are_not_on_the_board_by_projected_share():
    r = RM.rooms(scored(), entrants={"q3"}, fbs=["Alpha", "Beta", "Gamma"], recruits=RECRUITS)
    assert list(r) == ["Alpha", "Beta", "Gamma"] and all(tuple(v) == RM.GROUPS for v in r.values())
    qb = r["Alpha"]["QB"]
    # The entrant is not in the room he is leaving, a player with no name is not shown, another division's team has no room.
    assert [p[0] for p in qb["players"]] == ["q1", "q2"] and qb["more"] == 0
    assert qb["players"][0] == ["q1", "Ann Starter", 0.8, 0.71, 0.55, 0.9]
    # Recruits by name only, in name order; an "athlete" is left out; never a rating or a star count.
    assert qb["signees"] == ["Abe Younger", "Zed Young"] and r["Alpha"]["WR"]["signees"] == ["Wes Wideout"]
    assert "0.99" not in json.dumps(r) and "Any Athlete" not in json.dumps(r) and "Not Fbs" not in json.dumps(r)
    # The top players are shown and the rest are counted.
    wr = r["Alpha"]["WR"]
    assert len(wr["players"]) == RM.TOP and wr["more"] == 11 - RM.TOP and [p[3] for p in wr["players"]] == sorted((p[3] for p in wr["players"]), reverse=True)
    # A projection outside 0 to 1 is shown at the bound.
    assert [p[3] for p in r["Beta"]["QB"]["players"]] == [1.0, 0.0]
    assert r["Gamma"]["QB"] == {"players": [], "more": 0, "signees": []}


def test_the_file_is_refused_for_another_days_board_or_table(monkeypatch):
    monkeypatch.setattr(RM, "ranges", lambda: {"level": 0.8, "rows": 100, "seasons": [2022, 2025], "held_out": {"all": 0.79}})
    board = {"window": 2027, "as_of": "2026-12-08", "players": [{"id": "q3"}]}
    doc = RM.document(2027, DAY, scored(), board, ["Alpha", "Beta"], RECRUITS)
    assert doc["window"] == 2027 and doc["as_of"] == "2026-12-08" and doc["left_out"] == 1 and doc["recruit_class"] == 2027 and doc["top"] == RM.TOP
    assert doc["state"] == "experimental" and doc["reason"] and doc["model"].startswith("CFB player share v")
    assert doc["test"] == RM.test_of_record() and doc["range_held"] == 0.79
    with pytest.raises(RM.NotScored, match="the board on file"):
        RM.document(2027, DAY, scored(), {**board, "as_of": "2026-12-07"}, ["Alpha"], None)
    with pytest.raises(RM.NotScored, match="scored rooms on this machine"):
        RM.document(2027, DAY, scored().assign(as_of="2026-12-07"), board, ["Alpha"], None)


def test_without_a_scored_table_the_published_file_is_kept_unless_the_job_requires_one(monkeypatch, tmp_path):
    monkeypatch.setattr(RM, "PRIVATE", tmp_path)
    monkeypatch.delenv("SPARVI_REQUIRE_SCORED", raising=False)
    assert RM.export_or_keep(2027, DAY) is None
    monkeypatch.setenv("SPARVI_REQUIRE_SCORED", "1")
    with pytest.raises(RM.NotScored):
        RM.export_or_keep(2027, DAY)


def test_the_test_of_record_and_the_cards_reason_are_the_stored_result():
    """The share candidate's one opening, as the vault stored it. The card's reason prints on the board; each number in
    it is the record's."""
    c = json.loads(RM.VAULT_RECORD.read_text(encoding="utf-8"))["candidates"]["share"]
    k = RM.test_of_record()
    assert k["passed"] is True and k["rows"] == c["rows_scored"] and k["within"] == c["within"] and k["season"] == 2026
    assert all(k["baselines"][b]["edge_90"][0] > 0 for b in ("continues", "three_season", "translated"))
    card = yaml.safe_load((ROOT / "models/cfb/player_share/card.yml").read_text(encoding="utf-8"))
    reason = " ".join(card["experimental"].split())
    b = c["baselines"]
    assert f"({c['rows_scored']:,} players)" in reason
    assert (f"rank correlation {c['within']:.2f} vs. his share last season {b['continues']['within']:.2f}, his share over three seasons "
            f"{b['three_season']['within']:.2f} and his share adjusted for a change of level {b['translated']['within']:.2f}") in reason
    assert "above zero" in reason and "was not scored" in reason
    early = json.loads((ROOT / "cfb/research/output/refit_rehearsal_share_20251203.json").read_text(encoding="utf-8"))["against_frozen"]
    assert f"(rank correlation {early['rank_correlation_within_segment_mean']:.2f})" in reason
    # The card restates the registered test and changes none of it.
    reg = yaml.safe_load((ROOT / "models/cfb/player_projection/card.yml").read_text(encoding="utf-8"))["backtest"]["vault"]["candidates"]
    reg = next(x for x in reg if x["problem"] == "share")
    bt = card["backtest"]
    assert bt["baselines"] == reg["baselines"] and bt["stored_result"]["candidate"] == "share"
    assert bt["pass_gate"] == {k: reg["pass_gate"][k] for k in ("beats_baseline", "min_skill", "ci_excludes_zero")}
    assert card["code"][0] == "cfb/portal/room.py" and "cfb/portal/export.py" not in card["code"]


def test_the_standing_test_passes_a_sound_file_and_fails_each_doctored_one(monkeypatch):
    monkeypatch.setattr(RM, "ranges", lambda: {"level": 0.8, "rows": 100, "seasons": [2022, 2025], "held_out": {"all": 0.79}})
    board = {"window": 2027, "as_of": "2026-12-08", "players": [{"id": "q3"}]}
    programs = {"programs": [{"team": "Alpha"}, {"team": "Beta"}]}
    good = json.loads(json.dumps(RM.document(2027, DAY, scored(), board, ["Alpha", "Beta"], RECRUITS)))
    bad, n = room_problems(good, board, programs)
    assert bad == [] and n == 2 + RM.TOP + 2

    def doctored(change) -> bool:
        d = copy.deepcopy(good)
        change(d)
        return bool(room_problems(d, board, programs)[0])
    qb = lambda d: d["programs"]["Alpha"]["QB"]                                        # noqa: E731
    assert doctored(lambda d: qb(d)["players"].insert(0, ["q3", "Cy Leaving", 0.05, 0.9, 0.4, 0.95]))     # a player the program is losing
    assert doctored(lambda d: qb(d)["players"].reverse())                                                  # not by projected share
    assert doctored(lambda d: qb(d)["players"][0].__setitem__(5, 0.5))                                     # a range that does not hold the projection
    assert doctored(lambda d: qb(d)["players"][0].__setitem__(3, 1.2))                                     # a share above one
    assert doctored(lambda d: qb(d)["players"][0].__setitem__(1, " "))                                     # no name
    assert doctored(lambda d: qb(d).update(signees=["Zed Young", "Abe Younger"]))                          # not in name order
    assert doctored(lambda d: qb(d).update(signees=[["Zed Young", 5]]))                                    # a star count beside a name
    assert doctored(lambda d: d["programs"].pop("Beta"))                                                   # a program without a room
    assert doctored(lambda d: d.update(reason=None))                                                       # experimental and no reason given
    assert doctored(lambda d: d.update(as_of="2026-12-07"))                                                # another day's rooms
    assert doctored(lambda d: d["programs"]["Alpha"]["WR"].update(more=0, players=d["programs"]["Alpha"]["WR"]["players"] + [["w99", "Wide 99", 0.1, 0.01, 0.0, 0.2]]))   # more than the top
    assert doctored(lambda d: [r.__setitem__(3, 0.9) or r.__setitem__(5, 0.95) for r in d["programs"]["Alpha"]["WR"]["players"]])                                     # eight players with 90% each
    assert 1.0 < ROOM_SUM_MAX <= 2.0
