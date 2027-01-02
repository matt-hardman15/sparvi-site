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
    return d.assign(window=2027, as_of=str(DAY.date()), model_sha256="x", seasons_left=3.0)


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
    assert qb["players"][0] == ["q1", "Ann Starter", 0.8, 0.71, 0.55, 0.9, 0] and qb["out"] == 0 and qb["scaled"] is None
    # Recruits by name only, in name order; an "athlete" is left out; never a rating or a star count.
    assert qb["signees"] == ["Abe Younger", "Zed Young"] and r["Alpha"]["WR"]["signees"] == ["Wes Wideout"]
    assert "0.99" not in json.dumps(r) and "Any Athlete" not in json.dumps(r) and "Not Fbs" not in json.dumps(r)
    # The top players are shown and the rest are counted.
    wr = r["Alpha"]["WR"]
    assert len(wr["players"]) == RM.TOP and wr["more"] == 11 - RM.TOP and [p[3] for p in wr["players"]] == sorted((p[3] for p in wr["players"]), reverse=True)
    # A projection outside 0 to 1 is shown at the bound.
    assert [p[3] for p in r["Beta"]["QB"]["players"]] == [1.0, 0.0]
    assert r["Gamma"]["QB"] == {"players": [], "more": 0, "out": 0, "scaled": None, "signees": []}


def test_a_room_lists_who_is_taken_to_be_back_flags_one_season_left_and_adds_to_one_at_most():
    """Matt's rule (Dec 9 2026): eligibility left by the estimate and not in the portal is taken to be back."""
    d = scored(n_wr=5)                                            # five receivers add to 0.85: under one
    d.loc[d["player_id"] == "q1", "seasons_left"] = 1.0          # his last season by the estimate: listed and flagged
    d.loc[d["player_id"] == "q2", "seasons_left"] = 0.0          # none left: not listed, counted
    d.loc[d["player_id"] == "w0", "seasons_left"] = float("nan")  # no estimate: listed and flagged
    d.loc[d["player_id"] == "q6", "prediction"] = 0.8
    d = pd.concat([d, d[d["player_id"] == "q6"].assign(player_id="q8", name="Gus Also", prediction=0.6, lo80=0.3, hi80=0.9)], ignore_index=True)
    r = RM.rooms(d, entrants=set(), fbs=["Alpha", "Beta"])
    qb = r["Alpha"]["QB"]
    assert [p[0] for p in qb["players"]] == ["q1", "q3"] and qb["out"] == 1 and [p[6] for p in qb["players"]] == [1, 0]
    assert r["Alpha"]["WR"]["players"][0][6] == 1 and all(p[6] == 0 for p in r["Alpha"]["WR"]["players"][1:])
    # Alpha's quarterbacks add to 0.71 + 0.60 = 1.31: scaled to one, projections and ranges together, order kept.
    assert qb["scaled"] == round(1 / 1.31, 3) and abs(sum(p[3] for p in qb["players"]) - 1) < 0.005
    assert all(p[4] <= p[3] <= p[5] for p in qb["players"]) and qb["players"][0][3] > qb["players"][1][3]
    # Beta's add to 0.8 + 0.6 + 0 = 1.4: scaled too. A room under one is left as it is.
    assert r["Beta"]["QB"]["scaled"] == round(1 / 1.4, 3) and r["Alpha"]["WR"]["scaled"] is None
    assert [p[3] for p in r["Alpha"]["WR"]["players"]] == [round(0.20 - 0.015 * k, 3) for k in range(5)]
    assert RM.rooms(scored(), entrants=set(), fbs=["Alpha"])["Alpha"]["WR"]["scaled"] == round(1 / 1.375, 3)   # eleven add to 1.375


def test_a_room_a_hair_over_one_states_no_scale():
    """The portal run of Dec 14 2026 stopped on a room scaled by 0.9997, written as a scale of 1.0."""
    d = scored().query("team == 'Beta'").assign(prediction=[0.6, 0.4003], lo80=[0.5, 0.3], hi80=[0.7, 0.5])
    qb = RM.rooms(d, entrants=set(), fbs=["Beta"])["Beta"]["QB"]
    assert qb["scaled"] is None and sum(p[3] for p in qb["players"]) <= 1.0005
    board = {"window": 2027, "as_of": "2026-12-08", "players": []}
    doc = {"window": 2027, "as_of": "2026-12-08", "state": "validated", "range_level": 0.8, "range_held": 0.8, "top": RM.TOP,
           "given_back": True, "scale_above": 1.0, "programs": {"Beta": RM.rooms(d, set(), ["Beta"])["Beta"]}}
    assert room_problems(json.loads(json.dumps(doc)), board, {"programs": [{"team": "Beta"}]})[0] == []


DECLARED = pd.DataFrame({"name": ["Ann Starter", "Wide 03 Jr.", "Nobody Here", "Ed Over", "Cy Leaving"],
                         "school": ["Alpha", "Alpha", "Alpha", "Alpha", "Alpha"],
                         "announced": ["2026-12-05", "2026-12-06", "2026-12-06", "2026-12-07", "2026-12-07"]})


def test_a_declared_player_leaves_the_room_before_it_is_scaled_and_is_listed_as_declared():
    """PORTAL-DECLARED: linked by name on his own team (a Jr. set aside); a name on no roster, or on another team's,
    links nobody; a declared player who is on the board stays the board's."""
    sc = scored()
    linked, loose = RM.link_declared(sc, DECLARED)
    assert linked == {"q1": "2026-12-05", "w3": "2026-12-06", "q3": "2026-12-07"}
    assert loose == ["Ed Over (Alpha)", "Nobody Here (Alpha)"], "Ed Over plays for Beta"
    r = RM.rooms(sc, entrants={"q3"}, fbs=["Alpha", "Beta"], declared=linked)
    qb, wr = r["Alpha"]["QB"], r["Alpha"]["WR"]
    assert [p[0] for p in qb["players"]] == ["q2"] and qb["declared"] == [["q1", "Ann Starter", 0.8, "2026-12-05"]]
    assert "w3" not in {p[0] for p in wr["players"]} and wr["declared"] == [["w3", "Wide 03", 0.2, "2026-12-06"]]
    assert len(wr["players"]) + wr["more"] == 10 and wr["scaled"] == round(1 / (1.375 - 0.155), 3), "scaled without him"
    assert "declared" not in r["Beta"]["QB"] and "declared" not in RM.rooms(sc, {"q3"}, ["Alpha"])["Alpha"]["QB"]
    two = pd.concat([sc, sc[sc["player_id"] == "q1"].assign(player_id="q9")])
    assert RM.link_declared(two, DECLARED.head(1)) == ({}, ["Ann Starter (Alpha)"]), "two players of one name link nobody"
    assert RM.link_declared(sc, None) == ({}, []) and RM.link_declared(sc, DECLARED.head(0)) == ({}, [])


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
    """The share-back test's one reading of 2026, as the vault stored it. The card's reason prints on the board; each
    number in it is the record's."""
    c = json.loads(RM.VAULT_RECORD.read_text(encoding="utf-8"))["share_back"]
    k = RM.test_of_record()
    assert k["passed"] is True and k["rows"] == c["rows_scored"] and k["within"] == c["within"] and k["season"] == 2026
    assert all(k["baselines"][b]["edge_90"][0] > 0 for b in ("continues", "three_season", "translated"))
    card = yaml.safe_load((ROOT / "models/cfb/player_share/card.yml").read_text(encoding="utf-8"))
    reason = " ".join(card["experimental"].split())
    b = c["baselines"]
    assert f"({c['rows_scored']:,} players who were back with their team)" in reason
    assert (f"rank correlation {c['within']:.2f} vs. his share last season {b['continues']['within']:.2f}, his share over three seasons "
            f"{b['three_season']['within']:.2f} and his share adjusted for a change of level {b['translated']['within']:.2f}") in reason
    assert "above zero" in reason and "which no test has scored yet" in reason and "does not predict whether a player is back" in reason
    assert " ".join(card["backtest"]["covers"].split()) == reason
    # The card restates the registered test and changes none of it.
    reg = card["clean_test"]
    bt = card["backtest"]
    assert bt["baselines"] == reg["baselines"] and bt["stored_result"] == {**bt["stored_result"], "entry": "share_back", "record": str(RM.VAULT_RECORD.relative_to(ROOT)).replace("\\", "/")}
    assert bt["pass_gate"] == {"beats_baseline": reg["baselines"], "min_skill": 0.0, "ci_excludes_zero": True}
    assert card["code"][0] == "cfb/portal/room.py" and "cfb/portal/export.py" not in card["code"]
    # The limits' figure for the refit path against the frozen file is the rehearsal record's.
    reh = json.loads((ROOT / "cfb/research/output/refit_rehearsal_share_back_20260501.json").read_text(encoding="utf-8"))["against_frozen"]
    limits = " ".join(card["backtest"]["limits"].split())
    assert reh["same_trials"] and not reh["same_bytes"]
    assert f"rank correlation {reh['rank_correlation_within_segment_mean']:.3f} within position, not byte for byte" in limits
    srv = json.loads(RM.MODEL_RECORD.read_text(encoding="utf-8"))["against_refit"]
    assert srv["same_trials"] and not srv["same_bytes"]
    assert f"refit's predictions at rank correlation {srv['rank_correlation_within_segment_mean']:.3f} within position" in limits


def test_the_standing_test_passes_a_sound_file_and_fails_each_doctored_one(monkeypatch):
    monkeypatch.setattr(RM, "ranges", lambda: {"level": 0.8, "rows": 100, "seasons": [2022, 2025], "held_out": {"all": 0.79}})
    board = {"window": 2027, "as_of": "2026-12-08", "players": [{"id": "q3"}]}
    programs = {"programs": [{"team": "Alpha"}, {"team": "Beta"}]}
    good = json.loads(json.dumps(RM.document(2027, DAY, scored(), board, ["Alpha", "Beta"], RECRUITS, DECLARED.iloc[1:])))
    bad, n = room_problems(good, board, programs)
    assert bad == [] and n == 2 + RM.TOP + 2 and good["given_back"] is True
    assert good["declared"] == 1 and good["declared_unlinked"] == 2, "the receiver; the player on the board is the board's"
    assert room_problems(json.loads(json.dumps(RM.document(2027, DAY, scored(), board, ["Alpha", "Beta"], RECRUITS))), board, programs)[0] == []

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
    assert doctored(lambda d: qb(d)["players"][0].pop())                                                   # no eligibility flag
    assert doctored(lambda d: qb(d)["players"][0].__setitem__(6, 2))                                       # a flag that is not 0 or 1
    assert doctored(lambda d: qb(d).update(scaled=1.5))                                                    # a scale that is not a reduction
    assert doctored(lambda d: [p.__setitem__(3, 0.6) or p.__setitem__(5, 0.9) for p in qb(d)["players"]])  # a room that adds to more than one
    assert doctored(lambda d: d.update(reason=None))                                                       # experimental and no reason given
    assert doctored(lambda d: d.update(as_of="2026-12-07"))                                                # another day's rooms
    assert doctored(lambda d: d["programs"]["Alpha"]["WR"].update(more=0, players=d["programs"]["Alpha"]["WR"]["players"] + [["w99", "Wide 99", 0.1, 0.01, 0.0, 0.2]]))   # more than the top
    assert doctored(lambda d: [r.__setitem__(3, 0.9) or r.__setitem__(5, 0.95) for r in d["programs"]["Alpha"]["WR"]["players"]])                                     # eight players with 90% each
    wr = lambda d: d["programs"]["Alpha"]["WR"]                                        # noqa: E731
    assert doctored(lambda d: wr(d)["declared"].append(["q3", "Cy Leaving", 0.05, "2026-12-07"]))        # declared and on the board
    assert doctored(lambda d: wr(d)["declared"].append([wr(d)["players"][0][0], "Wide 00", 0.2, "2026-12-07"]))   # declared and still in the room
    assert doctored(lambda d: wr(d)["declared"][0].__setitem__(2, 1.4))                                   # a share above one
    assert doctored(lambda d: wr(d)["declared"][0].__setitem__(3, "2026-12-25"))                          # a day after the file's
    assert doctored(lambda d: d.update(declared=3))                                                        # a count the rooms do not hold
    assert 1.0 < ROOM_SUM_MAX <= 2.0


def test_the_index_is_compared_with_the_file_as_the_export_writes_it():
    """The index leaves out the file's programs, the players left out and the two counts of declarations; the standing
    test compares them the same way (it compared the counts too, and stopped the board of Dec 14 2026)."""
    from plausibility import cfb as PC
    doc = {"window": 2027, "as_of": "2026-12-14", "model": "CFB player share v2.0.1", "state": "experimental", "reason": "why",
           "declared": 11, "declared_unlinked": 10, "left_out": {"n": 3}, "programs": {"A": {}}}
    about = {"window": 2027, "as_of": "2026-12-14", "model": "CFB player share v2.0.1", "state": "experimental", "reason": "why"}
    assert PC.rooms_index_matches(about, doc)
    assert not PC.rooms_index_matches({**about, "model": "CFB player share v2.0.0"}, doc) and not PC.rooms_index_matches(None, doc)


def test_from_2027_a_room_reads_seasons_left_from_the_five_year_clock():
    """BOARD-FIVE-YEAR: under the rule of June 2026 only the clock counts, so a player who has played four straight seasons
    and has a fifth year is listed. The older estimate is read for an earlier window, or where the rows carry no clock."""
    cols = ["who_seasons_left", "who_clock_left", "share_l1"]
    assert RM.elig_column(2027, cols) == "who_clock_left" and RM.elig_column(2028, cols) == "who_clock_left"
    assert RM.elig_column(2026, cols) == "who_seasons_left" and RM.elig_column(2027, ["who_seasons_left"]) == "who_seasons_left"
    d = scored()
    d.loc[d["player_id"] == "q1", "seasons_left"] = 1.0                      # four seasons played, one left by the clock: listed, flagged
    doc = RM.rooms(d, set(), ["Alpha", "Beta"])
    assert [p[1] for p in doc["Alpha"]["QB"]["players"]][0] == "Ann Starter" and doc["Alpha"]["QB"]["players"][0][6] == 1
    assert doc["Alpha"]["QB"]["out"] == 0
