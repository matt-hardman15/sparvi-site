"""The Rule 5 draft's selections (baseball/rule5/draft_results.py, M2 draft-day check): the committed file is well formed,
agrees with the board it marks, and the marks and the static summary say what the file says."""
import json
import sys

import pandas as pd
import pytest

from baseball.rule5 import draft_results as dr
from sparvi.config import ROOT, section

DATA = ROOT / "site" / "data" / "baseball"
ELIG = ROOT / "baseball" / "rule5" / "output" / "eligibility.csv"
BOARD = ["Eligible", "Likely eligible", "Unknown"]


def board(name: str) -> pd.DataFrame:
    return pd.DataFrame(json.loads((DATA / f"{name}.json").read_text(encoding="utf-8")))


def test_committed_file_is_this_winters_draft():
    picks = dr.load()
    assert len(picks) > 0 and list(picks.columns) == dr.COLUMNS
    assert set(picks["draft_date"]) == {section("baseball", "rule5")["draft_date"]}
    assert picks["player_id"].is_unique and (picks["from_org"] != picks["to_org"]).all()
    assert set(picks["phase"]) <= {"MLB", "AAA"}


def test_every_selected_triple_a_player_was_on_the_board_under_the_club_that_lost_him():
    """The draft-day check itself: a selected player the eligibility estimate covers was estimated eligible, unprotected,
    and with the club the transaction says he was taken from."""
    picks, elig = dr.load(), pd.read_csv(ELIG)
    known = elig.merge(picks, on="player_id", suffixes=("", "_pick"))
    assert len(known) >= 10
    assert known["status"].isin(BOARD).all(), known[~known["status"].isin(BOARD)]["name"].tolist()
    assert not known["on_40man"].any()
    assert (known["org"] == known["from_org"]).all()


def test_marks_and_summary():
    picks = dr.load()
    p, h = board("rule5_pitchers"), board("rule5_hitters")
    mp, mh = dr.marks(p.drop(columns=dr_cols(p)), picks), dr.marks(h.drop(columns=dr_cols(h)), picks)
    s = dr.summary(picks, p, h)
    assert s["date"] == section("baseball", "rule5")["draft_date"] and s["aaa"] + s["mlb"] == len(picks)
    assert int(mp["drafted_by"].notna().sum()) == s["board_pitchers"] > 0
    assert int(mh["drafted_by"].notna().sum()) == s["board_hitters"] > 0
    taken = mp[mp["drafted_by"].notna()]
    assert (taken["drafted_by"] != taken["org"]).all() and taken["drafted_phase"].isin(["MLB", "AAA"]).all()
    assert mp.loc[mp["drafted_by"].isna(), "drafted_phase"].isna().all()
    assert list(mp["org"]) == list(p["org"]), "the board keeps the club that left him unprotected"


def dr_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in ("drafted_by", "drafted_phase") if c in df.columns]


def test_a_player_taken_by_his_own_club_is_refused():
    p = board("rule5_pitchers").head(3)
    p = p.drop(columns=dr_cols(p))
    picks = pd.DataFrame([{"player_id": int(p["player_id"].iloc[0]), "name": "x", "phase": "AAA", "from_org": "AAA",
                           "to_org": p["org"].iloc[0], "draft_date": "2026-12-09"}])
    with pytest.raises(ValueError, match="already with"):
        dr.marks(p, picks)


def test_file_with_two_dates_or_a_repeat_is_refused(tmp_path):
    good = dr.load()
    two = good.copy()
    two.loc[two.index[0], "draft_date"] = "2025-12-10"
    two.to_csv(tmp_path / "two.csv", index=False)
    with pytest.raises(ValueError, match="draft date"):
        dr.load(tmp_path / "two.csv")
    pd.concat([good, good.head(1)]).to_csv(tmp_path / "twice.csv", index=False)
    with pytest.raises(ValueError, match="twice"):
        dr.load(tmp_path / "twice.csv")
    assert dr.load(tmp_path / "none.csv").empty


def test_static_summary_follows_the_data():
    sys.path.insert(0, str(ROOT / "site" / "build"))
    from static_pages import baseball as sp

    before = {"draft_date": "2026-12-09"}
    assert "scheduled for December 9, 2026" in sp._r5_draft(before)
    after = before | {"draft": {"date": "2026-12-09", "mlb": 0, "aaa": 61, "board_pitchers": 10, "board_hitters": 8}}
    text = sp._r5_draft(after)
    assert "selected 61 players on December 9, 2026" in text and "the MLB phase was not held" in text and "18 of them" in text
    both = before | {"draft": {"date": "2026-12-09", "mlb": 14, "aaa": 61, "board_pitchers": 10, "board_hitters": 8}}
    assert "14 in the MLB phase and 61 in the minor-league phase" in sp._r5_draft(both)
