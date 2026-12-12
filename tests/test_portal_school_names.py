"""PORTAL-SCHOOL-NAMES: the list of entry-school spellings to review, on synthetic raw files."""
import pandas as pd

from cfb.portal import links as LK
from cfb.portal import school_names as SN


def _raw(tmp_path, monkeypatch):
    raw = tmp_path / "players"
    raw.mkdir()
    pd.DataFrame({"origin": ["Nicholls State", "Nicholls State", "Texas", "Southeastern Louisiana", "Nowhere Tech", None]}) \
        .to_parquet(raw / "portal_2026.parquet")
    pd.DataFrame({"origin": ["Nicholls State", "Purdue"]}).to_parquet(raw / "portal_2027.parquet")
    pd.DataFrame({"origin": ["Bryant University"]}).to_parquet(raw / "announced_2027.parquet")
    pd.DataFrame({"team": ["Nicholls", "Texas", "Louisiana", "SE Louisiana", "Purdue", "Bryant"]}).to_parquet(raw / "roster_2026.parquet")
    monkeypatch.setattr(SN, "RAW", raw)
    monkeypatch.setattr(LK, "reviewed", lambda path=None: pd.DataFrame(
        {"entry_school": ["Nicholls State"], "roster_school": ["Nicholls"], "player_id": [""], "reason": ["x" * 20]}))


def test_every_window_is_checked_against_the_latest_rosters(tmp_path, monkeypatch):
    _raw(tmp_path, monkeypatch)
    d = SN.table([2026, 2027], 2026)
    pairs = {(r.entry_school, r.roster_school): r for r in d.itertuples()}
    # A school on the rosters is never listed; a spelling is listed once with its windows and entries counted together.
    assert not any(e in ("Texas", "Purdue") for e, _ in pairs)
    n = pairs[("Nicholls State", "Nicholls")]
    assert n.windows == "2026,2027" and n.entries == 3 and n.reviewed
    # The announced-transfer wire's spellings are read too.
    assert not pairs[("Bryant University", "Bryant")].reviewed
    # The rule's word test takes a different school for the same one: listed, so a person can refuse it.
    assert ("Southeastern Louisiana", "Louisiana") in pairs
    # A school the rule never links as a spelling has an empty roster school.
    assert pairs[("Nowhere Tech", "")].candidates == 0


def test_main_prints_school_names_and_counts_only(tmp_path, monkeypatch, capsys):
    _raw(tmp_path, monkeypatch)
    assert SN.main([]) == 0
    out = capsys.readouterr().out
    assert "against the 2026 rosters" in out and "Bryant University" in out
    assert "firstName" not in out and "lastName" not in out
