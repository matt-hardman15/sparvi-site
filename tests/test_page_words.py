"""The words on generated portal pages: players, programs and the day-by-day list (WORDS-1, Dec 17 2026): sentences a reader can follow, and no testing jargon in view.
Run on the committed portal files, so a template change is read as it will be published."""
import html
import re
import sys

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "site" / "build"))
import cfb_latest as CL  # noqa: E402
import cfb_players as CP  # noqa: E402
import cfb_programs as CG  # noqa: E402

MOST_WORDS = 30
LONG_SHARE = 0.03            # 1.5% on Dec 17 2026 (19% before): lists of similar players, long program names
JARGON = re.compile(r"\b(?:registered|pre-registered|baselines?|harness|frozen|vault|player-components?|player-seasons?|regressed)\b", re.I)
CLICHES = re.compile(r"\b(?:delve|leverag(?:e|ing)|seamless(?:ly)?|game-chang\w+|unlock\w*|cutting-edge|deep dive|dive in|ultimately|"
                     r"it's worth noting|at the end of the day|crucial(?:ly)?|robust|elevate)\b|—", re.I)


def _seen(body: str) -> list[str]:
    """Paragraphs in view: not tables, data or what is folded away."""
    body = re.sub(r"<(script|table|details)\b.*?</\1>", "", body, flags=re.S)
    return [html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", x))).strip()
            for _, x in re.findall(r"<(p|li)\b[^>]*>(.*?)</\1>", body, re.S)]


def _read(pages: list[dict]) -> None:
    long = total = 0
    for p in pages:
        for para in _seen(p["body"]):
            assert not JARGON.search(para) and not CLICHES.search(para), (p["path"], (JARGON.search(para) or CLICHES.search(para)).group(0), para)
            if " · " in para:                       # a row of links
                continue
            for s in re.split(r"(?<=[a-z0-9)%][.?!])\s+(?=[A-Z0-9])", para):
                total += 1
                long += len(s.split()) > MOST_WORDS
    assert long / total <= LONG_SHARE, f"{long:,} of {total:,} sentences run past {MOST_WORDS} words"


def test_player_pages_read_plainly():
    pages = [p for p in CP.build(ROOT / "site" / "data" / "cfb") if re.fullmatch(r"cfb/players/[^/]+", p["path"])]
    assert len(pages) > 500
    _read(pages)


def test_program_pages_and_the_daily_list_read_plainly():
    data = ROOT / "site" / "data" / "cfb"
    pages = CG.build(data)
    assert len(pages) > 100
    _read([*pages, *CL.build(data)])


def test_a_room_whose_shares_assume_he_is_back_never_says_they_allow_for_leaving():
    """Until Dec 17 2026 the program pages said a returning share "averages over leaving", which stopped being true when
    the shares became his share if he is back (Dec 9)."""
    rooms = {"state": "experimental", "flag_at": 1, "recruit_class": 2027, "programs": {"A": {"QB": {"players": [["1", "X", 0.1, 0.2, 0, 1, 1]]}}}}
    back, before = " ".join(CG.room_notes("A", {**rooms, "given_back": True})), " ".join(CG.room_notes("A", rooms))
    assert "leaving" not in back and "if he is back" in back and "asterisk" in back and "experimental" in back
    assert "leaving" in before and "if he is back" not in before and CG.room_notes("A", None) == []
