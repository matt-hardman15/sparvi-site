"""The words on generated player pages (WORDS-1, Dec 17 2026): sentences a reader can follow, and no testing jargon in view.
Run on the committed portal files, so a template change is read as it will be published."""
import html
import re
import sys

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "site" / "build"))
import cfb_players as CP  # noqa: E402

MOST_WORDS = 30
LONG_SHARE = 0.03            # 1.5% on Dec 17 2026 (19% before): lists of similar players, long program names
JARGON = re.compile(r"\b(?:registered|pre-registered|baselines?|harness|frozen|vault|player-components?|player-seasons?|regressed)\b", re.I)
CLICHES = re.compile(r"\b(?:delve|leverag(?:e|ing)|seamless(?:ly)?|game-chang\w+|unlock\w*|cutting-edge|deep dive|dive in|ultimately|"
                     r"it's worth noting|at the end of the day|crucial(?:ly)?|robust|elevate)\b|—", re.I)


def _seen(body: str) -> list[str]:
    """Paragraphs in view: not tables, data or what is folded away."""
    body = re.sub(r"<(script|table|details)\b.*?</\1>", "", body, flags=re.S)
    return [html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", x))).strip() for x in re.findall(r"<p\b[^>]*>(.*?)</p>", body, re.S)]


def test_player_pages_read_plainly():
    pages = [p for p in CP.build(ROOT / "site" / "data" / "cfb") if re.fullmatch(r"cfb/players/[^/]+", p["path"])]
    assert len(pages) > 500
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
