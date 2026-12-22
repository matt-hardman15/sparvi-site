"""Team logos (LOGOS-1): the image tag every page uses, and the logo in each team page's heading.

Quarto post-render step, after player_pages.py (which writes the basketball team pages). Standard library only.

The files are site/assets/logos/<sport>/<slug>.webp, one per team page, copied once by scripts/pull_logos.py and served
from the site itself. `img` is the tag for a table cell (the scripts' `Sparvi.teamLogo` writes the same one); a team
with no file gets no tag. `main` puts the logo at the start of the one <h1> of every page under /cfb/teams/,
/cbb/teams/ and /nfl/teams/, and of each baseball club's page (LOGOS-2). The image has an empty alt text: the team's name is the text beside it.

Run twice, it writes the same bytes: a heading that already carries the logo is left alone.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
OUT = SITE.parent / "docs"
LOGOS = SITE / "assets" / "logos"
SPORTS = ("cbb", "cfb", "nfl")
BASEBALL = ("mlb", "aaa")                     # /baseball/teams/<level>/<club code>/, logos in assets/logos/<level>/
H1 = re.compile(r'(<h1 class="title">)(?!<img class="team-mark")')


def has(sport: str, slug: str) -> bool:
    return (LOGOS / sport / f"{slug}.webp").is_file()


def src(sport: str, slug: str) -> str:
    return f"/assets/logos/{sport}/{slug}.webp"


def img(sport: str, slug: str | None, size: int = 20, cls: str = "team-logo") -> str:
    """The logo's tag, or nothing for a team without a file."""
    if not slug or not has(sport, slug):
        return ""
    lazy = ' loading="lazy" decoding="async"' if cls == "team-logo" else ""
    return f'<img class="{cls}" src="{src(sport, slug)}" alt="" width="{size}" height="{size}"{lazy}>'


def headed(page: str, sport: str, slug: str) -> str:
    """`page` with the team's logo at the start of its heading."""
    tag = img(sport, slug, 44, "team-mark")
    return H1.sub(lambda m: m.group(1) + tag, page, count=1) if tag else page


def main() -> int:
    if os.environ.get("QUARTO_PROJECT_RENDER_ALL") not in (None, "1"):
        return 0                                       # quarto preview / single-file renders
    n = 0
    for sport in SPORTS:
        for f in sorted((OUT / sport / "teams").glob("*/index.html")):
            page = f.read_text(encoding="utf-8")
            new = headed(page, sport, f.parent.name)
            if new != page:
                f.write_text(new, encoding="utf-8", newline="\n")
            n += 'class="team-mark"' in new
    for level in BASEBALL:
        for f in sorted((OUT / "baseball" / "teams" / level).glob("*/index.html")):
            page = f.read_text(encoding="utf-8")
            new = headed(page, level, f.parent.name)
            if new != page:
                f.write_text(new, encoding="utf-8", newline="\n")
            n += 'class="team-mark"' in new
    if n == 0:
        print("team_logos: no team page heading took a logo", file=sys.stderr)
        return 1
    print(f"team_logos: {n} team page headings carry a logo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
