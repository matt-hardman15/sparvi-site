"""The home page's right column (REV-20, HOME-FRONT): the tools and ratings, each with what it says today.

The home page is rebuilt with every data refresh, so the column changes as the data does. Each tool's line is written
from a committed data file; a tool whose file is missing or has nothing to say (no games today, no playoff in
progress) keeps its standing description. Every date is the data's own, never the build's, so a rebuild on unchanged
data writes the same page.

    tools(data) -> [(sport, title, href, line html)]   # in the order they are shown
    python site/build/home_today.py                    # Quarto post-render: fills the placeholder in docs/index.html

Chances, never odds; a model's name and version beside its number, and "experimental" where its file says so.
Standard library only.
"""
from __future__ import annotations

import datetime
import html
import json
import os
import re
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
OUT = SITE.parent / "docs"
DATA = SITE / "data"
PLACEHOLDER = '<div id="front-tools"></div>'


def e(x) -> str:
    return html.escape(str(x), quote=True)


def long_day(iso: str) -> str:
    d = datetime.date.fromisoformat(iso[:10])
    return f"{d:%B} {d.day}"


def weekday(iso: str) -> str:
    d = datetime.date.fromisoformat(iso[:10])
    return f"{d:%A}, {d:%B} {d.day}"


def sgn(v: float, d: int = 1) -> str:
    return ("+" if v > 0 else "") + f"{v:.{d}f}"


def read(f: Path):
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def cited(model: str | None, status: str | None = None) -> str:
    """' (model vX.Y.Z, experimental)': the model behind a number, and its state when it is not a tested one."""
    if not model:
        return ""
    model = re.sub(r"\s*\([^)]*\)", "", model)          # "Sparvi Rating (college basketball team rating) v1.0.0": the name and version
    return f' <span class="muted">({e(model)}{", experimental" if (status or "").startswith("experimental") else ""})</span>'


def cbb_games(data: Path) -> str | None:
    t = read(data / "cbb" / "today.json")
    if not t or not t.get("games"):
        return None
    n = len(t["games"])
    return f'{n} game{"" if n == 1 else "s"} on {e(weekday(t["day"]))}, each with a forecast recorded before tip-off.'


def cbb_top(data: Path) -> str | None:
    r = read(data / "cbb" / "ratings.json")
    if not r or not r.get("teams"):
        return None
    t = min(r["teams"], key=lambda t: t["rank"])
    model = (read(data / "cbb" / "today.json") or {}).get("model")
    return (f'<a href="/cbb/teams/{e(t["slug"])}/">{e(t["team"])}</a> is first through {e(long_day(r["through"]))}, at '
            f'{sgn(t["net"])} points per 100 possessions against an average team.{cited(model)}')


def cfb_playoff(data: Path) -> str | None:
    b = read(data / "cfb" / "cfp_bracket.json")
    if not b or not b.get("teams"):
        return None
    if b.get("champion"):
        return f'{e(b["champion"])} won the title.'
    alive = sorted((t for t in b["teams"] if not t.get("out")), key=lambda t: -t["reach"][-1])
    if len(alive) < 2:
        return None
    a, c = alive[:2]
    return (f'{e(a["team"])} wins the title in {a["reach"][-1]:.0%} of simulations and {e(c["team"])} in {c["reach"][-1]:.0%}, '
            f'through the games of {e(long_day(b["through"]))}.{cited(b.get("model"), b.get("status"))}')


def portal(data: Path) -> str | None:
    idx = read(data / "cfb" / "portal" / "index.json")
    live = [w for w in (idx or {}).get("windows", []) if w.get("players")]
    if not live:
        return None
    w = max(live, key=lambda w: w["window"])
    year, month = w["opens"].split("-")
    opens = f"{datetime.date(int(year), int(month), 1):%B} {year}"
    who = f'{w["players"]:,} offensive players' + (f' and {w["defenders"]:,} defenders' if w.get("defenders") else "")
    return f'{who} on the boards for the {e(opens)} window, as of {e(long_day(w["as_of"]))}.'


def nfl_top(data: Path) -> str | None:
    meta, teams = read(data / "nfl" / "meta.json"), read(data / "nfl" / "teams.json")
    wk = read(data / "nfl" / f"team_week_{meta['season']}.json") if meta else None
    if not wk or not teams or not wk.get("weeks"):
        return None
    k, net = len(wk["weeks"]) - 1, {}
    for t in wk["teams"]:
        o, d = t["series"]["no_gt"].get("off_epa_adj"), t["series"]["no_gt"].get("def_epa_adj")
        if o and d and o[k] is not None and d[k] is not None:
            net[t["id"]] = o[k] - d[k]
    by_id = {t["id"]: t for t in teams}
    if not net or max(net, key=net.get) not in by_id:
        return None
    top = by_id[max(net, key=net.get)]
    return (f'The <a href="/nfl/teams/{e(top["slug"])}/">{e(top["name"])}</a> lead through week {wk["weeks"][k]} of {meta["season"]} '
            f'in opponent-adjusted net EPA per play ({sgn(net[top["id"]], 3)}).')


# (sport, title, address, today's line or None, the standing description)
TOOLS = (
    ("College Basketball", "Today's games", "/cbb/today/", cbb_games, "Every game today with its forecast, recorded before tip-off."),
    ("College Football", "Transfer portal", "/cfb/players/", portal, "Every player in the portal, and what each program is losing and adding."),
    ("College Football", "Playoff chances", "/cfb/playoff/", cfb_playoff, "Each playoff team's chance to reach each round and win the title."),
    ("College Basketball", "Team ratings", "/cbb/tools/team-ratings.html", cbb_top, "Offense, defense and tempo for every Division I men's team, refit every morning."),
    ("College Football", "Team ratings", "/cfb/tools/team-ratings.html", None, "Every FBS team's power rating, week by week, next to its AP and CFP rank."),
    ("NFL", "Team efficiency", "/nfl/tools/team-efficiency.html", nfl_top, "Every offense and defense in EPA per play, opponent-adjusted or raw."),
    ("Baseball", "Pitch-grade leaderboard", "/baseball/tools/stuff-leaderboard.html", None, "Every MLB and Triple-A pitcher and pitch, graded on stuff, location, and both together."),
)


def tools(data: Path = DATA) -> list[tuple[str, str, str, str]]:
    return [(sport, title, href, (line(data) if line else None) or e(text)) for sport, title, href, line, text in TOOLS]


def block(rows: list[tuple[str, str, str, str]]) -> str:
    return ('<div class="front-tools" id="today"><h2 class="no-anchor front-h">Tools and ratings</h2>'
            + "".join(f'<div class="front-tool"><span class="kicker">{e(sport)}</span><h3 class="no-anchor"><a href="{e(href)}">{e(title)}</a></h3>'
                      f"<p>{line}</p></div>" for sport, title, href, line in rows)
            + "</div>")


def main() -> int:
    if os.environ.get("QUARTO_PROJECT_RENDER_ALL") not in (None, "1"):
        return 0                                       # quarto preview / single-file renders
    f = OUT / "index.html"
    page = f.read_text(encoding="utf-8")
    if page.count(PLACEHOLDER) != 1:
        print(f"home_today: the home page has {page.count(PLACEHOLDER)} placeholders for the tools column (want 1)", file=sys.stderr)
        return 1
    rows = tools()
    f.write_text(page.replace(PLACEHOLDER, block(rows)), encoding="utf-8", newline="\n")
    print(f"home_today: {len(rows)} tools on the home page")
    return 0


if __name__ == "__main__":
    sys.exit(main())
