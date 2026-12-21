"""The home page's "Today" block (REV-20): the day's findings, each from a committed data file, each linked to its page.

The home page is rebuilt with every data refresh, so the block changes as the data does. A finding is left out when its
file is missing or has nothing to say (no games today, no playoff in progress); with none, the block is removed. Every
date in it is the data's own, never the build's, so a rebuild on unchanged data writes the same page.

    findings(data) -> [html]          # one sentence each, in the order they are shown
    python site/build/home_today.py   # Quarto post-render: fills the placeholder in docs/index.html

Chances, never odds; each model's name and version beside its number, and "experimental" where its file says so.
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
PLACEHOLDER = '<div id="today-findings"></div>'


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
    return (f'<a href="/cbb/today/">{n} college basketball game{"" if n == 1 else "s"} on {e(weekday(t["day"]))}</a>, '
            f'each with a forecast recorded before tip-off.{cited(t.get("model"))}')


def cbb_top(data: Path) -> str | None:
    r = read(data / "cbb" / "ratings.json")
    if not r or not r.get("teams"):
        return None
    t = min(r["teams"], key=lambda t: t["rank"])
    today = read(data / "cbb" / "today.json") or {}
    model = None if today.get("games") else today.get("model")     # the games line, when there is one, already names the model
    return (f'<a href="/cbb/teams/{e(t["slug"])}/">{e(t["team"])}</a> has the best Sparvi Rating in college basketball through '
            f'{e(long_day(r["through"]))}: {sgn(t["net"])} points per 100 possessions against an average team.{cited(model)}')


def cfb_playoff(data: Path) -> str | None:
    b = read(data / "cfb" / "cfp_bracket.json")
    if not b or not b.get("teams"):
        return None
    if b.get("champion"):
        return f'{e(b["champion"])} won the <a href="/cfb/playoff/">College Football Playoff</a>.'
    alive = sorted((t for t in b["teams"] if not t.get("out")), key=lambda t: -t["reach"][-1])
    if len(alive) < 2:
        return None
    a, c = alive[:2]
    return (f'{e(a["team"])} wins the <a href="/cfb/playoff/">College Football Playoff</a> in {a["reach"][-1]:.0%} of simulations and '
            f'{e(c["team"])} in {c["reach"][-1]:.0%}, through the games of {e(long_day(b["through"]))}.{cited(b.get("model"), b.get("status"))}')


def portal(data: Path) -> str | None:
    idx = read(data / "cfb" / "portal" / "index.json")
    live = [w for w in (idx or {}).get("windows", []) if w.get("players")]
    if not live:
        return None
    w = max(live, key=lambda w: w["window"])
    year, month = w["opens"].split("-")
    opens = f"{datetime.date(int(year), int(month), 1):%B} {year}"
    who = f'{w["players"]:,} offensive players' + (f' and {w["defenders"]:,} defenders' if w.get("defenders") else "")
    return f'<a href="/cfb/players/">{who}</a> are on the transfer portal boards for the {e(opens)} window, as of {e(long_day(w["as_of"]))}.'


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
    return (f'Through week {wk["weeks"][k]} of {meta["season"]}, the <a href="/nfl/teams/{e(top["slug"])}/">{e(top["name"])}</a> lead the NFL in '
            f'<a href="/nfl/tools/team-efficiency.html">opponent-adjusted net EPA per play</a> ({sgn(net[top["id"]], 3)}).')


FINDINGS = (cbb_games, cfb_playoff, portal, cbb_top, nfl_top)


def findings(data: Path = DATA) -> list[str]:
    return [x for x in (f(data) for f in FINDINGS) if x]


def block(items: list[str]) -> str:
    if not items:
        return ""
    return ('<section id="today" class="today"><h2>Today</h2><ul class="today-list">'
            + "".join(f"<li>{x}</li>" for x in items) + "</ul></section>")


def main() -> int:
    if os.environ.get("QUARTO_PROJECT_RENDER_ALL") not in (None, "1"):
        return 0                                       # quarto preview / single-file renders
    f = OUT / "index.html"
    page = f.read_text(encoding="utf-8")
    if page.count(PLACEHOLDER) != 1:
        print(f"home_today: the home page has {page.count(PLACEHOLDER)} placeholders for the Today block (want 1)", file=sys.stderr)
        return 1
    items = findings()
    f.write_text(page.replace(PLACEHOLDER, block(items)), encoding="utf-8", newline="\n")
    print(f"home_today: {len(items)} findings on the home page")
    return 0


if __name__ == "__main__":
    sys.exit(main())
