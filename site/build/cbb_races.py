"""Conference title races on the college basketball pages (CBB-CONF-RACE, card cbb_conf_race).

Reads site/data/cbb/races.json (cbb/export_site_data.py: each team's chance to finish first in its conference's regular
season, from simulating the conference games left) and the model's line in site/_generated/models.yml. Writes a section
for each conference page and a line for each team page. Sentences are built by rule from the data. Standard library only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from cbb_teams import e, long_day


def load(data: Path) -> dict | None:
    f = data / "races.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def model(data: Path) -> tuple[str, str]:
    f = data.parents[1] / "_generated" / "models.yml"
    text = f.read_text(encoding="utf-8") if f.exists() else ""
    get = lambda k: (re.search(rf'^\s+{k}: "(.*)"$', text, re.M) or [None, ""])[1]  # noqa: E731
    return get("cbb_conf_race"), get("cbb_conf_race_status")


def pct(p: float) -> str:
    """A chance as the pages print it: under 1% and over 99% are not rounded to 0% or 100%."""
    if p < 0.005:
        return "under 1%"   # no title in 5,000 simulations is not proof a team cannot win one
    if 0.995 < p < 1:
        return "over 99%"
    return f"{round(p * 100)}%"


def _names(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def sentence(race: dict, names: dict[str, str], short: str) -> str:
    """The race in one sentence: who is likeliest, or who won it once no conference game is left."""
    ch = race["chance"]
    best = max(ch.values())
    top = [names[k] for k, v in ch.items() if v == best]
    if race["left"] == 0:
        won = [names[k] for k, v in ch.items() if v > 0]
        return (f"{won[0]} won the {short} regular-season title." if len(won) == 1
                else f"{_names(won)} shared the {short} regular-season title.")
    games = f"{race['left']} conference game{'s' if race['left'] != 1 else ''} left"
    if len(top) > 1:
        return f"{_names(top)} have the best chance to win the {short} regular-season title, {pct(best)} each, with {games}."
    return f"{top[0]} has the best chance to win the {short} regular-season title, {pct(best)}, with {games}."


def conference_section(conf: str, members: list[dict], rec: dict, races: dict | None, short: str, data: Path, table) -> str:
    """The conference page's title-race section, or nothing without the file or the conference."""
    race = (races or {}).get("conferences", {}).get(conf)
    if not race:
        return ""
    by_id = {str(t["id"]): t for t in members}
    names = {k: by_id[k]["team"] for k in race["chance"] if k in by_id}
    if len(names) != len(race["chance"]):
        return ""                              # a team the ratings don't list: leave the section out, never a broken row
    rows = [[f'<a href="/cbb/teams/{e(by_id[k]["slug"])}/">{e(names[k])}</a>', f"{rec[int(k)][0]}–{rec[int(k)][1]}", pct(v)]
            for k, v in race["chance"].items()]
    label, status = model(data)
    cal = races.get("calibration") or []
    over = [c for c in cal if c["lo"] >= 0.8 and c["hi"] <= 0.9]
    cal_s = ""
    if over:
        won, said = round(over[0]["won"] * 100), round(over[0]["predicted"] * 100)
        cal_s = (f" On the 2022 to 2025 seasons, teams given 80% to 90% won the title {won}% of the time, against {said}% given"
                 + (": a favorite's chance has run high." if won < said else "."))
    exp = (f" {e(label)} is {e(status.split(':')[0])}: {e(status.split(':', 1)[1].strip())}." if status.startswith("experimental") else
           (f" {e(label)}, {e(status)}." if label else ""))
    return "\n".join([
        '<h2 id="race">Regular-season title race</h2>',
        f"<p>{e(sentence(race, names, short))}</p>",
        table(["Team", "Conf", "Chance to win the title"], rows),
        f'<p class="note">Chances as of the morning of {e(long_day(races["on"]))}, from {races["sims"]:,} simulations of the {e(short)} '
        "conference games left, each game's chance from Sparvi's team ratings with home court. A team finishes first with the best "
        "conference winning percentage; teams level share the title, and the conference's own tiebreakers are not applied. "
        "Conference tournaments are not part of the race. The ratings are treated as exact, so an early-season favorite's chance "
        f"is less certain than it reads.{e(cal_s)}{exp} "
        '<a href="/cbb/tools/team-ratings.html#method">How the ratings work</a>.</p>'])


def team_line(races: dict | None, t: dict, short: str, href: str) -> str:
    """The team page's line; `href` is the conference page's address."""
    race = (races or {}).get("conferences", {}).get(t["conf"])
    if not race or str(t["id"]) not in race["chance"]:
        return ""
    p = race["chance"][str(t["id"])]
    place = sorted(race["chance"].values(), reverse=True).index(p) + 1
    if race["left"] == 0:
        what = ("won the regular-season title" if p == 1 else "shared the regular-season title" if p > 0 else "did not finish first")
        return f'<p>In the {e(short)}, {e(t["team"])} {what}. <a href="{e(href)}#race">The title race</a>.</p>'
    return (f'<p>{e(t["team"])}\'s chance to win the {e(short)} regular-season title: <strong>{pct(p)}</strong>, '
            f'{"the best" if place == 1 else "the " + _ord(place) + " best"} in the conference, from simulating the conference games left. '
            f'<a href="{e(href)}#race">The title race</a>.</p>')


def _ord(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"
