"""A share kit for one college football or basketball team (GROWTH-3; basketball since GSC-4, Dec 2026): what to hand
a writer or post about that team.

    python site/build/team_kit.py --team memphis
    python site/build/team_kit.py --sport cbb --team syracuse

writes four files to team-kit/<slug>/ (gitignored, never part of the site):

    chart.png     1200x675: football, the team's power rating by week this season against every FBS team; basketball,
                  its offense and defense ratings against every Division I team's (the data keeps no history by date)
    finding.txt   the finding in two sentences, from the same numbers as the chart and the team's page
    embed.html    a snippet a writer can paste, with a credit link to the team's page
    links.txt     the team page's address tagged three ways (outreach, reddit, x) by scripts/utm.py

Every name and number is read from the committed site data (site/data/cfb or site/data/cbb), the files the team's page is
made from, so the kit and the page agree; a basketball finding is the page's own summary and poll sentences. No photos or logos. The tagged links are for use off the site only.

Run it by path: `python -m site.build.team_kit` cannot work, because `site` is one of Python's own modules.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402

from sparvi import plotstyle as ps  # noqa: E402
from sparvi.config import ROOT, cfb  # noqa: E402

sys.path.insert(0, str(ROOT))
from cfb.team_summary import League, power_n, power_rank, power_str  # noqa: E402
from scripts.utm import BASE, SOURCES, tagged  # noqa: E402

DATA = ROOT / "site" / "data" / "cfb"
OUT = ROOT / "team-kit"
TEAL, FIELD = "#0f5257", "#d9d7d0"
SIZE = (1200, 675)


def load(data: Path, season: int) -> tuple[list[dict], dict, League]:
    teams = json.loads((data / "teams.json").read_text(encoding="utf-8"))
    weeks = json.loads((data / f"team_week_{season}.json").read_text(encoding="utf-8"))
    games = json.loads((data / f"team_games_{season}.json").read_text(encoding="utf-8"))
    return teams, weeks, League(weeks, games, teams)


def points(v: float) -> str:
    return f"{abs(v):.1f} {'point' if abs(v) == 1 else 'points'}"


def path_of(L: League, tid: str, weeks: list[int]) -> dict:
    """The season's shape, from the weekly ratings: where it stands, its low and high and the weeks they came after
    (the latest week on a tie), and which of the two it has moved further from."""
    s = L.series[tid]["power"]
    rated = [(w, v) for w, v in zip(weeks, s, strict=True) if v is not None]
    lo = min(rated, key=lambda x: (x[1], -x[0]))
    hi = max(rated, key=lambda x: (x[1], x[0]))
    now = rated[-1][1]
    rise, fall = round(now - lo[1], 1), round(hi[1] - now, 1)
    return {"now": now, "lo": lo, "hi": hi, "rise": rise, "fall": fall,
            "move": "flat" if rise == 0 and fall == 0 else "rise" if rise >= fall else "fall"}


def finding(L: League, t: dict, season: int, weeks: list[int]) -> str:
    """Two sentences by rule: where the team stands, then the larger move of its season."""
    tid, p = t["id"], path_of(L, t["id"], weeks)
    first = (f"Through week {L.week} of {season}, {t['name']} is {L.record(tid)} with a power rating of {power_str(p['now'])} points against an "
             f"average FBS team, {power_rank(L, tid)} of {power_n(L)}.")
    if p["move"] == "rise":
        second = f"That is {points(p['rise'])} above its low for the season, {power_str(p['lo'][1])} after week {p['lo'][0]}."
        if p["fall"] == 0:
            second = f"That is its high for the season, {points(p['rise'])} above its low of {power_str(p['lo'][1])} after week {p['lo'][0]}."
    elif p["move"] == "fall":
        second = f"That is {points(p['fall'])} below its high for the season, {power_str(p['hi'][1])} after week {p['hi'][0]}."
        if p["rise"] == 0:
            second = f"That is its low for the season, {points(p['fall'])} below its high of {power_str(p['hi'][1])} after week {p['hi'][0]}."
    else:
        second = "Its rating has not moved all season."
    return f"{first} {second}"


def chart(L: League, t: dict, season: int, weeks: list[int], out: Path) -> None:
    """The team's rating by week in the brand teal over every other FBS team's in gray, on one axis, with its low,
    its high and where it stands marked. 1200x675 exactly (no tight bounding box)."""
    tid, p = t["id"], path_of(L, t["id"], weeks)
    ps.apply()
    fig, ax = plt.subplots(figsize=(SIZE[0] / 150, SIZE[1] / 150), dpi=150)
    x = list(range(len(weeks)))
    for other, s in L.series.items():
        if other != tid and s.get("power"):
            ax.plot(x, [float("nan") if v is None else v for v in s["power"]], color=FIELD, lw=0.6, zorder=1)
    mine = [float("nan") if v is None else v for v in L.series[tid]["power"]]
    ax.axhline(0, color=ps.MUTED, lw=0.8, ls="--", zorder=2)
    near = abs(p["now"]) < 3                               # the team's own end label sits by the zero line: label it below
    under = near and p["now"] >= 0
    ax.annotate("average FBS team", (len(weeks) - 1 + 2.15, 0), textcoords="offset points", xytext=(0, -16 if under else 16 if near else 3),
                va="top" if under else "bottom", ha="right", fontsize=7.5, color=ps.MUTED)
    ax.plot(x, mine, color=TEAL, lw=2.6, zorder=4, solid_capstyle="round")
    for (w, v), word in ((p["lo"], "low"), (p["hi"], "high")):
        i = len(weeks) - 1 - weeks[::-1].index(w)
        if i != len(weeks) - 1 and p["lo"][1] != p["hi"][1]:
            ax.scatter([i], [v], s=26, color=TEAL, edgecolor="white", lw=0.8, zorder=5)
            ax.annotate(f"{word} {power_str(v)}", (i, v), textcoords="offset points", xytext=(0, 9 if word == "high" else -14),
                        ha="center", fontsize=8, color=TEAL)
    ax.scatter([x[-1]], [p["now"]], s=44, color=TEAL, edgecolor="white", lw=1, zorder=6)
    ax.annotate(f"{power_str(p['now'])}\n{power_rank(L, tid, short=True)} of {power_n(L)}", (x[-1], p["now"]), textcoords="offset points",
                xytext=(9, 0), ha="left", va="center", fontsize=9.5, fontweight="bold", color=TEAL)
    ax.set_xlim(-0.4, len(weeks) - 1 + 2.2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(w) for w in weeks])
    ax.set_xlabel(f"After week, {season} season")
    ax.set_ylabel("Power rating (points against an average FBS team)")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"{t['name']}: power rating by week, {season}", pad=12)
    fig.text(0.012, 0.012, f"Gray: the other {power_n(L) - 1} FBS teams. {L.record(tid)} through week {L.week}.", ha="left", va="bottom",
             fontsize=8, color=ps.MUTED)
    ps.credit(fig, f"sparvi.io/cfb/teams/{t['slug']}/")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.14)
    with matplotlib.rc_context({"savefig.bbox": "standard"}):          # the shared style trims figures; this one has a fixed size
        fig.savefig(out, dpi=150, metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
    plt.close(fig)


def embed(t: dict, season: int, text: str) -> str:
    """A figure a writer can paste: they host chart.png themselves; the caption carries the finding and the credit.
    The credit link is the plain address (a writer's page is not a campaign of ours)."""
    url = f"{BASE}/cfb/teams/{t['slug']}/"
    alt = f"{t['name']} power rating by week, {season}, against every FBS team"
    return (f'<figure>\n  <img src="chart.png" alt="{html.escape(alt, quote=True)}" width="{SIZE[0]}" height="{SIZE[1]}" style="max-width:100%;height:auto">\n'
            f'  <figcaption>{html.escape(text)} Source: <a href="{url}">Sparvi, {html.escape(t["name"])} football by week</a>.</figcaption>\n</figure>\n')


def links(t: dict) -> str:
    path, campaign = f"/cfb/teams/{t['slug']}/", f"team-kit-{t['slug']}"[:60]
    return "".join(f"{source}: {tagged(path, campaign, source)}\n" for source in ("outreach", "reddit", "x") if source in SOURCES)


CBB = ROOT / "site" / "data" / "cbb"


def cbb_load(data: Path = CBB) -> tuple[dict, dict]:
    """(ratings file, meta file) of college basketball, as its team pages read them."""
    return (json.loads((data / "ratings.json").read_text(encoding="utf-8")), json.loads((data / "meta.json").read_text(encoding="utf-8")))


def cbb_module():
    sys.path.insert(0, str(ROOT / "site" / "build"))
    import cbb_teams
    return cbb_teams


def cbb_finding(t: dict, ratings: dict, label: str) -> str:
    """The team page's own sentences: record, net rating and rank, the side that ranks higher, and the AP poll beside it."""
    ct = cbb_module()
    return " ".join(x for x in (ct.summary(t, len(ratings["teams"]), label, ratings["through"]), ct.poll_sentence(t, ratings.get("ap_date"))) if x)


def cbb_chart(t: dict, ratings: dict, label: str, out: Path) -> None:
    """Offense (across) against defense (up) for every Division I team in gray, this team in the brand teal and named,
    an average team's lines dashed; up and to the right is better on both. 1200x675 exactly."""
    ct = cbb_module()
    teams, n = ratings["teams"], len(ratings["teams"])
    ps.apply()
    fig, ax = plt.subplots(figsize=(SIZE[0] / 150, SIZE[1] / 150), dpi=150)
    ax.scatter([x["off"] for x in teams if x["id"] != t["id"]], [x["def"] for x in teams if x["id"] != t["id"]], s=10, color=FIELD, zorder=1)
    ax.axhline(0, color=ps.MUTED, lw=0.8, ls="--", zorder=2)
    ax.axvline(0, color=ps.MUTED, lw=0.8, ls="--", zorder=2)
    ax.scatter([t["off"]], [t["def"]], s=70, color=TEAL, edgecolor="white", lw=1, zorder=5)
    ax.annotate(f"{t['team']}\nSparvi Rating {ct.sgn(t['net'])}, {ct.ordinal(t['rank'])} of {n}", (t["off"], t["def"]), textcoords="offset points",
                xytext=(10, 0), ha="left", va="center", fontsize=9.5, fontweight="bold", color=TEAL,
                path_effects=[pe.withStroke(linewidth=3, foreground="white")])
    ax.set_xlabel("Offense: points scored above average per 100 possessions")
    ax.set_ylabel("Defense: points prevented above\naverage per 100 possessions")
    ax.set_title(f"{t['team']} basketball: offense and defense, {label}", pad=12)
    fig.text(0.012, 0.012, f"Gray: the other {n - 1} Division I teams, through {ct.long_day(ratings['through'])}. {t['w']}–{t['l']}. "
             "Up and right is better.", ha="left", va="bottom", fontsize=8, color=ps.MUTED)
    ps.credit(fig, f"sparvi.io/cbb/teams/{t['slug']}/")
    fig.subplots_adjust(left=0.1, right=0.985, top=0.9, bottom=0.14)
    with matplotlib.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(out, dpi=150, metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
    plt.close(fig)


def cbb_build(slug: str, data: Path = CBB, out: Path = OUT) -> Path:
    ratings, meta = cbb_load(data)
    t = next((x for x in ratings["teams"] if x["slug"] == slug), None)
    if t is None:
        raise SystemExit(f"team_kit: no college basketball team with the slug {slug!r} (see site/data/cbb/teams.json)")
    label = meta["season_label"]
    d = out / f"cbb-{slug}"
    d.mkdir(parents=True, exist_ok=True)
    text = cbb_finding(t, ratings, label)
    cbb_chart(t, ratings, label, d / "chart.png")
    url = f"{BASE}/cbb/teams/{slug}/"
    alt = f"{t['team']} basketball offense and defense ratings, {label}, against every Division I team"
    (d / "finding.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    (d / "embed.html").write_text(
        f'<figure>\n  <img src="chart.png" alt="{html.escape(alt, quote=True)}" width="{SIZE[0]}" height="{SIZE[1]}" style="max-width:100%;height:auto">\n'
        f'  <figcaption>{html.escape(text)} Source: <a href="{url}">Sparvi, {html.escape(t["team"])} basketball ratings</a>.</figcaption>\n</figure>\n',
        encoding="utf-8", newline="\n")
    path, campaign = f"/cbb/teams/{slug}/", f"team-kit-cbb-{slug}"[:60]
    (d / "links.txt").write_text("".join(f"{s}: {tagged(path, campaign, s)}\n" for s in ("outreach", "reddit", "x") if s in SOURCES),
                                 encoding="utf-8", newline="\n")
    return d


def build(slug: str, data: Path = DATA, out: Path = OUT, season: int | None = None) -> Path:
    season = season or cfb().season
    teams, wf, L = load(data, season)
    t = next((x for x in teams if x["slug"] == slug), None)
    if t is None:
        raise SystemExit(f"team_kit: no college football team with the slug {slug!r} (see site/data/cfb/teams.json)")
    if L.val(t["id"], "power") is None:
        raise SystemExit(f"team_kit: {t['name']} has no power rating in {season}")
    d = out / slug
    d.mkdir(parents=True, exist_ok=True)
    text = finding(L, t, season, wf["weeks"])
    chart(L, t, season, wf["weeks"], d / "chart.png")
    (d / "finding.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    (d / "embed.html").write_text(embed(t, season, text), encoding="utf-8", newline="\n")
    (d / "links.txt").write_text(links(t), encoding="utf-8", newline="\n")
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Write a share kit for one team to team-kit/<slug>/ (basketball: team-kit/cbb-<slug>/).")
    ap.add_argument("--team", required=True, help="the team's slug, as in its page address /cfb/teams/<slug>/ or /cbb/teams/<slug>/")
    ap.add_argument("--sport", choices=("cfb", "cbb"), default="cfb")
    a = ap.parse_args()
    where = cbb_build(a.team) if a.sport == "cbb" else build(a.team)
    print(f"team_kit: {where.relative_to(ROOT).as_posix()}/ (chart.png, finding.txt, embed.html, links.txt)")
    print((where / "finding.txt").read_text(encoding="utf-8").strip())
