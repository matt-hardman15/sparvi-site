"""The day's chart images for posting on X (HAB-8, PLAN-growth-2027): each a finding written into a 1200x675
image with the credit inside, the post's text, alt text and the tagged link for the reply.

    python site/build/post_kit.py              # writes posts/<day>/<name>/ (gitignored, never part of the site)

writes, for each candidate that today's data supports:

    image.png   1200x675 (X shows 16:9 whole): the finding as the title, the chart, the credit
    post.txt    the post, at most 280 characters (X's limit), with no link: the link goes in a reply
    alt.txt     the image's description, for X's alt text
    reply.txt   the page's address tagged for X (scripts/utm.py), for the reply under the post

Candidates (basketball, while its season runs): the tournament bubble (bubble), the closest conference title race
(race), today's closest game between two top-100 teams (game), the teams whose record and rating disagree most
(newyear, until January 1) and the hardest and easiest schedules (schedule). Every name and number is read from the committed
site data the pages are made from, and every sentence is built by rule from it. No betting lines and no logos; chances,
never "odds". Run it by path, as team_kit.py: `site` is one of Python's own modules.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sparvi import plotstyle as ps  # noqa: E402
from sparvi.config import ROOT  # noqa: E402

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "site" / "build"))
import cbb_conferences as cc  # noqa: E402
import cbb_tournament as ctn  # noqa: E402
from cbb_teams import long_day, ordinal, sgn  # noqa: E402

from scripts.utm import tagged  # noqa: E402

CBB = ROOT / "site" / "data" / "cbb"
OUT = ROOT / "posts"
SIZE = (1200, 675)
TEAL, FIELD, BETTER = "#0f5257", "#c9c7bf", "#eb6834"
POST_MAX = 280
CLOSE = 0.15                 # a game is close when the favorite's chance is under 65%
REPLY_SITES = ("x",)


def pct(p: float) -> str:
    return "under 1%" if p < 0.005 else "over 99%" if 0.995 < p < 1 else f"{round(p * 100)}%"


def _names(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _figure(title: str):
    ps.apply()
    fig, ax = plt.subplots(figsize=(SIZE[0] / 150, SIZE[1] / 150), dpi=150)
    fig.suptitle(title, x=0.012, ha="left", fontsize=12.5, fontweight="bold", color=ps.INK, wrap=True)
    return fig, ax


TITLE_MAX = 75               # characters that fit one line of the title at this size


def _save(fig, out: Path, foot: str, credit: str, left: float = 0.22) -> None:
    import textwrap
    fig.text(0.012, 0.012, "\n".join(textwrap.wrap(foot, 125)), ha="left", va="bottom", fontsize=8, color=ps.MUTED, linespacing=1.4)
    ps.credit(fig, credit, top=True)                    # the signature, top right, clear of the notes
    fig.subplots_adjust(left=left, right=0.95, top=0.84, bottom=0.2)
    with matplotlib.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(out, dpi=150, metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
    plt.close(fig)


def _dots(ax, labels: list[str], values: list[float], colors: list[str], fmt) -> None:
    """A dot a row on an axis zoomed to the values: for small differences a bar from zero would hide."""
    y = list(range(len(labels)))[::-1]
    lo, hi = min(values), max(values)
    pad = max((hi - lo) * 0.25, 0.3)
    ax.hlines(y, lo - pad, values, color=ps.GRID, lw=1)
    ax.scatter(values, y, s=90, color=colors, zorder=3)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    for yi, v in zip(y, values, strict=True):
        ax.annotate(fmt(v), (v, yi), xytext=(9, 0), textcoords="offset points", va="center", ha="left", fontsize=9, color=ps.INK2)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(-0.7, len(labels) - 0.3)


def _bars(ax, labels: list[str], values: list[float], colors: list[str], fmt) -> None:
    y = list(range(len(labels)))[::-1]
    ax.barh(y, values, color=colors, height=0.62)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    for yi, v in zip(y, values, strict=True):
        ax.text(v, yi, f"  {fmt(v)}", va="center", ha="left", fontsize=9, color=ps.INK2)
    ax.set_xlim(0, max(values) * 1.18 if max(values) > 0 else 1)


# ---- candidates: each returns {name, title, post, alt, path, image(out)} or None ---------------------------------------
def bubble(data: Path) -> dict | None:
    """The last four at-large teams in the ratings' field and the first four out (the tournament hub's own field)."""
    f = ctn.field(data)
    if not f:
        return None
    rows = list(f["teams"].values())
    last = sorted((r for r in rows if r["how"] == "at-large" and r["k"] > f["n_at"] - 4), key=lambda r: r["k"])
    out = sorted((r for r in rows if r["how"] == "out" and r["k"] <= 4), key=lambda r: r["k"])
    if len(last) < 4 or len(out) < 4:
        return None
    through = long_day(f["through"])
    title = "The bubble by the Sparvi Rating: last four in, first four out"
    gap = last[-1]["net"] - out[0]["net"]
    post = (f"If the at-large teams were picked by the Sparvi Rating alone, the last four in today would be "
            f"{_names([r['team'] for r in last])}. First four out: {_names([r['team'] for r in out])}. "
            f"{last[-1]['team']} is in by {gap:.1f} points per 100 possessions.")
    alt = (f"Dot chart of the Sparvi Rating for the last four at-large teams in the ratings' tournament field "
           f"({', '.join(f'{r['team']} {sgn(r['net'])}' for r in last)}) and the first four out "
           f"({', '.join(f'{r['team']} {sgn(r['net'])}' for r in out)}), through {through}.")

    def image(dest: Path) -> None:
        fig, ax = _figure(title)
        ts = last + out
        _dots(ax, [f"{r['team']} ({r['w']}–{r['l']})" for r in ts], [r["net"] for r in ts],
              [TEAL] * len(last) + [FIELD] * len(out), sgn)
        ax.axhline(len(out) - 0.5, color=ps.MUTED, lw=1, ls="--")
        ax.set_xlabel("Sparvi Rating: points per 100 possessions better than an average Division I team")
        _save(fig, dest, f"Teal: in. Gray: out. Each conference's best-rated team is in; the next {f['n_at']} by rating fill the "
              f"{ctn.FIELD_SIZE}-team field. Through {through}.", "sparvi.io/cbb/tournament/")
    return {"name": "bubble", "title": title, "post": post, "alt": alt, "path": "/cbb/tournament/", "image": image}


def race(data: Path) -> dict | None:
    """The conference title race whose two likeliest champions are closest, among races with a clear favorite pair."""
    rf = data / "races.json"
    if not rf.exists():
        return None
    races = json.loads(rf.read_text(encoding="utf-8"))
    teams = {str(t["id"]): t for t in json.loads((data / "ratings.json").read_text(encoding="utf-8"))["teams"]}
    live = []
    for conf, r in races["conferences"].items():
        ch = sorted(r["chance"].items(), key=lambda kv: (-kv[1], kv[0]))
        if r["left"] and len(ch) >= 2 and ch[0][1] + ch[1][1] >= 0.5 and all(k in teams for k, _ in ch):
            live.append((ch[0][1] - ch[1][1], conf, ch, r))
    if not live:
        return None
    _, conf, ch, r = min(live, key=lambda x: (x[0], x[1]))
    short, on = cc.name(conf), long_day(races["on"])
    shown = [(k, v) for k, v in ch if v >= 0.01][:8]
    lead = ", ".join(f"{teams[k]['team']} {pct(v)}" for k, v in shown[:3])
    title = f"{short} regular-season title chances, {on}"
    post = (f"The closest conference title race in college basketball today is the {short}'s: {lead}. "
            f"{r['left']} conference games left, simulated 5,000 times with the Sparvi Rating.")
    alt = (f"Bar chart of each {short} team's chance to win the regular-season title as of {on}: "
           + ", ".join(f"{teams[k]['team']} {pct(v)}" for k, v in shown) + ".")
    state = (races.get("model") or {}).get("state", "")

    def image(dest: Path) -> None:
        fig, ax = _figure(title)
        _bars(ax, [teams[k]["team"] for k, _ in shown], [v * 100 for _, v in shown],
              [TEAL] + [FIELD] * (len(shown) - 1), lambda v: pct(v / 100))
        ax.set_xlabel("Chance to finish first in conference play (%)")
        _save(fig, dest, f"5,000 simulations of the {r['left']} {short} games left with the Sparvi Rating; tied teams share the title. "
              f"Teams under 1% left out.{' The title model is experimental.' if state == 'experimental' else ''}",
              f"sparvi.io/{cc.path(conf)}/")
    return {"name": "race", "title": title, "post": post, "alt": alt, "path": f"/{cc.path(conf)}/", "image": image}


def game(data: Path) -> dict | None:
    """Today's game between two top-100 teams that the ratings call closest."""
    tf = data / "today.json"
    if not tf.exists():
        return None
    today = json.loads(tf.read_text(encoding="utf-8"))
    rank = {t["id"]: t for t in json.loads((data / "ratings.json").read_text(encoding="utf-8"))["teams"]}
    gs = [g for g in today["games"] if rank.get(g["home_id"], {}).get("rank", 999) <= 100 and rank.get(g["away_id"], {}).get("rank", 999) <= 100]
    if not gs:
        return None
    g = min(gs, key=lambda g: (abs(g["p_home"] - 0.5), g["id"]))
    if abs(g["p_home"] - 0.5) > CLOSE:
        return None                                  # no close game among them today: not worth a post
    home, away = rank[g["home_id"]], rank[g["away_id"]]
    fav, dog = (home, away) if g["p_home"] >= 0.5 else (away, home)
    p = max(g["p_home"], 1 - g["p_home"])
    m = abs(g["margin"])
    where = "on a neutral court" if g["neutral"] else f"at {home['team']}"
    day = long_day(today["day"])
    title = f"{away['team']} at {home['team']}" if not g["neutral"] else f"{away['team']} vs. {home['team']}"
    title = next(x for x in (f"{title}: the closest game today between top-100 teams", f"{title}: today's closest game", title)
                 if len(x) <= TITLE_MAX or x == title)
    post = (f"Closest game today between two top-100 teams by the Sparvi Rating: {fav['team']} ({ordinal(fav['rank'])}) and "
            f"{dog['team']} ({ordinal(dog['rank'])}) {where}. {fav['team']} has a {pct(p)} chance and is expected to win by {m:.1f}.")
    alt = (f"Bar showing {fav['team']}'s {pct(p)} chance to beat {dog['team']} {where} on {day}, from the Sparvi Rating, "
           f"with an expected margin of {m:.1f} points.")

    def image(dest: Path) -> None:
        fig, ax = _figure(title)
        _bars(ax, [f"{fav['team']} ({ordinal(fav['rank'])})", f"{dog['team']} ({ordinal(dog['rank'])})"], [p * 100, (1 - p) * 100],
              [TEAL, FIELD], lambda v: pct(v / 100))
        ax.set_xlim(0, 100)
        ax.set_xlabel("Chance to win (%)")
        lo, hi = sorted((abs(g["lo80"]), abs(g["hi80"]))) if (g["lo80"] > 0) == (g["hi80"] > 0) else (None, None)
        rng = (f"80% of results expected between {fav['team']} by {lo:.0f} and by {hi:.0f}" if lo is not None
               else "the 80% range of results runs from either team winning")
        _save(fig, dest, f"Expected margin {fav['team']} by {m:.1f} {where}; {rng}. Ranks are among all Division I teams.",
              "sparvi.io/cbb/today/")
    return {"name": "game", "title": title, "post": post, "alt": alt, "path": "/cbb/today/", "image": image}


def _has_page(rel: str) -> bool:
    """A post links a page, so its candidate waits until the page is in the site (tests replace this)."""
    return (ROOT / "site" / rel).exists()


def _fits(*texts: str) -> str:
    """The first wording that fits a post; the last is the shortest and is returned whatever its length (build refuses it)."""
    return next((t for t in texts if len(t) <= POST_MAX), texts[-1])


def newyear(data: Path) -> dict | None:
    """CBB-NONCONF: the teams whose record and rating place them furthest apart in their conference, while the
    article's table is still being remade (through January 1). Nothing once it is kept, or before the page exists."""
    nf = data / "nonconf.json"
    if not nf.exists() or not _has_page("cbb/nonconference-record/index.qmd"):
        return None
    doc = json.loads(nf.read_text(encoding="utf-8"))
    now = doc["now"]
    over = [r for r in now["teams"] if r["gap"] >= doc["gap"]][:4]
    under = [r for r in now["teams"] if r["gap"] <= -doc["gap"]][-4:]
    if now["frozen"] or len(over) < 2 or not under:
        return None
    on = long_day(now["through"])
    said = lambda r, rec=True: (f"{r['team']} is {r['w']}–{r['l']} and " if rec else f"{r['team']} is ") + (  # noqa: E731
        f"{ordinal(r['rec_rank'])} of {r['of']} in the {r['conf']} by record, {ordinal(r['rate_rank'])} by rating.")
    a, b, c = over[0], over[1], under[-1]
    close = f"Since {doc['fit_label'].split(' to ')[0]}, the rating on January 1 has been the better guide to conference results."
    lead = "A record says little before conference play."
    post = _fits(f"{lead} {said(a)} {said(b)} {said(c, False)} {close}", f"{lead} {said(a)} {said(c, False)} {close}",
                 f"{lead} {said(a)} {said(c, False)}", f"{lead} {said(a)}")
    title = "Where record and rating disagree most"
    shown = over + under
    alt = (f"Chart of {len(shown)} teams' places in their conferences by record and by Sparvi Rating through {on}: "
           + "; ".join(f"{r['team']} {ordinal(r['rec_rank'])} by record and {ordinal(r['rate_rank'])} by rating of {r['of']}" for r in shown) + ".")

    def image(dest: Path) -> None:
        fig, ax = _figure(title)
        y = list(range(len(shown)))[::-1]
        ax.hlines(y, [r["rec_rank"] for r in shown], [r["rate_rank"] for r in shown], color=ps.GRID, lw=2)
        ax.scatter([r["rec_rank"] for r in shown], y, s=90, color=FIELD, zorder=3, label="Place in conference by record")
        ax.scatter([r["rate_rank"] for r in shown], y, s=90, color=TEAL, zorder=4, label="By Sparvi Rating")
        ax.set_yticks(y, [f"{r['team']} ({r['w']}–{r['l']}, {r['conf']})" for r in shown])
        ax.grid(axis="y", visible=False)
        top = max(r["of"] for r in shown)
        ax.set_xlim(top + 0.7, 0.3)                       # first place on the right
        ax.set_xticks([t for t in (1, 5, 10, 15, 20) if t <= top])
        ax.set_ylim(-0.7, len(shown) - 0.3)
        ax.set_xlabel("Place in its conference (1 is first)")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8, borderaxespad=0.2)
        _save(fig, dest, f"Games through {on}. Each team's place among its conference's teams by share of games won and by Sparvi Rating. "
              f"From {doc['fit_label']}, teams {doc['gap']} or more places higher by record finished below their conference's average.",
              "sparvi.io/cbb/nonconference-record/", left=0.34)
    return {"name": "newyear", "title": title, "post": post, "alt": alt, "path": "/cbb/nonconference-record/", "image": image}


def schedule(data: Path) -> dict | None:
    """CBB-SOS: the hardest and easiest schedules so far, and the hardest games left. Nothing before the page's builder exists."""
    try:
        import cbb_schedule as cs
    except ImportError:
        return None
    doc = cs.load(data)
    ranked = sorted((r for r in (doc or {}).get("rows", []) if r["rank"] is not None), key=lambda r: r["rank"])
    if len(ranked) < 20:
        return None
    on = long_day(doc["through"])
    hard, easy = ranked[:5], ranked[-5:]
    ahead = min((r for r in doc["rows"] if r["left_rank"] is not None), key=lambda r: r["left_rank"], default=None)
    first = (f"The hardest schedule in college basketball so far is {hard[0]['team']}'s: over {hard[0]['played']} games, its opponents average "
             f"{sgn(hard[0]['so_far'])} points per 100 possessions better than an average team, after home court.")
    then = f" Next: {hard[1]['team']} and {hard[2]['team']}."
    last = f" The easiest: {easy[-1]['team']} ({sgn(easy[-1]['so_far'])})."
    left = f" {ahead['team']} has the hardest games left." if ahead else ""
    post = _fits(first + then + last + left, first + last + left, first + last, first)
    title = "The hardest and easiest schedules so far"
    shown = hard + easy
    alt = (f"Chart of the five hardest and five easiest schedules in Division I through {on}, as the opponents' average Sparvi Rating "
           "after home court: " + ", ".join(f"{r['team']} {sgn(r['so_far'])}" for r in shown) + ".")

    def image(dest: Path) -> None:
        fig, ax = _figure(title)
        _dots(ax, [f"{r['team']} ({r['w']}–{r['l']})" for r in shown], [r["so_far"] for r in shown], [TEAL] * 5 + [FIELD] * 5, sgn)
        ax.set_xlabel("Opponents' average rating, after home court (points per 100 possessions)")
        _save(fig, dest, f"Games through {on} against rated opponents; every opponent rated as it stands today. "
              f"Zero is a schedule of average Division I teams on neutral floors. {len(ranked)} teams ranked.",
              f"sparvi.io/{cs.PATH}/", left=0.3)
    return {"name": "schedule", "title": title, "post": post, "alt": alt, "path": f"/{cs.PATH}/", "image": image}


CANDIDATES = (bubble, race, game, newyear, schedule)


def build(data: Path = CBB, out: Path = OUT) -> list[Path]:
    tf = data / "today.json"                       # the posts are for the day the forecasts are for
    day = json.loads(tf.read_text(encoding="utf-8"))["day"] if tf.exists() else json.loads((data / "ratings.json").read_text(encoding="utf-8"))["through"]
    made = []
    for make in CANDIDATES:
        c = make(data)
        if not c:
            continue
        if len(c["title"]) > TITLE_MAX:
            raise ValueError(f"post_kit: the {c['name']} title is {len(c['title'])} characters, over {TITLE_MAX}")
        if len(c["post"]) > POST_MAX:
            raise ValueError(f"post_kit: the {c['name']} post is {len(c['post'])} characters, over {POST_MAX}")
        d = out / day / c["name"]
        d.mkdir(parents=True, exist_ok=True)
        c["image"](d / "image.png")
        (d / "post.txt").write_text(c["post"] + "\n", encoding="utf-8", newline="\n")
        (d / "alt.txt").write_text(c["alt"] + "\n", encoding="utf-8", newline="\n")
        campaign = f"post-{c['name']}-{day}"
        (d / "reply.txt").write_text("".join(f"{s}: {tagged(c['path'], campaign, s)}\n" for s in REPLY_SITES), encoding="utf-8", newline="\n")
        made.append(d)
    return made


if __name__ == "__main__":
    for d in build():
        print(d.relative_to(ROOT).as_posix(), "|", (d / "post.txt").read_text(encoding="utf-8").strip())
