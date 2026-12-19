"""The weekly email (REV-6, BULLETIN): written from the committed site data, saved in Kit as a draft.

    python scripts/weekly_email.py            # print the email's HTML (no network)
    python scripts/weekly_email.py --check    # ask Kit who the key belongs to: the plan and whether sending is set up
    python scripts/weekly_email.py --draft    # save the email in Kit as a draft, unless everything in it was already written
    python scripts/weekly_email.py --redraft  # write this week's email over the newest unsent weekly draft instead

It never sends. A draft is read and sent by hand in Kit (every page and email is reviewed before it goes out).

A bulletin, not a table dump: it opens with the week in a few lines, then each sport's story, every sentence written by
rule from `site/data/<sport>/` (the numbers the pages show, nothing typed by hand), and the tables after.
  - The playoff (college football, while `cfp_bracket.json` has games to play): title chances, this round's games, a
    game the ratings call against the seeds, and the playoff record of seeds against the power rating.
  - College basketball: the Sparvi Rating's top ten and the week's movers (against the ratings published a week
    earlier, read from git), the bubble of the ratings' tournament field, the week's closest games between good teams
    by the matchup arithmetic (`cbb/ratings/matchup.py`), and how the recorded forecasts have done (`graded.json`).
  - NFL: net opponent-adjusted EPA per play with garbage time removed: the top ten, the movers, and the teams whose
    records sit furthest from their play.
  - College football ratings: the power rating's top ten and movers.
  - The transfer portal: what the board lists, from its index.
An email is written only when a sport has a week (for basketball, a day) that an earlier email did not cover; each
broadcast's description lists what it covered. Baseball is never in it.

Every link carries `utm_source=newsletter&utm_medium=email`, so a visit from the email is counted as one.
The key is read from KIT_API_KEY and never printed. The repository's logs are public: `--check` prints the plan and
yes/no answers, never an address.

Standard library only (the matchup arithmetic and the tournament field it imports are standard library too).
"""
from __future__ import annotations

import argparse
import html
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "site" / "data"
sys.path[:0] = [str(ROOT), str(ROOT / "site" / "build")]
import cbb_tournament as FIELD  # noqa: E402, N812

from cbb.ratings import matchup as MATCHUP  # noqa: E402, N812

SITE = "https://sparvi.io"
API = "https://api.kit.com/v4"
TOP, MOVERS = 10, 3
WATCH, WATCH_TOP, WATCH_DAYS = 4, 40, 7      # the week's games to watch: both teams in the top 40, closest first
PRIOR_DAYS = 7                               # basketball movers: against the ratings of this many days before
MOVER_POOL = 100                             # basketball movers: teams in the top 100 now or a week ago
CFB_PLAYED = 20                              # the college football ratings get a section only in a week this many teams played
GAP = 8                                      # NFL: places between a record's rank and the play's rank worth a sentence
TEAL, GRAY = "#0f5257", "#5f646d"


# ---------------------------------------------------------------- words

def e(x) -> str:
    return html.escape(str(x))


def signed(v: float, digits: int) -> str:
    s = f"{abs(v):.{digits}f}"
    return ("−" if v < 0 and float(s) != 0 else "+" if float(s) != 0 else "") + s


def pct(p: float) -> str:
    """A chance as a reader says it: whole percents, never 0% or 100% for something that can still happen."""
    v = round(100 * p)
    return "<1%" if v < 1 and p > 0 else ">99%" if v > 99 and p < 1 else f"{v}%"


def in_ten(p: float) -> str:
    n = round(10 * p)
    return {0: "less than once in 10 tries", 10: "nearly every time"}.get(n, f"about {n} times in 10")


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def record(w: int, lost: int) -> str:
    return f"{w}–{lost}"


def day(iso: str) -> str:
    d = date.fromisoformat(iso[:10])
    return f"{d.strftime('%a')} {d.strftime('%b')} {d.day}"


def long_day(iso: str) -> str:
    d = date.fromisoformat(iso[:10])
    return f"{d.strftime('%B')} {d.day}"


def poss(name: str) -> str:
    return name + ("'" if name.endswith("s") else "'s")


def series(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# ---------------------------------------------------------------- the numbers

def _load(data: Path, sport: str, name: str):
    return json.loads((data / sport / name).read_text(encoding="utf-8"))


def _at(s: dict, key: str, i: int):
    v = s.get(key) or []
    return v[i] if -len(v) <= i < len(v) else None


def nfl(data: Path = DATA) -> dict | None:
    meta = _load(data, "nfl", "meta.json")
    wk = _load(data, "nfl", f"team_week_{meta['season']}.json")
    names = {t["id"]: t for t in _load(data, "nfl", "teams.json")}
    if len(wk["weeks"]) < 2:
        return None
    rows = []
    for t in wk["teams"]:
        s = t["series"]["no_gt"]
        net = [None if _at(s, "off_epa_adj", i) is None or _at(s, "def_epa_adj", i) is None
               else _at(s, "off_epa_adj", i) - _at(s, "def_epa_adj", i) for i in (-1, -2)]
        if net[0] is None or t["id"] not in names:
            continue
        team = names[t["id"]]
        rows.append({"id": t["id"], "name": team["name"], "path": f"/nfl/teams/{team['slug']}/", "value": net[0],
                     "change": None if net[1] is None else net[0] - net[1], "played": _at(s, "games", -1) != _at(s, "games", -2)})
    rows.sort(key=lambda r: -r["value"])
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    games = data / "nfl" / f"team_games_{meta['season']}.json"
    if games.exists():
        played = json.loads(games.read_text(encoding="utf-8"))["teams"]
        for r in rows:
            res = [g.get("res") for g in played.get(r["id"], []) if g.get("week", 99) <= wk["weeks"][-1]]
            r["w"], r["l"], r["t"] = res.count("W"), res.count("L"), res.count("T")
    return {"sport": "nfl", "title": "NFL", "season": meta["season"], "week": wk["weeks"][-1], "rows": rows,
            "measure": "Net EPA per play", "digits": 3, "page": "/nfl/tools/team-efficiency.html",
            "note": "Net EPA per play is offense minus defense allowed, adjusted for opponents, garbage time removed. "
                    "These are season-to-date numbers, so one game moves them less each week."}


def cfb(data: Path = DATA) -> dict | None:
    meta = _load(data, "cfb", "meta.json")
    wk = _load(data, "cfb", f"team_week_{meta['season']}.json")
    names = {t["id"]: t for t in _load(data, "cfb", "teams.json")}
    if len(wk["weeks"]) < 2:
        return None
    rows = []
    for t in wk["teams"]:
        s = t["series"]["all"]
        now, before, rank = _at(s, "power", -1), _at(s, "power", -2), _at(s, "rank", -1)
        if now is None or rank is None or t["id"] not in names:
            continue
        team = names[t["id"]]
        rows.append({"name": team["name"], "path": f"/cfb/teams/{team['slug']}/", "value": now, "rank": rank,
                     "change": None if before is None else now - before, "played": _at(s, "games", -1) != _at(s, "games", -2)})
    rows.sort(key=lambda r: (r["rank"], r["name"]))
    if sum(r["played"] for r in rows) < min(CFB_PLAYED, len(rows)):
        return None                                        # a week of a few bowl games moves nothing worth a section
    return {"sport": "cfb", "title": "College football", "season": meta["season"], "week": wk["weeks"][-1], "rows": rows,
            "measure": "Power rating", "digits": 1, "page": "/cfb/tools/team-ratings.html",
            "note": "The power rating is points better than an average FBS team on a neutral field."}


def prior_ratings(through: str, days: int = PRIOR_DAYS, root: Path = ROOT) -> dict | None:
    """The basketball ratings as published through `days` before `through` (or the nearest day before it), read from
    the commits of ratings.json. None without the history (a shallow clone): the movers are then left out, never guessed."""
    target = (date.fromisoformat(through) - timedelta(days=days)).isoformat()
    since = (date.fromisoformat(through) - timedelta(days=days + 14)).isoformat()
    path = "site/data/cbb/ratings.json"
    try:
        shas = subprocess.run(["git", "log", f"--since={since}", "--format=%H", "--", path], cwd=root,
                              capture_output=True, text=True, check=True).stdout.split()
        for sha in shas:                                   # newest first: the first one through the target day
            old = json.loads(subprocess.run(["git", "show", f"{sha}:{path}"], cwd=root, capture_output=True, check=True,
                                            encoding="utf-8").stdout)
            if old.get("through", "") <= target:
                return old
    except (subprocess.CalledProcessError, OSError, ValueError):
        pass
    return None


def cbb(data: Path = DATA, prior: dict | None | bool = True) -> dict | None:
    """The Sparvi Rating's table, each team's change since the ratings a week earlier and its games in that span."""
    f = data / "cbb" / "ratings.json"
    if not f.exists():
        return None
    ratings = json.loads(f.read_text(encoding="utf-8"))
    if prior is True:
        prior = prior_ratings(ratings["through"])
    ok = bool(prior) and prior.get("season") == ratings["season"] and prior.get("through", "") < ratings["through"]
    before = {t["id"]: t for t in prior["teams"]} if ok else {}
    since = prior["through"] if ok else None
    gf = data / "cbb" / "team_games.json"
    games = json.loads(gf.read_text(encoding="utf-8"))["teams"] if gf.exists() else {}
    rank = {t["id"]: t["rank"] for t in ratings["teams"]}
    rows = []
    for t in sorted(ratings["teams"], key=lambda t: (t["rank"], t["team"])):
        week = [g for g in games.get(str(t["id"]), []) if g[4] == "final" and since and since < g[0] <= ratings["through"]]
        b = before.get(t["id"])
        rows.append({"id": t["id"], "name": t["team"], "path": f"/cbb/teams/{t['slug']}/", "value": t["net"], "rank": t["rank"],
                     "w": t["w"], "l": t["l"], "change": None if b is None else t["net"] - b["net"],
                     "pool": t["rank"] <= MOVER_POOL or (b is not None and b["rank"] <= MOVER_POOL),
                     "was": None if b is None else b["rank"], "played": bool(week),
                     "week": [{"name": g[2], "pf": g[5], "pa": g[6], "opp_rank": rank.get(g[1])} for g in week]})
    return {"sport": "cbb", "title": "College basketball", "season": ratings["season"], "through": ratings["through"],
            "since": since, "rows": rows, "measure": "Sparvi Rating", "digits": 1, "page": "/cbb/tools/team-ratings.html",
            "note": "The Sparvi Rating is points per 100 possessions better than an average Division I team, adjusted "
                    "for opponents and where the games were played."}


SPORTS = {"cbb": cbb, "nfl": nfl, "cfb": cfb}


def tag(section: dict) -> str:
    """How a broadcast's description records what it covered: the mark that keeps a week from being sent twice."""
    if section["sport"] == "cbb":
        return f"cbb-{section['season']}-d{section['through'][5:7]}{section['through'][8:10]}"
    return f"{section['sport']}-{section['season']}-w{section['week']:02d}"


def sections(data: Path = DATA, already: str = "", prior: dict | None | bool = True) -> list[dict]:
    out = []
    for sport, build in SPORTS.items():
        try:
            s = build(data, prior) if sport == "cbb" else build(data)
        except FileNotFoundError:
            s = None
        if s and s["rows"] and tag(s) not in already:
            out.append(s)
    return out


def movers(section: dict) -> tuple[list[dict], list[dict]]:
    """The teams that played and moved most, up and down. A change that rounds to zero is not a move."""
    half = 0.5 * 10 ** -section["digits"]
    moved = [r for r in section["rows"] if r["played"] and r.get("pool", True) and r["change"] is not None and abs(r["change"]) >= half]
    up = sorted((r for r in moved if r["change"] > 0), key=lambda r: -r["change"])[:MOVERS]
    down = sorted((r for r in moved if r["change"] < 0), key=lambda r: r["change"])[:MOVERS]
    return up, down


def cfp(data: Path = DATA) -> dict | None:
    """The College Football Playoff while it has games left: title chances and this round's games."""
    f = data / "cfb" / "cfp_bracket.json"
    if not f.exists():
        return None
    b = json.loads(f.read_text(encoding="utf-8"))
    left = [g for g in b.get("games", []) if not g.get("played")]
    if b.get("champion") or not left:
        return None
    rnd = min(g["round"] for g in left)
    now = sorted((g for g in left if g["round"] == rnd), key=lambda g: (g["date"], g["a"]))
    return {"season": b["season"], "name": now[0].get("name", ""), "games": now,
            "teams": sorted((t for t in b["teams"] if not t.get("out")), key=lambda t: -t["reach"][-1]),
            "seed": {t["team"]: t["seed"] for t in b["teams"]}, "record": b.get("record") or {},
            "model": b.get("model", ""), "status": b.get("status", "")}


def bubble(data: Path = DATA) -> dict | None:
    f = FIELD.field(data / "cbb")
    if not f:
        return None
    rows = sorted(f["teams"].values(), key=lambda r: (r["rank"], r["team"]))
    at = [r for r in rows if r["how"] == "at-large"]
    out = [r for r in rows if r["how"] == "out"]
    if len(at) < FIELD.BUBBLE_IN or len(out) < FIELD.BUBBLE_IN:
        return None
    return {"last_in": at[-FIELD.BUBBLE_IN:], "first_out": out[:FIELD.BUBBLE_IN]}


def watch(data: Path = DATA, days: int = WATCH_DAYS) -> list[dict]:
    """The coming week's closest games between two top-40 teams, by the matchup page's arithmetic."""
    rf, gf = data / "cbb" / "ratings.json", data / "cbb" / "team_games.json"
    if not (rf.exists() and gf.exists()):
        return []
    ratings = json.loads(rf.read_text(encoding="utf-8"))
    league = _load(data, "cbb", "meta.json")["matchup"]
    teams = {t["id"]: t for t in ratings["teams"]}
    start = date.fromisoformat(ratings["through"])
    end = (start + timedelta(days=days)).isoformat()
    seen, out = set(), []
    for tid, games in json.loads(gf.read_text(encoding="utf-8"))["teams"].items():
        a = teams.get(int(tid))
        for g in games:
            b = teams.get(g[1])
            if (g[4] != "scheduled" or not a or not b or not (start.isoformat() < g[0] <= end)
                    or a["rank"] > WATCH_TOP or b["rank"] > WATCH_TOP):
                continue
            key = (g[0], *sorted((a["id"], b["id"])))
            if key in seen:
                continue
            seen.add(key)
            home, away = (b, a) if g[3] == "A" else (a, b)
            x = MATCHUP.expected(home, away, "n" if g[3] == "N" else "a", league)
            fav, p = (home, x["p_a"]) if x["p_a"] >= 0.5 else (away, 1 - x["p_a"])
            out.append({"date": g[0], "home": home, "away": away, "neutral": g[3] == "N", "fav": fav, "p": p})
    out.sort(key=lambda r: (r["p"], r["date"], r["fav"]["team"]))
    return sorted(out[:WATCH], key=lambda r: (r["date"], r["p"]))


def graded(data: Path = DATA) -> dict | None:
    f = data / "cbb" / "graded.json"
    if not f.exists():
        return None
    g = json.loads(f.read_text(encoding="utf-8"))
    whole = next((s for s in g.get("slices", []) if s.get("key") == "all"), None)
    return {**whole, "first": g["first"], "through": g["through"]} if whole and whole.get("games") else None


def portal(data: Path = DATA) -> dict | None:
    f = data / "cfb" / "portal" / "index.json"
    if not f.exists():
        return None
    w = max(json.loads(f.read_text(encoding="utf-8"))["windows"], key=lambda w: w["window"])
    return w if w.get("players") else None


def gaps(section: dict) -> tuple[dict | None, dict | None]:
    """The NFL teams whose records sit furthest from their play: the record's place against net EPA per play's."""
    rows = [r for r in section["rows"] if r.get("w", 0) + r.get("l", 0) + r.get("t", 0)]
    if len(rows) < 10:
        return None, None
    share = {r["id"]: (r["w"] + 0.5 * r["t"]) / (r["w"] + r["l"] + r["t"]) for r in rows}
    order = sorted(share.values(), reverse=True)
    place = {i: (order.index(v) + 1 + len(order) - order[::-1].index(v)) / 2 for i, v in share.items()}  # ties share
    diff = {r["id"]: r["rank"] - place[r["id"]] for r in rows}
    over = max(rows, key=lambda r: (diff[r["id"]], -r["rank"]))
    under = min(rows, key=lambda r: (diff[r["id"]], r["rank"]))
    return (over if diff[over["id"]] >= GAP else None), (under if diff[under["id"]] <= -GAP else None)


# ---------------------------------------------------------------- the email

def link(path: str, campaign: str) -> str:
    return f"{SITE}{path}?utm_source=newsletter&utm_medium=email&utm_campaign={campaign}"


def campaign(parts: list[dict]) -> str:
    return "weekly-" + "-".join(tag(s) for s in parts)


class Writer:
    """Turns the numbers into the email's sentences and tables; one campaign tag on every link."""

    P = 'style="margin:0 0 12px;"'
    H2 = 'style="font-size:21px;margin:32px 0 8px;padding-top:14px;border-top:2px solid #16181d;"'
    H3 = 'style="font-size:17px;margin:22px 0 6px;"'
    NOTE = f'style="margin:8px 0 0;font-size:13px;line-height:1.45;color:{GRAY};font-family:Helvetica,Arial,sans-serif;"'
    CELL = 'style="padding:4px 10px 4px 0;border-bottom:1px solid #e6e4de;"'
    NUM = 'style="padding:4px 0 4px 10px;border-bottom:1px solid #e6e4de;text-align:right;white-space:nowrap;"'

    def __init__(self, parts: list[dict], data: Path):
        self.parts, self.data, self.camp = parts, data, campaign(parts)
        self.by = {s["sport"]: s for s in parts}

    def a(self, path: str, text: str) -> str:
        return f'<a href="{e(link(path, self.camp))}" style="color:{TEAL};">{e(text)}</a>'

    def team(self, r: dict) -> str:
        return self.a(r["path"], r["name"])

    def cbb_team(self, t: dict) -> str:
        return self.a(f"/cbb/teams/{t['slug']}/", t["team"])

    def table(self, head: list[str], rows: list[list[str]], left: int = 2) -> str:
        th = "".join(f'<th align="left" {self.CELL}>{e(h)}</th>' if i < left else f"<th {self.NUM}>{e(h)}</th>" for i, h in enumerate(head))
        body = "".join("<tr>" + "".join(f"<td {self.CELL}>{c}</td>" if i < left else f"<td {self.NUM}>{c}</td>"
                                        for i, c in enumerate(r)) + "</tr>" for r in rows)
        return (f'<table role="presentation" cellpadding="0" cellspacing="0" style="border-collapse:collapse;width:100%;'
                f'font-size:15px;font-family:Helvetica,Arial,sans-serif;margin:8px 0 0;"><tr>{th}</tr>{body}</table>')

    # ---- the playoff
    def playoff(self, c: dict) -> tuple[str, list[str]]:
        t, seed = c["teams"], c["seed"]
        fav, nxt = t[0], t[1]
        p, p2 = fav["reach"][-1], nxt["reach"][-1]
        if p - p2 >= 0.1:
            lead = (f"{e(fav['team'])} wins the title in {pct(p)} of the ratings' simulations, the favorite by a distance. "
                    f"{e(nxt['team'])} is next at {pct(p2)}, and the other {len(t) - 2} teams split the remaining {pct(1 - p - p2)}.")
        else:
            lead = (f"{e(fav['team'])} and {e(nxt['team'])} win the title in {pct(p)} and {pct(p2)} of the ratings' "
                    f"simulations: no clear favorite. The other {len(t) - 2} teams split the remaining {pct(1 - p - p2)}.")
        lead += f" Put the other way, the favorite fails to win it {in_ten(1 - p)}."
        rows, flips = [], []
        for g in c["games"]:
            pa = g["p_a"]
            rows.append([e(day(g["date"])), f"({seed.get(g['a'])}) {e(g['a'])} vs ({seed.get(g['b'])}) {e(g['b'])}",
                         e(g["a"] if pa >= 0.5 else g["b"]), f"{abs(g['margin']):.1f}", pct(max(pa, 1 - pa))])
            if seed.get(g["a"], 99) < seed.get(g["b"], 0) and pa < 0.5:
                flips.append((g, 1 - pa))
        close = min(c["games"], key=lambda g: abs(g["p_a"] - 0.5))
        pc = max(close["p_a"], 1 - close["p_a"])
        fc = close["a"] if close["p_a"] >= 0.5 else close["b"]
        notes = [f"The closest game is {e(close['a'])} against {e(close['b'])}: {e(fc)} at {pct(pc)}"
                 + (", not far from a coin flip." if pc < 0.6 else ".")]
        for g, pb in flips:
            notes.append(f"{e(g['a'])} is the higher seed{' and plays at home' if g.get('site') == 'a' else ''}, but the "
                         f"ratings make {e(g['b'])} the favorite at {pct(pb)}.")
        out = [f'<h2 {self.H2}>The playoff: {e(c["name"].lower() or "this round")}</h2>', f"<p {self.P}>{lead}</p>",
               f"<p {self.P}>{' '.join(notes)}</p>",
               self.table(["Day", "Game", "Favorite", "By", "Chance"], rows, left=3)]
        r = c["record"]
        if r.get("n") and r.get("n_disagree"):
            out.append(f'<p style="margin:14px 0 0;">Why the rating and not the seeds: in the {r["n"]} playoff games from '
                       f'{r["seasons"][0]} through {r["seasons"][1]}, the better seed won {r["committee_right"]} and the team '
                       f'with the higher power rating won {r["power_right"]}. In the {r["n_disagree"]} games where the two '
                       f'disagreed, the rating had the winner {r["power_right_when_disagree"]} times.</p>')
        out.append(f"<p {self.NOTE}>Chances from {e(c['model'])}, which is {e(c['status'])}. "
                   f"{self.a('/cfb/playoff/', 'The whole bracket')}.</p>")
        take = [f"Playoff: {e(fav['team'])} wins the title in {pct(p)} of the simulations, {e(nxt['team'])} in {pct(p2)}."]
        if flips:
            g, pb = flips[0]
            take.append(f"The ratings pick {e(g['b'])} over higher-seeded {e(g['a'])} ({pct(pb)}).")
        return "\n".join(out), take

    # ---- college basketball
    def basketball(self, s: dict) -> tuple[str, list[str]]:
        rows, d = s["rows"], s["digits"]
        top, two = rows[0], rows[1]
        lead = (f"{self.team(top)} ({record(top['w'], top['l'])}) leads the Sparvi Rating at {signed(top['value'], d)}, "
                f"{top['value'] - two['value']:.1f} points per 100 possessions ahead of {self.team(two)}.")
        if top["was"] == 1:
            lead += " It held the top spot all week."
        elif top["was"]:
            lead += f" A week ago it was {ordinal(top['was'])}."
        out = [f'<h2 {self.H2}>College basketball</h2>', f"<p {self.P}>{lead}</p>"]
        take = [f"Basketball: {e(top['name'])} leads the Sparvi Rating."]
        up, down = movers(s)
        if up or down:
            lines = [f"<strong>{label}:</strong> " + "; ".join(self.week_line(r, d) for r in group) + "."
                     for label, group in (("Climbed most", up), ("Fell most", down)) if group]
            out.append(f"<p {self.P}>Since the ratings of {e(long_day(s['since']))}. " + " ".join(lines) + "</p>")
            if up:
                take.append(f"{e(up[0]['name'])} climbed most in basketball this week ({signed(up[0]['change'], d)}).")
        out.append(self.table(["#", "Team", "Record", "Rating", "Week"],
                              [[str(r["rank"]), self.team(r), record(r["w"], r["l"]), signed(r["value"], d),
                                "" if r["change"] is None else signed(r["change"], d)] for r in rows[:TOP]]))
        out.append(f"<p {self.NOTE}>{e(s['note'])} Ratings through {e(long_day(s['through']))}. "
                   f"{self.a(s['page'], 'Every team')}.</p>")
        b = bubble(self.data)
        if b:
            last, first = b["last_in"][-1], b["first_out"][0]
            gap = last["net"] - first["net"]
            sent = (f"If the at-large teams were picked by the Sparvi Rating alone, the last four in today would be "
                    f"{series([self.cbb_team(t) for t in b['last_in']])}. The first four out: "
                    f"{series([self.cbb_team(t) for t in b['first_out']])}. {e(last['team'])} is in by {gap:.1f} points "
                    f"per 100 possessions" + (", a margin one good night erases." if gap < 0.5 else "."))
            out.append(f"<h3 {self.H3}>The bubble</h3><p {self.P}>{sent} The field is the ratings', not a guess at the "
                       f"committee's. {self.a('/cbb/tournament/', 'The whole field')}.</p>")
            take.append(f"Basketball's bubble: {e(last['team'])} is the last team in, {e(first['team'])} the first out.")
        games = watch(self.data)
        if games:
            out.append(f"<h3 {self.H3}>Games worth your time</h3><p {self.P}>The closest games between two top-{WATCH_TOP} "
                       f"teams in the coming week, by what the ratings expect.</p>")
            out.append(self.table(["Day", "Game", "Favorite", "Chance"],
                                  [[e(day(g["date"])), f"{self.cbb_team(g['away'])} {'vs' if g['neutral'] else 'at'} {self.cbb_team(g['home'])}",
                                    e(g["fav"]["team"]), pct(g["p"])] for g in games], left=3))
            out.append(f"<p {self.NOTE}>The ratings' arithmetic, not the recorded forecast, which adds game-day "
                       f"information. {self.a('/cbb/tools/matchup.html', 'Try any matchup')}.</p>")
        g = graded(self.data)
        if g:
            out.append(self.scorecard(g))
        return "\n".join(out), take

    def week_line(self, r: dict, d: int) -> str:
        w = sum(1 for g in r["week"] if g["pf"] > g["pa"])
        wins = [g for g in r["week"] if g["pf"] > g["pa"] and g["opp_rank"]]
        losses = [g for g in r["week"] if g["pf"] < g["pa"] and g["opp_rank"]]
        why = ""
        if r["change"] > 0 and wins:
            g = min(wins, key=lambda g: g["opp_rank"])
            why = f", beat {e(g['name'])} (No. {g['opp_rank']}) by {g['pf'] - g['pa']}"
        elif r["change"] < 0 and losses:
            g = max(losses, key=lambda g: g["opp_rank"])
            why = f", lost to {e(g['name'])} (No. {g['opp_rank']}) by {g['pa'] - g['pf']}"
        return f"{self.team(r)} {signed(r['change'], d)} ({record(w, len(r['week']) - w)}{why}; now {ordinal(r['rank'])})"

    def scorecard(self, g: dict) -> str:
        er = g["edge_ratings"]
        s = (f"Sparvi records a forecast before every Division I game and grades it after; the record starts on "
             f"{e(long_day(g['first']))}. Across the {g['games']:,} games graded so far, the forecast missed the final margin "
             f"by {g['mae']:.1f} points on average: {g['edge_home']['est']:.1f} points a game better than picking the home "
             f"team by the usual home margin, and {g['edge_prior']['est']:.1f} better than last season's ratings.")
        if er["lo"] <= 0 <= er["hi"]:
            s += (f" The honest part: against this season's ratings alone, the extra game-day information is worth "
                  f"{er['est']:.1f} points a game so far, with a 90% range of {signed(er['lo'], 1)} to {signed(er['hi'], 1)}. "
                  f"Too early to call.")
        else:
            s += (f" Against this season's ratings alone, the game-day information is worth {signed(er['est'], 1)} points "
                  f"a game (90% range {signed(er['lo'], 1)} to {signed(er['hi'], 1)}).")
        return (f"<h3 {self.H3}>Keeping score</h3><p {self.P}>{s} "
                f"{self.a('/cbb/tools/forecast-record.html', 'The full record')}.</p>")

    # ---- the NFL and the college football ratings
    def ratings(self, s: dict) -> tuple[str, list[str]]:
        rows, d = s["rows"], s["digits"]
        top, two = rows[0], rows[1]
        is_nfl = s["sport"] == "nfl"
        if is_nfl:
            lead = (f"The {self.team(top)} lead in net EPA per play at {signed(top['value'], d)}, ahead of the {self.team(two)} "
                    f"({signed(two['value'], d)}).")
        else:
            lead = (f"{self.team(top)} is first in the power rating at {signed(top['value'], d)}, {top['value'] - two['value']:.1f} "
                    f"points ahead of {self.team(two)} on a neutral field.")
        out = [f'<h2 {self.H2}>{"The NFL" if is_nfl else "College football ratings"}, through week {s["week"]}</h2>',
               f"<p {self.P}>{lead}</p>"]
        take = ([f"NFL: the {e(top['name'])} lead in net EPA per play."] if is_nfl else [])
        if is_nfl:
            over, under = gaps(s)
            bits = []
            if over:
                bits.append(f"The {self.team(over)} are {self.wl(over)} with only the {ordinal(over['rank'])}-best play by net "
                            f"EPA per play: the record is well ahead of the football.")
            if under:
                bits.append(f"The {self.team(under)} are the reverse, {self.wl(under)} with the {ordinal(under['rank'])}-best play.")
            if bits:
                out.append(f"<p {self.P}>{' '.join(bits)} Close games and turnovers move a record more than they move "
                           f"play per snap.</p>")
                g = over or under
                take.append(f"The {e(poss(g['name']))} record ({self.wl(g)}) and play ({ordinal(g['rank'])}) are the furthest apart in the NFL.")
        up, down = movers(s)
        lines = [f"<strong>{label}:</strong> " + "; ".join(f"{self.team(r)} {signed(r['change'], d)} (now {ordinal(r['rank'])})"
                                                          for r in group) + "."
                 for label, group in (("Climbed most", up), ("Fell most", down)) if group]
        if lines:
            out.append(f"<p {self.P}>{' '.join(lines)}</p>")
        wl = is_nfl and all("w" in r for r in rows[:TOP])
        out.append(self.table(["#", "Team"] + (["Record"] if wl else []) + [s["measure"], "Week"],
                              [[str(r["rank"]), self.team(r)] + ([self.wl(r)] if wl else [])
                               + [signed(r["value"], d), "" if r["change"] is None else signed(r["change"], d)] for r in rows[:TOP]]))
        out.append(f"<p {self.NOTE}>{e(s['note'])} {self.a(s['page'], 'Every team, week by week')}.</p>")
        return "\n".join(out), take

    @staticmethod
    def wl(r: dict) -> str:
        return record(r["w"], r["l"]) + (f"–{r['t']}" if r.get("t") else "")

    # ---- the portal
    def portal(self, w: dict) -> str:
        s = f"The board lists {w['players']:,} offensive players" + (f" and {w['defenders']:,} defenders" if w.get("defenders") else "")
        opens = datetime.strptime(w["opens"], "%Y-%m") if w.get("opens") else None
        if opens and w.get("as_of", "")[:7] < w["opens"]:
            s += f" ahead of the {w['window']} window, which opens in {opens.strftime('%B')}."
        else:
            s += f" in the {w['window']} window."
        if w.get("announced"):
            s += f" {w['announced']} of the offensive players come from public announcements the official listing doesn't have yet."
        s += " Every player has a page, and every program a page with its openings."
        return f'<h2 {self.H2}>The transfer portal</h2><p {self.P}>{e(s)} {self.a("/cfb/players/", "The board")}.</p>'

    def render(self) -> str:
        blocks, take = [], []
        c = cfp(self.data)
        if c:
            h, t = self.playoff(c)
            blocks.append(h)
            take += t
        for sport in ("cbb", "nfl", "cfb"):
            if sport in self.by:
                h, t = (self.basketball if sport == "cbb" else self.ratings)(self.by[sport])
                blocks.append(h)
                take += t[:2]
        w = portal(self.data)
        if w:
            blocks.append(self.portal(w))
        brief = "".join(f'<li style="margin:0 0 6px;">{t}</li>' for t in take[:6])
        return "\n".join([
            '<div style="font-family:Georgia,\'Times New Roman\',serif;font-size:17px;line-height:1.55;color:#16181d;max-width:580px;">',
            f'<p style="margin:0 0 4px;font-family:Helvetica,Arial,sans-serif;font-size:13px;letter-spacing:.06em;'
            f'text-transform:uppercase;color:{TEAL};">Sparvi weekly</p>',
            f'<h1 style="font-size:25px;line-height:1.25;margin:0 0 16px;">{e(headline(self.parts, self.data))}</h1>',
            f'<p style="margin:0 0 6px;font-weight:bold;">The week in brief</p><ul style="margin:0 0 8px;padding-left:20px;">{brief}</ul>',
            *blocks,
            f'<p style="margin:32px 0 0;font-size:13px;line-height:1.45;color:{GRAY};font-family:Helvetica,Arial,sans-serif;">'
            f'Every number here comes from the page it links, and each page says how it was made and how it has been '
            f'tested. A chance is a chance: a 70% favorite loses three times in 10. You asked for this email at sparvi.io. '
            f'<a href="{{{{ unsubscribe_url }}}}" style="color:{GRAY};">Stop these emails</a>.</p></div>'])


def render(parts: list[dict], data: Path = DATA) -> str:
    return Writer(parts, data).render()


def headline(parts: list[dict], data: Path = DATA) -> str:
    """The playoff favorite while there is a playoff, else the first sport's leader; the bubble when there is one."""
    c = cfp(data)
    if c:
        t = c["teams"][0]
        head = f"{t['team']} at {pct(t['reach'][-1])} for the title"
    else:
        s = parts[0]
        head = f"{s['rows'][0]['name']} on top of {'the NFL' if s['sport'] == 'nfl' else s['title'].lower()}"
    if any(s["sport"] == "cbb" for s in parts) and bubble(data):
        head += ", and who's on the bubble"
    return head


def subject(parts: list[dict], data: Path = DATA) -> str:
    return f"Sparvi weekly: {headline(parts, data)}"


def preview(parts: list[dict], data: Path = DATA) -> str:
    names = {"cbb": "college basketball's movers and bubble", "nfl": "the NFL's records against its play",
             "cfb": "the college football ratings"}
    return "This week: " + series((["the playoff's chances"] if cfp(data) else []) + [names[s["sport"]] for s in parts]) + "."


# ---------------------------------------------------------------- Kit

class KitError(RuntimeError):
    pass


def call(method: str, path: str, body: dict | None = None, *, key: str, opener=urllib.request.urlopen) -> dict:
    req = urllib.request.Request(API + path, method=method, data=None if body is None else json.dumps(body).encode("utf-8"),
                                 headers={"X-Kit-Api-Key": key, "Content-Type": "application/json", "Accept": "application/json",
                                          "User-Agent": "weekly-email"})
    try:
        with opener(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as err:
        try:
            said = json.loads(err.read().decode("utf-8")).get("errors")
        except Exception:
            said = None
        raise KitError(f"Kit answered {err.code} to {method} {path}: {said or err.reason}") from None


def broadcasts(key: str, opener=urllib.request.urlopen) -> list[dict]:
    seen, after = [], None
    for _ in range(50):
        page = call("GET", "/broadcasts?per_page=500" + (f"&after={after}" if after else ""), key=key, opener=opener)
        seen += page.get("broadcasts", [])
        p = page.get("pagination") or {}
        if not p.get("has_next_page"):
            break
        after = p.get("end_cursor")
    return seen


def covered(key: str, opener=urllib.request.urlopen, skip=None) -> str:
    """The descriptions of every broadcast in the account, drafts included (but `skip`): what was already written."""
    return " ".join((b.get("description") or "") for b in broadcasts(key, opener) if skip is None or b.get("id") != skip)


def unsent(key: str, opener=urllib.request.urlopen) -> dict | None:
    """The newest weekly draft that has not been sent or scheduled: the one --redraft writes over."""
    mine = [b for b in broadcasts(key, opener) if (b.get("description") or "").startswith("weekly ")
            and not b.get("send_at") and b.get("status") in (None, "draft")]
    return max(mine, key=lambda b: (b.get("created_at") or "", b.get("id") or 0), default=None)


def draft_body(parts: list[dict], now: datetime, data: Path = DATA) -> dict:
    return {"subject": subject(parts, data), "preview_text": preview(parts, data), "content": render(parts, data),
            "description": "weekly " + " ".join(tag(s) for s in parts), "public": False,
            "published_at": now.strftime("%Y-%m-%dT%H:%M:%S+00:00"), "send_at": None}


def check(key: str, opener=urllib.request.urlopen) -> list[str]:
    a = (call("GET", "/account", key=key, opener=opener).get("account") or {})
    sending = a.get("sending_addresses") or []
    default = next((s for s in sending if s.get("is_default")), sending[0] if sending else {})
    return [f"plan: {a.get('plan_type')}", f"sending addresses: {len(sending)}",
            f"default sending address verified: {'yes' if default.get('is_verified') else 'no'}",
            f"default sending address has DMARC: {'yes' if default.get('is_dmarc_configured') else 'no'}",
            f"broadcasts readable: {'yes' if covered(key, opener) is not None else 'no'}"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--redraft", action="store_true")
    args = ap.parse_args(argv)
    key = os.environ.get("KIT_API_KEY", "").strip()
    if (args.check or args.draft or args.redraft) and not key:
        print("weekly email: KIT_API_KEY is not set", file=sys.stderr)
        return 1
    try:
        if args.check:
            print("\n".join(check(key)))
            return 0
        target = unsent(key) if args.redraft else None
        if args.redraft and not target:
            print("weekly email: no unsent weekly draft to write over", file=sys.stderr)
            return 1
        already = covered(key, skip=target.get("id") if target else None) if (args.draft or args.redraft) else ""
        parts = sections(DATA, already)
        if not parts:
            print("weekly email: no sport has a week that an earlier email did not cover; nothing written")
            return 0
        if not (args.draft or args.redraft):
            sys.stdout.buffer.write((f"<!-- {subject(parts)} | {preview(parts)} -->\n" + render(parts) + "\n").encode("utf-8"))
            return 0
        body = draft_body(parts, datetime.now(UTC))
        if args.redraft:
            made = call("PUT", f"/broadcasts/{target['id']}", body, key=key).get("broadcast") or {}
            print(f"weekly email: the unsent draft was rewritten in Kit (status {made.get('status')}): {subject(parts)}")
            return 0
        made = call("POST", "/broadcasts", body, key=key).get("broadcast") or {}
        print(f"weekly email: draft saved in Kit (status {made.get('status')}): {subject(parts)}")
        return 0
    except KitError as err:
        print(f"weekly email: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
