"""Static baseball player pages (PLAN-seo S2). Quarto post-render step, before seo.py.

For every player in site/data/baseball/players/ it writes /baseball/players/<slug>-<id>/index.html:
the site's page shell (rendered by Quarto from site/baseball/players/template/), the player's own title,
description, and canonical URL, a data-driven summary, the season's numbers as plain HTML tables, and
the player's data embedded in the page for the interactive charts (site/assets/js/player.js). One file
per player; the per-player JSON files are removed from the output.

- Indexed pages: players at or above the PLAN-seo S2 thresholds (summarize.indexable). The rest keep a
  page, since tools link to every player, but it is noindex and left out of the sitemap.
- Old paths (site/data/baseball/player_urls.json, which only grows): a noindex redirect to the current
  page. A player in the registry with no data this season keeps his page, built from his last season in
  site/data/baseball/archive/players_<season>.json (sparvi/player_archive.py): static numbers, no charts.
- Team pages (baseball_teams.py): /baseball/teams/, 30 Triple-A rosters, 30 MLB staffs; sitemap-baseball-teams.xml.
- sitemap-baseball-players.xml (while the group is in HELD, `_held-baseball-players.xml`: no sitemap, every page noindex): lastmod is the last commit that changed the player's data file or the
  page code, not the build time.
- /baseball/players/ (the A-Z index) gets its list here.

Standard library only (social.py is the one post-render step that needs the project's virtualenv).
"""
from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseball_teams as bt  # noqa: E402
import cbb_conferences as cc  # noqa: E402
import cbb_teams as ct  # noqa: E402
import cbb_tournament as ctn  # noqa: E402
import cfb_players as cp  # noqa: E402
import cfb_latest as cl  # noqa: E402
import cfb_draft as cd  # noqa: E402
import cfb_playoff as cpo  # noqa: E402, I001
import nfl_playoffs as npo  # noqa: E402, I001
import cbb_today as ctd  # noqa: E402, I001
import cfb_losses as clo  # noqa: E402, I001
import cfb_programs as cg  # noqa: E402
import jsonld  # noqa: E402
import summarize as sm  # noqa: E402
import cbb_players as cq  # noqa: E402, I001  (after cbb_teams, which it imports)
import cbb_leaders as cx  # noqa: E402, I001
import cbb_schedule as cs  # noqa: E402, I001

SITE = Path(__file__).resolve().parents[1]
REPO = SITE.parent
OUT = Path(os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", REPO / "docs"))
if not OUT.is_absolute():
    OUT = SITE / OUT
DATA = SITE / "data" / "baseball"
BASE = "https://sparvi.io/"
PREFIX = "baseball/players/"
SHELL = OUT / PREFIX / "template" / "index.html"
CODE = ["site/baseball/players/template/index.qmd", "site/assets/js/player.js", "site/build/summarize.py",
        "site/build/player_pages.py", "site/build/baseball_teams.py"]      # cbb_teams.py dates its own pages
MONTHS = ["Jan.", "Feb.", "March", "April", "May", "June", "July", "Aug.", "Sept.", "Oct.", "Nov.", "Dec."]
TITLE_BUDGET = 60 - len(" – Sparvi")
DESC_MIN, DESC_MAX = 120, 155


# Page groups held out of the index (REV-15, Matt, Dec 21 2026): AdSense refused the site for low-value content, and
# these two groups are most of its templated pages. Every page stays live and linked, but is noindex and in no sitemap.
# A held group's list goes to `_held-<group>.xml`, which seo.py reads for the breadcrumb and the page's date and then
# deletes. A group returns to the index by leaving this set, one at a time, and never while a review is open (REV-20).
HELD = {"baseball-players", "cbb-players"}


def listing(group: str) -> str:
    """The file a group's page list is written to: its sitemap, or the held list seo.py reads and removes."""
    return f"_held-{group}.xml" if group in HELD else f"sitemap-{group}.xml"


def e(x) -> str:
    return html.escape(str(x), quote=True)


def ap(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{MONTHS[d.month - 1]} {d.day}, {d.year}"


def short(iso: str) -> str:            # Sparvi.dateLabel: "Sep 20"
    d = date.fromisoformat(iso)
    return f"{d.strftime('%b')} {d.day}"


def url(path: str) -> str:
    return f"{BASE}{PREFIX}{path}/"


def first_fit(options: list[str], lo: int, hi: int) -> str | None:
    return next((o for o in options if lo <= len(o) <= hi), None)


def describe(lead: str, parts: list[tuple[str, str]], tails: list[str]) -> str | None:
    """A description made of the page's numbers: `lead`, then every part that still fits, in priority order (a "fact"
    joins the list after the colon, an "also" is a sentence of its own), then one of `tails` if it is still short.
    None if nothing lands inside the limits."""
    def render(facts: list[str], also: list[str]) -> str:
        return lead + (": " + ", ".join(facts) if facts else "") + "." + "".join(f" {x}" for x in also)

    facts: list[str] = []
    also: list[str] = []
    for kind, text in parts:
        trial = (facts + [text], also) if kind == "fact" else (facts, also + [text])
        if len(render(*trial)) <= DESC_MAX:
            facts, also = trial
    out = render(facts, also)
    return out if DESC_MIN <= len(out) <= DESC_MAX else first_fit([f"{out} {t}" for t in tails], DESC_MIN, DESC_MAX)


def page_kind(fin: dict) -> tuple[bool, bool, bool]:
    """(pitching, hitting, Triple-A only) as the page shows them. Pitching: a pitching section with a real sample, or
    the MLB arsenal table a page below every threshold still shows. Triple-A only: no MLB pitch on the page at all."""
    roles = sm.roles(fin)
    pitching = bool({"AAA", "MLB"} & set(roles)) or (not roles and "MLB" in fin)
    return pitching, "hitter" in roles, pitching and "MLB" not in fin


def numbered_titles(who: str, fin: dict, season: int) -> list[str]:
    """Titles that answer the search with the page's own headline numbers (GSC-2, Dec 2026), formatted as the page
    prints them: a pitcher's Stuff+ and Pitching+ (MLB, or Triple-A when he threw no MLB pitch), a hitter's xwOBA and
    chase rate. Searchers often add another site's name to a player's; these titles never use it. Empty for a page
    under every threshold."""
    roles = sm.roles(fin)
    pitching, hitting, aaa_only = page_kind(fin)
    r = fin["MLB"] if "MLB" in roles else fin["AAA"] if "AAA" in roles else None
    out = []
    if pitching and r and r.get("stuff_plus") is not None:
        lvl = " Triple-A" if aaa_only else ""
        stuff = f"{sm.num(r['stuff_plus'], 0)} Stuff+"
        if r.get("pitching_plus") is not None:
            out.append(f"{who} {season}{lvl}: {stuff}, {sm.num(r['pitching_plus'], 0)} Pitching+")
        out += [f"{who} {season}{lvl}: {stuff} and pitch grades", f"{who} {season}{lvl}: {stuff}", f"{who} {season}: {stuff}"]
    elif hitting and not pitching and "hitter" in roles:
        h = fin["hitter"]
        if h.get("xwoba") is not None:
            x = f"{sm.woba(h['xwoba'])} xwOBA"
            if h.get("chase_pct") is not None:
                out += [f"{who} {season} Triple-A: {x}, {sm.pct(h['chase_pct'])} chase rate", f"{who} {season} Triple-A: {x}, {sm.pct(h['chase_pct'])} chase"]
            out += [f"{who} {season} Triple-A: {x}", f"{who} {season}: {x}"]
    return out


def title_options(who: str, fin: dict, season: int) -> list[str]:
    """Titles to try, longest first: the name, what the page holds, the season. Hitting data is Triple-A only; a
    pitcher's title names the level only when he has no MLB pitches."""
    pitching, hitting, aaa_only = page_kind(fin)
    t = numbered_titles(who, fin, season)
    if pitching:
        lvl = "Triple-A " if aaa_only else ""
        if hitting:
            t.append(f"{who} pitch grades and swing decisions, {season}")
        t += [f"{who} pitch mix, Stuff+ and pitch grades, {season}", f"{who} {lvl}Stuff+ and pitch grades, {season}",
              f"{who} Stuff+ and pitch grades, {season}", f"{who} {lvl}pitch grades, {season}", f"{who} pitch grades, {season}"]
    elif hitting:
        t += [f"{who} swing decisions and contact quality, {season}", f"{who} Triple-A swing decisions, {season}",
              f"{who} swing decisions, {season}"]
    else:
        t.append(f"{who} Statcast profile, {season}")
    return list(dict.fromkeys(t + [f"{who}, {season}"]))


def numbers(name: str, fin: dict, season: int, trends: bool) -> str | None:
    """The description from the numbers the page's tiles and arsenal table print (same formatting), or None."""
    roles = sm.roles(fin)
    if not roles:
        return None

    def fact(value, text: str) -> list[tuple[str, str]]:
        return [] if value is None else [("fact", text)]

    def top_pitch(r: dict) -> list[tuple[str, str]]:
        a = next(iter(r.get("arsenal") or []), None)
        if not a or a.get("usage_pct") is None:
            return []
        grade = "" if a.get("stuff_plus") is None else f", {sm.num(a['stuff_plus'], 0)} Stuff+"
        return [("also", f"Most-used pitch: {sm.PITCH.get(a['pt'], a['pt'])} ({sm.pct(a['usage_pct'], 0)}{grade}).")]

    def club(r: dict) -> str:
        return f" for {r['team']}" if r.get("team") else ""

    h, a, m = (fin[k] if k in roles else None for k in ("hitter", "AAA", "MLB"))
    bat = [("also", f"Also had {h['pa']} Triple-A plate appearances.")] if h else []
    moved = ", and how each grade moved through the season" if trends else ""
    pitch_tails = [f"Stuff+, Location+ and Pitching+ for every pitch{moved}.", "Stuff+, Location+ and Pitching+ for every pitch.",
                   "Grades for every pitch.", "Grades by pitch."]
    if m:
        lead = f"{name} threw {sm.intc(m['pitches'])} MLB pitches{club(m)} in {season}"
        parts = (fact(m.get("stuff_plus"), f"{sm.num(m.get('stuff_plus'), 0)} Stuff+") + top_pitch(m)
                 + fact(m.get("pitching_plus"), f"{sm.num(m.get('pitching_plus'), 0)} Pitching+")
                 + fact(m.get("k_pct"), f"{sm.pct(m.get('k_pct'))} strikeout rate") + fact(m.get("bb_pct"), f"{sm.pct(m.get('bb_pct'))} walk rate")
                 + ([("also", f"Also faced {a['bf']} Triple-A batters.")] if a else []) + bat)
        return describe(lead, parts, pitch_tails)
    if a and not (h and h["pa"] >= a["bf"]):      # a position player who also pitched leads with his hitting
        lead = f"{name} faced {a['bf']} Triple-A batters{club(a)} in {season}"
        parts = (fact(a.get("stuff_plus"), f"{sm.num(a.get('stuff_plus'), 0)} Stuff+") + top_pitch(a)
                 + fact(a.get("k_pct"), f"{sm.pct(a.get('k_pct'))} strikeout rate") + fact(a.get("bb_pct"), f"{sm.pct(a.get('bb_pct'))} walk rate")
                 + bat)
        return describe(lead, parts, pitch_tails)
    lead = f"{name} had {h['pa']} Triple-A plate appearances{club(h)} in {season}"
    parts = (fact(h.get("xwoba"), f"{sm.woba(h.get('xwoba'))} xwOBA") + fact(h.get("chase_pct"), f"{sm.pct(h.get('chase_pct'))} chase rate")
             + fact(h.get("hard_hit_pct"), f"{sm.pct(h.get('hard_hit_pct'))} hard-hit rate")
             + fact(h.get("ev90"), f"{sm.num(h.get('ev90'))} mph EV90")
             + ([("also", f"Also faced {a['bf']} Triple-A batters as a pitcher.")] if a else []))
    moved = ", and how each moved through the season" if trends else ""
    return describe(lead, parts, [f"Swing decisions, contact quality and Triple-A percentiles{moved}.",
                                  "Swing decisions, contact quality and Triple-A percentiles.", "With Triple-A percentiles."])


def titles(p: dict, fin: dict, season: int, dup: bool, trends: bool = True) -> tuple[str, str]:
    """(page title, description) within the S1 limits. The title is the player's name, what the page holds and the
    season; the description is the season's numbers as the page prints them. Duplicate names carry the team.
    `trends` is False for an archived season's page, which has no charts."""
    name = p["name"]
    team = next(iter(sm.teams(p, fin)), "").split(" (")[0]
    who = f"{name} ({team})" if dup and team else name
    title = first_fit(title_options(who, fin, season), 1, TITLE_BUDGET) or who[:TITLE_BUDGET]
    desc = numbers(name, fin, season, trends)
    if desc:
        return title, desc
    where = "; ".join(t.replace(" (", ", ").rstrip(")") for t in sm.teams(p, fin)) or "MLB and Triple-A"
    if not sm.roles(fin):       # under every threshold: the page says so, and so does its description
        lv = " and ".join(sm.LEVEL[k] for k in ("AAA", "MLB") if k in fin) or "Triple-A"
        floor = f"{sm.MIN_PA} plate appearances, {sm.MIN_BF} batters faced or {sm.MIN_MLB_PITCHES} MLB pitches"
        tails = [f" has a small {season} Statcast sample in {lv}: under the {floor} this site uses for a full profile.",
                 f" has a small {season} sample in {lv}: under the {floor} this site uses for a full profile.",
                 f" has a small {season} sample: under the {floor} this site uses for a full profile.",
                 f" has a small {season} sample: under the {floor} for a full profile."]
    elif page_kind(fin)[0]:
        tails = [f" {season} Statcast profile: Stuff+, Location+, and Pitching+ by pitch, strikeout and walk rates, and how each moved through the season.",
                 f" {season} Statcast profile: Stuff+, Location+, and Pitching+ by pitch, and how each grade moved through the season.",
                 f" {season} Statcast profile: Stuff+, Location+, and Pitching+ by pitch, plus season trends.",
                 f" {season}: Stuff+, Location+, Pitching+ by pitch."]
    else:
        tails = [f" {season} Statcast profile: chase rate, zone contact, EV90, xwOBA, Triple-A percentiles, and how each moved through the season.",
                 f" {season} Statcast profile: chase rate, zone contact, EV90, xwOBA, and Triple-A percentiles through the season.",
                 f" {season} Statcast profile: swing decisions, contact quality, and Triple-A percentiles.",
                 f" {season}: swing decisions and contact quality."]
    desc = first_fit([f"{name} ({where}){t}" for t in tails], DESC_MIN, DESC_MAX) \
        or first_fit([f"{name}{t}" for t in tails], DESC_MIN, DESC_MAX) \
        or f"{name} ({where}){tails[-1]}"
    return title, desc


def kicker(p: dict, season: int) -> str:
    bio = p.get("hitter_aaa") or p.get("pitcher_aaa")
    lv = lambda lvl: "Triple-A" if lvl == "AAA" else "MLB"  # noqa: E731
    teams = list(dict.fromkeys(([f"{bio['team']} (Triple-A)"] if bio else [])
                               + [f"{d['team']} ({lv(d['level'])})" for d in p.get("stuff") or []]))
    age = f" · Age {bio['age']}" if bio and bio.get("age") else ""
    return f"{season} · {' · '.join(teams)}{age}"


def through(p: dict) -> dict[str, str]:
    tl = p.get("timeline") or {}
    return {lvl: short(tl[lvl]["dates"][-1]) for lvl in ("AAA", "MLB") if (tl.get(lvl) or {}).get("dates")}


def body(p: dict, season: int, fin: dict, current: int | None = None) -> str:
    """The page body. With `current` (an archived player with no data that season): static numbers only."""
    th = through(p)
    latest = max((p["timeline"][lvl]["dates"][-1] for lvl in th), default=None)
    # The player's team pages (baseball_teams.py), then the tools.
    team_links = [(f"/{bt.path(lvl, fin[k]['team'])}/", f"{fin[k]['team']} ({'Triple-A' if lvl == 'AAA' else 'MLB'})")
                  for k, lvl in (("hitter", "AAA"), ("AAA", "AAA"), ("MLB", "MLB")) if k in sm.roles(fin) and fin[k].get("team")
                  and not current]   # an archived season's clubs are not this season's team pages
    links = " · ".join(f'<a href="{h}">{e(t)}</a>' for h, t in list(dict.fromkeys(team_links)) + [
        ("/baseball/tools/stuff-leaderboard.html", "Pitch-grade leaderboard"), ("/baseball/tools/triple-a.html", "Triple-A explorer"),
        ("/baseball/players/", "All player profiles"), ("/glossary.html", "Glossary")])
    data = json.dumps(p, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    when = (f"No {current} data for him yet: these are his {season} numbers, his latest season in this site's data. "
            if current else ("Data through " + e(ap(latest)) + ". " if latest else ""))
    out = [f'<p class="kicker">{e(kicker(p, season))}</p>',
           f'<p class="player-summary">{e(sm.summary(p, season))}</p>',
           f'<p class="note">{when}See also: {links}</p>',
           '<div id="root">', sm.static_body(p, th), "</div>"]
    if not current:   # the interactive version needs the full season's timeline, which the archive doesn't keep
        out += [f'<script type="application/json" id="page-data">{data}</script>', '<script defer src="/assets/js/player.js"></script>']
    return "\n".join(out)


# Slots in the shell (site/baseball/players/template/index.qmd). Letters only: Pandoc would read
# punctuation such as @ in the front matter as Markdown.
SLOTS = ("ZZTITLEZZ", "ZZHONEZZ", "ZZDESCRIPTIONZZ", "ZZBODYZZ")


CHART_LIBS = ('<script src="/assets/js/d3.min.js"></script>', '<script src="/assets/js/plot.umd.min.js"></script>',
              '<script src="/assets/js/sparvi.js"></script>')


def libs(shell: str, team: bool) -> str:
    """PERF-1: player pages arrive with their numbers as HTML, so the chart libraries load deferred (in order,
    before player.js, which is deferred too); team pages have no charts and don't load them at all."""
    for tag in CHART_LIBS:
        shell = shell.replace(tag, "" if team else tag.replace("<script src", "<script defer src"))
    return shell


def fill(shell: str, title: str, h1: str, desc: str, body_html: str, canonical: str, noindex: bool, head: str = "") -> str:
    out = libs(shell, team=canonical.startswith((f"{BASE}baseball/teams/", f"{BASE}{ct.PREFIX}", f"{BASE}{cp.PREFIX}", f"{BASE}{cg.PREFIX}", f"{BASE}{cc.PREFIX}", f"{BASE}{cx.PREFIX}", f"{BASE}{cs.PATH}/")))
    out = out.replace("ZZTITLEZZ", e(title)).replace("ZZHONEZZ", e(h1)).replace("ZZDESCRIPTIONZZ", e(desc))
    out = out.replace("ZZBODYZZ", body_html)
    head = f'<link rel="canonical" href="{canonical}">' + ('\n<meta name="robots" content="noindex">' if noindex else "") \
        + (f"\n{head}" if head else "")
    out = re.sub(r'<link rel="canonical"[^>]*>\n?', "", out)
    return out.replace("</head>", head + "\n</head>", 1)


def redirect(to: str) -> str:
    return ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n<title>Moved · Sparvi</title>\n"
            f'<meta name="robots" content="noindex">\n<link rel="canonical" href="{to}">\n'
            f'<meta http-equiv="refresh" content="0; url={to}">\n'
            f"<script>location.replace({json.dumps(to)} + location.search + location.hash)</script>\n"
            f'</head><body><p>This page moved to <a href="{to}">{to}</a>.</p></body></html>\n')


def git_dates() -> dict[str, str]:
    """Last commit date per player data file, in one git call."""
    r = subprocess.run(["git", "log", "--format=@%cs", "--name-only", "--", "site/data/baseball/players"],
                       cwd=REPO, capture_output=True, text=True, encoding="utf-8")
    out, cur = {}, None
    for line in r.stdout.splitlines():
        if line.startswith("@"):
            cur = line[1:]
        elif line.strip():
            out.setdefault(line.strip(), cur)
    return out


# PLAN-seo S3: players above this bar get a card of their own; everyone else shares one per level.
OG_MLB_PITCHES, OG_AAA = 500, 150


def og_spec(p: dict, fin: dict, season: int, page: str, ok: bool) -> dict:
    """What social.py draws for this player: a card of his own (name, team, 3 numbers) or a shared one."""
    h, a, m = fin.get("hitter"), fin.get("AAA"), fin.get("MLB")
    spec = None
    if ok and m and m["pitches"] >= OG_MLB_PITCHES:
        spec = (f"{m['team']} · MLB · {season}", [("Stuff+", sm.num(m.get("stuff_plus"), 0)), ("Pitching+", sm.num(m.get("pitching_plus"), 0)),
                                                  ("K%", sm.pct(m.get("k_pct")))])
    elif ok and a and (a.get("bf") or 0) >= OG_AAA:
        spec = (f"{a['team']} · Triple-A · {season}", [("Stuff+", sm.num(a.get("stuff_plus"), 0)), ("K%", sm.pct(a.get("k_pct"))),
                                                       ("BB%", sm.pct(a.get("bb_pct")))])
    elif ok and h and h["pa"] >= OG_AAA:
        spec = (f"{h['team']} · Triple-A · {season}", [("xwOBA", sm.woba(h.get("xwoba"))), ("Chase rate", sm.pct(h.get("chase_pct"))),
                                                       ("EV90", sm.num(h.get("ev90")) + " mph")])
    if spec:
        return {"page": page, "title": p["name"], "kicker": spec[0], "stats": spec[1],
                "sub": "Statcast profile: grades, percentiles, and how each moved through the season."}
    level = "mlb" if m and not (h or a) else "aaa"
    return {"page": page, "shared": f"player-{level}", "title": f"{'MLB' if level == 'mlb' else 'Triple-A'} player profile",
            "kicker": "Baseball", "sub": "Pitch grades, swing decisions, league percentiles, and how each moved through the season."}


def git_date(paths: list[str]) -> str | None:
    r = subprocess.run(["git", "log", "-1", "--format=%cs", "--", *paths], cwd=REPO, capture_output=True, text=True)
    return r.stdout.strip() or None


def code_date() -> str | None:
    return git_date(CODE)


def last_name(name: str) -> str:
    parts = [x for x in name.split() if x.rstrip(".").lower() not in {"jr", "sr", "ii", "iii", "iv"}]
    return (parts[-1] if parts else name).lower()


def index_html(rows: list[tuple[str, str, str]]) -> str:
    """rows: (name, path, team line), already sorted. Grouped by the first letter of the last name."""
    groups: dict[str, list] = {}
    for r in rows:
        k = last_name(r[0])[:1].upper()
        groups.setdefault(k if k.isalpha() else "#", []).append(r)
    nav = " ".join(f'<a href="#letter-{k}">{k}</a>' for k in groups)
    parts = [f'<p class="letter-nav">{nav}</p>']
    for k, rs in groups.items():
        parts.append(f'<h2 id="letter-{k}">{k}</h2><ul class="player-index">'
                     + "".join(f'<li><a href="/{PREFIX}{p}/">{e(n)}</a> <span class="muted">{e(t)}</span></li>' for n, p, t in rs)
                     + "</ul>")
    return "\n".join(parts)


def main() -> int:
    if os.environ.get("QUARTO_PROJECT_RENDER_ALL") not in (None, "1") or not SHELL.exists():
        return 0                                        # quarto preview / single-file renders
    shell = SHELL.read_text(encoding="utf-8")
    # Root-relative links, so the shell works at any depth (team pages sit one level deeper than player pages).
    shell = re.sub(r'((?:href|src)=")(?:\.\./)+', r"\1/", shell)
    lost = [s for s in SLOTS if s not in shell]
    if lost:
        print(f"player_pages: the rendered shell lost its slots {lost}", file=sys.stderr)
        return 1
    meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    season = meta["season"]
    reg: dict[str, list[str]] = json.loads((DATA / "player_urls.json").read_text(encoding="utf-8"))
    ids = json.loads((DATA / "players_index.json").read_text(encoding="utf-8"))
    players = [json.loads((DATA / "players" / f"{i}.json").read_text(encoding="utf-8")) for i in ids]
    missing = [p["id"] for p in players if str(p["id"]) not in reg]
    if missing:
        print(f"player_pages: {len(missing)} players missing from player_urls.json (rerun the export): {missing[:5]}",
              file=sys.stderr)
        return 1
    name_n = Counter(p["name"] for p in players)
    dates, cdate = git_dates(), code_date()
    entries, index_rows, n_noindex = [], [], 0
    og: list[dict] = []          # social.py draws the cards (PLAN-seo S3)
    club_names = {k: v["name"] for k, v in bt.clubs(DATA, season).items()}

    def team_names(fin: dict) -> list[str]:
        out = [club_names.get(fin[k]["team"], fin[k]["team"]) for k in ("hitter", "AAA") if k in sm.roles(fin) and fin[k].get("team")]
        if "MLB" in sm.roles(fin) and fin["MLB"].get("team"):
            out.append(bt.MLB.get(fin["MLB"]["team"], fin["MLB"]["team"]))
        return list(dict.fromkeys(out))

    shutil.rmtree(OUT / PREFIX / "template")
    for p in players:
        fin = sm.final(p)
        path = reg[str(p["id"])][-1]
        ok = sm.indexable(fin)
        title, desc = titles(p, fin, season, name_n[p["name"]] > 1)
        lm = max(x for x in (dates.get(f"site/data/baseball/players/{p['id']}.json"), cdate, "1970-01-01") if x)
        ld = jsonld.script(jsonld.profile_page(url(path), p["name"], team_names(fin), lm))
        page = fill(shell, title, p["name"], desc, body(p, season, fin), url(path), noindex=not ok or "baseball-players" in HELD, head=ld)
        og.append(og_spec(p, fin, season, f"{PREFIX}{path}/index.html", ok))
        d = OUT / PREFIX / path
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.html").write_text(page, encoding="utf-8", newline="\n")
        if ok:
            entries.append((url(path), lm))
            label = {"hitter": "Triple-A hitter", "AAA": "Triple-A pitcher", "MLB": "MLB pitcher"}
            roles = [label[k] for k in sm.roles(fin)]
            teams = ", ".join(dict.fromkeys(fin[k]["team"] for k in sm.roles(fin) if fin[k].get("team")))
            index_rows.append((p["name"], path, f"{teams} · {', '.join(roles)}"))
        else:
            n_noindex += 1
    current = {str(p["id"]) for p in players}
    # Players with no data this season: their last season's page, from the newest archive that has them.
    archives = sorted(DATA.glob("archive/players_*.json"), key=lambda f: -int(f.stem.split("_")[1]))
    loaded = {f: json.loads(f.read_text(encoding="utf-8")) for f in archives}
    n_archived = 0
    found = {pid: next((f for f in archives if pid in loaded[f] and int(f.stem.split("_")[1]) < season), None)
             for pid in reg if pid not in current}
    old_n = Counter((loaded[f][pid]["name"], loaded[f][pid]["season"]) for pid, f in found.items() if f is not None)
    for pid, paths in reg.items():
        if pid in current:
            continue
        f = found[pid]
        if f is None:
            continue
        p = loaded[f][pid]
        fin, last = sm.final(p), p["season"]
        ok = sm.indexable(fin)
        title, desc = titles(p, fin, last, old_n[(p["name"], last)] > 1, trends=False)   # the title's season is the archived one
        ld = jsonld.script(jsonld.profile_page(url(paths[-1]), p["name"], []))
        page = fill(shell, title, p["name"], desc, body(p, last, fin, current=season), url(paths[-1]), noindex=not ok or "baseball-players" in HELD, head=ld)
        og.append(og_spec(p, fin, last, f"{PREFIX}{paths[-1]}/index.html", False))
        d = OUT / PREFIX / paths[-1]
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.html").write_text(page, encoding="utf-8", newline="\n")
        current.add(pid)
        n_archived += 1
        if ok:
            entries.append((url(paths[-1]), max(x for x in (git_date([f.relative_to(REPO).as_posix()]), cdate, "1970-01-01") if x)))
            index_rows.append((p["name"], paths[-1], f"{last} season"))
    n_redirects = 0
    for pid, paths in reg.items():
        target = url(paths[-1]) if pid in current else f"{BASE}{PREFIX}"
        for old in paths[:-1] if pid in current else paths:
            d = OUT / PREFIX / old
            d.mkdir(parents=True, exist_ok=True)
            (d / "index.html").write_text(redirect(target), encoding="utf-8", newline="\n")
            n_redirects += 1

    # One file per player page: the per-player JSON is embedded, so it isn't published separately.
    shutil.rmtree(OUT / "data" / "baseball" / "players", ignore_errors=True)
    shutil.rmtree(OUT / "data" / "baseball" / "archive", ignore_errors=True)
    (OUT / "data" / "baseball" / "players_index.json").unlink(missing_ok=True)

    # The A-Z index, sorted by last name then first.
    idx = OUT / PREFIX / "index.html"
    index_rows.sort(key=lambda r: (last_name(r[0]), r[0].lower(), r[1]))
    if idx.exists():                                    # absent only in a partial render
        page = idx.read_text(encoding="utf-8").replace("ZZPLAYERINDEXZZ", index_html(index_rows))
        if "baseball-players" in HELD:                  # the list of a held group is held with it: noindex, so in no sitemap
            page = page.replace("</head>", '<meta name="robots" content="noindex">\n</head>', 1)
        idx.write_text(page, encoding="utf-8", newline="\n")

    # The shell isn't a page: drop it from Quarto's sitemap and search index.
    sm_path = OUT / "sitemap.xml"
    s = sm_path.read_text(encoding="utf-8")
    sm_path.write_text(re.sub(r"\s*<url>\s*<loc>[^<]*/baseball/players/template/[^<]*</loc>.*?</url>", "", s, flags=re.S),
                       encoding="utf-8", newline="\n")
    search = OUT / "search.json"
    if search.exists():
        docs = [d for d in json.loads(search.read_text(encoding="utf-8")) if "players/template/" not in d.get("href", "")]
        search.write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8", newline="\n")

    entries.sort()
    (OUT / listing("baseball-players")).write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"  <url>\n    <loc>{u}</loc>\n    <lastmod>{d}</lastmod>\n  </url>\n" for u, d in entries)
        + "</urlset>\n", encoding="utf-8", newline="\n")
    print(f"player_pages: {len(players)} pages ({0 if 'baseball-players' in HELD else len(entries)} indexed, {n_noindex} under the minimum), {n_archived} from last season, "
          f"{n_redirects} redirects")

    # Team pages: same shell, their own sitemap.
    by_id = {str(p["id"]): reg[str(p["id"])][-1] for p in players}
    team_entries = []
    tdate = max(x for x in (git_date(["site/data/baseball"]), cdate, "1970-01-01") if x)
    for t in bt.build(players, DATA, season, lambda p: f"/{PREFIX}{by_id[str(p['id'])]}/"):
        u = f"{BASE}{t['path']}/"
        d = OUT / t["path"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.html").write_text(fill(shell, t["title"], t["h1"], t["desc"], t["body"], u, noindex=False,
                                           head=jsonld.script(t["ld"]) if t.get("ld") else ""), encoding="utf-8", newline="\n")
        og.append({"page": f"{t['path']}/index.html", **t["og"]})
        team_entries.append((u, tdate))
    team_entries.sort()
    (OUT / "sitemap-baseball-teams.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"  <url>\n    <loc>{u}</loc>\n    <lastmod>{d}</lastmod>\n  </url>\n" for u, d in team_entries)
        + "</urlset>\n", encoding="utf-8", newline="\n")
    print(f"player_pages: {len(team_entries)} team pages")

    # College basketball player pages (cbb_players.py, CBB-PLAYERS): plain HTML in the same shell, their own sitemap,
    # one shared preview card. An earlier address of a player redirects. The archive they read is not published again.
    cbb_players, cbb_moved = cq.build(SITE / "data" / "cbb")
    if cbb_players:
        qdate = max(x for x in (git_date(["site/data/cbb"]), git_date(["site/build/cbb_players.py"]), "1970-01-01") if x)
        plain = libs(shell, team=True)
        for t in cbb_players:
            d = OUT / t["path"]
            d.mkdir(parents=True, exist_ok=True)
            (d / "index.html").write_text(fill(plain, t["title"], t["h1"], t["desc"], t["body"], f"{BASE}{t['path']}/", noindex="cbb-players" in HELD,
                                               head=jsonld.script(t["ld"])), encoding="utf-8", newline="\n")
            og.append({"page": f"{t['path']}/index.html", **t["og"]})
        for old, new in sorted(cbb_moved.items()):
            d = OUT / old
            d.mkdir(parents=True, exist_ok=True)
            (d / "index.html").write_text(redirect(f"{BASE}{new}/"), encoding="utf-8", newline="\n")
        (OUT / listing("cbb-players")).write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            + "".join(f"  <url>\n    <loc>{BASE}{t['path']}/</loc>\n    <lastmod>{qdate}</lastmod>\n  </url>\n" for t in sorted(cbb_players, key=lambda t: t["path"]))
            + "</urlset>\n", encoding="utf-8", newline="\n")
        print(f"player_pages: {len(cbb_players)} college basketball player pages, {len(cbb_moved)} redirects")
    for f in [*(OUT / "data" / "cbb" / "archive").glob("players_*.json"), OUT / "data" / "cbb" / "player_bio.json"]:
        f.unlink(missing_ok=True)                 # in each player's page; the roster facts are not published as a table (CBB-BIO)
    # College basketball team pages (cbb_teams.py): same shell, their own sitemap.
    cbb = SITE / "data" / "cbb"
    if (cbb / "team_games.json").exists():
        cbb_entries = []
        bdate = max(x for x in (git_date(["site/data/cbb"]), git_date(["site/build/cbb_teams.py", "site/build/cbb_conferences.py", "site/build/cbb_leaders.py", "site/build/cbb_schedule.py",
                                                                      "site/build/cbb_tournament.py"]), "1970-01-01") if x)
        # team pages, the conference pages (CBB-CONF), the leaders (CBB-LEADERS), the tournament hub (REV-8), schedule strength (CBB-SOS)
        for t in [*ct.build(cbb), *cc.build(cbb), *cx.build(cbb), *ctn.build(cbb), *cs.build(cbb)]:
            u = f"{BASE}{t['path']}/"
            d = OUT / t["path"]
            d.mkdir(parents=True, exist_ok=True)
            (d / "index.html").write_text(fill(shell, t["title"], t["h1"], t["desc"], t["body"], u, noindex=False,
                                               head=jsonld.script(t["ld"]) if t.get("ld") else ""), encoding="utf-8", newline="\n")
            og.append({"page": f"{t['path']}/index.html", **t["og"]})
            cbb_entries.append((u, bdate))
        cbb_entries.sort()
        (OUT / "sitemap-cbb-teams.xml").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            + "".join(f"  <url>\n    <loc>{u}</loc>\n    <lastmod>{d}</lastmod>\n  </url>\n" for u, d in cbb_entries)
            + "</urlset>\n", encoding="utf-8", newline="\n")
        print(f"player_pages: {len(cbb_entries)} college basketball team, conference and leaders pages")
    # Today's college basketball games (cbb_today.py, HAB-6): one page, rewritten with each morning's data commit.
    for t in ctd.build(SITE / "data" / "cbb"):
        d = OUT / t["path"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.html").write_text(fill(shell, t["title"], t["h1"], t["desc"], t["body"], f"{BASE}{t['path']}/", noindex=False),
                                      encoding="utf-8", newline="\n")
        og.append({"page": f"{t['path']}/index.html", **t["og"]})
        tdate = max(x for x in (git_date(["site/data/cbb/today.json"]), git_date(["site/build/cbb_today.py"]), "1970-01-01") if x)
        (OUT / "sitemap-cbb-today.xml").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            f"  <url>\n    <loc>{BASE}{t['path']}/</loc>\n    <lastmod>{tdate}</lastmod>\n  </url>\n</urlset>\n", encoding="utf-8", newline="\n")
    # College football player pages (cfb_players.py): same shell, their own sitemap. A page under the backup minimum
    # is noindex and not in the sitemap; the records the pages were made from are not published a second time.
    cfb = SITE / "data" / "cfb"
    cfb_pages = cp.build(cfb)
    if cfb_pages:
        pdate = max(x for x in (git_date(["site/data/cfb/portal"]), git_date(["site/build/cfb_players.py"]), "1970-01-01") if x)
        cfb_entries = []
        for t in cfb_pages:
            u = f"{BASE}{t['path']}/"
            d = OUT / t["path"]
            d.mkdir(parents=True, exist_ok=True)
            (d / "index.html").write_text(fill(shell, t["title"], t["h1"], t["desc"], t["body"], u, noindex=t["noindex"],
                                               head=jsonld.script(t["ld"]) if t.get("ld") else ""), encoding="utf-8", newline="\n")
            og.append({"page": f"{t['path']}/index.html", **t["og"]})
            if not t["noindex"]:
                cfb_entries.append((u, t.get("lastmod") or pdate))      # the day the player's status last changed (GSC-1, SITEMAP-DATES); the index and a page with no history: the files' last commit
        cfb_entries.sort()
        moved = cp.redirects(cfb)                # a path a page used to have never 404s (cfb_players.redirects)
        for old, new in moved.items():
            d = OUT / old
            d.mkdir(parents=True, exist_ok=True)
            (d / "index.html").write_text(redirect(f"{BASE}{new}/"), encoding="utf-8", newline="\n")
        if moved:
            print(f"player_pages: {len(moved)} college football redirects")
        (OUT / "sitemap-cfb-players.xml").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            + "".join(f"  <url>\n    <loc>{u}</loc>\n    <lastmod>{d}</lastmod>\n  </url>\n" for u, d in cfb_entries)
            + "</urlset>\n", encoding="utf-8", newline="\n")
        # A program's transfer portal page and the list of programs (cfb_programs.py, PORTAL-PROGRAM): the same shell,
        # their own sitemap. Written from the same committed files as the player pages, so they carry the same date.
        program_pages = cg.build(cfb) + cl.build(cfb)       # and the portal by day (cfb_latest.py, GSC-3)
        for t in program_pages:
            d = OUT / t["path"]
            d.mkdir(parents=True, exist_ok=True)
            (d / "index.html").write_text(fill(shell, t["title"], t["h1"], t["desc"], t["body"], f"{BASE}{t['path']}/", noindex=t["noindex"]),
                                          encoding="utf-8", newline="\n")
            og.append({"page": f"{t['path']}/index.html", **t["og"]})
        if program_pages:
            gdate = max(pdate, git_date(["site/build/cfb_programs.py", "site/build/cfb_latest.py"]) or pdate)
            (OUT / "sitemap-cfb-portal.xml").write_text(
                '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                + "".join(f"  <url>\n    <loc>{BASE}{t['path']}/</loc>\n    <lastmod>{gdate}</lastmod>\n  </url>\n"
                          for t in sorted(program_pages, key=lambda t: t["path"]))
                + "</urlset>\n", encoding="utf-8", newline="\n")
            print(f"player_pages: {len(program_pages)} college football program portal pages")
        # Each team page's portal block (leaving, committed here), in the slot _team.qmd leaves for it.
        # A current team's page with a block but no portal page of its own also gets the portal in its title and
        # description (GROWTH-2 follow-up); a program with a portal page keeps its ratings title (cp.team_heads).
        blocks = cp.team_sections(cfb)
        heads = cp.team_heads(cfb)
        filled = 0
        for f in sorted((OUT / "cfb" / "teams").glob("*/index.html")):
            page = f.read_text(encoding="utf-8")
            if cp.TEAM_SLOT in page and f.parent.name in blocks:
                page = page.replace(cp.TEAM_SLOT, blocks[f.parent.name], 1)
                if f.parent.name in heads:
                    title, leaving, arriving = heads[f.parent.name]
                    page = cp.retitle(page, title, lambda old, a=leaving, b=arriving: cp.team_description(old, a, b))
                f.write_text(page, encoding="utf-8", newline="\n")
                filled += 1
        if filled != len(blocks):
            raise SystemExit(f"player_pages: {len(blocks)} team pages have portal players but {filled} had the slot for them")
        print(f"player_pages: {filled} college football team pages list their portal players")
        for f in (OUT / "data" / "cfb" / "portal").glob("players_*.json"):
            f.unlink()
        (OUT / "data" / "cfb" / "portal" / cp.DEPARTED).unlink(missing_ok=True)   # the departed players' records: in their pages (GSC-1)
        print(f"player_pages: {len(cfb_pages)} college football player pages ({len(cfb_entries)} indexed)")
    # NFL draft picks by program (cfb_draft.py, CFB-DRAFT): one page, and a section in the slot each team page leaves.
    draft_data = SITE / "data" / "cfb"
    for t in cd.build(draft_data):
        d = OUT / t["path"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.html").write_text(fill(libs(shell, team=True), t["title"], t["h1"], t["desc"], t["body"], f"{BASE}{t['path']}/", noindex=False),
                                      encoding="utf-8", newline="\n")
        og.append({"page": f"{t['path']}/index.html", **t["og"]})
        ddate = max(x for x in (git_date(["site/data/cfb/draft.json"]), git_date(["site/build/cfb_draft.py"]), "1970-01-01") if x)
        (OUT / "sitemap-cfb-draft.xml").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            f"  <url>\n    <loc>{BASE}{t['path']}/</loc>\n    <lastmod>{ddate}</lastmod>\n  </url>\n</urlset>\n", encoding="utf-8", newline="\n")
    drafted = cd.sections(draft_data)
    put = 0
    for f in sorted((OUT / "cfb" / "teams").glob("*/index.html")) if drafted else []:
        page = f.read_text(encoding="utf-8")
        if cd.SLOT in page and f.parent.name in drafted:
            f.write_text(page.replace(cd.SLOT, drafted[f.parent.name], 1), encoding="utf-8", newline="\n")
            put += 1
    if put != len(drafted):
        raise SystemExit(f"player_pages: {len(drafted)} programs have a draft section but {put} team pages had the slot for it")
    if drafted:
        print(f"player_pages: {put} college football team pages have their draft section")
    # College Football Playoff chances (cfb_playoff.py, CFP-CHANCES): one page, and a section on each playoff team's page.
    for t in cpo.build(draft_data):
        d = OUT / t["path"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.html").write_text(fill(libs(shell, team=True), t["title"], t["h1"], t["desc"], t["body"], f"{BASE}{t['path']}/", noindex=False),
                                      encoding="utf-8", newline="\n")
        og.append({"page": f"{t['path']}/index.html", **t["og"]})
        pdate = max(x for x in (git_date(["site/data/cfb/cfp_bracket.json"]), git_date(["site/build/cfb_playoff.py"]), "1970-01-01") if x)
        (OUT / "sitemap-cfb-playoff.xml").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            f"  <url>\n    <loc>{BASE}{t['path']}/</loc>\n    <lastmod>{pdate}</lastmod>\n  </url>\n</urlset>\n", encoding="utf-8", newline="\n")
    seeded = cpo.sections(draft_data)
    put = 0
    for f in sorted((OUT / "cfb" / "teams").glob("*/index.html")) if seeded else []:
        page = f.read_text(encoding="utf-8")
        if cpo.SLOT in page and f.parent.name in seeded:
            f.write_text(page.replace(cpo.SLOT, seeded[f.parent.name], 1), encoding="utf-8", newline="\n")
            put += 1
    if put != len(seeded):
        raise SystemExit(f"player_pages: {len(seeded)} playoff teams have a section but {put} team pages had the slot for it")
    if seeded:
        print(f"player_pages: {put} college football team pages have their playoff section")
    # The NFL playoffs (nfl_playoffs.py, NFL-PLAYOFFS): one page, and a section on each playoff team's page.
    nfl_data = SITE / "data" / "nfl"
    for t in npo.build(nfl_data):
        d = OUT / t["path"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.html").write_text(fill(libs(shell, team=True), t["title"], t["h1"], t["desc"], t["body"], f"{BASE}{t['path']}/", noindex=False),
                                      encoding="utf-8", newline="\n")
        og.append({"page": f"{t['path']}/index.html", **t["og"]})
        pdate = max(x for x in (git_date(["site/data/nfl/playoffs.json"]), git_date(["site/build/nfl_playoffs.py"]), "1970-01-01") if x)
        (OUT / "sitemap-nfl-playoffs.xml").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            f"  <url>\n    <loc>{BASE}{t['path']}/</loc>\n    <lastmod>{pdate}</lastmod>\n  </url>\n</urlset>\n", encoding="utf-8", newline="\n")
        # The NFL hub's card for it, only while the page exists (a card to a page not built would be a dead link).
        hub = OUT / "nfl" / "index.html"
        first = '<a class="card-link" href="/nfl/tools/team-efficiency.html">'
        page = hub.read_text(encoding="utf-8")
        if first not in page:
            raise SystemExit("player_pages: the NFL hub has no team-efficiency card to put the playoffs card before")
        hub.write_text(page.replace(first, f'<a class="card-link" href="/{t["path"]}/"><span class="kicker">Playoffs</span><h3>{t["h1"]}</h3>'
                                           "<p>Every playoff team by its rating, each game's result, and the margin and win chance expected for the games "
                                           f"still to come.</p></a>\n{first}", 1), encoding="utf-8", newline="\n")
    in_field = npo.sections(nfl_data)
    put = 0
    for f in sorted((OUT / "nfl" / "teams").glob("*/index.html")):
        page = f.read_text(encoding="utf-8")
        if npo.SLOT in page and f.parent.name in in_field:
            f.write_text(page.replace(npo.SLOT, in_field[f.parent.name], 1), encoding="utf-8", newline="\n")
            put += 1
    if put != len(in_field):
        raise SystemExit(f"player_pages: {len(in_field)} NFL playoff teams have a section but {put} team pages had the slot for it")
    if in_field:
        print(f"player_pages: {put} NFL team pages have their playoff section")
    # What each program has lost to the portal so far (cfb_losses.py, PORTAL-WINDOW-ARTICLE): the article's finding and level
    # paragraph, and the file its explorer reads, from the committed portal files (so every portal commit's deploy refreshes it).
    art = OUT / clo.PATH / "index.html"
    if art.exists():
        ldoc = clo.document(SITE / "data" / "cfb")
        art.write_text(clo.fill(art.read_text(encoding="utf-8"), ldoc), encoding="utf-8", newline="\n")
        out_json = OUT / clo.DATA_PATH
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(ldoc or {"programs": [], "levels": {}}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", newline="\n")
        print(f"player_pages: the portal losses article covers {len((ldoc or {}).get('programs', []))} programs")
    (OUT / "_og-manifest.json").write_text(json.dumps(og, ensure_ascii=False), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
