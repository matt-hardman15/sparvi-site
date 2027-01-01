"""Static college football player pages (CFB-PLAYER-PAGES; PLAN-seo S2). Called by player_pages.py, which owns the shell.

- /cfb/players/<slug>-<id>/: one page for every player on the transfer portal board: who he is and where he stands in
  the portal, his seasons (box-score lines, share of his team's work, opponent-adjusted efficiency), last season's
  percentile profile, similar players, and the programs he fits best with his projected yards there. Plain HTML: the
  page has no charts and loads no chart library. Each page also carries its record as data (data_block), which the
  comparison tool reads (BOARD-COMPARE): what the page shows and no more, so no second copy is published.
- /cfb/players/: every player with a page, by the program he played for. Since PORTAL-HOME (Matt, Dec 9 2026) it is
  the portal's one way in: the hub and the navbar link here, the list filters by side of the ball, position, window
  and commitment (site/assets/js/portal-index.js), and two or three ticked players open in the comparison for their
  side. The program board and the defenders' list are linked from it as the views by program.

Reads site/data/cfb/portal/players_<window>.json (cfb/portal/players.py) and the board's own files. A player on two
windows' boards gets his page from the newer one. Paths come from site/data/cfb/player_urls.json, which only grows
(the export adds to it), so a published URL never changes. A player under last season's backup minimum keeps a page
(the board links to every player) but it is noindex and left out of the sitemap.

Defenders (DEF-PAGES, Dec 5 2026) get the same kind of page from site/data/cfb/portal/defense_<window>.json
(cfb/portal/defense.py): who he is, his portal status, last season's line and his season lines. Since DEF-PROFILE
(Dec 6 2026) a defender with enough plays also has last season's profile (cfb/defense/publish.py): a percentile within
his position for each part of his game the box score can grade, what he produced above a backup, and the seasons his
most resembles. The model is experimental and the page prints the card's reason; there is no projection or fit, and no
snap counts exist, which the page says. A defender with fewer than DEF_INDEX_MIN tackles last season keeps his page
(the listing links to every one) but it is noindex.

Offensive linemen (OL-PAGES, Dec 9 2026) get a page from site/data/cfb/portal/linemen_<window>.json
(cfb/portal/linemen.py): who he is, his portal status and the rosters he has been on, with his listed size each season.
The source has no statistics for the position, and the page says so; nothing is ranked.

Kickers and punters (ST-PAGES, Dec 9 2026) get a page from site/data/cfb/portal/specialists_<window>.json
(cfb/portal/specialists.py): who he is, his portal status and his kicking and punting lines by season, with last
season's rate set beside the same rate over every FBS team. A record, with no model: nothing is ranked or projected.
One with fewer than SP_INDEX_MIN kicks and punts last season keeps his page but it is noindex.

A player who leaves the board (GSC-1, Dec 11 2026) keeps his page at the same address, as indexable as it was, from
site/data/cfb/portal/departed.json (cfb/portal/departed.py): his last record as the page showed it, with a status line
in place of the portal parts (no landing spots, value index or forecast). The status says only what the data supports:
withdrew, with the date, where the hand-kept rows say so, and otherwise no longer listed, with the last day he was. A page
that showed the wrong man is not kept: its paths go where departed.json's `excluded` says.

Summaries are built by rule; tests/test_cfb_player_pages.py checks that every number in one is on the page. Standard
library only (Quarto post-render).
"""
from __future__ import annotations

import datetime
import functools
import html
import json
import re
import subprocess
import unicodedata
from pathlib import Path
from urllib.parse import quote

import jsonld

JS_SAFE = "!*'()~"        # what encodeURIComponent leaves as it is, beyond letters, digits and - _ .
PREFIX = "cfb/players/"
EARLIER = "earlier-windows"            # the list of earlier windows' players (PORTAL-INDEX-WEIGHT): PREFIX + this
INDEX_STEP = 200                       # rows the index draws at first and adds at a time (PORTAL-INDEX-PHONE); the same
                                       # number is in sparvi.css (table.paged) and portal-index.js (STEP)
TITLE_BUDGET = 60 - len(" – Sparvi")
POS = {"QB": ("quarterback", "quarterbacks"), "RB": ("running back", "running backs"), "WR": ("wide receiver", "wide receivers"),
       "TE": ("tight end", "tight ends")}
WORK = {"QB": "dropbacks", "RB": "carries", "WR": "targets", "TE": "targets"}
LEVEL = {"Power": "Power conference", "G5": "Group of Five", "FCS": "FCS"}
BLUE, GRAY, ORANGE = "#2a78d6", "#9a9b9f", "#eb6834"         # worse, average, better (the site's diverging scale)


def e(x) -> str:
    return html.escape(str(x), quote=True)


def slug(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-") or "player"


def path_for(p: dict) -> str:
    """The path a player gets the first time he has a page (the registry keeps it after that)."""
    return f"{slug(p['name'])}-{p['id']}"


def sgn(v: float, d: int = 3) -> str:
    return f"{v:+.{d}f}".replace("-", "−")


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def num(v) -> str:
    return "—" if v is None else f"{v:,}"


def height(inches) -> str | None:
    if not inches:
        return None
    return f"{int(inches) // 12}'{int(inches) % 12}\""


def long_day(iso: str) -> str:
    d = datetime.date.fromisoformat(iso[:10])
    return f"{d:%B} {d.day}, {d.year}"


def similar_level(x: dict) -> str:
    """', FCS' after a similar player's team and season: the level that team played at then (absent in older files)."""
    return f", {e(LEVEL.get(x['lvl'], x['lvl']))}" if x.get("lvl") else ""


def window_label(opens: str) -> str:
    y, m = opens.split("-")
    return f"{datetime.date(int(y), int(m), 1):%B} {y} window"


def value(c: dict) -> str:
    v = c["value"]
    if c["unit"] == "epa":
        return sgn(v)
    if c["unit"] == "yards":
        return f"{v:.2f}" if abs(v) < 3 else f"{v:.1f}"
    return f"{100 * v:.1f}%"


def band(pct: int) -> str:
    return BLUE if pct < 35 else ORANGE if pct > 65 else GRAY


def _table(head: list[str], rows: list[list[str]], left: int = 2) -> str:
    th = "".join(f"<th{' class=l' if i < left else ''}>{e(h)}</th>" for i, h in enumerate(head))
    tr = "".join("<tr>" + "".join(f"<td{' class=l' if i < left else ''}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="s-table-wrap"><table class="s-table static"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def last_season(p: dict) -> dict | None:
    """The newest season line that has his plays (the season the board's numbers are from)."""
    lines = [s for s in p["seasons"] if s.get("plays")]
    return lines[-1] if lines else None


def status_sentence(p: dict) -> str:
    if p["st"] == "announced":
        return f"He said on {long_day(p['ann'])} that he will transfer and is not in the portal yet." if p.get("ann") else \
            "He has said he will transfer and is not in the portal yet."
    when = f" on {long_day(p['entered'])}" if p.get("entered") else ""
    if p.get("dest"):
        return f"He entered the transfer portal{when} and has committed to {p['dest']}."
    return f"He entered the transfer portal{when}."


def summary(p: dict) -> str:
    """By rule: who he is, where he stands in the portal, what he did last season, how efficient he was."""
    one, many = POS[p["pos"]]
    size = ", ".join(x for x in (height(p.get("ht")), f"{int(p['wt'])} pounds" if p.get("wt") else None) if x)
    out = [f"{p['name']} is a {one} from {p['from']} ({LEVEL.get(p['lvl'], p['lvl'])}){', ' + size if size else ''}.", status_sentence(p)]
    s = last_season(p)
    if s:
        line = {"QB": s.get("pass"), "RB": s.get("rush"), "WR": s.get("rec"), "TE": s.get("rec")}[p["pos"]]
        did = None
        if line and p["pos"] == "QB":
            did = f"passed for {line.get('yds', 0):,} yards and {line.get('td', 0)} touchdowns with {line.get('int', 0)} interceptions"
        elif line and p["pos"] == "RB":
            did = f"ran {line.get('car', 0):,} times for {line.get('yds', 0):,} yards and {line.get('td', 0)} touchdowns"
        elif line:
            did = f"caught {line.get('rec', 0):,} passes for {line.get('yds', 0):,} yards and {line.get('td', 0)} touchdowns"
        share = f"took {100 * s['share']:.1f}% of {s['team']}'s {WORK[p['pos']]}" if s.get("share") is not None and s.get("team") else None
        bits = " and ".join(x for x in (share, did) if x)
        if bits:
            out.append(f"In {s['season']} he {bits}.")
        if s.get("epa") is not None and s.get("epa_pct") is not None:
            out.append(f"His opponent-adjusted EPA per play was {sgn(s['epa'])}, at the {ordinal(int(s['epa_pct']))} percentile of {many}.")
        elif s.get("epa") is not None:
            out.append(f"His opponent-adjusted EPA per play was {sgn(s['epa'])}, on too few plays for a percentile.")
    else:
        out.append("He has no plays on record in the seasons shown.")
    return " ".join(out)


def portal_title(who: str, p: dict, current: bool = False, what: str = "best fits") -> str:
    """The page's <title>, without the site's suffix; the first option that fits. A player in the newest window
    (`current`) takes the search's own words, "<player> transfer portal: stats and best fits" (GROWTH-2, Matt's brief of
    Dec 8 2026; `what` is "profile" for a defender, who has no fit list), with no year: the newest window is the one a
    search means. A page kept from an earlier window names that window's year, so the two never read alike."""
    if current:
        opts = [f"{who} transfer portal: stats and {what}", f"{who} transfer portal stats and {what}", f"{who} transfer portal: stats, {what}",
                f"{who} transfer portal: {what}", f"{who} transfer portal stats", f"{who} transfer portal"]
    else:
        w = p["window"]
        opts = [f"{who}, {p['from']} {p['pos']}: {w} transfer portal profile", f"{who} {w} transfer portal profile and stats",
                f"{who} {w} transfer portal profile", f"{who}: {w} transfer portal", f"{who}: {w} portal", f"{who}, {w}"]
    return next((x for x in opts if len(x) <= TITLE_BUDGET), who[:TITLE_BUDGET])


def count(n, one: str, many: str | None = None) -> str:
    return f"{n:,} {one if n == 1 else many or one + 's'}"


def lower_first(label: str) -> str:
    """A component's label inside a sentence: "Touchdown rate" -> "touchdown rate", "EPA per dropback" unchanged."""
    return label if label[:2].isupper() else label[:1].lower() + label[1:]


def listing(parts: list[str]) -> str:
    """Clauses of one sentence: a comma between them and ", and" before the last."""
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + ", and " + parts[-1]


def sentences(parts: list[str]) -> str:
    """Each part as its own short sentence (WORDS-1: a takeaway used to be one sentence of up to 54 words)."""
    return " ".join(f"{x[0].upper()}{x[1:]}." for x in parts)


def stat_line(p: dict, s: dict | None) -> str | None:
    """Last season's production in a phrase, for the page's description."""
    if not s:
        return None
    line = {"QB": s.get("pass"), "RB": s.get("rush"), "WR": s.get("rec"), "TE": s.get("rec")}[p["pos"]]
    if not line:
        return None
    if p["pos"] == "QB":
        return f"{line.get('yds', 0):,} passing yards and {count(line.get('td', 0), 'touchdown')} in {s['season']}"
    if p["pos"] == "RB":
        return f"{line.get('yds', 0):,} rushing yards and {count(line.get('td', 0), 'touchdown')} in {s['season']}"
    return f"{count(line.get('rec', 0), 'catch', 'catches')} for {line.get('yds', 0):,} yards in {s['season']}"


def takeaway(p: dict) -> str:
    """By template from his own record (GROWTH-2), so two pages do not read alike: how his efficiency
    ranked and on what share of the work, his strongest part, and where the fit model pointed. Every number in it is in
    the page's tables; the bands are the percentile bars' (under 35, over 65), with 90 and up named apart."""
    _, many = POS[p["pos"]]
    s = last_season(p)
    parts = []
    if s and s.get("epa_pct") is not None:
        pct = int(s["epa_pct"])
        rank = "was among the best of" if pct >= 90 else "was better than most" if pct > 65 else "was below most" if pct < 35 else "was near the middle of"
        lvl = f" at the {LEVEL[s['lvl']]} level" if s.get("lvl") in ("G5", "FCS") else ""
        share = s.get("share") is not None and s.get("team")
        parts.append(f"In {s['season']} his efficiency per play {rank} {many} with enough plays "
                     f"({ordinal(pct)} percentile after adjusting for opponents)" + ("" if share else lvl))
        if share:
            parts.append(f"that was on {100 * s['share']:.1f}% of {s['team']}'s {WORK[p['pos']]}{lvl}")
    elif s:
        parts.append(f"He had too few plays in {s['season']} to be ranked against other {many}")
    else:
        parts.append(f"He has no plays on record to rank him against other {many}")
    if p.get("str"):
        parts.append(f"his strongest area was {lower_first(p['str'][0])}")
    best = p.get("best") or []
    if p.get("dest"):
        among = "one of the programs" if p["dest"] in {t for t, _ in best} else "which was not among the programs"
        parts.append(f"he has committed to {p['dest']}" + (f", {among} the fit model ranked highest for him" if best else ""))
    elif best:
        t, y = best[0]
        parts.append(f"the fit model ranked {t} as his top landing spot" + (f", projecting {y:,} yards there" if y is not None else ""))
    return sentences(parts)


def titles(p: dict, dup: bool, current: bool = False) -> tuple[str, str]:
    """(title, description). The description leads with his own numbers where he has a line last season (GROWTH-2),
    longest first; the general ones after them are for a player without one."""
    one, _ = POS[p["pos"]]
    who = f"{p['name']} ({p['from']})" if dup else p["name"]
    title = portal_title(who, p, current)
    s = last_season(p)
    stat = stat_line(p, s)
    rank = f", {ordinal(int(s['epa_pct']))} percentile in adjusted EPA per play" if s and s.get("epa_pct") is not None else ""
    lead = f"{p['name']}, {p['from']} {one}, in the transfer portal: {stat}"
    brief = f", {ordinal(int(s['epa_pct']))} percentile in efficiency" if rank else ""
    short = f"{p['name']} ({p['pos']}, {p['from']}) in the transfer portal: {stat}"
    own = [f"{lead}{rank}. Season stats, percentile profile and best-fit programs.", f"{lead}{rank}. Stats, profile and best fits.",
           *([f"{lead}{rank}. Stats and best fits.", f"{lead}{brief}. Stats, profile and best fits.", f"{lead}{brief}. Stats and best fits.",
              f"{short}{brief}. Stats and best fits."] if rank else []),
           f"{lead}. Season stats, percentile profile, similar players and best-fit programs.", f"{lead}. Stats, profile and best fits.",
           f"{p['name']} ({p['pos']}) in the transfer portal: {stat}{rank}. Stats, profile and best fits.",
           f"{p['name']} ({p['pos']}) in the transfer portal: {stat}. Season stats, percentile profile and best-fit programs."] if stat else []
    descs = [*own,
             f"{p['name']}, {p['from']} {one}, in the transfer portal: season-by-season stats, opponent-adjusted efficiency, percentile profile, similar players and best-fit programs.",
             f"{p['name']}, {p['from']} {one}, in the transfer portal: season stats, opponent-adjusted efficiency, percentile profile, similar players and best fits.",
             f"{p['name']}, {p['from']} {one}: transfer portal status, season stats, opponent-adjusted efficiency, percentile profile and best-fit programs.",
             f"{p['name']} ({p['pos']}) in the transfer portal: season-by-season stats, opponent-adjusted efficiency, percentile profile, similar players and best fits.",
             f"{p['name']} ({p['pos']}): transfer portal status, stats by season, adjusted efficiency, percentile profile, similar players and best-fit programs."]
    return title, next((x for x in descs if 120 <= len(x) <= 155), descs[-1][:155])


def season_table(p: dict, team_link) -> str:
    pos = p["pos"]
    box = {"QB": (["Cmp–Att", "Pass yds", "Pass TD", "INT", "Rush yds", "Rush TD"],
                  lambda s: [f"{s['pass'].get('cmp', 0)}–{s['pass'].get('att', 0)}" if s.get("pass") else "—", num((s.get("pass") or {}).get("yds")),
                             num((s.get("pass") or {}).get("td")), num((s.get("pass") or {}).get("int")), num((s.get("rush") or {}).get("yds")),
                             num((s.get("rush") or {}).get("td"))]),
           "RB": (["Carries", "Rush yds", "Rush TD", "Catches", "Rec yds", "Rec TD"],
                  lambda s: [num((s.get("rush") or {}).get("car")), num((s.get("rush") or {}).get("yds")), num((s.get("rush") or {}).get("td")),
                             num((s.get("rec") or {}).get("rec")), num((s.get("rec") or {}).get("yds")), num((s.get("rec") or {}).get("td"))])}
    rec = (["Catches", "Rec yds", "Rec TD", "Rush yds", "Rush TD"],
           lambda s: [num((s.get("rec") or {}).get("rec")), num((s.get("rec") or {}).get("yds")), num((s.get("rec") or {}).get("td")),
                      num((s.get("rush") or {}).get("yds")), num((s.get("rush") or {}).get("td"))])
    cols, cells = box.get(pos, rec)
    head = ["Season", "Team", *cols, "Share", "Adj. EPA/play", "Pctile", "VOR"]
    rows = []
    for s in reversed(p["seasons"]):
        lvl = f' <span class="muted">{e(LEVEL.get(s.get("lvl"), s.get("lvl")))}</span>' if s.get("lvl") else ""
        rows.append([str(s["season"]), team_link(s.get("team")) + lvl, *cells(s),
                     "—" if s.get("share") is None else f"{100 * s['share']:.1f}%", "—" if s.get("epa") is None else sgn(s["epa"]),
                     "—" if s.get("epa_pct") is None else ordinal(int(s["epa_pct"])), "—" if s.get("vor") is None else sgn(s["vor"], 1)])
    return _table(head, rows)


def profile_bars(p: dict) -> str:
    """Last season's components with a percentile, as static bars (the stylesheet's .pbars, no script)."""
    comps = [c for c in p["profile"] if c.get("pct") is not None]
    if not comps:
        return ""
    cells = "".join(
        f'<div class="lab">{e(c["label"])}</div>'
        f'<div class="track"><div class="fill" style="width:{int(c["pct"])}%;background:{band(int(c["pct"]))}"></div></div>'
        f'<div class="val">{ordinal(int(c["pct"]))} · {e(value(c))}</div>' for c in comps)
    return f'<div class="pbars static">{cells}</div>'


@functools.cache
def covers(name: str, label: str) -> str | None:
    """What a validated model's test covers and what it does not: the card's `backtest.covers` (VALIDATED-COVERS), for a
    file made by the card's current version. None for any other file: an older window's names an older version."""
    from sparvi import registry
    return registry.get(name).card.get("backtest", {}).get("covers") if registry.stamp(name)["label"] == label else None


def forecast_section(p: dict, head: dict, many: str, last: dict | None) -> list[str]:
    """Where the profile model expects each part of his game to rank next season, beside where it ranked last season
    (cfb_player_profile 2.0.0, CFBM-PUBLISH 3). Only for a board whose file describes the forecast, and only the
    components that carry one. Every number in the note is the board file's."""
    hp = head.get("profile")
    comps = [c for c in p["profile"] if c.get("proj") is not None]
    if not hp or not comps or not last:
        return []
    rows = [[e(c["label"]), ordinal(int(c["pct"])), f"<strong>{ordinal(int(c['proj']))}</strong>",
             f"{ordinal(int(c['proj_lo']))} to {ordinal(int(c['proj_hi']))}"] for c in comps]
    yrs = hp["range_seasons"]
    # An experimental model's file carries its reason; a validated one's has none, and the card says what was tested.
    why = hp.get("reason") or (covers("cfb_player_profile", hp["model"]) if hp["state"] == "validated" else None)
    validated = hp["state"] == "validated"
    # The plain reading of a validated model's `covers`; the whole text is in the fold below it. A test holds the two together.
    plain = " The method beat last season's numbers in its one test, on a season it had not seen." if validated and why else ""
    return [f"<h2>Projected for {last['season'] + 1}</h2>",
            f'<p class="note">Where a model expects each part of his game to rank among {many} next season, beside his {last["season"]} rank. '
            f"Higher is better.{plain} Most of what a player does next season is not in it, which is why the ranges are wide. "
            "It assumes he plays enough to be ranked.</p>",
            _table(["Part of his game", f"{last['season']} percentile", "Projected percentile", f"{round(hp['range_level'] * 100)}% range"], rows, left=1),
            fold("How this forecast was tested",
                 f'{e(hp["model"])} ({e(hp["state"])}' + (f': {e(why)}' if why else "") + "). "
                 f"The range comes from how far the same procedure missed on the {yrs[0]} to {yrs[-1]} seasons, each predicted without being seen "
                 f"({hp['range_rows']:,} player-components). A season's results fell inside a range made from the other seasons "
                 f"{round(hp['range_held'] * 100)}% of the time. A projected percentile is his forecast placed on the spread of qualified players, "
                 "so it is approximate at the extremes.")]


def fold(title: str, text: str) -> str:
    """A model's test record, closed until a reader opens it: what it covers must stay on the page (VALIDATED-COVERS),
    and few readers want it before the numbers."""
    return f'<details class="muted why-state"><summary>{e(title)}</summary><p>{text}</p></details>'


COMPARE = "/cfb/tools/portal-compare.html"


def typical_miss(p: dict, head: dict) -> str:
    """How far off a projection has been, in place of a range beside each number (Matt, Dec 7 2026): the average miss
    at his position on the projection's one test, from the board's file. Nothing for a board whose file has no test."""
    k = (head.get("proj") or {}).get("test") or {}
    x = (k.get("positions") or {}).get(p["pos"]) or {}
    if x.get("mae") is None or x.get("mean") is None:
        return ""
    return (f" Treat a projection as a rough guide. In its one test on a season it was not built on (the {k['season']} regular season), it missed "
            f"{POS[p['pos']][1]}' yards by an average of {x['mae']:,.0f}. They averaged {x['mean']:,.0f}.")


def data_block(p: dict, head: dict, sim_path) -> str:
    """His record as data inside his page, for the comparison tool: the board's row, his seasons, the profile
    components the page shows (those with a percentile), each similar player's page path where he has one, and the
    board's date. `<` is escaped so no value can close the block."""
    rec = {**p, "profile": [c for c in p["profile"] if c.get("pct") is not None],
           "sim": [{**x, **({"url": sim_path(x)} if sim_path(x) else {})} for x in p.get("sim") or []],
           "as_of": head["as_of"], "opens": head["opens"]}
    return ('<script type="application/json" id="player-data">'
            + json.dumps(rec, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c") + "</script>")


def body(p: dict, head: dict, team_link, player_link, path: str | None = None) -> str:
    one, many = POS[p["pos"]]
    s = last_season(p)
    out = [f'<p class="kicker">{e(one.capitalize())} · Transfer portal, {e(window_label(head["opens"]))}</p>',
           f'<p class="page-summary">{e(summary(p))}</p>',
           f'<p class="takeaway"><strong>Takeaway.</strong> {e(takeaway(p))}</p>',
           '<p class="note"><a href="/cfb/tools/portal-board.html">Offense board</a> · <a href="/cfb/players/">All portal players</a> · '
           + (f'<a href="{COMPARE}?p={quote(path)}">Compare with other players</a> · ' if path else "")
           + '<a href="/cfb/tools/portal-board.html#method">How these numbers are made</a></p>']
    facts = [["From", team_link(p["from"]) + f' <span class="muted">{e(LEVEL.get(p["lvl"], p["lvl"]))}</span>'],
             ["Position", e(one.capitalize())]]
    if height(p.get("ht")) or p.get("wt"):
        facts.append(["Size", e(" / ".join(x for x in (height(p.get("ht")), f"{int(p['wt'])} lb" if p.get("wt") else None) if x))])
    if p.get("exp") is not None:
        facts.append(["Seasons of college football", str(int(p["exp"]))])
    facts.append(["Portal status", e("Said he will transfer; not in the portal yet" if p["st"] == "announced" else "In the transfer portal")])
    if p.get("ann"):
        facts.append(["Announced", e(long_day(p["ann"]))])
    if p.get("entered"):
        facts.append(["Entered the portal", e(long_day(p["entered"]))])
    facts.append(["Destination", team_link(p["dest"]) if p.get("dest") else "Not committed"])
    facts.append(["Market tier", f'{p["tier"]} of 4'])
    if p.get("val") is not None:
        facts.append(["Value index", f'{p["val"]:,} <span class="muted">({p["val_lo"]:,}–{p["val_hi"]:,})</span>'])
    out += ["<h2>At a glance</h2>", _table(["", ""], facts),
            '<p class="note">A market tier is a rough price level from public information. Sparvi doesn&#x27;t know what anyone is paid. '
            f'Tier {p["tier"]}: {e(head["tier_rules"].get(str(p["tier"]), ""))}.'
            + (" The value index is experimental. It estimates what he would produce next season at a program with an opening, from his last two "
               "seasons adjusted for level of competition. 100 is an average FBS starter at his position, and the range is 80%. It counts "
               "production only and is not a price." if p.get("val") is not None else "")
            + "</p>"]
    if p["seasons"]:
        out += ["<h2>Season by season</h2>", season_table(p, team_link),
                f'<p class="note">Share is his part of his team\'s {WORK[p["pos"]]} over its whole season. Adjusted EPA per play corrects for the '
                f"defenses he faced. The percentile ranks him among {many} with enough plays, and higher is better. "
                "Value over replacement (VOR) is the gap between his adjusted EPA per play and the average backup's at his level, times his plays. "
                f"Both are pulled toward average first. Totals are the source's, as of {e(long_day(head['as_of']))}.</p>"]
    bars = profile_bars(p)
    if bars and s:
        out += [f"<h2>{s['season']} profile</h2>",
                f'<p class="note">His percentile among {many} for each part of his game with enough plays (orange better, blue worse), '
                "then the value. Rates and yards are adjusted for opponents where that applies.</p>", bars]
    out += forecast_section(p, head, many, s)
    if p.get("str"):
        out += ["<h2>Strengths</h2>", "<p>His highest percentiles: " + e(", ".join(p["str"])) + ".</p>"]
    if p.get("sim"):
        out += ["<h2>Similar players</h2>",
                "<p>The closest seasons to his by playing style, at his position and from his own level or above: " +
                "; ".join(f"{player_link(x)} ({e(x['team'])} {x['season']}{similar_level(x)})" for x in p["sim"]) + ".</p>"]
    if p.get("best"):
        projected = any(y is not None for _, y in p["best"])
        rows = [[team_link(t), "—" if y is None else f"{y:,}"] if projected else [team_link(t)] for t, y in p["best"]]
        out += ["<h2>Best landing spots</h2>"]
        if p.get("dest"):
            out.append(f"<p>He has committed to {team_link(p['dest'])}. These are the programs the fit model ranked highest for him.</p>")
        out += [_table(["Program", "Projected yards there next season"] if projected else ["Program"], rows, left=1),
                '<p class="note">' + ("Experimental. " if head["model_state"] == head["proj_state"] == "experimental" else "")
                + ("Programs with an opening that sign transfers, ordered by how far the model's projected share of the work for him beats his own "
                   "average across programs. " if (head.get("fit") or {}).get("kind") == "share" else
                   "Programs with an opening that sign transfers, ordered by how much better he fits the system than a typical entrant at his "
                   "position does. ")
                + "The program he is leaving is left out. Projected yards are shown for players who reached last season's backup minimum."
                f"{typical_miss(p, head) if projected else ''} Fit: {e(head['model'])} ({e(head['model_state'])}). "
                f"Projection: {e(head['proj_model'])} ({e(head['proj_state'])}).</p>"]
    out.append('<p class="note">Nothing here covers his health, makeup, academics or money. The numbers describe what he did in the offense he '
               "played in, against the opponents he faced. "
               'No recruiting ratings are shown. Data provided by <a href="https://collegefootballdata.com">CollegeFootballData.com</a>.</p>')
    return "\n".join(out)


def og(p: dict) -> dict:
    s = last_season(p)
    stats = []
    if s and s.get("epa") is not None:
        stats.append(("Adj. EPA/play", sgn(s["epa"])))
    if s and s.get("epa_pct") is not None:
        stats.append(("Percentile", ordinal(int(s["epa_pct"]))))
    return {"title": p["name"], "kicker": "College football · Transfer portal", "sub": f"{p['from']} · {POS[p['pos']][0].capitalize()}",
            "stats": stats}


def load(data: Path) -> tuple[list[dict], dict[str, dict]]:
    """(players, head by window): each player once, from the newest window whose board he is on."""
    portal = data / "portal"
    idx = portal / "index.json"
    if not idx.exists():
        return [], {}
    wins = {w["window"]: w for w in json.loads(idx.read_text(encoding="utf-8"))["windows"]}
    players, heads, seen = [], {}, set()
    for t in sorted(wins, reverse=True):
        f, b = portal / f"players_{t}.json", portal / f"board_{t}.json"
        if not f.exists() or not b.exists():
            continue
        board = json.loads(b.read_text(encoding="utf-8"))
        heads[t] = {**{k: board[k] for k in ("as_of", "model", "model_state", "proj_model", "proj_state", "tier_rules")}, "opens": wins[t].get("opens"),
                    # What a board made by the served models says about them (CFBM-PUBLISH): the fit list as a projected
                    # share, the profile's forecast. Left out here at first, so no page showed the forecast (Dec 5 2026).
                    **{k: board[k] for k in ("fit", "profile", "proj") if board.get(k)}}
        for p in json.loads(f.read_text(encoding="utf-8"))["players"]:
            if p["id"] not in seen:
                seen.add(p["id"])
                players.append({**p, "window": t})
    return players, heads


# ---- defenders (DEF-PAGES) -------------------------------------------------------------------------------------------
DEF_LIST = "/cfb/tools/portal-defense.html"
DEF_COMPARE = "/cfb/tools/portal-compare-defense.html"
DEF_POS = {"EDGE": ("edge rusher", "edge rushers"), "CB": ("cornerback", "cornerbacks"), "S": ("safety", "safeties"),
           "LB": ("linebacker", "linebackers"), "DL": ("defensive lineman", "defensive linemen")}
DEF_INDEX_MIN = 10        # tackles last season for a defender's page to be indexed: under it the page has little to say
DEF_COLS = [("tkl", "Tackles"), ("solo", "Solo"), ("tfl", "TFL"), ("sack", "Sacks"), ("hur", "Hurries"), ("pd", "PD"), ("int", "INT")]


def dnum(v) -> str:
    """A defensive count: whole where it is whole (the source credits half a tackle or sack)."""
    if v is None:
        return "—"
    return f"{v:,.0f}" if float(v) == int(v) else f"{v:,.1f}"


def def_load(data: Path) -> tuple[list[dict], dict]:
    """(defenders, head) from the newest window whose defenders' file carries what a page needs (season lines). An
    older file, written before defenders had pages, gives none."""
    portal = data / "portal"
    idx = portal / "index.json"
    if not idx.exists():
        return [], {}
    wins = {w["window"]: w for w in json.loads(idx.read_text(encoding="utf-8"))["windows"]}
    for t in sorted(wins, reverse=True):
        f = portal / f"defense_{t}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        ps = [{**x, "window": t} for x in d["players"] if "seasons" in x]
        if ps:
            return ps, {"as_of": d["as_of"], "opens": wins[t].get("opens"), "window": t, **({"profile": d["profile"]} if d.get("profile") else {})}
    return [], {}


def def_last(p: dict) -> dict | None:
    """His line for the season before the window (the one the listing shows): where he has two, the one with more tackles."""
    lines = [x for x in p["seasons"] if x["season"] == p["window"] - 1]
    return max(lines, key=lambda x: x.get("tkl") or 0) if lines else None


# The profile's parts (DEF-PROFILE): label, and the plays that can produce one.
DEF_COMP = {"tkl": ("Tackles", "plays"), "tfl": ("Tackles for loss", "plays"), "hav": ("Disruption", "plays"), "sack": ("Sacks", "dropbacks"),
            "hur": ("Hurries", "dropbacks"), "pd": ("Passes defended", "pass attempts"), "int": ("Interceptions", "pass attempts")}
PROF_POS = {"EDGE": ("edge player", "edge players"), "IDL": ("interior lineman", "interior linemen"), "LB": ("linebacker", "linebackers"),
            "CB": ("cornerback", "cornerbacks"), "S": ("safety", "safeties"), "DB": ("defensive back", "defensive backs")}
DEF_STRENGTH = 66         # a percentile from which a part of his game is named a strength (the bars' orange band)


def above(v: float) -> str:
    return f"{v:+.1f}".replace("-", "−")


# The profile's position for each position a portal entry gives. The profile places a player by his school's roster,
# so an entry's edge rusher can be ranked among linebackers (35 of 394 profiled defenders on Dec 9 2026 were ranked at
# another position than their entry's): the summary and the takeaway then say whose position it is.
PROF_OF_ENTRY = {"EDGE": {"EDGE"}, "DL": {"IDL"}, "LB": {"LB"}, "CB": {"CB", "DB"}, "S": {"S", "DB"}}


def def_among(p: dict) -> str:
    """The players his profile ranks him among, in words: "linebackers", or "linebackers (his school's roster lists him
    there)" when his portal entry gives another position."""
    pos = p["prof"]["pos"]
    return PROF_POS[pos][1] + ("" if pos in PROF_OF_ENTRY.get(p["pos"], {pos}) else " (his school's roster lists him there)")


def def_graded(p: dict) -> list[dict]:
    """The parts of his game with a percentile, in the profile's order."""
    return [c for c in (p.get("prof") or {}).get("c", []) if c.get("pct") is not None]


def def_best(p: dict) -> dict | None:
    """His highest percentile (the first in the profile's order on a tie)."""
    g = def_graded(p)
    return max(g, key=lambda c: c["pct"]) if g else None


def def_profile(p: dict, head: dict, player_path) -> list[str]:
    """Last season's profile (cfb_defender_profile): bars for the graded parts, the table they are made from, what he
    produced above a backup and the seasons his most resembles. Every number is the file's. Nothing for a file written
    before the profile."""
    hp, pr = head.get("profile"), p.get("prof")
    if not hp:
        return []
    out = [f"<h2>{hp['season']} profile</h2>"]
    stand = f'{e(hp["model"])} ({e(hp["state"])}' + (f': {e(hp["reason"])}' if hp.get("reason") else "") + ")."
    if not pr:
        return out + [f"<p>He has no profile for {hp['season']}. Either he has no line in a game with plays on record, or the profile can't place "
                      "his position (a lineman listed only as a lineman, with no weight).</p>"]
    one, many = PROF_POS[pr["pos"]]
    if not pr["reg"]:
        return out + [f"<p>He has a line in {pr['g']} {'game' if pr['g'] == 1 else 'games'} with plays on record, and his team's defense faced "
                      f"{pr['plays']:,} plays in them: under the {hp['min_plays']} plays and {hp['min_games']} games a percentile needs.</p>"]
    graded = def_graded(p)
    out.append(f'<p class="note"><strong>Experimental.</strong> Each bar is his percentile among {hp["regulars"][pr["pos"]]:,} {many} with at least '
               f'{hp["min_plays"]} plays faced and a line in {hp["min_games"]} games (orange better, blue worse). Beside it is his rate per 100 of the '
               "plays that can produce it. The rate is adjusted for the offenses he faced, and pulled toward the average where the sample is thin.</p>")
    out.append('<div class="pbars static">' + "".join(
        f'<div class="lab">{e(DEF_COMP[c["k"]][0])}</div>'
        f'<div class="track"><div class="fill" style="width:{c["pct"]}%;background:{band(c["pct"])}"></div></div>'
        f'<div class="val">{ordinal(c["pct"])} · {c["shr"]:.2f}</div>' for c in graded) + "</div>")
    strong = sorted((c for c in graded if c["pct"] >= DEF_STRENGTH), key=lambda c: -c["pct"])
    if strong:
        out.append("<p>Highest: " + e(", ".join(f"{DEF_COMP[c['k']][0].lower()} ({ordinal(c['pct'])})" for c in strong)) + ".</p>")
    # Since 1.2.0: the same ranking among the regulars at his position who played at his level, where the file has it.
    pool = (hp.get("level_regulars") or {}).get(f'{pr["pos"]}|{pr.get("lvl")}')
    own = bool(pool) and any(c.get("lp") is not None for c in pr["c"])
    rows = [[e(DEF_COMP[c["k"]][0]), dnum(c["ct"]), f"{c['n']:,} {DEF_COMP[c['k']][1]}", f"{c['raw']:.2f}", f"{c['adj']:.2f}",
             f"{c['shr']:.2f}" if c.get("pct") is not None else "—", ordinal(c["pct"]) if c.get("pct") is not None else "not graded",
             *([ordinal(c["lp"]) if c.get("lp") is not None else "—"] if own else [])] for c in pr["c"]]
    out += [_table(["Part of his game", "Count", "Out of", "Per 100", "Adjusted", "Pulled to average", "Percentile", *(["Within his level"] if own else [])],
                   rows, left=1),
            f'<p class="note">Counts are from his {pr["g"]} games with plays on record, through {e(long_day(hp["games_through"]))}, so they can be under the '
            "season totals above. Out of is what his team's defense faced in those games, because the record has no snap counts. Adjusted is the rate per 100 "
            "against an average offense. Pulled to average moves that rate toward the average at his position, because one season says only so much, and "
            "the percentile ranks the result. Disruption is tackles for loss, passes defended and interceptions together.</p>",
            '<p class="note">A part the box score says little about at his position is not graded. Hurries and interceptions are counts at every '
            "position: each home team's statisticians keep hurries their own way, and interceptions are too rare to repeat from one season. "
            f"He is compared as {'an' if one[0] in 'aeiou' else 'a'} {one}"
            + (f", from his school's roster. A lineman listed only as a lineman is an edge player under {hp['front_cut']} pounds and interior at "
               f"{hp['front_cut']} or more." if pr["pos"] in ("EDGE", "IDL") else
               " because his school's roster lists him only as that, so the comparison is with every defensive back." if pr["pos"] == "DB" else
               ", the position his school's roster gives him.")
            + (" Players at every level are ranked together, and only the games played between levels link them. Read his percentile as how he did "
               "against his own schedule." if p["lvl"] != "Power" else "")
            + (" The profile's test used players from FBS programs, so it has not been checked for players from his level." if p["lvl"] == "FCS" else "")
            + (f" Within his level is the same ranking among the {pool:,} {many} with enough plays who played at his level "
               f"({e(LEVEL.get(pr['lvl'], pr['lvl']))})." if own else "") + "</p>"]
    if pr.get("dab") is not None:
        n = hp["starters"][pr["pos"]]
        y0, y1 = hp["value_seasons"]
        vals = [["Disruption plays above a backup", above(pr["dab"])]] + ([["Tackles above a backup", above(pr["tab"])]] if pr.get("tab") is not None else [])
        out += ["<h2>Above a backup</h2>", _table(["", ""], vals),
                f'<p class="note">His disruption rate above, less that of backups at his position and level, times the {pr["plays"]:,} plays his '
                "team's defense faced in his games."
                + (" Tackles are beside it because a linebacker's job shows up there more than in disruption." if pr.get("tab") is not None else "")
                + f" A backup is a player with enough plays who is outside his team's top {n} {many} by tackles. The backups' rate is from the {y0} to {y1} "
                "seasons" + (", which for players below FBS is almost all this last season" if p["lvl"] == "FCS" else "")
                + ". A rotation player shares plays with the starters, so this undersells anyone who played part of the snaps.</p>"]
    if pr.get("sim"):
        y0, y1 = hp["similar_seasons"]

        def link(x: dict) -> str:
            path = player_path(x["id"])
            return f'<a href="/{PREFIX}{path}/">{e(x["name"])}</a>' if path else e(x["name"])
        out += ["<h2>Similar seasons</h2>",
                f"<p>The closest seasons to his by {many}, {y0} to {y1}, on the graded rates, height and weight, from his own level or above: "
                + "; ".join(f"{link(x)} ({e(x['team'])} {x['season']}{similar_level(x)})" for x in pr["sim"]) + ".</p>"]
    out.append(fold("How the profile was tested", f'{stand} <a href="{DEF_LIST}#the-profile">How the profile is made</a>.'))
    return out


def def_status(p: dict) -> str:
    if p.get("st") == "announced":
        return f"He said on {long_day(p['ann'])} that he will transfer and is not in the portal yet." if p.get("ann") else \
            "He has said he will transfer and is not in the portal yet."
    when = f" on {long_day(p['entered'])}" if p.get("entered") else ""
    return f"He entered the transfer portal{when}" + (f" and has committed to {p['dest']}." if p.get("dest") else ".")


def def_summary(p: dict) -> str:
    one, _ = DEF_POS[p["pos"]]
    size = ", ".join(x for x in (height(p.get("ht")), f"{int(p['wt'])} pounds" if p.get("wt") else None) if x)
    out = [f"{p['name']} is {'an' if one[0] in 'aeiou' else 'a'} {one} from {p['from']} ({LEVEL.get(p['lvl'], p['lvl'])}){', ' + size if size else ''}.",
           def_status(p)]
    s = def_last(p)
    if s and p.get("tkl") is not None:
        extra = [f"{dnum(s[k])} {one_ if s[k] == 1 else many_}" for k, one_, many_ in (
            ("tfl", "for loss", "for loss"), ("sack", "sack", "sacks"), ("pd", "pass defended", "passes defended"),
            ("int", "interception", "interceptions")) if s.get(k)]
        out.append(f"In {s['season']} he was credited with {dnum(s['tkl'])} {'tackle' if s['tkl'] == 1 else 'tackles'}"
                   + (", " + ", ".join(extra) if extra else "") + f" for {s['team']}.")
        if p.get("tsh") is not None:
            out.append(f"That was {100 * p['tsh']:.1f}% of {s['team']}'s tackles.")
    else:
        out.append(f"He has no defensive statistics on record for {p['window'] - 1}.")
    best = def_best(p)
    if best:
        out.append(f"In an experimental profile of that season his highest mark is the {ordinal(best['pct'])} percentile among "
                   f"{def_among(p)} for {DEF_COMP[best['k']][0].lower()}.")
    return " ".join(out)


def def_takeaway(p: dict) -> str:
    """By template from his own record (GROWTH-2): what the experimental profile rates highest (or that
    there is none and why), his share of his team's tackles, and where he stands. Every number is in the page's tables."""
    season = p["window"] - 1
    g, pr, s = def_graded(p), p.get("prof"), def_last(p)
    parts = []
    if g:
        many = def_among(p)
        strong = sorted((c for c in g if c["pct"] >= DEF_STRENGTH), key=lambda c: -c["pct"])[:2]
        if strong:
            parts.append(f"An experimental profile of his {season} season rates him above most {many} for "
                         + " and ".join(f"{DEF_COMP[c['k']][0].lower()} ({ordinal(c['pct'])} percentile)" for c in strong))
        else:
            b = def_best(p)
            parts.append(f"An experimental profile of his {season} season rates no part of his game above most {many}")
            parts.append(f"his highest mark is the {ordinal(b['pct'])} percentile for {DEF_COMP[b['k']][0].lower()}")
    elif pr:
        parts.append(f"He played too little in {season} for the experimental profile to rank him")
    elif s and p.get("tkl") is not None:
        parts.append(f"His page is a record of what he was credited with in {season}, with no profile to rank it")
    else:
        parts.append(f"He has no defensive statistics on record for {season} to rank him by")
    if s and p.get("tsh") is not None:
        parts.append(f"he was credited with {100 * p['tsh']:.1f}% of {s['team']}'s tackles")
    if p.get("dest"):
        parts.append(f"he has committed to {p['dest']}")
    elif p.get("left") is not None:
        parts.append(f"he has {count(int(p['left']), 'season')} left" + ("" if p.get("left_by") else " by an estimate"))
    return sentences(parts)


def def_titles(p: dict, dup: bool, current: bool = False) -> tuple[str, str]:
    one, _ = DEF_POS[p["pos"]]
    who = f"{p['name']} ({p['from']})" if dup else p["name"]
    title = portal_title(who, p, current, "profile")
    s = def_last(p)
    own = []
    if s and p.get("tkl") is not None:
        extra = [f"{dnum(s[k])} {word}" for k, word in (("tfl", "for loss"), ("sack", "sack" if s.get("sack") == 1 else "sacks")) if s.get(k)]
        said = [f"{dnum(s['tkl'])} {'tackle' if s['tkl'] == 1 else 'tackles'}", *extra]
        stat = (", ".join(said[:-1]) + " and " + said[-1] if len(said) > 1 else said[0]) + f" in {s['season']}"
        lead = f"{p['name']}, {p['from']} {one}, in the transfer portal: {stat}"
        own = [f"{lead}. Season-by-season stats, size, level of competition and an experimental profile.", f"{lead}. Season stats, size, level and profile.",
               f"{p['name']} ({p['pos']}) in the transfer portal: {stat}. Season-by-season stats, size, level of competition and profile.",
               f"{p['name']} ({p['pos']}) in the transfer portal: {stat}. Season stats, size, level and profile."]
    descs = [*own,
             f"{p['name']}, {p['from']} {one}, in the transfer portal: tackles, tackles for loss, sacks and passes defended by season, with his size, level and status.",
             f"{p['name']}, {p['from']} {one}, in the transfer portal: tackles, sacks and passes defended by season, with size, level and portal status.",
             f"{p['name']} ({p['pos']}) in the transfer portal: tackles, tackles for loss, sacks and passes defended by season, with size, level and status.",
             f"{p['name']} ({p['pos']}): transfer portal status and season-by-season tackles, tackles for loss, sacks, passes defended and interceptions.",
             f"{p['name']} ({p['pos']}): transfer portal status, tackles, sacks and passes defended by season, size, level of competition and seasons left."]
    return title, next((x for x in descs if 120 <= len(x) <= 155), descs[-1][:155])


def def_body(p: dict, head: dict, team_link, player_path=lambda pid: None) -> str:
    one, many = DEF_POS[p["pos"]]
    out = [f'<p class="kicker">{e(one.capitalize())} · Transfer portal, {e(window_label(head["opens"]))}</p>',
           f'<p class="page-summary">{e(def_summary(p))}</p>',
           f'<p class="takeaway"><strong>Takeaway.</strong> {e(def_takeaway(p))}</p>',
           f'<p class="note"><a href="{DEF_LIST}?grp={e(p["grp"])}">Defense board</a> · '
           + (f'<a href="{DEF_COMPARE}?p={quote(p["url"])}">Compare with other defenders</a> · ' if p.get("url") else "")
           + '<a href="/cfb/players/">All portal players</a> · '
           '<a href="/cfb/tools/portal-board.html">Offense board</a> · '
           f'<a href="{DEF_LIST}#how-to-read-it">How to read these numbers</a></p>']
    facts = [["From", team_link(p["from"]) + f' <span class="muted">{e(LEVEL.get(p["lvl"], p["lvl"]))}</span>'], ["Position", e(one.capitalize())]]
    if height(p.get("ht")) or p.get("wt"):
        facts.append(["Size", e(" / ".join(x for x in (height(p.get("ht")), f"{int(p['wt'])} lb" if p.get("wt") else None) if x))])
    if p.get("exp") is not None:
        facts.append(["Seasons of college football", str(int(p["exp"]))])
    if p.get("left") is not None:
        facts.append(["Seasons left (from a public report)" if p.get("left_by") else "Seasons left (estimate)", str(int(p["left"]))])
    if p.get("st") == "announced":
        facts.append(["Portal status", "Said he will transfer; not in the portal yet"])
        if p.get("ann"):
            facts.append(["Announced", e(long_day(p["ann"]))])
    elif p.get("entered"):
        facts.append(["Entered the portal", e(long_day(p["entered"]))])
    facts.append(["Destination", team_link(p["dest"]) if p.get("dest") else "Not committed"])
    if p.get("tsh") is not None:
        facts.append([f"Share of his team's tackles, {p['window'] - 1}", f"{100 * p['tsh']:.1f}%"])
    if p.get("hsh") is not None:
        facts.append([f"Share of his team's disruption, {p['window'] - 1}", f"{100 * p['hsh']:.1f}%"])
    out += ["<h2>At a glance</h2>", _table(["", ""], facts)]
    notes = []
    if p.get("left") is not None and not p.get("left_by"):
        notes.append("Seasons left is an estimate from Division I's eligibility clock, so confirm it with his school.")
    if p.get("tsh") is not None or p.get("hsh") is not None:
        notes.append("A share is his part of what the box score credited to his team's defenders last season, which is not a measure of playing "
                     "time. Disruption is tackles for loss, passes defended and interceptions together.")
    if notes:
        out.append(f'<p class="note">{" ".join(notes)}</p>')
    if p["seasons"]:
        rows = [[str(x["season"]), team_link(x["team"]), e(LEVEL.get(x["lvl"], x["lvl"])), "—" if x.get("g") is None else str(x["g"]),
                 *[dnum(x.get(k)) for k, _ in DEF_COLS]] for x in p["seasons"]]
        out += ["<h2>Season by season</h2>", _table(["Season", "Team", "Level", "Team games", *[h for _, h in DEF_COLS]], rows, left=3),
                '<p class="note">Season totals as the source has them. An assist counts as half a tackle, tackles for loss (TFL) include sacks, and PD is '
                "passes defended. Team games is how many games his team played, because the record doesn't say how many he did. It is blank for a "
                "team outside FBS, whose full schedule isn't on record here. "
                f"As of {e(long_day(head['as_of']))}.</p>"]
    else:
        out.append("<p>He has no defensive statistics on record in the seasons shown.</p>")
    out += def_profile(p, head, player_path)
    profiled = bool(def_graded(p))
    out.append('<p class="note"><strong>What this page is.</strong> '
               + ("A record of what he was credited with, and an experimental profile of it that has not passed its test. "
                  "There are no snap counts for defenders, so a low rate can mean a lesser player or fewer snaps. The season totals are not adjusted. "
                  "The profile's rates are adjusted for the offenses he faced but not for scheme." if profiled else
                  "A record of what he was credited with, not a grade. There are no snap counts for defenders, so nothing here says how much he "
                  "played. No number is adjusted for opponents or scheme.")
               + (" Take a defensive back's counts with care: quarterbacks throw away from a good corner, so few passes defended can mean he was "
                  "avoided." if p["grp"] == "DB" else "")
               + " Nothing here covers health, makeup, academics or money. "
               'Data provided by <a href="https://collegefootballdata.com">CollegeFootballData.com</a>.</p>')
    return "\n".join(out)


def def_og(p: dict) -> dict:
    s = def_last(p)
    stats = [(lab, dnum(s[k])) for k, lab in (("tkl", "Tackles"), ("tfl", "TFL")) if s and s.get(k) is not None]
    return {"title": p["name"], "kicker": "College football · Transfer portal", "sub": f"{p['from']} · {DEF_POS[p['pos']][0].capitalize()}", "stats": stats}


# ---- kickers and punters (ST-PAGES) -----------------------------------------------------------------------------------
SP_POS = {"K": ("kicker", "kickers"), "P": ("punter", "punters")}
SP_INDEX_MIN = 10         # field goal attempts, extra point attempts and punts last season for the page to be indexed
SP_RATE_MIN = 5           # field goal attempts, or punts, from which a season's rate is set beside the FBS rate; under it the count is said


def sp_load(data: Path) -> tuple[list[dict], dict]:
    """(kickers and punters, head) from the newest window that has a specialists' file."""
    portal = data / "portal"
    idx = portal / "index.json"
    if not idx.exists():
        return [], {}
    wins = {w["window"]: w for w in json.loads(idx.read_text(encoding="utf-8"))["windows"]}
    for t in sorted(wins, reverse=True):
        f = portal / f"specialists_{t}.json"
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            return [{**x, "window": t} for x in d["players"]], {"as_of": d["as_of"], "opens": wins[t].get("opens"), "window": t, "numbers": d["numbers"]}
    return [], {}


def sp_work(x: dict) -> int:
    """How much a line holds: field goal attempts, extra point attempts and punts."""
    return (x.get("fga") or 0) + (x.get("xpa") or 0) + (x.get("pn") or 0)


def sp_last(p: dict) -> dict | None:
    """His line for the season before the window: where he has two, the one that holds more."""
    lines = [x for x in p["seasons"] if x["season"] == p["window"] - 1]
    return max(lines, key=sp_work) if lines else None


def rate(made: int, tried: int) -> str:
    return f"{100 * made / tried:.1f}%"


def per(total: int, n: int) -> str:
    return f"{total / n:.1f}"


def sp_kicking(s: dict) -> str | None:
    """Last season's kicking in a phrase: "made 15 of 19 field goals (78.9%) with a long of 54 and 33 of 34 extra points"."""
    said = []
    if s.get("fga"):
        said.append(f"{s['fgm']} of {count(s['fga'], 'field goal')}" + (f" ({rate(s['fgm'], s['fga'])})" if s["fga"] >= SP_RATE_MIN else "")
                    + (f" with a long of {s['fgl']}" if s.get("fgl") else ""))
    if s.get("xpa"):
        said.append(f"{s['xpm']} of {count(s['xpa'], 'extra point')}")
    return "made " + " and ".join(said) if said else None


def sp_punting(s: dict) -> str | None:
    """Last season's punting in a phrase: "punted 52 times for 2,290 yards (44.0 a punt), 18 of them inside the 20"."""
    if not s.get("pn"):
        return None
    return (f"punted {count(s['pn'], 'time')} for {s['pyd']:,} yards" + (f" ({per(s['pyd'], s['pn'])} a punt)" if s["pn"] >= SP_RATE_MIN else "")
            + (f", {s['in20']} of them inside the 20" if s.get("in20") else ""))


def sp_summary(p: dict) -> str:
    one, _ = SP_POS[p["pos"]]
    size = ", ".join(x for x in (height(p.get("ht")), f"{int(p['wt'])} pounds" if p.get("wt") else None) if x)
    out = [f"{p['name']} is a {one} from {p['from']} ({LEVEL.get(p['lvl'], p['lvl'])}){', ' + size if size else ''}.", def_status(p)]
    s = sp_last(p)
    did = [x for x in ((sp_kicking(s), sp_punting(s)) if s else ()) if x]
    if did:
        out.append(f"In {s['season']} he " + " and ".join(did) + f" for {s['team']}.")
    else:
        out.append(f"He has no kicking or punting statistics on record for {p['window'] - 1}.")
    return " ".join(out)


def sp_takeaway(p: dict, head: dict) -> str:
    """By template from his own record: last season's rate beside the same rate over every FBS team, on
    how many kicks, and where he stands. The comparison is of the rates as printed, so two that print alike are called
    the same; under SP_RATE_MIN kicks there is no rate, only the count. Every number is in the page's tables or its note."""
    season, n, s = p["window"] - 1, head["numbers"], sp_last(p)
    parts = []
    lvl = f" at the {LEVEL[s['lvl']]} level" if s and s.get("lvl") in ("G5", "FCS") else ""

    def beside(mine: str, theirs: str, more: bool) -> str:
        return "the same as" if mine == theirs else "above" if more else "below"
    if s and s.get("fga") and (p["pos"] == "K" or not s.get("pn")):
        mine, theirs = rate(s["fgm"], s["fga"]), rate(n["fgm"], n["fga"])
        if s["fga"] < SP_RATE_MIN:
            parts.append(f"He made {s['fgm']} of {count(s['fga'], 'field goal')} in {season}{lvl}, too few for a rate to say anything")
        else:
            parts.append(f"He made {mine} of his field goals in {season}{lvl}, {beside(mine, theirs, s['fgm'] * n['fga'] > n['fgm'] * s['fga'])} the "
                         f"{theirs} that FBS teams made")
            parts.append(f"that was {count(s['fga'], 'attempt')}, so one kick is {100 / s['fga']:.1f} points of his rate")
    elif s and s.get("pn"):
        mine, theirs = per(s["pyd"], s["pn"]), per(n["pyd"], n["pn"])
        if s["pn"] < SP_RATE_MIN:
            parts.append(f"He punted {count(s['pn'], 'time')} in {season}{lvl}, too few for an average to say anything")
        else:
            parts.append(f"He averaged {mine} yards a punt in {season}{lvl}, {beside(mine, theirs, s['pyd'] * n['pn'] > n['pyd'] * s['pn'])} the "
                         f"{theirs} that FBS teams averaged, on {count(s['pn'], 'punt')}")
    elif s and s.get("xpa"):
        parts.append(f"He attempted no field goal in {season} and made {s['xpm']} of {count(s['xpa'], 'extra point')}")
    else:
        parts.append(f"He has no kicking or punting statistics on record for {season} to go by")
    if p.get("dest"):
        parts.append(f"he has committed to {p['dest']}")
    elif p.get("left") is not None:
        parts.append(f"he has {count(int(p['left']), 'season')} left" + ("" if p.get("left_by") else " by an estimate"))
    return sentences(parts)


def sp_titles(p: dict, dup: bool, current: bool = False) -> tuple[str, str]:
    one, _ = SP_POS[p["pos"]]
    who = f"{p['name']} ({p['from']})" if dup else p["name"]
    title = portal_title(who, p, current, "status")
    s = sp_last(p)
    stat = None
    if s and s.get("fga") and (p["pos"] == "K" or not s.get("pn")):
        stat = f"{s['fgm']} of {count(s['fga'], 'field goal')}" + (f" ({rate(s['fgm'], s['fga'])})" if s["fga"] >= SP_RATE_MIN else "") + f" in {s['season']}"
    elif s and s.get("pn"):
        stat = (f"{count(s['pn'], 'punt')} at {per(s['pyd'], s['pn'])} yards" if s["pn"] >= SP_RATE_MIN else count(s["pn"], "punt")) + f" in {s['season']}"
    lead = f"{p['name']}, {p['from']} {one}, in the transfer portal"
    short = f"{p['name']} ({one}) in the transfer portal"
    what = "field goals, extra points and punts" if p["pos"] == "K" else "punts, yards a punt and kicks"
    own = [f"{x}: {stat}. {tail}" for x in (lead, short) for tail in (
        "Kicking and punting by season, size, level of competition and seasons left.", "Kicking and punting by season, size, level and seasons left.",
        "Season-by-season kicking and punting, size and level.", "Season lines, size and level.")] if stat else []
    descs = [*own, f"{lead}: {what} by season, with his size, level of competition, seasons left and portal status.",
             f"{lead}: {what} by season, with size, level and portal status.",
             f"{short}: {what} by season, with his size, level of competition, seasons left and portal status.",
             f"{short}: his transfer portal status and season-by-season {what}, with size, level of competition and seasons left."]
    return title, next((x for x in descs if 120 <= len(x) <= 155), descs[-1][:155])


def sp_body(p: dict, head: dict, team_link) -> str:
    one, many = SP_POS[p["pos"]]
    n, season = head["numbers"], p["window"] - 1
    out = [f'<p class="kicker">{e(one.capitalize())} · Transfer portal, {e(window_label(head["opens"]))}</p>',
           f'<p class="page-summary">{e(sp_summary(p))}</p>',
           f'<p class="takeaway"><strong>Takeaway.</strong> {e(sp_takeaway(p, head))}</p>',
           '<p class="note"><a href="/cfb/players/">All portal players</a> · <a href="/cfb/tools/portal-board.html">Offense board</a> · <a href="/cfb/tools/portal-defense.html">Defense board</a> · '
           '<a href="/cfb/teams/">All FBS teams</a></p>']
    facts = [["From", team_link(p["from"]) + f' <span class="muted">{e(LEVEL.get(p["lvl"], p["lvl"]))}</span>'], ["Position", e(one.capitalize())]]
    if height(p.get("ht")) or p.get("wt"):
        facts.append(["Size", e(" / ".join(x for x in (height(p.get("ht")), f"{int(p['wt'])} lb" if p.get("wt") else None) if x))])
    if p.get("exp") is not None:
        facts.append(["Seasons of college football", str(int(p["exp"]))])
    if p.get("left") is not None:
        facts.append(["Seasons left (from a public report)" if p.get("left_by") else "Seasons left (estimate)", str(int(p["left"]))])
    if p.get("st") == "announced":
        facts.append(["Portal status", "Said he will transfer; not in the portal yet"])
        if p.get("ann"):
            facts.append(["Announced", e(long_day(p["ann"]))])
    elif p.get("entered"):
        facts.append(["Entered the portal", e(long_day(p["entered"]))])
    facts.append(["Destination", team_link(p["dest"]) if p.get("dest") else "Not committed"])
    out += ["<h2>At a glance</h2>", _table(["", ""], facts)]
    if p.get("left") is not None and not p.get("left_by"):
        out.append('<p class="note">Seasons left is an estimate from Division I\'s eligibility clock, so confirm it with his school.</p>')

    def lead(x: dict) -> list[str]:
        return [str(x["season"]), team_link(x["team"]), e(LEVEL.get(x["lvl"], x["lvl"])), "—" if x.get("g") is None else str(x["g"])]
    kicks = [x for x in p["seasons"] if x.get("fga") or x.get("xpa")]
    punts = [x for x in p["seasons"] if x.get("pn")]
    fcs = any(x["lvl"] == "FCS" for x in [*kicks, *punts])
    if kicks:
        rows = [[*lead(x), f"{x['fgm']} of {x['fga']}" if x.get("fga") else "—", rate(x["fgm"], x["fga"]) if x.get("fga") else "—", num(x.get("fgl")),
                 f"{x['xpm']} of {x['xpa']}" if x.get("xpa") else "—", num(x.get("pts"))] for x in kicks]
        out += ["<h2>Kicking by season</h2>",
                _table(["Season", "Team", "Level", "Team games", "Field goals", "Made", "Longest", "Extra points", "Points"], rows, left=3),
                f'<p class="note">In {n["season"]} FBS teams made {n["fgm"]:,} of {n["fga"]:,} field goals ({rate(n["fgm"], n["fga"])}) and '
                f'{n["xpm"]:,} of {n["xpa"]:,} extra points ({rate(n["xpm"], n["xpa"])}), over {count(n["kickers"], "player")} who attempted a field goal. '
                "The record has no distance for any kick but the longest made, so no rate here is adjusted for how far he was asked to kick. A season is "
                "a small number of kicks, and one of them moves a rate by several points.</p>"]
    if punts:
        rows = [[*lead(x), num(x["pn"]), num(x.get("pyd")), per(x["pyd"], x["pn"]), num(x.get("pl")), num(x.get("in20")), num(x.get("tb"))] for x in punts]
        out += ["<h2>Punting by season</h2>",
                _table(["Season", "Team", "Level", "Team games", "Punts", "Yards", "Yards a punt", "Longest", "Inside the 20", "Touchbacks"], rows, left=3),
                f'<p class="note">In {n["season"]} FBS teams averaged {per(n["pyd"], n["pn"])} yards a punt over {n["pn"]:,} punts by '
                f'{count(n["punters"], "player")}. Yards a punt is gross, because the record has no returns allowed and no hang time. '
                "A punter near midfield gives up yards to pin an offense deep, which lowers his average and shows up inside the 20.</p>"]
    if not kicks and not punts:
        out.append("<p>He has no kicking or punting statistics on record in the seasons shown.</p>")
    else:
        out.append('<p class="note">Season totals as the source has them. Team games is how many games his team played, because the record doesn\'t say '
                   "how many he did. It is blank for a team outside FBS, whose full schedule isn't on record here."
                   + (" The source does not say how many of an FCS team's games its line holds, so it may not be his whole season." if fcs else "")
                   + f" As of {e(long_day(head['as_of']))}.</p>")
    out.append('<p class="note"><strong>What this page is.</strong> A record of what he was credited with, not a grade. Nothing here is ranked, '
               "projected or adjusted for opponents, distance, weather or the snap and hold. "
               f"The FBS figures are every team's {many} together in {season}, for scale. The record has no kickoff statistics. "
               "Nothing here covers health, makeup, academics or money. "
               'Data provided by <a href="https://collegefootballdata.com">CollegeFootballData.com</a>.</p>')
    return "\n".join(out)


def sp_og(p: dict) -> dict:
    s = sp_last(p) or {}
    stats = []
    if s.get("fga") and (p["pos"] == "K" or not s.get("pn")):
        stats = [("Field goals", f"{s['fgm']}/{s['fga']}"), ("Made", rate(s["fgm"], s["fga"]))]
    elif s.get("pn"):
        stats = [("Punts", num(s["pn"])), ("Yards a punt", per(s["pyd"], s["pn"]))]
    return {"title": p["name"], "kicker": "College football · Transfer portal", "sub": f"{p['from']} · {SP_POS[p['pos']][0].capitalize()}", "stats": stats}


OL_POS = {"OT": ("offensive tackle", "offensive tackles"), "IOL": ("interior offensive lineman", "interior offensive linemen")}
OL_INDEX_MIN = 2          # roster seasons on record, with a listed height and weight, for a lineman's page to be indexed


def ol_load(data: Path) -> tuple[list[dict], dict]:
    """(offensive linemen, head) from the newest window that has a linemen's file."""
    portal = data / "portal"
    idx = portal / "index.json"
    if not idx.exists():
        return [], {}
    wins = {w["window"]: w for w in json.loads(idx.read_text(encoding="utf-8"))["windows"]}
    for t in sorted(wins, reverse=True):
        f = portal / f"linemen_{t}.json"
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            return [{**x, "window": t} for x in d["players"]], {"as_of": d["as_of"], "opens": wins[t].get("opens"), "window": t}
    return [], {}


def ol_size(p: dict) -> str:
    """His listed size in words: "6'5\", 310 pounds", or what there is of it."""
    return ", ".join(x for x in (height(p.get("ht")), f"{int(p['wt'])} pounds" if p.get("wt") else None) if x)


def ol_rosters(p: dict) -> str | None:
    """The rosters he has been on, in a phrase: "on Tulane's roster in 2025 and 2026", or with two schools "on a roster
    in 3 seasons on record, at Rice and Tulane"."""
    lines = p["seasons"]
    if not lines:
        return None
    teams = list(dict.fromkeys(x["team"] for x in lines))
    years = sorted({x["season"] for x in lines})
    if len(teams) == 1:
        when = str(years[0]) if len(years) == 1 else f"{years[0]} and {years[1]}" if len(years) == 2 else f"each season from {years[0]} to {years[-1]}" \
            if years == list(range(years[0], years[-1] + 1)) else f"{len(years)} seasons since {years[0]}"
        return f"on {teams[0]}'s roster in {when}"
    return f"on a roster in {count(len(years), 'season')} on record, at {' and '.join([', '.join(teams[:-1]), teams[-1]])}"


def ol_weights(p: dict) -> tuple[dict, dict] | None:
    """(his first roster line with a listed weight, his last), when they are from different seasons and differ."""
    w = [x for x in p["seasons"] if x.get("wt")]
    return (w[0], w[-1]) if len(w) >= 2 and w[0]["season"] != w[-1]["season"] and w[0]["wt"] != w[-1]["wt"] else None


def ol_summary(p: dict) -> str:
    one, _ = OL_POS[p["pos"]]
    size = ol_size(p)
    out = [f"{p['name']} is an {one} from {p['from']} ({LEVEL.get(p['lvl'], p['lvl'])}){', listed at ' + size if size else ''}.", def_status(p)]
    been = ol_rosters(p)
    if been:
        out.append(f"He has been {been}.")
    out.append("The record has no statistics for offensive linemen.")
    return " ".join(out)


def ol_takeaway(p: dict) -> str:
    """By template from his own record. There is nothing he did to report, so the first sentence says that; a second
    gives what the rosters do hold: his listed size or a change in his listed weight, and where he stands. Two sentences:
    as one list the facts ran on from the clause before them (Dec 9 2026)."""
    lead = "The record has no statistics for an offensive lineman, so this page cannot say how he played."
    parts = []
    size, moved = ol_size(p), ol_weights(p)
    if moved:
        a, b = moved
        parts.append(f"his listed weight went from {a['wt']} pounds in {a['season']} to {b['wt']} in {b['season']}")
    elif size:
        parts.append(f"he is listed at {size}")
    if p.get("dest"):
        parts.append(f"he has committed to {p['dest']}")
    elif p.get("left") is not None:
        parts.append(f"he has {count(int(p['left']), 'season')} left" + ("" if p.get("left_by") else " by an estimate"))
    if not parts:
        return lead
    said = listing(parts)
    return f"{lead} {said[0].upper()}{said[1:]}."


def ol_titles(p: dict, dup: bool, current: bool = False) -> tuple[str, str]:
    """Its own titles: the other pages' say "stats", and a lineman has none."""
    one, _ = OL_POS[p["pos"]]
    who = f"{p['name']} ({p['from']})" if dup else p["name"]
    w = p["window"]
    opts = ([f"{who} transfer portal: size and status", f"{who} transfer portal status", f"{who} transfer portal"] if current else
            [f"{who}, {p['from']} {p['pos']}: {w} transfer portal", f"{who}: {w} transfer portal", f"{who}: {w} portal", f"{who}, {w}"])
    title = next((x for x in opts if len(x) <= TITLE_BUDGET), who[:TITLE_BUDGET])
    size = ol_size(p).replace("'", " ft ").replace('"', " in")
    lead = f"{p['name']}, {p['from']} {one}, in the transfer portal"
    short = f"{p['name']} ({one}) in the transfer portal"
    own = [f"{x}: listed at {size}. {tail}" for x in (lead, short) for tail in (
        "His rosters by season, level of competition, seasons left and portal status.", "Rosters by season, level, seasons left and status.",
        "Rosters by season, level and status.")] if size else []
    descs = [*own, f"{lead}: his portal status, listed size, the rosters he has been on by season, level of competition and seasons left.",
             f"{lead}: portal status, listed size, rosters by season, level and seasons left.",
             f"{short}: his portal status, listed size, the rosters he has been on by season, level of competition and seasons left.",
             f"{short}: his transfer portal status, listed height and weight, the rosters he has been on, level of competition and seasons left."]
    return title, next((x for x in descs if 120 <= len(x) <= 155), descs[-1][:155])


def ol_body(p: dict, head: dict, team_link) -> str:
    one, _ = OL_POS[p["pos"]]
    out = [f'<p class="kicker">{e(one.capitalize())} · Transfer portal, {e(window_label(head["opens"]))}</p>',
           f'<p class="page-summary">{e(ol_summary(p))}</p>',
           f'<p class="takeaway"><strong>Takeaway.</strong> {e(ol_takeaway(p))}</p>',
           '<p class="note"><a href="/cfb/players/?side=o">All portal players</a> · <a href="/cfb/tools/portal-board.html">Offense board</a> · <a href="/cfb/tools/portal-defense.html">Defense board</a> · '
           '<a href="/cfb/teams/">All FBS teams</a></p>']
    facts = [["From", team_link(p["from"]) + f' <span class="muted">{e(LEVEL.get(p["lvl"], p["lvl"]))}</span>'], ["Position", e(one.capitalize())]]
    if height(p.get("ht")) or p.get("wt"):
        facts.append(["Listed size", e(" / ".join(x for x in (height(p.get("ht")), f"{int(p['wt'])} lb" if p.get("wt") else None) if x))])
    if p.get("exp") is not None:
        facts.append(["Seasons of college football", str(int(p["exp"]))])
    if p.get("left") is not None:
        facts.append(["Seasons left (from a public report)" if p.get("left_by") else "Seasons left (estimate)", str(int(p["left"]))])
    if p.get("st") == "announced":
        facts.append(["Portal status", "Said he will transfer; not in the portal yet"])
        if p.get("ann"):
            facts.append(["Announced", e(long_day(p["ann"]))])
    elif p.get("entered"):
        facts.append(["Entered the portal", e(long_day(p["entered"]))])
    facts.append(["Destination", team_link(p["dest"]) if p.get("dest") else "Not committed"])
    out += ["<h2>At a glance</h2>", _table(["", ""], facts)]
    if p.get("left") is not None and not p.get("left_by"):
        out.append('<p class="note">Seasons left is an estimate from Division I\'s eligibility clock, so confirm it with his school.</p>')
    if p["seasons"]:
        rows = [[str(x["season"]), team_link(x["team"]), e(LEVEL.get(x["lvl"], x["lvl"])), e(height(x.get("ht")) or "—"),
                 f"{x['wt']} lb" if x.get("wt") else "—"] for x in p["seasons"]]
        out += ["<h2>Rosters by season</h2>", _table(["Season", "Team", "Level", "Listed height", "Listed weight"], rows, left=3),
                '<p class="note">Each season he was on a roster in the record, with the size that roster listed. A listed weight is the school\'s '
                f"figure, not a measurement, and schools do not all update it. Being on a roster does not say he played. As of {e(long_day(head['as_of']))}.</p>"]
    else:
        out.append("<p>He is on no roster in the record for the seasons shown.</p>")
    out.append('<p class="note"><strong>What this page is.</strong> Who he is and where he has been, not a grade. The record has no statistics for '
               "offensive linemen: no snaps, starts, pressures allowed or run blocking, and not which spot on the line he played. So nothing here is "
               "ranked, projected or compared. Only his portal entry tells a tackle from a guard. "
               "Nothing here covers health, makeup, academics or money. "
               'Data provided by <a href="https://collegefootballdata.com">CollegeFootballData.com</a>.</p>')
    return "\n".join(out)


def ol_og(p: dict) -> dict:
    stats = [x for x in (("Height", height(p.get("ht"))), ("Weight", f"{int(p['wt'])} lb" if p.get("wt") else None)) if x[1]]
    return {"title": p["name"], "kicker": "College football · Transfer portal", "sub": f"{p['from']} · {OL_POS[p['pos']][0].capitalize()}", "stats": stats}


def ol_indexed(p: dict) -> bool:
    return len(p["seasons"]) >= OL_INDEX_MIN and bool(p.get("ht") and p.get("wt"))


# ---- players who left the board (GSC-1) ------------------------------------------------------------------------------
DEPARTED = "departed.json"
GONE_POS = {**POS, **DEF_POS, **SP_POS, **OL_POS}


def dep_load(data: Path) -> tuple[list[dict], dict, dict]:
    """(records, heads, excluded) from the archive of players who left the board: each player once, from his newest
    entry, with `kind` and `gone` (status, date, the last board's day) beside his record."""
    f = data / "portal" / DEPARTED
    if not f.exists():
        return [], {}, {}
    a = json.loads(f.read_text(encoding="utf-8"))
    newest = {x["id"]: x for x in a.get("players", [])}
    rows = [{**x["record"], "window": x["window"], "kind": x["kind"], "gone": {"status": x["status"], "date": x["date"], "as_of": x["as_of"]}}
            for x in newest.values()]
    return rows, a.get("heads", {}), a.get("excluded", {})


def indexed(kind: str, p: dict) -> bool:
    """The page's own rule for being indexed, by kind: a departed player's page is indexed exactly when it was."""
    if kind == "off":
        return bool(p.get("floor"))
    if kind == "def":
        return (p.get("tkl") or 0) >= DEF_INDEX_MIN
    if kind == "sp":
        return sp_work(sp_last(p) or {}) >= SP_INDEX_MIN
    return ol_indexed(p)


def gone_summary(p: dict) -> str:
    """By rule, from the archive: who he is and what the lists last said. Never why he left: the data doesn't say."""
    one = GONE_POS[p["pos"]][0]
    g = p["gone"]
    who = f"{p['name']}, {'an' if one[0] in 'aeiou' else 'a'} {one} from {p['from']} ({LEVEL.get(p['lvl'], p['lvl'])}),"
    if g["status"] == "withdrew":
        out = [f"{who} withdrew from the transfer portal on {long_day(g['date'])}."]
    else:
        out = [f"{who} is no longer listed {'as an announced transfer' if p.get('st') == 'announced' else 'in the transfer portal'}. "
               f"He was last listed on {long_day(g['date'])}."]
    if p.get("dest"):
        out.append(f"When last listed, he had committed to {p['dest']}.")
    return " ".join(out)


def gone_stat(p: dict) -> str | None:
    """Last season's production in a sentence, for the description; none for a lineman or a kicker."""
    if p["kind"] == "off":
        line = stat_line(p, last_season(p))
        return f"He had {line}." if line else None
    if p["kind"] == "def":
        s = def_last(p)
        if s and p.get("tkl") is not None:
            return f"He was credited with {dnum(s['tkl'])} {'tackle' if s['tkl'] == 1 else 'tackles'} in {s['season']}."
    return None


def gone_titles(p: dict, dup: bool) -> tuple[str, str]:
    """(title, description), within the budgets, from his status."""
    who = f"{p['name']} ({p['from']})" if dup else p["name"]
    g, pos = p["gone"], p["pos"]
    if g["status"] == "withdrew":
        opts = [f"{who} transfer: withdrew · {p['from']} {pos}", f"{who} transfer: withdrew from the portal", f"{who} withdrew from the transfer portal",
                f"{who} withdrew from the portal", f"{who}: withdrew"]
    elif p.get("dest"):
        opts = [f"{who} transfer: committed to {p['dest']}", f"{who} transfer: {p['dest']}", f"{who} transfer status"]
    else:
        opts = [f"{who} transfer status · {p['from']} {pos}", f"{who} transfer status: {p['from']} {pos}", f"{who} transfer portal status",
                f"{who} transfer status"]
    title = next((x for x in opts if len(x) <= TITLE_BUDGET), who[:TITLE_BUDGET])
    stat = gone_stat(p)
    day = long_day(g["date"])
    said = (f"withdrew from the transfer portal on {day}." if g["status"] == "withdrew" else
            f"is no longer listed in the transfer portal (last listed {day})." if not p.get("dest") else
            f"is no longer listed in the transfer portal; when last listed on {day} he had committed to {p['dest']}.")
    leads = [gone_summary(p), f"{p['name']} ({pos}, {p['from']}) {said}", f"{p['name']} ({pos}) {said}"]
    tails = [*([f" {stat} His record by season is here.", f" {stat}"] if stat else []), " His record by season, as it stood when he was last listed.",
             " His record by season is here.", ""]
    descs = [a + b for a in leads for b in tails]
    fits = [x for x in descs if len(x) <= 155]
    return title, next((x for x in descs if 120 <= len(x) <= 155), max(fits, key=len) if fits else descs[-1][:155])


def after_glance(page: str) -> str:
    """A kind's page body from its first section after "At a glance": the record, with the portal parts left above it."""
    _, sep, rest = page.partition("<h2>At a glance</h2>")
    if not sep:
        raise ValueError("a player page without its At a glance section")
    i = rest.find("<h2>")
    return rest[i:] if i >= 0 else rest.rstrip().rsplit("\n", 1)[-1]


def gone_body(p: dict, record_html: str, team_link) -> str:
    one = GONE_POS[p["pos"]][0]
    g = p["gone"]
    state = "Withdrew from the transfer portal" if g["status"] == "withdrew" else "No longer in the transfer portal"
    links = [team_link(p["from"]), *([team_link(p["dest"])] if p.get("dest") else []), '<a href="/cfb/players/">All portal players</a>']
    facts = [["From", team_link(p["from"]) + f' <span class="muted">{e(LEVEL.get(p["lvl"], p["lvl"]))}</span>'], ["Position", e(one.capitalize())]]
    if height(p.get("ht")) or p.get("wt"):
        facts.append(["Size", e(" / ".join(x for x in (height(p.get("ht")), f"{int(p['wt'])} lb" if p.get("wt") else None) if x))])
    if p.get("exp") is not None:
        facts.append(["Seasons of college football", str(int(p["exp"]))])
    facts.append(["Status", e(state if g["status"] == "withdrew" else "No longer listed")])
    facts.append(["Withdrew" if g["status"] == "withdrew" else "Last listed", e(long_day(g["date"]))])
    if p.get("st") == "announced" and p.get("ann"):
        facts.append(["Said he would transfer", e(long_day(p["ann"]))])
    elif p.get("entered"):
        facts.append(["Entered the portal", e(long_day(p["entered"]))])
    if p.get("dest"):
        facts.append(["Committed to, when last listed", team_link(p["dest"])])
    return "\n".join([f'<p class="kicker">{e(one.capitalize())} · {e(state)}</p>',
                      f'<p class="page-summary">{e(gone_summary(p))}</p>',
                      '<p class="note">' + " · ".join(links) + "</p>",
                      "<h2>At a glance</h2>", _table(["", ""], facts),
                      '<p class="note">The status is what the transfer portal lists last said. They don&#x27;t say why a player leaves them. '
                      "His record below is as his page showed it while he was listed.</p>",
                      after_glance(record_html)])


INDEX_POS = [*POS, "OT", "IOL", "EDGE", "DL", "LB", "CB", "S", "K", "P"]    # the index's position order: the offense and its line, the defense front to back, the kicking game
TEAM_SLOT = '<div id="team-portal"></div>'          # in site/cfb/teams/_team.qmd; player_pages.py fills it after render
TEAM_DEF_ORDER = ["EDGE", "DL", "LB", "CB", "S"]    # defenders on a team page: front to back, after the offense
TEAM_NAV_MOST = 10        # programs named on the portal's page for the most players moving; every program is in its menu


def team_sections(data: Path) -> dict[str, str]:
    """Team page slug -> its block for the newest portal window that has entrants: the quarterbacks, running backs,
    receivers, tight ends and (DEF-TEAM) defenders leaving the program and those committed to it, each linked to his
    page; since ST-PAGES its kickers and punters too, and since OL-PAGES its offensive linemen. A program on the board with neither says so and links its openings (GROWTH-2 follow-up); any other team with neither has no block. Written into the rendered team page, so it is as fresh as the board at
    every deploy. Defenders come from the defenders' file when it is for the same window; a team on that file's list of
    programs gets a link to its defensive openings there."""
    return {s: b["html"] for s, b in team_portal(data).items()}


def team_portal(data: Path) -> dict[str, dict]:
    """Team page slug -> {html, leaving, arriving}: the block team_sections gives, with the two counts beside it."""
    players, heads = load(data)
    idx = data / "portal" / "index.json"
    if not players or not idx.exists():
        return {}
    open_ = [w["window"] for w in json.loads(idx.read_text(encoding="utf-8"))["windows"] if w.get("players")]
    if not open_ or max(open_) not in heads:           # the newest window with entrants has no records yet: an older
        return {}                                      # window's players are not "in the portal" on a team's page
    t = max(open_)
    head = heads[t]
    reg = json.loads((data / "player_urls.json").read_text(encoding="utf-8")) if (data / "player_urls.json").exists() else {}
    slugs = {x["id"]: x["slug"] for x in json.loads((data / "teams.json").read_text(encoding="utf-8"))}
    pf = data / "portal" / f"programs_{t}.json"
    programs = {x["team"] for x in json.loads(pf.read_text(encoding="utf-8"))["programs"]} if pf.exists() else set()
    now = sorted((p for p in players if p["window"] == t), key=lambda p: (list(POS).index(p["pos"]), p["name"]))
    linemen, lhead = ol_load(data)                     # OL-PAGES: offensive linemen, after the rest of the offense
    line = lhead.get("window") == t
    if line:
        mine = {p["id"] for p in now}
        now += sorted((p for p in linemen if p["id"] not in mine), key=lambda p: (list(OL_POS).index(p["pos"]), p["name"]))
    defenders, dhead = def_load(data)
    def_programs, need = set(), False
    if dhead.get("window") == t:
        doc = json.loads((data / "portal" / f"defense_{t}.json").read_text(encoding="utf-8"))
        def_programs, need = {x["team"] for x in doc.get("programs") or []}, bool(doc.get("need"))
        mine = {p["id"] for p in now}                  # one who also has an offensive record is listed once, there
        now += sorted((p for p in defenders if p["id"] not in mine), key=lambda p: (TEAM_DEF_ORDER.index(p["pos"]), p["name"]))
    listed = dhead.get("window") == t
    specialists, shead = sp_load(data)                 # ST-PAGES: kickers and punters, after the defenders
    kicking = shead.get("window") == t
    if kicking:
        mine = {p["id"] for p in now}
        now += sorted((p for p in specialists if p["id"] not in mine), key=lambda p: (list(SP_POS).index(p["pos"]), p["name"]))

    def link(p: dict, other: str | None, word: str) -> str:
        where = ""
        if other:
            where = f', {word} {f"""<a href="/cfb/teams/{slugs[other]}/">{e(other)}</a>""" if other in slugs else e(other)}'
        return f'<li><a href="/{PREFIX}{(reg.get(p["id"]) or [path_for(p)])[-1]}/">{e(p["name"])}</a> <span class="muted">{e(p["pos"])}{where}</span></li>'

    out = {}
    for team, s in slugs.items():
        leaving = [p for p in now if p["from"] == team]
        arriving = [p for p in now if p.get("dest") == team]
        if not leaving and not arriving and team not in programs:
            continue
        parts = [f'<div class="explorer" id="team-portal"><h3>Transfer portal, {e(window_label(head["opens"]))}</h3>']
        if not leaving and not arriving:
            parts.append(f"<p>No {e(team)} player is listed as leaving, and none has committed to it, so far.</p>")
        # The two lists are also given on their own: the program's portal page shows them (site/build/cfb_programs.py).
        gone = (f'<p><strong>Leaving ({len(leaving)})</strong></p><ul class="team-index">' + "".join(link(p, p.get("dest"), "to") for p in leaving) + "</ul>"
                if leaving else "")
        came = (f'<p><strong>Committed here ({len(arriving)})</strong></p><ul class="team-index">' + "".join(link(p, p["from"], "from") for p in arriving) + "</ul>"
                if arriving else "")
        parts += [x for x in (gone, came) if x]
        # A program on the board has its own portal page (PORTAL-PROGRAM): offense and defense together. It comes first.
        board = (f' <a href="/cfb/portal/{s}/">{e(team)}\'s transfer portal page</a>: what opens at each position, its returning room and the entrants who fit.'
                 f' <a href="/cfb/tools/portal-board.html?prog={quote(team)}">{e(team)} on the portal board</a>: its openings and the entrants who fit it.'
                 if team in programs else ' <a href="/cfb/players/">Transfer portal</a>.')
        if team in def_programs:
            board += (f' <a href="{DEF_LIST}?prog={quote(team)}">{e(team)}\'s defensive openings</a>'
                      + (" and the portal defenders listed against them by rule." if need else "."))
        more = [x for x, on in (("offensive linemen", line), ("defenders", listed)) if on]
        who = ("Quarterbacks, running backs, receivers and tight ends"
               + ("".join(f", {x}" for x in more) + ", kickers and punters" if kicking and more else " and kickers and punters" if kicking
                  else "".join(f", {x}" for x in more[:-1]) + (f" and {more[-1]}" if more else "")) + " only")
        parts.append(f'<p class="caption">{who}, in the portal or announced, as of {e(long_day(head["as_of"]))}.'
                     f'{board}</p></div>')
        out[s] = {"html": "".join(parts), "leaving": len(leaving), "arriving": len(arriving), "leaving_html": gone, "arriving_html": came, "who": who,
                  "program": team in programs}
    return out


def team_title(name: str, season: int) -> str:
    """A team page's <title> once it carries a portal block, without the site's suffix: the team, the portal, then the
    season of the rating the page opens on. The first option that fits; every option keeps the team and the season."""
    opts = [f"{name} transfer portal and {season} power rating", f"{name} transfer portal, {season} power rating",
            f"{name} transfer portal, {season} rating", f"{name} portal, {season} rating", f"{name} {season}"]
    return next((x for x in opts if len(x) <= TITLE_BUDGET), f"{name[:TITLE_BUDGET - 5]} {season}")


def team_description(old: str, leaving: int, arriving: int) -> str:
    """The team page's description with the portal in it: its first sentence (record, rating and rank) kept, then the
    block's counts, then what else is on the page. The first that fits 120 to 155 characters; the old one otherwise."""
    lead = old.split(". ", 1)[0].rstrip(".") + "."
    moves = [x for x in (f"{leaving:,} {'player' if leaving == 1 else 'players'} leaving" if leaving else None,
                         f"{arriving:,} committed" if arriving else None) if x]
    portals = [f" Transfer portal: {', '.join(moves)}."] if moves else [" Transfer portal: its openings and the entrants who fit.",
                                                                       " Transfer portal: its openings and fits.", " Transfer portal openings."]
    for tail in (" Offense, defense, polls and every game by week.", " Offense, defense and every game by week.", " Every game by week.", ""):
        for portal in portals:
            x = lead + portal + tail
            if 120 <= len(x) <= 155:
                return x
    return old


def retitle(page: str, title: str, describe) -> str:
    """A rendered page with a new title and description wherever the old ones are: the <title> (the site's suffix
    kept), the description, and the social tags that repeat them. `describe` maps the old description to the new."""
    m = re.search(r"<title>(.*?)( – Sparvi)?</title>", page, re.S)
    d = re.search(r'<meta name="description" content="(.*?)">', page, re.S)
    if not m or not d:
        raise SystemExit("cfb_players.retitle: a team page without a title or a description")
    old_t, old_d = m.group(1), d.group(1)
    new_d = e(describe(html.unescape(old_d)))
    page = page.replace(m.group(0), f"<title>{e(title)}{m.group(2) or ''}</title>", 1)
    return page.replace(f'content="{old_t}"', f'content="{e(title)}"').replace(f'content="{old_d}"', f'content="{new_d}"')


def team_heads(data: Path) -> dict[str, tuple[str, int, int]]:
    """Team page slug -> (title, leaving, arriving) for a current team's page that carries a portal block and has no
    portal page of its own. A program on the board has one (PORTAL-PROGRAM, cfb_programs.py), and that page is the one
    about the program's portal: the team page keeps its ratings title, so the two do not answer the same search. A
    team that has left FBS keeps its own title too: its page opens on an old season."""
    blocks = team_portal(data)
    if not blocks:
        return {}
    seasons = set(json.loads((data / "meta.json").read_text(encoding="utf-8"))["seasons"])
    out = {}
    for t in json.loads((data / "teams.json").read_text(encoding="utf-8")):
        if t["slug"] in blocks and max(seasons) in t["seasons"] and not blocks[t["slug"]].get("program"):
            b = blocks[t["slug"]]
            out[t["slug"]] = (team_title(t["name"], max(seasons)), b["leaving"], b["arriving"])
    return out


def redirects(data: Path) -> dict[str, str]:
    """Every path a player's page used to have -> where it is now (both with PREFIX, no slashes at the ends). The
    registry only grows: a player whose name changed between two windows (a "Jr." the source dropped) keeps one page at
    his newest path, and an older window's board still links the old one. A player who left the board keeps his page
    from the archive (GSC-1). A registered player with neither has no page: his paths go where the archive's exclusion
    says, or to the index. First needed Dec 4 2026."""
    f = data / "player_urls.json"
    if not f.exists():
        return {}
    have = {p["id"] for p in load(data)[0]} | {p["id"] for p in def_load(data)[0]} | {p["id"] for p in sp_load(data)[0]} | {p["id"] for p in ol_load(data)[0]}
    gone, _, ex = dep_load(data)
    have |= {p["id"] for p in gone}
    out = {}
    for pid, paths in json.loads(f.read_text(encoding="utf-8")).items():
        for old in paths[:-1] if pid in have else paths:
            out[f"{PREFIX}{old}"] = f"{PREFIX}{paths[-1]}" if pid in have else (ex.get(pid) or {}).get("to") or PREFIX.rstrip("/")
    return out


STATUS = ("st", "dest", "entered", "ann", "from")        # what a change of is a change of the page a searcher would notice


def status_dates(data: Path, pages: list[tuple[str, int, str]]) -> dict[tuple[str, int, str], str]:
    """The day each (file kind, window, player id) page last changed in substance: the first day, going back without a
    break from today's file, on which the file's committed copy gave him the status it gives now (SITEMAP-DATES).

    Every board file is committed daily, so the last commit's date is today's for all of them and a sitemap that used it
    told a crawler nothing: on Dec 22 2026, 1,726 of 1,728 player pages carried that day's date, and five of ten newly
    announced players were not in Google's index. One committed copy a day is read (the day's last), back to the day
    each player's status changed. Outside a git checkout, or for a file with no history, the answer is empty and the
    caller keeps its own date."""
    out: dict[tuple[str, int, str], str] = {}
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=data, capture_output=True, text=True).stdout.strip()
        if not top:
            return out
        for kind, window in sorted({(k, w) for k, w, _ in pages}):
            f = data / "portal" / f"{kind}_{window}.json"
            rel = f.resolve().relative_to(Path(top).resolve()).as_posix()
            log = subprocess.run(["git", "log", "--format=%H %cs", "--", rel], cwd=top, capture_output=True, text=True).stdout.split("\n")
            days: dict[str, str] = {}
            for line in log:
                if line.strip():
                    h, d = line.split()
                    days.setdefault(d, h)               # newest first: a day's last commit
            sig = lambda x: tuple(x.get(k) for k in STATUS)      # noqa: E731
            now = {x["id"]: sig(x) for x in json.loads(f.read_text(encoding="utf-8"))["players"]}
            open_ = {i for k, w, i in pages if (k, w) == (kind, window) and i in now}
            for d in sorted(days, reverse=True):
                if not open_:
                    break
                r = subprocess.run(["git", "show", f"{days[d]}:{rel}"], cwd=top, capture_output=True)
                then = {x["id"]: sig(x) for x in json.loads(r.stdout.decode("utf-8"))["players"]} if r.returncode == 0 else {}
                same = {i for i in open_ if then.get(i) == now[i]}
                for i in same:
                    out[(kind, window, i)] = d
                open_ = same
    except (OSError, ValueError, KeyError):
        return {}
    return out


def build(data: Path) -> list[dict]:
    """Every player page as {path, title, h1, desc, body, ld, og, noindex}, plus the index (path 'cfb/players')."""
    players, heads = load(data)
    if not players:
        return []
    reg = json.loads((data / "player_urls.json").read_text(encoding="utf-8")) if (data / "player_urls.json").exists() else {}
    # Defenders (DEF-PAGES): a page each, from the defenders' file. One who also has an offensive record keeps that page.
    defenders, dhead = def_load(data)
    defenders = [p for p in defenders if p["id"] not in {x["id"] for x in players}]
    # Kickers and punters (ST-PAGES): a page each, from their own file. One with a page already keeps it.
    specialists, shead = sp_load(data)
    specialists = [p for p in specialists if p["id"] not in {x["id"] for x in [*players, *defenders]}]
    # Offensive linemen (OL-PAGES): a page each, from their own file. One with a page already keeps it.
    linemen, lhead = ol_load(data)
    linemen = [p for p in linemen if p["id"] not in {x["id"] for x in [*players, *defenders, *specialists]}]
    # Players who left the board (GSC-1): a page each from the archive, unless the board has him again.
    gone, gheads, _ = dep_load(data)
    gone = sorted((p for p in gone if p["id"] not in {x["id"] for x in [*players, *defenders, *specialists, *linemen]}), key=lambda p: p["id"])
    paths = {p["id"]: (reg.get(p["id"]) or [path_for(p)])[-1] for p in [*players, *defenders, *specialists, *linemen, *gone]}
    slugs = {t["id"]: t["slug"] for t in json.loads((data / "teams.json").read_text(encoding="utf-8"))}
    by_key = {(p["name"], p["from"]): p["id"] for p in players}
    names: dict[str, int] = {}
    for p in [*players, *defenders, *specialists, *linemen, *gone]:
        names[p["name"]] = names.get(p["name"], 0) + 1
    newest_window = max([*heads, *([dhead["window"]] if dhead else []), *([shead["window"]] if shead else []), *([lhead["window"]] if lhead else [])])      # the window a title without a year means

    def team_link(team: str | None) -> str:
        if not team:
            return "—"
        return f'<a href="/cfb/teams/{slugs[team]}/">{e(team)}</a>' if team in slugs else e(team)

    tp = team_portal(data)

    def program_href(team: str) -> str:
        return f"/cfb/portal/{slugs[team]}/"

    def portal_link(team: str | None) -> str:
        """In the list of portal players: a current program's name goes to its transfer portal page
        (`Sparvi.cfbProgramLink`; site/build/cfb_programs.py); any other school as everywhere else."""
        return f'<a href="{program_href(team)}">{e(team)}</a>' if team and slugs.get(team) in tp and tp[slugs[team]].get("program") else team_link(team)

    def player_link(x: dict) -> str:
        pid = by_key.get((x["name"], x["team"]))
        return f'<a href="/{PREFIX}{paths[pid]}/">{e(x["name"])}</a>' if pid else e(x["name"])

    def sim_path(x: dict) -> str | None:
        pid = by_key.get((x["name"], x["team"]))
        return paths[pid] if pid else None

    changed = status_dates(data, [(k, p["window"], p["id"]) for k, ps in (("players", players), ("defense", defenders),
                                                                         ("specialists", specialists), ("linemen", linemen)) for p in ps])

    def dated(kind: str, p: dict, page: dict) -> dict:
        """The page with the day his status last changed, as its sitemap date and in its structured data."""
        d = changed.get((kind, p["window"], p["id"]))
        if d:
            page["lastmod"] = page["ld"]["dateModified"] = d
        return page

    pages = []
    for p in players:
        head = heads[p["window"]]
        title, desc = titles(p, names[p["name"]] > 1, p["window"] == newest_window)
        u = f"{jsonld.BASE}{PREFIX}{paths[p['id']]}/"
        person = jsonld.profile_page(u, p["name"], [])
        person["mainEntity"]["affiliation"] = [{"@type": "SportsTeam", "name": p["from"], "sport": "American football"}]
        pages.append(dated("players", p, {"path": f"{PREFIX}{paths[p['id']]}", "title": title, "h1": p["name"], "desc": desc, "noindex": not p.get("floor"),
                      "body": body(p, head, team_link, player_link, paths[p["id"]]) + "\n" + data_block(p, head, sim_path), "og": og(p),
                      "ld": person}))
    for p in defenders:
        title, desc = def_titles(p, names[p["name"]] > 1, p["window"] == newest_window)
        u = f"{jsonld.BASE}{PREFIX}{paths[p['id']]}/"
        person = jsonld.profile_page(u, p["name"], [])
        person["mainEntity"]["affiliation"] = [{"@type": "SportsTeam", "name": p["from"], "sport": "American football"}]
        pages.append(dated("defense", p, {"path": f"{PREFIX}{paths[p['id']]}", "title": title, "h1": p["name"], "desc": desc,
                      "noindex": not (p.get("tkl") or 0) >= DEF_INDEX_MIN, "body": def_body(p, dhead, team_link, paths.get), "og": def_og(p),
                      "ld": person}))
    for p in specialists:
        title, desc = sp_titles(p, names[p["name"]] > 1, p["window"] == newest_window)
        person = jsonld.profile_page(f"{jsonld.BASE}{PREFIX}{paths[p['id']]}/", p["name"], [])
        person["mainEntity"]["affiliation"] = [{"@type": "SportsTeam", "name": p["from"], "sport": "American football"}]
        pages.append(dated("specialists", p, {"path": f"{PREFIX}{paths[p['id']]}", "title": title, "h1": p["name"], "desc": desc,
                      "noindex": not sp_work(sp_last(p) or {}) >= SP_INDEX_MIN, "body": sp_body(p, shead, team_link), "og": sp_og(p), "ld": person}))
    for p in linemen:
        title, desc = ol_titles(p, names[p["name"]] > 1, p["window"] == newest_window)
        person = jsonld.profile_page(f"{jsonld.BASE}{PREFIX}{paths[p['id']]}/", p["name"], [])
        person["mainEntity"]["affiliation"] = [{"@type": "SportsTeam", "name": p["from"], "sport": "American football"}]
        pages.append(dated("linemen", p, {"path": f"{PREFIX}{paths[p['id']]}", "title": title, "h1": p["name"], "desc": desc,
                      "noindex": not ol_indexed(p), "body": ol_body(p, lhead, team_link), "og": ol_og(p), "ld": person}))
    for p in gone:
        head = {**gheads[f"{p['kind']}:{p['window']}"], "as_of": p["gone"]["as_of"]}
        record = {"off": lambda: body(p, head, team_link, player_link), "def": lambda: def_body(p, head, team_link, paths.get),
                  "sp": lambda: sp_body(p, head, team_link), "ol": lambda: ol_body(p, head, team_link)}[p["kind"]]()
        title, desc = gone_titles(p, names[p["name"]] > 1)
        person = jsonld.profile_page(f"{jsonld.BASE}{PREFIX}{paths[p['id']]}/", p["name"], [], modified=p["gone"]["date"])
        person["mainEntity"]["affiliation"] = [{"@type": "SportsTeam", "name": p["from"], "sport": "American football"}]
        og_ = {"off": og, "def": def_og, "sp": sp_og, "ol": ol_og}[p["kind"]](p)
        pages.append({"path": f"{PREFIX}{paths[p['id']]}", "title": title, "h1": p["name"], "desc": desc, "noindex": not indexed(p["kind"], p),
                      "body": gone_body(p, record, team_link), "og": {**og_, "kicker": "College football · Transfer status"}, "ld": person,
                      "lastmod": p["gone"]["date"]})
    # The index (GROWTH-2): one table, in order of school, then position, then name, which a click on a heading re-sorts
    # (site/assets/js/sort-table.js; without the script it is the same table in its first order).
    opens = ({t: h["opens"] for t, h in heads.items()} | ({dhead["window"]: dhead["opens"]} if dhead else {})
             | ({shead["window"]: shead["opens"]} if shead else {}) | ({lhead["window"]: lhead["opens"]} if lhead else {}))
    listed = sorted([*players, *defenders, *specialists, *linemen], key=lambda p: (p["from"], INDEX_POS.index(p["pos"]), p["name"], p["id"]))
    side = {**dict.fromkeys(POS, "o"), **dict.fromkeys(OL_POS, "o"), **dict.fromkeys(DEF_POS, "d"), **dict.fromkeys(SP_POS, "k")}
    def index_rows(some: list[dict]) -> str:
        # a lineman is on the offense's side of the list and has no comparison: data-cmp="0", and the script gives him no tick
        return "".join(
            f'<tr data-side="{side[p["pos"]]}"{' data-cmp="0"' if p["pos"] in OL_POS else ""} data-cur="{int(p["window"] == newest_window)}" data-path="{e(paths[p["id"]])}">'
            f'<td data-s="{e(p["from"])}"><a href="/{PREFIX}{paths[p["id"]]}/">{e(p["name"])}</a></td>'     # data-s: his school, drawn under his name on a narrow screen
            f'<td data-k="{INDEX_POS.index(p["pos"]):02d}">{e(p["pos"])}</td><td>{portal_link(p["from"])}</td>'
            f'<td>{e(LEVEL.get(p["lvl"], p["lvl"]))}</td><td data-k="{p["window"]}">{e(window_label(opens[p["window"]]))}</td>'
            f'<td>{portal_link(p["dest"]) if p.get("dest") else "—"}</td></tr>' for p in some)

    # PORTAL-INDEX-PHONE (Dec 31 2026): the list (`paged`) draws its first INDEX_STEP rows and the script adds the rest on
    # request. Every row is in the page, so every player's page is still a static link; the ones after the first are not
    # laid out until asked for. A phone-speed processor took 9 seconds to load 3,079 drawn rows and 5 to sort them. The
    # small script before the table hides the later rows before they are drawn, and shows them all again if the list's
    # script never runs.
    def index_table(some: list[dict], earlier: bool = False, paged: bool = False) -> str:
        first = ('<script>document.documentElement.classList.add("pf-js");addEventListener("load",function(){var t=document.getElementById("players");'
                 'if(t&&!t.classList.contains("ready"))document.documentElement.classList.remove("pf-js");});</script>' if paged else "")
        return (first + f'<div class="s-table-wrap"><table class="s-table static lefts sortable{" paged" if paged else ""}" id="players"'
                + (f' data-earlier="/{PREFIX}{EARLIER}/"' if earlier else "") + "><thead><tr>"
                + "".join(f'<th{' class="sorted asc" aria-sort="ascending"' if h == "School" else ""} scope="col">{h}</th>'
                          for h in ("Player", "Position", "School", "Level", "Window", "Committed to"))
                + f'</tr></thead><tbody>{index_rows(some)}</tbody></table></div><script defer src="/assets/js/sort-table.js"></script>')
    # The index holds the newest window's rows only (PORTAL-INDEX-WEIGHT, Dec 30 2026). With every window in it the page
    # was 1.2 MB and 65,000 nodes, a quarter of them rows the page hid, and took about three seconds of a laptop's main
    # thread to load. Earlier windows have a page of their own, linked from here (so every player's page is still one
    # static link away); the script fetches that page's rows when "Every window" is chosen.
    now = [p for p in listed if p["window"] == newest_window]
    before = [p for p in listed if p["window"] != newest_window]
    # The two boards, named for their side, are the page's main ways on (Matt, Dec 9 2026): large cards under the title,
    # then a program's portal page one choice away. The list of players comes after them.
    ways = ('<div class="cards portal-ways">'
            '<a class="card-link" href="/cfb/tools/portal-board.html"><span class="kicker">In detail</span><h2>Offense board</h2>'
            "<p>Quarterbacks, running backs, receivers and tight ends, player by player: adjusted production, percentile profile, market tier, "
            "similar players and projected yards. Choose a program to see its offense, its open roles and the entrants who fit them.</p></a>"
            + (f'<a class="card-link" href="{DEF_LIST}"><span class="kicker">In detail</span><h2>Defense board</h2>'
               "<p>Edge rushers, linemen, linebackers and defensive backs, player by player: tackles, sacks and passes defended, with an "
               "experimental percentile profile. Choose a program to see its defensive openings and the defenders listed against them.</p></a>"
               if defenders else "") + "</div>")
    names = {v: k for k, v in slugs.items()}
    if tp:
        def moving(b: dict) -> str:
            said = [x for x in (f"{b['leaving']} leaving" if b["leaving"] else None, f"{b['arriving']} committed" if b["arriving"] else None) if x]
            return ", ".join(said) or "nobody listed yet"
        teams = sorted((sl for sl in tp if tp[sl].get("program")), key=lambda sl: names[sl])      # a program has a portal page
        most = sorted(teams, key=lambda sl: (-(tp[sl]["leaving"] + tp[sl]["arriving"]), names[sl]))[:TEAM_NAV_MOST]
        ways += ('<div class="explorer portal-teams"><h2>By program</h2>'
                 "<p>Every program has a transfer portal page: who is leaving it, who has committed to it, what opens at each position on "
                 'offense and defense, its returning room and the entrants who fit. <a href="/cfb/portal/">The list of programs</a>.</p>'
                 '<div class="controls"><label>Program <select id="pf-team"><option value="">Choose a program</option>'
                 + "".join(f'<option value="{program_href(names[sl])}">{e(names[sl])}: {moving(tp[sl])}</option>' for sl in teams)
                 + "</select></label></div>"
                 "<p>Most movement so far: "
                 + ", ".join(f'<a href="{program_href(names[sl])}">{e(names[sl])}</a> ({tp[sl]["leaving"] + tp[sl]["arriving"]})' for sl in most
                             if tp[sl]["leaving"] + tp[sl]["arriving"])
                 + '. <a href="/cfb/teams/">All FBS teams</a>.</p></div>')
    else:
        ways += '<p>Team pages: <a href="/cfb/teams/">all FBS teams</a>.</p>'
    blocks = ('<div class="controls" id="pf"></div><p class="pager" id="cmp" aria-live="polite"></p>'
              '<p class="note">Sorted by school. Select a column heading to sort by it; select it again to reverse.</p>'
              + index_table(now, earlier=bool(before), paged=True) + '<script defer src="/assets/js/portal-index.js"></script>')
    newest = heads[max(heads)]
    n_side = {k: sum(1 for p in now if side[p["pos"]] == k and p["pos"] not in OL_POS) for k in "odk"}
    n_line = sum(1 for p in now if p["pos"] in OL_POS)
    said = [x for x in (f"{n_side['o']:,} quarterbacks, running backs, receivers and tight ends" if n_side["o"] else None,
                        count(n_line, "offensive lineman", "offensive linemen") if n_line else None,
                        count(n_side["d"], "defender") if n_side["d"] else None,
                        count(n_side["k"], "kicker or punter", "kickers and punters") if n_side["k"] else None) if x]
    older = len(listed) - len(now)
    lead = (f"<p>Every player in the transfer portal with a page here, as of {e(long_day(newest['as_of']))}: {listing(said)} in the "
            f"{e(window_label(opens[newest_window]))}"
            + (f', and <a href="/{PREFIX}{EARLIER}/">{older:,} from earlier windows</a>' if older else "")
            + ". The two boards go into detail on the players; the list below is every one of them at a glance.</p>"
            # PORTAL-INDEX-PHONE: the list is three screens down a phone; the way to it is under the title. The script puts a search box here.
            '<div class="controls portal-jump" id="pf-jump"><a class="btn" href="#pf">Jump to the list of players</a></div>')
    every = ('<p><a href="/cfb/portal/latest/">The portal day by day</a>: who entered, who said he will transfer and who left the lists '
             "in the last two weeks.</p>"
             '<h2 id="every-player">Every player</h2>'
             "<p>Filter the list by side of the ball, position or school, open any player's page, or tick two or three players to set them side "
             "by side. A page has the player's seasons; on offense it also has his percentile profile, similar players and the programs he fits best.</p>")
    if gone:
        left = sorted(gone, key=lambda p: (p["from"], p["name"], p["id"]))
        blocks += ('<h2 id="no-longer-listed">No longer in the portal</h2>'
                   "<p>Players who had a page here and are no longer on the transfer portal's lists. Each keeps his page, with his record.</p>"
                   + _table(["Player", "Position", "School", "Status"],
                            [[f'<a href="/{PREFIX}{paths[p["id"]]}/">{e(p["name"])}</a>', e(p["pos"]), team_link(p["from"]),
                              e(f"Withdrew {long_day(p['gone']['date'])}" if p["gone"]["status"] == "withdrew" else f"Last listed {long_day(p['gone']['date'])}")]
                             for p in left], left=4))
    if before:
        by_window = sorted({p["window"] for p in before}, reverse=True)
        per = [f"{sum(1 for p in before if p['window'] == w):,} in the {e(window_label(opens[w]))}" for w in by_window]
        pages.append({"path": f"{PREFIX}{EARLIER}", "title": "Transfer portal players from earlier windows", "h1": "Earlier transfer portal windows",
                      "desc": ("College football players who entered the transfer portal in earlier windows: position, school, level, window and "
                               "where each one committed."),
                      "og": {"title": "Earlier transfer portal windows", "kicker": "College football",
                             "sub": f"{len(before):,} players from windows before the {window_label(opens[newest_window])}."},
                      "noindex": False,
                      "body": (f"<p>Players with a page here who entered the transfer portal before the {e(window_label(opens[newest_window]))}: "
                               f"{listing(per)}. Each row is a player as his window closed: the school he left, the level it plays at, and the "
                               "program he committed to where one is on record. A player's name opens his page, with his seasons and, on offense, "
                               "the profile and the projection that were published for him.</p>"
                               f'<p>The players in the portal now are on <a href="/{PREFIX}">the transfer portal list</a>, where they can be '
                               'filtered and compared; the <a href="/cfb/tools/portal-board.html">offense board</a> and '
                               + (f'the <a href="{DEF_LIST}">defense board</a> ' if defenders else "")
                               + 'go into detail, and <a href="/cfb/portal/">each program has a portal page</a>.</p>'
                               '<p class="note">Sorted by school. Select a column heading to sort by it; select it again to reverse.</p>'
                               + index_table(before))})
    pages.append({"path": PREFIX.rstrip("/"), "title": "College football transfer portal players", "h1": "Transfer portal",
                  "desc": ("Every quarterback, running back, receiver, tight end, defender, kicker and punter in the transfer portal, sortable by "
                           "position or school, each with a page." if specialists else
                           "Every quarterback, running back, receiver, tight end and defender in the transfer portal: filter by position or school, "
                           "compare two or three."),
                  "og": {"title": "Transfer portal players", "kicker": "College football",
                         "sub": f"{len(players):,} quarterbacks, running backs, receivers and tight ends, by program."},
                  "noindex": False,
                  "body": lead + ways + every + blocks})
    return pages
