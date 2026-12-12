"""The transfer portal by day (GSC-3, PLAN-search-console-dec-2026): /cfb/portal/latest/, the last DAYS days of the
newest window, day by day: who entered the portal, who said he will transfer, and who left the lists.

It gives crawlers and readers a fresh, linked path to new player pages. No new data: every row is a record the board's
files already hold, by its own dates (`entered` from the source's portal entries, `ann` from the announced-transfer
wire) and the departed players' archive (cfb/portal/departed.py: withdrew, or no longer listed and when last listed).
A commitment has no date in the source, so commitments are counted, never placed on a day.

Linked from the players index (/cfb/players/), the portal's one way in (PORTAL-HOME), and links back to it.

    build(data) -> [{path, title, h1, desc, body, og, noindex}]      # written by player_pages.py, as program pages are
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

import cfb_players as cp

PATH = "cfb/portal/latest"
DAYS = 14
SIDE = {**dict.fromkeys(cp.POS, "offense"), **dict.fromkeys(cp.OL_POS, "offense"), **dict.fromkeys(cp.DEF_POS, "defense"),
        **dict.fromkeys(cp.SP_POS, "special teams")}
e = cp.e


def records(data: Path) -> tuple[list[dict], int | None, str | None]:
    """(every player of the newest window with a page, with his page's path; the window; the board's day)."""
    players, heads = cp.load(data)
    if not heads:
        return [], None, None
    t = max(heads)
    reg_f = data / "player_urls.json"
    reg = json.loads(reg_f.read_text(encoding="utf-8")) if reg_f.exists() else {}
    seen, out = set(), []
    gone, _, _ = cp.dep_load(data)
    for p in [*players, *cp.def_load(data)[0], *cp.sp_load(data)[0], *cp.ol_load(data)[0], *gone]:
        if p["window"] != t or p["id"] in seen:
            continue
        seen.add(p["id"])
        out.append({**p, "path": (reg.get(p["id"]) or [cp.path_for(p)])[-1]})
    return out, t, heads[t]["as_of"]


def events(rows: list[dict], as_of: str) -> dict[str, list[tuple[str, dict]]]:
    """{day: [(what, player)]} for the DAYS days ending on the board's day, newest day first. A player is on the day he
    entered (or, if he has only said he will, the day he said it), and again on the day he left the lists."""
    end = datetime.date.fromisoformat(as_of)
    days = [(end - datetime.timedelta(days=i)).isoformat() for i in range(DAYS)]
    out: dict[str, list] = {d: [] for d in days}
    for p in rows:
        d, what = (p.get("ann"), "announced") if p.get("st") == "announced" else (p.get("entered"), "entered")
        if d in out:
            out[d].append((what, p))
        if "gone" in p and p["gone"]["date"] in out:
            out[p["gone"]["date"]].append(("withdrew" if p["gone"]["status"] == "withdrew" else "left", p))
    order = {"entered": 0, "announced": 1, "withdrew": 2, "left": 3}
    for d in out:
        out[d].sort(key=lambda x: (order[x[0]], x[1]["from"], x[1]["name"], x[1]["id"]))
    return out


def day_line(d: str, ev: list[tuple[str, dict]]) -> str:
    """One sentence for a day, by rule, from its rows."""
    n = {k: sum(1 for w, _ in ev if w == k) for k in ("entered", "announced", "withdrew", "left")}
    if not ev:
        return f"Nobody entered the portal or left its lists on {cp.long_day(d)}."
    parts = []
    if n["entered"]:
        sides = [(s, sum(1 for w, p in ev if w == "entered" and SIDE.get(p["pos"]) == s)) for s in ("offense", "defense", "special teams")]
        parts.append(f"{cp.count(n['entered'], 'player')} entered the portal ("
                     + ", ".join(f"{k:,} on {s}" for s, k in sides if k) + ")")
    if n["announced"]:
        parts.append(f"{cp.count(n['announced'], 'player')} said {'he' if n['announced'] == 1 else 'they'} will transfer")
    if n["withdrew"]:
        parts.append(f"{cp.count(n['withdrew'], 'player')} withdrew")
    if n["left"]:
        parts.append(f"{cp.count(n['left'], 'player')} {'is' if n['left'] == 1 else 'are'} no longer listed")
    return f"On {cp.long_day(d)}, " + cp.listing(parts) + "."


WHAT = {"entered": "Entered", "announced": "Said he will transfer", "withdrew": "Withdrew", "left": "No longer listed"}


def build(data: Path) -> list[dict]:
    rows, t, as_of = records(data)
    if not rows:
        return []
    slugs = {x["id"]: x["slug"] for x in json.loads((data / "teams.json").read_text(encoding="utf-8"))}

    def team_link(team: str | None) -> str:
        if not team:
            return "—"
        return f'<a href="/cfb/teams/{slugs[team]}/">{e(team)}</a>' if team in slugs else e(team)

    ev = events(rows, as_of)
    days = list(ev)
    total = sum(len(v) for v in ev.values())
    entered = sum(1 for v in ev.values() for w, _ in v if w == "entered")
    committed = sum(1 for p in rows if p.get("dest") and "gone" not in p)
    newest = next((d for d in days if ev[d]), days[0])
    lead = day_line(newest, ev[newest])
    out = [f'<p class="kicker">College football · Transfer portal, {e(cp.window_label(cp.load(data)[1][t]["opens"]))}</p>',
           f'<p class="page-summary">{e(lead)} In the {DAYS} days to {e(cp.long_day(as_of))}, {entered:,} players entered the portal. '
           f"{cp.count(committed, 'player')} in the window {'has' if committed == 1 else 'have'} committed somewhere; the source gives no date "
           "for a commitment, so commitments are not placed on a day here.</p>",
           '<p class="note"><a href="/cfb/players/">All portal players</a> · <a href="/cfb/portal/">Every program\'s portal page</a> · '
           '<a href="/cfb/tools/portal-board.html">Offense board</a> · <a href="/cfb/tools/portal-defense.html">Defense board</a></p>']
    for d in days:
        out.append(f'<h2 id="d{d}">{e(cp.long_day(d))}</h2>')
        out.append(f"<p>{e(day_line(d, ev[d]))}</p>")
        if ev[d]:
            out.append(cp._table(["Player", "Position", "School", ""], [
                [f'<a href="/{cp.PREFIX}{p["path"]}/">{e(p["name"])}</a>', e(p["pos"]), team_link(p["from"]), e(WHAT[w])] for w, p in ev[d]], left=4))
    out.append('<p class="note">Dates are the source\'s: the day a player\'s portal entry is dated, or the day the transfer wire reported '
               "that he said he will transfer; a player who leaves the lists is on the day he withdrew where that is known, and otherwise on "
               'the last day he was listed. Data provided by <a href="https://collegefootballdata.com">CollegeFootballData.com</a>.</p>')
    title = "College football transfer portal: latest entries"
    descs = [f"Who entered the college football transfer portal each day: {entered:,} players in the {DAYS} days to {cp.long_day(as_of)}, "
             "each linked to his page, newest first.",
             f"Who entered the college football transfer portal, day by day: {entered:,} players in the last {DAYS} days, each with his page.",
             f"The college football transfer portal day by day: {entered:,} entries in the last {DAYS} days, each linked to the player's page, newest first."]
    desc = next((x for x in descs if 120 <= len(x) <= 155), min(descs, key=len)[:155])
    return [{"path": PATH, "title": title, "h1": "Transfer portal, day by day", "desc": desc, "body": "\n".join(out), "noindex": False,
             "og": {"title": "Transfer portal, day by day", "kicker": "College football", "sub": f"{entered:,} entries in the last {DAYS} days"},
             "n": total}]
