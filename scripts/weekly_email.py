"""The weekly ratings email (REV-6): written from the committed site data, saved in Kit as a draft.

    python scripts/weekly_email.py            # print the email's HTML (no network)
    python scripts/weekly_email.py --check    # ask Kit who the key belongs to: the plan and whether sending is set up
    python scripts/weekly_email.py --draft    # save the email in Kit as a draft, unless this week's is already there

It never sends. A draft is read and sent by hand in Kit (every page and email is reviewed before it goes out).

What it says comes only from `site/data/<sport>/`: the numbers the ratings pages show, nothing typed by hand.
  - NFL: net opponent-adjusted EPA per play with garbage time removed, the Team efficiency tool's default view.
  - College football: the power rating and its rank, the Power ratings tool's default view.
Each sport gives its top ten and the teams that moved most since the week before. A sport is left out when its latest
week was already in an earlier email (each broadcast's description lists the weeks it covered), so an email goes out
only when a rating page has a new week. Baseball is never in it.

Every link carries `utm_source=newsletter&utm_medium=email`, so a visit from the email is counted as one.
The key is read from KIT_API_KEY and never printed. The repository's logs are public: `--check` prints the plan and
yes/no answers, never an address.

Standard library only.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "site" / "data"
SITE = "https://sparvi.io"
API = "https://api.kit.com/v4"
TOP, MOVERS = 10, 3
TEAL = "#0f5257"


# ---------------------------------------------------------------- the numbers

def _load(data: Path, sport: str, name: str):
    return json.loads((data / sport / name).read_text(encoding="utf-8"))


def _at(series: dict, key: str, i: int):
    v = series.get(key) or []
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
        rows.append({"name": team["name"], "path": f"/nfl/teams/{team['slug']}/", "value": net[0],
                     "change": None if net[1] is None else net[0] - net[1], "played": _at(s, "games", -1) != _at(s, "games", -2)})
    rows.sort(key=lambda r: -r["value"])
    for i, r in enumerate(rows, 1):
        r["rank"] = i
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
    return {"sport": "cfb", "title": "College football", "season": meta["season"], "week": wk["weeks"][-1], "rows": rows,
            "measure": "Power rating", "digits": 1, "page": "/cfb/tools/team-ratings.html",
            "note": "The power rating is points better than an average FBS team on a neutral field."}


SPORTS = {"nfl": nfl, "cfb": cfb}


def tag(section: dict) -> str:
    """How a broadcast's description records a sport's week: the mark that keeps a week from being sent twice."""
    return f"{section['sport']}-{section['season']}-w{section['week']:02d}"


def sections(data: Path = DATA, already: str = "") -> list[dict]:
    out = []
    for build in SPORTS.values():
        try:
            s = build(data)
        except FileNotFoundError:
            s = None
        if s and s["rows"] and tag(s) not in already:
            out.append(s)
    return out


def movers(section: dict) -> tuple[list[dict], list[dict]]:
    """The teams that played and moved most, up and down. A change that rounds to zero is not a move."""
    half = 0.5 * 10 ** -section["digits"]
    moved = [r for r in section["rows"] if r["played"] and r["change"] is not None and abs(r["change"]) >= half]
    up = sorted((r for r in moved if r["change"] > 0), key=lambda r: -r["change"])[:MOVERS]
    down = sorted((r for r in moved if r["change"] < 0), key=lambda r: r["change"])[:MOVERS]
    return up, down


# ---------------------------------------------------------------- the email

def link(path: str, campaign: str) -> str:
    return f"{SITE}{path}?utm_source=newsletter&utm_medium=email&utm_campaign={campaign}"


def signed(v: float, digits: int) -> str:
    s = f"{abs(v):.{digits}f}"
    return ("−" if v < 0 and float(s) != 0 else "+" if float(s) != 0 else "") + s


def campaign(parts: list[dict]) -> str:
    return "weekly-" + "-".join(tag(s) for s in parts)


def subject(parts: list[dict]) -> str:
    return "Sparvi ratings: " + ", ".join(f"{s['title'] if i == 0 else s['title'].lower()} week {s['week']}" if s["sport"] != "nfl"
                                           else f"NFL week {s['week']}" for i, s in enumerate(parts))


def preview(parts: list[dict]) -> str:
    return " ".join(f"Top of {'the NFL' if s['sport'] == 'nfl' else s['title'].lower()}: {s['rows'][0]['name']}." for s in parts)


def render(parts: list[dict]) -> str:
    e, camp = html.escape, campaign(parts)
    cell = 'style="padding:4px 10px 4px 0;border-bottom:1px solid #e6e4de;"'
    num = 'style="padding:4px 0 4px 10px;border-bottom:1px solid #e6e4de;text-align:right;white-space:nowrap;"'
    out = ['<div style="font-family:Helvetica,Arial,sans-serif;font-size:16px;line-height:1.5;color:#16181d;max-width:560px;">']
    for s in parts:
        d = s["digits"]

        def team(r, s=s):
            return f'<a href="{e(link(r["path"], camp))}" style="color:{TEAL};">{e(r["name"])}</a>'
        out.append(f'<h2 style="font-size:20px;margin:24px 0 4px;">{e(s["title"])}, through week {s["week"]}</h2>')
        out.append(f'<table role="presentation" cellpadding="0" cellspacing="0" style="border-collapse:collapse;width:100%;font-size:15px;">'
                   f'<tr><th align="left" {cell}>#</th><th align="left" {cell}>Team</th><th {num}>{e(s["measure"])}</th><th {num}>Change</th></tr>')
        for r in s["rows"][:TOP]:
            change = "" if r["change"] is None else signed(r["change"], d)
            out.append(f'<tr><td {cell}>{r["rank"]}</td><td {cell}>{team(r)}</td><td {num}>{signed(r["value"], d)}</td><td {num}>{change}</td></tr>')
        out.append("</table>")
        up, down = movers(s)
        for label, rows in (("Moved up most", up), ("Moved down most", down)):
            if rows:
                items = "; ".join(f'{team(r)} {signed(r["change"], d)} (now {r["rank"]})' for r in rows)
                out.append(f'<p style="margin:10px 0 0;"><strong>{label}:</strong> {items}.</p>')
        out.append(f'<p style="margin:10px 0 0;font-size:13px;color:#5f646d;">{e(s["note"])} '
                   f'<a href="{e(link(s["page"], camp))}" style="color:{TEAL};">Every team, week by week</a>.</p>')
    out.append('<p style="margin:28px 0 0;font-size:13px;color:#5f646d;">You asked for this email at sparvi.io. '
               '<a href="{{ unsubscribe_url }}" style="color:#5f646d;">Stop these emails</a>.</p></div>')
    return "\n".join(out)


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


def covered(key: str, opener=urllib.request.urlopen) -> str:
    """The descriptions of every broadcast in the account, drafts included: the weeks already written."""
    seen, after = [], None
    for _ in range(50):
        page = call("GET", "/broadcasts?slim=true&per_page=500" + (f"&after={after}" if after else ""), key=key, opener=opener)
        seen += [b.get("description") or "" for b in page.get("broadcasts", [])]
        p = page.get("pagination") or {}
        if not p.get("has_next_page"):
            break
        after = p.get("end_cursor")
    return " ".join(seen)


def draft_body(parts: list[dict], now: datetime) -> dict:
    return {"subject": subject(parts), "preview_text": preview(parts), "content": render(parts),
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
    args = ap.parse_args(argv)
    key = os.environ.get("KIT_API_KEY", "").strip()
    if (args.check or args.draft) and not key:
        print("weekly email: KIT_API_KEY is not set", file=sys.stderr)
        return 1
    try:
        if args.check:
            print("\n".join(check(key)))
            return 0
        parts = sections(DATA, covered(key) if args.draft else "")
        if not parts:
            print("weekly email: no rating page has a week that an earlier email did not cover; nothing written")
            return 0
        if not args.draft:
            sys.stdout.buffer.write((f"<!-- {subject(parts)} | {preview(parts)} -->\n" + render(parts) + "\n").encode("utf-8"))
            return 0
        made = call("POST", "/broadcasts", draft_body(parts, datetime.now(UTC)), key=key).get("broadcast") or {}
        print(f"weekly email: draft saved in Kit (status {made.get('status')}): {subject(parts)}")
        return 0
    except KitError as err:
        print(f"weekly email: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
