"""Static first paint for the baseball tools (TRAFFIC-2): the default views of site/baseball/tools/stuff-leaderboard.qmd,
triple-a.qmd and rule-5.qmd and of the organization scores in site/baseball/farm-systems/index.qmd, from site/data/baseball."""
from __future__ import annotations

import math
import re
import unicodedata

from static_tools import DASH, ROWS, Static, esc, integer, link, load, long_date, num, pct, signed
from static_tools import fixed as _fixed

QFLOOR = 25            # sparvi.js: no pitch minimum is prorated below this
HIT_MIN = 100          # triple-a.qmd: the hitters' table minimum over a full season, prorated
R5_MIN = 50            # rule-5.qmd MIN_DEFAULT: batters faced


def _slug(name: str) -> str:
    """sparvi/urls.py `slug` (and `Sparvi.slug`), restated because build steps use the standard library only."""
    s = "".join(c for c in unicodedata.normalize("NFKD", str(name)) if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-") or "player"


def _player(pid, name) -> str:
    return link(f"/baseball/players/{_slug(name)}-{pid}/", esc(name))


def _round(x: float) -> int:
    """JavaScript's Math.round (halves go up)."""
    return math.floor(x + 0.5)


def _prose(v, d: int = 1, plus: bool = True) -> str:
    """A signed number in a sentence: the same digits as the table's, with a true minus sign."""
    return ("+" if v > 0 and plus else "") + _fixed(v, d).replace("-", "−")


def _text(v) -> str:
    """A column with no formatter: the value, or a dash for none."""
    return DASH if v is None else esc(v)


def _woba(v) -> str:
    return DASH if v is None else re.sub(r"^0", "", num(v, 3))


def _pts(v) -> str:
    return DASH if v is None else ("+" if v > 0 else "") + num(100 * v, 1)


def _sorted(rows: list[dict], key, desc: bool = True) -> list[dict]:
    """`Sparvi.table`'s sort: stable, rows without a value last."""
    return sorted(rows, key=lambda r: (key(r) is None, 0 if key(r) is None else (-key(r) if desc else key(r))))


def _snap_rows(file: dict, win: str, i: int, present: str) -> list[dict]:
    """`Sparvi.snapRows`: one row per player with every field's value at snapshot i, if he had appeared by then."""
    out = []
    for p in file["players"]:
        s = p["series"].get(win)
        if not s or s.get(present) is None or s[present][i] is None:
            continue
        r = {"id": p["id"], "name": p["name"], **(p.get("static") or {})}
        for f in file["fields"]:
            r[f] = s[f][i] if s.get(f) else None
        out.append(r)
    return out


def _prorate(meta: dict, level: str, i: int) -> float:
    c = meta["snapshots"][level]
    return min(1, c["team_games"][i] / c["full_season_games"])


def _qmin(q: float, factor: float) -> int:
    return max(QFLOOR, _round(q * factor))


def stuff() -> Static:
    """Default view: MLB pitchers, season to date at the last snapshot, role minimums, sorted by Stuff+; the change column
    is against the snapshot before. The small file holds exactly those two dates (the page's own first paint)."""
    meta, f = load("baseball/meta.json"), load("baseball/snapshots_grades_mlb_latest.json")
    dates = meta["snapshots"]["MLB"]["dates"]
    i, n = len(dates) - 1, len(f["dates"])
    if f["dates"][-1] != dates[i]:
        raise ValueError("stuff leaderboard: the latest-snapshots file does not end on the season's last snapshot")
    q, fac = meta["qualifiers"]["MLB"], _prorate(meta, "MLB", i)
    then = {r["id"]: r["stuff_plus"] for r in _snap_rows(f, "std", max(0, n - 2), "pitches")} if n > 1 else {}
    rows = []
    for r in _snap_rows(f, "std", n - 1, "pitches"):
        if r["stuff_plus"] is None or r["pitches"] < _qmin(q.get(r["role"]) or q["SP"], fac):
            continue
        r["gap"] = None if r["rv_plus"] is None else r["rv_plus"] - r["stuff_plus"]
        r["delta"] = None if then.get(r["id"]) is None else r["stuff_plus"] - then[r["id"]]
        rows.append(r)
    rows = _sorted(rows, lambda r: r["stuff_plus"])
    top, second = rows[0], rows[1]
    sp = next(r for r in rows if r["role"] == "SP")
    rp = next(r for r in rows if r["role"] == "RP")
    ref = meta["scale_reference"]["reference_season"]
    summary = (f"{_player(top['id'], top['name'])} has the highest Stuff+ of the {len(rows)} qualified MLB pitchers in {meta['season']}, "
               f"{num(top['stuff_plus'], 0)}, ahead of {_player(second['id'], second['name'])} at {num(second['stuff_plus'], 0)}. "
               f"The top starter is {_player(sp['id'], sp['name'])} ({num(sp['stuff_plus'], 0)}) and the top reliever "
               f"{_player(rp['id'], rp['name'])} ({num(rp['stuff_plus'], 0)}). A grade of 100 is the average qualified MLB pitcher of {ref}; "
               f"pitchers qualify with {integer(_qmin(q['SP'], fac))} pitches as a starter or {integer(_qmin(q['RP'], fac))} as a reliever or swingman.")
    cols = [("Pitcher", "l"), ("Team", "l"), ("Role", "l"), ("T", "l"), ("Pitches", ""), ("Stuff+", ""), ("Loc+", ""), ("Pitching+", ""),
            ("Δ Stuff+", ""), ("RV+", ""), ("RV+ − Stuff+", "")]
    out = [[_player(r["id"], r["name"]), _text(r["team"]), _text(r["role"]), _text(r.get("throws")), integer(r["pitches"]), num(r["stuff_plus"], 0),
            num(r["loc_plus"], 0), num(r["pitching_plus"], 0), signed(r["delta"], 1), num(r["rv_plus"], 0), signed(r["gap"], 0)] for r in rows[:ROWS]]
    return Static(summary, dates[i], cols, out, asof_label="Games through",
                  caption=f"The top {len(out)} of {len(rows)} qualified pitchers by Stuff+. Triple-A, single pitches and every earlier week load with the page.")


def triple_a() -> Static:
    """Default view: hitters, season to date at the last snapshot, the prorated plate-appearance minimum, sorted by
    xwOBA percentile (ties keep the file's order); the 14-day change shows because it is the final date."""
    meta, f = load("baseball/meta.json"), load("baseball/snapshots_hitters_aaa.json")
    dates = meta["snapshots"]["AAA"]["dates"]
    i = len(dates) - 1
    floor = max(1, _round(HIT_MIN * _prorate(meta, "AAA", i)))
    rows = _sorted([r for r in _snap_rows(f, "std", i, "pa") if r["pa"] >= floor], lambda r: r["xwoba_pctl"])
    pool = [r for r in rows if r["qualified"]]
    best = max((r for r in pool if r["xwoba"] is not None), key=lambda r: r["xwoba"])
    patient = min((r for r in pool if r["chase_pct"] is not None), key=lambda r: r["chase_pct"])
    summary = (f"{len(rows)} Triple-A hitters have {floor} or more plate appearances in {meta['season']}, and {len(pool)} of them are in the "
               f"qualified pool that sets the percentiles. Among the qualified, {_player(best['id'], best['name'])} has the highest xwOBA "
               f"({_woba(best['xwoba'])}) and {_player(patient['id'], patient['name'])} the lowest chase rate ({pct(patient['chase_pct'])}). "
               f"Every number is a raw Triple-A value.")
    cols = [("Hitter", "l"), ("Team", "l"), ("Age", ""), ("PA", ""), ("xwOBA", ""), ("EV90", ""), ("Hard-hit", ""), ("Chase", ""), ("Z-Contact", ""),
            ("K%", ""), ("BB%", ""), ("Chase Δ14", "")]
    out = [[_player(r["id"], r["name"]), _text(r["team"]), _text(r.get("age")), _text(r["pa"]), _woba(r["xwoba"]), num(r["ev90"]), pct(r["hard_hit_pct"]),
            pct(r["chase_pct"]), pct(r["zone_contact_pct"]), pct(r["k_pct"]), pct(r["bb_pct"]), _pts(r.get("chase_delta"))] for r in rows[:ROWS]]
    return Static(summary, dates[i], cols, out, asof_label="Games through",
                  caption=f"The first {len(out)} of {len(rows)} hitters by xwOBA percentile. Pitchers, every earlier week and the MLB translation load with the page.")


def _r5_picks(r5: dict) -> int:
    d = r5.get("draft") or {}
    return d.get("aaa", 0) + d.get("mlb", 0)


def _r5_draft(r5: dict) -> str:
    """The draft sentence: scheduled until the data carries its selections (baseball/rule5/draft_results.py)."""
    d, n = r5.get("draft") or {}, _r5_picks(r5)
    if not n:
        return f"The draft is scheduled for {long_date(r5['draft_date'])}."
    held = (f"{d['mlb']} in the MLB phase and {d['aaa']} in the minor-league phase" if d["mlb"]
            else f"{d['aaa']} in the minor-league phase; the MLB phase was not held")
    return (f"Clubs selected {n} players on {long_date(d['date'])} ({held}), {d['board_pitchers'] + d['board_hitters']} of them from this board, "
            "which is the pool as it stood before the draft.")


def rule5() -> Static:
    """Default view: pitchers with 50 or more batters faced, every organization and role, sorted by Stuff+."""
    meta, pitchers, hitters = load("baseball/meta.json"), load("baseball/rule5_pitchers.json"), load("baseball/rule5_hitters.json")
    r5 = meta["rule5"]
    rows = _sorted([r for r in pitchers if r["bf"] >= R5_MIN], lambda r: r["stuff_plus"])
    top = rows[0]
    average = sum(1 for r in rows if r["stuff_plus"] is not None and r["stuff_plus"] >= 100)
    summary = (f"{len(pitchers)} pitchers and {len(hitters)} hitters who played at Triple-A in {meta['season']} are likely eligible for the Rule 5 Draft "
               f"and not on a 40-man roster. Of the {len(rows)} pitchers who faced {R5_MIN} or more batters, {_player(top['player_id'], top['name'])} "
               f"({esc(top['org'])}) has the highest Stuff+ at {num(top['stuff_plus'], 0)}, and {average} grade at 100 or better, the average of a "
               f"qualified MLB pitcher. {_r5_draft(r5)}")
    taken = bool(_r5_picks(r5))               # the script shows the column once the data carries the selections
    cols = [("Pitcher", "l"), ("Org", "l"), *([("Taken by", "l")] if taken else []), ("Age", ""), ("Role", "l"), ("BF", ""), ("Stuff+", ""), ("Loc+", ""), ("Pitching+", ""), ("K%", ""), ("BB%", ""),
            ("K−BB%", ""), ("CSW%", ""), ("FB velo", ""), ("Best pitch", ""), ("MLB G", ""), ("Eligibility", "l")]
    out = [[_player(r["player_id"], r["name"]), _text(r["org"]), *([_text(r.get("drafted_by"))] if taken else []), _text(r["age"]), _text(r["role"]),
            _text(r["bf"]), num(r["stuff_plus"], 0),
            num(r["loc_plus"], 0), num(r["pitching_plus"], 0), pct(r["k_pct"]), pct(r["bb_pct"]), pct(r["k_bb_pct"]), pct(r["csw_pct"]), num(r["fb_velo"]),
            f'{esc(r["best_pt"])} <span class="muted">{num(r["best_pt_stuff"], 0)}</span>' if r.get("best_pt") else DASH,
            _text(r["mlb_g"] or None), esc(r["status"])] for r in rows[:ROWS]]
    return Static(summary, r5["snapshot_date"], cols, out, asof_label="40-man rosters as of",
                  caption=f"The top {len(out)} of {len(rows)} pitchers by Stuff+. Hitters and the filters load with the page.")


def farm() -> Static:
    """Default view of the organization scores (#x2): Stuff+, one row per organization in the file's order of first
    appearance, sorted by the later season's score."""
    res, orgs, staff = load("baseball/farm_results.json"), load("baseball/farm_orgs.json"), load("baseball/farm_staff.json")
    y0, y1 = res["seasons"][0], res["seasons"][-1]
    by: dict[str, dict] = {}
    for o in orgs:
        if o["metric"] == "stuff_plus":
            by.setdefault(o["org"], {}).setdefault(o["season"], o)   # the script's `find`: the first record of a season
    rows = _sorted([{"org": org, "a": g.get(y0) or {}, "b": g.get(y1) or {}} for org, g in by.items()], lambda r: r["b"].get("score"))
    now = sorted((r["b"] for r in rows if r["b"].get("score") is not None), key=lambda o: -o["score"])
    top, bottom = now[0], now[-1]
    clear = sum(1 for o in now if o["lo"] > 0 or o["hi"] < 0)
    c = res["metrics"]["stuff_plus"]["consistency"]

    def score(o: dict) -> str:
        return f"{_prose(o['score'], 2)} points, 90% interval {_prose(o['lo'], 2)} to {_prose(o['hi'], 2)}, {o['n']} pitchers"

    def interval(o: dict) -> str:
        return DASH if o.get("score") is None else f"{signed(o['lo'], 2)} to {signed(o['hi'], 2)}"

    summary = (f"In {y1}, the Triple-A pitchers of {esc(top['org'])} ({esc(top['club_name'])}) gained the most Stuff+ from the first half of the season "
               f"to the second, against the league's change: {score(top)}. {esc(bottom['org'])} ({esc(bottom['club_name'])}) was last ({score(bottom)}). "
               f"{clear} of {len(now)} organizations have an interval clear of zero, and the correlation between an organization's {y0} and {y1} "
               f"changes is {_prose(c['r'], 2, plus=False)} (90% interval {_prose(c['ci90'][0], 2, plus=False)} to "
               f"{_prose(c['ci90'][1], 2, plus=False)}).")
    cols = [("Org", "l"), (f"{y0} score", ""), ("90% interval", ""), ("n", ""), (f"{y1} score", ""), ("90% interval", ""), ("n", ""), ("Promoted", "")]
    out = [[f'<a href="#drill">{esc(r["org"])}</a> <span class="muted">{esc(r["b"].get("club") or r["a"].get("club"))}</span>',
            signed(r["a"].get("score"), 2), interval(r["a"]), _text(r["a"].get("n")), signed(r["b"].get("score"), 2), interval(r["b"]), _text(r["b"].get("n")),
            str((r["a"].get("promoted") or 0) + (r["b"].get("promoted") or 0))] for r in rows[:ROWS]]
    return Static(summary, staff["dates"][-1], cols, out, host="t2", asof_label=f"{y1} Triple-A games through",
                  caption=f"The top {len(out)} of {len(rows)} organizations by {y1} Stuff+ score. The other measures and each organization's players load with the page.")


PAGES = {"baseball/tools/stuff-leaderboard.html": stuff, "baseball/tools/triple-a.html": triple_a, "baseball/tools/rule-5.html": rule5, "baseball/farm-systems/index.html": farm}
