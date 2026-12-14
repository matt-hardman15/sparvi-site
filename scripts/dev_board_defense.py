"""A dry run of the defenders' part of the portal board on a runner's data (DEF-PAGES; dev-cfb task `board-defense`).

The daily portal job builds the defenders' file before anything else, so an error there stops the whole board. This
runs that step for the coming window on the runner's raw data, then the standing tests and the page builder on the
file it wrote. Since DEF-PROFILE the file carries each defender's profile, which reads the per-game box-score tables:
the task restores the research tables first, and this stops if they are missing, as the daily job does. Nothing is committed: the job that runs it has read-only access, and the files are left on the runner.

It prints counts and distributions only. The repository is public and so are its logs: no player or program is named.

    python scripts/dev_board_defense.py [--as-of YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from collections import Counter

import pandas as pd

from cfb.portal import board as B
from cfb.portal import export as X
from sparvi.config import ROOT


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of")
    a = ap.parse_args()
    day = pd.Timestamp(a.as_of) if a.as_of else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    t = max(w for w, _ in X.windows(day))
    t0 = time.time()
    os.environ["SPARVI_REQUIRE_SCORED"] = "1"            # as in the daily job: no profile tables is a failure, not a kept file
    # DEF-ANNOUNCED: the daily job reads the announcements before it builds, so the dry run does too (one request a
    # position, as there; a refused source keeps the table the runner restored). Counts only are printed.
    from ingest.cfb import announced as A
    got = A.pull(t)
    print("BOARD-DEFENSE announcements:", json.dumps({k: got.get(k) for k in ("rows", "new", "missed", "error", "status")}))
    # The declarations as the daily job reads them before it builds (two public pages), counts only.
    from ingest.cfb import declared as DC
    s = DC.pull(t)
    print("BOARD-DEFENSE declarations:", json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in s.items() if k != "status"}))
    n = X.export_defense(B.UpcomingLoader(t), t, day)
    d = json.loads((X.OUT / f"defense_{t}.json").read_text(encoding="utf-8"))
    print(f"BOARD-DEFENSE window {t} as of {day.date()}: {n} defenders, {len(d['programs'])} programs, {round(time.time() - t0)} s")
    said = [r for r in d["players"] if r.get("st") == "announced"]
    print(f"BOARD-DEFENSE announced and not in the portal yet: {d.get('announced')} ({len(said)} rows), by group {sorted(Counter(r['grp'] for r in said).items())}, "
          f"by level {sorted(Counter(r['lvl'] for r in said).items())}, with a profile {sum(1 for r in said if (r.get('prof') or {}).get('reg'))}")
    print("BOARD-DEFENSE leave rates:", json.dumps(d["numbers"]))
    went = [v for x in d["programs"] for v in x.get("declared", [])]
    print(f"BOARD-DEFENSE declared for the draft: {len(went)} defenders at {sum(1 for x in d['programs'] if x.get('declared'))} programs, "
          f"by room {sorted(Counter(v[1] for v in went).items())}, largest share of a room's tackles {max([v[2] or 0 for v in went], default=0):.3f}")
    for room in d["rooms"]:
        v = [x["open"][room]["tkl"] for x in d["programs"] if "tkl" in x["open"].get(room, {})]
        p = [x["open"][room]["tkl_p"] for x in d["programs"] if "tkl_p" in x["open"].get(room, {})]
        print(f"BOARD-DEFENSE {room}: {len(v)} programs; tackle share leaving: median {statistics.median(v):.3f}, "
              f"range {min(v):.3f} to {max(v):.3f}; with a portal part: {sum(1 for x in p if x > 0)}")
    sh = [r["tsh"] for r in d["players"] if r.get("tsh") is not None]
    print(f"BOARD-DEFENSE players: {sum(1 for r in d['players'] if r['seasons'])} with season lines, {len(sh)} with a team share"
          + (f" (largest {max(sh):.3f})" if sh else "") + f", {sum(1 for r in d['players'] if r.get('tkl') is None)} with no line last season")
    # The profile (DEF-PROFILE): how the model stands, who has one, and the spread of what the pages will show.
    P = d["profile"]
    print("BOARD-DEFENSE profile:", json.dumps({k: P[k] for k in ("model", "state", "season", "games_through", "regulars", "with_profile", "under_minimum",
                                                                   "value_seasons", "similar_seasons")}))
    print("BOARD-DEFENSE backups:", json.dumps(P["backups"]))
    reg = [r for r in d["players"] if r.get("prof", {}).get("reg")]
    print("BOARD-DEFENSE profiles by listing group and compared position:", sorted(Counter((r["grp"], r["prof"]["pos"]) for r in reg).items()))
    print("BOARD-DEFENSE profiles by level:", sorted(Counter(r["lvl"] for r in reg).items()),
          "; no profile by level:", sorted(Counter(r["lvl"] for r in d["players"] if "prof" not in r).items()))
    for k in ("tkl", "tfl", "hav", "sack", "pd"):
        v = sorted(c["pct"] for r in reg for c in r["prof"]["c"] if c["k"] == k and "pct" in c)
        if v:
            print(f"BOARD-DEFENSE {k} percentile: {len(v)} players, min {v[0]}, quartiles {v[len(v) // 4]} / {v[len(v) // 2]} / {v[3 * len(v) // 4]}, max {v[-1]}")
    print("BOARD-DEFENSE regulars by position and level:", json.dumps(P.get("level_regulars")),
          "; players with a percentile within their level:", sum(1 for r in reg if r["prof"].get("lvl")), "of", len(reg),
          "; where the listing's level differs from the profile's:", sum(1 for r in reg if r["prof"].get("lvl") not in (None, r["lvl"])))
    for k in ("tkl", "hav"):
        v = sorted(c["lp"] - c["pct"] for r in reg for c in r["prof"]["c"] if c["k"] == k and "lp" in c)
        if v:
            print(f"BOARD-DEFENSE {k} percentile within his level less among everyone: {len(v)} players, min {v[0]}, median {v[len(v) // 2]}, max {v[-1]}")
    for k in ("dab", "tab"):
        v = sorted(r["prof"][k] for r in reg if k in r["prof"])
        if v:
            print(f"BOARD-DEFENSE {k}: {len(v)} players, min {v[0]}, median {v[len(v) // 2]}, max {v[-1]}")
    under = [c["ct"] - r[c["k"]] for r in reg for c in r["prof"]["c"] if c["k"] == "tkl" and r.get("tkl") is not None]
    print(f"BOARD-DEFENSE profile tackles less season tackles: min {min(under)}, median {statistics.median(under)}, max {max(under)}; "
          f"with similar seasons: {sum(1 for r in reg if r['prof'].get('sim'))} of {len(reg)}")
    # DEF-NEED: the order a room's players are listed in, and one program's lists as the page will make them.
    from cfb.portal import defense_need as DN
    print("BOARD-DEFENSE need: players ordered by room", {room: len(v) for room, v in d["need"]["order"].items()},
          "; programs by level", sorted(Counter(p["lvl"] for p in d["programs"]).items()))
    big = max(d["programs"], key=lambda p: max((o.get("tkl", 0) for o in p["open"].values()), default=0))
    for room, share, rows in DN.program_lists(d, big["team"]):
        print(f"BOARD-DEFENSE need, the program losing the most in one room: {room} losing {share}, {len(rows)} players, by tier {sorted(Counter(x['tier'] for x in rows).items())}")
    # The index states the count the standing tests compare with.
    idx = X.OUT / "index.json"
    wins = json.loads(idx.read_text(encoding="utf-8"))["windows"]
    for w in wins:
        if w["window"] == t:
            w["defenders"] = n
    idx.write_text(json.dumps({"windows": wins}), encoding="utf-8")
    code = subprocess.call([sys.executable, "-m", "plausibility", "cfb"], cwd=ROOT)
    print(f"BOARD-DEFENSE plausibility exit code {code}")
    sys.path.insert(0, str(ROOT / "site" / "build"))
    import cfb_players as CP
    pages = CP.build(ROOT / "site" / "data" / "cfb")
    ids = {r["url"] for r in d["players"]}
    mine = [p for p in pages if p["path"].rsplit("/", 1)[-1] in ids and "portal-defense.html" in p["body"]]
    bad = [p for p in mine if len(p["title"]) > CP.TITLE_BUDGET or not 120 <= len(p["desc"]) <= 155]
    shown = sum(1 for p in mine if "pbars static" in p["body"])
    print(f"BOARD-DEFENSE pages: {len(pages)} in all, {len(mine)} defenders', {sum(1 for p in mine if not p['noindex'])} indexed, "
          f"{len(bad)} with a title or description outside its limits, {shown} with profile bars, "
          f"{sum(1 for p in mine if 'Similar seasons' in p['body'])} with similar seasons, {sum(1 for p in mine if 'experimental' in p['body'])} that say experimental")
    # A defender who also has an offensive record keeps that page, so only the defenders' own pages are held to it.
    own = {p["path"].rsplit("/", 1)[-1] for p in mine}
    return 1 if code or bad or not mine or shown != sum(1 for r in reg if r["url"] in own) else 0


if __name__ == "__main__":
    raise SystemExit(main())
