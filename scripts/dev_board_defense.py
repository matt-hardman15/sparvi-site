"""A dry run of the defenders' part of the portal board on a runner's data (DEF-PAGES; dev-cfb task `board-defense`).

The daily portal job builds the defenders' file before anything else, so an error there stops the whole board. This
runs that step for the coming window on the runner's raw data, then the standing tests and the page builder on the
file it wrote. Nothing is committed: the job that runs it has read-only access, and the files are left on the runner.

It prints counts and distributions only. The repository is public and so are its logs: no player or program is named.

    python scripts/dev_board_defense.py [--as-of YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time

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
    n = X.export_defense(B.UpcomingLoader(t), t, day)
    d = json.loads((X.OUT / f"defense_{t}.json").read_text(encoding="utf-8"))
    print(f"BOARD-DEFENSE window {t} as of {day.date()}: {n} defenders, {len(d['programs'])} programs, {round(time.time() - t0)} s")
    print("BOARD-DEFENSE leave rates:", json.dumps(d["numbers"]))
    for room in d["rooms"]:
        v = [x["open"][room]["tkl"] for x in d["programs"] if "tkl" in x["open"].get(room, {})]
        p = [x["open"][room]["tkl_p"] for x in d["programs"] if "tkl_p" in x["open"].get(room, {})]
        print(f"BOARD-DEFENSE {room}: {len(v)} programs; tackle share leaving: median {statistics.median(v):.3f}, "
              f"range {min(v):.3f} to {max(v):.3f}; with a portal part: {sum(1 for x in p if x > 0)}")
    sh = [r["tsh"] for r in d["players"] if r.get("tsh") is not None]
    print(f"BOARD-DEFENSE players: {sum(1 for r in d['players'] if r['seasons'])} with season lines, {len(sh)} with a team share"
          + (f" (largest {max(sh):.3f})" if sh else "") + f", {sum(1 for r in d['players'] if r.get('tkl') is None)} with no line last season")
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
    print(f"BOARD-DEFENSE pages: {len(pages)} in all, {len(mine)} defenders', {sum(1 for p in mine if not p['noindex'])} indexed, "
          f"{len(bad)} with a title or description outside its limits")
    return 1 if code or bad or not mine else 0


if __name__ == "__main__":
    raise SystemExit(main())
