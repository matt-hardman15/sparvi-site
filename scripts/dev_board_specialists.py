"""A dry run of the kickers' and punters' part of the portal board on a runner's data (ST-PAGES; dev-cfb task
`board-specialists`).

The daily portal job runs this step after the board, so an error in it stops the day's commit. This runs the step for
the coming window on the runner's raw data, then the standing tests and the page builder on the file it wrote. Nothing
is committed: the job that runs it has read-only access, and the files are left on the runner.

It prints counts and distributions only. The repository is public and so are its logs: no player or program is named.

    python scripts/dev_board_specialists.py [--as-of YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter

import pandas as pd

from cfb.portal import export as X
from cfb.portal import specialists as SP
from sparvi.config import ROOT

TAG = "BOARD-SPECIALISTS"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of")
    a = ap.parse_args()
    day = pd.Timestamp(a.as_of) if a.as_of else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    t = max(w for w, _ in X.windows(day))
    t0 = time.time()
    n = SP.export(t, day)
    d = json.loads((X.OUT / f"specialists_{t}.json").read_text(encoding="utf-8"))
    ps = d["players"]
    print(f"{TAG} window {t} as of {day.date()}: {n} players, {round(time.time() - t0)} s")
    print(f"{TAG} by position {sorted(Counter(r['pos'] for r in ps).items())}, by level {sorted(Counter(r['lvl'] for r in ps).items())}, "
          f"committed {sum(1 for r in ps if r.get('dest'))}, announced only {sum(1 for r in ps if r.get('st') == 'announced')}")
    last = [[x for x in r["seasons"] if x["season"] == t - 1] for r in ps]
    print(f"{TAG} season lines a player {sorted(Counter(len(r['seasons']) for r in ps).items())}; with a line last season {sum(1 for x in last if x)}; "
          f"with kicking last season {sum(1 for x in last if any('fga' in y for y in x))}, with punting {sum(1 for x in last if any('pn' in y for y in x))}; "
          f"lines with no longest {sum(1 for r in ps for x in r['seasons'] if ('fga' in x and 'fgl' not in x) or ('pn' in x and 'pl' not in x))}")
    print(f"{TAG} FBS rates:", json.dumps(d["numbers"]))
    code = subprocess.call([sys.executable, "-m", "plausibility", "cfb"], cwd=ROOT)
    print(f"{TAG} plausibility exit code {code}")
    sys.path.insert(0, str(ROOT / "site" / "build"))
    import cfb_players as CP
    data = ROOT / "site" / "data" / "cfb"
    pages = CP.build(data)
    urls = {r["url"] for r in ps}
    mine = [p for p in pages if p["path"].rsplit("/", 1)[-1] in urls and "not a grade: nothing here is ranked" in p["body"]]
    bad = [p for p in mine if len(p["title"]) > CP.TITLE_BUDGET or not 120 <= len(p["desc"]) <= 155]
    titles = Counter(p["title"] for p in pages)
    blocks = CP.team_portal(data)
    print(f"{TAG} pages: {len(pages)} in all, {len(mine)} kickers' and punters', {sum(1 for p in mine if not p['noindex'])} indexed, "
          f"{len(bad)} with a title or description outside its limits, {sum(1 for v in titles.values() if v > 1)} titles used twice, "
          f"{sum(1 for b in blocks.values() if 'kickers and punters only' in b['html'])} of {len(blocks)} team blocks that say kickers and punters")
    return 1 if code or bad or (ps and not mine) or any(v > 1 for v in titles.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
