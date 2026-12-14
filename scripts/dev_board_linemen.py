"""A dry run of the offensive linemen's part of the portal board on a runner's data (OL-PAGES; dev-cfb task
`board-linemen`).

The daily portal job runs this step after the board, so an error in it stops the day's commit. This runs the step for
the coming window on the runner's raw data, then the standing tests and the page builder on the file it wrote. Nothing
is committed: the job that runs it has read-only access, and the files are left on the runner.

It prints counts and distributions only. The repository is public and so are its logs: no player or program is named.

    python scripts/dev_board_linemen.py [--as-of YYYY-MM-DD]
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
from cfb.portal import linemen as OL
from sparvi.config import ROOT

TAG = "BOARD-LINEMEN"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of")
    a = ap.parse_args()
    day = pd.Timestamp(a.as_of) if a.as_of else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    t = max(w for w, _ in X.windows(day))
    t0 = time.time()
    # The declarations as the daily job reads them before it builds (two public pages), counts only.
    from ingest.cfb import declared as DC
    s = DC.pull(t)
    print(f"{TAG} declarations:", json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in s.items() if k != "status"}))
    n = OL.export(t, day)
    ps = json.loads((X.OUT / f"linemen_{t}.json").read_text(encoding="utf-8"))["players"]
    print(f"{TAG} window {t} as of {day.date()}: {n} players, {round(time.time() - t0)} s")
    print(f"{TAG} declared for the draft and named in the file: {len(json.loads((X.OUT / f'linemen_{t}.json').read_text(encoding='utf-8')).get('declared', []))}")
    print(f"{TAG} by position {sorted(Counter(r['pos'] for r in ps).items())}, by level {sorted(Counter(r['lvl'] for r in ps).items())}, "
          f"committed {sum(1 for r in ps if r.get('dest'))}, announced only {sum(1 for r in ps if r.get('st') == 'announced')}")
    print(f"{TAG} roster lines a player {sorted(Counter(len(r['seasons']) for r in ps).items())}; with no listed height or weight "
          f"{sum(1 for r in ps if not (r.get('ht') and r.get('wt')))}; with seasons left {sum(1 for r in ps if r.get('left') is not None)}")
    code = subprocess.call([sys.executable, "-m", "plausibility", "cfb"], cwd=ROOT)
    print(f"{TAG} plausibility exit code {code}")
    sys.path.insert(0, str(ROOT / "site" / "build"))
    import cfb_players as CP
    data = ROOT / "site" / "data" / "cfb"
    pages = CP.build(data)
    urls = {r["url"] for r in ps}
    mine = [p for p in pages if p["path"].rsplit("/", 1)[-1] in urls and "The record has no statistics for offensive linemen" in p["body"]]
    bad = [p for p in mine if len(p["title"]) > CP.TITLE_BUDGET or not 120 <= len(p["desc"]) <= 155]
    titles = Counter(p["title"] for p in pages)
    blocks = CP.team_portal(data)
    print(f"{TAG} pages: {len(pages)} in all, {len(mine)} linemen's, {sum(1 for p in mine if not p['noindex'])} indexed, "
          f"{len(bad)} with a title or description outside its limits, {sum(1 for v in titles.values() if v > 1)} titles used twice, "
          f"{sum(1 for b in blocks.values() if 'offensive linemen' in b['html'])} of {len(blocks)} team blocks that say offensive linemen")
    return 1 if code or bad or (ps and not mine) or any(v > 1 for v in titles.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
