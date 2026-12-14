"""A dry run of the portal board's returning rooms on a runner's data (CFBM-PUBLISH 4; dev-cfb task `board-room`).

The daily portal job scores every program's returning players with the served share model after it writes the board
(cfb/portal/room.py). This runs that step for the coming window as of the date of the board on file (a room leaves out
the board's players, so the two must be of one day), then the standing tests on the file it wrote. Nothing is
committed: the job has read-only access, and the rooms file, which names players, is left on the runner.

It prints counts and distributions only. The repository is public and so are its logs: no player or program is named.

    python scripts/dev_board_room.py
"""
from __future__ import annotations

import json
import os
import statistics
import time

import pandas as pd

from cfb.portal import room as RM
from plausibility.cfb import ROOM_SUM_MAX, room_problems
from sparvi.config import ROOT, cfb

KINDS = ("no reason", "range's level", "beside a board", "rooms for", "shown and", "on the board", "no name", "has share",
         "not in order", "add to", "recruits not", "declared for the draft", "declared players")


def q(v: list[float]) -> str:
    if not v:
        return "none"
    s = sorted(v)
    return " / ".join(f"{s[min(len(s) - 1, int(k * len(s)))]:.3f}" for k in (0.05, 0.25, 0.5, 0.75, 0.95))


def main() -> int:
    from cfb.research import vault as V
    from ingest.common.snapshots import store_from_env
    t = cfb().season + 1
    board = json.loads((RM.OUT / f"board_{t}.json").read_text(encoding="utf-8"))
    day = pd.Timestamp(board["as_of"])
    os.environ["SPARVI_REQUIRE_SCORED"] = "1"            # as in the daily job: no scored table is a failure, not a kept file
    t0 = time.time()
    res = RM.run(t, day, store_from_env())
    RM.SUMMARY.write_text(json.dumps(V._plain(res), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"BOARD-ROOM window {t} as of {day.date()}: {res['players']:,} players scored, {res['players_at_fbs_programs']:,} at "
          f"{res['programs']} FBS programs, {res['unnamed']} without a name, {round(time.time() - t0)} s")
    # PORTAL-DECLARED: the declarations as the daily job reads them just before (two public pages), counts only.
    from ingest.cfb import declared as DC
    s = DC.pull(t)
    print("BOARD-ROOM declarations:", json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in s.items() if k != "status"}))
    print("BOARD-ROOM written:", json.dumps(RM.export(t, day)))
    d = json.loads((RM.OUT / f"rooms_{t}.json").read_text(encoding="utf-8"))
    print("BOARD-ROOM head:", json.dumps({k: d[k] for k in ("model", "state", "top", "range_level", "range_rows", "range_seasons", "range_held", "left_out", "recruit_class")}))
    print("BOARD-ROOM test of record:", json.dumps(d["test"]))
    print("BOARD-ROOM rooms index:", (RM.OUT / "rooms_index.json").read_text(encoding="utf-8").strip())
    for g in RM.GROUPS:
        rooms = [p[g] for p in d["programs"].values()]
        first = [r["players"][0][3] for r in rooms if r["players"]]
        sums = [sum(x[3] for x in r["players"]) for r in rooms if r["players"]]
        width = [x[5] - x[4] for r in rooms for x in r["players"]]
        last = [x[2] for r in rooms for x in r["players"]]
        print(f"BOARD-ROOM {g}: {sum(1 for r in rooms if not r['players'])} empty rooms; players shown a room: median "
              f"{statistics.median(len(r['players']) for r in rooms)}, with more behind {sum(1 for r in rooms if r['more'])}; "
              f"largest projected share (5/25/50/75/95%): {q(first)}; shown shares added: {q(sums)}, largest {max(sums, default=0):.3f} "
              f"(bound {ROOM_SUM_MAX}); range width: {q(width)}; last season's share of those shown: {q(last)}; "
              f"recruits a room: median {statistics.median(len(r['signees']) for r in rooms)}, most {max(len(r['signees']) for r in rooms)}, "
              f"rooms with any {sum(1 for r in rooms if r['signees'])}")
    went = [(g, x) for p in d["programs"].values() for g, r in p.items() for x in r.get("declared", [])]
    print(f"BOARD-ROOM declared for the draft: {d.get('declared')} taken out of a room ({d.get('declared_unlinked')} declarations "
          f"linked to no scored player), by position {json.dumps({g: sum(1 for k, _ in went if k == g) for g in RM.GROUPS})}; "
          f"last season's share of those taken out (5/25/50/75/95%): {q([x[2] for _, x in went])}")
    programs = json.loads((RM.OUT / f"programs_{t}.json").read_text(encoding="utf-8"))
    bad, n = room_problems(d, board, programs)
    kinds = {k: sum(1 for b in bad if k in b) for k in KINDS}
    print(f"BOARD-ROOM standing test: {n:,} players shown, {len(bad)} problems", json.dumps({k: v for k, v in kinds.items() if v}))
    size = (RM.OUT / f"rooms_{t}.json").stat().st_size
    print(f"BOARD-ROOM file: {size / 1e3:.0f} kB")
    print(f"BOARD-ROOM summary on record: {RM.SUMMARY.relative_to(ROOT)}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
