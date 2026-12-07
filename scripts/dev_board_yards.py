"""A dry run of the whole portal board with rebuilt yards on a runner's data (CFBM-PUBLISH (2); dev-cfb task `board-yards`).

The daily job scores the coming window with the served fit and then exports the board. This runs the export for the
window the scoring step just made a table for, the standing tests and the page builder on what it wrote, and sets the
rebuilt yards beside the yards the 1.x projection gives the same pairs. Nothing is committed: the job that runs it has
read-only access and the files are left on the runner.

It writes counts and distributions only (cfb/proj/output/development_board_yards.json). The repository is public and
so are its logs and artifacts: no player or program is named.

    python scripts/dev_board_yards.py [--as-of YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from cfb.portal import board as B
from cfb.portal import export as X
from sparvi.config import ROOT

OUT = ROOT / "cfb" / "proj" / "output" / "development_board_yards.json"
Q = (0.05, 0.25, 0.5, 0.75, 0.95)


def _rho(a, b) -> float:
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    return round(float(a.rank().corr(b.rank())), 4) if a.nunique() > 1 and b.nunique() > 1 else float("nan")


def _q(v) -> dict:
    return {str(int(100 * k)): round(float(x), 1) for k, x in zip(Q, np.quantile(np.asarray(v, float), Q), strict=True)}


def position(w: pd.DataFrame, lists: list[list], old_lists: dict) -> dict:
    per = w.groupby("key")
    top = w.sort_values("proj", ascending=False).groupby("team")
    return {"players": int(w["key"].nunique()), "programs": int(w["team"].nunique()), "pairs": int(len(w)),
            "rebuilt": {"mean": round(float(w["proj"].mean()), 1), "quantiles": _q(w["proj"]), "largest": round(float(w["proj"].max()), 1)},
            "published": {"mean": round(float(w["published"].mean()), 1), "quantiles": _q(w["published"]), "largest": round(float(w["published"].max()), 1)},
            "share": {"fit_mean": round(float(w["share"].mean()), 4), "published_mean": round(float(w["published_share"].mean()), 4),
                      "rank_correlation": _rho(w["share"], w["published_share"]),
                      # each model's share for a player (his mean over programs) against his share last season
                      "fit_vs_last_season": _rho(per["share"].mean(), per["last_share"].first()),
                      "published_vs_last_season": _rho(per["published_share"].mean(), per["last_share"].first()),
                      "last_season_mean": round(float(per["last_share"].first().mean()), 4)},
            "rate": {"mean": round(float(w["ypt"].mean() if w["ypt"].notna().any() else w["rate"].mean()), 3)},
            "rebuilt_vs_published": {"pairs": _rho(w["proj"], w["published"]), "player_means": _rho(per["proj"].mean(), per["published"].mean()),
                                     # inside a program: does the order of its list change
                                     "within_program_median": round(float(np.nanmedian([_rho(d["proj"], d["published"]) for _, d in w.groupby("team")])), 4)},
            # how much of the spread is the player and how much the program
            "sd_between_players": round(float(per["proj"].mean().std()), 1), "sd_within_player": round(float(per["proj"].std().mean()), 1),
            "published_sd_between_players": round(float(per["published"].mean().std()), 1),
            "published_sd_within_player": round(float(per["published"].std().mean()), 1),
            "range": {"median_width": round(float((w["hi80"] - w["lo80"]).median()), 1), "low_end_at_zero": round(float((w["lo80"] <= 0).mean()), 4),
                      "holds_the_projection": bool(((w["lo80"] <= w["proj"]) & (w["proj"] <= w["hi80"])).all())},
            "a_programs_first": {"rebuilt_median": round(float(top["proj"].first().median()), 1),
                                 "published_median": round(float(w.sort_values("published", ascending=False).groupby("team")["published"].first().median()), 1)},
            "list": {"programs": len(lists), "median_length": float(np.median([len(x) for _, x in lists])) if lists else 0.0,
                     "median_names_shared_with_the_published_list": float(np.median([len(set(a) & set(old_lists.get(tm, []))) for tm, a in lists])) if lists else 0.0}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of")
    a = ap.parse_args()
    day = pd.Timestamp(a.as_of) if a.as_of else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    t = max(w for w, _ in X.windows(day))
    os.environ["SPARVI_REQUIRE_SCORED"] = "1"            # as in the daily job: no scored table is a failure
    t0 = time.time()
    done = X.export(t, day)
    secs = round(time.time() - t0)
    res = done["result"]
    w = res["whatif"]
    board = json.loads((X.OUT / f"board_{t}.json").read_text(encoding="utf-8"))
    progs = json.loads((X.OUT / f"programs_{t}.json").read_text(encoding="utf-8"))["programs"]
    out = {"what": "a dry run of the portal board with rebuilt yards: counts and distributions, beside the 1.x projection's yards for the same pairs",
           "window": t, "as_of": str(day.date()), "export_seconds": secs, "proj_model": board["proj_model"], "proj_state": board["proj_state"],
           "entrants": board["entrants"], "yards": res["yards"], "head": {k: v for k, v in board["proj"].items() if k != "test"},
           "test_on_the_board": board["proj"].get("test"), "positions": {}}
    for g in ("QB", "RB", "WR", "TE"):
        d = w[w["pos"] == g]
        if d.empty:
            continue
        old = {tm: list(x.sort_values("published", ascending=False)["key"].head(B.TOP_FIT)) for tm, x in d.groupby("team")}
        out["positions"][g] = position(d, [(p["team"], [r[0] for r in p["proj"][g]]) for p in progs if p["proj"][g]], old)
    # Best landing spots carry his yards at each spot: how many do.
    best = [y for r in board["players"] for _, y in r["best"]]
    out["best_spots"] = {"spots": len(best), "with_yards": sum(1 for y in best if y is not None)}
    done.pop("result")
    X.write_index([done])
    code = subprocess.call([sys.executable, "-m", "plausibility", "cfb"], cwd=ROOT)
    sys.path.insert(0, str(ROOT / "site" / "build"))
    import cfb_players as CP
    pages = CP.build(ROOT / "site" / "data" / "cfb")
    out["plausibility_exit_code"], out["player_pages"] = code, len(pages)
    out["code"], out["run"] = os.environ.get("GITHUB_SHA", ""), os.environ.get("GITHUB_RUN_ID", "")
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("window", "as_of", "export_seconds", "yards", "head", "best_spots", "plausibility_exit_code", "player_pages")}))
    return 1 if code else 0


if __name__ == "__main__":
    raise SystemExit(main())
