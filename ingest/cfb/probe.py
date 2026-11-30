"""CFBM-D1: probe CFBD endpoints we do not pull yet. One call per request below (cached like any other response, so a
later pull never repeats it), and an aggregate description of what came back: rows, size, whether the response looks
capped, and each field's share of rows that hold a value. No player, team or row value is written.

    python -m ingest.cfb.probe --estimate          # how many uncached calls the list needs (no calls)
    python -m ingest.cfb.probe --max-calls 80      # run it; stops before exceeding the count

Output: cfb/research/output/probe.json (aggregates only).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import requests

from ingest.cfb.client import BudgetExhausted, Client
from sparvi.config import ROOT

OUT = ROOT / "cfb" / "research" / "output" / "probe.json"
Y0, Y1, Y2 = 2014, 2019, 2025          # first season held, a middle one, the last finished one
CAPS = {1000, 2000, 3000, 5000, 10000, 20000, 25000, 50000, 100000}


def _three(path: str, key: str = "year", **extra) -> list[tuple[str, dict]]:
    return [(path, {key: y, **extra}) for y in (Y0, Y1, Y2)]


REQUESTS: list[tuple[str, dict]] = [
    # ---- proposed in the inventory: coverage in three seasons ----
    *_three("/passing/players/season"),
    *_three("/rushing/players/season"),
    *_three("/player/returning"),
    *_three("/talent"),
    *_three("/stats/season/advanced"),
    *_three("/coaches/seasons"),
    *_three("/conferences/changes"),
    *_three("/ratings/srs/expanded"),
    ("/draft/picks", {"year": 2015}), ("/draft/picks", {"year": 2020}), ("/draft/picks", {"year": 2026}),
    ("/recruiting/groups", {"startYear": Y0, "endYear": Y0}), ("/recruiting/groups", {"startYear": Y2, "endYear": Y2}),
    ("/recruiting/groups", {"startYear": Y0, "endYear": Y2}),          # does one call hold every year?
    ("/coaches/tenures", {}),
    # ---- week-level: does a week fit one response, and from which season ----
    ("/passing/plays", {"year": Y2, "week": 1}), ("/passing/plays", {"year": Y1, "week": 1}), ("/passing/plays", {"year": Y0, "week": 1}),
    ("/passing/plays", {"year": Y2, "week": 1, "seasonType": "postseason"}),
    ("/passing/plays", {"year": Y2, "week": 1, "classification": "fcs"}),
    ("/rushing/plays", {"year": Y2, "week": 1}), ("/rushing/plays", {"year": Y1, "week": 1}), ("/rushing/plays", {"year": Y0, "week": 1}),
    ("/rushing/plays", {"year": Y2, "week": 1, "classification": "fcs"}),
    ("/games/players", {"year": Y2, "week": 1}), ("/games/players", {"year": Y1, "week": 1}), ("/games/players", {"year": Y0, "week": 1}),
    ("/games/players", {"year": Y2, "week": 1, "classification": "fcs"}),
    ("/games/players", {"year": Y2, "week": 1, "seasonType": "postseason"}),
    # ---- game-level tables by player: is a whole season one call? ----
    ("/passing/players/games", {"year": Y2}), ("/passing/players/games", {"year": Y2, "week": 1}),
    ("/rushing/players/games", {"year": Y2}), ("/rushing/players/games", {"year": Y2, "week": 1}),
    ("/ppa/players/games", {"year": Y2}), ("/ppa/players/games", {"year": Y2, "week": 1}),
    ("/stats/player/success/game", {"year": Y2}), ("/stats/player/success/game", {"year": Y2, "week": 1}),
    # ---- the rest of the inventory ("later") and endpoints it did not list: one call each ----
    ("/stats/player/success", {"year": Y2}),
    ("/stats/player/season", {"year": Y2, "endWeek": 6}),              # season stats through a week: a point-in-time read
    ("/punting/players/season", {"year": Y2}),
    ("/passing/teams/season", {"year": Y2}), ("/rushing/teams/season", {"year": Y2}), ("/punting/teams/season", {"year": Y2}),
    ("/passing/teams/games", {"year": Y2}), ("/rushing/teams/games", {"year": Y2}),
    ("/stats/season", {"year": Y2}),
    ("/stats/game/advanced", {"year": Y2}), ("/stats/game/advanced", {"year": Y2, "week": 1}),
    ("/stats/game/havoc", {"year": Y2}),
    ("/games/teams", {"year": Y2, "week": 1}),
    ("/drives", {"year": Y2}), ("/drives", {"year": Y2, "week": 1}),
    ("/ppa/teams", {"year": Y2}), ("/ppa/games", {"year": Y2}),
    ("/recruiting/teams", {"year": Y2}),
    ("/recruiting/players", {"year": Y2, "classification": "JUCO"}),
    ("/recruiting/players", {"year": Y2, "classification": "PrepSchool"}),
    ("/roster", {"year": Y2, "classification": "fcs"}),
    ("/games", {"year": Y2, "seasonType": "regular", "classification": "fcs"}),
    ("/teams", {"year": Y2}),
    ("/conferences/affiliations", {"year": Y2}),
    ("/records", {"year": Y2}),
    ("/ratings/core", {"year": Y2}), ("/ratings/fpi", {"year": Y2}), ("/ratings/srs", {"year": Y2}),
    ("/ratings/elo", {"year": Y2, "week": 6}), ("/ratings/elo", {"year": Y2, "preseason": "true"}),
    ("/plays/stats", {"year": Y2, "week": 1}),
    ("/plays/stats/types", {}),
    ("/draft/positions", {}),
    ("/venues", {}),
    # ---- second pass: the pass and rush detail is empty in 2014 and 2019. Which season does it start in? ----
    *[("/passing/players/season", {"year": y}) for y in range(2020, 2025)],
    *[("/rushing/players/season", {"year": y}) for y in range(2020, 2025)],
    *[("/passing/plays", {"year": y, "week": 5}) for y in range(2020, 2026)],
    *[("/rushing/plays", {"year": y, "week": 5}) for y in range(2020, 2026)],
    ("/talent", {"year": 2015}),
    ("/coaches/tenures", {"active": "true"}),
    ("/games/players", {"year": Y2, "week": 5}),
    ("/games/teams", {"year": Y0, "week": 5}),
    ("/stats/game/advanced", {"year": Y0}), ("/stats/game/havoc", {"year": Y0}), ("/drives", {"year": Y0}),
    ("/stats/player/season", {"year": Y0, "endWeek": 6}),
    ("/roster", {"year": Y0, "classification": "fcs"}),
    ("/recruiting/players", {"year": Y0, "classification": "JUCO"}),
]


def _flatten(row, prefix: str = "") -> dict:
    """Leaf values of a response row by dotted name. A list of dicts is described by its first element under `name[]`."""
    out = {}
    if not isinstance(row, dict):
        return {prefix or "value": row}
    for k, v in row.items():
        name = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, name + "."))
        elif isinstance(v, list):
            out[name + "[]"] = len(v) if v else None
            if v and isinstance(v[0], dict):
                out.update(_flatten(v[0], name + "[]."))
        else:
            out[name] = v
    return out


def describe(data) -> dict:
    """Aggregates only: row count, size, each field's share of rows with a value (and share non-zero for numbers)."""
    size = len(json.dumps(data, separators=(",", ":")))
    rows = data if isinstance(data, list) else [data]
    filled, nonzero, kinds = Counter(), Counter(), {}
    seasons = Counter()
    for r in rows:
        flat = _flatten(r)
        for k, v in flat.items():
            kinds.setdefault(k, type(v).__name__ if v is not None else None)
            if kinds[k] is None and v is not None:
                kinds[k] = type(v).__name__
            if v is not None and v != "":
                filled[k] += 1
                if isinstance(v, int | float) and not isinstance(v, bool) and v != 0:
                    nonzero[k] += 1
        for key in ("season", "year"):
            if isinstance(r, dict) and isinstance(r.get(key), int):
                seasons[r[key]] += 1
                break
    n = len(rows)
    fields = {k: {"type": kinds[k], "filled": round(filled[k] / n, 4) if n else None,
                  **({"nonzero": round(nonzero[k] / n, 4)} if kinds[k] in ("int", "float") and n else {})}
              for k in sorted(kinds)}
    return {"rows": n, "bytes": size, "at_a_round_count": n in CAPS, "list": isinstance(data, list),
            **({"seasons": {str(k): v for k, v in sorted(seasons.items())}} if seasons else {}), "fields": fields}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--max-calls", type=int, default=0)
    a = ap.parse_args()
    c = Client()
    need = [(e, p) for e, p in REQUESTS if not c.cached(e, p)]
    print(f"{len(REQUESTS)} requests, {len(need)} not cached")
    if a.estimate:
        return
    if len(need) > a.max_calls:
        raise SystemExit(f"needs {len(need)} calls; pass --max-calls {len(need)} or more")
    prior = json.loads(OUT.read_text(encoding="utf-8"))["requests"] if OUT.exists() else []
    failed = {(r["endpoint"], json.dumps(r["params"], sort_keys=True)): r for r in prior if r.get("status") != 200}
    res = []
    for e, p in REQUESTS:
        key = (e, json.dumps(p, sort_keys=True))
        rec = {"endpoint": e, "params": p}
        if key in failed and not c.cached(e, p):
            res.append(failed[key])            # a refused request is not asked twice
            continue
        try:
            data = c.get(e, p, completed=True)
            rec.update(status=200, **describe(data))
        except requests.HTTPError as err:
            rec.update(status=err.response.status_code, message=str(err.response.text)[:200])
        except PermissionError as err:
            rec.update(status=401, message=str(err)[:200])
        except BudgetExhausted as err:
            print(err)
            break
        res.append(rec)
        print(f"{rec['status']} {e} {p} rows={rec.get('rows')} bytes={rec.get('bytes')}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"seasons_probed": [Y0, Y1, Y2], "calls_made": c.calls, "calls_left": c.remaining,
                               "requests": res}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"calls made {c.calls}, left this month {c.remaining}; wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
