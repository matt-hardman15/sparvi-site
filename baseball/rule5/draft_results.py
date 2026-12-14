"""The Rule 5 draft's selections, from the MLB Stats API's transactions (M2 draft-day check).

    uv run python baseball/rule5/draft_results.py            # the draft date in sparvi.toml
    uv run python baseball/rule5/draft_results.py --check    # compare with the committed file, write nothing

Writes baseball/rule5/draft_results.csv (committed, like validation_list.csv: a short list of public transactions, one
row per player selected): player_id, name, phase ("MLB" or "AAA", the phase the transaction names), from_org, to_org,
draft_date.
Run once, the day after the draft. The export marks the board's players from it and stops if the article's sentence
about the draft no longer matches it.

`marks` and `summary` are what the export uses; they read only the committed file.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "draft_results.csv"
COLUMNS = ["player_id", "name", "phase", "from_org", "to_org", "draft_date"]
PHASES = {"R5": "MLB", "R5M": "AAA"}        # the API's transaction type -> the phase


def load(path: Path = RESULTS) -> pd.DataFrame:
    """The committed selections; an empty table before a draft has been recorded."""
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path, dtype={"player_id": int, "name": str, "phase": str, "from_org": str, "to_org": str, "draft_date": str})
    if list(df.columns) != COLUMNS:
        raise ValueError(f"{path.name}: columns {list(df.columns)}, expected {COLUMNS}")
    if df["player_id"].duplicated().any():
        raise ValueError(f"{path.name}: a player is listed twice")
    if df["draft_date"].nunique() > 1:
        raise ValueError(f"{path.name}: more than one draft date")
    if not df["phase"].isin(PHASES.values()).all():
        raise ValueError(f"{path.name}: a phase is not one of {sorted(PHASES.values())}")
    return df


def marks(board: pd.DataFrame, picks: pd.DataFrame) -> pd.DataFrame:
    """The board with `drafted_by` (the selecting club, or None) and `drafted_phase`. `org` stays the club that left
    the player unprotected: the board is the pool as it stood before the draft."""
    m = picks.set_index("player_id")
    out = board.copy()
    out["drafted_by"] = [m["to_org"].get(i) for i in out["player_id"]]
    out["drafted_phase"] = [m["phase"].get(i) for i in out["player_id"]]
    wrong = out[out["drafted_by"].notna() & (out["drafted_by"] == out["org"])]
    if len(wrong):
        raise ValueError(f"Rule 5 draft: {wrong['name'].iloc[0]} is listed as selected by the club he was already with")
    return out


def summary(picks: pd.DataFrame, pitchers: pd.DataFrame, hitters: pd.DataFrame) -> dict:
    """Counts for meta.json: the draft's date, selections by phase, and how many of them were on the board."""
    on = lambda b: int(b["player_id"].isin(picks["player_id"]).sum())  # noqa: E731
    return {"date": picks["draft_date"].iloc[0] if len(picks) else None,
            "mlb": int((picks["phase"] == "MLB").sum()), "aaa": int((picks["phase"] == "AAA").sum()),
            "board_pitchers": on(pitchers), "board_hitters": on(hitters)}


def pull(day: str) -> pd.DataFrame:
    import requests

    api = "https://statsapi.mlb.com/api/v1"
    get = lambda path, **q: requests.get(f"{api}{path}", params=q, timeout=60).json()  # noqa: E731
    orgs = {t["id"]: t["abbreviation"] for t in get("/teams", sportId=1, season=day[:4])["teams"]}
    rows = []
    for t in get("/transactions", startDate=day, endDate=day)["transactions"]:
        if t.get("typeCode") not in PHASES:
            continue
        a, b = (t.get("fromTeam") or {}).get("id"), (t.get("toTeam") or {}).get("id")
        if a not in orgs or b not in orgs:
            raise SystemExit(f"a selection names a club that is not an MLB club: {t.get('description')}")
        rows.append({"player_id": int(t["person"]["id"]), "name": t["person"]["fullName"], "phase": PHASES[t["typeCode"]],
                     "from_org": orgs[a], "to_org": orgs[b], "draft_date": day})
    return pd.DataFrame(rows, columns=COLUMNS).sort_values("player_id").reset_index(drop=True)


def main() -> None:
    sys.path.insert(0, str(HERE.parents[1]))
    from sparvi.config import section

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare the API with the committed file; write nothing")
    args = ap.parse_args()
    day = section("baseball", "rule5")["draft_date"]
    df = pull(day)
    print(f"{day}: {len(df)} selections ({df['phase'].value_counts().to_dict()})")
    if args.check:
        same = df.equals(load())
        print("matches the committed file" if same else "differs from the committed file")
        raise SystemExit(0 if same else 1)
    df.to_csv(RESULTS, index=False, lineterminator="\n")
    print(f"wrote {RESULTS.relative_to(HERE.parents[1]).as_posix()}")


if __name__ == "__main__":
    main()
