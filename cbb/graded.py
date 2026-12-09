"""The live record of the college basketball forecasts (CBB-PAGES-2): what the forecast ledger's resolved games say.

Every forecast here was written to the ledger before tip-off (cbb/ratings/freeze.py) and resolved from the final score;
nothing is graded that was not forecast live, and no game is left out once it is resolved. Each ledger line carries the
forecast margin with its 80% interval, the win probability, the total, and the margins of three baselines made the same
morning (the ratings alone, last season's ratings, home court), so the grading needs nothing but the ledger.

`document` is everything the page shows: one row per slice (all games, each month, conference and non-conference
games), the favorite's win probability against how often the favorite won, and the record day by day. Differences
between the forecast and a baseline carry a 90% interval from resampling game days (cbb/ratings/scoring.py), because
one day's games share that morning's ratings.

The closing line is an aggregate benchmark only (`market`): one pair of averages over the graded games that had a line.
Never a game's line, never beside an upcoming game.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from cbb.ratings import scoring as S

BASELINES = ("ratings", "prior", "home")
BINS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)          # the favorite's win probability
THIN = 50                                       # a slice under this many games is marked: its averages move a lot
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")


def frame(forecasts: list[dict], resolutions: list[dict]) -> pd.DataFrame:
    """One row per scored game forecast: the forecast, the baselines and the result. A resolution that is not
    `scored` (a voided forecast) is left out; `document` counts them."""
    made = {f["forecast_id"]: f for f in forecasts if f.get("target") == "home_margin" and f.get("entity_type") == "game"}
    rows = []
    for r in resolutions:
        f = made.get(r["forecast_id"])
        if f is None or r.get("status") != "scored":
            continue
        d = f["detail"]
        home, away = (int(x) for x in r["sample"].split("-"))
        if home - away != r["actual"]:
            raise ValueError(f"{r['forecast_id']}: the resolution's score {r['sample']} does not give its margin {r['actual']}")
        rows.append({"id": f["forecast_id"], "date": d["game_day"], "month": d["game_day"][:7], "type": d["game_type"], "neutral": bool(d["neutral"]),
                     "version": f["model_version"], "point": float(f["point"]), "lo80": float(f["lo80"]), "hi80": float(f["hi80"]),
                     "p_home": float(d["p_home"]), "total": float(d["total"]), "margin": float(r["actual"]), "points": float(home + away),
                     **{b: float(f["baselines"][b]) for b in BASELINES}})
    cols = ["id", "date", "month", "type", "neutral", "version", "point", "lo80", "hi80", "p_home", "total", "margin", "points", *BASELINES]
    return pd.DataFrame(rows, columns=cols).sort_values(["date", "id"], ignore_index=True)


def _r(v: float, n: int = 3) -> float:
    return round(float(v), n)


def _edge(d: pd.DataFrame, baseline: str) -> dict | None:
    """Baseline's miss minus the forecast's, in points (above zero: the forecast was closer), with a 90% interval from
    resampling game days. No interval from a single day."""
    a, b = (d["margin"] - d[baseline]).abs().to_numpy(), (d["margin"] - d["point"]).abs().to_numpy()
    if d["date"].nunique() < 2:
        return {"est": _r(np.mean(a - b)), "lo": None, "hi": None}
    x = S.by_date_diff(d, a, b)
    return {"est": _r(x["est"]), "lo": _r(x["ci90"][0]), "hi": _r(x["ci90"][1])}


def slice_row(d: pd.DataFrame, key: str, group: str, label: str) -> dict:
    """One slice's record. `fav_won` is how often the side the forecast gave more than an even chance won (a tied
    forecast counts as the home side); `p_fav` is the average chance the forecast gave that side."""
    home_fav = (d["p_home"] >= 0.5).to_numpy()
    p_fav = np.where(home_fav, d["p_home"], 1 - d["p_home"])
    won = np.where(home_fav, d["margin"] > 0, d["margin"] < 0)
    return {"key": key, "group": group, "label": label, "games": int(len(d)), "days": int(d["date"].nunique()), "thin": bool(len(d) < THIN),
            "mae": _r(S.mae(d, "point")), **{f"mae_{b}": _r(S.mae(d, b)) for b in BASELINES},
            **{f"edge_{b}": _edge(d, b) for b in BASELINES},
            "bias": _r((d["point"] - d["margin"]).mean()), "inside80": _r(((d["lo80"] <= d["margin"]) & (d["margin"] <= d["hi80"])).mean()),
            "fav_won": _r(won.mean()), "p_fav": _r(p_fav.mean()),
            "log_loss": _r(S.log_loss(d["p_home"].to_numpy(), (d["margin"] > 0).to_numpy(float))),
            "total_mae": _r((d["points"] - d["total"]).abs().mean())}


def calibration(d: pd.DataFrame) -> list[dict]:
    """Games grouped by the chance the forecast gave its favorite, with how often that side won."""
    home_fav = (d["p_home"] >= 0.5).to_numpy()
    p = np.where(home_fav, d["p_home"], 1 - d["p_home"])
    won = np.where(home_fav, d["margin"] > 0, d["margin"] < 0)
    out = []
    for lo, hi in zip(BINS[:-1], BINS[1:], strict=True):
        m = (p >= lo) & ((p < hi) | (hi == BINS[-1]))
        out.append({"lo": lo, "hi": hi, "games": int(m.sum()), "predicted": _r(p[m].mean()) if m.any() else None,
                    "won": _r(won[m].mean()) if m.any() else None})
    return out


def by_day(d: pd.DataFrame) -> list[dict]:
    """Each game day, and the record of every game through it (the running averages the page's chart draws)."""
    out, seen = [], []
    for date, g in d.groupby("date", sort=True):
        seen.append(g)
        a = pd.concat(seen)
        out.append({"date": date, "games": int(len(g)), "mae": _r(S.mae(g, "point")),
                    "to_date": {"games": int(len(a)), "mae": _r(S.mae(a, "point")), **{f"mae_{b}": _r(S.mae(a, b)) for b in BASELINES}}})
    return out


def market(d: pd.DataFrame, lines: pd.DataFrame | None) -> dict | None:
    """The closing spread against the forecast on the graded games that had one: two averages and their difference,
    nothing per game. `lines` is cbb/ratings/scoring.py `closing` (game_id, close_margin: the line's home margin)."""
    if lines is None or lines.empty:
        return None
    game = d["id"].str.rsplit("-", n=1).str[-1].astype("int64")
    line = game.map(lines.dropna(subset=["close_margin"]).drop_duplicates("game_id").set_index("game_id")["close_margin"])
    m = d.assign(line=line.to_numpy()).dropna(subset=["line"])
    if len(m) < THIN:
        return None
    back = _edge(m, "line")                          # the line's miss minus the forecast's
    flip = lambda v: None if v is None else -v      # noqa: E731
    return {"games": int(len(m)), "days": int(m["date"].nunique()), "share": _r(len(m) / len(d)),
            "mae_line": _r(S.mae(m, "line")), "mae": _r(S.mae(m, "point")),
            "forecast_minus_line": {"est": flip(back["est"]), "lo": flip(back["hi"]), "hi": flip(back["lo"])}}


def document(forecasts: list[dict], resolutions: list[dict], season: int, lines: pd.DataFrame | None = None) -> dict:
    d = frame(forecasts, resolutions)
    if d.empty:
        raise ValueError("no scored basketball forecasts in the ledger yet")
    slices = [slice_row(d, "all", "all", "All games")]
    for m, g in d.groupby("month", sort=True):
        slices.append(slice_row(g, m, "month", f"{MONTHS[int(m[5:]) - 1]} {m[:4]}"))
    for key, label in (("non-conference", "Non-conference games"), ("conference", "Conference games")):
        g = d[d["type"] == key]
        if len(g):
            slices.append(slice_row(g, key, "type", label))
    other = d[~d["type"].isin(["non-conference", "conference"])]
    if len(other):
        slices.append(slice_row(other, "other", "type", "Tournament and other games"))
    game = [f for f in forecasts if f.get("target") == "home_margin" and f.get("entity_type") == "game"]
    done = {r["forecast_id"] for r in resolutions}
    return {"season": season, "first": d["date"].min(), "through": d["date"].max(), "games": int(len(d)), "days": int(d["date"].nunique()),
            "forecasts": len(game), "pending": sum(f["forecast_id"] not in done for f in game),
            "voided": sum(r.get("status") != "scored" for r in resolutions), "versions": sorted(d["version"].unique()),
            "thin": THIN, "interval": 0.8, "slices": slices, "calibration": calibration(d), "by_day": by_day(d), "market": market(d, lines)}


def check(doc: dict) -> None:
    """What must hold of the document whatever the games were."""
    s = {x["key"]: x for x in doc["slices"]}
    if s["all"]["games"] != doc["games"] or doc["games"] + doc["pending"] + doc["voided"] != doc["forecasts"]:
        raise ValueError("graded: the counts do not add up (games, pending, voided, forecasts)")
    for group in ("month", "type"):
        if sum(x["games"] for x in doc["slices"] if x["group"] == group) != doc["games"]:
            raise ValueError(f"graded: the {group} slices do not add up to every game")
    if sum(c["games"] for c in doc["calibration"]) != doc["games"] or doc["by_day"][-1]["to_date"]["games"] != doc["games"]:
        raise ValueError("graded: the calibration bins or the running record do not cover every game")
    if not math.isclose(doc["by_day"][-1]["to_date"]["mae"], s["all"]["mae"], abs_tol=1e-9):
        raise ValueError("graded: the running record does not end at the overall record")
