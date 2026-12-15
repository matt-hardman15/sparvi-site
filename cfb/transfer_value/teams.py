"""What a transfer class buys a team (TV-1): how a team's incoming and outgoing transfers, its high school recruiting and
its budget go with its rating, and which programs' transfers win roles.

    python -m cfb.transfer_value.teams [--budgets FILE]      # writes cfb/transfer_value/output/teams.json (aggregates only)

One row per FBS team and season, 2022 on (the season a class plays in). Outcome: the published power rating at the end of
the season. Each class is scored the same way: the sum of its 25 highest ratings above 0.80 (an unrated player adds
nothing), then standardized within its season, because the portal and the share of it that is rated grew every year.

  in, out    the transfers a team added and the players it lost to the portal before that season
  hs_prior3  the three high school classes before that season's: the roster's upperclassmen as recruits
  hs_new     that season's high school class

Seasons are split once: FIT is where relations are estimated, CHECK is where forecasts made from them are scored. The
current season is in CHECK as it stands (its bowl games are not played when this is first run).

What is measured, and what is not. These are associations: good programs recruit well, lose good players and sign good
ones. Controlling for last season's rating asks the narrower question of who improved, and the forecast test asks the
practical one: knowing last season's rating, does knowing the class make the forecast of this season's better?

Programs (the last part) uses the research table of past offensive skill transfers (quarterbacks, backs, receivers, tight
ends, 2021 on): whether each won a role in his first season, against the rate for players like him (position, level
moved to, rating tier). That table stays private; only team totals are written. Budgets: the team table is a
publisher's and stays private too (collect.py); only the correlations over all its teams are written.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sparvi.config import RAW, ROOT

OUT = ROOT / "cfb" / "transfer_value" / "output" / "teams.json"
SITE = ROOT / "site" / "data" / "cfb"
BUDGETS = RAW / "cfb" / "transfer_value" / "team_budgets.csv"
FIT, CHECK = [2022, 2023, 2024], [2025, 2026]
FLOOR, TOP_N = 0.80, 25
BOOT, SEED = 2000, 7
POWER = {"SEC", "Big Ten", "Big 12", "ACC", "Pac-12"}       # the Pac-12 through 2023; in later seasons its two teams are not counted
SIZE_BINS = [(0, 7), (8, 14), (15, 21), (22, 29), (30, 99)]
CLASSES = ["in", "out", "hs_prior3", "hs_new"]
MIN_HALF = 5                                                 # skill transfers in each half for a program's carry-over row
BUDGET_NAMES = {"Michigan St.": "Michigan State", "Mississippi St.": "Mississippi State", "Oklahoma St.": "Oklahoma State", "Pitt": "Pittsburgh"}


def score(ratings: pd.Series) -> float:
    v = np.sort(np.clip(ratings.dropna().to_numpy(float) - FLOOR, 0, None))[::-1][:TOP_N]
    return float(v.sum())


def ratings(site=SITE) -> pd.DataFrame:
    rows = []
    for f in sorted(site.glob("team_week_????.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        for t in d["teams"]:
            p = t["series"]["all"].get("power")
            if p and p[-1] is not None:
                rows.append({"season": int(d["season"]), "team": t["id"], "conf": t["conf"], "power": float(p[-1])})
    return pd.DataFrame(rows)


def is_power(conf: pd.Series, season: pd.Series, team: pd.Series) -> pd.Series:
    return (conf.isin(POWER) & ~((conf == "Pac-12") & (season > 2023))) | (team == "Notre Dame")


def team_seasons(rt: pd.DataFrame, portal: dict[int, pd.DataFrame], recruits: dict[int, pd.DataFrame], seasons: list[int]) -> pd.DataFrame:
    """The table every part reads. portal[s]: the entries who transfer into season s; recruits[y]: the class of year y."""
    out = []
    for s in seasons:
        po = portal[s]
        inc = po[po["destination"].notna()]
        cur = rt[rt["season"] == s].set_index("team")
        x = cur.join(rt[rt["season"] == s - 1].set_index("team")["power"].rename("prev"), how="inner")
        x["in_n"] = inc.groupby("destination").size()
        x["in_rated"] = inc.groupby("destination")["rating"].count()
        x["out_n"] = po.groupby("origin").size()
        x["in"] = inc.groupby("destination")["rating"].apply(score)
        x["out"] = po.groupby("origin")["rating"].apply(score)
        hs = {y: recruits[y][recruits[y]["committedTo"].notna()].groupby("committedTo")["rating"].apply(score) for y in range(s - 3, s + 1)}
        x["hs_new"] = hs[s]
        x["hs_prior3"] = sum(hs[y].reindex(x.index).fillna(0) for y in range(s - 3, s))
        x = x.fillna({c: 0 for c in ["in_n", "in_rated", "out_n", *CLASSES]}).reset_index()
        for c in CLASSES:
            sd = x[c].std()
            x[f"z_{c}"] = (x[c] - x[c].mean()) / (sd if sd else 1.0)
        x["power4"] = is_power(x["conf"], x["season"], x["team"])
        out.append(x)
    return pd.concat(out, ignore_index=True)


def _fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(np.c_[np.ones(len(X)), X], y, rcond=None)[0]


def _resid(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    return y - np.c_[np.ones(len(X)), X] @ _fit(X, y)


def boot_teams(d: pd.DataFrame, stat, n: int = BOOT, seed: int = SEED) -> list[float]:
    """A 90% interval resampling teams (a team's seasons stay together)."""
    rng = np.random.default_rng(seed)
    groups = [np.asarray(ix) for _, ix in sorted(d.groupby("team").indices.items())]
    num = d.select_dtypes("number")
    cols = {c: num[c].to_numpy(float) for c in num}              # plain arrays: thousands of draws of a frame are slow
    draws = []
    for _ in range(n):
        ix = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        draws.append(stat(pd.DataFrame({c: v[ix] for c, v in cols.items()}, copy=False)))
    lo, hi = np.percentile(np.asarray(draws, float), [5, 95], axis=0)
    return [np.round(lo, 3).tolist(), np.round(hi, 3).tolist()]


def relation(d: pd.DataFrame) -> dict:
    """Each class's correlation with the rating, alone and given last season's rating; and all four together."""
    def stats(q: pd.DataFrame) -> list[float]:
        y, prev = q["power"].to_numpy(float), q[["prev"]].to_numpy(float)
        ry = _resid(y, prev)
        v = []
        for c in CLASSES:
            z = q[f"z_{c}"].to_numpy(float)
            v += [float(np.corrcoef(z, y)[0, 1]), float(np.corrcoef(_resid(z, prev), ry)[0, 1])]
        b = _fit(q[["prev", *[f"z_{c}" for c in CLASSES]]].to_numpy(float), y)
        g = dict(zip(CLASSES, v[1::2], strict=True))
        z = dict(zip(CLASSES, b[2:], strict=True))
        return v + b[1:].tolist() + [g["hs_prior3"] - g["in"], z["hs_prior3"] - z["in"]]
    est, (lo, hi) = stats(d), boot_teams(d, stats)
    out = {"team_seasons": int(len(d)), "teams": int(d["team"].nunique())}
    for i, c in enumerate(CLASSES):
        out[c] = {"r": round(est[2 * i], 3), "r_ci90": [lo[2 * i], hi[2 * i]], "r_given_prev": round(est[2 * i + 1], 3), "r_given_prev_ci90": [lo[2 * i + 1], hi[2 * i + 1]],
                  "points_per_sd": round(float(est[9 + i]), 2), "points_per_sd_ci90": [lo[9 + i], hi[9 + i]]}
    out["hs_minus_in"] = {"r_given_prev": round(est[-2], 3), "r_given_prev_ci90": [lo[-2], hi[-2]], "points_per_sd": round(float(est[-1]), 2), "points_per_sd_ci90": [lo[-1], hi[-1]]}
    out["prev_per_point"] = {"est": round(est[8], 3), "ci90": [lo[8], hi[8]]}
    return out


MODELS = {"last": ["prev"], "last_hs": ["prev", "z_hs_prior3", "z_hs_new"], "last_portal": ["prev", "z_in", "z_out"],
          "all": ["prev", "z_hs_prior3", "z_hs_new", "z_in", "z_out"]}


def forecast(fit: pd.DataFrame, check: pd.DataFrame) -> dict:
    """Mean absolute error on `check` of each model fitted on `fit`, and each one's gain over last season's rating alone."""
    y = check["power"].to_numpy(float)
    err = {}
    for name, cols in MODELS.items():
        b = _fit(fit[cols].to_numpy(float), fit["power"].to_numpy(float))
        err[name] = np.abs(y - np.c_[np.ones(len(check)), check[cols].to_numpy(float)] @ b)
    e = pd.DataFrame(err).assign(team=check["team"].to_numpy())
    out = {"team_seasons": int(len(check)), "mae": {k: round(float(e[k].mean()), 3) for k in MODELS}}
    for k in ("last_hs", "last_portal", "all"):
        lo, hi = boot_teams(e, lambda q, k=k: float((q[k] - q["last"]).mean()))
        out[f"{k}_vs_last"] = {"est": round(float((e[k] - e["last"]).mean()), 3), "ci90": [lo, hi]}
    lo, hi = boot_teams(e, lambda q: float((q["all"] - q["last_hs"]).mean()))
    out["all_vs_last_hs"] = {"est": round(float((e["all"] - e["last_hs"]).mean()), 3), "ci90": [lo, hi]}
    return out


def by_size(d: pd.DataFrame) -> list[dict]:
    """Rating against what last season's rating and the season predict, by how many transfers a team added."""
    X = np.c_[d[["prev"]].to_numpy(float), pd.get_dummies(d["season"], drop_first=True).to_numpy(float)]
    q = d.assign(res=_resid(d["power"].to_numpy(float), X))
    out = []
    for lo, hi in SIZE_BINS:
        g = q[(q["in_n"] >= lo) & (q["in_n"] <= hi)]
        if len(g) < 10:
            continue
        ci = boot_teams(g, lambda z: float(z["res"].mean()))
        out.append({"from": lo, "to": hi, "team_seasons": int(len(g)), "mean_in": round(float(g["in_n"].mean()), 1),
                    "points": round(float(g["res"].mean()), 2), "ci90": ci})
    return out


def programs(skill: pd.DataFrame, min_half: int = MIN_HALF) -> tuple[list[dict], dict]:
    """Per program: its skill transfers who won a role, against the rate for players like them; and whether a program's
    first two seasons of that say anything about its next two."""
    s = skill[skill["fbs"] & skill["team_to"].notna()].copy()
    s["won"] = s["won_role"].astype(float)
    s["tier"] = np.where(s["rating"].isna(), "unrated", np.where(s["rating"] >= 0.88, "high", "rated"))
    cell = ["position", "dest_tier", "tier"]
    s["exp"] = s.groupby(cell)["won"].transform("mean")
    seasons = sorted(s["transfer_season"].unique())
    half = seasons[len(seasons) // 2]
    rows = []
    for team, g in s.groupby("team_to"):
        n, won, exp = len(g), float(g["won"].sum()), float(g["exp"].sum())
        rows.append({"team": team, "n": int(n), "won": int(won), "expected": round(exp, 1), "rate": round(won / n, 3),
                     "above": round((won - exp) / n, 3)})
    a = s[s["transfer_season"] < half].groupby("team_to").agg(n=("won", "size"), d=("won", "mean"), e=("exp", "mean"))
    b = s[s["transfer_season"] >= half].groupby("team_to").agg(n=("won", "size"), d=("won", "mean"), e=("exp", "mean"))
    j = a.add_suffix("_a").join(b.add_suffix("_b"), how="inner")
    j = j[(j["n_a"] >= min_half) & (j["n_b"] >= min_half)].reset_index().rename(columns={"team_to": "team"})
    j["x"], j["y"] = j["d_a"] - j["e_a"], j["d_b"] - j["e_b"]
    r = lambda q: float(np.corrcoef(q["x"], q["y"])[0, 1])  # noqa: E731
    lo, hi = boot_teams(j, r)
    carry = {"programs": int(len(j)), "first": [int(seasons[0]), int(half - 1)], "second": [int(half), int(seasons[-1])], "r": round(r(j), 3), "ci90": [lo, hi],
             "min_each_half": min_half, "players": int(len(s)), "base_rate": round(float(s["won"].mean()), 3)}
    return sorted(rows, key=lambda r: (-(r["won"] - r["expected"]), r["team"])), carry


def budgets(rt: pd.DataFrame, season: int, path: Path = BUDGETS) -> dict:
    """The published budget estimates against the rating that season and the one before (one season; estimates)."""
    with open(path, encoding="utf-8", newline="") as f:
        b = pd.DataFrame([{"team": BUDGET_NAMES.get(r["team"], r["team"]), "mid": (int(r["low"]) + int(r["high"])) / 2e6}
                          for r in csv.DictReader(f) if int(r["season"]) == season])
    cur = rt[rt["season"] == season].set_index("team")["power"]
    prev = rt[rt["season"] == season - 1].set_index("team")["power"].rename("prev")
    d = b.set_index("team").join(cur, how="inner").join(prev, how="inner").reset_index()

    def stats(q: pd.DataFrame) -> list[float]:
        x, y, p = (q[c].to_numpy(float) for c in ("mid", "power", "prev"))
        return [float(np.corrcoef(x, y)[0, 1]), float(np.corrcoef(x, p)[0, 1]), float(np.corrcoef(_resid(x, p[:, None]), _resid(y, p[:, None]))[0, 1]),
                float(np.polyfit(x, y, 1)[0] * 10), float(_fit(np.c_[p, x], y)[2] * 10)]
    est, (lo, hi) = stats(d), boot_teams(d, stats)
    names = ["r", "r_with_last", "r_given_last", "points_per_10m", "points_per_10m_given_last"]
    return {"season": season, "teams": int(len(d)), "unmatched": sorted(set(b["team"]) - set(d["team"])),
            **{n: {"est": round(est[i], 3), "ci90": [lo[i], hi[i]]} for i, n in enumerate(names)}}


def main(budget_file: Path = BUDGETS) -> dict:
    rt = ratings()
    seasons = [*FIT, *CHECK]
    portal = {s: pd.read_parquet(RAW / "cfb" / "players" / f"portal_{s}.parquet") for s in seasons}
    recruits = {y: pd.read_parquet(RAW / "cfb" / "players" / f"recruits_{y}.parquet") for y in range(min(seasons) - 3, max(seasons) + 1)}
    d = team_seasons(rt, portal, recruits, seasons)
    fit, check = d[d["season"].isin(FIT)], d[d["season"].isin(CHECK)]
    rows, carry = programs(pd.read_parquet(RAW / "cfb" / "research" / "fit_rows.parquet"))
    last = d[d["season"] == max(seasons)]
    weeks = json.loads((SITE / f"team_week_{max(seasons)}.json").read_text(encoding="utf-8"))["weeks"]
    res = {
        "seasons": {"fit": FIT, "check": CHECK, "current": max(seasons), "current_through_week": int(weeks[-1])},
        "score": {"floor": FLOOR, "top_n": TOP_N}, "boot": BOOT, "seed": SEED,
        "classes": [{"season": int(s), "teams": int(len(g)), "in_n": round(float(g["in_n"].mean()), 1), "in_rated": round(float(g["in_rated"].mean()), 1),
                     "out_n": round(float(g["out_n"].mean()), 1)} for s, g in d.groupby("season")],
        "relation": {"fbs": {"fit": relation(fit), "check": relation(check), "all": relation(d)},
                     "power4": {"fit": relation(fit[fit["power4"]]), "check": relation(check[check["power4"]]), "all": relation(d[d["power4"]])}},
        "forecast": {"fbs": forecast(fit, check), "power4": forecast(fit[fit["power4"]], check[check["power4"]])},
        "size": {"fbs": by_size(d), "power4": by_size(d[d["power4"]])},
        "programs": {"carry": carry, "rows": rows},
        "budget": budgets(rt, max(seasons), budget_file),
        "teams": [{"team": r.team, "conf": r.conf, "power4": bool(r.power4), "power": round(r.power, 1), "prev": round(r.prev, 1), "in_n": int(r.in_n), "out_n": int(r.out_n),
                   "in": round(r.z_in, 2), "out": round(r.z_out, 2), "hs_prior3": round(r.z_hs_prior3, 2)} for r in last.sort_values("team").itertuples()],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", type=Path, default=BUDGETS)
    r = main(ap.parse_args().budgets)
    print(json.dumps(r["seasons"]), json.dumps(r["classes"]))
    for scope in ("fbs", "power4"):
        for part in ("fit", "check", "all"):
            x = r["relation"][scope][part]
            print(scope, part, x["team_seasons"], {c: (x[c]["r_given_prev"], x[c]["r_given_prev_ci90"], x[c]["points_per_sd"], x[c]["points_per_sd_ci90"]) for c in CLASSES}, "hs-in", x["hs_minus_in"])
        print(scope, "forecast", json.dumps(r["forecast"][scope]))
        print(scope, "size", json.dumps(r["size"][scope]))
    print("carry", json.dumps(r["programs"]["carry"]))
    print("top", [(x["team"], x["n"], x["won"], x["expected"]) for x in r["programs"]["rows"][:6]])
    print("budget", json.dumps({k: v for k, v in r["budget"].items() if k != "rows"}))
