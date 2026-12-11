"""This winter's free-agent hitters: results (wOBA) against contact quality (xwOBA), with a history test.

Inputs: data/raw/free_agents_SEASON.parquet (pull_free_agents.py; a dated snapshot of MLB's list) and the MLB Statcast
files for FIRST_SEASON..SEASON (regular season only).

Season lines, per hitter: wOBA = the sum of Statcast's woba_value over its woba_denom (plate appearances that count for
wOBA), with reaching on an error counted as an out (Statcast's woba_value gives it a single's 0.9). xwOBA = the same
with each batted ball's estimated_woba_using_speedangle in place of its result (strikeouts, walks and hit-by-pitches
keep their value), Baseball Savant's definition. Both come from the pitch file's own values, so they share one scale.
`check` compares them with Savant's expected-statistics leaderboard (hitters with MIN_PA+): xwOBA must agree within
0.003 for 95% of hitters, and wOBA must rank hitters as Savant's does (rank correlation 0.99+). Savant's wOBA runs a
few thousandths lower on average (Dec 11 2026: plate-appearance counts and weights differ slightly; not resolved),
which is why every gap below is measured from the season's league gap: a constant offset cancels.

History test, decided before any next-season outcome was read (Dec 11 2026):
  pairs     every hitter with MIN_PA+ in season t and t+1, t = FIRST_SEASON..SEASON-1
  gap       wOBA minus xwOBA in t, less the league's (all regular-season plate appearances; amended Dec 11 before
            any next-season outcome was read, after the Savant check); "trailed" at or below -GAP, "ahead" at or above +GAP, "close" between. GAP is
            1.5 standard deviations of the gap over the pairs' first seasons, rounded to 0.005 (as the pitcher
            article's 15 RV+ points is 1.5 standard deviations)
  outcome   the change in wOBA from t to t+1, each season's wOBA measured from that season's league wOBA (all
            regular-season plate appearances), so a change in the run environment is not read as a hitter's
  measures  each group's mean change, and the share of its gap recovered (mean change over mean gap, sign flipped);
            next season's wOBA (from league) on last season's wOBA and xwOBA together, each coefficient
  intervals 90%, BOOT resamples of hitters (a hitter's pairs move together), fixed seed
Each free agent's xwOBA and gap carry a 90% interval from BOOT resamples of his games.

Writes baseball/free_agents/output/hitters.json. Deterministic.

    python baseball/free_agents/hitters.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sparvi.config import RAW, ROOT, baseball

CFG = baseball()
OUT = ROOT / "baseball" / "free_agents" / "output"
FIRST_SEASON = 2021
MIN_PA = 200
BOOT, SEED = 1000, 5
NOT_FREE = {"club option exercised", "claimed off waivers", "claimed off waivers."}
COLS = ["game_pk", "game_type", "batter", "events", "woba_value", "woba_denom", "estimated_woba_using_speedangle", "type"]


def pa_rows(season: int) -> pd.DataFrame:
    """The season's plate appearances that count for wOBA, with their value and expected value."""
    d = pd.read_parquet(RAW / f"statcast_mlb_{season}.parquet", columns=COLS)
    d = d[(d["game_type"] == "R") & (d["woba_denom"].fillna(0) > 0)].copy()
    est = d["estimated_woba_using_speedangle"]
    bip = d["type"].eq("X") & est.notna()
    # Statcast values reaching on an error as a single (0.9); wOBA, and Savant's leaderboard, count it as an out.
    d["value"] = d["woba_value"].fillna(0.0).astype(float).where(d["events"] != "field_error", 0.0)
    d["xvalue"] = np.where(bip, est.astype(float), d["value"])
    d["denom"] = d["woba_denom"].astype(float)
    d["season"] = season
    return d[["season", "game_pk", "batter", "value", "xvalue", "denom"]]


def lines(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby(["season", "batter"])[["value", "xvalue", "denom"]].sum()
    out = pd.DataFrame({"pa": g["denom"], "woba": g["value"] / g["denom"], "xwoba": g["xvalue"] / g["denom"]})
    return out.reset_index()


def check(season_lines: pd.DataFrame, savant_csv: Path) -> dict:
    """Our wOBA and xwOBA against Savant's leaderboard (hitters with MIN_PA+)."""
    s = pd.read_csv(savant_csv, encoding="utf-8-sig").rename(columns={"player_id": "batter"})
    m = season_lines[season_lines["pa"] >= MIN_PA].merge(s[["batter", "woba", "est_woba"]], on="batter", how="inner")
    dw, dx = m["woba_x"] - m["woba_y"], m["xwoba"] - m["est_woba"]
    out = {"hitters": int(len(m)), "woba_mean_diff": round(float(dw.mean()), 4), "woba_max_abs": round(float(dw.abs().max()), 4),
           "woba_rank_corr": round(float(m["woba_x"].rank().corr(m["woba_y"].rank())), 4),
           "xwoba_mean_diff": round(float(dx.mean()), 4), "xwoba_p95_abs": round(float(dx.abs().quantile(0.95)), 4),
           "xwoba_max_abs": round(float(dx.abs().max()), 4)}
    out["passes"] = bool(out["xwoba_p95_abs"] <= 0.003 and out["woba_rank_corr"] >= 0.99)
    return out


def _cluster_boot(ids: np.ndarray, rng: np.random.Generator, stat, boot: int = BOOT) -> list[float]:
    codes, uniq = pd.factorize(ids)
    members = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    draws = []
    for _ in range(boot):
        pick = np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))])
        draws.append(stat(pick))
    return [round(float(v), 4) for v in np.nanpercentile(draws, [5, 95])]


def history(all_lines: pd.DataFrame, league: dict[int, float], league_gap: dict[int, float], rng: np.random.Generator) -> dict:
    q = all_lines[all_lines["pa"] >= MIN_PA].copy()
    q["woba_rel"] = q["woba"] - q["season"].map(league)
    q["xwoba_rel"] = q["xwoba"] - q["season"].map(league)
    nxt = q.assign(season=q["season"] - 1)[["season", "batter", "woba_rel"]].rename(columns={"woba_rel": "next_rel"})
    p = q[q["season"] < CFG.season].merge(nxt, on=["season", "batter"], how="inner")
    p["gap"] = p["woba"] - p["xwoba"] - p["season"].map(league_gap)
    p["change"] = p["next_rel"] - p["woba_rel"]
    gap_rule = round(round(1.5 * float(p["gap"].std()) / 0.005) * 0.005, 3)
    out = {"min_pa": MIN_PA, "first_season": FIRST_SEASON, "last_season": int(CFG.season), "pairs": int(len(p)),
           "hitters": int(p["batter"].nunique()), "gap": gap_rule, "gap_sd": round(float(p["gap"].std()), 4), "groups": {}}
    gap, change, ids = p["gap"].to_numpy(), p["change"].to_numpy(), p["batter"].to_numpy()
    for name, mask in (("trailed", gap <= -gap_rule), ("ahead", gap >= gap_rule), ("close", np.abs(gap) < gap_rule)):
        g_, c_, i_ = gap[mask], change[mask], ids[mask]
        out["groups"][name] = {
            "n": int(mask.sum()), "gap": round(float(g_.mean()), 4), "change": round(float(c_.mean()), 4),
            "change_ci90": _cluster_boot(i_, rng, lambda k, c_=c_: c_[k].mean()),
            "recovered": round(float(-c_.mean() / g_.mean()), 3),
            "recovered_ci90": _cluster_boot(i_, rng, lambda k, c_=c_, g_=g_: -c_[k].mean() / g_[k].mean())}
    X = np.column_stack([np.ones(len(p)), p["woba_rel"], p["xwoba_rel"]])
    y = p["next_rel"].to_numpy()
    fit = lambda k: np.linalg.lstsq(X[k], y[k], rcond=None)[0]  # noqa: E731
    b = fit(np.arange(len(p)))
    out["coef_woba"], out["coef_xwoba"] = round(float(b[1]), 3), round(float(b[2]), 3)
    out["coef_woba_ci90"] = _cluster_boot(ids, rng, lambda k: fit(k)[1])
    out["coef_xwoba_ci90"] = _cluster_boot(ids, rng, lambda k: fit(k)[2])
    by_pair = {}
    for s, z in p.groupby("season"):
        zg = z["gap"].to_numpy()
        by_pair[f"{s}-{s + 1}"] = {k: {"n": int(m.sum()), "change": round(float(z["change"].to_numpy()[m].mean()), 4)}
                                   for k, m in (("trailed", zg <= -gap_rule), ("ahead", zg >= gap_rule))}
    out["by_pair"] = by_pair
    return out


def main() -> None:
    seasons = range(FIRST_SEASON, int(CFG.season) + 1)
    rows = pd.concat([pa_rows(s) for s in seasons], ignore_index=True)
    league = {int(s): float(g["value"].sum() / g["denom"].sum()) for s, g in rows.groupby("season")}
    league_gap = {int(s): float((g["value"].sum() - g["xvalue"].sum()) / g["denom"].sum()) for s, g in rows.groupby("season")}
    all_lines = lines(rows)
    savant = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    checks = {}
    if savant:
        for s in (int(CFG.season) - 1, int(CFG.season)):
            checks[str(s)] = check(all_lines[all_lines["season"] == s], savant / f"xs_{s}.csv")
            assert checks[str(s)]["passes"], f"{s}: wOBA or xwOBA differs from Savant's: {checks[str(s)]}"
    rng = np.random.default_rng(SEED)
    hist = history(all_lines, league, league_gap, rng)

    fa = pd.read_parquet(RAW / f"free_agents_{CFG.season}.parquet")
    pulled = str(fa["pulled_on"].iloc[0])
    note = fa["notes"].fillna("").str.lower().str.strip()
    # Not free: an exercised club option, a waiver claim, or a trade (MLB's list records trades of listed players too).
    fa = fa[(fa["position_type"] != "Pitcher") & ~note.isin(NOT_FREE) & ~note.str.startswith("traded")]
    cur = rows[rows["season"] == int(CFG.season)]
    cur = cur[cur["batter"].isin(fa["player_id"])]
    txt = lambda v: None if pd.isna(v) else str(v)  # noqa: E731
    out_rows = []
    for r in fa.sort_values("player_id").itertuples():
        d = cur[cur["batter"] == r.player_id]
        if d["denom"].sum() < MIN_PA:
            continue
        g = d.groupby("game_pk", sort=True)[["value", "xvalue", "denom"]].sum().to_numpy()
        pick = rng.integers(0, len(g), (BOOT, len(g)))
        s = g[pick].sum(axis=1)                                          # BOOT x (value, xvalue, denom)
        lg = league_gap[int(CFG.season)]
        xw, gp = s[:, 1] / s[:, 2], (s[:, 0] - s[:, 1]) / s[:, 2] - lg
        woba, xwoba = d["value"].sum() / d["denom"].sum(), d["xvalue"].sum() / d["denom"].sum()
        gap = woba - xwoba - lg
        out_rows.append({
            "id": int(r.player_id), "name": r.name, "position": r.position, "from_team": txt(r.from_team), "to_team": txt(r.to_team),
            "date_signed": txt(r.date_signed), "notes": txt(r.notes), "pa": int(d["denom"].sum()), "games": int(len(g)),
            "woba": round(float(woba), 3), "xwoba": round(float(xwoba), 3),
            "xwoba_lo": round(float(np.percentile(xw, 5)), 3), "xwoba_hi": round(float(np.percentile(xw, 95)), 3),
            "gap": round(float(gap), 3), "gap_lo": round(float(np.percentile(gp, 5)), 3), "gap_hi": round(float(np.percentile(gp, 95)), 3),
            "flag": "trailed" if gap <= -hist["gap"] else "ahead" if gap >= hist["gap"] else None})
    out_rows.sort(key=lambda x: -x["xwoba"])
    res = {"season": int(CFG.season), "pulled_on": pulled, "min_pa": MIN_PA, "boot": BOOT, "seed": SEED,
           "league_woba": {str(k): round(v, 4) for k, v in league.items()},
           "league_gap": {str(k): round(v, 4) for k, v in league_gap.items()}, "savant_check": checks,
           "n_list_hitters": int(len(fa)), "history": hist, "hitters": out_rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hitters.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"savant_check": checks, "history": {k: v for k, v in hist.items() if k != "by_pair"}}, indent=1))
    print(f"{len(out_rows)} free-agent hitters with {MIN_PA}+ PA in {CFG.season} (list as of {pulled}); "
          f"{sum(1 for x in out_rows if not x['to_team'])} unsigned")


if __name__ == "__main__":
    main()
