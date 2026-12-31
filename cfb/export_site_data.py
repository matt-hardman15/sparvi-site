"""Write everything the college football pages read: site/data/cfb/*.json and site/_generated/cfb.yml.

The only writer of CFB site data. Aggregates only: team x week, team x game, and team x season rows,
never plays and never raw CFBD responses (the API terms rule out redistributing raw data). Betting
lines appear only as aggregate accuracy numbers in the method text, never per game.

Inputs: the football dbt database (cfb_team_week, cfb_team_games), cfb/adjusted_ratings/output
(adjusted ratings, the power rating, metrics.json), cfb/loss_cost/output, and data/raw/cfb (FBS teams,
polls, this week's schedule).
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from backtest.gate import require_passing
from cfb.title_loss.games import by_schedule as title_games_by_schedule
from football.common.filters import CFB_GARBAGE_MARGIN
from sparvi.config import RAW, ROOT, cfb
from sparvi.io import SchemaError, StaleProse, write_json, write_numbers

CFG = cfb()

# Publish gate (PLAN-backtest §6): each model's output ships only with a passing backtest for this
# exact version, or with its card's `experimental` flag (the pages then say so next to the version).
MODEL_STATUS = {m: require_passing(m) for m in ['cfb_power_rating']}
OUT = ROOT / "site" / "data" / "cfb"
AR = ROOT / "cfb" / "adjusted_ratings" / "output"
DB = Path(os.environ.get("FOOTBALL_DB_PATH", ROOT / "football" / "dbt" / "football.duckdb"))
DBT_VARS = __import__("yaml").safe_load((ROOT / "football" / "dbt" / "dbt_project.yml").read_text(encoding="utf-8"))["vars"]
POLLS = {"ap": "AP Top 25", "cfp": "Playoff Committee Rankings"}

# Three decimals: EPA/play to a thousandth and rates to a tenth of a percent, finer than any page shows
# (keeps site/data inside the hosting budget, tests/test_site.py).
RATES = {"epa": ("epa_play", 3), "sr": ("success_rate", 3), "pass_epa": ("pass_epa_play", 3),
         "pass_sr": ("pass_success_rate", 3), "run_epa": ("run_epa_play", 3), "run_sr": ("run_success_rate", 3),
         "expl": ("explosive_rate", 3), "to": ("turnover_rate", 3), "plays": ("plays", 0)}
ADJ = {"epa_adj": "all", "pass_epa_adj": "pass", "run_epa_adj": "run"}
# pw_epa and pw_elo: the power rating's two parts in points (power = pw_epa + pw_elo before rounding).
TOP = ["games", "power", "pw_epa", "pw_elo", "rank", "elo", "ap", "cfp"]
FIELDS_STD = TOP + [f"{s}_{k}" for s in ("off", "def") for k in [*RATES, *ADJ]]
FIELDS_LAST4 = ["games"] + [f"{s}_{k}" for s in ("off", "def") for k in RATES]


def clean(v, d):
    if v is None or pd.isna(v):
        return None
    return int(round(v)) if d == 0 else round(float(v), d)


def slug(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


con = duckdb.connect(str(DB), read_only=True)
OUT.mkdir(parents=True, exist_ok=True)
week = con.sql("select * from cfb_team_week order by season, team, side, gt, win, week").df()
games = con.sql("select * from cfb_team_games order by season, team, week, side, gt").df()
adj = pd.read_csv(AR / "adjusted_team_week.csv")
power = pd.read_csv(AR / "power_team_week.csv")
M = json.loads((AR / "metrics.json").read_text(encoding="utf-8"))
PL = json.loads((AR / "polls.json").read_text(encoding="utf-8"))

# Poll rank as of the end of each week: the poll released for week w+1 (CFBD labels polls by the week
# they apply to); the final postseason poll counts after the bowls (the last week).
ranks = pd.concat([pd.read_parquet(p) for p in sorted((RAW / "cfb").glob("rankings_*.parquet"))], ignore_index=True)
last_reg = week.groupby("season")["week"].max()     # bowls are the last week in the marts

teams_all = []
weeks_by_season: dict[int, list[int]] = {}
seasons_of: dict[str, list[int]] = {}             # the seasons each team played in FBS (team pages)
poll_week: dict[str, dict[str, list[int]]] = {}   # per season and poll: the week whose poll each slider week shows
for season in CFG.seasons:
    fbs = pd.read_parquet(RAW / "cfb" / f"teams_{season}.parquet")
    ids = sorted(fbs["school"])
    conf_of = dict(zip(fbs["school"], fbs["conference"], strict=True))
    teams_all.append(fbs.assign(season=season))
    w = week[(week["season"] == season) & week["team"].isin(ids)]
    weeks = sorted(int(x) for x in w["week"].unique())
    if not weeks:
        continue
    weeks_by_season[season] = weeks
    for t in ids:
        seasons_of.setdefault(t, []).append(season)
    a = adj[adj["season"] == season]
    pw = power[power["season"] == season]
    rk = ranks[ranks["season"] == season].copy()
    rk["as_of"] = np.where(rk["seasonType"] == "postseason", max(weeks), rk["week"] - 1)
    for win, fields in (("std", FIELDS_STD), ("last4", FIELDS_LAST4)):
        ww = w[w["win"] == win]
        out_teams = []
        for t in ids:
            series = {}
            for gt in ("all", "no_gt"):
                s = {}
                for side in ("off", "def"):
                    rows = ww[(ww["team"] == t) & (ww["side"] == side) & (ww["gt"] == gt)].set_index("week").reindex(weeks)
                    if side == "off":
                        s["games"] = [clean(v, 0) for v in rows["games"]]
                    for k, (col, d) in RATES.items():
                        s[f"{side}_{k}"] = [clean(v, d) for v in rows[col]]
                    if win == "std":
                        for k, split in ADJ.items():
                            r = a[(a["team"] == t) & (a["gt"] == gt) & (a["split"] == split)].set_index("week").reindex(weeks)
                            s[f"{side}_{k}"] = [clean(v, 3) for v in r[f"{side}_adj"]]
                if win == "std":
                    p = pw[pw["team"] == t].set_index("week").reindex(weeks)
                    s["power"] = [clean(v, 1) for v in p["power"]]
                    s["pw_epa"] = [clean(v, 1) for v in p["power_epa"]]
                    s["pw_elo"] = [clean(v, 1) for v in p["power_elo"]]
                    s["rank"] = [clean(v, 0) for v in p["rank"]]
                    s["elo"] = [clean(v, 0) for v in p["elo"]]
                    for key, poll in POLLS.items():
                        r = rk[(rk["school"] == t) & (rk["poll"] == poll)].drop_duplicates("as_of", keep="last").set_index("as_of")["rank"]
                        s[key] = [clean(r.get(x), 0) for x in weeks]
                missing = [f for f in fields if f not in s]
                if missing:
                    raise SchemaError(f"team_week_{season}: missing fields {missing}")
                series[gt] = s
            out_teams.append({"id": t, "conf": conf_of.get(t), "series": series})
        if win == "std":
            # The newest week usually has no poll yet (it comes out a day or two after the games):
            # carry the latest poll forward into those trailing weeks, and record which poll week shows.
            for key in POLLS:
                has = [any(t["series"]["no_gt"][key][i] is not None for t in out_teams) for i in range(len(weeks))]
                src = list(range(len(weeks)))
                if any(has):
                    last_i = max(i for i, h in enumerate(has) if h)
                    for i in range(last_i + 1, len(weeks)):
                        src[i] = last_i
                        for t in out_teams:
                            for gt in ("all", "no_gt"):
                                t["series"][gt][key][i] = t["series"][gt][key][last_i]
                poll_week.setdefault(str(season), {})[key] = [weeks[j] for j in src]
        suffix = "" if win == "std" else "_last4"
        write_json(OUT / f"team_week_{season}{suffix}.json",
                   {"season": season, "window": win, "weeks": weeks, "fields": fields, "teams": out_teams})

    g = games[(games["season"] == season) & games["team"].isin(ids)]
    log = {}
    for t in ids:
        rows = []
        for (wk, _gid), gg in g[g["team"] == t].groupby(["week", "game_id"], sort=True):
            first = gg.iloc[0]
            r = {"week": int(wk), "opp": first["opponent"], "home": bool(first["is_home"]),
                 "pf": clean(first["points_for"], 0), "pa": clean(first["points_against"], 0), "res": first["outcome"]}
            for _, x in gg.iterrows():
                p = f"{x['side']}_" + ("" if x["gt"] == "all" else "ng_")
                r[p + "epa"] = clean(x["epa_play"], 3)
                r[p + "sr"] = clean(x["success_rate"], 3)
                r[p + "plays"] = clean(x["plays"], 0)
            rows.append(r)
        log[t] = rows
    write_json(OUT / f"team_games_{season}.json", {"season": season, "teams": log})
    print(f"team_week_{season}.json   {len(ids)} FBS teams, {len(weeks)} weeks")

ta = pd.concat(teams_all).sort_values("season").drop_duplicates("school", keep="last")
info = [{"id": r["school"], "slug": slug(r["school"]), "name": r["school"], "nick": r.get("mascot"),
         "abbr": r.get("abbreviation") or r["school"][:4].upper(), "conf": r["conference"], "color": r.get("color"),
         "seasons": seasons_of[r["school"]]}
        for _, r in ta.sort_values("school").iterrows() if r["school"] in seasons_of]
if len({t["slug"] for t in info}) != len(info):
    raise SchemaError("two CFB teams share a URL slug")
write_json(OUT / "teams.json", info)

done = con.sql(f"select max(week) from cfb_team_games where season = {CFG.season} and outcome is not null").fetchone()[0]
con.close()
bt, wt, pm = M["backtest"], M["wepa_test"], M["power_model"]
meta = {
    "season": CFG.season, "seasons": sorted(weeks_by_season),
    "weeks": {str(s): w for s, w in weeks_by_season.items()},
    "last_week": int(done) if done is not None else None,
    "min_week": M["min_week"], "trailing_weeks": DBT_VARS["cfb_trailing_weeks"],
    "defs": {"explosive_pass_yds": DBT_VARS["explosive_pass_yds"], "explosive_run_yds": DBT_VARS["explosive_run_yds"],
             "garbage_margin": {str(k): v for k, v in CFB_GARBAGE_MARGIN.items()}},
    "power_model": {**{k: pm[k] for k in ("home_points", "points_per_net_epa", "points_per_elo")},
                    # The spread of next-week margins around the power rating's forecast in its backtest: what the matchup
                    # tool's range and win chance use (cfb/adjusted_ratings/matchup.py).
                    "margin_sd": round(bt["power"]["rmse"], 2),
                    "components": pm.get("components", {})},
    "poll_week": poll_week,
}
# The current gaps between the AP poll and the power rating, for the article (as of the latest week).
cur = power[power["season"] == CFG.season]
gap_rows = []
if len(cur):
    lw = int(cur["week"].max())
    pr = cur[cur["week"] == lw].set_index("team")["rank"]
    apc = ranks[(ranks["season"] == CFG.season) & (ranks["poll"] == "AP Top 25") & (ranks["seasonType"] == "regular")]
    apc = apc[apc["week"] == apc["week"].max()].set_index("school")["rank"]
    gap_rows = sorted(({"team": t, "ap": int(a), "power": int(pr[t]), "gap": int(pr[t] - a)} for t, a in apc.items() if t in pr.index),
                      key=lambda r: -r["gap"])
    meta["poll_gaps"] = {"week": lw, "rows": gap_rows}
write_json(OUT / "meta.json", meta, indent=1)

# ---- prose numbers (site/_generated/cfb.yml) --------------------------------------------------
if {2: DBT_VARS["cfb_garbage_q2"], 3: DBT_VARS["cfb_garbage_q3"], 4: DBT_VARS["cfb_garbage_q4"]} != CFB_GARBAGE_MARGIN:
    raise SchemaError("CFB garbage-time margins differ between dbt_project.yml and football/common/filters.py")
f2 = lambda x: f"{x:.2f}"  # noqa: E731
pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
ci0 = lambda c: f"{100 * c[0]:.0f}% to {100 * c[1]:.0f}%"  # noqa: E731
N = {
    "season": str(CFG.season), "first_season": str(CFG.first_season),
    "last_week": str(meta["last_week"]), "min_week": str(M["min_week"]),
    "garbage_q2": str(CFB_GARBAGE_MARGIN[2]), "garbage_q3": str(CFB_GARBAGE_MARGIN[3]), "garbage_q4": str(CFB_GARBAGE_MARGIN[4]),
    "trailing_weeks": str(DBT_VARS["cfb_trailing_weeks"]),
    "lambda": f"{M['lambda']:g}",
    "bt_first_season": str(min(M["seasons"])), "bt_last_season": str(max(M["seasons"])),
    "bt_n_games": f"{bt['n_games']:,}",
    **{f"bt_mae_{k}": f2(bt[k]["mae"]) for k in ("power", "elo", "ours", "raw_epa", "home_only", "line_open", "line_close")},
    **{f"bt_win_{k}": pct(bt[k]["winner"]) for k in ("power", "elo", "ours", "line_close")},
    "bt_power_vs_elo": f2(-bt["power_minus_elo_mae"]),
    "bt_power_vs_elo_ci": f"{-bt['power_minus_elo_mae_ci90'][1]:.2f} to {-bt['power_minus_elo_mae_ci90'][0]:.2f}",
    "bt_close_vs_power": f2(bt["power"]["mae"] - bt["line_close"]["mae"]),
    "wt_n_games": f"{wt['n_games']:,}", "wt_weeks": str(wt["weeks"]),
    **{f"wt_mae_{k}": f2(wt[k]["mae"]) for k in ("ours", "wepa", "sp_plus", "elo_pregame", "ours_plus_wepa", "home_only")},
    "wt_ours_vs_wepa": f2(-wt["ours_minus_wepa_mae"]),
    "wt_ours_vs_wepa_ci": f"{-wt['ours_minus_wepa_mae_ci90'][1]:.2f} to {-wt['ours_minus_wepa_mae_ci90'][0]:.2f}",
    "pm_home": f"{pm['home_points']:.1f}", "mu_sd": f"{bt['power']['rmse']:.1f}",
    # The blend's fitted weights, as printed on the tool and in the methods text.
    "pm_net": f"{pm['points_per_net_epa']:.1f}", "pm_elo": f"{pm['points_per_elo']:.4f}",
    "pm_net_tenth": f"{0.1 * pm['points_per_net_epa']:.1f}", "pm_elo_100": f"{100 * pm['points_per_elo']:.1f}",
    "pm_n_games": f"{pm['n_games']:,}",
    "pl_n_games": f"{PL['n_games']:,}", "pl_ap_right": f"{100 * PL['ap_right']:.1f}%", "pl_power_right": f"{100 * PL['power_right']:.1f}%",
    "pl_n_disagree": f"{PL['n_disagree']:,}", "pl_disagree_right": f"{100 * PL['power_right_when_disagree']:.0f}%",
    "pl_disagree_ci": f"{100 * PL['power_right_when_disagree_ci90'][0]:.0f}% to {100 * PL['power_right_when_disagree_ci90'][1]:.0f}%",
    "pl_first_season": str(PL["seasons"][0]), "pl_last_season": str(PL["seasons"][1]), "pl_min_week": str(PL["min_week"]),
    # Where the comparison holds (REV-22; cfb/adjusted_ratings/polls.py `breakdown`).
    "pl_seasons_n": str(PL["season_count"]["n"]), "pl_seasons_ahead": str(PL["season_count"]["power_ahead"]),
    "pl_seasons_behind": str(PL["season_count"]["ap_ahead"]), "pl_seasons_level": str(PL["season_count"]["level"]),
    "pl_both_n": f"{PL['both_ranked']['n']:,}", "pl_both_ap": pct(PL["both_ranked"]["ap_right"]), "pl_both_power": pct(PL["both_ranked"]["power_right"]),
    "pl_one_n": f"{PL['one_ranked']['n']:,}", "pl_one_ap": pct(PL["one_ranked"]["ap_right"]), "pl_one_power": pct(PL["one_ranked"]["power_right"]),
    "pl_close_points": f"{PL['close_points']:.0f}",
    "pl_close_n": str(PL["disagree_close"]["n"]), "pl_close_right": pct(PL["disagree_close"]["right"]), "pl_close_ci": ci0(PL["disagree_close"]["ci90"]),
    "pl_clear_n": str(PL["disagree_clear"]["n"]), "pl_clear_right": pct(PL["disagree_clear"]["right"]), "pl_clear_ci": ci0(PL["disagree_clear"]["ci90"]),
    "pl_early_through": str(PL["early_through"]), "pl_late_from": str(PL["early_through"] + 1),
    "pl_early_n": str(PL["disagree_early"]["n"]), "pl_early_right": pct(PL["disagree_early"]["right"]), "pl_early_ci": ci0(PL["disagree_early"]["ci90"]),
    "pl_late_n": str(PL["disagree_late"]["n"]), "pl_late_right": pct(PL["disagree_late"]["right"]), "pl_late_ci": ci0(PL["disagree_late"]["ci90"]),
}
if gap_rows:
    # Team names link to their pages (the prose is markdown, so the link renders in the article).
    fmt = lambda r: f"[{r['team']}](/cfb/teams/{slug(r['team'])}/) (AP {r['ap']}, power rating {r['power']})"  # noqa: E731
    over = [r for r in gap_rows if r["gap"] >= 10][:3]
    under = sorted((r for r in gap_rows if r["gap"] <= -3), key=lambda r: r["gap"])[:3]
    N["gap_week"] = str(meta["poll_gaps"]["week"])
    N["gap_over"] = "; ".join(map(fmt, over)) if over else "none by 10 or more spots"
    N["gap_under"] = "; ".join(map(fmt, under)) if under else "none by 3 or more spots"
    N["gap_n_over10"] = str(sum(r["gap"] >= 10 for r in gap_rows))
# Claims the CFB pages make about the validation. If one stops holding, rewrite the sentence.
if not (bt["power_minus_elo_mae"] < 0 and bt["power_minus_elo_mae_ci90"][1] < 0):
    raise StaleProse("CFB: 'the power rating predicts better than Elo' (interval excluding zero) no longer holds.")
if not bt["ours"]["mae"] < bt["raw_epa"]["mae"] < bt["home_only"]["mae"]:
    raise StaleProse("CFB: 'opponent adjustment beats raw EPA, which beats home field alone' no longer holds.")
if not bt["elo"]["mae"] < bt["ours"]["mae"]:
    raise StaleProse("CFB: 'efficiency alone predicts worse than Elo' no longer holds (good news: rewrite it).")
if not bt["line_close"]["mae"] < bt["line_open"]["mae"] < bt["power"]["mae"]:
    raise StaleProse("CFB: 'the betting market (opening and closing lines) predicts better than the power rating' no longer holds.")
if not (wt["ours_minus_wepa_mae"] < 0 and wt["ours_minus_wepa_mae_ci90"][1] < 0):
    raise StaleProse("CFB: 'our end-of-season rating beats WEPA on next season's games' no longer holds.")
if not wt["elo_pregame"]["mae"] < wt["ours"]["mae"] and wt["sp_plus"]["mae"] < wt["ours"]["mae"]:
    raise StaleProse("CFB: 'preseason Elo and SP+ beat both end-of-season efficiency ratings' no longer holds.")
_sc, _both, _one = PL["season_count"], PL["both_ranked"], PL["one_ranked"]
if not _sc["power_ahead"] > _sc["ap_ahead"] + _sc["level"]:
    raise StaleProse("CFB article: 'the power rating was ahead of the poll in most seasons' no longer holds.")
if not (_both["ap_right"] < _one["ap_right"] and _both["power_right"] < _one["power_right"]
        and _both["power_right"] - _both["ap_right"] > _one["power_right"] - _one["ap_right"]):
    raise StaleProse("CFB article: 'both do worse when two ranked teams meet, and that is where the power rating's lead is "
                     "larger' no longer holds.")
if not (PL["disagree_close"]["ci90"][0] <= 0.5 <= PL["disagree_close"]["ci90"][1] and PL["disagree_clear"]["ci90"][0] > 0.5):
    raise StaleProse("CFB article: 'a disagreement between closely rated teams is a coin flip (interval includes 50%); with a "
                     "clear gap the power rating is right more often (interval above 50%)' no longer holds.")
if not (PL["disagree_early"]["ci90"][0] <= PL["disagree_late"]["right"] <= PL["disagree_early"]["ci90"][1]
        and PL["disagree_late"]["ci90"][0] <= PL["disagree_early"]["right"] <= PL["disagree_late"]["ci90"][1]):
    raise StaleProse("CFB article: 'the power rating's record in disagreements is about the same early and late in the season "
                     "(each half's share inside the other's interval)' no longer holds.")
if not (PL["power_right"] > PL["ap_right"] and PL["power_right_when_disagree_ci90"][0] > 0.5):
    raise StaleProse("CFB article: 'the power rating picks winners more often than the AP poll, and is right more "
                     "often when they disagree (interval above 50%)' no longer holds.")
# The article's season table: one row a season, shares to three places (aggregates only).
write_json(OUT / "polls.json", {"seasons": PL["seasons"], "min_week": PL["min_week"], "by_season": [
    {"season": r["season"], "n": r["n"], "ap_right": round(r["ap_right"], 3), "power_right": round(r["power_right"], 3),
     "n_disagree": r["n_disagree"],
     "power_right_when_disagree": None if r["power_right_when_disagree"] is None else round(r["power_right_when_disagree"], 3)}
    for r in PL["by_season"]]})
# ---- What a loss costs (cfb/loss_cost; article site/cfb/what-a-loss-costs/) --------------------
LC = json.loads((ROOT / "cfb" / "loss_cost" / "output" / "results.json").read_text(encoding="utf-8"))
# This week's games involving a team in the latest CFP ranking, with its committee and power ranks: the
# article's table. Kickoff dates only, no predictions and no lines.
cur_games = pd.read_parquet(RAW / "cfb" / f"games_{CFG.season}.parquet")
upcoming = cur_games[~cur_games["completed"].astype(bool) & (cur_games["seasonType"] == "regular")]
cfp_now = ranks[(ranks["season"] == CFG.season) & (ranks["poll"] == POLLS["cfp"]) & (ranks["seasonType"] == "regular")]
lc_games, lc_week, lc_rank_week = [], None, None
if len(upcoming) and len(cfp_now):
    lc_week = int(upcoming["week"].min())
    lc_rank_week = int(cfp_now["week"].max())
    cr = cfp_now[cfp_now["week"] == lc_rank_week].set_index("school")["rank"]
    pr_now = power[power["season"] == CFG.season]
    pr_now = pr_now[pr_now["week"] == pr_now["week"].max()].set_index("team")["rank"]
    band_of = lambda r: next(b for b in LC["by_rank"] if b["lo"] <= r <= b["hi"])  # noqa: E731
    for g in upcoming[upcoming["week"] == lc_week].sort_values(["startDate", "homeTeam"]).itertuples():
        side = lambda t: {"team": t, "cfp": None if t not in cr.index else int(cr[t]),  # noqa: E731
                          "power": None if t not in pr_now.index else int(pr_now[t])}
        h, a_ = side(g.homeTeam), side(g.awayTeam)
        if h["cfp"] is None and a_["cfp"] is None:
            continue
        for x in (h, a_):
            if x["cfp"] is not None:
                b_ = band_of(x["cfp"])
                x["loss_drop"], x["loss_out"] = b_["drop"], b_["fell_out"]
        et = pd.Timestamp(g.startDate).tz_convert("America/New_York")      # kickoff date as listed in the US
        lc_games.append({"date": et.strftime("%Y-%m-%d"), "neutral": bool(g.neutralSite), "home": h, "away": a_})
write_json(OUT / "loss_cost.json", {**{k: LC[k] for k in ("seasons", "top", "out_rank", "by_margin", "by_rank", "points")},
                                    "week": lc_week, "rank_week": lc_rank_week, "games": lc_games})
N.update({
    "lc_first_season": str(LC["seasons"][0]), "lc_last_season": str(LC["seasons"][1]), "lc_top": str(LC["top"]),
    "lc_n_pairs": f"{LC['n_pairs']:,}", "lc_n": str(LC["n_top_losses"]),
    "lc_close_drop": f"{LC['close']['drop']:.1f}", "lc_close_power": f"{LC['close']['power_drop']:.1f}",
    "lc_big_drop": f"{LC['big']['drop']:.1f}", "lc_big_power": f"{LC['big']['power_drop']:.1f}",
    "lc_close_n": str(LC["close"]["n"]), "lc_big_n": str(LC["big"]["n"]),
    "lc_slope_committee": f"{LC['slope_committee']:.2f}", "lc_slope_power": f"{LC['slope_power']:.2f}",
    "lc_slope_committee_ci": f"{LC['slope_committee_ci90'][0]:.2f} to {LC['slope_committee_ci90'][1]:.2f}",
    "lc_slope_power_ci": f"{LC['slope_power_ci90'][0]:.2f} to {LC['slope_power_ci90'][1]:.2f}",
    "lc_per10_committee": f"{10 * LC['slope_committee']:.1f}", "lc_per10_power": f"{10 * LC['slope_power']:.1f}",
    "lc_ratio": f"{LC['slope_power'] / LC['slope_committee']:.0f}",
    "lc_opp_ranked_drop": f"{LC['by_opp']['ranked']['drop']:.1f}", "lc_opp_unranked_drop": f"{LC['by_opp']['unranked']['drop']:.1f}",
    "lc_opp_ranked_n": str(LC["by_opp"]["ranked"]["n"]), "lc_opp_unranked_n": str(LC["by_opp"]["unranked"]["n"]),
    "lc_win_rise": f"{-LC['win']['drop']:.1f}", "lc_win_n": str(LC["win"]["n"]),
    "lc_low_fell_out": f"{100 * LC['by_rank'][-1]['fell_out']:.0f}%", "lc_low_n": str(LC["by_rank"][-1]["n"]),
})
mlo, mhi = LC["by_margin"][0], LC["by_margin"][-1]
N.update({"lc_m1_drop": f"{mlo['drop']:.1f}", "lc_m1_power": f"{mlo['power_drop']:.1f}", "lc_m1_n": str(mlo["n"]),
          "lc_m5_lo": str(mhi["lo"]), "lc_m5_drop": f"{mhi['drop']:.1f}", "lc_m5_power": f"{mhi['power_drop']:.1f}", "lc_m5_n": str(mhi["n"])})
# Claims the article makes. If one stops holding, rewrite the sentence.
if not LC["slope_diff_ci90"][0] > 0:
    raise StaleProse("CFB loss article: 'the power rating weighs the margin more than the committee' (interval above zero) no longer holds.")
if not LC["slope_committee_ci90"][0] > 0:
    raise StaleProse("CFB loss article: 'the committee does weigh the margin a little' (interval above zero) no longer holds.")
if not (LC["close"]["drop"] > 2 * LC["close"]["power_drop"] and abs(LC["big"]["drop"] - LC["big"]["power_drop"]) < 1.5):
    raise StaleProse("CFB loss article: 'a close loss costs far more in the committee's ranking than in the power rating; "
                     "a lopsided one costs about the same in both' no longer holds.")
if not LC["by_opp"]["unranked"]["drop"] > LC["by_opp"]["ranked"]["drop"]:
    raise StaleProse("CFB loss article: 'losing to an unranked team costs more than losing to a ranked one' no longer holds.")
if not all(b["fell_out"] < 0.05 for b in LC["by_rank"] if b["hi"] <= LC["top"]):
    raise StaleProse("CFB loss article: 'a top-12 team almost never falls out of the ranking after one loss' no longer holds.")
# ---- CFB-TITLE: what a conference title game loss costs (cfb/title_loss; article site/cfb/title-game-loss/) ---------------
TL = json.loads((ROOT / "cfb" / "title_loss" / "output" / "results.json").read_text(encoding="utf-8"))
# This season's conference championship games with both teams' committee and power ranks before the games, and
# the committee's final rank once it exists. No predictions and no lines. The games are found from the schedule
# (cfb/title_loss/games.py: this season's file has no game notes); until they are scheduled the list is empty.
tl_cur = title_games_by_schedule(cur_games)
cfp_all = ranks[(ranks["season"] == CFG.season) & (ranks["poll"] == POLLS["cfp"])]
tl_games, tl_rank_week, tl_final = [], None, False
if len(tl_cur) and len(cfp_now):
    tl_week = int(tl_cur["week"].iloc[0])
    tl_rank_week = int(cfp_now.loc[cfp_now["week"] <= tl_week, "week"].max())
    tl_r0 = cfp_now[cfp_now["week"] == tl_rank_week].set_index("school")["rank"]
    tl_after = cfp_now[cfp_now["week"] == tl_week + 1]
    if tl_after.empty:
        tl_after = cfp_all[(cfp_all["seasonType"] == "postseason") & (cfp_all["week"] == 1)]
    tl_r1 = tl_after.set_index("school")["rank"]
    tl_final = bool(len(tl_r1)) and bool(tl_cur["completed"].astype(bool).all())
    tl_pw = power[(power["season"] == CFG.season) & (power["week"] < tl_week)]
    tl_pw = tl_pw[tl_pw["week"] == tl_pw["week"].max()].set_index("team")["rank"]
    tl_band = lambda r: next(b for b in TL["by_rank"] if b["lo"] <= r <= b["hi"])  # noqa: E731
    for g in tl_cur.sort_values(["startDate", "homeTeam"]).itertuples():
        def tl_side(t):
            x = {"team": t, "cfp": None if t not in tl_r0.index else int(tl_r0[t]),
                 "power": None if t not in tl_pw.index else int(tl_pw[t])}
            if x["cfp"] is not None:
                x["loss_drop"] = tl_band(x["cfp"])["loser"]["drop"]
            if tl_final:
                x["after"] = None if t not in tl_r1.index else int(tl_r1[t])
            return x
        done = bool(g.completed)
        et = pd.Timestamp(g.startDate).tz_convert("America/New_York")
        tl_games.append({"date": et.strftime("%Y-%m-%d"), "conference": g.homeConference, "home": tl_side(g.homeTeam),
                         "away": tl_side(g.awayTeam),
                         "winner": None if not done else (g.homeTeam if g.homePoints > g.awayPoints else g.awayTeam)})
write_json(OUT / "title_loss.json", {**{k: TL[k] for k in ("seasons", "top", "out_rank", "twelve_from", "by_rank", "field", "points")},
                                     "season": CFG.season, "rank_week": tl_rank_week, "final": tl_final, "games": tl_games})
tl_t, tl_reg, tl_ro, tl_f = TL["top_loser"], TL["regular_top"], TL["ranked_opp"], TL["field"]
tl_12 = lambda rows: [c for c in rows if c["season"] >= TL["twelve_from"]]  # noqa: E731
tl_span = lambda ci, flip=False: (f"{-ci[1]:.1f} to {-ci[0]:.1f}" if flip else f"{ci[0]:.1f} to {ci[1]:.1f}")  # noqa: E731
tl_and = lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]  # noqa: E731
tl_ord = lambda n: f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"  # noqa: E731
tl_exit12, tl_idle12 = tl_12(tl_f["exits"]), tl_12(tl_f["idle_out"])
tl_low = TL["by_rank"][-1]
N.update({
    "tl_first_season": str(TL["seasons"][0]), "tl_last_season": str(TL["seasons"][1]), "tl_twelve_from": str(TL["twelve_from"]),
    "tl_n_games": str(TL["n_games"]), "tl_n_losers": str(TL["n_losers"]), "tl_n_winners": str(TL["n_winners"]),
    "tl_n": str(tl_t["n"]), "tl_drop": f"{tl_t['drop']:.1f}", "tl_drop_ci": tl_span(TL["top_loser_drop_ci90"]),
    "tl_power_drop": f"{tl_t['power_drop']:.1f}",
    "tl_reg_n": str(tl_reg["n"]), "tl_reg_drop": f"{tl_reg['drop']:.1f}", "tl_reg_power": f"{tl_reg['power_drop']:.1f}",
    "tl_gap": f"{-TL['title_minus_regular']:.1f}", "tl_gap_ci": tl_span(TL["title_minus_regular_ci90"], flip=True),
    "tl_gap_power": f"{-TL['gap_beyond_power']:.1f}", "tl_gap_power_ci": tl_span(TL["gap_beyond_power_ci90"], flip=True),
    "tl_ro_n": str(tl_ro["title"]["n"]), "tl_ro_reg_n": str(tl_ro["regular_n"]), "tl_ro_reg_drop": f"{tl_ro['regular_drop']:.1f}",
    "tl_ro_gap": f"{-tl_ro['title_minus_regular']:.1f}", "tl_ro_gap_ci": tl_span(tl_ro["title_minus_regular_ci90"], flip=True),
    "tl_win_rise": f"{-TL['top_winner']['drop']:.1f}", "tl_win_n": str(TL["top_winner"]["n"]),
    "tl_max_drop": str(TL["largest"]["drop"]),
    "tl_close_drop": f"{TL['close']['drop']:.1f}", "tl_close_n": str(TL["close"]["n"]),
    "tl_big_drop": f"{TL['big']['drop']:.1f}", "tl_big_n": str(TL["big"]["n"]),
    "tl_low_n": str(tl_low["loser"]["n"]), "tl_low_drop": f"{tl_low['loser']['drop']:.1f}",
    "tl_low_fell_out": f"{100 * tl_low['loser']['fell_out']:.0f}%", "tl_reg_low_fell_out": f"{100 * tl_low['regular']['fell_out']:.0f}%",
    "tl_four_in": str(tl_f["four"]["in_before"]), "tl_four_out": str(tl_f["four"]["out_after"]),
    "tl_twelve_in": str(tl_f["twelve"]["in_before"]), "tl_twelve_out": str(tl_f["twelve"]["out_after"]),
    "tl_twelve_stayed": str(tl_f["twelve"]["in_before"] - tl_f["twelve"]["out_after"]),
    "tl_twelve_exit": tl_and([f"{c['team']} in {c['season']}" for c in tl_exit12]) if tl_exit12 else "",
    "tl_twelve_exit_rank": tl_and([tl_ord(c["rank0"]) for c in tl_exit12]) if tl_exit12 else "",
    "tl_idle": tl_and([f"{c['team']} in {c['season']}" for c in tl_idle12]) if tl_idle12 else "",
})
# Claims the article makes. If one stops holding, rewrite the sentence.
if not (TL["title_minus_regular_ci90"][1] < 0 and tl_t["drop"] < 0.5 * tl_reg["drop"]):
    raise StaleProse("CFB title-game article: 'a title-game loser falls less than half as far as a regular-season loser "
                     "(interval on the gap excludes zero)' no longer holds.")
if not tl_ro["title_minus_regular_ci90"][1] < 0:
    raise StaleProse("CFB title-game article: 'the gap remains among losses to ranked opponents' no longer holds.")
if not (TL["gap_beyond_power_ci90"][1] < 0 and tl_t["power_drop"] < tl_reg["power_drop"]):
    raise StaleProse("CFB title-game article: 'the power rating also moves title-game losers less, and the committee's "
                     "gap is larger than the power rating's' no longer holds.")
if not TL["committee_minus_power_ci90"][0] < 0 < TL["committee_minus_power_ci90"][1]:
    raise StaleProse("CFB title-game article: 'the committee and the power rating moved title-game losers about the "
                     "same distance' no longer holds.")
if not (tl_t["fell_out"] == 0 and len(tl_exit12) == 1 and all(c["rank0"] > TL["top"] for c in tl_exit12)):
    raise StaleProse("CFB title-game article: 'no top-12 title-game loser has lost its place in a 12-team field; the one "
                     "loser that did was ranked lower and held an automatic bid' no longer holds.")
if not {c["season"] for c in tl_idle12} == set(range(TL["twelve_from"], TL["seasons"][1] + 1)):
    raise StaleProse("CFB title-game article: 'in every 12-team season a team that did not play lost its place' no longer holds.")
tl_exit4 = [c for c in tl_f["exits"] if c["season"] < TL["twelve_from"]]
if not (2 * tl_f["four"]["out_after"] > tl_f["four"]["in_before"]
        and 2 * sum(c["rank1"] - c["rank0"] <= 2 for c in tl_exit4) > len(tl_exit4)):
    raise StaleProse("CFB title-game article: 'most top-four teams that lost a title game fell out of the four-team field, "
                     "most of them after a fall of one or two spots' no longer holds.")
if not (1.5 < tl_t["drop"] < 2.5 and tl_12(tl_f["entered"]) and tl_12(tl_f["idle_in"])):
    raise StaleProse("CFB title-game article: 'the average fall is about two spots' or 'places went to a lower-ranked "
                     "champion and to an idle team the committee moved up' no longer holds.")
if not (-1.5 < TL["top_winner"]["drop"] < -0.5 and TL["big"]["drop"] > TL["close"]["drop"]):
    raise StaleProse("CFB title-game article: 'a winner rises about one spot' or 'a lopsided loss cost more than a close one' no longer holds.")
if not tl_low["loser"]["fell_out"] < 0.5 * tl_low["regular"]["fell_out"]:
    raise StaleProse("CFB title-game article: 'lower-ranked title-game losers fall out of the ranking far less often' no longer holds.")
# ---- CFB-CAROUSEL: what a head-coaching change does in year 1 (cfb/carousel/analysis.py) ---------------------------------
CA = json.loads((ROOT / "cfb" / "carousel" / "output" / "results.json").read_text(encoding="utf-8"))
write_json(OUT / "carousel.json", {k: CA[k] for k in ("seasons", "current_season", "summary", "changes")})
cs = CA["summary"]
ci = lambda k: f"{cs[k]['ci90'][0]:+.1f} to {cs[k]['ci90'][1]:+.1f}"  # noqa: E731
N.update({
    "ca_first_season": str(CA["seasons"][0]), "ca_last_season": str(CA["seasons"][1]), "ca_n": str(CA["n_changes"]),
    "ca_n_team_seasons": f"{CA['n_team_seasons']:,}", "ca_all": f"{-cs['all']['mean']:.1f}", "ca_all_ci": ci("all"),
    "ca_all_beat": f"{100 * cs['all']['share_beat']:.0f}%",
    "ca_left": f"{-cs['left_for_job']['mean']:.1f}", "ca_left_ci": ci("left_for_job"), "ca_left_n": str(cs["left_for_job"]["n"]),
    "ca_stay": f"{-cs['did_not_leave_for_job']['mean']:.1f}", "ca_stay_ci": ci("did_not_leave_for_job"),
    "ca_stay_n": str(cs["did_not_leave_for_job"]["n"]),
    "ca_bad": f"{cs['bad_last_year']['mean']:+.1f}", "ca_bad_ci": ci("bad_last_year"), "ca_bad_n": str(cs["bad_last_year"]["n"]),
    "ca_bad_beat": f"{100 * cs['bad_last_year']['share_beat']:.0f}%",
    "ca_notbad": f"{-cs['not_bad_last_year']['mean']:.1f}", "ca_notbad_ci": ci("not_bad_last_year"),
    "ca_g5": f"{-cs['g5']['mean']:.1f}", "ca_g5_ci": ci("g5"), "ca_power": f"{-cs['power']['mean']:.1f}", "ca_power_ci": ci("power"),
    "ca_first": f"{-cs['first_time']['mean']:.1f}", "ca_first_ci": ci("first_time"),
    "ca_exp": f"{-cs['experienced']['mean']:.1f}", "ca_exp_ci": ci("experienced"),
    "ca_sd": f"{CA['kept_effect_sd']:.1f}",
    "ca_style_r": f"{CA['style_carryover']['D1']['r_with_his_old_team']:.2f}",
    "ca_style_r_prog": f"{CA['style_carryover']['D1']['r_with_program_last_year']:.2f}",
    "ca_spread_r": f"{CA['style_carryover']['D2']['r_with_his_old_team']:.2f}",
    "ca_style_n": str(CA["style_carryover"]["coaches_who_moved"]),
    "ca_n_current": str(sum(r["in_progress"] for r in CA["changes"])),
})
# Claims the article makes. If one stops holding, rewrite the sentence.
if not cs["all"]["ci90"][1] < 0:
    raise StaleProse("CFB carousel: 'a coaching change costs a team in year 1' (interval below zero) no longer holds.")
if not (cs["left_for_job"]["mean"] < cs["did_not_leave_for_job"]["mean"] and cs["left_for_job"]["ci90"][1] < 0):
    raise StaleProse("CFB carousel: 'the drop is biggest when the coach left for another head job' no longer holds.")
if not cs["bad_last_year"]["ci90"][0] < 0 < cs["bad_last_year"]["ci90"][1]:
    raise StaleProse("CFB carousel: 'after a bottom-third season, the new coach's team lands about where expected' no longer holds.")
if not cs["g5"]["mean"] < cs["power"]["mean"]:
    raise StaleProse("CFB carousel: 'Group of Five teams lose more in year 1 than Power teams' no longer holds.")
if not cs["first_time"]["mean"] < cs["experienced"]["mean"]:
    raise StaleProse("CFB carousel: 'first-time head coaches' teams drop more than experienced coaches'' no longer holds.")
if not CA["style_carryover"]["D1"]["r_with_his_old_team"] > CA["style_carryover"]["D1"]["r_with_program_last_year"]:
    raise StaleProse("CFB carousel: 'a moving coach's pass-heaviness follows him more than it stays with the program' no longer holds.")

# ---- Transfer classes against recruiting (TV-1; cfb/transfer_value/teams.py writes the results by hand) ----
from cfb.transfer_value import export as TV  # noqa: E402

tv_res = json.loads(TV.T.OUT.read_text(encoding="utf-8"))
write_json(OUT / "transfer_classes.json", TV.document(tv_res))
N.update(TV.numbers(tv_res))

# ---- What a transfer returns for his position's price (TV-2; cfb/transfer_value/value.py writes the results by hand) ----
from cfb.transfer_value import value_export as TP  # noqa: E402

tp_res = json.loads(TP.V.OUT.read_text(encoding="utf-8"))
write_json(OUT / "transfer_price.json", TP.document(tp_res, TP.predicted()))
N.update(TP.numbers(tp_res) | TP.predict_numbers(TP.predicted()))

# ---- Where teams' work comes from, and what goes with winning (TV-4; cfb/transfer_value/roster.py writes the results by hand) ----
from cfb.transfer_value import roster_export as TR  # noqa: E402

tr_res = json.loads(TR.R.OUT.read_text(encoding="utf-8"))
write_json(OUT / "transfer_roster.json", TR.document(tr_res))
N.update(TR.numbers(tr_res))

# ---- Does a bowl win carry into next season? (CFB-BOWL; cfb/bowl_carry/analysis.py writes the results by hand) ----
from cfb.bowl_carry import export as BC  # noqa: E402

bc_doc = BC.document(cur_games, CFG.season)
write_json(OUT / "bowl_carry.json", bc_doc)
N.update(BC.numbers(bc_doc))

# ---- "Did the committee pick the best 12?" (cfb/cfp/selection.py, run by hand; frozen at selection day) ----
C = json.loads((ROOT / "cfb" / "cfp" / "output" / "results.json").read_text(encoding="utf-8"))
cs, hist, cg = C["season"], C["history"], C["games"]
write_json(OUT / "cfp_selection.json", {"season": cs["season"], "final": C["final"], "boot": C["boot"], "current": cs,
                                        "bubble": C["bubble"], "history": hist})


def _team_list(rows):
    return ", ".join(f"{r['team']} (power rating #{r['power_rank']})" for r in rows) or "none"


def _wilson(k, n, z=1.645):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


bub = {b["team"]: b for b in C["bubble"]}


def share(x):
    """A resampled share, never rounded to a certainty it doesn't have."""
    return "more than 99%" if x > 0.99 else "less than 1%" if x < 0.01 else pct(x)


best_out = cs["best_left_out"]
lo, hi = _wilson(cg["power_right_when_disagree"], cg["n_disagree"])
h4, h12 = [h for h in hist if h["field_size"] == 4], [h for h in hist if h["field_size"] == 12]
# A champion the committee put in the field from outside its top 25 (the method box says so when there is one).
unranked = cs["unranked_auto"]
if any(h["unranked_auto"] for h in hist):
    raise StaleProse("CFP article: the method note says the current season is the first with an unranked champion in the field.")
N.update({
    "cfp_season": str(cs["season"]), "cfp_spots": str(cs["at_large_spots"]), "cfp_overlap": str(cs["overlap"]),
    "cfp_n_out": str(len(cs["left_out"])), "cfp_left_out": _team_list(cs["left_out"]), "cfp_instead": _team_list(cs["chosen_instead"]),
    "cfp_best_out": best_out or "none", "cfp_worst_pick": cs["worst_pick"], "cfp_worst_pick_rank": str(cs["worst_pick_power_rank"]),
    "cfp_p_best_out": share(bub[best_out]["p_above_worst_pick"]) if best_out else "n/a",
    "cfp_exp_overlap": f"{C['expected_overlap']:.1f}", "cfp_boot": f"{C['boot']:,}",
    "cfp_hist_first": str(hist[0]["season"]), "cfp_hist_last": str(hist[-1]["season"]), "cfp_hist_n": str(len(hist)),
    "cfp_hist_overlap": str(sum(h["overlap"] for h in hist)), "cfp_hist_spots": str(sum(h["at_large_spots"] for h in hist)),
    "cfp_hist_exact": str(sum(h["overlap"] == h["at_large_spots"] for h in hist)),
    "cfp_h4_n": str(len(h4)), "cfp_h4_overlap": str(sum(h["overlap"] for h in h4)), "cfp_h4_spots": str(sum(h["at_large_spots"] for h in h4)),
    "cfp_h12_n": str(len(h12)), "cfp_h12_overlap": str(sum(h["overlap"] for h in h12)), "cfp_h12_spots": str(sum(h["at_large_spots"] for h in h12)),
    "cfp_champ_power_top4": str(sum(h["champion_power_rank"] <= 4 for h in hist)),
    "cfp_champ_power_worst": str(max(h["champion_power_rank"] for h in hist)),
    "cfp_g_n": str(cg["n"]), "cfp_g_committee": str(cg["committee_right"]), "cfp_g_power": str(cg["power_right"]),
    "cfp_g_dis": str(cg["n_disagree"]), "cfp_g_dis_power": str(cg["power_right_when_disagree"]),
    "cfp_g_dis_ci": f"{100 * lo:.0f}% to {100 * hi:.0f}%",
    "cfp_g_first": str(cg["seasons"][0]), "cfp_g_last": str(cg["seasons"][1]),
    "cfp_overlap_of": f"{cs['overlap']} of {cs['at_large_spots']}",
    "cfp_four_last": str(C["field_12_from"] - 1), "cfp_twelve_first": str(C["field_12_from"]),
    "cfp_auto": str(C["auto_bids"]), "cfp_at_large12": str(C["field_12"] - C["auto_bids"]),
    "cfp_unranked_note": (f"In {cs['season']}, for the first time, only {C['auto_bids'] - len(unranked)} champions were in the committee's "
                          f"top 25: {' and '.join(unranked)} took the last automatic bid unranked, as named in the bracket."
                          if unranked else ""),
})
# Claims the CFP article makes. If one stops holding at selection, rewrite the sentence.
if not cs["left_out"]:
    raise StaleProse("CFP article: 'the committee left out teams the power rating prefers' no longer holds; rewrite it.")
if not sum(h["overlap"] == h["at_large_spots"] for h in hist) <= 1:
    raise StaleProse("CFP article: 'the committee's picks almost never match the power rating's exactly' no longer holds.")
if not (cg["power_right"] > cg["committee_right"] and lo > 0.5):
    raise StaleProse("CFP article: 'in playoff games the higher-rated team won more often than the higher-ranked one, "
                     "with an interval above 50% when they disagreed' no longer holds.")
if not max(h["champion_power_rank"] for h in hist) <= 5:
    raise StaleProse("CFP article: 'every champion was in the power rating's top 5 at selection' no longer holds.")
# ---- CFP-CHANCES: each playoff team's chance to reach each round (cfb/cfp/bracket.py), once the field is set ----
from cfb.cfp import bracket as BR  # noqa: E402
from sparvi.registry import site_numbers  # noqa: E402

_reg = site_numbers()
cfp_doc = BR.from_export(cs, power, cur_games, meta["power_model"], CFG.season, _reg["cfb_power_rating"],
                         _reg["cfb_power_rating_status"], cg)
if cfp_doc:
    write_json(OUT / "cfp_bracket.json", cfp_doc)
# ---- CFB-TRANSFERS: which transfers win the job (cfb/transfers/analysis.py; article site/cfb/which-transfers-start/) -------
TR = json.loads((ROOT / "cfb" / "transfers" / "output" / "results.json").read_text(encoding="utf-8"))
write_json(OUT / "transfers.json", {k: TR[k] for k in ("seasons", "fcs_from", "min_cell", "cells", "share_curve")})
tr_pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
tr_ci = lambda r: f"{100 * r['lo']:.0f}% to {100 * r['hi']:.0f}%"  # noqa: E731
tr_gain = lambda g: f"{g:+.3f}".replace("+0.000", "0.000").replace("-0.000", "0.000")  # noqa: E731
tr_gci = lambda c: f"{c[0]:+.3f} to {c[1]:+.3f}"  # noqa: E731
tro, trp, trs, trm = TR["overall"], TR["by_prior"], TR["starters_by_move"], TR["by_move"]
trw, trq = TR["prediction"]["won_role"]["sets"], TR["prediction"]["success"]["sets"]
trc = TR["carryover"]
tr_band = {(b["direction"], b["from"]): b for b in TR["share_curve"]}
tr_top_same, tr_top_up = tr_band[("same", 0.5)], tr_band[("up", 0.5)]
tr_eff_yes, tr_eff_no = TR["starters_by_eff"]["True"]["won_role"], TR["starters_by_eff"]["False"]["won_role"]
N.update({
    "tr_first": str(TR["seasons"][0]), "tr_last": str(TR["seasons"][1]), "tr_last_y2": str(TR["seasons"][1] - 1),
    "tr_fcs_from": str(TR["fcs_from"]), "tr_fcs_prior": str(TR["fcs_from"] - 1), "tr_min_cell": str(TR["min_cell"]),
    "tr_n": f"{TR['n']:,}", "tr_n_known": f"{TR['n_known']:,}", "tr_linked": tr_pct(TR["linked_share"]),
    "tr_won": tr_pct(tro["won_role"]["rate"]), "tr_won_ci": tr_ci(tro["won_role"]),
    "tr_success": tr_pct(tro["success"]["rate"]), "tr_success_ci": tr_ci(tro["success"]),
    "tr_won_y2": tr_pct(tro["won_role_y2"]["rate"]), "tr_success_y2": tr_pct(tro["success_y2"]["rate"]), "tr_n_y2": f"{tro['won_role_y2']['n']:,}",
    "tr_starter_won": tr_pct(trp["starter"]["won_role"]["rate"]), "tr_starter_won_ci": tr_ci(trp["starter"]["won_role"]),
    "tr_starter_n": f"{trp['starter']['won_role']['n']:,}", "tr_starter_success": tr_pct(trp["starter"]["success"]["rate"]),
    "tr_backup_won": tr_pct(trp["backup"]["won_role"]["rate"]), "tr_backup_won_ci": tr_ci(trp["backup"]["won_role"]),
    "tr_backup_n": f"{trp['backup']['won_role']['n']:,}",
    "tr_little_won": tr_pct(trp["little"]["won_role"]["rate"]), "tr_little_won_ci": tr_ci(trp["little"]["won_role"]),
    "tr_little_n": f"{trp['little']['won_role']['n']:,}",
    "tr_s_g5p": tr_pct(trs["G5→Power"]["won_role"]["rate"]), "tr_s_g5p_ci": tr_ci(trs["G5→Power"]["won_role"]),
    "tr_s_g5p_n": str(trs["G5→Power"]["won_role"]["n"]),
    "tr_s_g5g5": tr_pct(trs["G5→G5"]["won_role"]["rate"]), "tr_s_g5g5_n": str(trs["G5→G5"]["won_role"]["n"]),
    "tr_s_pp": tr_pct(trs["Power→Power"]["won_role"]["rate"]), "tr_s_pp_ci": tr_ci(trs["Power→Power"]["won_role"]),
    "tr_s_pp_n": str(trs["Power→Power"]["won_role"]["n"]),
    "tr_s_pg5": tr_pct(trs["Power→G5"]["won_role"]["rate"]), "tr_s_pg5_n": str(trs["Power→G5"]["won_role"]["n"]),
    "tr_s_fcsg5": tr_pct(trs["FCS→G5"]["won_role"]["rate"]), "tr_s_fcsg5_n": str(trs["FCS→G5"]["won_role"]["n"]),
    "tr_s_fcsp": tr_pct(trs["FCS→Power"]["won_role"]["rate"]), "tr_s_fcsp_ci": tr_ci(trs["FCS→Power"]["won_role"]),
    "tr_s_fcsp_n": str(trs["FCS→Power"]["won_role"]["n"]),
    "tr_pp_all": tr_pct(trm["Power→Power"]["won_role"]["rate"]), "tr_fcsp_all": tr_pct(trm["FCS→Power"]["won_role"]["rate"]),
    "tr_top_same": tr_pct(tr_top_same["rate"]), "tr_top_same_n": str(tr_top_same["n"]),
    "tr_top_up": tr_pct(tr_top_up["rate"]), "tr_top_up_n": str(tr_top_up["n"]), "tr_top_up_ci": tr_ci(tr_top_up),
    "tr_eff_yes": tr_pct(tr_eff_yes["rate"]), "tr_eff_yes_n": str(tr_eff_yes["n"]),
    "tr_eff_no": tr_pct(tr_eff_no["rate"]), "tr_eff_no_n": str(tr_eff_no["n"]),
    "tr_auc_base": f"{trw['base']['auc']:.2f}", "tr_auc_role": f"{trw['role']['auc']:.2f}", "tr_gain_role": tr_gain(trw["role"]["gain"]), "tr_gain_role_ci": tr_gci(trw["role"]["gain_ci90"]),
    "tr_gain_eff": tr_gain(trw["efficiency"]["gain"]), "tr_gain_eff_ci": tr_gci(trw["efficiency"]["gain_ci90"]),
    "tr_gain_prof": tr_gain(trw["profile"]["gain"]), "tr_gain_prof_ci": tr_gci(trw["profile"]["gain_ci90"]),
    "tr_s_gain_role": tr_gain(trq["role"]["gain"]), "tr_s_gain_eff": tr_gain(trq["efficiency"]["gain"]),
    "tr_s_gain_eff_ci": tr_gci(trq["efficiency"]["gain_ci90"]), "tr_s_gain_prof_ci": tr_gci(trq["profile"]["gain_ci90"]),
    "tr_pred_n": f"{TR['prediction']['won_role']['n']:,}",
    "tr_r": f"{trc['all']['r']:.2f}", "tr_r_ci": f"{trc['all']['ci90'][0]:.2f} to {trc['all']['ci90'][1]:.2f}", "tr_r_n": str(trc["all"]["n"]),
    "tr_after_yes": tr_pct(trc["starters_above_after"]["True"]["rate"]), "tr_after_no": tr_pct(trc["starters_above_after"]["False"]["rate"]),
    "tr_after_n": str(trc["starters_above_after"]["True"]["n"] + trc["starters_above_after"]["False"]["n"]),
    "tr_te_won": tr_pct(TR["by_group"]["TE"]["won_role"]["rate"]), "tr_qb_won": tr_pct(TR["by_group"]["QB"]["won_role"]["rate"]),
})
# Claims the transfers article makes. If one stops holding, rewrite the sentence.
if not (0.20 < tro["won_role"]["rate"] < 0.30 and 0.10 < tro["success"]["rate"] < 0.15):
    raise StaleProse("CFB transfers: 'most transfers did not win the role in year 1' (description) and the finding's rates are no longer near a quarter and an eighth: reread them.")
if not (trp["starter"]["won_role"]["lo"] > trp["backup"]["won_role"]["hi"] and trp["backup"]["won_role"]["lo"] > trp["little"]["won_role"]["hi"]):
    raise StaleProse("CFB transfers: 'starters won the role more often than backups, and backups more often than players with little work' no longer holds.")
if not (trw["role"]["gain_ci90"][0] > 0.05 and trq["role"]["gain_ci90"][0] > 0.05):
    raise StaleProse("CFB transfers: 'the role the season before is what predicts' (a clear gain in AUC) no longer holds.")
if not (trw["efficiency"]["gain_ci90"][0] < 0 < trw["efficiency"]["gain_ci90"][1] and abs(trw["efficiency"]["gain"]) < 0.01
        and trq["efficiency"]["gain_ci90"][0] < 0 < trq["efficiency"]["gain_ci90"][1]):
    raise StaleProse("CFB transfers: 'once you know how much he played, how well he played adds nothing measurable' no longer holds.")
if not (trw["profile"]["gain_ci90"][0] < 0 < trw["profile"]["gain_ci90"][1] and trq["profile"]["gain_ci90"][0] < 0 < trq["profile"]["gain_ci90"][1]):
    raise StaleProse("CFB transfers: 'recruiting stars and experience add nothing measurable after that' no longer holds.")
if not abs(tr_eff_yes["rate"] - tr_eff_no["rate"]) < 0.03:
    raise StaleProse("CFB transfers: 'efficient and inefficient starters won the job at the same rate' no longer holds.")
if not (trs["G5→Power"]["won_role"]["rate"] < min(trs["G5→G5"]["won_role"]["rate"], trs["Power→Power"]["won_role"]["rate"])
        and trs["G5→Power"]["won_role"]["hi"] < trs["Power→Power"]["won_role"]["lo"] + 0.10):
    raise StaleProse("CFB transfers: 'a Group of Five starter moving up wins the job less often than a starter staying at his level' no longer holds.")
if not trs["FCS→Power"]["won_role"]["rate"] == min(v["won_role"]["rate"] for v in trs.values()):
    raise StaleProse("CFB transfers: 'FCS starters moving to the Power conferences win the job least often' no longer holds.")
if not tr_top_up["hi"] < tr_top_same["lo"]:
    raise StaleProse("CFB transfers: 'even a player with half his old team's work wins the job far less often moving up' no longer holds.")
if not (0 < trc["all"]["ci90"][0] and trc["all"]["r"] < 0.3):
    raise StaleProse("CFB transfers: 'efficiency carries over only weakly for players who won the job' (r positive and small) no longer holds.")
if not TR["by_group"]["TE"]["won_role"]["rate"] == min(v["won_role"]["rate"] for v in TR["by_group"].values()):
    raise StaleProse("CFB transfers: 'tight ends win the role least often' no longer holds.")
if not (tro["won_role_y2"]["rate"] > tro["won_role"]["rate"] and tro["success_y2"]["rate"] > tro["success"]["rate"]):
    raise StaleProse("CFB transfers: 'more have won the role by the end of year 2' no longer holds.")
if not trp["starter"]["won_role"]["rate"] < 0.5:
    raise StaleProse("CFB transfers: 'even the starters' rate is below half' no longer holds.")
if not trp["little"]["won_role"]["n"] > max(trp["starter"]["won_role"]["n"], trp["backup"]["won_role"]["n"]):
    raise StaleProse("CFB transfers: 'players with little or no work are the largest group' no longer holds.")
if not min(trs["Power→Power"]["won_role"]["rate"], trs["G5→G5"]["won_role"]["rate"]) >= 0.5:
    raise StaleProse("CFB transfers: 'starters who stayed at their level won the job about half the time or more' no longer holds.")
if not TR["by_group"]["QB"]["won_role"]["rate"] == max(v["won_role"]["rate"] for v in TR["by_group"].values()):
    raise StaleProse("CFB transfers: 'quarterbacks won the role most often' no longer holds.")
tr_up_same = [(tr_band[("up", b)]["rate"], tr_band[("same", b)]["rate"]) for (d, b) in tr_band if d == "up" and ("same", b) in tr_band]
if not (all(u < m for u, m in tr_up_same) and max(m - u for u, m in tr_up_same) == tr_top_same["rate"] - tr_top_up["rate"]):
    raise StaleProse("CFB transfers chart: 'at every share, moving up wins the role less often, and the gap is widest for players "
                     "who had most of the work' no longer holds.")
up_moves = ("G5→Power", "FCS→Power", "FCS→G5")
if not max(trs[m]["won_role"]["rate"] for m in up_moves) < min(v["won_role"]["rate"] for k, v in trs.items() if k not in up_moves):
    raise StaleProse("CFB transfers chart: 'for starters, the moves up a level are the lowest rates' no longer holds.")

write_numbers("cfb", N, "cfb/export_site_data.py")
