"""What a conference title game loss costs: how far the College Football Playoff committee moves a team
between its last ranking before the conference championship games and its final ranking, for the teams that
played in one, against the same measure for regular-season losses (cfb/loss_cost).

Sample: every team in the committee's last ranking before championship weekend that played a conference
championship game, completed seasons only. Title games come from CFBD's game notes where they exist (2022
on) and from title_games.csv before that; every listed game must be found in the games table in the
championship week. CFBD labels a ranking by the week it applies to, so the release labeled with the
championship week comes before the games and the next release (the next regular week, or postseason week 1
when there is none) is the final ranking.

The playoff field: the top four through 2023. From 2024, the five highest-ranked conference champions and
the seven highest-ranked other teams; before the games the champion of a conference is taken to be the
higher-ranked team in its title game.

Regular-season comparison: cfb/loss_cost's rows (one game between consecutive rankings), leaving out
championship week, reweighted to the title-game losers' mix of rank bands.

Writes cfb/title_loss/output/results.json. Deterministic (fixed bootstrap seed). ~10 seconds.

    python -m cfb.title_loss.analysis
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from cfb.loss_cost.analysis import BANDS, OUT_RANK, TOP
from cfb.loss_cost.analysis import rows as regular_rows
from cfb.title_loss.games import by_schedule
from sparvi.config import RAW, ROOT, cfb

CFG = cfb()
HERE = ROOT / "cfb" / "title_loss"
OUT = HERE / "output"
SEASONS = [s for s in CFG.seasons if s < CFG.season]
POLL = "Playoff Committee Rankings"
NOTES_FROM = 2022               # CFBD's game notes name the title games from this season on
TWELVE_FROM = 2024              # first season of the 12-team field
AUTO_BIDS, FIELD_12, FIELD_4 = 5, 12, 4
BOOT, SEED = 2000, 7
# Source errors in a final ranking, corrected here: (season, school) -> rank. CFBD lists Florida State and
# Georgia both at 5 in the 2023 final ranking and nobody at 6; the committee had Georgia sixth.
RANK_FIXES = {(2023, "Georgia"): 6}


def title_games(season: int, games: pd.DataFrame) -> pd.DataFrame:
    """The season's conference championship games: one row each, from the games table."""
    g = games[(games["seasonType"] == "regular") & games["completed"].astype(bool)]
    if season >= NOTES_FROM:
        t = g[g["notes"].fillna("").str.contains("Championship")]
        # The current season's file has no notes, so the page's table finds its games from the schedule (games.py).
        # That rule must give exactly the named games wherever the names exist.
        if set(by_schedule(games)["id"]) != set(t["id"]):
            raise ValueError(f"{season}: the schedule rule (cfb/title_loss/games.py) does not give the named title games")
    else:
        listed = pd.read_csv(HERE / "title_games.csv")
        listed = listed[listed["season"] == season]
        found = []
        for r in listed.itertuples():
            m = g[((g["homeTeam"] == r.team_a) & (g["awayTeam"] == r.team_b))
                  | ((g["homeTeam"] == r.team_b) & (g["awayTeam"] == r.team_a))]
            m = m[m["week"] == m["week"].max()]         # the pair's last meeting (some also met in the regular season)
            if len(m) != 1 or m["homeConference"].iloc[0] != r.conference:
                raise ValueError(f"{season} {r.conference}: {r.team_a} vs {r.team_b} not found once ({len(m)})")
            found.append(m)
        t = pd.concat(found)
    if t["week"].nunique() != 1 or (t["homeConference"] != t["awayConference"]).any() or len(t) < 7:
        raise ValueError(f"{season}: title games span weeks {sorted(t['week'].unique())} or cross conferences")
    return t


def releases(season: int, cfp: pd.DataFrame, week: int) -> tuple[pd.Series, pd.Series]:
    """The committee's ranking before the title games and its final one, as school -> rank."""
    reg = cfp[cfp["seasonType"] == "regular"]
    before = reg[reg["week"] == week]
    after = reg[reg["week"] == week + 1]
    if after.empty:
        after = cfp[(cfp["seasonType"] == "postseason") & (cfp["week"] == 1)]
    out = []
    for z in (before, after):
        s = z.set_index("school")["rank"].astype(int).copy()
        for (yr, school), rank in RANK_FIXES.items():
            if yr == season and z is after:
                if s.duplicated().sum() == 0:
                    raise ValueError(f"{season}: the source no longer has the error RANK_FIXES corrects; remove it")
                s[school] = rank
        if sorted(s) != list(range(1, 26)):
            raise ValueError(f"{season}: a committee ranking is not 1-25 exactly")
        out.append(s)
    return out[0], out[1]


def field(season: int, ranks: pd.Series, champions: list[str]) -> set[str]:
    """Teams in the playoff field implied by a ranking and a list of conference champions."""
    order = ranks.sort_values().index.tolist()
    if season < TWELVE_FROM:
        return set(order[:FIELD_4])
    auto = [t for t in order if t in champions][:AUTO_BIDS]
    rest = [t for t in order if t not in auto][:FIELD_12 - AUTO_BIDS]
    return set(auto) | set(rest)


def rows() -> tuple[pd.DataFrame, pd.DataFrame, dict[int, int]]:
    """Ranked title-game teams; teams that did not play one but left or entered the field; each season's title week."""
    ranks = pd.concat([pd.read_parquet(RAW / "cfb" / f"rankings_{s}.parquet") for s in SEASONS], ignore_index=True)
    ranks = ranks[ranks["poll"] == POLL]
    power = pd.read_csv(ROOT / "cfb" / "adjusted_ratings" / "output" / "power_team_week.csv").set_index(["season", "week", "team"])["rank"]
    out, idle, weeks = [], [], {}
    for season in SEASONS:
        games = pd.read_parquet(RAW / "cfb" / f"games_{season}.parquet")
        t = title_games(season, games)
        week = int(t["week"].iloc[0])
        weeks[season] = week
        r0, r1 = releases(season, ranks[ranks["season"] == season], week)
        rk = lambda s, team: 99 if team not in s.index else int(s[team])  # noqa: E731
        presumed = [g.homeTeam if rk(r0, g.homeTeam) <= rk(r0, g.awayTeam) else g.awayTeam for g in t.itertuples()]
        winners = [g.homeTeam if g.homePoints > g.awayPoints else g.awayTeam for g in t.itertuples()]
        f0, f1 = field(season, r0, presumed), field(season, r1, winners)
        played = set(t["homeTeam"]) | set(t["awayTeam"])
        for g in t.itertuples():
            for team, opp, pf, pa in ((g.homeTeam, g.awayTeam, g.homePoints, g.awayPoints),
                                      (g.awayTeam, g.homeTeam, g.awayPoints, g.homePoints)):
                if team not in r0.index:
                    continue
                p0, p1 = power.get((season, week - 1, team)), power.get((season, week, team))
                if p0 is None or p1 is None:
                    raise ValueError(f"{season} {team}: no power rating around week {week}")
                out.append({"season": season, "conference": g.homeConference, "team": team, "opp": opp,
                            "won": bool(pf > pa), "margin": int(pf - pa), "rank0": int(r0[team]),
                            "rank1": None if team not in r1.index else int(r1[team]),
                            "opp_rank0": None if opp not in r0.index else int(r0[opp]),
                            "power0": int(p0), "power1": int(p1), "field0": team in f0, "field1": team in f1})
        for team in sorted(f0 - f1 - played, key=lambda x: r0[x]):
            idle.append({"season": season, "team": team, "rank0": int(r0[team]), "rank1": rk(r1, team), "out": True})
        for team in sorted(f1 - f0 - played, key=lambda x: r1[x]):
            idle.append({"season": season, "team": team, "rank0": rk(r0, team), "rank1": int(r1[team]), "out": False})
    d = pd.DataFrame(out)
    d["fell_out"] = d["rank1"].isna()
    d["drop"] = d["rank1"].fillna(OUT_RANK) - d["rank0"]
    d["power_drop"] = d["power1"] - d["power0"]
    return d, pd.DataFrame(idle), weeks


def band(r: int) -> int:
    return next(i for i, (lo, hi) in enumerate(BANDS) if lo <= r <= hi)


def summary(z: pd.DataFrame) -> dict:
    if z.empty:
        return {"n": 0}
    return {"n": int(len(z)), "drop": round(float(z["drop"].mean()), 2), "drop_median": float(z["drop"].median()),
            "power_drop": round(float(z["power_drop"].mean()), 2), "fell_out": round(float(z["fell_out"].mean()), 3)}


def standardized(reg: pd.DataFrame, mix: np.ndarray, col: str) -> float:
    """Mean of `col` over regular-season losses, weighted to the title-game losers' share of each rank band."""
    return float(sum(w * reg.loc[reg["band"] == i, col].mean() for i, w in enumerate(mix) if w > 0))


def main() -> None:
    d, idle, weeks = rows()
    reg = regular_rows()
    reg = reg[(reg["margin"] < 0) & (reg["week"] != reg["season"].map(weeks))].copy()
    reg["band"] = reg["rank0"].map(band)
    losers, winners = d[~d["won"]], d[d["won"]]
    top = losers[losers["rank0"] <= TOP].reset_index(drop=True)
    reg_top = reg[reg["rank0"] <= TOP].reset_index(drop=True)
    top_band = top["rank0"].map(band).to_numpy()
    n_bands = len(BANDS)
    mix = np.bincount(top_band, minlength=n_bands) / len(top)
    top_k, reg_k = top[top["opp_rank0"].notna()], reg_top[reg_top["opp_ranked"]]
    mix_k = np.bincount(top_k["rank0"].map(band), minlength=n_bands) / len(top_k)

    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(BOOT):
        i = rng.integers(0, len(top), len(top))
        j = rng.integers(0, len(reg_top), len(reg_top))
        tb, rb = top.iloc[i], reg_top.iloc[j]
        m = np.bincount(top_band[i], minlength=n_bands) / len(top)
        if any(w > 0 and not (rb["band"] == k).any() for k, w in enumerate(m)):
            continue
        t_c, t_p = tb["drop"].mean(), tb["power_drop"].mean()
        r_c, r_p = standardized(rb, m, "drop"), standardized(rb, m, "power_drop")
        # The same comparison among losses to a ranked opponent only (a title game is nearly always one).
        tk, rk_ = tb[tb["opp_rank0"].notna()], rb[rb["opp_ranked"]]
        mk = np.bincount(tk["rank0"].map(band), minlength=n_bands) / max(len(tk), 1)
        if len(tk) == 0 or any(w > 0 and not (rk_["band"] == k).any() for k, w in enumerate(mk)):
            continue
        bs.append((t_c, t_p, r_c, t_c - r_c, t_c - t_p, (t_c - r_c) - (t_p - r_p),
                   tk["drop"].mean() - standardized(rk_, mk, "drop")))
    bs = np.array(bs)
    ci = lambda k: [round(float(v), 2) for v in np.percentile(bs[:, k], [5, 95])]  # noqa: E731

    by_rank = [{"lo": lo, "hi": hi, "loser": summary(losers[losers["rank0"].between(lo, hi)]),
                "winner": summary(winners[winners["rank0"].between(lo, hi)]),
                "regular": summary(reg[reg["rank0"].between(lo, hi)])} for lo, hi in BANDS]
    in_before = losers[losers["field0"]]
    exits = in_before[~in_before["field1"]]
    era = lambda z, twelve: z[(z["season"] >= TWELVE_FROM) == twelve]  # noqa: E731
    case = lambda r: {"season": int(r.season), "team": r.team, "opp": r.opp, "conference": r.conference,  # noqa: E731
                      "rank0": int(r.rank0), "rank1": None if pd.isna(r.rank1) else int(r.rank1), "lost_by": int(-r.margin)}
    points = [{"season": int(r.season), "conference": r.conference, "team": r.team, "opp": r.opp, "won": bool(r.won),
               "margin": int(r.margin), "rank0": int(r.rank0), "rank1": None if pd.isna(r.rank1) else int(r.rank1),
               "opp_rank0": None if pd.isna(r.opp_rank0) else int(r.opp_rank0), "drop": int(r.drop),
               "power0": int(r.power0), "power1": int(r.power1), "power_drop": int(r.power_drop),
               "field0": bool(r.field0), "field1": bool(r.field1)}
              for r in d.sort_values(["season", "rank0"]).itertuples()]
    res = {
        "seasons": [SEASONS[0], SEASONS[-1]], "top": TOP, "boot": BOOT, "seed": SEED, "out_rank": OUT_RANK,
        "twelve_from": TWELVE_FROM, "n_games": int(d.groupby(["season", "conference"]).ngroups), "n_teams": int(len(d)),
        "n_losers": int(len(losers)), "n_winners": int(len(winners)),
        "top_loser": summary(top), "top_loser_drop_ci90": ci(0), "top_loser_power_ci90": ci(1),
        "top_winner": summary(winners[winners["rank0"] <= TOP]),
        "regular_top": {"n": int(len(reg_top)), "drop": round(standardized(reg_top, mix, "drop"), 2),
                        "power_drop": round(standardized(reg_top, mix, "power_drop"), 2), "drop_ci90": ci(2)},
        "title_minus_regular": round(float(top["drop"].mean()) - standardized(reg_top, mix, "drop"), 2),
        "title_minus_regular_ci90": ci(3),
        "committee_minus_power": round(float(top["drop"].mean() - top["power_drop"].mean()), 2),
        "committee_minus_power_ci90": ci(4),
        # How much more the committee's gap (title game against regular season) is than the power rating's own gap.
        "gap_beyond_power": round(float((top["drop"].mean() - standardized(reg_top, mix, "drop"))
                                        - (top["power_drop"].mean() - standardized(reg_top, mix, "power_drop"))), 2),
        "gap_beyond_power_ci90": ci(5),
        "ranked_opp": {"title": summary(top_k), "regular_n": int(len(reg_k)),
                       "regular_drop": round(standardized(reg_k, mix_k, "drop"), 2),
                       "title_minus_regular": round(float(top_k["drop"].mean()) - standardized(reg_k, mix_k, "drop"), 2),
                       "title_minus_regular_ci90": ci(6)},
        "largest": max(({"season": int(r.season), "team": r.team, "rank0": int(r.rank0), "rank1": int(r.rank1), "drop": int(r.drop)}
                        for r in top.itertuples()), key=lambda c: (c["drop"], -c["season"])),
        "close": summary(top[-top["margin"] <= 7]), "big": summary(top[-top["margin"] >= 15]),
        "by_rank": by_rank,
        "field": {
            "four": {"in_before": int(len(era(in_before, False))), "out_after": int(len(era(exits, False)))},
            "twelve": {"in_before": int(len(era(in_before, True))), "out_after": int(len(era(exits, True)))},
            "exits": [case(r) for r in exits.sort_values(["season", "rank0"]).itertuples()],
            "stayed": [case(r) for r in in_before[in_before["field1"]].sort_values(["season", "rank0"]).itertuples()],
            "entered": [{"season": int(r.season), "team": r.team, "rank0": int(r.rank0), "rank1": int(r.rank1)}
                        for r in winners[~winners["field0"] & winners["field1"]].sort_values(["season", "rank0"]).itertuples()],
            "idle_out": idle[idle["out"]].drop(columns="out").to_dict("records"),
            "idle_in": idle[~idle["out"]].drop(columns="out").to_dict("records"),
        },
        "points": points,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{res['n_games']} title games with a ranked team, {SEASONS[0]}-{SEASONS[-1]}: {len(losers)} ranked losers, {len(winners)} ranked winners")
    print("top-12 losers", res["top_loser"], res["top_loser_drop_ci90"], "winners", res["top_winner"])
    print("regular (same band mix)", res["regular_top"], "title - regular", res["title_minus_regular"], res["title_minus_regular_ci90"])
    print("committee - power", res["committee_minus_power"], res["committee_minus_power_ci90"], "close", res["close"], "big", res["big"])
    print("gap beyond power", res["gap_beyond_power"], res["gap_beyond_power_ci90"], "ranked opp", res["ranked_opp"], "largest", res["largest"])
    for r in by_rank:
        print(r)
    print("field", res["field"]["four"], res["field"]["twelve"])
    for k in ("exits", "stayed", "entered", "idle_out", "idle_in"):
        print(k, [(c["season"], c["team"], c["rank0"], c["rank1"]) for c in res["field"][k]])


if __name__ == "__main__":
    main()
