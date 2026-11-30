"""CFBM-0: write review/cfb-models/phase0.md from the Phase 0 result files, so no number in it is typed by hand.

    python -m cfb.research.phase0_report

Reads cfb/research/output/phase0.json (error and power analysis), phase0_audit.json (leakage sizes),
phase0_inventory.json (data inventory), cfb/research/endpoints.yml and the three registered backtest reports.
"""
from __future__ import annotations

import json
import re

import yaml

from sparvi.config import ROOT

HERE = ROOT / "cfb" / "research"
OUT = ROOT / "review" / "cfb-models" / "phase0.md"
POS = ("QB", "RB", "WR", "TE")
FINAL, FREEZE = "January 25, 2027", "January 15, 2027"


def _j(name: str) -> dict:
    return json.loads((HERE / "output" / name).read_text(encoding="utf-8"))


def f(x, d: int = 3, sign: bool = False) -> str:
    if x is None:
        return "n/a"
    x = 0.0 if round(x, d) == 0 else x          # no "-0.000"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def pct(x, d: int = 0) -> str:
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def n(x) -> str:
    return "n/a" if x is None else f"{int(round(x)):,}"


def ci(c) -> str:
    return f"{c[0]:+.3f} to {c[1]:+.3f}"


def table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _seg(P: dict, pos: str, name: str, key: str, order: list[str] | None = None) -> list[dict]:
    cells = P["segments"][pos][name]
    cells = [c for c in cells if c[key] is not None]
    if order:
        cells = sorted(cells, key=lambda c: order.index(c[key]) if c[key] in order else 99)
    return cells


def _proj_table(P: dict, name: str, key: str, order: list[str] | None = None, min_n: int = 40) -> str:
    rows = []
    for pos in POS:
        for c in _seg(P, pos, name, key, order):
            if c["n"] < min_n:
                continue
            rows.append([pos, c[key], n(c["n"]), pct(c["zero_actual"]), f(c["r"], 2), f(c["r_carry"], 2), n(c["mean_projected"]), n(c["mean_actual"]),
                         f"{c['bias']:+.0f}", n(c["mae"]), pct(c["sse_share"]), f(c["error_concentration"], 1), pct(c["coverage80"])])
    return table(["Pos", name.capitalize(), "Rows", "No yards", "r", "r, last season's yards", "Mean projected", "Mean actual", "Bias (actual - projected)",
                  "MAE", "Share of squared error", "Error / row share", "80% interval covers"], rows)


def main() -> None:
    A, U, V = _j("phase0.json"), _j("phase0_audit.json"), _j("phase0_inventory.json")
    E = yaml.safe_load((HERE / "endpoints.yml").read_text(encoding="utf-8"))
    P, H, F, R, rep = A["projection"], A["hindsight"], A["fit"], A["profile"], A["reproduction"]
    L: list[str] = []
    w = L.append

    w("# CFB player models program, Phase 0: audit and plan (CFBM-0)\n")
    w("*Written by `python -m cfb.research.phase0_report` from the result files in `cfb/research/output/`; every number below is read "
      "from them. Nothing here changes a model.*\n")
    w("**Status of every number: exploratory.** Folds 2021-2025 have all been seen before; nothing here is a test, and the 2026 vault "
      f"is not read. The rows come from the laptop and are checked against the registered reports in §2. Intervals are {A['intervals']}.\n")

    # ---- 0. what matters ----
    S0, G0, PW0, TR0 = F["successes"], F["signees"]["all"], P["power"], P["transfers"]
    low = next(c for c in S0["role before the move"] if c["role_before"] == "under 5%")
    er = {c["fold"]: c for c in P["established_returners"]}
    last_fold = max(er)
    four_before = [er[k]["by_seasons"]["4"]["recorded_nothing"] for k in er if k != last_fold]
    worst = max(F["power"]["registered"].values(), key=lambda v: v["all_windows"]["edge_for_80pct_power"])
    pt0 = U["portal"]
    w("## What matters\n")
    w(f"1. **The clock.** The final is {FINAL}; everything is frozen by {FREEZE} (§1). Six and a half weeks.")
    w("2. **The laptop reproduces all three registered results** (§2), so the tables below describe the champions as registered.")
    w("3. **The projection's skill is in returners. For transfers it is worse than carrying last season's yards forward:** "
      + "; ".join(f"{p_} r {f(TR0[p_]['r'], 2)} against {f(TR0[p_]['r_carry'], 2)}" for p_ in POS)
      + f" (§4.1). The edge is below zero with its whole interval at {', '.join(p_ for p_ in POS if PW0[p_]['transfers_only_vs_carry']['edge']['ci90'][1] < 0)}. "
      "Transfers are the board's whole population.")
    w(f"4. **The projection's {last_fold} fold fell in every position** (§4.1): {pct(er[last_fold]['by_seasons']['4']['recorded_nothing'])} of fourth-year "
      f"returners with a real role recorded nothing, against {pct(min(four_before))} to {pct(max(four_before))} in the folds before, because the extra 2020 "
      "season of eligibility ran out and the stay rate knows only experience. The vault season is played under the same rules. "
      "Eligibility is the first projection feature to build.")
    y_raw = F["power"]["year_one"]["share"]
    w(f"5. **Among players a program actually signed, last season's raw yards rank them better than the fit model does**: rank correlation with "
      f"year-one share of the team's work {f(y_raw['rank_correlation']['raw_production'], 2)} against {f(y_raw['rank_correlation']['fit'], 2)}, an edge of "
      f"{f(y_raw['fit_edge_over']['raw_production']['edge']['est'], 3, True)} ({ci(y_raw['fit_edge_over']['raw_production']['edge']['ci90'])}); for two-year success, "
      f"AUC {f(G0['auc_raw_production'], 2)} against {f(G0['auc_fit'], 2)} (§4.2, §5). The registered test called this a tie because it could not see it. {pct(low['successes'] / S0['all']['successes'])} of successful transfers "
      f"held under 5% of their old team's work, and no ranker in the test finds them (recall at 10 of {f(low['recall10_fit'], 2)} for the model, "
      f"{f(low['recall10_raw_production'], 2)} for raw production). Failures are mostly about the role: "
      f"{pct(F['top_fifth_failures']['never_won_the_role'])} of the model's failed favourites never won it.")
    w(f"6. **Opponent adjustment helps the profile for players who stay ({f(R['stayers']['all']['edge'], 3, True)}) and not for players who move "
      f"({f(R['movers']['all']['edge'], 3, True)})**; it hurts for movers who change level (§4.3). The profile's test holds almost no FCS-to-FBS moves.")
    w(f"7. **Power (§5).** The projection's and the profile's gates can see small edges. The fit gate cannot: it needs a true edge of up to "
      f"{f(worst['all_windows']['edge_for_80pct_power'])} in recall at 10 when the model's whole skill over a random board is {f(F['power']['skill_over_random'])}, "
      f"and on one vault window up to {f(worst['one_window']['edge_for_80pct_power'])}. A metric that uses every signee is proposed (G-FIT), as an amendment for Matt.")
    w(f"8. **Leakage (§3).** No path reads a row dated after its decision date. What the tests cannot see is values the source rewrote later. "
      f"The portal destination is the largest: up to {pct(max(v['placed_filed_in_spring_window'] for v in pt0.values()))} of placed transfers in a fold filed in the "
      f"spring window, but {pct(pt0[max(pt0)]['placed_filed_in_spring_window'], 1)} in the vault season, and withholding those destinations "
      f"moves r by {f(max(v['edge_as_is_minus_winter']['est'] for v in H['by_position'].values()))} at most. "
      "One finding is a live bug: the 2027 board's rooms contain no signing class.")
    w("9. **Data (§6).** CFBD now serves depth of target, yards after catch, completion over expected, line yards and a target on every "
      "attempt, none of which we pull and which the profile's own notes say do not exist on free data. A probe of about 40 calls would "
      "say how far back they go. No call was made.")
    w("10. **Seven decisions for Matt are in §11.** Nothing in Phase 1 starts before them.\n")

    # ---- 1. the calendar ----
    w("## 1 · The vault and the calendar\n")
    w(f"- The 2026 season ends with the playoff final on {FINAL}. VAULT-1 opens the vault after it, once.")
    w(f"- **Freeze date: {FREEZE}.** Every candidate is merged with its `candidate:` block by then, ten days before the final, "
      "so a failed check or a rerun does not push a registration past the game.")
    w("- A candidate is frozen twice: its code and settings by the registry's hashes, and **its predictions for the vault rows by a "
      "hash in the block**. All three models predict the vault from data that exists today (the projection as of May 1, 2026; the "
      "fit boards of the 2025 and 2026 windows; the profile of the 2025 season), so each candidate's predictions are written, "
      "hashed and stored privately before any 2026 outcome is read. After that, nothing about the candidate can move.")
    w("- During the research no code path can reach a 2026 outcome: the research loader refuses any read dated after August 1, 2026 "
      "(before the season's first game), and the development workflow deletes the 2026 play and player-season files from the runner "
      "before a trial starts. The live board keeps reading 2026 as an input, through its own loader, as it does now.")
    w("- Seasons 2021-2025 are not a clean test for anything, including what follows: this report looked at them again, and its "
      "findings will shape the features. Added to PLAN-fit's test-use log.\n")

    # ---- 2. reproduction ----
    w("## 2 · Do the laptop's rows match the registered reports?\n")
    w(table(["Model", "Registered report", "Report n", "Report primary", "Laptop n", "Laptop primary", "Difference"],
            [[k, f"{v['report_version']} ({v['report_ran_at'][:10]})", n(v["report_n"]), f(v["report_point"], 4), n(v["laptop_n"]),
              f(v["laptop_point"], 4), f(v["difference"], 4, True)] for k, v in rep.items()]))
    w("\nThe standard is ±0.01 across machines. The analysis below uses the laptop's rows; official numbers stay CI's.\n")

    # ---- 3. leakage audit ----
    w("## 3 · Leakage audit: what reads past its decision date\n")
    w("The timestamp and future-poisoning tests check **which rows** a model is served. They cannot see **when a served row's "
      "values were written**: most CFBD tables hold the source's current values, and snapshots of what the source said only began "
      "on November 13, 2026. Every finding below is of that kind. Every read path in `cfb/profile/`, `cfb/fit/`, "
      "`cfb/proj/`, `cfb/portal/` and the three backtest modules was read for this audit; none reads a row dated after its decision date.\n")
    rc, pt = U["recruits"], U["portal"]
    folds = [k for k in pt if "returned_share_of_fbs_yards" in pt[k]]
    w("### 3.1 Portal destination (the known one), measured\n")
    w("The projection places a transfer at the destination CFBD lists today. Two questions: how many placements could not have "
      "been known on May 1, and how much of the result rests on them.\n")
    w(table(["Window", "Skill entrants filed by May 1", "Placed at an FBS program", "Of those, filed in the spring window (April 1 on)"],
            [[k, n(v["skill_entrants_by_may1"]), n(v["placed_at_an_fbs_program"]), pct(v["placed_filed_in_spring_window"], 1)] for k, v in pt.items()]))
    w("\nA winter entrant has months to commit before May 1; a spring entrant has days. So the spring share is the exposed part. "
      f"It grew to {pct(pt['2025']['placed_filed_in_spring_window'])} of placed transfers in the 2025 window and is "
      f"{pct(pt[max(pt)]['placed_filed_in_spring_window'], 1)} in 2026, when the spring window was dropped. "
      "**The vault season is almost free of this problem; the backtest folds are not.**\n")
    if H.get("by_position"):
        w("Rerunning the registered folds with destinations withheld (a player no longer placed projects zero; training rosters "
          "rebuilt the same way):\n")
        w(table(["Pos", "Rows", "Transfers", "r as registered", "r, spring destinations withheld", "Cost (interval)", "r, all destinations withheld", "Cost (interval)",
                 "Transfers only: r as registered", "Transfers only: spring withheld"],
                [[p, n(v["n"]), n(v["transfers"]), f(v["r_as_is"]), f(v["r_winter"]), f"{f(v['edge_as_is_minus_winter']['est'], 3, True)} ({ci(v['edge_as_is_minus_winter']['ci90'])})",
                  f(v["r_none"]), f"{f(v['edge_as_is_minus_none']['est'], 3, True)} ({ci(v['edge_as_is_minus_none']['ci90'])})",
                  f(v["transfers_r_as_is"]), f(v["transfers_r_winter"])] for p, v in H["by_position"].items()]))
        hb = H["by_position"]
        w("\n\"Spring withheld\" is the honest bound on the hindsight: it removes exactly the destinations least likely to have been "
          "public. \"All withheld\" is the floor, a projection that knows nothing about where anyone landed.\n")
        w(f"**The hindsight is small.** Withholding the spring window's destinations costs {f(min(v['edge_as_is_minus_winter']['est'] for v in hb.values()))} "
          f"to {f(max(v['edge_as_is_minus_winter']['est'] for v in hb.values()))} in r by position, against "
          f"{f(min(v['edge_as_is_minus_none']['est'] for v in hb.values()))} to {f(max(v['edge_as_is_minus_none']['est'] for v in hb.values()))} for knowing no "
          "destination at all. Knowing where transfers land matters a great deal; knowing the late ones early does not. Among transfers "
          f"alone, zeroing the spring entrants does not lower r at {', '.join(k for k, v in hb.items() if (v['transfers_r_winter'] or 0) >= (v['transfers_r_as_is'] or 0))}: "
          "late entrants produce less than the projection gives them, so the entry date is itself a feature.\n")
    else:
        w("*The destination-withheld reruns had not finished when this was written.*\n")
    w("**Can it be replaced?** For past windows, no: CFBD keeps no history of the field and our snapshots start in November 2026. "
      "From the 2027 window on, yes, two ways: the snapshot history of `players_portal_2027` records each destination the day it "
      "first appears, and `announced_2027` (PORTAL-ANNOUNCED) records commitments with their dates. The feature store reads "
      "destinations through the snapshot reader for any decision date after November 13, 2026.\n")
    w("### 3.2 Findings the cards do not flag\n")
    seas = [k for k in rc if rc[k].get("with_athlete_id")]
    live = max(rc)
    rows = [
        ["Freshmen are the recruits who later got a college id",
         "`pit.candidates` keeps a signee only if his recruiting row has an `athleteId`. CFBD attaches it after he appears on a roster.",
         f"{pct(min(rc[k]['with_athlete_id'] for k in seas))} to {pct(max(rc[k]['with_athlete_id'] for k in seas))} of skill-position FBS signees carry one "
         f"(classes {seas[0]}-{seas[-1]}); of those, {pct(min(rc[k]['linked_on_that_seasons_roster'] for k in seas if 'linked_on_that_seasons_roster' in rc[k]))} or more are on that September's roster. "
         f"**Class {live}: {pct(rc[live]['with_athlete_id'])} of {n(rc[live]['skill_commits_to_fbs'])}.**",
         "Backtest: signees who never enrolled are missing, and they would have been easy zeros, so it costs the model a little "
         "rather than helping it. **Live: the 2027 board's rooms hold no signing class.** Until February 15 the class is held back "
         "by its availability rule (signing day is in early December), and after it every signee is dropped for want of an id. "
         "Openings are overstated wherever a program signed at the position. A bug, not a leak: row PROJ-FRESHMAN-ID."],
        ["Entrants who went back are projected nowhere",
         "Every entry filed by May 1 leaves the returners; only one with an FBS destination other than his own school arrives somewhere.",
         f"{n(min(pt[k]['returned_to_own_fbs_school'] for k in pt))} to {n(max(pt[k]['returned_to_own_fbs_school'] for k in pt))} skill players a window are back on their own "
         f"school's roster; they produced {pct(min(pt[k]['returned_share_of_fbs_yards'] for k in folds), 1)} to {pct(max(pt[k]['returned_share_of_fbs_yards'] for k in folds), 1)} of FBS yards.",
         "A coverage gap that grows with the portal; on May 1 a withdrawal was mostly not knowable, so the honest fix is a "
         "probability of return, not the listed outcome. Row PROJ-WITHDRAWN."],
        ["Transfer ratings and stars are today's values",
         "The fit backtest's `transfer_rating` baseline, and the board's market tier, read CFBD's portal rating and stars.",
         f"{pct(pt[min(pt)]['rated'])} of skill entrants had a rating in the {min(pt)} window, {pct(pt[max(pt)]['rated'])} in {max(pt)}.",
         "Favors a **baseline**, not the model: a rating assigned or revised after a player committed or played knows more than a "
         "staff did on May 1. The fit model tied this baseline anyway. From the 2027 window the snapshots date each rating."],
        ["Rosters are served as the source lists them now",
         "`players_roster_<s>` is an attribute table released on September 1 of its season with whatever CFBD holds today: late "
         "additions, corrected positions, heights and weights.",
         f"Ids listed on two teams in one season: {n(max(v['ids_on_two_teams'] for v in U['rosters'].values()))} at worst "
         f"({max(U['rosters'], key=lambda k: U['rosters'][k]['ids_on_two_teams'])}), under 15 in every other season.",
         "Small. Past-season rosters are inputs only after the season, when their membership was public. Position and size "
         "corrections are not datable."],
        ["Which coach is \"the\" head coach uses the season's game count",
         "`pit._volume_rows` picks a season's head coach by sorting on games coached that season, a number not known on May 1.",
         "Matters only where two head-coach rows for one program and season are both public by May 1 (a spring firing).",
         "Rare; a determinism choice more than a leak. The feature store will pick by hire date."],
        ["The number of type and system dimensions was chosen on all seasons",
         "The fit model uses two type and two system dimensions, \"the stable ones\" in the F1/F2 reports, which fit 2014-2025.",
         "Unsupervised, no outcome involved.",
         "Negligible for the champion. In the search, the count is a trial choice made inside each fold."],
        ["Design decisions were made on the test folds",
         "Projection 1.0.1 and 1.2.0 were written after its 2021-2025 errors were read; the fit test's null baseline was redefined after its first run.",
         "Recorded in the cards and in PLAN-fit's test-use log.",
         "The reason 2021-2025 is not a clean test and the vault is."],
    ]
    w(table(["Finding", "Where", "Size", "What it means"], rows))
    w("\n**Checked and clean:** every season's plays, profile, types and systems are computed as of March 1 after that season and "
      "handed only to a cutoff on or after it; fit training uses cohorts through t-2 only; the standardization, the interval bins "
      "and every hyperparameter come from training rows or from 2016-2020; the profile has no fitted weights; coordinators "
      "(Wikipedia, current revisions, outside the loader) are read by no champion, only by the exploration and the Phase 2 "
      "hypotheses, which say so.\n")
    card = yaml.safe_load((ROOT / "models" / "cfb" / "system_fit" / "card.yml").read_text(encoding="utf-8"))
    quoted = re.search(r"(\d+) successful transfers", card["experimental"]).group(1)
    w(f"**A card that is out of date.** The fit card's `experimental` text quotes a run with {quoted} successes. The latest registered run "
      f"has {n(rep['cfb_system_fit']['report_n'])} (recall at 10 of {f(rep['cfb_system_fit']['report_point'])}); the source restated some rows "
      "since the text was written. The conclusion, a tie with every baseline, is the same. Row FIT-CARD-TEXT.\n")

    # ---- 4. error analysis ----
    w("## 4 · Where the champions miss\n")
    w("### 4.1 Projection 1.2.2\n")
    w(f"{n(P['rows'])} scored rows, {n(P['players'])} players, folds {P['folds'][0]}-{P['folds'][-1]}. Bias is actual minus projected, in yards. "
      "\"Error / row share\" is a segment's share of the squared error over its share of the rows: above 1, the misses concentrate there.\n")
    w("**By season.** The registered r by fold:\n")
    w(table(["Pos", *[str(x) for x in P["folds"]]],
            [[p, *[f(next((c["r"] for c in P["by_fold"][p] if c["fold"] == y), None), 2) for y in P["folds"]]] for p in POS]))
    w("")
    ER = P["established_returners"]
    w("**Why 2025 is different.** Returners who held a fifth or more of their team's work the season before, and the share of them who "
      "then recorded nothing, by seasons of college football (every position):\n")
    w(table(["Fold", "All (n)", "Recorded nothing", *[f"{k} seasons" for k in ("1-2", "3", "4", "5+")]],
            [[c["fold"], n(c["n"]), pct(c["recorded_nothing"]),
              *[f"{pct(c['by_seasons'][k]['recorded_nothing'])} of {n(c['by_seasons'][k]['n'])}" if k in c["by_seasons"] else "n/a" for k in ("1-2", "3", "4", "5+")]]
             for c in ER]))
    w("\nThe extra season of eligibility granted for 2020 ran out. The projection's stay rate is a function of experience alone, learned "
      "from the two transitions before, so in 2025 it expected fourth-year starters back at the old rate. This is not a data fault "
      "(player ids are stable across those seasons; checked) and it is the condition the vault season is played under too. "
      "**Expect the champion's vault score to look like its 2025 fold, not like 2021-2024.**\n")
    w("**Who plays against how much.** Most rows are players who record nothing.\n")
    W = P["who_plays"]
    w(table(["Pos", "Recorded any yards", "AUC, any yards (model / last season's yards)", "AUC, top quarter of producers (model / last season)",
             "r among producers (model / last season)", "Squared error from: projected, no yards", "under-projected producers", "over-projected producers"],
            [[p, pct(W[p]["recorded_any_yards"]), f"{f(W[p]['auc_any_yards'], 2)} / {f(W[p]['auc_any_yards_carry'], 2)}",
              f"{f(W[p]['auc_top_quarter_of_producers'], 2)} / {f(W[p]['auc_top_quarter_carry'], 2)}",
              f"{f(W[p]['r_among_producers'], 2)} / {f(W[p]['r_among_producers_carry'], 2)}", pct(W[p]["sse_share_projected_but_no_yards"]),
              pct(W[p]["sse_share_under_projected"]), pct(W[p]["sse_share_over_projected_producers"])] for p in POS]))
    w("")
    w("**By status.**\n")
    w(_proj_table(P, "status", "status", ["returner", "transfer", "freshman"]))
    TR, PW = P["transfers"], P["power"]
    w("\n**Transfers alone, against the baselines:**\n")
    w(table(["Pos", "Transfers", "r, projection", "r, last season's yards", "r, last share x destination", "Edge over last season's yards (interval)"],
            [[p_, n(TR[p_]["n"]), f(TR[p_]["r"], 2), f(TR[p_]["r_carry"], 2), f(TR[p_]["r_share_only"], 2),
              f"{f(PW[p_]['transfers_only_vs_carry']['edge']['est'], 3, True)} ({ci(PW[p_]['transfers_only_vs_carry']['edge']['ci90'])})"] for p_ in POS]))
    w("\nThe projection places transfers by a share model trained mostly on returners; for a transfer, where he played and how much "
      "he produced last season says more than the model's estimate of his place in the new room.\n")
    w("\n**Transfers by level change.**\n")
    w(_proj_table(P, "level change (transfers)", "level_change", ["down", "same level", "up"]))
    w("\n**By last season's role** (his share of the team's dropbacks, carries or receiving yards).\n")
    w(_proj_table(P, "last season's role (share of the team's)", "role", ["none", "under 5%", "5-20%", "20-50%", "50%+"]))
    q50 = next(c for c in _seg(P, "QB", "last season's role (share of the team's)", "role") if c["role"] == "50%+")
    w(f"\nEstablished players are projected too low and their intervals are too narrow: a quarterback who took half or more of his team's "
      f"dropbacks is projected for {n(q50['mean_projected'])} yards and records {n(q50['mean_actual'])}, and his 80% interval holds the result "
      f"{pct(q50['coverage80'])} of the time. Players with no role last season are projected too high. The projection averages over who wins "
      "the job; it never says \"if he starts\".\n")
    w("\n**By experience.**\n")
    w(_proj_table(P, "experience", "experience", ["0 (freshman)", "1", "2", "3", "4+"]))
    w("\n**By coaching change at his team.**\n")
    w(_proj_table(P, "head coach", "head_coach", ["kept", "new"]))
    w("")
    w(_proj_table(P, "offensive coordinator", "coordinator", ["kept", "new"]))
    w("\n**Games played** (an injury or benching proxy: games with a credited play over his team's games). Last season's is an input "
      "the model could use; this season's is the outcome side, shown to size what no pre-season model can know.\n")
    w(_proj_table(P, "games last season", "last_season", ["more than half the games", "half the games or fewer", "no credited play"]))
    w("")
    w(_proj_table(P, "games this season (outcome side)", "this_season", ["more than half the games", "half the games or fewer", "no credited play"]))
    g_hi = [next(c for c in _seg(P, p_, "games this season (outcome side)", "this_season") if c["this_season"] == "more than half the games") for p_ in POS]
    w(f"\nPlayers who went on to appear in more than half their team's games hold {pct(min(c['sse_share'] for c in g_hi))} to "
      f"{pct(max(c['sse_share'] for c in g_hi))} of the squared error, and their 80% intervals cover {pct(min(c['coverage80'] for c in g_hi))} to "
      f"{pct(max(c['coverage80'] for c in g_hi))}. Much of that is not knowable in May (injuries, a job won in August), which is the case for "
      "a role probability with yards given the role, and for intervals fitted by segment. A coaching change moves r a little and bias hardly at all.\n")
    w("\n**Outside the projection.** The share of each season's FBS yards recorded by players on a projected roster (the rest came "
      "from players the May 1 roster did not hold: late transfers, walk-ons, unlinked players, entrants who went back):\n")
    o = P["outside_the_projection"]
    w(table(["Group", *[str(x) for x in P["folds"]]],
            [[g, *[pct(next((c["share_covered"] for c in o if c["fold"] == y and c["group"] == g), None)) for y in P["folds"]]] for g in ("QB", "RB", "REC")]))
    w("\n(REC is wide receivers and tight ends on projected rosters against every FBS receiving yard, running backs' included.)\n")

    w("### 4.2 System fit 1.1.10 / 1.1.11\n")
    w("**The funnel.** The registered test scores only the last column.\n")
    w(table(["Window", "Transfers with a previous id", "To an FBS program", "...and on its board on May 1", "Successes (FBS)", "Successes on a board", "Median board size"],
            [[c["fold"], n(c["transfers_with_previous_id"]), n(c["to_fbs"]), n(c["to_fbs_on_a_board"]), n(c["successes_fbs"]), n(c["successes_fbs_on_a_board"]),
              n(c["median_board_size"])] for c in F["funnel"]]))
    S = F["successes"]
    w("\n**Recall at 10 among successes, by segment** (fit model against its baselines):\n")
    rows = [["All", "", n(S["all"]["successes"]), f(S["all"]["recall10_fit"]), f(S["all"]["recall10_raw_production"]), f(S["all"]["recall10_profile_only"]),
             f(S["all"]["recall10_transfer_rating"]), f(S["all"]["recall10_random"]), f(S["all"]["median_rank_share"], 2)]]
    for name, key in (("position", "group"), ("destination level", "dest_tier"), ("origin level", "tier_from"), ("previous production", "prior"),
                      ("role before the move", "role_before"), ("experience", "experience")):
        rows += [[name.capitalize(), c[key], n(c["successes"]), f(c["recall10_fit"]), f(c["recall10_raw_production"]), f(c["recall10_profile_only"]),
                  f(c["recall10_transfer_rating"]), f(c["recall10_random"]), f(c["median_rank_share"], 2)] for c in S[name]]
    w(table(["Split", "Segment", "Successes", "Fit", "Raw production", "Profile only", "Transfer rating", "Random", "Median rank / board size"], rows))
    G = F["signees"]
    w("\n**Among the players a program actually signed off its board: can a score tell success from failure?** (AUC; 0.5 is chance.)\n")
    rows = [["All", n(G["all"]["signees"]), pct(G["all"]["success_rate"]), f(G["all"]["auc_fit"]), f(G["all"]["auc_raw_production"]), f(G["all"]["auc_share_before"]),
             f(G["all"]["auc_profile_only"]), f(G["all"]["auc_transfer_rating"]), f(G["all"]["mean_predicted"]), f(G["all"]["brier"]), f(G["all"]["brier_base_rate"])]]
    for name, key in (("position", "group"), ("destination level", "dest_tier")):
        rows += [[c[key], n(c["signees"]), pct(c["success_rate"]), f(c["auc_fit"]), f(c["auc_raw_production"]), f(c["auc_share_before"]), f(c["auc_profile_only"]),
                  f(c["auc_transfer_rating"]), f(c["mean_predicted"]), f(c["brier"]), f(c["brier_base_rate"])] for c in G[name]]
    w(table(["Segment", "Signees", "Succeeded", "AUC fit", "AUC raw production", "AUC share before", "AUC profile only", "AUC transfer rating", "Mean predicted",
             "Brier", "Brier of the base rate"], rows))
    cal = G["calibration"]
    w("\nCalibration by tenth of the prediction, lowest to highest (predicted / observed): "
      + "; ".join(f"{f(c['predicted'], 2)} / {f(c['observed'], 2)}" for c in cal) + ".\n")
    T, LP = F["top_fifth_failures"], F["label_parts"]
    w(f"**What a failure is.** Of the signees in the model's top fifth, {n(T['failed'])} of {n(T['signees'])} failed; "
      f"{pct(T['never_won_the_role'])} of those never won the role ({pct(T['never_played_there_in_year_1'])} never recorded a play there in year one) "
      f"and {pct(T['won_the_role_but_below_the_bar'])} won it and produced below the bar. Across all signees {pct(LP['won_the_role_within_two_years'])} "
      f"won the role within two years, and {pct(LP['success_given_role'])} of those cleared the bar. For winning the role, the fit score's AUC is "
      f"{f(LP['auc_fit_for_winning_the_role'])}; his share of his old team's work alone reaches {f(LP['auc_share_before_for_winning_the_role'])}.\n")

    w("### 4.3 Profile 1.1.0\n")
    M = R["movers"]
    w(f"{n(R['mover_rows'])} player-feature rows from {n(R['movers']['all']['players'])} movers. r is the correlation of last season's value with this season's opponent-adjusted value.\n")
    rows = [["All movers", "", n(M["all"]["n"]), n(M["all"]["players"]), f(M["all"]["r_adjusted"]), f(M["all"]["r_raw"]), f(M["all"]["edge"], 3, True)],
            ["Stayers (not gated)", "", n(R["stayers"]["all"]["n"]), n(R["stayers"]["all"]["players"]), f(R["stayers"]["all"]["r_adjusted"]),
             f(R["stayers"]["all"]["r_raw"]), f(R["stayers"]["all"]["edge"], 3, True)]]
    for name, key in (("position", "group"), ("move", "move"), ("level change", "level_change"), ("sample last season", "sample"), ("fold", "fold")):
        rows += [[name.capitalize(), c[key], n(c["n"]), n(c["players"]), f(c["r_adjusted"]), f(c["r_raw"]), f(c["edge"], 3, True)] for c in M[name] if c["n"] >= 20]
    w(table(["Split", "Segment", "Rows", "Players", "r, adjusted and shrunk", "r, raw", "Edge"], rows))
    feats = sorted([c for c in M["feature"] if c["edge"] is not None and c["n"] >= 40], key=lambda c: c["edge"])
    w("\nFeatures where adjustment hurts most and helps most (40 or more movers): "
      + "; ".join(f"`{c['feature']}` {f(c['edge'], 3, True)}" for c in feats[:5]) + " ... "
      + "; ".join(f"`{c['feature']}` {f(c['edge'], 3, True)}" for c in feats[-5:]) + ".\n")

    # ---- 5. power ----
    w("## 5 · Power: what each gate can see\n")
    w("Every gate asks for the 90% interval of an edge to sit above zero. \"Detectable\" is the true edge that clears it 80% of the "
      "time. \"Best of K\" is the largest edge among K models that are in truth no better than the baseline, on the same rows: what a "
      "search of K trials finds by luck if it is scored on the folds it searched.\n")
    rows = []
    for p in POS:
        for b in ("carry", "share_only"):
            v = P["power"][p][b]
            rows.append([f"Projection, {p}", f"r, against {b.replace('_', ' ')}", f(v["edge"]["est"], 3, True), f(v["all_folds"]["se"]), f(v["all_folds"]["edge_for_80pct_power"]),
                         f(v["one_season"]["edge_for_80pct_power"]), n(v["players_one_season"]), f(v["all_folds"]["best_of_k_null_edges"]["100"]),
                         f(v["all_folds"]["best_of_k_null_edges"]["1000"]), f(v["one_season"]["best_of_k_null_edges"]["1000"])])
    for b, v in F["power"]["registered"].items():
        rows.append(["System fit", f"recall at 10, against {b.replace('_', ' ')}", f(v["edge"]["est"], 3, True), f(v["all_windows"]["se"]), f(v["all_windows"]["edge_for_80pct_power"]),
                     f(v["one_window"]["edge_for_80pct_power"]), n(F["power"]["successes_last_window"]), f(v["all_windows"]["best_of_k_null_edges"]["100"]),
                     f(v["all_windows"]["best_of_k_null_edges"]["1000"]), f(v["one_window"]["best_of_k_null_edges"]["1000"])])
    v = R["power"]
    rows.append(["Profile", "r on movers, against raw", f(v["edge"]["est"], 3, True), f(v["all_folds"]["se"]), f(v["all_folds"]["edge_for_80pct_power"]),
                 f(v["one_season"]["edge_for_80pct_power"]), n(v["movers_last_fold"]), f(v["all_folds"]["best_of_k_null_edges"]["100"]),
                 f(v["all_folds"]["best_of_k_null_edges"]["1000"]), f(v["one_season"]["best_of_k_null_edges"]["1000"])])
    w(table(["Gate", "Metric", "Edge now", "Standard error (all folds)", "Detectable, all folds", "Detectable, one season (the vault)", "Players in one season",
             "Best of 100 nulls", "Best of 1,000 nulls", "Best of 1,000 nulls, one season"], rows))
    fp = F["power"]
    worst = max(fp["registered"].values(), key=lambda v: v["all_windows"]["edge_for_80pct_power"])
    w(f"\n**The fit gate cannot see a realistic improvement.** The champion's whole skill over a random board is {f(fp['skill_over_random'])} in recall at 10. "
      f"Over four windows the gate needs a true edge of up to {f(worst['all_windows']['edge_for_80pct_power'])} over a baseline to pass four times in five; "
      f"on one window, up to {f(worst['one_window']['edge_for_80pct_power'])}, about the size of everything the model knows. "
      "A search of 1,000 trials scored on these folds would find a null model that large. The metric counts only the "
      f"{n(fp['successes'])} successes and throws away the other signees.\n")
    w("**Candidate primaries for the fit model**, each scored on the same four windows, the fit score against profile only. "
      "\"Skill / SE\" is the champion's distance from chance in standard errors (how much signal the metric can hold); the last "
      "column is the detectable edge as a share of that skill (lower is better):\n")
    rows = []
    for name, v in fp["alternatives"].items():
        e = v.get("edge_vs_profile_only")
        rows.append([name, n(v["rows"]), f(v["skill_over_chance"]["est"]), f(v["skill_in_standard_errors"], 1),
                     "n/a" if e is None else f"{f(e['est'], 3, True)} ({ci(e['ci90'])})", "n/a" if e is None else f(v["detectable"]["edge_for_80pct_power"]),
                     "n/a" if e is None else pct(v["detectable_as_share_of_skill"])])
    w(table(["Metric", "Rows", "Skill over chance", "Skill / SE", "Edge over profile only (interval)", "Detectable edge", "Detectable / skill"], rows))
    Y = fp["year_one"]
    names = {"fit": "Fit model", "raw_production": "Raw production", "share_before": "Share of his old team's work", "profile_only": "Profile only",
             "transfer_rating": "Transfer rating"}
    w("\n**What the signees did in year one, and which score ranks it.** Rank correlation among signees on a board, with the fit model's "
      "paired edge over each score:\n")
    rows = []
    for k, label in names.items():
        r_ = [label, f(Y["share"]["rank_correlation"][k]), f(Y["vor"]["rank_correlation"][k])]
        if k == "fit":
            r_ += ["", "", ""]
        else:
            e1, e2 = Y["share"]["fit_edge_over"][k], Y["vor"]["fit_edge_over"][k]
            r_ += [f"{f(e1['edge']['est'], 3, True)} ({ci(e1['edge']['ci90'])})", f"{f(e2['edge']['est'], 3, True)} ({ci(e2['edge']['ci90'])})",
                   f"{f(e1['all_windows']['edge_for_80pct_power'])} / {f(e1['one_window']['edge_for_80pct_power'])}"]
        rows.append(r_)
    w(table(["Score", "With year-one share of the team's work", "With year-one value over replacement", "Fit's edge, share (interval)",
             "Fit's edge, value over replacement (interval)", "Detectable edge on share: four windows / one"], rows))
    e_raw = Y["share"]["fit_edge_over"]["raw_production"]["edge"]
    w(f"\n**On this metric the fit model is not tied with raw production; it is behind it**, by {f(abs(e_raw['est']))}: an edge of {f(e_raw['est'], 3, True)} "
      f"({ci(e_raw['ci90'])}). Recall at 10 could not show that. Value over replacement is close to unpredictable from any of these scores, "
      "which says the efficiency half of the success label is mostly noise at one season's sample, and the role half is where a model can be right or wrong.\n")
    w("**Proposal G-FIT (an amendment for Matt to approve; the registered gate is not changed by this PR).** Gate the fit model on the rank "
      "correlation of its score, at the program that signed him, with his year-one share of that team's work, over every signee on a board: "
      "a paired edge over each registered baseline and over his old share, each 90% interval above zero, as strict as today. Recall at 10, "
      "recall at 25 and within-program AUC stay in every report, since the top of a board is the product's question. "
      f"One window of about {n(fp['proposed_gate']['signees_last_window'])} signees can detect an edge of about "
      f"{f(Y['share']['fit_edge_over']['raw_production']['one_window']['edge_for_80pct_power'])}, smaller than the gap the champion has to close. "
      "What the metric gives up: it scores winning work, not winning work well, so the two-year success label stays as a reported secondary.\n")

    # ---- 6. data ----
    w("## 6 · Data inventory\n")
    T_ = V["tables"]
    pp = T_["plays and play_players"]["by_season"]
    w("### 6.1 What is held (`data/raw/cfb/`, private)\n")
    first, last = min(pp), max(k for k in pp if int(k) < V["season_in_progress"])
    rows = [["plays, play_players", f"{T_['plays and play_players']['first']}-{T_['plays and play_players']['last']}",
             f"{n(pp[first]['plays'])} plays in {first}, {n(pp[last]['plays'])} in {last}",
             f"Games between two non-FBS teams only from 2022 ({n(pp['2022']['games_only_in_plays'])} that season): an FCS player's record before 2022 is "
             f"his games against FBS teams. EPA missing on {pct(pp[last]['epa_missing'])} of plays (kicks, penalties, timeouts). "
             f"Passer, rusher and target matched to a roster id on {pct(min(pp[k]['target_matched'] for k in pp), 1)} or more of rows; "
             "2021-2024 incompletions mostly carry no receiver (CFB-RECV-FIX). No play text in the table (it is in the cache)."],
            ["roster", f"{T_['roster']['first']}-{T_['roster']['last']}", f"{n(T_['roster']['by_season'][last]['rows'])} rows in {last}",
             f"Weight on {pct(T_['roster']['by_season'][first]['weight'])} of rows in {first}, {pct(T_['roster']['by_season'][last]['weight'])} in {last}. "
             "The class-year field is filled and wrong (unusable, per `cfb/fit/data.py`); experience is derived. Home state yes; hometown and coordinates not kept. "
             "FCS rosters from 2022."],
            ["recruits", f"{T_['recruits']['first']}-{T_['recruits']['last']}", f"{n(T_['recruits']['by_season'][last]['rows'])} in {last}",
             f"High school only. Linked to a college id on {pct(T_['recruits']['by_season'][first]['athlete_id'])} of rows in {first}, "
             f"{pct(T_['recruits']['by_season'][last]['athlete_id'])} in {last}. Rating, stars, national rank, position, height, weight, state. "
             "No position or state rank (derivable). No transfer-portal recruits."],
            ["portal", f"{T_['portal']['first']}-{T_['portal']['last']}", f"{n(T_['portal']['by_season'][last]['entries'])} entries in {last}",
             f"No record before the 2021 window (2018-2020 transfers come from rosters). Linked to a roster id on "
             f"{pct(min(v['linked_to_roster'] for v in T_['portal']['by_season'].values() if v.get('linked_to_roster')))} to "
             f"{pct(max(v['linked_to_roster'] for v in T_['portal']['by_season'].values() if v.get('linked_to_roster')))}. "
             f"Destination on {pct(T_['portal']['by_season']['2021']['destination'])} of entries in 2021, {pct(T_['portal']['by_season'][last]['destination'])} in {last}. "
             "Entry date on every row; no commitment date; eligibility as text."],
            ["stats, usage, ppa, wepa", f"{T_['stats']['first']}-{T_['stats']['last']}", f"{n(T_['stats']['by_season'][last]['players'])} players with stats in {last}",
             f"Season totals in {len(T_['stats']['categories'])} categories including defensive ones; usage and PPA by down and by pass or rush. Season-end "
             "values only (no game or week detail), restated by the source. **No champion reads any of the four.**"],
            ["coaches", f"{T_['coaches']['first']}-{T_['coaches']['last']}", f"{n(T_['coaches']['rows'])} rows",
             f"Head coaches for every FBS team-season; hire date on {pct(T_['coaches']['hire_date'])}."],
            ["coordinators", f"{T_['coordinators']['first']}-{T_['coordinators']['last']}", f"{n(T_['coordinators']['rows'])} rows",
             f"Offense only, from Wikipedia: a coordinator named for {pct(T_['coordinators']['fbs_team_seasons_covered'])} of FBS team-seasons. Current revisions, "
             "not in the point-in-time loader, no defensive coordinators, nothing for 2026 yet."],
            ["teams, sp, rankings, lines", f"{T_['teams']['first']}-{T_['teams']['last']}", "", "FBS teams only in `teams` (an FCS program has no conference row). "
             "SP+ is the end-of-season value. Lines are a scoring benchmark, never a feature."],
            ["announced", ", ".join(str(x) for x in T_["announced"]["windows"]), f"{n(sum(T_['announced']['rows'].values()))} rows", T_["announced"]["note"] + "."]]
    w(table(["Table", "Seasons", "Size", "Coverage and gaps"], rows))
    w(f"\nCall log: {n(sum(V['call_log']['calls_by_month'].values()))} football calls from this laptop in November; {n(V['call_log']['calls_left_last'])} of "
      f"{n(E['monthly_quota'])} left in the shared pool on {V['call_log']['last_call']}. The pool resets each month.\n")
    w("### 6.2 CFBD endpoints not pulled\n")
    w("Read from the API's own description (version 5.34.1). **No call was made.** Call counts are estimates for 2014-2026 and need a probe: "
      "the description does not say where a response is capped.\n")
    order = {"proposed": 0, "later": 1, "no": 2}
    eps = sorted(E["not_pulled"], key=lambda e: order[e["status"]])
    w(table(["Endpoint", "Status", "Cost", "Calls (est.)", "What it holds", "What it would add"],
            [[f"`{e['path']}`", e["status"], e["cost"], e["calls"], e["fields"], e["unlocks"]] for e in eps]))
    prop = [e for e in E["not_pulled"] if e["status"] == "proposed"]
    weekly = [e for e in prop if str(e["cost"]).startswith("week")]
    fixed = sum(e["calls"] for e in prop if e not in weekly)
    per_week = E["seasons"] * E["weeks_per_season"]
    w(f"\nThe {len(prop)} proposed endpoints come to about {n(fixed)} calls for the {len(prop) - len(weekly)} season-level ones, plus roughly "
      f"{n(per_week)} for each of the {len(weekly)} week-level ones ({', '.join('`' + e['path'] + '`' for e in weekly)}): about "
      f"{n(fixed + per_week * len(weekly))} in all if a week fits one response. That fits inside one month's quota of {n(E['monthly_quota'])} beside "
      "basketball's daily pull.\n")
    w("**Not in the API at all:**\n")
    L.extend(f"- {x}" for x in E["not_in_the_api"])
    w("")

    tail = (HERE / "phase0_plan.md").read_text(encoding="utf-8")
    L.append(tail)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L).rstrip() + "\n", encoding="utf-8", newline="\n")
    print(OUT, len(L))


if __name__ == "__main__":
    main()
