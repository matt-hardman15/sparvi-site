"""What the transfer-class article shows (TV-1): site/data/cfb/transfer_classes.json and its prose numbers, both from
cfb/transfer_value/output/teams.json (written by hand with teams.py). Called by cfb/export_site_data.py."""
from __future__ import annotations

from cfb.transfer_value import teams as T
from sparvi.io import StaleProse

MIN_PROGRAM = 10                # skill transfers for a program to be listed


def document(res: dict) -> dict:
    rows = [dict(r) for r in res["teams"]]
    for c in ("in", "out", "hs_prior3"):
        order = sorted((r[c] for r in rows), reverse=True)
        for r in rows:
            r[f"{c}_rank"] = order.index(r[c]) + 1
    for r in rows:
        r["change"] = round(r["power"] - r["prev"], 1)
    rel = {scope: {part: {"team_seasons": x["team_seasons"], **{c: {"points": x[c]["points_per_sd"], "ci90": x[c]["points_per_sd_ci90"]} for c in T.CLASSES}}
                   for part, x in parts.items()} for scope, parts in res["relation"].items()}
    return {"seasons": res["seasons"], "classes": res["classes"], "relation": rel, "size": res["size"], "teams": rows,
            "programs": {"carry": res["programs"]["carry"], "min": MIN_PROGRAM, "rows": [r for r in res["programs"]["rows"] if r["n"] >= MIN_PROGRAM]}}


def numbers(res: dict) -> dict:
    f, p = res["relation"]["fbs"], res["relation"]["power4"]
    fc, fp, b, cy, s = res["forecast"]["fbs"], res["forecast"]["power4"], res["budget"], res["programs"]["carry"], res["seasons"]
    minus = lambda t: t.replace("-", "−")  # noqa: E731
    n1, n2 = lambda v: minus(f"{v:.1f}"), lambda v: minus(f"{v:.2f}")  # noqa: E731
    ci = lambda x, fmt=n1: f"{fmt(x[0])} to {fmt(x[1])}"  # noqa: E731
    cl = {c["season"]: c for c in res["classes"]}
    first, cur = s["fit"][0], s["current"]
    big = res["size"]["fbs"][-1]
    N = {
        "tv_first": str(first), "tv_fit_last": str(s["fit"][-1]), "tv_check_first": str(s["check"][0]), "tv_last": str(cur), "tv_week": str(s["current_through_week"]),
        "tv_n": str(f["all"]["team_seasons"]), "tv_n_fit": str(f["fit"]["team_seasons"]), "tv_n_check": str(f["check"]["team_seasons"]), "tv_p4_n": str(p["all"]["team_seasons"]),
        "tv_in": n1(f["all"]["in"]["points_per_sd"]), "tv_in_ci": ci(f["all"]["in"]["points_per_sd_ci90"]),
        "tv_out": n1(abs(f["all"]["out"]["points_per_sd"])), "tv_out_ci": ci([-v for v in f["all"]["out"]["points_per_sd_ci90"][::-1]]),
        "tv_hs": n1(f["all"]["hs_prior3"]["points_per_sd"]), "tv_hs_ci": ci(f["all"]["hs_prior3"]["points_per_sd_ci90"]),
        "tv_new": n1(f["all"]["hs_new"]["points_per_sd"]), "tv_new_ci": ci(f["all"]["hs_new"]["points_per_sd_ci90"]),
        "tv_gap": n1(f["all"]["hs_minus_in"]["points_per_sd"]), "tv_gap_ci": ci(f["all"]["hs_minus_in"]["points_per_sd_ci90"]),
        "tv_gap_check": n1(f["check"]["hs_minus_in"]["points_per_sd"]), "tv_gap_check_ci": ci(f["check"]["hs_minus_in"]["points_per_sd_ci90"]),
        "tv_p4_in": n1(p["all"]["in"]["points_per_sd"]), "tv_p4_in_ci": ci(p["all"]["in"]["points_per_sd_ci90"]),
        "tv_p4_hs": n1(p["all"]["hs_prior3"]["points_per_sd"]), "tv_p4_hs_ci": ci(p["all"]["hs_prior3"]["points_per_sd_ci90"]),
        "tv_added_first": n1(cl[first]["in_n"]), "tv_added_last": n1(cl[cur]["in_n"]), "tv_rated_first": n1(cl[first]["in_rated"]), "tv_rated_last": n1(cl[cur]["in_rated"]),
        "tv_mae_last": n2(fc["mae"]["last"]), "tv_mae_hs": n2(fc["mae"]["last_hs"]), "tv_mae_portal": n2(fc["mae"]["last_portal"]), "tv_mae_all": n2(fc["mae"]["all"]),
        "tv_gain_hs": n2(-fc["last_hs_vs_last"]["est"]), "tv_gain_hs_ci": ci([-v for v in fc["last_hs_vs_last"]["ci90"][::-1]], n2),
        "tv_gain_portal": n2(-fc["last_portal_vs_last"]["est"]), "tv_gain_portal_ci": ci([-v for v in fc["last_portal_vs_last"]["ci90"][::-1]], n2),
        "tv_big_from": str(big["from"]), "tv_big_points": n1(big["points"]), "tv_big_ci": ci(big["ci90"]), "tv_big_n": str(big["team_seasons"]),
        "tv_carry_r": n2(cy["r"]), "tv_carry_ci": ci(cy["ci90"], n2), "tv_carry_n": str(cy["programs"]), "tv_carry_min": str(cy["min_each_half"]),
        "tv_skill_n": f"{cy['players']:,}", "tv_skill_rate": f"{100 * cy['base_rate']:.0f}%", "tv_skill_first": str(cy["first"][0]), "tv_skill_last": str(cy["second"][1]),
        "tv_bud_n": str(b["teams"]), "tv_bud_r": n2(b["r"]["est"]), "tv_bud_r_ci": ci(b["r"]["ci90"], n2), "tv_bud_last": n2(b["r_with_last"]["est"]), "tv_bud_last_ci": ci(b["r_with_last"]["ci90"], n2),
        "tv_bud_given": n2(b["r_given_last"]["est"]), "tv_bud_given_ci": ci(b["r_given_last"]["ci90"], n2),
        "tv_bud_pts": n1(b["points_per_10m_given_last"]["est"]), "tv_bud_pts_ci": ci(b["points_per_10m_given_last"]["ci90"]),
        "tv_boot": f"{res['boot']:,}", "tv_min_program": str(MIN_PROGRAM),
    }
    # Claims the article makes. If one stops holding, rewrite the sentence.
    for part in ("fit", "check", "all"):
        for rel, who in ((f, "all FBS"), (p, "power conferences")):
            if not rel[part]["hs_minus_in"]["points_per_sd_ci90"][0] > 0:
                raise StaleProse(f"Transfer classes: 'prior recruiting goes with more rating than the portal class, in both sets of seasons and inside the power conferences' no longer holds ({who}, {part}).")
    if not (f["all"]["in"]["points_per_sd_ci90"][0] > 0 and p["all"]["in"]["points_per_sd_ci90"][0] > 0):
        raise StaleProse("Transfer classes: 'a better portal class does go with a better team' no longer holds.")
    if not (f["all"]["out"]["points_per_sd_ci90"][1] < 0 and abs(abs(f["all"]["out"]["points_per_sd"]) - f["all"]["in"]["points_per_sd"]) < 0.6):
        raise StaleProse("Transfer classes: 'losses cost about as much as arrivals add' no longer holds.")
    if not f["all"]["hs_new"]["points_per_sd_ci90"][0] < 0 < f["all"]["hs_new"]["points_per_sd_ci90"][1]:
        raise StaleProse("Transfer classes: 'the newest recruiting class adds nothing measurable yet' no longer holds.")
    if not (fc["last_hs_vs_last"]["ci90"][1] < 0 and fc["last_portal_vs_last"]["ci90"][0] < 0 < fc["last_portal_vs_last"]["ci90"][1]):
        raise StaleProse("Transfer classes: 'recruiting improved the forecast and the portal class did not clearly' no longer holds.")
    if not all(fp[k]["ci90"][0] < 0 < fp[k]["ci90"][1] for k in ("last_hs_vs_last", "last_portal_vs_last", "all_vs_last")):
        raise StaleProse("Transfer classes: 'inside the power conferences neither improved the forecast clearly' no longer holds.")
    if not all(x["ci90"][0] < 0 < x["ci90"][1] for x in res["size"]["fbs"]):
        raise StaleProse("Transfer classes: 'no class size stood clearly above or below what was expected' no longer holds.")
    if not cy["ci90"][0] < 0 < cy["ci90"][1]:
        raise StaleProse("Transfer classes: 'a program's hit rate did not carry over' no longer holds.")
    if not (b["r"]["ci90"][0] > 0 and b["r_with_last"]["est"] > b["r"]["est"] and b["r_given_last"]["ci90"][0] < 0 < b["r_given_last"]["ci90"][1]):
        raise StaleProse("Transfer classes: 'budgets track last season's rating more closely than this one's, and add nothing clear beyond it' no longer holds.")
    return N
