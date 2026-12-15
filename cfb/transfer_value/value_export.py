"""What the portal-price article shows (TV-2, TV-3): site/data/cfb/transfer_price.json and its prose numbers, from
cfb/transfer_value/output/value.json (value.py, by hand) and predict.json (predict.py, on a runner). Called by cfb/export_site_data.py."""
from __future__ import annotations

import json

from cfb.transfer_value import predict as P
from cfb.transfer_value import value as V
from sparvi.io import StaleProse

MIN_CELL = 10                   # a ranking group with fewer players is counted, and its average is not shown
NAMES = {"QB": "qb", "RB": "rb", "WR": "wr", "TE": "te"}


def predicted() -> dict:
    return json.loads(P.OUT.read_text(encoding="utf-8"))


def document(res: dict, pred: dict) -> dict:
    keep = lambda x: {k: x[k] for k in ("n", "vor", "won_role")} if x["n"] >= MIN_CELL else {"n": x["n"]}  # noqa: E731
    return {"classes": res["classes"], "n": res["n"], "top": V.TOP, "min": MIN_CELL, "tiers": {p: {g: {t: keep(x) for t, x in q.items()} for g, q in a.items()} for p, a in res["tiers"].items()},
            "positions": {g: {"n": x["n"], "vor": x["vor"], "price": x["price"]} for g, x in res["positions"].items()}, "players": res["players"], "class_n": res["class"]["class"],
            "halves": {"seasons": pred["seasons"], **{k: {g: {c: x[c] for c in ("n_high", "n_low", "high", "low", "gap")} for g, x in pred["halves"][k].items() if g != "all"} for k in ("projected", "last_role")}}}


def predict_numbers(p: dict) -> dict:
    """TV-3: the fit model's projected share and last season's share as guides to who plays and what he returns."""
    n1, n2 = lambda v: f"{v:.1f}".replace("-", "−"), lambda v: f"{v:.2f}".replace("-", "−")  # noqa: E731
    ci = lambda x, fmt=n2: f"{fmt(x[0])} to {fmt(x[1])}"  # noqa: E731
    sh, rt, by, hv, v = p["alone"]["share"], p["alone"]["return"], p["beyond_ranking"]["return"], p["halves"], p["vault"]
    gap, q, r = p["projected_minus_role"], hv["projected"]["QB"], hv["last_role"]["QB"]
    others = [hv[k][g]["gap"]["ci90"] for k in ("projected", "last_role") for g in ("RB", "WR", "TE")]
    if not (gap["share"]["ci90"][0] > 0 and sh["last_role"]["est"] > sh["ranking"]["est"]):
        raise StaleProse("Portal price: 'the projection was the best guide to who plays, then last season, then the ranking' no longer holds.")
    if not (by["projected"]["ci90"][0] > 0 and by["projected"]["est"] < 0.15 and max(x["est"] for x in rt.values()) < 0.15 and gap["return"]["ci90"][0] < 0 < gap["return"]["ci90"][1]):
        raise StaleProse("Portal price: 'the return is barely predictable, and the projection is not clearly better than last season's role' no longer holds.")
    if not (q["gap"]["ci90"][0] > 5 and r["gap"]["ci90"][0] > 5 and all(lo < 0 < hi for lo, hi in others)):
        raise StaleProse("Portal price: 'the split separated quarterbacks and no other position clearly' no longer holds.")
    if not v["projected"] > v["share_before"] > v["transfer_rating"]:
        raise StaleProse("Portal price: 'the 2026 test put the projection first too' no longer holds.")
    return {"tq_n": f"{p['n']:,}", "tq_of": f"{p['of']:,}", "tq_first": str(p["seasons"][0]), "tq_last": str(p["seasons"][-1]),
            "tq_s_fit": n2(sh["projected"]["est"]), "tq_s_role": n2(sh["last_role"]["est"]), "tq_s_rank": n2(sh["ranking"]["est"]), "tq_s_gap": n2(gap["share"]["est"]), "tq_s_gap_ci": ci(gap["share"]["ci90"]),
            "tq_r_fit": n2(rt["projected"]["est"]), "tq_r_role": n2(rt["last_role"]["est"]), "tq_r_rank": n2(rt["ranking"]["est"]), "tq_r_by": n2(by["projected"]["est"]), "tq_r_by_ci": ci(by["projected"]["ci90"]),
            "tq_r_gap_ci": ci(gap["return"]["ci90"], lambda v: f"{v:.3f}".replace("-", "−")), "tq_q_hi": n1(q["high"]), "tq_q_lo": n1(q["low"]), "tq_q_n": str(q["n_high"] + q["n_low"]), "tq_q_ci": ci(q["gap"]["ci90"], n1),
            "tq_q_rhi": n1(r["high"]), "tq_q_rlo": n1(r["low"]), "tq_v_season": str(v["season"]), "tq_v_n": str(v["n"]), "tq_v_fit": n2(v["projected"]), "tq_v_role": n2(v["share_before"]), "tq_v_rank": n2(v["transfer_rating"])}


def numbers(res: dict) -> dict:
    n1, n2 = lambda v: f"{v:.1f}".replace("-", "−"), lambda v: f"{v:.2f}".replace("-", "−")  # noqa: E731
    ci = lambda x, fmt=n1: f"{fmt(x[0])} to {fmt(x[1])}"  # noqa: E731
    pct = lambda v: f"{100 * v:.0f}%"  # noqa: E731
    money = lambda v: f"${v / 1e6:g} million" if v >= 1e6 else f"${v // 1000:,}K"  # noqa: E731
    pos, con, sig, role, sec, tiers = res["positions"], res["concentration"], res["signals"], res["signals_role"], res["second"], res["tiers"]
    espn, espn26, cbs = V.SURVEYS[0], V.SURVEYS[2], V.SURVEYS[1]
    N = {"tp_n": f"{res['n']:,}", "tp_first": str(res["classes"]["first"]), "tp_past_last": str(res["classes"]["past_last"]), "tp_named": str(res["classes"]["named"]),
         "tp_class_n": f"{res['class']['class']:,}", "tp_rated": pct(res["rated"]), "tp_top": str(V.TOP), "tp_boot": f"{V.BOOT:,}"}
    for g, k in NAMES.items():
        x, e = pos[g], pos[g]["price"][espn]
        N |= {f"tp_{k}_n": str(x["n"]), f"tp_{k}": n1(x["vor"]["est"]), f"tp_{k}_ci": ci(x["vor"]["ci90"]), f"tp_{k}_role": pct(x["won_role"]["est"]),
              f"tp_{k}_price": f"{money(e['low'])} to {money(e['high'])}", f"tp_{k}_per": n1(e["per_million"]), f"tp_{k}_per_ci": ci(e["ci90"]), f"tp_{k}_zero": pct(con[g]["at_or_below_zero"])}
    q = tiers["power"]["QB"]
    for t, k in (("top10", "a"), ("11to25", "b"), ("26to50", "c"), ("rest", "d")):
        N |= {f"tp_qb_{k}": n1(q[t]["vor"]["est"]), f"tp_qb_{k}_ci": ci(q[t]["vor"]["ci90"])}
    band = {k: res["bands"]["QB"][f"CBS Sports 2026 {k}"] for k in ("high", "average", "low")}
    N |= {"tp_cbs_high": money(band["high"][0]), **{f"tp_cbs_{k}": f"{money(band[k][0])} to {money(band[k][1])}" for k in ("average", "low")}}
    N |= {"tp_qb_tenth": pct(con["QB"]["top_tenth_share"]), "tp_qb_tenth_n": str(con["QB"]["top_tenth"]),
          "tp_qb_had": n1(tiers["had_role"]["QB"]["top10"]["vor"]["est"]), "tp_qb_had_n": str(tiers["had_role"]["QB"]["top10"]["n"]), "tp_qb_had_ci": ci(tiers["had_role"]["QB"]["top10"]["vor"]["ci90"]),
          "tp_qb_not": n1(tiers["no_role"]["QB"]["top10"]["vor"]["est"]), "tp_qb_not_n": str(tiers["no_role"]["QB"]["top10"]["n"]), "tp_qb_not_ci": ci(tiers["no_role"]["QB"]["top10"]["vor"]["ci90"]),
          "tp_v_rank": n2(sig["r"]["ranking"]["est"]), "tp_v_last": n2(sig["r"]["last season"]["est"]), "tp_v_gap_ci": ci(sig["last_minus_ranking"]["ci90"], n2),
          "tp_r_rank": n2(role["r"]["ranking"]["est"]), "tp_r_last": n2(role["r"]["last season"]["est"]), "tp_r_both": n2(role["r"]["both"]["est"]), "tp_r_gap_ci": ci(role["last_minus_ranking"]["ci90"], n2),
          "tp_s_n": str(sig["n_fit"]), "tp_s_check": str(sig["n_check"]),
          "tp_y2_stay": pct(sec["stayed"]["est"]), "tp_y1": n1(sec["year1"]["est"]), "tp_y2": n1(sec["year2"]["est"]), "tp_y2_ci": ci(sec["change"]["ci90"]), "tp_y2_gain": n1(sec["change"]["est"]),
          "tp_y2_late": pct(sec["by_role"]["did_not"]["won_role_2"]["est"]), "tp_y2_again": pct(sec["by_role"]["won"]["won_role_2"]["est"]),
          "tp_again_n": str(sec["again"]["n"]), "tp_again": n1(sec["again"]["vor_diff"]["est"]), "tp_again_ci": ci(sec["again"]["vor_diff"]["ci90"]),
          "tp_beat_top": pct(res["class"]["beat"]["top10"]["beat"]), "tp_beat_top_n": str(res["class"]["beat"]["top10"]["n"])}
    best = res["players"][0]
    cheap = next(r for r in res["players"] if r["tier"] == "rest")
    for k, r in (("best", best), ("cheap", cheap)):
        N |= {f"tp_{k}": r["player"], f"tp_{k}_team": r["team"], f"tp_{k}_vor": n1(r["vor"]), f"tp_{k}_exp": n1(r["expected"])}
    # Claims the article makes. If one stops holding, rewrite the sentence.
    for s in (espn, cbs, espn26):
        if not all(x["ci90"][0] > 0 for x in res["qb_minus"][s].values()):
            raise StaleProse(f"Portal price: 'quarterbacks returned the most for the money at every survey's prices' no longer holds ({s}).")
    if not pos["TE"]["vor"]["ci90"][0] < 0 < pos["TE"]["vor"]["ci90"][1]:
        raise StaleProse("Portal price: 'a tight end's receiving return was not clearly above a backup's' no longer holds.")
    if not (all(pos[g]["vor"]["ci90"][0] > 0 for g in ("QB", "RB", "WR")) and all(0.4 <= con[g]["at_or_below_zero"] <= 0.6 for g in ("QB", "RB", "WR"))):
        raise StaleProse("Portal price: 'about half of the best-ranked returned no more than a backup' no longer holds.")
    if not (q["top10"]["vor"]["est"] > 1.5 * q["11to25"]["vor"]["est"] > 3 * q["26to50"]["vor"]["est"] and q["top10"]["vor"]["ci90"][0] > q["11to25"]["vor"]["ci90"][1] and 0.45 <= con["QB"]["top_tenth_share"] <= 0.6):
        raise StaleProse("Portal price: 'quarterback return falls steeply with ranking' or 'about half of it came from a tenth of them' no longer holds.")
    per = [q[t]["vor"]["est"] / m for t, m in (("top10", band["high"][0]), ("11to25", sum(band["average"]) / 2), ("26to50", sum(band["low"]) / 2))]
    if not per[0] > per[1] > per[2]:
        raise StaleProse("Portal price: 'return fell faster than price going down the quarterback ranking' no longer holds.")
    if not (q["26to50"]["vor"]["ci90"][0] < 0 and q["rest"]["vor"]["ci90"][0] < 0):
        raise StaleProse("Portal price: 'below the top 25 the average quarterback was not clearly better than a backup' no longer holds.")
    if not tiers["had_role"]["QB"]["top10"]["vor"]["ci90"][0] > tiers["no_role"]["QB"]["top10"]["vor"]["est"]:
        raise StaleProse("Portal price: 'a top-ten quarterback who had been a starter returned far more than one who had not' no longer holds.")
    if not (role["r"]["last season"]["est"] > role["r"]["ranking"]["est"] and sig["r"]["ranking"]["est"] > sig["r"]["last season"]["est"] and all(x["last_minus_ranking"]["ci90"][0] < 0 < x["last_minus_ranking"]["ci90"][1] for x in (sig, role))):
        raise StaleProse("Portal price: 'last season leads on who plays, ranking on return, and neither gap is clear' no longer holds.")
    if not (sec["change"]["ci90"][0] > 0 and sec["again"]["vor_diff"]["ci90"][0] < 0 < sec["again"]["vor_diff"]["ci90"][1] and sec["again"]["role_diff"]["est"] >= 0):
        raise StaleProse("Portal price: 'those who stayed returned more in year two' or 'second-time transfers did no worse' no longer holds.")
    return N
