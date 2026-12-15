"""What the roster article shows (TV-4): site/data/cfb/transfer_roster.json and its prose numbers, both from
cfb/transfer_value/output/roster.json (written by hand with roster.py). Called by cfb/export_site_data.py."""
from __future__ import annotations

from cfb.transfer_value import roster as R
from sparvi.io import StaleProse


def document(res: dict) -> dict:
    def pair(x: dict) -> dict:
        return {k: {"points": x[f"{k}_overall"]["points"]["est"], "ci90": x[f"{k}_overall"]["points"]["ci90"]} for k in ("kept", "added")} | {"team_seasons": x["team_seasons"]}
    return {"seasons": res["seasons"], "by_season": res["by_season"], "tiers": res["tiers"], "teams": res["teams"],
            "kept": {scope: {part: pair(x) for part, x in parts.items()} for scope, parts in res["kept"].items()},
            "rooms": {scope: {"team_seasons": x["team_seasons"], **{g: x[f"room_{g}"]["r"] for g in R.BEST}} for scope, x in res["rooms"].items()},
            "money": {g: res["money"][g] for g in R.BEST}, "best": res["best"]}


def numbers(res: dict) -> dict:
    minus = lambda t: t.replace("-", "−")  # noqa: E731
    n1, n2 = lambda v: minus(f"{v:.1f}"), lambda v: minus(f"{v:.2f}")  # noqa: E731
    pct = lambda v: f"{100 * v:.0f}%"  # noqa: E731
    ci = lambda x, fmt=n1: f"{fmt(x[0])} to {fmt(x[1])}"  # noqa: E731
    tr = lambda x: x["transfer_back"] + x["transfer_new"]  # noqa: E731
    s, b, tiers = res["seasons"], res["by_season"], {t["tier"]: t for t in res["tiers"]}
    first, last = str(s["work"][0]), str(s["work"][-1])
    a, z, top, low, one, two = b[first]["fbs"], b[last]["fbs"], tiers["1 to 12"], tiers["51 and below"], res["teams"][0], res["teams"][1]
    k, kp, rm, sh, fc, qb = res["kept"]["fbs"], res["kept"]["power4"], res["rooms"]["fbs"], res["share"], res["forecast"], res["qb_less_rest"]
    pts = lambda x, c: x[f"{c}_overall"]["points"]  # noqa: E731
    rooms = {g: rm[f"room_{g}"] for g in R.BEST}
    N = {
        "tr_first": first, "tr_last": last, "tr_all_first": pct(tr(a["overall"])), "tr_all_last": pct(tr(z["overall"])),
        "tr_pass_last": pct(tr(z["passes"])), "tr_tak_last": pct(tr(z["tackles"])), "tr_ol_last": pct(tr(res["roster"]["OL"])),
        "tr_t_first": str(s["share"][0]), "tr_top": pct(tr(top["overall"])), "tr_low": pct(tr(low["overall"])), "tr_top_n": str(top["teams"]), "tr_low_n": str(low["teams"]),
        "tr_share_r": n2(sh["fbs"]["transfers"]["est"]), "tr_share_ci": ci(sh["fbs"]["transfers"]["ci90"], n2), "tr_share_p4": n2(sh["power4"]["transfers"]["est"]), "tr_share_p4_ci": ci(sh["power4"]["transfers"]["ci90"], n2),
        "tr_one": one["team"], "tr_one_pct": pct(tr(one)), "tr_two": two["team"], "tr_two_pct": pct(tr(two)),
        "tr_kn": f"{k['all']['team_seasons']:,}", "tr_k_last": str(s["check"][-1]), "tr_k_next": str(s["check"][0]), "tr_week": str(s["current_through_week"]),
        "tr_kept": n1(pts(k["all"], "kept")["est"]), "tr_kept_ci": ci(pts(k["all"], "kept")["ci90"]), "tr_added": n1(pts(k["all"], "added")["est"]), "tr_added_ci": ci(pts(k["all"], "added")["ci90"]),
        "tr_lead": n1(k["all"]["lead"]["est"]), "tr_lead_ci": ci(k["all"]["lead"]["ci90"]), "tr_kept_new": n1(pts(k["check"], "kept")["est"]), "tr_added_new": n1(pts(k["check"], "added")["est"]),
        "tr_lead_new": n1(k["check"]["lead"]["est"]), "tr_lead_new_ci": ci(k["check"]["lead"]["ci90"]), "tr_lead_p4": n1(kp["all"]["lead"]["est"]), "tr_lead_p4_ci": ci(kp["all"]["lead"]["ci90"]),
        "tr_m_kept_first": pct(res["means"][first]["kept_overall"]), "tr_m_kept_last": pct(res["means"][str(s["check"][-1])]["kept_overall"]),
        "tr_sd_kept": f"{100 * res['sd_check']['kept']:.0f}", "tr_sd_added": f"{100 * res['sd_check']['added']:.0f}",
        "tr_mae": n2(fc["fbs"]["mae"]["last"]), "tr_cut": n2(fc["fbs"]["both_cuts"]["est"]), "tr_cut_ci": ci(fc["fbs"]["both_cuts"]["ci90"], n2),
        "tr_ol_r": n2(rooms["OL"]["r"]["est"]), "tr_ol_r_ci": ci(rooms["OL"]["r"]["ci90"], n2), "tr_qb_r": n2(rooms["QB"]["r"]["est"]), "tr_qb_r_ci": ci(rooms["QB"]["r"]["ci90"], n2),
        "tr_qb_gap": n2(abs(qb["fbs"]["est"])), "tr_qb_gap_ci": ci([-v for v in qb["fbs"]["ci90"][::-1]], n2), "tr_qb_money": f"{res['money']['QB']:.0f}%",
        "tr_ol_pts": n1(rooms["OL"]["points"]["est"]), "tr_ol_pts_ci": ci(rooms["OL"]["points"]["ci90"]),
        "tr_label": pct(res["labels"]["labelled_new_transfer"]), "tr_label_n": f"{res['labels']['found']:,}", "tr_boot": f"{res['boot']:,}",
    }
    # Claims the article makes. If one stops holding, rewrite the sentence.
    if not 0.40 <= tr(z["overall"]) < 0.5 or not tr(z["passes"]) > 0.5 or not all(tr(b[str(y)]["fbs"]["overall"]) < tr(b[str(y + 1)]["fbs"]["overall"]) for y in s["work"][:-1]):
        raise StaleProse("Roster article: 'transfers do nearly half the work, more than half the passes, and more every season' no longer holds.")
    if not (tr(top["overall"]) < tr(low["overall"]) - 0.04 and all(x["transfers"]["ci90"][0] < 0 < x["transfers"]["ci90"][1] for x in sh.values())):
        raise StaleProse("Roster article: 'the top 12 use transfers less, and with last season equal the share shows no clear link' no longer holds.")
    if not (tr(one) > 0.6 and tr(two) < 0.2 and one["rank"] == 1 and two["rank"] == 2):
        raise StaleProse("Roster article: 'the two top-rated teams were built in opposite ways' no longer holds.")
    if not (k["all"]["lead"]["ci90"][0] > 0 and kp["all"]["lead"]["ci90"][0] > 0 and k["check"]["lead"]["ci90"][0] < 0 < k["check"]["lead"]["ci90"][1] and abs(k["check"]["lead"]["est"]) < 0.3):
        raise StaleProse("Roster article: 'keeping led adding over all seasons and was level in the last two' no longer holds.")
    if not all(pts(k[p], c)["ci90"][0] > 0 for p in ("all", "check") for c in ("kept", "added")):
        raise StaleProse("Roster article: 'both kept and added work go with a better season' no longer holds.")
    if not all(f[f"{m}_cuts"]["ci90"][0] < 0 < f[f"{m}_cuts"]["ci90"][1] for f in fc.values() for m in ("kept", "added", "both")):
        raise StaleProse("Roster article: 'neither cut the forecast's miss clearly' no longer holds.")
    if not (min(rooms, key=lambda g: rooms[g]["r"]["est"]) == "QB" and max(rooms, key=lambda g: rooms[g]["r"]["est"]) == "OL" and all(x["ci90"][1] < 0 for x in qb.values()) and max(res["money"], key=res["money"].get) == "QB"):
        raise StaleProse("Roster article: 'the quarterback room's recruiting tells least, the offensive line's most, and quarterbacks are paid the most' no longer holds.")
    if not (rooms["OL"]["points"]["ci90"][0] > 0 and res["rooms"]["power4"]["room_OL"]["points"]["ci90"][0] < 0):
        raise StaleProse("Roster article: 'the line stood out with every room together, not clearly in the power conferences' no longer holds.")
    return N
