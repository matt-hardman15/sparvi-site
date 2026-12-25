"""What the Jacksonville article's "rest of the field" section reads (REV-22): the numbers its sentences print, the
table of teams, and the claims those sentences make. `field.json` is written once by field.py from the plays as they
stood on the article's day; `results.json` is the article's own frozen file. Called by nfl/export_site_data.py."""
from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

from sparvi.io import StaleProse

OUT = Path(__file__).parent / "output"
SHOWN = 0.01            # the table lists a team that was first in at least 1% of the resamples


def load() -> dict:
    return json.loads((OUT / "field.json").read_text(encoding="utf-8"))


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def pct(share: float) -> str:
    """A share as a whole percent, halves up: the rule the page's table uses (Math.round), so a sentence and the table
    never print one share two ways."""
    return f"{math.floor(100 * share + 0.5)}%"


def _width(field: dict) -> float:
    """The width of the ranges, in percent (the file records the two quantiles they run between)."""
    lo, hi = field["range"]
    return 100 * (hi - lo)


def _parts(field: dict, published: dict) -> dict:
    by = {t["team"]: t for t in field["teams"]}
    rest = [t for t in field["teams"] if t["team"] not in (published["team"], published["rival"])]
    return {"me": by[published["team"]], "rival": by[published["rival"]], "rest": rest,
            "next": max(rest, key=lambda t: t["p_first"]),         # the likeliest other team to be first
            "third": max(rest, key=lambda t: t["net"]),            # the best other team by its own number
            "shown": [t for t in field["teams"] if t["p_first"] >= SHOWN]}


def numbers(field: dict, published: dict, names: dict[str, str]) -> dict[str, str]:
    """The section's numbers, formatted as its sentences print them."""
    p = _parts(field, published)
    me, rv = p["me"], p["rival"]
    count = {1: "one game", 2: "two games", 3: "three games"}
    return {
        "jax_field_pair": pct(field["p_pair_first"]),
        "jax_field_rival_first": pct(rv["p_first"]),
        "jax_field_others": str(sum(t["p_first"] > 0 for t in p["rest"])),
        "jax_field_next": names[p["next"]["team"]], "jax_field_next_p": pct(p["next"]["p_first"]),
        "jax_field_shown": str(len(p["shown"])),
        "jax_field_top3": pct(me["p_top3"]), "jax_field_rival_top3": pct(rv["p_top3"]),
        "jax_field_rank_lo_ord": ordinal(me["rank_lo"]), "jax_field_rank_hi_ord": ordinal(me["rank_hi"]),
        "jax_field_rival_rank_hi_ord": ordinal(rv["rank_hi"]),
        "jax_field_net": f"{me['net']:+.3f}", "jax_field_net_lo": f"{me['net_lo']:+.3f}", "jax_field_net_hi": f"{me['net_hi']:+.3f}",
        "jax_field_rival_net": f"{rv['net']:+.3f}",
        "jax_field_rival_net_lo": f"{rv['net_lo']:+.3f}", "jax_field_rival_net_hi": f"{rv['net_hi']:+.3f}",
        "jax_field_gap": f"{field['gap']:.3f}", "jax_field_gap_lo": f"{field['gap_lo']:+.2f}", "jax_field_gap_hi": f"{field['gap_hi']:+.2f}",
        "jax_field_third": names[p["third"]["team"]], "jax_field_third_net": f"{p['third']['net']:+.3f}",
        "jax_field_min_share": pct(SHOWN), "jax_field_range": f"{_width(field):.0f}%",
        "jax_weeks_complete": str(field["weeks_complete"]),
        "jax_week_games": count.get(field["week_games"], f"{field['week_games']} games"),
    }


def table(field: dict, published: dict, names: dict[str, str]) -> dict:
    """The page's table: the teams that were first in at least 1% of the resamples."""
    return {"week": field["week"], "samples": field["samples"], "range_pct": round(_width(field)), "min_share": SHOWN, "teams": [
        {"team": t["team"], "name": names.get(t["team"], t["team"]), "games": t["games"], "net": round(t["net"], 3),
         "net_lo": round(t["net_lo"], 3), "net_hi": round(t["net_hi"], 3), "p_first": round(t["p_first"], 4),
         "p_top3": round(t["p_top3"], 4), "rank_lo": t["rank_lo"], "rank_hi": t["rank_hi"]}
        for t in _parts(field, published)["shown"]]}


def check(field: dict, published: dict) -> None:
    """Refuse a file that is not the article's resampling, and any claim the section makes that no longer holds."""
    pb = published["bootstrap"]
    if (field["p_first"], field["p_ahead_of_rival"], field["samples"], field["season"], field["week"]) != (
            pb["p_first"], pb["p_ahead_of_rival"], pb["samples"], published["season"], published["week"]):
        raise StaleProse("JAX article: field.json is not the resampling the article published (rerun nfl/jacksonville/field.py).")
    p = _parts(field, published)
    me, rv, nxt, third = p["me"], p["rival"], p["next"], p["third"]
    if not (abs(me["net"] - published["net_raw"]) < 1e-6 and len(field["teams"]) == published["n_teams"]
            and abs(sum(t["p_first"] for t in field["teams"]) - 1) < 1e-9):
        raise StaleProse("JAX article: the resampled teams are not the article's (Jacksonville's unadjusted number, the team count or the shares differ).")
    if not (0 < field["week_games"] < 8 and field["weeks_complete"] == published["week"] - 1
            and date.fromisoformat(field["last_game"]).weekday() == 3):
        raise StaleProse("JAX article: 'the article's week had begun with a Thursday game, most of its games still to play' no longer holds.")
    if not (field["p_pair_first"] >= 0.75 and nxt["p_first"] < 0.10 and rv["p_first"] > 3 * nxt["p_first"]):
        raise StaleProse("JAX article: 'one of the two is first in about four resamples of five and no other team is close' no longer holds.")
    if not (me["p_first"] > rv["p_first"] and me["p_top3"] < rv["p_top3"] and me["rank_hi"] > rv["rank_hi"]):
        raise StaleProse("JAX article: 'Jacksonville is first more often than San Francisco but in the top three less often' no longer holds.")
    if not (me["rank_lo"] == 1 and me["net_lo"] > 0 and me["net_hi"] - me["net_lo"] > rv["net_hi"] - rv["net_lo"]):
        raise StaleProse("JAX article: 'Jacksonville's range is the wider of the two and stays above zero' no longer holds.")
    if not (field["gap_lo"] < 0 < field["gap_hi"] and field["gap_hi"] - field["gap_lo"] > 20 * abs(field["gap"])):
        raise StaleProse("JAX article: 'the range of the gap is many times the gap and includes zero' no longer holds.")
    if not me["net_lo"] < third["net"] < me["net"]:
        raise StaleProse("JAX article: 'the low end of Jacksonville's range is below the third team's number' no longer holds.")
