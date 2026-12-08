"""SYSTEM-FIT F0: portal linking rules, leave rates, and role availability on small hand-built inputs."""
import pandas as pd

from cfb.fit import data as D
from cfb.fit.portal import link


def _roster(rows):
    return pd.DataFrame(rows, columns=["id", "firstName", "lastName", "team"])


def test_portal_link_order_and_uniqueness():
    rosters = {
        2023: _roster([(1, "Jalen", "Smith Jr.", "Alpha"), (2, "Jalen", "Smith", "Bravo"), (3, "Chris", "Lee", "Alpha"),
                       (4, "Cam", "Lee", "Alpha"), (5, "Tom", "Ray", "Miami (OH)")]),
        2022: _roster([(6, "Ben", "Old", "Alpha")]),
    }
    portal = pd.DataFrame([
        {"season": 2024, "firstName": "Jalen", "lastName": "Smith", "origin": "Alpha", "destination": "X", "transferDate": "2023-12-10"},
        {"season": 2024, "firstName": "Chris", "lastName": "Lee", "origin": "Alpha", "destination": None, "transferDate": "2023-12-11"},
        {"season": 2024, "firstName": "Ben", "lastName": "Old", "origin": "Alpha", "destination": None, "transferDate": "2023-12-12"},
        {"season": 2024, "firstName": "Tom", "lastName": "Ray", "origin": "Miami", "destination": None, "transferDate": "2023-12-13"},
        {"season": 2024, "firstName": "C.", "lastName": "Lee", "origin": "Alpha", "destination": None, "transferDate": "2023-12-14"},
    ])
    out = link(portal, rosters).set_index("firstName")
    assert out.loc["Jalen", "player_id"] == "1" and out.loc["Jalen", "link_method"] == "origin_t1"   # suffix ignored
    assert out.loc["Chris", "player_id"] == "3"
    assert out.loc["Ben", "link_method"] == "origin_t2"
    assert out.loc["Tom", "link_method"] == "any_t1"
    assert pd.isna(out.loc["C.", "player_id"])            # "C. Lee" matches two players: left unlinked, never guessed


def _checked(entries, roster):
    """Entries of the first checked window against one roster season, by first name."""
    from cfb.fit.portal import CHECKED_FROM
    r = pd.DataFrame(roster, columns=["id", "firstName", "lastName", "team", "position"])
    e = pd.DataFrame([{"season": CHECKED_FROM, "firstName": f, "lastName": x, "position": pos, "origin": o, "destination": None,
                       "transferDate": None} for f, x, pos, o in entries])
    return link(e, {CHECKED_FROM - 1: r}).set_index("firstName"), r, e


def test_unique_name_at_another_school_needs_the_position_or_the_spelling():
    """PORTAL-LINK: on Dec 8 2026 rule 3 put an FCS running back on the board for a Big Ten edge the wire named
    differently, and a Big Ten quarterback for a Division II receiver. From the 2027 window a unique name is not enough."""
    roster = [(1, "Cal", "Stone", "Bayou State", "RB"), (2, "Hal", "Brook", "Big U", "QB"), (3, "Ned", "Vale", "Nicholls", "LB"),
              (4, "Ray", "Moon", "East U", "QB"), (5, "Tex", "Hill", "Texas A&M", "WR"), (6, "Corey", "Stone", "Lake U", "WR"),
              (7, "Abe", "Long", "Stonehill", None), (8, "Zed", "Zero", "Texas", "K"), (9, "Odd", "Job", "North Alabama", "ATH")]
    entries = [("Cal", "Stone", "EDGE", "Lake U"),            # another school, another position: not him
               ("Hal", "Brook", "WR", "Small College"),       # a school with no roster, another position: not him
               ("Ned", "Vale", "LB", "Nicholls State"),       # the same school under another spelling
               ("Abe", "Long", "WR", "Stonehill College"),    # ... also when the roster gives no position
               ("Ray", "Moon", "QB", "West U"),               # another school, same position: he moved twice
               ("Tex", "Hill", "CB", "Texas"),                # "Texas" is a team here, so Texas A&M is another school
               ("Odd", "Job", "S", "West Alabama")]           # a position in no family is not agreement, nor a like spelling
    out, r, e = _checked(entries, roster)
    assert out["link_method"].fillna("none").to_dict() == {"Cal": "none", "Hal": "none", "Ned": "any_t1", "Abe": "any_t1",
                                                           "Ray": "any_t1", "Tex": "none", "Odd": "none"}
    assert out.loc["Ned", "player_id"] == "3" and out.loc["Ray", "player_id"] == "4"
    # a refused link is left unlinked: it does not fall through to the origin's "C. Stone", a different man again
    assert pd.isna(out.loc["Cal", "player_id"])
    # earlier windows keep their links: the published models were fitted and tested on them
    from cfb.fit.portal import CHECKED_FROM
    before = link(e.assign(season=CHECKED_FROM - 1), {CHECKED_FROM - 2: r}).set_index("firstName")
    assert before.loc["Cal", "link_method"] == "any_t1" and before.loc["Hal", "player_id"] == "2"


def test_every_position_the_sources_use_has_a_family_or_is_left_out_on_purpose():
    from cfb.fit.portal import FAMILY
    portal = {"WR", "CB", "DL", "S", "LB", "RB", "IOL", "QB", "EDGE", "OT", "TE", "K", "P", "LS", "PRO", "OLB", "ILB", "DT", "OG",
              "WDE", "SDE", "DUAL", "OC", "APB"}
    roster = {"OL", "WR", "LB", "DL", "DB", "RB", "TE", "QB", "S", "CB", "PK", "DE", "DT", "LS", "P", "EDGE", "OT", "G", "FB", "C", "NT", "OLB"}
    assert (portal | roster) <= set(FAMILY)
    assert not {"ATH", "?", "PR", "KR"} & set(FAMILY)          # says nothing about where a man lines up


def test_leave_rates_and_availability():
    w = pd.DataFrame({"team": ["A"] * 4, "player_id": ["1", "2", "3", "4"], "share": [0.5, 0.3, 0.1, 0.1], "group": ["WR"] * 4})
    exp = pd.Series({"1": 4, "2": 2, "3": 2, "4": 5})
    played_next = {("A", "2"), ("A", "3")}
    rates = D.leave_rates([(w, set(), exp, played_next)])
    assert rates == {2: 0.0, 4: 1.0, 5: 1.0}
    ev = pd.DataFrame({"opp": ["target"] * 10, "offense": ["A"] * 10, "player_id": ["1"] * 5 + ["2"] * 3 + ["3"] * 2,
                       "play_id": [str(i) for i in range(10)], "game_id": [1] * 10})
    pos = pd.Series({"1": "WR", "2": "WR", "3": "WR"})
    portal = pd.DataFrame({"player_id": ["2"], "transferDate": ["2024-01-05T00:00:00Z"]})
    agg, rows = D.role_availability(ev, pos, portal, exp, pd.Timestamp("2024-02-01"), {2: 0.25, 4: 0.6})
    a = agg.set_index(["team", "group"]).loc[("A", "WR")]
    assert abs(a["lost_portal"] - 0.3) < 1e-9                       # player 2 entered the portal: certain
    assert abs(a["expected_other_exits"] - (0.5 * 0.6 + 0.2 * 0.25)) < 1e-9
    assert abs(a["open_share"] + a["returning"] - 1) < 1e-9
