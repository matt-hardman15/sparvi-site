"""DEF-NEED: a program's need lists for defenders are a rule, checked here on a file small enough to read."""
from cfb.portal import defense_need as DN


def _row(i, pos, lvl, dab=None, tab=None, reg=True, **kw):
    prof = {"pos": pos, "plays": 700 if reg else 100, "g": 11 if reg else 2, "reg": reg, **({} if dab is None else {"dab": dab}), **({} if tab is None else {"tab": tab})}
    return {"id": str(i), "name": f"P{i}", "from": kw.pop("frm", "Elsewhere"), "lvl": lvl, "left": 2, "prof": prof, **kw}


def _doc():
    rows = [_row(1, "LB", "Power", dab=2.0, tab=30.0), _row(2, "LB", "FCS", dab=9.0, tab=90.0), _row(3, "LB", "G5", dab=1.0, tab=60.0),
            _row(4, "EDGE", "G5", dab=7.0), _row(5, "IDL", "Power", dab=3.0), _row(6, "EDGE", "Power", dab=3.0),
            _row(7, "CB", "Power", dab=4.0, frm="Alpha"), _row(8, "S", "G5", dab=5.0, dest="Beta"), _row(9, "DB", "FCS"),
            _row(10, "LB", "Power", dab=8.0, tab=99.0, reg=False),                      # under the profile's minimums
            {"id": "11", "name": "P11", "from": "Elsewhere", "lvl": "Power"}]            # no profile at all
    programs = [{"team": "Alpha", "conf": "A", "lvl": "Power", "open": {"DL": {"tkl": 0.2}, "LB": {"tkl": 0.5}, "DB": {"tkl": 0.3}}},
                {"team": "Beta", "conf": "B", "lvl": "G5", "open": {"DL": {"tkl": 0.4}, "DB": {"tkl": 0.1}}}]
    doc = {"rooms": ["DL", "LB", "DB"], "players": rows, "programs": programs}
    doc["need"] = DN.head(rows)
    return doc


def test_a_rooms_order_is_production_above_a_backup_among_players_with_a_profile():
    need = _doc()["need"]
    assert need["order"] == {"DL": ["4", "5", "6"], "LB": ["2", "3", "1"], "DB": ["8", "7", "9"]}    # 5 and 6 tie: by id; 9 has no value: last
    assert need["by"] == {"DL": "dab", "LB": "tab", "DB": "dab"} and need["shown"] == DN.SHOWN


def test_a_programs_lists_put_its_emptiest_room_first_and_a_step_up_after_the_rest():
    doc = _doc()
    alpha = DN.program_lists(doc, "Alpha")
    assert [(room, share) for room, share, _ in alpha] == [("LB", 0.5), ("DB", 0.3), ("DL", 0.2)]
    lists = {room: rows for room, _, rows in alpha}
    assert lists["LB"] == [{"id": "1", "tier": 0}, {"id": "3", "tier": 1}, {"id": "2", "tier": 2}]     # the FCS player made the most and is last
    assert lists["DL"] == [{"id": "5", "tier": 0}, {"id": "6", "tier": 0}, {"id": "4", "tier": 1}]
    assert lists["DB"] == [{"id": "9", "tier": 2}]                # 7 is Alpha's own player; 8 is committed to Beta
    beta = DN.program_lists(doc, "Beta")
    assert [room for room, _, _ in beta] == ["DL", "DB", "LB"]    # a room with no tackles on record comes last
    lists = {room: rows for room, _, rows in beta}
    assert lists["DB"] == [{"id": "8", "tier": 0}, {"id": "7", "tier": 0}, {"id": "9", "tier": 1}]     # 8 is committed to Beta itself and stays
    assert lists["LB"] == [{"id": "3", "tier": 0}, {"id": "1", "tier": 0}, {"id": "2", "tier": 1}]     # for a Group of Five program FCS is one step


def test_seasons_left_never_changes_the_order():
    a, b = _doc(), _doc()
    for r in b["players"]:
        r["left"] = 1 if int(r["id"]) % 2 else 4
    b["need"] = DN.head(b["players"])
    assert a["need"] == b["need"] and DN.program_lists(a, "Alpha") == DN.program_lists(b, "Alpha")
