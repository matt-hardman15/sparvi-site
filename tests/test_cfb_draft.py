"""NFL draft picks by program (CFB-DRAFT): the export counts what the picks table holds and names only first-round picks; the page and
the team sections say what the file says; the standing test fails on doctored copies."""
from __future__ import annotations

import copy
import json
import re
import sys

import pandas as pd
import pytest

from cfb.draft import export as X
from plausibility import cfb as suite_cfb
from sparvi.config import ROOT
from sparvi.io import SchemaError

sys.path.insert(0, str(ROOT / "site" / "build"))
import cfb_draft as cd  # noqa: E402

DATA = ROOT / "site" / "data" / "cfb"
FILL = [f"F{k:02d}" for k in range(50)]
TEAMS = [{"id": x, "slug": x.lower(), "name": x} for x in ("Alpha", "Beta", "Gamma", *FILL)]
N = len(TEAMS)


def picks(years=(2025, 2026), per=256) -> pd.DataFrame:
    """Two whole drafts: Alpha has the first three picks of each (a quarterback, then two cornerbacks), Beta the fourth
    (a punter), fifty other programs the next 245 in turn, and a college without a page the last seven."""
    rows = []
    for y in years:
        for k in range(1, per + 1):
            team = "Alpha" if k <= 3 else "Beta" if k == 4 else FILL[(k - 5) % 50] if k < 250 else "Small College"
            pos = "Quarterback" if k == 1 else "Punter" if k == 4 else "Cornerback"
            rows.append({"draftYear": float(y), "overall": float(k), "round": float(min(7, 1 + (k - 1) // 32)), "position": pos, "collegeTeam": team, "name": f"P{y}-{k}"})
    return pd.DataFrame(rows)


def test_the_export_counts_by_program_draft_round_and_position():
    doc = X.document(picks(), TEAMS)
    assert (doc["first"], doc["last"], doc["years"], doc["picks"], doc["elsewhere"]) == (2025, 2026, [2025, 2026], 512, 14) and doc["groups"] == X.GROUPS
    by = {r["team"]: r for r in doc["programs"]}
    a, b, g = by["Alpha"], by["Beta"], by["Gamma"]
    assert a == {"team": "Alpha", "total": 6, "first_round": 6, "rank": 51, "by_year": [3, 3], "by_round": [6, 0, 0, 0, 0, 0, 0], "by_group": [2, 0, 0, 0, 0, 0, 0, 4, 0],
                 "first_picks": [[2026, 1, "P2026-1", "QB"], [2026, 2, "P2026-2", "DB"], [2026, 3, "P2026-3", "DB"],
                                 [2025, 1, "P2025-1", "QB"], [2025, 2, "P2025-2", "DB"], [2025, 3, "P2025-3", "DB"]]}
    assert (b["total"], b["rank"], b["by_group"][-1]) == (2, 52, 2) and (g["total"], g["rank"]) == (0, 53)
    assert [r["team"] for r in doc["programs"]][-3:] == ["Alpha", "Beta", "Gamma"] and doc["programs"][0]["rank"] == 1 and by["F00"]["total"] == 10
    assert not suite_cfb.draft_problems(doc, [t["id"] for t in TEAMS])
    named = sum(len(r["first_picks"]) for r in doc["programs"])                     # only first-round picks are named: 32 a draft here,
    assert named == sum(r["first_round"] for r in doc["programs"]) == 64 and "P2026-40" not in json.dumps(doc)       # none from elsewhere


def test_the_export_stops_on_a_table_it_cannot_count():
    d = picks()
    for what, frame in {"an unknown position": d.assign(position=d["position"].replace("Punter", "Gunner")),
                        "a pick twice": pd.concat([d, d.iloc[:1]]), "a short draft": d[d["overall"] <= 200],
                        "a missing draft": pd.concat([d, picks(years=(2028,))]), "round eight": d.assign(round=d["round"].replace(7.0, 8.0)),
                        "no college": d.assign(collegeTeam=d["collegeTeam"].where(d["overall"] != 9))}.items():
        with pytest.raises(SchemaError):
            X.document(frame.astype({"draftYear": int, "overall": int, "round": int}), TEAMS)
            pytest.fail(what)


def test_the_standing_test_fails_on_each_doctored_file():
    good = X.document(picks(), TEAMS)
    ids = [t["id"] for t in TEAMS]

    def doctored(fn) -> list[str]:
        doc = copy.deepcopy(good)
        fn(doc)
        return suite_cfb.draft_problems(doc, ids)
    changes = {
        "a total that is not its drafts": lambda d: d["programs"][0].update(total=7),
        "first-round picks that are not round one": lambda d: d["programs"][0].update(first_round=5),
        "a rank that does not follow": lambda d: d["programs"][-2].update(rank=1),
        "a program missing": lambda d: d["programs"].pop(),
        "programs out of order": lambda d: d["programs"].reverse(),
        "picks that are not all accounted for": lambda d: d.update(elsewhere=40),
        "most picks from elsewhere": lambda d: d.update(picks=900, elsewhere=402),
        "too many picks for the drafts": lambda d: d.update(picks=560, elsewhere=62),
        "a named player outside the first round": lambda d: d["programs"][0].update(names=["Al Ace"]),
        "a first-round pick left out": lambda d: d["programs"][-3]["first_picks"].pop(),
        "a first-round pick at number 60": lambda d: d["programs"][-3]["first_picks"][0].__setitem__(1, 60),
        "a first-round pick with no name": lambda d: d["programs"][-3]["first_picks"][0].__setitem__(2, " "),
        "one pick given to two programs": lambda d: d["programs"][-2]["first_picks"].__setitem__(0, list(d["programs"][-3]["first_picks"][0])),
        "first-round picks oldest first": lambda d: d["programs"][-3]["first_picks"].reverse(),
        "25 picks in one draft": lambda d: d["programs"][0].update(total=28, by_year=[25, 3], by_round=[28, 0, 0, 0, 0, 0, 0], by_group=[2, 0, 0, 0, 0, 0, 0, 26, 0], first_round=28),
        "a draft missing from the years": lambda d: d.update(years=[2025]),
    }
    for what, fn in changes.items():
        assert doctored(fn), what


def test_the_sentences_say_what_the_counts_say():
    doc = X.document(picks(), TEAMS)
    by = {r["team"]: r for r in doc["programs"]}
    a, b, g = by["Alpha"], by["Beta"], by["Gamma"]
    assert cd.team_sentence(doc, a, "Alpha", N) == ("Alpha had 6 players picked in the NFL drafts of 2025 to 2026, 51st of the 53 programs with a page here: "
                                                    "6 in the first round. Its largest group was defensive backs (4). In the 2026 draft it had 3 picks.")
    assert cd.team_sentence(doc, b, "Beta", N) == ("Beta had 2 players picked in the NFL drafts of 2025 to 2026, 52nd of the 53 programs with a page here: "
                                                   "2 in the first round. Its largest group was kickers, punters and snappers (2). In the 2026 draft it had 1 pick.")
    assert cd.team_sentence(doc, g, "Gamma", N) == "No Gamma player was picked in the NFL drafts of 2025 to 2026."
    late = {**b, "first_round": 0, "by_year": [2, 0]}
    assert "none in the first round" in cd.team_sentence(doc, late, "Beta", N) and cd.team_sentence(doc, late, "Beta", N).endswith("it had no picks.")
    level = {**a, "by_group": [3, 0, 0, 0, 0, 0, 0, 3, 0]}
    assert "largest group" not in cd.team_sentence(doc, level, "Alpha", N)          # two groups level: neither is the largest
    assert "tied for 1st" in cd.team_sentence(doc, by["F00"], "F00", N)              # 45 programs level on ten picks
    s = cd.section(doc, a, "Alpha", N)
    assert s.startswith('<div class="explorer" id="team-draft"><h3>NFL draft picks, 2025 to 2026</h3>') and s.count("<table") == 3 and 'href="/cfb/draft/"' in s
    assert "<h4>First-round picks</h4>" in s and "<td class=l>2026</td><td>1</td><td>P2026-1</td><td>QB</td>" in s
    assert "First-round picks" not in cd.section(doc, {**b, "first_round": 0, "first_picks": []}, "Beta", N)
    assert cd.section(doc, g, "Gamma", N).count("<table") == 0


@pytest.mark.skipif(not (DATA / "draft.json").exists(), reason="no published draft file")
def test_the_published_file_makes_a_page_and_a_section_for_every_team_page():
    doc = json.loads((DATA / "draft.json").read_text(encoding="utf-8"))
    teams = json.loads((DATA / "teams.json").read_text(encoding="utf-8"))
    assert not suite_cfb.draft_problems(doc, [t["id"] for t in teams])
    (page,) = cd.build(DATA)
    assert page["path"] == "cfb/draft" and 0 < len(page["title"]) <= 51 and 120 <= len(page["desc"]) <= 155 and page["h1"]
    every = page["body"][page["body"].index('id="programs"'):]
    assert len(re.findall(r'<td class=l><a href="/cfb/teams/[a-z0-9-]+/">', every)) == len(teams)
    assert {m for m in re.findall(r'href="/cfb/teams/([a-z0-9-]+)/"', page["body"])} <= {t["slug"] for t in teams}
    assert len(re.findall(r'href="/cfb/', page["body"])) >= 3
    secs = cd.sections(DATA)
    assert set(secs) == {t["slug"] for t in teams}
    top = doc["programs"][0]
    assert f">{top['total']}</td>" in secs[next(t["slug"] for t in teams if t["id"] == top["team"])]
