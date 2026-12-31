"""The weekly email (REV-6, BULLETIN; scripts/weekly_email.py): written from site data alone, saved only as a draft,
never the same week twice, never baseball, and the key and the account's addresses never printed."""
import io
import json
import re
import sys
import urllib.error
from datetime import UTC, datetime

import pytest

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import weekly_email as W  # noqa: E402, N812


def write(tmp, sport, weeks, teams, fields):
    d = tmp / sport
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"season": 2026}), encoding="utf-8")
    (d / "teams.json").write_text(json.dumps([{"id": t, "slug": t.lower().replace(" ", "-"), "name": f"{t} Name"} for t in teams]), encoding="utf-8")
    rows = [{"id": t, "series": {k: dict(fields[t], games=fields[t].get("games", weeks)) for k in ("all", "no_gt")}} for t in teams]
    (d / "team_week_2026.json").write_text(json.dumps({"season": 2026, "weeks": weeks, "teams": rows}), encoding="utf-8")


@pytest.fixture
def data(tmp_path):
    write(tmp_path, "nfl", [1, 2, 3], ["AAA", "BBB", "CCC"], {
        "AAA": {"off_epa_adj": [0.1, 0.1, 0.20], "def_epa_adj": [0.0, 0.0, 0.05]},      # net 0.10 -> 0.15
        "BBB": {"off_epa_adj": [0.3, 0.3, 0.25], "def_epa_adj": [0.0, 0.0, 0.00]},      # net 0.30 -> 0.25
        "CCC": {"off_epa_adj": [0.0, 0.0, 0.05], "def_epa_adj": [0.0, 0.1, 0.10], "games": [1, 2, 2]}})   # did not play
    write(tmp_path, "cfb", [1, 2], ["Alpha", "Beta"], {
        "Alpha": {"power": [10.0, 12.0], "rank": [2, 1]}, "Beta": {"power": [11.0, 11.02], "rank": [1, 2]}})
    write(tmp_path, "baseball", [1, 2], ["XXX"], {"XXX": {"power": [1.0, 2.0], "rank": [1, 1]}})
    return tmp_path


def test_sections_come_from_the_rating_pages_numbers(data):
    nfl, cfb = W.sections(data)
    assert [s["sport"] for s in (nfl, cfb)] == ["nfl", "cfb"], "and never baseball"
    assert [(r["name"], r["rank"], round(r["value"], 3)) for r in nfl["rows"]] == [("BBB Name", 1, 0.25), ("AAA Name", 2, 0.15), ("CCC Name", 3, -0.05)]
    assert [(r["name"], r["rank"], r["value"]) for r in cfb["rows"]] == [("Alpha Name", 1, 12.0), ("Beta Name", 2, 11.02)]
    up, down = W.movers(nfl)
    assert [r["name"] for r in up] == ["AAA Name"] and [r["name"] for r in down] == ["BBB Name"], "a team that did not play is not a mover"
    up, down = W.movers(cfb)
    assert [r["name"] for r in up] == ["Alpha Name"] and down == [], "a change that rounds to zero is not a move"


def test_a_week_already_written_is_left_out(data):
    assert [s["sport"] for s in W.sections(data, already="weekly nfl-2026-w03")] == ["cfb"]
    assert W.sections(data, already="weekly nfl-2026-w03 cfb-2026-w02") == []
    assert [s["sport"] for s in W.sections(data, already="weekly nfl-2026-w02 cfb-2026-w01")] == ["nfl", "cfb"]


def test_a_sport_with_one_week_or_no_data_is_left_out(tmp_path):
    write(tmp_path, "nfl", [1], ["AAA"], {"AAA": {"off_epa_adj": [0.1], "def_epa_adj": [0.0]}})
    assert W.sections(tmp_path) == []


def test_the_email_links_only_the_site_with_the_newsletter_tag(data):
    parts = W.sections(data)
    page = W.render(parts, data)
    links = re.findall(r'href="([^"]+)"', page)
    assert links.pop() == "{{ unsubscribe_url }}", "Kit fills in the reader's own link; it cannot send without one"
    assert links and all(u.startswith("https://sparvi.io/") and u.endswith("utm_source=newsletter&amp;utm_medium=email&amp;utm_campaign=weekly-nfl-2026-w03-cfb-2026-w02") for u in links)
    assert "https://sparvi.io/nfl/teams/bbb/?" in page and "https://sparvi.io/cfb/tools/team-ratings.html?" in page
    assert "baseball" not in page.lower() and "<script" not in page and "<img" not in page
    assert W.subject(parts, data) == "Sparvi weekly: BBB Name on top of the NFL"
    assert W.preview(parts, data) == "This week: the NFL's records against its play and the college football ratings."
    assert "+0.250" in page and "−0.050" in page and "+12.0" in page


def test_signed_never_prints_a_negative_zero():
    assert W.signed(-0.0004, 3) == "0.000" and W.signed(0.0004, 3) == "0.000" and W.signed(-0.2, 1) == "−0.2"


class Fake:
    """Stands in for Kit: records every request and answers from a list of broadcasts."""
    def __init__(self, broadcasts=(), fail=None):
        self.requests, self.broadcasts, self.fail = [], list(broadcasts), fail

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        if self.fail:
            raise urllib.error.HTTPError(req.full_url, self.fail, "Forbidden", {}, io.BytesIO(b'{"errors": ["no"]}'))
        if req.full_url.endswith("/account"):
            body = {"user": {"email": "owner@example.com"}, "account": {"plan_type": "free", "primary_email_address": "owner@example.com",
                    "sending_addresses": [{"email_address": "owner@example.com", "is_default": True, "is_verified": True, "is_dmarc_configured": False}]}}
        else:
            body = {"broadcasts": [{"description": d} for d in self.broadcasts], "pagination": {"has_next_page": False}}
        return io.BytesIO(json.dumps(body).encode("utf-8"))


def test_covered_reads_every_broadcasts_description():
    fake = Fake(["weekly nfl-2026-w02", None, "weekly cfb-2026-w01"])
    assert W.covered("k", fake) == "weekly nfl-2026-w02  weekly cfb-2026-w01"
    req = fake.requests[0]
    assert req.full_url.startswith("https://api.kit.com/v4/broadcasts?") and req.get_header("X-kit-api-key") == "k"


def test_the_body_is_a_draft_that_records_its_weeks(data):
    body = W.draft_body(W.sections(data), datetime(2026, 12, 16, 15, 0, tzinfo=UTC), data)
    assert body["send_at"] is None and body["public"] is False, "a draft, never scheduled, never published to the web"
    assert body["description"] == "weekly nfl-2026-w03 cfb-2026-w02" and body["published_at"] == "2026-12-16T15:00:00+00:00"
    assert {"subject", "preview_text", "content"} <= set(body)


def test_check_prints_no_address_and_no_key():
    said = "\n".join(W.check("secret-key", Fake()))
    assert "plan: free" in said and "verified: yes" in said and "DMARC: no" in said
    assert "@" not in said and "secret-key" not in said


def test_a_refusal_is_reported_without_the_key():
    with pytest.raises(W.KitError) as err:
        W.call("GET", "/account", key="secret-key", opener=Fake(fail=403))
    assert "403" in str(err.value) and "no" in str(err.value) and "secret-key" not in str(err.value)


def test_without_a_key_nothing_is_asked(monkeypatch, capsys):
    monkeypatch.delenv("KIT_API_KEY", raising=False)
    assert W.main(["--draft"]) == 1 and "KIT_API_KEY is not set" in capsys.readouterr().err


def test_the_workflow_never_sends_and_runs_in_season():
    y = (ROOT / ".github" / "workflows" / "weekly-email.yml").read_text(encoding="utf-8")
    assert "KIT_API_KEY: ${{ secrets.KIT_API_KEY }}" in y and "contents: read" in y
    assert "python3 scripts/weekly_email.py --draft" in y and "send_at" not in y
    assert y.count("github.ref == 'refs/heads/main'") == 2, "a draft is written, or rewritten, from main only"
    assert "fetch-depth: 0" in y, "the basketball movers read last week's ratings from git"
    assert '"17 9 * 1-4,9-12 3"' in y, "through the basketball tournament; early, so a late start still drafts it in the morning"
    src = (ROOT / "scripts" / "weekly_email.py").read_text(encoding="utf-8")
    assert '"send_at": None' in src and src.count('"POST"') == 1 and src.count('"PUT"') == 1, "two writes to Kit, both drafts"


def test_the_real_data_makes_an_email():
    parts = W.sections()
    assert parts, "the committed site data has a basketball day or a football week"
    page = W.render(parts)
    assert len(page) < 80_000 and all(len(s["rows"]) >= 30 for s in parts)
    assert len(W.subject(parts)) <= 80 and len(W.campaign(parts)) <= 60
    assert "The week in brief" in page and page.count("<li") >= 2
    assert not re.search(r"\bnan\b|None|\{|\}(?!\})", re.sub(r"\{\{ unsubscribe_url \}\}", "", page)), "no unfilled value"


def cbb_data(tmp, through="2027-01-14"):
    d = tmp / "cbb"
    d.mkdir(parents=True, exist_ok=True)
    teams = [{"id": i, "slug": f"t{i}", "team": f"Team {i}", "conf": f"C{i % 4}", "w": 10, "l": 2, "net": 30.0 - i,
              "off": 10.0 - i / 2, "def": -20.0 + i / 2, "tempo": 68.0, "rank": i} for i in range(1, 121)]
    (d / "ratings.json").write_text(json.dumps({"season": 2027, "through": through, "teams": teams}), encoding="utf-8")
    games = {"2": [["2027-01-10", 1, "Team 1", "H", "final", 80, 70, True]],
             "1": [["2027-01-10", 2, "Team 2", "A", "final", 70, 80, True], ["2027-01-16", 3, "Team 3", "N", "scheduled", None, None, False]],
             "3": [["2027-01-16", 1, "Team 1", "N", "scheduled", None, None, False]],
             "110": [["2027-01-11", 111, "Team 111", "H", "final", 90, 50, False]]}
    (d / "team_games.json").write_text(json.dumps({"season": 2027, "through": through, "teams": games}), encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"matchup": {"efficiency": 107.0, "tempo": 68.0, "home_court": 2.3, "margin_sd": 11.5}}), encoding="utf-8")
    old = [dict(t, net=t["net"] + (3.0 if t["id"] == 1 else -4.0 if t["id"] == 2 else -9.0 if t["id"] == 110 else 0.0)) for t in teams]
    return {"season": 2027, "through": "2027-01-07", "teams": old}


def test_basketball_movers_compare_with_last_weeks_ratings_and_say_why(tmp_path):
    prior = cbb_data(tmp_path)
    s = W.cbb(tmp_path, prior)
    assert W.tag(s) == "cbb-2027-d0114" and s["since"] == "2027-01-07"
    up, down = W.movers(s)
    assert [r["name"] for r in up] == ["Team 2"] and [r["name"] for r in down] == ["Team 1"]
    assert all(r["name"] != "Team 110" for r in up), "a team outside the top 100 both weeks is not news"
    line = W.Writer([s], tmp_path).week_line(up[0], 1)
    assert "beat Team 1 (No. 1) by 10" in line and "+4.0" in line and "(1–0" in line
    assert W.cbb(tmp_path, None)["since"] is None and W.movers(W.cbb(tmp_path, None)) == ([], []), "no history, no movers"
    assert W.cbb(tmp_path, dict(prior, season=2026))["since"] is None, "never against another season"


def test_games_to_watch_use_the_matchup_pages_arithmetic(tmp_path):
    cbb_data(tmp_path)
    games = W.watch(tmp_path)
    assert len(games) == 1, "one game, listed once though both teams' schedules have it"
    g = games[0]
    assert g["neutral"] and g["fav"]["team"] == "Team 1"
    meta = json.loads((tmp_path / "cbb" / "meta.json").read_text())["matchup"]
    x = W.MATCHUP.expected(g["home"], g["away"], "n", meta)
    assert g["p"] == pytest.approx(max(x["p_a"], 1 - x["p_a"]))


def cfp_data(tmp):
    d = tmp / "cfb"
    d.mkdir(parents=True, exist_ok=True)
    teams = [{"team": n, "seed": s, "power": 20.0, "reach": [1.0, 0.5, 0.3, r], "out": None}
             for n, s, r in (("Alpha", 1, 0.45), ("Beta", 2, 0.25), ("Gamma", 8, 0.05), ("Delta", 9, 0.25))]
    games = [{"round": 0, "name": "First round", "a": "Gamma", "b": "Delta", "date": "2026-12-19", "played": False,
              "site": "a", "margin": -5.0, "lo80": -25.0, "hi80": 15.0, "p_a": 0.37}]
    (d / "cfp_bracket.json").write_text(json.dumps({"season": 2026, "teams": teams, "games": games, "champion": None,
        "model": "CFB power rating v1", "status": "experimental: a reason",
        "record": {"n": 52, "committee_right": 28, "power_right": 38, "n_disagree": 18, "power_right_when_disagree": 14,
                   "seasons": [2014, 2025]}}), encoding="utf-8")


def test_the_playoff_section_reads_the_bracket_and_states_the_models_status(tmp_path, data):
    cfp_data(data)
    c = W.cfp(data)
    assert [t["team"] for t in c["teams"]][:2] == ["Alpha", "Beta"] and c["name"] == "First round"
    page, take = W.Writer(W.sections(data), data).playoff(c)
    assert "Alpha wins the title in 45% of the ratings' simulations, the favorite by a distance" in page
    assert "Gamma is the higher seed and plays at home, but the ratings make Delta the favorite at 63%" in page
    assert "the better seed won 28 and the team with the higher power rating won 38" in page
    assert "experimental: a reason" in page, "an experimental model says so wherever its numbers appear"
    assert W.subject(W.sections(data), data) == "Sparvi weekly: Alpha at 45% for the title"
    games = json.loads((data / "cfb" / "cfp_bracket.json").read_text())
    games["champion"] = "Alpha"
    (data / "cfb" / "cfp_bracket.json").write_text(json.dumps(games))
    assert W.cfp(data) is None, "no playoff section once there is a champion"


def test_nfl_gaps_find_the_records_furthest_from_the_play():
    rows = [{"id": i, "rank": i, "w": 13 - i if i not in (3, 12) else (2 if i == 3 else 12), "l": i if i not in (3, 12) else (11 if i == 3 else 1), "t": 0}
            for i in range(1, 14)]
    over, under = W.gaps({"rows": rows})
    assert over["id"] == 12 and under["id"] == 3
    assert W.gaps({"rows": rows[:5]}) == (None, None)


def test_redraft_writes_over_the_newest_unsent_weekly_draft_only():
    class K(Fake):
        def __call__(self, req, timeout=None):
            self.requests.append(req)
            return io.BytesIO(json.dumps({"broadcasts": self.broadcasts, "pagination": {"has_next_page": False}}).encode())
    k = K([{"id": 1, "description": "weekly nfl-2026-w13", "send_at": "2026-12-10T15:00:00Z", "created_at": "2026-12-09"},
           {"id": 2, "description": "weekly nfl-2026-w14 cfb-2026-w15", "send_at": None, "status": "draft", "created_at": "2026-12-16"},
           {"id": 3, "description": "a hand-written one", "send_at": None, "created_at": "2026-12-17"}])
    assert W.unsent("k", k)["id"] == 2, "never a sent one, never one the script did not write"
    assert "nfl-2026-w14" not in W.covered("k", k, skip=2) and "nfl-2026-w13" in W.covered("k", k, skip=2)
