"""The weekly ratings email (REV-6, scripts/weekly_email.py): written from site data alone, saved only as a draft,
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
    page = W.render(parts)
    links = re.findall(r'href="([^"]+)"', page)
    assert links.pop() == "{{ unsubscribe_url }}", "Kit fills in the reader's own link; it cannot send without one"
    assert links and all(u.startswith("https://sparvi.io/") and u.endswith("utm_source=newsletter&amp;utm_medium=email&amp;utm_campaign=weekly-nfl-2026-w03-cfb-2026-w02") for u in links)
    assert "https://sparvi.io/nfl/teams/bbb/?" in page and "https://sparvi.io/cfb/tools/team-ratings.html?" in page
    assert "baseball" not in page.lower() and "<script" not in page and "<img" not in page
    assert W.subject(parts) == "Sparvi ratings: NFL week 3, college football week 2"
    assert W.preview(parts) == "Top of the NFL: BBB Name. Top of college football: Alpha Name."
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
    body = W.draft_body(W.sections(data), datetime(2026, 12, 16, 15, 0, tzinfo=UTC))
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
    assert "github.ref == 'refs/heads/main'" in y, "a draft is written from main only"
    src = (ROOT / "scripts" / "weekly_email.py").read_text(encoding="utf-8")
    assert '"send_at": None' in src and src.count('"POST"') == 1, "one write to Kit, and it is a draft"


def test_the_real_data_makes_an_email():
    parts = W.sections()
    assert parts, "the committed site data has an NFL or college football week"
    page = W.render(parts)
    assert len(page) < 60_000 and all(len(s["rows"]) >= 30 for s in parts)
    assert len(W.subject(parts)) <= 80 and len(W.campaign(parts)) <= 60
