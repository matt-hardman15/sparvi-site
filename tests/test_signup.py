"""The email sign-up form (REV-6), without a rendered site: a small docs/ tree in tmp_path and the switch passed in.
Off, the step changes nothing; on, one plain form on team and tool pages only, above "Keep going"; on then off restores
the bytes. The committed switch is off."""
import re
import sys

import pytest

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "site" / "build"))
import ads as A  # noqa: E402, N812
import signup as S  # noqa: E402, N812

KG = '<!-- keep-going --><nav class="keep-going"><h2>Keep going</h2><ul><li><a href="/cfb/">x</a></li></ul></nav><!-- /keep-going -->\n'
NOINDEX = '<meta name="robots" content="noindex">'
TEXT = "<p>" + "Words of text. " * 150 + "</p>\n"


def page(body="", kg=True, head=""):
    return (f"<html><head>{head}</head><body>\n<main class=\"content\">\n<h1>Title</h1>\n{body}\n{KG if kg else ''}</main>\n"
            "<footer>Sparvi</footer>\n</body></html>")


def privacy(text="Sparvi counts visits with Umami. The sign-up form sends your address to Kit."):
    return page(f'<section id="email" class="level2"><h2>The weekly email</h2><p>{text}</p></section>', kg=False)


PAGES = {
    "index.html": page(TEXT, kg=False),
    "privacy/index.html": privacy(),
    "me/index.html": page(TEXT, head=NOINDEX),
    "cfb/teams/texas/index.html": page("<h2>Part 1</h2>" + TEXT),
    "cfb/teams/index.html": page(TEXT),
    "nfl/teams/jax/index.html": page(TEXT, kg=False),
    "cbb/teams/duke/index.html": page(TEXT),
    "cfb/tools/team-ratings.html": page('<div class="explorer"><div class="controls"></div></div>' + TEXT),
    "cfb/tools/portal-board.html": page(TEXT),
    "cfb/tools/hidden.html": page(TEXT, head=NOINDEX),
    "cfb/players/a-b-1/index.html": page(TEXT),
    "cfb/what-a-loss-costs/index.html": page(TEXT, head='<meta name="dcterms.date" content="2026-12-05">'),
    "learn/epa/index.html": page(TEXT),
    "baseball/teams/mlb/nyy/index.html": page(TEXT),
    "baseball/tools/triple-a.html": page(TEXT),
    "newsletter/index.html": page(TEXT, kg=False),
    "cbb/tournament/index.html": page(TEXT),
    "cbb/conferences/acc/index.html": page(TEXT),
    "cbb/conferences/index.html": page(TEXT),
    "cfb/portal/texas/index.html": page(TEXT),
    "cfb/playoff/index.html": page(TEXT, kg=False),
}
WITH_FORM = ["cbb/conferences/acc/index.html", "cbb/teams/duke/index.html", "cbb/tournament/index.html", "cfb/playoff/index.html",
             "cfb/portal/texas/index.html", "cfb/teams/texas/index.html", "cfb/tools/portal-board.html", "cfb/tools/team-ratings.html",
             "cfb/what-a-loss-costs/index.html", "newsletter/index.html", "nfl/teams/jax/index.html"]
TOOLS = ["cfb/tools/team-ratings.html", "baseball/tools/triple-a.html"]
ON = {"provider": "Kit", "action": "https://app.kit.com/forms/1234567/subscriptions", "email_field": "email_address",
      "heading": "The week's ratings by email", "text": "One email a week.", "button": "Sign up", "exclude_sports": ["baseball"]}
OFF = {**ON, "action": ""}
ADS_ON = {"enabled": True, "provider": "adsense", "client": "ca-pub-0000000000000000", "exclude_sports": ["baseball"],
          "slots": {"article_in_content": "1", "sidebar": "2", "tool_below": "3", "page_in_content": "4"}}


@pytest.fixture
def docs(tmp_path):
    for rel, text in PAGES.items():
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(text.encode("utf-8"))
    return tmp_path


def snapshot(docs):
    return {p.relative_to(docs).as_posix(): p.read_bytes() for p in sorted(docs.rglob("*")) if p.is_file()}


def read(docs, rel):
    return (docs / rel).read_text(encoding="utf-8")


def test_the_committed_switch_is_off_or_points_at_the_provider():
    cfg = S.load_config()
    assert cfg["provider"] == "Kit" and cfg["exclude_sports"] == ["baseball"]
    assert cfg["action"] == "" or re.fullmatch(r"https://app\.kit\.com/forms/\d+/subscriptions", cfg["action"]), cfg["action"]
    if S.is_on(cfg):
        S.check(cfg)
        assert "Kit" in (ROOT / "site" / "privacy" / "index.qmd").read_text(encoding="utf-8"), "the privacy page must say who receives the address"


def test_off_changes_nothing(docs):
    before = snapshot(docs)
    assert S.run(docs, OFF, TOOLS) == [] and snapshot(docs) == before


def test_on_puts_one_plain_form_on_team_and_tool_pages_only(docs):
    assert S.run(docs, ON, TOOLS) == WITH_FORM
    for rel in PAGES:
        h = read(docs, rel)
        if rel not in WITH_FORM:
            assert h == PAGES[rel], f"{rel}: no form here"
            continue
        assert h.count("<!-- signup -->") == 1 and h.count('<aside class="signup"') == 1
        block = h[h.index("<!-- signup -->"):h.index("<!-- /signup -->")]
        assert '<form action="https://app.kit.com/forms/1234567/subscriptions" method="post">' in block
        assert '<input type="email" id="signup-email" name="email_address" required' in block and '<button type="submit">Sign up</button>' in block
        assert not re.search(r"<script|<iframe|<img|<h[1-6]\b|src=", block), "a form and nothing else: no script, frame, image or heading"
        assert 'href="/privacy/#email"' in block and "Sent with Kit." in block
        main_end = h.index("</main>")
        assert h.index("<!-- signup -->") < main_end
        if "<!-- keep-going -->" in h:
            assert "<!-- /signup -->\n<!-- keep-going -->" in h, "directly above Keep going"
        else:
            assert "<!-- /signup -->\n</main>" in h


def test_reruns_write_the_same_bytes_and_off_restores(docs):
    before = snapshot(docs)
    S.run(docs, ON, TOOLS)
    on = snapshot(docs)
    S.run(docs, ON, TOOLS)
    assert snapshot(docs) == on and on != before
    S.run(docs, OFF, TOOLS)
    assert snapshot(docs) == before


def test_with_ads_the_unit_sits_below_the_form_and_a_rebuild_is_stable(docs):
    """The build's order: the form, then the ad step. A second build finds both blocks and must write the same bytes."""
    (docs / "privacy/index.html").unlink()                  # this fixture's page has no ad sentence for the ad step to replace
    S.run(docs, ON, TOOLS)
    A.run(docs, ADS_ON, TOOLS)
    first = snapshot(docs)
    h = read(docs, "cfb/teams/texas/index.html")
    assert h.index("<!-- signup -->") < h.index('class="ad-slot ad-page-end"') < h.index("<!-- keep-going -->")
    for m in re.finditer(r'<aside class="ad-slot', h):
        assert not (h.rfind('<aside class="signup"', 0, m.start()) > h.rfind("<!-- /signup -->", 0, m.start())), "never inside the form"
    S.run(docs, ON, TOOLS)
    A.run(docs, ADS_ON, TOOLS)
    assert snapshot(docs) == first


def test_on_needs_the_privacy_page_to_name_the_provider(docs):
    (docs / "privacy/index.html").write_bytes(privacy("Sparvi counts visits with Umami.").encode("utf-8"))
    with pytest.raises(SystemExit, match="does not name Kit"):
        S.run(docs, ON, TOOLS)
    assert S.run(docs, OFF, TOOLS) == []


@pytest.mark.parametrize("bad", [{"action": "http://app.kit.com/forms/1/subscriptions"}, {"action": 'https://x.com/a"><script>'},
                                 {"email_field": 'x" onfocus="'}, {"heading": ""}, {"provider": ""}])
def test_a_bad_config_fails_the_build(docs, bad):
    with pytest.raises(SystemExit, match="signup"):
        S.run(docs, {**ON, **bad}, TOOLS)


def test_text_is_escaped(docs):
    S.run(docs, {**ON, "text": 'A <b> & "quote"'}, TOOLS)
    assert "A &lt;b&gt; &amp; &quot;quote&quot;" in read(docs, "cfb/teams/texas/index.html")


def test_the_step_runs_before_the_ad_step():
    q = (ROOT / "site" / "_quarto.yml").read_text(encoding="utf-8")
    assert q.index("build/keep_going.py") < q.index("build/signup.py") < q.index("build/ads.py")
