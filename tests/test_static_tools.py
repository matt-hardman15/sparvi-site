"""The static first paint of the tool pages (TRAFFIC-2), without a rendered site: how the step writes into a page, that
every builder returns usable content from the committed data, and how static content is measured."""
import re
import sys

import pytest

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "site" / "build"))
import indexable as I  # noqa: E402, N812
import static_tools as T  # noqa: E402, N812
from static_pages import PAGES  # noqa: E402

PAGE = """<html><body><nav>Menu <a href="/x">x</a></nav><main>
<h1>Tool</h1><p>Intro words here.</p>
<div class="explorer"><div class="controls" id="c"></div><div id="t"><div class="loading">Loading…</div></div><p class="caption" id="tcap"></p></div>
<script>const x = "not content December 1, 2026";</script>
</main></body></html>"""
ONE = T.Static('<a href="/a/">Alpha</a> leads &amp; so on.', "2026-12-06", [("Team", "l"), ("Net", "")], [['<a href="/a/">Alpha</a>', "+1.5"], ["Beta", "−0.5"]])


def test_apply_writes_summary_before_the_explorer_and_rows_in_the_host():
    out = T.apply(PAGE, ONE)
    assert out.index("static-first") < out.index('class="explorer"') < out.index("static-rows")
    assert '<time datetime="2026-12-06">December 6, 2026</time>' in out and "Loading…" not in out
    assert re.search(r'<div id="t"><!-- static-rows -->.*<!-- /static-rows --></div><p class="caption" id="tcap">', out, re.S)
    assert T.apply(out, ONE) == out                                   # a second run writes the same bytes
    two = T.Static("Later.", "2026-12-07", ONE.columns, ONE.rows[:1])
    again = T.apply(out, two)                                         # and a later run replaces, never stacks
    assert again.count("static-first -->") == 2 and again.count("<tbody>") == 1 and "Alpha</a> leads" not in again


@pytest.mark.parametrize("page", [PAGE.replace('id="t"', 'id="other"'), PAGE.replace('<div class="explorer">', "<div>"),
                                  PAGE.replace('<div class="loading">Loading…</div>', "<table><tr><td>already drawn</td></tr></table>")])
def test_apply_refuses_a_page_that_changed_shape(page):
    with pytest.raises(ValueError):
        T.apply(page, ONE)


def test_number_formats_match_the_page_scripts():
    # JavaScript's toFixed rounds 0.125 to "0.13" where Python's format gives "0.12"; whole halves round away from zero.
    assert (T.num(0.125, 2), T.num(2.5, 0), T.num(-2.5, 0), T.num(None)) == ("0.13", "3", "-3", "—")
    assert (T.num(1.005, 2), T.signed(-1.25, 1), T.signed(0, 1), T.signed(0.5, 0)) == ("1.00", "-1.3", "0.0", "+1")
    assert (T.signed_minus(-3.04), T.signed_minus(0), T.pct(0.3344), T.integer(1234.5)) == ("−3.0", "0.0", "33.4%", "1,235")
    assert T.long_date("2026-12-06") == "December 6, 2026"


@pytest.mark.parametrize("rel", sorted(PAGES))
def test_every_builder_returns_content_from_the_data(rel):
    s = PAGES[rel]()
    assert 1 <= len(s.rows) <= T.ROWS and all(len(r) == len(s.columns) for r in s.rows)
    assert re.fullmatch(r"20\d\d-\d\d-\d\d", s.asof), s.asof
    text = re.sub(r"<[^>]+>", "", s.summary)
    assert len(text.split()) >= 20 and re.search(r"\d", text) and "None" not in text and "nan" not in text.lower() and "—" not in text
    assert not re.search(r"<(?!/?(a|strong|em|span|time)\b)", s.summary), "summary: links and emphasis only"
    for href in re.findall(r'href="([^"]*)"', s.summary + "".join(c for r in s.rows for c in r)):
        assert href.startswith(("/", "#")) and "?" not in href and "utm_" not in href, href
    m = I.measure(T.apply(PAGE, T.Static(s.summary, s.asof, s.columns, s.rows, host="t", asof_label=s.asof_label, caption=s.caption)))
    assert m["date"] and m["rows"] == len(s.rows) + 1 and m["words"] >= I.MIN_WORDS, m


def test_the_portals_tools_are_still_tools_though_the_menu_has_one_portal_entry():
    """PORTAL-HOME: the four portal tools are off the navbar and keep their place in the list of tools, so each still
    gets its static content, its keep-going block and its ad slot."""
    pages = I.tool_pages()
    i = pages.index("cfb/tools/matchup.html")
    assert pages[i + 1:i + 5] == ["cfb/tools/portal-board.html", "cfb/tools/portal-compare.html", "cfb/tools/portal-defense.html",
                                  "cfb/tools/portal-compare-defense.html"]
    assert len(pages) == len(set(pages))


def test_every_tool_menu_page_has_a_builder_or_is_already_static():
    assert set(I.tool_pages()) - set(I.EXTRA_PAGES) == set(PAGES), "a page in the tool menu needs a builder in site/build/static_pages"


def test_basketball_matchup_arithmetic_is_the_published_one():
    from static_pages import cbb

    from cbb.ratings.matchup import expected
    d, meta = T.load("cbb/ratings.json"), T.load("cbb/meta.json")
    for a, b, site in ((d["teams"][0], d["teams"][1], "n"), (d["teams"][5], d["teams"][200], "a"), (d["teams"][40], d["teams"][3], "b")):
        assert cbb.expected(a, b, site, meta["matchup"]) == pytest.approx(expected(a, b, site, meta["matchup"]))


def test_measure_counts_only_what_is_there_before_scripts_run():
    m = I.measure(PAGE)
    assert m["words"] == 4 and m["date"] is None and m["rows"] == 0 and {"c", "t", "tcap"} <= set(m["hosts"])       # "Tool Intro words here."
    after = I.measure(T.apply(PAGE, ONE))
    assert after["date"] == "December 6, 2026" and after["rows"] == 3 and "t" not in after["hosts"] and after["words"] > m["words"]
    assert "x" not in I.measure("<main><p>a b</p></main><footer>x y z</footer>")["text"]
