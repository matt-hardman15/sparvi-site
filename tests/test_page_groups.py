"""REV-19 (site/build/page_groups.py): what a page's static text is, how a group's shared share is counted, and what is
reported. The rendered site is held to the limits in tests/test_site.py."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "site" / "build"))

import page_groups as G  # noqa: E402


def page(body: str) -> str:
    return (f"<html><body><nav><p>Menu words here.</p></nav><main><h1>Team</h1>{body}"
            '<div class="loading">Loading…</div><div class="controls"><p>Pick one.</p></div><script>var x = "Not text.";</script>'
            "</main><footer><p>Footer words.</p></footer></body></html>")


def test_static_text_is_main_without_scripts_controls_and_placeholders():
    s = G.sentences(page("<p>One is here. Two is 2.5 here!</p><table><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr></table>"))
    assert s == ["Team", "One is here.", "Two is 2.5 here!", "A 1", "B 2"]
    assert G.words("Two is 2.5 here!") == 4 and G.words("–") == 0


def test_identical_counts_words_in_sentences_half_the_pages_share_word_for_word():
    shared, own = "This note is the same on every page.", "Team {} won {} games."
    pages = [G.sentences(page(f"<p>{shared}</p><p>{own.format(i, i + 3)}</p>")) for i in range(4)]
    m = G.measure(pages)
    # each page: "Team" (1, shared) + the note (8, shared) + its own sentence (5): 9 of 14 words
    assert m == {"pages": 4, "min_words": 14, "median_words": 14, "identical": 9 / 14}
    two = G.measure(pages[:1] + [G.sentences(page("<p>Nothing alike at all.</p>"))] * 3)
    assert two["min_words"] == 5 and two["identical"] > 0.5            # the three alike share everything; the first shares only its heading


def test_groups_come_from_the_sitemaps_and_a_group_without_limits_is_a_problem(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "MIN_GROUP", 3)
    locs = [f"https://sparvi.io/zz/things/t{i}/" for i in range(3)] + ["https://sparvi.io/zz/", "https://sparvi.io/zz/tools/one.html",
                                                                         "https://sparvi.io/aa/few/x/"]
    (tmp_path / "sitemap-zz.xml").write_text("".join(f"<url><loc>{u}</loc></url>" for u in locs), encoding="utf-8")
    (tmp_path / "sitemap-index.xml").write_text("<loc>https://sparvi.io/zz/other/a/</loc>", encoding="utf-8")
    for i in range(3):
        d = tmp_path / "zz" / "things" / f"t{i}"
        d.mkdir(parents=True)
        (d / "index.html").write_text(page(f"<p>The same sentence on each page.</p><p>Thing {i}.</p>"), encoding="utf-8")
    assert list(G.groups(tmp_path)) == ["zz/things"]                    # three pages deep, enough of them; the index file is not a sitemap
    r = G.measured(tmp_path)
    assert G.problems(r) and "zz/things: 3 indexed pages and no limits" in G.problems(r)[0]
    monkeypatch.setitem(G.LIMITS, "zz/things", (5, 5, 0.9))
    assert G.problems(r) == []
    monkeypatch.setitem(G.LIMITS, "zz/things", (50, 60, 0.1))
    assert [p.split(": ")[1][:12] for p in G.problems(r)] == ["a page has 9", "the median p", f"{r['zz/things']['identical']:.0%} of its w"[:12]]


def test_every_limit_is_a_floor_a_floor_and_a_share():
    for g, (lo, mid, share) in G.LIMITS.items():
        assert 0 < lo <= mid and 0 < share < 1 and g.count("/") == 1, g
