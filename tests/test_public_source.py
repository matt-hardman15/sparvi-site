"""The published site carries no working notes and no owner's name (site/build/public_source.py, ANON-3)."""
import sys

import pytest

from sparvi.config import ROOT

sys.path.insert(0, str(ROOT / "site" / "build"))
import public_source as ps  # noqa: E402

PAGE = """<html><head><!-- Analytics (see the plan; Matt's decision
 of Dec 12): why we do this -->
<script type="application/ld+json">{"url": "https://sparvi.io/", "x": "<!-- kept: data -->"}</script>
<script>
  // Matt, Dec 9 2026: a note
  const u = "https://sparvi.io/a"; // beside code
  /* a block
     of notes */
  const t = "<!-- not a comment -->";
</script></head><body><!-- ads --><p>Text</p><!-- /ads --></body></html>
"""


def test_comments_go_and_code_data_and_markers_stay():
    h = ps.strip_html(PAGE)
    assert "Analytics (see" not in h and "at length" not in h and "of notes" not in h
    assert 'const u = "https://sparvi.io/a"; // beside code' in h and 'const t = "<!-- not a comment -->";' in h
    assert '"x": "<!-- kept: data -->"' in h and "<!-- ads --><p>Text</p><!-- /ads -->" in h
    assert ps.strip_html(h) == h


@pytest.mark.parametrize("name, text, rule", [
    ("index.html", "<p>Shipped on Matt's decision (Dec 2 2026)</p>", "the owner's first name"),
    ("data/board.json", '{"reason": "Shipped on Matt\'s decision"}', "the owner's first name"),
    ("a/index.html", "<script>go(); // Matt Dec 7 2026</script>", "the owner's first name"),
    ("assets/x.js", "go(); // TODO ask", "a note to self"),
    ("b.html", "<p>See PLAN-revenue</p>", "a planning document or decision"),
    ("c.json", '{"path": "C:\\\\Users\\\\someone"}', "a path on somebody's machine"),
])
def test_a_planted_note_fails_the_build(tmp_path, name, text, rule):
    f = tmp_path / name
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text, encoding="utf-8")
    assert ps.findings(tmp_path) == {rule: [name]}


def test_players_and_plain_text_pass(tmp_path):
    (tmp_path / "p.html").write_text("<p>Matt Vierling, Matt Mayock and Matt O'Neill plan to start on Dec 7</p>", encoding="utf-8")
    assert ps.findings(tmp_path) == {}


def test_the_whole_step_stops_on_a_find(tmp_path, monkeypatch, capsys):
    for d in ("js", "css"):
        (tmp_path / "assets" / d).mkdir(parents=True)
    for x in ps.OWN_JS:
        (tmp_path / "assets" / "js" / x).write_text("// a note\nvar a = 1;\n", encoding="utf-8")
    (tmp_path / "assets" / "css" / "sparvi.css").write_text("/* a note */\nb { color: red; }\n", encoding="utf-8")
    (tmp_path / "index.html").write_text(PAGE, encoding="utf-8")
    monkeypatch.setattr(ps, "OUT", tmp_path)
    monkeypatch.delenv("QUARTO_PROJECT_RENDER_ALL", raising=False)
    assert ps.main() == 0
    assert (tmp_path / "assets" / "js" / "sparvi.js").read_text(encoding="utf-8") == "var a = 1;\n"
    (tmp_path / "data.json").write_text('{"why": "once Matt sets one up"}', encoding="utf-8")
    assert ps.main() == 1
    err = capsys.readouterr().err
    assert "data.json" in err and "Matt" not in err, "the build log is public: it names the file, not the text"


def test_an_email_link_is_left_readable_without_a_script():
    """REV-23: the address in a mailto link is wrapped in the edge's own off switch, once, however often the step runs."""
    link = '<a href="mailto:contact@sparvi.io">contact@sparvi.io</a>'
    h = ps.strip_html(f"<main><p>Write to {link}.</p><!-- Why this is here, at length. --><footer>{link}</footer></main>")
    assert h.count(f"<!--email_off-->{link}<!--/email_off-->") == 2 and "at length" not in h
    assert ps.strip_html(h) == h
