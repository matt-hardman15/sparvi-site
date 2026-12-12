"""PERF-1: page scripts that don't block the first paint (no render needed; tests/test_site.py checks pages still work)."""
import importlib.util

from sparvi.config import ROOT


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "site" / "build" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


perf, pp = load("perf"), load("player_pages")


def test_quarto_scripts_get_defer_and_others_are_left_alone():
    h = ('<script src="../site_libs/bootstrap/bootstrap.min.js"></script>'
         '<script src="site_libs/quarto-html/quarto.js" type="module"></script>'
         '<script src="/assets/js/d3.min.js"></script><script>inline()</script>')
    out, n = perf.defer_site_libs(h)
    assert n == 1 and '<script defer src="../site_libs/bootstrap/bootstrap.min.js"></script>' in out
    assert 'type="module"' in out and '<script src="/assets/js/d3.min.js"></script>' in out
    assert perf.defer_site_libs(out)[1] == 0          # rerun-safe


def test_player_pages_defer_chart_libraries_and_team_pages_drop_them():
    shell = "".join(pp.CHART_LIBS)
    player = pp.libs(shell, team=False)
    assert player.count("<script defer src=") == 3 and player.index("d3.min.js") < player.index("plot.umd") < player.index("sparvi.js")
    assert pp.libs(shell, team=True) == ""


def test_quarto_offset_meta_is_restored_without_search():
    h = "<html><head><title>x</title></head></html>"
    assert '<meta name="quarto:offset" content="../../">' in perf.ensure_offset(h, "baseball/stuff-plus/index.html")
    assert '<meta name="quarto:offset" content="./">' in perf.ensure_offset(h, "index.html")
    kept = '<head><meta name="quarto:offset" content="../">'
    assert perf.ensure_offset(kept, "a/b/index.html") == kept


INLINE = '<script id="quarto-html-after-body" type="application/javascript">\n  window.document.addEventListener("DOMContentLoaded", setup);\n</script>'


def test_quartos_setup_script_is_loaded_from_one_file():
    """PORTAL-SCALE: the same 19 KB on every page is written once; a page whose script differs keeps its own."""
    text = perf.after_body("<body><p>x</p>" + INLINE + "</body>")
    assert text == '\n  window.document.addEventListener("DOMContentLoaded", setup);\n'
    name = perf.shared_name(text)
    assert name.startswith("site_libs/quarto-after-body.") and name.endswith(".js") and name == perf.shared_name(text)
    assert perf.shared_name(text + " ") != name, "a changed script is a new address, so a cached copy is never the wrong one"
    page = perf.share_after_body("<body><p>x</p>" + INLINE + "</body>", text)
    assert page == f'<body><p>x</p><script id="quarto-html-after-body" defer src="/{name}"></script></body>'
    assert perf.share_after_body(page, text) == page                     # rerun-safe
    other = "<body>" + INLINE.replace("setup", "another") + "</body>"
    assert perf.share_after_body(other, text) == other
    assert perf.share_after_body("<body>no script</body>", text) == "<body>no script</body>"
    assert perf.share_after_body(other, None) == other


def test_the_step_writes_the_shared_file_and_is_rerun_safe(tmp_path, monkeypatch):
    for rel in ("index.html", "a/index.html", "a/b/index.html"):
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("<html><head></head><body>" + INLINE + "</body></html>", encoding="utf-8")
    (tmp_path / "odd.html").write_text("<html><head></head><body>" + INLINE.replace("setup", "another") + "</body></html>", encoding="utf-8")
    monkeypatch.setattr(perf, "OUT", tmp_path)
    monkeypatch.delenv("QUARTO_PROJECT_RENDER_ALL", raising=False)
    assert perf.main() == 0
    shared = list((tmp_path / "site_libs").glob("quarto-after-body.*.js"))
    assert len(shared) == 1 and shared[0].read_text(encoding="utf-8") == perf.after_body(INLINE)
    src = f'<script id="quarto-html-after-body" defer src="/site_libs/{shared[0].name}"></script>'
    assert all(src in (tmp_path / rel).read_text(encoding="utf-8") for rel in ("index.html", "a/index.html", "a/b/index.html"))
    assert "another" in (tmp_path / "odd.html").read_text(encoding="utf-8"), "the page with its own script keeps it inline"
    before = {f: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
    assert perf.main() == 0
    assert before == {f: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
