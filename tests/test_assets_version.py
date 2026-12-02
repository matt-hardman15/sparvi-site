"""ASSET-VERSION: every reference to the site's own scripts and stylesheet carries a version made from the file."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "site" / "build"))
import assets_version as AV  # noqa: E402

DOCS = ROOT / "docs"


def _out(tmp_path: Path, js: str = "S.a = 1;") -> Path:
    (tmp_path / "assets" / "js").mkdir(parents=True)
    (tmp_path / "assets" / "css").mkdir(parents=True)
    (tmp_path / "assets" / "js" / "sparvi.js").write_text(js, encoding="utf-8")
    (tmp_path / "assets" / "css" / "sparvi.css").write_text("body{}", encoding="utf-8")
    return tmp_path


def test_a_changed_file_is_a_new_address_and_an_unchanged_one_keeps_its_own(tmp_path):
    ver = AV.versions(_out(tmp_path))
    assert ver[("js", "sparvi.js")] == hashlib.sha256(b"S.a = 1;").hexdigest()[:10]
    page = ('<link rel="preload" href="../../assets/css/sparvi.css" as="style"><link href="../../assets/css/sparvi.css" rel="stylesheet">'
            '<script defer src="/assets/js/sparvi.js"></script><script src="../assets/js/unknown.js"></script>'
            '<a href="https://example.org/assets/js/sparvi.js">elsewhere</a><img src="assets/img/x.png">')
    out, n = AV.stamp(page, ver)
    v_js, v_css = ver[("js", "sparvi.js")], ver[("css", "sparvi.css")]
    assert n == 4 and out.count(f"sparvi.css?v={v_css}") == 2 and f'src="/assets/js/sparvi.js?v={v_js}"' in out
    assert 'src="../assets/js/unknown.js"' in out and 'src="assets/img/x.png"' in out      # not ours to version: left alone
    assert AV.stamp(out, ver) == (out, 4)                                                 # twice changes nothing
    newer = AV.versions(_out(tmp_path / "next", js="S.a = 1; S.b = 2;"))
    assert newer[("js", "sparvi.js")] != v_js and newer[("css", "sparvi.css")] == v_css
    again, _ = AV.stamp(out, newer)                                                       # an old version is replaced, not doubled
    assert f"sparvi.js?v={newer[('js', 'sparvi.js')]}" in again and v_js not in again and again.count("?v=") == 4


@pytest.mark.skipif(not (DOCS / "index.html").exists(), reason="docs/ not built")
def test_every_built_page_references_the_current_files():
    ver = AV.versions(DOCS)
    assert ("js", "sparvi.js") in ver and ("css", "sparvi.css") in ver
    bad, seen = [], 0
    for f in DOCS.rglob("*.html"):
        for m in re.finditer(r'(?:src|href)="[^"]*?assets/(js|css)/([^"/?#]+\.(?:js|css))(\?v=([0-9a-f]+))?"', f.read_text(encoding="utf-8")):
            seen += 1
            if (m.group(1), m.group(2)) in ver and m.group(4) != ver[(m.group(1), m.group(2))]:
                bad.append(f"{f.relative_to(DOCS).as_posix()}: {m.group(0)}")
    assert seen > 1000 and not bad, bad[:5]
