"""Every chart image the site produces says where it came from (TRAFFIC-4): article thumbnails, the social preview
frame and the team preview charts carry a small "sparvi.io" mark."""
import re

from PIL import Image

from sparvi.config import ROOT

THUMB_SCRIPTS = sorted(p for p in ROOT.rglob("thumb.py") if ".venv" not in p.parts and "docs" not in p.parts)


def test_every_committed_thumbnail_is_marked():
    thumbs = sorted((ROOT / "site").glob("*/*/thumb.png"))
    assert len(thumbs) >= 18
    for p in thumbs:
        with Image.open(p) as im:
            assert im.info.get("Credit") == "sparvi.io" and im.info.get("Signature") == "wordmark", f"{p.relative_to(ROOT).as_posix()}: run scripts/stamp_credit.py"


def test_every_thumbnail_script_draws_the_mark_and_records_it():
    assert len(THUMB_SCRIPTS) >= 15
    for p in THUMB_SCRIPTS:
        s = p.read_text(encoding="utf-8")
        assert re.search(r"ps\.credit\(\w+[^)\n]*\)[^\n]*\n\s*\w+\.savefig\(", s), f"{p.relative_to(ROOT).as_posix()}: call ps.credit(fig) before saving"
        assert '"Credit": "sparvi.io", "Signature": "wordmark"' in s, p.name


def test_the_mark_is_the_wordmark_in_the_corner():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sparvi import plotstyle as ps
    fig = plt.figure()
    for text, tail in (("sparvi.io", ".io"), ("sparvi.io/cfb/teams/georgia/", ".io/cfb/teams/georgia/")):
        fig = plt.figure()
        ps.credit(fig, text)
        (box,) = [a for a in fig.artists if a.get_gid() == "sparvi-credit"]
        mark, rest = [c._text for c in box.get_child().get_children()]
        assert mark.get_text() == "Sparvi" and mark.get_color() == ps.TEAL and "serif-700" in mark.get_fontproperties().get_file()   # the wordmark
        assert rest.get_text() == tail and rest.get_color() == ps.MUTED
        fig.canvas.draw()
        x0, y0, x1, y1 = box.get_window_extent().transformed(fig.transFigure.inverted()).extents
        assert x0 > 0.6 and x1 <= 0.99 and y0 < 0.05                                 # bottom right, inside the figure
        plt.close(fig)
    fig = plt.figure()
    ps.credit(fig, top=True)
    fig.canvas.draw()
    assert fig.artists[0].get_window_extent().transformed(fig.transFigure.inverted()).y0 > 0.9
    plt.close(fig)


def test_social_previews_and_team_charts_carry_the_address():
    assert '"sparvi.io"' in (ROOT / "site" / "build" / "social.py").read_text(encoding="utf-8")
    for f in ("nfl/team_pages.py", "cfb/team_pages.py"):
        assert "sparvi.io" in (ROOT / f).read_text(encoding="utf-8"), f
