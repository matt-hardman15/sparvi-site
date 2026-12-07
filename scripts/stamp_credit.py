"""Put the small "sparvi.io" mark on article thumbnails that were drawn before the thumbnail scripts did it (TRAFFIC-4).

    uv run python scripts/stamp_credit.py            # every site/<sport>/<slug>/thumb.png without the mark
    uv run python scripts/stamp_credit.py --check    # exit 1 if a thumbnail has no mark

Every `thumb.py` now calls `sparvi.plotstyle.credit` before saving and writes the same marker, so a thumbnail redrawn
by its script needs nothing from here. This is for the committed images whose scripts need data a laptop may not have.
A stamped file carries the PNG text field Credit=sparvi.io; a file that has it is left alone, so a second run changes
nothing. The mark is the site's muted text color, bottom right, sized to the image.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo

ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / "site" / "build" / "fonts" / "inter.ttf"
MARK, MUTED = "sparvi.io", (138, 137, 132, 255)          # sparvi.plotstyle.MUTED


def thumbs() -> list[Path]:
    return sorted((ROOT / "site").glob("*/*/thumb.png"))


def marked(path: Path) -> bool:
    with Image.open(path) as im:
        return im.info.get("Credit") == MARK


def stamp(path: Path) -> None:
    im = Image.open(path).convert("RGBA")
    size = max(11, round(im.width / 62))
    font = ImageFont.truetype(str(FONT), size)
    try:
        font.set_variation_by_axes([500])
    except (OSError, ValueError):
        pass
    pad = round(size * 0.6)
    ImageDraw.Draw(im).text((im.width - pad, im.height - pad), MARK, font=font, fill=MUTED, anchor="rs")
    info = PngInfo()
    info.add_text("Credit", MARK)
    im.save(path, pnginfo=info, optimize=True)


def main() -> int:
    missing = [p for p in thumbs() if not marked(p)]
    if "--check" in sys.argv:
        for p in missing:
            print(f"no mark: {p.relative_to(ROOT).as_posix()}")
        return 1 if missing else 0
    for p in missing:
        stamp(p)
    print(f"stamp_credit: {len(missing)} of {len(thumbs())} thumbnails stamped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
