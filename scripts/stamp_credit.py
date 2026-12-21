"""Put the signature on article thumbnails whose scripts need data a laptop may not have (TRAFFIC-4, BRAND-1).

    uv run python scripts/stamp_credit.py            # every site/<sport>/<slug>/thumb.png that lacks the signature
    uv run python scripts/stamp_credit.py --check    # exit 1 if a thumbnail has no signature

Every `thumb.py` calls `sparvi.plotstyle.credit` before saving, so a thumbnail redrawn by its script needs nothing
from here. The signature is the wordmark ("Sparvi" in the headline face and the brand color) with ".io" after it in the
muted text color, bottom right. A file carries two PNG text fields: Credit=sparvi.io, and Signature=wordmark once the
wordmark is on it; a file with both is left alone, so a second run changes nothing.

A thumbnail that carries the older mark (a small gray "sparvi.io") has that mark found, painted over with the
background beside it, and the signature drawn in its place. The mark is found, never assumed: the lowest line of muted
text in the bottom right corner, shaped like the address. A file where no such line is found is reported and left.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "site" / "build" / "fonts"
MARK, SIGNATURE = "sparvi.io", "wordmark"
MUTED, TEAL = (138, 137, 132), (15, 82, 87)              # sparvi.plotstyle.MUTED and TEAL
WORD_TO_TAIL = 10.5 / 8                                  # the wordmark's size over the tail's, as plotstyle.credit draws them


def thumbs() -> list[Path]:
    return sorted((ROOT / "site").glob("*/*/thumb.png"))


def fields(path: Path) -> dict:
    with Image.open(path) as im:
        return dict(im.info)


def signed(path: Path) -> bool:
    f = fields(path)
    return f.get("Credit") == MARK and f.get("Signature") == SIGNATURE


def font(name: str, size: int, weight: int | None = None) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONTS / f"{name}.ttf"), size)
    if weight is not None:
        try:
            f.set_variation_by_axes([weight])
        except (OSError, ValueError):
            pass
    return f


def old_mark(im: Image.Image) -> tuple[int, int, int, int] | None:
    """The box (left, top, right, bottom) of the older gray mark: the lowest line of muted pixels in the bottom right
    corner, and within it the run of letters that ends nearest the right edge. None unless it is shaped like the address
    and stands clear of every other mark on the image."""
    w, h = im.size
    px = im.convert("RGB").load()
    y_from = int(h * 0.8)

    def dark(x: int, y: int) -> bool:
        return 0 <= x < w and 0 <= y < h and max(px[x, y]) < 110

    def muted(x: int, y: int) -> bool:               # the mark's gray, and not the soft edge of a darker letter
        c = px[x, y]                                 # drawn at 90% over the paper, the mark's strokes run from 124 to about 178
        return (all(120 <= v <= 178 for v in c) and max(c) - min(c) < 10
                and not any(dark(x + i, y + j) for i in (-2, -1, 0, 1, 2) for j in (-2, -1, 0, 1, 2)))

    # The mark ends nearest the right edge: find that edge, then look only at the strip a mark could fill, so a
    # caption or an axis label in the same gray elsewhere along the bottom is not taken for part of it.
    edge = next((x for x in range(w - 1, int(w * 0.6), -1) if any(muted(x, y) for y in range(y_from, h))), None)
    if edge is None:
        return None
    strip = range(max(0, edge - 60), edge + 1)
    rows = [y for y in range(y_from, h) if any(muted(x, y) for x in strip)]
    bottom = top = rows[-1]
    for y in reversed(rows[:-1]):                         # the lowest unbroken band of rows
        if top - y > 1:
            break
        top = y
    cols = [x for x in range(int(w * 0.6), edge + 1) if any(muted(x, y) for y in range(top, bottom + 1))]
    right = left = cols[-1]
    for x in reversed(cols[:-1]):                         # letters, back from the right edge; a wider gap ends the mark
        if left - x > max(4, (bottom - top + 1) * 0.45):
            break
        left = x
    height, width = bottom - top + 1, right - left + 1
    if not (7 <= height <= 40 and 4.2 <= width / height <= 6.5):
        return None
    if any(dark(x, y) for x in range(left - 2, right + 3) for y in range(top - 2, bottom + 3)):
        return None                                       # the mark sits on other lettering: painting it out would take that too
    return left, top, right, bottom


def sign(path: Path) -> bool:
    marked = fields(path).get("Credit") == MARK
    im = Image.open(path).convert("RGBA")
    box = old_mark(im) if marked else None
    if marked and not box:
        return False                                      # says it is marked, and no mark was found: leave it
    d = ImageDraw.Draw(im)
    if box:
        left, top, right, bottom = box
        ground = im.getpixel((min(right + 3, im.width - 1), top))          # the background just beside the mark
        d.rectangle((left - 2, top - 2, right + 2, bottom + 2), fill=ground)
        tail_px = max(10, round((bottom - top + 1) / 0.93))                # the mark's height runs from its dot to its descender
        x, base = right + 1, bottom - round((bottom - top + 1) * 0.24)     # its baseline: above the p's descender
    else:
        tail_px = max(11, round(im.width / 62))
        pad = round(tail_px * 0.6)
        x, base = im.width - pad, im.height - pad
    tail, word = font("inter", tail_px, 500), font("serif-700", round(tail_px * WORD_TO_TAIL))
    d.text((x, base), ".io", font=tail, fill=MUTED + (255,), anchor="rs")
    d.text((x - round(d.textlength(".io", font=tail)), base), "Sparvi", font=word, fill=TEAL + (255,), anchor="rs")
    info = PngInfo()
    info.add_text("Credit", MARK)
    info.add_text("Signature", SIGNATURE)
    im.save(path, pnginfo=info, optimize=True)
    return True


def main() -> int:
    missing = [p for p in thumbs() if not signed(p)]
    if "--check" in sys.argv:
        for p in missing:
            print(f"no signature: {p.relative_to(ROOT).as_posix()}")
        return 1 if missing else 0
    left = [p for p in missing if not sign(p)]
    for p in left:
        print(f"no mark found, left as it is: {p.relative_to(ROOT).as_posix()}")
    print(f"stamp_credit: {len(missing) - len(left)} of {len(thumbs())} thumbnails signed")
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
