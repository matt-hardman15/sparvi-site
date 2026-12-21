"""Shared matplotlib style so every figure in the repo looks like one set."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
TEAL = "#0f5257"                                    # the brand color: the wordmark, and neutral emphasis in charts
WORDMARK_FONT = Path(__file__).resolve().parents[1] / "site" / "build" / "fonts" / "serif-700.ttf"   # the site's headline face


def apply() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def save(fig, path) -> None:
    fig.savefig(path)
    plt.close(fig)


def credit(fig, text: str = "sparvi.io", *, top: bool = False, below: bool = False) -> None:
    """The signature in a figure's bottom right corner (top right with `top`), so a chart image that travels without
    its page still says where it came from (TRAFFIC-4, BRAND-1): the wordmark, "Sparvi" in the site's headline face and
    brand color, and the rest of the address after it in the muted text color ("Sparvi" + ".io", or ".io/cfb/teams/x/").
    `below` puts it on a line of its own under the figure, for a chart whose axis labels reach the bottom right corner
    (the saved image grows by that line). Call it just before saving a published image."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
    rest = text[len("sparvi"):] if text.lower().startswith("sparvi") else " " + text
    mark = TextArea("Sparvi", textprops={"color": TEAL, "fontproperties": FontProperties(fname=str(WORDMARK_FONT), size=10.5)})
    tail = TextArea(rest, textprops={"color": MUTED, "fontsize": 8})
    box = AnchoredOffsetbox(loc="upper right" if top or below else "lower right", child=HPacker(children=[mark, tail], align="baseline", pad=0, sep=0),
                            frameon=False, pad=0, borderpad=0, bbox_transform=fig.transFigure,
                            bbox_to_anchor=(0.988, 0.962 if top else -0.015 if below else 0.012))
    box.set_gid("sparvi-credit")
    fig.add_artist(box)
