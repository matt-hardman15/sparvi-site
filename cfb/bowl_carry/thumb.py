"""Listing thumbnail for the bowl article: the share of regular-season games bowl winners and bowl losers won before
the bowl and the next season (site/cfb/bowl-wins/thumb.png). Reads cfb/bowl_carry/output/results.json. Run by hand
after analysis.py."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cfb.bowl_carry import analysis as A  # noqa: E402
from sparvi import plotstyle as ps  # noqa: E402
from sparvi.config import ROOT  # noqa: E402

FIT = json.loads(A.OUT.read_text(encoding="utf-8"))["fit"]

ps.apply()
fig, ax = plt.subplots(figsize=(4.8, 3.2))
ys = []
for side, color, label, dy in (("winners", "#eb6834", "Won the bowl", 5), ("losers", "#2a78d6", "Lost the bowl", -5)):
    y = [100 * FIT[side]["wp"], 100 * FIT[side]["wp_next"]]
    ys += y
    ax.plot([0, 1], y, "-o", color=color, lw=2, ms=7)
    ax.annotate(f"{y[0]:.0f}%", (0, y[0]), textcoords="offset points", xytext=(-8, dy), ha="right", va="center", color=color)
    ax.annotate(f"{y[1]:.0f}%  {label}", (1, y[1]), textcoords="offset points", xytext=(8, 0), ha="left", va="center", color=color)
ax.set_xticks([0, 1], ["Season of the bowl", "Next season"])
ax.set_xlim(-0.35, 1.95)
ax.set_ylim(min(ys) - 8, max(ys) + 6)
ax.set_ylabel("Regular-season games won (%)")
ax.set_title("Bowl teams, a season later")
out = ROOT / "site" / "cfb" / "bowl-wins"
ps.credit(fig)
fig.savefig(out / "thumb.png", metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
