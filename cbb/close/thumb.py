"""Listing thumbnail for the close-games article: the share of close games won before February 1 and after, for teams
that had won most of theirs and teams that had lost most (site/cbb/close-games/thumb.png). Reads
cbb/close/output/results.json. Run by hand after analysis.py."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sparvi import plotstyle as ps  # noqa: E402
from sparvi.config import ROOT  # noqa: E402

R = json.loads((ROOT / "cbb" / "close" / "output" / "results.json").read_text(encoding="utf-8"))
HI, _, LO = R["fit"]["bands"]

ps.apply()
fig, ax = plt.subplots(figsize=(4.8, 3.2))
for band, color, label in ((HI, "#eb6834", "Had won 3 in 4"), (LO, "#2a78d6", "Had won 1 in 4")):
    y = [100 * band["before"]["share"], 100 * band["after"]["share"]]
    ax.plot([0, 1], y, "-o", color=color, lw=2, ms=7)
    ax.annotate(f"{y[0]:.0f}%", (0, y[0]), textcoords="offset points", xytext=(-8, 0), ha="right", va="center", color=color)
    ax.annotate(f"{y[1]:.0f}%  {label}", (1, y[1]), textcoords="offset points", xytext=(8, 0), ha="left", va="center", color=color)
ax.axhline(50, color="#b9babf", lw=1)
ax.set_xticks([0, 1], ["Before February 1", "From February 1"])
ax.set_xlim(-0.35, 1.9)
ax.set_ylim(0, 100)
ax.set_ylabel("Close games won (%)")
ax.set_title("Close-game records do not last")
ps.credit(fig)
fig.savefig(ROOT / "site" / "cbb" / "close-games" / "thumb.png", metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
