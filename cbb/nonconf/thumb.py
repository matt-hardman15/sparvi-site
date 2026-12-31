"""Listing thumbnail for the New Year's article: the four correlations with the conference margin, each with its 90%
interval (site/cbb/nonconference-record/thumb.png). Reads cbb/nonconf/output/results.json. Run by hand after analysis.py."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sparvi import plotstyle as ps  # noqa: E402
from sparvi.config import ROOT  # noqa: E402

R = json.loads((ROOT / "cbb" / "nonconf" / "output" / "results.json").read_text(encoding="utf-8"))
M = R["fit"]["measures"]
ROWS = [("prior", "Last season's rating"), ("record", "Record"), ("margin", "Scoring margin"), ("rating", "Rating that morning")]

ps.apply()
fig, ax = plt.subplots(figsize=(4.8, 3.2))
for i, (k, _) in enumerate(ROWS):
    color = "#0f5257" if k == "rating" else "#16181d"
    ax.plot(M[k]["ci90"], [i, i], color=color, lw=1.6)
    ax.plot([M[k]["r"]], [i], "o", color=color, ms=7)
ax.set_yticks(range(len(ROWS)), [label for _, label in ROWS])
ax.set_ylim(-0.6, len(ROWS) - 0.4)
ax.set_xlim(0.4, 0.9)
ax.set_xlabel("Correlation with conference results")
ax.set_title("What January 1 knows about conference play")
ps.credit(fig)
fig.savefig(ROOT / "site" / "cbb" / "nonconference-record" / "thumb.png", metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
