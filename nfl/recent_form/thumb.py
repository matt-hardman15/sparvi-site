"""Listing thumbnail for the recent-form article: how closely a team's whole season and its last four games went with
the rest of its season, in the fitted and the later seasons, with 90% intervals (site/nfl/recent-form/thumb.png).
Reads nfl/recent_form/output/results.json. Run by hand after analysis.py."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sparvi import plotstyle as ps  # noqa: E402
from sparvi.config import ROOT  # noqa: E402

R = json.loads((ROOT / "nfl" / "recent_form" / "output" / "results.json").read_text(encoding="utf-8"))
parts = [("fit", f"{R['seasons']['fit'][0]}–{R['seasons']['fit'][-1]}"), ("check", f"{R['seasons']['check'][0]}–{R['seasons']['check'][-1]}")]
series = [("r_all", "Whole season", "#0f5257"), ("r_recent", f"Last {R['recent']} games", "#8a8b8f")]

ps.apply()
fig, ax = plt.subplots(figsize=(4.8, 3.2))
x, w = np.arange(len(parts)), 0.34
for i, (key, label, color) in enumerate(series):
    y = [R[p][key] for p, _ in parts]
    err = [[R[p][key] - R[p][key + "_ci90"][0] for p, _ in parts], [R[p][key + "_ci90"][1] - R[p][key] for p, _ in parts]]
    ax.bar(x + (i - 0.5) * w, y, width=w, color=color, label=label)
    ax.errorbar(x + (i - 0.5) * w, y, yerr=err, fmt="none", ecolor="#16181d", capsize=4, lw=1.4)
ax.set_xticks(x, [n for _, n in parts])
ax.set_ylim(0, 0.7)
ax.set_ylabel("Correlation with the rest of the season")
ax.set_title("The whole season is the better guide")
ax.legend(frameon=False, loc="upper right", fontsize=8)
ps.credit(fig)
fig.savefig(ROOT / "site" / "nfl" / "recent-form" / "thumb.png", metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
