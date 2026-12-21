"""Listing thumbnail for the turnover article: the share of a team's edge after eight games that carried over, for
takeaways, giveaways and the margin, with 90% intervals (site/nfl/turnover-luck/thumb.png). Reads
nfl/turnovers/output/results.json. Run by hand after analysis.py."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sparvi import plotstyle as ps  # noqa: E402
from sparvi.config import ROOT  # noqa: E402

R = json.loads((ROOT / "nfl" / "turnovers" / "output" / "results.json").read_text(encoding="utf-8"))
cut = next(c for c in R["fit"]["cuts"] if c["cut"] == R["show_cut"])
names = [("take", "Takeaways"), ("give", "Giveaways"), ("margin", "Margin")]

ps.apply()
fig, ax = plt.subplots(figsize=(4.8, 3.2))
y = [100 * cut[k]["kept"] for k, _ in names]
err = [[100 * (cut[k]["kept"] - cut[k]["ci90"][0]) for k, _ in names], [100 * (cut[k]["ci90"][1] - cut[k]["kept"]) for k, _ in names]]
ax.bar([n for _, n in names], y, color=["#8a8b8f", "#0f5257", "#16181d"], width=0.55)
ax.errorbar([n for _, n in names], y, yerr=err, fmt="none", ecolor="#16181d", capsize=4, lw=1.4)
ax.axhline(0, color="#16181d", lw=1)
ax.set_ylim(-10, 100)
ax.set_ylabel(f"Kept after {R['show_cut']} games (%)")
ax.set_title("Most of a turnover edge does not last")
ps.credit(fig)
fig.savefig(ROOT / "site" / "nfl" / "turnover-luck" / "thumb.png", metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
