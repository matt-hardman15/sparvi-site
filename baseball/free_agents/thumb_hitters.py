"""Listing thumbnail for "This winter's free-agent hitters": wOBA against xwOBA for every free-agent hitter in the
article, colored by whether results trailed or ran ahead of the contact (site/baseball/free-agent-hitters/thumb.png).
Reads site/data/baseball/free_agent_hitters.json."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sparvi import plotstyle as ps  # noqa: E402
from sparvi.config import ROOT  # noqa: E402

D = json.loads((ROOT / "site" / "data" / "baseball" / "free_agent_hitters.json").read_text(encoding="utf-8"))
H, gap, lg = D["hitters"], D["gap"], D["league_gap"]
vals = [v for r in H for v in (r["xwoba"], r["woba"])]
lo, hi = (int(min(vals) * 50) / 50, (int(max(vals) * 50) + 1) / 50)

ps.apply()
fig, ax = plt.subplots(figsize=(4.8, 3.2))
ax.plot([lo, hi], [lo + lg, hi + lg], color=ps.MUTED, lw=1)
for d in (-gap, gap):
    ax.plot([lo, hi], [lo + lg + d, hi + lg + d], color="#c9c7c0", lw=1, ls="--")
color = {"trailed": ps.ORANGE, "ahead": ps.BLUE, "": "#b9b8b3"}
for r in sorted(H, key=lambda r: r["flag"] != ""):
    ax.scatter(r["xwoba"], r["woba"], s=26, color=color[r["flag"]], edgecolor="white", lw=0.5, zorder=3)
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_xlabel("xwOBA")
ax.set_ylabel("wOBA")
ax.set_title("Free-agent hitters: results vs. contact")
ps.credit(fig)
fig.savefig(ROOT / "site" / "baseball" / "free-agent-hitters" / "thumb.png", metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
