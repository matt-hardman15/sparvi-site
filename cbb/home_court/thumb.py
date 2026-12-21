"""Listing thumbnail for the home court article: every team's measured home edge beside its best estimate, against the
league's (site/cbb/home-court-advantage/thumb.png). Reads cbb/home_court/output/results.json. Run by hand after analysis.py."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sparvi import plotstyle as ps  # noqa: E402
from sparvi.config import ROOT  # noqa: E402

R = json.loads((ROOT / "cbb" / "home_court" / "output" / "results.json").read_text(encoding="utf-8"))
teams, league = R["teams"], R["league"]["fit"]["edge"]

ps.apply()
fig, ax = plt.subplots(figsize=(4.8, 3.2))
ax.axvline(league, color="#0f5257", ls="--", lw=1.4)
ax.hist([t["raw"] for t in teams], bins=28, range=(-4, 13), color=ps.MUTED, alpha=0.55, label="As measured")
ax.hist([t["edge"] for t in teams], bins=28, range=(-4, 13), color="#16181d", alpha=0.9, label="Best estimate")
ax.set_xlabel("Home edge (points a game)")
ax.set_ylabel("Teams")
ax.legend(frameon=False, loc="upper right")
ax.set_title("Most of the gap between buildings is noise")
ps.credit(fig)
fig.savefig(ROOT / "site" / "cbb" / "home-court-advantage" / "thumb.png", metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
