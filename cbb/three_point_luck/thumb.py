"""Listing thumbnail for "Hot three-point starts mostly don't last": the share of a team's gap from the league's
three-point rate that was kept over the rest of the season, by games played, for its own shooting and its opponents'
(site/cbb/three-point-luck/thumb.png). Reads cbb/three_point_luck/output/results.json. Run by hand after analysis.py."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sparvi import plotstyle as ps  # noqa: E402
from sparvi.config import ROOT  # noqa: E402

R = json.loads((ROOT / "cbb" / "three_point_luck" / "output" / "results.json").read_text(encoding="utf-8"))

ps.apply()
fig, ax = plt.subplots(figsize=(4.8, 3.2))
for side, label, style in (("own", "Own shooting", {"color": "#0f5257"}), ("opp", "Opponents' shooting", {"color": ps.MUTED, "ls": "--"})):
    rows = R["sides"][side]["kept_by_cut_fit"]
    ax.plot([r["cut"] for r in rows], [100 * r["kept"] for r in rows], lw=2.4, marker="o", label=label, **style)
ax.set_ylim(0, 100)
ax.set_xticks(R["cuts"])
ax.set_xlabel("Games played")
ax.set_ylabel("% of the gap kept, rest of season")
ax.legend(frameon=False, loc="upper left")
ax.set_title("How much three-point shooting carries over")
ps.credit(fig)
fig.savefig(ROOT / "site" / "cbb" / "three-point-luck" / "thumb.png", metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
