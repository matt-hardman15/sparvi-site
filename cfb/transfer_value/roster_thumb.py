"""Listing thumbnail for the roster article: the share of work done by transfers, by season
(site/cfb/transfer-roster-share/thumb.png). Reads cfb/transfer_value/output/roster.json. Run by hand after roster.py."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sparvi import plotstyle as ps  # noqa: E402
from sparvi.config import ROOT  # noqa: E402

R = json.loads((ROOT / "cfb" / "transfer_value" / "output" / "roster.json").read_text(encoding="utf-8"))["by_season"]
x = sorted(R)
y = [100 * (R[s]["fbs"]["overall"]["transfer_back"] + R[s]["fbs"]["overall"]["transfer_new"]) for s in x]

ps.apply()
fig, ax = plt.subplots(figsize=(4.8, 3.2))
ax.bar(x, y, color="#0f5257", width=0.65)
ax.set_axisbelow(True)
ax.grid(axis="x", visible=False)
ax.set_ylabel("% of the work")
ax.set_title("Work done by transfers")
ps.credit(fig)
fig.savefig(ROOT / "site" / "cfb" / "transfer-roster-share" / "thumb.png", metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
