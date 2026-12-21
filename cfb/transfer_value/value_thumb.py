"""Listing thumbnail for the portal-price article: return per $1 million at ESPN's 2025 prices
(site/cfb/transfer-portal-value/thumb.png). Reads cfb/transfer_value/output/value.json. Run by hand after value.py."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sparvi import plotstyle as ps  # noqa: E402
from sparvi.config import ROOT  # noqa: E402

R = json.loads((ROOT / "cfb" / "transfer_value" / "output" / "value.json").read_text(encoding="utf-8"))["positions"]
names = [("QB", "Quarterback"), ("RB", "Running back"), ("WR", "Receiver"), ("TE", "Tight end")]
p = [R[g]["price"]["ESPN 2025 typical"] for g, _ in names]

ps.apply()
fig, ax = plt.subplots(figsize=(4.8, 3.2))
y = [x["per_million"] for x in p]
ax.bar([n for _, n in names], y, color=["#0f5257", "#8a8b8f", "#8a8b8f", "#8a8b8f"], width=0.55)
ax.errorbar([n for _, n in names], y, yerr=[[v - x["ci90"][0] for v, x in zip(y, p, strict=True)], [x["ci90"][1] - v for v, x in zip(y, p, strict=True)]], fmt="none", ecolor="#16181d", capsize=4, lw=1.4)
ax.axhline(0, color="#16181d", lw=1)
ax.set_axisbelow(True)
ax.grid(axis="x", visible=False)
ax.set_ylabel("Points per $1 million")
ax.set_title("What a top transfer returns")
ps.credit(fig)
fig.savefig(ROOT / "site" / "cfb" / "transfer-portal-value" / "thumb.png", metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
