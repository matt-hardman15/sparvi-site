"""Listing thumbnail for the transfer-class article: points of rating that go with a class one standard deviation better
(site/cfb/transfer-portal-vs-recruiting/thumb.png). Reads cfb/transfer_value/output/teams.json. Run by hand after teams.py."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sparvi import plotstyle as ps  # noqa: E402
from sparvi.config import ROOT  # noqa: E402

R = json.loads((ROOT / "cfb" / "transfer_value" / "output" / "teams.json").read_text(encoding="utf-8"))["relation"]["fbs"]["all"]
names = [("hs_prior3", "Last three\nrecruiting classes"), ("in", "Transfers\nadded"), ("out", "Players lost\nto the portal")]

ps.apply()
fig, ax = plt.subplots(figsize=(4.8, 3.2))
y = [R[k]["points_per_sd"] for k, _ in names]
err = [[v - R[k]["points_per_sd_ci90"][0] for v, (k, _) in zip(y, names, strict=True)], [R[k]["points_per_sd_ci90"][1] - v for v, (k, _) in zip(y, names, strict=True)]]
ax.bar([n for _, n in names], y, color=["#0f5257", "#8a8b8f", "#8a8b8f"], width=0.55)
ax.errorbar([n for _, n in names], y, yerr=err, fmt="none", ecolor="#16181d", capsize=4, lw=1.4)
ax.axhline(0, color="#16181d", lw=1)
ax.set_axisbelow(True)
ax.grid(axis="x", visible=False)
ax.set_ylabel("Points of rating")
ax.set_title("What a better class goes with")
ps.credit(fig)
fig.savefig(ROOT / "site" / "cfb" / "transfer-portal-vs-recruiting" / "thumb.png", metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
