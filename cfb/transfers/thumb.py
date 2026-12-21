"""Listing thumbnail for the transfers article: the share of transfers who won the role in year 1, by their role the
season before, with 90% intervals (site/cfb/which-transfers-start/thumb.png). Reads cfb/transfers/output/results.json.

    python -m cfb.transfers.thumb
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sparvi import plotstyle as ps  # noqa: E402
from sparvi.config import ROOT  # noqa: E402

R = json.loads((ROOT / "cfb" / "transfers" / "output" / "results.json").read_text(encoding="utf-8"))["by_prior"]
rows = [("Starter", "starter"), ("Backup\nwith work", "backup"), ("Little or\nno work", "little")]

ps.apply()
fig, ax = plt.subplots(figsize=(4.8, 3.2))
for i, (_, k) in enumerate(rows):
    v = R[k]["won_role"]
    ax.bar(i, 100 * v["rate"], color="#0f5257", width=0.6)
    ax.plot([i, i], [100 * v["lo"], 100 * v["hi"]], color=ps.MUTED, lw=2)
ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
ax.grid(axis="x", visible=False)
ax.set_ylabel("Won the role in year 1 (%)")
ax.set_title("Transfers, by their role the season before")
out = ROOT / "site" / "cfb" / "which-transfers-start"
out.mkdir(parents=True, exist_ok=True)
ps.credit(fig)
fig.savefig(out / "thumb.png", metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
