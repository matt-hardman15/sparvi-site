"""Listing thumbnail for "A title game loss costs less than a regular-season loss": average spots dropped in the
committee's ranking after a conference championship game loss and after a regular-season loss, by rank band
(site/cfb/title-game-loss/thumb.png). Reads cfb/title_loss/output/results.json."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sparvi import plotstyle as ps  # noqa: E402
from sparvi.config import ROOT  # noqa: E402

R = json.loads((ROOT / "cfb" / "title_loss" / "output" / "results.json").read_text(encoding="utf-8"))
bands = [b for b in R["by_rank"] if b["hi"] <= R["top"]]
labels = [f"{b['lo']}–{b['hi']}" for b in bands]
x = range(len(bands))
w = 0.38

ps.apply()
fig, ax = plt.subplots(figsize=(4.8, 3.2))
ax.set_axisbelow(True)
ax.bar([i - w / 2 for i in x], [b["regular"]["drop"] for b in bands], w, color=ps.MUTED, label="Regular-season loss")
ax.bar([i + w / 2 for i in x], [b["loser"]["drop"] for b in bands], w, color="#0f5257", label="Title game loss")
ax.set_xticks(list(x), labels)
ax.set_xlabel("Committee rank before the loss")
ax.set_ylabel("Spots dropped")
ax.legend(frameon=False, loc="upper right", fontsize=8)
ax.set_ylim(0, max(b["regular"]["drop"] for b in bands) * 1.35)
ax.set_title("What a loss costs a top-12 team")
out = ROOT / "site" / "cfb" / "title-game-loss"
out.mkdir(parents=True, exist_ok=True)
ps.credit(fig)
fig.savefig(out / "thumb.png", metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
