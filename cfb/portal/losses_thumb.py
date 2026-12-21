"""Listing thumbnail for the portal losses article (site/cfb/transfer-portal-losses/thumb.png): the average share of last
season's work now in the portal, by position, Power conferences against the Group of Five. Reads the committed portal
files through site/build/cfb_losses.py. Run by hand; the article's numbers refresh on every deploy, the thumbnail does not."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sparvi import plotstyle as ps  # noqa: E402
from sparvi.config import ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "site" / "build"))
import cfb_losses as L  # noqa: E402

doc = L.document(ROOT / "site" / "data" / "cfb")
x = np.arange(len(L.POS))
ps.apply()
fig, ax = plt.subplots(figsize=(4.8, 3.2))
for i, (lv, color) in enumerate((("Power", "#8a8b8f"), ("G5", "#0f5257"))):
    ax.bar(x + (i - 0.5) * 0.38, [100 * doc["levels"][lv]["mean"][k] for k in L.POS], width=0.36, color=color,
           label="Power conferences" if lv == "Power" else "Group of Five")
ax.set_xticks(x, L.POS)
ax.set_axisbelow(True)
ax.grid(axis="x", visible=False)
ax.set_ylabel("% of last season's work")
ax.set_title("Offense lost to the portal so far")
ax.legend(frameon=False, fontsize=8)
ps.credit(fig)
fig.savefig(ROOT / "site" / "cfb" / "transfer-portal-losses" / "thumb.png", metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
