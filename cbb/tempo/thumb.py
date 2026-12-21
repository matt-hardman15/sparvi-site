"""Listing thumbnail for the tempo article: how far results landed from the ratings' forecast margin (standard deviation)
in each fifth of games by expected possessions, with 90% intervals, the pace-aware rule and the one fixed range
(site/cbb/slow-games-and-upsets/thumb.png). Reads cbb/tempo/output/results.json. Run by hand after analysis.py."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sparvi import plotstyle as ps  # noqa: E402
from sparvi.config import ROOT  # noqa: E402

R = json.loads((ROOT / "cbb" / "tempo" / "output" / "results.json").read_text(encoding="utf-8"))
rows, rule = R["fit"]["spread"], R["rule"]

ps.apply()
fig, ax = plt.subplots(figsize=(4.8, 3.2))
n = np.linspace(61, 75, 50)
ax.axhline(rule["sd_fixed"], color=ps.MUTED, ls="--", lw=1.4, label="One range for every game")
ax.plot(n, rule["s0"] * (n / R["p0"]) ** rule["b"], color="#0f5257", lw=2.4, label="Grows with pace")
x, y = [r["poss"] for r in rows], [r["sd"] for r in rows]
err = [[r["sd"] - r["ci90"][0] for r in rows], [r["ci90"][1] - r["sd"] for r in rows]]
ax.errorbar(x, y, yerr=err, fmt="o", color="#16181d", ms=6, capsize=3, lw=1.4)
ax.set_ylim(10.5, 12.5)
ax.set_xlabel("Possessions expected")
ax.set_ylabel("Typical miss (points)")
ax.legend(frameon=False, loc="upper left")
ax.set_title("Results stray further in faster games")
ps.credit(fig)
fig.savefig(ROOT / "site" / "cbb" / "slow-games-and-upsets" / "thumb.png", metadata={"Software": None, "Credit": "sparvi.io", "Signature": "wordmark"})
