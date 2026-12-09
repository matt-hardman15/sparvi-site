"""NFL opponent adjustment in the backtest harness (A5-port). Rows: every regular-season game of season t from week 4
on, forecast from ratings through the week before. Baselines: home field alone, raw EPA/play, and the schedule-corrected
numbers. The logic is in nfl/team_efficiency/harness.py."""
from __future__ import annotations

from nfl.team_efficiency.harness import fit, outcome, predict, secondary  # noqa: F401
