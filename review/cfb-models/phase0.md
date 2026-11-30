# CFB player models program, Phase 0: audit and plan (CFBM-0)

*Written by `python -m cfb.research.phase0_report` from the result files in `cfb/research/output/`; every number below is read from them. Nothing here changes a model.*

**Status of every number: exploratory.** Folds 2021-2025 have all been seen before; nothing here is a test, and the 2026 vault is not read. The rows come from the laptop and are checked against the registered reports in §2. Intervals are 90%, resampling players.

## What matters

1. **The clock.** The final is January 25, 2027; everything is frozen by January 15, 2027 (§1). Six and a half weeks.
2. **The laptop reproduces all three registered results** (§2), so the tables below describe the champions as registered.
3. **The projection's skill is in returners. For transfers it is worse than carrying last season's yards forward:** QB r 0.30 against 0.44; RB r 0.26 against 0.28; WR r 0.21 against 0.34; TE r 0.26 against 0.45 (§4.1). The edge is below zero with its whole interval at QB, WR, TE. Transfers are the board's whole population.
4. **The projection's 2025 fold fell in every position** (§4.1): 67% of fourth-year returners with a real role recorded nothing, against 31% to 49% in the folds before, because the extra 2020 season of eligibility ran out and the stay rate knows only experience. The vault season is played under the same rules. Eligibility is the first projection feature to build.
5. **Among players a program actually signed, last season's raw yards rank them better than the fit model does**: rank correlation with year-one share of the team's work 0.44 against 0.34, an edge of -0.102 (-0.140 to -0.061); for two-year success, AUC 0.67 against 0.62 (§4.2, §5). The registered test called this a tie because it could not see it. 34% of successful transfers held under 5% of their old team's work, and no ranker in the test finds them (recall at 10 of 0.02 for the model, 0.01 for raw production). Failures are mostly about the role: 72% of the model's failed favourites never won it.
6. **Opponent adjustment helps the profile for players who stay (+0.029) and not for players who move (+0.004)**; it hurts for movers who change level (§4.3). The profile's test holds almost no FCS-to-FBS moves.
7. **Power (§5).** The projection's and the profile's gates can see small edges. The fit gate cannot: it needs a true edge of up to 0.062 in recall at 10 when the model's whole skill over a random board is 0.103, and on one vault window up to 0.104. A metric that uses every signee is proposed (G-FIT), as an amendment for Matt.
8. **Leakage (§3).** No path reads a row dated after its decision date. What the tests cannot see is values the source rewrote later. The portal destination is the largest: up to 25% of placed transfers in a fold filed in the spring window, but 0.4% in the vault season, and withholding those destinations moves r by 0.011 at most. One finding is a live bug: the 2027 board's rooms contain no signing class.
9. **Data (§6).** CFBD now serves depth of target, yards after catch, completion over expected, line yards and a target on every attempt, none of which we pull and which the profile's own notes say do not exist on free data. A probe of about 40 calls would say how far back they go. No call was made.
10. **Seven decisions for Matt are in §11.** Nothing in Phase 1 starts before them.

## 1 · The vault and the calendar

- The 2026 season ends with the playoff final on January 25, 2027. VAULT-1 opens the vault after it, once.
- **Freeze date: January 15, 2027.** Every candidate is merged with its `candidate:` block by then, ten days before the final, so a failed check or a rerun does not push a registration past the game.
- A candidate is frozen twice: its code and settings by the registry's hashes, and **its predictions for the vault rows by a hash in the block**. All three models predict the vault from data that exists today (the projection as of May 1, 2026; the fit boards of the 2025 and 2026 windows; the profile of the 2025 season), so each candidate's predictions are written, hashed and stored privately before any 2026 outcome is read. After that, nothing about the candidate can move.
- During the research no code path can reach a 2026 outcome: the research loader refuses any read dated after August 1, 2026 (before the season's first game), and the development workflow deletes the 2026 play and player-season files from the runner before a trial starts. The live board keeps reading 2026 as an input, through its own loader, as it does now.
- Seasons 2021-2025 are not a clean test for anything, including what follows: this report looked at them again, and its findings will shape the features. Added to PLAN-fit's test-use log.

## 2 · Do the laptop's rows match the registered reports?

| Model | Registered report | Report n | Report primary | Laptop n | Laptop primary | Difference |
|---|---|---|---|---|---|---|
| cfb_player_projection | 1.2.2 (2026-11-30) | 26,646 | 0.5739 | 26,646 | 0.5739 | +0.0000 |
| cfb_system_fit | 1.1.10 (2026-11-30) | 304 | 0.1480 | 304 | 0.1480 | +0.0000 |
| cfb_player_profile | 1.1.0 (2026-11-30) | 4,813 | 0.2079 | 4,813 | 0.2079 | +0.0000 |

The standard is ±0.01 across machines. The analysis below uses the laptop's rows; official numbers stay CI's.

## 3 · Leakage audit: what reads past its decision date

The timestamp and future-poisoning tests check **which rows** a model is served. They cannot see **when a served row's values were written**: most CFBD tables hold the source's current values, and snapshots of what the source said only began on November 13, 2026. Every finding below is of that kind. Every read path in `cfb/profile/`, `cfb/fit/`, `cfb/proj/`, `cfb/portal/` and the three backtest modules was read for this audit; none reads a row dated after its decision date.

### 3.1 Portal destination (the known one), measured

The projection places a transfer at the destination CFBD lists today. Two questions: how many placements could not have been known on May 1, and how much of the result rests on them.

| Window | Skill entrants filed by May 1 | Placed at an FBS program | Of those, filed in the spring window (April 1 on) |
|---|---|---|---|
| 2021 | 586 | 239 | 8.0% |
| 2022 | 747 | 333 | 13.2% |
| 2023 | 856 | 450 | 17.8% |
| 2024 | 1,128 | 648 | 23.3% |
| 2025 | 1,255 | 784 | 25.4% |
| 2026 | 1,353 | 904 | 0.4% |

A winter entrant has months to commit before May 1; a spring entrant has days. So the spring share is the exposed part. It grew to 25% of placed transfers in the 2025 window and is 0.4% in 2026, when the spring window was dropped. **The vault season is almost free of this problem; the backtest folds are not.**

Rerunning the registered folds with destinations withheld (a player no longer placed projects zero; training rosters rebuilt the same way):

| Pos | Rows | Transfers | r as registered | r, spring destinations withheld | Cost (interval) | r, all destinations withheld | Cost (interval) | Transfers only: r as registered | Transfers only: spring withheld |
|---|---|---|---|---|---|---|---|---|---|
| QB | 3,894 | 491 | 0.532 | 0.532 | +0.001 (-0.010 to +0.011) | 0.396 | +0.136 (+0.109 to +0.168) | 0.300 | 0.348 |
| RB | 5,989 | 496 | 0.514 | 0.506 | +0.008 (+0.002 to +0.013) | 0.410 | +0.104 (+0.086 to +0.124) | 0.256 | 0.261 |
| TE | 5,518 | 395 | 0.441 | 0.430 | +0.011 (+0.001 to +0.023) | 0.381 | +0.060 (+0.041 to +0.079) | 0.264 | 0.221 |
| WR | 11,245 | 1,051 | 0.489 | 0.485 | +0.004 (-0.001 to +0.008) | 0.403 | +0.086 (+0.074 to +0.100) | 0.212 | 0.244 |

"Spring withheld" is the honest bound on the hindsight: it removes exactly the destinations least likely to have been public. "All withheld" is the floor, a projection that knows nothing about where anyone landed.

**The hindsight is small.** Withholding the spring window's destinations costs 0.001 to 0.011 in r by position, against 0.060 to 0.136 for knowing no destination at all. Knowing where transfers land matters a great deal; knowing the late ones early does not. Among transfers alone, zeroing the spring entrants does not lower r at QB, RB, WR: late entrants produce less than the projection gives them, so the entry date is itself a feature.

**Can it be replaced?** For past windows, no: CFBD keeps no history of the field and our snapshots start in November 2026. From the 2027 window on, yes, two ways: the snapshot history of `players_portal_2027` records each destination the day it first appears, and `announced_2027` (PORTAL-ANNOUNCED) records commitments with their dates. The feature store reads destinations through the snapshot reader for any decision date after November 13, 2026.

### 3.2 Findings the cards do not flag

| Finding | Where | Size | What it means |
|---|---|---|---|
| Freshmen are the recruits who later got a college id | `pit.candidates` keeps a signee only if his recruiting row has an `athleteId`. CFBD attaches it after he appears on a roster. | 85% to 92% of skill-position FBS signees carry one (classes 2021-2026); of those, 86% or more are on that September's roster. **Class 2027: 0% of 748.** | Backtest: signees who never enrolled are missing, and they would have been easy zeros, so it costs the model a little rather than helping it. **Live: the 2027 board's rooms hold no signing class.** Until February 15 the class is held back by its availability rule (signing day is in early December), and after it every signee is dropped for want of an id. Openings are overstated wherever a program signed at the position. A bug, not a leak: row PROJ-FRESHMAN-ID. |
| Entrants who went back are projected nowhere | Every entry filed by May 1 leaves the returners; only one with an FBS destination other than his own school arrives somewhere. | 19 to 61 skill players a window are back on their own school's roster; they produced 0.7% to 2.2% of FBS yards. | A coverage gap that grows with the portal; on May 1 a withdrawal was mostly not knowable, so the honest fix is a probability of return, not the listed outcome. Row PROJ-WITHDRAWN. |
| Transfer ratings and stars are today's values | The fit backtest's `transfer_rating` baseline, and the board's market tier, read CFBD's portal rating and stars. | 19% of skill entrants had a rating in the 2021 window, 65% in 2026. | Favors a **baseline**, not the model: a rating assigned or revised after a player committed or played knows more than a staff did on May 1. The fit model tied this baseline anyway. From the 2027 window the snapshots date each rating. |
| Rosters are served as the source lists them now | `players_roster_<s>` is an attribute table released on September 1 of its season with whatever CFBD holds today: late additions, corrected positions, heights and weights. | Ids listed on two teams in one season: 77 at worst (2021), under 15 in every other season. | Small. Past-season rosters are inputs only after the season, when their membership was public. Position and size corrections are not datable. |
| Which coach is "the" head coach uses the season's game count | `pit._volume_rows` picks a season's head coach by sorting on games coached that season, a number not known on May 1. | Matters only where two head-coach rows for one program and season are both public by May 1 (a spring firing). | Rare; a determinism choice more than a leak. The feature store will pick by hire date. |
| The number of type and system dimensions was chosen on all seasons | The fit model uses two type and two system dimensions, "the stable ones" in the F1/F2 reports, which fit 2014-2025. | Unsupervised, no outcome involved. | Negligible for the champion. In the search, the count is a trial choice made inside each fold. |
| Design decisions were made on the test folds | Projection 1.0.1 and 1.2.0 were written after its 2021-2025 errors were read; the fit test's null baseline was redefined after its first run. | Recorded in the cards and in PLAN-fit's test-use log. | The reason 2021-2025 is not a clean test and the vault is. |

**Checked and clean:** every season's plays, profile, types and systems are computed as of March 1 after that season and handed only to a cutoff on or after it; fit training uses cohorts through t-2 only; the standardization, the interval bins and every hyperparameter come from training rows or from 2016-2020; the profile has no fitted weights; coordinators (Wikipedia, current revisions, outside the loader) are read by no champion, only by the exploration and the Phase 2 hypotheses, which say so.

**A card that is out of date.** The fit card's `experimental` text quotes a run with 311 successes. The latest registered run has 304 (recall at 10 of 0.148); the source restated some rows since the text was written. The conclusion, a tie with every baseline, is the same. Row FIT-CARD-TEXT.

## 4 · Where the champions miss

### 4.1 Projection 1.2.2

26,646 scored rows, 11,976 players, folds 2021-2025. Bias is actual minus projected, in yards. "Error / row share" is a segment's share of the squared error over its share of the rows: above 1, the misses concentrate there.

**By season.** The registered r by fold:

| Pos | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|
| QB | 0.58 | 0.58 | 0.60 | 0.55 | 0.35 |
| RB | 0.58 | 0.52 | 0.56 | 0.52 | 0.38 |
| WR | 0.58 | 0.52 | 0.52 | 0.46 | 0.37 |
| TE | 0.49 | 0.52 | 0.47 | 0.47 | 0.28 |

**Why 2025 is different.** Returners who held a fifth or more of their team's work the season before, and the share of them who then recorded nothing, by seasons of college football (every position):

| Fold | All (n) | Recorded nothing | 1-2 seasons | 3 seasons | 4 seasons | 5+ seasons |
|---|---|---|---|---|---|---|
| 2021 | 525 | 29% | 11% of 171 | 20% of 163 | 49% of 142 | 61% of 49 |
| 2022 | 499 | 40% | 16% of 128 | 24% of 119 | 48% of 156 | 81% of 96 |
| 2023 | 487 | 40% | 9% of 122 | 34% of 122 | 34% of 114 | 79% of 129 |
| 2024 | 445 | 42% | 13% of 120 | 32% of 90 | 31% of 97 | 80% of 138 |
| 2025 | 429 | 55% | 14% of 91 | 38% of 111 | 67% of 83 | 85% of 144 |

The extra season of eligibility granted for 2020 ran out. The projection's stay rate is a function of experience alone, learned from the two transitions before, so in 2025 it expected fourth-year starters back at the old rate. This is not a data fault (player ids are stable across those seasons; checked) and it is the condition the vault season is played under too. **Expect the champion's vault score to look like its 2025 fold, not like 2021-2024.**

**Who plays against how much.** Most rows are players who record nothing.

| Pos | Recorded any yards | AUC, any yards (model / last season's yards) | AUC, top quarter of producers (model / last season) | r among producers (model / last season) | Squared error from: projected, no yards | under-projected producers | over-projected producers |
|---|---|---|---|---|---|---|---|
| QB | 37% | 0.75 / 0.72 | 0.84 / 0.86 | 0.44 / 0.53 | 16% | 74% | 10% |
| RB | 45% | 0.76 / 0.71 | 0.82 / 0.80 | 0.45 / 0.48 | 18% | 70% | 13% |
| WR | 39% | 0.76 / 0.72 | 0.82 / 0.84 | 0.44 / 0.52 | 21% | 69% | 10% |
| TE | 33% | 0.74 / 0.72 | 0.83 / 0.83 | 0.39 / 0.57 | 18% | 75% | 7% |

**By status.**

| Pos | Status | Rows | No yards | r | r, last season's yards | Mean projected | Mean actual | Bias (actual - projected) | MAE | Share of squared error | Error / row share | 80% interval covers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| QB | returner | 2,721 | 65% | 0.57 | 0.48 | 372 | 416 | +44 | 425 | 67% | 1.0 | 72% |
| QB | transfer | 491 | 30% | 0.30 | 0.44 | 833 | 862 | +29 | 845 | 28% | 2.3 | 70% |
| QB | freshman | 682 | 76% | 0.12 | n/a | 144 | 110 | -34 | 202 | 5% | 0.3 | 79% |
| RB | returner | 4,787 | 59% | 0.54 | 0.40 | 139 | 140 | +1 | 142 | 76% | 0.9 | 74% |
| RB | transfer | 496 | 15% | 0.26 | 0.28 | 302 | 325 | +23 | 266 | 17% | 2.0 | 76% |
| RB | freshman | 706 | 57% | 0.12 | n/a | 86 | 84 | -2 | 117 | 7% | 0.6 | 80% |
| WR | returner | 8,789 | 64% | 0.51 | 0.42 | 100 | 103 | +2 | 109 | 75% | 1.0 | 81% |
| WR | transfer | 1,051 | 22% | 0.21 | 0.34 | 218 | 243 | +25 | 212 | 20% | 2.2 | 75% |
| WR | freshman | 1,405 | 73% | 0.06 | 0.03 | 40 | 38 | -2 | 61 | 4% | 0.3 | 79% |
| TE | returner | 4,473 | 67% | 0.45 | 0.43 | 43 | 45 | +2 | 54 | 81% | 1.0 | 77% |
| TE | transfer | 395 | 31% | 0.26 | 0.45 | 112 | 101 | -11 | 104 | 15% | 2.1 | 71% |
| TE | freshman | 650 | 84% | 0.11 | 0.12 | 26 | 13 | -14 | 32 | 3% | 0.3 | 81% |

**Transfers alone, against the baselines:**

| Pos | Transfers | r, projection | r, last season's yards | r, last share x destination | Edge over last season's yards (interval) |
|---|---|---|---|---|---|
| QB | 491 | 0.30 | 0.44 | 0.34 | -0.136 (-0.223 to -0.055) |
| RB | 496 | 0.26 | 0.28 | 0.28 | -0.029 (-0.106 to +0.052) |
| WR | 1,051 | 0.21 | 0.34 | 0.30 | -0.123 (-0.169 to -0.076) |
| TE | 395 | 0.26 | 0.45 | 0.40 | -0.188 (-0.280 to -0.091) |

The projection places transfers by a share model trained mostly on returners; for a transfer, where he played and how much he produced last season says more than the model's estimate of his place in the new room.


**Transfers by level change.**

| Pos | Level change (transfers) | Rows | No yards | r | r, last season's yards | Mean projected | Mean actual | Bias (actual - projected) | MAE | Share of squared error | Error / row share | 80% interval covers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| QB | down | 136 | 29% | 0.28 | 0.30 | 894 | 635 | -259 | 737 | 6% | 1.7 | 70% |
| QB | same level | 246 | 28% | 0.36 | 0.53 | 849 | 1,007 | +158 | 888 | 15% | 2.4 | 69% |
| QB | up | 109 | 36% | 0.20 | 0.31 | 723 | 818 | +95 | 883 | 7% | 2.5 | 72% |
| QB | not a transfer | 3,403 | 68% | 0.57 | 0.49 | 327 | 355 | +29 | 380 | 72% | 0.8 | 73% |
| RB | down | 147 | 16% | 0.24 | 0.31 | 288 | 294 | +7 | 263 | 5% | 2.0 | 78% |
| RB | same level | 217 | 13% | 0.28 | 0.38 | 304 | 352 | +48 | 263 | 7% | 2.0 | 76% |
| RB | up | 132 | 16% | 0.23 | 0.31 | 312 | 314 | +1 | 276 | 5% | 2.1 | 75% |
| RB | not a transfer | 5,493 | 58% | 0.52 | 0.40 | 132 | 132 | +1 | 139 | 83% | 0.9 | 75% |
| WR | down | 303 | 26% | 0.30 | 0.38 | 189 | 210 | +20 | 181 | 4% | 1.6 | 79% |
| WR | same level | 490 | 22% | 0.23 | 0.42 | 211 | 246 | +35 | 211 | 10% | 2.2 | 75% |
| WR | up | 258 | 17% | 0.07 | 0.30 | 263 | 277 | +14 | 248 | 6% | 2.8 | 71% |
| WR | not a transfer | 10,194 | 65% | 0.50 | 0.42 | 92 | 94 | +2 | 102 | 80% | 0.9 | 81% |
| TE | down | 102 | 41% | -0.02 | 0.08 | 97 | 72 | -25 | 95 | 3% | 1.7 | 74% |
| TE | same level | 182 | 29% | 0.31 | 0.42 | 114 | 115 | +1 | 105 | 8% | 2.3 | 73% |
| TE | up | 111 | 26% | 0.28 | 0.61 | 122 | 105 | -18 | 112 | 4% | 2.2 | 65% |
| TE | not a transfer | 5,123 | 69% | 0.45 | 0.44 | 41 | 41 | -0 | 51 | 85% | 0.9 | 78% |

**By last season's role** (his share of the team's dropbacks, carries or receiving yards).

| Pos | Last season's role (share of the team's) | Rows | No yards | r | r, last season's yards | Mean projected | Mean actual | Bias (actual - projected) | MAE | Share of squared error | Error / row share | 80% interval covers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| QB | none | 2,448 | 79% | 0.15 | 0.14 | 191 | 115 | -76 | 241 | 23% | 0.4 | 75% |
| QB | under 5% | 290 | 44% | 0.18 | 0.10 | 322 | 492 | +169 | 530 | 10% | 1.4 | 67% |
| QB | 5-20% | 299 | 37% | 0.45 | 0.34 | 550 | 652 | +102 | 616 | 10% | 1.4 | 72% |
| QB | 20-50% | 232 | 34% | 0.34 | 0.30 | 728 | 832 | +104 | 756 | 11% | 1.9 | 73% |
| QB | 50%+ | 625 | 31% | 0.38 | 0.16 | 1,004 | 1,313 | +309 | 969 | 45% | 2.8 | 67% |
| RB | none | 3,255 | 74% | 0.19 | 0.05 | 63 | 50 | -13 | 84 | 21% | 0.4 | 77% |
| RB | under 5% | 694 | 38% | 0.29 | 0.12 | 85 | 146 | +62 | 140 | 12% | 1.0 | 71% |
| RB | 5-20% | 805 | 27% | 0.29 | 0.23 | 205 | 226 | +21 | 202 | 18% | 1.3 | 78% |
| RB | 20-50% | 824 | 29% | 0.43 | 0.19 | 315 | 335 | +20 | 256 | 27% | 1.9 | 76% |
| RB | 50%+ | 411 | 40% | 0.36 | 0.00 | 452 | 410 | -42 | 367 | 24% | 3.4 | 62% |
| WR | none | 6,794 | 79% | 0.13 | 0.04 | 43 | 30 | -13 | 58 | 18% | 0.3 | 84% |
| WR | under 5% | 1,743 | 36% | 0.22 | 0.17 | 103 | 141 | +38 | 134 | 18% | 1.1 | 77% |
| WR | 5-20% | 1,837 | 30% | 0.30 | 0.15 | 198 | 258 | +59 | 208 | 35% | 2.1 | 76% |
| WR | 20-50% | 867 | 39% | 0.33 | 0.02 | 378 | 328 | -50 | 297 | 29% | 3.8 | 66% |
| TE | none | 3,672 | 81% | 0.13 | 0.00 | 29 | 14 | -15 | 34 | 21% | 0.3 | 81% |
| TE | under 5% | 1,151 | 39% | 0.27 | 0.21 | 56 | 73 | +16 | 71 | 27% | 1.3 | 73% |
| TE | 5-20% | 628 | 37% | 0.37 | 0.16 | 106 | 154 | +48 | 122 | 35% | 3.0 | 68% |
| TE | 20-50% | 67 | 42% | 0.01 | -0.04 | 259 | 265 | +7 | 274 | 17% | 14.0 | 33% |

Established players are projected too low and their intervals are too narrow: a quarterback who took half or more of his team's dropbacks is projected for 1,004 yards and records 1,313, and his 80% interval holds the result 67% of the time. Players with no role last season are projected too high. The projection averages over who wins the job; it never says "if he starts".


**By experience.**

| Pos | Experience | Rows | No yards | r | r, last season's yards | Mean projected | Mean actual | Bias (actual - projected) | MAE | Share of squared error | Error / row share | 80% interval covers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| QB | 0 (freshman) | 682 | 76% | 0.12 | n/a | 144 | 110 | -34 | 202 | 5% | 0.3 | 79% |
| QB | 1 | 987 | 69% | 0.45 | 0.49 | 300 | 264 | -36 | 357 | 18% | 0.7 | 73% |
| QB | 2 | 800 | 59% | 0.60 | 0.61 | 449 | 458 | +9 | 439 | 18% | 0.9 | 72% |
| QB | 3 | 623 | 51% | 0.48 | 0.53 | 602 | 673 | +71 | 646 | 26% | 1.6 | 73% |
| QB | 4+ | 802 | 57% | 0.49 | 0.37 | 489 | 636 | +148 | 580 | 33% | 1.6 | 68% |
| RB | 0 (freshman) | 706 | 57% | 0.12 | n/a | 86 | 84 | -2 | 117 | 7% | 0.6 | 80% |
| RB | 1 | 1,560 | 59% | 0.55 | 0.60 | 120 | 123 | +3 | 127 | 19% | 0.8 | 78% |
| RB | 2 | 1,323 | 50% | 0.62 | 0.62 | 179 | 176 | -4 | 155 | 23% | 1.1 | 76% |
| RB | 3 | 1,041 | 45% | 0.47 | 0.36 | 212 | 211 | -1 | 196 | 26% | 1.5 | 73% |
| RB | 4+ | 1,359 | 61% | 0.37 | 0.21 | 124 | 137 | +13 | 150 | 25% | 1.1 | 70% |
| WR | 0 (freshman) | 1,405 | 73% | 0.06 | 0.03 | 40 | 38 | -2 | 61 | 4% | 0.3 | 79% |
| WR | 1 | 3,004 | 68% | 0.56 | 0.55 | 78 | 73 | -4 | 84 | 15% | 0.6 | 84% |
| WR | 2 | 2,488 | 56% | 0.57 | 0.61 | 125 | 127 | +2 | 120 | 23% | 1.1 | 81% |
| WR | 3 | 1,906 | 51% | 0.43 | 0.48 | 164 | 164 | +0 | 158 | 29% | 1.7 | 78% |
| WR | 4+ | 2,442 | 61% | 0.36 | 0.22 | 104 | 127 | +23 | 135 | 29% | 1.3 | 77% |
| TE | 0 (freshman) | 650 | 84% | 0.11 | 0.12 | 26 | 13 | -14 | 32 | 3% | 0.3 | 81% |
| TE | 1 | 1,359 | 76% | 0.52 | 0.53 | 39 | 28 | -12 | 44 | 14% | 0.6 | 80% |
| TE | 2 | 1,238 | 59% | 0.48 | 0.63 | 58 | 51 | -7 | 60 | 25% | 1.1 | 77% |
| TE | 3 | 985 | 55% | 0.44 | 0.51 | 65 | 76 | +12 | 75 | 30% | 1.7 | 76% |
| TE | 4+ | 1,286 | 64% | 0.32 | 0.29 | 39 | 52 | +13 | 57 | 28% | 1.2 | 73% |

**By coaching change at his team.**

| Pos | Head coach | Rows | No yards | r | r, last season's yards | Mean projected | Mean actual | Bias (actual - projected) | MAE | Share of squared error | Error / row share | 80% interval covers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| QB | kept | 3,150 | 63% | 0.54 | 0.51 | 390 | 427 | +37 | 439 | 82% | 1.0 | 73% |
| QB | new | 744 | 62% | 0.49 | 0.42 | 392 | 384 | -8 | 438 | 18% | 0.9 | 71% |
| RB | kept | 4,870 | 55% | 0.53 | 0.41 | 146 | 150 | +4 | 149 | 82% | 1.0 | 76% |
| RB | new | 1,119 | 54% | 0.46 | 0.34 | 145 | 142 | -3 | 152 | 18% | 1.0 | 73% |
| WR | kept | 9,081 | 61% | 0.50 | 0.44 | 104 | 109 | +5 | 113 | 81% | 1.0 | 80% |
| WR | new | 2,164 | 60% | 0.45 | 0.37 | 103 | 102 | -1 | 112 | 19% | 1.0 | 80% |
| TE | kept | 4,515 | 67% | 0.46 | 0.47 | 46 | 46 | +0 | 54 | 81% | 1.0 | 78% |
| TE | new | 1,003 | 66% | 0.38 | 0.34 | 48 | 44 | -4 | 56 | 19% | 1.0 | 76% |

| Pos | Offensive coordinator | Rows | No yards | r | r, last season's yards | Mean projected | Mean actual | Bias (actual - projected) | MAE | Share of squared error | Error / row share | 80% interval covers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| QB | kept | 1,764 | 63% | 0.55 | 0.53 | 386 | 434 | +48 | 443 | 47% | 1.0 | 72% |
| QB | new | 1,549 | 63% | 0.52 | 0.44 | 394 | 409 | +14 | 435 | 39% | 1.0 | 73% |
| RB | kept | 2,748 | 55% | 0.52 | 0.40 | 145 | 149 | +4 | 149 | 45% | 1.0 | 76% |
| RB | new | 2,385 | 54% | 0.51 | 0.42 | 146 | 149 | +3 | 148 | 40% | 1.0 | 74% |
| WR | kept | 5,052 | 61% | 0.49 | 0.45 | 103 | 110 | +6 | 113 | 45% | 1.0 | 80% |
| WR | new | 4,490 | 62% | 0.47 | 0.41 | 104 | 105 | +1 | 112 | 39% | 1.0 | 80% |
| TE | kept | 2,565 | 67% | 0.51 | 0.47 | 46 | 48 | +2 | 55 | 46% | 1.0 | 77% |
| TE | new | 2,152 | 66% | 0.41 | 0.41 | 46 | 43 | -3 | 54 | 37% | 0.9 | 77% |

**Games played** (an injury or benching proxy: games with a credited play over his team's games). Last season's is an input the model could use; this season's is the outcome side, shown to size what no pre-season model can know.

| Pos | Games last season | Rows | No yards | r | r, last season's yards | Mean projected | Mean actual | Bias (actual - projected) | MAE | Share of squared error | Error / row share | 80% interval covers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| QB | more than half the games | 823 | 31% | 0.40 | 0.21 | 910 | 1,220 | +310 | 918 | 56% | 2.6 | 67% |
| QB | half the games or fewer | 960 | 47% | 0.34 | 0.25 | 397 | 464 | +68 | 506 | 28% | 1.1 | 70% |
| QB | no credited play | 1,429 | 86% | 0.17 | n/a | 204 | 74 | -130 | 231 | 11% | 0.3 | 75% |
| QB | freshman | 682 | 76% | 0.12 | n/a | 144 | 110 | -34 | 202 | 5% | 0.3 | 79% |
| RB | more than half the games | 1,880 | 30% | 0.41 | 0.20 | 303 | 315 | +12 | 261 | 64% | 2.0 | 73% |
| RB | half the games or fewer | 1,446 | 47% | 0.32 | 0.25 | 94 | 122 | +29 | 127 | 20% | 0.8 | 74% |
| RB | no credited play | 1,957 | 83% | 0.14 | n/a | 56 | 31 | -25 | 70 | 9% | 0.3 | 76% |
| RB | freshman | 706 | 57% | 0.12 | n/a | 86 | 84 | -2 | 117 | 7% | 0.6 | 80% |
| WR | more than half the games | 2,854 | 33% | 0.34 | 0.16 | 244 | 270 | +27 | 229 | 65% | 2.6 | 73% |
| WR | half the games or fewer | 2,371 | 43% | 0.28 | 0.25 | 92 | 123 | +31 | 122 | 22% | 1.0 | 77% |
| WR | no credited play | 4,615 | 85% | 0.12 | n/a | 43 | 21 | -22 | 52 | 9% | 0.2 | 87% |
| WR | freshman | 1,405 | 73% | 0.06 | 0.03 | 40 | 38 | -2 | 61 | 4% | 0.3 | 79% |
| TE | more than half the games | 906 | 37% | 0.32 | 0.25 | 105 | 145 | +40 | 122 | 57% | 3.5 | 65% |
| TE | half the games or fewer | 1,253 | 44% | 0.31 | 0.23 | 51 | 62 | +11 | 63 | 25% | 1.1 | 74% |
| TE | no credited play | 2,709 | 83% | 0.12 | n/a | 29 | 12 | -17 | 33 | 14% | 0.3 | 82% |
| TE | freshman | 650 | 84% | 0.11 | 0.12 | 26 | 13 | -14 | 32 | 3% | 0.3 | 81% |

| Pos | Games this season (outcome side) | Rows | No yards | r | r, last season's yards | Mean projected | Mean actual | Bias (actual - projected) | MAE | Share of squared error | Error / row share | 80% interval covers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| QB | more than half the games | 826 | 2% | 0.42 | 0.50 | 809 | 1,778 | +969 | 1,111 | 75% | 3.5 | 53% |
| QB | half the games or fewer | 1,066 | 40% | 0.34 | 0.38 | 391 | 150 | -241 | 333 | 13% | 0.5 | 76% |
| QB | no credited play | 2,002 | 100% | 0.11 | 0.06 | 217 | 2 | -216 | 217 | 13% | 0.2 | 79% |
| RB | more than half the games | 1,832 | 1% | 0.44 | 0.47 | 251 | 457 | +206 | 278 | 74% | 2.4 | 66% |
| RB | half the games or fewer | 1,433 | 39% | 0.32 | 0.32 | 124 | 35 | -88 | 104 | 10% | 0.4 | 80% |
| RB | no credited play | 2,724 | 100% | 0.04 | 0.00 | 87 | 0 | -86 | 87 | 16% | 0.4 | 79% |
| WR | more than half the games | 2,711 | 1% | 0.38 | 0.47 | 204 | 411 | +207 | 258 | 73% | 3.0 | 58% |
| WR | half the games or fewer | 2,412 | 32% | 0.32 | 0.34 | 96 | 40 | -56 | 76 | 8% | 0.4 | 85% |
| WR | no credited play | 6,122 | 100% | 0.00 | -0.01 | 63 | 0 | -62 | 63 | 19% | 0.3 | 88% |
| TE | more than half the games | 909 | 1% | 0.37 | 0.52 | 92 | 234 | +142 | 157 | 75% | 4.6 | 50% |
| TE | half the games or fewer | 1,253 | 25% | 0.25 | 0.36 | 52 | 30 | -22 | 42 | 9% | 0.4 | 75% |
| TE | no credited play | 3,356 | 100% | 0.00 | -0.01 | 32 | 0 | -32 | 32 | 16% | 0.3 | 85% |

Players who went on to appear in more than half their team's games hold 73% to 75% of the squared error, and their 80% intervals cover 50% to 66%. Much of that is not knowable in May (injuries, a job won in August), which is the case for a role probability with yards given the role, and for intervals fitted by segment. A coaching change moves r a little and bias hardly at all.


**Outside the projection.** The share of each season's FBS yards recorded by players on a projected roster (the rest came from players the May 1 roster did not hold: late transfers, walk-ons, unlinked players, entrants who went back):

| Group | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|
| QB | 96% | 98% | 96% | 96% | 96% |
| RB | 92% | 91% | 93% | 96% | 96% |
| REC | 81% | 85% | 83% | 85% | 83% |

(REC is wide receivers and tight ends on projected rosters against every FBS receiving yard, running backs' included.)

### 4.2 System fit 1.1.10 / 1.1.11

**The funnel.** The registered test scores only the last column.

| Window | Transfers with a previous id | To an FBS program | ...and on its board on May 1 | Successes (FBS) | Successes on a board | Median board size |
|---|---|---|---|---|---|---|
| 2021 | 370 | 272 | 220 | 44 | 39 | 128 |
| 2022 | 717 | 421 | 345 | 81 | 73 | 169 |
| 2023 | 915 | 617 | 478 | 100 | 86 | 176 |
| 2024 | 1,098 | 721 | 631 | 112 | 106 | 260 |

**Recall at 10 among successes, by segment** (fit model against its baselines):

| Split | Segment | Successes | Fit | Raw production | Profile only | Transfer rating | Random | Median rank / board size |
|---|---|---|---|---|---|---|---|---|
| All |  | 304 | 0.148 | 0.151 | 0.148 | 0.139 | 0.045 | 0.22 |
| Position | QB | 79 | 0.152 | 0.203 | 0.215 | 0.158 | 0.057 | 0.21 |
| Position | RB | 60 | 0.250 | 0.183 | 0.133 | 0.250 | 0.055 | 0.20 |
| Position | TE | 30 | 0.233 | 0.233 | 0.300 | 0.222 | 0.072 | 0.19 |
| Position | WR | 135 | 0.082 | 0.089 | 0.082 | 0.060 | 0.028 | 0.23 |
| Destination level | G5 | 148 | 0.068 | 0.081 | 0.088 | 0.030 | 0.045 | 0.35 |
| Destination level | Power | 156 | 0.224 | 0.218 | 0.205 | 0.242 | 0.045 | 0.14 |
| Origin level | FCS | 21 | 0.238 | 0.095 | 0.238 | 0.059 | 0.041 | 0.21 |
| Origin level | G5 | 87 | 0.184 | 0.299 | 0.230 | 0.075 | 0.045 | 0.22 |
| Origin level | Power | 196 | 0.122 | 0.092 | 0.102 | 0.176 | 0.045 | 0.22 |
| Previous production | no production last season | 40 | 0.000 | 0.000 | 0.000 | 0.050 | 0.044 | 0.65 |
| Previous production | produced last season | 264 | 0.171 | 0.174 | 0.171 | 0.153 | 0.045 | 0.18 |
| Role before the move | 20-50% | 68 | 0.338 | 0.265 | 0.191 | 0.203 | 0.044 | 0.11 |
| Role before the move | 5-20% | 84 | 0.095 | 0.083 | 0.179 | 0.152 | 0.042 | 0.21 |
| Role before the move | 50%+ | 50 | 0.240 | 0.400 | 0.280 | 0.230 | 0.054 | 0.13 |
| Role before the move | under 5% | 102 | 0.020 | 0.010 | 0.029 | 0.042 | 0.044 | 0.40 |
| Experience | 1-2 seasons | 27 | 0.111 | 0.037 | 0.074 | 0.185 | 0.040 | 0.24 |
| Experience | 3 | 93 | 0.150 | 0.140 | 0.194 | 0.166 | 0.043 | 0.24 |
| Experience | 4+ | 184 | 0.152 | 0.174 | 0.136 | 0.119 | 0.047 | 0.21 |

**Among the players a program actually signed off its board: can a score tell success from failure?** (AUC; 0.5 is chance.)

| Segment | Signees | Succeeded | AUC fit | AUC raw production | AUC share before | AUC profile only | AUC transfer rating | Mean predicted | Brier | Brier of the base rate |
|---|---|---|---|---|---|---|---|---|---|---|
| All | 1,674 | 18% | 0.616 | 0.666 | 0.658 | 0.624 | 0.620 | 0.217 | 0.148 | 0.149 |
| QB | 353 | 22% | 0.671 | 0.720 | 0.704 | 0.717 | 0.656 | 0.237 | 0.163 | 0.174 |
| RB | 353 | 17% | 0.617 | 0.660 | 0.674 | 0.612 | 0.626 | 0.234 | 0.145 | 0.141 |
| TE | 248 | 12% | 0.586 | 0.702 | 0.667 | 0.687 | 0.714 | 0.139 | 0.108 | 0.106 |
| WR | 720 | 19% | 0.568 | 0.615 | 0.609 | 0.559 | 0.579 | 0.226 | 0.156 | 0.152 |
| G5 | 850 | 17% | 0.602 | 0.658 | 0.654 | 0.600 | 0.584 | 0.214 | 0.145 | 0.144 |
| Power | 824 | 19% | 0.634 | 0.677 | 0.665 | 0.649 | 0.679 | 0.220 | 0.151 | 0.153 |

Calibration by tenth of the prediction, lowest to highest (predicted / observed): 0.08 / 0.09; 0.12 / 0.12; 0.14 / 0.13; 0.16 / 0.15; 0.18 / 0.17; 0.21 / 0.22; 0.23 / 0.15; 0.26 / 0.22; 0.31 / 0.25; 0.47 / 0.31.

**What a failure is.** Of the signees in the model's top fifth, 241 of 335 failed; 72% of those never won the role (10% never recorded a play there in year one) and 28% won it and produced below the bar. Across all signees 34% won the role within two years, and 54% of those cleared the bar. For winning the role, the fit score's AUC is 0.616; his share of his old team's work alone reaches 0.670.

### 4.3 Profile 1.1.0

4,813 player-feature rows from 698 movers. r is the correlation of last season's value with this season's opponent-adjusted value.

| Split | Segment | Rows | Players | r, adjusted and shrunk | r, raw | Edge |
|---|---|---|---|---|---|---|
| All movers |  | 4,813 | 698 | 0.208 | 0.204 | +0.004 |
| Stayers (not gated) |  | 17,905 | 1,962 | 0.355 | 0.326 | +0.029 |
| Position | QB | 1,314 | 109 | 0.239 | 0.230 | +0.009 |
| Position | RB | 1,124 | 193 | 0.227 | 0.246 | -0.018 |
| Position | TE | 301 | 64 | 0.227 | 0.312 | -0.085 |
| Position | WR | 2,074 | 332 | 0.144 | 0.138 | +0.006 |
| Move | FCS to G5 | 25 | 4 | 0.477 | 0.596 | -0.119 |
| Move | G5 to G5 | 870 | 136 | 0.184 | 0.167 | +0.018 |
| Move | G5 to Power | 1,205 | 172 | 0.220 | 0.245 | -0.025 |
| Move | Power to G5 | 588 | 105 | 0.155 | 0.150 | +0.005 |
| Move | Power to Power | 2,124 | 308 | 0.203 | 0.196 | +0.006 |
| Level change | changed level | 1,819 | 276 | 0.213 | 0.232 | -0.018 |
| Level change | same level | 2,994 | 444 | 0.206 | 0.189 | +0.017 |
| Sample last season | largest quarter | 1,198 | 438 | 0.289 | 0.293 | -0.004 |
| Sample last season | second | 1,192 | 261 | 0.192 | 0.186 | +0.007 |
| Sample last season | smallest quarter | 1,216 | 385 | 0.129 | 0.122 | +0.007 |
| Sample last season | third | 1,207 | 341 | 0.196 | 0.202 | -0.006 |
| Fold | 2021 | 422 | 66 | 0.192 | 0.184 | +0.008 |
| Fold | 2022 | 844 | 117 | 0.211 | 0.228 | -0.017 |
| Fold | 2023 | 929 | 156 | 0.177 | 0.190 | -0.013 |
| Fold | 2024 | 1,209 | 199 | 0.240 | 0.225 | +0.015 |
| Fold | 2025 | 1,409 | 215 | 0.210 | 0.190 | +0.020 |

Features where adjustment hurts most and helps most (40 or more movers): `rb_stuff` -0.064; `rec_td` -0.050; `rb_run20` -0.035; `rb_ypc` -0.034; `rb_rec_epa` -0.029 ... `qb_epa` +0.040; `qb_rush_epa` +0.045; `rec_ypr` +0.050; `qb_redzone` +0.073; `qb_rush_explosive` +0.090.

## 5 · Power: what each gate can see

Every gate asks for the 90% interval of an edge to sit above zero. "Detectable" is the true edge that clears it 80% of the time. "Best of K" is the largest edge among K models that are in truth no better than the baseline, on the same rows: what a search of K trials finds by luck if it is scored on the folds it searched.

| Gate | Metric | Edge now | Standard error (all folds) | Detectable, all folds | Detectable, one season (the vault) | Players in one season | Best of 100 nulls | Best of 1,000 nulls | Best of 1,000 nulls, one season |
|---|---|---|---|---|---|---|---|---|---|
| Projection, QB | r, against carry | +0.040 | 0.018 | 0.044 | 0.066 | 809 | 0.044 | 0.057 | 0.086 |
| Projection, QB | r, against share only | +0.060 | 0.017 | 0.043 | 0.065 | 809 | 0.044 | 0.056 | 0.084 |
| Projection, RB | r, against carry | +0.114 | 0.012 | 0.030 | 0.044 | 1,245 | 0.030 | 0.039 | 0.057 |
| Projection, RB | r, against share only | +0.119 | 0.012 | 0.030 | 0.044 | 1,245 | 0.030 | 0.039 | 0.058 |
| Projection, WR | r, against carry | +0.059 | 0.010 | 0.024 | 0.036 | 2,336 | 0.025 | 0.032 | 0.047 |
| Projection, WR | r, against share only | +0.063 | 0.010 | 0.025 | 0.037 | 2,336 | 0.025 | 0.032 | 0.048 |
| Projection, TE | r, against carry | -0.005 | 0.023 | 0.058 | 0.084 | 1,154 | 0.058 | 0.075 | 0.109 |
| Projection, TE | r, against share only | +0.000 | 0.023 | 0.058 | 0.084 | 1,154 | 0.058 | 0.075 | 0.109 |
| System fit | recall at 10, against transfer rating | +0.009 | 0.025 | 0.062 | 0.104 | 106 | 0.063 | 0.081 | 0.136 |
| System fit | recall at 10, against raw production | -0.003 | 0.022 | 0.055 | 0.092 | 106 | 0.055 | 0.072 | 0.120 |
| System fit | recall at 10, against profile only | +0.000 | 0.020 | 0.050 | 0.083 | 106 | 0.050 | 0.064 | 0.108 |
| Profile | r on movers, against raw | +0.004 | 0.008 | 0.021 | 0.037 | 215 | 0.021 | 0.027 | 0.048 |

**The fit gate cannot see a realistic improvement.** The champion's whole skill over a random board is 0.103 in recall at 10. Over four windows the gate needs a true edge of up to 0.062 over a baseline to pass four times in five; on one window, up to 0.104, about the size of everything the model knows. A search of 1,000 trials scored on these folds would find a null model that large. The metric counts only the 304 successes and throws away the other signees.

**Candidate primaries for the fit model**, each scored on the same four windows, the fit score against profile only. "Skill / SE" is the champion's distance from chance in standard errors (how much signal the metric can hold); the last column is the detectable edge as a share of that skill (lower is better):

| Metric | Rows | Skill over chance | Skill / SE | Edge over profile only (interval) | Detectable edge | Detectable / skill |
|---|---|---|---|---|---|---|
| recall at 10 (registered) | 304 | 0.103 | 5.2 | +0.000 (-0.033 to +0.030) | 0.051 | 49% |
| recall at 25 | 304 | 0.183 | 7.1 | -0.003 (-0.039 to +0.030) | 0.052 | 29% |
| mean rank share of successes (lower is better; sign flipped) | 304 | 0.206 | 14.4 | n/a | n/a | n/a |
| AUC, success among signees | 1,674 | 0.116 | 6.5 | -0.008 (-0.036 to +0.023) | 0.045 | 39% |
| AUC, won the role among signees | 1,674 | 0.116 | 7.9 | -0.013 (-0.035 to +0.011) | 0.034 | 29% |
| rank correlation with year-1 share among signees | 1,674 | 0.336 | 14.9 | +0.007 (-0.025 to +0.042) | 0.053 | 16% |

**What the signees did in year one, and which score ranks it.** Rank correlation among signees on a board, with the fit model's paired edge over each score:

| Score | With year-one share of the team's work | With year-one value over replacement | Fit's edge, share (interval) | Fit's edge, value over replacement (interval) | Detectable edge on share: four windows / one |
|---|---|---|---|---|---|
| Fit model | 0.336 | 0.099 |  |  |  |
| Raw production | 0.439 | 0.098 | -0.102 (-0.140 to -0.061) | +0.001 (-0.035 to +0.035) | 0.060 / 0.093 |
| Share of his old team's work | 0.444 | 0.085 | -0.108 (-0.147 to -0.065) | +0.014 (-0.025 to +0.050) | 0.060 / 0.094 |
| Profile only | 0.329 | 0.056 | +0.007 (-0.025 to +0.044) | +0.044 (+0.008 to +0.081) | 0.052 / 0.081 |
| Transfer rating | 0.252 | 0.004 | +0.084 (+0.038 to +0.136) | +0.095 (+0.047 to +0.142) | 0.072 / 0.112 |

**On this metric the fit model is not tied with raw production; it is behind it**, by 0.102: an edge of -0.102 (-0.140 to -0.061). Recall at 10 could not show that. Value over replacement is close to unpredictable from any of these scores, which says the efficiency half of the success label is mostly noise at one season's sample, and the role half is where a model can be right or wrong.

**Proposal G-FIT (an amendment for Matt to approve; the registered gate is not changed by this PR).** Gate the fit model on the rank correlation of its score, at the program that signed him, with his year-one share of that team's work, over every signee on a board: a paired edge over each registered baseline and over his old share, each 90% interval above zero, as strict as today. Recall at 10, recall at 25 and within-program AUC stay in every report, since the top of a board is the product's question. One window of about 629 signees can detect an edge of about 0.093, smaller than the gap the champion has to close. What the metric gives up: it scores winning work, not winning work well, so the two-year success label stays as a reported secondary.

## 6 · Data inventory

### 6.1 What is held (`data/raw/cfb/`, private)

| Table | Seasons | Size | Coverage and gaps |
|---|---|---|---|
| plays, play_players | 2014-2026 | 158,315 plays in 2014, 291,073 in 2025 | Games between two non-FBS teams only from 2022 (563 that season): an FCS player's record before 2022 is his games against FBS teams. EPA missing on 24% of plays (kicks, penalties, timeouts). Passer, rusher and target matched to a roster id on 98.5% or more of rows; 2021-2024 incompletions mostly carry no receiver (CFB-RECV-FIX). No play text in the table (it is in the cache). |
| roster | 2014-2026 | 30,031 rows in 2025 | Weight on 61% of rows in 2014, 97% in 2025. The class-year field is filled and wrong (unusable, per `cfb/fit/data.py`); experience is derived. Home state yes; hometown and coordinates not kept. FCS rosters from 2022. |
| recruits | 2014-2027 | 4,120 in 2025 | High school only. Linked to a college id on 47% of rows in 2014, 79% in 2025. Rating, stars, national rank, position, height, weight, state. No position or state rank (derivable). No transfer-portal recruits. |
| portal | 2021-2027 | 4,499 entries in 2025 | No record before the 2021 window (2018-2020 transfers come from rosters). Linked to a roster id on 88% to 95%. Destination on 59% of entries in 2021, 84% in 2025. Entry date on every row; no commitment date; eligibility as text. |
| stats, usage, ppa, wepa | 2014-2026 | 14,721 players with stats in 2025 | Season totals in 10 categories including defensive ones; usage and PPA by down and by pass or rush. Season-end values only (no game or week detail), restated by the source. **No champion reads any of the four.** |
| coaches | 2014-2026 | 1,840 rows | Head coaches for every FBS team-season; hire date on 99%. |
| coordinators | 2016-2025 | 1,310 rows | Offense only, from Wikipedia: a coordinator named for 78% of FBS team-seasons. Current revisions, not in the point-in-time loader, no defensive coordinators, nothing for 2026 yet. |
| teams, sp, rankings, lines | 2014-2026 |  | FBS teams only in `teams` (an FCS program has no conference row). SP+ is the end-of-season value. Lines are a scoring benchmark, never a feature. |
| announced | 2027 | 22 rows | the coming window only, from Nov 30 2026 (PORTAL-ANNOUNCED); statuses recorded when first seen. |

Call log: 571 football calls from this laptop in November; 3,982 of 5,000 left in the shared pool on 2026-11-30. The pool resets each month.

### 6.2 CFBD endpoints not pulled

Read from the API's own description (version 5.34.1). **No call was made.** Call counts are estimates for 2014-2026 and need a probe: the description does not say where a response is capped.

| Endpoint | Status | Cost | Calls (est.) | What it holds | What it would add |
|---|---|---|---|---|---|
| `/passing/players/season` | proposed | season | 13 | attempts, air yards and average depth of target, yards after catch, completion probability and CPOE, throw locations (short/deep x left/middle/right), each with a count of the attempts it is available for | Depth of target, yards after catch and completion over expected for quarterbacks. The profile's features file says these do not exist on free data; they now do. Coverage by season is unknown until probed (the "available" counts say it is partial). |
| `/rushing/players/season` | proposed | season | 13 | line yards, second-level yards, open-field yards, stuff rate, power success, explosiveness, run directions, attributed and unattributed attempts | The split of a back's yards between his line (line yards) and himself (second level, open field), the nearest thing free data has to yards after contact, and the first input for line quality. |
| `/passing/plays` | proposed | week (if a week fits in one response; the cap is not documented) | 220 or more | per attempt, the passer and the target by id, outcome, air yards, depth, direction, yards after catch, completion probability, CPOE, throwaways and spikes | Receiver-level depth of target, yards after catch and catchable-target rates; a target id on incompletions, which our own play-text parse lacks for 2021-2024 (CFB-RECV-FIX); splits of all of these by down, field zone and score. The largest single addition for receivers and tight ends, where both the projection and the profile are weakest. |
| `/rushing/plays` | proposed | week (cap not documented) | 220 or more | per carry, the rusher by id, direction, rusher yards against team yards, sacks, kneels and team rushes flagged | Run direction and cleaner carry attribution; sacks and kneels separated from runs at the source. |
| `/games/players` | proposed | week | 220 | the player box score of every game, every category (passing, rushing, receiving, defensive, fumbles, interceptions, kicking, punting, returns) | Games played and game-by-game lines for every position, including defense (tackles, sacks, pass breakups, interceptions) and players our play-text parse never names. The base for games missed, starts, role changes inside a season, and any defensive model. |
| `/draft/picks` | proposed | season | 13 | college athlete id, overall pick, round, position, height, weight, pre-draft ranking and grade | An outcome that is not our own measure (draft position), a reason a player left (declared, not transferred), and for PROJ-STAY the early-entry base rates. Linked by college athlete id. |
| `/player/returning` | proposed | season | 13 | each team's returning share of PPA and usage, total and for passing, receiving and rushing | The source's returning-production number as a feature and as a check on our own opening. As published it is likely the current value for past seasons; our own computation as of May 1 stays the input of record. |
| `/talent` | proposed | season | 13 | 247Sports team talent composite | Roster talent around the player and at the destination, by season. Published in the autumn, so a season's value is a feature for the next season's decisions, not its own. |
| `/recruiting/groups` | proposed | one call a year range | 13 | recruiting rating by team and position group (average, total, commits, stars) | Competition at the position from incoming classes without rebuilding it from the player file. |
| `/stats/season/advanced` | proposed | season | 13 | team offense and defense by season, line yards, stuff rate, havoc, success by down type, explosiveness, field position | Line quality and defensive quality by unit at the origin and the destination; the defense his own offense practiced against. |
| `/coaches/seasons` | proposed | season | 13 | coach and season with results, ratings, recruiting and the draft picks after the season | Head-coach histories in one table (we hold names and games only). |
| `/coaches/tenures` | proposed | once | 1 | hire date, effective start and end, interim flag | Exact tenure dates and interims, which the point-in-time rule for a coaching change needs. |
| `/conferences/changes` | proposed | season | 13 | each team's conference and classification change, with the effective year | Level changes of programs themselves (FCS to FBS moves, realignment) without inferring them from the teams table. |
| `/ratings/srs/expanded` | proposed | season | 13 | simple rating system values including FCS teams | A strength number for FCS programs on the same scale as FBS, which the level-change features need and our power rating does not cover. |
| `/stats/player/success` | later | season | 13 | passing and rushing plays, successes, success rate by player | Nothing new: the profile computes success rate from plays. A cross-check only. |
| `/ppa/players/games` | later | week | 220 | average PPA by player and game | Game-level values we already build from plays; the source's own number as a cross-check. |
| `/player/search` | later | one call a name | not a bulk source | up to 100 name matches with team, position, height, weight, hometown | Fixing single unlinked portal or announced players by hand. |
| `/recruiting/teams` | later | season | 13 | team class rank and points | Little beyond the position-group table. |
| `/stats/game/advanced` | later | season (one call a season returns every game, if uncapped) or week | 13 to 220 | the same team statistics by game | Point-in-time team context inside a season. We can build most of it from plays. |
| `/stats/game/havoc` | later | season or week | 13 to 220 | havoc created and allowed by game | Pressure and disruption proxies for lines and defenses. |
| `/ratings/core` | later | season (weekly values exist) | 13 to 220 | the source's opponent-relative efficiency rating, with the week it runs through | A second opinion on team strength by unit. Our own power rating already supplies it point in time. |
| `/ratings/fpi` | later | season | 13 | FPI and its efficiencies | Another team-strength rating. End-of-season values only. |
| `/ratings/elo` | later | season (or week) | 13 to 220 | Elo by team, optionally by week | Already in the games table game by game. |
| `/drives` | later | week | 220 | drive start, end, result, plays, yards | Pace and drive-level context. Derivable from plays. |
| `/plays/stats` | no | game (2,000 records a call) | 11700 or more | one record per player and play statistic (tackles, sacks, pass breakups, targets, completions) | Play-level defensive credit. Not affordable for history: more than two months of the quota. A single season of FBS games is about 900 calls, which is possible in a quiet month if the box scores show it is worth it. |
| `/player/season/overview` | no | one call a player and season | far beyond the quota | games, box score, usage and PPA for one player | Nothing the season tables do not hold. |
| `/game/box/advanced` | no | game | 11700 | advanced box score for one game, with player usage and PPA | Game-level player usage. Too many calls; we build it from plays. |
| `/games/weather` | no | week | 220 | game weather | Needs a higher Patreon tier. A paid change: Matt's decision, not proposed. |
| `/games/{gameId}/preview/adjusted` | no | game | 11700 | adjusted pregame player metrics | Needs a higher tier, and a game at a time. |
| `/lines` | no | pulled | 0 | betting lines | Pulled as a scoring benchmark only; never a feature (the standing rule). |

The 14 proposed endpoints come to about 131 calls for the 11 season-level ones, plus roughly 221 for each of the 3 week-level ones (`/passing/plays`, `/rushing/plays`, `/games/players`): about 794 in all if a week fits one response. That fits inside one month's quota of 5,000 beside basketball's daily pull.

**Not in the API at all:**

- snaps and participation (who was on the field): no endpoint. Usage stays a share of team plays.
- substitutions and depth charts: no endpoint.
- injuries: no endpoint. Games missed from the box scores is the only proxy.
- routes run, pressures, time to throw, drops, missed tackles: charting data, paid only.
- eligibility remaining and redshirts: the roster's class field is unusable; the portal's eligibility field exists for entrants only.
- coordinators: not in the API (ours come from Wikipedia infoboxes).
- NIL and scholarship counts: no source.

## 7 · What the findings change

*From here on the text is the plan, written by hand. Its numbers are dates and budget estimates, not results; every result
it leans on is in the tables above.*

**Where features go first, in the order the misses say:**

1. **Who is still there.** The projection's worst season is the one where its stay rate was wrong (§4.1, "why 2025 is
   different"), and the vault season is played under the same eligibility rules. Seasons of competition used, the
   redshirt rule, the 2020 exemption and the portal's eligibility field come first, with PROJ-STAY and PROJ-WITHDRAWN.
2. **Who gets the role.** Most of the projection's squared error is producers projected too low, and its intervals
   for established players are too narrow (§4.1, "who plays" and "by last season's role"); in the fit model seven
   failures in ten among its favourites never won the role, and a player's share of his old team's work ranks the
   signees better than the model does (§4.2, §5). Opportunity at the destination (the depth chart he joins, who else
   arrived, how much the staff plays transfers) and his own role history come before anything about efficiency. This
   is FIT-OPPORTUNITY and PROJ-HURDLE, un-parked.
3. **Transfers as their own problem.** The projection ranks transfers worse than their own last season does (§4.1,
   "transfers alone"). Its share model is trained mostly on returners, and its transfer terms are a handful. A model
   for transfers alone, or the champion's residual fitted on transfers, is the first search arm.
4. **Players with little or no production last season.** They are a third of the fit model's successes and no ranker
   in the test finds them (§4.2, "previous production" and "role before the move"). What separates them has to come
   from before last season: recruiting rating and rank, earlier seasons, games missed, the depth chart he sat behind.
   The projection shows the same players as its "none" and "under 5%" role rows, where it projects too high on
   average and ranks poorly.
5. **Level changes.** Opponent adjustment helps the profile for movers who stay at a level and hurts for movers who
   change it (§4.3). In the projection, quarterbacks moving down are projected well above what they produce and
   receivers moving up are close to unranked (§4.1, "transfers by level change"). One linear level term is not enough:
   per-stat translation with an FCS strength rating (FIT-TRANSLATE). The profile's test should also include FCS games,
   which it leaves out today, so an FCS-to-FBS move is barely in its gate at all.
6. **Coverage.** A projection cannot be right about yards recorded by players it never listed (§4.1, "outside the
   projection"), and the listed set has two holes found in §3: signees without an id, and entrants who went back.
7. **Team context, then system fit.** Tight ends and receivers are where both models are weakest, and where the data
   has the most to add (target depth, yards after catch and a target on every incompletion all exist in endpoints we do
   not pull: §6.2). Type-by-system terms come last: the audit found no evidence they add anything, so they have to earn
   their place inside the search like any other group. Coaching changes barely move the projection's error (§4.1), so
   coach features are a small group, not a first one.

**Gates.** Nothing registered changes in this PR. Three proposals for Matt:

- **G-FIT (an amendment to the fit card's primary metric).** As set out at the end of §5: gate on the rank correlation
  of the score with a signee's year-one share of the team's work, as a paired edge over each registered baseline and
  over his old share, with recall at 10, recall at 25, within-program AUC and the two-year success label reported
  beside it. If Matt prefers to keep recall at 10 as the gate, the honest label for the fit search is "cannot be
  confirmed on one vault season", and the candidates are still registered.
- **G-CAND (how a candidate is judged).** A candidate's block names the champion as one more baseline. It passes when it
  clears the model's registered baselines as the champion had to, and its paired edge over the champion has a 90%
  interval above zero. A candidate that ties the champion is a tie, whatever its development score.
- **G-PROFILE (a secondary, not the gate).** Report the profile's mover test with FCS games included from 2022.

**The vault is one opening with many readers.** Up to two candidates for each of three models, the champions, and the
three Phase 2 hypotheses are all scored at once. Each is judged on its own interval; the report states how many
comparisons were made and how many would pass by chance.

## 8 · How the search is kept honest

- **The research loader.** One subclass of the point-in-time loader, used by every research module: it refuses any
  `as_of` after August 1, 2026. Event rows are served by availability date, so no 2026 game can come back; a test asserts
  the refusal. The development workflow also deletes `plays_2026`, `play_players_2026` and the 2026 season tables from
  the runner before any trial runs.
- **The procedure is the candidate.** For a scored season t: draw trials from the fixed space; fit each on seasons
  before t with a validation block held out; rank on the block; refit the best few on every season before t and average
  them. Selection for season t never sees season t, so the walk-forward score of 2021-2025 is the score of the whole
  procedure however many trials run. The vault prediction is the same procedure at t = 2026.
- **One deviation from the brief to decide.** The brief's inner step is a single validation block. The fit model's early
  windows train on two cohorts (a few hundred transfers), too few to hold a block out of. Proposal: inner validation is
  leave-one-season-out over the seasons before t for the fit model, and the last two seasons before t for the projection
  and the profile. Either way nothing from season t is used.
- **Trials.** Trial i's configuration is a pure function of the search's seed and i, written to the trial record with
  its scores per inner and outer fold. More trials can be added later without changing earlier ones.
- **Tests that run with every search:** an invariance test (change every outcome after a fold's cut-off; every trial
  score for that fold must be identical); a feature-store test of the same kind (change any data after a decision date;
  every feature unchanged); a label-permutation run of the **entire** procedure, several replicates, which gives the
  score the procedure reaches on noise and is the number every report quotes beside the real one.
- **Seed stability** as a condition of candidacy, as for the pitch models: a candidate's predictions are refit over
  seeds, and one whose rank order moves by more than its edge is bagged or dropped.
- **Simple first.** Every family is compared against a strong simple model on the same features (ridge or logistic with
  a handful of inputs). A complex model that wins by less than its seed noise is recorded as a tie.
- **The cost of looking, in every report:** trials run, the analytic "best of K nulls" from §5's standard errors, and
  the permutation run's score.

## 9 · The phased plan and its compute

Runner facts to confirm on the first run: a standard runner has 4 cores and 16 GB, a job may run 6 hours, 20 jobs run
at once, and minutes are free for a public repository. So one matrix batch is up to 120 runner-hours in 6 hours of
waiting.

| Row | What | Runner-hours (est.) | Target |
|---|---|---|---|
| CFBM-0 | This audit and plan | 0 (laptop) | Dec 4 |
| CFBM-D1 | Probe the proposed endpoints: coverage by season, response caps. About 40 calls. **Needs Matt's go-ahead** | 0 | Dec 4 |
| CFBM-D2 | Pull what the probe supports, with contracts, checks and snapshots: the season-level tables first (about 130 calls), then player box scores and pass and rush plays if a week fits a call (about 660). **Needs Matt's go-ahead on the total** | 2 | Dec 11 |
| CFBM-1a | Research loader with the vault seal; feature store skeleton and its invariance test; group "own record" (three seasons, trend, best, career, volatility, splits, role by game) | 15 | Dec 11 |
| CFBM-1b | Groups "who he is" (size, recruiting, experience, transfer history, announced) and the source's own tables (stats, usage, PPA, WEPA) | 5 | Dec 13 |
| CFBM-1c | Group "context": quarterback, line, competing teammates, coaches and system, schedule by unit (PROFILE-CONTEXT, FIT-CONTEXT) | 10 | Dec 18 |
| CFBM-1d | Group "destination": opening, depth chart, arrivals, record with transfers, level change in every form (FIT-OPPORTUNITY, FIT-TRANSLATE) | 10 | Dec 20 |
| CFBM-2a | Search harness: trial space, nested procedure, records, invariance and permutation tests | 20 | Dec 18 |
| CFBM-2b | `dev-cfb.yml` as a matrix; trial records in the private bucket | 5 | Dec 18 |
| CFBM-3a | Profile candidates (own-history prior, context, translation), ablations, stability | 60 | Dec 28 |
| CFBM-3b | Projection search, ablations, stability, calibration and intervals | 110 | Jan 5 |
| CFBM-3c | Fit search (classification, ranking, and the projection's output as an input), ablations, stability | 110 | Jan 10 |
| CFBM-4 | Board: ranking objectives, fit with availability, projected production | 40 | Jan 12 |
| CFBM-V | Candidates chosen with Matt, registered, vault predictions hashed and stored | 10 | **Jan 15** |
| VAULT-1 | Opens once, after the final | 5 | Jan 26 or later |
| CFBM-1e | Similar-player features and learned embeddings | 40 | After the vault |

About 440 runner-hours before the freeze, four or five matrix batches. Per model the split is roughly: the search itself
(1,500 trials at about a minute and a half of runner time each), the permutation replicates of the whole procedure, and
seed stability; each about a third.

**What ten times the budget would buy.** Not ten times the trials: §5 shows the noise in a selection grows with the
number of trials while the true differences stay where they are, so past a couple of thousand trials a search mostly
finds luck. It would buy more permutation replicates (a real null distribution for the procedure instead of a handful
of draws), a bootstrap of the entire procedure (intervals that include the selection step), bags of 50 instead of 10,
and the same search rerun under three seeds to see whether it lands on the same answer. All four make the report more
trustworthy; none is likely to move a headline number.

**Where trial records live.** In the private bucket under `research/cfb/<search>/`, one object per batch, never
overwritten (the pattern the pitch-model artifacts use; the bucket's free tier is far above what these need). A batch
lists the trial numbers it holds, so a run resumes by skipping them. The aggregate table of trials, with no player in
it, is committed with each phase's PR and printed in the job log; nothing player-level leaves a job.

**What will be ready by the freeze, and what will not.** Ready: up to two candidates each for the projection and the
fit model on features from data we hold plus the season-level endpoints, and one or two profile candidates. At risk:
anything that depends on play-level pulls (receiver depth, yards after catch) if the probe shows they cost more than a
month's quota, and the board's ranking objectives if the fit search runs late. Waiting for the 2027 season in any
case: embeddings and similar-player features, defensive players, the new targets below, and the 2026 window's two-year
label.

**What this displaces.** CFB-PLAYER-PAGES is next in the November 30 grooming, aimed at mid-December, and the
mid-December retrain is held for the same weeks. The freeze date is fixed by the calendar and the pages' date is not,
but the pages are the product item. Runner batches take hours, so the pages can be built while searches run from about
December 18. That puts the pages at the end of December, not the middle. Matt's call.

## 10 · Beyond the brief: rows proposed

**Fixes found by this audit (small, each its own row):**

| Row | What | Size |
|---|---|---|
| PROJ-FRESHMAN-ID | The projected roster drops every signee without a college id, and holds the class back until February 15: the 2027 board's rooms have no signing class. Key a signee by his recruiting id until he has one, and release a class at the December signing period | S |
| PROJ-WITHDRAWN | Entrants who return to their school are projected nowhere. A chance of return in place of a hard exit | S-M |
| FIT-CARD-TEXT | The fit card's `experimental` text quotes an older run than the registered report | S |
| BOARD-OWN-TEAM | Best landing spots can include a player's own team (found in PORTAL-ANNOUNCED) | S |

**New targets** (each a model with its own card and backtest; data cost in calls):

| Row | What | Data | Size |
|---|---|---|---|
| CFBM-T1 | NFL draft position and whether drafted, as an outcome that is not our own measure, and as a second label for the profile | `/draft/picks`, 13 calls | M |
| CFBM-T2 | Will he enter the portal? A chance per player by December 1 (role lost, coach change, depth chart, class behind him). Feeds the board weeks before the window, which is where the product's value is | Held | M |
| CFBM-T3 | Where will an entrant land (CFB-SELECT, already a row): makes "best landing spots" a forecast that can be scored, and gives the board an attainability term for programs that cannot sign the top of a list | Held | M-L |
| CFBM-T4 | Still on the roster in a year; playing time as a survival problem | Player box scores for games played | M |
| CFBM-T5 | All-conference honours as an outcome | No endpoint; a hand-built or scraped table. Terms to check first | S-M |

**Positions not covered:**

| Row | What | What free data supports |
|---|---|---|
| PLAYER-ADJ-DEF (exists) | Defensive profiles | Season and game box scores give tackles, sacks, tackles for loss, pass breakups, interceptions. They do not give snaps, so every rate is per game or per team play, and coverage quality (targets allowed) does not exist. Havoc plays are creditable; "did his job" is not |
| CFBM-OL | Offensive line as a unit | Line yards, stuff rate, sack rate and power success by team, adjusted for the backs and the quarterback. Individual credit is not supportable: no free source says who played which snap, let alone who blocked whom. Starts by lineman would need a paid or scraped source |

**Team-level value:**

| Row | What | Size |
|---|---|---|
| CFBM-TEAM | Does the projection add up? Projected yards summed by team against team results, and what a transfer class added to a team's power rating the next season | M |

**Paid data.** No price is quoted here because none is public: college charting and participation data (snaps, routes,
pressures, drops, alignment) is sold by quote. It would unlock true usage (shares of snaps and routes instead of team
plays), pass-blocking and coverage, and individual line play, which are the limits named throughout this report.
Stopping here: whether to ask for quotes is Matt's decision.

**Tools the models would make possible (rows only; no pages in this program):**

| Row | What |
|---|---|
| ROSTER-NEEDS | Per program: projected production by position against last season's, the holes, and the entrants who fill them |
| CLASS-GRADE | A transfer class graded by projected production added over what left, with its interval, scored a year later on the ledger |
| COMPS-CONTEXT | Player comparison that matches on context (level, system, role) as well as production |
| PORTAL-WATCH | From CFBM-T2: players likely to enter, by program, before the window |

## 11 · Decisions for Matt

1. **CFBD calls.** The probe (about 40 calls), then the pulls it supports (about 130 season-level, about 660 week-level
   if they fit). Neither exceeds the monthly quota; both are new pulls, so they wait for a yes.
2. **G-FIT.** Amend the fit model's primary metric as proposed, or keep recall at 10 and accept that one vault season
   cannot confirm a fit candidate.
3. **G-CAND and G-PROFILE** as written in §7.
4. **The inner validation step** in §8 (leave-one-season-out for the fit model in place of a single block).
5. **Order:** this program's feature store before CFB-PLAYER-PAGES, with the pages built during the search weeks, or the
   pages first.
6. **Paid data:** whether to ask vendors for quotes.
7. **The phased rows** in §9 and §10, before Phase 1 starts.
