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
