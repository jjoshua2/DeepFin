# 2026-12-20 · SB · Which fix of our Gumbel search wins games, at equal nodes and at equal GPU time?

**[Verdict on 2026-12-20](#verdict-on-2026-12-20).**
- **Strength.** FB (floor 2 with target batch 1) is the finalist, and SB2 found nothing better.
- **SB's registered decision: UNREAD, insufficient evidence.** The stage 3 replay `T380_256` is held (a hold placed at
  21:15) and has not been withdrawn. If it runs at its pin, the rule is applied then.
- **The next training line keeps floor 2 with a target batch,** as the stated departure by the owner's direction, whatever
  the rule later gives. VO uses a target batch of 64, while the bench measured 1; whether the two search alike in the
  collector was not measured.

The numbers, against the loop's search at 256 / 100 nodes, from the second readings:
- F: +59.3 / +96.9.
- FB: +96.2 / +214.8.
- FB against F: +35.2 / +160.2.
- GP's PUCT seat against the Gumbel seat with the floor, at 256 nodes: +127.0 [+83.7, +174.4], taking 4.2 times as long a
  move.

**Registration, before any game. Not launched.** A coordinator who did not write this record reviews it, merges it and
starts it. It trains nothing and changes no setting of any run.

## Why

In [GP's fair test](2026-12-18-uci-gumbel-vs-puct-play.md) our PUCT beat our Gumbel search by +365 Elo [+323, +418] at
256 nodes with one net (cell F256, 200 opening pairs, read on 2026-12-20). A diagnosis of the same day points at one
setting. The loop uses `c_scale` 1.0 **and** stretches the values of a node's children to the full range before it applies
that scale. Tiny, noisy value differences then overrule the policy. `q_spread_floor` 2.0 replaces the stretch by a fixed
scale.

**What supports this so far is offline**: Stockfish regret on 200 positions (0.026 a move for the loop's search, 0.014
with the floor, 0.017 for PUCT; ten variants were compared on the same positions), and a few dozen CPU games. An earlier
offline diagnosis of this kind did not predict match results. So games decide.

**Hypothesis.** With the floor at 2, the same net plays clearly better at 256 nodes, at 100 nodes, or at both.

## The two seats

Both seats play the net of GP's fair test (SHA256 `945fcaa6…`, the playing average of VK's line M at generation 375).

**Stock, the reference seat**, is the loop's search: topk 16, `c_scale` 1.0, `c_visit` 50, linear root, spread floor 1e-8,
virtual loss 1, in-tree twofold, target batch 0, Gumbel rule at the root and below it, no full-width root.

| Variant | What it changes against stock | Question |
|---|---|---|
| **F** | floor 2 | does the scale explanation hold in games? |
| **FB** | floor 2, target batch 1 (results return after every single visit to each remaining root move) | does fresher information add to it? |
| **FP** | floor 2, PUCT below the root (`c_puct` 1.75, first-play reduction 0.33, the PUCT seat's values) | is the interior rule at fault? |
| **C** | `c_scale` 0.1, stock floor | is a smaller scale enough, without the floor? |
| **F05, F2** | floor 2 with `c_scale` 0.5 and 2.0 | is the fixed scale near its best? |
| **F8** | floor 2, topk 8 | is a narrower root better? |
| **FW** | floor 2, every legal root move evaluated once first, budget cut by 29 | is a full look at the root worth its nodes? |

- **No root noise and the search's own choice in every seat** (temperature 0, as in GP). The script's default of 0.1 would
  draw from the improved policy, which is itself flatter under F, so it would handicap the variants. Variety comes
  from the openings.
- **The tree starts cold at every move**, as in the loop's collector and unlike GP, whose engines kept their trees.
- **FW's budget.** Round 0 is spent on top of the node budget, one evaluation a legal move. The match takes one budget for
  all moves, so FW gets 227 and 71 nodes: 29 is the mean number of legal moves in GP's F256 games. The evaluated rows a
  move are recorded for both seats, and FW is described by those, not by its setting.
- Threefold, six-man Syzygy in search and adjudication, 600 plies at most (then a draw), 256 games at a time, so a
  seat searches about 128 positions in one call. The collector has as many but batches them differently, see
  [below](#what-this-cannot-show).

## Cells, in playing order

| Stage | Cells | Opening pairs each | Expected minutes |
|---|---|---:|---:|
| 1 | F against stock at 256, then at 100 | 500 | 17, 6 |
| 1 | FB, then FP: each at 256, then at 100 | 300 | 13 and 5, 10 and 4 |
| 1 | F at 256 against stock at **512** | 300 | 15 |
| 1 | C, F05, F2, F8, FW: each at 256, then at 100 | 300 | 10, 4 |
| 2 | the best variant against F, at 256 and at 100 | 500 | 17, 6 |
| 3 | the chosen variant at 256 against stock at equal search time | 400 | 15 |
| 4 | GP's PUCT seat against the Gumbel seat with the floor, 256 nodes | 100 | 100 |

**GPU time: smoke 5 minutes, stage 1 about 2.3 hours, stage 2 0.4, stage 3 0.3, stage 4 1.7.** In the matches of 2026-12-17
this script played nets of this line at 0.98 seconds a game at 256 searches and 0.36 to 0.40 at 100, loading included. FB's
figure assumes 30% more for its extra network calls, stage 4's is F256's pace. Nothing is sized by the clock, and every
cell can be read alone if the run stops early.

- **Stage 2: one finalist.** It is the stage 1 variant with the highest mean of its scores at 256 and 100 nodes, F included,
  among those with both cells read. If that is F, stage 2 is empty. If F itself is UNREAD, stages 2 and 3 are not played.
  **The finalist's stage 1 result is flattered**, because it was picked for being high among eight. Stage 2 uses openings
  that no stage 1 game used.
- **Stage 3: equal time.** The chosen variant is the finalist if its mean score against F in stage 2 is above one half,
  else F. Stock gets the nodes at which it spends the same search seconds a move: the ratio of the two seats' seconds in
  the variant's own cell, read off stock's measured seconds at 100, 256 and 512 nodes. Within 5% the cell is not played,
  because equal nodes is then equal time. **Stock's three points come from cells played at different times**, so a change
  in the machine's load between them enters the curve, and with it the node count stock gets. For FW the seconds
  themselves are not comparable (below).
- **Stage 4 only if F reads BETTER at 256.** GP's harness, PUCT seat and reader, with `QSpreadFloor=2.0` added to the Gumbel
  seat and nothing else changed. It says how much of the +365 is left. That number came from other openings.
- **Openings** are rows of GP's `eval.jsonl` that its fair test did not use: 5 mod 8 at 256 nodes, 4 mod 8 at 100, 6 mod 8 in
  stage 2, 2 mod 8 in stage 3, 1 mod 8 in stage 4, 9 mod 80 for smokes. The variants of stage 1 share their openings.

## Reading, fixed before any game

**Deciding yardstick**, per cell, then for the run:

```sh
"$PY" "$O/sb_read.py" read "$O" F_256
"$PY" "$O/sb_read.py" decide "$O"
```

The unit is the opening pair. A cell reads the mean pair score ± 1.96 standard errors, mapped to Elo. **No variance for
differences between nets is added** (the scratch panel adds 50 Elo²): that term covers the scatter between two snapshots of
a line, and here both seats are one file. Expect about ±20 Elo at 500 pairs and ±26 at 300.

- **BETTER**: the lower bound is above 0. **WORSE**: the upper bound is below 0. **NOT RESOLVED**: neither.
- **UNREAD**: the cell is incomplete or failed a check; it has no estimate. The checks: both seats' recorded search
  settings are the ones asked for, one net file, complete pairs, distinct openings, no resumed game, no re-batched search,
  at most 1% of games at the ply limit, evaluated rows between half the nodes and 10% above them.

A variant **helps** if it reads BETTER at one node count and not WORSE at the other.

| Result | What follows |
|---|---|
| F helps, FB does not help or is UNREAD | VO's line H (doubled collection searches) is replaced by a line that collects with F |
| FB helps, F does not help or is UNREAD | H is replaced by a line that collects with F and a batch target. Stage 3 does not block this: VO compares its lines at equal elapsed time, so the extra network calls are charged there |
| Both help | the line with the batch target if FB is stage 3's chosen variant and stage 3 read it as not WORSE (or found equal nodes to be equal time already); else the line with F |
| Neither helps | VO goes ahead as registered |

**F reading BETTER at neither count refutes the floor alone as the fix for play, whatever FB reads.** If FB then helps, the
batch target is needed for the gain. SB has no cell with the batch target and the stock floor, so it cannot say whether the
floor is needed too. An UNREAD stage 3 cell does not count as "not WORSE".

VO's amendment fixes the size of the batch target. In this bench a target of 64 is practically the same search as 1 while a
group has more than 32 positions searching, because one visit to each remaining root move already gives 64 rows. Checked on
CPU at 100 nodes with the stock floor: with 128 positions (64 a group) no move differed, in 57 network calls against 89; with
64 positions (32 a group) 5 of 64 moves did.

Replacing line H needs its own amendment of [VO](2026-12-20-rl-scratch-vo-deeper-collection-second-look.md) and a review.
F is a collect setting today; FB needs about ten lines of collector code.

The other cells decide nothing here, and each has one use:

- **FP, C, F05, F2, F8, FW.** One of them can become the finalist. If it beats F in stage 2, it is put forward for its own
  record; it does not enter VO through this one. FP clearly above F would say the interior rule is the larger fault. C level
  with F would say that size matters and not the stretch. F05 or F2 above F says to tune the scale. FW not above F
  means a full look at the root does not pay for its nodes in play.
- **F at 256 against stock at 512.** BETTER: the fix is worth more than doubled searches, for half the nodes. WORSE: doubling
  buys more strength in play than the fix does.
- **Stage 3.** WORSE means the chosen variant's extra time is better spent on more nodes of the stock search.
- **Stage 4.** The score against +365 says whether PUCT self-play is still worth building.

## What this cannot show

- **Playing strength of a search is not the quality of its training targets.** Play uses one move; training uses the whole
  distribution, at 16 or 100 searches and with noise. Offline, F changed the 100-search target much less than it
  changed the move. F can win here clearly and still give VO's line no clear gain.
- **Equal nodes is not equal time.** Every reading gives evaluated rows, network calls and search seconds a move for both
  seats. The seconds are wall time of this process, tree work and tablebase probes included, at 256 games at a time; they are
  not the UCI engine's. FW cannot use the search's two-group pipeline, so its seconds are not comparable with the others.
- **Batching is neither GP's nor exactly the collector's.** What matters is how many leaves of one position are out when its
  results return: the more, the older the information each is chosen on. Measured on CPU with the real net, 128 midgame
  positions and stock settings, as a mean over leaves:

  | Shape | Leaves in flight a position | Network calls |
  |---|---:|---:|
  | this bench, stock, 100 nodes, 128 positions | 17 | 17 |
  | the collector, 32 positions at 100 nodes and 96 at 16 | 24, for those at 100 | 8 |
  | this bench, FB, 100 nodes, 128 positions | 6 | 99 |

  The bench splits its positions into two groups, each with its own batch, which goes out at 1,024 leaves. The collector always
  hands the search its tree, also with tree reuse off, and that switches the two groups off: its 128 positions share one
  batch, and three quarters of them are 16-search moves. **So stock gets fresher information here than in the loop, and SB may
  understate what a batch target adds in the collector.**
- **No Elo figure here can be subtracted from the +365.** GP's engines searched one position at a time and waited for a whole
  halving round, about 64 leaves at 256 nodes. So stock may be a better search here than GP's Gumbel seat was, and FB
  changes less than it did offline. Stage 4 is for that comparison.
- **F8 and FW differ from F in more than their names say.** F8 gets half the leaf buffer, so its results return sooner. FW runs
  without the two groups, and its results return after about 8 leaves in the later rounds.
- **Many cells.** If neither F nor FB had any effect, one of their four cells would still read BETTER up to about 10% of the time.
- One net, one set of openings, cold trees. The stock seat is the loop's search, not the tuned match settings.

## Code

The match is `scripts/arena_standard.py`, `matched_sims`. Two additions, both without effect on any other run:

- `--cand-interior-puct` / `--ref-interior-puct C_PUCT,FPU`: PUCT below the root for one seat. The script refused this before,
  because its constants could not be set. The choice is in the seat's recorded search.
- `search_cost_per_seat` in the result row: searched moves, search seconds, evaluator calls and live rows of each seat.

Every setting of both seats is passed explicitly. [`tests/test_gumbel_search_bench.py`](../../tests/test_gumbel_search_bench.py)
runs each variant's real arguments and checks the configuration that reaches the compiled search: the candidate's has the
change, the reference's does not.

**Seen with the real net** (CPU, 100 nodes, the first move from 24 of this run's openings, searched once by each seat). In
every run the stock seat chose the same 24 moves with the same 2,424 evaluated rows in 6 network calls. Stock
against stock differed on none. The candidate chose another move than stock on:

| F | FB | FP | C | F05 | F2 | F8 | FW |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 11 | 11 | 11 | 12 | 10 | 10 | 12 |

No two variants agreed on all 24. FB made as many evaluations in 28 calls. So each setting acts, and on one seat only. FW
evaluated 109 rows a move against 101: these positions have 37 legal moves on average, whole games 29.

## Commands

[Launcher](source/2026-12-20-gumbel-search-bench/sb.sh.txt),
[cells and reader](source/2026-12-20-gumbel-search-bench/sb_read.py.txt). W is a clean worktree at PIN, with its C extensions
built by PY. OPEN holds `eval.jsonl`, GPF is the directory of GP's fair test, TB is the production Syzygy pair and O a new
directory. Copy the launcher out of the worktree under a neutral name, then:

```sh
export W PIN PY OPEN TB NET O GPF
STAGE=setup bash "$LAUNCHER" && STAGE=smoke bash "$LAUNCHER" && STAGE=run bash "$LAUNCHER"
```

- **Smoke**: FB, FP and FW, two opening pairs each on openings no counted game uses. Together they carry every new setting. It
  passes when the recorded settings are the ones asked for and both seats' rows a move are sane.
- **Recovery.** `STAGE=run` may be started again at any time. A cell with a reading is skipped. A cell that was cut off is moved
  aside and played from its beginning; no cell is resumed. **A counted cell whose match failed by itself is played once more,
  whole**: its exit code was not 0, the gate's 8, the wall limit's 124 or that of a stop by a signal. After that the cell is
  UNREAD, as it is after any failed check. An UNREAD cell does not stop the others, and it is not played again unless its
  reading is moved away under a dated note here. **The run stops when F and FB are both UNREAD**, because then no
  line can qualify.
- **Exit codes**: 0 finished; 1 a smoke failed, F and FB are both UNREAD, no line qualifies while one of them is UNREAD, or the
  PUCT match is UNREAD; 2 refused; 8 the GPU gate refused for ten minutes, so start the stage again; 143 stopped by a signal
  with nothing left running.
- **The GPU gate is passed about 25 times.** Any other job that holds the GPU for ten minutes ends the stage with exit 8, so it is
  started under a wrapper that starts the stage again then, as GP's fair test was.

**Not shown by any test:** GPU memory and pace at 256 games at a time (earlier matches of this script used 128), and the two
additions on CUDA. The smoke shows the additions, the first cell the rest.

## Amendment, 2026-12-20: the reader's score check, and a second reading of every cell

**Written while the run is going on, after its first cells were read.** It changes nothing in the running launcher, in its
copy of the reader or in the run's directory until the run has ended.

**The fault.** The reader compares the mean pair score with the score in the match's result row, and it required the two
to agree within 1e-9. But the match stores that score rounded to five decimals. A mean pair score is k / (4 × pairs).
- **300 pairs:** the mean is k / 1200, which has at most five decimals only when k is a multiple of 3. So about two
  thirds of the 300-pair cells read UNREAD although their games are complete.
- **400 pairs (stage 3):** half of the cells read UNREAD.
- **500 pairs (F's cells and stage 2):** the mean has at most four decimals, so these cells cannot be affected.

FP_256 (0.526667 against 0.52667) and F_v512 (0.450833 against 0.45083) have already read UNREAD this way. An UNREAD cell
does not stop the others, so the run goes on, and the games and result rows of every cell are banked.

**The fix.** The tolerance becomes half a unit of the fifth decimal: |mean − score| ≤ 5e-6 + 1e-12. The second term only
absorbs floating-point error. A test checks every k at 300, 400 and 500 pairs, and that a mean 1e-5 or 7e-6 away is still
refused. No other check of the reader changes.

**What the run may have chosen wrongly:**
- **Stage 2's finalist** is picked among the variants with both stage 1 cells read. A variant with a cell wrongly
  UNREAD could not become the finalist.
- **Stage 3's equal-time nodes** use F_v512 for stock's time between 256 and 512 nodes. Without F_v512 they are
  extrapolated from 100 and 256 nodes. The stage 3 cell itself could also read UNREAD.
- **The decision** uses stages 2 and 3 only when F and FB both help. F's words cannot be affected, because its cells
  have 500 pairs. Both of FB's cells were read. Stage 4 depends on F_256 alone.

**A second reading, after the run has ended.** W is a worktree at a revision that has this amendment. The command uses
the standard library only and no GPU:

```sh
"$PY" "$W/docs/experiments/source/2026-12-20-gumbel-search-bench/sb_read.py.txt" reread "$O"
```

It refuses while the run's lock `$O.lock` is held, and holds the lock itself until it ends. It also refuses until the run
has written `$O/decision.json`. `STAGE=run` writes that file after the last cell of stages 1 to 3. The lock alone does not
show that the run has ended: it is also free after a gate refusal, after a crash and between stages. It reads every counted cell
again from its banked files (exit code, result row, game log, openings) with the corrected reader, each cell as it was
played. The readings go into a new folder `readings_reread/` beside `readings/`. The run's `readings/` and `plan.json`
stay as they are, and the command refuses if `readings_reread/` already exists. Then, from the new readings alone:

- **The finalist** comes from stage 2's rule: the highest mean score over 256 and 100 nodes among the variants with both
  cells read, F included.
- **The chosen variant and the equal-time nodes** are derived only if that finalist is the run's own, or F, because
  only then were the stage 2 cells played against it. The chosen variant comes from the stage 2 cells as read again.
  The equal-time nodes come from stage 3's rule, using F_100, F_256, F_v512 and the chosen variant's own cell as read again.
- **Outputs:** the plan goes into `readings_reread/plan.json` and the rule's result into `readings_reread/decision.json`.
  The command prints the verdicts that changed, both plans and the stages to play again.

A stage 3 cell now counts only if it was played for the plan's chosen variant at the plan's equal-time nodes. In the run
this held by construction, and after a second reading it may not.

**If the second reading differs from what the run chose:**

| Difference | What is played again |
|---|---|
| The finalist, and it is not F | stage 2 against the new finalist, then stage 3 as its plan then gives |
| The chosen variant or the equal-time nodes, with the same finalist or with F as the new one (F has no stage 2) | stage 3, at the new equal-time nodes, unless those are 256 or none |
| Equal-time nodes that are now 256 or none | nothing: equal nodes is equal time, or there is no stage 3 cell, as in the run |

**Each replay is registered in a further dated amendment before any replay game.** That amendment fixes its cells and
openings, which come from the stage's own book. The cells the run played stay banked and are reported, but they decide
nothing. While a replay is outstanding, the corrected decision stands unless F and FB both help; in that case the decision
waits for the replay, and `readings_reread/decision.json` says that it is pending instead of naming a line.

**From then on, the second readings replace the run's readings everywhere in this record:** the decision, the finalist's
report and the table of cells. The run's readings are kept beside them.

## Amendment, 2026-12-20: the value of unvisited moves inside the tree

**Registered before any game of these cells. Not launched.** It adds two cells, with a directory of their own, and changes
nothing in the run above. It runs only after the run above has ended, its PUCT match included.

**Changed twice before any game of these cells.** The first version, at 15:27, had four cells of 300 pairs: the option on
against off with the floor, and the same on the stock scale. Then the run above read F as BETTER at both node counts, so the
stock-scale cells could no longer change any decision; their time went to the two floor cells, at 500 pairs each. **Then FB was
read**: BETTER by +96.2 [+70.2, +123.3] at 256 nodes and +214.8 [+185.5, +247.2] at 100, far above F. The next training line would collect
with the floor and a batch target, subject to stage 3 of the run above and to the training run's own decision ([VO's
amendment](2026-12-20-rl-scratch-vo-deeper-collection-second-look.md#amendment-of-2026-12-20-line-f-in-place-of-h)). So the base
was moved to FB, where the option would be used: both seats now have the batch target.

**Question.** Does [`interior_raw_value`](https://github.com/jjoshua2/DeepFin/pull/2061) win games? Below the root, the search
fills in a value for the moves it has not visited. `mctx` and the paper start from the network's own value of the node. We
start from the running mean, which already holds the visited moves, so they count twice. The option uses the network's value.
**Hypothesis:** with the floor at 2 and a target batch of 1, the same net plays clearly better with the option, at 256 or at
100 nodes.

| Cell, in playing order | Candidate | Reference | Opening pairs | Expected minutes |
|---|---|---|---:|---:|
| `FBI_256` | floor 2, target batch 1, option on | floor 2, target batch 1 (the seat FB) | 500 | 21 |
| `FBI_100` | the same | the same | 500 | 8 |

**GPU time: about 30 minutes**, 29 for the cells and less than one for the smoke. The run above played FB's cells, 300 pairs
each, in 641.9 and 238.5 seconds, loading included. Scaled to 500 pairs that is 18 and 7 minutes. But there only one seat had the
batch target. The FB seat searched for 0.0128 and 0.0051 seconds a move, the stock seat for 0.0089 and 0.0036, and search
was nearly all of the time. Here both seats search at FB's rate, which gives 21 and 8 minutes.

In each cell the option is the only difference between the seats. The net, the openings, the reader and its checks are the
ones above. The openings are all 500 pairs of the books `a256` and `a100`: the 300 of FB's cells first, then 200 more. The
deciding yardstick, once per cell:

```sh
"$PY" "$O/sb_read.py" read "$O" FBI_256
```

**Rule.** The option helps if it reads BETTER at one node count and not WORSE at the other.

| Result | What follows |
|---|---|
| It helps | it is put forward as a collect setting together with the floor and the batch target, in a record of its own. The collector cannot set it yet |
| It does not help, or a cell is UNREAD | it stays off |

**What to expect.** On 80 positions with this net, searched on CPU one root and one leaf at a time, the option with the
floor changed the chosen move on 8 at 100 nodes and on 13 at 256. On the stock scale it changed 23 and 25, so with the floor it
has less to act on. Results that return after every leaf are nearer to FB than to F, but that was not FB's batching. A cell of
500 pairs resolves about ±19 Elo, and a smaller effect will read NOT RESOLVED. That would not show that the option does
nothing. If it has no effect at all, one of the two cells still reads BETTER about 5% of the time. Both seats get equal nodes. The option made the tree work about 5% slower at 256 nodes on CPU; the reading gives both seats' seconds.

**A record without the option.** Builds from before the option write no `interior_raw_value`. The reader takes that as the
option off, so the cells of the run above still read as they were banked, and an interior cell played on such a build is
refused, because its candidate did not have the option on.

**Commands.** PIN is a commit that has the option and this amendment, with the extensions rebuilt. O is a new directory, not the
one of the run above, and SB_O is the directory of the run above. The other variables are the same.

```sh
export SB_O
STAGE=setup bash "$LAUNCHER" && STAGE=interior bash "$LAUNCHER"
```

`STAGE=interior` refuses while the run above has no `decision.json`, and while it holds its lock, `$SB_O.lock`: its launcher or
a match it left behind. A free lock alone would not do, because the launcher also lets go of it when it exits with 8 or crashes.
The decision is written before the PUCT match, so during that match the lock is the only guard. Otherwise the stage takes that
lock and holds it until it ends, so the run above cannot start again meanwhile. It plays one smoke of two pairs (the floor, the
batch target and the option against stock), then the two cells. Recovery is as above: start it again at any time, and a cell
with a reading is skipped. It exits with 0 when both cells are read, and with 1 when the smoke failed or a cell is UNREAD. The codes 2,
8 and 143 mean what they mean above. It passes the GPU gate three times.

## Amendment, 2026-12-20: SB2, one more round against FB

**Registered before any game of its cells. Not launched.** It runs in the interior amendment's stage, `STAGE=interior`, after
run SB has ended, its PUCT match included. It changes nothing in run SB or its directory. SB read FB as BETTER than the loop's
search by +96.2 [+70.2, +123.3] at 256 nodes and +214.8 [+185.5, +247.2] at 100, and its stage 2 picked FB as the finalist.
The next training line is to collect with a search from this round, so this round asks **whether anything beats FB**.

**Cells.** Every cell plays its variant against FB, with both seats at target batch 1 and at equal nodes.

| Cell, in playing order | Candidate: FB plus | Opening pairs | Book | Expected minutes |
|---|---|---:|---|---:|
| `FBI_100` | `interior_raw_value` (the interior amendment's cell, as registered) | 500 | `a100` | 8 |
| `F8B_100` | topk 8 | 400 | `b2` | 6.5 |
| `FPB_100` | PUCT below the root, FP's constants (`c_puct` 1.75, first-play reduction 0.33) | 400 | `b2` | 6 |
| `FBI_256` | `interior_raw_value` | 500 | `a256` | 21.5 |
| `F8B_256` | topk 8 | 400 | `b2` | 18 |
| `FPB_256` | PUCT below the root | 400 | `b2` | 17 |

The 100-node cells come first, because 100 nodes is the collector's full-search budget. Three smokes of two pairs each come
before the cells: FBI, F8B and FPB, each against stock, so that every new setting acts once before any counted game. FPB
is the first search with PUCT below the root and a batch target together.

**GPU time: about 80 minutes**, loading included: 77 for the cells and 3 for the smokes.
- The pace comes from SB's own FB cells. The FB seat searched 0.0128 seconds a move at 256 nodes and 0.0051 at 100, in games
  of 97 and 88 plies on average; H_256 and H_100 agree. Each match took 12 to 20 seconds more than its two seats' search.
- FBI is FB with about 5% more tree work. PUCT below the root cost FP 2% more search time than stock in SB.
- **F8B is an extrapolation.** With a batch target, each visit to the remaining root moves is one network call, and topk 8 has
  about 20% more such steps than topk 16. So F8B's seat is taken at 1.15 times FB's. At twice FB's, the round takes about 90
  minutes.

**Openings.** `b2` holds 400 lines of GP's `eval.jsonl` that no game of SB, of GP's first match or of GPF was played from.
Every residue mod 8 is used by some cell, so the book is put together from what is left, 565 lines:
- **265 rows 0 mod 8.** GP's first match listed all 500 rows 0 mod 8 for its 256-node cells and played them in order. Its S256
  cell was stopped after the first 235 openings (rows 0 to 1872), so the rows from 1880 on were never played.
- **300 lines of `book_puct`.** That book is SB's, in digest order, and P_256 plays only its first 100.

The book is the first 400 of these 565 by digest: 201 rows 0 mod 8 and 199 of `book_puct`. The 565 were compared with every
game log and every cell's openings under SB's, GP's and GPF's directories, and none was played. They appear only in the lists
`openings_256.txt` of GP's first match and SB's `book_puct.txt`.
- **The setup checks this again.** It checks the book against the games of GP's first match (`GP1`, its directory) and of
  GPF; `STAGE=interior` also checks it against run SB's games once SB has ended. A game whose opening cannot be told refuses too.
- **The record first named the rows 0 mod 8 themselves.** The review of #2069 found that GP's stopped S256 cell had played 189
  of their first 400. That was corrected before any game.

F8B and FPB play the book at both node counts, so each variant's two cells share their openings and their results are not
independent. FBI keeps its registered books.

**Reading.** Each cell is read by SB's reader, with the corrected score check. The stage refuses a copy of the reader without
it. Each reading reports both seats' evaluated rows, network calls and search seconds a move, as now. **There is no
equal-time cell in this round**: the owner wants the best search found first and its CPU cost optimised after.

**Rule, fixed now.**
- **A variant beats FB** if it reads BETTER at one node count and not WORSE at the other.
- **If more than one does**, the winner is the one with the highest mean score over both counts. **Its result is flattered**,
  because it was picked for being highest among up to three.
- **An UNREAD variant cannot win, and it does not block another.**
- **The winner becomes the next training line's search if VO's table can express it, else FB does.**
- Today VO's table holds only the floor and the batch target (`F_FLOOR`, `F_BATCH`). F8B also needs `gumbel_topk` in that table,
  a setting the collector already takes. FPB and FBI also need collector code first: the collector cannot set PUCT below the
  root or `interior_raw_value`. So a winner enters the line only through an amendment of VO with its own review. Until then the
  line's search is FB.
- SB2's seats use target batch 1, as SB's FB did. VO's line F uses 64, its own registered choice.
- The interior amendment's own consequence for FBI stands as registered.

The deciding command, after the six cells:

```sh
"$PY" "$O/sb_read.py" round2 "$O"
```

It prints each variant's words (BEATS FB, DOES NOT BEAT FB or UNREAD), the mean scores, the winner, whether it was picked among
several, and every cell's reading. The stage writes the same output to `$O/decision.json`.

**Commands.** These are the interior amendment's commands, which this round replaces in its stage:

```sh
export SB_O GP1
STAGE=setup bash "$LAUNCHER" && STAGE=interior bash "$LAUNCHER"
```

- PIN is a commit with this amendment, with the extensions rebuilt. O is a new directory, SB_O is run SB's directory and GP1
  is the directory of GP's first match. The other variables are as in run SB.
- The setup also writes `book_b2.txt` and checks it: its sha256, and that no game of GP's first match or of GPF was played from
  it.
- `STAGE=interior` refuses while SB's lock is held or SB has no `decision.json`. It takes SB's lock and its own, and holds
  both to the end.
- **Run SB's `reread` before this stage.** It takes seconds, and it refuses while this stage holds SB's lock.
- Recovery is as in run SB: start the stage again at any time. A cell with a reading is skipped, and a counted cell whose match
  failed by itself is played once more.
- Exit codes:
  - 0: the six cells were read.
  - 1: a smoke failed, a cell is UNREAD, or no variant beats FB while one is UNREAD.
  - 2, 8 and 143: as in run SB.
- The stage passes the GPU gate nine times.

## Amendment, 2026-12-20: SB's stage 3 replayed at 380 nodes

**Registered before any game of its cell. Not launched.** It is the replay that the amendment on the score check requires.
It runs in a new directory of its own, after SB2 has ended, and it writes nothing into SB's or SB2's directory.

**Why.** Run SB ended, and its second reading (`readings_reread/` in SB's directory) changed one choice:
- F_v512 now reads WORSE, −34.3 [−59.7, −9.2]. With it, stage 3's equal-time nodes are **380**, not the 364 that T_256
  was played at.
- The finalist and the chosen variant are FB, as in the run.
- F and FB both help. So under the replay table the decision waits for stage 3, at 380 nodes.

**The cell.**

| Cell | Candidate | Reference | Opening pairs | Book | Expected minutes |
|---|---|---|---:|---|---:|
| `T380_256` | FB at 256 nodes | stock at 380 nodes | 400, as T_256 | `t2` | 17 |

- **GPU time: about 17 minutes.** T_256 took 1,013 seconds at 364 nodes. Stock's half grows by about 4% at 380.
- **No smoke.** The cell has no setting that T_256 did not already have.

**Openings.** `t2` holds 400 lines that no game of SB, SB2, GP's first match or GPF was played from.
- **Where they come from:** GPF listed the rows 3 mod 8 and 7 mod 8 in digest order, and its cells F256 and F400 played the
  first 200 of each list. GPF has ended, so the 600 lines after those were never played.
- **The book** is the first 400 of the 600 by digest; its sha256 is `d55109e0…`.
- **Checked:** the 600 were compared with every game log and every cell's openings under the four directories, while SB2 was
  running, and none was played. They are not in `b2`.
- **Checked again by the stage:** it checks the book's sha256, then runs `fresh` against the games of all four directories.
- **Why the stage writes the book:** these lines appear in GPF's lists, which setup refuses in any book.
- **This departs from the registered replay rule, stated here before any game.** The amendment on the score check says a
  replay's openings "come from the stage's own book". Stage 3's book is `time`, and of its 495 lines T_256 played the first 400,
  so only 95 are unplayed. A 400-pair replay from `time` would replay T_256's own openings and pair the replay with a cell that
  now decides nothing. `t2` gives an independent measurement at the registered pair count instead.

**Rule: unchanged.**
- The decision is SB's registered rule on its second readings, with this cell in T_256's place.
- F and FB both help and FB is the chosen variant, so the line collects with FB if this cell reads BETTER or NOT RESOLVED.
  If it reads WORSE or UNREAD, the line collects with F.
- T_256 itself was played at other nodes, so it does not count; it stays banked and reported.

**Output.**
- `$O/final/` holds copies of SB's second readings and plan, with this cell's reading as `T_256.json`.
- `$O/final/decision.json`, also written as `$O/decision.json`, is **SB's final decision**.

**Note: the owner's direction since registration.** The owner has since directed: "find the optimal search first, then
optimise the CPU code".
- **SB's verdict and `decision.json` stay exactly what the registered rule gives.**
- **The next training line's search is a separate choice,** governed by that direction: strength first. FB beat F in stage 2
  (+35.2 at 256 nodes, +160.2 at 100), and its extra seconds come from the target batch, which the planned code changes
  (per-board rounds, a cross-ply cache) target.
- **So if the rule names F** (this cell WORSE or UNREAD), the record reports that the next line nevertheless keeps FB's
  search, floor 2 with a target batch. That is a stated departure from SB's rule, by the owner's direction.
- If the rule names FB, the two agree.

**Commands.**

```sh
export SB_O SB2_O GP1
STAGE=setup bash "$LAUNCHER" && STAGE=stage3 bash "$LAUNCHER"
```

- PIN is a commit with this amendment, with the extensions rebuilt. O is a new directory.
- SB_O is run SB's directory, SB2_O is SB2's directory, GP1 is GP's first match. The other variables are as in run SB.
- `STAGE=stage3` refuses unless all of these hold:
  - SB2 has written its `decision.json` and its lock is free;
  - SB has written its `decision.json` and its second reading;
  - SB's lock is free;
  - the reader copy has the corrected score check;
  - SB's second plan is FB, FB, 380.
- It takes SB2's lock, SB's lock and its own, and holds them to the end.
- Recovery is as in run SB: start it again at any time. A cell with a reading is skipped, and a match that failed by itself is
  played once more.
- If `final` is cut off after it creates `$O/final/`, every restart stops at "could not be written". Then move `final/`
  aside under a dated note here, and start the stage again.
- Exit codes:
  - 0: the cell was read.
  - 1: the cell is UNREAD; the final decision is still written, with F as the line.
  - 2, 8 and 143: as in run SB.
- It passes the GPU gate once, plus retries.

## Verdict on 2026-12-20

Run SB (`SB-20261220`) and SB2 (`SB2-20261220`) have ended. **The verdict is judged by the registered rules on the second
readings** (`readings_reread/` in SB's directory), as the amendment on the score check requires.

**How the run went:**
- The run's own readings had nine stage 1 cells UNREAD because of the score check's tolerance: C_100, C_256, F05_100, F2_100,
  F8_100, FP_256, FW_100, FW_256 and F_v512.
- Read again from their banked files, each is valid; no other verdict changed.
- The stage 3 replay registered in the amendment above was not run (see below).

### SB, stage 1 and 2: against the loop's search, second readings

Elo is candidate minus reference, with its 95% interval. The seconds ratio is the candidate's search seconds a move over the
reference's.

| Cell | Pairs | Verdict | Elo | Seconds ratio |
|---|---:|---|---|---:|
| F_256 | 500 | BETTER | +59.3 [+40.7, +78.2] | 0.944 |
| F_100 | 500 | BETTER | +96.9 [+76.8, +117.7] | 0.984 |
| FB_256 | 300 | BETTER | +96.2 [+70.2, +123.3] | 1.432 |
| FB_100 | 300 | BETTER | +214.8 [+185.5, +247.2] | 1.430 |
| FP_256 | 300 | NOT RESOLVED | +18.5 [−5.6, +42.9] | 1.020 |
| FP_100 | 300 | BETTER | +172.8 [+146.1, +201.5] | 1.022 |
| F_v512 (F at 256 against stock at 512) | 300 | WORSE | −34.3 [−59.7, −9.2] | 0.491 |
| C_256 | 300 | NOT RESOLVED | −20.3 [−43.9, +3.1] | 1.082 |
| C_100 | 300 | BETTER | +47.8 [+23.5, +72.5] | 1.090 |
| F05_256 | 300 | NOT RESOLVED | +20.9 [−4.3, +46.2] | 1.015 |
| F05_100 | 300 | BETTER | +87.5 [+61.9, +114.1] | 1.029 |
| F2_256 | 300 | BETTER | +41.9 [+18.7, +65.5] | 0.948 |
| F2_100 | 300 | BETTER | +80.1 [+54.2, +107.0] | 1.005 |
| F8_256 | 300 | BETTER | +98.1 [+72.2, +125.1] | 0.984 |
| F8_100 | 300 | BETTER | +211.5 [+182.4, +243.6] | 0.969 |
| FW_256 | 300 | BETTER | +57.3 [+32.1, +83.0] | 1.232 |
| FW_100 | 300 | BETTER | +96.8 [+71.2, +123.5] | 1.161 |
| H_256 (FB against F) | 500 | BETTER | +35.2 [+16.1, +54.6] | 1.549 |
| H_100 (FB against F) | 500 | BETTER | +160.2 [+139.8, +181.7] | 1.479 |
| T_256 (FB at 256 against stock at 364) | 400 | NOT RESOLVED | +15.6 [−6.3, +37.7] | 1.087 |

- **F and FB both help:** each reads BETTER at both node counts.
- **Stage 2's finalist is FB.** Its mean score over the two counts is 0.7050. F8's is 0.7046, then FP 0.628 and F 0.610.
  - FB took the finalist slot by half a game point over F8: 846 against 845.5 of 1,200 games.
  - The finalist is flattered by being picked among eight.
- **Stage 3's chosen variant is FB,** because its mean score against F in stage 2 is above one half (0.633).
- **Equal-time nodes:** the second reading derives them as 380 from F_v512. The run played T_256 at 364, from a curve without
  F_v512, so T_256 does not count.

### SB's registered decision: UNREAD, insufficient evidence

- **The replay is held, not withdrawn.** The replay cell `T380_256` was registered (#2074) and has not been played.
  - A coordinator placed a hold at 21:15. It says to let SB2 finish, then proceed to implementation optimisation first, per
    the owner's instructions of 18:22 and 18:37.
  - The hold reopens the replay after production optimisation, or at the owner's request.
  - The stage 3 waiter logged at 21:51:57 that stage 3 was not started, and exited. The stage 3 pin is kept.
- **So SB's decision is UNREAD, insufficient evidence.**
  - F and FB both help and FB is chosen, so the rule turns on stage 3, which has no valid reading at 380 nodes.
  - The amendment on the score check says the decision then waits for the replay.
  - If `T380_256` runs at its pin, its reading enters as registered (`final`), and the rule is applied then.
- **The run's own decision is superseded.** SB's `decision.json` was written at 18:29, before the second reading. It named FB,
  because it counted T_256 at 364 nodes as not WORSE. The amendment on the score check replaces it with the second reading.
- `readings_reread/decision.json` says the decision waits for stage 3. No final decision file was written, because
  `STAGE=stage3` was not run.

### Consequence

- **The next training line keeps floor 2 with a target batch.** VO's line F runs floor 2 with a target batch of 64 and was
  launched at 21:53.
- **The bench measured a target of 1, not 64.** In the collector a target counts leaves over all 128 boards. Whether 64 and 1
  search alike there was not measured.
- **This is the stated departure** in the amendment on the stage 3 replay, and it holds whatever the rule later gives. SB's
  decision stays what its rule gives: UNREAD now, applied again if the replay runs. The next line's search is a separate
  choice, governed by the owner's direction, strength first.
- On strength, FB beat F by +35.2 at 256 nodes and +160.2 at 100.

### Stage 4: GP's PUCT seat against the Gumbel seat with the floor

- **PUCT STRONGER: +127.0 Elo [+83.7, +174.4]** at 256 nodes, 100 opening pairs. PUCT won 116, drew 38 and lost 46 of 200.
- **Time:** PUCT took 0.599 seconds a full move against Gumbel's 0.143, 4.2 times as long.
- Of the +365 that PUCT held over the stock Gumbel seat in GP's F256, +127 is left with the floor. The openings differ, so the
  two numbers are not exactly comparable.

### SB2: against FB, at equal nodes

| Cell | Pairs | Verdict | Elo | Seconds ratio |
|---|---:|---|---|---:|
| FBI_100 | 500 | NOT RESOLVED | +7.3 [−10.9, +25.6] | 1.024 |
| F8B_100 | 400 | NOT RESOLVED | +14.8 [−4.4, +34.0] | 0.928 |
| FPB_100 | 400 | NOT RESOLVED | +0.4 [−20.6, +21.5] | 1.030 |
| FBI_256 | 500 | NOT RESOLVED | +6.3 [−12.8, +25.3] | 1.015 |
| F8B_256 | 400 | NOT RESOLVED | +4.8 [−16.3, +25.9] | 0.955 |
| FPB_256 | 400 | NOT RESOLVED | +10.0 [−10.1, +30.2] | 1.009 |

- **The rule's result:** FBI, F8B and FPB each DOES NOT BEAT FB. There is no winner, and the action is **"FB stays"**.
- **Mean scores:** FBI 0.5098, F8B 0.5141, FPB 0.5075.
- **By its own rule, `interior_raw_value` stays off.**
- NOT RESOLVED is not evidence of no effect: each cell resolves about ±20 Elo.

### What SB2 implies

- **The gains of topk 8 and of the target batch of 1 do not add.**
  - Against the loop's search, F8 and FB read alike: F8 +211.5 / +98.1 and FB +214.8 / +96.2 at 100 / 256 nodes. F8 and FB
    never played each other.
  - **At 100 nodes, clearly.** topk 8's gain over F in SB is about +115 (F8_100 − F_100, across two cells, a rough sum). On top
    of FB it gave +14.8 [−4.4, +34.0].
  - **At 256 nodes, weakly.** The same sum gives about +39. On top of FB it gave +4.8 [−16.3, +25.9].
  - SB does not show which mechanism they share.
  - At equal nodes, F8's seat took 0.97–0.98 times stock's search seconds, and FB's 1.43 times.
- **PUCT below the root, under a Gumbel root, gave no resolved gain on FB.**
  - FPB against FB read +0.4 [−20.6, +21.5] at 100 nodes and +10.0 [−10.1, +30.2] at 256. The upper bounds are +21.5 and
    +30.2.
  - This was tested in this bench, with FB's target batch, under a Gumbel root. Stage 4's PUCT seat is PUCT at the root and
    inside, with its own batching, in the UCI harness.
  - So SB2 does not rule out the interior rule as part of PUCT's lead.

### Open questions

- **Where PUCT's equal-node lead comes from.** It holds +127 at 256 nodes over the Gumbel seat with the floor, which is F, with
  no target batch. PUCT's lead over FB was never measured, and FB − F is +35.2 at 256.
- **The equal-time comparison, after the implementation work.** The registered replay `T380_256` is held, under the hold's
  reopen condition. A comparison of PUCT and Gumbel at equal time is open too; PUCT's seat took 4.2 times as long a move.
- **F8 against FB.** They read alike against the loop's search but never played each other, and F8's seat is about 30%
  cheaper.
