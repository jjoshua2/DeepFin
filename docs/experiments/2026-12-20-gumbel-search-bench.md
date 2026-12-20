# 2026-12-20 · SB · Which fix of our Gumbel search wins games, at equal nodes and at equal GPU time?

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
| **FB** | floor 2, target batch 1 (results return after every halving step) | does fresher information add to it? |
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
  seat searches about 128 positions in one call, as the collector does.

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
  among those with both cells read. If that is F, stage 2 is empty. **The finalist's stage 1 result is flattered**,
  because it was picked for being high among eight. Stage 2 uses openings that no stage 1 game used.
- **Stage 3: equal time.** The chosen variant is the finalist if its mean score against F in stage 2 is above one half,
  else F. Stock gets the nodes at which it spends the same search seconds a move: the ratio of the two seats' seconds in
  the variant's own cell, read off stock's measured seconds at 100, 256 and 512 nodes. Within 5% the cell is not played,
  because equal nodes is then equal time.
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
| F helps | VO's line H (doubled collection searches) is replaced by a line that collects with F |
| F helps, FB helps, and FB is stage 3's chosen variant and not WORSE at equal time | the same with FB |
| F reads BETTER at one count and WORSE at the other | a line with FB if FB helps and is not WORSE at equal time, else VO goes ahead as registered |
| **F reads BETTER at neither** | **the scale explanation is refuted for play; VO goes ahead as registered**, whatever FB reads |
| F is UNREAD at either count | VO goes ahead as registered |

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
- **Batching is the collector's kind, not GP's.** Many positions share a batch here. A batch goes out at 1,024 leaves, and about
  64 positions fill it, so a position's results return after about 16 leaves. GP's engines searched one position at a time and
  waited for a whole halving round, about 64 leaves at 256 nodes. So stock may be a better search here than GP's Gumbel seat
  was, FB changes less than it did offline, and no Elo figure here can be subtracted from the +365; stage 4 is for that.
  F8 also gets half the leaf buffer, so its results return sooner.
- **Many cells.** An F with no effect would read BETTER at one node count or the other about 5% of the time.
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
  aside and played from its beginning; no cell is resumed. An UNREAD cell is not played again unless its reading is
  moved away under a dated note here. Two UNREAD cells in a row stop the run.
- **Exit codes**: 0 finished, 1 smoke failed or two cells UNREAD, 2 refused, 8 the GPU gate refused for ten minutes, 143 stopped
  by a signal with nothing left running.

**Not shown by any test:** GPU memory and pace at 256 games at a time (earlier matches of this script used 128), and the two
additions on CUDA. The smoke shows the additions, the first cell the rest.
