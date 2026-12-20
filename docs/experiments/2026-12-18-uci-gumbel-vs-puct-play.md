# 2026-12-18 · GP · Does our PUCT play as well as our Gumbel at 256 and 400 nodes, with one net?

**[Verdict on 2026-12-20](#verdict-on-2026-12-20): PUCT STRONGER at both node counts, and the gate reads NOT CLEARLY
WEAKER.** One net on both seats. PUCT minus Gumbel: +365 Elo [+323, +418] at 256 nodes and +372 [+329, +427] at 400, 200
opening pairs a cell. This is play at equal nodes, not at equal time: PUCT took 4.3 and 6.1 times as long a searched move.
The Gumbel seat ran the loop's scaling, which a later diagnosis suspects
([SB](2026-12-20-gumbel-search-bench.md)). No PUCT collector is built on this result.

**History.** The first match was launched on 2026-12-19 at 09:20 and stopped by the coordinator at 11:48, inside its first
cell (S256), after a diagnosis and with the score visible (PUCT 12 wins, 29 draws, 429 losses). Its other four cells were
never started, and S256 is not read: its PUCT seat did not search as PUCT does. The fair test of the
[amendment](#amendment-of-2026-12-19-the-first-match-is-not-read-and-a-fair-one-is-registered) ran on 2026-12-20 as run
`GPF-20261220`, from about 05:21 to 15:44, at pin `0ce30b147` (the merge of #2055), with the registered net
(`945fcaa6…`), launcher and reader, each checked by hash at setup. Below the verdict, the text up to the amendment, and after it, is the original
registration.

## Verdict on 2026-12-20

**By the registered rule the gate reads NOT CLEARLY WEAKER** (`gate.json`). Both cells have a valid reading, and neither
upper bound is below −25 Elo. Both lower bounds are above zero, so each cell reads **PUCT STRONGER**.

| Cell | Nodes | Verdict | PUCT − Gumbel, Elo [95%] | PUCT score [95%] | Pairs / games | PUCT wins, draws, losses | Validity failures |
|---|---:|---|---:|---:|---:|---|---:|
| F256 | 256 | **PUCT STRONGER** | +365.4 [+323.2, +417.6] | 0.891 [0.865, 0.917] | 200 / 400 | 335, 43, 22 | none |
| F400 | 400 | **PUCT STRONGER** | +372.3 [+328.6, +426.8] | 0.895 [0.869, 0.921] | 200 / 400 | 343, 30, 27 | none |

**What this licenses.** With this net, at 256 and at 400 nodes, our UCI PUCT (the fair seat, lc0's constants, trees kept
between moves) chooses much better moves than the loop's Gumbel shape run in the same engine. The plan's gate does not
close.

**What it does not license.**

- A claim at equal time, or about GPU hours in self-play ([below](#caveats)).
- A claim about training targets, or that PUCT self-play would train a better net. That is step 3b.
- A claim about Gumbel as such, about the engine's tuned play shape (SC was not played), or about the SL base (not played).
- Starting step 3b. The gate not closing is one of three conditions ([consequence](#consequence)).

### The check

**CONFIRMED** (`check.json`): PUCT scored 0.825 over 50 pairs at 256 nodes (79 wins, 7 draws, 14 losses; +269 Elo
[+204, +357]). By the registered reading, batching caused the first match's result. `check2` was not played. Both smoke
cells read SMOKE OK.

The check's pace was 30.8 s a game at 256 nodes, so 46.2 s at 400. Both cells at 200 pairs were projected at 8.6 hours (at
300 pairs, 12.8 hours, over the 10), with wall limits of 30,840 s and 46,246 s. Neither cell reached its limit.

### The counted cells

| | F256 | F400 |
|---|---:|---:|
| Games ended by the rules: checkmate / draw | 247 / 13 | 274 / 11 |
| Games ended by tablebase: decisive / draw | 110 / 30 | 96 / 19 |
| Games at the ply limit | 0 | 0 |
| Pair points for PUCT, 2 / 1.5 / 1 / 0.5 / 0 | 141 / 34 / 22 / 3 / 0 | 146 / 26 / 26 / 2 / 0 |
| Identical pairs | 0 | 0 |
| Mean plies | 82.6 | 81.1 |
| Seconds a game | 28.9 | 56.4 |
| Seconds a searched move, PUCT: mean / median | 0.576 / 0.522 | 1.214 / 1.024 |
| Seconds a searched move, Gumbel: mean / median | 0.132 / 0.108 | 0.198 / 0.162 |
| PUCT over Gumbel, mean seconds a searched move | 4.35 | 6.14 |
| SHA256 of `moves.csv` | `b87b2c1c…a0735` | `8f05b668…762fb` |

**Nodes realised.** Every move below the cell's node count is one of the registered kinds, and no cell has an unverified
zero (cap 4).

| Seat, cell | Moves | At exactly N | Mate in one (1 node) | Forced (0 nodes) | Proven root | Full moves with a proven score |
|---|---:|---:|---:|---:|---:|---:|
| PUCT, F256 | 16,579 | 16,342 (98.6%) | 237 | – | – | 880 |
| PUCT, F400 | 16,294 | 16,032 (98.4%) | 262 | – | – | 965 |
| Gumbel, F256 | 16,451 | 15,733 (95.6%) | 10 | 467 | 240, and 1 proven draw | 258 |
| Gumbel, F400 | 16,150 | 15,371 (95.2%) | 12 | 454 | 313 | 275 |

**Every full PUCT move has its counts line, as registered**: `nodes` equal to N, `repeat` and `cached` 0, evaluations plus
terminal leaves equal to N, the four settings as registered. In a mean move:

| PUCT, a mean full move | F256 | F400 |
|---|---:|---:|
| Forward passes (batches) | 28.4 (28.6) | 40.8 (41.2) |
| Leaves a batch | 9.0 | 9.7 |
| Network evaluations + terminal leaves | 243.0 + 13.0 | 376.9 + 23.1 |
| Batches ended at a waiting leaf | 26.7 | 38.3 |

W/D/L, terminations and the pair-score interval were also recounted from `games.jsonl` without the reader, and every PUCT
counts line was rechecked from `info.jsonl`. Both agree with the readings. `info.jsonl` also holds 17 (F256) and 19
(F400) Gumbel `info string` lines: notes on moves answered with 0 visits, and 4 in all (3 and 1) that read "every searched
move is lost or below a draw; playing a move that draws". The registered reader looks only for counts lines on other
moves, so they decide nothing.

### Caveats

- **Equal nodes is not equal time.** In single-game play PUCT took 4.3 times as long a searched move at 256 nodes and 6.1
  times at 400 (ratios of the means; of the medians, 4.85 and 6.34). Its cost is the number of forward passes, 28 and 41 a move of about nine leaves each, while Gumbel waits
  for a whole halving round (four or five batches a move by the code; not counted here). PUCT evaluated fewer positions
  than its node count. In batched self-play hundreds of games share each forward pass, so the single-game ratio says
  little about GPU hours per game there. That has not been measured. F400 ran at 56.4 s a game against the 46.2 projected;
  the ratio compares both seats inside one cell, so a slowdown common to both cancels in it.
- **Same net, play only.** No root noise, temperature 0, no policy target. It says nothing directly about the quality of
  training targets. The only same-net target comparison on record ([prior evidence](#prior-evidence)) found PUCT's move
  not worse (better on one of two nets, not resolved on the other) and its visit target worse.
- **The Gumbel seat ran the loop's scaling, and a later diagnosis suspects it.** That diagnosis, made on 2026-12-20 after
  F256 was read and outside this record, suggests from an offline per-move loss screen that the seat's `c_scale` 1.0, applied after a min-max stretch of the
  completed Q values, lets tiny, noisy value differences overrule the policy. The
  [search bench](2026-12-20-gumbel-search-bench.md) tests the fix, a fixed scale (`q_spread_floor` 2.0). Its stage 4
  replays this PUCT seat against a Gumbel seat with that floor, and is played only if the floor reads BETTER at 256 nodes.
  So part or most of the +365 may be a defect of our Gumbel scaling, not of Gumbel.
- **The registered confounds stand** ([fair test](#what-the-fair-test-still-does-not-cover),
  [confounds](#confounds-and-limits)): trees kept between moves, untuned PUCT constants, different repetition and
  tablebase rules on the two seats, one net snapshot, deterministic play.

### Consequence

**This record registers only the gate reading, and NOT CLEARLY WEAKER does not close the gate.** The collector stays
unbuilt for two other reasons. Step 3b's other two conditions are not met: step 2 has not adopted deeper collection (VN
read H NO CLEAR GAIN, and VO turned H off), and the owner has not confirmed the build. And the
[search bench](2026-12-20-gumbel-search-bench.md) registers its stage 4 reading as the one that says whether PUCT self-play
is still worth building: how much of the gap a fixed Gumbel closes. Stage 4 is played only if the floor reads BETTER at
256 nodes. **The decision belongs to the owner.**

### Evidence

- **In the repository**: [`run-GPF-20261220/`](source/2026-12-18-uci-gumbel-vs-puct-play/run-GPF-20261220) holds the
  compact readings: `check.json`, `gate.json`, `readings/F256.json`, `readings/F400.json`, and the check's and both
  smoke cells' `read.json`. The copies are path-scrubbed: absolute home paths are replaced by `<artifacts>/` and
  `<worktrees>/`, and nothing else is changed. `SHA256SUMS` hashes the copies; `MANIFEST.txt` gives each copy's
  original hash and the hashes of the bulk files.
- **Bulk files**: `operations/GPF-20261220/` under the bulk-artifact root, with the launcher copy and the chain log
  beside it (`operations/GPF-20261220.gpf.sh`, `operations/GPF-20261220.chain.log`). For each cell, the check and the
  two smoke cells, it holds `games.jsonl`, `moves.csv`, `info.jsonl`, `match.pgn`, `match.log` and `match.rc`, plus the
  net, the reader, the opening files and the pin.
- **Identities**: net `scratch.pt` SHA256 `945fcaa6666c0529db359100aa6c688c0ee1d65f9a6418b72ee748707d3c138c`; `moves.csv` of
  F256 `b87b2c1ca2f68a100fae0ca51b00ec2016c2eff89a347612947b633f5a6a0735`, of F400
  `8f05b66879aa918370a39e54c3891130e57120acd51ac3fd805ede0b3d4762fb`, of the check
  `149091b1be2e456a6ab19024a47433f5371898dbfa557d4f32490174d5028d17` (each the `moves_sha256` of its reading); `games.jsonl` of
  F256 `2fc889b16f3c92aed37eb85b25e5cd9ec68fd80baf4a58b80b9cefb6e0672222`, of F400
  `43ddfab04e32d8e5955b5b4f08e3b41a3c9dd4b7c66fa4212b81bc9f013393db`. The resampling unit is the opening pair
  (`opening_index` in `games.jsonl`).

**Registration, before any GPU work. Not launched.** A coordinator who did not write this record reviews it, merges
it and starts it. This is step 3a of the
[plan](2026-12-18-rl-scratch-katago-arms-then-depth-plan.md#step-3--gumbel-vs-puct-at-256-and-400-searches)
(KataGo arms on the scratch net, then deeper collection, then Gumbel against PUCT). It trains nothing and changes no
setting of any run.

**No code change is needed to run it. One gap in the instrument is recorded.** `scripts/match_vs_uci.py` banks
nothing that names the search an engine ran, and the engine accepts `UseVL` without promising PUCT. This record
therefore proves the search in two parts. At engine start it reads each engine's own replies to its options, which
reach the match log through python-chess. Inside a game it accounts for every move that ran fewer than N nodes,
from the banked games. It stops at the smoke if either part fails. The harness change that would give a direct
per-move proof is listed [below](#the-gap-and-the-change-that-would-close-it) and is not made here.

## Amendment of 2026-12-19: the first match is not read, and a fair one is registered

**The first match is not read as evidence about PUCT, and the plan's gate is not read from it.** Its PUCT seat did not
search as PUCT does: its batching made the search wide and two moves deep. Whether that caused the score is the
diagnosis, and [the check below](#the-checks) tests it. The other PUCT cells (S400, B256, B400) would have used the same
batching. The rest of this record, apart from this section, is the registration that was launched on 2026-12-19 at
09:20. It is kept as written, except for one corrected table entry (the root's first-play value) and a note in its last
section, both dated.

**Who decided what, and after seeing what.**

- The diagnosis was made while S256 was running, at 246 games: 7 wins, 13 draws and 226 losses for PUCT (score 0.055).
- The coordinator stopped S256 on 2026-12-19 at 11:48, after the diagnosis and with the running score visible. Its game
  log holds 470 finished games of 1,000 (235 opening pairs): 12 wins, 29 draws and 429 losses for PUCT (score 0.056), in
  8,838 s of play.
- S400, B256, B400 and SC were never started, so there is no reading of the gate and none of the SL base.
- S256 is UNREAD by its own rule, which gives no estimate for a cell short of its schedule. No reading of it exists. Its
  files are kept under the first match's `$O`, in `stopped/S256-stopped-20261219`.

So this is a change after an unwelcome result, and it is recorded as one.

### What was wrong

The PUCT seat kept two batches of 32 leaves in flight and counted each waiting visit as three losses. When a descent
reached a leaf that was still waiting for its result, the leaf was evaluated and counted again. At 256 nodes:

| Offline, 256 nodes, fresh tree, 120 positions | The match's PUCT seat | PUCT, one node at a time | The match's Gumbel seat |
|---|---:|---:|---:|
| Distinct evaluations | 221 | 256 | 256 |
| Root moves visited | 34 | 8 | 16 |
| Visits on moves with prior below 1% | 80 | 3 | 85 |
| Mean / deepest line, plies | 2.2 / 4 | 6.3 / 14 | 2.8 / 5 |
| Plays the raw policy's first move | 95% | 74% | 54% |
| Win probability lost per move, by Stockfish | 0.024 | 0.011 | 0.024 |

- **What this shows**: the seat's search is far from PUCT, and one-node-at-a-time PUCT chooses better moves than it does.
  The paired difference in win probability lost is 0.013 ± 0.010.
- **What it does not show**: why the seat lost almost every game. On these positions it loses no more per move than the
  Gumbel seat (difference 0.001 ± 0.009). In the match's first 63 games it lost twice as much per move (0.033 against
  0.017, each seat on its own positions), and it played the raw policy's first move on 90.9% of 1,818 moves against 59%.

**The lead that points to batching** is a set of offline games against the loop-shape Gumbel, with the tree carried
between moves as in the engine:

| PUCT seat | Wins, draws, losses | Finished / started |
|---|---|---|
| The match's seat | 0, 0, 12 | 12 / 24 |
| One node at a time | 23, 0, 2 | 25 / 60 |
| The fair seat, emulated before its code existed | 25, 1, 1 | 27 / 48 |

All three arms were stopped early, and a game ended as soon as Stockfish saw 7 pawns, so the finished games are the short
and decisive ones. The direction is a lead; the sizes are not readings.

**So two questions are open, at two levels:** whether batching caused the loss is untested in the engine, with a good lead
from these offline games; how batching loses games, when its moves from a fresh tree are no worse than the Gumbel seat's,
is not explained at all.

**Where these numbers come from.** In this section ± is the half-width of a 95% interval (1.96 standard errors). The
searches ran on the CPU with a numpy copy of the scratch net and the repo's own C tree. That copy agreed with the engine on
each seat's first move in the match's first 24 games: 24 of 24 for the PUCT seat, 23 of 24 for the Gumbel seat. The rows and
the scripts are in [`offline/`](source/2026-12-18-uci-gumbel-vs-puct-play/offline):

| File | Rows | Made by (in `scripts.txt`) |
|---|---|---|
| `old_seat.csv` | the table above: 120 positions from the match's first 63 games, with Stockfish inside ±4 pawns | `var.py`, `an3.py` |
| `fair_seat.csv` | the next section: 48 positions at 256 nodes, 24 of them at 400 | `new.py` |
| `games.csv` | the offline games | `play3.py`, `flush.py` |
| `played_moves.csv` | 0.033 against 0.017: the 1,433 PUCT and 1,371 Gumbel moves of those 63 games that were played inside ±5 pawns | `sf.py`, `an2.py` |
| printed output only, kept under each script | 90.9% against 59%; the first-move agreement | `prior.py`, `first.py` |

### The fair PUCT seat

`VLStopAtPending=true` (new in PR #2054, off by default) keeps one batch in flight and ends it at the first descent that
reaches a waiting leaf. That descent leaves no trace in the tree; it is not evaluated and not counted. With
`PUCVPendingMode=virtual-mean` and `VLossWeight=1` a waiting visit counts as a visit at the mean value instead of as three
losses. `VLGather` stays 32, the smallest value the option takes: batches end at a collision long before 32.

| PUCT seat, the new code, 48 positions, 256 nodes | Root visits that differ | Same move | Batches a move | Leaves evaluated twice |
|---|---:|---:|---:|---:|
| **Fair seat** | **1.3%** | **48 of 48** | **39** | **0** |
| The same with a cap of 8 | 1.0% | 48 of 48 | 49 | 0 |
| The first match's seat | 42% | 35 of 48 | 8 | 36 |

"Root visits that differ" is the mean share of a move's visits that would have to go to another root move to match the
search that takes one node at a time. At 400 nodes the fair seat differs by 2.9% (one position by 31%), plays the same
move on 23 of 24 and needs 55 batches; the first match's seat differs by 35% and plays the same move on 17 of 24.

**With `VLossWeight=0` the seat is exactly one node at a time.** Every use of a waiting visit in the native selection is
multiplied by the weight or skipped at 0, so the second descent of a batch reaches the first one's leaf and ends it. On 60
of the positions above, at 256 or 400 nodes, the whole tree was equal to that of a loop that selects, evaluates and backs
up one leaf at a time (with a hash function in place of the net); so it was on one position with tablebase leaves. It
costs one forward pass a node.

### Fair test

| Cell | Nodes | PUCT seat | Opening pairs | Role |
|---|---:|---|---:|---|
| check | 256 | fair, `VLossWeight=1` | 50 | tests the diagnosis; measures the pace |
| check2 | 256 | fair, `VLossWeight=0` | 50, the same openings | only after the check is refuted |
| F256 | 256 | as the checks decide | 300, 200 or 120 by pace | verdict, gate |
| F400 | 400 | as the checks decide | as many as F256 | verdict, gate |

- **PUCT seat, in this order**: `UseVL=true`, `VLGather=32`, `VLStopAtPending=true`, `PUCVPendingMode=virtual-mean`,
  `VLossWeight`, `SyzygyPath`, `Threads=2`. The Gumbel seat is unchanged from S256, the scratch loop's shape.
- **Net**: the first match's scratch net, the playing average of VK line M at generation 375, SHA256
  `945fcaa6666c0529db359100aa6c688c0ee1d65f9a6418b72ee748707d3c138c`. The checks and both counted cells use this one file,
  and the launcher accepts no other. The pin and the openings differ from the first match's.
- **Openings**: rows 3 mod 8 of `eval.jsonl` for F256, 7 mod 8 for F400, 1 mod 80 for the checks. None of these was used in
  a counted cell or a smoke of the first match. The smoke uses rows 2 mod 800, as the first match's smoke did; its games
  are never counted. Each file is ordered by the SHA256 of the line, so any leading part of it covers the whole book.
- **Not repeated**: B256, B400 and SC. They gate nothing, so PUCT on the SL base and the gap between the scratch loop's
  Gumbel shape and the default play shape stay unmeasured.

**Gate.** PUCT is **clearly weaker** if the upper bound of PUCT − Gumbel is below −25 Elo at both 256 and 400 nodes, and
not clearly weaker if both cells are read and that does not hold. Without a valid reading of both cells, with one PUCT
seat, the gate reads UNREAD. Only the first of the three closes the plan's gate. The verdict words and the estimator are
the ones [registered for the first match](#deciding-yardstick).

### The checks

The check's score for PUCT is read once. At 50 pairs it is known to about ±0.09, so the check separates a large effect
from none. Its games are never pooled with the counted cells. Net, node count and Gumbel seat are the first match's; besides
the PUCT seat, the pin and the openings differ too.

| The check's score | Reading | Next |
|---|---|---|
| above 0.5 | CONFIRMED: batching caused the first result | F256 and F400 with `VLossWeight=1` |
| 0.25 to 0.5 | BETWEEN: neither | F256 and F400 with `VLossWeight=1` |
| below 0.25 | REFUTED: PUCT still loses with that batching gone | `check2` |

`check2` plays the same 50 openings with `VLossWeight=0`, where no batching is left. The two checks are compared pair by
pair:

| `check2` | Meaning | Next |
|---|---|---|
| **DIFFERENT**: its score is at least 0.25 and resolved above the first check's (95% interval of the paired difference above 0) | The weight-1 seat does not stand in for PUCT | F256 and F400 with `VLossWeight=0` |
| **SAME**: anything else | Either no effect of the remaining batching is resolved at 50 pairs (a difference in score below about 0.13 would not show), or PUCT stays below 0.25 without it. Both contradict the offline games, so a fault in the engine or on the GPU is the first suspect, before a weak PUCT | the replay; no counted game before it |

**The replay after SAME** runs on the CPU. The first ten games of `check2` itself are replayed with the offline searches of
`scripts.txt`, with the seats that read SAME (`S32v0m` of `new.py` and `gum`): the tree is carried from move to move along the
moves that were played, with a new tree for each game. At every move that the engine searched at 256 nodes, the offline move
is compared with the engine's; moves answered without a full search only advance the tree.

| Equal moves, for each seat | Reading | Next |
|---|---|---|
| at least 95% in both | AGREES: no engine fault in that play | F256 and F400 with `VLossWeight=1` |
| below 95% in either | DISAGREES | the fault is found first; no counted game |

The reader counts the moves and names the first differences by game and ply (`gpf_read.py replay`). It takes only the
`moves.csv` whose hash it recorded when it read `check2`, and `run` refuses until `replay.json` reads AGREES. The first ten games
of the stopped match are replayed beside it with their own seats (`P32v3` and `gum`) as a comparison. That reads COMPARED and
decides nothing; its `moves.csv` has the SHA256 `71c680e2adce9d76bd7a80fb0d531f5fbdfa01c3f8f81a69be7bf6c6b4fb297f`. On first moves the
agreement there was 24 of 24 and 23 of 24. The script that writes the offline moves does not exist yet; it is banked here with
its result.

So the gate can close for a PUCT that is weaker by any amount the cells resolve, and after SAME only once the replay has
looked for an engine fault. Nobody chooses a seat after seeing a score: `check.json` or `check2.json` states it and
`run` takes it from there.

### Size, pace and GPU time

**The pace alone sets the number of pairs**, the same for both counted cells, before the first counted game. A slow machine
makes the cells smaller; it never refuses them.

| Pairs in each cell | Used if both cells together are projected at | Interval at even play, pair spread 0.33 (0.5) | Gate closes for readings below about, Elo |
|---|---|---:|---:|
| 300 | at most 10 h | ±26 (±39) Elo | −51 |
| 200 | at most 14 h | ±32 (±48) Elo | −57 |
| 120 | any longer time | ±41 (±63) Elo | −67 |
| 30, the least after DIFFERENT | see below | ±84 (±130) Elo | −111 |

The closing points hold at both node counts and at the spread of 0.33 that the first registration used. The first match's own
spread was 0.13, but only because PUCT lost almost every game. The check measures seconds per game at 256 nodes; the figure
for 400 is that one times the ratio of the two smoke cells' seconds per ply.

**After DIFFERENT** one forward pass a node makes a move several times slower. Both cells then get the pairs that fit in 10
hours together, at most 300 and never fewer than 30, and the pace comes from `check2`, with 400 nodes taken as 400/256 times
as long, the most it can be. At 30 pairs the gate closes only for a reading below about −111 Elo. **"Not clearly weaker" at
that size is no evidence that the two searches are close.**

**A cell stopped at its wall limit is read on the complete pairs it finished**, in the registered order, if there are at
least 100 (30 after DIFFERENT, 40 of the 50 in a check). An unfinished pair is dropped, whatever its first game's
result. At 100 pairs the interval is ±45 Elo and the gate closes only below about −71. This part is not chosen by score:
the order was fixed by a hash before any game, the limit is computed before the first counted game, and the clock does
not see results. Only the length of the games decides how many pairs it holds. All other rules apply to it, except that
the harness prints no interval to compare. If F256 ends without a valid reading, the run stops there, F400 is not
played, and the gate reads UNREAD.

The limit of a counted cell is 2.5 times its projection, because the stopped match's slowest stretch ran 1.8 times slower
than its fastest. The two limits together are held to 35 hours. At the slowest pace that a readable check allows (135 s a
game) that still is 1.5 times the projection.

| Stage | Expected, roughly | Every wall limit reached |
|---|---:|---:|
| smoke, two cells | 5 min | 1 h |
| check | 0.7 to 1.3 h | 3 h |
| F256 and F400 | 7 to 14 h; at the slowest readable check, 120 pairs are projected at up to 23 h | 35 h |
| **Total, check not refuted** | **8 to 15 h** | **39 h** |
| check2 with its own smoke, only after REFUTED | 3 to 5 h | 8.5 h |
| **Total, check refuted** | **11 to 20 h** | **47.5 h** |

The expected hours are estimates from the first match (its smoke, and the stopped cell, which ran 1.6 times slower); they
size nothing. At the stopped cell's pace 200 or 120 pairs are likelier than 300. `check.json` states the measured pace, the
pairs, the projection and the limits, and the launch note quotes them. Waiting for a busy GPU comes on top: with the chain's
retries about 6 hours a stage at most.

### What must be seen for a cell to count

Everything under [Validity](#validity) holds as registered, plus the per-move proof the first match lacked. With
`VLStopAtPending` on, the engine prints one line before each searched move, filled from the batches it ran, and
`--info-log-out` (new in PR #2054) banks it per move in `info.jsonl`:

```
pucv search nodes=256 batches=39 mean_batch=6.56 forwards=39 evals=254 repeat=0 cached=0 terminal=2 collisions=38 stop_at_pending=true pending=virtual-mean vloss=1 gather=32
```

A cell is UNREAD unless

- **every** PUCT move at the full node count has this line, with `nodes` equal to the cell's count, `repeat` and `cached`
  0, `evals` + `terminal` = `nodes`, and the four settings exactly as registered for the cell;
- with `VLossWeight=0`, `evals` also equals `forwards` on every such move: never two evaluations in one forward pass;
- no other move has a line (a Gumbel move, a mate in one, a tablebase answer);
- at least one batch of the cell ended at a waiting leaf (`collisions` above 0).

The line is withheld when the search failed and a fallback move was played, so such a move fails its cell. This also
replaces the first match's smoke coverage rule, which rested on inference from node counts.

### What a result above zero would mean

It would be **a play result at equal nodes**: with this net, at this node count, our PUCT chooses better moves than
the loop's Gumbel shape run in the UCI engine. It would not be

- **evidence about training targets.** The PUCT seat here has no root noise, no move temperature and no policy
  target. Whether PUCT self-play would train a better net is step 3b, which needs the plan's other conditions and the
  owner's decision. Nothing here starts it;
- **a result at equal time.** The fair seat makes many more forward passes: about 39 a move offline at 256 nodes, against 8
  for the first match's seat and about four or five for Gumbel. So every reading reports seconds per move for both seats
  (`seconds_per_full_move`) and the batches and forwards per PUCT move (`puct_per_full_move`), and an Elo figure from
  this test is quoted with them.

### Commands of the fair test

| File | SHA256 |
|---|---|
| [`gpf.sh.txt`](source/2026-12-18-uci-gumbel-vs-puct-play/gpf.sh.txt) | `2393cef2bf7398095340db16042a4d565cf2d67eb53f34d2fb9e3ddb2a60c2dd` |
| [`gpf_read.py.txt`](source/2026-12-18-uci-gumbel-vs-puct-play/gpf_read.py.txt) | `6e514633ebc7bc4c71c115929c246fea6a72ad70130fbf0d39170310ec6835b2` |

`W`, `PIN`, `PY`, `OPEN`, `TB`, `NET_S` and `O` are as [below](#commands), exported, with a new `O`. `PIN` must
contain the engine change (`VLStopAtPending`, `--info-log-out`, PR #2054) and this amendment, and `W` needs native
extensions built at that pin. An older engine or harness fails the smoke: the harness refuses an option the engine
does not advertise, and its own argument parser refuses the unknown flag.

The chain, as a script of its own:

```bash
echo $$ > "$O.chain.pid"
cd "$W" && echo "2393cef2bf7398095340db16042a4d565cf2d67eb53f34d2fb9e3ddb2a60c2dd  docs/experiments/source/2026-12-18-uci-gumbel-vs-puct-play/gpf.sh.txt" | sha256sum --strict -c || exit 2
cp docs/experiments/source/2026-12-18-uci-gumbel-vs-puct-play/gpf.sh.txt "$O.gpf.sh" || exit 2
stage() {              # exit code 8 (the GPU gate refused): the same stage again after ten minutes, 18 times at most
  local i rc
  for i in $(seq 0 18); do
    [ $i = 0 ] || sleep 600
    rc=0; STAGE=$1 bash "$O.gpf.sh" || rc=$?
    [ $rc = 8 ] || break
  done
  return $rc
}
stage setup || exit    # CPU: copies and checks the net, the reader and the opening files
stage smoke || exit    # GPU: one pair at 256 and one at 400
stage check; rc=$?     # GPU: 100 games at 256; writes $O/check.json
if [ $rc = 3 ]; then stage check2; rc=$?; fi   # GPU: its own smoke, then 100 games; writes $O/check2.json
[ $rc = 0 ] || exit $rc
stage run              # GPU: F256, then F400, then $O/gate.json
```

Start it with `setsid`, so that it leads a process group: `setsid bash <chain> > "$O.chain.log" 2>&1 &`. To stop everything while
it runs, send TERM to that group and wait for the lock:

```bash
kill -TERM -- "-$(cat "$O.chain.pid")"; flock "$O.lock" true   # returns when the harness and both engines are gone
```

A TERM to the chain's shell alone ends only the chain; the launcher plays on and needs its own TERM. A cut cell is UNREAD and
kept.

| Exit code | Meaning | What may follow |
|---|---|---|
| 0 | the stage is done | setup → smoke → check; check or check2 → run |
| 1 | the smoke, the check or the gate is unread | nothing |
| 2 | refused before any game: a wrong input, a stage out of order, another launcher still running, or a cell directory without a reading | nothing |
| 3 | the check reads REFUTED | check2, not run |
| 4 | check2 reads SAME, or `run` was started after SAME without a replay that agrees | the replay, not run |
| 8 | the GPU gate refused for about ten minutes and that cell was not played | the same stage again; the chain does it |
| 143 | stopped by TERM, INT or HUP; the harness and the engines are gone | nothing |

Any other code is a fault of the launcher itself, and nothing follows it. `run` checks the readings on its own, so a chain
that ignores the codes still plays no counted game that this record does not allow. After SAME, with the offline moves in
`rows.csv` (columns `game`, `ply`, `offline_move`):

```bash
"$PY" "$O/gpf_read.py" replay rows.csv "$O/check2" > "$O/replay.json" && STAGE=run bash "$O.gpf.sh"
```

Each cell is one harness process:

```bash
ENG="$PY -m chess_anti_engine.uci --checkpoint $O/scratch.pt --device cuda --no-compile"
PYTHONUTF8=1 PYTHONPATH="$W" timeout --signal=TERM --kill-after=60 "$LIMIT" "$PY" -u scripts/match_vs_uci.py \
  --engine-a "$ENG" --engine-b "$ENG" --label-a puct --label-b gumbel \
  --nodes <N> --games <2 × pairs> --openings "$O/openings_<book>.txt" --openings-offset 0 --openings-limit <pairs> \
  --max-plies 600 --draw-rule threefold --syzygy-adjudicate-path "$TB" \
  --option-a UseVL=true --option-a VLGather=32 --option-a VLStopAtPending=true --option-a PUCVPendingMode=virtual-mean \
  --option-a VLossWeight=<1 or 0> --option-a SyzygyPath="$TB" --option-a Threads=2 \
  --option-b Topk=16 --option-b CScale=1.0 --option-b CScaleRoot=-1 --option-b CVisitRoot=-1 --option-b QVisitExpRoot=99 \
  --option-b VLossWeight=1 --option-b RepetitionDraw=in_tree_twofold --option-b SyzygyPath="$TB" --option-b Threads=3 \
  --games-out "$D/games.jsonl" --pgn-out "$D/match.pgn" --move-log-out "$D/moves.csv" --info-log-out "$D/info.jsonl" \
  > "$D/match.log" 2>&1
"$PY" "$O/gpf_read.py" "$D" <N> <pairs> <floor> pucv <options A> gumbel <options B> > "$D/read.json"
```

The reader is the first match's reader with the per-move counts, seconds per move, the wall-limit rule and the checks
added; the launcher is the first one cut to one net. A cell that dies is UNREAD and kept; it is played again only after
its directory is moved aside under a dated note here, and never resumed.

**Tested before this registration, without the real engine or a GPU.**

- The reader's rules for a cell ran on copies of the stopped cell's games with invented counts lines. It read the healthy
  copies, gave a cell cut off at 230 of 300 pairs the same estimate as those 230 pairs scheduled alone, and returned UNREAD
  for each of 22 damaged copies.
- `tests/test_gpf_fair_play_scripts.py` runs in CI on the files as they are registered here. A stub in place of the harness
  takes the launcher through every stage and every exit code above: both outcomes of `check2`, a replay that disagrees and
  one that agrees, a cell stopped by `timeout` at exactly 100 pairs (read) and at 99 (unread), and GPU-gate refusals. It also
  pins the pairs by pace, the 35 hours, the gate's bounds and the replay's count. The chain above runs there as it is written,
  retries included, and a TERM to the launcher or to the chain's group must leave no process, with a second start refused.

The smoke is the first time either meets the real engine.

### What the fair test still does not cover

- The confounds of the first match that are not about batching stand: tree reuse, untuned PUCT constants, the two
  repetition rules, tablebase probing, one net snapshot, deterministic play
  ([Confounds and limits](#confounds-and-limits)).
- Closeness to one-node-at-a-time PUCT was measured on fresh trees. In games the tree is carried between moves.
- The same batching exists at every node count of the default `UseVL` search. How much it costs at thousands of nodes,
  where the batches are a small part of the tree, has not been measured.

## Question

With one net on both sides, does the UCI engine's PUCT search score as well as its Gumbel search when both get the
same number of nodes per move, at 256 and at 400?

- **It answers**: the playing strength of our two search implementations, as the UCI engine runs them, at these two
  node counts, for the two nets below.
- **It does not answer** whether PUCT self-play would train a net as well as Gumbel self-play (the Gumbel paper's
  claim, and step 3b of the plan). The PUCT side here has no root noise, no move temperature and no policy target; it
  only chooses moves. It also says nothing about a PUCT with tuned constants, about search without tree reuse, or
  about strength against an outside engine.

## What this run tells the plan's gate

The plan starts step 3b (building a PUCT collector) only if step 2 adopts the deeper collection, step 3a "does not
show PUCT clearly weaker", and the owner confirms the build. This record fixes how that phrase is read, before any
game:

- It is read on the two scratch-net cells only, S256 and S400. Those are the cells with the net and the Gumbel
  shape a collector would replace.
- PUCT is **clearly weaker** if the upper bound of PUCT − Gumbel is below −25 Elo at both 256 and 400 nodes.
- In every other outcome, including an UNREAD cell, this run does not close the gate.
- The SL-base cells and SC are reported and gate nothing.

This record alone never starts step 3b; the plan's other two conditions stand. The launcher writes the reading to
`$O/gate.json` as `PUCT CLEARLY WEAKER` or `NOT CLEARLY WEAKER`.

## What the code does

Read at `1cc654cb8`; main at `acfa27629` has the same `scripts/match_vs_uci.py`, `chess_anti_engine/uci/`,
`chess_anti_engine/mcts/` and gate. If the launch pin differs in those, the launch note lists the changed files and
the smoke decides.

| Point | Fact | Where |
|---|---|---|
| Search choice | `UseVL` false (default): classic Gumbel, path `gumbel`. `UseVL` true: batched virtual-loss PUCT, path `pucv`, **only if** the evaluator has the two-slot asynchronous interface; otherwise the option is accepted and classic Gumbel runs | `uci/search.py` `_build_pucv`, `realized_search_path`; `uci/engine.py` `_paths_named_by` |
| Node limit | `go nodes N` sets only a node bound, no clock. Each move asks for one chunk of `min(ChunkSims 2048, N)` simulations. The reported node count is the simulations completed for that move, not the size of the tree. A move reports fewer than N only in the cases listed under [Moves below N nodes](#moves-below-n-nodes) | `uci/time_manager.py` `limits_from_go`; `uci/search.py` `run`, `_run_one_chunk` |
| PUCT batches | `N` simulations in batches of `VLGather` (default 512, range 32–4096). The default makes 256 or 400 nodes **one batch**: every descent is chosen before any value returns. At 32 a move is 8 batches at 256 nodes and 13 at 400. Two batches are in flight at a time, so a batch is chosen without the previous batch's values | `mcts/puct_vl.py` `_run_pipelined` |
| Gumbel batches | One sequential-halving schedule of `N` simulations. With `MinibatchSize` 0 (default) a batch holds up to a whole halving round, so about four or five batches a move at these counts, plus early flushes when two descents meet | `uci/search.py` `_run_gumbel_chunk_inner`; `mcts/_mcts_tree.c` `gss_step` |
| PUCT constants | lc0 defaults: `CPuct` 1.75, `CPuctFactor` 3.89, `CPuctBase` 38739, `FpuReduction` 0.33, root first-play *reduction* 0, so an unvisited root move starts at its parent's value and not at 0 (corrected 2026-12-19; the entry said "root first-play value 0"), `VLossWeight` 3; plays the visit leader | `mcts/gumbel.py` `PLAY_PUCT_DEFAULTS`; `uci/search.py` `_build_pucv` |
| Gumbel play shape | `c_scale` 0.025, `c_visit` 50, log root (`c_scale_root` 7, `q_visit_exp_root` −1, `c_visit_root` 900), 32 candidates, `VLossWeight` 3, no root noise, temperature 0; plays the halving survivor. Tuned on SL-era nets at about 8,000 nodes | `mcts/gumbel.py` `PLAY_SEARCH_DEFAULTS`; `mcts/search_options.py` |
| Tree reuse | Both searches keep the subtree across moves of a game and drop it at `ucinewgame`. No option switches it off | `uci/engine.py` `_sync_tree_root`; `uci/search.py` `advance_root` |
| The harness | One game at a time, two engine processes, no random numbers. Game `i` gives seat A White when `i` is even and uses opening `i // 2`. It sets options in command-line order, refuses an option the engine does not advertise, then waits for `readyok`. It sends `ucinewgame` before each game and `go nodes N` for each move. It has its own GPU gate; the engines are not gated | `scripts/match_vs_uci.py` `_game_schedule`, `_set_options`, `_open_warm_engine`, `main` |
| What it banks | One row per finished game (opening index and position, colours, result, per-move node counts), a per-move CSV (move, nodes, time, score), a PGN. No `info string`, no search path | `scripts/match_vs_uci.py` `MoveRecord`, `main` |
| Loading a net | A file or a directory; the architecture comes from the file's embedded `arch`, and the load must then be complete. A scratch generation's `train/model_avg.pt` is `{"model", "arch"}`, the format the loop reads back with the same function | `uci/model_loader.py`; `simple_rl/weight_average.py` `write_average`; `simple_rl/learn.py` `load_arch_config` |

The two engine processes share the GPU by taking turns: each loads its own copy of the net, the harness asks one
engine at a time, and pondering is off.

## Nets

| Role | File | SHA256 |
|---|---|---|
| scratch | the playing average (`train/model_avg.pt`) of the newest sealed generation of the scratch main line when the smoke starts: VM's generation 351 if VM reached its end seal | read from that generation's `train/manifest.json`; written in the launch note before the smoke |
| SL base | `sl_base.pt` (embed 512, 16 layers, 61,444,448 parameters) | `a39f900c944477c4ecf7f56cf0e1a6dd9486b67e5c2abb00973254e4bb6749b0` |

The UCI engine has run the SL base before ([GPU-window measurements](2026-12-03-uci-gpu-window-measurements.md)). No
record on main shows the UCI engine starting with a scratch net (256 wide, 8 blocks). The loader accepts the file
by the code above; the engine start is first observed in the smoke. A net whose smoke fails is not run: its cells
are UNREAD and the other net's cells still run.

## Cells

Seat A is listed first; the estimate is always A minus B.

| Cell | Net | Nodes | Seat A | Seat B | Opening pairs | Role |
|---|---|---:|---|---|---:|---|
| S256 | scratch | 256 | PUCT | Gumbel, the scratch loop's shape | 500 | verdict, gate |
| S400 | scratch | 400 | PUCT | Gumbel, the scratch loop's shape | 500 | verdict, gate |
| B256 | SL base | 256 | PUCT | Gumbel, the engine's default play shape | 300 | verdict |
| B400 | SL base | 400 | PUCT | Gumbel, the engine's default play shape | 300 | verdict |
| SC | scratch | 256 | Gumbel, the scratch loop's shape | Gumbel, the engine's default play shape | 250 | reported only |

**Options per seat.** Everything not listed is the engine's default and equal on both seats.

| Seat | Options, in this order |
|---|---|
| PUCT | `UseVL=true`, `VLGather=32`, `SyzygyPath`, `Threads=2` |
| Gumbel, default play shape | `SyzygyPath`, `Threads=3` (`Threads=4` as seat B of SC) |
| Gumbel, scratch loop's shape | `Topk=16`, `CScale=1.0`, `CScaleRoot=-1`, `CVisitRoot=-1`, `QVisitExpRoot=99`, `VLossWeight=1`, `RepetitionDraw=in_tree_twofold`, `SyzygyPath`, `Threads=3` |

- **`VLGather` 32** is the smallest value the option takes and the only PUCT setting registered. No gather value has
  a strength measurement on record: the path is marked experimental
  ([search paths](../search_and_encode_paths.md)), and its recorded numbers are speed readings near the default. Tests
  already run small gathers, so the default is not the only value exercised, and no second PUCT setting is added. The
  default 512 is not registered because at these node counts it is a single batch.
- **The scratch net's Gumbel seat uses the scratch loop's shape**, not the engine's default: 16 candidates,
  `c_scale` 1.0, `c_visit` 50 (already the default), one linear value transform at root and below, virtual-loss
  weight 1 and the in-tree twofold rule. These are the values the loop collects with and every scratch match plays
  with. **This departs from the plan's wording**, which says the UCI Gumbel "uses the play shape". The default play
  shape was tuned for the SL base at about 8,000 nodes and has never searched a scratch net, and `mcts/gumbel.py`
  records that lowering `c_scale` at 256 simulations hurt. A PUCT collector would replace the loop's search, so that
  is the reference. Cell SC shows how much the choice matters.
- **`Threads` is a label.** The engine stores and echoes it and no search reads it (`uci/engine.py` `_set_threads`).
  Its reply names the search path the engine will run, and the distinct values tie each reply to its seat.
- **Equal on both seats**: the engine command line (same net file, `--device cuda`, `--no-compile`), node count,
  `SyzygyPath`, `Hash`, `MaxBatch`, `ChunkSims`, pondering off, `MultiPV` 1.
- **`--no-compile`**: at fixed nodes, compilation changes speed, not moves. An empty compile cache cost 103–131 s
  per batch shape for about 15 shapes in the 12-03 measurements, more than the harness's start limit, and scratch
  matches already run uncompiled.

## Proof of search

### At engine start

The harness records no search path, so the proof is the engine's reply to each option. python-chess sends the options
and at once sends `isready`. The engine answers `uci` at once and holds every later command until the net is built
(`uci/__main__.py`, the command loop), so every reply arrives while python-chess waits for `readyok`, and
python-chess writes each one to the match log as
`<UciProtocol (pid=…)>: Unexpected engine output: 'info string …'`.

Three things this depends on are pinned:

- **python-chess 1.11.2 exactly.** That version sends the options in the order given and logs a line it does not
  expect at warning level. It also sends no option whose value equals the engine's advertised default; every
  registered value differs from its default. The launcher refuses any other version.
- **UTF-8.** The replies contain a dash. The launcher sets `PYTHONUTF8=1`, and the reader's patterns do not name
  the dash, so an escaped or replaced dash does not fail a cell.
- **Standard error in the log.** The lines exist only because the harness's standard error is redirected into
  `match.log`.

Checked on a stub engine with python-chess 1.11.2, not yet on the real one: the ledger entry of 2026-08-03 found no
engine `info string` in 74 older match logs. The smoke is the first real observation, and a net whose smoke lacks
the lines is not run.

A cell counts only if its log holds, once per seat that sets the option:

- `info string Threads set to 2 … the search path is path=pucv ` for the PUCT seat and
  `info string Threads set to 3 … the search path is path=gumbel ` for the Gumbel seat (`4` for seat B of SC), and
  exactly two lines naming a search path. The path is read from the installed search objects, not from the option.
  `Threads` is sent last, after every option that can rebuild the search.
- `info string UseVL on (gather=512; requires a 2-slot async evaluator)` and a bare `info string VLGather set to 32`
  (off the PUCT path the engine appends `NO EFFECT on the live search (path=…)`).
- A bare `set to` line for every other registered option (`QVisitExpRoot` adds that it reaches the live search).
- `info string SyzygyPath loaded from …` from both engines.
- No engine line that refuses a value, calls an option inert, or reports a fault or a fallback (the pattern is in the
  reader).

### Moves below N nodes

The start-time proof says nothing about a search that fails inside a game. What follows is from reading the code,
not from an observed fault. A search that raises inside `go` answers with a fallback move, prints `info string`
lines, and logs `search failed; playing the fallback move` with its traceback at error level on its stderr
(`uci/engine.py`, the search-error branch of the search phase). python-chess parses the `info string` lines as
search output and does not log them, and the harness does not bank them. What the harness banks for the move
depends on when the search raised:

- **Before any `info … nodes` line of that `go`.** No line with a count follows: the line `_publish_bestmove` adds
  for a replaced answer carries neither a score nor a node count. The harness banks an empty node field, and the
  node rule below fails the cell.
- **After such a line.** python-chess keeps the last node count and the last score it parsed in that `go`, and the
  harness banks them beside the fallback move (a test of the engine shows the sequence: a line with `nodes 64` and
  a score, a raise, then a line naming only the fallback move). The search prints its closing line, which carries
  the full N, before it returns, and an in-search line at most once a second. So a raise after the closing line
  banks **exactly N**, and a raise in a later batch of a `go` longer than a second banks **a partial count with
  that line's score**. The node rule passes the first on both seats. It fails the second on the PUCT seat, and on
  the Gumbel seat unless that score is exactly 0 or a proven one.

So the node rule does not catch every fault, and the reader has a second check: **an error line on an engine's
stderr fails the cell.** python-chess 1.11.2 copies every line an engine writes to stderr into the harness log as
`stderr >> …`, and the reader fails a cell whose log has such a line at error or critical level, or a traceback.
It reports the number of copied stderr lines and the first ten.

After three fallback moves in a row the engine marks itself unhealthy and rebuilds at the next game boundary
(`_UNHEALTHY_FALLBACK_STREAK`); what that writes to the log has not been observed.

Every move of every game is also replayed by the reader (python-chess, no torch) from the PGN and the per-move CSV,
and every move below N nodes must be one of these. The two seats differ:

| Kind | Nodes | Seats | The code | The reader accepts it when |
|---|---:|---|---|---|
| Mate in one | 1 | both | a mating move is played before any search (`uci/search.py` `_try_immediate_checkmate`) | the move played is checkmate |
| Tablebase root | 1 | both | the tables answer a root of at most six men (`_try_tb_root_bestmove`) | the position has at most six men and no castling rights |
| Forced move | 0 | Gumbel | a sole legal move is returned without simulating (`mcts/gumbel_c.py`), and the node-bounded search stops with `no_progress` | the position has exactly one legal move |
| Proven root | 0 to N − 1 | Gumbel | sequential halving stops as soon as the root is proven won, drawn or lost (`mcts/_mcts_tree.c` `gss_begin_round`); the kept tree can carry the proof into the next move | the banked score is a mate score or ±41890 (the engine's score for a proven win or loss); or it is exactly 0 with at least one node (a draw proven in this search); or it is exactly 0 with zero nodes and the same seat's previous move in the game carried a proof (a carried proof). The previous move carried a proof if it was itself below N and a proven root of any of these forms or an unverified zero, or if its score was a mate score or ±41890. A full-N move that merely scored 0 does not start a carried chain |

- **PUCT seat.** PUCT simulates forced and proven roots to the full N. It has no legitimate zero-node move, and its
  only moves below N are the two 1-node kinds. Anything else on the PUCT seat fails the cell.
- **Gumbel seat.** All four kinds. One case cannot be confirmed from the banked output: zero nodes, score exactly 0,
  two or more legal moves, no proof on the seat's previous move. By the code it is a draw proof reached through
  the kept tree from an unproven root; a fault banks this only by raising after the closing line of such a search.
  It has never been observed, so the reader does not accept it freely. It counts it as **unverified zero**, lists
  each one with
  its position, and fails the cell above **one per 100 games** (10 in a 1,000-game cell, 6 in 600, 5 in 500, none
  in a smoke). Every carried chain that does not start from a proof costs one unverified zero, so the cap also
  bounds chains. Each such move can change at most one game.
- **Any other move below N, any move above N, and any move without a node count fails the cell (UNREAD).**
- **At least half of each seat's moves must have run exactly N.**

Two corrections to the first registration, both from the code: a tablebase root answer reports 1 node, not 0, and
the Gumbel seat stops early at a proven root, which the earlier "95% at exactly N" rule did not name. The
classes follow from reading the code and have not been observed; the smoke prints each seat's count and share of
every kind, and is their first reading.

The share of opening pairs whose two games are move-for-move identical is a further check: two engines running the
same deterministic search with the same net would repeat each pair exactly.

**What this does not prove.** The path line is taken at start; inside a game the proof is the node rule above, not
a statement of the path. The realised gather is inferred from the bare `VLGather` line; no output states it.

The fault check rests on two things read from the code and never observed: that a search that raises logs at
error level on stderr, and that python-chess copies stderr into the log. The engine also logs warnings on
stderr, so a run without a fault may show stderr lines. Only a line at ERROR or CRITICAL level, or a traceback,
fails a cell; warnings are reported and decide nothing. The smoke's stderr line count is the first observation of
the copy: a count above zero shows it works, and a count of zero shows nothing either way. The engine's stderr
handler drops a line when the pipe is full. If the copy failed, what remains is the node rule, and it passes the
two cases named above: a raise after the closing line (exactly N, fallback move), and on the Gumbel seat a raise
after an in-search line whose score was exactly 0 or a proven one.

One answer is not a fault and stays invisible either way: a root the search proves solved without finding the
move that proves it. The engine then plays one of the root's own candidates, or the fallback, and prints only an
`info string` (`search incomplete`). It banks no node count, and fails the cell, unless an in-search line came
first; then it banks that line's count and score like any other move. None of this has been observed.

## Commands

The launcher and the reader are banked beside this record and checked by hash:

| File | SHA256 |
|---|---|
| [`gp.sh.txt`](source/2026-12-18-uci-gumbel-vs-puct-play/gp.sh.txt) | `ef9f504845325e191233ddff71bdb1b367145da306e854183752638f9b15f707` |
| [`gp_read.py.txt`](source/2026-12-18-uci-gumbel-vs-puct-play/gp_read.py.txt) | `b346dc209a98e3ffc4db7bd77faf8602349b6d870e4e02929594ba8e3656b8aa` |

`W` is a clean detached worktree at `PIN`, the main commit that merges this record or a later one named in the launch
note, with both native builds verified. `PY` is the CPython 3.10 interpreter the scratch matches use, with
python-chess 1.11.2. `OPEN` is the opening split of the scratch matches (`eval.pgn` `067675c2…a4de`; its
`eval.jsonl`, 4,000 held-out lines, is `1d3d13ed11d669d0b2c7263fbd0bdc35059cbc2bb02d2babb0023159e8b5e325`). `TB` is
the production Syzygy pair. `NET_S` and `NET_S_SHA` are the scratch net and its recorded hash, `NET_B` the SL base,
`O` a new directory outside every bank and every checkout.

```bash
cd "$W" && echo "ef9f504845325e191233ddff71bdb1b367145da306e854183752638f9b15f707  docs/experiments/source/2026-12-18-uci-gumbel-vs-puct-play/gp.sh.txt" | sha256sum --strict -c
cp docs/experiments/source/2026-12-18-uci-gumbel-vs-puct-play/gp.sh.txt "$O.gp.sh"
STAGE=setup bash "$O.gp.sh"    # CPU: copies and checks the nets, the reader and the opening files
STAGE=smoke bash "$O.gp.sh"    # GPU: two games per cell, then the reader; exit 0 only if both nets pass and the coverage is seen
STAGE=run   bash "$O.gp.sh"    # GPU: the cells of every net that passed, in table order, each read as it ends
```

Each cell is one harness process, with `ENG` the same string for both seats and `LIMIT` its wall limit in seconds:

```bash
ENG="$PY -m chess_anti_engine.uci --checkpoint $O/<net>.pt --device cuda --no-compile"
PYTHONUTF8=1 PYTHONPATH="$W" timeout --signal=TERM --kill-after=60 "$LIMIT" "$PY" -u scripts/match_vs_uci.py \
  --engine-a "$ENG" --engine-b "$ENG" --label-a <A> --label-b <B> \
  --nodes <N> --games <2 × pairs> --openings "$O/openings_<book>.txt" --openings-offset 0 --openings-limit <pairs> \
  --max-plies 600 --draw-rule threefold --syzygy-adjudicate-path "$TB" \
  --option-a <…> --option-b <…> \
  --games-out "$D/games.jsonl" --pgn-out "$D/match.pgn" --move-log-out "$D/moves.csv" > "$D/match.log" 2>&1
"$PY" "$O/gp_read.py" "$D" <N> <pairs> <path A> <options A> <path B> <options B> > "$D/read.json"
"$PY" "$O/gp_read.py" coverage "$O"/smoke/<passing cells>/read.json > "$O/smoke/coverage.json"   # after the smoke
"$PY" "$O/gp_read.py" gate "$O/readings/S256.json" "$O/readings/S400.json" > "$O/gate.json"   # after the last cell
```

Every refusal of the launcher prints its reason. `smoke` and `run` may be started again after a stop: a cell that
has a reading is skipped and never replayed, and a cell directory left without a reading stops the launcher with a
message, because a cell is never resumed.

**Openings.** `setup` writes four files from `eval.jsonl` by row number, each checked by hash: rows 0 mod 8 for the
256-node cells (500 lines), 4 mod 8 for the 400-node cells (500), 6 mod 16 for SC (250), 2 mod 800 for the smoke (5).
The file is sorted by move text, so a spread sample covers the whole book and a leading block would not. The four
sets are disjoint, and every line ends in a different position. The SL-base cells use the first 300 lines of the
same files, so the two nets share openings. Each opening is played once per colour; both engines are deterministic,
so the opening is the only source of variation and a repeated opening would add nothing.

**Smoke.** One pair per cell on its own opening, at most one hour a cell. Per cell it must show the gate line,
every proof line, the options as registered, and the node rule above with no unverified zero. It prints each
seat's count and share of every kind of move, and seconds per ply. Its games are never counted. A net passes only
if every one of its cells passes (scratch: S256, S400, SC; SL base: B256, B400); `run` plays only the nets that
passed. The coordinator copies each cell's smoke reading into the launch note before `run`. A threshold changes
only by a dated amendment before any counted game.

**Smoke coverage.** Ten games may not contain the three behaviours the node rule rests on. So before `run`, the
smoke's per-kind counts must show all three, counted over the cells that passed:

- at least one **proven Gumbel move**: a move of kind `proven` on a Gumbel seat;
- at least one **decisive ending on the PUCT seat**: a game that ended in checkmate in a cell with a PUCT seat. The
  PUCT seat played through it as the mating or the mated side, at roots a Gumbel seat would have stopped on;
- at least one **PUCT move at the full N with a proven score**: a move on a PUCT seat that ran exactly N and whose
  banked score is a mate score or ±41890. It shows PUCT simulating a proven root to N, which the checkmate alone
  does not.

The launcher prints `== smoke coverage:` with the three counts and `SEEN` or `NOT SEEN`. If it is `NOT SEEN`, the
smoke exits 1, `run` refuses, and the smoke is lengthened by a dated amendment before any counted game.

## Deciding yardstick

Per cell, the reader takes the game log, forms one score per opening pair (the mean of seat A's two results), and
reports the mean, its standard error from the sample variance over pairs (n − 1), and the interval mean ± 1.96 SE
with each end mapped to Elo by −400·log10(1/s − 1). This is the harness's own estimator (`_score_ci`, which clusters
by opening position); the reader recomputes it from the banked rows, and a cell whose two intervals differ at the
printed three decimals is invalid.

Verdict words for the four verdict cells, PUCT minus Gumbel, tested in this order:

- **PUCT WEAKER**: the upper bound is below 0.
- **PUCT STRONGER**: the lower bound is above 0.
- **CLOSE**: the interval lies inside ±25 Elo.
- **NOT RESOLVED**: anything else.
- **UNREAD**: the cell is missing, invalid, stopped at its wall limit or not started. UNREAD is not a result.

An interval that excludes zero and also lies inside ±25 carries both facts: the reader prints
`PUCT WEAKER AND INSIDE 25` (or `STRONGER`), and both as separate fields. PUCT WEAKER alone does not close the
plan's gate; that needs the [gate rule](#what-this-run-tells-the-plans-gate). SC is reported with its interval; the
word the reader prints for it is not a verdict.

**Expected precision.** Scratch direct matches gave a pair standard deviation near 0.33 (±15.9 Elo over 800 pairs,
[VGM](2026-12-17-rl-scratch-sqrt-weighting-match.md)), SL-base matches near 0.24 (±10.5 over 1,000 pairs,
[SLP](2026-12-17-rl-slp-sl-base-scratch-recipe.md)). That gives about ±20 at 500 pairs and ±19 at 300. Both figures
come from matches with move temperature 0.1 between different nets, so the real intervals may differ; cells are not
resized afterwards. At ±20 a true difference of about 29 Elo is found four times in five, and CLOSE can only be
reached when the estimate is within about 5 of zero. The gate's "clearly weaker" needs an estimate near −45 or
lower at both node counts. A difference of about 8 Elo does not matter to the plan.

## Validity

A cell is valid only if all of these hold; the reader checks each one and names any that fail:

1. Exit code 0. Exactly one gate line, `gpu_gate: match_vs_uci: OK`: no override, no inherited pass. No resumed or
   aborted game.
2. The header shows identical command lines for both engines with `--no-compile`, the node count on both seats sent
   as `go nodes`, the registered number of games, 600 plies, `threefold`, tablebase adjudication by
   `rule50_match_v1`, and each seat's options exactly as registered with `SyzygyPath` equal to the adjudication path
   and `Threads` last.
3. Every line under [At engine start](#at-engine-start).
4. Every game of the schedule is present once, on distinct openings. No game ended on an illegal or null move. At
   most 1% of games ended at the ply limit (scored as draws).
5. The node rule under [Moves below N nodes](#moves-below-n-nodes), on each seat. The game log, the per-move CSV
   and the PGN must agree on every move and node count.
6. At most 10% of pairs are move-for-move identical.
7. The harness's printed score interval equals the reader's.
8. No error-level line and no traceback from an engine's stderr in the harness log
   ([Moves below N nodes](#moves-below-n-nodes)).

A cell with fewer games than its schedule gets no estimate at all: the reader writes UNREAD with its reasons and
computes nothing further. A cell whose files the reader cannot parse (a row cut off by a stop, for example) reads
UNREAD with the parse error as its reason.

Reported with every cell, deciding nothing: W/D/L, pair-score counts, terminations, mean plies, seconds per game
and per ply, each seat's count and share of every kind of move, and any other engine line in the log.

## Budget, order and recovery

- **No recorded speed.** No record gives games per hour for UCI matches at a few hundred nodes. The nearest reading
  is the compiled SL base under classic Gumbel: `go movetime 100` searched a median 366 nodes in 65 ms. The harness
  plays one game at a time. A rough guess is 6–10 s a game for the scratch net and two to three times that for the SL
  base, so 3,700 games could take 10–15 hours.
- **Projection.** A cell's projected time is its smoke's seconds per ply × 160 plies × its games. The 160 is an
  assumption; two smoke games do not measure game length.
- **Cap: 16 hours of play.** Cells run in table order. Time used is the wall time of every cell handled so far,
  reruns and gate waits included. A cell whose projection is more than what is left is not started and is UNREAD;
  every later cell is tested the same way against what is left. If the smoke projects more than the cap for the
  four verdict cells, the remedy is a dated amendment before `run` (fewer pairs, or parallel shards under one gate
  pass), not a change at launch.
- **Hard stop.** A cell's wall limit is twice its projection, or what is left of the 16 hours if that is less. It
  is recomputed before every start, so no start is allowed past the cap. A cell that reaches its limit is stopped,
  is UNREAD and is not rerun; later cells are still tested. Away from the cap the limit is hit only by an average
  above 320 plies a game or a slowdown of more than twice the smoke's rate. The stop signals the harness and can
  take up to a minute more; its two engines exit when their input closes, unless one of them is what hung. An
  engine left behind shows as gate refusals on the next cell: after ten minutes the launcher stops with its
  message and can be started again once the process is gone. The launcher does not count the time of a cell during
  which the launcher itself was killed; the dated note that moves that directory aside states it.
- **Disk**: under 2 GiB.
- **GPU**: the harness's own gate must pass with no bypass flag or variable; the launcher refuses to start with one
  set. Nothing else may use the GPU while it runs: not the live run, not a collect, not another match. A refusal
  before the first game is not an attempt: its log is kept under `$O/refused` and the cell is tried again every 20
  seconds for ten minutes. After that the launcher stops with a message and can be started again.
- **Recovery.** Nothing is trained and nothing is rolled back. A cell that dies after its first game is kept and
  played whole once more in a new directory; it is never resumed or pooled. The rerun starts only if the cell's
  projection still fits in what is left of the cap, with its wall limit recomputed from what is left then;
  otherwise the cell is UNREAD. Each cell is read once, when it ends.

## Confounds and limits

- **Tree reuse.** A move's N nodes are added to the subtree kept from the previous move, by a search-dependent
  amount. The scratch loop searches a fresh tree every move, so a result here does not transfer one-to-one to
  collection.
- **Batching differs, and neither is the loop's.** PUCT gets 8 or 13 value updates a move; Gumbel gets about one
  per halving round, because the Gumbel seat keeps `MinibatchSize` 0, the engine's batching. The loop's collector
  batches across many games at once. None of them is the one-simulation-at-a-time search of the paper.
- **Virtual-loss weight.** The PUCT seat runs the default weight 3. In the scratch cells the Gumbel seat runs 1,
  the loop's value; in the SL-base cells both run 3.
- **Untuned PUCT.** Its constants are lc0's, never tuned on either net. The Gumbel seats use shapes each net has
  history with. A PUCT WEAKER reading is about this PUCT.
- **The scratch cells are not the plan's "play shape".** They compare PUCT with the loop's Gumbel shape run inside
  the UCI engine. SC measures the gap to the default play shape at 256 nodes only.
- **Rules the PUCT descent cannot change.** It keeps the any-twofold repetition rule, while the scratch Gumbel seat
  uses the in-tree rule. With tablebases, PUCT probes leaves only at halfmove clock 0 and Gumbel at any clock
  (`mcts/puct_tb.py`, `uci/tb_leaf.py`). Both are part of the implementations being compared.
- **Forced and proven roots.** Gumbel returns a forced move without simulating and stops at a proven root; PUCT
  simulates both to N. In those positions the kept trees grow differently.
- **Deterministic play.** One game pair per opening; the interval covers the book, not seeds. Two nets, one
  snapshot each.
- **UCI Gumbel is not the loop's search**, even with the loop's shape: temperature 0 instead of 0.1, tree reuse,
  the engine's tablebase probe.
- **The gate reads two cells.** Each has its own ±20 or so; requiring both below −25 makes a false "clearly
  weaker" unlikely and a missed one likely for a true gap under about 45 Elo.
- **Gate mode trusts the paths it is given.** The reader checks each reading's seat labels and node count, not its
  net. That the two readings are the scratch cells rests on the fixed paths the launcher passes; run by hand on
  other files it proves nothing.
- **The smoke coverage is a floor.** One proven Gumbel move, one checkmate and one full-N PUCT move with a proven
  score show that the kinds occur and are read as registered; they do not show how often each occurs in a counted
  cell.
- **A search fault is caught by two checks, neither observed on a real fault.** The stderr check depends on
  python-chess copying the engine's error line into the log. Without it, the node rule misses a fault that keeps a
  full count or, on the Gumbel seat, a partial count with a score of exactly 0 or a proven one
  ([Moves below N nodes](#moves-below-n-nodes)). A solved root with no witness move is not a fault and is not
  flagged.

## Prior evidence

- **Ledger, 2026-07-24, "256-sim Gumbel-vs-PUCT progress diagnostic"**: offline, on two old production nets at 256
  simulations. PUCT-minus-Gumbel expected regret of the search target against deep Stockfish was +11.64 cp
  [+5.27, +18.21] on the newer checkpoint and +5.26 [−3.99, +13.51] on the older. PUCT's top-visit move against the
  Gumbel target's top move was −6.93 cp [−14.25, +0.48] on the newer and −13.86 [−26.55, −3.07] on the older, so the
  move PUCT would play was not worse. Its visit target was much flatter (entropy 1.22–1.25 nats against 0.20–0.22).
  The entry scored search outputs on a frozen position set through the audit script's PUCT option of that time, not
  the UCI engine's batched PUCT, and no game was played.
- **[Evaluation protocol](../eval_protocol.md)**: PUCT was retired from self-play and matches on 2026-11-14 and is
  refused at every boundary that took it; the UCI engine's PUCT paths are separate and unchanged.
- **[Search paths](../search_and_encode_paths.md)**: classic Gumbel is the only strength-validated UCI path.
- **Ledger, 2026-08-03**: the harness "configures no logging; engine stdout is consumed by python-chess's UCI
  protocol and never persisted", and a fallback move shows in a match only as `nodes == 0`. That described the
  engine of that date; at the read pin a faulted search banks no node count or the last one it printed (see
  [Moves below N nodes](#moves-below-n-nodes)). The gap this record works around was already known.

## The gap and the change that would close it

*2026-12-19: part of this exists since PR #2054. `--info-log-out` banks each move's last `info string`, and the fair
PUCT seat prints its batch counts there ([amendment](#what-must-be-seen-for-a-cell-to-count)). The rest is still not
made.*

Not made here. In `scripts/match_vs_uci.py`: after the options and before the first game, and again after the last,
send the engine's `searchconfig` command and write the returned lines per seat beside the game log, with
`--expect-path-a` / `--expect-path-b` refusing a start on the wrong path; send `debug on` and store each move's
chunk line (path, chunks) in the per-move CSV; and store each move's last `info string`, which names a fallback or
an incomplete search. The engine already prints all three. With that, the start-time proof becomes a per-move one,
the unverified-zero case disappears and the `Threads` label is no longer needed.
