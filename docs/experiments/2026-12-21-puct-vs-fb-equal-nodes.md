# 2026-12-21 · PF · Does our PUCT play stronger than FB at equal nodes, at 100 and at 256?

**Registered before any game. Started on 2026-12-21 and stopped in its first counted cell, which is UNREAD; the replay, with
several games at a time, is registered in [Amendment 1](#amendment-1-2026-12-21-p_100-was-stopped-and-is-unread-the-replay-plays-several-games-at-a-time)
and not launched.** A coordinator who did not write this record reviews it, merges it and starts it. It trains nothing, changes no
setting of any run and builds no collector. It plays PUCT only as a *player*.

## Amendment 2 (2026-12-29) · Preserve PUCT's draw rule on replay

The stopped run used `any_twofold` in PUCT and `in_tree_twofold` in FB. PUCT used to enforce its rule internally.
With [#1581](https://github.com/jjoshua2/DeepFin/issues/1581) addressed in UCI, both engines default to
`in_tree_twofold`. Leaving PUCT's option implicit would change its search on a second occurrence from game history.

The shared engine command now includes `--repetition-draw any_twofold`. PUCT keeps that setting. FB overrides it with
`RepetitionDraw=in_tree_twofold` as before. This preserves both [option strings](#the-two-seats) and the startup replies.
If FB's requested value were already the default, python-chess 1.11.2 would skip that command and the registered reader
would reject the match for a missing reply.

Use a PIN that includes this amendment and rebuild the extensions. The difference in draw rules remains a confound.
No games were played for this amendment. The stopped games stay unread and the smoke comparisons, 50-game check and
decision rules stand.

Amendment 1 launcher SHA256 was `476ae414491c861d41351c93c955246fecb6dad340e7da0ca7e112132a35b3b6`.
The [commands](#commands) list the revised hash.

## Amendment 1 (2026-12-21): `P_100` was stopped and is UNREAD; the replay plays several games at a time

Registered before any game of the replay. The books, the two seats' option strings, the net, the node counts, the pairs, the
floors, the wall limits, the thresholds, the futility rule, the reader and the deciding command are the ones above. The code under
the seats is newer: the replay runs at a new PIN, and since `e0f9bc491` the tree (`_mcts_tree.c`), the encoder, the two extensions
for LC0 planes and tablebases, `inference.py` and `tablebase.py` have changed. The engines load all of these, and the harness
adjudicates with the last. [A free check](#the-stopped-runs-games-again-a-free-check) covers them.

**What happened.** PF was started at 18:24 on 2026-12-21. Both smokes read SMOKE OK. `P_100` began at 18:34 and was stopped by the
coordinator at 19:44 (TERM, exit 143), with 50 of its 400 games in the log, to give the GPU to run VP.

- **The cell is UNREAD and stays so.** It was ended by hand, below its floor of 100 pairs, and the launcher wrote no
  reading of it. The stopped cell is never read as a result: it enters no verdict, no pool and no comparison of scores.
- **One running score was seen.** While looking at the pace, the coordinator saw the harness's progress line once, after about 33
  games: PUCT's running score was 0.485. The coordinator decided to stop on time alone.
- **Why this is no second chance, and why the books stay.** Both searches are deterministic, so the same book replays the same
  games. The 25 stopped pairs are not thrown away for a new draw: they are the first 25 pairs of the replay, and count there. The
  free check below tests exactly this. New openings would be the weaker choice, a new sample drawn after a score was seen; and only
  205 unused lines are left for 300 pairs.
- **The pace was the reason.** The 50 games took 81 s each (96 plies; FB 1.16 s and PUCT 0.57 s a searched move). That is 9 hours
  for the cell, past its limit of 8; this record had expected 2.6. The card was about 6% busy.

**Why a move took so long: every network call costs the same processor time, whatever it holds.**

| Cell | Seat | Calls a move | Seconds a move | ms a call |
|---|---|---:|---:|---:|
| SB `P_256`, 2026-12-20 | F | 7 | 0.143 | 20 |
| SB `P_256`, 2026-12-20 | PUCT | 28.9 | 0.599 | 21 |
| PF smoke `S100` | FB | 28 | 0.981 | 35 |
| PF smoke `S100` | PUCT | 14.1 | 0.524 | 37 |
| PF smoke `S256` | FB | 61 | 2.531 | 41 |
| PF smoke `S256` | PUCT | 26.8 | 1.081 | 40 |

- PUCT's calls hold 7 to 10 positions and FB's hold the few of one halving rep, at the same price. So FB is slow because it makes
  many calls, not because its calls are small.
- **The time is spent on the processor.** Over 100 s of `P_100`, each engine's processor time was 99 to 101% of its search time, on
  one core. It waited for a free core less than 1% of the time. With `--no-compile` one call of this net issues about 900 separate tensor
  operations from Python, 500 of them with a kernel. 162 of those 500 cast a weight to half precision again, on every call.
- **Tonight's factor of 1.8 over SB is the machine's load**: a load average of 25 to 32 on 16 cores slows every core. FB's mean over
  successive games moved between 0.77 and 1.38 s a move, and PUCT's moved with it.
- **The engine in real play does not pay this.** It compiles the net by default, which replaces those operations by one launch of a
  recorded graph; `--no-compile` is this match family's choice. FB's 28 or 61 calls with a compiled net were not timed. The replay
  keeps `--no-compile`, because the seats are registered with it.

**Several slots.** The harness has a new option, `--slots N`: N opening pairs at a time, each slot with its own two engine
processes, in one harness that passes the GPU gate once. The launcher takes the number from `SLOTS`; 1 is the command as first
registered.

- **Strength does not depend on the time a move takes**, because both seats search a fixed number of nodes. The harness refuses
  several slots for a clock, a time a move, or nodes enforced from outside.
- **The engines choose the same moves.** Each engine drops its tree at every new game, FB makes one call at a time, and
  `VLStopAtPending` gathers PUCT's next batch only after the last one has come back. **The smoke checks it on the real engines**:
  after `S100` and `S256` pass, `N100_<SLOTS>` plays `S100`'s pair in every slot at the same time, and `N256_<SLOTS>` plays
  `S256`'s. Each reads SMOKE OK only if every one of its games has the one-slot smoke's moves, node counts and PUCT batch counts,
  move for move. If one differs, the stage fails and no counted cell starts with that number of slots. This was not yet seen on
  the real engines when this was registered; the harness's own tests show it with scripted engines.
- **What these smokes cannot show.** In them every engine plays its first pair, and all play the same one. In a counted cell the
  neighbours play other openings, and an engine has played other pairs before. The free check below covers that.
- **The log is in schedule order.** Both games of a pair are played in one slot, one after the other. A finished game is written
  when every earlier one has been, so at any moment the files hold the first games of the schedule, whole.
- **The reading is GPF's reader, unchanged, once for each slot.** It counts the replies of two engines, so `pf_tool.py slots` gives it
  the whole cell with the log lines of one slot's engines, for each slot in turn. All readings must be valid and equal in
  everything that is not about the engines' own lines; otherwise the cell is UNREAD.
- **What the seconds then mean.** The time readout is measured with all slots busy. It still decides nothing.

### The stopped run's games again: a free check

Registered before the start. The replay plays games that the stopped run has already played, so the two can be compared at no cost.
Compared are, ply by ply, the seat to move, its move, its node count and PUCT's batch counts. **The stopped cell is never read as a
result, here either**: `pf_tool.py repeat` opens only the logs of moves and of counts, not the game log, and prints no result. The
launcher runs it and writes `repeat.json` into the new cell: SAME, DIFFERENT, or NOT COMPARED.

| New | Against the stopped run's | Games | What differs between them |
|---|---|---:|---|
| `S100` | `S100` | 2 | the engine code (PIN); one slot in both |
| `S256` | `S256` | 2 | the same |
| `P_100`, games 1 to 50 | `P_100` | 50 | the PIN and the slots: other games beside it, and engines that have played other pairs |

What follows, fixed now:

- **A difference in a smoke: stop, and find the cause before any counted game.** The launcher ends the smoke stage with exit 1, plays
  no smoke with several slots, and refuses the run stage. What was found goes into a dated note here before the run is started.
- **A difference in `P_100`: its reading stands, and so do the futility rule and the verdict rule, but the run stops before
  `P_256`.** The games are compared as soon as `P_100`'s reading is banked. By then its score is known, so discarding the reading
  for a difference would be the second chance that this record avoids. Stopping before `P_256` discards nothing and does not look at
  who won. If the futility rule plays `P_256` and a game differs, the launcher ends with **exit 9** and writes no decision. It goes on
  only when `STAGE=run` is started with `P_100_NOTE`, the commit that holds a dated note here on the cause. The launcher checks
  that this commit comes after PIN, changes this record, and was named after the outcome that it answers had been shown; it cannot
  check what the note says.
- **The cause is looked for whatever the score is.** If the futility rule ends the run, the launcher ends with exit 0 and writes its
  decision, but the verdict is written here only together with the same dated note, for which the launcher asks. A search for faults
  that is made only while PUCT is still in the running would let the score decide which readings are doubted. A fault that voids
  `P_100` voids it here too, and the verdict is then not final, whatever [Recovery](#recovery) says.
- **The decision says it.** `decision.json`, which the run prints, has beside the word how many of the 50 games differ, 0 included,
  the first different ply of each, and the note after which `P_256` was played. The verdict written here says the same. The word never
  depends on it. If games differ, "the engines choose the same moves" is false, and those are new games on openings for which a
  running score had been seen.
- **Not compared is not a difference, and it also stops before `P_256`.** If the stopped run's files are gone or changed when `P_100`
  ends, the outcome is NOT COMPARED, with exit 9 as above. With the files back, the next start compares them and goes on by itself.
  So the stopped run's directory stays where it is until the verdict.
- **What voids `P_100`: only one of these faults, shown to be the cause.** A wrong net, book, setting or node budget; state carried
  over from one game into another; a slot that got another slot's moves; or a defect of the slots or of the code at the new PIN by
  which a search is not the one that the seat's options and node count ask for. Then the instrument was broken: a dated amendment
  calls `P_100` UNREAD and says what is played again. **Any other difference leaves `P_100` standing with the disclosure**: a tie
  that rounding broke the other way, a change of the engine code that was made on purpose or that corrects a defect of
  `e0f9bc491`, or a difference whose cause is not found.
- **No cause may be looked for in the results.** The search for it uses the moves, node counts, batch counts, options and logs, never
  who won a game or what the score would be without it. First step: the pairs from the first one up to the first that differs once
  more, in one slot at the same PIN, compared by `pf_tool.py repeat`. As in the stopped run, the engines have then played the same
  pairs before. If they repeat the stopped run, that points to the slots; if not, to the engine code.
- The launcher takes the stopped run's directory as `PF1_O`, only reads it, and refuses to start unless its logs of moves and of
  counts have the hashes registered in the launcher.
- **With `SLOTS=1` nothing is compared**, although the code is new then too. The decision says "not compared".

### The wall limit and the number of slots

**The wall limit with several slots.** The rule above, "the complete pairs it finished", would favour short games: with N slots up
to N long pairs are under way at the limit and would be dropped, while short pairs started after them would count. So the harness
keeps the limit itself (`--wall-limit-s`): it starts no pair after the limit and **finishes every pair already started**. Whether a
pair counts is then fixed before its first move, and the pairs played are the first ones of the book. The floors stay at 100 and
50 pairs. `timeout` remains around the harness one hour later as a backstop. If that one ever ends a cell, the cell is UNREAD,
however many pairs it holds.

- In a simulation with eight slots, a limit near the 50th pair and an artificial, strong link between length and score (short
  pairs 0.75, long pairs 0.25), counting all finished pairs reads 5.7 Elo too high, counting up to the first unfinished pair 2.0
  too high, and the rule used here 0.8 too low (simulation error 0.3). With SB's real `P_256` pairs (correlation of score and
  length −0.07) all three are within 1 Elo.

**How many slots: 6, at most 8.** The number is chosen on memory and pace, before the counted cells, never on a score.

- *Memory.* The card held 1.7 GB before the cell and 5.0 to 5.2 GB with its two engines, so an engine takes about 1.7 GB. Six
  slots need about 20 GB and eight about 27 GB, on a card of 32.6 GB of which other programs hold 1.7 to 3.5.
- *Processor.* One engine of each slot is always searching, on a whole core: six slots keep six of the 16 cores busy, eight keep
  eight.
- *Host memory.* Each engine process holds about 1.4 GB of the machine's own memory, so the 12 engines of six slots take about
  17 GB and the 16 of eight about 23 GB. That much must be free beside whatever else the machine runs. Look at it before the start
  and again during `N100_<SLOTS>`, when all engines are open. The 1.4 GB is one reading of `VmRSS` in `/proc/<pid>/status` for each
  of the two engines during the stopped `P_100` (1,422,100 and 1,427,048 kB). `VmRSS` counts library pages that several processes
  share in each of them, so the sums are rather too high.

**The new cost**, if each of six slots keeps the pace of one. That is an assumption; `N100_<SLOTS>` and `N256_<SLOTS>` measure it,
and each prints the hours it means for the cell of its node count.

| Part | One slot | Six slots |
|---|---:|---:|
| smokes | 10 min | 20 to 25 min |
| `P_100` | 4.6 to 9.0 h | 0.8 to 1.5 h |
| `P_256`, only if `P_100` passes the futility rule | 5.0 to 9.4 h | 0.8 to 1.6 h |

The lower figures take SB's 21 ms a call and the higher ones tonight's pace. The wall limits stay at 8 h a cell.

**To run it.** A new directory `O`, and a new PIN: a commit of main that holds this amendment, in a clean worktree with its
extensions built. The other inputs are those of the first launch, with `SLOTS` and `PF1_O` (the stopped run's directory) added:

```sh
export W PIN PY OPEN TB O NETS VO_DECISION GP1 GPF SB_O SB2_O SLOTS PF1_O
STAGE=setup bash pf.sh.txt && STAGE=smoke bash pf.sh.txt && STAGE=run bash pf.sh.txt
```

- The stopped run was made with the launcher `3a4cf0efab24dfc126ec38191c840ad457648a00fafe5758d67c40304cb6a784` and the tool
  `bbc335bde56c1c1200a53ba7f555ef6fdda25ed6ba2d54c2b8382291f3dc07a9`, at PIN `e0f9bc491`. The table under
  [Commands](#commands) gives the files as amended.
- To try another number of slots, set `SLOTS` and start `STAGE=smoke` again: only the two slots smokes of that number are played.
- `P_100_NOTE` is set only after exit 9. The launcher refuses it before `P_100` is read, and it does not count for an outcome of
  the comparison that was not there yet when the stage was started.
- Setup still refuses unless each book has its registered hash. The stopped cell is not among the four directories from which
  the books exclude played lines.
- Tests, all with scripted engines and without a GPU:
  [`tests/test_uci_harness_slots.py`](../../tests/test_uci_harness_slots.py) (the harness) and
  [`tests/test_puct_vs_fb_slots_replay.py`](../../tests/test_puct_vs_fb_slots_replay.py) (this launcher with the real harness and
  GPF's reader).

## Why

- In [SB](2026-12-20-gumbel-search-bench.md#verdict-on-2026-12-20), **FB** (our Gumbel search with a fixed Q scale,
  `q_spread_floor` 2.0, and results returned after every visit to each remaining root move, target batch 1) is the finalist
  by strength. SB2 found nothing better.
- SB's stage 4 played [GP's](2026-12-18-uci-gumbel-vs-puct-play.md) fair PUCT seat against **F** (the floor without the
  target batch) at 256 nodes: **PUCT +127.0 [+83.7, +174.4]**, at 4.2 times the time a move.
- **PUCT − FB at equal nodes has never been measured.** FB − F was +35.2 at 256 and +160.2 at 100 in SB's batched bench, a
  different harness with cold trees, so no figure can be subtracted from the +127. At 100 nodes PUCT − F was never played.
- The number decides one thing: **whether to put a PUCT self-play collector to the owner.** That collector is the owner's
  decision. The design note of 2026-12-21 (C5) ranks it as the fattest right tail on its list (a 20% guess of a gain of at
  least +30) and names this match as its cheapest input.

**Hypothesis.** PUCT's equal-node lead survives the target batch: with one net, PUCT − FB is above zero at both 100 and 256
nodes, by at least +40 at each.

## The two seats

Both seats run in the UCI engine, one engine process each, through GP's harness (`scripts/match_vs_uci.py`), exactly as in
GPF and in SB's stage 4. Seat A is PUCT, seat B is FB; every estimate is A minus B.

| Seat | Options, in this order (`SyzygyPath` is added before `Threads`) |
|---|---|
| **PUCT** (GPF's fair seat, SB stage 4's PUCT seat, unchanged) | `UseVL=true`, `VLGather=32`, `VLStopAtPending=true`, `PUCVPendingMode=virtual-mean`, `VLossWeight=1`, `Threads=2` |
| **FB** (SB stage 4's Gumbel seat, F, plus the target batch) | `Topk=16`, `CScale=1.0`, `CScaleRoot=-1`, `CVisitRoot=-1`, `QVisitExpRoot=99`, `VLossWeight=1`, `RepetitionDraw=in_tree_twofold`, `QSpreadFloor=2.0`, `MinibatchSize=1`, `Threads=3` |

- **PUCT's constants are lc0's defaults, never tuned on any net:** `CPuct` 1.75, `CPuctFactor` 3.89, `CPuctBase` 38739,
  `FpuReduction` 0.33, root first-play reduction 0 (an unvisited root move starts at its parent's value); it plays the visit
  leader (`mcts/gumbel.py` `PLAY_PUCT_DEFAULTS`). **SB tuned no PUCT value.** Its stage 4 played this seat unchanged, and its
  FP and FPB cells used the same `c_puct` 1.75 and first-play reduction 0.33 below a Gumbel root.
- **The PUCT seat is the fixed one.** `VLStopAtPending` (#2054) keeps one batch in flight, ends a batch at the first descent
  that reaches a waiting leaf, and counts a waiting visit once at the mean value. The old batching, two batches of 32 with
  three lost visits each, scored 0.056 over 470 games at 256 nodes; with the fix the same seat beat the loop's Gumbel by
  +365. Every
  full PUCT move must print its counts line (`pucv search nodes=… stop_at_pending=true pending=virtual-mean vloss=1
  gather=32`), which the reader checks on every move, as in GPF.
- **FB's two settings.** `QSpreadFloor=2.0` is F's, as in SB's stage 4. `MinibatchSize` is the engine's name for the C
  search's `target_batch` (`run_gumbel_root_many_c(target_batch=…)`). At 1 the search hands the evaluator each rep of the
  halving on its own, one visit to each remaining root move; this is SB's FB. In a one-board engine it is the whole search,
  with no other board to share a call.
- **Root noise off and temperature 0 on both seats**, the engine's defaults, as in GPF and SB's stage 4. Both engines keep
  their tree from move to move within a game and drop it at `ucinewgame`.
- **Equal on both seats**: the engine command (`--device cuda --no-compile`, the same net file), the node count, `SyzygyPath`
  (the production pair), pondering off, `MultiPV` 1.

### FB's target batch reaches the search: what was seen

The repository's signature defect is a value that is accepted and then ignored, so the target batch is observed at the
evaluator that it changes. The engine was driven through its real command path (`setoption` in the seat's order, `position`,
`go nodes N`) on the CPU with a deterministic evaluator, on one middlegame position with more than 16 legal moves:

| Seat | Evaluator calls at 100 nodes | at 256 nodes | `minibatch_size` realized | `q_spread_floor` realized |
|---|---:|---:|---:|---:|
| F (FB's options without `MinibatchSize`) | 6 | 7 | 0 | 2.0 |
| **FB** | **28** | **61** | **1** | **2.0** |

The counts are the halving schedule's own: 16 candidates, four rounds, 1 + 3 + 7 + 16 reps at 100 nodes and 4 + 8 + 16 + 32 at
256, plus the root. **This count is the take-effect evidence.**
[`tests/test_puct_vs_fb_scripts.py`](../../tests/test_puct_vs_fb_scripts.py) repeats it from the seat string as the launcher
registers it, at the pinned code, so a seat registered without the option, or an engine that stores the option and never
applies it, fails there. The run executes that same code: PIN below, where `run_gumbel_root_many_c` has one call site in
the engine and it passes the target batch.

- **The engine's bare reply, `info string MinibatchSize set to 1`, proves less.** It says only that the seat is on the
  `gumbel` path (off it, the reply says `NO EFFECT`): the engine prints it from the path alone, whether or not the value is
  applied. GPF's reader requires that reply, and the `path=gumbel` line, in every cell, as a check of the path.
- **No GPU-side observation of the realized target batch is banked.** As a sanity check that decides nothing, the smoke
  reports FB's seconds a full move at 256 nodes against F's 0.143 s in SB's `P_256`, the same harness (below).

## The net

**One net file on both seats: the playing average (`train/model_avg.pt`) of generation 447 of the line that VO's deciding panel
names as the next main line.** VO's verdict is read from its `fixed` panel's `decision.json`, field `next_main_line`, which VO's
registered rule writes ([VO, what each outcome leads to](2026-12-20-rl-scratch-vo-deeper-collection-second-look.md#what-each-outcome-leads-to)):

| VO's `next_main_line` | Net | SHA256 of `model_avg.pt` |
|---|---|---|
| **F** (a clear gain, or the better point estimate without harm at 100) | F-447 | `d0d769c6af1b0755ab83a631113fdc0b26f8b5b4e717c7edf6fb67a0d3143970` |
| **M** (every other outcome, UNREAD included) | M-447 | `92dfc3b9a92dc8c1826c58aa03fb006d394a0290f2d472032697f7319558bd08` |

- Both hashes are those of the generations' own manifests: the JSON key `outputs.model_avg.sha256` in each generation's
  `train/manifest.json` (the `phase.json` beside it holds other digests). Both files are banked beside the launcher, and setup
  checks both before it copies the chosen one.
- **Setup refuses while VO's decision file is missing**, names neither F nor M, or is not the `fixed` panel's. It copies the
  decision into the run directory and writes `net.json` (the line, the generation, the net's hash, VO's basis and the hash
  of the decision file). Nothing later reads VO's file again.
- VO's panel was still being played when this was written; its verdict was expected the same afternoon.

## Cells, openings, seeds

| Cell, in playing order | Nodes | Opening pairs (games) | Floor | Wall limit | Book |
|---|---:|---:|---:|---:|---|
| smoke `S100` | 100 | 1 (2) | – | 30 min | `smoke`, line 1 |
| smoke `S256` | 256 | 1 (2) | – | 30 min | `smoke`, line 2 |
| **`P_100`** | 100 | 200 (400) | 100 | 8 h | `100` |
| **`P_256`** | 256 | 100 (200) | 50 | 8 h | `256` |

- **The sizes are the design note's** (C5: 200 pairs at 100, 100 at 256). 100 nodes is the collector's full-search budget;
  256 is the house's deciding depth.
- **Openings.** `eval.jsonl` of the scratch matches' opening split (SHA256
  `1d3d13ed11d669d0b2c7263fbd0bdc35059cbc2bb02d2babb0023159e8b5e325`, 4,000 held-out lines). The pool is every line that
  no game of GP's first match, GPF, SB or SB2 was played from, less the 400 lines of the held T380 replay's book `t2`: 507
  lines (64 rows 0 mod 8, 148 rows 1 mod 8, 95 rows 2 mod 8, 97 rows 3 mod 8, 103 rows 7 mod 8). In the order of the SHA256 of
  the line, `P_100` plays the first 200, `P_256` the next 100, and the smokes the next 2. The four sets are disjoint, so the two
  counted cells are independent. Setup writes the books from those four runs' game logs and refuses unless each matches its
  registered hash, so a game played from a book line since registration refuses the run.

  | Book | Lines | SHA256 |
  |---|---:|---|
  | `book_100.txt` | 200 | `33bb53a531a481b770fcbececd01b22f5d9bd8d9fa09dd29201af1389175aac9` |
  | `book_256.txt` | 100 | `05830eaa6f5129515679b1212f16b17b1efa6f70fe7b2562c848bca10eac702d` |
  | `book_smoke.txt` | 2 | `22b6e05d1e610b6c07bada21d0b45f0d46f97e3f128d96621d2c357ae8ca0cb0` |

- **Seeds: none.** Both searches are deterministic (no root noise, temperature 0). Each opening is played once with each
  colour (game `i` gives PUCT White when `i` is even), so the opening is the only source of variation, and the interval covers
  the book, not seeds.
- Threefold repetition, six-man Syzygy in search and adjudication, 600 plies at most (then a draw), one game at a time.

## Deciding reading, fixed before any game

**The deciding reading is both cells together, co-primary**: `P_100` and `P_256`, PUCT − FB. The house rule says that a strength
claim needs both depths outside their error bars, and 100 nodes is the collector's budget. The one command:

```sh
"$PY" "$O/pf_tool.py" decide "$O/readings/P_100.json" "$O/readings/P_256.json" "$O/net.json" "$PUCT" "$FB"
```

`STAGE=run` runs it after `P_100` and, unless the futility rule below skips it, `P_256`, and writes `$O/decision.json`.

**Estimator and bound.** Each cell is read by GPF's reader, unchanged
([`gpf_read.py.txt`](source/2026-12-18-uci-gumbel-vs-puct-play/gpf_read.py.txt), SHA256 `6e514633…35b2`). The unit is the
opening pair: one score per pair (the mean of PUCT's two results), the mean over pairs and its standard error from the sample
variance (n − 1), the interval mean ± 1.96 SE, each end mapped to Elo by −400·log10(1/s − 1). **No variance for differences
between nets is added**: both seats load one file. The reader's own words per cell: PUCT STRONGER (lower bound above 0), PUCT
WEAKER (upper bound below 0), CLOSE (inside ±25), NOT RESOLVED, or UNREAD.

**The rule.**

| The cells | Word | What follows |
|---|---|---|
| a valid reading each, **each lower bound above 0 Elo and each point estimate at least +40** | **PUCT CLEARLY AHEAD** | Put the PUCT self-play collector to the owner, with both intervals, the time readout and the design note's cost (C5: about 48 generations, 1,000 lines of code, a long-run penalty of −15 to −42 from its cost). If the smaller point estimate is below +80, the design note's own figure for asking, the request says so. The owner decides; nothing is built on this record. |
| `P_100` valid, but its lower bound is not above 0 or its point is below +40 | **NOT CLEARLY AHEAD**, at once | `P_256` is **skipped by the futility rule** and the verdict says so. No request for a PUCT collector. PUCT stays a player only. |
| `P_100` passes, `P_256` valid but does not | **NOT CLEARLY AHEAD** | No request for a PUCT collector. PUCT stays a player only. |
| `P_100` without a valid reading, or `P_256` played and without one | **UNREAD** | No request. Anything further is a dated amendment here. |

- **The futility rule, fixed with the rest before any game.** `P_256` is played only if `P_100`'s reading still allows PUCT
  CLEARLY AHEAD: a valid reading with its lower bound above 0 and its point estimate at least +40. Otherwise no reading at 256
  could change the word, so the verdict is NOT CLEARLY AHEAD at once, `P_256` is not played, and `decision.json` says
  `"p_256": "skipped by the futility rule"` with the same words in its action. **A skipped `P_256` is not UNREAD**, and the run
  exits 0. Both depths stay co-primary: PUCT CLEARLY AHEAD still needs both. The launcher asks the tool before every start of
  `P_256` (`pf_tool.py go256`, exit 0 play, 3 skip, 1 no valid `P_100`), so a restart cannot play it either.

- **Why +40.** The design note puts the collector's long-run cost at −15 to −42 Elo and says that below about +40 at both
  depths it is not worth building now. A lead that is resolved but smaller than that does not cover what the collector costs.
- **A valid reading** is one that GPF's reader accepts (below), of seats `puct` and `gumbel` at the cell's node count, with
  both seat strings exactly the registered ones. A reading of F's seat, or of any other, is UNREAD.
- **What the rule does at a true difference d at both depths**, with the precision below (about ±45 Elo at 256, ±32 at 100;
  standard errors 23 and 16). The futility rule skips `P_256` only where the word is NOT CLEARLY AHEAD whatever it reads, so
  the chance of PUCT CLEARLY AHEAD, Φ((d − 45)/23) · Φ((d − 40)/16), is the same with it as without it. The chance that
  `P_256` is played is Φ((d − 40)/16):

  | True PUCT − FB at both depths | 0 | +20 | +40 | +60 | +90 |
  |---|---:|---:|---:|---:|---:|
  | Chance of PUCT CLEARLY AHEAD | < 0.1% | 1.5% | 21% | 66% | 97% |
  | Chance that `P_256` is played | 0.6% | 11% | 50% | 89% | > 99.9% |
  | Expected GPU-hours | 2.7 | 3.0 | 4.1 | 5.2 | 5.55 |

**Expected precision.** P_256 of SB had a pair standard deviation of 0.29 at a score of 0.675: ±45 Elo at 100 pairs. At 200
pairs, ±32 near +100 and ±30 near even. The cells are not resized after any game.

**A cell stopped at its wall limit** is read on the complete pairs it finished, in the registered order, if there are at least
the floor (100 of 200, 50 of 100), as in GPF. The limit is not chosen by score, and the clock does not see results. Below the
floor the cell is UNREAD.

### The time readout, reported and deciding nothing

Each reading gives both seats' mean and median seconds a searched move at the full node count, the ratio PUCT over FB, PUCT's
forward passes a move and the seconds a game; `decision.json` collects them as `time_per_move`.

**What to expect, and why it says nothing about a collector.** At 256 nodes FB makes 61 network calls a move in this
one-board engine (the table above) and PUCT about 29 (SB's P_256: 28.9 forwards, 8.8 leaves each). So in this harness FB
may be the slower seat. For comparison, SB's P_256 timed PUCT at 0.599 s a move and F at 0.143. In a collector, 128 boards
share each call: in SB's batched bench FB took 1.43 times the search seconds of the loop's search. A single-game time is
neither.

## The smoke

One opening pair at 100 and one at 256, on the two smoke lines, before any counted game. Each must read SMOKE OK by GPF's
reader: the gate line, every engine reply to the options (`MinibatchSize set to 1` and `QSpreadFloor set to 2.0` included,
both bare), the two path lines, the PUCT counts line on every full PUCT move, the node rule on both seats, and no fault line.
It is the first time this FB seat meets the real engine on the GPU. A smoke that fails stops the run before any counted
game; anything further is a dated amendment. Its games are never counted.

**The smoke's pace, reported and deciding nothing** (`pf_tool.py pace`, written to `smoke/pace.json` and printed). It gives
each seat's mean and median seconds a full move at 100 and at 256 nodes, and **FB's at 256 over F's 0.143 s** in SB's `P_256`
(PUCT's over its 0.599 s there). FB made 61 evaluator calls a 256-node move against F's 7 in the CPU count, so it is expected
to be the slower seat; a ratio near 1 would be worth a look, and says so in the report, but changes no rule. It also projects
each counted cell's hours from the smoke's seconds a game and flags a projection past the cell's wall limit. One pair a node
count on a shared machine is a rough pace, nothing more: the run goes on either way, and a cell stopped at its wall limit is
read as registered.

## Validity

GPF's reader's rules, unchanged ([GP, validity](2026-12-18-uci-gumbel-vs-puct-play.md#validity) and
[what must be seen for a cell to count](2026-12-18-uci-gumbel-vs-puct-play.md#what-must-be-seen-for-a-cell-to-count)):
exit code 0 (or the wall-limit case), exactly one `gpu_gate: match_vs_uci: OK` line, identical engine commands with
`--no-compile`, the node count on both seats, 600 plies, threefold, the registered options in order with `Threads` last, the
engines' replies, every game of the schedule once on distinct openings, at most 1% of games at the ply limit, the node rule on
each seat, at most 10% of pairs move-for-move identical, the harness's printed interval equal to the reader's, and no
error-level line from an engine's stderr. The decision adds the seat strings.

## GPU time

| Part | Games | Expected | At the per-call upper bound | Wall limit |
|---|---:|---:|---:|---:|
| smoke | 4 | 3 min | 3 min | 1 h |
| `P_100` | 400 | 2.6 h (2.0–3.4) | 4.3 h | 8 h |
| `P_256`, only if `P_100` passes the futility rule | 200 | 2.9 h (2.4–3.6) | 4.9 h | 8 h |
| **Total, `P_256` skipped** | 404 | **about 2.65 h (2.0–3.5)** | 4.4 h | **9 h** |
| **Total, `P_256` played** | 604 | **about 5.5 h (4.5–7)** | 9.3 h | **17 h** |

- **Expected cost under the futility rule**: 2.65 h + 2.9 h × P(`P_256` is played), from 2.7 h at a true difference of 0 to
  5.55 h at +90 (the operating characteristics above). The rule was added at review so that the 256 cell's 2.9 hours are spent
  only while PUCT CLEARLY AHEAD is still possible.

- **The estimate, and why it is above the design note's 2.5 hours.** The note priced FB at F's pace. SB's P_256 played 95
  plies a game at 0.599 s a PUCT move and 0.143 s an F move. FB at 256 nodes makes 61 network calls a move against F's 7, and
  in this engine an extra call costs a few milliseconds of fixed overhead. Taking 5–8 ms, FB takes about 0.4–0.6 s a move at
  256 and 0.2–0.3 s at 100, and PUCT about 0.25 s at 100. These are estimates; nothing is sized by them, and the smoke prints the
  first real pace.
- **The per-call cost was never measured; the banked times bound it only from above.** F took 0.143 s a 256-node move with 7
  calls, so a call costs at most about 20 ms. At that bound FB takes about 1.25 s a move at 256 and 0.57 s at 100, and the
  cells about 4.3 h and 4.9 h (the column above). **The wall limits were raised at review, before any game, from 5 h and 6 h
  to 8 h each**, so that both cells finish at the bound with room for longer games; a limit only caps the time, and the
  expected cost is unchanged. A cell that still reaches its limit is read on the complete pairs it finished, as registered.
- **The run must have the GPU alone.** The harness gates itself before each cell (memory under the idle ceiling, no
  utilisation, no other process holding the device); a refusal before the first game is not an attempt, is tried again every
  20 seconds for ten minutes, and then ends the stage with exit 8 so that it can be started again. No 256-node match runs beside
  training.
- Disk: under 2 GiB.

## Commands

| File | SHA256 |
|---|---|
| [`pf.sh.txt`](source/2026-12-21-puct-vs-fb-equal-nodes/pf.sh.txt) (launcher) | `776b0678579767b29c7766c16a20e16feb7dad1c65268c621e30666c4bb2ae0c` |
| [`pf_tool.py.txt`](source/2026-12-21-puct-vs-fb-equal-nodes/pf_tool.py.txt) (books, net, decision, smoke pace; as amended, the slots' readings and smokes, and the stopped run's games again) | `1a8fcfea476de60ccbb80706b2a75f3815590c13390bbcfd9277eade62bf27ce` |
| [`gpf_read.py.txt`](source/2026-12-18-uci-gumbel-vs-puct-play/gpf_read.py.txt) (GPF's reader) | `6e514633ebc7bc4c71c115929c246fea6a72ad70130fbf0d39170310ec6835b2` |

- **PIN was `e0f9bc491`** for the first launch (main when this was registered; it has GPF's reader and harness, `VLStopAtPending`, `QSpreadFloor` and
  `MinibatchSize`). `W` is a clean detached worktree at PIN with its C extensions built by `PY`, the CPython 3.10 interpreter of
  the scratch matches, with python-chess 1.11.2 (the launcher refuses another version).
- The launcher and the tool sit side by side (they are this record's files, byte for byte). `OPEN` holds `eval.jsonl`, `TB` is
  the production Syzygy pair, `NETS` holds the two nets as `vo_F447_model_avg.pt` and `vo_M447_model_avg.pt`, `VO_DECISION` is
  VO's `fixed` panel `decision.json`, `GP1`, `GPF`, `SB_O` and `SB2_O` are the directories of GP's first match, GPF, SB and SB2,
  and `O` is a new directory.

```sh
export W PIN PY OPEN TB O NETS VO_DECISION GP1 GPF SB_O SB2_O
STAGE=setup bash pf.sh.txt && STAGE=smoke bash pf.sh.txt && STAGE=run bash pf.sh.txt
```

- **setup** (CPU): reads VO's decision, copies the reader, the tool, VO's decision and the chosen net, writes the books, checks
  every hash above, writes `net.json`, and last `revision.txt`.
- **smoke** (GPU): `S100`, then `S256`, then the pace readout. **run** (GPU): refuses unless both smokes read SMOKE OK; plays
  `P_100`, then `P_256` only if `pf_tool.py go256` on `P_100`'s banked reading says so (the futility rule), banks each reading
  in `readings/` as soon as it is read, then writes `decision.json`.
- **`PF_GUARD`** (optional): a command that the launcher runs with the cell's name before every cell it is about to play,
  smokes included. A refusal plays nothing and ends the stage with exit 8. The coordinator's bank sets it to its machine check
  (HOLD, CPU-QUIET, VO and the speed qualification), so the machine is checked again before `P_256`, hours after the launch.
- **Each cell is one harness process**, the same command as GPF's with this record's seats, books and node counts:
  `--engine-a "$PY -m chess_anti_engine.uci --checkpoint $O/net.pt --device cuda --no-compile"` for both seats,
  `--label-a puct --label-b gumbel`, `--nodes N --games 2×pairs`, `--max-plies 600 --draw-rule threefold`,
  `--syzygy-adjudicate-path "$TB"`, and the game log, PGN, per-move CSV and per-move `info string` log banked in the cell's
  directory.
- **Exit codes**: 0 the stage is done (`P_256` skipped by the futility rule included); 1 a smoke failed, or a cell is UNREAD;
  2 refused, nothing played; 8 the GPU gate refused for ten minutes, or `PF_GUARD` refused, so start the stage again; 9, with
  several slots only, `P_100` is read but not shown to repeat the stopped run's games, so `P_256` waits for `P_100_NOTE`
  ([Amendment 1](#the-stopped-runs-games-again-a-free-check)); 143 stopped by TERM, INT or HUP with nothing left running.
- **To stop it**: TERM to the launcher's process group, then wait for its lock, `flock "$O.lock" true`. The launcher ends the
  harness's group (the harness and both engines) before it exits. A cell cut while it is played keeps its files and gets no
  reading, and the launcher refuses to start the stage again until it is moved aside (Recovery). **A stop that arrives once
  the harness has ended is held until the cell's reading is banked.** Everything that writes the reading (the reader, the
  UNREAD fallback, and the renames into the cell's directory and into `readings/`) runs in one subshell with the three signals
  ignored, so a stop to the process group cannot end any of it midway. If that subshell ends before it has read anything (a
  stop landing between its fork and its own ignore), the cell is read again, with the signals ignored from before the fork, and
  the launcher stops only after. A played cell is never left without its reading.
  - *Changed before any game, 2026-12-21 (follow-up to the review's note N1):* the first version shielded only the reader;
    the check, the fallback and the renames after it ran unshielded, and a stop could cut one of them.
- The coordinator's bank wraps these three stages with a hold file, a lock, hash checks of its copies against this record on
  main, a wait for a free machine, the restart after exit 8 and its machine check before every stage start and, through
  `PF_GUARD`, before every cell. It is operations, not part of this record.

**Tested without the real engine or a GPU**
([`tests/test_puct_vs_fb_scripts.py`](../../tests/test_puct_vs_fb_scripts.py), in CI): the launcher through setup, smoke and
run with GPF's stub in place of the harness, and the openings each cell played (its own book from its first line, each line
once with each colour); the net that VO's decision names, and a refusal without one; the books against an independent
computation of the rule, and a refusal when a game was played from a book line; an UNREAD first cell that stops the run, also
after a restart; a `P_100` that fails the futility rule, after which `P_256` is not played, the verdict is NOT CLEARLY AHEAD
with the skip stated, exit 0, also after a restart; the futility check and the rule at their edges and with readings of other
seats, and a skipped `P_256` against a missing or UNREAD one that was due; GPF's stop test (TERM, INT or HUP during `P_100`:
exit 143, no process left, no reading, and a restart that refuses); a stop to the process group while `P_100` is read, which
is held until its reading is banked, and the same while the reading is renamed into `readings/`, and when the reading's
subshell is cut before it reads; `PF_GUARD` before every cell and its refusal; the pace readout; gate refusals; and FB's
evaluator calls through the real command path, as above. Each launcher defect below was made and fails a behaviour test, not
only the hash pin: `P_256` on book 100; the never-resume refusal deleted; `P_256` played despite a failing `P_100`; the stop
not held once the harness has ended; the reading not shielded (it is then cut and read twice); a rename into `readings/`
outside the shield; no second reading after a cut one; no `PF_GUARD` before a counted cell.

## Recovery

- Nothing is trained and nothing is rolled back.
- `smoke` and `run` may be started again at any time. A cell with a banked reading is skipped; a banked UNREAD reading stops
  `run` there, before any later cell. **A cell directory without a reading stops the launcher**: a cell is never resumed. It is
  moved aside under a dated note here, then the stage is started again, and the cell is played whole. A stop no longer costs
  a cell whose games had all been played: its reading is banked first.
- If `P_100` is UNREAD, `P_256` is not played: the rule needs both, and what to replay is an amendment's question.
- If `P_100` fails the futility rule, `P_256` is not played and the verdict is final: NOT CLEARLY AHEAD, not UNREAD. Playing
  `P_256` afterwards would be a new registration, not part of this one. In the replay a difference from the stopped run's games
  comes first ([Amendment 1](#the-stopped-runs-games-again-a-free-check)).
- Every cell banks its lowest-level observations beside its reading: `games.jsonl` (the resampling unit is `opening_index`),
  `moves.csv` (every move with its node count, time and score), `info.jsonl` (the PUCT counts line of every full move),
  `match.pgn` and `match.log`. A correction re-reads these files and never replays the games.

## Confounds and limits

- **Tree reuse.** Both engines keep the subtree from move to move, as in GPF and SB's stage 4. The collector, and SB's bench,
  search a cold tree every move.
- **Untuned PUCT.** lc0's constants, never tuned on a scratch net. The FB seat is the loop's shape with SB's fix.
- **Differences in the registered searches.** PUCT keeps the any-twofold repetition rule, where FB uses the in-tree rule; it probes
  tablebases at leaves only at halfmove clock 0, where Gumbel probes at any clock. Gumbel returns a forced move without
  searching and stops at a proven root; PUCT searches both to N. All part of the two implementations as they are.
- **The net's own search.** If VO names F, the net was trained on games collected with the floor and a target batch of 64, the
  search closest to FB; if M, on the old min-max search. PUCT is foreign to both. One net, one snapshot.
- **FB here is the search alone on one board.** VO's line F collects with a target batch of 64 over 128 boards; SB measured 1
  and found 64 practically the same while a group holds more than 32 positions.
- **Not subtractable.** PUCT − F (+127 at 256) and FB − F (SB's bench) come from other harnesses and other openings.
- **The time readout** is a single-game figure on a shared machine; load from other jobs changes it, and it is no estimate of
  collector cost.

## What this cannot show

- **Training targets.** Play uses one move. The design note's offline check gives PUCT's visit-count target an expected
  Stockfish loss of 0.046 against FB's 0.0211, and a Gumbel-style target built from PUCT's Q 0.0221. So a PUCT collector's gain, if
  any, would come from better games, not better policy targets, and this match measures only the games' player.
- **Equal time**, and the cost of a PUCT collector, which batches across boards.
- **That a collector would gain.** PUCT CLEARLY AHEAD makes the question worth the owner's decision; it is not the decision.
