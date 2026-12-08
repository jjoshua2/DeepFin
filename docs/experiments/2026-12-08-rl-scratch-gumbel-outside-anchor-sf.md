# 2026-12-08: RL — scratch Gumbel nets vs Stockfish at a fixed setting, at 100 and 256 sims (the outside anchor; registered, **REPORTED ONLY**, no verdict rule; run 2026-12-08 09:01–10:49 at pin `e1ee5c606`, **READ 2026-12-08** (reported only, see Readout); review fixes of 2026-12-08 applied before any game: B must be reliably stronger, saturation pre-stated)

The scratch loop's nets have only ever been measured against each other. This record adds one independent opponent:
**Stockfish at a fixed setting**, chosen by a pre-registered calibration step and then frozen. Every listed banked net
plays it at **100 and at 256 sims**, with the loop arenas' own search on the net's side.

Parents: [the scratch loop](2026-12-06-rl-scratch-gumbel-loop.md), [arm V](2026-12-07-rl-scratch-gumbel-value-head-arm-v.md),
[arm S](2026-12-07-rl-scratch-gumbel-average-plays-arm-s.md), [the V extension and arm VA](2026-12-08-rl-scratch-gumbel-v-extension-and-arm-va.md).
Method precedent: [G1 vs BT4](2026-12-03-g1-vs-bt4-independent-reference.md), whose driver this record reuses.

## Why

1. **Are the cross-generation gains real against something that is not a sibling net?** Every reading so far
   (steps, five-generation blocks, cross-arm matches) is one scratch net against another.
2. **The depth gap.** V21 − V16, pooled 800 games, reads **+157.7 [+132.1, +184.9] at 100 sims** but only **+29.2 [+7.0,
   +51.6] at 256 sims**. This project has seen a self-search ruler invert against independent references before.
   A self-play-family measurement cannot tell "the gain is mostly a 100-sim effect" from "the 100-sim ruler
   over-reads it, or the 256-sim ruler under-reads it". An outside opponent can.

## What is known when this is written

Read from the bank `rl-scratch-gumbel-20261206` (`arms.log`, the `run_*` arena records). Direct matches between nets in this record's set, at their playing weights:

| pair | 100 sims | 256 sims |
|---|---|---|
| V21 − V16 (pooled 800) | +157.7 [+132.1, +184.9] | +29.2 [+7.0, +51.6] |
| V21 − K14 | — | +120.1 [+86.7, +155.7] |
| S19 − K19 | +199.1 [+163.4, +238.9] | +170.6 [+133.4, +211.7] |
| S19 − K14 | — | +170.6 [+133.9, +211.2] |
| K19 − K14 | — | −53.4 [−86.5, −21.2] |
| V16 − K11 (V's `vs_back5_s256`) | — | +278.6 [+235.0, +330.9] |
| S16 − K11 (S's `vs_back5_s256`) | — | +261.9 [+220.6, +310.8] |
| VA21 − V16 (VA's `vs_back5_s256`) | — | +177.2 [+142.1, +216.0] |

The report recomputes every row it prints from the banked `results.jsonl` files. It identifies nets by sealed sha256
and counts a forked arm's copied matches once. Rows banked after this record, such as VA21 − V21, are picked up the
same way.

Nothing measures any scratch net's absolute strength. Stockfish strength at a fixed node count is not an Elo scale,
so this record reports Elo **relative to the frozen setting** only.

## Design

### Nets (the playing weights, pinned by sealed sha256)

| net | file | sha256 (sealed in its train manifest) |
|---|---|---|
| K11 | `run_K/loop/gen_0011/train/model.pt` | `fc99c1fa4b14…` |
| K14 | `run_K/loop/gen_0014/train/model.pt` | `af85c9c467f9…` |
| K19 | `run_K/loop/gen_0019/train/model.pt` | `c160d938f477…` |
| V16 | `run_V/loop/gen_0016/train/model.pt` | `b16af5ef62d5…` |
| V21 | `run_V/loop/gen_0021/train/model.pt` | `65127d3354d1…` |
| S16 | `run_S/loop/gen_0016/train/model_avg.pt` | `0d6d7f857a3a…` |
| S19 | `run_S/loop/gen_0019/train/model_avg.pt` | `d17c1e4e6d82…` |
| VA21 | `run_VA/loop/gen_0021/train/model_avg.pt` | `d1733d102ffc…` |

K and V play the raw `model.pt`. S and VA play their sealed tail average, as their own loops do. The full hashes are
in `anchor_rule.py` (`NETS`). Before every cell the runner refuses a net whose manifest names another sha, and the
match re-hashes the file. VA21 is optional: if its manifest is not sealed at run time, its cells are skipped and
logged. It was sealed when this was written.

### Net side: exactly the loop arenas' search

Each cell is one `scripts/bt4_node_odds_match.py` process. That script plays one seat exactly as
`arena_standard.py --mode matched_sims` does:
- `pick_moves_for_boards` with the `training` search shape;
- temperature 0.1, no root noise, a cold tree per move;
- one long-lived evaluator with CUDA graphs and no `torch.compile`, as the arenas' `--compile off`;
- the strict rule50-aware Syzygy probe in search, with the production pair.

The code PR #1865 adds `--gumbel`, which takes the loop's exact
`--cand-gumbel` string (`c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold`) through
the arena's own parser. The PR also adds a generic UCI opponent.

**Equivalence, checked.** On CPU at main `57630c977`, the realised search record
(`apply_search_overrides(resolve_search_shape("training"), spec=<that string>).as_record()`, 19 knobs plus
vloss_weight, target_batch, tree_reuse) equals the `search_candidate` banked by the loop's own arenas at both pins
(`7617972af`, `5bc99931f`). Between those pins and main, `chess_anti_engine/mcts`, `chess_anti_engine/eval`,
`selfplay/match.py`, `scripts/arena_standard.py` and `configs/pbt2_small.yaml` are unchanged. The runner keeps
checking this at run time: a cell whose banked `ours.search` differs from
`run_x_V_V/arenas/g0021_V_vs_Vg16_cs1.0/results.jsonl`'s `search_candidate` is INVALID.

### Opponent: Stockfish

- **Binary**: `Stockfish dev-20260420-ed651aab`, sha256 `2764e7ef36bee844347586c8025ba81464315352128ef250f8c609f76044a68e`.
  The production `e2e_server/publish/stockfish` and `local_stockfish/extract/usr/games/stockfish` are symlinks to
  this file. The runner copies it into `run_anchor/bin/stockfish` once and checks the sha, so it cannot change
  mid-run.
- **Every rung**: `Threads=1`, `Hash=16`, **`SyzygyPath=<the production pair>`**. Each move is a cold search
  (`ucinewgame`, then `position fen <opening root> moves …`, then `go nodes N`), with no pondering. With one thread
  and a cleared hash, a full-strength rung's move is a deterministic function of the position. The match refuses any
  option Stockfish does not advertise. The runner requires Stockfish's own "Found 510 WDL and 510 DTZ tablebase
  files" line in every cell's settings file. That line is the consumer's own proof that it received the path.
- **Tablebases on both sides** (deviation from the brief's recommendation): CLAUDE.md's owner instruction is to give
  Syzygy to every engine that can probe it, external reference engines included; no-tablebase runs are for labelled
  controls only. The net side has them because the loop arenas do. Cost: Stockfish re-initialises its tables on every
  `ucinewgame`, measured at about 22 ms of CPU per move.

### The ladder and the calibration step (pre-registered before any game)

Rungs, **weakest first**: Stockfish's strength limiter first (`UCI_LimitStrength=true`, `go nodes 4096`), then full
strength at fixed nodes (`UCI_LimitStrength=false`):

`e1320` (UCI_Elo 1320) · `e1600` · `e1900` · `n1` · `n64` · `n256` · `n1024` · `n4096` · `n16384` · `n65536`

- The **e-rungs** are not deterministic: Skill draws a sub-optimal move with Stockfish's time-seeded PRNG at depth
  1 + level (level ≤ 3 here). 4096 nodes let that depth complete.
- **`n1`** is Stockfish's depth-1 floor. Stockfish always completes depth 1, about 30 nodes in an opening position,
  so nodes 1, 4 and 16 play identically. Measured: `go nodes 64/256/1024/4096` reach depths 2/4/7/8 in a 4-ply
  opening.
- The ladder is wide on purpose. Nothing measures these 16 M-parameter, ~80 k-game nets against an absolute
  opponent.

**Calibration**: V16 (the middle net) at 100 sims plays **20 opening pairs (40 games)** against every rung, on
`cal20.jsonl`. `anchor_rule.py select` then applies this rule, written in that file:

1. **FAILED** if every rung scores < 0.20 (all too strong) or every rung scores > 0.80 (all too weak). No main cell is
   played (runner exit 13); a record amendment changes the ladder.
2. **Setting A** = a rung near 50 %: the rung whose calibration score is nearest 0.5; a tie goes to the stronger rung.
3. **Setting B** = the first rung after A, in ladder order, whose score is **at most A's score − 0.10**. B is therefore
   reliably stronger as measured, not merely one game worse on 40 games, and a local inversion (for example `e1900`
   against `n1`) cannot make B weaker. If no rung qualifies, B is absent and only A is played.
4. **There is deliberately no setting weaker than A**, and no rung is added after the calibration.

(Rule change of 2026-12-08, decided by the coordinator before any game, on review of this record: B was "the first
stronger rung scoring strictly below A".)

**Resolution.** Twenty pairs resolve a calibration score to roughly ±0.13–0.15, so "nearest 0.5" can land on either
of two adjacent rungs, and A's measured calibration score carries that uncertainty. That is adequate for its purpose,
keeping V16 away from saturation. The calibration openings are disjoint from the main ones, so the choice does not
bias the main cells.

Scores count a game unresolved at the ply cap as a draw. The result is written once to `run_anchor/calibration.json`
and frozen for every net and both depths.

### Main cells

- For each setting (A, then B), for each net, at 100 and at 256 sims: **100 opening pairs (200 games)**, chunk `c0` =
  pairs [0, 100) of `main200.jsonl`.
- **V16 and V21 get a second chunk `c1`** (pairs [100, 200)) per setting and depth: **400 games** each. They are the
  depth-gap pair, and at 200 games their gap statistic would resolve only about ±90 Elo against a direct gap of
  +128.5. This is a deviation from the brief's 200-game default, for that pair only.
- **Total**: 10 calibration cells (400 games) plus up to 40 main cells (8,000 games), all paired openings, both
  colours.
- **Play order**: A's `c0` cells, then A's `c1` cells, then the same for B. An interruption therefore leaves the base
  design of setting A complete first.

### Openings (frozen, derived deterministically from the loop's EVAL book)

The loop's EVAL split `rl-run1-pilot/openings/eval.jsonl` (4,000 rows, sha256 `1d3d13ed…`) is the same 4,000 lines
as the arenas' `eval.pgn`. It is **sorted by move text**, so a contiguous slice would be one opening family.
`anchor_rule.py openings` therefore writes byte-exact rows:
- `main200.jsonl`: rows 40k for k < 100, then rows 40k + 20 (sha256 `5b666289eb64…`). Pairs [0, 100) and [0, 200)
  each span the whole book: 191 of the 200 rows come from book 1, and the first-move mix of the first 100 is e4 38,
  d4 35, Nf3 11, c4 9, other 7.
- `cal20.jsonl`: rows 200j + 10 for j < 20 (sha256 `af4430f37372…`), disjoint from `main200`.

Every net plays the same openings, so differences between nets are paired by opening.

### Game rules and scoring (the loop arenas' rules)

- `--draw-rule threefold`.
- Every ply, every game is checked for a game end, then adjudicated by the arena's rule50-aware Syzygy rule (≤ 6
  men), whichever side is to move.
- 600 plies after the opening. A game unresolved there is recorded as `*` and **scored as a draw**, as the arenas'
  `--on-max-plies draw` does. Such games are counted and reported.
- **Seeds**: our move sampling uses `default_rng([seed, pair_offset])`, with seed 2026120811 for main cells and
  2026120810 for calibration. Every net shares the seed stream at a given chunk.
- The resampling unit is the **opening pair**. Each cell's Elo against the setting uses the arena's arithmetic:
  pentanomial pair scores, with a normal interval from the variance across pairs.
- **Differences between nets** use the same rung and sims, and a delta-method SE. They are **paired by opening**
  (per-pair Elo influences, so the opening covariance counts) when both cells cover the same pairs. Otherwise the
  cells are treated as independent, which is conservative when the correlation is positive.
- **Saturation (pre-stated).** A cell scoring **below 0.10 or above 0.90** is SATURATED. It is reported as its score
  and a one-sided bound (the informative end of its 95 % interval: Elo ≥ the lower end when high, ≤ the upper end
  when low), **not as an Elo**, and it enters no difference, gap or depth gain. A pair is read at the other setting
  where both of its cells are unsaturated there. A pair with a saturated cell at **every** setting played is reported
  as **UNREAD**. No rung is added afterwards, and there is no setting weaker than A.

### Precision (approximate, near 50 %)

- One cell: about ±35 Elo at 200 games, ±25 at 400 games.
- V21 − V16 through the anchor: about ±35 at each depth.
- Its depth-gap statistic (the gain at 100 minus the gain at 256): about ±50–65.
- Other five-generation pairs (200-game cells): about ±50 per difference, ±70–90 per gap.

## The command (the coordinator queues it; never started by an agent)

**Prerequisites**:
1. Merge #1865 and this record's PR.
2. Create the frozen pin at #1865's **merge commit** `<M>` and build its extensions for the production venv (the
   readiness check prints the exact commands with `<M>` filled in).

   That is a detached worktree at `<M>`, named `scratch-anchor-pin-<first 9 characters of M>` in the worktrees
   directory, with its extensions built by `scripts/build_production_extensions.py` under the production venv.

**GPU order**: after the current chain, and **before the VA extension**.

**Then**, bank directory as working directory:

```bash
(env -u CUDA_VISIBLE_DEVICES taskset -c 0-31 setsid nohup ./run_anchor.sh >> launch_anchor.out 2>&1 < /dev/null &)
```

`run_anchor.sh` freezes **PIN = #1865's merge commit**, read from GitHub at its first start into `run_anchor/PIN`.
It refuses to run anywhere else. Exit codes:

| code | meaning |
|---|---|
| 0 | done, or STOP_ALL |
| 1 | a match failed, or the report failed |
| 3 | not ready |
| 8 | GPU not idle: the gate before a cell gave up, or the match's own gate refused through all 20 retries |
| 9 | refused input |
| 12 | INVALID cell |
| 13 | calibration FAILED (the registered rule's verdict) |
| 14 | the calibration selection itself errored (for example an unreadable calibration cell); not a calibration result |

`run_anchor.sh` was amended before any game, on review, so that this table is what it does. Before the amendment, an
exhausted match gate exited 1, and a selection error was reported as calibration FAILED (13). Both new paths passed a
dry run: a stand-in match refusing with rc 8 was retried 20 times and then exited 8, and a calibration cell with a
missing game row exited 14 with no `calibration.json` written.

Resume = run the same command.

### Bank files (created by this record; each sha256 is checked)

| file | sha256 | role |
|---|---|---|
| `run_anchor.sh` | `7b15e72d7135…` | driver: calibration → frozen settings → main cells → report |
| `check_anchor_ready.sh` | `4f728765f5a7…` | readiness, run before every cell |
| `anchor_rule.py` | `e0eb86a78bb0…` | standard library only: nets, ladder, openings, plans, selection rule, cell validity, report |

`check_anchor_ready.sh` checks `anchor_rule.py`'s full hash. It refuses (exit 1, and the driver stops with exit 3):
- if STOP_ALL exists;
- while any `run_*/launcher.pid` or `arms_*.pid` other than `arms_anchor.pid` is live;
- while any other process runs a bank `*.sh` script (queues included), except the check's own ancestors, so a queue
  that starts `run_anchor.sh` is allowed;
- until #1865 and this PR are merged;
- if the pin worktree is missing, dirty or lacks the flags or an extension;
- if any net's sealed sha differs;
- if the Stockfish binary, the EVAL source or the reference arena record differs;
- if a Syzygy directory is missing.

The readiness check cannot see a stray Python job started outside a bank script; the GPU gate before every cell
covers that case.

### GPU and CPU discipline

- **GPU gate**: before every cell, the launchers' gate: used memory ≤ the PIN's `memory_ceiling(Path.home())[0]`
  (never a constant), utilisation < 10 %, three idle 20-s samples, giving up after 10 min (exit 8). The match then
  runs its own `require_gpu_idle`. A refusal there (rc 8) waits at the gate again and retries up to 20 times, as
  `retry8` does in the launchers. `--allow-busy-gpu` is never passed.
- **One cell at a time**, one match process: one 16 M net, evaluator batch cap 4096, CUDA graphs, the same memory
  class as one arena seat.
- **CPU**: 8 Stockfish processes × 1 thread each, plus the match process (`--torch-threads 2`), so at most about 10
  of the host's 32 cores. Stockfish is busy only on its own turns. The match runs at `nice -n 5`.
- **GPU-time estimate**: about **2 h** (range 1.5–3 h). From the loop's own arenas (400 games at 100 sims in 158 s,
  at 256 sims in 418 s, both seats searching), a 200-game cell needs about 40 s of net search at 100 sims and about
  105 s at 256. Stockfish's side (about 45 moves per game × 29 ms at low nodes, across 8 processes) overlaps the
  search. Each process also pays about 30–45 s to start (model load, graph capture, 8 engines and tablebase init).
  That gives about 1.5 min per 100-sim cell and about 3 min per 256-sim cell, plus about 11 min of calibration.
  Strong settings are Stockfish-bound: at `n65536`, about 130 ms per move adds about 2 min per cell.

### Resume without survivorship bias

A cell is the unit of resume, and its four match files are write-once:
- `games_<cell>.jsonl`, one row per game: cell label, pair id, half, opening id, our colour, opening root FEN and
  opening moves, the game's moves, plies, result, termination, our score, sims, the node setting, and Stockfish's
  realised nodes per move;
- `<cell>.pgn`, every game;
- `settings_<cell>.json`: the net path and sha256, the realised search record, temperature, seed and RNG, Syzygy
  path, the Stockfish command, binary sha256, options, `go` line, `id` lines and tablebase lines, the openings file,
  sha256, pair range and ids, draw rule, ply cap and the commit;
- `summary_<cell>.json`, written last: W/D/L, unresolved count, terminations and timings.
 `DONE` is written only after
`anchor_rule.py check` passes. That check requires:
- every pair of the chunk exactly once per colour;
- the net sha and sims;
- the search record equal to the loop arena's;
- the opponent's `go nodes N`, options, binary sha, `id` line and tablebase line;
- the openings sha and pair range;
- threefold and 600 plies;
- `git_head` = PIN.

A cell directory without `DONE` is moved aside to `<cell>.partial_<UTC>`, and the **whole cell is replayed**, never
its finished games alone. Nothing is deleted.

## Reported (no verdict, no rule)

`run_anchor/report.txt` and `report.json`, with the summary also logged to `arms.log`, report:
1. **Each net's score and Elo against each frozen setting at 100 and at 256 sims**, with pentanomial, W/D/L and
   unresolved-as-draw counts. A saturated cell gets a score and a one-sided bound instead of an Elo.
2. **Differences between nets through the common opponent** for V21−V16, VA21−V16, S19−S16, K19−K14, V21−K14,
   S19−K19, S19−K14, V16−K11, S16−K11, K14−K11, VA21−V21 and V21−S19, at each depth. Each is printed beside every
   banked direct match between the same two nets (pooled blocks).
3. **The depth-gap statistic** (gain at 100 sims minus gain at 256 sims) for each of those pairs, and **each net's own
   depth gain against Stockfish** (Elo at 256 minus Elo at 100).
4. Calibration scores and the frozen settings; realised Stockfish nodes per move (`lc0_reported_nodes` in every game
   row).

### Interpretation guide (stated in advance; NOT a rule, nothing is decided by it)

Read at setting A, or at B where A is saturated, for V21 − V16:
- **"The depth gap is also seen against the outside opponent"**: the anchor's depth-gap statistic for V21 − V16 has
  LB95 > 0, so the gain at 256 sims is smaller than at 100 against Stockfish too.
- **"Not seen"**: the anchor's gap statistic's interval includes 0 **and** the anchor's V21 − V16 interval at 256
  sims lies entirely above the direct reading's interval [+7.0, +51.6] (its LB95 > +51.6). Against Stockfish, the
  256-sim gain is then clearly larger than self-play read it, and the self-play ruler under-reads at 256 sims or
  over-reads at 100.
- **"Inverted"**: the anchor's V21 − V16 has UB95 < 0 at either depth.
- Anything else: **not resolved by this sample**.

**What "not resolved" will look like.** At the stated ±50–65 on the gap statistic, a true anchor gap equal to the
direct one (about +128) would be resolved with room to spare, and a true gap of zero would read roughly [−60, +60].
A true gap of about +40 to +70 is the case that reads "not resolved". That reading must not later be taken as "not
seen".

The same reading applies to any other pair:
- a difference through the anchor with LB95 > 0 means "the gain holds against Stockfish";
- UB95 < 0 means "it inverts";
- "the two rulers disagree on that pair" requires the anchor's interval and the direct match's interval **not to
  overlap**. Some disagreement is expected, because the two are different quantities (see Not claimed).

### Not claimed

- Elo against a fixed-node Stockfish is not an absolute rating. Ratios of node counts are not Elo differences.
- **A difference between two nets through a common opponent is a different quantity from their direct-match Elo.**
  The two nets' scores against Stockfish sit in different score regions than their head-to-head score, and Elo
  differences are not transitive across opponents of a different kind. Agreement in sign and rough size is the most
  that is expected; the guide compares intervals, never points.
- The anchor measures the **agent** (net plus search at N sims), not the net alone.
- A single opponent family can share blind spots with nothing else. Stockfish is code-independent of these nets and
  is not a teacher of the scratch loop: no Stockfish target is used anywhere in it.
- The e-rungs are not deterministic, so a replayed e-rung cell does not reproduce move for move.
- 200-game cells resolve about ±35 Elo each. Gaps between nets of under about 50 Elo are not resolved except for the
  V16/V21 pair.

## Confounds

- **One opponent setting per reading.** A and B are chosen with V16 at 100 sims, so nets far from V16 may sit near
  saturation at A; B exists for that reason.
- **Calibration openings are disjoint from the main openings**, so the selection does not condition the main cells'
  sample.
- **Same seed stream across nets** at a given chunk (common random numbers for our move sampling). It makes no
  difference to the expectation of any reading.

## Recovery

Nothing needs recovering. The run reads banked weights and writes only under `run_anchor/` and its log lines.
- `touch STOP_ALL` in the bank stops it before the next cell.
- A killed match leaves a cell without `DONE`; the next start moves it aside and replays it whole.
- A calibration FAILED stops before any main cell (exit 13). The fix is a record amendment that changes the ladder in
  `anchor_rule.py` (a new registered sha; any new rung gets a new name), then a relaunch. Finished calibration cells of
  unchanged rungs are kept and reused. Nothing is deleted.

## Dry run (CPU only; no net loaded, no GPU, no real match) — 2026-12-08

All runs used the installed bank copies, with outputs in a scratch directory (`ANCHOR_DRY=1`). The stand-in match
takes the real arguments and writes the same four write-once files with synthetic games.

- **Readiness refusal while the live chain runs**: `check_anchor_ready.sh` exited 1, listing:
  - arm VA's live driver (`arms_VA.pid`) and its live `run_x_VA_V/launcher.pid`;
  - the waiting `queue_vx.sh` and `queue_x.sh`;
  - the running `launch_scratch_VA.sh xmatch`;
  - #1865 and this PR unmerged.

  All 8 net shas, the Stockfish binary, the EVAL source and the reference arena record checked out. `run_anchor.sh`
  driven with that real check stopped at start with exit 3. Called from inside the driver's cell loop (4 calls), the
  real check never flagged the driver's own subshells as another bank script. A dry run with `ANCHOR_OUT` inside the bank was refused
  (exit 9). `STOP_ALL` exited 0 before any cell.
- **Cell enumeration**: 10 calibration cells, then 40 main cells in the stated order (A `c0` × 16, A `c1` × 4, B `c0` ×
  16, B `c1` × 4).
- **Resume without survivorship**:
  - a calibration cell killed after 20 of its 40 games was moved to `.partial_<UTC>` (its 20 rows kept) and replayed
    whole (40 fresh rows);
  - the same happened for a main `c1` cell killed after 100 of 200 games;
  - every other cell was skipped on its `DONE`.
- **Selection rule on synthetic scores**, re-run after the rule change, each case giving the expected A and B:
  - normal;
  - tie (goes to the stronger rung);
  - non-monotone (B skips a rung that scored higher than A);
  - the next rung only one game worse (−0.025) and a later rung 0.10 below A (B = that later rung);
  - a rung exactly 0.10 below A (qualifies);
  - A at the top rung, and no stronger rung 0.10 below A (B absent both times);
  - all too strong (FAILED, exit 3);
  - all too weak (FAILED);
  - missing rungs (FAILED).

  A full dry run of the re-stamped bank files completed all 50 cells. On the synthetic cells, a cell below 0.10 was
  reported as a score with a one-sided bound, and with B removed, the pairs saturated at A were reported UNREAD.
- **Validity check**: an untouched cell passed. Rejected:
  - `c_scale` 0.1 in the banked search, SyzygyPath dropped and no tablebase line (three INVALID lines);
  - one game row deleted (INVALID: pair incomplete).
- **Report**:
  - per-cell Elo, paired differences, gap statistics and own depth gains;
  - direct matches found by sha from the bank, with forked copies deduplicated: V16 − K11 at 256 counted once over
    400 games, reproducing V's record's +278.6 [+235.0, +330.9] to rounding (+278.5 recomputed from the pentanomial).
- **Real Stockfish, CPU, net stubbed**:
  - the patched match took `UCI_LimitStrength`/`UCI_Elo`/`SyzygyPath` and banked Stockfish's `id` line and its
    "Found 510 WDL and 510 DTZ" line;
  - realised nodes were about 4,096 at `go nodes 4096` and 64–78 at `go nodes 64`;
  - an unadvertised option (`NNCacheSize`) was refused.

## Readout (2026-12-08; reported only, no verdict)

The run started at 09:01:48 and wrote its report at 10:49:18, at pin `e1ee5c606`, which is #1865's merge commit. All 10
calibration cells and all 40 main cells finished. There was one GPU-gate refusal, in calibration cell `n65536`; the
cell was retried once and then completed. No cell was moved aside and replayed. Nothing below changes or adds to the
rules above. Every reading is set against the interpretation guide and the saturation rule as written.

### Verification from the banked per-game rows (not from the report text)

A separate standard-library script read every cell's `games_*.jsonl`, `settings_*.json`, `summary_*.json` and `DONE`.
It does not import `anchor_rule.py`. For all 50 cells it found:

- `DONE` present.
- Every pair of the chunk exactly once per colour, with half 0 = our white. That is 40 games per calibration cell,
  200 per `c0`/`c1` chunk, and 400 for each V16/V21 cell.
- The net's sha256 equal to the sealed sha of its row in the Nets table.
- The Stockfish binary sha `2764e7ef36be…`, `git_head` = the pin, and threefold with a 600-ply cap.
- The openings sha: `5b666289…` for main cells, `af4430f3…` for calibration.
- Banked `ours.search` equal to the loop arena's `search_candidate`.
- Realised sims, in every game row, equal to the cell's sims.
- `go nodes N` and the row's `lc0_nodes` equal to the rung's node setting. Options were `Threads=1` and `Hash=16`.
  `UCI_LimitStrength` was `true` with a matching `UCI_Elo` on e-rungs and `false` on n-rungs.
- The production Syzygy pair, and Stockfish's own "Found 510 WDL and 510 DTZ" line.
- No unresolved game: zero games reached the ply cap, so the unresolved-as-draw count is 0 in every cell.

Stockfish's realised nodes per move, from `lc0_reported_nodes` (no move lacks a value):

| rung | median realised nodes per move | range |
|---|---|---|
| every `go nodes 4096` rung (e-rungs and `n4096`) | 4,098 | 490–4,591 |
| `n1` | 45 | depth-1 floor; 3–318 |
| `n64` | 65 | 15–266 |
| `n1024` | 1,024 | |
| `n16384` | 16,393 | |
| `n65536` | 65,572 | |

**Independent recomputation.** The same script recomputed every value in this table from the per-pair scores. It used
its own delta method and, as a second method, a 4,000-draw paired bootstrap over opening pairs. Both agree with the
report.

| quantity | recomputed | report | bootstrap 95 % |
|---|---|---|---|
| V16 @ 100 vs B | −228.9 [−267.8, −194.4] | identical | |
| V21 @ 256 vs B | +136.0 [+101.7, +172.9] | identical | |
| K11 @ 100 vs A | +54.3 [+8.5, +102.0] | identical | |
| S19 @ 256 vs B | +159.8 [+113.3, +212.3] | identical | |
| VA21 @ 256 vs B | +205.0 [+155.0, +264.2] | identical | |
| V21 − V16 vs B, 100 | +131.7 [+82.7, +180.7] | identical | [+82.5, +181.3] |
| V21 − V16 vs B, 256 | −14.3 [−63.3, +34.6] | identical | [−62.1, +34.7] |
| S19 − S16 vs B, 256 | +131.9 [+60.6, +203.2] | identical | [+62.9, +205.4] |
| V21 − V16 gap vs B | +146.1 [+78.7, +213.5] | identical | [+79.8, +211.0] |

The five cells are the first five rows; the paired differences and the gap follow.

### Calibration and the frozen settings

V16 at 100 sims played 40 games per rung. Score, then W/D/L:

| rung | score | W/D/L |
|---|---|---|
| e1320 | 0.487 | 19/1/20 |
| e1600 | 0.188 | 7/1/32 |
| e1900 | 0.050 | 2/0/38 |
| n1 | 0.075 | 0/6/34 |
| n64 | 0.013 | 0/1/39 |
| n256 | 0.050 | 2/0/38 |
| n1024 | 0.000 | 0/0/40 |
| n4096 | 0.000 | 0/0/40 |
| n16384 | 0.000 | 0/0/40 |
| n65536 | 0.000 | 0/0/40 |

The rule froze **A = e1320** (nearest 0.5) and **B = e1600**, the first stronger rung at or below A − 0.10.

**Calibration versus the main cell for V16 @ 100 against e1320.**
- Calibration: 0.487 over 40 games on `cal20`.
- Main cell: 0.641 over 400 games on `main200` (0.645 on `c0` alone).
- The difference is +0.154.

That is just past the upper end (0.15) of the record's stated "±0.13–0.15" resolution. The realised calibration
standard error was 0.093, so its 95 % half-width was ±0.18, wider than stated, and the difference is within it
(z ≈ 1.6 against both cells' errors).

A was therefore softer than "near 50 %" for V16 itself, and more so for the stronger nets:
- **five of the eight nets are saturated against A at 256 sims**: S16, S19, V16, V21 and VA21;
- no net is saturated against A at 100 sims;
- no cell is saturated against B.

Under the saturation rule, every pair involving one of those five nets at 256 sims is read only at B.

### 1. Each net against each setting

Each entry is the score, then Elo against the setting with its 95 % interval. A saturated cell (score > 0.90) shows
its score and a one-sided bound, with no Elo. 200 games per cell; 400 for V16 and V21.

| net | A (e1320) @ 100 | A @ 256 | B (e1600) @ 100 | B @ 256 | own depth gain vs B (256 − 100) |
|---|---|---|---|---|---|
| K11 | 0.578, +54.3 [+8.5, +102.0] | 0.780, +219.9 [+166.9, +283.8] | 0.205, −235.4 [−306.0, −178.6] | 0.395, −74.1 [−127.0, −24.3] | +161.4 [+84.1, +238.6] |
| K14 | 0.535, +24.4 [−22.1, +71.7] | 0.853, +304.8 [+247.7, +379.3] | 0.180, −263.4 [−333.6, −207.8] | 0.492, −5.2 [−49.8, +39.2] | +258.2 [+188.3, +328.1] |
| K19 | 0.665, +119.1 [+67.5, +176.3] | 0.823, +266.4 [+208.8, +339.8] | 0.207, −232.8 [−296.6, −180.4] | 0.465, −24.4 [−70.4, +20.8] | +208.4 [+132.6, +284.3] |
| V16 | 0.641, +100.9 [+67.4, +136.4] | 0.901, saturated, ≥ +333.3 | 0.211, −228.9 [−267.8, −194.4] | 0.704, +150.3 [+115.7, +188.0] | +379.2 [+327.8, +430.5] |
| V21 | 0.801, +242.2 [+204.3, +285.8] | 0.946, saturated, ≥ +434.0 | 0.364, −97.1 [−131.9, −64.1] | 0.686, +136.0 [+101.7, +172.9] | +233.1 [+185.9, +280.3] |
| S16 | 0.777, +217.3 [+164.5, +281.0] | 0.922, saturated, ≥ +353.7 | 0.367, −94.3 [−144.6, −47.6] | 0.540, +27.9 [−12.6, +69.1] | +122.2 [+67.5, +176.9] |
| S19 | 0.713, +157.7 [+112.3, +208.7] | 0.925, saturated, ≥ +361.7 | 0.380, −85.0 [−138.6, −35.2] | 0.715, +159.8 [+113.3, +212.3] | +244.8 [+172.3, +317.3] |
| VA21 | 0.845, +294.6 [+239.7, +365.1] | 0.955, saturated, ≥ +443.3 | 0.522, +15.6 [−31.6, +63.5] | 0.765, +205.0 [+155.0, +264.2] | +189.4 [+122.4, +256.4] |

The own depth gains against A are +165.6, +280.4 and +147.3 for K11, K14 and K19. The other nets' are saturated.

**Resources.**
- **GPU**: 1 h 47.5 min of wall time from start to report, against the record's estimate of about 2 h (range
  1.5–3 h).
  - The 50 match processes held the GPU for 4,331 s (1.20 h) from start to done.
  - Of that, 3,778 s (1.05 h) was game play, and 3,435 s was our search time.
  - The remaining ≈ 35 min was between cells: the readiness check, the GPU gate's idle samples before each cell, and
    the one gate retry.
- **CPU** was not metered. The configured ceiling was 8 single-thread Stockfish processes plus the match process with
  2 torch threads, about 10 of 32 cores, at `nice -n 5`.

### 2. The depth gap (V21 − V16), by the guide

The guide reads A, or B where A is saturated. Against A at 256 sims both V16 and V21 are saturated, so the gap is
read at B.

| | 100 sims | 256 sims | gap (100 − 256) |
|---|---|---|---|
| anchor, through B (paired, 400 games per cell) | +131.7 [+82.7, +180.7] | −14.3 [−63.3, +34.6] | **+146.1 [+78.7, +213.5]** |
| anchor, through A (paired) | +141.3 [+87.5, +195.1] | saturated | — |
| direct (pooled 800 games) | +157.7 [+132.1, +184.9] | +29.2 [+7.0, +51.6] | +128.5 |

Guide word: **"the depth gap is also seen against the outside opponent"**. The anchor's gap statistic has LB95
+78.7 > 0.

The other two words do not apply:
- "inverted" needs UB95 < 0 at either depth, and the 256-sim upper bound is +34.6;
- "not seen" needs the gap interval to include 0.

At 256 sims the anchor's interval for V21 − V16, [−63.3, +34.6], overlaps the direct interval [+7.0, +51.6]. At 100
sims, both anchor readings overlap the direct one.

### 3. The registered readings, seen through the anchor

Each difference through Stockfish is a **different quantity from direct-match Elo** (see Not claimed). The guide
compares intervals, not points. Pairs whose cells cover the same openings are **paired**. A pair involving a 400-game
V16/V21 cell and a 200-game cell is treated as **independent**, as registered, and so is wider. The two cells still
share openings: the 200-game cell's 100 pairs are a subset of the 400-game cell's 200. The registered independent
treatment is therefore conservative if the correlation between the two cells is positive.

Below, "not resolved by this sample" is the guide's wording for an interval that includes 0.

- **K's line, K11 → K14 → K19.** All paired. A at 256 is unsaturated for K, so it is read at both settings.

  | step | A @ 100 | A @ 256 | B @ 100 | B @ 256 |
  |---|---|---|---|---|
  | K14 − K11 | −29.9 [−96.2, +36.3] | +84.9 [+5.6, +164.2] | −28.0 [−113.0, +57.0] | +68.9 [+1.5, +136.2] |
  | K19 − K14 | +94.8 [+27.5, +162.0] | −38.4 [−133.0, +56.2] | +30.6 [−53.1, +114.3] | −19.1 [−79.5, +41.2] |
  | K19 − K11 (computed for this readout) | +64.8 [−6.7, +136.4] | +46.5 [−36.7, +129.7] | +2.7 [−84.4, +89.7] | +49.7 [−16.1, +115.5] |

  The only direct reading on this line is K19 − K14 at 256, −53.4 [−86.5, −21.2]. It overlaps both anchor readings.
  - K14 − K11 at 256 holds against Stockfish at both settings (LB95 > 0, barely).
  - K19 − K14 holds at A at 100 sims only.
  - Every other step, and K19 − K11 at every reading, is not resolved by this sample.
- **V16 − K11** (independent).
  - Through B: +6.6 [−65.6, +78.7] at 100, not resolved by this sample, and +224.4 [+162.0, +286.7] at 256.
  - Through A at 100: +46.6 [−11.2, +104.4].
  - Direct at 256: +278.6 [+235.0, +330.9], as the arm V and arm S records quote it (stored 278.548; the report
    prints +278.5). It overlaps the anchor.
  - The gain holds against Stockfish at 256 sims.
- **S16 − K11** (paired).
  - Through A at 100: +163.1 [+87.4, +238.7].
  - Through B: +141.1 [+64.8, +217.5] at 100 and +101.9 [+40.0, +163.8] at 256.
  - The gain holds against Stockfish at every reading.
  - Direct at 256: +261.9 [+220.6, +310.8]. It **does not overlap** the anchor's reading at 256 (see section 4).
- **S19 − K19** (paired).
  - Through B: +147.7 [+69.1, +226.4] at 100 and +184.1 [+117.4, +250.9] at 256. These hold, and overlap the direct
    +199.1 [+163.4, +238.9] and +170.6 [+133.4, +211.7].
  - Through A at 100: +38.5 [−33.4, +110.5], not resolved by this sample (the interval includes 0). It is still narrow
    enough to exclude the direct reading: the two **do not overlap** (see section 4).
- **VA21 − V21** (independent).
  - Through B: +112.8 [+54.7, +170.9] at 100 and +69.1 [+4.7, +133.5] at 256. Both hold, and both overlap the direct
    +109.5 [+85.2, +134.8] and +112.8 [+89.4, +137.2].
  - Through A at 100: +52.4 [−20.8, +125.7], not resolved by this sample; it overlaps the direct reading.
- **VA21 as the strongest net against B.**
  - At 100 sims it is resolved:
    - VA21 scores 0.522, and the next best are S19 at 0.380 and V21 at 0.364;
    - VA21 − S19 is +100.7 [+34.3, +167.0], paired, computed for this readout;
    - VA21 − V21 is +112.8 [+54.7, +170.9], independent.
  - At 256 sims VA21 has the highest point (+205.0), but it is not resolved above S19 or V16:
    - VA21 − S19: +45.3 [−22.7, +113.2], paired;
    - VA21 − V16: +54.7 [−9.9, +119.4], independent;
    - VA21 − V21: +69.1 [+4.7, +133.5], which does resolve.

### 4. Where the two rulers disagree (non-overlapping 95 % intervals)

The report sets **19** anchor differences beside a banked direct match. **4** do not overlap:

| pair | depth, setting | through the anchor | direct |
|---|---|---|---|
| S19 − S16 | 256, B | +131.9 [+60.6, +203.2] (paired) | +13.9 [−20.3, +48.4] |
| S16 − K11 | 256, B | +101.9 [+40.0, +163.8] (paired) | +261.9 [+220.6, +310.8] |
| S19 − K19 | 100, A | +38.5 [−33.4, +110.5] (paired) | +199.1 [+163.4, +238.9] |
| VA21 − V16 | 256, B | +54.7 [−9.9, +119.4] (independent) | +177.2 [+142.1, +216.0] |

The other 15 overlap. They are V21 − V16 (A 100, B 100, B 256), S19 − S16 (A 100, B 100), K19 − K14 (A 256, B 256),
VA21 − V21 (A 100, B 100, B 256), V21 − K14 (B 256), S19 − K19 (B 100, B 256), S19 − K14 (B 256) and V16 − K11
(B 256).

**Chance rate.** Suppose both rulers measured the same quantity, with independent errors at these interval widths. Two
95 % intervals would then fail to overlap in about 0.17 of the 19 comparisons in total. Four were observed. The record
states that the two are different quantities, so some disagreement was expected. This count does not say which ruler
is off.

The 19 comparisons are not independent of each other. S19 − S16 and S16 − K11 at 256 against B share the cell S16 @
256 vs B, +27.9 [−12.6, +69.1]. Each departs from its direct reading in the direction a low reading of that cell would
produce. That shared cell is a fact about the comparisons; it does not remove either disagreement.

**Follow-ups that would resolve one** (none is registered or run):
- Play chunk `c1` (pairs 100–199) for S16 and S19 at 256 against B. That gives 400-game cells for the two S
  disagreements.
- Play `c1` for S19 and K19 at 100 against A.
- Play `c1` for VA21 at 256 against B. VA21 − V16 would then become a paired difference over the same 200 pairs.

Each would need its own record before any compute.

### 5. Absolute level

The limiter's Elo label is **nominal**. `UCI_Elo` is calibrated by Stockfish's authors at a time control, not at
`go nodes 4096`, so "e1320" names a setting, not a rating.

With that caveat:
- V16 at 100 sims scores about even (0.49 in calibration) to 0.64 against the 1320-labelled limiter, and 0.19–0.21
  against the 1600-labelled one.
- The strongest cell, VA21 at 256 sims, scores 0.765 against e1600.
- Against full-strength Stockfish, measured for V16 at 100 sims only:
  - from `n1024` up, every game was lost (0 of 160 points);
  - below that it scored a few draws and wins: `n1`, the depth-1 floor, 0/6/34; `n64` 0/1/39; `n256` 2/0/38.

The other nets were not played at full strength. Elo against these settings is relative to them only.

### Limits

- One loop seed per arm, so any difference between arms includes that arm's seed.
- 200 games per cell (400 for V16 and V21). Differences under about 50 Elo between 200-game cells are not resolved.
- The limiter rungs are randomised: Skill uses a time-seeded PRNG, so a replayed e-rung cell differs move for move.
- A difference through an opponent is not a direct-match Elo (Not claimed).
- No rung was added after calibration, and there is no setting weaker than A. Five nets are therefore readable at 256
  sims only through B.

### What the ladder shows for the loop's design question (observation, not a cause)

The report prints 14 depth-gap statistics (gain at 100 sims minus gain at 256 sims, same pair, same setting). **Six
exclude 0, three in each direction:**

| pair | setting | at 100 | at 256 | gap (100 − 256) | treatment |
|---|---|---|---|---|---|
| V21 − V16 | B | +131.7 | −14.3 | **+146.1 [+78.7, +213.5]** | paired |
| K19 − K14 | A | +94.8 | −38.4 | **+133.1 [+24.8, +241.5]** | paired |
| VA21 − V16 | B | +244.5 | +54.7 | **+189.8 [+101.8, +277.8]** | independent |
| S19 − S16 | B | +9.3 | +131.9 | **−122.7 [−213.8, −31.5]** | paired |
| K14 − K11 | A | −29.9 | +84.9 | **−114.8 [−213.1, −16.6]** | paired |
| V16 − K11 | B | +6.6 | +224.4 | **−217.8 [−313.1, −122.4]** | independent |

The other eight are not resolved by this sample:
- K19 − K14 at B, +49.8 [−48.7, +148.3];
- K14 − K11 at B, −96.8 [−199.6, +6.0];
- V21 − K14 at B, +25.1;
- S19 − K19 at B, −36.4;
- S19 − K14 at B, +13.4;
- S16 − K11 at B, +39.2;
- VA21 − V21 at B, +43.7 [−43.0, +130.4];
- V21 − S19 at B, +11.7.

Two of the six share a 256-sim reading that disagrees with the direct ruler in section 4: S19 − S16 at B and
VA21 − V16 at B.

**K14 → K19.** The V16 → V21 shape is seen against A: +94.8 at 100, −38.4 at 256, gap +133.1 [+24.8, +241.5]. It is
not resolved against B: +30.6 [−53.1, +114.3] at 100, −19.1 [−79.5, +41.2] at 256, gap +49.8 [−48.7, +148.3].

**What this supports.**
- The depth gap is seen for **V16 → V21**. That is the registered guide reading of section 2, unchanged.
- It is **not a general property of later generations in this sample**. Some steps gain more at 256 sims than at 100
  (S16 → S19 against B, K11 → K14 against A).

It does not identify a cause.
