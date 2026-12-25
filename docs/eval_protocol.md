# Evaluation protocol for architecture / target candidates

Choose measurements for the claim being tested. Frozen-target agreement, offline
learning, playing strength and throughput are different outcomes. This protocol
supersedes blanket arena-size and offline-seed gates in older experiment records.
Historical measurements below retain their original settings and limitations.

## Staged decisions

Before new training compute, use relevant banked data or a bounded target/offline
screen. Record the hypothesis, simpler control where useful, deciding metric,
threshold, uncertainty method, budget and readout horizon in an
[experiment record](experiments/README.md). Choose sample size and seeds for the expected effect
and variability; there is no universal two-seed or 1,000-game requirement.

1. **Target or mechanism screen.** Frozen deep-SF regret can price teacher agreement;
   Brier/ECE describe calibration. Use them to reject candidates only when the
   preregistered hypothesis makes that criterion relevant. For a proposed SF blind-spot
   improvement, SF agreement alone cannot decide the claim: preregister an appropriate
   independent measurement or bounded playing test before spending more compute.
2. **Bounded training comparison.** When needed, use matched controls, a frozen holdout
   and a declared training budget (steps, ingested views or wall time according to the
   question). Sampling/loss-weight changes benefit from an offline outcome screen that
   can detect broad regressions. Choose seeds and horizon explicitly; a short negative
   result on co-adapted weights is conditional on that starting point.
3. **Paired playing evaluation.** Use an arena to support strength claims. Choose
   `matched_sims` to compare quality at a fixed search budget, or `matched_time` to
   assess the intended deployed engine including latency. Run both when the comparison
   needs to separate quality from throughput. A Python prototype's wall-time result
   describes that prototype; it does not predict a future native implementation.

Record results and uncertainty against the precommitted rule. An inconclusive result
can stop at the declared budget; it does not require automatic scaling. Keep raw
observations and provenance so later estimator changes reuse the same sample.

## Instruments and comparability

For holdout comparisons, evaluate candidate and reference on the same frozen replay
set and measurement code. `test_wdl_loss` changed on 2026-07-26 from a hard one-hot
diagnostic to the blended optimizer loss; the old diagnostic remains
`test_wdl_onehot_loss`. A delta across those definitions is not meaningful.

For PGN books, the arena and self-play replay up to the configured ply limit
from each game's FEN header (the standard start when omitted). The root and
moves together identify a weighted book entry. Games with parser errors are
skipped, since their surviving moves may be only a prefix. For positions with
no book moves, use the arena's `--openings-fen` option.

A paired arena uses the production UHO opening book by default, plays each opening
with colors swapped, and computes Elo intervals from pentanomial pair scores. The
opening pair is the unit of analysis. Example commands below are illustrative budgets,
not launch instructions or fixed sample-size requirements:

```bash
PYTHONPATH=. python scripts/arena_standard.py \
    --candidate <candidate.pt> --reference <reference.pt> --games 100 \
    --mode matched_sims --search-shape training --sims 64 --max-seconds 1800

PYTHONPATH=. python scripts/arena_standard.py \
    --candidate <candidate.pt> --reference <reference.pt> --games 100 \
    --mode matched_time --ms-per-move 100 --max-seconds 1800
```

- `matched_sims` requires `--search-shape`: use `training` for the training loop and
  `play` for the match configuration. Realized settings are printed and recorded.
  Before 2026-07-29 arenas used a third shape (play with zero virtual-loss weight);
  those numbers are not directly comparable with the later named shapes.
- `matched_time` uses UCI subprocesses. It rejects in-process search flags; configure
  the subprocesses with `--uci-args` and verify the intended implementation is loaded.
  Before PR #1263 the UCI default was `--walkers 2` (the PUCT walker pool), so
  `matched_time` Elo and `scripts/validate_time_mgmt.py` readings banked before it
  measured the walker pool (unless `--uci-args` passed `--walkers 1`), not the classic
  Gumbel search the engine now ships. Since PR #1276 a UCI `movetime` search stops one
  measured chunk before its deadline instead of overrunning it by up to a chunk
  (measured on CPU, chunk 256: median time-to-bestmove 919 vs 996 ms at `movetime
  1000`, 61 vs 88 ms at `movetime 100`; before, 4 of 15 and 5 of 20 moves overran the
  budget, after, none). `matched_time` / movetime results banked before #1276 are
  therefore not comparable with results after it. Clock games are unchanged.
  Since PR #2211 (`HistoryFill`) the engine fills the history frames of positions it was not
  told. `matched_time` sends only the opening's last position, never its moves, so all its
  games change, whatever the book: to repeat an older result pass
  `--uci-args "--no-history-fill"`. `scripts/validate_time_mgmt.py` sends the moves an
  opening row holds, so its games change with bare FEN/EPD openings; it has no flag for the
  old input ([record](experiments/2026-12-25-missing-history-frames.md)).
- Set `CHESS_ANTI_ENGINE_LIVE_CONFIG` when claiming production equivalence; see
  [operations](operations.md). Record each engine's tablebase settings and coverage,
  checkpoint architecture, code revision and effective search shape.
- Use `--max-seconds` for a bounded readout. The arena scores completed pairs, drops
  incomplete pairs and records truncation; with no completed pairs it exits 3.
  An external kill alone may lose the final buffered report.
- Results append to `runs/arena_results.jsonl`. Budget shared CPU/GPU resources before
  launching; a simulation count or allocator fraction is not a safety guarantee.
- **Search-type defaults are Gumbel since 2026-11-14.** `chess_anti_engine/arena.py`
  (`--mcts`), `play_match_batch`, the worker arena task (`arena.mcts`), `run.py --mcts`,
  `SearchConfig.mcts_type` and the `mcts` config key all used to default to PUCT; they
  now default to `gumbel`, the search the production yaml runs. `scripts/arena_standard.py` and
  `scripts/match_checkpoints.py` always defaulted to Gumbel and are unaffected. Only
  `chess_anti_engine/arena.py` and the worker arena task changed ruler: a reading from
  either banked before that date without an explicit `--mcts` / `arena.mcts` measured
  PUCT and is not comparable with one after it.
- **Selfplay/arena PUCT is retired (2026-11-14, later the same day).** The compiled
  selfplay/arena PUCT driver (`run_mcts_many_c`) and the pure-Python PUCT search were
  deleted; selfplay, arena and puzzle eval have one search, compiled Gumbel. `puct` (any
  case) is now refused at every boundary that took it: `--mcts` on `arena.py`, `run.py`,
  the worker and the play-batch bench, `arena.mcts`, the `mcts` config key (fatal at
  launch, declined on a live reload), `SearchConfig`, `play_match_batch` and
  `run_puzzle_eval`. An **explicit-PUCT arena reading** (`--mcts puct` / `arena.mcts:
  puct`) can no longer be reproduced on `main` after the merge of #1305. Reproduce
  it from tag `pre-slim-20261113`, or from any `main` commit before the merge of
  #1305 (e.g. that merge commit's first parent); `mcts/puct_c.py` exists on `main`
  until that merge. The UCI engine's PUCT paths (pucv, multi-GPU pool,
  root-parallel Gumbel; the walker pool was deleted later, #1786) are separate
  and unchanged.
- **Puzzle eval is not comparable across 2026-11-14.** The training puzzle eval
  (`puzzle_interval > 0`, off in production) used to call `run_puzzle_eval` with no
  search arguments, i.e. the pure-Python PUCT search. It now runs the compiled Gumbel
  search with the selfplay search shape (including
  `gumbel_target_batch`/`gumbel_vloss_weight`) at temperature 0 and no root noise. The
  old puzzle PUCT path kept `MCTSConfig`'s default 0.25 Dirichlet root noise, so its
  answers depended on the rng. `run_puzzle_eval` accepts only `search="gumbel"`; `puct`
  is refused and `python_puct_reference` no longer exists.
  **`scripts/eval_puzzles.py --mode search` is now Gumbel-only**: it is an alias of
  `--mode gumbel` (same search, same `gumbel` log label). It was the pure-Python PUCT
  until 2026-11-14 and the compiled PUCT driver briefly that day, so a `--mode search`
  reading banked before the retirement is **not comparable** with one after it. Puzzle
  accuracies banked before and after this change measure different searches and must not
  be compared.
- **The game-end draw rule is part of the instrument (#1604, merged 2026-12-02 in #1622).**
  `arena_standard.py`, `match_vs_uci.py`, `selfplay/match.py` and the strict collect now
  default to `--draw-rule threefold`: drawn only once a position HAS occurred three
  times, or at halfmove clock 100. Before that they ended a game as soon as the side to
  move COULD claim (`claimable`, still available). 13–21 % of games in the banked strict
  pools ended on such a claim, so a result banked before the change is comparable only
  with one run under `--draw-rule claimable`. Every arena result row and match game
  row records `draw_rule`; game logs (fingerprint) and PGNs (`[DrawRule]`) carry it when
  it is not `claimable`, and an untagged or unrecorded file means `claimable`. A resume
  under another rule is refused, and the pooling readers (`ordo_pooled_fit.py`,
  `arena_seat_balanced_pool.py`) refuse to mix rules. A record states its rule; launchers
  of frozen runtimes predating the flag play `claimable` and pass no flag.
  **With `--syzygy` the rule also changes the search.** The strict in-search probe
  follows it: under `threefold` a clock-99 leaf is no longer a claim draw, and (from
  #1686, merged into main as `b1005f002`) a positive-clock ±2 leaf whose
  `|dtz| + clock >= 101` gets the draw value, never a solved status. `claimable`
  searches as before. Rows written under `threefold` with `--syzygy` from `fd27265ab`
  until `b1005f002` were searched without the draw value. Their game logs lack
  `syzygy_leaf_dtz_draw` in the fingerprint, so they do not resume into later runs and
  `arena_seat_balanced_pool.py` does not pool them with later legs; their result rows
  lack the field (later rows carry it, null under `claimable`). `ordo_pooled_fit.py`
  reads PGNs, which record the rule (`[DrawRule]`) but not this change, so it pools
  them without a refusal: select its PGNs by their `[GitSha]` tag, whether that commit
  contains `b1005f002`. Strict selfplay collects record the change through their code
  identity.

## Historical instruments and measurement notes

The following sections document instruments and dated comparisons. Read the relevant
section when using that instrument; local installation paths and performance numbers
must be verified on the machine being used.

## Exchange-rate curves

- **Search exchange rate (sims → Elo).** How much strength one doubling of
  search buys; equivalently, what a throughput regression costs:

  ```bash
  PYTHONPATH=. python3 scripts/elo_vs_sims.py \
      --checkpoint <ckpt> --games-per-rung 400 --search-shape training
  ```

  Arenas the checkpoint against itself at sims {32, 64, 128, 256, 512},
  adjacent rungs paired (~200 pairs per rung), and prints Elo-vs-previous-rung
  with CI. Re-run when the architecture or search changes materially; the
  curve is checkpoint-specific.

- **Loss exchange rate (holdout delta → Elo).** Not a script — it is the
  tracking table below, accumulated one candidate at a time.

## Variance notes

- Defaults are temperature 0.1 with root Gumbel noise in `matched_sims`
  (mirrors `scripts/match_checkpoints.py`). Fully deterministic play
  (`--temperature 0 --no-gumbel-noise`) makes self-play pairs carry zero
  information — both games of a pair mirror each other exactly — so keep the
  noise on for self-referenced runs like `elo_vs_sims`.
- Precision depends on observed pair variance. The completed H20 development
  banks had roughly ±18–19 Elo intervals at 500 pairs; 128 pairs would give about
  ±35 Elo near the null at the same variance. Small screens identify large
  differences; more games and independent training seeds answer finer questions.

## A seat with another net's value, or a recalibrated value

`scripts/arena_standard.py --candidate-value-from CKPT` plays the candidate's
policy with CKPT's WDL. Both nets run a full forward on every batch, because the
checkpoints have separate trunks. The bank's hybrid arms ran 2.4–3.5× the wall
of a plain arm without CUDA graphs.

`--candidate-value-recal T,b` turns the WDL logits (W, D, L, side to move) into
`logits / T + [0, b, 0]` at every forward, root and leaves. Alone it costs no
second forward. Both options also exist as `--reference-*` for the reference
seat.

- **Recorded.** The settings (the value-from path and `[T, b]`) are in the
  game-log fingerprint, so a hybrid run keys its own log and cannot resume or pool
  as a plain one. The value-from sha256 and `[T, b]` are in the provenance block,
  the result row (`candidate_value` / `reference_value`) and the PGN tags
  (`CandidateValueFrom[SHA256]`, `CandidateValueRecal`). A default PGN engine name
  gets a `+V<net>` / `+recal(T,b)` suffix.
- **Refused combinations.** `--compile on` is refused; `auto` resolves to off,
  and on CUDA the evaluator's graphs capture the hybrid's eager forward. Also
  refused: `--volatility-*` and `matched_time`.
- **Identity controls (tests).** Value from the seat's own checkpoint with
  `1,0` plays the plain seat's games move for move. A W/L-swapped value flips
  the evaluator's WDL and declines a free queen.
- **Fitting T and b.** Use `scripts/fit_value_recal.py`. It runs the head-swap
  bank's cross-entropy-to-the-reference fit, and given the bank's logits it
  reproduces the bank's parameters exactly. Fit on rows disjoint from the
  match's openings, for example a simple-RL collect's hold-out games
  (`--collect-dir`), and pre-register the rows.

## A crashed match is resumable — never replay a finished game

Both drivers (`scripts/arena_standard.py`, `scripts/match_vs_uci.py`) append one
flushed JSONL record per FINISHED game to a **game log**, so a run that dies
mid-match leaves every game that ended. 2026-08-21 is why: a 128-game compiled
arena OOMed at ply 20 with ZERO games persisted, and its relaunch lost its first
minutes the same way.

- **Where**: `--games-out <path>`. Default for the arena is
  `runs/arena_games/<label>.<settings-fingerprint>.games.jsonl`; for
  `match_vs_uci` it rides `--pgn-out` when that is given, else
  `runs/match_games/`. It is deliberately NOT derived from the arena's `--out`,
  which is the shared append-only aggregate every arena in history writes to.
- **Resume**: `--resume` keeps what finished and plays only the remainder, then
  scores everything as one match. The arena keeps COMPLETE PAIRS only — a pair
  with one coloring played is discarded and replayed, because the pentanomial's
  sampling unit is the pair. The result record carries `resumed_pairs`,
  `resumed_orphan_pairs` and `game_log`, so a row that is a splice of two
  processes says so.
- **It refuses to mix.** The log header stores a fingerprint of every setting
  that defines the population and the ruler (nets/engines, seed, games,
  openings, mode, sims or budget, search shape, syzygy). `--resume` onto a
  changed one names the difference and exits. Execution knobs are deliberately
  NOT in the fingerprint — resuming an OOMed arena at a lower
  `--max-concurrent-games` is the main use.
- **Several games at a time in `match_vs_uci`**: `--slots N` plays N opening pairs at once, each slot with its own two
  engines, only when both seats have native fixed nodes. Games are logged in schedule order, so the log always holds the
  first games of the schedule, and `--resume` continues it with the same N. N is in the fingerprint, unlike an execution knob: the
  harness cannot know that an engine plays the same moves beside others, so a match that must go on with another N starts again.
- **To stop such a match on time, use `--wall-limit-s`, not `timeout`.** It starts no new pair after the limit, finishes the
  started ones, prints the figures over the pairs played and exits 3. Counting whatever had finished when `timeout` ended
  the harness favours short games, the more the more slots there are. The limit counts from zero again at every `--resume`: the
  log says so, and the events file beside the game log keeps each later limit (`wall_limit_restarted`).
- **Without `--resume`, an existing log for the same settings is an error.**
  Appending would silently pool two runs. `scripts/daily_gate_ratchet.sh` passes
  `--resume` for exactly this reason: its same-day retry of a series is the same
  invocation, and it now continues that attempt instead of replaying it.
  This includes header-only logs: zero finished games does not prove the writer
  stopped. Automatic takeover never clears such a log. Choose a distinct output
  path, or explicitly resume only after confirming the prior writer stopped and
  continuing that run is authorized; a user-stopped run is not restart permission.
- ⚑ A resumed PGN keeps the discarded orphan game (append-only). Its
  replacements carry `ResumeReplay "1"`, so for any `PairId` that has the tag,
  the games WITHOUT it are the stale ones — drop those before a pooled fit.
- ⚑ **A resumed game is NOT the game that was lost.** Arena play draws every
  board's moves from ONE `np.random.default_rng(seed)` shared across all active
  boards, so the replayed pairs are new games. In the 2026-11-19 head-swap bank
  (f12_A_full), a game that was unresolved at 300 plies came back as a
  109-ply win. That makes `--resume` a selection whenever the crash correlates
  with the games in flight, most of all after a max-plies abort. A registered
  match does not resume: it is played in looks, and `--pause-marker` holds state,
  so pausing is safe.
  - A look killed for an outside reason (OOM, CUDA error, power) is rerun whole on
    its own seed: a fresh run on the same seed and commit is deterministic.
  - That determinism means rerunning a **max-plies-aborted** look on its own seed
    reproduces the abort exactly (same game, same moves). Such a look is void. It
    is reported with its `.unresolved.jsonl` sidecar, and it is rerun whole on its
    pre-registered BACKUP seed only after the stop-and-report tripwire, with the
    owner's decision.
  - Rerunning on the backup seed is itself a selection: it conditions on no abort.
    That is acceptable only because P(abort) is negligible at the registered
    600-ply limit (13,707 banked games, longest 298 plies).

### A game that reaches `--max-plies` under strict Syzygy

With `--syzygy`, a matched-sims game that reaches `--max-plies` while it is
neither over nor tablebase-resolved is handled by `--on-max-plies`:

- **`abort` (default).** Before raising "refusing a fabricated draw", the run
  writes EVERY game unresolved at that moment to `<games-out>.unresolved.jsonl`
  (repairing a torn final line first), and writes every game that did finish to
  the game log and PGN as usual. The
  sidecar records the start FEN, the UCI and SAN moves, the final FEN, the ply
  count, result `*` and the log fingerprint. The game is not written to the game
  log, which is the resume's commit record, nor to the match PGN, where Ordo
  would drop a `*` game.
- **`draw`.** The game is scored 0.5 and written as a draw with termination
  `max_plies`.
  - The choice is bound into the settings fingerprint, so a `draw` run never
    resumes into or pools as an `abort` run. It is recorded in the fingerprint
    only when it is not the default, so existing fingerprints are unchanged.
  - `draw` is refused without `--syzygy`, because a non-strict arena already
    scores every capped game a draw. A non-strict row records
    `on_max_plies: "draw_non_strict"`, the policy it actually applied.
  - Every PGN game is stamped `OnMaxPlies`.
  - The result row records `on_max_plies` and `max_plies_unresolved`, the
    number of scored games that reached the cap. A non-Syzygy arena counts its
    capped draws there too.
  - The row also records `max_plies_unkeyable_rows`, game-log rows the count
    could not key, which are skipped, never fatal. It also records
    `max_plies_aborts_banked`, the games an earlier abort of this log banked in
    the sidecar: a resumed run's evidence.
  - simple-RL `evaluate` carries `max_plies_unresolved` into its results
    summary.

The default `--max-plies 300` is too short for a long registered match. The 13,707
completed games in the 2026-11-19 and 2026-11-21 banks reach a p99.9 of 262
plies and a maximum of 298, and four arms aborted at 300 (about 3e-4 per game).
Registered pilot matches use `--max-plies 600 --on-max-plies abort` (see
`docs/experiments/2026-11-21-rl-run1-pilot-launch-record.md`).

## Pooled multi-player ratings (Ordo) — when 3+ arms play a round robin

A paired arena answers ONE A/B. For three arms (Tier-13 A/B/C) it answers three
of them separately and cannot use the indirect comparisons. Ordo fits all
players jointly from pooled PGN, models white advantage and draw rate, and
tolerates unequal pair counts per matchup.

**Produce the PGN**: `scripts/arena_standard.py --pgn-out <file>` (default OFF;
the run is unchanged when it is unset). **Fit it**:
`PYTHONPATH=. python3 scripts/ordo_pooled_fit.py <pgn>... --anchor <name>`.
Ordo lives at `~/local_engines/ordo/ordo` (built from source, v1.2.6,
commit `17eec774`); it is NOT in this repo.

What was measured, on synthetic paired-opening data at known ratings:

- **Ordo's point estimate matches ours.** On independently simulated
  two-player games, Ordo's rating difference and `arena_standard`'s pentanomial
  Elo agree to a mean of +0.4 Elo (max 1.7 over 30 reps at 400 games). Both
  estimators are unbiased, so a MATERIAL gap between them is a bug, not a
  modelling choice. This is the real agreement test — the games are fresh
  draws, not derived from either estimator's output.
- **⚑ The BANKED-row comparison is a check on `-z`, NOT an agreement test.**
  Reconstructing three banked arena rows from their pentanomial counts
  reproduces the banked Elo to 0.04 Elo (+49.00 vs +48.96, +21.60 vs +21.57,
  −3.50 vs −3.47) — but that is close to tautological and must not be quoted as
  independent corroboration. **Measured:** for two players with balanced
  colours, Ordo's rating is a function of TOTAL SCORE alone — holding the score
  at 0.57 and sweeping the draw fraction from 0.10 to 0.75 returns **exactly
  49.00 every time**. Pentanomial Elo is likewise a function of total score, and
  a pentanomial reconstruction preserves total score exactly, so the two must
  agree whenever the SCALE is right. What the check therefore falsifies is the
  scale constant, and it does that with ~10× margin: the same data reads
  **+49.00 at `-z 200.2409` and +49.40 at Ordo's default `-z 202`**, against a
  banked +48.96. It also means the DD/WL reconstruction ambiguity cannot move
  the point estimate — the earlier caveat about it was over-cautious.
- **Ordo cannot exploit our mirrored pairs.** Its entire per-game state is
  `{whiteplayer, blackplayer, score}` (`mytypes.h:90`), and `-s` is a
  PARAMETRIC Monte Carlo that regenerates every game independently from the
  fitted model (`sim.c: simulate_scores`) — not a bootstrap. BayesElo is worse
  still: it condenses games to per-opponent colour-split counts
  (`CCondensedResults.h`). Neither can see an opening.
- **The cost of that is small for a balanced book and large for an unbalanced
  one.** 95% CI width, independent-games vs paired, as per-opening colour bias
  grows: 1.00 (0 Elo), 1.02 (60), 1.07 (120), 1.17 (200), 1.31 (300), 1.53
  (450). Production plays a UHO book, so this is not negligible.
- **⚑ Read the PAIRWISE CONTRAST row, not the two per-player rows.** "Is A
  better than B" is a contrast, and its interval is NOT recoverable from two
  per-player intervals — the players' errors are correlated because they are
  fitted jointly from overlapping games, and the sign of that correlation
  depends on the anchoring. Measured on the same 1000-game 3-arm file:
  under `--anchor armC` the per-player halfwidths are 25.5 / 0 / 23.6, under
  pool-average anchoring they are 14.7 / 15.2 / 12.3 — **while the A−B contrast
  is 20.3 and 20.4 respectively.** The contrast is invariant to the anchoring;
  the per-player numbers are an artifact of a reporting choice, and under
  pool-average anchoring they understate the contrast by ~2×. `ordo_pooled_fit`
  prints the contrasts because that is the number a reader acts on.
- **The fix is a pair-level block bootstrap**, which `ordo_pooled_fit.py` does:
  Ordo's joint fit for the point estimates, then resampling whole PAIRS,
  stratified by matchup and preserving each matchup's own pair count.
  Resampling pairs pooled across matchups would perturb the design, not the
  data. Coverage of the true value measured at 36/40 = 0.90 ± 0.05 (nominal
  0.95, n=40 — reassuring, not conclusive).
- **Pooling BUYS precision when you need all three answers.** In a 3-arm round
  robin, Ordo's A−C estimate (using the A−B and B−C games too) had true SD
  10.57 vs 13.27 for pentanomial on the A−C games alone — same precision for
  ~37% fewer games. ⚑ But if A−C is the ONLY question, spending the whole
  budget on A vs C directly still beats pooling.

**⚑ Ordo flags that are not optional.**

- `-M` (force maximum likelihood) is **required** whenever `-D` (auto draw
  rate) is combined with `-s`. Without it Ordo can fail to converge on an
  unlucky SIMULATED replication and spin forever: measured **1/30 datasets hung
  at `-s 1000`**, 0/30 with `-M`, 0/30 with a fixed `-d`. The sim RNG is
  fixed-seeded (`main.c:981`), so a hang is deterministic per dataset — rerunning
  will not clear it.
- `-z 200.2409`, not the default 202. Ordo's default puts it on
  invbeta = 202 / −ln(1/0.76−1) = 175.2447 while our Elo is
  −400·log10(1/p−1), i.e. 400/ln(10) = 173.7178 — Ordo's number is **0.88%
  larger** for the same score unless rescaled.
- Ordo's `ERROR` column is `sdev × confidence2x(0.95)` ≈ **1.96 σ**
  (`report.c:214`), i.e. already a 95% margin. Comparing it to a 1-σ standard
  error overstates its width by ~2× — verified by scaling `-F`.

**⚑⚑ Incremental fitting is VISIBILITY, not a verdict.** "Use all the games
without each pair being finished" is operationally right and the bootstrap
gives correct intervals *conditional on the pair counts in hand* — but reading
the verdict at whichever refit looks good is optional stopping, which has
already produced a +112 Elo read on a null and inflated a banked +239.5 to
+245.1 here. So: **pre-commit the total pair count per matchup and the read
point before launching**; look at partial fits freely for *operational* checks
(is an arm crashing, are counts advancing, has the missingness flag tripped)
and never for the sign or size of the effect.

**Sequential screens use a declared stopping rule.** The opt-in GSPRT tests
separated logistic-Elo hypotheses; `--games` is a hard cap. For example:

```bash
--sprt 'elo0=0,elo1=15,alpha=.05,beta=.1,first_pairs=128,step_pairs=64'
```

The four hypothesis/error parameters are required. `first_pairs` and
`step_pairs` default to 1; both are positive integers. A look also occurs at the
final pair cap if it falls between regular steps. Alpha/beta set nominal GSPRT
boundaries: the generalized-MLE guarantees are asymptotic, not exact finite-
sample Wald bounds. Fishtest's usual normalized-Elo bounds are a different scale
from this implementation's logistic Elo.

Only canonical opening pairs 0..N−1 enter a decision, with both colors complete.
Rolling games can finish out of order. The monitor buffers those results and
checks every newly available declared prefix look in order, preserving the
first crossing. Chunked execution uses the same declared look schedule once a
chunk drains. Faster speculative completions cannot bypass a missing early pair.

The result's `sprt.scored_pair_ids` identifies the primary prefix;
`completed_pair_ids`, `speculative_completed_pair_ids`, `inflight_games`, and
`not_started_games` distinguish extra work from the deciding sample. Extra
finished rows remain in the original game log. The result's games/pairs and
ordinary descriptive Elo refer only to the scored prefix. A deadline between
looks yields INCONCLUSIVE, with `last_decision_look_pairs` showing the last
actual decision look. No complete prefix still exits 3 without a strength result.

Crossing H1 favors H1 over H0; it does not prove a lower confidence bound at
`elo1`. H0 is not equivalence, and an uncrossed cap is INCONCLUSIVE. Stopped Elo
and ordinary fixed-N intervals are descriptive and do not have nominal
sequential coverage. For a practical-gain claim above +15, use an appropriate
null bound or sequentially valid interval, not the H1 label alone.

Resume requires identical hypotheses, look schedule and
`canonical_pair_prefix_v1` protocol. Different or legacy sequential specs, and
fixed-N/sequential conversion, are rejected before new games. The original
header remains unchanged; reanalysis cannot become a prospective experiment
through resume. Fixed-N behavior and existing strict fixed-bank readers are
unchanged. A sequential reader must explicitly validate the stopping prefix,
trajectory and speculative suffix.

**⚑ A bootstrap cannot fix informative missingness.** If pairs complete faster
in one matchup for a reason correlated with the arms, the pairs you HAVE are
that matchup's FAST pairs — systematically more decisive — and resampling them
returns a tight interval around a biased number. `ordo_pooled_fit.py` therefore
ALWAYS runs a completion-order-vs-outcome check and flags it (exit code 2);
`--pgn-out` records `Plies` and `GameDurationSec` per game so the check has
something to test. A promotion gate's apparent −26 Elo per publish was once
exactly this artifact, worth ~+50 Elo in the other direction.

**The guard's false-positive rate is corrected and MEASURED.** It runs two
tests per matchup and ORs across matchups, so uncorrected it is a family of
2×M tests at α=0.05. Measured on 400 true-null 3-arm datasets (outcomes drawn
independently of completion order): **0.273 ± 0.022 uncorrected** — better than
one clean fit in four told "do not read a verdict", which trains the operator
to ignore it. With the Holm step-down correction, applied ONCE over the whole
family rather than per matchup: **0.052 ± 0.011** against a nominal 0.05.
Reproduce with `scratchpad/fpr_measure.py <n_datasets> <n_perm>`, which calls
the shipped `completion_bias_report` rather than a copy of it.

⚑ **That rate is GRID-DEPENDENT — quote it with its `n_perm`.** The same
harness measures **0.033 ± 0.009 at n_perm=300**. Holm's strictest threshold is
α/m = 0.05/6 = 0.00833, while attainable permutation p-values are k/(n_perm+1):
at n_perm=1000 the largest usable k is 8 (region 0.0080), at n_perm=300 it is 2
(region 0.0066). The shipped default n_perm=2000 gives 0.0080, indistinguishable
from 1000, so **0.052 is the rate the tool actually ships with**. A coarse grid
can only lower the rate, never inflate it — it costs power, not safety. Two
independent measurements of this number disagreed until the grid was pinned
down, which is exactly why it is stated with its grid rather than as a bare
number.

## Tracking table: holdout delta vs arena Elo

| date | candidate | reference | Δ test_policy_loss | Δ test_wdl_loss | Elo (matched_sims) | Elo (matched_time) | notes |
|---|---|---|---|---|---|---|---|
| _(append one row per candidate)_ | | | | | | | |

## Frozen target audit: an early screen, not a strength verdict

The frozen, deeply labeled set (`data/audit_set_v1.jsonl`, generated with
`scripts/build_audit_set.py`) lets `scripts/audit_targets.py` compare policy and value
targets before training. Reuse a compatible banked dump when it answers the question.
A direct-audit loss is a kill only under the preregistered criterion in the staged
protocol above. Brier/ECE alone do not establish value strength; `value_regret` is a
separate ranking diagnostic, and neither replaces paired play for strength claims.

Mechanics:

- The audit set is FROZEN after generation (the build script refuses to
  overwrite; new sampling = new version `audit_set_v2...`). Comparisons within a dataset version use the same positions — phase-stratified
  (endgame/middlegame/opening by piece count), source-stratified
  (selfplay/curriculum), deduplicated, side-to-move canonical.
- Policy candidates are scored as expected deep-SF regret in cp of a move
  sampled from the distribution (plus top-1 regret), per phase and per
  source. Value candidates are scored as Brier + ECE against the deep-SF
  WDL, and separately against full-strength game outcomes where available.
- `scripts/audit_targets.py` reports the current production lineup as the
  incumbent baseline in every run: net raw policy, net+search at production
  sims, the SF MultiPV soft target at production label settings, the actual
  blended training target, and all four WDL components/blends. Reports land
  in `runs/target_audit_<sha>.md`.
- **⚑⚑ A RULER CHANGE INVALIDATES ITS RECORDS: rows (d) and (e) MOVED on
  2026-08-16 and are not comparable with any earlier reading.** The training
  rows were built from a hand-list of search fields that silently omitted three
  the production selfplay builder sets from the live yaml —
  `gumbel_policy_temp` (live **1.5**, audit used the `--policy-temp` default
  **1.0**), `gumbel_target_max_visit_cap` (live **5**, audit used **0**) and
  `gumbel_target_untempered_prior` (live **true**, audit used **False**). The
  last two are the ONLY two adjustments that separate the stored target
  `imp_store` from the play distribution `imp_all` in `mcts/gumbel.py`, so with
  both at their defaults the rows headed "production training target" were
  scoring the PLAY distribution. Any (d)/(e) number banked before that date
  describes a target production does not store; do not put one in a table,
  trend or threshold with a number from after it. The PLAY row (b) and the SF
  soft-target row (c) are unaffected.
- The training rows are now derived by calling production's own
  `build_selfplay_search_shape` rather than by re-listing its fields, and the
  realized-vs-production table is printed on every run under `[shape]`. A field
  the audit overrides without declaring it in `TRAIN_SHAPE_DEVIATIONS` stops
  the run. `--config` is checked FIELD-COMPLETE against the live yaml — both
  are pushed through production's builder and every field is diffed — so a
  search knob added to production later is covered the day it is added rather
  than when someone remembers to extend a list.
- ⚑ **The compared object is the RUNNER's argument set, not `GumbelConfig`.**
  "Field-complete over `GumbelConfig`" was itself a hand-drawn boundary:
  `gumbel_vloss_weight` and `gumbel_target_batch` reach the C search as
  keyword arguments with no `GumbelConfig` field, so a `--config` differing
  from live on `gumbel_vloss_weight` alone was not refused and was stamped
  authoritative — while `--vloss-weight`'s CLI default of `0` searched the
  duplicate-leaf shape against production's `1` on EVERY ordinary invocation.
  Both now default from the resolved production config and are part of the
  diff. `--vloss-weight` / `--target-batch` still take an explicit value for
  the C17 separating arm; an explicit value prints as a DELIBERATE deviation
  and lands on the ruler stamp.
  **Not covered, and said so on every run:** the per-ply root-noise schedule
  (`per_game_add_noise` / `per_game_gumbel_scale`) is a function of the move
  number and has no field to compare. `--search-shape training` arenas print
  what they do about it instead of implying coverage.
- **`config_authority.authoritative` means one checkable thing**, and
  `covers` on the same stamp says which: every value the script consumes from
  the config — the complete selfplay runner argument set, plus every key
  `audit_targets` reads directly (`AUDIT_DIRECT_CONFIG_KEYS`, whose
  completeness is regenerated from the module's AST by a test) — agreed with
  the live file by VALUE. It previously covered the `GumbelConfig` fields plus
  two sim budgets, so a stale `sf_policy_temp` produced a non-live SF soft
  target for row (c) under a stamp saying the config was proved production's.
- **Point `$CHESS_ANTI_ENGINE_LIVE_CONFIG` at the live yaml, or the audit
  refuses.** `scripts/train.sh` exports it; see `docs/operations.md` for the
  by-hand form. Without an authoritative reference the script will NOT emit
  rows (d)/(e), because the fallback it used to take — compare against the
  in-tree copy, warn, continue — reproduced the exact defect above from any
  worktree and printed "matches the live config" while doing it. The escape is
  `--allow-stale-config`, and it stamps `config_authority.authoritative=false`
  onto every row of `--dump-per-position` so the artifact carries the caveat.
- **`--dump-per-position` rows carry a `search_shape` stamp** — the COMPLETE
  realized training-search shape, read off the object the runner was handed
  (so it includes CLI overrides), and `scripts/paired_compare.py` lists it in
  `RULER_FIELDS`. Complete rather than "the three fields that were wrong":
  a three-field stamp only catches the ruler change that already happened, and
  moving `topk` or the sim budget afterwards would let two dumps pass their own
  live-config checks while emitting identical stamps. Fields read off the
  CHECKPOINT (the input/policy encodings) are excluded — `input_encoding` is
  already its own `RULER_FIELD` and stamping them would refuse legitimate
  cross-net joins.
  An unstamped dump predates 2026-08-16 and declares **UNKNOWN**, not a guessed
  shape: pre-fix, `--policy-temp` was an operator-settable flag that fed the
  training rows, so a legacy dump made at `--policy-temp 2.2` is not deducible
  as `1.0`. Unknown compares equal only to another unknown, so pre-fix-vs-
  post-fix is still refused and two pre-fix dumps still compare.
  The stamp is checked only for metrics it governs (`cand.train*`); comparing
  `cand.raw.exp` or `cand.sf_soft.exp` across a legacy and a current dump is
  not refused over a training-row ruler that cannot touch either number.
- **Scoring a FOREIGN net (LC0/BT4, Ceres) on the same ruler:** pass `--onnx
  <net>.onnx` instead of `--checkpoint` to either `scripts/audit_targets.py` or
  `scripts/value_regret.py`. The two flags are mutually exclusive and exactly
  one is required — there is no default and no fallback, so a run cannot be
  ambiguous about the weights behind its number, and the resolved net is
  echoed on the report header and into `--dump-per-position`. The foreign net
  goes through `chess_anti_engine/onnx/load.py`, which slices our planes to
  LC0's 112, fills the LC0 history, and remaps Leela's 1858 policy ordering
  into ours PER POSITION (`moves/leela_index.py`) — our `lc0_1858` and Leela's
  agree on only 46 of 1858 slots, and castling/promotion cannot be mapped by
  any static table. ⚑ An LC0 net declares `lc0_root`/`v1` planes, so
  `--input-encoding stored` (audit-v2, 175-plane production rows) refuses it;
  compare foreign and own nets under the DEFAULT `fen_only` with a pinned
  `--batch-size`, and remember `--device cpu` is the only setting that
  structurally cannot allocate on the training GPU.
- **`--gpu-mem-fraction` on `--onnx` caps onnxruntime, not torch.** Both
  rulers apply the fraction to two SEPARATE allocators, because a foreign net
  is not a torch module: `torch.cuda.set_per_process_memory_fraction` bounds
  the torch caching allocator, and ORT's CUDA arena is bounded only by
  `gpu_mem_limit` in the CUDA provider options (the shape
  `scripts/foreign_net_audit.py` has always used). The log says which is
  which — `TORCH GPU allocator capped ...` at parse time, and
  `onnxruntime session on [...]; CUDA arena capped at N bytes` once the
  session exists — and a fraction on `--device cpu` prints `IGNORED` rather
  than being dropped in silence. ⚑ A run on `--device cuda...` whose ORT
  session comes up without `CUDAExecutionProvider` ABORTS: ORT drops an
  unusable provider with a warning and runs on CPU, so the number would be a
  CUDA-labelled CPU number. **`onnxruntime.get_available_providers()` cannot
  see that happen** — it is the wheel's COMPILE-TIME list, and it can name a
  provider that does not start (observed here: it reports CUDA while every ORT
  session seen on this box has come back CPU-only; note there are TWO ORT
  installs, a CPU-only wheel in the project `.venv` and a GPU wheel under
  `/usr/bin/python3`, so which one a bare `python3` gets depends on venv
  activation). The verdict is read off `session.get_providers()`, twice: a
  76-byte throwaway probe session at PARSE TIME — before the audit set and
  before Stockfish labels anything — and again on the real scoring session.
  The probe costs one onnxruntime init (150-240ms cold, 20-50ms after) and is
  paid ONLY by `--onnx --device cuda...`; `--device cpu` and every
  `--checkpoint` run never build it.
- Two standing numbers to watch on each report: (search-policy regret) vs
  (SF-soft-target regret) per phase — when search wins everywhere, the
  50k-node MultiPV-40 labeling is no longer worth its CPU bill — and
  (production WDL blend) vs its best single component — when a single
  component matches the blend, the blend weights are dead complexity.
