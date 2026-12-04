# Search: in-tree twofold repetition rule (`repetition_draw = in_tree_twofold`, #1581) vs the current rule, 64-sim strength check (registered; pin amendment 2026-12-04: launch-ready, NOT SCHEDULED after the owner's redirect)

Date: 2026-12-01. Status: registered. Nothing trains. The live run and its yaml are untouched.

**Amendment (2026-12-02, pre-launch, docs only).** #1593 is merged. This amendment updates the code pin and the
arena's own refusals to match, and adds what #1593's final review asked this record to cover: the in-tree arm also
refuses cross-root transposition-table (TT) donors, and the run logs `tt_stats()` per arm (reading R2d, a launch-gate
item). The deciding yardstick and the pre-committed rule are unchanged.

**Amendment (2026-12-02, second, pre-launch, docs only: the independent review of #1624).** Its changes are tagged
"(…, second amendment)" where they sit; the first amendment's passages are tagged "(added 2026-12-02, first
amendment)" (both tags made distinct on 2026-12-03).
- The pin is now the main commit that the **pin amendment** names, no longer "the first main commit containing both"
  PRs. That amendment restates the exact commands, states that the R2d banking only reads counters, and records a
  4-game CPU dry run at the pin. The dry run joins the launch gate.
- R2d's attribution statistic is specified in full: pooling, denominators, what a searched move is, and missing
  counts. Its threshold and its consequence are unchanged.
- The same PR makes the arena bank per-seat `tt_stats()` in its result row (`tt_stats_per_seat`), with no new flag.
- The passages added by the first 12-02 amendment are now tagged inline. The settings state temperature 0.1, and "on
  that ply" reads "on that step".
- Two points are stated as unknown: whether an adopt's production change waits for the 11-19 B1 audit, and whether
  the reach re-search probed the Syzygy tables.

The deciding yardstick, its commands and the pre-committed rule are unchanged.

**Amendment (2026-12-03, third, pre-launch, docs only: the independent review of the second).** Its changes are
tagged "(added 2026-12-03)" or "(amended 2026-12-03)" where they sit.
- **Live counters.** All-zero counters would give D = 0 and credit the verdict to the terminal rule alone, silently.
  So R2d now reads "not assessed", and credits the option as merged, when `probe_hits` is 0 for both arms over every
  observed process (amended 2026-12-03, fourth amendment; it read "over the whole run"). The dry run at the pin must
  show `probe_hits` above 0. A test banks a real C search through `SeatTTStats` and sees that seat's `probe_hits`
  move; the arena loop's banking is tested with fake counters (amended 2026-12-03, fourth amendment).
- **R2d's rows and code.** A leg's rows are selected by label, `game_log_fingerprint` and the pinned `git_sha`, as
  the pool selects its row plus the pin. D is computed by `scripts/arena_tt_attribution.py` at the pin, whose
  command is added to R2d and restated by the pin amendment.
- **Null, not zero.** A seat on the Python search (`--volatility-*`; none here) banks null counters.
- **#1622** merged into main as `fd27265ab`, and the code pin now names it. Its PR head is no longer tracked here.

The deciding yardstick, its commands, the pre-committed rule and R2d's threshold are unchanged.

**Amendment (2026-12-03, fourth, pre-launch: the independent review of #1667).** Its changes are tagged "(…, fourth
amendment)" where they sit.
- **R2d's report.** The reading command now writes all that R2d reports: per leg, both rates and base minus arm, and
  each process's own counts. Its description under R2d says so.
- **R2d's refusals.** The overcount check sums every row of a leg at the pin, with counts or without, so a wrong row
  set is refused whatever the counters banked. The missing share still counts only the rows with counts. A game-log
  header without a positive `settings.games` is refused too.
- **When `git_sha` is read.** R2d's rows bullet states that a row's `git_sha` is read when its process ends, and what
  that means if the checkout moves during a leg.
- The third amendment's summary uses the rule's words ("over every observed process") and states exactly what the
  real-search test covers.

The deciding yardstick, its commands, the pre-committed rule and R2d's threshold are unchanged.

**Amendment (2026-12-03, fifth, pre-launch: the independent review of the fourth, and #1593's final review, M3).** Its
changes are tagged "(…, fifth amendment)" where they sit.
- **R2d's denominator.** The missing-counts bullet now says that 6,400 is the leg's game-log header `settings.games`,
  which the command reads, and that a header without a positive count is refused. The fourth amendment listed that
  refusal in its summary but placed no passage for it.
- **A pin that matches no row.** The command refuses when no row of either leg is at `--git-sha`. Before, it read
  "not assessed" with missing share 1 on both legs, which credited the verdict to the option as merged and named the
  wrong cause, even for a mistyped pin. A mistyped pin is corrected and the command run again. Only when no row of
  either leg is at the commit the pin amendment names is there no R2d reading; the verdict is then credited to the
  option as merged, as before. Such a run did not meet the launch gate, which is a matter for the whole run, not only
  for R2d. One leg with no row at the pin still reads, with that leg's missing share 1.
- **When `git_sha` is read.** The checkout *must* stay at the pin for the whole leg; the passage read as though it
  does. "Conservative" is spelled out.
- **Carried trees (#1593's final review, M3).** "What the arena cannot see" now states that in a carried-tree run the
  two arms also differ in TT reuse, and that any carried-tree comparison of the two rules must bank `tt_stats()` per
  arm. The first amendment said so only for the next step's collect. This arena's cold trees are unaffected.

The deciding yardstick, its commands, the pre-committed rule, R2d's statistic D and its threshold are unchanged.

**Not scheduled (2026-12-04).** This check is launch-ready but deliberately NOT SCHEDULED on the GPU. After the pin
amendment below was written, the owner redirected the work. His words: "instead of doing lots of complicated work that
kind of is a waste either way whether it proves draw rule was problem or not we could generate new data with all our
improvements and changes for draw rules and not mirror castle positions and anything else you can find and generate
more data and try training off that and see if it works better? …". The next GPU work is therefore a regenerated
generation 1 collected with every data-correctness fix on, including `repetition_draw = in_tree_twofold`. That run
is registered in its own record. The launch command below stays valid for whenever the owner schedules this check.

**Pin amendment (2026-12-04, pre-launch).** This amendment does what the launch gate asks for. It is tagged "(pin
amendment)" where it changes a passage below. The design, the deciding yardstick, the pre-committed rule, R2d's
statistic and its threshold are unchanged. There is one exception, labelled as a proposal: recovery replays a failed
leg instead of resuming it. Its reason is in the recovery item.

Bank: `~/chess-artifacts/operations/rl-repetition-1581-20261204/` (`RD/` below). Its `SHA256SUMS` lists every file
named here.

- **The commit:** main `6591d9780d15a7623bb34d638eec989760bf5919` (the merge of #1738).
  - **What it contains:**
    - #1593, the search option (`685626e01`);
    - #1622, the `--draw-rule` game rule (`fd27265ab`);
    - the arena's per-seat `tt_stats()` banking: #1667 (`2f4bf2503`), #1683 (`b06901a12`) and its follow-ups #1692
      (the pin refusal in `scripts/arena_tt_attribution.py`) and #1696.
  - **Why this commit:** it is the pin the G1 256-sim read and the G1 depth ladder ran at, with the same extension
    build. So this check and the add-on 256-sim legs pair with banked numbers on one build.
  - **What merged into the arena and search paths after #1683.** Search, arena, tablebase and encoding code, first
    parent of main:
    - #1686: the Syzygy DTZ draw value in search under threefold;
    - #1691: the Syzygy 50-move edge at the root, and the rule-off repetition guard in the C board's repetition-free
      test;
    - #1616: the opt-in rule-aware rescore, off here;
    - #1692;
    - #1648: an opt-in UCI abandon hook, which the arena never passes;
    - #1696: zeroed bucket padding rows, never read by any result.

    Each of these acts on both seats alike, or not at all on this path. None changes what the arm or the control
    is: one search option, `repetition_draw`, on one file.
  - **From `6591d9780` to main `26b632c44`** (the base of this amendment), only `chess_anti_engine/uci/` changed,
    plus one new read-only tree getter (`MCTSTree.get_children_priors`, used by UCI). So the arena path at the pin
    is the arena path at `26b632c44`. Main has since merged #1769, an inference-dispatcher change that sits off this
    path under `--compile off`. The launcher runs the pin either way.
- **The extension.** `chess_anti_engine/mcts/_mcts_tree.cpython-310-x86_64-linux-gnu.so` in the worktree
  `~/projects/chess-worktrees/g1-depth256-pin-6591d9780` (clean, HEAD = the commit above):
  - sha256 `812f36f1067ffab67b6354d9e4e4f14f447cc3dc9c5d2c490b50c37ddd00ca84`;
  - GNU build-id `079dea21858b13195f9ba850be873c4a296774c9`.

  The launcher refuses any other build (exit 95).
- **R2d banking:** the arena's own `tt_stats_per_seat` result-row field at that commit
  (`scripts/arena_standard.py:4757`). There is no wrapper and no flag.
- **Read-only.** The banking only reads `tt_stats()` around each seat's `pick_moves_for_boards` call
  (`scripts/arena_standard.py:2088-2108`, `_seat_search`; `chess_anti_engine/utils/seat_tt_stats.py:97-116`,
  `SeatTTStats.call`): a snapshot before and after, no reset and no RNG draw. The call's arguments and return value
  pass through untouched.
- **The exact commands.** Both legs, the pool, R2d and the endings reading are "The ONE deciding yardstick", the R2d
  command and the endings command below, unchanged, with:
  - `$SL` = `~/chess-artifacts/operations/rl-run1-pilot/sl_base.pt` (sha256 `a39f900c…`);
  - `$OUT` = `~/chess-artifacts/arena-repetition-draw-1581`;
  - `$TB` = the production Syzygy pair;
  - `$PIN` = the commit above.

  They run from the pin worktree on `~/projects/chess/.venv/bin/python`.
  - `RD/launch_1581.sh` runs the two leg commands character for character. Its loop test (case A) checks each leg's
    argv against the record's command.
  - `RD/readout_1581.sh` then runs the pool, R2d and the endings commands. Case A checks those too.
- **The dry run at the pin passed.** The record's commands were run from that worktree with only the allowed
  substitutions: `$SL` = a tiny 1-layer net, `--games 4`, `--device cpu`, and a scratch `$OUT`. Outputs are in
  `RD/dryrun/out4/`; each item is in `RD/dryrun/gate_checks.txt` (sha256 in `RD/SHA256SUMS`).
  - Both legs exit 0.
  - Each leg's result row carries `tt_stats_per_seat`, with nonzero `searched_moves` for both seats (396 / 397 in
    leg A, 277 / 277 in leg B) and non-null `counters`.
  - `probe_hits` summed over both legs and both seats is **175** (> 0), so the counters are live at the pin.
  - The PGN `WhiteSearch` / `BlackSearch` tags carry each seat's `repetition_draw`, matching the seat's name on 16
    of 16 seats (`RD/dryrun/seat_tags.txt`).
  - The R2d command at `--git-sha` = the pin wrote its report: D = 0.0000, missing share 0 on both legs.
  - The endings reading ran.
  - The pool refused the CPU rows only for `eval_max_batch_realised is null`. With that one field set in a scratch
    copy it produced `elo_ci95`. On the GPU that field is set: the depth reads' rows at this pin carry 4096.
  - The same dry run at main `95b23067e`, kept in `RD/superseded_pin_95b23067e/`, gave identical results.
- **The option takes effect on the production C path, through the arena's own code.** `RD/proof/proof_cpath.py`
  runs `scripts/arena_standard.py`'s `main()` at the pin, with each leg's registered flags.
  - **Substitutions:** `--device cpu`, 4 games, `--max-plies 2`, and an openings file of two lines. The flags and the
    SL base are otherwise the registered ones.
  - **What it observes**, without changing it: the C search entry that `pick_moves_for_boards` calls, and the rule
    code handed to each C tree. If the Python search had run, nothing would have been recorded.
  - **The position:** #1581's reproduction position, made larger than six men so that Syzygy adjudication does not
    end it before any search: `6nk/p6p/P6P/8/8/Q7/8/1R5K b - - 0 1`. It is played once with its history
    `g8f6 h1g1 f6g8 g1h1`, after which Nf6 repeats a game position, and once without history as a control.
  - **Result** (`RD/proof/proof_table.txt`, identical in both legs). The C trees were set to rule codes 0 and 1:

    | Root (black to move, down a queen and a rook) | Rule | Root value | P_target(Nf6) | Played |
    |---|---|---|---|---|
    | with history | `any_twofold` | −0.000 | 1.000 | Nf6 |
    | with history | `in_tree_twofold` | −1.000 | 0.027 | Nxh6 |
    | no history | `any_twofold` | −1.000 | 0.000 | Nxh6 |
    | no history | `in_tree_twofold` | −1.000 | 0.000 | Nxh6 |

    Under the default rule the losing side scores the non-forced repeat as a proven draw and puts all of its target
    on it. Under the in-tree rule it does not. Without history the rules agree. The PGN tags name each seat's rule.
  - **What is evidence here.** The field `c_tree_rule_codes` records the rule code that was requested, not the code
    the C tree ended up holding. A reviewer's mutant that forced code 0 into the tree still recorded [0, 1]. The
    evidence is the split in value and target above, and the same mutant did collapse that split.
  - **Scope.** This proof covers cold arena searches only: the PGN tags read `tree_reuse=cold`, because
    `pick_moves_for_boards` passes no tree. The collect searches carried trees. On that path `in_tree_twofold` also
    runs `invalidate_repetition_draws`, the rebuild on a rule change, and the TT-donor refusal. None of that is
    shown here. It is observed separately on the collect path, in `RD/collect/` (see its README).
- **Collect-path evidence (2026-12-04, CPU, sealed in `RD/SHA256SUMS`).** The regenerated generation relies on
  this. `RD/collect/README.md` [`ccbe40d7`] has the commands; each run calls `collect_generation` with the
  fast-volume G1 settings plus `draw_rule threefold`.
  - **First-ply repro** (`RD/collect/repro_table.txt` [`481da726`]): #1581's position with the history
    `g8f6 h1g1 f6g8 g1h1`.
    - any_twofold stores P_target(Nf6) 1.000 and search W−L 0.
    - in_tree_twofold stores 0.027 and −1.000.
    - The control line gives −1.000 and 0.000 under both rules.
  - **Carried trees** (`RD/collect/fortress3_in_tree_twofold/carried_events.jsonl` [`fc2198a1`], `.../carried_summary.json`
    [`6ef36622`]): a locked-pawn fortress collect with tree reuse on, about 60 plies, 8 games per arm. An
    observe-only probe walks each reused root's subtree before and after every search.

    | | in_tree_twofold | any_twofold |
    |---|---:|---:|
    | rule read back from the C trees | 1 on all 60 calls | 0 on all 60 calls |
    | `repetition_walks()` | 421 | 0 |
    | `tt_stats()` context_reject | 10,075 | 3,098 |
    | DRAW marks that became pre-root repeats after the carry | 480 | 217 |
    | reverted (405 re-expanded in the same call, 3 unvisited) | 408 | 0 |
    | kept: a genuine threefold (third occurrence), never expanded | 72 | n/a |
    | **kept: a twofold** | **0** | 217 (correct under that rule) |

    - The invalidation walk deliberately keeps a leaf that is also terminal under the in-tree rule, which is what a
      third occurrence is.
    - context_reject is not an in-tree signature, neither as a count nor as a ratio. In the fortress collect every
      TT probe hit was rejected in both arms: context_reject equals probe_hits and reuse is 0 (in_tree 10,075 of
      10,075, any 3,098 of 3,098). So the 10,075 against 3,098 measures probe volume, not the in-tree donor refusal.
  - **Truncated census** (`RD/collect/census_table.txt` [`37f35c3d`]; EXPLORATORY, n = 64 games per arm). It was
    stopped after 63.7 min to free the host for the pilot, which leaves no rows. Read from the journal, all 64
    first-wave games, prefix ply 65:
    - positions with a repeating child: 0.32 % under any_twofold, 0.57 % under in_tree_twofold;
    - carried-root repeating children solved DRAW: 4 of 6 under any_twofold, 1 of 15 under in_tree_twofold (that one
      a genuine threefold);
    - one threefold-ended game, under in_tree_twofold;
    - 62 against 61 plies in the same wall time.
    It cannot show per-row stored targets or the SF standing.
    - **It cannot be read in either direction.** It has too few events, and they are too clustered:
      - positions with a repeating child: 10 against 18;
      - solved DRAW: 4 of 6 against 1 of 15;
      - mean target mass: 0.375 against 0.718.
    - The 15 in-tree children are not independent. Five are one game's walk into its threefold, at plies 58 to 62,
      with mass 0.88 to 1.00. The rest come mostly in runs of two or three plies from three other games.
    - Under the in-tree rule these children are searched, not solved. High mass on them is legitimate when the repeat
      is the best move.
    - This bullet governs the sealed `RD/collect/README.md` and `RD/collect/census_table.txt`, which are not edited
      or re-sealed. Where they report these numbers without this caveat, this bullet applies.
    - Docstring discrepancy: `RD/collect/census_journal_rebuild.py` says a finished game's rebuilt moves "must equal"
      its `games.jsonl` moves, but its assert checks only a prefix match. It is sealed, so it is noted here rather
      than edited. A re-check found exact equality, by length and by content, for all 7 finished games (4 any, 3
      in_tree).
- **The openings are not a first-move slice.** The registered command samples 3,200 openings from the whole
  `eval.pgn` (sha256 `067675c2…`): book-weighted, seeded by 2026120181, deduplicated
  (`scripts/arena_standard.py` `load_paired_openings`).
  - **First moves** (`RD/design/openings_hist.json`):

    | First move | Openings |
    |---|---:|
    | e2e4 | 1,221 |
    | d2d4 | 1,122 |
    | g1f3 | 338 |
    | c2c4 | 275 |
    | f2f4 | 45 |
    | g2g3 | 43 |
    | e2e3 | 35 |
    | b2b4 | 31 |
    | b1c3 | 28 |
    | b2b3 | 26 |
    | c2c3 | 12 |
    | d2d3 | 12 |
    | h2h3 | 9 |
    | a2a3 | 2 |
    | g2g4 | 1 |

  - **Other facts:** all 3,200 openings are unique positions; 2,973 have 16 plies and 227 have 4.
  - So this check's openings differ from the G1 depth reads' slice (EVAL rows 0–999, 1.d4 / 1.c4 with no 1.e4). The
    registration is not changed.
- **Recovery: a proposed change, for the reviewer to accept or reject before launch.**
  - **Change:** a leg that fails or times out is set aside automatically into `$OUT/aborted_<ts>_<leg>/` and
    replayed from its first game, without `--resume`.
  - **A stopped leg is different.** A leg stopped by TERM exits 143 and stays PARTIAL. The next launch refuses with
    exit 87 until an operator moves it aside by hand, and the replay then starts from its first game.
  - **Status:** accepted by the non-author review of #1776.
  - **Reason:** `--resume` keeps the games the killed process had already finished. Those games are biased towards
    short games, by survivorship. The project measured this on #1444's resume: 91.6 plies and 0.93 decisive for kept
    games, against 186.1 plies and 0.57 decisive for the same openings played through. A replay draws no such
    sample.
  - **Cost:** at most one leg's GPU time, about 1.3 h, and only if a leg fails.
  - **If the reviewer rejects it:** the launcher's relaunch line takes `--resume` instead, as the record's "Cost and
    recovery" reads.
- **Launch machinery:** `RD/launch_1581.sh`, built from the nets template (#1768).
  - **Guards:** the GO file `RD/RD1581_GO`, which must hold exactly `design=registered-12-01`; the pin, clean-tree
    and extension checks; STOP; fast-volume custody; the GPU-time cap of 16,200 s (4.5 h, against the registered
    ≈ 2.5 h); the projection from leg A; leg A's GPU-memory peak against 31,000 MiB; card idle; host RAM. Every exit
    code is listed in the header.
  - **The sampler race fix:** the nvidia-smi sampler starts only after the leg's arena log shows
    `gpu_gate: arena_standard: OK`, and it is reaped at the end of the leg.
  - **The no-look rule:**
    - Only the full 12,800 games are read.
    - No scores go into the timeline.
    - `RD/readout_1581.sh` refuses while the launcher is alive and refuses an incomplete run.
    - A STOP is only for an external reason, written to `$OUT/STOP_REASON` before any read.
  - **Tests** (all in `RD/tests/RESULTS.txt` [`7ef914dd`], listed in `RD/SHA256SUMS`):
    - `RD/tests/loop_tests_1581.sh` passes 58 of 58 checks on the sealed files.
    - A CPU smoke of the launcher passed: both legs on the tiny net, gate passed, the sampler started after it.
    - `RD/tests/mutants_1581.sh` was run on the sealed files: 16 KILLED, 0 SURVIVED, 0 BROKEN. Its 16 mutants cover
      12 of the launcher (sampler before the gate, `--resume` added, the arm flag dropped from leg A, legs
      reordered, projection, cap, GPU-memory check, failed-row check, set-aside, extension check, inexact GO, STOP
      ignored) and 4 of the readout (live guard, launcher exemption, partial read, the R2d pin).
    - The mutant that would turn the run into a null comparison, `arm_flag_dropped_leg_A`, is killed by one check
      only: case A's `leg A argv is the record's command` (bad = 1). Nothing else in the launcher would catch it at
      run time. After a run, each game's PGN `WhiteSearch` / `BlackSearch` tag names its seat's rule.
    - Had any mutant survived or broken, the launcher would not have been called launch-ready until it was killed.
  - **Launch command** (the operator):

    ```bash
    B=$HOME/chess-artifacts/operations/rl-repetition-1581-20261204
    echo "design=registered-12-01" > $B/RD1581_GO
    env -u CUDA_VISIBLE_DEVICES setsid nohup $B/launch_1581.sh > $B/launch.out 2>&1 < /dev/null &
    ```

  - **Cost:** about 2.5 GPU-h, with a cap of 4.5 h. Expected peak about 7.6 GiB: the defaults are 128 concurrent
    games and eval batch 4096, as in the ladder's 64-sim legs at this pin, which peaked at 7,459–7,691 MiB.
- **The search-level reach amendment** (2026-12-01, "Reach") is already committed above. With this amendment, both
  items the launch gate names are on main once it merges.

**Code pin (pinned by the pin amendment above: `6591d9780`).**
- #1593 (the search option) merged into main on 2026-12-02 as `685626e01` (PR head `1a29b43d0`).
- #1622 (the `--draw-rule` game rule) merged into main on 2026-12-03 UTC as `fd27265ab` (PR head `313615232`)
  (amended 2026-12-03; it read "is still open").
- The arena's per-seat `tt_stats()` banking for R2d is the follow-up to #1624 (added 2026-12-02, second amendment).
- **The pin is the main commit that the pin amendment names** (amended 2026-12-02, second amendment; it read "the
  first main commit containing both"). That commit contains #1593, #1622 and the arena's R2d banking, and the
  extensions are rebuilt from it.

Before launch, a dated **pin amendment** here records the items below. (Renamed in the second 2026-12-02 amendment
from "pre-launch amendment line", so that no amendment above reads as it.)
- that commit's sha;
- the sha256 and GNU build-id of the rebuilt `chess_anti_engine/mcts/_mcts_tree*.so`;
- how the per-seat `tt_stats()` counts (R2d) are banked: the arena's `tt_stats_per_seat` result-row field at that
  commit, or a banked wrapper with its sha256;
- (added 2026-12-02, second amendment) the exact commands that both legs and the pool run, restated in full, whether
  or not they differ from "The ONE deciding yardstick" below. A wrapper or an added flag appears there; the arena's
  own banking needs no flag. The R2d reading command is restated with them (added 2026-12-03);
- (added 2026-12-02, second amendment) that the R2d banking only reads `tt_stats()` around each seat's
  `pick_moves_for_boards` call: no reset, no RNG draw, and the call's arguments and return value unchanged;
- (added 2026-12-02, second amendment) the 4-game CPU dry run of those exact commands at that commit ("Dry run at the
  pin", below) and its outcome.

**Launch gate.** No leg is launched until the pin amendment (commit sha, `_mcts_tree*.so` sha256, GNU build-id, the
R2d banking, the restated commands, the read-only statement and the dry run at the pin; amended 2026-12-02, second
amendment) and the
search-level reach amendment are both committed to this record on main. The operator runs the restated commands from
that exact sha with that exact `.so`.

Independently of this rule, the arena itself rejects the commands on a checkout without #1622: `--draw-rule threefold`
is an unknown flag. The `repetition_draw=…` override in `--cand-gumbel/--ref-gumbel` is on main from `685626e01`; an
older checkout rejects it as an unknown override.

## Why

The current search rule (`any_twofold`) scores any position that occurred earlier in the game as an exact draw, the
first time the search reaches it. That includes game history from before the search root. Over the board, a position
that has occurred once before is not a draw: it needs a third occurrence. lc0's rule (`in_tree_twofold`) applies the
twofold shortcut only when the earlier occurrence is inside the search tree (at or after the root). A position that
only repeats pre-root history is searched normally, and is a draw only on a genuine threefold.

The owner ranked this the top fix: "anything that causes weird optimism or drawishness cannot be fixed with more
training". A search rule that misprices repetitions biases every stored target and every played move it touches, and
training cannot correct it.

The mechanism, per side:
- **Losing side.** The rule shows a repetition escape that does not exist on the board yet. That is optimism.
- **Winning side.** It sees the opponent's single repeat as a forced draw and steers away from lines that allow one.
  That is drawishness.

Option B1 of [the twofold-as-proven-draw record](2026-11-19-twofold-repetition-as-proven-draw.md) is the same rule.
That record makes a frozen target-side audit its decider and the arena a guard. This record is the arena reading the
owner asked for; it does not replace that audit.

## Reach (banked, CPU, read-only)

**Stored-row census, pool_G3 (962,267 rows, 48 shards).**
- 3.56 % of rows have at least one root move into a pre-root twofold.
- In 29.7 % of those rows, that move is the target's top move.
- The share of rows rises with game phase: 0.22 % before ply 40, 12.31 % from ply 120.
- **How the draws end** (full replay; bank `~/chess-artifacts/draw-audit-20261201/`, `termination_mix.json`):
  - 27,955 games; 14,117 draws = 8,233 tablebase-adjudicated + 5,884 natural.
  - The natural draws are 5,698 repetition claims (96.8 %), 150 fifty-move claims (clock 99) and 36 stalemates.
- **The repetition draws are mostly genuine.** The judge used Syzygy ≤ 6 men with the 50-move rule, else Stockfish at 100k nodes.
  - 94–95 % of final positions are within ±50 cp.
  - The side to move was clearly winning (≥ +300 cp or a TB win) in only 0.4–0.5 % (3/785, 4/776, 4/764).
  - So the labels are nearly clean, and the rule is not shown to cost won games there.
- **Play evidence that does fit #1581:**
  - a side at ≤ −150 cp with a twofold available played it 8 of 8 times (only 8 such chances in 1,800 sampled games);
  - a side at ≥ +150 cp played it 3 of 736.

Details are in the #1593 PR body.

**Search-level counterfactual** (`reach_search_1581.py`, below). **Amendment (2026-12-01): complete, 400 + 400 roots.** This is the pre-registered expectation for the arena. It does not change the deciding rule.
- **Sample:** 400 uniformly sampled stored roots each from pool_G3 and from fast-volume pool_G1 (a fixed sealed prefix of
  that live collect).
- **Method:** each root is re-searched with its collect's own gen_0000 net in the collect's search shape, under both
  rules, with the same rng, noise off and a cold tree.
  - **Tablebases: unknown (added 2026-12-02, second amendment).** Neither this record nor the #1593 and #1624 notes
    say whether these re-searches probed the Syzygy tables. The banked `reach_search_1581.py` (see "Bank") would show
    it; the bank was not readable where this amendment was written. The reach is expectation only and does not change
    the deciding rule.
- **Per root:**
  - whether the old rule left a pre-root twofold DRAW leaf in the tree;
  - the target TV between the two rules (share above 0.01);
  - whether the chosen move changed.

| Sample (400 roots each) | Rule fires (old rule leaves a pre-root twofold DRAW in the tree) | Target TV > 0.01 | Chosen move changed |
|---|---|---|---|
| pool_G3 | 37 = 9.2 % [6.8, 12.5] | 10 = 2.5 % [1.4, 4.5] | 0 = 0.0 % [0.0, 1.0] |
| fast-volume pool_G1 | 45 = 11.2 % [8.5, 14.7] | 27 = 6.8 % [4.7, 9.6] | 8 = 2.0 % [1.0, 3.9] |

Intervals are Wilson 95 % over roots.
- **Where it acts:**
  - At ply ≥ 80 the rule fires at 26/150 roots (pool_G3) and 35/143 (fast volume).
  - Before ply 40 it fires at 2/101 and 2/97.
  - The move changes at 0/150 and 4/143 of the ply ≥ 80 roots.
- **Depth.** The pre-root twofold sits directly at the root (a root move) in 10/400 and 11/400 roots. Elsewhere it is deeper in the tree.
- **Every TV > 0.01 and every move change occurs at a root where the rule fires.** Two roots, one per sample, show a TV of 0.003–0.004 with no recorded fire. That is below the threshold and unexplained here; it changes no count in the table.
- **Value shift.** Among roots where the rule fires, the mean root value shift (new minus old) is +0.0001 (pool_G3) and −0.031 (fast volume).
- **Limits of this sample:**
  - The roots are self-play positions from each collect's own net and search shape, not the arena's `sl_base` at 64 sims from `eval.pgn`.
  - The chosen move is the target's argmax on a cold tree.
  - So this bounds how often the rule can change a move. It is not a measured arena rate.

**Expected Elo effect: small.** The rule changes the chosen move at 0 of 400 pool_G3 roots (at most 1.0 %) and at 2.0 % of fast-volume roots. Those changes are concentrated in long endgames. Among the positions it touches, the draw audit finds clearly-won repetition draws in only 0.4–0.5 %. A true effect of 1–2 Elo is the plausible size.

**What 12,800 games can and cannot detect.**
- The interval half-width is about ±4.6 Elo (about ±5), so SE ≈ 2.35 Elo.
- **Can:** an effect of roughly ±6.6 Elo or more is detected about 80 % of the time (2.8 SE). An effect of ±4.6 Elo or more is detected about 50 % of the time.
- **Cannot:** an effect of 1–2 Elo will almost always read **not resolved**. That outcome means "smaller than about ±5 Elo, sign unknown", not "no effect". Distinguishing it would take roughly 10–40× the games.
- The rule in the next section is unchanged by this amendment.

## Arms, control, settings

- **Arm:** `sl_base.pt` searching with `repetition_draw=in_tree_twofold`.
- **Control:** the same file searching with the default `any_twofold`. The two seats differ only in that one search
  option (`--cand-gumbel` / `--ref-gumbel`). As merged, the option changes TT donor eligibility as well as the
  terminal rule (see "TT reuse" below).
- **Net:** `~/chess-artifacts/operations/rl-run1-pilot/sl_base.pt`, sha256 `a39f900c944477c4…`. It is the same file on
  both seats, so there is no net confound.
- **Settings:**
  - 64 sims, `matched_sims`, search shape `training`, no Gumbel noise, temperature 0.1 (the arena's default: the
    commands pass no `--temperature`; stated in the second 2026-12-02 amendment), compile off;
  - the pilot's `eval.pgn` (4,000 openings), 16 opening plies, max plies 600 scored as a draw on reaching them
    (`--on-max-plies draw`; the count is reported in reading 2);
  - the production Syzygy pair.
- **Games:** 12,800 in two seat legs of 6,400 games (3,200 colour-swapped pairs) each, at seed 2026120181. Both legs use
  the same seed, so pair id p is the same opening in both legs.
  - Leg A: arm = candidate.
  - Leg B: arm = reference.
- **What the arena cannot see:** every arena move is a cold search. `selfplay/match.pick_moves_for_boards` passes
  neither `tree` nor `root_node_ids` (`arena_standard.py`, the `tree_reuse` field). So #1593's carried-tree machinery
  is not exercised in either arm: the reuse invalidation, the same-ply reuse guard and the rebuild on a rule change.
  The rule itself acts at every root that has game history.
  (Added 2026-12-03, fifth amendment.) Nor does the arena exercise the larger TT difference that carried trees bring. In
  a carried-tree run the two arms also differ in TT reuse: the in-tree arm refuses donors in the old subtree that a
  narrowed or renumbered fresh root leaves, and under other games' roots in a tree shared across games, which the
  default arm takes ("Where it is large: carried trees", below). So any carried-tree comparison of the two rules
  confounds the rule with less TT reuse in the in-tree arm, and must bank `tt_stats()` per arm.
- **TT reuse: a second difference between the seats** (added 2026-12-02, first amendment). Under `in_tree_twofold`,
  `gss_prepare_batch` refuses a TT donor outside the querying board's own root subtree (`tt_donor_in_root_subtree` in
  `_mcts_tree.c`; counted as `context_reject`, and the leaf is evaluated instead). The default rule has no such check.
  - **Where this can act here.** A cold search still builds one tree per `pick_moves_for_boards` call (two when the
    search pipelines), shared by every board that seat searches on that step. A donor under another game's root can
    therefore reach the default arm, when board, history, repetition stack, halfmove clock and en-passant state all
    match. The in-tree arm refuses it. Donors inside a board's own subtree are accepted under both rules.
  - **Expected size: near zero.** Openings are deduplicated by position, and the two games of a pair start the
    opening with opposite seats to move. #1593's final review (PR comment 7351002944) found no exact-context
    cross-board donor in its cold 8-board native batches: 0 TT reuses under the in-tree rule on the pre-fix build,
    which still accepted such donors. That harness used a hashed policy, a material value and 40 constructed or
    random-game positions, so R2d measures the real rate.
  - **Where it is large: carried trees.** In the same review's narrowed-fresh-root harness, the default rule made
    100–1,062 TT reuses per 40-position configuration and the in-tree rule 0. That matters for any carried-tree
    comparison, such as the next step's collect (below), not for this arena (amended 2026-12-03, fifth amendment; it
    read "for the next step's collect comparison").
  - **Confound line.** The arm is the option as merged: the in-tree terminal rule plus its TT refusal. The Elo verdict
    is for that package, which is also what an adoption would ship. It is credited to the terminal rule alone only
    under R2d's attribution rule (below). The difference is recorded with the readout, not corrected for.
- **Game rule: fixed, and the same in both arms.** Both legs pass `--draw-rule threefold`, the owner's choice in
  #1622: a game is drawn by a genuine threefold or at clock 100. It is not the old auto-claim of a threefold-making
  move (#1604). Only the **search** option varies (`any_twofold` vs `in_tree_twofold`, including the TT refusal
  above), so the game rule adds no second variable.
  The rule is pinned explicitly rather than taken from #1622's default, so a later default change cannot move it, and
  the arena's resume fingerprint refuses a log written under a different `--draw-rule`.
- **Registered expectation: modest.** The rule changes play at about 3.6 % of stored positions, concentrated at ply
  ≥ 80, and the labels it touches are nearly clean. Clearly-winning repetition draws are 0.4–0.5 % of repetition
  draws, and repetition draws are 5,698 of 27,955 games (20 %). So the label damage is about **0.1 % of games**,
  against 3.6 % of stored rows touched. A point estimate near 0 is the likely outcome; the rule below does not change
  because of that.

## The ONE deciding yardstick

```bash
SL=$HOME/chess-artifacts/operations/rl-run1-pilot/sl_base.pt
OUT=$HOME/chess-artifacts/arena-repetition-draw-1581; mkdir -p "$OUT"
TB="$HOME/projects/chess/data/syzygy_3-4-5:$HOME/projects/chess/data/syzygy_6"
COMMON="--candidate $SL --reference $SL --sims 64 --games 6400 --mode matched_sims --search-shape training \
  --no-gumbel-noise --openings $HOME/chess-artifacts/operations/rl-run1-pilot/openings/eval.pgn --opening-plies 16 \
  --max-plies 600 --on-max-plies draw --draw-rule threefold --syzygy $TB --compile off --seed 2026120181 \
  --out $OUT/results.jsonl"
# Leg A: arm = candidate. Same file on both seats, so the PGN names must be given (else SystemExit).
PYTHONPATH=. python -u scripts/arena_standard.py $COMMON --cand-gumbel repetition_draw=in_tree_twofold \
  --pgn-candidate-name sl_base+in_tree_twofold --pgn-reference-name sl_base+any_twofold \
  --label rd1581_A --games-out $OUT/A.games.jsonl --pgn-out $OUT/A.pgn
# Leg B: arm = reference (same seed => same openings, seats swapped; the names follow the arm).
PYTHONPATH=. python -u scripts/arena_standard.py $COMMON --ref-gumbel repetition_draw=in_tree_twofold \
  --pgn-candidate-name sl_base+any_twofold --pgn-reference-name sl_base+in_tree_twofold \
  --label rd1581_B --games-out $OUT/B.games.jsonl --pgn-out $OUT/B.pgn
PYTHONPATH=. python scripts/arena_seat_balanced_pool.py --arm $SL \
  --a-games $OUT/A.games.jsonl --a-result $OUT/results.jsonl --a-label rd1581_A \
  --b-games $OUT/B.games.jsonl --b-result $OUT/results.jsonl --b-label rd1581_B --out $OUT/pool.json
```

Read `pool.json` → `result.pooled.elo_ci95`; the arm is the `in_tree_twofold` seat.

**Runnable as written (CPU proof, 2026-12-01): a dry run of the command lines, not the experiment.** The commands above
were run with these substitutions only:
- `$SL` = a tiny 1-layer net;
- `--games 4` and `--device cpu`;
- a scratch `$OUT`.

They ran from a local merge of #1593's head `54465fb9d` with #1622's head `fcfb12a2c`, with extensions rebuilt. Both
PRs moved afterwards:
- #1593 gained the carried-tree reuse guards (`e045501d8`) and the TT donor refusal (`1a29b43d0`) before it merged.
- #1622 was at `c3c7d51be` on 2026-12-02, which also makes the pool refuse legs recorded under different draw
  rules. It merged as `fd27265ab` (PR head `313615232`) (amended 2026-12-03).

Neither PR's later commits change these flags. Every flag above other than `--draw-rule` is on main (checked against
`153340f4d`), whose arena has also changed since the dry run, for example the device identity on every game row. So
the dry run shows the command lines work. It does not stand in for the pinned commit, which is why the launch gate
names that commit and repeats the dry run there. (Added 2026-12-03.) On main `4790dd1bb`, which contains both PRs,
every arena and pool flag in the commands above exists, `--draw-rule` included.

**Dry run at the pin (launch gate, added 2026-12-02, second amendment).** The arena has changed since the run above,
and the R2d banking changes it again. So before launch the restated commands are run once more, from the pinned
commit with extensions rebuilt, with the same substitutions only: `$SL` = a tiny net, `--games 4`, `--device cpu` and
a scratch `$OUT`. It passes when:
- both legs exit 0;
- each leg's result row carries `tt_stats_per_seat`, with nonzero `searched_moves` and non-null `counters` for both
  seats;
- (added 2026-12-03) `probe_hits` summed over both legs and both seats is above 0, so the counters are shown live at
  the pin. Four games at 64 sims are expected to transpose inside a tree; if they do not, the dry run is repeated
  with `--games 16` before the gate counts as failed;
- (added 2026-12-03) the R2d reading command runs on the two dry-run legs and writes its report;
- the pool produces `elo_ci95`, with only the CPU fill-in of `eval_max_batch_realised` described in the results below.

It takes minutes and catches a broken command before any GPU time is spent. The pin amendment records the outcome.

Results:
- Both legs played to completion (exit 0), and the PGN headers carry the arm's `repetition_draw` per seat.
- `read_endings_1581.py` ran on the two PGNs.
- The pool refuses a CPU row only for `eval_max_batch_realised is null`. That field is set only by the CUDA evaluator
  hoist, so the GPU run has it. With that one field filled in a scratch copy, the pool passed every other check and
  produced `elo_ci95`.
- A relaunch without `--resume` refused the existing log. With `--resume` it reported `RESUMED 2 complete pairs …
  nothing left to play` and re-scored.

**Pre-committed rule** (12,800 games, final, no interim look):

| Reading | Verdict |
|---|---|
| LB95 > 0 | **adopt**: `in_tree_twofold` is stronger at 64 sims. |
| UB95 < 0 | **reject**: `in_tree_twofold` is weaker at 64 sims. |
| Otherwise | **not resolved at 12,800 games**: quote the interval (about ±4.6 Elo at the measured match-scale SE). |

"Adopt" licenses a separate production change: flip the default, or set the option in the RL collect. That change gets
its own record. A one-data-affecting-change window applies to it, because the rule moves the stored targets of the
3.6 % of rows above.

(Added 2026-12-02, second amendment.) Whether that production change also waits for the 2026-11-19 record's frozen B1
target audit, or the owner's request for this arena supersedes it, is unknown: neither record states it. That record
makes the audit its decider and an arena only a guard. The decision is the owner's, and the production change's own
record states it before any change is made. It does not alter the verdict above.

## Second pre-registered reading: how games end, per arm (reported, not deciding)

```bash
python3 ~/chess-artifacts/repetition-draw-1581/read_endings_1581.py \
  --a-pgn $OUT/A.pgn --b-pgn $OUT/B.pgn --out $OUT/endings.json
```

The script replays each game from its PGN start (the post-book FEN). It classifies each ending with the draw audit's
own classifier, `replay_games.py` `classify`, loaded from the audit bank with its sha256 `52bcc1e8…` pinned and
refused if changed. The arena's `syzygy` and `max_plies` terminations map to the audit's `tb_adjudication` and
`unresolved_cap`. The arm's side comes from the `WhiteSearch`/`BlackSearch` header that
carries `repetition_draw=in_tree_twofold`; the script refuses a game where that is ambiguous, and refuses a leg whose
pair ids do not each have two games. It reports:
- **R2a:** draw rate, repetition-ending rate (any `threefold*` class; under `--draw-rule threefold` only
  `threefold_genuine` occurs, and fifty-move endings are `fifty_genuine` at clock 100) and max-plies rate, over all
  12,800 games and per leg, plus the arm's and the base's win rates. In a head-to-head match these are properties of
  **the match**, not of an arm. The per-arm readings are R2b and R2c; per-arm rates would need arm-vs-arm and
  base-vs-base legs, which are not registered.
- **R2b:** repetition endings **entered** by the arm vs by the base, where "entered" means the side whose move
  produced the final position. The claimant (the side to move at the end) and the full ending-class table are
  reported too.
- **R2c:** draw rate and repetition rate **when ahead**: among games whose final material favours side X by ≥ 3
  (P1 N3 B3 R5 Q9), for X = arm and X = base.
- 95 % intervals for the arm-minus-base differences of R2b and R2c, by a bootstrap over `PairId`. A key holds the
  same opening's four games.

**Expected direction under the hypothesis.** It is stated before the run, and a contrary sign is reported as such.
- The arm should enter fewer repetitions than the base when it is the side that is worse: it no longer sees a
  pre-root repeat as a free draw.
- When ahead, the arm should draw less often than the base (R2c).
- The match draw rate (R2a), a property of the match, has no expected sign. The base escapes into repetitions the arm would allow, and the arm
  may now find real threefold escapes the base misjudges.

None of these readings can override the Elo verdict. A draw-rate shift with an unresolved Elo is reported as
"behaviour changed, strength not resolved".

## R2d: TT reuse per arm (reported, not deciding; added 2026-12-02, first amendment)

- **What is logged.** `chess_anti_engine.mcts._mcts_tree.tt_stats()` returns four process-cumulative counters:
  `probe_hits`, `reuse`, `reject` and `context_reject`. Each probe hit ends in exactly one of the other three.
- **Why per seat needs care.** Both seats search in one arena process and share these counters. Their only other
  production reader, `gumbel_c._report_guard_health`, prints the combined totals to stderr, only when an alarm moves
  or a routine counter first leaves zero, and never resets them.
- **How.** The seats search one after another on each step, with one `pick_moves_for_boards` call each. A seat's count
  is the sum, over its calls, of the `tt_stats()` delta across the call.
  - The counters are never reset: each delta is after minus before, and a negative delta is refused. This is
    `counter_delta` in `chess_anti_engine/utils/seat_tt_stats.py`, shared with
    `scripts/profile_transposition_reuse.py` (amended 2026-12-02, second amendment).
  - Each leg banks the per-seat sums together with the number of moves that seat searched.
  - A leg relaunched with `--resume` is a new process with new counters, so each process's counts are reported
    separately. Counts lost with a killed process are reported as missing, not imputed.
  - (Amended 2026-12-02, second amendment.) The arena does this itself. Every `matched_sims` process writes
    `tt_stats_per_seat` into its result row in `results.jsonl`. For each seat (`candidate`, `reference`) it holds
    `search_calls`, `searched_moves` and the summed `counters`, with `scope` "this process". `counters` is null, not
    zero, on a build without `tt_stats()`, and for a seat on the Python search (`--volatility-*`), which has no TT
    (amended 2026-12-03). No flag is needed. The pin amendment names how it is banked (see the launch gate).
- **Reported:** per arm and per leg, the four counts, `reuse` per 1,000 searched moves, and base `reuse` minus arm
  `reuse`. Also the base's total `reuse` per 1,000 searched moves (added 2026-12-02, second amendment): every
  cross-root donor the base takes is inside that count, so it bounds the base's exposure without the approximation
  of the difference.
- **Command (added 2026-12-03).** `$PIN` is the pinned commit's sha.

  ```bash
  PYTHONPATH=. python scripts/arena_tt_attribution.py --git-sha $PIN \
    --a-games $OUT/A.games.jsonl --a-result $OUT/results.jsonl --a-label rd1581_A \
    --b-games $OUT/B.games.jsonl --b-result $OUT/results.jsonl --b-label rd1581_B --out $OUT/r2d.json
  ```

  It implements the statistic below and writes the pooled counts, both rates, D, each leg's missing share, the rows
  it used, the `reject` alarm and the attribution. Per leg it also writes each arm's counts, both rates and base minus
  arm per 1,000 searched moves (reported only; the rule reads the pooled D), and each row it used carries that
  process's own `tt_stats_per_seat` (amended 2026-12-03, fourth amendment).
- **Reading.**
  - `reject` is the audit-W1 alarm and should be 0 in both arms. A nonzero count is reported as an alarm.
  - In the in-tree arm, `context_reject` mixes refused out-of-subtree donors with ordinary history mismatches, and
    the counter cannot separate them. So the reading is base `reuse` minus arm `reuse`. It is approximate, because the
    two seats build different trees.
  - **Attribution rule for the confound line.** The Elo verdict is credited to the terminal rule alone only if base
    minus arm `reuse` is below 1 per 1,000 searched moves (about one leaf in 64,000 at 64 sims). Otherwise it is
    credited to the option as merged, and the number is quoted. Either way the verdict itself is unchanged.
  - **The statistic in full (added 2026-12-02, second amendment; the threshold and its consequence above are
    unchanged).**
    - D = 1000 × (base `reuse` / base searched moves − arm `reuse` / arm searched moves). The terminal rule alone is
      credited when D < 1.
    - Seats to arms: the arm is leg A's `candidate` and leg B's `reference`; the base is leg A's `reference` and leg
      B's `candidate`.
    - Pooled over both legs and every process with counts. Each arm's `reuse` and searched moves are summed over the
      legs' rows, and each arm's rate uses its own searched-move total.
    - **A leg's rows (amended 2026-12-03).** The `results.jsonl` rows whose `label` is the leg's (`rd1581_A`,
      `rd1581_B`), whose `game_log_fingerprint` is the fingerprint in that leg's game-log header, and whose `git_sha`
      is the pinned commit. That is the pool's selection plus the pin. Rows at another commit are listed and not
      used; their play counts as missing.
      (Added 2026-12-03, fourth amendment.) A row's `git_sha` is `git rev-parse HEAD` read when its process ends, as
      the row is written, so the checkout must stay at the pin for the whole leg (amended 2026-12-03, fifth
      amendment; it read "stays"). If it moves off the pin during a leg, a process that ran the pinned code reads as
      another commit and its play counts as missing, which is conservative: that process's counts are quoted as
      missing and no counts of uncertain code are pooled, though D does not move in a known direction (gloss added
      2026-12-03, fifth amendment). If it moves onto the pin during a leg, a process that loaded other code reads as
      pinned; the `GitSha` tag on that process's PGN games, read when the process starts, then differs from the row's
      `git_sha`.
      (Added 2026-12-03, fifth amendment.) If no row of either leg is at the pin, the command refuses and names the
      commits the rows carry. A mistyped pin is corrected and the command run again. Only when no row of either leg
      is at the commit the pin amendment names is there no R2d reading; the verdict is then credited to the option as
      merged, as under "not assessed". Such a run did not meet the launch gate, which is a matter for the whole run,
      not only for R2d. One leg with no row at the pin still reads, with that leg's missing share 1.
    - A searched move is one board passed to a seat's `pick_moves_for_boards` call (`searched_moves`). It counts
      whatever the search did with that board, including a board that a root terminal or tablebase shortcut resolves
      without simulations.
    - **Missing counts.** A killed process writes no row, and a row whose `tt_stats_per_seat` or `counters` is null
      has no counts. If any process's counts are missing, the rule is applied to the observed processes and the
      missing share is quoted. Per leg, that share is 1 − Σ (row `games` − 2 × row `resumed_pairs`) / 6,400 over the
      rows with counts: the share of the leg's scored games that no observed process played. (Added 2026-12-03, fifth
      amendment.) 6,400 is the leg's game-log header `settings.games`, which the command reads; a header without a
      positive integer count is refused. The same sum over every row of the leg at the pin, with counts or without,
      above 6,400 means the row set is wrong; the command refuses it (added 2026-12-03; amended 2026-12-03, fourth
      amendment: it summed only the rows with counts).
    - **Live counters (added 2026-12-03).** If `probe_hits` is 0 for both arms over every observed process, the
      counters are not shown live. R2d then reads "not assessed", and the verdict is credited to the option as merged.
      At 64 sims over the order of a million searched moves per arm, a healthy run takes within-tree transpositions,
      so this costs nothing when the counters work.

## Next step if the match is not negative (registered here, not launched)

If the verdict is not "reject" (that is, UB95 ≥ 0), the next experiment is one generation collected with the option on
vs the same generation with it off:
- the same recipe: SL base, the fast-volume G1 collect and trainer settings, rows once, the same recal;
- the only difference is `simple_rl_loop.py collect --repetition-draw in_tree_twofold`;
- each baked net is judged at 64 sims, 12,800 games, against the other. The same rule applies: LB95 > 0 better,
  UB95 < 0 worse, else not resolved;
- with the mechanism readings: the census above on each arm's collect, the draw-ending mix, and the endings reading on
  the match;
- **with the TT confound named, and `tt_stats()` banked per arm** (added 2026-12-02, first amendment). The collect
  carries trees across plies and shares one tree across a worker's games (`selfplay/network_turn.py` passes `tree` and
  `root_node_ids`). So there the in-tree arm also loses cross-root donors: the old subtree after a narrowed or
  renumbered fresh root, and other games' roots. That is the large case above (100–1,062 reuses against 0 per
  configuration in #1593's review).
  - Each arm is its own collect, so an arm's count is the sum over its collect processes, read when each process ends.
  - The collect does not record these counters today.

It needs its own record with the exact commands before any collect compute.

## Cost and recovery

- **Cost:** about 2.5 GPU-h. Basis: phase B's 64-sim seats took 4,534–4,587 s per 6,400 games. The reading script is
  CPU only.
- **Recovery:** nothing trains, and no live state, banked file or yaml changes. To stop, kill the arena process.
  Relaunch the same leg's command **with `--resume` appended**. It checks the log's recorded settings (a mismatch,
  including another `--draw-rule`, is refused), keeps the finished pairs and plays only the rest. Without `--resume`
  an existing log is refused.
  (Pin amendment, accepted in review.) Instead, the launcher sets a failed or timed-out leg aside and replays it from
  its first game. A TERM-stopped leg exits 143 and is set aside by hand: the next launch refuses with exit 87 until
  then. A resume keeps games biased short by survivorship; see the pin amendment.
  Production is unaffected whatever the verdict, because the default stays `any_twofold` until a separate change.

## Bank

`~/chess-artifacts/repetition-draw-1581/`:
- `read_endings_1581.py` (sha256 `faa85b830d93dcad…`). Fixture-checked on a constructed pair of legs: entry and claimant
  attribution, material sign, the classifier pin and leg refusal.
- `reach_search_1581.py` (sha256 `6647a33c3d7cbef1…`; resumable, one thread) and its outputs: per-row observations keyed by shard, row, game id and
  ply, with FEN.
  - `reach_search_pool_G3.rows.jsonl` (sha256 `5cf35442c573bcc9…`) and `reach_search_fast_volume_G1.rows.jsonl` (`ccd2e5ff1f8163d6…`), 400 rows each.
  - The fixed samples are in `*.sample.json` and the summaries in `*.summary.json`.
  - pool_G3 was resumed once from its banked rows, at 220 of 400; no row was redone or skipped.

## Readout

Not launched.
