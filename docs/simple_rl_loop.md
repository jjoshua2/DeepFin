# Simple self-play RL loop

`scripts/simple_rl_loop.py` (code in `chess_anti_engine/simple_rl/`) is a plain
generation loop: **collect** self-play games with the current net, **train** with
every new row presented exactly once (or twice) in shuffled order, **evaluate** with `scripts/arena_standard.py`
on held-out openings, repeat. It reuses the real finite `play_batch`, the
`Trainer` and its `compute_loss`, the shard format and the arena; it adds no
search or loss of its own.

It replaces nothing: the older `core_finite_*` / `core_generation_*` tooling is
untouched. Why it exists, from the 2026-11-19 diagnostics
([record](experiments/2026-11-19-rl-takeover-diagnostics-and-policy-only-ablation.md)):
the old loop replayed 192 fixed openings per cycle with no replay window (18% of
rows were exact repeats), its policy targets were far sharper than the net, and
its value head moved a lot on about 192 game outcomes per cycle. The defaults
below answer those findings; each is a flag.

## Running it

All paths are flags; nothing reads the live checkout implicitly.

```bash
export PYTHONPATH=.
BOOKS=~/projects/chess/data/opening_books
TB=~/projects/chess/data/syzygy_3-4-5:~/projects/chess/data/syzygy_6

# 1. Once: TRAIN / EVAL opening split (deterministic; ~4 minutes for the production books).
python scripts/simple_rl_loop.py split-openings --out ~/chess-artifacts/<run>/openings \
  --book $BOOKS/8moves_v3_plus_policybeam_final145cp_plus_uho2024_060_110_plus_2move_thinbeam_dedup.pgn.zip:16 \
  --book $BOOKS/2moves_v2_no8overlap_uho060110.pgn.zip:4

# 2. The loop (from the SL base; use --random-init --model-config tiny.json for a weak start).
python scripts/simple_rl_loop.py run --run-dir ~/chess-artifacts/<run>/loop \
  --openings-dir ~/chess-artifacts/<run>/openings --init-checkpoint <sl_base.pt> \
  --generations 10 --games 2000 --device cuda --sf-path <stockfish> --syzygy "$TB" \
  --tripwire --max-repeat-rate 0.05 --min-target-entropy 0.4
```

`collect`, `train` and `evaluate` also run alone with `--generation N`. `run`
skips every stage whose directory already holds a `manifest.json` and redoes
an incomplete one from scratch, so killing it and starting it again resumes at the
last finished stage boundary (`tests/test_simple_rl_resume.py` kills it twice and
checks the result is identical to an uninterrupted run).

Control files: `<run-dir>/STOP` stops before the next stage; `<run-dir>/PAUSE`
and any `--pause-marker PATH` (for example the marker of a GPU pause window)
refuse to start a stage while present, and pause a RUNNING evaluate stage: each
arena gets them as `--pause-marker` and holds its in-flight games (no ply, models
not loaded yet if it was launched paused) until they are gone; paused time is
excluded from its timings and recorded. Exit codes: 3 tripwire, 4 blocked by a
marker. The loop never takes or checks the GPU custody lock itself; pass the
marker your GPU window uses.

The first `run` pins its settings in `<run-dir>/run_config.json`: every flag
except the operational ones (run dir, generation count, device, threads, pause
markers, tripwire thresholds). A later `run` with different settings is refused
unless `--allow-config-change` is given, which records the change. A stage takes
its settings from the flags it is started with, so a changed collect, train or
arena setting applies to every stage that runs after the change; a stage that
already completed is not redone. Settings a stage RESTORES rather than reads are
not covered by this: under `--optimizer-state continue` the optimizer's
hyperparameters come from the checkpoint (see Training details). `device` is
pinned (it switches bf16 autocast in collect and train); `eval_device` is not.
The standalone `collect` / `train` / `evaluate` subcommands are held to the same
`run_config.json` when the run dir has one, skip a stage that is already complete
unless `--redo` is given (which unseals it first), and every stage loads a model
only when its manifest is present and records that file's sha256.

**Draw rules (#1604).** `--draw-rule` is the game-end draw rule of the collect and,
unless `--eval-draw-rule` is given, of the arena: `threefold` (default) draws only a
position that has occurred three times, or clock 100; `claimable` is the legacy
rule and needs `--syzygy` (the strict route). Both are pinned, the arena's as the
rule it plays. A run pinned before the flags reads as having collected under
`claimable` with `--syzygy` and `threefold` without (a native collect already ended
games on the C board), and as having evaluated under `claimable` on either route.
So at the new defaults a native pre-#1604 run's resume is refused until
`--eval-draw-rule claimable` is passed, and a strict one's until `--draw-rule
claimable`; the refusal names the flags.

**Lineage.** A sealed stage is reused (by `run`, or skipped by a standalone
subcommand) only if every input it recorded from the run's own lineage -- files in
the run dir, plus the TRAIN / EVAL openings -- still has the sha256 it was sealed
with; otherwise the command fails and names the input. External inputs (the
initial checkpoint, an SL corpus, a KL or prior-mix reference) are recorded but
not re-hashed on reuse. File hashes are cached in `<run-dir>/lineage_sha_cache.json`
by size, mtime and inode. Each stage seeds the cache with the digests it already
computed for its manifest, so the first resume does not re-read every model. A
file whose size, mtime or inode has changed since is hashed again. `--redo` of a stage while any LATER stage is sealed is
refused, because those stages were built on it. `--redo --redo-downstream` unseals
them: their directories (rows, models, logs) are moved to
`<run-dir>/superseded/<UTC stamp>[-N]/gen_NNNN/<stage>/`, where `-N` keeps two redos in
the same second apart (kept for inspection, never
read again, safe to delete). The run-level files derived from them are rewound:
- arena ledger rows of the unsealed evaluations;
- `presentation_ledger.json` (derived, rewritten by the next train);
- `probe.npz`, when generation 1's collect or train is unsealed;
- the `dup_sketch/` and `openings_seen/` files from the first unsealed collect on.

The opening cursor lives in the collect manifests, so it rewinds with them.

## What each stage writes

```
<run-dir>/
  run_config.json            settings pinned at the first run (+ recorded changes)
  ledger.jsonl               final arena records, one line per match
  probe.npz                  fixed probe rows for drift metrics
  presentation_ledger.json   per-generation histogram of presentations per row (derived)
  forward-cache/             compiled programs, only with --forward-form lean16_compiled (can be deleted between collects)
  gen_0000/model.pt          generation-0 actor (copy of --init-checkpoint, or random init)
  gen_NNNN/collect/          shards/shard_*.zarr (+ .meta.npz row sidecar), games.jsonl,
                             starts.txt, stats.json, manifest.json (+ start_lines.jsonl with --start-lines)
                             (while unsealed also plan.json and procs/<k>/: see Collect processes)
  gen_NNNN/train/            model.pt (Trainer checkpoint: weights, optimizer, arch),
                             presented.npz (rows this phase presented), metrics.json, manifest.json,
                             snapshots/step_<k>/ (with --snapshot-updates; see Train snapshots),
                             model_avg.pt (+ weight_average_state.pt for ema) with --weight-average:
                             the weights the next collect and the arena play
  gen_NNNN/eval/             arena_vs_previous.{jsonl,pgn,log}, arena_vs_reference.*, manifest.json
```

Every `manifest.json` holds the stage config, inputs with SHA-256, outputs with
SHA-256, seeds, counts, git SHA and dirty flag, and the runtime versions.

**split-openings.** Lines are book mainlines cut to the book's ply cap,
deduplicated, and filtered to non-terminal starts with at least two legal moves; a
game with a PGN parse error is rejected and counted (never kept as a truncated
prefix). A position's orbit is the position, its colour mirror, its left-right
reflection (the trainer's mirror augmentation) and the reflection of the colour
mirror. A file flip moves a king from e to d and drops its castling rights.
The split conservatively ignores castling rights when checking for overlap in
either direction. It still distinguishes side to move and legal en passant.
The saved lines retain all original rights.
EVAL is the `--eval-lines` (default 4,000) lines with the smallest
`sha256(salt, line)`; two EVAL lines whose final positions share an orbit are
refused (counted as `eval_orbit_duplicates`), never silently dropped. A remaining line is excluded from TRAIN when any position on
its path is in the orbit of an EVAL start, or when its final position is in the
orbit of any position on an EVAL line's path: no TRAIN game starts at, passes
through, or is a prefix of an EVAL start. TRAIN is not de-duplicated by position
(naturally recurring positions stay); the duplicate counts are reported. On the
two production books: 158,106 lines parsed, 0 parse errors, 4,000 EVAL (0 orbit duplicates), 153,842 TRAIN, 219 excluded (139 pass through an EVAL
start, 80 end on an EVAL path), 0 TRAIN lines sharing a final position or orbit.
Rerunning with different `--eval-lines`, `--salt` or books into an existing split
is refused. Outputs `train.jsonl`, `eval.jsonl`, `eval.pgn` (for the arena's
`--openings`) and `summary.json` (whose `eval_max_plies` the arena replays).

Repeating `split-openings` checks the source books and all four outputs against
the manifest before reusing the split. Use a new output directory or `--force`
to rebuild. If the overlap filter leaves no TRAIN lines, even a forced rebuild
stops before replacing any split files. A run checks the recorded files needed
for collection or evaluation before pinning its settings. It can consume a completed split without the original
books. For older splits, the manifest counts supply the expected summary.

**collect.** `--games` games from TRAIN lines, 95% / 5% by book as production
(`--book-mix`). Both seats are the net. Openings CYCLE across generations by
default (`--opening-sampling cycle`): each book has one seeded permutation per
pass, walked by a cursor that the collect manifest records
(`opening_cursor`, with `opening_cursor_before`) and the next generation
continues, so no TRAIN line is reused until its book is used up; an exhausted
book starts its next pass (a new permutation, logged). Passes are independent
permutations, so a line played near the end of one pass can recur early in the
next. A redo of a killed collect restarts from the previous generation's sealed
cursor, so it picks the same lines. Each book's cursor records the seed of
its current pass in `pass_seeds`. After a deliberate `--seed` change, a
partially consumed book finishes its original permutation. Each new pass uses
the current seed, including the first pass of an untouched book. Older cursors
use the preceding collection's recorded base seed. The generation's opening
list is split across the collect processes (Collect processes).
`--opening-sampling independent` (the non-default alternative) redraws every
generation, without replacement only within it. Both modes require finite,
nonnegative book weights with a positive finite sum and at least one available
TRAIN book with positive weight. The driver checks the first pending draw
before saving configuration changes or rewinding a collection. In a manual
`train.jsonl`, use the collector's canonical `FEN | move1 move2` format for
each line, including the trailing ` |` for a position without moves.

`stats.json`: games, rows, W/D/L, decisive and draw rate, mean length, mate count,
TB-adjudicated share, unresolved (ply-cap) games, the book pass per book
(`book_pass`), the share of games whose line was played in an earlier generation,
the exact-repeat rate of the encoded input (position and history planes) within
the generation, the cross-generation repeat rate, and, from the stored root
statistics, the target entropy, prior entropy, KL(target‖prior) and top-1
agreement of target and prior.
It also records `buffer_full_flushes`: how many times the generation's C searches
found their leaf buffer full and flushed. That count is observed, read from
`gumbel_c.buffer_full_flushes()` around the collect, not predicted from settings.
A count above 0 means the evaluator cap (`--eval-max-batch`) is below what the
search asks for, so the searches were re-batched. The collect writes `stats.json`
and then refuses to seal the generation, which is redone whole. See the
[buffer-full record](experiments/2026-11-20-gumbel-buffer-full-fallback.md).
It records `gumbel_leaf_batches` and `gumbel_search_calls` too: the leaf batches
the C searches handed to the evaluator (`MCTSTree.gumbel_eval_batches()`, one
network call each; the root batch is not one) and the search calls that made
them, per process and summed. Their ratio is the network calls one ply's search
costs, the number per-board halving rounds cut.

The cross-generation repeat rate (`repeat_rate_vs_previous`) is a constant-memory
estimate by default. The run keeps every earlier row hash below a threshold in a
sorted array of at most `--dup-sketch-budget` hashes (default 4M, about 32 MB,
`<run-dir>/dup_sketch/`); the threshold halves whenever the array would overflow.
The `dup_sketch/` and `openings_seen/` files are diagnostics only: each collect
records their sha256 under `diagnostics_files` in its manifest. The next collect
uses one only if it matches that record; otherwise it rebuilds the file from the
sealed collects. Files older than the previous generation are pruned.
The estimate is hits among this generation's rows with a hash below the threshold,
divided by those rows. Because inclusion depends only on the hash, the estimate is
unbiased. `repeat_rate_vs_previous_estimate` holds the estimate's counts and its
binomial standard error (a lower bound when rows also repeat within the
generation), plus the same rate by plies after the book (0–3, 4–9, 10–19, 20–39,
40+). `--exact-repeat-vs-previous` computes the exact rate over every earlier row
instead; it is for small runs, because its memory grows with the run.

**train.** The default is a uniform, shuffled, exact-once schedule. Each phase is
one pass WITHOUT replacement over the rows scheduled for it, so every trainable
row is presented exactly `--presentations` times in its lifetime:

- `--presentations 1` (default): a generation's rows are presented once, in the
  phase right after that generation is collected. The phase trains on the
  current generation only.
- `--presentations 2` (the cap; larger values are refused): once in that phase and
  once in the next generation's phase. Each phase is the shuffled union of the new
  generation's rows and the previous generation's rows.

The mirror decision is drawn per presentation (per batch, by the Trainer) and is
not an extra presentation. The final partial batch is served as a short batch, so
no row is dropped or repeated; updates = ceil(rows / batch). Each phase writes the
rows it actually served (`presented.npz`, recorded from the sampler the Trainer
consumed). The run's per-row counts are derived from completed phases only (those
with a manifest), so a phase killed before its manifest contributes nothing and
its redo cannot double-present. Before training, a phase refuses rows whose count
so far differs from the schedule. Afterwards, every generation whose lifetime has
ended must show exactly `{P: trainable rows}`; the histograms are in
`metrics.json` and `presentation_ledger.json`.

`--sample-with-replacement` is the explicit non-default alternative: uniform
sampling with replacement over the last `--window` generations (default 4) for
`--updates`, or `--passes` × rows / batch. It gives no per-row guarantee and is
recorded as `sampling: with_replacement`. `--window`, `--updates` and
`--passes` are refused without it.

Before training, the learner checks the sealed shard directory of each generation
in its window, including the game IDs that determine the holdout split. For a
referenced collect it checks the source file list as well as the individual
hashes. It also verifies the earlier phases' `presented.npz` hashes before
using their row counts or supervised corpus cursor. A standalone `train --redo`
checks these inputs before unsealing the phase or moving later stages.

A `--holdout-frac` share of games (by game id) is never trained on;
the newest generation's held-out rows give policy CE to the stored target, policy
entropy and value NLL before and after the phase. Mean |ΔQ| and policy KL against
the previous generation's net are measured on a fixed probe set. `metrics.json`
also records the realised LR, value-target mix, target temperature, SL fraction
and anchor diagnostics read off the objects that consumed them.

In a very small run every game of a collect can land on one side. If that leaves
the phase no row to train on, it is refused before anything is loaded or written,
with the game and row counts; collect more games. If all of the newest games are
held out but older rows are due (two presentations, a replacement window), the phase
trains on those and says so on stderr. If no game is held out, the phase trains as
usual and says on stderr that it has no held-out reading (`heldout_after` has 0
rows, so a policy-entropy tripwire finds no value). `--holdout-frac 0` asks for that
and is silent. `replay` refuses a schedule in which any window has no row to train
on before it trains the first one.

**evaluate.** `arena_standard --mode matched_sims --search-shape training` on
`eval.pgn`, fixed seed, fixed N, no SPRT and (by default) no root noise, for
new-vs-previous and new-vs-reference (default reference: generation 0). The arena
samples moves at its default temperature 0.1, so the two games of an opening pair
are not mirror images of each other. Book plies replayed default to the split's
`eval_max_plies`; a smaller `--eval-opening-plies` is refused (games would start
mid-line). Only each arena's final record is read, and it must be complete
(`games == games_requested == --eval-games`, not truncated) or the stage fails. Both matches'
records are written to `ledger.jsonl` together, replacing any rows an interrupted
attempt left for that generation, so a redo never duplicates them. `--search-shape
training` takes c_scale/topk/policy temperature from this tree's production yaml,
which can differ from the loop's own collection flags. The Q scale is the
exception: the loop names it for both seats, at the run's collect scale or
`--eval-q-spread-floor` (pinned). A run pinned before that flag keeps the 1e-8 its
arenas played at, and a run of standalone stages, which pins nothing, keeps the
scale of its newest sealed evaluation, so its matches stay comparable. Use repeated
`--arena-arg` flags for search tuning, e.g. `--arena-arg=--cand-gumbel=topk=8`
and `--arena-arg=--ref-gumbel=topk=8`. The loop refuses overrides of its
checkpoints, openings, budgets, match settings or output paths before pinning
the run. To substitute or recalibrate either seat’s value head, run
`arena_standard.py` separately. Simulation counts, concurrency and ply limits
must be positive and the evaluation seed must be nonnegative. Relative paths
use the directory where the loop was started.
With `--syzygy` the arena is strict by default. A single game still unresolved at
`--eval-max-plies` invalidates the match unless `--arena-arg=--on-max-plies=draw` is set.
A weak or random net at low sims can hit that; pass `--eval-no-syzygy` or a higher
`--eval-max-plies` for such runs.
The tripwire table (policy entropy, target entropy, prior entropy, KL, draw and
decisive rate, repeat rates) prints after every generation. `--tripwire` exits 3
when an armed threshold is crossed or its measurement is missing or nonfinite.
On resume, the driver checks the latest trained generation in the requested
range before advancing. An interrupted generation gets its own check after its
remaining stages finish. A standalone `evaluate` checks the selected generation,
including when its results are already sealed. With `--tripwire`, missing or
nonfinite limits exit 2 before starting a run or unsealing an evaluation.

## Defaults and why

| Setting | Default | Why |
|---|---|---|
| Openings | 154k TRAIN lines from the two production books | 192 recurring openings gave 18% exact repeats |
| Move temperature | 0.5 on the first ply after the book, linear to 0.1 over 10 plies, then 0.1 for the rest of the game | mild early diversity without random-looking games; counted in plies from the book's end (`TemperatureConfig.schedule_plies_from_start`), so 2-move and 8-move lines get the same window. The floor never reaches 0, so every played move is SAMPLED from the stored target, not the halving survivor (`played_move_index` and `root_survivor_index` are both stored) |
| Root noise | Gumbel scale 1.0, to 0.5 over moves 12-15 | production self-play; counted in FULL MOVES from the start position (the book plies included), unlike the temperature clock |
| Sims / topk / c_scale / c_visit | 64 / 16 / 0.1 / 50 | the F12 instrument and the D1 search-gain reads |
| Q scale | `--q-spread-floor` 2.0 for a NEW run: Q is divided by a fixed 2.0 | run VO's line F, which collected with it (and a target batch of 64), read CLEAR GAIN over the old scale ([record](experiments/2026-12-20-rl-scratch-vo-deeper-collection-second-look.md#verdict-on-2026-12-21)). At the old 1e-8 the search divides Q by its own spread, so a small, noisy difference overrules the policy. A run on record keeps its scale; see [Q scale](#q-scale) |
| Tree reuse | on (`--no-tree-reuse` to turn off) | the distributed trainer's production behaviour; the VN and VO runs pass `--no-tree-reuse` (with `--repetition-draw in_tree_twofold`); see below |
| Search batch | `--gumbel-target-batch 0` (1,024 leaves over all boards) | today's C default. A smaller value evaluates more often inside a halving round, so later visits see fresher results, for more and smaller network calls. Line F used 64 together with the fixed Q scale, and VO cannot say which of the two helped, so the batch has no new default. A run that continues F must pass both, `--q-spread-floor 2.0 --gumbel-target-batch 64`; a new run that names neither plays 2.0 with 1,024 leaves, a pair no VO line played, and should say so in its record |
| Rule below the root | Gumbel, completing unvisited children from the running mean | `--interior-raw-value` completes them from the network value of the node, as mctx does; `--interior-puct C_PUCT,FPU` descends by PUCT below the Gumbel root. The two are refused together. Each is recorded only when on, and `stats.json` banks the C search's own count of the selection steps each rule took below the root (`interior_stats`: `raw_value_selections`, `puct_selections`; a frontier pick, where every child is unvisited and the highest prior is taken, counts in neither), 0 for a rule that is off |
| Leaf cache | off (`--gumbel-leaf-cache-entries 0`) | N > 0 keeps N network results per collect process and answers a leaf whose encoded input the same network already evaluated (16384 holds about two plies of a 128-board process). How many leaves that is depends on two settings. Tree reuse (this loop's default) keeps the played move's subtree, so its leaves are never asked again. And with tree reuse off the search still keeps one tree with fresh roots: under `--repetition-draw any_twofold` (the default) its transposition table answers the repeats before the cache sees them, while under `in_tree_twofold` it rejects every donor from outside the current root's subtree and the cache gets them. CPU harness (real collect process, stub network, 128 boards): with `--no-tree-reuse` and `--repetition-draw in_tree_twofold` (what VO and the scratch-loop runs use), 19% of leaves at 100/16 sims and a 0.25 playout cap (rows -17%), 18-22% at other sim counts, playout caps and board counts, 8% with a perfectly flat policy; with `--no-tree-reuse` and `any_twofold`, 4% (rows -4%; the transposition table reused 83k donors, against none under `in_tree_twofold`; a reviewer's smaller run gave 1.2% against 9.8%); with tree reuse on, 4-7%. A real network's share is unmeasured until a GPU collect banks it. A hit keeps its place in its batch, so the search is unchanged for a forward that gives a row the same output in any batch; on a GPU a cached answer carries the numerics of the batch it was computed in. Emptied whenever the network changes; tablebase-eligible leaves are never cached. A process that stays for several generations drops its cache with every net, and its record says how many answers it held and that none was left (`stays.leaf_cache`). Banked per process as `leaf_cache` in `stats.json`; `leaf_cache_never_hit` lists the processes whose cache was emptied more than once and never hit (an evaluator attribute changing the network token on every search), also announced on stderr. With `--gumbel-per-board-rounds` the cache leaves the search unchanged too, under either repetition rule; the cache's all-hit batches are finished inside the C search and are not network calls in `gumbel_leaf_batches` |
| Work that nobody reads | done (`--drop-unread` to leave it out) | with it a ply without a row keeps no planes, prior top-1 or root statistics; its policy is worked out only where its move is drawn from it, or where the row two plies before trains on it (`policy_future`); the search's policy diagnostics are not worked out; on the strict tablebase route the best move is asked for only where a row in the tables is built, a leaf's DTZ only where the fifty-move rule needs it, and no final position is replayed without a reader. The CUDA graphs' binding is looked at every 64th forward and once after the last game, and not at every forward; a process whose net moved ends with an error. The games, the rows and every other statistic are the same, byte for byte. What was left out is counted per process (`unread_dropped`: turns, plies, policies). Refused with `--carry-games` and with the shared evaluator |
| Input on its way to the net | 175 planes of floats, 44,800 bytes a position (`--packed-input` for 166 64-bit words, 1,328 bytes) | needs `--forward-form lean16_compiled` and a net that reads `lc0_root_legacy_meta` + `v2_threats`. The C search writes a leaf's row as bitboards (`encoding/_packed_row_impl.h` names each word), the leaf cache digests that row, and the compiled forward makes the planes from it on the device (`model/packed_forward.py`), equal to the float encoder's bit for bit. Two rows are equal exactly where the two planes are, so the cache answers for the same leaves. The rows stored for training do not pass through it. Before its first game every player has each of its compiled programs give out the planes that it makes, on the device that it plays on, and ends if one bit is not the live encoder's (`simple_rl/packed_check.py`: about 480 boards with what openings do not have; `unpacked_positions` in `done.json`). A process that stays does so once, for it keeps its programs. What it shows is these boards, not every position. Its programs are others than those without the setting, and on a card another program may round otherwise: pinned. `forward-cache` belongs to one form: a player of the other ends and touches nothing in it, so a run that changes the setting needs a folder of its own. Code from before the setting does not know that and empties a packed folder. `stats.json` and every `done.json` hold `packed_input_realised` and `packed_rows_run`, the rows that the net was given in this form during play; a collect whose players do not show them is refused |
| Halving rounds | shared (`--gumbel-per-board-rounds` to give each game its own; needs `--gumbel-target-batch 1`) | with shared rounds every game waits at a round boundary for the game with the most visits per candidate in that round. Per-board rounds take fewer network calls (`gumbel_leaf_batches` below). Under `--repetition-draw in_tree_twofold` they keep each game's search exactly what it is alone; under `any_twofold` two games in the same position and history can take transpositions from each other's trees, and their searches can then differ. On a GPU a row's output can depend on its batch-mates, so a GPU A/B should not expect byte-identical rows |
| Playout cap randomisation | off (`--full-prob 1.0`) | see below |
| Arena sims | 64 (`--eval-sims`) | independent of `--sims`, so changing the target budget does not move the yardstick |
| Tablebases | strict rule50 route when `--syzygy` is given | as the F12 collection: TB in search, TB adjudication, TB-correct policy rows; ply-cap games keep no rows |
| Presentations | 1 per row (2 = cap) | the owner's standing default: shuffled exact-once, at most two deliberate presentations of any row |
| Loss | policy on the stored target + WDL on the game outcome | `--w-wdl 0` for policy only, `--value-search-weight` to mix in the stored search value |
| Auxiliary heads | off (`--w-soft`, `--w-future`, `--w-moves-left`, each 0) | see Auxiliary targets below; the default loop trains two outputs |
| Policy-surprise weighting | off (`--policy-surprise-mix 0`) | see below |
| Short-term value target | off (`--short-value-horizons ""`, `--w-short-value 0`) | see Short-term value target below; rows and training are unchanged at the defaults |
| SF targets | off | nothing trains on Stockfish |
| Resign | off (`--resign-threshold`) | see Resign below; any use is registered by an experiment record |

Stored target knobs (`--c-scale`, `--c-visit`, `--no-target-q-rescale`,
`--policy-temp`, `--topk`) each change the stored target on the compiled search
path (`tests/test_simple_rl_search_knobs.py`). With a positive move temperature the
played move is sampled from the stored target, so store-only knobs such as
`--no-target-q-rescale` also reach play. A softer target is better applied at
train time (`--train-target-temp`, a power transform of the stored target, which
equals a temperature on its logits), because every row keeps what the target was
built from.

How sigma works, for reading these knobs: sigma = c_scale × (c_visit + the
**largest** child visit count), the same in the C root halving and in the stored
target (`mcts/gumbel.py` `_completed_q_transform`), so c_scale and c_visit are near
substitutes. `target_q_rescale` exists in `GumbelConfig` but the self-play mapping
`build_selfplay_gumbel_config` did not pass it (nor `c_visit`) before this loop:
from self-play config it could not be set. Both are now `SearchConfig` fields
(`gumbel_target_q_rescale`, `gumbel_c_visit`) whose production defaults equal the
`GumbelConfig` defaults, so production behaviour is unchanged.

<a id="q-scale"></a>**Q scale (`--q-spread-floor`).** The search divides the completed Q by
max(its spread, this floor) before sigma, at the root, below it and in the stored
target. 2.0 is the whole range of Q, so it is a fixed scale; 1e-8 is the old
min-max rescale. A launch that does not name the flag takes, in this order:

1. what the run has on record: `run_config.json`, its newest sealed collect, and
   what a later interrupted collect or redo left behind;
2. for an arm (`--collect-from`), the same records of its source;
3. 2.0, only when there is no record at all (a new run).

`--gumbel-target-batch` is resolved the same way, with 0 for a new run. A record
without a key was made before its flag and means the old value (1e-8, or 0), never
the new default. So an old run resumes, is redone and is referenced at the scale it
ran at, and going to 2.0 needs the flag and `--allow-config-change`.

Records that disagree about a flag that is not given are refused, with every value
and the flags to pass. That is the state of a line of a supervised run: VN, VO and
VP copy their parent line's `run_config.json` when they fork and never update it.
VO's line F, and every VP line forked from it, says 1e-8 and 0 there, while its
collects were played at 2.0 and 64.

Each launch that collects or references a collect prints both values and where each
came from; the collect manifest records both (it leaves out a batch of 0).
`CollectSettings` itself keeps 1e-8, because settings rebuilt from an old record go
through it. Nothing outside this loop changed: the distributed trainer, the UCI
engine and `GumbelConfig` keep 1e-8.

**Tree reuse.** By default, as in production, the chosen child's subtree is
carried into the next ply's search, so a "64-sim" target can include inherited
visits and sigma sees the inherited maximum. `--no-tree-reuse`
(`SearchConfig.gumbel_tree_reuse=False`) searches every ply from a fresh root on
exactly its own budget. The setting is in each collect manifest, and every row
records `root_start_visits`, the visits already on the root when its search began
(`stats.json` reports the mean and the share of reused roots). With few sims and a
wide topk, each candidate gets one visit and there is nothing below it to carry,
so reuse is effectively off at, for example, 8 sims / topk 16.

**Playout cap randomisation.** `--full-prob p --fast-sims n`: each ply searches
`--sims` with probability p and stores a policy row, or else searches `n`, is
played, and stores no policy target (a value-only row with `--fast-value-rows`,
otherwise no row). Every net-turn row records `search_budget`; `stats.json` counts
rows by budget. `search_budget` is the budget the ply was given, not the visits it
spent, and it stays exactly that with `--root-full-width`.

**Full-width root round 0.** `--root-full-width` (`GumbelConfig.root_full_width`,
default off): before sequential halving every unvisited legal root child gets one
simulation, and the `--topk` candidates are then chosen by gumbel + prior + sigma(q)
from those evaluations; the halving schedule is unchanged and spends `--sims`.
- Round 0 runs on full plies only. A playout-cap fast ply stores no policy target,
  so it skips round 0 and spends exactly `--fast-sims`.
- The round-0 simulations are stored apart, per row, as `root_prelude_visits`
  (written only with the flag on; 0 on a fast ply). The root's visits are
  `root_start_visits + root_prelude_visits + search_budget` (less only if a proven
  root stopped early). `rows_by_search_budget` stays keyed on the budget given.
- `stats.json` adds `mean_root_visited_children` and `mean_root_support_children`
  (equal on full rows with the flag on) and `mean_root_prelude_visits` (full rows).
- sigma is the play-arm root transform (no target-only knobs). Its scale uses the
  root's max child visit count: 1 on a fresh root, the carried count on a reused
  root, where at production `c_visit` the re-ranking is close to "rank by Q". A root proven solved mid-search stops early and keeps its statistics, which
still rebuild its target. On the SL base's real-net smoke this was 132 of 11,823
rows, all with |survivor Q| = 1.

**Stored root statistics.** With `GameConfig.record_root_stats` (on in this loop,
off by default everywhere else) each searched row also carries, in compact policy
space and float32: `root_log_prior` (the search's prior, tempered by
`--policy-temp`), `root_child_q` (completed Q per root child), `root_child_visits`
(-1 off the searched support), and three root values that differ materially:

| Field | What it is |
|---|---|
| `root_net_value` | the raw network value W - L of `root_net_wdl` (the net's softmaxed root WDL, also stored) |
| `root_survivor_q` | the completed Q of the sequential-halving survivor: the value of the move the search settles on |
| `root_node_q` | the tree's root-node Q: a visit average over every candidate halving is forced to try, so it sits below the survivor's Q. Biased; kept for diagnosis only |

plus `root_start_visits`, `root_survivor_index` and `played_move_index`.
`mcts.gumbel_c.rebuild_improved_policy` rebuilds the stored target from the
vectors and `root_net_value` (the value unvisited children are filled with) under
the run's `GumbelConfig`, so targets can be re-scored offline under different sigma
knobs without re-searching. The stored `policy_target` itself is float16, so a
rebuild matches it to half-precision rounding: within 1.5e-4 on the tiny-net smoke, but up to 9e-4 (p99 1.6e-4) on real-net rows, where probabilities near 1 carry the largest float16 absolute error. A row the search returned through an exact
shortcut rather than the completed-Q arithmetic (a solved or tablebase root, a
single legal move, or the pruned-draw fallback of #1410, which plays an unsearched
drawing move) carries NO statistics, never stale ones; `stats.json` counts them
(`rows_without_root_stats`) and their value target falls back as described under
Training details. Rows whose target was replaced by the tablebase policy are
flagged in the row sidecar (`tb_policy_override`).

## Resign (`--resign-threshold`)

Default off. The earlier distributed loop never ended a game early: its only
"resign" is the KataGo-style SOFT resign (`network_turn._compute_resign_weights`,
raw net win probability below 0.05 for 5 plies scales the row's sample weight;
the game plays on). This is lc0's hard resign with its playthrough measurement
(`chess_anti_engine/selfplay/resign.py`):

- **Value**: the root value the search returns, from the side to move's view, on
  the W - L scale: the survivor's completed Q (`root_survivor_q`), else the raw
  net value, and the root-node Q on a proven loss.
- **Counted plies**: full-search plies only. With `--full-prob < 1` a fast ply
  neither counts toward `--resign-consecutive` nor resets it, and neither does a
  single-legal-move ply. At full fraction f a side needs about N/f of its own
  moves to reach N counted plies, so resigns come later and save fewer plies.
- **Trigger**: N consecutive counted plies of one side at or below the threshold,
  at least `--resign-min-ply` plies after the start, and the position after the
  move outside tablebase reach (the strict route ends or labels those games) and
  not already decided by the game's rules (e.g. a claimable fifty-move draw on
  the strict route): such a game ends by that rule and records no trigger.
- **Effect**: the trigger ply's row is kept and its move played; the game ends a
  loss for that side (`resolution: "resign"` in games.jsonl, plus a `resign` entry
  with the ply, plies played, value, side). Every row of the game is labelled with
  that result.
- **Playthrough**: `--resign-playthrough` (default 0.1) of the games that meet the
  condition play on to their real end, rolled per game from (process seed, dole
  index), never from the game's move stream: resign on does not change any game
  before its resign point. A
  played-out game's `resign.wrong` says whether resigning would have been wrong
  (the side did not lose; an unresolved game counts as wrong). 1.0 measures
  without ever resigning.
- **Stats**: `stats.json` `resign` holds the resigned share, played-out count,
  false-resign rate and its Wilson 95% interval, and a plies-saved estimate
  (resigned games times the mean plies the played-out triggered games went on);
  `warning` (also printed) is set when the interval's upper bound exceeds
  `--resign-false-max` (default 0.05). Each process record also reports the rule
  its play_batch state held (`resign.tracker_config`).
- **Resume**: the roll is keyed by dole index, so a resumed collect rolls the
  same playthroughs. A game in flight at a kill is replayed from its journal
  with its moves forced; with resign on each journaled ply also carries the value
  its resign check read (`v`), and the replay reads that instead of its own
  recomputed search, so it reproduces the original streaks and trigger ply. A
  replay that would resign before its last journaled ply, or end a game before
  its journal is consumed, is refused.
- **Fixed per run**: the threshold is pinned in run_config.json and not
  re-calibrated between generations (the old loop had no calibration to port).

What resigning does to the data: lost positions late in a game are cut, so the
window holds fewer late rows of decided games (the losing side's and the
winning side's alike); the value label of the rows that remain is the same result the
game would most likely have reached. The played-out games keep that tail in the
data at the playthrough share and are the only measurement of how often the rule
was wrong.

## Collect evaluator: one fast path

On CUDA the collect evaluator always replays CUDA graphs of its own eager dense
forward (`DirectGPUEvaluator(cuda_graphs=True)`). There is no flag: the old
`--collect-cuda-graphs` choice is gone, because its outputs were measured
bitwise identical to the eager forward and keeping a slow twin path bought
nothing. Graphs cannot run on CPU, so a CPU collect uses the eager
`LocalModelEvaluator`. `stats.json` records the realised `evaluator_mode`
(`cuda_graphs` or `eager_cpu`) and the graph counters in `cuda_graph_stats`.
A run pinned with `collect_cuda_graphs` in its `run_config.json`, on or off,
still resumes: only current flags are compared, so the retired key is ignored,
and such a run now collects on graphs. The arena likewise replays graphs wherever its
hoisted evaluator can (see `docs/search_and_encode_paths.md`).

Measured on 2026-11-20. Setup: SL base, 128 games, 64 sims, concurrency 128,
one process, GPU otherwise idle. Every collect below has the same
`--content-digest`.

| collect evaluator | games/h | wall s |
|---|---|---|
| eager (the old default) | 2,720 | 169.4 |
| graphs (the old `--collect-cuda-graphs`) | 3,763 | 122.5 |
| graphs, the new default (run twice) | 3,760 / 3,613 | 122.5 / 127.5 |

The two runs of the new default differ by about 4%, so treat any gain under
about 5% as noise. These candidates were measured and not taken:
- **Graph row cap 1024 / 2048 instead of 512:** 3,778 / 3,787 games/h, with
  identical rows. That is within noise, and it pins more VRAM.
- **Memoising the rule-50 tablebase status per FEN:** an 11% hit rate and
  3,704 games/h, with identical rows.

## Collect processes

`--collect-procs K` runs the collect as K processes sharing the device, each
running `--concurrency` games at a time. When a flag is not given it takes the
run's pinned value (a run pinned before `--collect-procs` existed keeps 1
process), for an arm its source run's value, else the default table
`collect.CUDA_COLLECT_SHAPES` by `--sims` (both values are then pinned):

| `--sims` | processes × games per process (CUDA) | measured (2026-11-20, RTX 5090) |
|---|---|---|
| ≤ 16 | 8 × 64 | 9,689 forwarded rows/s, 0.88 of the forward ceiling, 1.85M training rows/h, 22.9 GB |
| > 16 | 3 × 128 | 64 sims: 9,487 rows/s, 0.86, 491k rows/h, 22.1 GB; 32 sims: 8,679, 0.79 |

On CPU the default is 1 × 64. K = 1 is the same code path, run in the driver's
own process. The 32-sim row has no measurement with K ≥ 6 yet.

Why: the collect search is serial within a process (C tree walk, forward, wait,
tablebase probes, C tree walk), because the collect carries persistent trees and
a supplied tree turns the 2-group pipeline off (`gumbel_c.py`, play-path audit
F5). One process therefore leaves the GPU about half idle, and raising
`--concurrency` past 256 does not fill it. Several processes overlap one
process's CPU work with another's forward.

**Bookkeeping that does not wait its turn.** With several processes the GPU is
idle from the last game to the first update, so what can be done earlier is:

- Each process computes its own shards' statistics when it has finished
  (`procs/<k>/row_stats.json`) and the seal adds them up. The sums are kept per
  8,192-row chunk and added in the order one reader would have used, so every
  number in `stats.json` has the same bits. A shard without such a record, or
  whose commit digest differs from it, is read by the seal (which says so).
  Saving them is best effort: a process that fails to save them reports it and
  is still finished. A process counts each shard from the arrays it has just
  written (a shard written during play at once, the last one after `done.json`),
  never reading it back; a shard kept from an earlier attempt is read back.
  Entropy, KL and top-1 are taken over each row's support (its nonzero target
  entries and `root_child_visits >= 0`), not all 1,858 columns: the same values,
  up to the order of the additions inside a row (on VO's shards the means agree
  within 2 ulps; counts and top-1 are identical).
- A spawned collect process, and the supervised generation job once its receipt
  is synced, leave through `common.exit_after_durable_outputs`: streams flushed,
  multiprocessing finalizers (in a child) and non-daemon threads joined,
  `atexit` handlers run, then `os._exit` without the interpreter's teardown
  (about a second each); an unflushable stream exits 120, as CPython does.
- The driver reads the learn step's older generations and the presentation
  ledger on one thread while the games are played (`simple_rl/read_ahead.py`;
  `run` with K > 1, and the supervised children). The rows are checked against
  the sealed digest as they are read and used only if the manifest still names
  it; the ledger only if none of its files changed. Anything else is read by the
  learn step, as before. Nothing is written, so a kill or a resume is unaffected.
  The learn step logs one line of what it took ("read during the collect: rows
  of generations [...], ledger used / read again"); `metrics.json` is unchanged.
  Memory: the older rows (1.9 GB for 66k rows) for the length of the collect;
  with `--pack-window-rows` only the ledger is read ahead.
- **The ledger is counted, or carried on** (`simple_rl/presentation_ledger.py`).
  Counting reads the record of every earlier phase, which takes longer with every
  generation. That is hidden while games are played. A supervised generation whose
  games were played before its job's turn (`block.older_net`) has nothing to hide it,
  so its learn step takes the histograms, the cursor and the last counts from the
  sealed record of the generation before. Every other one counts, so also the first
  of each block, and compares: **if the two differ the learn step fails.** A record
  that nobody vouches for, or that is missing, changed, of another run or schedule or
  of an older format is not carried on; then it counts, too. The train manifest's
  `ledger_read` and the same log line say which way was taken, from which record, and
  why not the other. `run` has no receipts, so it always counts.

The collect's own clock (`wall_seconds`, `active_seconds` and the two rates)
runs until the processes exit, so it includes their statistics, about 4–7 s a
generation. The per-process clocks do not. The trainer's timings (the `*_s`
fields of `metrics.json`) and a supervisor's job times move too. No check
compares any of these clocks.

How a generation is split:
- **Openings:** the generation's list is drawn exactly as for one process (the
  cursor advances by `--games`). Process k plays the disjoint slice
  `openings[k::K]`, so no line is played twice across processes beyond what the
  book cycle itself repeats. The collect refuses to seal unless the openings
  played equal the openings drawn.
- **Seeds:** process k uses `seed_for(seed, "collect", g, "proc", k, "of", K)`
  (K = 1: `seed_for(seed, "collect", g)`).
- **Per-game RNG streams:** every random draw of a game comes from that game's
  own generator, `SeedSequence(process seed, spawn_key=(dole index,))`, where the
  dole index is the game's position in the process's opening slice. That covers
  the full/fast playout-cap draw, the root Gumbel noise, the move temperature and
  row subsampling. No other per-game draw is live here (no RNG in the compiled
  search), but only because simple-RL sets `syzygy_adjudicate_fraction=1.0`: the
  per-game tablebase-adjudication roll still uses the shared stream, so
  `play_batch(game_rng_base=, doled_game_indices=)` refuses a fraction below 1,
  as it refuses any game that is not a doled selfplay game. A game therefore
  plays the same moves whichever games share its batch and whenever it starts,
  up to floating-point differences of batched network outputs and the search
  tree's history (see "How exact a resume is"). **This changed the
  stream layout (2026-11-21):** a collect made before it, at any K, is not
  reproduced by digest by this code, and the digests banked on 2026-11-20 (the
  K = 1 bench equality and the K = 3 repeat) need a new baseline.
- **Concurrency is per process:** each process runs `--concurrency` games at a
  time, with its own evaluator (its own leaf-buffer cap) and its own Stockfish
  pool.
- **Merge:** each process writes `procs/<k>/shards`, `games.jsonl` and, last,
  `done.json` (its seed, counts, evaluator record and buffer-full flushes). The
  parent hard-links the shards into `shards/` in process order, renumbered, and
  concatenates games.jsonl in process order. One manifest seals the collect;
  `seeds.collect_procs` lists every process's seed and `stats.procs` every
  process's record. The process directories are removed once the manifest is
  written.
- **Large pages:** every process turns all its rows into arrays at its end, at
  about the same time as the others. numpy asks the kernel for 2 MiB pages for
  such arrays, and on a machine whose memory is full of page cache each page
  fault then stalls in memory compaction. The supervisor starts a job, and with it
  the collect processes, under `NUMPY_MADVISE_HUGEPAGE=0`
  (`vn_control.Run.launch`). For a run started by hand set it before Python
  starts: numpy reads it at import. It changes no value.
  - **With memory full of page cache** (the scratch loop's machine, 2026-12-24)
    the request costs time. Four players writing their last rows at once took 9.2
    to 13.6 s with it and 3.3 s without. The learn step's copy of one generation
    took 5.2 to 7.3 s with it and 3.3 to 3.7 s without; there it was taken away by
    another switch, a `prctl` around the copy, which was dropped since. With the
    variable itself the copy took 42.8 and 6.4 s against 4.6 and 3.9 s.
  - **An earlier record says the opposite, and it holds too:**
    [the loader screen of 2026-09-23](experiments/2026-09-23-numpy-thp-hotload.md)
    found a small warm loader 33% slower without the request and kept numpy's
    default. It did not test memory pressure. Where the kernel has large pages to
    give, they can help.
  - So do not carry either setting to another job or machine without measuring it
    there.
- **Gates over the merge:** `buffer_full_flushes` is the sum over processes (any
  flush refuses the seal). `eval_max_batch_realised` and `evaluator_mode` are the
  processes' common value; if they disagree the field is null (`"mixed"` for the
  mode), so G-C2 and G-C11 fail rather than report one process for all.
  `cuda_graph_stats` counters are summed. `duplicate_game_ids` counts game ids
  that occur more than once (ids are content hashes of opening, moves and
  result, so only identical games share one; holdout membership is by game id).

K is pinned. It sets every process's seed (so every game's stream) and its batch
composition, so rows at K = 3 are not the rows at K = 1, and a changed K needs `--allow-config-change`.
An arm must match its source's K (`reference.settings_diff`; a source sealed
before the flag counts as 1). The distribution is argued equivalent, not
identical: each game runs the same search, targets and sampling at any K; the
collect gates (G-C1 to G-C11) are the check.

Several GPUs: `--collect-devices cuda:0,cuda:1` puts process k on device
k mod N (`collect.proc_device`). Placement only: seeds, opening slices and
per-game streams are those of K, so the rows are the rows of the same K on one
device up to each device's floating point (CPU stand-in: bit-identical,
`tests/test_simple_rl_collect_devices.py`). It is not pinned and an arm need not
match it, and it is left out of `plan.json`: a resume on another list keeps every
finished process and committed game and runs the rest on the new assignment. Each
process refuses to start unless its model loaded on its assigned device. Every entry must be of `--device`'s type (which still decides
autocast), CUDA entries name their index, none repeats, and K must be at least N
(no listed device may sit idle). A defaulted K is the table's process count per
device (2 GPUs above 16 sims: 6 x 128). Each device is memory-checked for its own
processes (`stats.gpu_memory_check.devices`), and each process records its
assigned `device` and observed `model_device` in `stats.procs`. Spawned processes
make their device current (`torch.cuda.set_device`). The GPU launch gate stays
whole-machine: it refuses if any card is busy.

Resume: `plan.json` records K, the per-process seeds and opening ids, the
checkpoint sha256 and the settings. A killed collect whose plan is unchanged
keeps every process that wrote `done.json` and whose output still verifies:
done.json parses, games.jsonl matches its digest, and every shard is committed
and verifies against its commit record (below). Any other process, including
one whose done.json or shard a machine hang damaged, resumes at game
granularity from its verified shards:

- Each shard flush writes the zarr store (temp dir + rename), then
  `shard_NNNNN.meta.npz`, makes both (and games.jsonl) durable with one
  `syncfs` of their filesystem (every file and directory fsynced where syncfs
  is unavailable), then, last and atomically, `shard_NNNNN.commit.json` (row
  count, number of games.jsonl lines so far and their sha256, and the sha256 of
  the store and of the meta file as written). Without the sync a hang kept the
  fsynced commit record and lost the bytes it committed (2026-12-07: every file
  of a committed shard zero-length). Measured per production shard (2,973
  files, 31 MB): syncfs 0.2-0.3 s; per-file fsync 31 s. Shards hold
  whole games, and a game's line is written before the flush that commits its
  rows, so the committed lines are exactly the games whose rows are all on disk.
- Before anything is appended, the resume repairs the directory on disk: it
  keeps the contiguous prefix of shards whose commit record parses and still
  agrees with the disk (meta row count, games.jsonl digest, and the store and
  meta digests; a record written before the digests existed instead needs its
  store to load with full content validation), deletes every other shard, temporary store, meta or commit file, a
  stale `done.json`, and truncates games.jsonl (atomic rewrite) to the committed
  lines, dropping a torn tail. The repair is idempotent, so a second kill is
  repaired the same way.
- The process then replays only its remaining openings (by dole index, which
  each games.jsonl line records, with the game's moves), in doled order.
- **The move-list record.** Each games.jsonl line carries the game's played
  moves twice: `moves` (action ids, 4672 space) and `uci` (the same moves as
  UCI, replayed from the game's opening line), plus `final_fen` (python-chess
  normal form: an en passant square only when the capture is legal). The writer
  refuses a list that does not reach `final_fen`. `uci` and `final_fen` are
  write-only (no rows change: the shard content digest is the same with and
  without them); `moves` is also read by the resume repair, which checks
  journal entries against committed games.
- **Move journal.** A game that was in flight at the kill is long-selected: it
  is known to have still been running. Re-drawing it after the kill biases the
  collect toward short, decisive games. Per-game streams alone do not prevent
  that, because batched network outputs differ in the last bits and the replay
  diverges (measured 2026-11-21 on 800 CPU games: the in-flight games came back
  37.9 ± 15.0 and 42.5 ± 14.3 plies shorter and 0.17 / 0.13 more decisive, while
  the games dealt after the kill were unchanged). So every process appends
  `procs/<k>/journal.jsonl`: one line per network turn, written to the kernel
  BEFORE the turn's moves are applied (journal lag 0 plies against a kill), with
  each moving game's dole index, board ply, played move, full/fast flag and its
  stream state before and after the ply's draws. It is compacted to the
  uncommitted games at every shard commit. On a resume each in-flight game (and
  each finished but uncommitted one) is replayed with, per journaled ply, its
  stream reset to the journaled state, its full/fast choice and its move forced,
  and the search re-run so the targets are regenerated under the same noise;
  after the last journaled ply its stream is set to the journaled after-state
  and it continues freely. The game is then its journaled prefix plus a
  continuation drawn from the right conditional. Tree reuse, resign counters,
  volatility series and tablebase state are rebuilt by re-running the turns.
  The repair reads only complete journal lines (a torn tail is dropped and the
  journal rewritten atomically before anything is appended), and a journal
  entry that disagrees with a committed game's move is refused.
- **How exact a resume is.** A replay is exact up to the first process-wide
  tree reset and evaluation float noise. Both are history noise, not selection.
  The search tree is shared by every game in a process and is emptied when it
  passes 500,000 nodes (`manager.py`, `node_count() > 500_000`). The reset's
  timing depends on every game in the process. It drops tree reuse for all
  slots at once, and it removes the transposition donors a later search could
  have reused. A resumed process resets at different moments, so its games can
  part from the uninterrupted run's at the next ply a reset touches. The same
  coupling exists in every collect: games in one process are not independent
  draws.
  - Measured 2026-11-21 on CPU, 800 games, K=2, 128 slots. Evaluation was padded
    to a fixed batch, tree reuse was off, and the tree was emptied before every
    search (all harness-only). Under those conditions a resumed collect matched
    the uninterrupted one in every game: 800 of 800 byte-identical. One row of
    118,478 differed, in one child's Q only.
  - Without those harness changes, the in-flight games came back +10.5 ± 4.7
    plies longer (n = 516). The no-forcing mutant gave −62.5 ± 9.4 plies.
- `procs/<k>/resumes.json`, then the manifest's `game_resumes` and each process
  record's `resumes`, list per attempt: the kept and replayed opening ids, the
  replayed dole indices and `replayed_share`, kept games, shards and rows, and
  the discarded files. `stats.json` has `procs_game_resumed` and
  `timing_independent: false`; games/h counts only the games played in this
  attempt.
- **Which process directories are resumed (`collect._proc_state`, the one
  predicate).** Before any process starts, each process directory is one of:
  - *finished*: done.json parses, games.jsonl hashes to its digest, and every
    shard is committed and verifies against its commit record. Kept whole.
  - *ordinary* (killed or drained): no done.json, and every commit record from
    shard 0 up to the highest one present exists and verifies. Resumed in
    place exactly as before this check existed: the kill's uncommitted tail
    (shard files above the last record, games.jsonl lines past it) is deleted
    and its games replay through the journal. One case cannot be told apart
    from that, by design (as on `main`): a killed process whose NEWEST commit
    record is lost looks exactly like a kill between a shard's data and its
    record, so it is ordinary, the repair deletes that shard, and its games
    replay journal-forced where the journal holds them, otherwise from their
    openings.
  - *damaged*: anything else -- a commit record that does not verify (a
    missing, zero-length or changed file under it), a missing record BELOW the
    highest one present, a done.json that does not parse or disagrees with the
    disk, or a done.json that does not hold what the seal reads from a kept
    process. That check runs the seal's own per-record reads
    (`_records_tally`) before any play, so a field the seal cannot use is
    damage now rather than a crash at the seal after play. Its `games` and
    `rows` must also equal what games.jsonl holds (its line count and the sum
    of the lines' `rows`; done.json's digest covers that file). A wrong value
    of the right kind is damage, because the replay plays the same games. The
    directory is moved aside **whole, in one rename**, to
    `gen_NNNN/collect.discarded_<UTC>_p<k>[-N]/`; only then is its reason
    written into it (`aside.json`). Nothing in it is repaired, classified or
    deleted, and the process is played again whole from its openings (it loses
    its verified prefix: damage is rare, and a short proof matters more than
    those GPU minutes). A WARNING names the file before any process starts.
  - A file or directory that exists but cannot be read (permissions, an I/O
    error; `sha256_tree` walks with errors reported) is not damage: the
    collect refuses before any process starts, naming the file and the errno,
    with nothing moved, deleted or replayed.
  - One rule (`_read_damage`) classifies every failure at every read site:
    if the exception or anything in its `__cause__` / `__context__` chain is
    an `OSError` whose errno is not a missing path's (ENOENT, ENOTDIR,
    EISDIR), the collect refuses. Anything else is damage: a missing path, an
    errno-less `OSError`, invalid UTF-8, unparsable JSON, a missing field,
    `EOFError`, a bad zip, any library error. This holds also when a library
    re-raised a read error as its own `ValueError`. No read site keeps a
    narrower `except` of its own.
  - Programming errors are not damage. `NameError` (including
    `UnboundLocalError`), `AttributeError`, `ImportError` and `AssertionError`
    propagate with nothing touched, so a bug never moves a healthy process
    aside to be replayed. Malformed records stay damage because the sites
    check a record's kind before calling a method on it: wrong shapes raise
    `TypeError` / `KeyError` / `ValueError`, never `AttributeError`. The one
    place this is decided by *where* the error arises is a loader parsing a
    shard's bytes (`np.load` of a meta file, the legacy-record
    `open_shard_arrays` validation). Fed malformed bytes, such a loader may
    raise any type (zarr raises `AttributeError` for a `.zarray` that is not
    an object), so at those calls every error except a read error is damage.
  - A refusal says what it leaves behind. Before play: nothing was moved,
    deleted or replayed. At the seal (an unreadable `aside.json` or earlier
    move record, read after every game was played): the processes are
    finished and merged, the generation is not sealed, and the same command,
    rerun once the cause is fixed, keeps them and seals. An unreadable
    `procs/` or collect directory refuses before anything is written.
- Damage a resume cannot replay (an unparsable `plan.json`, or in an ordinary
  process an unparsable `resumes.json` or `drained.json`, or a complete journal
  line that does not parse; also one that parses but lacks what its reader
  takes: a plan that is not an object, or whose `settings` is not an object
  with a valid `draw_rule`; a `resumes.json` that is not a list of objects
  with an integer `kept_games` (the child copies it into done.json, and the
  seal reads it); a `drained.json` without `dealt`; a journal entry without
  its game, ply and move) is refused, naming the file and the command that
  works, before any process starts: the collect stage with `--redo`, run by
  the same interpreter and script after a `cd` to the original working
  directory (so relative paths name the same files; a `run` is turned into
  generation N's collect stage with the run's own flags). The launch
  environment (e.g. `CUDA_VISIBLE_DEVICES`) is not carried: re-apply it. For a
  corrupt journal the message also offers the cheaper remedy: remove the
  journal and that process's in-flight games replay from their openings.
  `--redo` moves the attempt aside, never deleting it, to
  `gen_NNNN/collect.damaged_<UTC>[-N]/`, records that in the new attempt's
  `moved_aside.json` and the sealed manifest's `moved_aside`, and collects the
  generation whole. An earlier record that does not parse, or one whose
  `moved_to` is not a string, is recorded as `earlier_record_unreadable`. An
  unparsable `moved_aside.json` of the current attempt only WARNs before play,
  and the seal keeps the file, because the manifest holds only why it could
  not be read. This is damage, not a refusal, because at the seal every game
  is already played. A refusal would block the seal on every rerun until the
  file was edited by hand, while the record is bookkeeping only: the sweep
  still finds every aside from the directory listing, nothing is deleted, and
  the finished processes are kept. An unreadable record (EACCES/EIO) still
  refuses, with the at-seal wording.
- A kept done.json whose `seed` is not the one the plan gives that process is
  refused like damage a resume cannot replay. Its games may not be the plan's
  sample, the disk cannot say which side is wrong, and a replay would silently
  change the sample. `--redo` moves the attempt aside and collects the
  generation whole. Fields with no evidence on disk are believed:
  `buffer_full_flushes > 0` makes the seal refuse and set `procs/` aside, so
  the rerun plays fresh, while the timing fields (`wall_seconds`,
  `paused_seconds`) and `play_batch_games` are recorded as written.
  The seal's `moved_aside` lists every aside sibling
  (`collect.damaged_*`, `replaced_*`, `discarded_*`, `refused_*`) with its
  reason; one whose record a kill lost is listed as `unrecorded`.
- A resumed collect that kept games is still not digest-identical to an unkilled
  one: shard order follows completion order, and batched network outputs can
  differ in the last bits. Every gate still applies to the merged result, and
  the merge still refuses an opening (or dole index) played twice or dropped.
- `plan.json` includes the code identity (git commit and a digest of every
  source and compiled-extension file of the package): a deploy between a kill
  and its resume refuses instead of mixing versions (redo it with `--redo`,
  which moves the attempt aside; see below).
- Durability: a games.jsonl line is handed to the kernel when its game ends, not
  synced: a resume keeps only lines that a commit record covers. At each flush the
  zarr store, the meta file and games.jsonl are made durable (one syncfs) before
  the commit record is written; the record is fsynced and so is its directory.
  games.jsonl is synced once more before `done.json`, whose digest also covers
  games without a row after the last commit. At the seal
  the merged games.jsonl, shard links, stats.json and starts.txt are made
  durable before the manifest, and the manifest's directory after it. A resume
  verifies every committed shard against its record's digests, so data lost to
  a power loss or kernel crash is replayed, never kept. syncfs only saves that
  rework: correctness does not depend on it. Its cost is about 0.5 s per process
  per generation (digests plus syncfs) in the normal case; it waits on every
  dirty page of the filesystem, so with other jobs writing to the same disk a
  flush can take tens of seconds. The journal is still not fsynced: a hang can
  lose its tail, and the in-flight games then replay from their openings.
  Documented limit: a commit record written before the digests existed (a
  collect interrupted before this code and resumed after it) is checked by a
  full validated load, which cannot see a chunk replaced by a different valid
  blosc frame; such a shard is kept until the seal's statistics read it.

**Games that outlive a generation (`--carry-games`, off by default).** Without it
a collect deals `--games` openings and plays all of them to their end, the last
ones on emptying boards. With it every board stays occupied until each process
has finished its share of the games. The games still being played are saved with
the generation (`carried/<process>.npz`), and the next collect plays them on with
its own net. No game is dropped, and more boards a process cost no longer tail.

- A generation still holds exactly `--games` games: the ones that ENDED in it.
  After the first one it also starts exactly that many. The first one deals
  `--collect-procs` x `--concurrency` openings more and finishes the shorter games
  (768 boards, 3,840 games, simulated: 70.3 plies a game against 73.3, draws
  10.2% against 11.5%). This happens once a chain. Leave that generation out of
  any reading of game length, draws or resignations.
- Each line of `games.jsonl` names where the game `began` and its `nets`
  (`[first ply, generation]`). `stats.json` `carried` counts the games that came
  in, were dealt and were left, their plies (`plies_in`, `plies_left`: the plies
  played in a generation are the finished games' plies − `plies_in` +
  `plies_left`), the rows by the net that searched them, and
  `first_after_empty_start`. A row's policy target comes from one net; the
  game's result labels all its rows.
- The saved games are sealed like the shards (`outputs.carried_games`), and are an
  input of the next collect. So a collect stays a function of sealed files: a
  process killed while it played is moved aside and played again whole, with no
  journal. `<run>/STOP` acts when the generation is finished.
- A split changes nothing by itself: with the same net, calls split at
  generation boundaries give the moves and rows of one long call, bit for bit
  (`tests/test_simple_rl_carry.py`; also run once at 128, 192 and 256 boards).
  This holds under `--repetition-draw in_tree_twofold`. Under `any_twofold` a
  search may reuse the value of an equal position from the last few plies' tree,
  which a split empties: 10 of 8,554 searches differed, and no move.
- Refused: tree reuse, Stockfish opponents, switching it off while games are
  unfinished, and changing between two generations the process count, ply cap,
  draw rule, resign rule, tablebase route (`--syzygy`) or the net's input
  encoding (`input_history_encoding`, `input_extra_features`, `history_rep_fix`,
  `policy_encoding`): a carried game's stored rows were encoded by the previous
  net. `--concurrency` may grow. Under `any_twofold` the collect warns (above).
- A process whose saved games are missing or changed is damaged and played
  again whole.
- A fork of a run must copy `carried/` with the parent's last collect. A
  training arm may `--collect-from` such a collect (its `carried/` is verified
  by digest like the shards).
- Supervised runs (`scripts/vo_checks.py` and later): `CARRY_GAMES` turns it on
  for every line of a run, or for none. The generation audit
  (`scripts/carry_checks.py`) checks the openings dealt, which game each dole
  index plays, the saved games in and out, and `stats.json` `carried`. It
  charges a generation the plies it played. The false-resignation stop leaves
  out the first generation after an empty start (`vn_control.resignation_rows`).
  Calls per ply against a fork without carried games need their own bands
  (`vo_search.CARRY_BANDS`), measured on the GPU; until they are set, the claim
  refuses the run. The claim also refuses a boundary with saved games unless
  the run carries them, and refuses a line that changes the search at such a
  boundary.

**Games from a list of starts (`--start-lines FILE --start-share S`, off by
default).** A share of the games begins at the end of a line from a list instead
of a book line (`simple_rl/start_lines.py`). The collector does not know what the
list holds: positions after a mistake of an earlier generation, or random stored
positions as a control.

- The file is JSON lines, `{"id": "...", "line": "<standard start FEN> | <uci>
  ..."}`, in the book's canonical grammar, so the history planes are real. Other
  keys are allowed. Ids and lines are unique, and no id is a book id. A row that
  cannot start a game (an illegal move, a finished game or a claimable draw, one
  legal move) refuses the collect and is named. A missing file is refused; a file
  without rows leaves every game with the book.
- `{generation}` in the path is the generation, four digits. The settings record
  the path as given, so they are equal in every generation.
- The whole book draw is made as without a list. A permutation of the game
  indices, seeded by the run seed and the generation, names the games that
  change: floor(S × games), or as many as the list has rows left. The i-th index
  gets the i-th row. So neither the finishing order nor the process count moves
  a start, and a smaller share or a shorter list changes a subset of the same
  games. The book cursor moves as without a list: the replaced book lines count
  as used.
- Rows are taken in file order. A generation goes on in a file (same sha256)
  where the newest earlier generation that used it stopped, also after
  generations without a list or with another one. A file that no earlier
  generation used begins at its first row. No row of a file is used twice, so a
  list that has run out gives no more games. The collect prints a warning when it
  got fewer than it wanted. A fork knows only the collects copied with it. An
  unsealed, missing or damaged collect above a sealed one is refused and named,
  because its place in the file is unknown.
- `games.jsonl` says `start_source` (`list` or `book`), `book` 0 for a list game,
  and as always `opening_id` and `start_ply`. The manifest's `start_lines` record
  holds the file's sha256, rows wanted and taken, the cursor, the realised share
  of games and of rows, and for each source its games, rows, results,
  resignations and wrong resignations. `start_lines.jsonl` in the collect keeps
  the rows used, unchanged. The plan holds the sha256: a resume with a changed
  list is refused.
- The moves of the line are not played and give no row. `--max-plies`,
  `--resign-min-ply` and the move temperature count from the end of the line; a
  root-noise decay counts moves from the standard start, so a late start gets less
  noise. The held-out split goes by game id and the outcome weighting by game,
  whatever the source. `stats.json` pools both sources: read resignations and
  game lengths per source from the record. Its `mean_game_plies` includes the
  line; `mean_plies_after_book` is the one to compare.
- Refused: Stockfish opponents, `--carry-games`, a share above 0.5, one option
  without the other, and a union of such collects. A training arm may
  `--collect-from` one.

**Three ways to stop a collect:**

| Stop | How | Unbiased? | Cost |
|---|---|---|---|
| Drain | create `<run>/STOP` | yes, by construction: a game's inclusion is fixed when it is dealt | ≈ 2.5–3 min measured at 3×128 / 64 sims, SL base, mean 112 plies (96 after the book), n = 2 (173 s, 148 s; the second with two of three processes draining); scales with the in-flight games' remaining length; frees the GPU when the processes exit |
| Kill + resume | SIGKILL / crash, then rerun | yes, up to floating-point and tree-history noise (see "How exact a resume is"): committed games kept, in-flight games replayed through the journal | instant; replays the in-flight games' journaled plies |
| PAUSE | create `<run>/PAUSE` or a `--pause-marker` | yes (nothing is re-dealt) | instant, but holds every process's GPU memory (about 23 GB at 3 × 128) |

Drain: while `<run>/STOP` exists a running collect deals no new opening; every
process lets its in-flight games finish, commits them, writes
`procs/<k>/drained.json` (games dealt and finished) instead of `done.json`, and
the collect exits unsealed with exit code 4 (`CollectDrained`). Remove STOP and
rerun to continue at the next dole index; the resume record says
`previous_stop: "drain"` and `dealt_before`. Nothing is in flight after a drain,
so the journal is empty and nothing is forced.

Any other unsealed attempt (changed plan) is refused with the keys that differ and
nothing is moved or deleted; `collect --generation G --redo` moves it aside to
`gen_NNNN/collect.replaced_<UTC>[-N]/`, records the move (`moved_aside`, as
above) and collects the generation whole. `--redo` of a SEALED collect does the
same: its `manifest.json` is renamed `manifest.unsealed.json` (not deleted) and
the whole collect, manifest included, is moved aside (until it is, renaming
`manifest.unsealed.json` back restores the sealed collect). A collect refused at
the seal for buffer-full flushes renames its `procs/` aside whole to
`collect.refused_<UTC>/`. Every one of these moves is a single rename of a
whole directory, never a delete. **Disk:** each keeps one full copy of what it
moved (at production shape about 6 × 31 MB of shards plus games.jsonl per
attempt). Nothing reclaims it, by design: deleting it is the owner's call.

Process hygiene: children are spawned (never forked). Each child arms a
parent-death signal against the driver, so a SIGKILL or SIGTERM of the driver
kills it; the Stockfish engines a child starts carry the same guard against the
child (`stockfish.uci._child_reap_guard`). A failing child, an exception or
Ctrl-C in the driver stops the other children (SIGTERM, then SIGKILL after 10 s).
Pause: `<run>/PAUSE` or any `--pause-marker` pauses a RUNNING collect
cooperatively. Every process checks it before loading its model and once per
`play_batch` step (one network turn of every in-flight game). While a marker exists
the process schedules no search, forward or Stockfish work, keeps every in-flight
game in memory (its VRAM stays allocated) and writes `procs/<k>/PAUSED`; it
continues exactly where it stopped when the marker is removed, so a paused collect
makes the same rows (same `--content-digest`) as an unpaused one. Nothing on that
path has a wall-clock deadline: the engine read timeout applies only inside a
search, and searches already submitted finish on the pool's threads. Each
process records its `pause_intervals`; `stats.json` has `paused_seconds`,
`active_seconds`, games/h over the active time, and `timing_independent: false`
for a paused (or resumed) collect. `wall_seconds`, `paused_seconds` and `active_seconds`
are the orchestrator's clock for this attempt. An attempt in which no process ran (a
merge-only reseal) times only the merge, so those fields and the rates are null.
Always written, kept processes included: `slowest_process_wall_seconds`, the largest
per-process wall of each process's FINAL attempt (pauses included), and
`slowest_process_active_seconds`, that process's wall minus its pauses. Neither counts
the earlier attempts of a game-resumed process (a killed attempt leaves no clock), so
after such a resume they are not the collect's whole play time. `STOP` is not a pause: the driver honours it at
the next stage boundary, and the driver still refuses to START a stage while a
pause marker exists.

GPU memory: at the start the collect refuses, and never silently steps K down,
when K × 1.10 × the charge per process exceeds the usable memory, min(free, 83% of
the card). The charge is fitted on chunked collects (PR #1511), at 3 × 128 games and
64 sims. Per process it is (peak − idle) / 3, taking the largest arm at each forward
size. Forward rows are min(leaf buffer, `--eval-chunk-rows`).

| forward rows | knob off | full width, topk 16 | full width, topk 32 | charged (before × 1.10) |
|---|---|---|---|---|
| 512 | 2,622 MiB | 2,560 | 2,684 (2,638 at `4943adea2`) | 2,684 |
| 1,024 | 3,867 | — | 4,291 | 4,291 |
| 2,048 | 6,474 | — | 5,838 | 6,474 |

- **Sources:** the N = 512 points are from head `1e3a537f6` (operator bank
  `chunk_meas_20261122`), the others from `4943adea2` (`chunk_meas2_20261122`).
- **Fit quality:** predicted / measured is 1.10–1.23 at every point and never below 1.
- **Between and beyond the points:** the charge is linear between the measured
  forward sizes. Above 2,048 rows it runs through the unchunked eager points, 4,096
  rows at 9,061 MiB and 16,384 rows at 28,515. Those are model-level only:
  `--eval-chunk-rows` above 2,048 is refused.
- **Leaf buffer:** above the largest measured one (8,192 rows), 0.02 MiB a row is
  added, about one dense fp32 policy row.
- **Other sims or games per process:** the charge is scaled by the unchunked line
  (48 MiB per sim + 35.52 MiB per board, fitted on the 2026-11-20 peaks, within
  −8% / +9% of each) relative to its value at 64 × 128. Below that point the line
  itself is a floor, so the 16-sim shapes keep their measured charge: 8 × 64 fits
  and 8 × 96 is refused.
- **`extrapolated`:** any shape outside the measured one (another K, sims, games per
  process, a forward size between the points, a larger leaf buffer, or a (topk, full
  width) arm other than topk 16 off, topk 16 full width and topk 32 full width) is
  marked `extrapolated` in `gpu_memory_check`, with `extrapolated_because` listing why,
  and in the log line. 4 × 128 and 3 × 192 are not measured yet. The record also
  carries every term of the charge: `knot_mib`, `line_mib`, `line_ratio`,
  `line_floor_applied`, `forward_rows`, `leaf_rows`, `reserved_row_mib`,
  `per_proc_mib` and `safety`.
- **Known limitation: the floor makes the charge non-monotone in sims.** Just below
  64 × 128 the line floor takes over: 3 × 128 at 63 sims is charged about 24.4 GiB
  against 8.65 at 64, and 6 × 64 at 64 sims is refused. That is the safe direction.
  Two GPU points would replace the floor: 3 × 128 at 32 sims, N = 512, and 6 × 64 at
  64 sims.
- **The scratch line's players with the compiled forward have a charge of their own** (`collect.compiled_players`): 1,064 MiB a
  player × 1.5, where the fit above charges 3,293 × 1.10. It rests on five whole collects of 6 × 128 games at 100 / 16
  searches (2026-12-24): the whole card's `memory.used`, read every 2.1 s by nvidia-smi, peaked at 9,809 MiB, 3,425 of it
  without players. It holds only for `lean16_compiled`, that net (`s256x8`: shape and 16,001,237 parameters), 512-row chunks, topk
  16, heads only, at most 128 games a process, 100 searches and 8 processes. One step outside any of these has the charge
  above. What the card holds at that moment comes off its usable part (`used_gib`), so somebody else's job counts beside
  the players. **Eight players are measured too** (2026-12-25): 1,024 MiB a player, so the charge covers them, though
  the code still marks such a collect as extrapolated. No line plays with more than six all the same, because the
  [clock of eight](experiments/2026-12-24-player-count.md#verdict) showed no gain.
- When no process count fits, the refusal says to lower `--concurrency`.
- **The usable limit is measured:** 8 × 96 at 16 sims peaked at 31.0 GB of 32 and ran
  22% slower than 6 × 96 at 25.9 GB, which ran at full speed.

With K > 1 the free memory is read with nvidia-smi, so the driver does not open a
495 MiB CUDA context. It does this only when the card can be named unambiguously:
the `CUDA_VISIBLE_DEVICES` entry is a `GPU-` UUID, or the host has a single card,
or `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set. Otherwise (MIG slices, or several cards
in torch's default fastest-first order) it falls back to torch. The stats record
`gpu_memory_check.source` says which instrument read the memory.

Measured on 2026-11-20 on the RTX 5090, GPU otherwise idle (compute-process list
recorded every 2 s): SL base, 64 sims, cap auto, 0 buffer-full flushes in every
run. Each multi-process row is K independent collects with distinct seeds, run
side by side, which is what `--collect-procs` launches.

| setup | games/h | forwarded positions/s | GPU util mean | peak VRAM |
|---|---|---|---|---|
| 1 × 128 games | 2,881 | 5,282 | 46% | 8.7 GB |
| 1 × 256 | 3,372 | 6,151 | 54% | 12.2 GB |
| 1 × 512 | 3,355 | 6,047 | 53% | 29.9 GB |
| 1 × 256, graph row cap 2,048 | 2,675 | 4,880 | 43% | 13.9 GB |
| 2 × 128 | 4,546 | 8,435 | 78% | 16.2 GB |
| 2 × 256 | 4,553 | 8,412 | 78% | 22.6 GB |
| 3 × 128 | 5,021 | 9,262 | 87% | 21.9 GB |

Fewer simulations per move (same seed and openings; ceiling = the ~11k rows/s
plain-forward ceiling at batch ≥ 512):

| sims | setup | forwarded rows/s | share of ceiling | GPU util | training rows/h | peak VRAM |
|---|---|---|---|---|---|---|
| 16 | 1 × 256 | 3,146 | 0.29 | 29% | 619k | 9.1 GB |
| 16 | 3 × 128 | 7,113 | 0.65 | 64% | 1.39M | 14.8 GB |
| 16 | 4 × 128 | 8,489 | 0.77 | 78% | 1.66M | 18.7 GB |
| 16 | 8 × 64 | 9,689 | 0.88 | 90% | 1.85M | 22.9 GB |
| 16 | 6 × 96 | 9,754 | 0.89 | 90% | 1.86M | 25.9 GB |
| 16 | 8 × 96 | 7,599 | 0.69 | 81% | 1.44M | 31.0 GB (past the usable limit) |
| 32 | 1 × 256 | 4,510 | 0.41 | 39% | 452k | 12.1 GB |
| 32 | 3 × 128 | 8,679 | 0.79 | 81% | 879k | 19.7 GB |
| 64 | 1 × 256 | 6,506 | 0.59 | 58% | 337k | 12.1 GB |
| 64 | 3 × 128 | 9,487 | 0.86 | 90% | 491k | 22.1 GB |

Training rows per GPU-hour: 1.86M at 16 sims, 0.88M at 32 (3 × 128), 0.49M at 64,
so 16 sims buys 3.8× the rows of 64 once 6–8 processes fill the GPU (2.8× at
3 × 128). The Stockfish label pool (one worker, 1 node, strict TB) sustains about
1,870 labels/s per process, against about 90 rows/s per process at 6 × 96: it is not
the ceiling.

At 3 × 128, py-spy of one process puts 51% of its main thread in waiting on the
GPU and 13% in launching forwards; tablebase probing (8%), the C search (6%),
Stockfish labels (6%) and encoding (3%) are each small. The GPU is the
bottleneck there, so moving any one CPU cost into C buys single-digit percent at
most.

### One evaluator for every collect process (`--collect-evaluator shared`)

Default off (`per-process`: every collect process loads the model and runs its
own evaluator, as above). With `shared` the collect processes search on the CPU
only, with CUDA hidden (`CUDA_VISIBLE_DEVICES` empty; a worker that initialized
CUDA or holds a GPU device open fails before it writes `done.json`). One owner
process holds the model on `--device` and serves every process's requests
through its own shared-memory slot and pipe (`simple_rl/shared_evaluator.py`).
The device then has one CUDA context and one set of evaluator buffers instead of
K. The VRAM check charges the owner alone.

**Without coalescing** (`--collect-coalesce-rows 0`, the default), the owner
forwards each request alone with its own rows and chunk spans. These are the
forwards the per-process evaluator would run, and the client mirrors that
evaluator's capabilities, so the search takes the same code paths.
`collect_evaluator` is execution-only for `--collect-from` arms. CPU tests
compare every stored row, game, journal and manifest hash for `per-process`,
`shared` and coalesced collects, through a worker kill and a resume. On CUDA,
equal output is expected (the same graphs on the same rows) but not yet
measured; if the GPU qualification finds a difference, the key leaves the
execution-only list.

**Coalescing** (`--collect-coalesce-rows N|auto`): the owner packs the queued
requests of every process, in arrival (FIFO) order, into forward batches of at
most N rows. It may split a request across batches, and a process gets its
reply once its last row is back. A batch goes when every connected process has
a request queued, when the rows reach N, or when the oldest request has waited
`--collect-coalesce-wait-ms` (default 1 ms) since its submission. No process is
ever more than K - 1 requests behind. `auto` is the largest multiple of the
forward chunk within the evaluator's capacity. On CUDA a batch forwards whole
chunks and rounds the tail up to a shape bucket, so a bounded set of graphs
serves every batch size. Rows that share a bf16 forward can change their
outputs, so coalescing is pinned and is not execution-only. Which rows share a
batch depends on when the requests arrive, so on CUDA a coalesced collect need
not repeat from its seed. It needs `--collect-procs` 2 or more: one process has
one request outstanding, so there is nothing to merge. All three keys are
recorded and planned only when they are not at their defaults.

**Transport.** On CUDA the owner page-locks every slot once
(`cudaHostRegister`). It then copies each forward chunk by DMA from the slots
into the captured graph's input, and the outputs by DMA straight back into the
slots, with one synchronize per batch (`direct`). `host` gathers into the
evaluator's pinned input and scatters from its output instead.
`CAE_COLLECT_OWNER_TRANSPORT` picks one: `auto` (the default) takes `direct`,
and falls back to `host` when registration fails or a chunk would not fit a
captured graph, with a printed warning and the reason in `stats.json
shared_owner.transport_reason`; `direct` fails the collect where it cannot run
(always on the CPU); `host` forces it for an A/B. Any other value is refused,
on the CPU too. The per-request work
(one pipe message each way, a few header reads) stays in Python: at
production request rates (hundreds a second) it is microseconds per request,
and the per-row copies were the owner's cost in the earlier prototype (#1840).

**Failure.** An owner that dies closes every pipe. A waiting process reads EOF
and a paused one sees it at its pause check. Both exit with code 70
(`SharedEvaluatorOwnerDied`), and the collect fails resumably, keeping the
finished processes. A process that waits `CAE_COLLECT_OWNER_TIMEOUT_S` (default
1800 s) for one reply fails the same way, and the message says that the owner
was still running. A failed process stops the attempt
as in the per-process collect. SIGTERM stops the owner and every process and
unlinks the segments. The owner never answers a request it did not forward: an
error in a forward ends the owner. PAUSE holds the processes at their step
boundaries, and STOP drains them.

**Leaf cache.** The cross-ply leaf cache stays in each search process (a hit
needs no request). It binds to the owner's network: the owner's
`network_identity` digest with the checkpoint's sha256, sent once in its
hello. The owner never changes weights, and it re-reads its identity every
4096 batches and at the end. If it changed, the owner writes
`procs/network_changed.json` and exits with code 71, and the attempt's whole
process output, finished processes included, is moved aside
(`<collect>.refused_<UTC>`, never deleted): the next attempt plays the
generation again. If the driver is killed before it can move the output, the
next attempt does it. Each collect starts new processes, so a new net starts
with empty caches. The client's counters are volatile for the cache token.

**Records.** `stats.json shared_owner` records the transport, batches,
requests, rows, forward rows and chunks, `gpu_syncs`, multi-process batches,
split requests, owner CPU seconds, spans (copy in/out, forward, sync, notify,
waits), queue and service latency p50/p95/p99, a batch-size histogram, steady
(every process connected) vs drain counters, and per-process counts. `rows`
includes the search's padding; `live_rows` is null unless the search passed its
own counts, which it does only for a forward-size trace (`CAE_BATCH_TRACE`).
The evaluator fields (`cuda_graph_stats`, `eval_max_batch_realised`, ...) are the
owner's. After a resume, both describe the last attempt's owner only (null when
that attempt only merged). Each process's `done.json` adds `search_device: cpu`
and its request counts.

**Not yet.** Stockfish-opponent blocks (`--sf-opponent-one-in`) and more than
one `--collect-devices` entry are refused with `shared`. CUDA identity, the
coalesced bf16 drift and the throughput are for the GPU qualification,
`scripts/bench_collect_owner.py`:

- `collect` runs full collects per mode, counterbalanced, with peak VRAM and the
  two `per-process` repeats compared with each other as the null control. It
  exits non-zero when `shared` is not identical, the transport is not `direct`,
  or a batch shape did not get a graph (`eager_over_max_graphs`).
- `drift` searches one collect's positions again under each mode and compares the
  policy targets and chosen moves.
- `kill-resume` kills the owner during a collect and resumes it.
- `verdict` applies the pre-registered rule to the three.
- `transport` measures the owner loop on the CPU with a stub evaluator.

## Search outputs in finite collection

`--search-heads-only` opts the finite collector into the existing two-output
forward before evaluator construction. Search still reads `policy_own` and
`wdl`. The training forward and separate evaluation stage are unchanged.
The same flag on `bt4_node_odds_match.py` applies to our side of that match.
A volatility search needs an additional output and refuses this combination.

The default keeps the full forward and adds no settings or report keys.
A collect opt-in is pinned in the run settings, process plan and manifest.
Older records imply full heads. Check `search_heads_only_realised` in each
process and the combined stats, or in `ours` in the match settings.
An interrupted collect cannot mix modes. For a GPU comparison check content
digests and games at identical seeds, shapes and search settings first.
CPU parity alone cannot establish CUDA graph parity or throughput.

## Compiled forward (`--forward-form lean16_compiled`)

Off by default (`module`: the loaded net under bf16 autocast). `lean16_compiled` runs the same net rewritten in
fp16 (`model/fast_forward.py`) and compiled by torch, with one program for each of seven batch sizes (64, 96, 128,
170, 256, 340, 512). Measured in [run FC](experiments/2026-12-24-compiled-forward.md): 1.32 times the rows at the
long line's load, a start about 14 s later, answers closer to the exact network than the default's. By the
clock whole generations came 1.26 times as often a day [1.12, 1.41], less beside other work on the processor
([run FK](experiments/2026-12-24-compiled-forward-clock.md#verdict)).

**It is another rounding, so the games differ.** The setting is pinned in the run settings, the plan and the manifest.
It needs `--search-heads-only`, `--collect-evaluator per-process`, forwards of at most 512 rows, and the net design of
`model/fast_forward.py`. Anything else is refused.

**A fault in compiling ends the collect.** There is no way back to the uncompiled forward:

- Before its first game, every process runs all sizes through the evaluator that the search uses. It compares up to
  512 opening positions with the exact network (fp32). Allowed are 0.010 in the moves' probabilities and 0.006 in
  W − L, as means, and only finite numbers. This also stops a later net that does not fit fp16.
- It counts torch's programs then and again after its last game: one for each size, and no break in a graph.
- The setting is compared with the net that the evaluator held, in the process, on a resume and at the seal.

`stats.json` has `forward_form_realised`. Each process's record has `compiled_forward`: the sizes, the programs, how
many of them were found on disk, and the distances from the exact network.

**What it answered in play** is looked up afterwards, by either form: `scripts/sealed_answers.py` draws searched positions and
leaves from a sealed generation of a long line, builds their boards again and computes them with the exact network on the
CPU. It says nothing when they agree. How it runs beside a line, and where its limits come from:
[LM's amendment](experiments/2026-12-24-rl-long-line-compiled-forward.md#amendment-2026-12-24-the-speed-is-read-in-quiet-hours-and-the-answers-are-looked-up-after-play).

**The programs on disk** are in `<run-dir>/forward-cache`. A new generation's net finds them, because they depend on
the code and not on the weights. One process fills the folder before any game is played (about a minute, once), and
`filled.json` is written last. The driver empties the folder and has it filled again when that file is missing, when
torch, CUDA, Python or the network's code is another one, when a file of torch's or triton's is gone or is not the one
that `filled.json` lists, or when the folder is over 2 GiB. The folder can be deleted at any time between two collects.

The filling comes before the collect's clock. `stats.json` of that generation names it in `forward_fill` (reason,
seconds, pause), and `wall_seconds` and `paused_seconds` do not contain it. A pause holds it as well; the
acknowledgement is then `forward-cache/PAUSED`.

## Forward chunking (`--eval-chunk-rows`)

Peak GPU memory follows the rows of the largest network forward, about
1.25 MiB per forwarded row per process at 64 sims (from the knob-off 2,048-row and
full-width 4,096-row peaks, 20.6 vs 28.3 GB at 3 × 128). It does not follow the leaf
buffer. The full-width root's round 0 hands every unvisited root child of every
cold game to one call, about 4,500–5,300 rows at the synchronised start. With the
buffer of a wider topk (8,192 rows at topk 32, 5,376 at topk 21) that went through
as one eager forward per process, and both 3 × 128 shapes went over the card within
30 s (operator diagnostics `mem_wide_20261122`, `mem_wide2_20261122`).

The collect evaluator therefore never runs a forward above `--eval-chunk-rows` rows
(default 512, the CUDA-graph row cap, so every chunk replays a captured graph). A
larger call runs as consecutive forwards of at most that many rows on the same
stream, written into one output in row order, with one completion event. The search
is unchanged: it hands the same leaves, and the leaf buffer, flushes and the 2-group
pipeline are not touched. Results are equal up to batch-size effects of the kernels
(CPU fp32: max |Δ| 4.8e-7 policy logit, 1.8e-8 WDL on a 43-row batch chunked at 8).
`eval_chunk_rows_realised` (the evaluator's forward bound: no forward ran more
rows) and the `chunked_forwards` / `forward_chunks` counters in `cuda_graph_stats` are
read off the evaluator the search used. Every entry chunks, sync and async, on CUDA
and on the CPU.

`--eval-chunk-rows` accepts 1 to 2,048, and is temporary, for the N comparison.
Chunks above 512 rows (the graph cap) are eager forwards, not graph replays: they
count in `cuda_graph_stats` `eager_over_max_rows`, which is 0 only at N ≤ 512. The
GPU memory check is fitted on chunked collects at N = 512, 1,024 and 2,048 (see
"GPU memory" under Collect processes). Above 2,048 rows it has only unchunked points
(a 4,096-row forward measured 9,061 MiB per process, and a 5,300-row forward went over
the card), so a larger value is refused at start, not charged.
`DirectGPUEvaluator(forward_chunk_rows=...)` defaults to the evaluator's own graph
cap when graphs are on, and to no bound otherwise, so the eager, compiled-bucket
(UCI) and compact-legal evaluators are unchanged.

## Evaluator batch cap

`--eval-max-batch` controls the search, not memory. Each network turn hands one
compiled Gumbel call every active game, together with the persistent tree. The
call caps its leaf buffer at the evaluator's max batch. Before ABI 11 (the
[buffer-full fix](experiments/2026-11-20-gumbel-buffer-full-fallback.md)), a leaf
that found the buffer full was not evaluated: the C tree backed it up as a
pseudo-terminal carrying the root's Q. Since ABI 11 the batch is flushed and
resumed, and a collect whose searches flushed is refused unsealed. The rest of
this section describes the defect that rows from older builds carry.

`tree_backprop` reads a leaf value from the leaf's side to move, while the root's
Q is from the root's side to move. So a starved leaf at any ODD depth (a root
child, a great-grandchild, ...) is backed up with the wrong sign: for a losing
root those leaves look as good as the root is bad. A starved leaf at an even depth
gets the right sign, but its value is still the root's, not its own: fabricated.
One rep of a halving round requests up to concurrency × topk leaves, and the
accumulate guard keeps later reps inside the buffer, so a cap binds exactly when
it is below concurrency × topk. The old default was a fixed 512: above 32 games at
topk 16 it binds.

The 2026-11-20 diagnostic measured the cost. It used 64 sims, UHO openings and
128 identical games, and compared cap 512 against 4096:

| Setting | Cap 512 | Cap 4096 |
|---|---|---|
| Reply side: Spearman(child Q, prior) | about 0 | +0.60 (book-end mover +0.58) |
| Book-end mover wins / losses / draws | 95 / 13 / 20 | 45 / 24 / 59 |
| Mean target entropy | 0.80 | 0.69 |

At cap 4096 the mean target entropy (0.69) matches the calibration bank's
stored F12 targets. In the smoke's 256-game generation at concurrency 128, the
reply side's stored targets disagreed with a cold re-search of the same
positions: KL 2.4, top-1 agreement 0.53. The book-end mover's disagreed far less
(KL 0.4, top-1 agreement 0.84). Training one phase on those rows moved the probe
by |ΔQ| 0.30, against 0.02 on F12's rows (Training details).

The cap now defaults to the search's own leaf-buffer size,
`leaf_buffer_rows(concurrency, topk)`: 2048 at 64 games and 4096 at 128. A
smaller explicit value is refused before anything is pinned (`validate_settings`,
called by the loop's pre-pin validation). The refusal is conservative: it compares
against the 2× buffer, so an explicit 512 is refused at 17–32 games at topk 16
although the concurrency × topk request would not bind there. The realised cap is
read off the evaluator into `stats.json` (`eval_max_batch_realised`, with
`leaf_rows_required`).

Rows already collected at a binding cap are not trained on silently. Train
refuses (before pinning, and again when the phase starts) any generation in its
window whose sealed collect ran on CUDA with a cap below concurrency × topk. This
is the precise could-bind bound, not the conservative one. The cap is read from
`stats.json` when recorded, else from the pinned setting, else the legacy fixed
512 that old manifests do not record. The check covers the whole lineage, not
only the phase's window: a model descends from every earlier generation's rows,
so a capped collect in any generation 1..g taints phase g and is refused the same
way, read from the collect manifests (older metrics carry no taint field).
`--allow-capped-collect-rows` (pinned) overrides the refusal. The phase then
records `trained_on_capped_rows: true`, the window's capped generations
(`capped_collect_rows`) and the lineage's (`capped_lineage_collects`) in
`metrics.json`, the train manifest and `presentation_ledger.json`. An
`--init-checkpoint` taken from another run carries no taint record: the check
sees only this run's collects. The arena already checks the same bound and warns
(`scripts/arena_standard.py`, `arena_uncapped_leaf_rows`).

## Train snapshots

`--snapshot-updates N[,N...]` (exact-once schedule only) writes
`gen_NNNN/train/snapshots/step_<N>/` after the phase's N-th optimizer update:

- `model.pt`: weights and `arch` only (no optimizer), loadable by every checkpoint
  loader, so `scripts/arena_standard.py --candidate .../step_<N>/model.pt` plays it;
- `metrics.json`: the measurements the phase makes at its end, taken on the
  snapshot's weights: held-out policy CE / entropy / value NLL (`heldout`), probe
  `mean_abs_dq`, `policy_kl_prev_to_new` and `top1_agree_prev` against the
  phase's init model (`probe_vs_previous`), the realised lr per param group, rows
  presented so far and the rows-weighted losses so far;
- `snapshot.json`, written last: the snapshot is complete only with it.

The train manifest records every snapshot file with its SHA-256
(`outputs.snapshot_<N>_model`, `outputs.snapshot_<N>_metrics`) and
`summary.snapshots`. The counts must be strictly increasing and at most the
phase's planned updates. Both are refused before `run_config.json` is pinned; the
planned-updates bound is checked there once the phase's collects are sealed (a
standalone `train`, or a resume), and otherwise by `train` before its first
update, since a fresh `run` cannot know the row count before it collects.

Snapshots do not change training. The phase runs as one `train_steps` call per
snapshot interval on the same sampler, the measurements run under `fork_rng`, and
on CPU the final weights and `presented.npz` are bit-identical with and without
snapshots (tested).

A killed phase resumes from its newest complete snapshot: the snapshot also keeps
`resume_trainer.pt` (`Trainer.save`) and `resume_state.pt` (sampler cursor, served
rows, RNG streams, KL-anchor counters, the chunk metrics so far), restored by
`Trainer.load(exact_resume=True)`. Earlier snapshots are not rewritten, later ones
are written, and the result equals the uninterrupted phase (tested on CPU). Only
the newest snapshot keeps the resume files, and sealing the stage deletes them. A
snapshot resumes only an attempt with the same resume key, which covers the
settings, input hashes and the batch plan. This includes the active KL and
policy-prior reference checkpoints, any `params.json` the loader reads for them,
and the supervised shards in load order.
Replacing any of them at the same path invalidates the snapshot. An interrupted
phase that used these inputs before their hashes were included must also restart
from its first update. Phases without these inputs keep their existing keys.
The trainer rechecks these inputs before sealing a snapshotted phase.

New snapshots record the SHA-256 of both temporary files in `snapshot.json`
(`resume_format` and `resume_sha256`). A checksum of the record itself
(`record_sha256`) binds the attempt key and update to those hashes. A changed
file or incomplete receipt stops recovery before loading the pair or clearing
stale snapshots. Preserve the snapshot directory for inspection. Move it aside
to restart the phase. Older snapshots without these fields keep their original
loading and validation rules. These checks detect changes after saving. They
cannot diagnose incorrect state emitted by a writer or authenticate a replacement
record and files.

A supervisor that never resumes a partial phase (it moves a killed job aside)
gains nothing from the resume files: `train_generation(resume_files=False)`
writes neither (about 0.8 s a generation on the GPU, 181 MB + ~130 MB written,
hashed and deleted at the seal), and that snapshot's `snapshot.json` then has no
`resume_format` / `resume_sha256`. The weights, metrics, manifests and training
are unchanged, and a rerun of such a phase starts from its first update. It is not
a `TrainSettings` field. The supervised generation job takes it from
`--skip-resume-files`, which its supervisor passes only for a run whose start
record holds `skip_resume_files` (`vo_checks.SKIP_RESUME_FILES`, off by default,
set in a commit before a run's claim) and which the job checks against that
record. The generation check (`tied_phase_checks.Phase.train_check`) then checks
the sealed step-125 record by the start record: with both resume fields unless the
run holds the switch, without them only when it does, and with no resume file left
either way (`learn.check_sealed_snapshot_record`).

If a kill interrupts pruning after the train manifest was sealed, `train --redo`
moves the sealed stage with its leftover resume files to `superseded/` and
starts fresh. A missing file from the active pair of an unfinished phase still
stops recovery. An earlier step whose pruning was interrupted can be skipped
once a newer snapshot is complete.

## Training arms on one collection

Several training arms can train on ONE collection. Each arm is its own run dir
(its own `run_config.json`, so it pins its own train settings) started with
`--collect-from <source run dir>`. Instead of playing games, each of the arm's
collect stages seals a manifest that references the source run's sealed collect
of the same generation (`simple_rl/reference.py`). Every reader of rows and games
(training, the probe, the presentation ledger, the next collect's duplicate
statistics) resolves the reference with `common.resolve_collect_dir`. The arm
holds no copy of the rows.

```bash
python scripts/simple_rl_loop.py collect --run-dir SRC ... --generation 1     # the collection
for w in 1.0 0.0; do                                                            # the arms
  python scripts/simple_rl_loop.py run --run-dir ARM_w$w --init-checkpoint SRC/gen_0000/model.pt \
      --collect-from SRC --generations 1 --w-wdl $w <SRC's collect flags> <arm's train flags>
done
```

The reference is created only when all of these hold:

- the source collect is sealed and is not itself a reference;
- every output SHA-256 the source's manifest sealed still matches;
- the source's generation-0 model is the arm's;
- the source collect was played by the arm's own generation g-1 model (so
  in practice arms share generation 1, which the shared gen-0 model played);
- it used the arm's TRAIN openings;
- the arm's collect flags equal the source's. A different value would be pinned
  without affecting the rows. Execution-only fields are exempt: device,
  eval_max_batch, dup_sketch_budget and exact_repeat_vs_previous.
  `--seed` is NOT exempt: it also draws the train phase's batch plan, so an arm
  must use the source's seed (refused before pinning otherwise).

Before pinning, the driver checks the source stage and the recorded outputs for
`shards/`, `games.jsonl` and `starts.txt`. When a redo would unseal existing work,
it also verifies the source data and checkpoints before rewinding the arm.
The reference manifest records the following SHA-256 digests as `source_*` inputs.

- the source manifest;
- every shard file (`.zarr` and `.meta.npz`);
- `games.jsonl` and `starts.txt`;
- the source's gen-0 model.

The driver reads each shard file once per verification to compute both the
whole collection digest and individual shard digests. A referenced store cannot
contain directory symlinks, which the collection digest would skip.
`lineage.verify_stage` checks both sets of digests whenever the arm reuses
the stage, and `train` re-verifies a referenced collect before loading it. A
source that is redone, unsealed or edited later therefore refuses the arm's next
stage. The arm can then re-reference with `collect --redo --redo-downstream`,
which re-checks the source against its own seal. The source's config and stats
are copied into the reference, so the capped-collect taint rules apply through it
unchanged. An arm never writes, moves or unseals the source: `--redo` and
`--redo-downstream` act only on the arm's own one-file reference directory.

**Freeze the source run dir once arms reference it.** The source cannot know its
arms exist, so nothing stops a `collect --redo` (or any edit) in the source after
arms reference it. The arms then refuse loudly at their next stage, because the
re-hashed `source_*` inputs no longer match, and must re-reference the new
collect, which means retraining.

Given the same `--seed`, arms see the same holdout split (a hash of the game id),
the same probe set (the first trained generation's held-out rows) and the same
batch plan (seeded by `--seed` and the generation). A test asserts that two arms
differing only in `--w-wdl` are served byte-identical batches in the same order
and write byte-identical `presented.npz`.

## Off-policy replay bring-up (`replay`)

`--collect-from`, `union` and `retarget` refuse rows the arm's own previous
generation did not play. `replay` is the one command that trains on such rows: it
trains a net on an ORDERED list of another run's sealed collects, on the loop's own
train schedule, in one process (`simple_rl/replay.py`, driver `cmd_replay`). The
net starts from random weights (`--model-config`, a NEW net of any shape) or from a
self-describing checkpoint (`--init-checkpoint`, its own arch); exactly one of the
two is given. With `--init-checkpoint`, `--init-optimizer-state checkpoint` also
starts window 1 from the checkpoint's optimizer state (checked as the loop's
generation 1 checks it), which is how several arms train from ONE checkpoint on ONE
saved replay. The sealed start must be a byte copy of the given checkpoint.

```bash
ls -d SRC/gen_00{48..67}/collect > sources.txt          # one sealed collect per line, in training order
python scripts/simple_rl_loop.py replay --out-dir OUT --sources-file sources.txt \
    --model-config s384x10.json --seed S --device cuda <the source arm's train flags>
python scripts/simple_rl_loop.py run --run-dir NEXT --init-checkpoint OUT/model.pt \
    --init-optimizer-state checkpoint ...                 # continue in the normal loop
```

- Window k is generation k of an internal run dir `OUT/run`: source k is sealed
  there as a reference collect, and the loop's own `do_train` trains phase k over
  `phase_generations(k)` (with `--presentations 2`: sources k-1 and k, each
  trainable row once per phase, so twice in its life; the last source once). Each
  window restores the previous window's RAW `model.pt` and optimizer state; with
  `--weight-average tail` the average restarts each window and is what plays.
  Batch plans and mirror draws are reseeded per window from `--seed`, as the loop
  reseeds per generation. A test holds the replay byte-identical to the loop's
  train stages over the same rows.
- Refused before anything is written: an unsealed source, one whose outputs no
  longer match their recorded SHA-256 or whose shards hold another row count than
  recorded, a reference or union source, rows encoded for another input/policy
  layout, a source split with another `--holdout-frac` (its held-out games stay
  held out), any game that would be presented more than twice or that two sources
  hold, `--sample-with-replacement`, `--w-sibling`, `--optimizer-state fresh`,
  `--init-optimizer-state checkpoint` without `--init-checkpoint`, and every flag
  the train settings do not carry. No resume: an existing non-empty `--out-dir` is refused.
- After planning, replay rechecks the source manifest, holdout fraction, shards
  and recorded game and opening files before sealing each reference. If a source
  changed, replay stops before training. A failed attempt can leave an incomplete
  output directory. Use a new `--out-dir` for the retry.
- `OUT/run` carries `OFF_POLICY_REPLAY.json`: every normal-loop stage refuses that
  run dir, and its reference collects are refused as `--collect-from` / `union` /
  `retarget` sources. The loop continues only through `--init-checkpoint OUT/model.pt
  --init-optimizer-state checkpoint` (raw weights + optimizer moments), including at
  an older pin such as arm VA's `5bc99931f`. Two hand-off facts:
  - the continued run does NOT adopt the trainer step or the scheduler, so a
    non-zero `--warmup-steps` warms up a second time from `--warmup-start`: pass
    `--warmup-steps 0` to the continued run (it is pinned at its first launch);
  - the continued run's first collect plays the init checkpoint, i.e. the RAW final
    weights, not the average (`OUT/model_avg.pt`, weights only, is for arenas); from
    its generation-1 train on, `--weight-average` makes the average play again.
- No resume: a crash loses the whole replay (the out dir is then refused; start a
  new one). Disk per net: every window keeps `model.pt` with optimizer state,
  `model_avg.pt` and any snapshot, about 0.3 GB per window at `s256x8` (about 6 GB
  for 20 windows) and roughly 2.5-3x that at `s384x10`.
- `OUT/replay_manifest.json` (written last) records every train flag as given,
  as `requested` (the train settings the windows ran with) and, where the trainer
  exposes it, as `realised` (read off the live optimizer, trainer and sampler
  records; any difference from `requested` is listed in `realised_differs`); each
  source's identity (path, manifest SHA-256, rows, actor checkpoint SHA-256) and
  presentation histogram; and per window: updates, rows, each param group's lr at
  the window's first and last update (read at the optimizer step, so a warmup ramp
  shows), weight decay, the value-head step ratio, rows per optimizer step, running
  train losses, held-out and trained-row policy CE / value NLL for the raw and
  averaged weights (with the sampled trained rows' game ids), wall time and peak RSS.

  Offline replay selects up to 4,096 trained rows per source when loading
  the window. It keeps independent copies with the original targets until
  the post-training diagnostic has rechecked the source seals and row indices.
  This saves a second decode of the shards. In a two-source VS3 window the
  copies and indices added about 219 MiB of host data. With
  `--pack-window-rows` the diagnostic still reads the sample after training
  to preserve the lower memory footprint. Ordinary loop training keeps no
  diagnostic copies.

  Window and run totals count all rows in `rows_presented`, broken down into
  `source_rows_presented` and `sl_rows_presented`. Older manifests without this
  breakdown counted only source rows. The source presentation limit and
  `--snapshot-rows` milestones still count source rows only.
  The report compares tail start only in tail mode and decay only in EMA mode.
  An unscaled value head reports a multiplier of 1 with no measured step ratio.

## Depth growth (`scripts/grow_checkpoint.py`)

A deeper net can start from a trained one at the same function instead of from
random weights (`chess_anti_engine/model/grow.py`, CPU only):

```bash
PYTHONPATH=. python scripts/grow_checkpoint.py --source-checkpoint SRC/gen_G/train/model.pt \
    --source-average SRC/gen_G/train/model_avg.pt --source-spec s256x8.json \
    --target-spec s256x12.json --insert-after 1,3,5,7 --seed S \
    --rows SRC/gen_G/collect/shards/shard_00000.zarr --out-dir OUT
python scripts/simple_rl_loop.py run --run-dir NEXT --init-checkpoint OUT/model.pt \
    --init-optimizer-state checkpoint --warmup-steps 0 ...   # continue in the normal loop
```

- **What it guarantees.** One new block after each listed OLD block. Its residual
  branches (`out_proj`, `ffn.2`) are zero. The preceding block's `ln2` gamma/beta
  move to the new block's `ln2`; that block's `ln2` and the new `ln1` become the
  identity. Deepnorm's branch scale depends on the layer count, so every old
  `out_proj` / `ffn.2` is multiplied by `k = s_old / s_new` ((12/8)^0.25 for
  8 -> 12). The grown net then computes the source's function up to LayerNorm
  `eps`, and exactly with `eps = 0`. Every check runs on the files read back
  from disk (the manifest hashes are of those files), and any failure removes
  the output. Two function checks, on every output head over the given rows
  (CPU), for the raw net against the source and the average against the source
  average: (a) the grow redone on fp64 copies with every LayerNorm `eps` at 0
  agrees to 1e-9 (VE79: about 3e-14); this is the correctness check, since a
  defect in the construction shows at 1e-3 or more. (b) The written net as the
  loop runs it (fp32, real `eps`) agrees to 5e-4. Every written tensor must also
  equal its fp64 re-derivation to a relative 1e-6. A NaN or infinity anywhere
  (source weights, moments, outputs) is refused. The `eps` residual is
  per-token: it re-normalises an already-normalised residual. On the scratch
  line's VE79 grown 8 -> 12, over 4,096 collect rows, it measured 6.5e-5 (raw)
  and 1.13e-4 (average) on the policy logits, and at most 6.3e-6 on any
  legal-move probability. The new blocks train from the first
  update: the zeroed projections get gradient at once, everything behind them
  after one step.
- **Optimizer state.** Old parameters keep their moments under their new names.
  For the `k`-scaled tensors, `exp_avg /= k` and `exp_avg_sq /= k**2`. The moved
  `ln2` moments go with their values. New parameters, and the preceding block's
  now-identity `ln2`, have no state, so NAdam starts them at step 0. Per-layer
  rows (`smolgen_layer_head_scale`) are re-indexed, with zero moments in the new
  rows. zclip's state is carried, and the param-group hyperparameters are copied
  verbatim. The tool re-derives every written slot from the source on its own,
  and runs the loop's own `init_optimizer_from_checkpoint` on the file (adopting
  its groups, so a source with a non-default weight decay is accepted).
  `manifest.json` lists every slot as mapped, rescaled, moved or fresh, and any
  source checkpoint key it does not carry (also printed on stderr).
- **A stated property, not a defect.** The gradient of a `k`-scaled tensor is
  `g / k`, so with the moments rescaled the next NAdam update is the same step in
  parameter space as the source would have taken. Relative to the branch's
  function, that step is `1 / k` (about 0.904 for 8 -> 12) of the source's, as
  for any 12-layer deepnorm net. Decoupled weight decay is proportional and is
  unaffected. Do not read a small early change in effective LR as an effect of
  depth.
- **What it refuses.** An existing `--out-dir`; a source checkpoint whose `arch`
  is not `--source-spec`; a target spec that differs from the source in
  anything but `num_layers` (or whose depth is not the source's plus the
  insertions); a position before block 0 or past the last block; per-layer
  width or FFN schedules; any block that is not the post-norm `TransformerBlock`;
  unknown or missing state keys; a broken `gen_weight` tie; an optimizer other
  than NAdamW / AdamW, or one whose slot layout its Trainer does not reproduce;
  an average of another architecture; `--max-rows` below 1.
- **Three hand-off confounds of the `--init-checkpoint` route.** A grown arm
  started this way differs from its parent line in more than depth:
  1. generation 1 collects with the RAW grown weights, not a weight average;
  2. generation 1's train window holds only its own collect, about half a normal
     phase of updates;
  3. the weight average restarts (the EMA is zero-initialised at generation 1;
     `model_avg.pt` is for arenas and is not read by the loop).
  The scheduler and trainer step are not adopted either; pass `--warmup-steps 0`.

## Auxiliary targets and policy-surprise weighting

Two learn-step levers, both off by default. At the defaults the phase loads,
serves and trains exactly what it did before they existed: no extra row field is
read, no weight is attached to a batch, the auxiliary loss weights reach
`compute_loss` as 0.0 (a zero-weighted term is not in `total` at all), and no key
is added to the train manifest, the summary or the snapshot resume key.

### Auxiliary targets (`--w-soft`, `--w-future`, `--w-moves-left`)

Each flag is the weight of one term of the production loss (`train/losses.py`
`compute_loss`, table in [model heads](model_heads.md)), with the production masks:

| Flag | Head | Target | Rows (mask) |
|---|---|---|---|
| `--w-soft` | `policy_soft` | the main policy target at temperature `--soft-policy-temp` (default 2.0): `p ** (1/T)`, renormalised | network-turn rows with `has_policy_soft`, which the learn step sets to `has_policy`: exactly the main policy term's rows |
| `--w-future` | `policy_future` | the stored improved policy of the mover's own move two plies on (from that ply's search, full or fast) | network-turn rows with `has_future`: policy rows only, none within two plies of a game's end; legal-masked by the stored `future_legal_mask` |
| `--w-moves-left` | `moves_left` | stored plies remaining over the ply cap | network-turn rows with `has_moves_left` |

- **The soft target is derived in the learn step**, from the stored main target
  (`learn.derive_soft_targets`), not read from the shard. Collection also stores a
  soft field, at its own fixed temperature 2.0, made by the same arithmetic from
  the same distribution; at `--soft-policy-temp 2` the derived target equals it up
  to float16 storage (`tests/test_simple_rl_aux_surprise.py` checks this on rows a
  real collect wrote). Deriving it makes the temperature a train setting: a line
  with the lever and one without collect identical rows, and rows sealed at any
  revision work. `--soft-policy-temp` off its default without `--w-soft` is refused.
  The arithmetic is collection's (`selfplay/temperature.py`
  `apply_policy_temperature`) branch for branch: when a small `T` underflows every
  power, the row is re-powered relative to its largest entry, so the target stays
  normalised. A policy row whose derived target still has no mass (an all-zero
  stored target) is refused instead of being counted as a soft row.
- **Refused, before any update**: a negative weight; `--w-future` or
  `--w-moves-left` on rows that do not store the target (the field absent, no row
  of a window generation carrying a future target, a network-turn row without
  moves-left); a future target on a row without a main policy target; a model
  without the head (without a `policy_soft` / `policy_future` output the loss would
  apply the term to the main policy logits); any of them with `--sl-mix-frac > 0`;
  `--w-future` with `--accum-steps > 1` (rows near a game's end have no target, so
  micro-batches hold unequal counts); any of them, or `--policy-surprise-mix`,
  with `policy_prior_mix < 1` or `policy_target_temp != 1` (those rewrite the main
  term's target, while the soft target and the surprise KL are taken from the
  stored one).
- **Record** (train summary and manifest `aux_targets`, also on the stage's stdout
  line; present only with a weight on): `realised_weights` (read off the dict
  `compute_loss` is called with), `losses` (the same values are added to
  `losses`: `soft_policy_loss`, `future_policy_loss`, `moves_left_loss`), `rows`
  per collected generation (policy rows, soft rows, future rows and how many
  carry a legal mask, moves-left rows), `soft_target` (temperature and source),
  and `head_param_l2_start` / `head_param_l2_end`: the L2 norm of each trained
  head's own parameters when the phase began and ended. A head that had no
  gradient for many generations shows at the start what weight decay left of it.

### Policy-surprise weighting (`--policy-surprise-mix M`)

With `M` in (0, 1] each row's **main policy term** is multiplied by

    w_i = (1 - M) + M * KL_i / mean KL

- `KL_i = KL(stored policy target || stored root prior)` in nats, over the
  searched root support. The prior is `root_log_prior` renormalised over the moves
  with `root_child_visits >= 0`: the search's own prior, the distribution the
  stored target was built from. It is recomputed from those stored fields. The
  shard's `priority_policy_kl` is **not** used: it is the reverse direction,
  KL(raw net prior || target) (`mcts/_mcts_tree.c`, `batch_process_ply`).
- **The mean is per collected generation**, over that generation's trainable (not
  held-out) main-policy rows that carry the stored prior. So the weights of a
  generation have mean 1, and a row's weight depends only on its own generation's
  stored rows, the run's holdout split and `M`. It is the same in both
  presentations of the row, whichever window it is read in, in any batch order and
  on a resume: it is computed when the window is loaded, before the batch plan,
  never from a batch.
- **Only the main policy term.** The loss multiplies the row's main policy cross
  entropy by the weight (`policy_row_weight` in the batch) and still divides by the
  batch's policy-row count, so over a generation the term is the weighted mean and
  `--w-policy` keeps its meaning. The value term (and its game weighting) and the
  auxiliary terms do not read it. The reported `policy_loss` is the weighted term;
  the held-out `policy_ce` stays unweighted.
- **Edge cases.** A row with KL 0 weighs `1 - M`. A generation whose mean KL is 0
  weighs every row 1 (`all_one`). Policy rows whose collect stored no root
  statistics (a solved root, a record resumed from a killed collect) weigh exactly
  1 and stay outside the mean; they are counted (`policy_rows_without_prior`).
- **One-hot (tablebase-corrected) targets.** Under the strict tablebase route
  collection replaces a row's stored target with a one-hot on the tablebase move
  and keeps the search's root statistics. On such a row
  `KL_i = -log prior(target move)`, so its weight is
  `(1 - M) + M * (-log prior(target move)) / mean KL`: the prior's surprise at the
  tablebase move, not a search-target KL, and as large as about 27.6 nats over the
  mean (the stored prior is floored at 1e-12). These rows are weighted like any
  other and counted per generation (`one_hot`: `rows`, `weight_mean`,
  `weight_max`).
- **Cap (`--policy-surprise-cap C`, default 0 = off).** Weights are uncapped by
  default. With `C >= 1`, weights above `C` are set to `C` and **not**
  renormalised, so a capped generation's mean weight is below 1. The record then
  carries `cap`, and per generation `capped_rows` and `weight_uncapped_max`.
  Refused without `--policy-surprise-mix`, and for `0 < C < 1`.
- **Refused**: rows without the root-statistics fields; a window generation none
  of whose policy rows carries the prior; target mass on a move outside the stored
  support or a non-finite KL; `--w-policy 0`; `--sl-mix-frac > 0`.
- **Record** (`policy_surprise`): `mix`, `direction`, and per collected generation
  `mean_kl`, the KL and weight distributions (`mean`, `min`, `max`, `p50`, `p99`),
  `zero_kl_rows`, `all_one`, the row counts, `weight_max` (the generation's largest
  weight), `one_hot` (count, mean and largest weight of single-move targets), and
  `presented`: the mean weight over the policy rows the sampler actually served, by
  generation.
- **Cost.** Loading reads two more float32 policy-sized fields per row
  (`root_log_prior`, `root_child_visits`, about 15 KB a row) until the weights are
  computed; they are dropped before the sampler, as for `--prior-mix-source actor`.

### Short-term value target (`--short-value-horizons`, `--w-short-value`, `--short-value-horizon`)

KataGo's auxiliary value targets: besides the game outcome, a value head is
trained on where the search's own evaluation goes over the next few plies. Two
settings, both off by default: a collect setting that stores the target on the
rows, and a train weight that uses it.

**The target.** For a row at ply `t` and a horizon `h` (mean `h` plies,
`λ = 1 − 1/h`):

```
target_h(t) = (1 − λ) · Σ_{k≥0} λ^k · v(t + k)
```

- `v(p)` is ply `p`'s search root value as (win, draw, loss), the per-ply record's
  `search_wdl_est`: the value the search itself reports for the root (in the
  default mode win − loss is the surviving move's searched value and the draw
  share is the net's), written for **every** searched ply. A full ply's value
  comes from the full budget, a fast ply's from the fast budget, so with a
  playout cap most terms of the sum are fast-budget values.
- Every `v` is put in the point of view of the side to move at ply `t`: win and
  loss swap on alternate plies.
- Plies after the game's last one take the final outcome as a one-hot triple, the
  same result the main value target is built from (after resignation, tablebase
  adjudication and the draw rules; a game stopped by the ply cap counts as a
  draw). The tail of the sum is therefore `λ^n · outcome` with `n` plies left.
- **Plies with one legal move are not searched.** Self-play pushes the move and
  writes no record (`selfplay/network_turn.py` `_apply_forced_moves`). Such a
  position is worth what the position after its only move is worth, so
  `v(p) = v(p + 1)` with win and loss swapped, and the outcome when the game ended
  there. The value is used, never a neighbour's value for any other ply: a ply
  with a choice of moves is not worth what the played one led to. Finalize finds
  these plies by replaying the game's own moves. Before this was in, they cut the
  recursion: in a 3,840-game collect 0.6 % of the plies were such, and 26 % of the
  rows (67 % in games that ended on the board) had no target.
- A row gets a target only when every ply from its own to the game's last has a
  known value. In pure self-play that is every row. A ply Stockfish played with a
  choice of moves has none (no search of this network), so a row before such a
  ply carries no target; `--short-value-horizons` with `--sf-opponent-one-in 1`
  (every game has Stockfish plies) is refused.
- Built in finalize when the game is complete (`selfplay/finalize.py`
  `_game_short_value_targets`, arithmetic in `utils/short_value.py`, numpy only),
  in float64, by the backward recursion `G(p) = (1 − λ)·v(p) + λ·G(p + 1)`.

**Collect: `--short-value-horizons "8"` (or `"4,8"`, ...).** The registered
horizons are 4, 8, 16 and 32 (`SHORT_VALUE_HORIZONS`); the value is a
comma-separated increasing list of them, in that one spelling. Each written row
then stores `short_value_target`, float16 of shape (4, 3), one slot per registered
horizon in that order, with the flag `has_short_value`; the slot of a horizon not
asked for is all zero, so the rows themselves say which horizons they carry. With
`--fast-value-rows` the fast-ply rows store it too. The setting changes what a row
stores and nothing else: the games, the moves and every other row field are the
same (tested on two collects that differ only in this setting). Empty (default):
finalize builds nothing, no shard has either field, and the collect manifest and
`stats.json` carry no new key.

**Coverage record.** With the setting on, `stats.json` has `short_value`: the
`horizons`, the written rows that carry the flag (`rows`, counted in the shards)
out of `of_rows`, `rows_without_target`, `single_reply_plies` (plies whose value
came from the only legal move) and `games_with_gap`, the games in which some ply
from the first searched one on had no known value, by the cause of the last such
ply: `stockfish_ply`, `two_search_records` (two searches recorded for one ply) or
`no_search_record` (a ply of this network with a choice of moves and no search
value). A collect without Stockfish games should show 0 rows without a target and
0 games with a gap; anything else is a recording fault and biases the trained
rows toward the late part of some games. Each `games.jsonl` line carries its game's
own `short_value` (`gap_ply`, `gap_cause`, `single_reply_plies`), so a loss can be
traced to the ply. A game left undecided at the ply cap on the strict tablebase
route is censored: it has no result, so finalize builds no rows and no targets for
it. Its `short_value` is `null`, and it enters none of the counts above (it is
counted in `unresolved_games`). A game with rows and no record stops the collect.

**Train: `--w-short-value W`, `--short-value-horizon H` (default 8).** Soft
cross-entropy of a 3-logit head to the stored target of the one horizon `H`,
weight `W` in the objective.

- **Head: the existing `value_sf_eval`** (output `sf_eval`). It is a value head
  with its own body reading the trunk output, built for a Stockfish WDL label; the
  loop never trained it (`w_sf_eval` was always 0 here), and the heads-only
  collection path does not compute it. Reusing it adds no parameter, changes no
  checkpoint key and no optimizer group. The second meaning is recorded in
  [model heads](model_heads.md). Its starting weights are whatever the checkpoint
  holds. In a line that never trained it that is the head's initial values,
  unchanged: a zero-weighted term is left out of the objective, so the head's
  gradient is `None`, and the optimizers here step, and decay, only parameters
  that have a gradient (torch's NAdam collects `p.grad is not None` before its
  decoupled decay; the Muon, Aurora and SODA paths skip a `None` gradient the
  same way). The head also has no optimizer state, so a phase that continues the
  optimizer creates that state at its first step. `head_param_l2_start` in the
  record shows the starting norm.
- **Rows.** Network-turn rows with `has_short_value`. A row without the flag
  contributes nothing to the term (and is counted, per generation). The main value
  term, its target, its weight and its rows are untouched: on the same weights and
  batch the reported `wdl_loss` and `policy_loss` are bit-identical with the lever
  on, and `loss` grows by exactly `W ×` the new term (tested).
- **Per-row value weight: applied.** Under `--value-game-weighting sqrt` the same
  per-row weight that scales the main value term scales this one (a long game
  would otherwise dominate this value term exactly as it would the main one).
  Under the default weighting there is no weight and the term is a plain mean.
- **Value-head step multiplier: not applied.** `--value-head-lr-mult` scales the
  step of the main value head's tensors (`value_wdl.*`) only. The reused head
  steps at the full learning rate, like the other auxiliary heads. The record's
  `value_head_lr_mult_scales_head` is read off the live objects and is `false`.
- **Refused**: a negative weight; a horizon that is not registered; a non-default
  `--short-value-horizon` with weight 0 (it would be ignored); at launch, a weight
  with a horizon the run's own collect setting does not store; in the learn step,
  rows without the stored field, flagged rows whose slot for `H` is not a
  distribution (a collect that did not store `H` shows a zero slot), a non-finite
  stored value, a phase whose **newest** generation has no row with the target,
  and a model without the head; with `--sl-mix-frac > 0`; with `--accum-steps > 1`
  when any network-turn row lacks the target. Older generations of the window may
  lack the target (the first phase of an arm forked from a line that did not
  store it): their rows are counted as `rows_without_target` and skipped.
- **Record** (`aux_targets` in the train summary and manifest): `realised_weights`
  and `losses.sf_eval_loss` as for the other auxiliary terms, `head_param_l2_start`
  / `head_param_l2_end` for `value_sf_eval`, and `short_value`: the horizon, its
  decay and slot, per collected generation `rows_with_target`,
  `rows_without_target`, `mean_target_entropy` (nats) and `mean_target`, and
  `loss_on_first_batch`: the term on the phase's first planned batch before the
  first update and after the last (eval mode, unmirrored, no gradient), plus
  `value_row_weight_applied` and `value_head_lr_mult_scales_head`.
- **Held-out reading.** With the weight on, every held-out reading of the phase
  (`heldout_before`, `heldout_after`, each snapshot's `heldout`, and the averaged
  weights' `heldout_average`) gains three keys, on the same held-out rows as the
  policy and value metrics: `short_value_rows` (network-turn held-out rows that
  carry the target), `short_value_ce` (mean soft-label cross-entropy of the head
  to the stored target of horizon `H`, nats) and `short_value_target_entropy`
  (mean entropy of that target on those rows). The entropy is the floor of the
  cross-entropy, so their difference is the mean KL from target to head. The
  training-row readings above cannot separate fitting from memorising a game's
  tail; this one is on games the phase never trained on. With the weight off the
  held-out readings have exactly the keys they always had.
- **Resume and pinning.** Both train settings are in the snapshot resume key (a
  phase resumed under another weight or horizon restarts from its first update)
  and all three settings are pinned in `run_config.json`; a run pinned before
  they existed resumes at the defaults.

### Gradient probe (`--trunk-grad-probe`)

Observation only. Before and after the phase it takes the phase's first planned
batch (unmirrored), runs it through the trainer's own batch pipeline and loss in
eval mode, and records for every weighted term (`policy`, `soft_policy`,
`future_policy`, `wdl`, `moves_left`, `short_value`; those with a non-zero weight) the norm of
`weight × term`'s gradient on the parameters **every** active term reaches, read
off the autograd graph: the shared trunk and input embedding, never a head.
`share` is a term's norm over the sum of the norms; `sum_grad_norm` is the norm of
the summed gradient. When the batch handed to the loss carries `policy_row_weight`
(surprise weighting on), the probe also records its `min` and `max` over the
batch's rows (`trunk_grad_probe.before.policy_row_weight`, likewise `after`): read
off the tensor batch itself, so it shows the weights reached the loss's input; the
key is absent otherwise. It draws no random number, writes no `.grad` and steps no
optimizer, so training is bit-identical with it on (tested on the whole
checkpoint: model, optimizer state, RNG state and the averaged weights); it is therefore not
pinned in `run_config.json` and not part of the snapshot resume key. Exact-once
schedule only.

### Settings records

`w_soft`, `w_future`, `w_moves_left`, `soft_policy_temp`, `policy_surprise_mix`,
`policy_surprise_cap`, `w_short_value`, `short_value_horizon` and `trunk_grad_probe`
are each left out of the train manifest's
`config.settings` while at their off value (`learn.LEVER_OFF_SETTINGS`); a reader
takes an absent key as off. The collect setting `short_value_horizons` is left out
of the collect manifest's `config.settings` and of `config.dataclasses.game` the
same way while empty (`collect.COLLECT_OFF_SETTINGS`, `collect.recorded_dataclasses`). A manifest sealed before the fields existed therefore
still equals what this revision records for the same settings, which is what a
supervisor's parent check compares (`scripts/vm_checks.py` `settings_round_trip`).

## Phase stamps

A generation's phase boundaries are stamped in the log, one line each, on standard
error (`simple_rl/phase_stamps.py` defines the exact form and parses it):

```
[simple_rl] stamp <phase> generation=<g> mono_ns=<int> wall_ns=<int> pid=<int>[ proc=<p>/<K>]
```

`mono_ns` is `time.monotonic_ns()`, the clock of the supervisors' job `begin` / `end`;
`wall_ns` is `time.time_ns()`. In order:

- `gate_passed`: the supervised job's fresh GPU gate;
- `validation_passed`: the job before has passed the supervisor's validation; the child
  waits for it only with overlapped validation, and otherwise stamps at once;
- `collect_started`, `collect_played`: the ends of the collect's `wall_seconds`;
  between them, once per collect process, `collect_net_ready` (net and evaluator
  built) and `collect_first_move` (first network turn played);
- `collect_sealed`: the collect's manifest is durable;
- `trainer_build_started`, `trainer_built`: the window is loaded, the trainer constructed;
- `updates_started`, `last_update`: the ends of the learn step's `wall_seconds`;
  between them `first_update` (on CUDA after one `synchronize` of the trainer's device);
- `post_train_readings`: `metrics.json` is written;
- `receipt_written`: the supervised job's `phase.json` is synced.

`run` writes all but the first two and the last. No sealed file holds a stamp, a
command's standard output is unchanged, and a stamp that cannot be written is
dropped without failing the phase.

`python -m chess_anti_engine.simple_rl.phase_stamps <log>...` prints each
generation's table. With the supervisor's job record beside the log
(`jobs/<name>.json`) its rows are consecutive intervals from the job's `begin` to its
`end`; they add up to the total, and the remainder is printed. `outside collect and
updates` is the bookkeeping time. Without a record the table covers only the first
stamp to the last, and says so. It prints no table, says why and exits 1 for a log
without stamps, with a missing, repeated or out-of-order stamp (a cut log, two
attempts), with a stamp that does not start its line, or with another job's record.
A Stockfish-mix collect (`--sf-opponent-one-in`) starts its processes once per block,
so its log is refused as repeated stamps.

## Collect gates

`scripts/simple_rl_collect_gates.py <run>/gen_NNNN/collect` prints JSON
search-sanity metrics for a sealed collect (an arm's reference reads its source).
It replaces the scratch `side_stats.py`:

- row metrics come from a uniform seeded sample over all shards (`--sample-rows`,
  `--seed`), loaded one shard at a time; game metrics come from every game;
- sides are split by the parity of plies after the book: side 0 is the book-end
  mover, the side to move where the opening line ends;
- roots are "fresh" (`root_start_visits == 0`) or "reused".

It reports:

- the Spearman rank correlation of visited children's Q with their prior, and
  survivor == argmax Q, per side x root kind;
- the book-end mover's score (win 1, draw 0.5, loss 0). Its colour is white iff
  `start_ply` is even;
- the collect's own stats.json fields under their own names, recomputed over every
  row: `target_entropy`, `kl_target_prior`, `mean_survivor_minus_node_q`,
  `repeat_rate_within`;
- target entropy, KL(target‖prior) and survivor − node Q on the sample, overall
  and per side (`*_by_side`);
- rows per game and the draw / decisive rates;
- `buffer_full_flushes`, and `eval_max_batch_realised` against
  `leaf_rows_required` (`eval_max_batch_equals_leaf_rows`, and
  `eval_cap_covers_leaf_rows`), with the capped-collect record;
- with `--train-target-temp T` (repeatable), the target entropy after the loss's
  own `retemper_main_policy_target`.

`--thresholds FILE` exits 3 when a gate fails or its metric is missing or NaN.
Each gate is `{"dotted.metric": {"min": x, "max": y}}` (a finite number in range),
`{"dotted.metric": {"equals": v}}` (bools and numbers; False, None or a missing
metric fail `{"equals": true}`; a bool never equals a number), or `{}` (present:
a finite number, or True). For example, G-C2 is
`{"eval_max_batch_equals_leaf_rows": {"equals": true}}` and G-C1 is
`{"buffer_full_flushes": {"equals": 0}}`.

`--content-digest` prints only the identity of the collect's decoded content: a
SHA-256 over every shard's arrays and row sidecar, plus the SHA-256 of
`games.jsonl`. Use it to check that two collects made the same rows (for example
CUDA graphs on vs off). Their shard FILES are not comparable: on the 128-game
SL-base check, 263 of 2,676 zarr files differed between graphs on and off. The
differences were the shard metadata's wall-clock `generated_at_unix` and the
blosc-zstd chunk files of 11 arrays, while every decoded array was identical.

On the banked 128-game smoke collects, all rows:

| metric | clean (`fix_c128_auto`) | capped (`main_c128`) |
|---|---|---|
| book-end mover score | 0.582 | 0.820 |
| draw rate | 0.461 | 0.156 |
| rows per game | 96.7 | 56.9 |
| Spearman, mover fresh / reused | 0.596 / 0.581 | 0.577 / 0.497 |
| Spearman, reply fresh / reused | 0.596 / 0.602 | −0.053 / 0.096 |
| KL(target‖prior), mover / reply | 0.261 / 0.318 | 0.329 / 1.025 |

The Spearman values use average ranks for ties. `side_stats.py` used ordinal ranks
(argsort of argsort). With ordinal ranks this script reproduces its banked values
exactly (capped: 0.511 / 0.475 / −0.007 / 0.110). The capped collect has many
tied child Qs, from leaves backed with the root's Q, which is where the two rank
methods differ.

## Model gates

`scripts/simple_rl_model_gates.py --model <model.pt>` measures one checkpoint,
including a train snapshot, and prints JSON:

- `--audit-rows <npz>`: mean |Q| (|W − L|) and mean P(draw) of the value head on
  fixed audit rows (the `x` array). The model is loaded by the arena's loader. On
  CUDA the forward runs under bf16 autocast, as the banked references were made.
- `--collect <run dir> --gen g [--train-target-temp T]`: held-out policy CE
  against the stored target re-tempered at T by `retemper_main_policy_target`,
  plus policy entropy and value NLL. These are computed by the train stage's own
  `heldout_metrics`, on the same held-out rows (generation g's held-out games at
  the run's pinned `holdout_frac`). At T = 1 the CE equals the train stage's
  `heldout_after` (tested).
- `--thresholds FILE` works as in the collect gates (exit 3; missing or NaN fails).

On the 3,080-row D3 audit bank (`rl-audit/positions.npz`):

| net | this script, CPU fp32: mean \|Q\| / P(draw) | banked (bf16 CUDA forward) |
|---|---|---|
| SL base | 0.4086 / 0.5133 | 0.4088 / 0.5132 |
| F12 c12 | 0.3312 / 0.5278 | 0.3312 / 0.5281 |
| Q50 c12 | 0.2982 / 0.5141 | 0.2980 / 0.5144 |

The two columns differ only by fp32 vs bf16-autocast arithmetic (at most 0.0003).
The script's own `--device cuda` path, also bf16 autocast, is not bit-identical
to the banked figures either. It runs a different forward path from the study's,
and the review measured differences of up to 0.0002 from the banked values. Read
gates near a band edge with that tolerance in mind.

A held-out-CE gate at T ≠ 1 compares a model against the same measurement BEFORE
training. Arm S's G-T3 at T = 2 therefore needs the before value run on the
start model at the same temperature, for example
`--model <run>/gen_0000/model.pt --collect <run> --gen 1 --train-target-temp 2`.
The train stage's `heldout_before` is measured at T = 1 only.

## Stockfish

`play_batch` cannot run without a Stockfish handle: by default every self-play
network turn submits a label query, and the strict tablebase route requires an
engine with the explicit TB contract. The collector runs the lightest valid engine
(one worker, `--sf-nodes 1`, MultiPV 1). Nothing trains on what it writes: every
SF loss weight and the SF value fraction are 0, and on the strict route the ply cap
leaves a game unresolved instead of asking Stockfish. Without `--syzygy` a ply-cap
game is scored a draw (a separate terminal query, not a label, with a threshold no
probability can exceed).

`--no-sf-labels` (`CollectSettings.sf_labels` / `GameConfig.sf_labels`, default
on) makes no label query at all. The handle is still opened. The games and every
other row field are the same; the label fields (`sf_wdl`, `sf_move_index`,
`sf_multipv_raw`, `sf_label_meta`, `sf_legal_mask`, and the `sf_volatility_target`
and `priority_sf_search_gap` derived from them) are absent: the shard stores
neither the arrays nor their `has_` flags (the writer drops a field no row
carries) and every reader zero-fills the flags, the format's ordinary "absent".
Each collect
process refuses a row it searched that carries one. Caveat: at an on-to-off switch
under `--carry-games`, the off collect's rows of carried plies that an earlier,
labelled collect searched keep their label fields. With labels off, `--sf-nodes`
must stay 1: it would only size the ply-cap terminal query, which cannot change a
result, so another value is refused rather than recorded and ignored. A collect with labels on
leaves the key out of its manifest, so older manifests compare equal; union
refuses to pool collects that differ in it. It is a pinned setting: switching it
mid-run needs `--allow-config-change` and applies from the next generation's
collect processes.

## Training details

- **`--value-rows-per-game R`** (default 0 = every row) trains the WDL term on R
  rows per game, KataGo-style; the policy term stays on every stored row.
  - The rows are the R of each game with the smallest
    sha256("value_row:<game_id>:<ply_index>"). The choice is a pure function of
    (game id, ply), so it is the same in any load order, on a resume and in every
    arm over the same collect. A game with R or fewer rows trains all of them.
  - Normalisation: per chosen row, over the phase. Each chosen row carries the
    weight 1 / f, where f is the chosen share of the phase's network-turn rows.
    The WDL term stays the batch's masked mean over network-turn rows, so a chosen
    row's coefficient is 1 / (f x batch rows). Over the phase that is the mean over
    the chosen rows, and `--w-wdl` means what it means at R = 0.
  - Why not the per-batch masked mean over chosen rows: at R = 2 of about 95 rows
    per game a batch holds only a handful of them. That denominator would swing
    each row's weight with the batch's draw, and a batch with one chosen row would
    give it the whole term.
  - **What it costs, in numbers.** The pilot collect (3x128, 64 sims) holds
    761,979 rows from 8,000 games, so 95.2 rows per game.
    - At R = 2: f = 2 / 95.2 = 0.021, and each chosen row's weight is 1/f = 47.6.
    - A 512-row batch holds about 10.8 chosen rows on average, and the count
      itself varies from batch to batch. The effective value batch is about 11.
    - The value gradient's variance is at least 1/f, about 48 times that of R = all,
      so its SD is about 7 times larger. The term is still unbiased.
    - AdamW normalises the step per parameter, so the value head's step is no
      smaller, only noisier.
    - In Aurora's orthogonalised trunk step, the value share of the trunk
      gradient becomes mostly noise.
  - **An option, not built:** a sampler that places a fixed number of chosen
    rows in every batch. It would remove the count-variance term; the 1/f
    weight-variance term would remain.
  - **When R helps.** The gain is for an OUTCOME target, where every row of a game
    carries the same label (the game result), so its rows are strongly
    correlated. With a per-row search-value target (for example
    `--value-search-source stored_search_wdl`), every row carries its own label,
    and R throws that information away.
  - Rows off the network turn (simple-RL collects store none) count toward a
    game's R but carry weight 0, and f counts network-turn rows only.
  - Absent the flag, nothing reaches the loss and the reduction is the historical
    one. A weight of 1 on every row is bit-identical to it
    (`tests/test_simple_rl_value_rows_per_game.py`).
  - Refused at settings validation, before anything is pinned or collected, with
    `--accum-steps > 1` (micro-batches would hold unequal value-row counts), with `--sl-mix-frac > 0` (SL rows have no game ids) and with
    `--w-wdl 0` (nothing to mask).
  - Pinned in `run_config.json`. A run pinned before the flag resumes at 0. The
    train summary records `value_rows` (R, chosen rows, network-turn rows, games,
    share). Held-out metrics still score every row.
- **`--value-game-weighting {position,sqrt,game}`** (default `position` = every
  value row weight 1, today's loss) weights the WDL term per game: each value row of
  a game with n value rows carries n^-1/2 (`sqrt`) or n^-1 (`game`, equal total
  weight per game). The policy term and every other head are untouched.
  - n counts the whole game's value rows (network-turn rows with a value target),
    read from the phase's train rows, which hold whole games (held-out games are
    whole games too). Never a minibatch count.
  - Normalisation: per phase, to mean 1.0 over the phase's value rows, through the
    batch's `value_row_weight`. The WDL term stays the masked mean over network-turn
    rows. Individual batch means and effective value gradients can vary.
  - Before the first update the phase verifies its game table, against each window
    generation's shards and `games.jsonl`: no game in two shards, no repeated
    (game, ply), every game's shard rows equal `games.jsonl`'s `rows`, no game id in
    two window generations, and only whole games among the train rows. Any failure
    refuses the phase before an update.
  - Refused at settings validation with `--value-rows-per-game > 0` (both set the
    per-row value weight), `--sl-mix-frac > 0` (SL rows have no game ids) and
    `--w-wdl 0`. `--accum-steps` needs no refusal: masked heads already require every
    row to be a network turn under accumulation.
  - Pinned in `run_config.json`; a run pinned before the flag resumes as `position`,
    which attaches no weight and records nothing new. Otherwise the train summary's
    `value_game_weighting` records the scheme, the normaliser, value rows per game,
    the realised mean weight, the per-generation verification and the effective
    weight by game length, row outcome, game result and opponent.
  - `scripts/value_game_weighting_screen.py` reports those weights over a whole
    replay (`weights`, with `--value-rows-per-game R` the cap's beside them) and
    compares arms' value loss and calibration on the same
    held-out whole games (`eval`); see
    [the experiment record](experiments/2026-12-15-rl-scratch-value-game-length-weighting.md).

- **`--w-sibling W`** (default 0 = off) adds a sibling-ordering value term. For two
  explored children A and B of a searched root, it trains the value head's
  difference toward the searched difference: `dq = q_A − q_B`, both completed Q in
  the parent's POV (`root_child_q`). Code and POV algebra are in
  `chess_anti_engine/simple_rl/sibling.py`; the evidence is the sibling-target
  scoping row in `docs/experiments/2026-11-21-rl-loop-evidence-log.md`.
  - **Loss form** (`--sibling-loss`, default `diff`).
    - `diff`: `W · mean over pairs of (min(v_A, v_B) / 64) · Huber_0.2(Δv − dq)`.
      It regresses the difference, so it enforces the size of the gap as well as
      its sign.
    - `order` (form version 3): per pair `(min(v_A, v_B) / 64) · 1[|dq| ≥ t] ·
      min(|dq|, 0.62) · relu(m_i − sign(dq) · Δv)`, with `m_i = min(m, |dq|)`,
      `m` = `--sibling-order-margin` and `t` = `--sibling-order-min-dq` (both
      required with `order`, refused otherwise).
      - A pair costs nothing, and gives exactly zero gradient, once the net orders it
        as the search does by at least `m_i`. Near-ties (`|dq| < t`) never
        contribute.
      - **The cap `m_i ≤ |dq|` is part of the form, with no flag to remove it:** the
        loss never asks the net to separate a pair by more than the search itself
        does, so it adds no sharpening pressure without a target behind it.
      - **The gap weight `min(|dq|, 0.62)` is part of the form too:** preferring the
        wrong child costs the value given up, so a mis-ordered large gap costs more
        than a small one. It is bounded at the v2 pilot sidecar's weighted p90 of
        |dq| (0.619), so decided gaps do not dominate.
      - Version 1, unweighted, was never registered. Version 2 weighted roots
        (list unit) with ρ 0.13; version 3 uses 0.08 (below). The pair unit's loss
        is the same in versions 2 and 3. The term's snapshot state and the phase
        resume key carry the form's version, so a phase begun under another version
        never resumes: its snapshots are refused with a message naming them, never
        deleted (move `snapshots/` aside to start over).
      - The term goes quiet as pairs are satisfied. The summary's `active_pairs`
        counts pairs with a non-zero loss.
    - **Unit** (`--sibling-unit`, default `pairs`; `roots` needs `order`).
      - `pairs`: the K sampled pairs per row of the version-2 pair sidecar, averaged
        over the step's pairs.
      - `roots`: a root-list sidecar, made with `scripts/simple_rl_sibling_pairs.py
        --unit roots`, holds every eligible child (≥ `--min-visits` visits, not
        search-terminal) of every root with at least two of them, one input each.
        The term takes the first `--sibling-rows` ROOTS of the batch, forwards each
        child once, and scores EVERY pair among a root's children with `|dq| ≥ t`.
        Each root's loss is the mean over its eligible pairs. Roots are combined with
        weight `n_eff = n / (1 + (n − 1) · 0.08)` (n = the root's eligible pairs),
        normalised over the step's roots. `0.08` is the within-root pair correlation
        measured on full root lists (pre-registered; 0.0782 [0.0681, 0.0924] over
        66,334 roots, the SL base). It replaced 0.13, the within-row correlation of
        K = 2 sampled pairs, which lay outside that interval (order form version 3).
        It is fixed and not refitted, and one value serves every n although the
        measured correlation varies with n (0.19 at 2–5 pairs, 0.06 at 16–30).
      - Chunks hold whole roots (pairs never cross roots), at most `2 ×
        --sibling-chunk-pairs` child positions unless one root is larger.
      - Use `--min-visits 2` or more: a pair with a 1-visit child carries no ordering
        information beyond the collecting net's own (the order-scoping bank's
        addendum).
    - Both units record `child_positions_per_step`, the mean child inputs forwarded
      with gradient per step that carries the term, so "equal child-forward budget"
      across cells is a checked quantity.
  - **Chunks** (`--sibling-chunk-pairs`, default 64). The step's pairs are forwarded
    at most this many at a time, with a backward per chunk inside the Trainer's
    penalty hook, scaled by the Trainer's own `rows / batch_size` factor. The chunks
    sum to the one-forward term (float summation order only), and peak memory is the
    root graph plus one chunk. On the 5090, peak reserved ≈ 16.95 + 0.0574 GiB per
    pair in one graph, so 128 rows (≈ 255 pairs) in one graph did not fit. The hook
    refuses uncleared gradients, a GradScaler, residual channel dropout or balance,
    and a sampler whose loss scale it cannot reproduce.
    The child value is `v = L − W` of the child's own WDL softmax, because the
    child's side to move is the parent's opponent. Both children go through the
    SAME net in the same step, in train mode. Train mode changes no output here:
    the model has no BatchNorm or dropout, and simple_rl's channel-dropout and
    balance knobs are 0 (tested). Mirroring applies to the root batch only.
  - **Pairs come from a materialised sidecar**, never from the collect itself.
    Run `scripts/simple_rl_sibling_pairs.py --collect RUN/gen_<g>/collect --out
    SIBLING_DIR/gen_<g>` once per generation, then train with `--sibling-dir
    SIBLING_DIR`.
    - **K pairs per row** (default 2), among children with at least `--min-visits`
      visits (default 2) that the search did not score as terminal by its own rule
      (`mcts/_search_terminal.h::cboard_search_terminal`, through the same C board).
      Those are game over (including 3-fold and 50-move) and the LC0-style 2-fold
      repetition, which the search scores as an exact draw (q 0) without evaluating
      the net, so its q is a rule, not a search value. python-chess's
      `is_game_over(claim_draw=False)` misses the 2-fold. Under that older rule,
      0.45% of the pilot's pair children were such repetitions. The version-2 rule
      excluded 18,169 repetition children and 7 game-over children from the
      candidates.
    - **`--root-full-width` shifts the candidates.** With it on, a candidate
      eliminated after the first halving round has 2 visits (round 0 plus one)
      instead of 1, so more children pass `--min-visits 2` and pair weights shift
      up. Do not compare sibling sidecars across knob settings without a
      Confounds line.
    - **Choice:** drawn without replacement with probability proportional to
      `min(v_A, v_B)`, from an RNG keyed by (seed, game id, ply), so it is
      reproducible and independent of order.
    - **Each pair stores:** both child inputs (float16, the shared encoder),
      `dq`, the visit counts, the action ids, the row key, and the hold-out flag
      from the learner's `is_holdout_game`.
  - **Boards are rebuilt exactly or the collect is refused.** The rebuild starts from
    the game's opening line and replays the game's moves:
    - #1444-era collects use the stored `uci` list.
    - Older collects use each row's `played_move_index`. A ply with no row, or a
      row with no played move, is filled ONLY when exactly one move sequence (at
      most 3 plies) encodes to the next row's stored `x_hash`.
    - In both modes every row's rebuilt root must hash to its stored `x_hash`,
      over the whole collect, before anything is written.
    - The process applies the collect's `history_rep_fix` before its first board,
      and the sidecar stamps the collect's, the shards' and the realised regime.
    - `--self-check N` compares N games' rebuilt roots and played children byte
      for byte with the stored inputs, and exits 1 on any mismatch.
  - **Pilot measurements** (`gen_0001`, 8,000 games):
    - Self-check on 20 games: 1,783 / 1,783 roots and 1,735 / 1,735 played
      children byte-equal.
    - Two shards (40,092 rows, 78,393 pairs) took 74 s at a peak RSS of 955 MiB,
      and wrote 1.7 GB per 20k-row shard.
    - The planning pass holds one shard's root-statistic columns. Children are
      written sequentially through the page cache, so RSS does not grow with the
      output. A version that wrote through memory maps peaked at 2.36 GB.
    - Full collect (39 shards, 761,979 rows, every root hash matched,
      including 7,611 bridged gaps; sidecar version 2): 1,490,177 pairs and 63 GB,
      at a peak RSS of 1,071 MiB. The version-1 run took 20 min 42 s on an idle
      CPU; version 2 took 28 min 34 s beside test suites.
    - The trainer's `load_sidecars` on that sidecar verifies every file's sha256
      in 100–145 s at a peak RSS of 265 MiB. The child inputs are memory-mapped, two
      descriptors per shard.
  - **Which rows train.** In each batch, the first `--sibling-rows` rows that carry
    pairs (default 128, in the batch's shuffled order) present all their pairs.
    - The term reads the rows the scheduled sampler served for THAT batch. It
      refuses a sampler whose cursor did not advance by exactly one between calls.
    - Hold-out games' pairs are never trained. The learner refuses a training row
      carrying a hold-out pair, a sidecar made at another `--holdout-frac`, a
      partial sidecar, a sidecar of another collect (manifest sha256), and any
      sidecar file whose sha256 differs from its manifest.
  - **How it composes with other flags:**
    - With `--kl-policy` / `--kl-wdl`, the anchor and the term share the
      Trainer's single penalty hook through `sibling.PenaltyChain` and add. The
      anchor reads the root batch only.
    - `--value-rows-per-game` masks the ROOT WDL term only. Sibling pairs come from
      any row of the batch whatever R is, so R does not limit the sibling value
      gradient.
    - Refused with `--accum-steps > 1` (the term is a per-micro-batch mean, the
      anchor's reason) and with `--sample-with-replacement` (served rows are not
      recorded).
    - `--sibling-dir`, or a non-default `--sibling-rows`, `--sibling-chunk-pairs`,
      `--sibling-unit` or `--sibling-loss` / `--sibling-order-*`, with `--w-sibling 0` is refused,
      because it would be ignored.
  - **Take-effect record.** The train summary's `sibling` block holds:
    - pairs, steps, the per-step (pairs, loss) log and beside it `per_step_detail`
      (`per_step_detail_fields`: active pairs and child positions forwarded per step;
      `roots` mode adds the roots trained, i.e. roots with at least one pair at
      |dq| ≥ t, whereas `--sibling-rows` counts roots that carry a list; steps restored
      from a snapshot written before the field hold `null`), `mean_weighted_loss` (the
      form-neutral key: Huber under `diff`, the ranking loss under `order`; in
      `roots` mode the mean per-step term value), the older `mean_weighted_huber`
      (kept for diff-era readers; `null` in `roots` mode), the loss form with its
      margin and threshold, `chunk_pairs` and `chunk_segments`, `active_pairs`,
      and `child_positions` / `child_positions_per_step` (counted from
      `child_positions_from_step`: a snapshot from before the field counts from its
      restore); `roots` mode adds `roots`;
    - the hold-out probe, before and after the phase. `pairs` mode: up to 1,024
      hold-out pairs of the newest generation, with mean |Δv − dq| and `sign_agree`
      (the rate at which the net orders a pair with |dq| ≥ t as the search does).
      `roots` mode: up to 128 hold-out roots (`probe_roots`), every pair among
      their children with |dq| ≥ t, with the same two numbers;
    - K, min visits, and every sidecar's manifest and per-file sha256.
    - The manifest's inputs carry `sibling_gen_<g>`.
  - **Snapshot resume.** When the term is on, the resume key also hashes every
    generation's sidecar manifest, so a different sidecar re-materialised at the
    same `--sibling-dir` restarts the phase instead of resuming.
    `--sibling-unit`, `--sibling-loss` and `--sibling-order-*` enter the key only at
    a non-default value, so adding them did not change any existing key. With
    `--sibling-loss order` the key also carries the order form's version.
  - **Snapshots written by the #1501-era code.** That code keyed a non-default
    `--sibling-chunk-pairs` and recorded the chunk size in the snapshot's sibling
    state (`chunk_pairs`; its state has no `chunk_segments`, which is how a
    #1501-era snapshot is recognised). At phase start the trainer reads that state
    from the newest snapshot that still has its resume files and rebuilds the
    #1501-era key at the chunk size recorded there and at this run's own:
    - a `diff` phase resumes exactly when its other settings, inputs and batch
      plan are unchanged, at ANY chunk size now (chunking is gradient-equivalent;
      the term's `chunk_segments` start with the recorded size);
    - an `order` phase written under form version 1 is refused at any chunk size,
      with a message naming the snapshot; never deleted;
    - any other #1501-era snapshot (one whose key matches none rebuilt, e.g. the
      phase's settings changed) is also refused, never deleted.
    To start such a phase over, move its `snapshots/` aside.
    `--sibling-chunk-pairs` never enters this code's key: it changes memory, not the update,
    so an interrupted phase can resume at a smaller chunk (the out-of-memory
    recovery). The term records each value with the step it started at
    (`chunk_segments` in its state and summary).
    Adding the three
    `TrainSettings` fields changes `snapshot_resume_key` itself, so an unsealed
    phase started on older code restarts from its first update.
  - **Cost.** At the defaults (128 rows x K 2 = 256 pairs) the term adds 512 child
    positions, forward and backward, to each 512-row batch, in chunks (above). Step
    time on GPU is unmeasured.
    - It also reads the pairs' inputs from the memory-mapped sidecar on the training
      thread: about 0.19 s of host time per batch (measured by the review on the
      pilot sidecar).
    - A background reader would hide that read. The batch plan is fixed in advance,
      so the next batch's pairs are known one step early. It is worth building only
      if a measured GPU step is short enough for 0.19 s to matter (for example,
      under about 1 s per step). Not built.
  - **Default off is bit-identical to main.** A tiny phase trained with the default
    settings on main 918785204 and on this branch gives the same weights sha256,
    the same losses and the same `presented.npz`. Absent the flag, nothing is
    attached to the penalty hook. Pinned in `run_config.json`; a run pinned before
    the flag resumes at 0.

- **`--value-head-lr-mult M`** (default 1 = off; `0 < M <= 1`) makes the WDL value
  head take steps M times the size it takes today, while the trunk and the policy
  heads train as before.
  - **Why the loss weight cannot do it.** Lowering `--w-wdl` scales the value
    gradient, but Adam-family optimizers (NAdamW, the AdamW branch of Muon /
    Aurora) divide each parameter's step by its own gradient scale. For a
    parameter that only the value loss reaches, a smaller loss gives the same step.
    (The value share of the trunk's gradient does shrink.)
  - **What it does.** A step pre-hook on the trainer's optimizer copies the head's
    parameters, and a post-hook sets each one to `old + M × (new − old)`. The
    head's whole update is then M times what the optimizer computed from the
    clipped gradient, at every update, warmup and any schedule included. That
    covers the adaptive step and the decoupled weight decay, so the decay is scaled
    consistently with the step. Where the update is linear in the learning rate
    and the optimizer's state does not depend on it, this equals training the head
    at `M × lr` with the same decay coefficient. That holds for AdamW / NAdamW, both
    Muon / Aurora branches and SOAP. The optimizer is not touched: its moments,
    step counts and param-group layout are what they would be without the flag. A
    checkpoint is interchangeable with one trained without it, and
    `--optimizer-state continue` from a phase trained without the flag (a mid-run
    switch, or a shadow retrain of one generation) restores the moments exactly. At
    M = 1 nothing is installed, so training is bit-identical to a run without the
    flag (`tests/test_simple_rl_value_head_lr.py`).
  - **Which parameters.** The WDL head's own modules, `ChessNet.value_wdl`
    (`TinyNet.wdl`): six tensors, about 1.08 M elements at trunk width 256. The
    simple loop trains two outputs with a non-zero weight by default: `wdl` (also
    read by the sibling term and the KL-WDL anchor) and `policy_own`; with the
    auxiliary weights on (see Auxiliary targets) also `policy_soft`, `policy_future`
    and `moves_left`, none of which reads `value_wdl`. Of the parameters those
    outputs reach, these six are exactly the ones only `wdl` reaches. The tests
    check this by autograd from every output on the scratch `s256x8` net, the
    production config and the tiny test config.
    - The auxiliary value heads' own modules (`value_sf_eval`, the categorical
      projection) are not scaled.
    - On a net with `categorical_head_coupled` (the `s256x8` scratch net is one),
      the categorical output reads `value_wdl`'s hidden layer, so it reaches
      `token_proj` and `net.0`. Its output therefore moves with the scaled stem.
      The simple loop trains it with weight 0, so no other gradient moves those
      tensors. Training a coupled categorical head with a non-zero weight while
      M < 1 is refused.
    - The scale applies to every gradient the head gets, including from
      `--w-sibling` and `--kl-wdl`. It is refused when none of `--w-wdl`,
      `--w-sibling` and `--kl-wdl` is positive (it would be ignored).
    - **Under `--optimizer muon` / `aurora`** the head sits in the auxiliary AdamW
      groups for every current `--matrix-optimizer-scope`: each scope selects only
      `blocks.` tensors. The multiplier therefore acts on an AdamW-style step
      there. The orthogonalised branch is also linear in lr, checked by a unit test
      on a synthetic matrix, but no current configuration routes the head through
      it.
  - **How to read that it took effect.** The train summary, the manifest's
    `config.realised` and each snapshot's `metrics.json` carry `value_head_lr`.
    It holds:
    - `mult` and `applied`;
    - the head's parameter and element counts (the classification);
    - with the scale on, `scaled_tensors` and `scaled_numel`, read off the hook
      object itself. The phase refuses to seal if they differ from the
      classification;
    - the param groups that hold the head, with the head's effective rate, group lr
      × M, at the schedule's peak (`peak_effective_lr`) and at the moment of
      recording (`final_effective_lr`). In the summary the latter is the end of the
      phase, after any warmup or cosine, not the peak;
    - `steps_scaled`;
    - `realised_step_ratio`: sqrt(sum of squared applied head steps / sum of
      squared computed head steps) over the phase. It should read M up to float
      rounding.

    Under the exact-once schedule the phase also refuses to seal unless the hooks
    ran on every update. The counters are kept across a snapshot resume. At M = 1
    the block is still written (`applied: false`); only the weights, optimizer and
    resume state are guaranteed unchanged.
  - Pinned in `run_config.json`. A run pinned before the flag resumes at 1;
    changing it needs `--allow-config-change`. It enters the snapshot resume key
    only when it is not 1, so existing keys are unchanged. Cost: one copy of the
    head, about 4 MB at `s256x8`, and a few elementwise operations per update.

- **`--weight-average {off,tail,ema}`** (default off): the averaged weights play, the
  raw weights train. Code: `chess_anti_engine/simple_rl/weight_average.py`; tests:
  `tests/test_simple_rl_weight_average.py`.
  - **What it does.** A step post-hook on the trainer's optimizer updates a float64
    average of the weights after every optimizer update. It only reads the weights,
    so it works unchanged under every `--optimizer` (NAdamW, Muon, Aurora, SOAP).
    It is registered after the `--value-head-lr-mult` hooks, so it reads the
    weights those hooks left.
    - `tail`: the uniform mean of the weights after updates `ceil(F × planned)` (at
      least 1) through the phase's last update, the final included, with
      F = `--weight-average-tail-start` (default 0, in [0, 1)). At the default it
      averages every update of the phase uniformly. It starts again
      every phase.
    - `ema`: an accumulator `m ← D·m + (1 − D)·w` after every update, with
      D = `--weight-average-decay` (default 0.99, in (0, 1)). The accumulator starts
      at zero when the EMA begins, and the published average is `m / (1 − Dⁿ)`, where
      n counts the updates since the EMA began (Adam's bias correction).
      - So the average weights only post-step weights. An EMA started from the
        phase-start weights would keep Dⁿ of them: 27.7 % at D = 0.996 over 320
        updates, which in a from-scratch run is random init. The record's
        `start_share` is 0.
      - A phase continues the previous phase's uncorrected accumulator and its
        update count (`weight_average_state.pt`, float64, checked against its seal).
        A carried average is therefore exactly the exponential average over every
        update since the EMA began.
      - The EMA begins afresh when the previous phase did not run `ema` (generation
        1, or a mid-run switch).
      - A carried state made under another decay is refused. If the run adopted the
        decay change through `--allow-config-change` (`run_config.json` records it),
        the EMA restarts, and the record's `restarted_from` names the state it
        dropped.
      - A state written before the bias correction is refused, not continued.
    - Every floating-point parameter and buffer is averaged, tied tensors once (by
      storage); non-float buffers take the final value. A model with batch-norm-style
      running statistics is refused: there is no recalibration, and the loop's nets
      have none (checked on the tiny and `s256x8` configs).
    - Each knob is refused when its mode would ignore it.
  - **Files.** `train/model.pt` is unchanged: the raw final weights with their
    optimizer state, which the next generation's training restores. The average is
    `train/model_avg.pt`, weights and `arch` only, the snapshot format, so
    `scripts/arena_standard.py --candidate .../model_avg.pt` and the collect load it.
    `ema` also writes `train/weight_average_state.pt`.
  - **Who reads which file.** One resolver, `weight_average.playing_output` (the
    loop's `playing_model`), names a generation's playing weights. It reads the
    generation's sealed train manifest: `model_avg.pt` when that phase averaged,
    else `model.pt` (generation 0: its init model). The decision comes from the
    record, not the current flags. The next generation's collect, both arena
    matches (candidate and previous) and the `playing_weights` path the train stage
    prints all use it. Training uses `sealed_model`, which always names the raw
    `model.pt`.
  - **Lineage.** `verify_stage` refuses a sealed stage that read the other file. The
    collect's `checkpoint` and the arena's `candidate` / `previous` must be the
    producing generation's playing weights. A train stage's `init_checkpoint` /
    `prev_trainer_checkpoint` must be the raw `model.pt`. An input whose producer is
    not sealed in this run is not judged, for example a retarget or union output's
    upstream.
  - **How to read that it took effect.** With averaging on, the train summary, the
    manifest's `config.realised` and each snapshot's `metrics.json` carry
    `weight_average`:
    - `mode` and its parameter;
    - `points`, `first_update` and `last_update`, counted by the hook itself, and
      `steps_seen`. Under the exact-once schedule the phase refuses to seal unless
      `steps_seen` equals the planned updates;
    - `sha256` of `model_avg.pt`;
    - `heldout_raw` and `heldout_average`: held-out policy CE and value NLL of both
      weights. The average is read back through the arena's checkpoint loader;
    - `l2_raw_to_average` and `raw_l2_norm`;
    - for `ema`, `initialised_from` (`zero_bias_corrected` or `carried_state`),
      `carried_from` / `restarted_from`, `total_updates` (updates since the EMA
      began), `bias_correction` (1 − Dⁿ), `start_share` (0) and `effective_points`
      (Kish's effective sample size of the average's weights).

    The manifest seals `model_avg` (and `weight_average_state`) as outputs, and the
    carried state as the input `weight_average_carried`. A collect's manifest input
    `checkpoint` holds the sha256 of the file it played.
  - **Off is unchanged.** With averaging off nothing is attached, no file is
    written, and the three settings are left out of the manifest and the resume
    key.
    - Two train phases (fresh, then `--optimizer-state continue`) on the test
      generations, one CPU thread, main 8b899af against this branch: every tensor and
      field of `model.pt` is equal, `presented.npz` is byte-identical, and so are
      `metrics.json` and the manifest. Wall clocks, git identity, paths and the
      sha256 of `.pt` files are set aside. `torch.save` bytes differ between
      processes even on main, so a cross-process sha256 cannot show this.
    - With `tail` or `ema` on, the same comparison holds once the added keys and
      files are removed.
    - Within one process, the test compares sha256 directly: the off and on runs'
      `model.pt` and `presented.npz` are byte-identical.
  - **Which net the tripwires read.** The train stage's held-out readings
    (`heldout_before` / `heldout_after`) and the eval stage's `policy_entropy`
    tripwire, which reads `heldout_after`, are the raw weights'. The tripwire guards
    training itself (a policy collapsing under the optimizer), and the raw weights
    are what the next phase continues from. The average is a smoothing of those
    weights and cannot collapse unless they do. The playing weights' own reading is
    `weight_average.heldout_average`, beside it. `scripts/rl_audit_score.py`'s
    `snapshot_candidates` likewise scores only raw snapshots and the raw final
    `model.pt`; it is a research tool, deliberately untouched here, so a dose choice
    made with it does not see the weights that play.
  - Pinned in `run_config.json`. A run pinned before the flags resumes at off.
    Changing them needs `--allow-config-change` and applies from the next train
    stage. The generation it trains plays its average; earlier generations keep
    playing what their records say. A snapshot resume restores the running average
    (for `ema`, the accumulator and its update count). A mid-phase `ema` snapshot
    written before the bias correction has no count and is refused with that cause;
    redo the phase. The resume key changes only with averaging on (and, for `ema`, with the carried
    state's sha256).
  - **Why not the Trainer's SWA.** `Trainer` has an `AveragedModel` behind
    `swa_start` (the simple loop passes −1). It does not give these semantics: its
    window is counted in global steps, not as a fraction of a phase, and never
    resets; it has no EMA mode or carry; it keeps its average inside the trainer
    checkpoint, which would change `model.pt` and the restore; and it averages in
    float32, parameters only.
  - **Cost.** One float64 copy of the weights on the training device (128 MB at
    `s256x8`'s 16.0 M parameters), plus the same on the CPU in each snapshot's resume
    state. `ema` also writes it to `weight_average_state.pt`. Per update, `tail` does
    one in-place add per tensor and `ema` a multiply and an add, over 271 tensors at
    `s256x8`. Measured on CPU (2 threads), not on GPU:
    - `s256x8`: 17 ms (`tail`) and 24 ms (`ema`) per update;
    - the 3.3 M-parameter test net at batch 8: a train step of 25.3 ms became 27.0 ms
      (`tail`) and 30.0 ms (`ema`).

    The work is memory-bound: about 20 bytes per parameter per update for `tail` and
    36 for `ema`, so 0.3–0.6 GB at `s256x8`. On a GPU with about 1.8 TB/s that is
    roughly 0.2–0.35 ms, plus 271–542 small asynchronous kernel launches.
    `torch._foreach_*` gives no saving here, because the mixed float64/float32 lists
    take its per-tensor path; it measured the same on CPU.

- **Row loading is streamed into preallocated arrays.** `load_window` loads only the
  keys the loss and the configured target source read (`TRAIN_KEYS` plus
  `target_source_keys(settings)`: survivor-Q value adds 2–4 small columns, the actor
  prior mix adds the two float32 1858-wide root arrays), and fills the train and
  held-out arrays shard by shard, so no full extra copy ever exists. Measured peak
  (banked under `rl-claude-20261119/loader-ram/`): about 28 KiB per row plus one
  decoded shard, against about 142 KiB per row before. A 758k-row generation peaks at
  about 20 GiB, 2M rows at about 54 GiB; the actor prior mix costs about 49 KiB per
  row. The output is value- and dtype-identical to the old loader
  (`tests/test_simple_rl_loader_identity.py`).
- `--optimizer-state fresh` (default) builds a new optimizer each generation. With
  `--warmup-steps 0`, its first Adam steps are full size regardless of gradient
  magnitude.
  The 2026-11-20 GPU smoke's first phase (46 policy-only updates at LR 3e-6 from
  the SL base, value head exactly frozen) moved the probe set a lot. Two readings
  exist, from different instruments:
  - the in-run `probe_vs_previous` (all 622 probe rows, GPU fp32): mean |ΔQ| 0.295,
    KL 0.148;
  - a CPU fp32 recheck on the first 256 probe rows: |ΔQ| 0.212, KL 0.237, 10.5% of
    top-1 moves changed.

  That drift is **not** an optimizer-start effect. The same fresh optimizer, warmup
  0 and LR 3e-6, run through this trainer on F12's cycle-1 rows, moves the same
  probe by |ΔQ| 0.018 and KL 0.030. The P1 harness reads 0.016 for the same update.
  Warmup does not remove the smoke's drift either: 46 warmup steps give |ΔQ| 0.357.
  Starting from the SL base's own optimizer state gives 0.249. The cause was the
  smoke's collected rows (see the collect `--eval-max-batch` note). The diagnostic
  is banked under the operations bank, `rl-claude-20261119/loop-smoke-gpu/optimizer-start/`.
- With `--warmup-start 0` (the default) and `--warmup-steps W > 0`, the first
  update of every fresh-optimizer phase runs at LR 0. Under the exact-once schedule,
  that first batch's rows are consumed without being learned from: one batch per
  phase, measured as an exactly zero first update. The default is unchanged. To
  avoid this, pass `--warmup-start <lr / W>` so the first step already moves. The
  proposed default is `lr / W`.
- `--init-optimizer-state checkpoint` (generation 1 only) starts the first phase
  from the init checkpoint's optimizer state. `--optimizer-state continue` cannot
  reach generation 1: there is no previous phase to continue from. Later
  generations follow `--optimizer-state` (`fresh` builds a fresh optimizer).
  - **Adopted:** every per-parameter state tensor (momentum buffers, Adam first
    and second moments) and the per-parameter step counts.
  - **Not adopted:** the scheduler, the per-group LR (this run's `--lr` schedule
    sets the rate; `initial_lr` is set to the schedule's peak), zclip state and
    the trainer step. They belong to the run that wrote the checkpoint.
  - **Param-group hyperparameters** (every group key except `params`, `lr`,
    `initial_lr` and SODA's step: weight decay, betas, eps, the Aurora polar
    knobs, ...) are replaced wholesale by `Optimizer.load_state_dict`. Each one is
    compared against this run's configured value. Any difference is REFUSED,
    listing every differing key with both values, unless you pick one:
    `--reapply-optimizer-hparams` uses the configured values;
    `--adopt-checkpoint-optimizer-hparams` keeps the checkpoint's (for example
    the SL base's polar knobs). The choice and the realised values of every group
    key are recorded (`optimizer_from_init_checkpoint`, `realised_optimizer`).

  Refused before anything is pinned or collected: a random init (no moments), a
  checkpoint with no optimizer state, or a state written by a different optimizer
  than `--optimizer` (read from the header). A parameter layout that differs (the
  `--matrix-optimizer-scope`) is refused when generation 1 trains.
  `--matrix-optimizer-scope` is a closed choice and is refused with an optimizer
  that does not read it (anything but Aurora, Muon or SOAP, unless
  `weight_decay_mode` is soda).

  The SL base was trained with Aurora on the `mlp_out` matrix scope: 48 matrices,
  matrix LR ×20, auxiliary AdamW betas (0.9, 0.95), eps 1e-8, polar knobs
  `polar_express` / 8 steps / fp16 / pp_beta 0.25 / pp_iterations 3. It was saved
  at step 680,276, with LR 6e-5 on the matrices and 3e-6 on the rest. Reproducing
  it needs `--optimizer aurora --matrix-optimizer-scope mlp_out`, plus one of the
  two group-hyperparameter choices, because its polar knobs are not the Trainer's
  defaults. With the default `nadamw` the phase is refused.
  `continue` restores the previous generation's optimizer, scheduler and step, so
  warmup happens once. The restore also brings the checkpoint's peak LR and LR
  floor, and every param-group key. A different `--lr` / `--lr-floor` is REFUSED
  unless `--reapply-optimizer-hparams` re-applies it (schedule phase kept). A
  param-group key difference follows the same refuse / reapply / adopt rule as
  above, so a run that adopted the SL base's knobs at generation 1 keeps them
  under `continue`. The values realised after the phase's steps, read off the
  param groups and scheduler, are recorded in the train manifest
  (`config.realised.optimizer`) and in `metrics.json`.
- Every batch of the exact-once schedule gives each row the coefficient
  1 / batch size: the short final batch is scaled by rows / batch size rather
  than averaged over its own rows. A non-finite gradient fails the phase (the
  stage is redone whole) instead of skipping an update whose rows were already
  consumed.
- `--lr-floor` defaults to `--lr` (flat after warmup).
- **Reproducing the SL base's optimizer setup on a FRESH optimizer:**
  `--optimizer aurora --optimizer-hparams-source init-checkpoint`. Every Aurora
  knob, the matrix LR multiplier, both weight decays, the clip mode
  (`--grad-clip`, zclip on the SL base) and the matrix scope are read from the
  init checkpoint's saved optimizer (the gen-0 copy once sealed). The scope is
  derived from the checkpoint's `opt_param_names` manifest: the one canonical
  scope whose filter selects exactly its matrix groups (`mlp_out` for the SL
  base). An explicit `--matrix-optimizer-scope` that builds a different split is
  refused. At train time the BUILT groups' parameter names and sizes must equal
  the checkpoint's, group by group, or the phase is refused
  (`config.realised.optimizer.built_split_matches_init_checkpoint`). An explicit
  knob (`--matrix-lr-multiplier`, `--matrix-weight-decay`, `--aux-weight-decay`,
  `--aurora-pp-iterations`, `--aurora-pp-beta`, `--aurora-polar-steps`,
  `--aurora-polar-method`, `--aurora-polar-dtype`, `--zclip-max-norm`) wins and
  is recorded under `optimizer_hparams_resolved.explicit`. `--lr` is the
  AdamW groups' rate and the matrix group runs at `--lr` × the multiplier.
  The SL base STARTED at `--lr 3e-5` (matrices 6e-4) and ENDED at 3e-6
  (matrices 6e-5); its saved groups are the end values. The train manifest
  records the realised group table, `zclip_initialized` and `zclip_buffer_len`
  at phase end (zclip does nothing before its 25 warm-up norms, so those two
  fields are the direct evidence it clipped).
- `--lr-schedule cosine-phase` decays each phase from `--lr` to `--lr-floor`
  over its planned optimizer updates, restarted each phase. The floor is per
  group: `--lr-floor` × group base / `--lr`, so the matrix group keeps its ×20
  ratio throughout (6e-4 → 6e-5 for `--lr 3e-5 --lr-floor 3e-6`). The Trainer
  steps the scheduler after each update from the update count, so updates 0 and
  1 both run at the peak and the last update sits one position short of the
  floor. It needs fresh optimizer state and the exact-once schedule. `flat`
  (the default) keeps the peak. A phase resumed from a snapshot continues the
  same cosine.
- `--kl-policy` / `--kl-wdl` add KL(reference‖student) on legal-move policy and on
  WDL; the reference defaults to generation 0 (`--kl-reference`).
- Value target: `--value-outcome-weight a --value-search-weight b` trains WDL on
  `a/(a+b)` × game outcome + `b/(a+b)` × search value. The search value is, by
  default (`--value-search-source survivor_q`), the survivor's completed Q `q`
  turned into a WDL: with draw `d` from `--value-draw-source` (`net`: the raw
  net's root draw probability; `zero`: 0), d is clipped to `1 - |q|`, then
  `W = (1 - d + q)/2`, `D = d`, `L = (1 - d - q)/2`, so W - L = q exactly. It is
  never the root-node average. Rows without a usable survivor Q (exact-shortcut rows,
  which carry no root statistics, or a survivor outside the searched support) keep the shard's stored `search_wdl`,
  whose draw also comes from the raw net's root draw (`mcts/_mcts_tree.c`); the
  counts are in `metrics.json` under `targets`. `--value-search-source
  stored_search_wdl` uses the stored field for every row.
- Policy target: `--policy-prior-mix λ` trains on `λ × stored target + (1 - λ) ×
  prior` over legal moves, where the prior is a frozen reference net
  (`--prior-mix-source reference`, `--prior-mix-reference`, default generation 0)
  or the searching net's stored prior (`actor`, which includes `--policy-temp`).
  `--train-target-temp` is applied after the mix, inside the loss
  (`policy_target_temp`). The reference prior is computed once per row on the
  un-mirrored input and mixed in before the Trainer's mirror augmentation, so a
  mirrored row trains on mirror(ref(x)) rather than ref(mirror(x)) -- the same
  convention as the stored search target, which is also searched on the
  un-mirrored position. Measured with the SL base on 512 smoke-run positions:
  mean KL(mirror(ref(x)) ‖ ref(mirror(x))) = 0.0117 nats (p95 0.055), top-1
  agreement 96.5%, mean total variation 0.029.
- `--sl-mix-dir` / `--sl-mix-frac` put exactly `round(frac × batch)` rows of an
  external shard corpus in every full batch (the same proportion, rounded, in the
  short final batch), with their own labels. Corpus rows come from one fixed
  order for the whole run, consumed from a cursor kept in the presentation
  records, so under the exact-once schedule each is used at most once per run
  (under `--sample-with-replacement` SL rows are drawn with replacement too and
  the cursor does not move). An exhausted corpus is an error. Size
  `--sl-mix-max-rows` before the first draw. Once the cursor advances, changing
  the seed, row limit or ordered shard contents can reshuffle already-used rows
  into later batches. The next exact-once phase using the corpus refuses those
  changes even with `--allow-config-change`. A phase with mixing disabled
  leaves the cursor in place. A standalone `train --redo` checks the supervised
  corpus and batch plan before changing the pinned settings or unsealing any
  stages. This costs one additional corpus read on a redo with mixing enabled.
  The train manifest records a SHA-256 digest for
  each corpus shard read and for `probe.npz`. A selected row without a legal
  mask or a required `search_wdl` label causes the phase to fail.
  Under the exact-once schedule the phase's `rows_per_optimizer_step` (in
  `metrics.json`) counts these SL rows together with the run's own rows; records
  written before this change counted the run's own rows only.
