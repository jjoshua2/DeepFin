# SQ · Do per-board halving rounds and the cross-ply leaf cache cut collect time on the GPU, and is the search still the same?

**REGISTERED, NOT launched (2026-12-21).** Four things must hold before launch:
- this record is merged on main after an independent review;
- the pin is main `5b4941eed249b841dfe5a427b3c42635dd1972da` (#2075 merged on #2077), or a later main revision re-pinned with `repin.sh <sha>`;
- VO and its panels have ended;
- the owner has removed the bank's `HOLD` file.

The CPU smoke passed: see [CPU smoke](#cpu-smoke-2026-12-21).

## Question

The successor run collects with VO's line-F search at gumbel target batch 1:
- `q_spread_floor` 2.0, topk 16;
- 100 / 16 simulations, a quarter of the plies searched in full;
- 6 processes of 128 boards;
- `in_tree_twofold`, tree reuse off.

Two default-off levers aim at that collect. Both are bit-identical on CPU with a per-row evaluator:

- **Per-board halving rounds** (#2077, `gumbel_per_board_rounds`). At target batch 1, each board starts its next sequential-halving round as soon as its own visits are back, instead of waiting for the slowest board. The schedule emulation put evaluator calls per search at 77.8 with shared rounds against 42.3 per board, at 128 boards.
- **Cross-ply leaf cache** (#2075, `gumbel_leaf_cache_entries`). Leaves the same network evaluated one or two plies earlier are answered from a cache. On a CPU stub that was 19.9% of leaves under line F's settings at target batch 64, and 17.0% of evaluator rows.

On the GPU, two questions are open:
1. **How much do they save?** That means collect wall time and forward calls. The cache adds a network-identity check to every search, with a host copy of sampled weights. Per-board rounds change batch sizes, and CUDA graphs are captured per batch size, at most 96 of them.
2. **Is the output still right?** On the GPU a row's output can depend on its batch-mates (bf16, one graph per size), so rows are not byte-identical across batch compositions.

## Design

Every cell uses the same inputs, the arm's settings aside:
- one frozen checkpoint;
- line F's recorded collect settings, copied into the bank from VO's F generation 419 manifest;
- the same TRAIN openings (sha256 pinned);
- the same seed.

Each cell is a fresh collect: generation 1 in its own directory. Every cell therefore deals the same openings, in the same order, to the same processes, with the same per-game random streams.

| Arm | Target batch | Halving rounds | Leaf cache | Role |
|---|---:|---|---|---|
| T64 | 64 | shared | off | VO's line F today: shows what batch 1 costs |
| S0 | 1 | shared | off | the control |
| P0 | 1 | per board | off | lever 1 |
| SC | 1 | shared | 16,384 entries (`leaf_cache.DEFAULT_CAPACITY`) | lever 2 |
| PC | 1 | per board | 16,384 entries | both levers |

The cells run in this order:

1. **Warm-up:** `w0-S0`, 768 games. It is excluded from every reading.
2. **Timed cells,** 3,840 games each. That is one production generation: 640 games per process, five per board.
   - Rep 1 runs `T64 S0 P0 SC PC`.
   - Rep 2 runs `PC SC P0 S0 T64`, the reverse order (ABCD DCBA).
3. **Probe,** 768 games per cell (one per board).
   - `r0-S0` plays first, with its journal teed.
   - Then come forced replays of r0-S0's games: `x-S0` (S0 itself), `x-S0h` (S0 at 64 boards per process), `x-P0`, `x-SC`, `x-PC` and `x-T64`.

**Checkpoint.** The launcher's default is VN M-399's `model_avg.pt` (sha256 `308eccae60199308016f605c4b642d6de670d7aac594c2272e855919a9d26b1e`), banked. Once VO has ended, line F's last `model_avg.pt` may be passed instead (`CKPT=<path>`). Either way the file is copied into the bank and pinned by sha256 in the plan, and the run's tag carries it.

**Code.** A detached worktree at the pinned main revision, with native builds, clean. The pin at registration is main `5b4941eed` (#2075 merged on #2077); `repin.sh <sha>` re-pins to a later main revision in one argument, and the plan records the sha. The process count, boards per process, CPU torch threads (the default) and evaluator construction are the collect's own. Collect `games` and the arm's three settings are the only changes; `concurrency` changes too in `x-S0h`.

### Measured per cell

The driver banks raw observations. The reader computes every number from them.

**Time and throughput**
- Collect wall, on the driver's clock around `collect_generation`, split into four phases:
  - startup: up to the last process's first forward;
  - steady state: every process has all its boards occupied, until the first process deals its last opening (its (G − 128)-th finished game);
  - drain: up to the last finished game;
  - seal: merge and manifest.
- Games and rows per second and per hour, overall and in the steady state.

**Evaluator and search**
- Evaluator calls, network forwards (chunks), live rows and the rows the forwards ran. Padded rows are the difference between the last two. All come from the collect's own per-call trace (`CAE_BATCH_TRACE`).
- Searches, `gumbel_eval_batches` (stats `gumbel_leaf_batches`) and evaluator calls per search.
- CUDA-graph counters: captures, replays, and eager fallbacks past 96 shapes or 512 rows.

**Leaf cache**
- Leaves, lookups, hits, inserts, evictions, clears and digest rejects.
- Batches answered wholly by the cache (`cached_batches`) and `leaf_cache_never_hit`.
- Hit share and evaluator rows saved.

**Network identity cost per search** (asked for by the shared-evaluator lane)
- Wall time of `leaf_cache.start_args` (the whole token) and of its element sample.
- The sample's CUDA device-to-host copies, each a host sync.
- Host syncs per search, counted at the two known sites: the completion wait that ends each evaluator call, and the identity copies. Other incidental syncs are not counted.

**Memory**
- Each process's peak CUDA allocator memory, allocated and reserved. The CUDA context is not included.
- The card's peak `memory.used`, sampled every 2 s.
- GPU utilisation and power in the steady state, and peak RSS.

**CPU and other jobs**
- Our CPU: the collect processes and their engines.
- All CPU, from `/proc/stat`. Other jobs' CPU is the difference.
- Load average.
- A scan for foreign GPU processes every 15 s.

### Correctness on the GPU

**Positions.** The probe replays every game of `r0-S0` through the collect's own kill-resume mechanism, `play_batch(forced_prefixes=...)`. For each searched ply, r0-S0's journal supplies:
- the move;
- the full/fast choice;
- the game's random-stream state;
- the resign value.

The ply is then searched again under the replay's settings. Every replay therefore stores rows at the same (game_id, ply) positions as r0-S0.

**Metrics,** against r0-S0, on every matched row with a policy target:
- mean total variation (TV) of the policy target;
- mean KL(r0 ‖ replay);
- the share of rows whose chosen move differs (the sequential-halving survivor, stored as `root_survivor_index`);
- mean |Δ root Q|.

Intervals are 95% game-bootstrap intervals.

**Roles of the replays**
- `x-S0` checks the replay itself. It must hold exactly r0-S0's positions, with no row on one side only. If it does not, no drift is read.
- `x-S0h` is the yardstick. It runs the same search with half the boards per process, so batch compositions and sizes differ. With a per-row evaluator, each lever changes only which rows share a batch, and which rows reach the network at all. Their drift is judged against this one.
- `x-T64` is reported only, because target batch 64 is a different search.

**Tolerance (pre-registered).** A lever's drift is within tolerance if and only if all three hold:
- its mean TV ≤ 1.25 × TV(x-S0h) + 0.001;
- its chosen-move disagreement ≤ 1.25 × disagreement(x-S0h) + 0.005;
- it holds exactly r0-S0's positions.

## Decision rule (pre-registered)

**Cut.** For each lever L in P0, SC and PC, the ratio in rep r is wall(t*r*-L) / wall(t*r*-S0). The cut is 1 − the geometric mean of the two reps' ratios. Each lever gets one verdict:

| Verdict | When |
|---|---|
| **ADOPT** for the successor run | cut ≥ 5%, both reps' ratios < 1, and drift within tolerance |
| **UNREAD** | cut ≥ 5% but the reps disagree in sign; or a deciding cell is missing or failed; or `x-S0` does not reproduce r0-S0's positions; or a deciding cell ran under foreign load with no clean rerun |
| **REJECT** | drift above tolerance |
| **NOT ADOPTED** | cut < 5% |

**What the successor takes.** It takes both levers if PC is ADOPT. Otherwise it takes the ADOPT lever with the larger cut, if any.

**Foreign load.** A timed cell is flagged if a foreign GPU process was seen during it, or if other jobs averaged more than 4 busy cores. A flagged timed cell is played once more, at the end of the plan, and the reading uses the unflagged instance.

**Reported, deciding nothing:**
- evaluator calls, forwards and rows per lever;
- steady-state games per second;
- S0 and each lever against T64: what batch 1 alone costs, and whether the batch-1 package beats today's collect;
- identity cost, host syncs, memory and CPU.

## Machine and safety

The launcher (`launch.sh`) and driver (`speedqual.py`) follow VO's launcher:

- **GPU gate** (`chess_anti_engine.utils.gpu_gate.check`), run at launch and again before every cell. It requires:
  - memory used at or below the idle ceiling (`memory_ceiling`, i.e. `GPU_IDLE_BASELINE` + 512 MiB);
  - utilisation below 10% over 5 samples;
  - no foreign GPU process, by argv or by a `/dev/dxg` holder.
- **CPU check**, run with the gate: 1-minute load ≤ 8, and ≤ 4 busy cores over a 5 s sample.
- **Waiting.** A busy machine is waited for in 60 s polls, 30 times. After that the run stops; it is resumable.
- **VO.** The launcher refuses while VO's launcher lock is held or while a VO driver, generation or panel process is alive. The lock is found as an open descriptor on VO's lock file with a lock line in the holder's `fdinfo`. `/proc/locks` hides that lock, because the `flock` helper that took it has exited.
- **HOLD.** While the bank's `HOLD` file exists the launcher refuses, and a running driver stops before its next cell.
- **Launch.** Detached with `setsid`; one launch at a time (`flock`).
- **Refusals.** The launcher also refuses:
  - a pin that is not on `origin/main`;
  - this record missing from `origin/main`;
  - a pin with local changes;
  - 3.10 extensions that cannot be built fresh.
- **Resuming.** Running the launcher again with the same pin and checkpoint uses the same tag and resumes. Finished cells are kept; an interrupted cell is moved aside whole and played again. A failed collect stops the run; it is not retried blindly.
- **No new command-line words.** No command line holds the loop launcher's name: the driver calls `collect_generation` in-process.

## Deciding command

The bank `SPEED-QUAL-20261221` holds `launch.sh`, `repin.sh`, `scripts/speedqual.py`, `scripts/speedqual_child.py`, `inputs/` and, per run, `runs/<tag>/`. The tag is `gpu-<sha9>-<checkpoint sha8>`.

```sh
"$GPU_PY" -IBu "$BANK/scripts/speedqual.py" read --run "$BANK/runs/$TAG" --out "$BANK/runs/$TAG/readout.json"
```

It prints one `VERDICT` line per lever and writes every metric to `readout.json`.

Script digests at registration (sha256):

| File | sha256 |
|---|---|
| `scripts/speedqual.py` | `60e349c6c075920e083fd5fd7152aba4825f2fba9ac23d490a48f56b6425cdef` |
| `scripts/speedqual_child.py` | `aab74198cba25a3b3201e2aab65397c7636d535b33c20391d7cae4814e5e43b6` |
| `launch.sh` | `09e512474415d925923f45ef911adc1ea8770d4771b11d52a134e0b2e98650ce` |
| `repin.sh` | `3cf1ac0537f194be80cffe94f3540e39da494d1fa8970f44dbe42c8ae3462b78` |

## Recovery

**Nothing persistent changes.** Neither lever changes a default, the live checkout, a run or a manifest outside the bank.

**Cost.** Estimated GPU time is 1.5 to 2.5 hours. That covers ten timed generations at 3,840 games, the warm-up and seven 768-game probe cells. The cost of batch 1 is itself unmeasured, which sets the range.

**Stopping.** To stop, create `HOLD`. The driver finishes the current cell and stops. Stopping the driver's process instead takes its collect children down with it; that cell is played again whole on resume.

## Confounds and limits

- **Scope.** One checkpoint and one host. A per-row CPU evaluator gives bitwise identity, which is the PRs' evidence. On the GPU, the claim is "within the batch-composition noise of the same search".
- **Foreign GPU memory.** WSL2 paging under another job's GPU memory was observed overnight on 2026-12-20/21. The gate keeps it out of every cell start, and the 15 s scan flags it during a cell.
- **One generation's drain.** The timings include the drain of a single generation. Carried games would shorten the drain in every arm.
- **One position set.** The probe replays one 768-game set. Its positions come from S0's own games.
- **Two sync sites.** Host syncs are counted at two sites only.
- **No strength reading.** Strength is not measured: both levers are meant to leave the search unchanged, and the drift tolerance is the guard. Throughput and drift do not establish playing strength.

## CPU smoke (2026-12-21)

**Setup.** The smoke ran on the main pin `5b4941eed`, with the CPU interpreter and profile `smoke`:
- every cell of the plan (18);
- 2 processes of 4 boards;
- 12 games per timed cell and 8 per probe cell, at 16 / 4 simulations;
- the real collect in spawned children, with the instrumentation;
- a tiny random network on the collect's CUDA evaluator class, run on the CPU without graphs. The CPU default evaluator writes no trace.

`smoke-check` passed with no problem.

**Coverage.**
- Every cell has its DONE record, two process records, a trace from both processes, search counters and cache counters.
- Cache arms hit 11.1% of leaves, `leaf_cache_never_hit` stayed empty, and the token was timed at 0.69–0.73 ms a search.
- Cache-off arms never touched the cache.

**Forced replays.**
- Every replay holds exactly r0-S0's 33 positions.
- On the CPU, every lever's replay equals r0-S0 exactly (TV 0, disagreement 0), and so does the half-board replay.
- Target batch 64 does not equal it (TV 0.0041, disagreement 3.0%). So the measure does see a real change of search.

**Counters,** rep 1 (CPU, tiny games):

| Arm | Evaluator calls | Live rows | Rows the forwards ran |
|---|---:|---:|---:|
| S0 | 842 | 9,215 | 16,672 |
| P0 | 739 | 9,215 | 15,024 |
| SC | 833 | 8,734 | 16,240 |
| PC | 730 | 8,734 | 14,592 |
| T64 | 665 | 8,983 | 13,824 |

The search pads leaf batches upstream. Here the cache's 5.2% fewer live rows became only 2.6% fewer forward rows, so the GPU run reads forward rows, not live rows. The 9 fewer calls in SC are its all-hit batches.

**Flags.** Every smoke cell was flagged, for VO's processes and their CPU load. Every verdict therefore read UNREAD, as the rule requires. The other verdict branches were exercised separately on a doctored copy of the smoke run: ADOPT, NOT ADOPTED, REJECT, rep disagreement, and flagged without a rerun.

**Launcher.** The launcher's DRY mode refused for each expected reason:
- `HOLD`;
- this record not on main;
- GPU memory and utilisation;
- VO's launcher lock and processes;
- load.

Smoke timings mean nothing: a tiny net, on the CPU, flagged.
