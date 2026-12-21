# SQ · Do per-board halving rounds and the cross-ply leaf cache cut collect time on the GPU, and is the search still the same?

**REGISTERED, NOT launched (2026-12-21).** Four things must hold before launch:
- this record is merged on main after an independent review;
- the pin is main `5b4941eed249b841dfe5a427b3c42635dd1972da` (#2075 merged on #2077), or a later main revision re-pinned with `repin.sh <sha>`;
- VO and its panels have ended;
- the owner has removed the bank's `HOLD` file.

The CPU smoke passed on the final scripts, and the readout's completeness checks fired on doctored copies of it: see [CPU smoke](#cpu-smoke-2026-12-21).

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
- Evaluator calls, network forwards (chunks), live rows and the rows the forwards ran. Padded rows are the difference between the last two. All come from the collect's own per-call trace (`CAE_BATCH_TRACE`). Per lever, against S0 in the same rep: the calls ratio, the live-row ratio (`rows_ratio`) and the forward-row ratio (`call_rows_ratio`).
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
- The card's `memory.used`: once just before the cell starts (up to 3 tries, 3 s apart, so one transient `nvidia-smi` failure does not leave a permanent gap), then every 2 s during it.
- GPU utilisation and power in the steady state, and peak RSS.

**CPU and other jobs**
- Our CPU: the driver, plus the larger of two counts of its children: the collect processes' own records (with their engines), or the driver's reaped-children usage (which also counts the sampler's `nvidia-smi` calls).
- All CPU, from `/proc/stat`. Other jobs' CPU is the difference.
- Load average.
- A scan for foreign GPU processes every 15 s. This is the gate's own probe, and it sees only processes of the same uid.
- A foreign-memory check, which sees a job of any uid and the Windows side too. It compares the sampled `memory.used` with what the cell's own processes can account for:
  - the pre-cell reading;
  - plus the processes' peak reserved memory;
  - plus 1,024 MiB per CUDA process, for the context and handles outside torch's allocator;
  - plus a 2,048 MiB margin.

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
- `x-S0` checks the replay itself. It must hold exactly r0-S0's positions, with no row on one side only. If it does not, no drift is read. The same holds for `x-S0h` and each lever's replay: a replay that does not hold exactly r0-S0's positions is a replay fault, and its lever reads UNREAD ("replay positions differ"), never a drift verdict.
- `x-S0h` is the yardstick. It runs the same search with half the boards per process, so batch compositions and sizes differ. With a per-row evaluator, each lever changes only which rows share a batch, and which rows reach the network at all. Their drift is judged against this one.
- `x-T64` is the drift gate's **positive control**. Target batch 64 is a known change of the search, so the gate should see it, and the readout reports whether x-T64 exceeds the limits. It never decides a verdict.
  - On the CPU it does: TV 0.0041 and 3.0% disagreement, against limits of 0.001 and 0.5 points at zero noise.
  - If on the GPU x-T64 stays within the limits, the gate could not have seen a change of T64's size. An ADOPT then carries that note, and correctness rests on the CPU bit-equality alone.

**Tolerance (pre-registered).** Given that x-S0, x-S0h and the lever's replay all hold exactly r0-S0's positions, a lever's drift is within tolerance if and only if both hold:
- its mean TV ≤ 1.25 × TV(x-S0h) + 0.001;
- its chosen-move disagreement ≤ 1.25 × disagreement(x-S0h) + 0.005.

## Decision rule (pre-registered)

**Cut.** For each lever L in P0, SC and PC, the ratio in rep r is wall(t*r*-L) / wall(t*r*-S0). The cut is 1 − the geometric mean of the two reps' ratios.

**Deciding cells.** Each lever has two groups of deciding cells:
- **drift:** `r0-S0`, `x-S0`, `x-S0h` and `x-L`;
- **speed:** the instance read of t1-L, t2-L, t1-S0 and t2-S0. For P0 and PC, the per-board check below is part of this group.

**Completeness (pre-registered).** A cell has a gap when any of the following fails.

Every cell:
- it played its planned games;
- there is one process record per collect process, and a trace from each process;
- evaluator calls were traced, and the search counters are present;
- no process recorded an error;
- the manifest's `config.dataclasses.search` shows the arm's `gumbel_target_batch`, `gumbel_per_board_rounds` and `gumbel_leaf_cache_entries`. A field the manifest leaves out means 0, False and 0.

Cache arms:
- hits > 0;
- `leaf_cache_never_hit` is empty;
- clears = 0, because the weights never change within a cell, so a clear means the network token moved;
- the identity token was timed.

Cache-off arms: no leaves reached the cache, and no token was taken.

GPU profile only:
- CUDA-graph counters are present;
- every process has a CUDA memory record;
- cache arms made CUDA identity copies;
- timed cells have GPU samples in the steady state;
- there is a GPU memory reading.

Per-board check: in each rep, P0 made at most 0.97 × S0's evaluator calls per search, and PC at most 0.97 × SC's. This is the observation the lever exists to produce. A ratio above 0.97 is read as "did not take effect": a no-op lever differs from its base only by run-to-run noise.

Why the margin is 3%. A real effect at 128 boards should clear it by a wide margin:
- #2077's schedule emulation (exact against the C schedule on 61 searches) predicts 42.3 against 77.8 calls per search on VN positions at 128 boards, a ratio of 0.54.
- #2077's 8-board CPU collect played the same games in 635 leaf batches instead of 709 (0.90).
- The smoke shows 0.88 at 4 boards per process.
- The effect grows with the board count, because a shared round waits for the slowest board.

The cache case is the realistic failure. On the GPU the evaluator runs graphs under bf16 autocast, which the CPU smoke cannot exercise. Suppose a plain evaluator attribute changes between searches only on that path. It enters the network token, the cache is emptied on every search, and the collect only logs it. The checks above turn that into UNREAD, never NOT ADOPTED.

**Verdicts.** Each lever gets one verdict, taken in this order:

| Verdict | When |
|---|---|
| **UNREAD** | a drift cell is missing or has a gap |
| **UNREAD**: replay positions differ | `x-S0`, `x-S0h` or the lever's replay does not hold exactly r0-S0's positions |
| **REJECT** | drift above tolerance. Drift does not depend on timing, so a timing flag or a speed-cell gap never masks a REJECT; it is reported beside it |
| **UNREAD** | a speed cell is missing or has a gap (including the per-board check); or a speed cell ran under foreign load with no clean rerun; or the cut is ≥ 5% but the reps disagree in sign |
| **ADOPT** for the successor run | cut ≥ 5%, both reps' ratios < 1, drift within tolerance, every deciding cell complete. Carries a note if the positive control x-T64 stayed within the limits |
| **NOT ADOPTED** | cut < 5%, with every deciding cell complete and unflagged |

**What the successor takes.** It takes both levers if PC is ADOPT. Otherwise it takes the ADOPT lever with the larger cut, if any.

**Foreign load.** A cell is flagged in any of three cases:
- the same-uid scan saw a foreign GPU process;
- `memory.used` exceeded what the cell's own processes can account for (see [Measured per cell](#measured-per-cell));
- other jobs averaged more than 4 busy cores.

A flagged timed cell is played once more and the reading uses the unflagged instance. The rerun plays at the end of the plan, outside its ABBA slot, so its ratio does not get the order balancing.

If the warm-up cell `w0-S0` is flagged, the run stops before any timed cell (exit 6). Every timed cell would most likely be flagged too, and the run could only end UNREAD. The next launch plays the warm-up again.

**Reported, deciding nothing:**
- evaluator calls, forwards, live rows and forward rows per lever;
- the positive control x-T64 against the drift limits;
- every completeness gap, including those in cells that decide nothing (`w0-S0`, the T64 cells, x-T64);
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
- **Waiting.**
  - Mid-run, a busy machine is waited for in 60 s polls, 30 times (about 35 min with the checks). After that the run stops; it is resumable.
  - At launch, `WAIT=1` polls the preflight 360 times, 60 s apart. That is about 7 h with the preflights, after which nothing is launched.
- **VO.** The launcher refuses while VO's launcher lock is held or while a VO driver, generation or panel process is alive. The lock is found as an open descriptor on VO's lock file with a lock line in the holder's `fdinfo`. `/proc/locks` hides that lock, because the `flock` helper that took it has exited.
- **HOLD.** While the bank's `HOLD` file exists the launcher refuses, and a running driver stops before its next cell.
- **One run at a time.**
  - The driver takes `runs/run.lock` (`flock`) as its first act and holds it until it exits. If another driver holds it, it exits 7 and touches nothing.
  - The launcher refuses while that lock is held.
  - The launcher keeps its own launch lock until the driver confirms the run lock by writing its pid to `runs/<tag>.pid`.
  - The driver checks `DONE.json` again after its wait for a clean machine, and again before moving a cell aside. A finished cell is never moved aside.
  - No pid is ever signalled.
- **Digests.** The launcher verifies `SHA256SUMS` before anything else. The plan records the four files' sha256, so a resume under changed scripts is refused.
- **Launch.** Detached with `setsid -w`.
  - The 3.10 extensions are built only after the preflight passes, so never beside VO, and never for a refused launch.
  - `DRY=1` writes only `dry/preflight.json`, outside the digest set:
    - it takes no lock: `launch.lock` and `runs/run.lock` are checked read-only, from `/proc`;
    - it runs no `git fetch`, so origin/main is as last fetched;
    - it builds nothing and copies nothing;
    - its preflight runs under the CPU interpreter with `-I -B`.
- **Refusals.** The launcher also refuses:
  - a pin that is not on `origin/main`;
  - this record missing from `origin/main`;
  - a pin with local changes;
  - 3.10 extensions that cannot be built fresh.
- **Resuming.**
  - Running the launcher again with the same pin and checkpoint uses the same tag and resumes. Finished cells are kept.
  - An interrupted cell is moved aside whole and played again.
  - A failed collect stops the run; it is not retried blindly.
  - A flagged warm-up is moved aside and played again.
- **No new command-line words.** No command line holds the loop launcher's name: the driver calls `collect_generation` in-process.

## Deciding command

The bank `SPEED-QUAL-20261221` holds `launch.sh`, `repin.sh`, `scripts/speedqual.py`, `scripts/speedqual_child.py`, `inputs/` and, per run, `runs/<tag>/`. The tag is `gpu-<sha9>-<checkpoint sha8>`.

```sh
"$GPU_PY" -IBu "$BANK/scripts/speedqual.py" read --run "$BANK/runs/$TAG" --out "$BANK/runs/$TAG/readout.json"
```

It prints one `VERDICT` line per lever, the positive control and every completeness gap, and writes every metric to `readout.json`.

Script digests at registration (sha256, as in the bank's `SHA256SUMS`, which the launcher verifies):

| File | sha256 |
|---|---|
| `scripts/speedqual.py` | `995cf3777f53ff4971489ea192585fa4b462eb1af8b5d7d852108a2a917665f1` |
| `scripts/speedqual_child.py` | `aab74198cba25a3b3201e2aab65397c7636d535b33c20391d7cae4814e5e43b6` |
| `launch.sh` | `cd07ef644c121ab22422e6cfe691bcc0ead5e4b41a1fa844c52d5227116350bc` |
| `repin.sh` | `3cf1ac0537f194be80cffe94f3540e39da494d1fa8970f44dbe42c8ae3462b78` |

## Recovery

**Nothing persistent changes.** Neither lever changes a default, the live checkout, a run or a manifest outside the bank.

**Cost.** Estimated GPU time is 1.5 to 2.5 hours. That covers ten timed generations at 3,840 games, the warm-up and seven 768-game probe cells. The cost of batch 1 is itself unmeasured, which sets the range.

**Stopping.** To stop, create `HOLD`. The driver finishes the current cell and stops. Stopping the driver's process instead takes its collect children down with it; that cell is played again whole on resume.

## Confounds and limits

- **Scope.** One checkpoint and one host. A per-row CPU evaluator gives bitwise identity, which is the PRs' evidence. On the GPU, the claim is "within the batch-composition noise of the same search".
- **Foreign GPU memory.** WSL2 paging under another job's GPU memory was observed overnight on 2026-12-20/21.
  - The gate keeps it out of every cell start.
  - During a cell, the 15 s process scan sees only same-uid `/dev/dxg` holders.
  - A job under another uid, or on the Windows side, is caught only by the foreign-memory check. That check allows up to 1,024 MiB per process plus 2,048 MiB of slack, so a smaller foreign allocation passes unflagged.
- **Foreign CPU.** Other jobs' CPU is everything outside our processes' usage, so it also counts kernel-side driver work. If that alone exceeds 4 cores on an idle machine, the warm-up is flagged and the run stops there. The threshold is then a registration change.
- **Reruns.** A rerun plays outside its ABBA slot.
- **One generation's drain.** The timings include the drain of a single generation. Carried games would shorten the drain in every arm.
- **One position set.** The probe replays one 768-game set. Its positions come from S0's own games.
- **Two sync sites.** Host syncs are counted at two sites only.
- **No strength reading.** Strength is not measured: both levers are meant to leave the search unchanged, and the drift tolerance is the guard. Throughput and drift do not establish playing strength.

## CPU smoke (2026-12-21)

**Setup.** The smoke ran on the main pin `5b4941eed`, with the CPU interpreter and profile `smoke`:
- run `s5`, 06:28–06:32, on the registered scripts: `speedqual.py` `995cf377…`, `speedqual_child.py` `aab74198…`, `launch.sh` `cd07ef64…` (the four digests its plan records). The earlier run `s4` (06:00–06:04, on the round-1 `speedqual.py` `d317f29a…`) is kept; the doctored copies of round 1 below are of `s4`;
- every cell of the plan (18);
- 2 processes of 4 boards;
- 12 games per timed cell and 8 per probe cell, at 16 / 4 simulations;
- the real collect in spawned children, with the instrumentation;
- a tiny random network on the collect's CUDA evaluator class, run on the CPU without graphs. The CPU default evaluator writes no trace.

`smoke-check` passed with no problem on `s5` (and on `s4`). It asserts the readout's own completeness list: the same per-cell checks the GPU verdicts use, minus the GPU-only ones. The counters of `s3`, `s4` and `s5` are identical.

**Coverage.**
- Every cell has its DONE record, two process records, a trace from both processes, search counters and cache counters.
- Every manifest shows its arm's three search fields.
- Cache arms hit 11.1% of leaves, with 0 clears, `leaf_cache_never_hit` empty, and the token timed at 0.62–0.77 ms a search.
- Cache-off arms never touched the cache.
- P0 made 4.86 evaluator calls per search against S0's 5.54 (0.878), and PC 4.80 against SC's 5.48 (0.876): inside the 0.97 margin by about 9 points at 4 boards.
- Every cell's pre-cell `nvidia-smi` reading answered at the first try.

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

The search pads leaf batches upstream; the trace counts both live rows and forward rows.
- SC's 481 hits removed 481 live rows (9,215 → 8,734). They removed 432 forward rows (16,672 → 16,240), so about 90% of the saved rows came off the forwards.
- As a share, 5.2% of live rows became 2.6% of forward rows. The share halves because padding is 45% of the forward rows at the smoke's shape (4 boards, 16 simulations).
- Neither ratio carries to 128 boards. The GPU run reports both: `rows_ratio` (live) and `call_rows_ratio` (forward).
- The 9 fewer calls in SC are its all-hit batches.

**Flags.** Every smoke cell was flagged, for VO's processes and their CPU load. Every verdict therefore read UNREAD, as the rule requires.

**Completeness checks on doctored copies (round 1).** Each copy of `s4` is read with the round-1 reader. The script and its output are banked in `smoke/evidence/` (`doctor.py`).

| Copy | P0 | SC | PC |
|---|---|---|---|
| flags cleared (the baseline) | ADOPT | NOT ADOPTED (cut 3.3%) | ADOPT |
| + t1-SC's cache never hit (hits 0, clears 152, never_hit both processes) | ADOPT | **UNREAD**: the three cache gaps named | ADOPT |
| + t1-P0 made exactly t1-S0's calls (5.539 per search each) | **UNREAD**: per-board rounds did not take effect | NOT ADOPTED | ADOPT |
| + t2-PC's manifest shows per-board rounds off | ADOPT | NOT ADOPTED | **UNREAD**: manifest against arm |
| flags kept, x-SC's shards replaced by x-T64's | UNREAD (flagged) | **REJECT**, with "timing also unread: … foreign load" beside it | UNREAD (flagged) |
| flags cleared, read as the gpu profile | UNREAD | UNREAD | UNREAD |

In the last row, the CPU data is refused for 60 GPU-only gaps: no CUDA-graph counters, no CUDA memory records, no CUDA identity copies, and no GPU memory reading.

The registration's first reader decided on timing and drift alone, and this doctoring changes neither. It would therefore have read the cache-never-hit copy as NOT ADOPTED and the equal-calls copy as ADOPT.

**Doctored copies (round 2)**, of `s5`, read with the registered reader (`doctor2.py`, banked). With flags cleared, the baseline reads P0 NOT ADOPTED (cut 3.4%; smoke timings mean nothing), SC NOT ADOPTED and PC ADOPT. Then:

| Copy | P0's calls per search / S0's, both reps | P0 verdict |
|---|---:|---|
| both P0 cells given t1-S0's trace minus one call (a no-op off by noise) | 0.9988 | **UNREAD**: "ratio 0.9988, must be <= 0.97: per-board rounds did not take effect" |
| both P0 cells given t1-S0's trace with every 50th call dropped | 0.9810 | **UNREAD**, the same gap |
| both P0 cells given t1-S0's trace with every 25th call dropped | 0.9608 | NOT ADOPTED (inside the margin: no gap) |
| x-P0's shards replaced by w0-S0's (15 positions matched, 18 of r0-S0's missing) | 0.878 | **UNREAD: replay positions differ** (x-P0: 18 of r0-S0's rows missing, 0 extra), not "drift above tolerance" |

The pre-cell reading was retried with `nvidia-smi` stubbed to fail: two failures, then an answer, was recorded after 3 calls; constant failure returned no reading after 3 calls.

**Foreign-memory check** on a synthetic CUDA cell: 2 processes with 2,000 MiB peak reserved each, and 3,000 MiB in use before the cell, giving a limit of 11,096 MiB. Peaks of 9,000 and 11,096 MiB were not flagged; 11,200 and 30,000 MiB were.

**One run at a time.**
- A second smoke driver, started while `s4` ran, exited 7 ("another driver holds …/smoke/runs/run.lock") and created nothing.
- With `runs/run.lock` held, a gpu-profile driver exited 7 and created nothing. The DRY launcher reported the holder without taking the lock: its preflight listed "a driver (pid …) holds runs/run.lock" (run `sq_drydemo.sh`, banked; the round-1 launcher refused the same way with exit 1, but by taking the lock).

**DRY writes only `dry/preflight.json`.** A snapshot of the whole bank (path, size, mtime), the pin's `FETCH_HEAD` and the pin's status, taken before and after two DRY launches (one with the run lock held, one with it free), differs in `dry/preflight.json` alone. `launch.lock` is untouched, and nothing is fetched (`"fetched": false`).

**Launcher.** DRY mode on the registered `launch.sh` passed the `SHA256SUMS` check and wrote `dry/preflight.json`. Its preflight then refused for each expected reason (figures from 06:06; the two DRY runs at 06:33 refused on the same grounds, utilisation aside in the second):
- `HOLD`;
- this record not on main;
- GPU memory (9,044 MiB > 4,608) and utilisation (95%);
- VO's launcher lock and processes;
- load (12.8) and busy cores (10.6).

Smoke timings mean nothing: a tiny net, on the CPU, flagged.
