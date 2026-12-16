# VTP · Does repeating four learned blocks earn back its cost in self-play?

**Conditional registration for 2026-12-16.** One short, private comparison after [VHD](2026-12-15-rl-scratch-gumbel-vhd-head-step.md), [VCP](2026-12-15-rl-scratch-gumbel-vcp-cumulative-progress.md) and [selective width timing](2026-12-15-rl-scratch-width-timing.md). No queue entry, production change, learning-rate search or automatic successor.

## Hypothesis

At equal elapsed time for data generation and learning, a second pass through the same middle four blocks can improve both external match scores despite fewer self-play games per hour. [VGR](2026-12-13-rl-scratch-gumbel-vgr-depth-growth.md) left a comparison with four additional independent blocks unresolved. The [routing screen](2026-12-15-rl-scratch-tied-routing.md) measured a frozen intervention. Here the repeated computation has a trainable coefficient and also changes the games the agent produces. The single intervention includes the tied repeat and its scalar. This cannot separate their contributions or establish a benefit for adaptive inference.

## Fork

Use VHD's newest sealed main-line checkpoint B and its actual rate 0.00025. If VHD T earns HELPS at both depths take T at B = 223 + K, multiplier 0.5. Otherwise on a readable panel take Q at B = 223 + N from VHD M, multiplier 0.25. Never take a surplus checkpoint. Require the independent VHD audit to verify the exact rule and selected lineage. The M and T names below are local to VTP.

- **M** continues s256x8 in a private copy. **T** uses the same eight blocks, visits 0,1,2,3,4,5,2,3,4,5,6,7 in that order and adds one scalar. Let h be the output of block 5 on the first pass. Send h + g × (repeat(h) − h) into block 6. Initialize g at zero and execute both passes on every input. Use the repeated route in collection, training and evaluation. No exit policy.
- [Preparation](../../scripts/tied_prepare.py) copies manifests, game logs, historical shard metadata and presentation history for both lines, the probe and complete boundary generation. Keep the T source trainer separately. Use the sealed [converter](../../scripts/convert_tied_checkpoint.py) from #1979 with two passes. Carry optimizer state by parameter identity and continue the uncorrected EMA with its update count. Initialize new state only for the gate. Keep the inherited ledger and mark the conversion explicitly.
- Both arms use the same clean merged revision and six native modules, each built for both interpreters. Q223's sealed recipe fixes six processes, 3,840 games per generation, 100 simulations on stored plies, 16 on fast plies, the same seeds and opening cursor, Syzygy pair, two-generation replay, NAdamW and EMA decay 0.996. Keep the inherited holdout and once-per-window presentation rule. Use averaged weights to play, raw weights to train. Recreate both opening cursors and check the scheduled list and each worker’s game identities. Preserve the per-book pass seeds added by the new reader when it imports the original cursor. No per-generation arena. A common producer upgrade from VHD limits cross-study comparisons.

## Runtime amendment before entry

A CPU rehearsal using a worktree built for CPython 3.10 alone stopped in the legacy repetition-plane check. The CPU converter and offline actor replay both construct the model. They need the 3.13 extensions even when the GPU work uses 3.10. Build all six modules for both versions in the same clean worktree. Verify the extension file set, record identities, build settings, compiled inputs and digests for both before issuing the permit. The launcher checks both sets again before dispatch. Use the merge that includes this correction. No attempt was claimed or started. The intervention, clocks, budget and decision rule stay fixed.

## Entry, scheduling and recovery

The coordinator checks the merged head and non-author review, confirms no bank driver, GPU job or waiter remains, checks CPU and native build evidence, and records the exact permit digest outside the run. A verified VHD and supplemental admission audit are mandatory. Require a verified result or documented prior ineligibility for each earlier optional panel. A failed panel, unverified predecessor, open attempt or missing evidence blocks launch. The permit binds the coordinator's attestations and their files. The program does not query the remote or certify these external decisions.

Use the [supervisor](../../scripts/tied_control.py) once. Set ROOT to a clean, detached worktree at the registered merge. Use absolute paths, CPython 3.13 with CPU-only PyTorch for CPU_PY and the dedicated CPython 3.10 training interpreter for GPU children. No inherited gate flags, allow flags or device masks. PERMIT is a private JSON file with these fields.

| Field | Content |
|---|---|
| run, bank | New directory named VTP-20261216 outside the original bank and source tree, and original bank root |
| revision, native | Full merged revision and the map returned by scripts.tied_control.native_inventory(ROOT), containing SHA256 for twelve relative extension paths and their twelve build records |
| gpu_python | Absolute producer interpreter path |
| audit_sha256 | External SHA256 of analysis_vhd_verdict_20261216/SHA256SUMS in the bank |
| prior | Keys VHD1, VCP and width. Each records state (verified or, for VCP and width only, ineligible), file (absolute evidence path) and sha256 |

From private scratch, with PERMIT_SHA supplied separately, start only as follows.

```sh
"$CPU_PY" -IB "$ROOT/scripts/tied_control.py" run --permit "$PERMIT" --sha256 "$PERMIT_SHA"
```

Freeze N at claim time. Require 40 GiB free and at least 6.5 h until **2026-12-16 22:00 EST**. Use N = 12 with at least 7.5 h and N = 8 otherwise. Expect about 2–3.6 h for both lines at 8–9 min per control generation and about 3–4 h for 64 cells. These are planning estimates. The tied route may be slower. Keep at least 20 GiB available RAM and over 12 GiB free storage on dispatch. Check stop and pause markers, clock continuity, a 10 GiB disk floor and the deadline during child execution. Reserve more than 1,200 s before each generation and 600 s before each match. On stop, HUP, INT, TERM or approaching deadline, terminate only the supervised child group. A lost host or uncatchable supervisor exit needs an independent check for surviving children. An absent end seal prevents a verdict or retry.

Each [generation](../../scripts/rl_tied_phase.py) and [match](../../scripts/bt4_node_odds_match.py) must pass the ordinary full GPU gate afresh. No gate inheritance across jobs. The VLR/VHD spacing amendment is scoped to its two drivers. Retry only an explicit pre-execution exit 8 without output, at most three retries with 20 s waits. A failed child after admission, missing exit, invalid clock, partial generation or invalid cell ends this attempt. Preserve every partial and log. No restart, deletion, target reduction, replacement rung or extension. A missed entry window is unrun. A stop or incomplete attempt is UNREAD.

Count each successful generation from immediately before starting its child to observed exit using monotonic time. Include startup, gate and in-child validation. Record refused attempts separately. This measures elapsed job time, with host work and contention included. It cannot recover GPU kernel occupancy. Exclude outer validation, gaps, refusal waits, preparation and matches from the time comparison. Start the open line with lower cumulative elapsed time, ties M. M stops at N. Stop T once M has closed and T reaches M's final time, or at floor(5N/4).

Choose the T prefix K closest in elapsed time to M, ties earlier. Keep at most one surplus generation, outside the pools. If T ends short of target at the cap, K < 4, the selected gap exceeds 5% of M, or any of the four selected T actor gates has magnitude below 0.0001, read UNREAD without matches. The gate threshold is a minimum activity check. It cannot establish useful computation.

[Generation checks](../../scripts/tied_phase_checks.py) bind the actual producer, settings, raw games, seeds, replay, EMA, optimizer, step continuity and WDL step ratio. Require both raw and averaged T gates finite and nonzero. Check a finite positive second moment and the new optimizer slot clock against cumulative updates since conversion. Reconstruct each average from its carry and check block visits on a CPU forward. Require stored share in [0.235, 0.265], resignations in [15%, 90%] of games and playthrough in [6%, 14%] of triggers. Count a played-through trigger as wrong whenever that side did not lose. Halt the comparison if the cumulative Wilson lower bound for either line exceeds 2.5% (z = 1.96), including any surplus.

## Deciding yardstick

For each depth take VHD's independently audited rung on the [calibrated ladder](2026-12-14-stockfish-ladder-spacing-above-e2500.md). Keep the same Stockfish binary, Syzygy paths for both players, threefold adjudication, training-shape Gumbel search and opening seed. Run all 64 [cells](../../scripts/tied_matches.py) fresh. Compare each line's last four selected averages in increasing order. In block j = 0,1,2,3 use Ladder 3 chunks 2j, 2j+1, 2j+8 and 2j+9 at 100 then 256 simulations, M then T within each chunk. Each chunk has 100 openings with colors reversed. This gives 1,600 pairs per depth per line and 12,800 games total.

After exit zero, retain END_SHA from the supervisor's detached end seal. The only deciding command is

```sh
"$CPU_PY" -IB "$ROOT/scripts/tied_control.py" verify --permit "$PERMIT" --sha256 "$PERMIT_SHA" --end-sha256 "$END_SHA"
```

Require a complete replay of the schedule and seals. An error gives UNREAD. Score a 600-ply cap as a draw. Average colors within opening. In each 400-pair block transform each line's mean p to 400 log10(p / (1 − p)) and subtract M from T. Give each block weight 1/4. Estimate the paired standard error in a block from the sample standard deviation of the opening-wise difference of linearized scores divided by 20. The score contribution for x is 400(x − p) / (ln(10) p(1 − p)). Combine the four standard errors in quadrature divided by four and use estimate ± 1.96 SE. Require each block score in [0.10, 0.90] with varying opening scores, and each line's depth mean in [0.25, 0.75]. An unreadable depth makes the result UNREAD.

**HELPS** requires both lower bounds strictly above zero. **HARM** requires either upper bound strictly below zero on a readable comparison. Otherwise **NOT RESOLVED**. Only HELPS warrants a longer confirmation. No automatic adoption even on HELPS. The intervals condition on these checkpoints and this repeated opening panel. They omit training-seed variance and do not imply fixed-clock match strength.

Report both effects and intervals, halves, between-block dispersion and a paired depth mean as diagnostics. Report actual generation and match job hours, refusal time, wall time, games and rows per hour, policy drift, held-out losses, safety, gate trajectory and search seconds by depth. Distinguish observed CPU block visits from CUDA graph execution. Bank the raw artifacts and independently recheck decisions before publication.

## Verdict on 2026-12-16

**NOT RESOLVED.** Repeating the middle four blocks did not earn a longer training test. At the registered time budget the repeat produced **7,680 fewer self-play games**. It scored a little higher at 100 simulations and lower at 256. Both paired intervals include zero. Keep the eight-block recipe. This pilot makes no automatic checkpoint promotion.

| Sims | Opponent | M W/D/L | T W/D/L | M score | T score | T − M, Elo [95% interval] |
|---|---|---|---|---:|---:|---:|
| 100 | e2350 | 1427/228/1545 | 1442/242/1516 | 48.16% | 48.84% | +4.78 [−11.55, +21.11] |
| 256 | n768 | 1331/273/1596 | 1281/265/1654 | 45.86% | 44.17% | −11.84 [−27.68, +4.00] |

M256–259 and T254–257 supplied four successive 400-pair blocks. No caps. The block differences were +3.92, −2.17, +12.60, +4.79 at 100 and −39.90, +13.19, −3.06, −17.59 at 256. Between-block SD was 6.06 and 22.54 Elo. The two opening halves gave +3.68 / +5.86 and −15.80 / −7.93. The paired depth mean was −3.53 [−14.91, +7.85]. That mean is descriptive. The interval at 256 still allows a substantial cost and little upside on this panel. Training-seed uncertainty remains outside these intervals.

### Equal-time selection and cost

Both lines continued Q247 with learning rate 0.00025 and value multiplier 0.25. M completed N = 12 in 4,836.25 s. T took 4,570.51 s through nine generations and 5,064.11 s through ten. K = 10 was closer, **4.71% over** M and inside the 5% tolerance. No surplus. The extra elapsed time favored T.

| Quantity | M | T |
|---|---:|---:|
| Self-play games / stored rows | 46,080 / 839,125 | 38,400 / 701,013 |
| Presented rows / updates | 1,592,494 / 3,117 | 1,332,026 / 2,606 |
| Generation job hours | 1.3434 | 1.4067 |
| Collection / trainer hours within those jobs | 0.9517 / 0.1426 | 1.0554 / 0.1419 |
| Games / stored rows per generation job hour | 34,301 / 624,627 | 27,298 / 498,339 |
| Games per collection hour | 48,419 | 36,386 |
| Presented rows per training second | 3,102 | 2,607 |
| Search seconds per game at 100 / 256 | 0.345 / 0.621 | 0.395 / 0.731 |

Self-play dominated the cost. T gave up about one quarter of collection throughput, and about one fifth of end-to-end games per hour. The second pass executes even when its coefficient is near zero. Match search also took longer at both depths. Each depth used 3,200 games per line. These fixed-simulation scores do not price the extra search time.

The 22 generation jobs used 2.7501 h and the 64 match jobs used 2.1672 h. **4.9173 elapsed GPU job hours**, zero refusals, 4.9536 h total wall including preparation and validation. The clocks include startup, admission and host work. No kernel occupancy was measured.

### What changed inside the model

The averaged repeat coefficient from T248 through T257 was 0.000209, 0.002424, 0.007095, 0.011343, 0.015451, 0.015875, 0.016566, 0.019093, 0.020444 and 0.023669. The last raw value was 0.028344 at gate update 2,606. All four selected averages cleared the activity floor. This scalar mixes hidden states. Its magnitude does not measure influence on the final move. CPU forward hooks verified eight versus twelve block visits, with no separate observation of the CUDA graph internals. The [one-pass comparison](2026-12-16-rl-scratch-one-pass.md) isolates the inference intervention on the same trained weights.

| Last four generations, equal-weight means | M | T |
|---|---:|---:|
| Probe policy KL / top-choice agreement | 0.03214 / 87.46% | 0.03019 / 88.37% |
| Held-out policy CE, average / raw | 1.30722 / 1.32818 | 1.32167 / 1.33983 |
| Held-out WDL NLL, average / raw | 0.75167 / 0.75612 | 0.75148 / 0.75644 |

Both averages had lower held-out losses than their raw endpoints. The two lines trained on their own games, so loss differences confound model and position distribution. The realized value step ratio remained 0.25. Stored plies ranged from 24.62% to 24.92%.

M resigned 28,799 times and played out 3,311 of 32,110 triggers. T resigned 24,023 times and played out 2,778 of 26,801 triggers. Wrong calls were 40/3,311 and 23/2,778. The largest cumulative Wilson lower bounds were 1.32% and 0.55%, below the 2.5% stop. Individual upper-bound warnings did not change that rule.

### Evidence

Run pin `4ad7be5d11173524b835e45d04126fb2bbb8be34`. The supervisor exited zero with seal `64895dd3262eedf060b4a687854017e765fbc976c8c30b954571d9625149961f`. The first CPU read was interrupted to avoid blocking the next GPU admission. A fresh complete run of the registered verifier on the unchanged seal exited zero. An independent reader rebuilt the selection, training and match results from the raw files and agreed across 253,907 numerical comparisons. A separate legal replay covered 12,800 games, 1,303,822 played plies and 4,725 WDL and DTZ adjudications. The private bank retains the raw inventory, evidence and both readers under `analysis_vtp_verdict_20261216`.

Archive index SHA256 `24cad015963007588580909e375884f90e9ee001f88d1eb97b6481937d868901`.
