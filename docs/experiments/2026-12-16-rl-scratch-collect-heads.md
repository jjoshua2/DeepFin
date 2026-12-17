# VSC · Does skipping unused heads reliably speed up self-play?

**Independent data confirmation proposed after VSH.** The [combined VSH test](2026-12-16-rl-scratch-head-timing.md) failed its joint speed rule. Both self-play seeds cleared it individually (3.07% and 7.12% lower elapsed job times). We selected this narrower question after seeing those results. Neither old seed enters the test. The VSH verdict stands, including its negative conclusion for match timing.

## Hypothesis

On eight fresh seeds at least seven collections will save at least 1% of elapsed job time and the median paired saving will reach 3%, without changing any game or training row. Self-play is the largest cost in the [tied training pilot](2026-12-16-rl-scratch-tied-panel.md). A repeatable saving here could justify a separate opt-in for future scratch runs. No deployment or recipe change follows automatically.

Use the [VSH supervisor](../../scripts/head_timing.py) on a clean detached worktree at this registration's merge, with the dedicated VSC-20261216 directory selecting a disjoint schedule. Both modes use the frozen Q247 average, the same current main-line source, native builds, GPU and evaluator shape. Changes since VSH limit cross-study comparisons. **M** is the full forward and **T** adds only `--search-heads-only`. Both rerun the [same collection recipe](../../scripts/head_timing_collect.py) from generation one on the same seed. Each job runs six workers at concurrency 128 for 3,840 games, 100 simulations on stored plies and 16 on fast plies. No training or matches. The 16 jobs yield 61,440 games in total.

| Seed | Index | Order |
|---|---:|---|
| 2026121601 | 2 | MT |
| 2026121602 | 3 | TM |
| 2026121603 | 4 | TM |
| 2026121604 | 5 | MT |
| 2026121605 | 6 | TM |
| 2026121606 | 7 | MT |
| 2026121607 | 8 | MT |
| 2026121608 | 9 | TM |

## Entry and recovery

Require a green, independently reviewed merge on main, verified VSH seal, clean supervisor exit and confirmed release of [V1P](2026-12-16-rl-scratch-one-pass.md), and no other GPU job, driver or waiter. Leave unrun unless at least 6,000 seconds remain until **2026-12-16 22:00 EST** and at least 20 GiB storage is free. The coordinator owns external review and admission checks. Use VSH's permit fields and dual builds. Set run to a new private VSC-20261216 outside the bank and source. The prior receipt names experiment V1P, reviewed equal to this merge, supervisor_exited, gpu_released and vsh_verified true, and vsh_seal equal to `82128a48c4e889525e5e270bfe2c00d208957291661af3489ef2c653b6894546`.

From private scratch with the same interpreter roles as VSH, use absolute paths and a separately retained permit digest.

```sh
"$CPU_PY" -IB "$ROOT/scripts/head_timing.py" run --permit "$PERMIT" --sha256 "$PERMIT_SHA"
```

Apply the VSH safeguards unchanged. Fresh full GPU gate per job before importing the collector, no override or inherited pass. Retry only pre-output exit 8 admission refusals, at most twice with 20-second waits. Require over 600 seconds left at each dispatch, more than 12 GiB storage and at least 20 GiB available RAM. Watch stop and pause markers, clocks, 10 GiB storage floor and deadline. On interruption or approaching deadline terminate only the supervised child group. Check for surviving children after any unexpected exit. Preserve all evidence, including failed attempts. No replacement seeds, partial decisions, extensions or reruns.

## Deciding command

After exit zero, retain the printed end digest separately as END_SHA.

```sh
"$CPU_PY" -IB "$ROOT/scripts/head_timing.py" verify --permit "$PERMIT" --sha256 "$PERMIT_SHA" --end-sha256 "$END_SHA"
```

Require the complete schedule and VSH checks on the actor, openings, seeds, realized head modes, worker partition, graph replays, receipts, clocks and all files. Failed, partial or unverifiable attempts give **UNREAD**. Any valid pair with different starts, ordered game bytes, decoded training arrays or sidecars gives **DIFFERENT** and bars a speed claim.

For identical work, use observed monotonic child elapsed time including gate, startup, model load and writes. Exclude refused attempts, waits and outer validation. Compute each T/M ratio using integer nanoseconds. **FAST** requires at least seven of eight ratios ≤ 0.99 and the arithmetic mean of the fourth and fifth sorted ratios ≤ 0.97. Otherwise **NO SCREEN PASS**. Report all pairs, both orders, games and rows per hour, collection and job times, retries and gaps. The screen measures this workload and host. It makes no claim about match speed, strength, unseen data or device occupancy.
