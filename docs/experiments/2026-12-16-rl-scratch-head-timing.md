# VSH · Can search skip unused network outputs and finish the same games faster?

**Conditional registration for 2026-12-16.** [Selective width](2026-12-15-rl-scratch-width-timing.md) missed its GPU timing screen. This test asks whether omitting unused heads from an existing network saves time in both data generation and evaluation. It uses the existing opt-in inference path from #1993 on a frozen model. No training, recipe change, automatic successor or strength inference.

## One variable

Both modes play Q247's averaged s256x8 checkpoint, SHA256 `591c7a755dad64011c6d8cefb66dd172dde899a9fe78d67a6400cec932c9f4a5`. **M** is the default full forward. **T** adds only `--search-heads-only`, computing the policy and value used by these searches. Expect at least 1% lower job time on both collection seeds and most paired match jobs at each depth, without changing the games or any stored training data. Correctness takes priority over speed.

- [Collection](../../scripts/head_timing_collect.py) uses the Q247 recipe, including six workers at concurrency 128, CUDA graphs, 100/16 simulations, 25% full searches and TRAIN opening cycling. Each job starts its own generation one from a fresh copy of the same actor. Use base seeds 2026120601 and 2026120602 within their respective pairs. This resets the opening cursor. Each job yields 3,840 games, for 15,360 total. Verify settings, checkpoint, seeds, opening allocation, worker identities, actual head mode, graph replays, games and shard hashes before advancing. Recheck and decode every array and sidecar offline. Require identical starts, games in file order and decoded contents within a pair. Compressed bytes and shard creation times can differ.
- [Matches](../../scripts/head_timing_games.py) use cold training-shape Gumbel search at both 100 and 256 simulations, each against the same full-strength Stockfish at 768 nodes with eight single-thread engines, Syzygy, threefold and seed 2026120814. Use Ladder 3 chunks 0, 1, 8, 9 at both depths. Each job plays 100 openings with colors reversed, for 3,200 games total. Compare settings and complete game records sorted by pair and half, omitting only start time, completion time and the verified mode flag. Include every move, node report and result. Recreate PGN, validate legal histories and rule endings. The verifier checks material for tablebase endings. The match settings record the graph request without individual replay counts.
- The [supervisor](../../scripts/head_timing.py) runs each pair consecutively. Order by chunk is 100 then 256, 256 then 100, 100 then 256, 256 then 100. At 100 the arm order is MT, TM, TM, MT. At 256 reverse each order. Insert the first collection pair MT before chunk 0 and the second TM before chunk 9. No warmups, substitutes or repeats of successful jobs.

## Entry and exit

One private attempt after the [tied panel](2026-12-16-rl-scratch-tied-panel.md) supervisor exits cleanly and the coordinator confirms release, no other driver, waiter or GPU work, independent review and green merge. Keep its results separate from the tied decision. Require at least 6,000 seconds until **2026-12-16 22:00 EST** and at least 14 GiB free at entry. Otherwise leave unrun. Use a clean detached ROOT at this registration's merge and the same two interpreter builds and native checks as VTP. CPU_PY is CPU-only CPython 3.13. From private scratch, supply a new PERMIT and its SHA256 separately.

| Permit key | Value |
|---|---|
| run, bank | Absolute path to a new VSH-20261216 directory outside the bank and source, and original bank root |
| revision, native | Merged revision and scripts.tied_control.native_inventory(ROOT) for both interpreter builds |
| gpu_python | Absolute CPython 3.10 producer interpreter |
| prior, prior_sha256 | Absolute file and digest for the coordinator's attestations. Require experiment VTP, supervisor_exited and gpu_released true, and reviewed equal to this registration's revision. The script verifies the file, the operator verifies the external facts. |

```sh
"$CPU_PY" -IB "$ROOT/scripts/head_timing.py" run --permit "$PERMIT" --sha256 "$PERMIT_SHA"
```

Each job passes the ordinary full GPU gate afresh. The supervised collection child gates before importing the collector. Match jobs use their own gate. No overrides or device masks. Retry only an explicit pre-output admission refusal with exit 8, at most twice after 20 seconds each. Keep all records. Require more than 12 GiB disk and at least 20 GiB available RAM at dispatch and more than 600 seconds left for collection or 300 for a match. Watch wall and monotonic clocks, the bank stop, run and parent loop stop or pause markers and a 10 GiB disk floor. On interruption, stop or approaching deadline terminate only the active supervised process group. Check for survivors independently after any unexpected exit. Preserve partial output. No restart, deletion, extension or reduced sample.

## Deciding command

After supervisor exit zero, externally retain the printed SHA256 of end.json as END_SHA.

```sh
"$CPU_PY" -IB "$ROOT/scripts/head_timing.py" verify --permit "$PERMIT" --sha256 "$PERMIT_SHA" --end-sha256 "$END_SHA"
```

A partial or invalid attempt, failed verification or missing seal is **UNREAD**. On all 20 valid jobs, any failed paired identity gives **DIFFERENT** and rules out a speed claim. Otherwise divide T elapsed nanoseconds by M for each pair. Count a win at T/M ≤ 0.99 exactly. **FAST** requires both collection pairs and at least three of four pairs at **each** match depth. Otherwise **NO SCREEN PASS**. FAST warrants a larger independent timing confirmation only.

Use monotonic elapsed time from immediately before child creation to observed exit including gate, loading, graph setup and producer writes. Exclude refusals, gaps and outer verification. Report ratios, order, jobs and gaps, collection rows and games per hour, match search and overlap time, refusals, total elapsed job hours and verification limits. Host load, startup and scheduling noise enter this small screen. It cannot estimate device occupancy or broad equivalence across models.
