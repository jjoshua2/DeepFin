# V1P · Does the trained repeat help when playing the same weights?

**Conditional registration for 2026-12-16, before the VTP match readout.** The first eight T generations show the repeat coefficient moving from zero to 0.019 and higher collection cost. A CPU conversion rehearsal on the first completed T average exercised the one-pass path. These observations motivated this test. No match score selects a generation, opening, budget or direction.

## Question and comparison

The [tied pilot](2026-12-16-rl-scratch-tied-panel.md) compares *training lines* at matched elapsed time. This diagnostic isolates the effect of the second visit *during play*. Does the learned repeat raise the external score at both search depths for the same weights? Losing that computation might give up strength, or much of its benefit might already be in the shared weights. No claim about a learned router, fixed-clock strength or a training recipe follows from this test.

- **M in this readout** plays a single pass through each selected T actor's eight blocks. **T** plays the original two passes. Both use the last four averages of VTP's time-selected T prefix. Reuse the 32 sealed T cells, regardless of their result. Produce exactly 32 new M cells. Never use the independently trained VTP M actors here.
- [Export](../../scripts/one_pass_export.py) carries every parameter and buffer except the scalar repeat coefficient, and restores Q247's one-pass architecture. It never writes a trainer or edits a parent. Rebuild the exports at verification, including byte hashes. Require matching state through the match loader, visits 0–7 on both one-pass paths, the expected twelve visits on the original and identical outputs on a deterministic CPU input batch comparing the export to the original forced to one pass. This exercises the implementation on CPU. It cannot prove the CUDA path bitwise equal.
- [Games](../../scripts/one_pass_games.py) reuse the exact match arguments except for checkpoint, hash and private output directory. Keep the same match script, Stockfish and native sources, rebuilt at the new registration merge. Verify the differences from the parent pin before launch. Require the same producer interpreter, torch, Syzygy, opponent settings, seed, book and search. For block j from 0 through 3 play Ladder 3 chunks 2j, 2j+1, 2j+8, 2j+9 at 100 then 256 simulations on VTP's rungs. Reverse colors for each opening. Each depth and mode has 1,600 paired openings. Count 6,400 fresh games and 6,400 reused. Report both sets of times separately. Runs at different times cannot establish a causal speed ratio.

## Entry and recovery

The coordinator verifies non-author review and green merge, a clean detached ROOT, an independently checked readable VTP with verified end seal, completed and verified [VSH](2026-12-16-rl-scratch-head-timing.md), clean exits, release and no competing driver, job or waiter. No entry if the checks fail, less than 5,700 seconds remain to **2026-12-16 22:00 EST**, or free disk is below 14 GiB. No new training, automatic follow-up or deployment.

Use CPU_PY and GPU builds as in VTP. Supply a private JSON PERMIT with absolute paths and a separate PERMIT_SHA. The [supervisor](../../scripts/one_pass.py) checks prior receipts. The coordinator owns the external attestations.

| Key | Value |
|---|---|
| run, bank, vtp, vtp_end | New private V1P-20261216 directory outside bank, source and VTP, original bank root, VTP-20261216 root and external VTP end digest |
| revision, native, gpu_python | This registration's merged revision, scripts.tied_control.native_inventory(ROOT) for both builds and VTP's CPython 3.10 producer interpreter |
| prior, prior_sha256 | Attestation file and digest. Require vtp_seal, vtp_word, reviewed (merged revision), vtp_verified, vsh_verified and released, with all three booleans true. |

From private scratch run once.

```sh
"$CPU_PY" -IB "$ROOT/scripts/one_pass.py" run --permit "$PERMIT" --sha256 "$PERMIT_SHA"
```

Use the VSH controls with the original full GPU gate on every match, no overrides or device masks. Allow only two retries after explicit pre-output exit 8 refusals, with 20-second waits. Require over 300 seconds left, over 12 GiB disk and at least 20 GiB available RAM before each match. Watch both clocks, bank and loop stop markers, run stop and pause, and a 10 GiB floor during execution. On interruption or approaching deadline terminate only the supervised process group. Preserve partials, check for survivors and never restart, replace cells, shrink the panel or extend the deadline.

## Deciding command

Require supervisor exit zero and retain the printed SHA256 of end.json as END_SHA. Use this command once the evidence is sealed.

```sh
"$CPU_PY" -IB "$ROOT/scripts/one_pass.py" verify --permit "$PERMIT" --sha256 "$PERMIT_SHA" --end-sha256 "$END_SHA"
```

Any failed verification, invalid or incomplete attempt gives **UNREAD**. The [VTP estimator](../../scripts/tied_matches.py) and readability limits apply unchanged, with **two passes minus one**. Score a 600-ply cap as a draw. Average colors, compute 400 log10(p/(1−p)) for each mode per block, and average the four differences. Use the paired opening influence standard error per block, combine in quadrature divided by four and report ±1.96 SE. Require variable opening scores and block means in [0.10,0.90] with each overall mean in [0.25,0.75]. Either unreadable depth makes the panel UNREAD.

**HELPS** requires both lower bounds above zero. **HARM** requires either upper bound below zero. Otherwise **NOT RESOLVED**. Only HELPS warrants prioritizing a study of when to spend extra computation. An unresolved interval does not establish safe skipping. No outcome overturns VTP or adopts a change. Report gates, paired effects, halves and dispersion, elapsed job hours, search times, changed game outcomes and verification limits. Shared weights, openings and training history restrict generalization.
