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

## Verdict on 2026-12-16

**NOT RESOLVED.** On the same four trained averages, a second pass gave −3.48 Elo at 100 simulations and −7.80 at 256. Neither interval excludes zero. The repeat did not earn a routing study by this rule. The comparison also leaves room for a loss from skipping the repeat. Keep the original [training verdict](2026-12-16-rl-scratch-tied-panel.md) and the eight-block recipe.

| Sims | Mode | W/D/L | Score | Search seconds | Job hours |
|---|---|---|---:|---:|---:|
| 100 | One | 1460/238/1502 | 49.34% | 1,203.6 | 0.4285 |
| 100 | Two | 1442/242/1516 | 48.84% | 1,264.7 | 0.4305 |
| 256 | One | 1322/254/1624 | 45.28% | 2,134.1 | 0.6656 |
| 256 | Two | 1281/265/1654 | 44.17% | 2,338.9 | 0.7197 |

| Sims and opponent | Two − one [95% interval], Elo | Opening halves | Between-block SD |
|---|---:|---:|---:|
| 100, e2350 | −3.48 [−19.55, +12.60] | −1.31 / −5.66 | 12.59 |
| 256, n768 | −7.80 [−22.60, +6.99] | −13.76 / −1.82 | 20.53 |

Both depths were readable. No caps. The four block differences at 100 were −20.43, −2.17, +9.99 and −1.30 Elo. At 256 they were −26.83, +5.26, +14.07 and −23.71. The descriptive paired depth mean was −5.64 [−16.67, +5.39].

### What the repeat changed

The T254–257 averages mixed the repeated state with coefficients 0.01657, 0.01909, 0.02044 and 0.02367. Each export retained 278 state entries after removing the gate. The normal tied model visited twelve blocks. The export and the one-pass override each visited eight and agreed exactly on the CPU probe. No per-block GPU trace was captured.

At 100 simulations, two passes scored better in 857 games and worse in 869 against the same opening and color. At 256 the counts were 736 better and 772 worse. The color-averaged opening score changed in 1,120 of 1,600 pairs at 100 and 1,061 at 256. Small average changes can hide frequent individual changes.

A post-run check compared the first differing played move after each common book history. **At 100, the first difference came from Stockfish in 2,761 games** and from the network side in 439. The e2350 handicap did not reproduce the same replies. It would be misleading to attribute every changed outcome to the gate. At 256, the first difference came from the network side in 3,155 games, including 416 on its first turn. The other 45 histories were identical. These counts describe the matches and cannot isolate a deterministic network effect from opponent or search variation.

### Cost and checks

The 32 new one-pass jobs used 1.0940 elapsed GPU job hours. The three pre-output gate refusals used 9.83 s. Wall time including preparation, waits and checks was 1.1182 h. The reused two-pass jobs cost 1.1502 h already counted in VTP. Host load and the separate time windows limit speed conclusions. No GPU kernel occupancy was measured.

The registered supervisor and verifier exited zero. An independent reader verified checkpoint tensors and aliases, reconstructed the paired estimates and replayed all 6,400 new games and 6,400 reused games, with 4,886 WDL and DTZ adjudications. This comparison reuses VTP observations and its training seed.

Merge `c49826ef887c2c6274cce99bb39dee843eb8ca44`, end seal `410f588b4132aad3601c91f375dbae9c385aa847ae3606adb88f1d109f6378ec`. The private bank stores raw inventory, timing, actor receipts, outcome transitions, first differences and the independent audit under `analysis_v1p_verdict_20261216`.

Archive index SHA256 `e2f8529389fa8f4165e7e967e45415eff98bb72c44eedf4866bcb2906ae23875`.
