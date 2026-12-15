# 2026-12-14 · Stockfish ladder calibration above e2500

**Use seven unhandicapped node budgets above e2500 in the next experiment.** The first step,
n512, scored 56.75% against e2500. Its fitted gain was 60.1 Elo [45.9, 75.0]. The highest step, n4096,
reached +674.3 [637.2, 713.3] on this Stockfish-only scale. Use a new network pilot to choose a rung.
[Source, checks and replay](source/2026-12-14-stockfish-ladder-spacing-above-e2500/README.md).

| Successive opponents | Fitted gain [95%], Elo |
| --- | ---: |
| e2500 → n512 | 60.1 [45.9, 75.0] |
| n512 → n768 | 111.2 [94.9, 127.8] |
| n768 → n1024 | 84.1 [66.2, 102.0] |
| n1024 → n1536 | 134.1 [111.4, 157.3] |
| n1536 → n2048 | 80.4 [59.1, 99.9] |
| n2048 → n3072 | 122.0 [102.9, 143.2] |
| n3072 → n4096 | 82.3 [63.1, 101.4] |

**Exploratory CPU calibration.** This affects the proposed ruler for the experiment after VLR. Neither earlier decisions nor VLR's registered ladder change. No network game has been played in this calibration.

## Question and source

Can full-strength node-limited Stockfish supply 4–7 usable steps above e2500? VLR's earlier proxy compared moves with deep Stockfish. It did not measure each opponent's strength against our networks. The new measurement is Stockfish against Stockfish. The relation to a network can be nonlinear or nonmonotone, and it must be checked with independent pilot openings in the successor.

The source is the external bank `ladder-spacing-20261214`, subdirectories `games` and `settings`. Exclude `pilot`. The measurements used the binary and book hashes below, with one cold search per move and the complete root and move history, as at match pin `e1ee5c606`.

- Stockfish dev-20260420-ed651aab, SHA256 `2764e7ef36bee844347586c8025ba81464315352128ef250f8c609f76044a68e`
- Ladder3 opening file, SHA256 `88f57a51eab63e9b5ee4c8564c769f66e72458660a5cc32305accee265540dcf`
- One thread, Hash 16, production Syzygy pair, cold reset with ucinewgame and isready. E rungs use UCI_LimitStrength true with UCI_Elo N and 4,096 nodes. N rungs use UCI_LimitStrength false and N nodes.
- The original settings report table identities from a separate identity process. The same producer class drives actual games. Per-ply node counts independently test the realized budget. Count overshoot and early exits are expected.
- The copied producer's timestamp follows the first settings stamp. Prelaunch bytecode agrees on play functions and engine methods. The later source adds analysis commands. The exact launch source digest was not stamped. Preserve this qualification.
- The draw rule covers genuine threefold and clock 100, checking natural outcomes first, then rule50-aware Syzygy at six men or fewer without castling rights. Positive-clock decisive positions play on. Cap unresolved games at 600 plies and count them as draws. Recompute using python-chess plus strict WDL/DTZ consistency. The pinned cell driver uses the native repetition checker. Replay does not test equivalence on every possible history.

## One observation per color and opening

Twenty pairings use opening IDs indexed 0–399, both colors. The four highest node budgets against e2500 use rows 0–99 only, both colors. The design has 24 pairings and 16,800 games. Check exact halves, all rows and engine identities before admitting a final analysis. Match each opening to the pinned book. Reject illegal moves, premature or wrong adjudications, inconsistent terminal FEN, altered options, missing arrays or unexplained median node counts. Require every source digest unchanged after reading. The median check within 10% of requested nodes is an audit diagnostic chosen during analysis. Diagnose a refusal before interpreting it.

## Analysis chosen during collection

The first four completed comparisons against e2500 were visible when these choices were made. Treat the estimates as exploratory.

Fit a common logistic scale, draw = half point, e2500 fixed at zero, by joint Newton steps. Require each step at convergence below 10⁻⁷ Elo in absolute value. For 2,000 replicates use PCG64 seed 2026121401 and draw 400 opening indices with replacement jointly across all comparisons. For panels with 100 openings, use only their included indices with the same multiplicities. Sample sizes for these panels vary. Report percentile intervals and direct paired score intervals. Report direct A−C minus A−B minus B−C for complete triangles. If any relevant observed or resampled score saturates, omit that triangle instead of clipping the score. A nonzero residual can warn of nontransitivity. The direct score and its interval remain usable near saturation.

Count games reaching a shared post-book, nonterminal EPD with the same engine as White and a different opening ID in the same pairing. Count both sides of a merge and require a nonempty suffix for identical tails. EPD omits clocks and repetition history. Shared games or positions limit independence, and the intervals do not include model or selection uncertainty. Wall milliseconds per move include concurrent host load, not isolated CPU cost.

## Deciding which rungs to propose

Enumerate increasing node sequences of length 4–7. Each step from e2500 must have positive fitted gain with a positive lower 95% paired bootstrap bound. Each selected rung must also clear the e2500 baseline by that criterion. Of the supported sequences, maximize upper reach, minimize the largest adjacent point gap, prefer more rungs, then minimize squared deviations from uniform spacing and use a stable name tie-break. If none qualifies, HOLD. The adjacent intervals are descriptive and have no multiplicity correction. Inspect actual direct and triangle residuals before accepting a recommendation.

For the next registration, use the successor's own order and rule for both ladder emission and cell checks. Start each depth at the prior rung if retained, otherwise at e2500. Refuse unknown predecessor names. Use a new pilot on disjoint chunks, one rung per depth shared by every line and pool, sealed before any deciding cells, with the registered score band. Keep the previous rule intact for independent re-derivation. Each cell must match its own rung and options. Confirm the emitted go, options, measured nodes and table identity on real cells.


## Result and checks on 2026-12-15

Of 64 supported sequences the selected order spans the full tested upper range. Every adjacent direct
score interval favors the higher rung. n384 fell below e2500. The e2800 and e2950 estimates differ by
only 7.5 Elo [−24.7, +39.4], and e3100 scored 49.13% against n1024. The selected node steps offer more range with a
minimum fitted step of 60.1 Elo.

The producer stopped after 3,152 main games. Before resuming with the same binary, book and settings,
the coordinator checked the existing records and the absence of another producer. All 16,800 final
games replayed, with 9,400 rules endings and 7,400 tablebase endings. No two opening IDs shared a
nonterminal post-book position within a panel with the same white engine under the stated test.
This leaves correlations across opponents and starting positions possible.

A second reviewer replayed 1,850,886 positions, including starts and terminals, against the frozen match
adjudicator and reproduced all endings. The reviewer fitted a separate multiplicative Bradley–Terry model.
The 15 ratings, 105 contrasts, direct results and nine available triangles agreed within 1e-8. The order
also held without the four small panels against e2500, with n4096 then at +657.8. For the direct
n4096 versus e2500 comparison, 36 bootstrap samples saturated. Use the direct score interval there.
The reported triangles all include zero in their intervals and several intervals are wide.

The private original collection wrapper had SHA256 `ab5ecad8e28a3e33bd388fe831ad9b5daa2e3b2b1ee9c0af9329027004388280`.
The metadata probes use the prior e2500 cell and synthetic copies with changed node budgets, options or rungs.
The inherited check accepts altered settings on copies with unchanged game rows. Each successor must separately
validate the actual node request and observed nodes on every opponent turn in every game. All 37
rule probes passed. Keep e2650 through e3100 available for reading VLR. The successor starts at e2500
if VLR names one of those four. The rule refuses unknown predecessor names.

| Artifact | SHA256 |
| --- | --- |
| Archived source manifest | `92eba1f0fce3c0e2596d7f0e8505ae5c3bf3c8f0d9cd28dab61c050f3d22956b` |
| Observation manifest | `4e0a86fa60513aa1f5c39173583e4d695a30372f4ff2b3f7d94a9b8b6ad567e3` |
| Derived file manifest | `5d4b540645edcf4736b677438e1d9b5095867b1ba504dd521f6a157f6c6192ec` |
| Fitted ladder4_rule.py | `4514a2e0d447d9ab2d5f0793fafc8801d38723491f43eabc09b63364695e079e` |

## Fitted spacing

| Rung | Elo vs e2500 [95%] | Moves | Mean reported nodes | Mean cold reset + search ms |
|---|---|---:|---:|---:|
| e2350 | -105.6 [-129.4, -82.7] | 44,864 | 4051.2 | 36.48 |
| n256 | -100.8 [-119.7, -82.4] | 85,529 | 257.6 | 35.30 |
| n384 | -23.1 [-39.3, -6.4] | 128,477 | 384.6 | 38.40 |
| e2500 | +0.0 [+0.0, +0.0] | 473,527 | 4062.7 | 41.27 |
| n512 | +60.1 [+45.9, +75.0] | 175,983 | 511.9 | 38.13 |
| e2650 | +88.6 [+72.0, +106.4] | 88,382 | 4080.6 | 44.37 |
| e2800 | +129.4 [+106.1, +153.4] | 44,386 | 4081.0 | 43.08 |
| e2950 | +137.0 [+114.3, +161.4] | 43,139 | 4083.8 | 41.79 |
| n768 | +171.3 [+155.5, +188.0] | 132,408 | 766.7 | 39.69 |
| e3100 | +243.1 [+223.5, +263.9] | 87,966 | 4086.4 | 41.88 |
| n1024 | +255.4 [+237.8, +273.5] | 176,980 | 1021.3 | 39.42 |
| n1536 | +389.6 [+364.5, +415.0] | 98,481 | 1531.6 | 41.99 |
| n2048 | +470.0 [+441.0, +500.9] | 99,292 | 2041.0 | 45.40 |
| n3072 | +592.0 [+559.2, +627.0] | 100,041 | 3063.1 | 46.94 |
| n4096 | +674.3 [+637.2, +713.3] | 54,631 | 4088.1 | 47.62 |

## Direct checks

| A / B | W/D/L | Score A [95%] | Fitted A−B | Replayed games sharing a position / nonempty tail |
|---|---|---|---:|---:|
| e2350 / e2500 | 241/82/477 | 0.3525 [0.3219, 0.3831] | -105.6 | 0 / 0 |
| e2650 / e2500 | 455/101/244 | 0.6319 [0.6012, 0.6619] | +88.6 | 0 / 0 |
| e2650 / n512 | 396/62/342 | 0.5337 [0.5038, 0.5663] | +28.5 | 0 / 0 |
| e2800 / e2500 | 500/85/215 | 0.6781 [0.6481, 0.7075] | +129.4 | 0 / 0 |
| e2950 / e2500 | 510/80/210 | 0.6875 [0.6587, 0.7169] | +137.0 | 0 / 0 |
| e3100 / e2500 | 595/79/126 | 0.7931 [0.7669, 0.8181] | +243.1 | 0 / 0 |
| e3100 / n1024 | 352/82/366 | 0.4913 [0.4562, 0.5238] | -12.3 | 0 / 0 |
| n1024 / e2500 | 638/38/124 | 0.8213 [0.7944, 0.8463] | +255.4 | 0 / 0 |
| n1024 / n1536 | 209/100/491 | 0.3237 [0.2944, 0.3544] | -134.1 | 0 / 0 |
| n1536 / e2500 | 183/1/16 | 0.9175 [0.8763, 0.9543] | +389.6 | 0 / 0 |
| n1536 / n2048 | 248/129/423 | 0.3906 [0.3625, 0.4206] | -80.4 | 0 / 0 |
| n2048 / e2500 | 187/4/9 | 0.9450 [0.9135, 0.9716] | +470.0 | 0 / 0 |
| n2048 / n3072 | 183/168/449 | 0.3337 [0.3063, 0.3606] | -122.0 | 0 / 0 |
| n256 / e2500 | 273/61/466 | 0.3794 [0.3481, 0.4125] | -100.8 | 0 / 0 |
| n256 / n384 | 275/41/484 | 0.3694 [0.3369, 0.4019] | -77.8 | 0 / 0 |
| n3072 / e2500 | 192/3/5 | 0.9675 [0.9444, 0.9885] | +592.0 | 0 / 0 |
| n3072 / n4096 | 216/186/398 | 0.3862 [0.3600, 0.4131] | -82.3 | 0 / 0 |
| n384 / e2500 | 333/58/409 | 0.4525 [0.4194, 0.4875] | -23.1 | 0 / 0 |
| n384 / n512 | 271/60/469 | 0.3762 [0.3437, 0.4075] | -83.2 | 0 / 0 |
| n4096 / e2500 | 196/4/0 | 0.9900 [0.9792, 0.9977] | +674.3 | 0 / 0 |
| n512 / e2500 | 426/56/318 | 0.5675 [0.5344, 0.6006] | +60.1 | 0 / 0 |
| n512 / n768 | 243/74/483 | 0.3500 [0.3206, 0.3800] | -111.2 | 0 / 0 |
| n768 / e2500 | 556/50/194 | 0.7262 [0.6975, 0.7550] | +171.3 | 0 / 0 |
| n768 / n1024 | 273/75/452 | 0.3881 [0.3581, 0.4200] | -84.1 | 0 / 0 |

## Triangle residuals

Direct A−C minus the sum of A−B and B−C in Elo. A triangle is omitted if any sample saturates. The four smaller top comparisons use only the first 100 opening pairs.

- n3072>n2048>e2500  -24.6 [-189.8, +179.0]
- n2048>n1536>e2500  -1.7 [-142.4, +147.3]
- n1536>n1024>e2500  +25.6 [-59.5, +142.8]
- n1024>e3100>e2500  +25.4 [-22.2, +71.4]
- n1024>n768>e2500  +16.3 [-26.2, +59.7]
- n768>n512>e2500  +14.8 [-24.7, +56.2]
- e2650>n512>e2500  +23.2 [-17.0, +64.3]
- n512>e2500>n384  +7.5 [-37.1, +49.5]
- e2500>n384>n256  -40.5 [-83.0, +1.6]

Opening bootstrap with 2,000 draws and seed 2026121401. The largest remaining Newton step was 2.1e-08 Elo.
