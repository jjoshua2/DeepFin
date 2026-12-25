# 2026-12-17 · FILL and GAP · Exploratory direct matches between saved nets

**Exploratory. No verdict, no recipe change.** Two blocks of direct matches were played on 2026-12-17 while the GPU
waited for other runs. Neither was registered on main before it ran. Each has a short plan file written in its own
evidence folder before its first game, and this record reports against those plans only. Nothing here alters
[VGM](2026-12-17-rl-scratch-sqrt-weighting-match.md), [VHD](2026-12-15-rl-scratch-gumbel-vhd-head-step.md) or the
[weighting screen](2026-12-15-rl-scratch-value-game-length-weighting.md).

- **FILL:** three comparisons between scratch nets. Every interval includes zero.
- **GAP:** the scratch net Q247 against the SL base. At equal simulations Q247 scores 7.75% at 1 simulation and
  under 1.5% at 100 and at 256. Q247 at 100 simulations against the SL base at 1 simulation scores 55.25%.

All numbers below were recounted for this record from the banked game logs (pairs, pentanomial, score, standard error,
Elo and interval) and from the PGN tags by exact player name (W/D/L). They agree with every banked result row.

## Common settings

Both blocks use VGM's match command at the same pin, `35cdeb620dfd9ec7160644845a917ddfb4a116f2` (each result row's
`git_sha`): `scripts/arena_standard.py --mode matched_sims --search-shape training`, book openings from the same
`eval.pgn` (SHA256 `067675c2…a4de`, 16 opening plies, each opening played with both colours), threefold, 600-ply cap
scored as a draw, temperature 0.1, no root noise, `--compile off`, 128 concurrent games, and the production Syzygy
pair. Search overrides: `c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold` on both seats, with
`c_scale` as stated per block. Elo is pentanomial, candidate minus reference, with the tool's normal-approximation
95% interval. No game in either block reached the ply cap; no row is truncated or resumed.

## FILL

Evidence: `operations/FILL-20261217/` under the artifacts root (`PLAN.md` SHA256 `5206965a…a476`, `fill.sh`
`b128e940…d5c2`, `nets.sha256`, and per cell a result row, game log, PGN, log and exit code). `c_scale` 1.0 on both
seats. All eleven cells that ran exited 0.

### A. Value-head LR multiplier 0.5 (VHD line T) against 0.25 (line Q), generations 244–247

Paired by generation, candidate T<g>, reference Q<g>, 400 opening pairs at 256 simulations and 200 at 100, seed
2026121711 + (g − 244) at both depths. The Q digests equal the `run_VLRQ` train manifests, and the T digests appear
under the T244–T247 labels in the VHD evaluation cells.

| Generation | 256 sims: W/D/L (T) | 256 sims: T − Q [95%] | 100 sims: W/D/L (T) | 100 sims: T − Q [95%] |
|---|---|---:|---|---:|
| 244 | 330/112/358 | −12.17 [−34.37, +9.94] | 191/27/182 | +7.82 [−23.06, +38.82] |
| 245 | 346/120/334 | +5.21 [−15.74, +26.20] | 175/41/184 | −7.82 [−40.59, +24.81] |
| 246 | 338/98/364 | −11.30 [−33.33, +10.65] | 194/33/173 | +18.26 [−15.85, +52.72] |
| 247 | 364/118/318 | +20.00 [−2.65, +42.82] | 176/51/173 | +2.61 [−29.71, +34.97] |
| **Equal mean** | **1378/448/1374** | **+0.44 [−10.53, +11.41]** | **736/152/712** | **+5.22 [−11.03, +21.46]** |

The equal mean is the plan's read: the mean of the four per-generation Elo values, with each generation's pair-level
standard error carried through the Elo transform.

### B. Square-root weighting against per-position weighting, again, on a new opening seed

The two VGM nets (`2da2d2c0…5249` against `c125d7b7…c0d5`), seed 2026121721.

| Simulations | Pairs | W/D/L (sqrt) | Score | sqrt − position [95%] | WW / WD / DD+WL / LD / LL |
|---|---:|---|---:|---:|---|
| 256 | 800 | 727/196/677 | 51.56% | +10.86 [−5.18, +26.95] | 167 / 92 / 308 / 90 / 143 |
| 100 | 400 | 377/58/365 | 50.75% | +5.21 [−19.12, +29.59] | 98 / 27 / 156 / 27 / 92 |

**Pooled with VGM, labelled as pooled** (the plan asked for it; VGM's pairs are taken from its published pentanomial
counts): +10.32 [−0.95, +21.61] at 256 simulations over 1,600 pairs and +10.64 [−6.01, +27.34] at 100 over 800
pairs. Both pooled intervals include zero. The pool treats the two seeds' pairs as independent draws from one book.
It is a description of two matches between the same two nets, not a new decision: VGM's ADOPT was made by its own
rule and is unchanged.

### C. Equal-game weighting against per-position weighting

Candidate: the weighting screen's equal-game average (`f2483df1…adc6`, the `model_avg` digest in that screen's
train manifest), reference the same per-position net, seed 2026121502 (VGM's seed).

| Simulations | Pairs | W/D/L (game) | Score | game − position [95%] | WW / WD / DD+WL / LD / LL |
|---|---:|---|---:|---:|---|
| 256 | 800 | 702/192/706 | 49.88% | −0.87 [−16.92, +15.18] | 158 / 78 / 321 / 88 / 155 |
| 100 | — | not run | | | |

The planned 100-simulation cell (400 pairs) **was not run**: a `HOLD` marker was placed in the folder while the
256-simulation cell was playing, and the queue skips a cell when the marker exists.

### What FILL does and does not establish

- No comparison is resolved. Every per-cell, equal-mean and pooled interval includes zero.
- A: on four snapshot pairs the larger head step resolves no difference at either depth, to within about ±11 Elo at
  256 simulations and ±16 at 100. This is a direct match between our own nets; VHD's registered yardstick was the
  paired difference through Stockfish, and its NOT RESOLVED verdict stands.
- C: the weighting screen classed equal-game weighting HARMFUL on held-out value loss. The one match played does
  not show a playing-strength loss (−0.87 [−16.92, +15.18]) and cannot exclude one of up to about 17 Elo. One
  depth only, so it supports no strength statement in either direction.
- Limits shared by all three: one training seed per net, direct matches only, and cells B and C share the reference
  net, so they are not independent of each other or of VGM.
- The two depths are not independent. Within each pair of cells the seed is the same, and the 100-simulation
  openings are a subset of the 256-simulation openings (the same opening at every shared pair number, in all five
  pairs of cells).
- B's new seed is not a disjoint opening sample from VGM's: 146 of its 800 opening positions at 256 simulations,
  and 35 of 400 at 100, also occur in VGM's sample. C uses VGM's seed and plays exactly VGM's 800 openings.

### Deviations from the plan file

- The first launch at 14:43 failed before any game: five cells exited 1 on an argument error (`--syzygy` requires
  a PGN output) and a sixth was stopped. Their logs are kept in `failed_no_pgn/`. `fill.sh` was corrected and
  relaunched at 14:44; every reported cell is the first attempt that played a game.
- The queue ended after the 256-simulation cell of B at 16:16 and was relaunched at 16:26 for the remaining cells.
  The banked files do not record why. No cell was interrupted or rerun.
- The folder has no checksum file for its outputs. The SHA256 of the output of
  `sha256sum half24[4-7]_256.jsonl half24[4-7]_100.jsonl sqrt2_256.jsonl sqrt2_100.jsonl game_256.jsonl`, run in
  the folder, is `2dc4b90b80862ad7110081f9e80cf9f5b09b9b5f21c2571e2a0218d91b423114`.

Cost: 2.03 h of play (sum of the rows' `duration_s`).

## GAP

A distance measurement at the owner's request: how far is the scratch net Q247 from the SL base?

Evidence: `operations/GAP-20261217/` under the artifacts root (`PLAN.md` SHA256 `144ad8a4…2de1`, `gap2.sh`
`4f422ea2…1e8a`; `SHA256SUMS` verifies and has digest
`d9eb25443962b2c6f28c9749095a18a067868649fc471c300a0c0a837f4bf751`).

- Candidate: Q247's playing average, `591c7a75…f4a5`, searched with `c_scale` 1.0 (the scratch loop's value).
- Reference: the SL base, `a39f900c…49b0` (61,444,448 unique parameters in earlier records), searched with
  `c_scale` 0.1 (its usual matched search).
- 400 games (200 opening pairs) per cell, seed 2026121731 in every cell, so all five cells use the same openings.
- The plan was amended before any game: the two unequal-simulation cells run only if the 100:100 score is outside
  0.05–0.95. It was, so they ran.

| Q247 sims : SL sims | W/D/L (Q247) | Score | Elo, Q247 − SL [95%] | Plan's status |
|---|---|---:|---:|---|
| 1 : 1 | 30/2/368 | 7.75% | −430.27 [−507.21, −374.46] | readable |
| 100 : 100 | 1/2/397 | 0.50% | −919.54 [no lower limit, −781.90] | saturated |
| 256 : 256 | 2/6/392 | 1.25% | −759.05 [−1060.67, −653.02] | saturated |
| 100 : 1 | 215/12/173 | 55.25% | +36.62 [+1.87, +72.11] | readable |
| 100 : 10 | 2/6/392 | 1.25% | −759.05 [−982.99, −663.05] | saturated |

The plan reports a score outside 0.05–0.95 as saturated. For those three cells the Elo column is not a point
estimate: one or two games move it by hundreds of Elo, and the normal approximation behind the interval is poor
that close to zero. Read them as bounds. A Wilson 95% upper limit on the game-level score (points out of 400,
ignoring the pairing) is 1.81% at 100:100 and 2.89% at 256:256 and at 100:10, which is −694 and −610 Elo. By that
method the SL base is more than about 600 Elo ahead in each of the three cells under these settings.

### Interpretation (not a registered reading)

- **Equal simulations do not close the gap; the gap is larger with search.** Q247 scores 7.75% at 1:1 and 0.5% and
  1.25% at 100:100 and 256:256. The 1:1 interval's lower limit (−507; −494 by the Wilson method above) is above
  the upper limits of both searched cells (−782 and −653; −694 and −610 by Wilson). The size of the widening is not measured, because the searched cells are saturated.
- **Q247 at 100 simulations is about level with the SL base at 1 simulation**: +37 [+2, +72] on 400 games. The
  lower limit is barely above zero and this is one cell. At 10 simulations the SL base already wins 392 of 400
  against Q247 at 100.

**Note of 2026-12-25: these are Elo of direct matches. Do not set them against the line's growth, which is counted against Stockfish.** [UL](2026-12-24-unit-link.md#what-800-direct-becomes) has measured the SL base in that unit: 483 [440, 527] ahead of the line's nets 612–615 at 256
searches, provisionally (537 [491, 583] when read at a single opponent). Reckoned back over older readings, that is about 673 [604, 742], or 54 more, for the pair of this record, Q247 and the SL base with its usual search.

### What GAP does and does not establish

- It is one net per side, one seed, 400 games per cell, and a direct match. It measures a distance between these
  two snapshots under these search settings, not the scratch recipe's potential.
- The two seats differ in three things at once: the net and its training, the net size, and `c_scale` (1.0 against
  0.1). The table cannot attribute the gap among them.
- Q247 is the smaller net (about 16.0M parameters by the operator's reading). That count was not recounted for
  this record, which read the banked files on CPU without loading a checkpoint.
- Whether 1 simulation equals the SL base's raw policy move was not checked in the search code for this record; the
  cell is described by its simulation count only.
### Deviations from the plan file

- `PLAN.md` says "seeded random openings". All five cells used book openings from `eval.pgn`, sampled by the seed
  (each row's `openings_kind` is `book`), as in FILL and VGM.
- No cell carries a per-cell exit-code file; `gap.log` records rc 0 for all five.

Cost: 0.27 h of play.
