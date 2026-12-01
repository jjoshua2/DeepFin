# 2026-12-01: RL lineage mechanism readings (diagnostic, no rule)

**Status: diagnostic.** These are report-only CPU readings. No rule was pre-committed and nothing is decided by them.
Bank: `~/chess-artifacts/operations/rl-lineage-mechanism-20261201/` (`SHA256SUMS` [`ab1d1d6a`] covers `nets.tsv`, `scripts/`, `out/`).

## Question

The lineage plateaus at about +8 Elo over the SL base at 64 sims. The working hypothesis was:

> The policy absorbs the search target, but the value head does not improve, so 64-sim strength stays flat.

These readings ask:
- Where does each generation move? Each lineage net is compared with the SL base and with its parent.
- How much of the 64-sim target is learnable at all?

## Nets

Paths, sha256 and sources are in `nets.tsv`; all 14 were verified (`logs/verify_nets.log`).

| Net | Description | Parent |
|---|---|---|
| SL | the SL base | — |
| kC | data volume | SL |
| O | value follow-up step 2, outcome-only value | kC |
| S | value follow-up step 2, search-only value; **the known-damaged positive control** (−15.8 at 64 sims) | kC |
| RO | no-rescale policy target | kC |
| G3 | generation 3 | RO |
| W | wide window | SL |
| L3, L10 | LR re-raise | SL |
| M | pre-drop checkpoint | — |
| C1, D1 | pre-cooldown generation 1 | M |
| C2, D2 | pre-cooldown generation 2 | C1, D1 |

Raw pre-bake weights exist only for kC, O, S and G3. Every other net is its baked file. The bake changes only the value
head's (T, b), and reading 4's refit removes (T, b) anyway.

## Instruments

All runs are CPU fp32 with `CUDA_VISIBLE_DEVICES=` empty, at most 4 threads, nice 19, from the pin worktree `d08b03adb`.

**Reading 1: raw-policy deep-SF 8M regret and top-1.**
- Data: the 2,433 leak-free rl-audit rows, 190 games.
- Method: `ruler_consensus.py`. Argmax over legal moves; regret = min(max(sf_best − sf_m, 0), 1000) where both moves are scored.
- Intervals: game-clustered bootstrap, 2,000 draws.
- Script: `scripts/roots_children.py`; outputs `out/rc_<net>.npz`.

**Reading 3: sibling-ordering accuracy.**
- Data: the 38,705 clear SF pairs (gap ≥ 50 cp, not both |cp| ≥ 9000) among the scored children of the same rows.
- Method: `sibling_order.py`. Ties count 0.5.
- Script: `scripts/analyze.py`; output `out/readings_r13.json`.

**Reading 2: 1-ply value regret.**
- Method: `scripts/value_regret.py --device cpu --input-encoding fen_only --min-pieces 8 --dump-per-position` on the
  frozen audit set (3,723 positions).
- Status: running, reduced set (SL, S, kC, G3). No numbers in this record.

**Reading 4: outcome-refit value NLL and policy CE / KL / entropy, per pair, on the child's own pool hold-out.**
- Rows: the game-level hold-out (`is_holdout_game(game_id, 0.05)`), with a global stride to about 2,500 rows.
- Value: (T, b) is fitted on one game-parity fold and scored on the other (grid T 81 log-spaced points in [0.25, 4],
  b 61 points in [−3, 3], via `fit_value_recal.recal_probs`). The refit removes overall scale and bias.
- Policy: the trainer's `heldout_metrics` formula against the stored target. The paired KL difference equals the CE
  difference by construction.
- Intervals: game bootstrap with the fold fits held fixed, which makes the intervals somewhat narrow.
- Scripts: `scripts/reading4_rows.py`, `scripts/reading4_analyze.py`; output `out/reading4.json`.

**Reading 5: how much of the 64-sim policy target is learnable.**
- Inputs: the banked search targets on the same 2,433 rows (`rl-audit/search_bank.npz`), all from the SL base's own
  search:
  - R64n and R64n_seed2: 64 sims with noise, seeds 1 and 2;
  - R64n_norescale;
  - R256n;
  - R800: no noise.
- Plus each net's raw policy from new root forwards (`scripts/r5_roots.py`, `out/r5_logits.npz`).
- Loader: `policy-target-zeros/code/part23_audit.py`'s module top, exactly as `seed_noise.py` loads it.
- Noise floor: g = E KL(T‖μ) is estimated as 2·JS(seed 1, seed 2), a second-order estimate.
- Self-check: KL(R64n‖N) − KL(avg‖N) should be about g/2 for every net, and it is 0.019–0.021 throughout.
- Script: `scripts/r5_analyze.py`; output `out/reading5.json`.

**Controls.**
- SL base, CPU against the banked GPU numbers (`out/control_sl.json`):
  - reading 1: 44.58 against 44.65 cp; argmax agreement 99.55 %;
  - reading 3: 0.8558 against 0.8554;
  - child WDL: max absolute difference 0.023, mean 0.00085.
- Reading 5: KL(R64n‖SL) is 0.3189 on CPU against 0.3187 from the banked GPU priors.
- Reading 4 against the code reviewer's independent RO→G3 decomposition: see reading 4 below.

## Tables

Notation: child − parent, negative = child better, 95 % intervals.

### Readings 1 and 3

Eight priority nets. RO, W, L10, M, D1 and D2 were **not run** (CPU budget).

| Net | Regret cp | Top-1 | Clear+ ordering |
|---|---|---|---|
| SL | 44.58 | 0.5109 | 0.8558 |
| kC | 40.48 | 0.5162 | 0.8549 |
| O | 40.14 | 0.5179 | 0.8552 |
| S | 40.00 | 0.5195 | 0.8472 |
| G3 | 39.48 | 0.5166 | 0.8556 |
| L3 | 38.71 | 0.5195 | 0.8579 |
| C1 | 40.72 | 0.5117 | 0.8519 |
| C2 | 40.78 | 0.5101 | 0.8514 |

| Pair | Regret cp | Top-1 | Clear+ ordering |
|---|---|---|---|
| kC − SL | −4.1 [−8.0, −0.6] | +0.005 [−0.004, +0.016] | −0.0009 [−0.0037, +0.0020] |
| O − SL | −4.5 [−8.5, −0.8] | +0.007 [−0.003, +0.019] | −0.0006 [−0.0038, +0.0027] |
| S − SL | −4.6 [−8.6, −0.9] | +0.009 [−0.002, +0.019] | **−0.0086 [−0.0124, −0.0048]** |
| G3 − SL | −5.1 [−9.5, −1.2] | +0.006 [−0.004, +0.017] | −0.0002 [−0.0030, +0.0028] |
| L3 − SL | −5.9 [−10.4, −2.0] | +0.009 [−0.001, +0.020] | +0.0021 [−0.0008, +0.0053] |
| C1 − SL | −3.9 [−7.7, −0.3] | +0.001 [−0.010, +0.012] | −0.0040 [−0.0069, −0.0007] |
| C2 − SL | −3.9 [−7.9, −0.1] | −0.001 [−0.012, +0.012] | −0.0044 [−0.0081, −0.0008] |
| O − kC | −0.7 [−2.1, +0.6] | +0.002 [−0.004, +0.008] | +0.0003 [−0.0022, +0.0029] |
| S − kC | −0.8 [−2.2, +0.5] | +0.003 [−0.003, +0.009] | **−0.0077 [−0.0108, −0.0049]** |
| C2 − C1 | +0.0 [−1.7, +1.9] | −0.002 [−0.009, +0.006] | −0.0005 [−0.0033, +0.0022] |

Reading 1's top-1 means the argmax equals SF's best move under `ruler_consensus.py`. Reading 5's `top1_best` below
means the argmax is any zero-regret move. They are different measures.

### Reading 4

Pools, with hold-out rows / games:

| Pool | Path | Rows / games |
|---|---|---|
| G3 | `rl-gen3-from-ro/.../pool_G3` | 2,545 / 1,350 |
| C | `rl-deep-fast/.../pool_C` | 2,536 / 1,374 |
| kC | `rl-run1-volume/pool_kC` | 2,502 / 1,300 |
| G2C | `rl-precooldown-gen2/run_C/pool_G2` | 2,533 / 1,376 |
| G2D | `rl-precooldown-gen2/run_D/pool_G2` | 2,540 / 1,339 |

Pool G3's hold-out games lie on W's hold-out side (wide-window record), so it is unseen by W, L3 and L10 as well.

| Pair @ pool | Raw NLL | Refit NLL | Policy CE (= KL) | Entropy |
|---|---|---|---|---|
| kCraw − SL @kC | −.0592 [−.0733, −.0452] | **−.0087 [−.0150, −.0024]** | **−.0833 [−.0916, −.0754]** | −.237 |
| W − SL @G3 | −.0343 [−.0486, −.0214] | **−.0154 [−.0237, −.0078]** | **−.1322 [−.1442, −.1205]** | −.273 |
| L3 − SL @G3 | −.0388 [−.0540, −.0250] | **−.0158 [−.0244, −.0075]** | **−.1315 [−.1434, −.1197]** | −.271 |
| L10 − SL @G3 | −.0397 [−.0583, −.0221] | **−.0105 [−.0210, −.0003]** | **−.1207 [−.1329, −.1086]** | −.260 |
| C1 − M @C | −.0370 [−.0501, −.0234] | **−.0153 [−.0234, −.0069]** | **−.1605 [−.1762, −.1456]** | −.327 |
| D1 − M @C | −.0343 [−.0473, −.0214] | **−.0144 [−.0222, −.0065]** | **−.1585 [−.1737, −.1442]** | −.321 |
| Oraw − kC @C | −.0424 [−.0565, −.0281] | **−.0082 [−.0133, −.0031]** | −.0026 [−.0056, +.0004] | −.034 |
| RO − kC @C | −.0127 [−.0208, −.0052] | **−.0093 [−.0148, −.0039]** | +.0003 [−.0027, +.0032] | −.045 |
| Sraw − kC @C | +.0014 [−.0035, +.0062] | **+.0142 [+.0109, +.0177]** | −.0047 [−.0077, −.0018] | −.036 |
| G3raw − RO @G3 | −.0427 [−.0579, −.0275] | −.0014 [−.0064, +.0035] | +.0033 [+.0006, +.0060] | −.030 |
| C2 − C1 @G2C | −.0064 [−.0119, −.0012] | −.0027 [−.0065, +.0010] | −.0009 [−.0053, +.0037] | −.033 |
| D2 − D1 @G2D | −.0002 [−.0040, +.0034] | +.0003 [−.0019, +.0022] | −.0034 [−.0061, −.0009] | −.048 |

The baked kC, O, S and G3 give the same refit and policy differences as their raw files, to ±0.0004. All rows,
including the baked duplicates and the absolute values per net, are in `out/reading4.json`.

**Control against the code reviewer.**
- Refit difference: G3raw − RO is −0.0014 [−0.0064, +0.0035] against the reviewer's +0.0001 [−0.0048, +0.0052].
  The intervals overlap almost entirely.
- Absolute level: my refit sits about 0.02 lower (RO 0.7030 against 0.7235). The cause is sampling. Both draws use the
  same hold-out rule and differ only in stride (a global stride of 55 here, a per-shard `[::56]` there). The game-level
  standard error of an absolute NLL is about 0.02: my RO raw NLL is 0.7447 [0.7052, 0.7837], and the reviewer's 0.7637
  lies inside it. Paired differences are unaffected.
- Policy CE: the reviewer's 0.8366 → 0.8371 is the training manifests' figure, scored against the no-rescale target
  RO and G3 trained on. This reading scores against the stored target, so the levels differ (0.8471 → 0.8504). Neither
  shows an improvement.

### Reading 5

The noise floor between two seeds of the same 64-sim search on the same net:
- KL(R64n‖seed2) 0.156 [0.120, 0.197]
- symmetrised KL 0.151 [0.117, 0.192]
- JS 0.0200 [0.0168, 0.0236], so **g ≈ 0.040 [0.034, 0.047]**
- argmax agreement 0.923

Targets have exact zeros on 7 row-pairs, so a target used as the predictor gets a floor of 1e-6 × uniform on the
legal moves.

| Net | KL(R64n‖N) | KL − g | g share | KL(avg64‖N) | KL(R256n‖N) | KL(R800‖N) | Argmax regret (lb) |
|---|---|---|---|---|---|---|---|
| SL | .319 [.295, .344] | .279 [.257, .302] | 12.5 % [10.6, 14.6] | .300 | .496 | .802 | 44.6 |
| kC | .278 [.256, .300] | .238 [.218, .259] | 14.4 % | .257 | .444 | .771 | 40.5 |
| O | .306 | .266 | 13.1 % | .285 | .465 | .797 | 40.1 |
| RO | .298 | .258 | 13.4 % | .277 | .463 | .803 | 40.5 |
| G3 | .322 | .282 | 12.4 % | .301 | .487 | .833 | 39.5 |
| W | .283 | .243 | 14.1 % | .263 | .451 | .787 | 40.9 |
| L3 | .282 | .242 [.222, .264] | 14.2 % | .262 | .450 | .784 | 38.7 |
| S | .308 | .268 | 13.0 % | .286 | .466 | .799 | 40.0 |

Movement relative to the SL base (net − SL, negative = closer to the target):

| Net | Toward R64n | Toward R800 | Difference (R800 − R64n) |
|---|---|---|---|
| kC | −.041 [−.054, −.029] | −.032 [−.054, −.012] | +.010 [−.013, +.031] |
| W | −.036 [−.049, −.023] | −.015 [−.037, +.007] | +.021 [−.003, +.044] |
| L3 | −.036 [−.050, −.023] | −.018 [−.041, +.005] | +.019 [−.006, +.043] |
| RO | −.021 [−.036, −.005] | +.001 [−.024, +.024] | +.022 [−.005, +.048] |
| O | −.013 [−.029, +.003] | −.005 [−.031, +.019] | +.009 [−.020, +.036] |
| S | −.011 [−.027, +.005] | −.003 [−.029, +.021] | +.008 [−.021, +.036] |
| G3 | +.003 [−.015, +.024] | +.031 [+.002, +.059] | +.027 [−.004, +.058] |

Toward R256n, every net except G3 moved closer, with intervals excluding 0 (−.030 to −.053).

The targets' own regret:

| Target | Expected regret (lb, cp) | Argmax regret (lb, cp) | Top-1 best |
|---|---|---|---|
| R64n | 29.66 | 24.46 | .694 |
| R64n_seed2 | 29.61 | 23.99 | .697 |
| avg64 | 29.63 | 23.40 | .697 |
| R256n | 22.13 | 19.95 | .715 |
| R800 | 20.96 | 19.95 | .722 |

avg64's expected regret is exactly the mean of the two seeds', because expected regret is linear in the distribution.

Paired differences in argmax regret:
- avg64 − mean of the two seeds: −0.82 [−1.67, −0.12]
- avg64 − R64n: −1.06 [−2.55, +0.05]
- R256n − R64n: −4.51 [−8.38, −0.82]
- R800 − R64n: −4.51 [−8.27, −1.11]

R800 − R64n in expected regret: −8.70 [−11.56, −5.89].

### Per-generation numbers already recorded by the training manifests

Each generation's numbers are on its own pool's hold-out, so they are not comparable across rows. Source:
`out/harvest_manifests.json`.

| Net | Value NLL (start / mid / end) | Policy CE (start / mid / end) |
|---|---|---|
| kC | .7408 / .7014 / .7007 | .9297 / .9180 / .9153 |
| O | .7460 / .7026 / .7036 | .8670 / .8638 / .8633 |
| S | .7460 / .7471 / .7468 | .8670 / .8626 / .8618 |
| RO | .7460 / .7024 / .7036 | .8525 / .8508 / .8508 |
| G3 | .7487 / .7069 / .7071 | .8366 / .8372 / .8371 |
| C1 | .7744 / .7129 / .7129 | 1.0487 / .8917 / .8868 |
| D1 | .7744 / .7116 / .7120 | 1.0487 / .8948 / .8882 |
| C2 | .7928 / .7488 / .7447 | .8683 / .8697 / .8702 |
| D2 | .7956 / .7464 / .7472 | .8625 / .8601 / .8593 |

## Reading

This section stays within the intervals; it is diagnostic, with no rule.

**What the instruments can see.** Reading 3 (−0.0077 against kC) and reading 4's refit NLL (+0.0142) both see S's
known search-value damage. Reading 1 does not.

**First generations absorb both policy and value.** Every first generation (SL→kC, SL→W, L3 and L10, M→C1 and D1):
- lowers policy KL against the stored target by 0.08–0.16;
- lowers refit value NLL by 0.008–0.016;
- has intervals excluding 0 on both.

**Later generations absorb almost nothing in policy.**
- Policy KL moves by at most 0.005: O, RO and C1→C2 include 0; G3 is +0.003, worse; D1→D2 and S are −0.003 to −0.005.
- The value refit still improves one generation later (kC→O −0.008, kC→RO −0.009), then is null by generation 3
  (RO→G3, C1→C2, D1→D2).

**Against the three hypotheses.**
- "The value ranking never moves" is not supported on reading 4.
- "The learner absorbs only scale" is not supported: the refit removes scale and bias, and the remaining gain still
  excludes 0.
- "The policy absorbs in generation 1 only" is supported.

**Reading 5.**
- A trained net's residual KL to the SL base's 64-sim target (0.28–0.32) is not mostly search-seed noise: g is 0.040,
  12–14 % of it. Generation 1 closed only 0.04 of the SL base's 0.28 above-floor gap, and G3 closed none.
- The 256- and 800-sim targets are better than R64n on deep SF (argmax −4.5 cp; R800 expected −8.7 cp). Averaging two
  64-sim seeds buys at most about 1.7 cp. Target noise at 64 sims is therefore not a material explanation within these
  intervals.
- Trained nets did not move toward the 800-sim target more than toward the 64-sim one.

**What these readings cannot distinguish.**
- Whether the refit gains are value ranking that matters at 64 sims. RO's −0.009 coexists with a +5.5 Elo nomination
  and S's damage with −15.8 Elo; the instrument is not calibrated to Elo.
- Whether the first-generation drop is learning or adaptation of an SL-trained net to RL-pool positions. Every
  hold-out is the child's own training distribution, generated by its parent or a stronger net.
- Whether the policy null in later generations is real, or an artefact of scoring against the stored rather than the
  no-rescale target.
- Whether the above-floor KL is learnable at this net size and these settings. This is the question the next probe
  record asks.

## Limitations

- Readings 1 and 3: RO, W, L10, M, D1 and D2 not run.
- Reading 2: SL, S, kC and G3 still running; O, L3, C1, C2 and the six above not run.
- Reading 4 holds the fold fits fixed inside the bootstrap.
- Reading 5's targets come from the SL base's search, so for every later net they measure distance to the SL base's
  search, not to the net's own; g is a second-order estimate from two seeds.
- During reading 5's root forwards, reading 2's process was paused (SIGSTOP / SIGCONT) to stay within 4 threads;
  `logs/run_all.log` records it.
