# 2026-12-01: RL lineage mechanism readings (diagnostic, no rule)

**Status: diagnostic.** These are report-only CPU readings. No rule was pre-committed and nothing is decided by them.
Bank: `~/chess-artifacts/operations/rl-lineage-mechanism-20261201/`. `SHA256SUMS` [`5ab6bb7b`] covers `nets.tsv`, `inputs/`, `scripts/`, `out/`
and `logs/` after reading 2, its kC-raw settling test, the child-encoding probe, reading 2b and reading 2c. Earlier manifests are
kept unchanged: `SHA256SUMS.20261201` [`3b8aff76`], `SHA256SUMS.20261203` [`50acec05`], `SHA256SUMS.20261203b` [`62e08801`] and
`SHA256SUMS.20261203c` [`abc43612`] and `SHA256SUMS.20261203d` [`b3abda6d`]. No per-row or output file listed in an earlier manifest has changed. Only the append-only
`logs/run_all.log` gained lines.

## Question

The lineage plateaus at about +8 Elo over the SL base at 64 sims. The working hypothesis was:

> The policy absorbs the search target, but the value head does not improve, so 64-sim strength stays flat.

These readings ask:
- Where does each generation move? Each lineage net is compared with the SL base and with its parent.
- How much of the 64-sim target is learnable at all?

Three candidate explanations for the plateau were on the table. Each reading below is held against them:
- **H1, "the learner absorbs only scale":** training changes only the value head's overall temperature and draw bias,
  which a global (T, b) recalibration would undo.
- **H2, "the policy absorbs in generation 1 only":** the policy moves toward the search target in a first generation
  and not after.
- **H3, "the value ranking never moves":** no generation changes how the value head orders positions, either sibling
  moves against deep SF or positions against their outcome.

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
- Nets: reduced set (SL, S, kC, G3), read 12-03. Intervals resample POSITIONS (the audit set has no game ids), so
  they are narrower than a game bootstrap would give.
- Script: `scripts/analyze.py`; output `out/readings_r123.json` (a new file; `readings_r13.json` is untouched, and
  its R1/R3 values are identical in the new file). Commands: `logs/COMMANDS_r2.txt`.

**Reading 4: outcome-refit value NLL and policy CE / KL / entropy, per pair, on the child's own pool hold-out.**
- Rows: the game-level hold-out (`is_holdout_game(game_id, 0.05)`), with a global stride to about 2,500 rows.
- Value: (T, b) is fitted on one game-parity fold and scored on the other (grid T 81 log-spaced points in [0.25, 4],
  b 61 points in [−3, 3], via `fit_value_recal.recal_probs`). The refit removes overall scale and bias.
- Policy: the trainer's `heldout_metrics` formula against the stored target. The paired KL difference equals the CE
  difference by construction.
- Intervals: game bootstrap with the fold fits held fixed, which makes the intervals somewhat narrow.
- Scripts: `scripts/reading4_rows.py`, `scripts/reading4_analyze.py`; output `out/reading4.json`.

**Reading 4b: outcome concordance (Harrell's C) of the predicted expected score.** It is invariant to any monotone
recalibration, so it separates an ordering change from calibration. It runs on reading 4's banked forwards.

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

### Reading 2: 1-ply value regret (read 12-03)

The net picks the move whose child it values best (1 ply, FEN-only input, ≥ 8 pieces), and regret is scored in cp
against the frozen audit set's deep-SF labels. Higher means worse. There are 3,723 positions, paired by position, with
a position bootstrap (2,000 draws, seed 20261201).

**Two caveats decide what this table can say. Read them before the numbers.**
1. **Partial history: child and parent frame only.** `value_regret.py` builds the parent from the audit FEN, pushes
   the candidate move and encodes the child with `CBoard.from_board`. The child's own move stack is therefore one move
   long.
   - Observed on 100 audit positions (2,934 children; `scripts/enc_probe.py`, `out/enc_probe_100.json`):
     - history frame 0 (the child) and frame 1 (the parent) carry pieces on every child;
     - frames 2–7 are empty on every child;
     - the colour flag (plane 108) matches the child's side to move on 2,934 / 2,934. Every child is black to move,
       because the audit FENs are white-to-move canonical.
   - A truly empty stack (the child rebuilt from its own FEN) fills frame 0 only.
   - An earlier version of this caveat said "empty move stack, colour flag wrong on about 51 %". That describes a
     ROOT encoded from a bare FEN, not these 1-ply children.
     - It came from the 2026-08-02 audit-v2 pre-registration (`docs/experiment_ledger.md` line 28285): at the root the
       FEN-only flag is 0, while the stored rows carry 1 on 50.8 %.
     - The same ledger records that 1-ply children of this set already carry flag 1.0 (line 32789).
     - It also records that the flag was worth about 1 cp (`v1_stm` arm, line 28425).
   - Six of the eight history frames are still missing, so every net is still scored off its training input
     distribution, but less so than with a bare FEN.
   - The per-net size of this penalty has not been measured for SL, kC or G3. The evidence that exists:
     - **Most direct: a value-ruler history ablation on these same 3,723 rows**, for two older nets
       (`docs/experiment_ledger.md`, 2026-08-02 audit-v2 readout, lines 28384 and 28406–28420). It compares 1-ply value
       top-1 regret with real stored history (v2) against this FEN path (v1); the figures are v2 − v1, game-clustered:
       - boot512 +1.07 [−3.57, +5.82] cp;
       - iter477 −1.77 [−6.04, +2.40] cp;
       - the ledger's reading: "value is history-insensitive for both nets".

       History moved each net's value regret by less than about 2 cp, not significantly. The two nets differ by
       about 2.8 cp, with ±4–5 cp intervals.
     - Policy rulers on other nets, with the root built from a bare FEN (no history at all):
       - the 2026-09-01 history-mismatch probe (line 72095; table row 72106) and Arm B (line 72894), on d9 policy
         **top-1 (argmax)** regret on the T80 bank. Between two nets trained on real history, the penalty differs by
         about 8 cp: `prod_g1586` −2.5 [−5.1, +0.1], Arm B −10.9 [−15.4, −6.4] (hist − FEN).
       - the 2026-08-02 sweep (line 29428), on **expected** policy regret: −3.0 to −5.2 cp at every checkpoint of one
         older lineage. That statistic moves on 98 % of positions; the same entry's top-1 statistic ranged −5.23 to
         +1.84 cp, with 13 of 14 intervals including 0. A uniform shift in an expected metric does not show a uniform
         shift in an argmax statistic like this ruler's.
   - Reading 3 (sibling ordering on history-bearing boards) sees no loss for kC (−0.0009 [−0.0037, +0.0020]) or G3 (−0.0002 [−0.0030, +0.0028]) against SL.
   - **The sign of kC − SL and G3 − SL is therefore not established by this ruler.** The confound it rests on, a
     per-net history penalty of about 3 cp, is small and plausible, not demonstrated. The one value-ruler measurement
     suggests penalties of about 2 cp per net, but its intervals leave room for a 3 cp difference between nets.
   - **A history-input run is possible.** A matched-rows index for this audit set is archived
     (`audit_set_v1.matched_rows.npz`, 2026-09-04, `x_stored` for 4,000 / 4,000 rows, with `game_cluster_id`; ledger
     line 73040 has the build command). Its source snapshot survives for a rebuild.
     - The settling step is `value_regret.py --input-encoding stored --matched-rows <npz>` on SL, kC raw and G3, on the
       same rows, with game-clustered intervals.
     - It is reported as reading 2b, a follow-up. **Read 12-03: the gap holds with history.** kC raw − SL is +4.17
       [+1.88, +6.68] and G3 − SL is +4.05 [+1.62, +6.57], game-clustered. See "Reading 2b".
2. **Baked vs raw: settled, the bake is not the explanation.** kC, S and G3 are baked, meaning a (T, b) value recal is
   folded into the head; SL is raw. The settling test below scores kC RAW. Baked − raw kC is −0.17 [−0.51, +0.17] cp,
   and the regret changes on only 2.1 % of positions.

**Which contrasts are like-for-like.**
- S − kC (+6.29) and G3 − kC (+0.27) compare baked nets with baked nets in the same input class. These are the
  contrasts the ruler supports, although the FEN-only penalty may still differ between nets.
- kC raw − SL compares raw with raw. It removes the bake but not the per-net FEN-only penalty, so its sign is still
  not established.

| Net | Mean regret cp | − SL | − parent / grandparent |
|---|---|---|---|
| SL | 30.14 | — | — |
| kC (baked) | 33.40 | **+3.26 [+1.03, +5.55]** | — |
| S (baked) | 39.69 | **+9.55 [+7.10, +12.30]** | − kC (parent) **+6.29 [+4.12, +8.64]** |
| G3 (baked) | 33.67 | **+3.53 [+1.17, +5.79]** | − kC (grandparent) +0.27 [−1.65, +2.19] |

The per-position regret is unchanged on 78–83 % of positions. kC is worse than SL on 8.6 % and better on 8.0 %; G3 is worse on
11.7 % and better on 10.4 %. The G3 − kC line was computed outside `analyze.py` with the same estimator, because G3's
parent RO was not run.

**kC raw (settling test, 12-03).** `train/model.pt` (sha256 `6d679b16…`, the bake's input), same flags, CPU.
Output: `out/vr_kCraw.jsonl` and `out/reading2_kcraw.json` (`scripts/r2_kcraw.py`, same estimator).

| Contrast | Δ regret cp | share of positions with regret worse / better |
|---|---|---|
| kC baked − kC raw (the bake alone) | −0.17 [−0.51, +0.17] | 0.9 % / 1.2 % |
| kC raw − SL (raw vs raw) | +3.43 [+1.20, +5.74] | 9.0 % / 8.1 % |
| S − kC raw | +6.12 [+3.95, +8.50] | 7.4 % / 4.7 % |
| G3 − kC raw | +0.10 [−1.82, +1.99] | 8.1 % / 7.8 % |

The bake changes almost nothing on this ruler, so the "− SL" gap is not the bake. What remains is a value change or a
per-net FEN-only penalty difference, which this ruler cannot separate. Reading 3 (sibling ordering on history-bearing boards) sees no loss for kC (−0.0009 [−0.0037, +0.0020]) or G3 (−0.0002 [−0.0030, +0.0028]) against SL.

### Reading 2b: 1-ply value regret on stored (history-bearing) inputs — PRE-COMMITTED 2026-12-03, before any stored forward

**Purpose.** To settle the input caveat on reading 2. Reading 2 scored a child with only a parent frame, with six
history frames missing.

**Instrument.**
- `scripts/value_regret.py --input-encoding stored --matched-rows inputs/audit_set_v1.matched_rows.npz`, with
  `--device cpu --min-pieces 8 --dump-per-position` and the default batch 256 (as in reading 2).
- Same pin worktree (`d08b03adb`), same audit set and deep-SF labels, same 3,723 positions.
- The index is a read-only copy of the 2026-09-04 archive file, sha256 `f6041720…`. It covers 3,723 / 3,723 of these
  rows (checked by FEN), declares `lc0_root_legacy_meta` + `v2_threats`, passes the loader's compatibility check, and
  has `game_cluster_id` on every row.
- Nets: SL, kC raw and G3 baked (the reading-2 file), plus kC baked if time allows.

**Contrasts.** kC raw − SL and G3 − SL on stored inputs.
- Paired by position.
- Game-clustered bootstrap: resample `game_cluster_id` clusters, 2,000 draws, seed 20261203.
- Also reported: each net's stored − FEN-only difference, which is the history effect per net.

**Rule (each contrast separately):**
- **The interval excludes 0 and the point is positive**, the same sign as reading 2. That net's 1-ply value regret IS
  worse than SL's on this set, with history-bearing inputs. Reading 2's "sign not established" is resolved as
  "worse".
- **The interval includes 0.** The FEN-only gap is not reproduced with history. It is read as an input artifact at this
  resolution, and no value-regret difference from SL is shown.
- **The interval excludes 0 and the point is negative.** The FEN-only gap reverses with history: an input artifact, and
  the net is better than SL on this ruler.

**Result (read 2026-12-03, after the rule above was committed in 6d7e4a49a).**
- Run: `scripts/run_r2b_stored.sh`, CPU only. No process held `/dev/dxg` (checked in the first minute).
- Output: `out/vr_stored_{SL,kCraw,G3,kC}.jsonl` (per-position observations) and `out/reading2b.json`
  (`scripts/r2b_analyze.py`).
- All 3,723 positions were matched in the index, in 774 game clusters.

| Contrast (stored inputs) | Δ regret cp, game-clustered | Share of positions worse / better |
|---|---|---|
| **kC raw − SL** | **+4.17 [+1.88, +6.68]** | 9.6 % / 7.8 % |
| **G3 − SL** | **+4.05 [+1.62, +6.57]** | 12.2 % / 9.9 % |
| kC baked − SL (POST-HOC, not in the rule) | +3.99 [+1.60, +6.44] | 9.6 % / 7.9 % |

Only kC raw − SL and G3 − SL are in the pre-committed rule. POST-HOC, for comparison, the FEN-only contrasts with the
same clustered bootstrap are kC raw +3.43 [+1.17, +5.69], G3 +3.53
[+0.99, +6.13] and kC baked +3.26 [+0.94, +5.49].

**Per-net history effect** (stored − FEN-only, game-clustered; pre-registered as reported, not part of the rule):

| Net | Effect, cp |
|---|---|
| SL | −0.88 [−1.83, +0.07] |
| kC raw | −0.13 [−1.69, +1.63] |
| G3 | −0.36 [−1.80, +1.19] |
| kC baked | −0.15 [−1.63, +1.59] |

The regret changes on 13–14 % of positions, which shows the stored inputs did reach the net. Mean regret is 29.26 cp
for SL and 33.25–33.43 cp for the trained nets.

**Verdict by the pre-committed rule: both intervals exclude 0 with a positive point.**
- kC's and G3's 1-ply value regret IS worse than the SL base's on this set with history-bearing inputs, by about 4 cp.
  Reading 2's "sign not established" resolves as "worse".
- The FEN-only gap was not an input artifact. The per-net history effects (table above) all have intervals that include
  0: SL −0.88 [−1.83, +0.07], kC raw −0.13 [−1.69, +1.63], G3 −0.36 [−1.80, +1.19].
- This is consistent with the 08-02 finding that value is history-insensitive.
- **Strength context:** this lineage plays about +8 Elo over the SL base at 64 sims. "Worse 1-ply value regret on the
  audit set" does not mean "weaker", and whether the loss is in ranking or calibration is not established.
- Encoder drift (from the #1697 review): the 06-02 snapshot's stored parent planes differ slightly from the pin encoder
  in the rule-50, mobility and pawn-storm planes. That is drift, not a splice defect, and it is the same for every net.

**What it does not establish.**
- Strength (see the context line above).
- **Not measured on stored inputs:** S (G1 is reading 2c), gen1, O, RO, L3, W, L10, M, C1, C2,
  D1 and D2.
- Whether the loss is in value ranking or in calibration that the 1-ply argmax reads. The bake changes almost nothing,
  but a 1-ply argmax over expected scores is not a ranking-only measure.
- Reading 3 (sibling ordering, a ranking measure) sees no loss for kC or G3. The two rulers differ: reading 3 uses
  clear+ pairs among scored children, while this ruler weights the chosen move's cp regret.

### Reading 2c: the same stored-input reading on fast-volume G1 — PRE-COMMITTED 2026-12-03, before any G1 forward

**Question.** G1 is the one net that cleared +15: +19.2 [+14.8, +23.6] over SL at 64 sims, trained on 317k fast games.
Does it show the same ≈ +4 cp value-regret loss against SL as kC and G3?

**The contrast.** G1 − SL only. Everything else is 2b's:
- stored inputs, the same matched index, the same 3,723 positions and the same deep-SF labels;
- paired by position, with a `game_cluster_id` bootstrap (2,000 draws, seed 20261203);
- SL's banked `out/vr_stored_SL.jsonl` is REUSED, not re-run.

**The G1 file.** The pre-committed contrast uses **G1 baked**: `rl-fast-volume/run/G1_baked.pt`, sha256
`f14039d1f23cc9e716356d494e5214323b80341fc8de40dae635b6566fa19c4a`, read-only.
- Why baked: play uses the baked net (bake-play Step 1), and G3 in 2b was baked.
- Its source is the raw `arm_G1/gen_0001/train/model.pt`, sha256 `1139fc1d…`, per the bake manifest. The bake (T
  0.5914, b +0.5100) changes only `value_wdl.net.2`.
- G1 raw is run second, if time allows. G1 raw − SL is then **POST-HOC**: G1's b +0.51 is a large draw-mass shift, so
  the bake may matter more here than kC's did.

**Rule:**
- **The interval is above 0.** The value-regret loss is general: it comes with RL training of this kind even when
  strength rises.
- **The interval is below 0.** G1 differs: game volume repaired or avoided it.
- **The interval includes 0.** Not resolved at this n; the half-width is stated.

**Known confound, stated in advance.** G1's value is calibrated to fast-game outcomes (fewer draws, a label shift),
and the audit set is stock positions. A G1 difference may be label-distribution shift, not value quality.

**Deadline.** Finished or stopped by 14:30 EST 2026-12-03, because of the fast-volume trainer smoke's RAM.

**Result (read 2026-12-03, after the rule above was committed in 17977e161).**
- Run: `scripts/run_r2c_g1.sh`, CPU only, no `/dev/dxg` holder. G1 baked ran 06:53–08:10 and G1 raw 08:10–09:57, well
  inside the deadline.
- Output: `out/vr_stored_G1b.jsonl` and `out/vr_stored_G1raw.jsonl` (per-position), `out/reading2c.json`
  (`scripts/r2c_analyze.py`) and `out/reading2c_posthoc.json` (`scripts/r2c_posthoc.py`).

| Contrast (stored inputs, game-clustered, 3,723 positions, 774 clusters) | Δ regret cp | Share worse / better |
|---|---|---|
| **G1 baked − SL (pre-committed)** | **−0.25 [−2.63, +2.23]** | 8.8 % / 8.9 % |
| G1 raw − SL (POST-HOC) | −0.29 [−2.71, +2.22] | 8.8 % / 8.8 % |
| G1 baked − G3 (POST-HOC) | −4.30 [−6.38, −2.38] | 7.4 % / 10.0 % |
| G1 baked − kC raw (POST-HOC) | −4.43 [−6.35, −2.62] | 6.8 % / 9.1 % |

Mean stored regret: SL 29.26, G1 baked 29.01, G1 raw 28.98 cp.

**Verdict by the pre-committed rule: the interval includes 0. Not resolved at this n; the half-width is about 2.4 cp.**

POST-HOC, outside the rule:
- G1's interval excludes the ≈ +4 cp loss that kC and G3 show (its upper bound is +2.23).
- G1 is better than G3 and kC raw on this ruler by about 4.3 cp, with intervals excluding 0.
- So G1 does not show the lineage's value-regret loss. Whether it is better than SL is not resolved.
- Confounds: G1 differs from kC and G3 in game count (317k fast games), 8-sim fast plies, lineage depth (1 generation from SL, against 2 for kC and 4 for G3) and label shift with recalibration (b +0.51). The gap is NOT attributed to volume.
- The bake makes no difference here either (raw −0.29 vs baked −0.25), despite b +0.51.
- The pre-stated confound applies: G1's value is calibrated to fast-game outcomes, and the audit set is stock positions.

**Strength context:** G1 plays +19.2 [+14.8, +23.6] over SL at 64 sims and the kC/G3 lineage about +8. 1-ply value
regret on the audit set is not strength, and ranking vs calibration is not established.

**Not measured on stored inputs:** S, gen1, O, RO, L3, W, L10, M, C1, C2, D1 and D2.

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
- Absolute level: my refit sits about 0.02 lower (RO 0.7030 against 0.7235). Both draws use the same hold-out rule and
  differ only in stride: a global stride of 55 here, a per-shard `[::56]` there. **Same rows, same level:** rebuilding the reviewer's exact rows (2,567 rows / 1,353 games) and forwarding RO_baked on
  CPU gives raw NLL 0.76373, the reviewer's figure to five digits, against 0.7447 on reading 4's rows (game bootstrap
  [0.7052, 0.7837]). So the gap is the row draw. The two draws share 1,343 games but take different rows within them;
  which rows drive the 0.019 is not resolved (`scripts/gap_check.py`, `out/gap_check.json`). Paired differences are
  unaffected.
- Policy CE: the reviewer's 0.8366 → 0.8371 is the training manifests' figure, scored against the no-rescale target
  RO and G3 trained on. This reading scores against the stored target, so the levels differ (0.8471 → 0.8504). Neither
  shows an improvement.

### Reading 4b: does the refit gain change ordering or only calibration?

**Method.** This uses reading 4's banked forwards on the same rows; no new forwards.
- Each net's predicted expected score is s = P(W) + ½ P(D).
- **Concordance** (Harrell's C) of s against the outcome is computed over every row pair with different outcomes, with
  W > D > L, and ties in s count ½.
- C is unchanged by any strictly monotone recalibration of s, so a child − parent change in C is a change in how
  positions are ordered, not in calibration.
- The per-class AUCs are also reported: W against the rest, and L against the rest.
- Intervals: paired game bootstrap, 2,000 draws.
- Files: `scripts/reading4b.py`, `out/reading4b.json`. C was checked against a brute-force pair count on one net
  (identical).

| Pair @ pool | Concordance | AUC (win) | AUC (loss) |
|---|---|---|---|
| kCraw − SL @kC | +.0014 [−.0013, +.0039] | +.0011 [−.0020, +.0041] | +.0024 [−.0011, +.0057] |
| W − SL @G3 | +.0019 [−.0013, +.0051] | +.0056 [+.0017, +.0095] | −.0018 [−.0060, +.0023] |
| L3 − SL @G3 | +.0013 [−.0020, +.0046] | +.0054 [+.0012, +.0096] | −.0026 [−.0069, +.0015] |
| L10 − SL @G3 | −.0002 [−.0042, +.0039] | +.0048 [−.0005, +.0099] | −.0044 [−.0099, +.0010] |
| C1 − M @C | +.0011 [−.0014, +.0038] | +.0024 [−.0010, +.0061] | −.0004 [−.0034, +.0026] |
| D1 − M @C | −.0001 [−.0025, +.0023] | +.0002 [−.0030, +.0035] | −.0003 [−.0030, +.0024] |
| Oraw − kC @C | +.0013 [−.0015, +.0040] | +.0050 [+.0015, +.0085] | −.0013 [−.0050, +.0025] |
| RO − kC @C | +.0004 [−.0020, +.0029] | +.0023 [−.0006, +.0053] | −.0014 [−.0045, +.0018] |
| Sraw − kC @C | −.0004 [−.0022, +.0012] | +.0019 [−.0004, +.0043] | −.0031 [−.0051, −.0013] |
| G3raw − RO @G3 | +.0009 [−.0021, +.0042] | +.0029 [−.0011, +.0068] | +.0004 [−.0034, +.0043] |
| C2 − C1 @G2C | +.0006 [−.0017, +.0028] | −.0021 [−.0050, +.0006] | +.0031 [+.0004, +.0060] |
| D2 − D1 @G2D | +.0006 [−.0010, +.0023] | +.0032 [+.0012, +.0055] | −.0023 [−.0043, −.0005] |

Absolute concordance is 0.79–0.81 for every net.

**Result.** Concordance moves in no pair; every interval contains 0. Where a per-class AUC moves, the win and loss AUCs
mostly move in opposite directions (W, L3, O, D2). That pattern is a shift in how scores sit around draws, not a better
overall ordering.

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

**What each reading shows.**
- **Policy.** Every first generation (SL→kC, SL→W, L3 and L10, M→C1 and D1) lowers policy KL against the stored
  target by 0.08–0.16, with intervals excluding 0. Later generations move it by at most 0.005: O, RO and C1→C2 include
  0; G3 is +0.003, worse; D1→D2 and S are −0.003 to −0.005.
- **Value, refit NLL (reading 4).** Every first generation lowers the outcome NLL left after a global (T, b) refit by
  0.008–0.016, with intervals excluding 0. It still improves one generation later (kC→O −0.008, kC→RO −0.009) and is
  null by generation 3 (RO→G3, C1→C2, D1→D2).
- **Value, ordering against deep SF (reading 3).** Sibling ordering does not move in any first generation measured
  (kC −0.0009 [−0.0037, +0.0020] and L3 +0.0021 [−0.0008, +0.0053] against SL). C1 and C2 lose a little
  (−0.004 against SL).
- **Value, ordering against the outcome (reading 4b).** Outcome concordance does not move in any pair; every interval
  contains 0 and lies within ±0.005.

**Against the three explanations.**
- The refit removes only a global temperature and draw bias. A lower refit NLL is therefore consistent with a better
  ranking, and equally with calibration that is not global, such as a phase- or material-dependent miscalibration being
  corrected with no change in ordering.
- Both ordering measures stay flat: sibling ordering against deep SF (reading 3) and outcome concordance, which no
  monotone recalibration can change (reading 4b). Together with the refit gain, this is **consistent with calibration
  that is not global**. It **does not establish a ranking gain** in any generation.
- **H1** ("absorbs only scale", meaning a global scale) is therefore not the whole story: something beyond a global
  (T, b) changes in first generations. But nothing shows that the extra change is ordering rather than non-global
  calibration.
- **H3** ("the value ranking never moves"): no reading shows an ordering gain. Reading 3 shows ordering losses for S
  (−0.0077 against kC) and for C1 and C2 (about −0.004 against SL), with intervals excluding 0.
- **H2** ("the policy absorbs in generation 1 only") is supported by the policy KL.
- **Reading 2 (1-ply value regret; among kC, S and G3 on a FEN-only 1-ply ruler, baked nets against the raw SL base).**
  - The like-for-like contrasts:
    - S − kC is +6.3 [+4.1, +8.6]. The ruler sees S's known damage against its parent.
    - G3 − kC is +0.3 [−1.7, +2.2], no change.
  - The "− SL" deltas (kC +3.3, G3 +3.5, S +9.6) are not the bake: kC raw − SL is +3.4, and baked − raw is −0.2
    [−0.5, +0.2]. **Reading 2b (stored, history-bearing inputs, game-clustered) settles the sign:** kC raw − SL +4.17
    [+1.88, +6.68] and G3 − SL +4.05 [+1.62, +6.57] are worse, so the FEN-only gap was not an input artifact. Reading 3 (sibling ordering on history-bearing boards) sees no loss for kC (−0.0009 [−0.0037, +0.0020]) or G3 (−0.0002 [−0.0030, +0.0028]) against SL.
  - This is a position bootstrap with no game clustering.
- S's damage is visible on sibling ordering and refit NLL but not on outcome concordance (−0.0004 [−0.0022, +0.0012]).
  Outcome concordance is a coarse ordering measure on about 2,500 rows.

**Reading 5.**
- A trained net's residual KL to the SL base's 64-sim target (0.28–0.32) is not mostly search-seed noise: g is 0.040,
  12–14 % of it. Generation 1 closed only 0.04 of the SL base's 0.28 above-floor gap, and G3 closed none.
- The 256- and 800-sim targets are better than R64n on deep SF (argmax −4.5 cp; R800 expected −8.7 cp). Averaging two
  64-sim seeds buys at most about 1.7 cp. Target noise at 64 sims is therefore not a material explanation within these
  intervals.
- Trained nets did not move toward the 800-sim target more than toward the 64-sim one.

**What these readings cannot distinguish.**
- Whether the refit gains are ranking or non-global calibration. Readings 3 and 4b see no ordering change, and an
  isotonic per-net recalibration was not run. Separately, the instrument is not calibrated to Elo: RO's −0.009
  coexists with a +5.5 Elo nomination and S's damage with −15.8 Elo.
- Whether the first-generation drop is learning or adaptation of an SL-trained net to RL-pool positions. Every
  hold-out is the child's own training distribution, generated by its parent or a stronger net.
- Whether the policy null in later generations is real, or an artefact of scoring against the stored rather than the
  no-rescale target.
- Whether the above-floor KL is learnable at this net size and these settings. This is the question the next probe
  record asks.

## Corrections (2026-12-03)

- **W, L3 and L10 are not first generations.** Each was trained once from the SL base over the four-pool union: 8,714,744
  presented rows and 17,023 updates (`2026-11-29-rl-wide-window-from-sl-base.md`, "What W is, exactly"). That is about
  3.2× one stock generation. Wherever this record groups "SL→W, L3 and L10" with first generations, read "trained from
  the SL base, at a larger dose".
- **kC is two training generations from the SL base, and RO three** (SL → gen1 → kC → RO → G3; same record, "The chain
  is four generations"). "SL→kC" is therefore two generations, not one. The direct first generation (gen1) was not
  read here.

## Limitations

- Readings 1 and 3: RO, W, L10, M, D1 and D2 not run.
- Reading 2: read on SL, S, kC and G3 only; O, L3, C1, C2 and the six above not run. The sign against SL is settled
  by reading 2b (stored inputs, game-clustered): kC and G3 are about 4 cp worse. The bake was tested on kC and is not
  the cause.
- Reading 4 holds the fold fits fixed inside the bootstrap.
- Reading 5's targets come from the SL base's search, so for every later net they measure distance to the SL base's
  search, not to the net's own; g is a second-order estimate from two seeds.
- During reading 5's root forwards, reading 2's process was paused (SIGSTOP / SIGCONT) to stay within 4 threads;
  `logs/run_all.log` records it.
