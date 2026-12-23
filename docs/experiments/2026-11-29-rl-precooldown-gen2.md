# RL: pre-cooldown start, generations 2–6 for arms C and D: does the +20 repeat? (registered 11-29; read 11-30 / 12-01: neither arm repeats; closed)

Bank: `~/chess-artifacts/operations/rl-precooldown-gen2/` (new, prefix `PG/`). Read only: the pre-cooldown bank (arms
C and D: `C_baked.pt`, `D_baked.pt`, their train dirs and fits, the Stage 1 reads), the value follow-up's `common23/`,
deep/fast phase A's `collect_C` manifest and phase B's `stage2_flags.sh`, `sl_base.pt`. Pin `d08b03adb`, interpreter
`~/projects/chess/.venv/bin/python`.

## Overall verdict (both arms read; 2026-12-01)

**Neither pre-drop arm repeats its generation-1 gain in its first on-policy generation.**

| Arm | Rate (flat) | Generation 1 vs M | **Generation 2 vs generation 1** (decides) | G1 vs the SL base | G2 vs the SL base |
|---|---|---|---|---|---|
| C | 7.422e-6 / 1.4844e-4 | +18.78 [+9.52, +28.05] | **−3.66 [−9.11, +1.78]**, does not repeat | −14.26 [−21.79, −6.73] | −12.45 [−19.84, −5.06] |
| D | 3e-6 / 6e-5 | +23.34 [+14.02, +32.67] | **−6.43 [−11.70, −1.16]**, does not repeat | −12.59 [−20.12, −5.07] | −15.71 [−23.28, −8.14] |

All reads are at 64 sims. Generation 2 vs generation 1 is 9,600 games per arm. The vs-SL reads are 4,800 games each,
on seed 2026120001, so all four use the same openings.

- **By the pre-committed rule**, both chains ended at generation 2 with 0 consecutive passes. Neither extension was due,
  since both upper bounds are below +10.
- **After two generations both arms sit about 12–16 Elo below the finished SL base** on the same openings.
- **The owner's hypothesis is not supported by this test.** He proposed that starting before the SL rate drop and staying
  at the higher rate gives a higher ceiling. Arm C is that recipe, and it did not repeat. This is not a refutation: the
  test is narrow (below).
- **Limits.**
  - One seed per read, one chain per arm, and a stock 64-sim collect of 27,955 games per generation.
  - This does not test a pre-drop start under a different recipe, such as more games per generation or a cooldown at
    the end.
  - It says nothing about why. **Confound 1** stays a named, untested candidate: generation 1 trained on kC's off-policy
    rows, which came from a stronger actor, while generation 2 trained on the arm's own games.
- **Spent:** about 21.5 h of wall time over both arms, including a 38-minute wait in arm D for a quiet GPU. The record
  budgeted 21.2 GPU-h for "C2 then D2, both stop".
- The chain record is **closed**. No generation 3 runs for either arm.

## Arm D verdict (read 2026-12-01)

**By the pre-committed rule, arm D does not repeat its generation-1 gain.** Arm D is the pre-drop net trained flat at
the floor, 3e-6 / 6e-5, and its generation 1 gained +23.34 over M. Generation 2 (D2) against generation 1 (D1) read
**−6.43 [−11.70, −1.16]** at 64 sims over 9,600 games. The upper bound is below +10, so the rule labels it "does not
repeat", and the chain ended after generation 2 with 0 consecutive passes. The interval excludes zero on the negative
side. The rule has no label for that; it is stated here as the interval.

| Read (64 v 64, matched sims, T 0.1, no noise, max-plies draw) | Games | Openings, seeds | E [95 % CI] | W / D / L (the D net) | File |
|---|---:|---|---|---|---|
| **D2 vs D1** (decides) | 9,600: look 1 (1,600 per seat) + look 2 (3,200 per seat), 2,100 keys | `eval.pgn`, 2026120021 + 2026120022 | **−6.43 [−11.70, −1.16]**, final at look 2 (no extension) | 2,685 / 4,053 / 2,862 | `PG/run_D/contrast_G2_parent_looks2.json` [`2afe63ba`] |
| D1 vs the SL base (reported) | 4,800 (2,400 per seat), 1,200 keys | `eval.pgn`, 2026120001 (shared) | −12.59 [−20.12, −5.07] | 1,321 / 1,984 / 1,495 | `PG/run_D/contrast_G1_SL.json` [`f50cb774`] |
| D2 vs the SL base (reported) | 4,800 (2,400 per seat), 1,200 keys | `eval.pgn`, 2026120001 (the same openings) | −15.71 [−23.28, −8.14] | 1,279 / 2,025 / 1,496 | `PG/run_D/contrast_G2_SL.json` [`c5ed6799`] |

- Every seat had 0 max-plies draws.
- The rule's output is `PG/run_D/decision_2.json` [`48adb9e0`] (passes false, continue false).
- The verdict is `PG/run_D/verdict.json` [`44b1b5e2`]: "does not repeat", 0 consecutive passes, no HOLD.
- On the cumulative curve, D1 read −12.59 and D2 −15.71 against the SL base, a difference of −3.12 Elo on the same
  openings. No opening-paired contrast of the two reads was computed, so whether that difference is significant is left
  unresolved. The registered verdict ("does not repeat") comes from the direct D2-vs-D1 read and is unaffected.
- As for C, D1's direct read against the SL base (−12.59) is above the record's estimate by addition (about −21.3).

**Generation 2's facts (all checks passed; no HOLD):**
- **Parent.** `parent0` re-baked D1 bit-identical to `D_baked.pt`'s net, with the 4-group saved optimizer at 3e-6, ratio
  20 (`PG/run_D/parent0_check.json` [`9a332cf0`]). `G1_baked.pt` is `a77af5c9…` and `G2_baked.pt` is `cec3c2ac…`.
- **Collect** (`PG/run_D/collect_check_G2.json` [`29a6c4c7`]):
  - 27,955 games and 2,833,018 rows, at 5,374 games/h over 18,727 active seconds;
  - decisive share 50.5 %, mean 102.3 plies after book, 0 unresolved or capped games;
  - settings equal collect_C's except the seed (2026120102), and the actor is D1.
- **Plan and training:**
  - U = 5,271 updates, snapshots at 2,636 and 5,271, presented rows 2,698,450;
  - the memory smoke passed at a 16.96 GiB peak reserved;
  - the train settings equal arm D's generation 1 except the seed and snapshots (`PG/run_D/same_G2.json` [`ebb798d9`]).
- **Realised LR** (`PG/run_D/lrchk_G2.json` [`fe23e74e`]): all 11 checks pass, with base lrs [6e-05, 3e-06 × 3].
- **Held-out losses** on 134,568 rows, before → after:
  - policy CE 0.8625 → 0.8593;
  - value NLL 0.7956 → 0.7472.
- **Recalibration** against D1 (`PG/run_D/recal_bounds_G2.json` [`6bd21e43`]): passed.
  - Half-way: T 0.7063, b −0.2044. Final: T 0.7099, b −0.2656.
  - The box was T [0.5085, 1.4023], b [−0.4827, +0.2414].
  - R2: |Δ ln T| 0.0050 and |Δ b| 0.0612, against the bound 0.10 (s = 1).

**Run history** (`PG/run_D/exit.history` [`61cacfd5`], `PG/run_D/resume.log` [`e4646fde`]):
1. **Launched 19:42:41 EST 11-30.**
2. **Exit 8 at 19:46:48.** The arena driver's own gate, `arena_standard`'s `gpu_gate` at the pin, refused seat `rSL1_1_A`
   on "GPU utilisation reached 10 % (5 samples; needs < 10 %)", with zero games played
   (`PG/run_D/aborted_20261201T005118/rSL1_1_A.log` [`52bf1726`]).
3. **Relaunch at 19:48:32, exit 87.** The seat was PARTIAL, at 0 of 2,400 games.
4. **The seat was moved aside.** The coordinator moved its two files to `run_D/aborted_20261201T005118/`, as the
   launcher's message instructs. Nothing was deleted.
5. **Relaunch at 20:26:41**, once the GPU was quiet. The gate passed at 3,889 MiB against its ceiling of 3,894 MiB, with
   utilisation at most 1 %. That ceiling is the gate's default: the largest banked idle reading, 3,382, plus 512, because
   `GPU_IDLE_BASELINE` does not exist.
6. **The run then went straight through:**
   - D1 vs the SL base: 20:26–21:24;
   - collect_2: 21:24:12–02:46:19;
   - smoke and train: 02:46–03:28;
   - fits, gate and bake: 03:28–03:47;
   - reads: 03:47:52–06:43:22;
   - `PG_DONE` at 06:43:22 with exit 0.

What `resume.log` confirms about the two relaunches:
- **No finished step re-ran.** Both relaunches logged `skip parent0` and `skip msmoke_1`, and only `rSL1` ran again.
- **The registered seeds were used:** collect 2026120102, vs parent 2026120021 / 22, vs SL 2026120001.
- **No guard or baseline file was changed.**

The arena gate (3,894 MiB, < 10 %) is stricter than this bank's `gpu_guard_pg.sh`, which is why the guard passed and the
seat did not.

**Outputs pinned.** `PG/SHA256SUMS.outputs.D` [`f57e977e`] lists 147 files under `run_D/`, the same pattern as
`SHA256SUMS.outputs.C`, plus the two files in `aborted_20261201T005118/`.

## Arm C verdict (read 2026-11-30)

**By the pre-committed rule, arm C does not repeat its generation-1 gain.** Arm C is the pre-drop net held flat at
1.4844e-4 / 7.422e-6. Its generation 1 gained +18.78 over M. Generation 2 (C2) against generation 1 (C1) read **−3.66
[−9.11, +1.78]** at 64 sims over 9,600 games. The upper bound is below +10, so the rule labels it "does not repeat". The
interval excludes +10, and the chain ended after generation 2 with 0 consecutive passes. The estimate is also below zero,
but the interval includes zero, so C2 is not shown to be worse than C1 either.

| Read (64 v 64, matched sims, T 0.1, no noise, max-plies draw) | Games | Openings, seeds | E [95 % CI] | W / D / L (the C net) | File |
|---|---:|---|---|---|---|
| **C2 vs C1** (decides) | 9,600: look 1 (1,600 per seat) + look 2 (3,200 per seat), 2,074 keys | `eval.pgn`, 2026120321 + 2026120322 | **−3.66 [−9.11, +1.78]**, final at look 2 (no extension) | 2,766 / 3,991 / 2,843 | `PG/run_C/contrast_G2_parent_looks2.json` [`ffc78744`] |
| C1 vs the SL base (reported) | 4,800 (2,400 per seat), 1,200 keys | `eval.pgn`, 2026120001 (shared by both arms) | −14.26 [−21.79, −6.73] | 1,302 / 1,999 / 1,499 | `PG/run_C/contrast_G1_SL.json` [`f7e35bb3`] |
| C2 vs the SL base (reported) | 4,800 (2,400 per seat), 1,200 keys | `eval.pgn`, 2026120001 (the same openings) | −12.45 [−19.84, −5.06] | 1,314 / 2,000 / 1,486 | `PG/run_C/contrast_G2_SL.json` [`802d00a1`] |

Every seat had 0 max-plies draws. The rule's output is `PG/run_C/decision_2.json` [`444a988a`] (passes false, continue
false), and the verdict is `PG/run_C/verdict.json` [`e4ea07d2`] ("does not repeat", 0 consecutive passes, last
completed generation 2, no HOLD).

**The cumulative curve.** After two generations at the pre-drop rate, arm C is still about 12–14 Elo below the finished
SL base on the same openings. C1 read −14.26 and C2 −12.45, a difference of +1.81 Elo on the same seed. No
opening-paired contrast of the two reads was computed, so whether that difference is significant is left unresolved, and
it is not claimed as a gain. The registered verdict ("does not repeat") comes from the direct C2-vs-C1 read and is
unaffected.
- A side note, not resolved here: C1's direct read against the SL base (−14.26) is about 11.5 Elo above the estimate
  by addition the record used (M −44.6 vs the SL base, plus C's +18.78 vs M, gives about −25.8). Those reads used
  different seeds and opponents.

**Limits.**
- One seed per read, one chain, a stock 64-sim collect and 27,955 games per generation.
- This is one arm. **Arm D** has the same start at the floor rate. It is running (launched 19:42:41 EST 11-30) and is the
  other half of the owner's question.
- **Nothing is concluded here about the pre-drop start as a whole until D reads.**
- No cause is claimed. Untested candidates for why generation 1 gained and generation 2 did not include:
  - generation 1 trained off-policy on kC's stronger rows (Confounds 1);
  - selection of a high generation-1 read (Confounds 2);
  - the generation-1 gain being consolidation at a fresh rate that does not recur.

  None of these was tested by this chain.
- **The label may understate strength that a cooldown would show** (Confounds 3). C1 and C2 were both read uncooled, at
  the same high flat rate, so this cannot explain the gap between generation 1 and generation 2. It is a reason "does
  not repeat" may understate what a final cooldown would realise, not a candidate cause of the gap.
- Per the plan, C does not continue. A cooldown generation for C is not registered, and this result does not register
  it.

**Generation 2's facts (all checks passed; no HOLD):**
- **Parent.** `parent0` re-baked C1 bit-identical to `C_baked.pt`'s net, with the 4-group saved optimizer at C's rate,
  ratio 20 (`PG/run_C/parent0_check.json` [`ab1b0841`]). `G1_baked.pt` is `034db230…` and `G2_baked.pt` is
  `99697bf5…`.
- **Collect** (`PG/run_C/collect_check_G2.json` [`77da0293`]):
  - 27,955 games and 2,819,326 rows, at 5,414 games/h over 18,588 active seconds;
  - decisive share 50.4 %, mean 101.9 plies after book, 0 unresolved or capped games, no buffer-full flush;
  - settings equal collect_C's except the seed (2026120202), and the actor is C1.
- **Plan and training:**
  - U = 5,230 updates, snapshots at 2,615 and 5,230, presented rows 2,677,485, each once;
  - the memory smoke passed at a 16.96 GiB peak reserved;
  - the train settings equal arm C's generation 1 except the seed and snapshots (`PG/run_C/same_G2.json` [`62bbcdec`]).
- **Realised LR** (`PG/run_C/lrchk_G2.json` [`5075b669`]): all 11 checks pass. Base lrs are [1.4844000572310968e-04,
  7.4220002861554846e-06 × 3], and the end, half-way and saved-optimizer values equal the closed form.
- **Held-out losses** on 141,841 rows, before → after:
  - policy CE 0.8683 → 0.8702 (+0.0019, inside the 0.0100 divergence margin);
  - value NLL 0.7928 → 0.7447.
- **Recalibration** against C1 on this collect's hold-out (`PG/run_C/recal_bounds_G2.json` [`f3550c79`]): passed.
  - Half-way: T 0.7327, b −0.2193. Final: T 0.7311, b −0.1127.
  - R1 box (anchor `recal_C.json`): T [0.5272, 1.3772], b [−0.4312, +0.2156].
  - R2: |Δ ln T| 0.0022 and |Δ b| 0.1067, against the rate-scaled bound 0.2474.
  - Under the unscaled bound of 0.10 (the fast-volume file's, before #1571's review fix), |Δ b| 0.1067 **would have
    tripped `HOLD_RECAL_G2`**. Generation 2 would then not have been baked or played.

**Timeline and cost:**
- Launched 09:12:51 EST 11-30 (launcher `b05b0b76…`, the coordinator's release line `pg idle_mib=3450`).
- C1 vs SL: 09:16–10:12. collect_2: 10:12:45–15:32:14. smoke and train: 15:32–16:25. fits, gate and bake: 16:25–16:45.
- Reads: 16:45:06–19:39:19. `PG_DONE` at 19:39:19 with exit 0.
- That is 10 h 26 min of wall time, against the record's 10.6 GPU-h for "stops at G2".
- **The stop marker.** The coordinator touched `run_C/STAGE_STOP` at 16:48:11, after `resume.log` showed `run
  msmoke_2` at 16:45:06 (launch step 4). The chain then ended by its own rule at 19:39:19, before the marker could act
  (the next boundary would have been `collect_G3`). The marker file is still in `run_C/`. `PG/run_C/resume.log`
  [`a4225e02`] has the full sequence.

**Outputs pinned.** `PG/SHA256SUMS.outputs.C` [`ef410812`] lists 146 files under `run_C/`:
- every top-level file (the logs, the step `.exit` and `.started` files, the check JSONs, the reads, `verdict.json`, the
  marker, and both baked nets with their bake records);
- `arenas/` and `smoke/arenas/` (per-game logs, PGNs and results);
- `fits_G2/`;
- generation 2's train `manifest.json`, `metrics.json` and `presented.npz`, and the train dir's collect `manifest.json`;
- the pool collect's `manifest.json`, `stats.json`, `games.jsonl` and `starts.txt`.

It does not list the phase `model.pt` files, snapshots or shards. Nothing under `run_D/` is covered or was opened.

## Why

The owner (2026-11-29 evening):
- "you shouldnt expect it to catch up just with one generation. if we can gain 20 elo a gen that is already plenty. if
  we can do that 10x we gain 200 elo";
- "i think maybe soon you should try a 2nd generation of the one that gained +20 and see if you can repeat gains and if
  so just keep doibng it?";
- his hypothesis: "i think fine tuning too much on low LR with SL makes it hard to breakout and RL will lose some to get
  into its on policy training, but if we start from lower LR i think we can have a higher ceiling". That means starting
  before the SL learning-rate drop **and staying at the higher rate**.

**Two nets "gained +20".** The [pre-cooldown record](2026-11-27-rl-precooldown-start.md#stage-1-verdict-read-2026-11-28)
trained the mid-cooldown SL checkpoint M (step 475,738; −44.6 [−60.2, −28.9] vs the SL base at 64 sims) for one
generation on deep/fast phase B's banked `pool_C` rows, in two arms (`PC/stage1/banked/contrast_rateP_looks1.json`
[`7765cf99`], 64 sims, 3,200 games per arm):

| Arm | Rate it trained at (groups 1–3 / group 0) | vs M |
|---|---|---|
| **C** | M's own saved rate, flat: 7.4220002861554846e-06 / 1.4844e-4 | **+18.78 [+9.52, +28.05]** |
| **D** | the SL run's final rate (the floor), flat: 3e-06 / 6e-05 | **+23.34 [+14.02, +32.67]** |

The registered gate compared the two rates (C − D, −4.56 [−17.11, +7.99]) and failed, so the record stopped. That gate
asked which rate was better. It did not ask whether either gain **repeats**, which is what the owner's arithmetic
needs. Nothing in the bank tests it.

**The two arms test different things.**
- **D dropped its rate** from M's 7.422e-6 to the floor 3e-6. A drop in learning rate can buy strength once: the rest of
  the SL run (more SL rows plus the rest of the cooldown) took M to the SL base, about +45 at 64 sims. Every later D
  generation runs at the same floor as its parent, so if D's gain was that one-time drop, a second D generation gains
  much less.
- **C kept M's rate.** Its gain had no rate drop in it. The owner's hypothesis says this is the arm with the higher
  ceiling. A C chain stays at the pre-drop rate.

**The lineage has one precedent, and it is not encouraging.** From the SL base at the floor recipe, kC gained +5.08
[+0.48, +9.67] in one generation, and the next stock generation (phase B's C) lost −5.81 [−10.07, −1.55] to kC
([deep/fast record](2026-11-26-rl-deep-fast-root-allocation.md)). That chain started from a fully cooled net.

## Hypotheses and what would falsify them

| Chain | What it tests | Falsified at generation 2 if | Supported if |
|---|---|---|---|
| **C** | "pre-drop start **kept at the pre-drop rate**: does the gain repeat?" (the owner's hypothesis) | C2 vs C_baked has UB < +10 ("does not repeat") | two consecutive generations pass ("repeats") |
| **D** | "pre-drop start **dropped to the floor**: does the gain repeat, or was it the one-time drop?" | D2 vs D_baked has UB < +10 | two consecutive generations pass |

- **"C repeats, D does not"** fits the owner's hypothesis: the floor gain was the drop, and the high rate keeps learning.
- **Both repeat:** RL at either rate keeps learning from this start.
- **Neither repeats:** both first-generation gains were something other than RL games at that rate. The candidates
  are kC's off-policy teacher rows (see Confounds) or the drop for D.

Each chain is bounded at five new generations (k = 2 … 6) per the owner's follow-up.

**Planned order.** The coordinator sequences the launches; the launcher only continues its own arm.
1. C generation 2.
2. D generation 2.
3. Continue whichever passed. (Neither generation 2 passed; see the verdicts above. The chain record is closed.)

**A C chain held at a high flat rate may need a final cooldown generation to realise its gain** (the SL run's own
lesson: the cooldown was worth about +45 from M). Each C generation's reads measure the net as it stands at the high
rate. A cooldown generation at the end is **a later record, not part of this one**.

## Design

Both arms run the same launcher, `launch_pg.sh C|D`. They share the same rule, reads and guards, and each keeps fully
separate state: `run_C/` or `run_D/`, each with its own `inputs.txt`, pid, `exit`, `HOLD_*`, `STAGE_STOP` and seeds.
Only one arm runs at a time. The guard's lock is one per bank, so a launch of either arm refuses (9) while the other
holds it, and the GPU idle check refuses too.

### The parent, and why each chain starts from a re-bake of its generation 1

**G1 means the arm's generation-1 net** (`C_baked.pt` or `D_baked.pt`). Neither file can be the trainer's init as it
stands:
- each was baked from its arm's step-5,174 snapshot, which carries `model` and `arch` only (read without torch);
- every generation's flags include `--optimizer-hparams-source init-checkpoint`, and the pin's
  `resolve_optimizer_hparams` refuses an init without the trainer's 4-group Aurora optimizer
  (`chess_anti_engine/simple_rl/learn.py`, "optimizer param groups are not the Trainer's Aurora layout").

**The fix: `parent0`, a CPU re-bake per arm.** It bakes arm \<A\>'s train `model.pt` (which keeps the optimizer) with
the arm's own fit into `run_<A>/G1_baked.pt`. The fits are:
- C: `PC/stage1/banked/fits/recal_C.json` [`75a59061`], T 0.7261, b −0.2156;
- D: `PC/stage1/banked/fits/recal_D.json` [`0d360f18`], T 0.7131, b −0.2414.

It holds (`HOLD_PARENT`) unless:
- its net is **bit-identical** to `<A>_baked.pt` (`same_weights_pg.py`: same keys, dtype, shape, stride and bytes for
  every model tensor, and the same `arch`);
- its saved optimizer is the 4-group layout with group 2 at **the arm's rate** and group 0 / group 2 within 1e-6 of 20.

**Checked on the real files today (stdlib, no torch), for both arms:**
- each arm's step-5,174 snapshot and its train `model.pt` are bit-identical nets (494 keys);
- each `<A>_baked.pt` differs from its `model.pt` in exactly the two baked tensors (`value_wdl.net.2.weight` and
  `.bias`);
- as a control, `C_baked.pt` differs from `D_baked.pt` in 453 keys;
- the saved optimizers: arm C's `model.pt` holds 1.4844000571379864e-04 / 7.4220002861554846e-06, and arm D's holds
  5.999999999623644e-05 / 3e-06.

So a bake of `model.pt` with the arm's T and b must give the baked net; `parent0` checks this at run time.

**The init's other optimizer fields equal M's.** Both arms took their hyperparameters from M. Read from arm D's
`model.pt` and from M without torch: every non-lr field of the four groups is equal (Aurora knobs, betas, eps, weight
decay 1e-4, nesterov, polar settings), both carry 479 parameter names, and the clip mode resolves to `zclip` for both
(M stores no `grad_clip_mode` and has a `zclip` dict; arm D stores `zclip`). Arm C was built from the same M with the
same flags apart from the rate. Its non-lr optimizer fields and value mix equal arm D's: `lr_check_pg.py` run on D's
real train dir against C's passes both checks (below).

**Nothing in arm C's banked state blocks its chain.** Its pins, snapshot, bake, fit and saved optimizer are all
present and consistent. `lr_check_pg.py` passes on its real train dir (below).

### One generation k (k = 2 … 6), either arm

1. **Collect** (`collect_<k>`, GPU). Fresh self-play from generation k−1's baked net, with deep/fast phase A's
   `collect_C` flags: stock 64 sims, topk 16, full-prob 1.0, 27,955 games, `--max-plies 450`. Only the seed changes:
   2026120100 + k for D, 2026120200 + k for C. These are G3's collect settings. A relaunch resumes at game granularity
   without survivorship bias (#1444's journal and forced-prefix replay; evidence log I31).
2. **Collect check** (`ckcollect_<k>`). It holds unless all of these hold:
   - every setting value equals `collect_C`'s except the seed (values only; no run-dir path is a setting);
   - the actor is the parent (sha256);
   - 27,955 games, the stock rescaled target, no buffer-full flush;
   - unresolved or capped games ≤ 0.25 %;
   - rows ≤ 3.0M. That is about 5 % above the largest pool trained at this pin (G3's 2,846,291); the arms' pool had
     2,785,627.
3. **Plan** (`plan_<k>`). The pin's planner with `--precheck` on the collect gives U and the snapshots (U + 1)/2 and U,
   phase B's rule (both arms' generation 1 had 2,587 and 5,174).
4. **Smoke, train, take-effect checks, fits, gate, bake** (detailed below).
5. **Reads** (detailed below), then `decide_<k>`.

### The training recipe is the arm's own generation 1, at its own flat rate

Both arms' realised records share one recipe apart from the rate:
- C: `PC/stage1/banked/arm_C/gen_0001/train/metrics.json` [`5c0ed01e`], `manifest.json` [`0d0d7039`] (both archived);
- D: `PC/stage1/banked/arm_D/gen_0001/train/metrics.json` [`b58bcca9`], `manifest.json` [`a05cd1b4`] (both archived).

The shared recipe:
- `--lr R --lr-floor R --lr-schedule flat --matrix-lr-multiplier 20` (explicit), so base lrs [20R, R, R, R]:

  | Arm | R | Base lrs |
  |---|---|---|
  | C | 7.4220002861554846e-06 | [1.4844000572310968e-04, R, R, R] |
  | D | 3e-06 | [6e-05, R, R, R] |

- the pin's flat schedule is `CosineAnnealingWarmRestarts` with T_0 = 1e9. Over 5,174 updates group 0 moved by under
  1e-10 relative, and groups 1–3 stayed at R exactly;
- fresh Aurora moments (`--optimizer-state fresh --init-optimizer-state fresh`), hyperparameters from the init
  checkpoint;
- value: the ZQ blend, outcome 0.5 and stored search WDL 0.5;
- policy: the stock rescaled target (no `--no-target-q-rescale`), target temperature 1.0;
- each row once (presentations 1), mirror 0.5, batch 512, phase B's `TRAIN` flags.

Every generation of an arm runs exactly its arm's flags (`stage2_flags.sh`'s `TRAIN` and `ZQ`, then `--lr R
--lr-floor R --matrix-lr-multiplier 20`). **Only the generation index changes,** together with the rows that come with
it.

**Restart or continue?** For a flat schedule the two are the same thing. Each generation starts from fresh moments at
the same constant rate. This **is** the "restart from the same peak, each generation identical in rate" version, for
both arms. Neither chain drifts toward a lower rate, because nothing decays inside a generation.

**What each generation 1 consumed.**
- D's took the one step from M's saved rate down to the floor. That step cannot recur at the floor, which is what lets
  the D chain test "was it the drop".
- C's took no step: C trained at M's own rate, and so does every later C generation.

**U per generation** is the pin's own plan on that generation's collect: each row once, as in generation 1 (phase B's
5,174 on pool_C's 2,648,696 trainable rows). A 27,955-game collect gives about 5.2–5.4k.

### Take-effect and same-recipe checks

**`lrchk_<k>`: `PG/lr_check_pg.py`** [`e17343ca`]. This is the fast-volume bank's `lr_check_fv.py`, flat branch,
with three changes forced by the arms' recipe:
1. base lrs = [R × 20, R, R, R], from the explicit multiplier;
2. the reference run is **the arm's own generation-1 train dir**;
3. that reference's own recorded rate must be R (settings lr = floor = R, flat, multiplier 20, realised base lrs
   [20R, R, R, R]). So a chain given the other arm's rate holds even if its trainer obeyed that rate.

A miss writes `HOLD_LR_G<k>`. It also checks:
- the settings: flat, lr = floor = R, multiplier 20, both optimizer states fresh, hyperparameters from the init, and the
  init file is the parent (sha256);
- realised updates = the plan;
- the scheduler record: `CosineAnnealingWarmRestarts`, T_0 1e9, eta_min R;
- the realised lrs against the closed form at update U − 1, in three places: the summary, the half-way snapshot, and the
  saved optimizer in `model.pt` (relative 1e-12);
- non-lr optimizer fields and the realised value mix equal the reference's.

**The divergence kill rule** (`HOLD_DIVERGE_G<k>`) fires if a loss or held-out metric is non-finite, or if held-out
policy CE or value NLL ends more than 0.0100 above its start. That is the LR re-raise record's margin. Both
generation-1 runs moved policy CE from 1.0487 to 0.8868 (C) and 0.8882 (D), and value NLL from 0.7744 to 0.7129 (C) and
0.7120 (D).

**Verified on real trainer output (CPU, stdlib):**
- arm C's train dir passes every check at its own rate, with itself as the reference
  (`PG/prelaunch/lrchk_pg_on_C.json` [`ffa4fa1f`]);
- arm D's does the same (`PG/prelaunch/lrchk_pg_on_D.json` [`3ee33e4c`]);
- **the wrong-rate mutant on real files.** Arm D's real run, checked as the C chain would check it (C's reference, at
  D's rate 3e-06), fails exactly one check: the reference ran at a different rate
  (`PG/prelaunch/lrchk_pg_D_run_C_ref_mutant.json` [`a695e999`]). Every other check passes, including the non-lr
  optimizer fields and the value mix, so arms C and D share those fields;
- arm C's real run checked against D's reference at D's rate fails six checks: settings, base lrs, scheduler, end,
  saved optimizer and mid snapshot (`PG/prelaunch/lrchk_pg_on_C_mutant.json` [`13536ca1`]).

**`same_<k>`** (inline, `HOLD_TRAIN_CHECK`). The generation's train settings equal its arm's generation 1 in every key
except the seed and the snapshot plan. The hyperparameter record's source path and the init's saved group-0 / group-2
ratio are dropped, because the explicit multiplier overrides the ratio. It also checks:
- the arm read **this** collect (reference sha256), with identical collect settings;
- the actor, generation 0 and the init are all the parent;
- the stock target, the ZQ blend and the explicit multiplier;
- presented rows = the plan's trainable rows, each exactly once.

### Recalibration and its gate

- **The fit** (`fits_<k>`, lib23's `fits`): `fit_value_recal.py` with **reference = the parent**, on this generation's
  own collect hold-out (5 %). It fits both snapshots and the final model. This is the procedure every on-policy
  generation of the lineage used. Both generation-1 arms were fitted against M on pool_C's hold-out.
- **The gate** (`bounds_<k>`, `PG/recal_bounds_pg.py` [`36b3c155`], the fast-volume bank's `recal_bounds_fv.py` with R2 scaled
  by the arm's rate, below) is
  anchored on **the parent's own fit**: `recal_<A>.json` for k = 2, and `run_<A>/fits_G<k−1>/recal_final.json` after.
  - R1: every fit inside ln T ∈ [min(2a, −a), max(2a, −a)] and b ∈ [min(2c, −c), max(2c, −c)], where a = ln T and c = b
    of the anchor. For k = 2 that box is:

    | Arm | T | b |
    |---|---|---|
    | C | [0.5272, 1.3772] | [−0.4312, +0.2156] |
    | D | [0.5085, 1.4023] | [−0.4827, +0.2414] |

  - R2: final vs half-way within 0.10 × s in ln T and in b, with s = R / 3e-6 for the flat rate R. That is the LR and
    fast-volume records' rule of scaling the drift bound by the rate relative to W's 3e-6. The fast-volume file kept
    s = 1 for flat, because every flat run there is at 3e-6, so it would have held a C generation to D's bound.

    | Arm | s | R2 bound |
    |---|---|---|
    | C | 7.4220002861554846e-06 / 3e-6 = 2.474 | 0.2474 |
    | D | 1 | 0.10 |

    A false hold at `bounds_2` would waste about 6.5 GPU-h (the collect and the training).
  - A miss writes `HOLD_RECAL_G<k>` with all fits banked; the generation is not baked or played.
- **Bake** (`bake_G<k>`, lib23's `bake_arm`, the train `model.pt` with the final fit).

### Reads and the continue rule (identical for both arms)

Every read is at 64 sims, played seat-balanced by lib23's `run_v3_match.sh` on `eval.pgn` (16 opening plies, max
plies 600, `--on-max-plies draw`; a seat whose max-plies draws exceed 0.25 % holds). Each read is paired by opening,
with opening-clustered 95 % intervals (`PG/contrast_pg.py` [`caa81226`]: the gen-3 bank's `contrast_g3.py` with `--arm`
and this rule; the estimator helpers are the pinned `contrast_v2.py`, unchanged).

| Read | Games | Seeds |
|---|---:|---|
| **G\<k\> vs its parent** (decides) | 9,600: look 1 (1,600 per seat) + look 2 (3,200 per seat); one extension, look 3 (+3,200 per seat), to 16,000 | D: 2026120000 + 10k + 1 / 2 / 3; C: 2026120300 + 10k + 1 / 2 / 3 |
| **G\<k\> vs the SL base** (reported; the cumulative curve) | 4,800 (2,400 per seat) | 2026120001 for every generation of **both** arms, G1 included, so the two curves use the same openings |

**Per-generation rule** (THR = +10; E is G\<k\>'s seat-balanced excess over its parent):
- at 9,600 games:
  - E ≥ +10 and LB > 0: **passes**;
  - UB < +10: **does not repeat**, and the chain stops;
  - otherwise: extend once, to 16,000 games;
- at 16,000 games:
  - passes as above;
  - UB < +10: does not repeat;
  - otherwise: **ambiguous; quote the interval**, and the chain stops.

**The chain continues** to generation k + 1 only if generation k passes and k < 6. It stops at the first generation that
does not pass, or after generation 6 (the cap: five new generations per arm).

**The verdict, per arm** (`PG/rule_pg.py` [`19479715`] `final`):
- the per-generation table: E vs the parent with its interval, games and label, and E vs the SL base with its interval;
- the cumulative gain vs the SL base at the last completed generation;
- the label:
  - **"repeats"** needs at least two consecutive passing generations. The chain stops at the first non-pass, so this
    means generations 2 and 3 both passed;
  - one pass gives "repeated once, not twice";
  - none gives generation 2's own label ("does not repeat" or "ambiguous").

The generation-1 reads (3,200 games each) are the reason for the chains; they are not counted as passes.

**Operating characteristics** (`PG/oc_pg.py` [`ad563969`], `PG/prelaunch/oc_pg.txt` [`7c46061b`]). They are computed,
not simulated, from G_D's own banked standard error (4.757 Elo at 3,200 games; G_C's is 4.73), scaled by √(games). That
gives SE 2.75 at 9,600 games, 2.13 at 16,000 and 3.88 for the 4,800-game SL read. G3's real 9,600-game read had SE
2.63, so the model is slightly conservative. LB > 0 never binds, since at 9,600 games it needs only E > 5.4.

| True gain per generation | P(pass, continue) | P(does not repeat) | P(ambiguous) | P(extension played) |
|---:|---:|---:|---:|---:|
| 0 | 0.00014 | 0.9974 | 0.0025 | 0.046 |
| +5 | 0.038 | 0.685 | 0.278 | 0.52 |
| +8 | 0.283 | 0.190 | 0.527 | 0.66 |
| +10 | 0.609 | 0.040 | 0.351 | 0.48 |
| +12 | 0.876 | 0.005 | 0.119 | 0.23 |
| +15 | 0.994 | 0.0001 | 0.006 | 0.03 |
| **+20** | **0.999999** | 0 | 0 | 0.0001 |

- **On noise alone** (true 0 every generation), per chain:
  - P(generation 3 is played) = 1.4e-4;
  - P(a false "repeats") = 1.9e-8;
  - P(all five generations played) = 3.5e-16.
- **Across both chains** the false-"repeats" rate is at most 3.8e-8.
- **True +20 every generation:** "repeats" and all five generations, each with probability ≈ 1.
- **True +10 every generation:** P("repeats") = 0.37, and all five played 0.14.

**Why 9,600 and not 4,800.** At 4,800 games (SE 3.88), P(pass | 0) would be 0.005 and P(pass | +15) 0.90. At 9,600 they
are 1.4e-4 and 0.994. That costs 1 GPU-h more per generation, about 10 % of a generation. The extension adds 1.3 GPU-h
and only plays in the band where it is needed.

**Not played:** no 1-, 16- or 256-sim reads, no read against M, and no head-to-head between the arms (the owner's "no
other reads"). The arms are compared only through their curves vs the SL base, which use the same openings.

## Guards (both arms)

- **Authorisation:** the bank's `PG_GO_C` / `PG_GO_D`, one file per arm (90); the `pg` release line in the bank's
  `GPU_RELEASED_BY_OPERATOR`; `launch_pg.sh` refuses without the argument `C` or `D` (91).
- **The guard** (`PG/gpu_guard_pg.sh` [`b9e323bc`]): `gpu_guard_fv.sh` with stage `pg` and this bank. Before the
  launcher starts it checks GPU memory against the operator's idle baseline, utilisation and the process scan.
  - **The idle rule is the desktop-in-use rule** the LR bank adopted after its run stopped at 22:33 EST on 4.2 GB of
    ordinary desktop GPU memory (browser, chat, launchers; no game):
    - `idle_mib` ≤ 6144 (was 4096);
    - memory within [idle − 512, idle + 1536] MiB (was idle ± 512);
    - utilisation < 20 % over the same 5 samples (was < 10 %).

    The baseline is the operator's release line, and a re-guard never re-measures it. The fast-volume guard takes the
    same rule in this PR (its revision 2).
  - **Margin left.** The worst case the rule admits is 7,680 MiB of desktop memory (idle 6,144 + 1,536) on the card's
    32,607 MiB (nvidia-smi total). Against the measured peaks at this pin:
    - training: about 7.1 GiB left (17,364 MiB peak reserved in both arms' generation-1 smokes and G3's, plus about
      495 MiB of CUDA context: 32,607 − 7,680 − 17,364 − 495 = 7,068 MiB);
    - collect: about 16.5 GiB left (3 × 2,684 MiB measured per process at 3 × 128 and 64 sims = 8,052 MiB). The
      collect's own check (G3's `gpu_memory_check`: need 8.65 GiB) still passes.

    At a 4.3 GB baseline both margins are about 3.2 GiB larger. Arena memory at 64 sims is not measured here. The guard
    checks only between steps, so desktop memory that grows **during** a step is not caught. An OOM ends that step, and
    the relaunch resumes at the failed step.
  - It takes **one lock for the whole bank**, so one arm at a time (9).
  - It also takes the read-only locks of the deep/fast, value follow-up, no-rescale, pre-cooldown, gen-3, wide-window
    and LR re-raise banks, plus the fast-volume bank's when that file exists (that bank has never launched; this guard
    never creates a file in another bank).
  - It re-guards before every collect, smoke, train, fits, bake and seat.
- **Pins** (92 / 93): `SHA256SUMS` and every file it lists, the guard, `SHA256SUMS.step23` and its files,
  `stage2_flags.sh`, collect_C's manifest, `sl_base.pt`, the arm's `<A>_baked.pt`, arm \<A\>'s `model.pt` /
  `manifest.json` / `metrics.json`, `recal_<A>.json`, and `fit_value_recal.py` at the pin. The pin worktree must be at
  the pin and clean (97 / 96).
- **CUDA, test variables and recorded inputs:** `CUDA_VISIBLE_DEVICES` empty refuses (94); `VF_PY` and
  `VF_TEST_MEMINFO` outside the harness refuse (82); `run_<A>/inputs.txt` (which records the arm and its rate) is written
  once and any change refuses (84).
- **Stops**, each per arm: `HOLD_*`, `STOP` or a drained collect's `STOP` in that arm's run dir refuses (81). A HOLD in
  one arm does not block the other.
  - **`run_<A>/STAGE_STOP`** stops that arm cleanly at the next stage boundary (exit 80). There are three boundaries per
    generation (collect, train, read), plus one before the parent and one before G1's read.
  - **A relaunch never restarts a finished step or generation**: a step whose exit reads 0 is skipped, and a DONE seat
    is never replayed.
- **Host and disk:** the host RAM floor is 86 GiB before every smoke and train (89); at least 40 GiB must be free before
  every collect (88).
- **HOLDs** (81 on the next launch of that arm; the owner decides): `HOLD_PARENT`, `HOLD_COLLECT_G<k>`, `HOLD_PLAN`,
  `HOLD_MEM`, `HOLD_LR_G<k>`, `HOLD_DIVERGE_G<k>`, `HOLD_TRAIN_CHECK`, `HOLD_RECAL_G<k>`, `HOLD_MAXPLIES`, stale or
  partial seats (86 / 87).

## Confounds (named)

1. **Off-policy generation 1 vs on-policy chains.** Both arms' generation 1 trained on kC's banked rows: kC is a
   stronger actor (+8.52 vs the SL base, while the arms sit at roughly −21 and −26 by addition). Generations 2 and later
   train on their own games. So "does not repeat" has two readings, the one-time effect (the drop, for D) and "own games
   teach less than kC's games", and these chains cannot separate them. A repeat would show that on-policy games from
   this line teach at least as well.
2. **Selection.** The chains exist because both generation-1 reads were high, so their true gains may be lower. Each
   generation's read is fresh and does not share that selection. The pass bar is +10, not +20, partly for this reason.
3. **A high flat rate measures an uncooled net.** C generations are read at M's rate. A C chain that "does not repeat"
   may still hold strength a cooldown would realise; that test is a later record.
4. **Recalibration reference and rows.** Generation 1 was fitted against M on pool_C's hold-out; generations 2 and later
   against their parent on their own collect's hold-out.
5. **Seeds.** There is one training seed and one collect seed per generation, and one match seed per look. The
   extension's α inflation is included in the operating characteristics above.
6. **The SL reads share openings** across generations and arms, by design. The cumulative curves' points are therefore
   correlated. A difference between two SL reads is not a substitute for a vs-parent read.
7. **The arms run at different times**, at the same pin and with the same settings. The order (C first) is the
   coordinator's.
8. **The search config is frozen** (collect and arena), so no regret or PID mechanism is involved.

## Recovery and stop

All paths below are absolute, with `B=$HOME/chess-artifacts/operations/rl-precooldown-gen2` set first (see Launch).
- **Stop:** `kill -TERM $(cat $B/run_<A>/pg.pid)` stops now. `touch $B/run_<A>/STAGE_STOP` stops at the next stage
  boundary (see launch step 4 for when). Every HOLD stops, and the owner decides.
- **Reading a partial chain:** after any stop, `python3 $B/rule_pg.py final $B/run_<A>/verdict.json $B/run_<A>` reads
  the completed generations. It adds "stopped by a HOLD after generation L" when a HOLD file is present.
- **Nothing is deployed.** The launcher writes only under this bank. It reads every other bank read-only and never
  touches the live checkout or its GPU lock.
- **A relaunch** resumes at the failed step. A collect resumes at game granularity, and finished generations are never
  re-run.

## Budget and timeline (per arm; both arms cost the same)

Measured bases, from G3's markers at the same pin:
- stock-64 collect of 27,955 games: 5 h 23 min (18,786 active seconds, 5,357 games/h);
- smoke 6.7 min, train 35.8 min (2.85M rows, 5,286 updates), three fits 16.7 min, bake 2.9 min;
- matches 4,718 and 4,855 games/h at 64 sims; the 4,800-game SL read took 57.5 min.

| Item | GPU-h | Cap |
|---|---:|---:|
| `parent0` (CPU bake) and G1 vs SL (4,800) | 1.05 | 1.1 |
| **One generation:** collect | 5.4 | 6.0 |
| smoke, train, fits, bake (CPU checks ≈ 0.05 with the GPU idle) | 1.05 | 1.2 |
| vs parent, 9,600 | 2.0 | 2.1 |
| vs SL, 4,800 | 1.0 | 1.05 |
| **One generation, total** | **9.5** | **10.4** |
| Extension (+6,400), only in the band | +1.3 | +1.4 |

| Branch, per arm | GPU-h | Worst case with extensions |
|---|---:|---:|
| **Stops at G2** ("does not repeat") | **10.6** | 11.9 |
| Stops at G3 (repeated once) | 20.1 | 22.7 |
| **Cap: five generations pass** | **48.6** | 55.3 |

| Planned sequence | GPU-h |
|---|---:|
| C generation 2, then D generation 2 (both stop) | 21.2 (23.8 with extensions) |
| One arm continues to the cap, the other stops at G2 | 59.2 |
| Both arms to the cap | 97.2 (110.6 worst case) |

**Disk.** About 9.2 GB per generation (the collect about 7.4 GB and the arm dir about 1.8 GB, from G3): about 46 GB
per arm at the cap. 93 GB is free on the shared disk today, so **both arms cannot reach the cap without freeing space**.
The 40 GiB floor before each collect fails closed (88), and the owner decides.

**Timeline from launch L** of C (after the LR re-raise run ends, about 08:30 EST 11-30, and the operator releases the
GPU):

| Time | Event |
|---|---|
| L + 1 h | C's G1 vs SL read |
| **L + 10.6 h** | **C's generation 2 decided: does the pre-drop rate repeat?** |
| L + 21.2 h | D's generation 2 decided, if D is launched right after C's G2 |
| then about 9.5 h per generation | whichever arm passed continues |

## Bank and launcher

`~/chess-artifacts/operations/rl-precooldown-gen2/`, launcher `launch_pg.sh`, sha256 `b05b0b763f008174fdc916f7aa5ef1056d729c89f1f18251771ccc8bd3904bb0`:

| File | sha256 | Role |
|---|---|---|
| `PG/launch_pg.sh` | `b05b0b76` | the launcher, `launch_pg.sh C\|D` (adapted from `launch_g3.sh` and `launch_fv.sh`: collect, train, recal, reads; a generation loop) |
| `PG/SHA256SUMS` | `2d1f0e55` | lists the nine files below; pinned in the launcher |
| `PG/same_weights_pg.py` | `330bd0ad` | bit-identity of two checkpoints' nets, without torch (`parent0`) |
| `PG/lr_check_pg.py` | `e17343ca` | the take-effect check (flat, explicit multiplier, reference = the arm's generation 1 at its rate) and the divergence rule |
| `PG/recal_bounds_pg.py` | `36b3c155` | the recal gate anchored on the parent's fit; `recal_bounds_fv.py` [`8ce97864`] with R2 scaled by R / 3e-6 for flat (the fast-volume bank's copy is unchanged; the old copy stays in this bank, unlisted and unused) |
| `PG/contrast_pg.py` | `caa81226` | `contrast_g3.py` with `--arm` and the chain's rule |
| `PG/rule_pg.py` | `19479715` | the continue decision and the verdict |
| `PG/oc_pg.py` | `ad563969` | the operating characteristics |
| `PG/saved_lr.py` | `87995aef` | an unchanged copy |
| `PG/gpu_guard_pg.sh` | `b9e323bc` | `gpu_guard_fv.sh` with stage `pg`, this bank (one lock for both arms), the fast-volume lock read only, and the desktop-in-use idle rule |
| `PG/gpu_scan.sh` | `d1aee351` | an unchanged copy |

**Pinned read-only inputs:**

| Input | Arm C | Arm D |
|---|---|---|
| `<A>_baked.pt` | `70cbbec6…` | `8a6e578a…` |
| train `model.pt` | `096dfe5b…` | `dbaa852a…` |
| train `manifest.json` | `0d0d7039…` | `a05cd1b4…` |
| train `metrics.json` | `5c0ed01e…` | `b58bcca9…` |
| `recal_<A>.json` | `75a59061…` | `0d360f18…` |

Shared by both arms: `sl_base.pt` `a39f900c…`, `SHA256SUMS.step23` `9f7cc7b2…`, `stage2_flags.sh` `043b4810…`,
collect_C's manifest `6b602719…`, and `fit_value_recal.py` `37e27420…` at the pin.

**Checked against the real banks:** a scratch copy of this bank, with `PG_GO_<A>` and no release file, passes every
real pin **for each arm**, then stops at the guard (exit 8, no release line), with nothing run
(`PG/prelaunch/real_pin_probe.txt` [`72b25caf`]).

**Launch** (after the LR re-raise run has ended; one arm at a time, in the order above). Every path is absolute, with
no `cd`. A `cd … && … &` list runs as one background job, so its `cd` stays in a subshell and later relative paths
would point elsewhere. Set the bank once, on its own line:

```bash
B=$HOME/chess-artifacts/operations/rl-precooldown-gen2
```

1. `echo go > $B/PG_GO_C` (or `$B/PG_GO_D` for arm D).
2. Write `pg idle_mib=<I> <ISO time>` in `$B/GPU_RELEASED_BY_OPERATOR`. Replace any older `pg` line rather than
   appending, because the first matching line decides.
   - **I is a chosen baseline, not a measured one** (the LR amendment's lesson). The band is [I − 512, I + 1536], so I
     must cover both the quiet and the busy desktop readings: I − 512 at or below the quietest reading, and I + 1,536 at
     or above the busiest.
   - Example: tonight's readings were 3,070–3,288 MiB quiet and up to 4,840 busy. Those need 3,304 ≤ I ≤ 3,582, and
     `pg idle_mib=3450` gives the band [2,938, 4,986].
   - A line measured on a busy desktop (about 4,300) would refuse a quiet one, since 3,070 < 4,300 − 512.
   - With I = 3,450 the most desktop memory the guard admits is 4,986 MiB. That leaves about 9.5 GiB against the
     training peak (32,607 − 4,986 − 17,364 − 495) and about 19 GiB against the collect peak.
3. Launch arm C (for D, replace `C` with `D` throughout):

   ```bash
   mkdir -p $B/run_C
   setsid nohup $B/launch_pg.sh C > $B/run_C/pg.log 2>&1 &
   ```
4. **To stop C after its generation 2 and run D's.** If C2 does not pass, the chain ends by itself (`PG_DONE`) and no
   marker is needed. Otherwise, `touch $B/run_C/STAGE_STOP` only **after `$B/run_C/resume.log` shows
   `run msmoke_2`** (`grep -q 'run msmoke_2' $B/run_C/resume.log`).
   - `msmoke_2` is the first step after generation 2's last stage boundary (`read_G2`). From then on, the next boundary
     is `collect_G3`, so C2 finishes its reads and decision and the launcher exits 80 before G3's collect.
   - The marker fires at the **next** boundary. Touched earlier, during C2's collect or training, it stops C at
     `train_G2` or `read_G2`, in the middle of generation 2. That loses nothing: moving the marker aside and relaunching
     resumes at the stopped stage and skips every finished step. But C2 is not yet decided.
   - Then launch `D` the same way (steps 1 and 3 with `D`). The same rule applies to stopping D after its generation k:
     wait for `run msmoke_<k>` in `$B/run_D/resume.log`, then `touch $B/run_D/STAGE_STOP`.

### Harness (fake HOME, no torch, no GPU)

`PG/test/harness_pg.sh` [`54680adc`] with `PG/test/fake_pg.py` [`383f65bd`]: **PASS=42 WRONG=0**, run on the final
launcher (`PG/test/harness_pg.out` [`250efde8`]).

**The guard's idle rule** is tested separately on the real guard file: `PG/test/harness_guard_idle.sh` [`211009e5`]
copies the guard into a scratch dir with a fake `nvidia-smi` and a stub process scan. The one stated difference is the
re-stamped scan pin. It gives **PASS=10 WRONG=0** (`PG/test/harness_guard_idle.out` [`bbb7ad90`]):
- the four registered cases at a 4.3 GB (4,400 MiB) baseline:
  - 4.6 GB (4,710 MiB) at 8 % is accepted;
  - 14.8 GB (15,155 MiB) is refused, outside [3,888, 5,936];
  - 25 % utilisation is refused;
  - `idle_mib` 7000 is refused by the cap;
- the edges: idle + 1,536 at 19 % and idle − 512 are accepted; idle + 1,537, idle − 513 and 20 % are refused;
  `idle_mib` 6144 is accepted.

Run on the pre-revision guard (`e17b8bd9`), the same harness gives PASS=3 WRONG=7: every case with a baseline above
4096 is refused by the old cap (`PG/test/harness_guard_idle_on_old_guard.out` [`95c1ddac`]).
- **What runs for real:** every stdlib tool of this bank, `contrast_v2.py`, `seat_state_v.py`, and every inline check
  (`parent0`, `ckcollect`, `same`, the smoke check).
- **What the fakes stand in for:** the collect, trainer, planner, smoke, fits, bake and arena. They are built on the
  gen-3 harness's fakes. The fake trainer uses **the arm's real generation-1 train manifest and metrics as templates**.
  It models the pin's flat schedule with the position rule and the explicit multiplier.
- **Stated differences in the copy:** a stub guard (holding the same one bank lock); re-stamped `SUMS_SHA` /
  `GUARD_SHA`; and each arm's baked and `model.pt` pins re-stamped to fake generation-1 files (plain-python zips; the
  real files' bit-identity was checked above).

Covered, **ARM=D**:
- **refusals:** 91 (no arm; an unknown arm), 90, 94, 93 (a tampered tool), 92 (a `D_baked.pt` that is not the pinned
  file), and 81 (a HOLD; a drained collect's `STOP`);
- **`STAGE_STOP`:** before launch, exit 80 with nothing baked;
- **`HOLD_PARENT`:** a re-bake that is not D_baked's net;
- **the clean `parent0`:** bit-identical, with saved lrs at ratio 20;
- **G1 vs SL:** read first, on seed 2026120001 at 2,400 per seat;
- **resume:** an interrupted G2 collect resumes with the identical command, and `parent0` and the G1 read are not rerun;
- **`ckcollect`:** the actor is G1_baked, with collect_C's settings except the seed;
- **the take-effect mutant:** a trainer that records 3e-6 but runs C's 7.422e-6 gives `HOLD_LR_G2`;
- **rows bound:** a 3.1M-row collect gives `HOLD_COLLECT_G2`;
- **divergence:** `HOLD_DIVERGE_G2`;
- **"does not repeat" at G2:** the chain stops; checked the recipe, `same`, and the recal box anchored on D's fit;
- **the extension:** look 2 says extend, look 3 is played, 16,000 games read ambiguous, and the chain stops;
- **parent-anchored recal:** G3's b −0.60 holds on G2's box;
- **the full chain** (every generation +27.8 nominal over its parent):
  - a `STAGE_STOP` arriving during G2's last seat lets G2 finish, then exits 80 before G3's collect;
  - the relaunch does not restart G2, then runs G3 … G6 and stops at the cap;
  - verdict "repeats" with 5 passes, cumulative = G6 vs SL;
  - each generation's actor, init, recal reference and opponent is the previous baked net;
  - the fits use the parent on that generation's own collect, and each gate is anchored on the parent's fit;
  - read seeds and sizes as registered, every seat drawn at max plies, 64 sims only;
- **relaunch after `PG_DONE`:** it does nothing.

Covered, **ARM=C** (once):
- `PG_GO_C` is required even when `PG_GO_D` exists (90);
- **one arm at a time:** C refuses (9) while another launch holds the bank lock, even with a HOLD present only in
  `run_D/`;
- **the wrong-rate mutant:** C's launcher given D's rate (3e-06) holds at `parent0` (`HOLD_PARENT`: C's saved group-2 lr
  is 7.422e-6), with nothing collected. The real-file check above shows `lr_check_pg.py` would hold it too;
- **the clean pass:**
  - G2 passes, G3 does not repeat, verdict "repeated once, not twice";
  - `run_D/` is untouched;
  - `parent0` is C_baked's net at C's saved rate;
  - G2 trains flat at 7.4220002861554846e-06 × [20, 1, 1, 1] against arm C's own generation 1;
  - `same` and the smoke pass;
  - the recal is anchored on `recal_C.json`, then on `fits_G2`;
  - C's own seeds are used, and the vs-SL read keeps the shared 2026120001.

Covered, **R2 scaled by the arm's rate** (the real `recal_bounds_pg.py` on synthetic fits, anchored on the arms' real
fits):
- a C fit drifting 0.2 in b passes (bound 0.2474);
- a C fit drifting 0.3 holds (`HOLD` written);
- a D fit drifting 0.2 holds (bound 0.10);
- the ARM=C clean pass's G2 gate used 0.2474, and ARM=D's used 0.10.

### Not verified without the GPU (stated plainly)

- **The pin's trainer accepting each re-baked G1 as init** with `--optimizer-hparams-source init-checkpoint`. The
  optimizer fields were read equal to M's, but `resolve_optimizer_hparams` and `check_built_split` import torch. The
  smoke (`smoke_G2`) runs them first, so a refusal holds within minutes.
- **The re-bake's bit-identity** is checked at run time (`HOLD_PARENT`). It was shown only by reading: snapshot equals
  `model.pt`, and the bake is deterministic.
- **The real trainer's settings equalling the arm's generation 1** (`same_<k>`). The fakes use those settings as
  templates, so the harness cannot show that a real fresh run's settings dict matches key for key. A mismatch holds
  (`HOLD_TRAIN_CHECK`) and costs the training step.
- **A fresh collect from either generation-1 net:** throughput, rows, decisive share and unresolved games. These are
  projected from G3's collect; a breach holds.
- **GPU memory** (the smoke measures it) and host RAM at about 2.8M rows (under the 86 GiB floor, as for generation 1
  and G3). C's higher rate does not change memory.
- **Whether each generation passes its recal gate.** A C generation at the high rate may drift its fit further than D's.
  A hold stops that chain, and the owner decides.

## Also in this PR: the fast-volume record's revision 1

The non-author review of #1570 ([comment](https://github.com/jjoshua2/DeepFin/pull/1570#issuecomment-7265953909))
approved it with four notes; three of them were owed. They are folded into
[the fast-volume record](2026-11-29-rl-fast-volume-proof.md) as revision 1:
- **Note 1:** the LR rule now also needs E > 0. `FV/lr_arm_fv.py` [`d8f1d08a`] changed, so `FV/SHA256SUMS` became
  `44354787` and the launcher `f2d534c9…` (was `8fd772a6…`; only its `SUMS_SHA` line changed).
  - Its harness gains the case, at **PASS=35 WRONG=0**.
  - The mutant was run: the registration's rule refuses `arm=floor` on that input, so the check fails.
  - A scratch copy of the revised fast-volume launcher still passes every real pin and stops at 91, because the LR run
    is unfinished.
- **Note 2:** the A3 branch spends about 21 GPU-h when SUCCESS is impossible, and the record says why it still runs
  (it measures stacking).
- **Note 4:** the shared-seed near-miss figure, about 0.6 %.
- **The start point:** one sentence states that the fast-volume start point (the SL base with the LR arm, or the
  pre-cooldown line) will be fixed by an amendment after these chains and the LR verdict are read.

## Also in this PR: the fast-volume record's revision 2 (the idle rule)

The fast-volume guard takes the same desktop-in-use idle rule as this bank's guard (above): cap 6144, band
[idle − 512, idle + 1536], utilisation < 20 %. See [the fast-volume record](2026-11-29-rl-fast-volume-proof.md),
revision 2.
- `FV/gpu_guard_fv.sh` [`417ff6c1`] (was `8326d22a`) and `FV/SHA256SUMS` [`01c0e8a8`].
- `FV/launch_fv.sh` [`313a9bdf`] is `313a9bdf2a83491a783516769c47404c09ea3e571bf8780f1956dea2cf24e300`. Only its
  `SUMS_SHA` and `GUARD_SHA` lines changed.
- Its launcher harness, rerun on the revised files: **PASS=35 WRONG=0** (`FV/test/harness_fv.out` [`263eae23`]).
- The guard harness on the real fv guard: **PASS=10 WRONG=0** (`FV/test/harness_guard_idle.sh` [`211009e5`],
  `FV/test/harness_guard_idle.out` [`299c8c75`]).
- A scratch copy of the revised fast-volume launcher passes every real pin, guard included, and stops at 91 (no
  `LR_ARM`, because the LR run is unfinished).
- The LR re-raise bank's own amendment is a separate change by another author and is not in this PR.

## Archived files (note of 2026-12-23)

What is marked "archived" above is no longer in its bank. It is unchanged on the external drive, in the tar named here.
`2026-11-29-rl-precooldown-gen2.stamp-archive.txt` beside this record has the member, full sha256 and time of the
files that `scripts/verify_evidence_stamps.py` looks up.

| Tar on the external drive | Tar sha256 | Member name |
|---|---|---|
| `DeepFin-Archive-20261201/chess-artifacts__operations__rl-precooldown-start__stage1__banked__arm_C.tar` | `8e124b4f` | the path from `arm_C/` on |
| `DeepFin-Archive-20261201/chess-artifacts__operations__rl-precooldown-start__stage1__banked__arm_D.tar` | `0f3c76c9` | the path from `arm_D/` on |
