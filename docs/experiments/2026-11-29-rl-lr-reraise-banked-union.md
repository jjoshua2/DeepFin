# RL: learning-rate re-raise on the banked union, W's rows and order with a cosine from 3× / 10× the floor (read 11-30: L3 +5.74 [+0.82, +10.66] success, L10 −8.97 [−14.26, −3.69] damage, final at 9,600 games)

Bank: `~/chess-artifacts/operations/rl-lr-reraise/` (new). Read only: the wide-window bank (its four sealed chunks, W's
plans, phase train dirs and references, `W_baked.pt`), the gen-3 bank's `pool_G3` (fit rows) and `G3_baked.pt`, the
pre-cooldown bank's `ref_banked_pc.py`, the value follow-up's `common23/`, phase B's `stage2_flags.sh` and arm_C
metrics, `sl_base.pt`. Pin `d08b03adb`. Nothing is collected and no row is rebuilt.


## Verdict (read 2026-11-30)

**By the registered rule** (deciding read per arm vs `W_baked.pt` at 64 sims, 9,600 games, looks 1 + 2; both final at
look 2, no extension):
- **L3 (peak 9e-6 / 1.8e-4): +5.74 [+0.82, +10.66] → "L3 better than W" (success).**
- **L10 (peak 3e-5 / 6e-4): −8.97 [−14.26, −3.69] → "L10 worse than W" (damage).**
- Both recal gates passed; best arm = L3.
- Sources: `~/chess-artifacts/operations/rl-lr-reraise/run/verdict.json` [`c8ed2a47`], `~/chess-artifacts/operations/rl-lr-reraise/run/contrast64_L3_looks2.json` [`6a719b6c`],
  `~/chess-artifacts/operations/rl-lr-reraise/run/contrast64_L10_looks2.json` [`d35bc56e`].

**Limits, in plain words.**
- L3's lower bound is +0.8, at the first look that could decide. With two arms the registered chance that at least one
  falsely reads "better" is about 7.6 %.
- The indirect comparison does not show the same margin. W vs the SL base read +8.47 [+1.22, +15.72] and L3 vs the SL
  base reads +9.12 [+1.74, +16.50]. Those are different games and seeds, so this is not a contradiction, but it is not
  corroboration either.
- 16 sims shows nothing for either arm.
- **Reading:** for a 3× re-raise on the finished base the interval runs from about neutral (+0.8) to +10.7, point
  +5.7, one seed, with the registered ~7.6 % two-arm false-positive rate. 10× hurts at 64 sims. Neither is a route to
  +15 per generation on its own.
- This does not establish an optimal RL rate: two points and a control, on off-policy banked rows, one seed.
- The owner's standing point: a flat or small result here does not test the pre-cooldown start hypothesis; that is
  what the [pre-cooldown generations 2–6 record](2026-11-29-rl-precooldown-gen2.md) measures.

**All reads** (seat-balanced, paired by opening key; 0 max-plies draws in every seat; W/D/L from the arm's side):

| Read | Sims | Games (keys) | Seeds | E (Elo) [95 %] | W / D / L | Role | Source |
|---|---:|---|---|---|---|---|---|
| L3 vs W | 64 | 9,600 (2,057) | 2026113001 + 2026113002 | **+5.74 [+0.82, +10.66]** | 2,687 / 4,388 / 2,525 | decide: success | `contrast64_L3_looks2.json` |
| L10 vs W | 64 | 9,600 (2,057) | 2026113001 + 2026113002 | **−8.97 [−14.26, −3.69]** | 2,597 / 4,174 / 2,829 | decide: damage | `contrast64_L10_looks2.json` |
| L3 vs SL base | 64 | 4,800 (1,200) | 2026113001 | +9.12 [+1.74, +16.50] | 1,450 / 2,026 / 1,324 | reported | `~/chess-artifacts/operations/rl-lr-reraise/run/contrast_best_SL64.json` [`fe5c7b4b`] |
| L3 vs G3 | 64 | 4,800 (1,200) | 2026113001 | +3.98 [−3.28, +11.25] | 1,371 / 2,113 / 1,316 | reported | `~/chess-artifacts/operations/rl-lr-reraise/run/contrast_best_G364.json` [`39084d6e`] |
| L3 vs W | 16 | 3,200 (800) | 2026113001 | +1.85 [−7.24, +10.93] | 1,081 / 1,055 / 1,064 | reported | `~/chess-artifacts/operations/rl-lr-reraise/run/contrast16_L3.json` [`6b067e32`] |
| L10 vs W | 16 | 3,200 (800) | 2026113001 | −0.54 [−10.68, +9.60] | 1,081 / 1,033 / 1,086 | reported | `~/chess-artifacts/operations/rl-lr-reraise/run/contrast16_L10.json` [`e45c5060`] |
| L3 vs W | 1 | 3,200 (800) | 2026113001 | +19.11 [+7.47, +30.75] | 1,554 / 268 / 1,378 | reported | `~/chess-artifacts/operations/rl-lr-reraise/run/contrast1_L3.json` [`3564363c`] |
| L10 vs W | 1 | 3,200 (800) | 2026113001 | +21.28 [+8.49, +34.07] | 1,556 / 284 / 1,360 | reported | `~/chess-artifacts/operations/rl-lr-reraise/run/contrast1_L10.json` [`56079514`] |

- **1 sim** is the value-veto instrument, not a strength read. Both arms read about +20 vs W there, while L10 is −9 at
  64 sims; no causal claim is made from it.

**Fast-volume consequence.**
- By the [fast-volume record's](2026-11-29-rl-fast-volume-proof.md) registered rule, an arm qualifies iff its recal gate
  passed, its final upper bound vs W is ≥ 0 and E > 0; the higher E wins. L3 qualifies (E +5.74, UB +10.66). L10 does
  not (E −8.97, UB −3.69). **So the rule picks L3 (peak 9e-6 / 1.8e-4).**
- The fast-volume proof's start point is still to be fixed by its own amendment, after the pre-cooldown chain results.
- Nothing was launched, and no `LR_ARM` file was written.

**Recipe checks:**
- **LR take-effect:** all 8 phases' `lrchk` passed; so did `same`, the train checks and the reference checks (32 of 32
  ok). Realised end rates, groups 1–3: L3 8.1102e-6 → 5.8990e-6 → 3.8566e-6 → 3.0000e-6; L10 2.5996e-5 → 1.6045e-5 →
  6.8546e-6 → 3.0000e-6, as planned.
- **Held-out policy CE / value NLL per phase (before → after):**

  | Phase | W | L3 | L10 |
  |---|---|---|---|
  | 1 | 0.9781 → 0.8876 / 0.7967 → 0.7217 | 0.9781 → 0.8951 / 0.7967 → 0.7268 | 0.9781 → 0.9271 / 0.7967 → 0.7542 |
  | 4 | 0.8851 → 0.8842 / 0.6809 → 0.6787 | 0.8877 → 0.8855 / 0.6837 → 0.6801 | 0.9035 → 0.8961 / 0.7059 → 0.6851 |

  Both arms ended phase 1 with a higher held-out CE than W's, within the kill margin (0.9781 + 0.0100). L10's value NLL
  rose in phase 2 (0.7212 → 0.7327). L3 beat W in play despite its higher phase-1 CE; fit is not strength.
- **Recalibration** (both gates pass; the generation-2 box would also have passed both):
  - L3: T 0.6296, b −0.4193; R2 |Δb| 0.0605 of 0.1143 (`~/chess-artifacts/operations/rl-lr-reraise/run/recal_bounds_L3.json` [`0ad22eeb`]).
  - L10: T 0.6931, b −0.3327; R2 |Δb| 0.0337 of 0.1642 (`~/chess-artifacts/operations/rl-lr-reraise/run/recal_bounds_L10.json` [`3c123038`]).
  - Bakes left the policy bit-identical: `L3_baked.pt` `2c2a7463…` from phase 4's `17db7755…`
    (`~/chess-artifacts/operations/rl-lr-reraise/run/L3_baked.pt.verify.json` [`b080436a`]); `L10_baked.pt` `1da6dd22…` from `b95de37a…`
    (`~/chess-artifacts/operations/rl-lr-reraise/run/L10_baked.pt.verify.json` [`e53a9c2a`]).
- **Smoke:** per-update peaks 15.07 / 16.96 / 16.96 GiB for both arms.

**Run history** (`~/chess-artifacts/operations/rl-lr-reraise/run/resume.log` [`13e40084`], `~/chess-artifacts/operations/rl-lr-reraise/run/exit.history` [`c4cb6047`]):
- Launched 19:11 on 11-29. Guard stops (exit 8) at 20:39:45 (the owner's game) and 22:33:13 (desktop drift), then
  Amendment 1 (#1572).
- Relaunched 23:05:14 under launcher `1abf41c1…`, after the one-time `inputs.txt` migration at 23:05:09 and the release
  line `lr idle_mib=3450`. No guard refusal after that.
- Every step name in `resume.log` ran exactly once. The relaunches only skipped finished steps; no finished step
  re-ran.
- Finished 09:11:40 on 11-30, exit 0, `LR_DONE`. The arenas used the registered seeds (2026113001 / 2026113002 at
  1,600 / 3,200 per seat; reported reads 2026113001), with W_baked `17743cbe…`, the SL base `a39f900c…` and G3_baked
  `f2b8022f…`.

| Step | Time |
|---|---|
| L3 training (4 phases, 2 interruptions) | 11-29 19:11 → 23:36 |
| L10 training | 23:36 → 01:57 |
| fits, bounds, bakes | 01:57 → 02:35 |
| L3 deciding (2 looks) | 02:35 → 04:36 |
| L10 deciding | 04:36 → 06:37 |
| L3 vs SL base, vs G3 | 06:37 → 08:36 |
| 16 / 1 sims, reads | 08:36 → 09:11 |

**Outputs:** `~/chess-artifacts/operations/rl-lr-reraise/SHA256SUMS.outputs` [`880bd730`] covers 365 files: every
regular file at `run/`'s top level, both baked nets, the fits, the smoke and every arena file, and each phase's train
manifest / metrics / `presented.npz` and collect manifest (phase `model.pt` and snapshots excluded, as for W).

## Why

The wide-window run W ([record](2026-11-29-rl-wide-window-from-sl-base.md#verdict-read-2026-11-29)) trained the SL base
once over the lineage's banked union, shuffled into four chunk phases, and landed where the four sequential generations
landed: W vs G3 +0.52 [−4.84, +5.89] at 9,600 games, W vs the SL base +8.47 [+1.22, +15.72]. So the banked union replayed
in W's chunks lands within ±6 Elo of the chain's endpoint. It is a valid zero-collection testbed for recipe changes, with W as an
exact control.

**The untested lever is the learning rate.** The SL base was trained at peak 6e-4 / 3e-5 (matrix group / the rest) and
cooled to 6e-5 / 3e-6; every RL run since, W included, ran flat at that floor. W's own trajectory points the same way:
phase 1 moved its chunk's held-out policy CE from 0.9781 to 0.8876, and phases 2–4 moved theirs by at most 0.0013 each
(`~/chess-artifacts/operations/rl-wide-window/run/same_W1.json` [`c0fe00f2`] and the phases' `metrics.json`). At the
floor, three quarters of W's updates changed little that the hold-out can see. The nearest earlier test, the pre-cooldown
Stage 1 (a mid-cooldown start at its own saved rate vs the floor, one banked generation), read not resolved
([pre-cooldown record](2026-11-27-rl-precooldown-start.md)); it did not test a re-raise from the SL base.

**Hypothesis (one variable: the LR schedule).** Re-raising the rate and cooling it back to the floor over W's pass beats
W at 64 sims.

## Design: two arms, W is the control

Both arms retrain W exactly, changing only the schedule:
- **Same rows, same order.** Each phase is sealed as a reference to **W's own chunk k** by the pre-cooldown bank's
  `ref_banked_pc.py` (the pin's `reference_collect`, pinned); the chunk files are reused byte-identically, read only,
  never rebuilt (W_INPUTS.sha256 pins W's plans, phase manifests, metrics, `presented.npz`, reference manifests,
  `union.json` and `W_baked.pt`; `ref_banked_pc.py` re-hashes each chunk's sealed outputs). The seed is W's
  (2026112941), so the trainer presents W's rows in W's order; `same_<A>p<k>` requires `presented.npz` equal to W's
  phase k array for array.
- **Same everything else.** The SL base start, G3's trainer recipe (phase B's `TRAIN` flags, outcome-only value,
  `--no-target-q-rescale`), fresh optimizer state per phase, hparams and saved lrs from each phase's init checkpoint
  (the previous phase's model), W's planned updates and snapshots per phase (checked against W's `plan_W<k>.json`), the
  same recalibration fits (SL base reference, pool_G3's hold-out games, lib23's fits and bake). The recal gate is the
  same rule re-anchored on W's own fit and applied per arm (see "Recalibration gate").

**The schedule.** One cosine over W's 17,023 planned updates (4,284 / 4,410 / 4,130 / 4,199),
L(t) = 3e-6 + (P − 3e-6)(1 + cos(πt / 17,023)) / 2, for groups 1–3; the matrix group runs at 20× throughout:
- **L3:** P = 9e-6 (matrix 1.8e-4), 3× the floor; mean groups-1–3 rate over the run 6.0e-6 (2.0× W's).
- **L10:** P = 3e-5 (matrix 6e-4), 10× the floor and the SL run's own peak; mean 1.65e-5 (5.5× W's).

**How the pinned trainer expresses it (no code change).** The pin has two schedules, `flat` and `cosine-phase` (one
cosine from `--lr` to `--lr-floor` over the phase's planned updates, every group floored at `lr_floor × base / lr` so the
matrix group keeps its 20×; `learn.install_group_floor_cosine`, covered by the pin's own tests, 4 of 4 passing on CPU
here). It has no schedule that spans separate phases, and `optimizer_state continue` is refused with `cosine-phase`. So
`lr_plan.py` gives each phase its own `cosine-phase` from L(t_(k−1)) to L(t_k):

| Phase | Updates | L3 `--lr` → `--lr-floor` | L10 `--lr` → `--lr-floor` |
|---|---:|---|---|
| 1 | 4,284 | 9e-06 → 8.1102e-06 | 3e-05 → 2.5996e-05 |
| 2 | 4,410 | 8.1102e-06 → 5.8990e-06 | 2.5996e-05 → 1.6045e-05 |
| 3 | 4,130 | 5.8990e-06 → 3.8566e-06 | 1.6045e-05 → 6.8546e-06 |
| 4 | 4,199 | 3.8566e-06 → 3e-06 | 6.8546e-06 → 3e-06 |

(`~/chess-artifacts/operations/rl-lr-reraise/prelaunch/lr_plan_L3.json` [`dcafe49c`],
`~/chess-artifacts/operations/rl-lr-reraise/prelaunch/lr_plan_L10.json` [`09a83d9f`]; the launcher recomputes them from
W's pinned plans.) The realised curve is four half-cosines that meet the global cosine at every boundary: continuous
(each phase's floor is the next phase's start), starting at the peak, ending at the floor. Inside a phase it is that
phase's own half-cosine, not the global curve's segment; the decay shape is the trainer's cosine, the shape the
brief allowed. The pin applies update j of a phase (counted from 0) at position max(0, j − 1), so the phase's last
update runs at position U_k − 2 (the optimizer holds U_k − 1 afterwards, which is what `lr_check.py` reads). The next
phase's first update runs at that phase's `--lr`, so the step at a boundary is (lr_k − floor_k)(1 − cos(2π/U_k)) / 2:
below 1e-6 of the rate at W's phase sizes (largest 7.8e-7 relative, L10 phase 3).

**The optimizer reset per phase is kept** (W's recipe and the schedule mechanism both need it: `cosine-phase` refuses
continued optimizer state). Optimizer state restarts at the three boundaries, as in W.

## Take-effect checks (the repo's signature defect is a value accepted and then ignored)

Per phase, `lr_check.py` (stdlib) reads the trainer's own records and HOLDs (`HOLD_LR_<A>`) on any miss:
- settings: `lr_schedule` cosine-phase, `lr` / `lr_floor` equal to the plan's values exactly;
- `base_lrs` = [lr × LR0/LR2, lr, lr, lr] with LR0/LR2 the init checkpoint's saved group-0 / group-2 lr (read by
  `saved_lr.py`), and group 0 within 1e-6 of 20 × lr;
- the realised scheduler is `GroupFloorCosine` with T_0 = the phase's updates, `eta_min` = lr_floor and per-group floors
  = base × lr_floor / lr;
- **realised per-update LR, three observations per phase:** the half-way snapshot's `realised_lr_param_groups` (the
  pin writes it in `snapshots/step_<n>/metrics.json`) equals the closed form at n − 1; the end-of-phase
  `realised_lr_param_groups`, `param_group_lr` and `param_group_table` equal it at U − 1; and the **saved optimizer in the
  phase's `model.pt`** holds the same group-0 / group-2 values (all relative 1e-12);
- **continuity at every boundary:** the phase's end rate within 1e-5 of the next phase's planned start (phase 4: of the
  floor), and each phase's start equal to the previous phase's planned end (phase 1: the peak);
- non-LR optimizer fields equal W's phase k; the value mix, anchor, target temperature and SL share as W's.

The harness runs the mutant this check exists for: a phase whose trainer records the `--lr` flags but runs W's flat
3e-6. `lrchk` fails on base, schedule, end value and continuity, `HOLD_LR_L3` is written and the next phase never
starts. The unmutated pass has all 8 phases passing.

Also per phase: the reference is W's chunk (`ref_check`), the plan equals W's (`plan_<A>p<k>`), realised updates equal the
plan, and `same_<A>p<k>` (W's settings but lr / lr_floor / lr_schedule / multiplier, W's rows in W's order, init by
sha256, outcome-only).

**Smoke.** The pinned memory smoke builds its trainer without the phase's planned updates, which `cosine-phase` refuses.
So each arm's 3-update smoke runs on chunk 1 from the SL base at the arm's **peak, flat** (memory does not depend on the
schedule), records the per-update GPU peaks, and requires group 0 at 20 × peak and groups 1–3 at the peak after update 1
(`HOLD_LR_<A>` otherwise). The cosine itself is then checked by `lr_check.py` after every phase.

## Kill rule (divergence)

`HOLD_DIVERGE_<A>` if any phase's training losses or held-out metrics are non-finite, or if after phase 1 either
held-out metric is above the SL base's by more than its margin: **policy CE + 0.0100** or **value NLL + 0.0100**.
- The baselines are the SL base on chunk 1's hold-out: policy CE 0.9781483 and value NLL 0.7966574 (W1's
  `heldout_before`). Phase 1 uses the same hold-out rows from the same start, and the check also requires both
  `heldout_before` values to equal W1's within 1e-6.
- The margins come from W's trajectory, the same way for both metrics.
  - Policy CE: W1 cut it by 0.0905, and phases 2–4 moved their own hold-out by at most 0.0013. 0.0100 is 11 % of W1's
    gain and about 8× the largest later move.
  - Value NLL: W1 cut it by 0.0749 (0.7967 → 0.7217), and phases 2–4 moved it by at most 0.0023 (0.7060 → 0.7080 in
    phase 3, the only rise). 0.0100 is 13 % of W1's gain and about 4× the largest later move.
  - A phase-1 net worse than its own start by more than that has gone backwards beyond noise. The value check catches a
    finite but blown-up value head before the recal gate and the matches would.
- The HOLD stops the launcher. The owner decides (the other arm's state is kept).

## Yardstick and rule

**Deciding read, per arm: the arm vs `W_baked.pt` (`17743cbe…`) at 64 sims**, seat-balanced, paired by opening key,
W's look structure and estimator (`contrast_lr.py` = `contrast_ww.py` with `--arm` and labels naming W; the value
follow-up's pinned `contrast_v2.py` helpers; `--on-max-plies draw`, 0.25 % HOLD bound).
- Look 1: seed 2026113001, 1,600 per seat; look 2: seed 2026113002, 3,200 per seat; both arms on the same seeds, so they
  meet the same openings.
- Exact command (the launcher's `readd L3 2`): `contrast_lr.py 64 --arm L3 --out run/contrast64_L3_looks2.json --base <W_baked.pt> --role decide --look 2026113001 L3=<L3d64_1_A>,<L3d64_1_B> --look 2026113002 L3=<L3d64_2_A>,<L3d64_2_B>`;
  the same with L10.
- **Rule at 9,600 games:** LB > 0 → "<arm> better than W" (success); UB < 0 → "<arm> worse than W" (damage); otherwise
  |E| ≥ 2 → extend once (look 3, seed 2026113003, 3,200 per seat; at 16,000 games LB > 0 better, UB < 0 worse, else
  "not resolved at 16,000 games; quote the interval"); otherwise "not resolved at 9,600 games; quote the interval".
- **Two arms, two comparisons.** Under no true effect, one arm's chance of a false "better" is 2.5 % at look 2 and 3.85 %
  with the extension look (simulated, 400,000 draws, look-2 SE 2.74 Elo; the null extends 42 % of the time). Treating
  the arms as independent, the chance that at least one arm falsely reads "better" is **about 7.6 %**. They share W's
  games' opponent and the openings, which correlates them positively and lowers this somewhat. No correction is
  applied; the record quotes this rate beside any single success.

## Recalibration gate (per arm, anchored on the control)

The gate is the value follow-up's `recal_bounds.py` rule with its anchor moved from generation 1's Zq fit to the control
W's own final fit, in a bank-local copy, `recal_bounds_lr.py`, pinned in `SHA256SUMS`:
- **Why the anchor moved.** That file's box is generation 2's, anchored on the generation-1 fit (T1 0.7036, b1 −0.2271,
  so b ≥ −0.4542). W itself, a healthy net (+8.47 vs the SL base), ends at b −0.4489, 0.0053 inside that edge, after a
  drift of −0.071 within its last phase at the floor rate (half-way snapshot b −0.3776). An arm trained at 2–5.5× W's
  rate would miss it on drift alone (review F1 on PR #1569).
- **R1, every phase-4 checkpoint and the final:** with (T_W, b_W) = (0.6110777644325934, −0.44893575906753536),
  T ∈ [T_W², 1/T_W] = **[0.3734, 1.6365]** and b ∈ [2·b_W, −b_W] = **[−0.8979, +0.4489]**.
- **R2, stability, final vs the phase-4 half-way snapshot:** |Δ ln T| and |Δb| each ≤ 0.10 × s, where s is the arm's
  phase-4 mean rate over W's (the mean of that phase's half-cosine, (lr_4 + floor_4) / 2 / 3e-6). That gives
  **0.1143 for L3** and **0.1642 for L10**. W's own R2 was |Δb| 0.0713, |Δ ln T| 0.0254.
- **Per arm.** Steps `bounds_L3` and `bounds_L10`. A miss writes `HOLD_RECAL_<A>` and skips only that arm's bake and
  matches; the other arm's deciding and reported reads run in full, and "best" is chosen among the arms that passed. The
  launcher then writes `verdict.json` (the held arm marked "not played") and `LR_PARTIAL` and exits 85. `LR_DONE` only
  when both arms pass.
- Applied to W's own fits, the gate passes under both arms' bounds.
- **Un-holding a held arm** is not a relaunch: the recorded gate is not re-run, so it needs deliberate removal of
  `run/gate_<A>` and `run/bounds_<A>.exit` (and the `HOLD_RECAL_<A>` file) under a reviewed amendment to this record.

**Reported only (no rule):** the arm with the larger final deciding E (L3 on a tie) vs the SL base and vs `G3_baked.pt`
at 64 sims (seed 2026113001, 2,400 per seat, 4,800 games each); each arm that passed its gate vs W_baked at 16 and
1 sims (seed 2026113001, 1,600 per seat).

**Order.** Both arms train (L3, then L10) before any match, so a late stop still leaves both nets. Then L3's deciding
read (with its extension if called), then L10's, then the reported reads. There is no GPU-hour case for putting L10
first: the two reads cost the same and neither gates the other.

## Confounds (named)

1. **Off-policy rows.** Every phase trains on four actors' games, none its own (as in W); a higher rate may use
   off-policy rows differently from on-policy ones, so a gain here need not transfer to a fresh chain.
2. **The recalibration is fit to the SL base** (as W's), on pool_G3's hold-out. A larger rate moves the value head
   further, so the gate is anchored on W's fit with R2 scaled by each arm's phase-4 rate (above), not on the
   generation-1 box W itself nearly leaves. An arm can still hold (`HOLD_RECAL_<A>`). That stops only that arm, and the
   owner decides. The two arms' recalibrations differ by construction; the deciding read compares baked nets.
3. **One seed** (W's), one order of rows; no seed replicate.
4. **The schedule shape inside a phase** is the phase's own half-cosine, not the global cosine's segment (above).
5. **The arms vs each other** are not a registered comparison (both are read against W only).

## Recovery

Nothing live changes. Every other bank is read only (the W chunks included); outputs go under `rl-lr-reraise/run/` only.
A HOLD stops the launcher with nothing past the failing step. A failed phase reruns from its start (earlier exit-0 steps
kept).

## Bank and launcher

`~/chess-artifacts/operations/rl-lr-reraise/` (launcher `launch_lr.sh`, sha256
`1abf41c16d85271bf00c05613df75e11e4005970ce2c3b073608f6a9a88eac5f` since Amendment 1; launched as `905719d4…`, kept in
`test/pre_amend1/`):

| File | sha256 | Role |
|---|---|---|
| `launch_lr.sh` | `1abf41c1` | the launcher (Amendment 1; `905719d4` before) |
| `SHA256SUMS` | `9e46c377` | lists the eight files below; pinned in the launcher (Amendment 1; `9e8bfc9e` before) |
| `lr_plan.py` | `6292864b` | per-phase `--lr` / `--lr-floor` from the global cosine |
| `lr_check.py` | `82c22758` | per-phase LR take-effect check and the divergence kill rule (policy CE and value NLL) |
| `recal_bounds_lr.py` | `568957a0` | the per-arm recal gate, anchored on W's fit |
| `contrast_lr.py` | `de2951d9` | contrast_ww.py with `--arm`, labels naming W |
| `saved_lr.py` | `87995aef` | unchanged copy of the wide-window bank's |
| `W_INPUTS.sha256` | `c41b0df6` | the 22 wide-window files this run reads |
| `gpu_guard_lr.sh` | `73a265c8` | gpu_guard_ww.sh with stage `lr`, this bank, and the wide-window lock (read only); Amendment 1's band (`e04a01fe` before) |
| `gpu_scan.sh` | `d1aee351` | unchanged copy |

Pinned read-only inputs beyond those: `ref_banked_pc.py` `4c79fb3c…`, `SHA256SUMS.step23` `9f7cc7b2…`, `stage2_flags.sh`
`043b4810…`, and at the pin `fit_value_recal.py` `37e27420…` and `learn.py` `bfb34c92…` (the cosine-phase code),
`W_baked.pt` `17743cbe…`, `G3_baked.pt` `f2b8022f…`, pool_G3's manifest `d4b72b87…`, phase B's arm_C metrics
`1a99a9fa…`.

**Guards kept from the wide-window launcher:** `LR_GO`; the operator release file (`lr idle_mib=<MiB> <ISO time>`) and
the memory / utilisation / process-scan guard, re-run before every smoke, train, fit, bake and seat; every bank lock
read only (deep/fast, value follow-up, no-rescale, pre-cooldown, gen-3, wide-window); `CUDA_VISIBLE_DEVICES` empty
refused; the test-only variables refused; the inputs record (84); the max-plies draw rule with the 0.25 % bound; HOLD
files (81); host-RAM floor 86 GiB before every smoke and phase; settings compared by value, never a run-dir path.

**Launch:** `echo go > ~/chess-artifacts/operations/rl-lr-reraise/LR_GO`, add the `lr` release line, then
`setsid nohup ~/chess-artifacts/operations/rl-lr-reraise/launch_lr.sh > run/lr.log 2>&1 &`. Stop:
`kill -TERM $(cat run/lr.pid)`.

### Time

Measured basis: W's stage markers (same pin, same host, same chunks).
- Training: per arm a smoke ≈ 0.1 h and four phases ≈ 1.9 h (W: 28.8 + 28.6 + 27.0 + 28.1 min), plus ≈ 10 min of CPU
  references and plans with the GPU idle; fits for both arms ≈ 0.6 h, bakes ≈ 0.1 h. **≈ 4.7 GPU-h.**
- Matches: two deciding reads ≈ 4.0 h (W: 41 + 81 min each), +1.35 h per extension; best arm vs the SL base and vs G3
  ≈ 1.95 h; both arms at 16 and 1 sims ≈ 0.6 h. **≈ 6.6 GPU-h, up to 9.3 with both extensions.**
- **Total ≈ 11.3 GPU-h (≈ 14.0 with both extensions).**

### Harness (fake HOME, no torch, no GPU)

`test/harness_lr.sh` with `test/fake_lr.py`: PASS=25 WRONG=0 (22 before Amendment 1 added the migration cases)
(`~/chess-artifacts/operations/rl-lr-reraise/test/harness_lr.out` [`8a346dea`]). A fake wide-window bank (four sealed
chunk pools whose gen-0 is the real SL base, W's four flat phases made by the same fake trainer with W's seed, W's plans),
`lr_plan.py`, `lr_check.py`, `saved_lr.py`, `contrast_lr.py`, `contrast_v2.py`, `seat_state_v.py`, `recal_bounds_lr.py`
and every inline check run for real. The fake trainer implements the pin's flat and cosine-phase schedules with its
position rule, and writes the realised lrs where the pin does (summary, half-way snapshot metrics, the saved optimizer).
Covered:
- refusals 90 / 94 / 93 / 92 (a changed W plan) / 81;
- **the take-effect mutant** (a phase that records the flags and runs W's flat rate): `HOLD_LR_L3`, nothing after;
- the per-arm recal gate: L10's final fit out of the W-anchored box gives exit 85, `HOLD_RECAL_L10` only, L3 baked and
  read in full (deciding and reported), no L10 bake or seat, best = L3, `LR_PARTIAL`, no `LR_DONE`; the box and the
  R2 scale checked against the run's own lr plans;
- the kill rule: phase-1 held-out CE 0.99 holds L3 after phase 1; phase-1 held-out value NLL 0.82 (policy CE fine)
  holds L3 after phase 1; a NaN loss in L10 phase 3 holds L10 with
  L3 complete;
- the clean pass: both plans chained from the peak to the floor; all 8 phases' LR checks; continuity at every boundary;
  `same` with W's exact rows and order in all 8; both smokes at their peaks; the fits (6, SL base, pool_G3's collect);
  the bakes from each arm's phase 4; every seat with `--on-max-plies draw`; both deciding reads against W_baked on
  the same seeds; the best-arm reported reads and the 16 / 1-sim reads;
- a relaunch that does nothing.

### Not verified without the GPU (stated plainly)

- That the real trainer's `cosine-phase` records exactly what `lr_check.py` expects on this path. The record keys
  (`lr_schedule.class`, `T_0`, `eta_min`, `group_eta_min`; the snapshot metrics' `realised_lr_param_groups`) are read
  from the pin's `learn.py`. The pin's own 4 cosine-phase tests pass on CPU. The closed form, including the position
  rule, is the pin's test's. The 1e-12 tolerances assume Python's float evaluation matches the scheduler's; if they are
  off by a rounding step, the check HOLDs, it does not pass silently.
- That `ref_banked_pc.py` accepts W's chunks under the new flags: the lr flags are not collect settings, and W's own
  references passed with the same chunk settings.
- GPU memory at 10× the rate (the smoke measures it; the rate does not change activations) and host RAM (as W's).
- Whether the recal gate passes for a re-raised arm (Confound 2); a hold now stops only that arm.

## Amendment 1: desktop-tolerant guard band (2026-11-29, after two stops)

**What happened.** The run launched at 19:11 (launcher `905719d4…`) and stopped twice on the GPU idle guard. Both stops
came from the re-guard before a training phase; the guard waited its full 900 s and then exited 8. No HOLD file was
written and no trained step was lost.

| Stop | Time (EST) | Before | Release line | Reading (logged) | Cause |
|---|---|---|---|---|---|
| 1 | 20:39:45 (refusing from 20:24:44) | `train_L3p3` | `lr idle_mib=3070` | 13.1–15.2 GB, last 14,773 MiB | the owner playing a game: the guard was right |
| 2 | 22:33:13 (refusing from 22:18:11) | `train_L3p4` | `lr idle_mib=3288` | 3,970–4,840 MiB (utilisation not logged) | ordinary desktop drift |

- Between the stops, the 21:49 relaunch skipped every finished step and trained phase 3.
- L3 phases 1–3 are done and passed all their checks: `lrchk` ok on all three, plus `same` and the train checks.
  `ref_L3p4` and `plan_L3p4` are done; `train_L3p4` never started (the guard refuses before a step's `.started` is
  written).
- **Stop 2 cause.** After stop 2, a manual reading (not from `guard.log`) showed memory at 4.3–4.7 GB and
  utilisation at 1–8 %. Windows' per-process GPU view showed only desktop applications (a browser at 1.2 GB, a
  terminal, a game launcher at 0.3 GB, chat apps) and no game.
  - `guard.log` has no utilisation figure for stop 2: the memory check failed first, and utilisation is sampled only
    after it passes. That manual 1–8 % is the only evidence behind the new 20 % bound.
  - The old band was [idle − 512, idle + 512].
  - The old sanity cap of 4,096 MiB meant an honest new release line (about 4,300) could not even be written.
  - The owner uses this desktop while runs go, and every bank carries the same guard.

**The rule change (three numbers in `gpu_guard_lr.sh`, nothing else):**

| | Before | Amendment 1 |
|---|---|---|
| `idle_mib` sanity cap | 4,096 | **6,144** |
| memory band | [idle − 512, idle + 512] | **[idle − 512, idle + 1536]** (at most 7,680 MiB by the cap) |
| utilisation, max of 5 one-second samples | < 10 % | **< 20 %** |

**Unchanged:**
- The baseline is the operator's release line. The guard never re-measures it, and the first `lr` line in the file
  decides.
- Re-baselining at each re-guard was rejected: a slow leak or a second job would walk the baseline up with it.
- Also unchanged:
  - the release-line semantics (a revoked or missing line refuses at once);
  - the 900 s re-guard wait;
  - the process scan (`gpu_scan.sh`, same pin);
  - every bank lock;
  - fail-closed probes;
  - every launcher step, check, rule and threshold of this record.

**Why this still refuses what it must.**
- A game or another training job adds several GB and sustained utilisation. Stop 1's game read 13–15 GB, about 10 GB
  over the band's top; another training job of this repo reserves about 17 GiB.
- Same-user GPU jobs are also refused by the process scan, whatever their memory.
- **The residual.** Windows processes are invisible to the process scan, which reads WSL's `/proc` only. So a light
  Windows game passes at a boundary if it uses under 1.5 GB above the baseline at under 20 % utilisation: a 2D game,
  a chess GUI, or a game paused in a menu. A full 3D game or a training job does not fit that.
- **Unchanged from before:** the guard checks only at step and seat boundaries, never during a phase. A game started
  mid-phase is not seen until the next boundary. A large one is then an out-of-memory risk for the running phase:
  about 17 + 4.3 + 10 GiB (training, desktop, a game like stop 1's) against 31.82 GiB.

**Memory margin.**
- The launcher's own measured training peak is the 3-update smoke: 16.96 GiB reserved
  (`~/chess-artifacts/operations/rl-lr-reraise/run/lr_L3.json` [`a4f16d65`]) of 31.82 GiB total (`device_total_gib`
  in `~/chess-artifacts/operations/rl-lr-reraise/run/smoke_mem_L3.json` [`3cf32b71`]).
- With the desktop at the highest reading the amended guard can accept (7,680 MiB = 7.50 GiB, at the cap), desktop
  plus run is 24.46 GiB. That leaves **7.36 GiB** before the CUDA context, which torch's counters do not include
  (typically 0.5–1 GiB, not measured here), so about 6.4–6.9 GiB in practice.
- At the realistic 4.3–4.8 GB desktop the headroom is about 10 GiB.
- The rate does not change activation memory, so L10's peak is the same.

**Launcher.** It pins the new guard and `SHA256SUMS` hashes. A run started under the pre-amendment launcher has its
`run/inputs.txt` migrated once:
- The file must equal the new inputs line with exactly the pre-amendment launcher and `SHA256SUMS` hashes in their
  place, every other input identical (checked against the live `run/inputs.txt`: it qualifies).
- The old file is kept as `inputs.txt.pre_amend1`, and the migration is logged in `resume.log`.
- A second migration, or any other differing input, still refuses with exit 84.
- The pre-amendment launcher, guard and `SHA256SUMS` are kept in `test/pre_amend1/` (`905719d4…`, `e04a01fe…`,
  `9e8bfc9e…`).

**No trained step is redone.** On relaunch, every step whose exit reads 0 is skipped. The run resumes at
`train_L3p4`, with phase 4's reference and plan already done.

**Before relaunch, the coordinator (acting as operator) writes the release line.** It replaces the `lr` line in
`GPU_RELEASED_BY_OPERATOR` rather than appending, because the first matching line decides. The line is
**`lr idle_mib=3450 <ISO time>`**, which gives the band [2,938, 4,986].
- **3,450 is chosen, not measured.** It must lie between 3,304 and 3,582:
  - quiet desktop: B − 512 ≤ 3,070 gives B ≤ 3,582 (tonight's quiet readings were 3,070–3,288);
  - stop 2: B + 1,536 ≥ 4,840 gives B ≥ 3,304 (its readings were 3,970–4,840).
- **A measured line would be wrong in either direction.** One taken at about 4,300 (a busy desktop) would refuse a
  quiet desktop (3,070 < 4,300 − 512). The old 3,288 line still refuses stop 2's highest reading
  (4,840 > 3,288 + 1,536 = 4,824).
- **The lower edge protects nothing.** Memory below the baseline cannot be a game or a second job, since both add
  memory. The lower edge exists only because the rule is unchanged, and the chosen baseline keeps it out of the way.

**Harness:**
- The guard harness (`test/harness_guard_lr.sh`) sources the real amended guard and the pre-amendment copy against a
  fake `nvidia-smi`, with a stub process scan (the scan rule is unchanged): **PASS=13 WRONG=0**
  (`~/chess-artifacts/operations/rl-lr-reraise/test/harness_guard_lr.out` [`5cb1a58a`]).
  - Accepted: 4.6 GB at 8 % with a 4,300 baseline.
  - Refused: 14.8 GB; 25 % utilisation; `idle_mib` 7000.
  - The edges: idle + 1536 at 19 % accepted, idle + 1537 refused, idle − 513 refused, exactly 20 % refused.
  - 4,840 MiB is refused under the old 3,288 line and accepted under a 4,300 line. The chosen 3,450 line is not a
    harness case; its band [2,938, 4,986] follows from the rule the edge cases test.
  - The pre-amendment copy refuses the stop-2 reading, an honest 4,300 line, and 12 % utilisation.
- The launcher harness adds the three migration cases (migrate once and relaunch with nothing re-run; second
  migration refused; another changed input refused): **PASS=25 WRONG=0**
  (`~/chess-artifacts/operations/rl-lr-reraise/test/harness_lr.out` [`8a346dea`]).

