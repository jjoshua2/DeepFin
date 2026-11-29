# RL: learning-rate re-raise on the banked union, W's rows and order with a cosine from 3× / 10× the floor (registered 11-29, not launched)

Bank: `~/chess-artifacts/operations/rl-lr-reraise/` (new). Read only: the wide-window bank (its four sealed chunks, W's
plans, phase train dirs and references, `W_baked.pt`), the gen-3 bank's `pool_G3` (fit rows) and `G3_baked.pt`, the
pre-cooldown bank's `ref_banked_pc.py`, the value follow-up's `common23/`, phase B's `stage2_flags.sh` and arm_C
metrics, `sl_base.pt`. Pin `d08b03adb`. Nothing is collected and no row is rebuilt.

## Why

The wide-window run W ([record](2026-11-29-rl-wide-window-from-sl-base.md#verdict-read-2026-11-29)) trained the SL base
once over the lineage's banked union, shuffled into four chunk phases, and landed where the four sequential generations
landed: W vs G3 +0.52 [−4.84, +5.89] at 9,600 games, W vs the SL base +8.47 [+1.22, +15.72]. So the banked union replayed
in W's chunks reproduces the chain's endpoint. It is a valid zero-collection testbed for recipe changes, with W as an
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
  same recalibration (SL base reference, pool_G3's hold-out games, lib23's fits / bounds / bake).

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
brief allowed. The pin applies update j of a phase at position max(0, j − 1), so the last update of phase k runs one
position before its floor; the resulting step at a boundary is (lr_k − floor_k)(1 − cos(π/U_k)) / 2, below 2e-7 of the
rate at W's phase sizes.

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

`HOLD_DIVERGE_<A>` if any phase's training losses or held-out metrics are non-finite, or if after phase 1 the held-out
policy CE is above the SL base's by more than **0.0100**:
- The baseline is the SL base on chunk 1's hold-out, 0.9781483 (W1's `heldout_before`). Phase 1 uses the same hold-out
  rows from the same start, and the check also requires its `heldout_before` to equal W1's within 1e-6.
- The margin comes from W's trajectory. W1 cut that CE by 0.0905; phases 2–4 moved their own hold-out by at most 0.0013.
  0.0100 is 11 % of W1's gain and about 8× the largest move of a phase that learned little, so a phase-1 net worse than
  its own start by more than that has gone backwards beyond noise.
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

**Reported only (no rule):** the arm with the larger final deciding E (L3 on a tie) vs the SL base and vs `G3_baked.pt`
at 64 sims (seed 2026113001, 2,400 per seat, 4,800 games each); both arms vs W_baked at 16 and 1 sims (seed
2026113001, 1,600 per seat).

**Order.** Both arms train (L3, then L10) before any match, so a late stop still leaves both nets. Then L3's deciding
read (with its extension if called), then L10's, then the reported reads. There is no GPU-hour case for putting L10
first: the two reads cost the same and neither gates the other.

## Confounds (named)

1. **Off-policy rows.** Every phase trains on four actors' games, none its own (as in W); a higher rate may use
   off-policy rows differently from on-policy ones, so a gain here need not transfer to a fresh chain.
2. **The recalibration is fit to the SL base** (as W's), on pool_G3's hold-out. A larger rate moves the value head
   further; the recal gate (the volume bank's box, b ≥ −0.4542) is unchanged. W's own fit ended at b −0.4489, close
   to that edge, so a re-raised arm may hold at `bounds` (`HOLD_RECAL_<A>`). That is the registered gate, not a defect;
   the owner decides.
3. **One seed** (W's), one order of rows; no seed replicate.
4. **The schedule shape inside a phase** is the phase's own half-cosine, not the global cosine's segment (above).
5. **The arms vs each other** are not a registered comparison (both are read against W only).

## Recovery

Nothing live changes. Every other bank is read only (the W chunks included); outputs go under `rl-lr-reraise/run/` only.
A HOLD stops the launcher with nothing past the failing step. A failed phase reruns from its start (earlier exit-0 steps
kept).

## Bank and launcher

`~/chess-artifacts/operations/rl-lr-reraise/` (launcher `launch_lr.sh`, sha256
`3dcb85a0f6d52e2b8ecc233cb3637d0f8f6ac29eacd2ce4bdd74564d8cee8bc7`):

| File | sha256 | Role |
|---|---|---|
| `launch_lr.sh` | `3dcb85a0` | the launcher |
| `SHA256SUMS` | `b43227d6` | lists the seven files below; pinned in the launcher |
| `lr_plan.py` | `6292864b` | per-phase `--lr` / `--lr-floor` from the global cosine |
| `lr_check.py` | `5062886a` | per-phase LR take-effect check and the divergence kill rule |
| `contrast_lr.py` | `de2951d9` | contrast_ww.py with `--arm`, labels naming W |
| `saved_lr.py` | `87995aef` | unchanged copy of the wide-window bank's |
| `W_INPUTS.sha256` | `c41b0df6` | the 22 wide-window files this run reads |
| `gpu_guard_lr.sh` | `e04a01fe` | gpu_guard_ww.sh with stage `lr`, this bank, and the wide-window lock (read only) |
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

`test/harness_lr.sh` with `test/fake_lr.py`: PASS=19 WRONG=0
(`~/chess-artifacts/operations/rl-lr-reraise/test/harness_lr.out` [`b9e89c9a`]). A fake wide-window bank (four sealed
chunk pools whose gen-0 is the real SL base, W's four flat phases made by the same fake trainer with W's seed, W's plans),
`lr_plan.py`, `lr_check.py`, `saved_lr.py`, `contrast_lr.py`, `contrast_v2.py`, `seat_state_v.py`, `recal_bounds.py`
and every inline check run for real. The fake trainer implements the pin's flat and cosine-phase schedules with its
position rule, and writes the realised lrs where the pin does (summary, half-way snapshot metrics, the saved optimizer).
Covered:
- refusals 90 / 94 / 93 / 92 (a changed W plan) / 81;
- **the take-effect mutant** (a phase that records the flags and runs W's flat rate): `HOLD_LR_L3`, nothing after;
- the kill rule both ways: phase-1 held-out CE 0.99 holds L3 after phase 1; a NaN loss in L10 phase 3 holds L10 with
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
- Whether the recal gate passes for a re-raised arm (Confound 2).
