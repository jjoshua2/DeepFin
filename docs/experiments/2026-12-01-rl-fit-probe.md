# RL fit probe: can the net fit a fixed set of 64-sim targets? (read 12-02: reading A, data-limited; diagnostic)

**Status: READ 2026-12-02. Verdict by the pre-committed rule: (A) data-limited. Arm D: A-like.** See "Verdict" below;
the pre-registration follows it unchanged.

**This is a DIAGNOSTIC, never a candidate net.**
- It deliberately breaks the one-use-per-row rule: the same rows are seen about 12 times.
- No arena runs and no strength claim follows.
- No net is baked or kept: the driver writes no checkpoint, and only the curves are banked.

**Run order:** only after the fast-volume proof and the sibling test (`2026-12-01-rl-sibling-compact-on-g1.md`) are done
or deliberately parked by the operator.

## Verdict (2026-12-02, same session as the readout)

**Run.** Launched 2026-12-02 19:09 EST by the coordinating session. Arms smoke, A, B, C and D all exited 0, and
`FP_DONE` was written at 20:15:57.
- Smoke peaks per eval: 1.38 / 15.67 / 17.67 / 17.80 GiB, under the 24 GiB cap (`~/chess-artifacts/operations/rl-fit-probe/run/smoke_mem.json` [`252c120f`]).
- The take-effect check passed in every arm, e.g. arm D group lr {3e-6, 6e-5} (`~/chess-artifacts/operations/rl-fit-probe/run/lrchk_D.json` [`5491a5fb`]).
- **Operational event.** From about 19:22 an agent's pytest held `/dev/dxg`. The re-guard before arm C waited 803 s of
  wall (405 s of counted waits, under the 900 s limit) until the coordinator killed that process at 19:48:56. Arm C
  started at 19:48:59 (`~/chess-artifacts/operations/rl-fit-probe/guard.log`). No arm was running during the wait.
- **The C and D eligibility rules were evaluated as registered**, on the arms' own `DONE` seconds rather than on the wall
  clock. A + B = 660.7 + 677.4 = 1,338.1 s < 1,680 s, so C ran. A + B + C = 2,026.2 s < 2,400 s, so D ran. On the wall
  clock C would have started 38 minutes after A; the registered rule does not read it.
- Readout: `fp_analyze.py run run/readout.json`, `~/chess-artifacts/operations/rl-fit-probe/run/readout.json` [`8575f9ff`].
- Curves: `~/chess-artifacts/operations/rl-fit-probe/run/A/curve.jsonl` [`eeaed698`], `~/chess-artifacts/operations/rl-fit-probe/run/B/curve.jsonl` [`cc0106ce`], `~/chess-artifacts/operations/rl-fit-probe/run/C/curve.jsonl` [`2baa3e4f`],
  `~/chess-artifacts/operations/rl-fit-probe/run/D/curve.jsonl` [`3f5ab8ed`].
- Per-row observations: `run/<arm>/evals/` (17 evals per arm).

**The rule, each bound printed.** Policy KL(target‖net) against the no-rescale training target. Δ = (end of epoch 1)
− (end); positive means the KL fell.

| Arm | ΔT | ΔH | ΔT − ΔH | KL_train end | A conditions (LB ΔT ≥ .02; LB(ΔT−ΔH) > .03; UB ΔH < .01) | B |
|---|---|---|---|---|---|---|
| A (floor) | .0967 [.0879, .1061] | −.0030 [−.0128, +.0073] | .0997 [.0859, .1133] | .0433 [.0403, .0464] | .0879 ✓ · .0859 ✓ · .0073 ✓ → **A** | no (UB ΔT .1061) |
| B (3× floor) | .0671 [.0600, .0750] | −.0579 [−.0691, −.0480] | .1250 [.1122, .1388] | .0372 [.0350, .0394] | ✓ · ✓ · ✓ → **A** | no |
| C (policy only; reported) | .1134 [.1041, .1236] | +.0006 [−.0085, +.0102] | .1128 [.0997, .1266] | .0191 [.0176, .0207] | ✓ · ✓ · UB ΔH .0102 ✗ → not A | no |
| D (from RO_baked; own reading) | .0650 [.0580, .0726] | −.0333 [−.0400, −.0271] | .0983 [.0887, .1087] | .0384 [.0357, .0412] | ✓ · ✓ · ✓ → **A-like** | no |

**Sensitivity (reviewer).** Arm C's UB95(ΔH) = 0.010191 sits just outside the 0.01 cutoff, and a cutoff of 0.0103
would make arm C's A condition true. Arm C is reported only and does not enter the A/B reading, so the verdict is
unaffected.

**Reading: (A) data-limited.** Both deciding arms meet (A). Neither meets (B): the training rows move a lot. Arm D, by
its own reading, is A-like.

**The curves** (policy KL, train_eval / hold-out):

| Arm | update 0 | end of epoch 1 | best hold-out | end (epoch 12) |
|---|---|---|---|---|
| A | .2564 / .2578 | .1400 / .1615 | .1446 at epoch 4 | .0433 / .1645 |
| B | .2564 / .2578 | .1043 / .1474 | .1453 at epoch 2 | .0372 / .2053 |
| C | .2564 / .2578 | .1324 / .1564 | .1410 at epoch 4 | .0191 / .1558 |
| D | .1185 / .1207 | .1034 / .1211 | .1207 at update 0 (never improves) | .0384 / .1544 |

**What the reading establishes.**
- The net can fit these targets. At the floor LR, training-row KL falls from 0.256 to 0.043 over 12 views, so the
  learner is not the limit at these settings.
- Repeated views stop transferring. The hold-out improves while new rows are still being seen (epoch 1: 0.258 → 0.162),
  gains only about 0.017 more over epochs 2–4, then worsens. At 3× the LR, overfitting starts after 2 epochs and the
  hold-out ends at 0.205, worse than at epoch 1.
- The rule's window (end of epoch 1 → end) reads A. The finer statement from the curves is that repeats help a little
  for about 3 views at the floor LR and hurt after that.

**What it does NOT establish.**
- **No comparison with the lineage's "≤ 0.04 of a 0.28 gap".** That figure (lineage reading 5) is KL to the SL base's
  own 64-sim search (rescaled R64n) on the 2,433 audit rows. These are RO's no-rescale search targets on pool_G3's rows:
  a different target, different rows and a different reference search.
- The comparable lineage number is reading 4's drop on this same pool_G3 hold-out: SL→L3 −0.1315 and SL→W −0.1322,
  scored against the stored, rescaled target.
  - W and L3 are not one generation. Each was trained once from the SL base over the four-pool union: 8,714,744
    presented rows and 17,023 updates (`2026-11-29-rl-wide-window-from-sl-base.md`, "What W is, exactly";
    `2026-11-29-rl-lr-reraise-banked-union.md`). That is about 3.2× one stock generation's 2.7M rows.
  - Arm A's first epoch moved −0.096 in 195 updates over 100k rows, against a no-rescale target. It is the same kind of
    move: an SL-trained net adapting to a trained net's search distribution.
  - **Dose confound:** the two moves come from about 87× fewer updates and very different row counts, so their sizes
    are not comparable.
  - Neither is "closing the above-floor gap".
- **Nothing is inferred from arm C's train KL (0.019) falling below g ≈ 0.040.** g was measured between seeds of a
  different, rescaled search on other rows, and a predictor can score below between-seed KL without fitting seed noise
  (the pre-registration's own caveat). "Memorising search noise" is not established.
- Strength. There is no arena and no candidate net.

**Arm D: the plateau seen directly.** RO generated pool_G3 and never trained on it. RO_baked starts at hold-out KL
0.1207 to RO's own search on unseen positions of its own games. After the first full pass over 100k new rows (195
updates) it is at 0.1211, a first-pass change of −0.0004 [−0.0016, +0.0007]. The reviewer bootstrapped that interval
from the per-row eval files. It never improves at any eval, and it worsens from epoch 2.
- In the same 195 updates, the SL base moved 0.096 toward the same targets (arm A).
- Yet RO fits the training rows (0.1185 → 0.038), so capacity is not what stops it.
- RO is **three** training generations from the SL base (SL → gen1 → kC → RO;
  `2026-11-29-rl-wide-window-from-sl-base.md`, "The chain is four generations"). Within these settings, a net at RO's
  lineage depth gets no first-pass transfer from its own search targets on new positions, while the SL base does.
  RO's null first pass matches the trainer review's vanishing policy-signal share at RO (4 % in one group, undetectable
  in the others; see "Question").
- The probe does not locate where the plateau begins. Depths 1 and 2 (gen1, kC) were not probed.
- Caveat: RO starts at 0.121 and SL at 0.258, so SL had further to move. Part of the contrast with arm A may be
  starting distance, not lineage depth.
- Caveat: 195 updates over 100k rows is about 1/27 of one stock generation's rows, so this is a matched-updates reading,
  not a full generation.

**Value side.** Refit outcome NLL on the training rows improves from epoch 1 to the end (A +0.129, B +0.580, D
+0.142), while on the hold-out it worsens (A −0.031, B −0.198, D −0.040). Raw hold-out NLL in arm B reaches 2.15.
Repeated views of outcome labels memorise them. This is consistent with the one-use-per-row rule.

**Weight movement** (‖Δw‖/‖w0‖ of the largest group, and the cosine between successive segments):
- Arm A moves 2.0 % in 12 epochs. The segment cosine is 0.34–0.44 inside epoch 1, 0.57 at epoch 2, and 0.73–0.78 from epoch 3, while
  the same rows repeat.
- Arm B moves 4.3 %, and its cosine falls to 0.25 at the end.
- The trainer review's random-walk figure (0.15–0.18 between half-run displacements in one generation) is a different
  measure, taken over different segments, so the two are not compared numerically. Here, movement on repeated rows is
  more coherent than within the first pass.

**What it implies (pre-registered for A):** the lever is **more distinct stored positions per generation**, not more
repeats.
- The running fast-volume proof tests the nearest version of this. Its generation 1 trains on 2.5M stored rows from
  317k games, against about 2.8M rows from 28k games for a stock generation. That is about 11× more games for about the
  same number of rows, so positions are far less correlated within a game.
- **Would confirm:** fast-volume G1 beats its stock contrast (L3, the same recipe on stock games) at 64 sims, with a
  larger first-generation policy move on the stock hold-out.
- **Would contradict:** G1 no better than L3 on both the match and the hold-out policy reading. In that case the number
  of distinct, decorrelated positions at this scale is not the binding limit.
- **Dose confound in the L3 contrast (correction, 12-03; the criteria above are left as written):** L3 is not one stock
  generation. It trained on the four-pool union, 8,714,744 presented rows and 17,023 updates, while G1 ran 4,670 updates
  on about 2.5M rows. A G1 − L3 difference therefore mixes fast-game rows with about 3.6× fewer updates.
- The G1 mechanism reading (bank `rl-fast-volume-g1-mechanism-20261203`) reports these numbers separately.
- **Mechanism result. Timing:** the mechanism outputs were on disk at 20:17 EST. The first commit to carry the criterion
  above is 1ff0a576, at 20:19, so it cannot be shown to precede the result. The pre-statement of which way each reading
  would move is the bank's `PREDICTIONS.md`, written at 19:40 EST before any G1 forward (sha256 `7b55f98e…`, in
  `PREDICTIONS.sha256`). The criterion above is left unchanged. The reading was taken before G1's match and does not
  prejudge it.
  - On the pool_G3 hold-out, G1 − SL policy KL is −.077 against L3 − SL −.132, so G1 − L3 = +.055 [+.047, +.063]. On
    this instrument the move is *smaller*, which is the contradicting direction.
  - Caveat, raised AFTER seeing the result: this hold-out's target is a lineage net's rescaled search, and G1 trained
    on the SL base's no-rescale retarget, so it is not a neutral ruler for G1.
  - On the neutral rulers G1 is not resolved from L3:
    - deep-SF argmax regret: G1 − SL −1.7 [−4.8, +1.1] cp, L3 − SL −5.9 [−10.4, −2.0];
    - KL to the SL base's own 64-sim search: −.040 vs −.036.
  - In G1's favour: sibling ordering against deep SF moves +.0059 [+.0027, +.0095] for G1 − SL, against +.0021
    [−.0008, +.0053] for L3 − SL.
  - Value: a base-rate shift. G1's raw P(draw) is .419 predicted against .499 realised on stock rows, and .351 against
    .354 on fast rows. Its decided recal (b +.51) restores the stock rate.
  - G1 has more distinct games than one stock generation (317k vs about 28k), but not more stored rows (about 2.5M vs
    2.7–2.85M). It has far fewer rows and updates than L3 (8.71M rows, 17,023 updates).
  - The match stays the deciding read.
  - Bank: `~/chess-artifacts/operations/rl-fast-volume-g1-mechanism-20261203/g1_mechanism.md`, with `SHA256SUMS`
    [`36affcc2`].

## Bank

Bank: `~/chess-artifacts/operations/rl-fit-probe/` (new; prefix `FP/`). It contains:

| File | Role |
|---|---|
| `fit_probe.py` | the driver |
| `fp_analyze.py` | the readout: the rule below, applied to the frozen per-row observations |
| `launch_fp.sh` | the launcher |
| `gpu_guard_fp.sh` | the guard |
| `gpu_scan.sh` | the same pinned copy every bank uses |
| `test/harness_fp.sh` | the CPU harness (results in `results/`) |
| `test/test_fp_analyze.py` | synthetic cases for the readout's rule |
| `README.md` | the operator's steps |
| `SHA256SUMS` [`5f721cdb`] | pins the files above |

Read only:
- `rl-gen3-from-ro/run/rt_pool` (pool_G3's no-rescale retarget) and `pool_G3`;
- the SL base;
- the pin worktree `d08b03adb`.

The trainer is not modified.

## Question

[Lineage readings 4 and 5](2026-12-01-rl-lineage-mechanism-readings.md) found:
- A trained net's KL to the SL base's 64-sim target is about 0.28–0.32.
- The search-seed noise floor is g ≈ 0.040 [0.034, 0.047], leaving about 0.24–0.28 above it.
- One generation closes about 0.04 of that, and later generations close nothing. (Correction, 12-03: the 0.04 is L3's,
  and L3 trained on the four-pool union, 8.71M rows and 17,023 updates, not one generation.)

The trainer review (`~/chess-artifacts/review-trainer-20261201/README.md` [`631225cc`]) adds two findings:
- **The policy gradient's signal share falls with lineage depth.** At batch 512 it is about 10 / 25 / 47 % by param
  group at kC, the parent of RO (`out/e8_kCbaked.json` [`897162dc`]). At G3's parent, RO, it is 4 % in one group and
  undetectable in the others (`out/e5_parent.json` [`4bb57b55`]).
- **Weights move about 1 % per generation, mostly as a random walk** (`out/e1.json` [`6b593a4f`]).

The probe's weight-movement and segment-cosine logs test the second finding directly. Optional arm D (below) tests the
first.

The question is which of two explanations holds:
- **(A) Data-limited.** The net fits its training rows, but the gain does not generalise to new positions. The remedy
  would be far more distinct positions.
- **(B) Learner-limited.** The net cannot fit even its training rows at these settings, through capacity or
  optimisation.

## Design (one GPU run, about 40 minutes, no new games)

**Rows.**
- Init: the SL base, `sl_base.pt` `a39f900c…`, checked by sha256.
- Train subset: **N = 100,000** trainable rows of `rt_pool`, drawn uniformly over the whole pool. Hold-out games are
  excluded by the pin's own `holdout_mask` at 0.05.
- Targets: the no-rescale policy target and outcome-only value, which is G3's recipe.
- **E = 12 exact epochs.** The driver's `EpochSampler` serves a fresh seeded permutation of the subset each epoch, taking
  batches consecutively across permutation boundaries. Each eval logs the realised min / max / mean presentation count.
  That is 2,344 updates at batch 512. Epoch boundaries fall between updates (N / 512 = 195.3), so the "end of epoch 1"
  eval at update 195 has served 99,840 rows: 160 of the 100,000 rows (0.16 %) are not yet seen and none is seen twice.
  Later boundaries are off by the same fraction of a batch. That is negligible next to the rule's margins.
  (Round 1 of this record used `--sample-with-replacement`. Under that sampler, at the "end of epoch 1" 36.8 % of rows
  were unseen and 26.4 % had been seen twice or more, so "epoch" did not mean what the rule assumed.)

**Arms.** All arms use the same rows, seed (2026120201), sampler order and eval sets.

| Arm | Learning rate | Loss | When it runs |
|---|---|---|---|
| A | the floor: `--lr 3e-6`, group 0 at 20× = 6e-5 (the init checkpoint's matrix multiplier), flat | standard | always |
| B | the LR re-raise L3 schedule's peak, held flat: 9e-6 / 1.8e-4 | standard | always |
| C | arm A's floor | policy only (`--w-wdl 0`), removing value/policy interference | only if A + B together took < 28 minutes of wall |
| D (optional) | arm A's floor, **from RO_baked** (`40b5117d…`, sha-checked; RO generated pool_G3's games and never trained on them) | standard | only if the arms already run took < 40 minutes (their `DONE` seconds); decided once |

Arm D is the same fixed-subset fit from a deep-lineage net, where the review reports the policy signal gone. It gets its
own reading by the same per-arm conditions. It does not enter the A/B reading. Arm D's KL levels are not
comparable with A and B: its targets come from RO's own search, so they sit at a different distance from its init. If RO can still fit the fixed subset, the
vanishing signal is about target or batch noise, not capacity.

All other train flags are G3's train-manifest settings: aurora, init-checkpoint optimizer hparams, fresh optimizer state,
mirror 0.5, no KL anchor, no SL mix.

**Instrument** (`fit_probe.py`): an eval at update 0, at 4 evenly spaced points inside epoch 1, and at every epoch
boundary, on two fixed sets.

| Set | Rows | Target |
|---|---|---|
| `train_eval` | the first 2,500 rows of a fixed seeded permutation of the subset: rows the net trains on | — |
| `holdout` | lineage reading 4's exact rows: pool_G3's game-level hold-out under the global stride 55, 2,545 rows / 1,350 games, read from `rt_pool` | the no-rescale target (reading 4 scored the stored target) |

Each eval records, for each set:
- policy KL(target‖net) = CE − H(target);
- policy CE and entropy;
- raw outcome NLL;
- outcome-refit NLL, cross-fitted by game parity on reading 4's (T, b) grid.

Each eval line also records:
- the realised lr per param group, the losses since the last eval, and `torch.cuda.max_memory_reserved`;
- **weight movement:** ‖w − w0‖ / ‖w0‖ per optimizer param group, and the cosine between successive displacement
  segments (w_k − w_{k−1}) and (w_{k−1} − w_{k−2}), overall and per group. These show whether 12 epochs move the net
  coherently or as a random walk; the trainer review measured a 0.15–0.18 cosine between half-run displacements in one
  generation.

**Frozen observations.** At every eval, the driver banks the per-row values of both sets with their game ids in
`run/<arm>/evals/u<update>.npz`: policy CE, target entropy, policy entropy, raw and refit outcome NLL. The readout
(`fp_analyze.py`) re-analyses these and never re-runs the probe.

**The driver is built from the pin's own trainer pieces.** Its pieces:
- `simple_rl_loop`'s `run` parser and `train_settings`, so the optimizer hparams resolve from the init checkpoint
  exactly as in a generation;
- `holdout_mask`, `gather_rows` (as the check on the lazy reader), `prepare_targets`, `build_trainer`,
  `check_built_split`, `load_weights`, and `settings.validate()`;
- `trainer.train_steps` in chunks between evals, fed by the driver's `EpochSampler`. That sampler exposes the same
  interface the trainer reads from `WindowSampler`.

Why a driver: the pin trainer's `--presentations` is capped at 2 and counts presentations across generations, not
epochs. Its `--snapshot-updates` applies only to the exact-once schedule. A periodic eval inside one phase therefore
needs a driver, but no trainer change. The 2026-11-26 "same rows twice" control instead copied the pool twice and
trained exact-once (`rl-run1-volume-control/prelaunch/pool_collect.py`). At E = 12 that would mean 12 copies of the
shards on disk, which is why this probe does not use it.

## Pre-committed readings

**Sign convention.** Every Δ is (value at the window start) − (value at the window end). **Positive means the KL fell,
an improvement.**

**Quantities.** All are in nats of policy KL(target‖net) = CE − H(target) against the no-rescale training target, per
row, on `has_policy` rows.
- ΔT = mean KL on the 2,500 `train_eval` rows at the end of epoch 1 minus the same at the end of the run, paired by row.
- ΔH = the same on the 2,545 hold-out rows.
- Intervals: 95 % game-clustered bootstrap, 2,000 draws, seed 20261202. The train-eval and hold-out games are disjoint
  (asserted in the preflight), so each draw resamples the two sets' games independently, and ΔT − ΔH uses the same draw.
- Everything is computed by `fp_analyze.py` from the frozen per-row observations.

**The window starts at the end of epoch 1, not at update 0.** This is a stated deviation from the brief. From the SL
base, epoch 1 alone was expected to move both sets by an amount comparable to reading 4's SL→W −0.13 on this hold-out,
so whole-run thresholds could not be read. (Correction, 12-03: this text first called that "a generation's worth". W
is union-trained, 8.71M rows and 17,023 updates, not one generation.) With exact epochs, the end of epoch 1 is the state in which every row has been
seen exactly once.

| Reading | Rule, on interval bounds |
|---|---|
| **(A) Data-limited** | in arm A or arm B: **LB95(ΔT) ≥ 0.02** and **LB95(ΔT − ΔH) > 0.03** and **UB95(ΔH) < 0.01**. The train rows improve, and keep improving beyond the hold-out, which does not improve by 0.01. A worsening hold-out (overfitting) counts as (A). |
| **(B) Learner-limited** | in **both** arms A and B: **−0.02 < LB95(ΔT)** and **UB95(ΔT) < 0.02** (train flat, neither improving nor worsening), **and LB95(ΔH) > −0.01** (the hold-out does not worsen), **and** a large residual remains: mean KL_train(end) > 0.5 × mean KL_train(update 0), and LB95(KL_train(end)) > 0.08. |
| **Mixed** | anything else: report the curves; no reading. This includes "already fitted" (ΔT small with a small residual), both sets improving equally, train flat with the hold-out worsening, joint deterioration, and a split case (one arm meets (B) while the higher-LR arm's train KL rises). |

(A) and (B) are exclusive on interval bounds: (A) needs LB95(ΔT) ≥ 0.02, (B) needs UB95(ΔT) < 0.02.

**Test of the rule** (`test/test_fp_analyze.py`; synthetic per-row data with 300 + 300 rows over 60 + 60 games, run
through `fp_analyze.py` end to end). All six cases read as expected
(`~/chess-artifacts/operations/rl-fit-probe/results/test_fp_analyze.txt` [`e24543b2`]):

| Case | Expected reading |
|---|---|
| overfit | A |
| no fit, large residual | B |
| already fitted | mixed |
| both improving equally | mixed |
| train flat, hold-out worse | mixed |
| joint deterioration | mixed |

Two mutants were caught:
- dropping LB95(ΔT) ≥ 0.02 from (A) turns "train flat, hold-out worse" and "joint deterioration" into A;
- dropping LB95(ΔH) > −0.01 from (B) turns "train flat, hold-out worse" into B.

**Margins.** In reading 4, a paired policy-CE difference on about 2,500 rows / 1,350 games had a CI half-width of
0.003–0.006, and generation-sized held-out moves were 0.08–0.16 in first generations and up to about 0.005 later.
0.01 is about 2 CI half-widths. The (A) margin of 0.03 and the (B) band of ±0.02 are each several half-widths, and both
are far below a first-generation move.

**The residual level in (B), with its provenance.** 0.08 is 2 × g. g ≈ 0.040 [0.034, 0.047] is the only search-seed
noise estimate available, and it was measured on the SL base's search (rescaled R64n, seeds 1 and 2) on the 2,433 audit
rows, not on these no-rescale targets, whose own seed variability is unknown. It sets a level, not a floor: a predictor
of the seed-averaged target can score below the between-seed KL without fitting any seed's noise, so nothing is
inferred from train KL falling below g. Round 1's memorisation claim is withdrawn.

**Secondary numbers, reported and not deciding:**
- the change in the train − hold-out KL gap from update 0 to the end, and from update 0 to the end of epoch 1, each with
  its interval;
- refit value NLL changes on both sets;
- arm C;
- the weight-movement lines.

**What each reading implies for the next step.** Neither next step is tested here.
- **(A)** The next lever is **more distinct stored positions per generation**, not more games. That is cheap under the
  fast/stored split.
- **(B)** The limit is the learner. The candidates are a higher LR over a longer horizon with a replay window, or a
  larger net.

## Gates (in `launch_fp.sh`, each a refusal or a HOLD file)

**Inputs.**
- `FP_GO` must exist and be non-empty (exit 90).
- Any `HOLD_*` or `STOP` file refuses (exit 81).
- `CUDA_VISIBLE_DEVICES` must be unset or non-empty (exit 94).
- Every bank file must match `SHA256SUMS` (exit 93).
- The pin worktree must be clean at `d08b03adb` (exit 96 / 97).
- The init net must be the SL base by sha256 (exit 92).
- An interrupted step directory refuses until it is moved aside (exit 87).

**Guard.** `gpu_guard_fp.sh` is `rl-sibling-compact/gpu_guard_sc.sh` with three changes:
1. the stage is `fp`, with the release line `fp idle_mib=<MiB> <ISO>` in `FP/GPU_RELEASED_BY_OPERATOR`;
2. the bank is this one;
3. it also locks the sibling-compact bank's launch lock on fd 12, exclusively, whenever that file exists.

It keeps sc's exclusive lock on the fast-volume bank. It therefore refuses while either launcher holds its lock. It
re-guards between arms. The idle rule is unchanged: cap 6,144 MiB, band −512 / +1,536, utilisation < 20 %.

**Preflight** (`preflight.json`; a failure exits before any training):
- `rt_pool`'s shards carry pool_G3's game ids and ply indices, shard by shard;
- the pin's `holdout_mask` equals `is_holdout_game(·, 0.05)` row by row;
- the lazy reader equals the pin's `gather_rows` on the first shard;
- the train subset and the hold-out share no game.

The driver also calls `settings.validate()` and `check_built_split`: the built optimizer groups must hold the init
checkpoint's parameters, group by group.

**Memory smoke** (GPU): arm A's flags on 1,536 rows for 3 updates, with an eval after each update (4 evals including
update 0). The memory gate and the smoke's lr check are keyed on their own marker, `run/smoke_gate.ok`. A launcher
killed after `smoke/DONE` therefore still runs the gate on relaunch.
- Every per-eval `max_memory_reserved` must be ≤ 24 GiB, else `HOLD_MEM`.
- The training shapes are a standard generation's: batch 512, the same model. The banked standard-generation smoke
  peaked at 15.07 / 16.96 / 16.96 GiB per update (`~/chess-artifacts/operations/rl-lr-reraise/run/smoke_mem_L3.json`
  [`3cf32b71`]).
- The smoke also covers the eval forwards the driver adds (batch 256, no grad), which a CPU harness cannot measure.

**Take-effect, from the consumer** (`lrchk_<arm>.json`, else `HOLD_LR`): at the first eval after update 0, the
trainer's own `opt.param_groups` lr values must be exactly {lr, 20·lr} for the arm, to a relative 1e-6.

For arm C, `settings.json` records the resolved `w_wdl` 0, and the losses dict on every curve line is the trainer's own.

**Relaunch behaviour:**
- `FP_DONE` present means exit 0 at once.
- The arm C decision is taken once, from A's and B's own recorded seconds (their `DONE` files), and is respected by any
  relaunch (`C_SKIPPED`).
- `README.md`'s release step REPLACES the `fp` line. The guard reads the first `fp` line, so an appended re-release
  would be silently ignored.

## CPU harness

`test/harness_fp.sh` uses a fake HOME and an empty `CUDA_VISIBLE_DEVICES`, so it never reaches the GPU.

Launcher cases, each refusing before the guard is sourced:
- no `FP_GO` → 90;
- a HOLD file → 81;
- CUDA hidden → 94.

Driver case: `fit_probe.py` on `--device cpu` with **2,000 rows** (the reviewer's reversed-row-order mutant survives at
64 rows and is caught at 2,000), batch 16, 2 updates and 40 hold-out rows, which exercises the preflight, the loading,
the eval and the curve.

A fifth case checks that:
- the preflight flags are all true;
- the per-row eval files carry matching row and game-id lengths;
- the exact-epoch sampler's presentation counts differ by at most 1;
- the weight displacement is logged and non-zero.

**Result, round 2 (12-01, after the exact-epoch sampler and per-row banking; the driver is unchanged by round 3; round 3's launcher was re-checked by hand against the refusal paths: 90, 81 and 94, plus `FP_DONE` → exit 0): 5 of 5 pass**
(`~/chess-artifacts/operations/rl-fit-probe/results/harness_summary.txt` [`f1b1c90f`]).
- The preflight is all true, including game disjointness
  (`~/chess-artifacts/operations/rl-fit-probe/results/harness_preflight.json` [`282bf77d`]).
- Presentation counts differed by at most 1, and the segment cosine was logged (0.51 over 2 CPU updates).
- The recorded lr per group was [6e-5, 3e-6, 3e-6, 3e-6].
- **Mutant** (the lazy reader returns each shard's rows in reverse order): the driver refuses at the preflight,
  `lazy_equals_gather_rows_first_shard` false, exit 1
  (`~/chess-artifacts/operations/rl-fit-probe/results/mutant_reversed_rows_preflight.json` [`08f35ecc`]).
- `fp_analyze.py` was exercised on a copy of the harness output relabelled as arms A and B (CPU, not banked). It
  produced every field.
- Round 1's results are kept in `results/round1/`.

**Row loading.** The driver reads rows lazily (`lazy_gather`). The pin's `gather_rows` loads every touched shard eagerly
and validates it in full: the first harness attempt spent more than 25 minutes of CPU in it over pool_G3's 144 shards
before it was stopped. To keep a check on the lazy reader, the preflight compares it with `gather_rows` on one shard and
refuses on any difference. Loading happens before the trainer is built, so the GPU is not allocated while rows load.

## Cost and recovery

**Cost.** The 2026-11-26 control measured 3.73 updates/s at batch 512. At that rate one arm is about 10.5 minutes of
training plus 17 evals of about 5,000 forward rows each. Three arms come to about 40 minutes, and arm D adds about 13 minutes when it runs.

**Recovery.** There is nothing to recover. No live state, pool or other bank is written; the outputs are
`FP/run/<arm>/{curve.jsonl, evals/, settings.json, preflight.json, DONE}`, `FP/run/readout.json` and the launcher's
logs.

**After the run.** `python3 fp_analyze.py run run/readout.json` (CPU) applies the rule; the curves are read against it and the verdict is recorded in this file, in the same
session as the readout.
