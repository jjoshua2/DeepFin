# RL fit probe: can the net fit a fixed set of 64-sim targets? (registered, not launched)

**Status: pre-registration. Nothing has been launched.**

**This is a DIAGNOSTIC, never a candidate net.**
- It deliberately breaks the one-use-per-row rule: the same rows are seen about 12 times.
- No arena runs and no strength claim follows.
- No net is baked or kept: the driver writes no checkpoint, and only the curves are banked.

**Run order:** only after the fast-volume proof and the sibling test (`2026-12-01-rl-sibling-compact-on-g1.md`) are done
or deliberately parked by the operator.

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
- One generation closes about 0.04 of that, and later generations close nothing.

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
base, epoch 1 alone moves both sets by about a generation's worth (reading 4: SL→W −0.13 on this hold-out), so
whole-run thresholds could not be read. With exact epochs, the end of epoch 1 is the state in which every row has been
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
