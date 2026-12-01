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
| `launch_fp.sh` | the launcher |
| `gpu_guard_fp.sh` | the guard |
| `gpu_scan.sh` | the same pinned copy every bank uses |
| `test/harness_fp.sh` | the CPU harness |
| `README.md` | the operator's steps |
| `SHA256SUMS` [`929c9192`] | pins the files above |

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
- **E = 12 epochs** through `--sample-with-replacement`. The trainer's own uniform sampler gives a mean of 12
  presentations per row, Poisson-distributed rather than exactly 12. That is 2,344 updates at batch 512.

**Arms.** All arms use the same rows, seed (2026120201), sampler order and eval sets.

| Arm | Learning rate | Loss | When it runs |
|---|---|---|---|
| A | the floor: `--lr 3e-6`, group 0 at 20× = 6e-5 (the init checkpoint's matrix multiplier), flat | standard | always |
| B | the LR re-raise L3 schedule's peak, held flat: 9e-6 / 1.8e-4 | standard | always |
| C | arm A's floor | policy only (`--w-wdl 0`), removing value/policy interference | only if A + B together took < 28 minutes of wall |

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

Each eval line also records the realised lr per param group, the losses since the last eval, and
`torch.cuda.max_memory_reserved`.

**The driver is built from the pin's own trainer pieces.** Its pieces:
- `simple_rl_loop`'s `run` parser and `train_settings`, so the optimizer hparams resolve from the init checkpoint
  exactly as in a generation;
- `holdout_mask`, `gather_rows`, `prepare_targets`, `build_trainer`, `load_weights`, `WindowSampler`;
- `trainer.train_steps` in chunks between evals.

Why a driver: the pin trainer's `--presentations` is capped at 2 and counts presentations across generations, not
epochs. Its `--snapshot-updates` applies only to the exact-once schedule. A periodic eval inside one phase therefore
needs a driver, but no trainer change. The 2026-11-26 "same rows twice" control instead copied the pool twice and
trained exact-once (`rl-run1-volume-control/prelaunch/pool_collect.py`). At E = 12 that would mean 12 copies of the
shards on disk, which is why this probe does not use it.

## Pre-committed readings

All differences are in nats of policy KL against the no-rescale training target, measured on the 2,500-row eval sets.
- ΔT = KL_train(end of epoch 1) − KL_train(end).
- ΔH = the same on `holdout`.
- Positive means the KL fell.

**The window starts at the end of epoch 1, not at update 0.** This is a stated deviation from the brief, which measured
over the whole run. From the SL base, epoch 1 alone will move both sets by about a generation's worth: reading 4 found
SL→W −0.13 on this hold-out. A whole-run "train falls < 0.02" could therefore never fire, and a whole-run
"held-out within ±0.01" could never hold. End of epoch 1 is each row's first presentation, the one-use state.

| Reading | Rule |
|---|---|
| **(A) Data-limited** | in arm A or arm B: ΔT − ΔH > 0.05 **and** \|ΔH\| ≤ 0.01. The net keeps fitting its own rows while new positions do not move. |
| **(B) Learner-limited** | ΔT < 0.02 in **both** arms A and B. Repeated presentations do not move even the training rows. |
| **Mixed** | anything else: report the curves; no reading. |

Margins come from reading 4's paired policy-CE intervals on about 2,500 rows / 1,350 games, whose half-widths were
0.003–0.006. So ±0.01 is about 2 half-widths, 0.02 about 4 and 0.05 about 10.

Arm C and the value columns (raw and refit NLL on both sets) are reported beside the rule. They do not decide it.

**Reference level, descriptive only.** g ≈ 0.040 [0.034, 0.047] is the only noise-floor estimate available. It was
measured on the SL base's search (rescaled R64n, seeds 1 and 2) on the 2,433 audit rows, not on these targets: the
no-rescale target has one search seed per row, so its own floor cannot be estimated here. If `train_eval` KL falls well
below about g, it is fitting search-seed noise, which is memorisation; the curves will show whether that happens.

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
- the pin's `holdout_mask` equals `is_holdout_game(·, 0.05)` row by row.

**Memory smoke** (GPU): arm A's flags on 1,536 rows for 3 updates, with an eval after each update (4 evals including
update 0).
- Every per-eval `max_memory_reserved` must be ≤ 24 GiB, else `HOLD_MEM`.
- The training shapes are a standard generation's: batch 512, the same model. The banked standard-generation smoke
  peaked at 15.07 / 16.96 / 16.96 GiB per update (`~/chess-artifacts/operations/rl-lr-reraise/run/smoke_mem_L3.json`
  [`3cf32b71`]).
- The smoke also covers the eval forwards the driver adds (batch 256, no grad), which a CPU harness cannot measure.

**Take-effect, from the consumer** (`lrchk_<arm>.json`, else `HOLD_LR`): at the first eval after update 0, the
trainer's own `opt.param_groups` lr values must be exactly {lr, 20·lr} for the arm, to a relative 1e-6.

For arm C, `settings.json` records the resolved `w_wdl` 0, and the losses dict on every curve line is the trainer's own.

## CPU harness

`test/harness_fp.sh` uses a fake HOME and an empty `CUDA_VISIBLE_DEVICES`, so it never reaches the GPU.

Launcher cases, each refusing before the guard is sourced:
- no `FP_GO` → 90;
- a HOLD file → 81;
- CUDA hidden → 94.

Driver case: `fit_probe.py` on `--device cpu` with 64 rows, batch 16, 2 updates and 40 hold-out rows, which exercises
the preflight, the loading, the eval and the curve.

**Result (12-01): 4 of 4 pass** (`~/chess-artifacts/operations/rl-fit-probe/results/harness_summary.txt` [`435fdedb`]).
- The driver's preflight is all true: `rt_pool` matches pool_G3 shard by shard, the hold-out rule matches row by row,
  and the lazy reader equals the pin's `gather_rows` on the first shard
  (`~/chess-artifacts/operations/rl-fit-probe/results/harness_preflight.json` [`5546af45`]).
- The recorded lr per group was [6e-5, 3e-6, 3e-6, 3e-6], which is what the take-effect check expects.

**Row loading.** The driver reads rows lazily (`lazy_gather`). The pin's `gather_rows` loads every touched shard eagerly
and validates it in full: the first harness attempt spent more than 25 minutes of CPU in it over pool_G3's 144 shards
before it was stopped. To keep a check on the lazy reader, the preflight compares it with `gather_rows` on one shard and
refuses on any difference. Loading happens before the trainer is built, so the GPU is not allocated while rows load.

## Cost and recovery

**Cost.** The 2026-11-26 control measured 3.73 updates/s at batch 512. At that rate one arm is about 10.5 minutes of
training plus 17 evals of about 5,000 forward rows each. Three arms come to about 40 minutes.

**Recovery.** There is nothing to recover. No live state, pool or other bank is written; the outputs are
`FP/run/<arm>/{curve.jsonl, settings.json, preflight.json, DONE}` and the launcher's logs.

**After the run.** The curves are read against the rule above and the verdict is recorded in this file, in the same
session as the readout.
