# RL: sibling-ordering term on fast-volume G1's rows, compact plan store (registered, not launched)

Bank `~/chess-artifacts/operations/rl-sibling-compact/` (prefix `SC/`): `launch_sc.sh`, `gpu_guard_sc.sh`,
`sc_check.py`, `README.md` (operator steps), `test/` (harness), `SHA256SUMS`. Read only: the fast-volume bank `FV/`
(`rt_G1`, G1's train record, `G1_baked.pt`, its verdict files, its launcher's definitions and tools), the L3 arm's fit,
`pool_G3`'s hold-out, `common23/`. Code: the plan store in this PR. Matches at the pin `d08b03adb`.

**Pre-launch amendment (filled 12-01 after the merge; bank v2, after the round-2 review; v1 files kept as `*.v1`):**
`TSHA = 9948b096b; launch_sc.sh 3e8cdb3fc51e4e2635e79997bf546adbb184f3999de24670749ec97822d3c92e; SHA256SUMS
c01fa91909d336d90e5f218c8e5b3377fb9fc98d3891c713ef567c22fa682d8e; LEARN_DIFF_SHA
f0c7e36dd7806c24067f742eccb4803141df1aa9d376d9f12fe13311e93002ff` (pin→9948b096b; equal to the reviewed pin→`b7dfd65ac`
diff, the merge's tree being the PR head's) — then, after the CPU and GPU pre-launch stages, the operator adds
`SEALED.json <sha256>, W = <value>` on this line before `SC_GO_TRAIN`.

**Up front:** if the deep-SF ordering reading improves but the 64-sim match does not resolve, the result is reported as
**"value head improved, strength not resolved"**. It is not a strength claim and not a failure of the idea.

## Question and design (one variable)

Does a sibling-ordering value term, trained on the search's ≥ 2-visit root children, make fast-volume G1 stronger at
64 sims?
- **Arm S**: G1's exact recipe plus the term. Same init (SL base), same `rt_G1` rows each once, same seed and order,
  L3 cosine-phase from 9e-6, outcome-only value, no-rescale policy target, then the same recalibration procedure (fit
  vs the SL base, baked). Term flags: `--sibling-loss order --sibling-order-margin 0.0556 --sibling-order-min-dq 0.0203
  --sibling-unit pairs --sibling-rows 128 --sibling-chunk-pairs 64 --w-sibling W --sibling-dir $SC/store`.
- **W**: the step-0 share rule at s = 0.50, measured on G1's recipe at the SL base before launch
  (`sibling_store_probe.py share`, CPU, the first 16 updates of the real plan): w = s/(1−s) × mean‖g_WDL(value_wdl)‖ /
  mean‖g_term(w=1)(value_wdl)‖, to **2 significant figures**, with the per-batch ratio's spread (min, median, max, CV)
  recorded in `share.json` and sealed with it in `run/SEALED.json`. The launcher reads W from those files, never typed.
  **A ratio that rounds to 0** exits 4 with no W: `HOLD_W`, the launch is refused and this record is amended.
- **Control**: fast-volume G1 itself, not retrained: `FV/run/G1_baked.pt` by sha256, recorded by the launcher, which
  refuses unless G1's verdict files `FV/run/decision_1.json` and `FV/run/contrast_G1_SL.json` exist.

## Deciding yardstick and rule (pre-committed)

- **Yardstick**: S_baked vs G1_baked at 64 sims, seat-balanced, 6,400 games per seat (12,800), on the proof's openings
  with look seed 2026120101. It uses fv's own `vs` / `contrast_fv.py` (`SC/contrast_S_G1.json → E_arm.elo_ci95`).
- **Rule**: **better** iff LB95 > 0; **damage** iff UB95 < 0; otherwise **not resolved**.
- **Mechanism readings, beside the verdict, not deciding** (S, G1, SL base; revision 7's instruments at the pin, by
  sha256): value-head ordering accuracy vs deep SF 8M on the 2,433 leak-free rl-audit rows (38,705 clear+ pairs), each
  net minus G1 paired by pair, 2,000 game-clustered resamples; 1-ply value regret (`scripts/value_regret.py`, frozen
  set); raw-policy deep-SF regret.
- **Take-effect, from the consumer** (VOID on a miss): S's `metrics.json → summary.sibling` shows pairs > 0 on every
  update, `active_pairs` and `child_positions` counted, `chunk_pairs` 64, w = W and `sidecars.source` =
  `simple_rl_sibling_plan_store`; and S's train-manifest settings equal G1's except `w_sibling` and `sibling_*`.

## Code: the compact store, and why this form

`--plan-store` (`scripts/simple_rl_sibling_pairs.py`) writes design **(iv)**.
- **What it writes**: only the pairs the term reads in this single exact-once phase, in plan order: one Blosc/zstd
  blob per update (about 254 pairs) plus one for the hold-out probe (`simple_rl/sibling_store.py` reader,
  `sibling_store_build.py` builder). The reader maps update i to blob i; a resume needs nothing new.
- **Why (iv) and not (ii)**: (iv) is the smaller reviewed surface. Its builder reuses the materialiser's pass 1 and
  encoder unchanged. Its reader is a decompress, and nothing in the training process encodes boards or switches the
  repetition-plane regime. (ii) would put game replay and C encoding (about 500 children per step) inside the training
  step, plus a process-global encoder regime in the trainer.
- **The cost of (iv)** is that a store fits ONE plan. The trainer therefore refuses it unless the plan digest
  (sha256 of every batch's row keys in served order) computed from the trainer's OWN sampler equals the store's. It
  also refuses a different collect, hold-out split, `--sibling-rows`, unit, a partial store or a changed file. It then
  re-derives every update's pair range from its own batches.
- **Oracle**: `tests/test_simple_rl_sibling_store.py` trains the same phase through `train_generation` from the raw
  sidecar and from the store. Every child tensor, dq and min-visits value of every step and of the probe is
  byte-equal, and the weights are bit-identical. Mutant "the replay never rewinds within a game" fails it (call 2
  differs). A resume test kills the store phase after its snapshot and resumes: the same child bytes per call and
  bit-identical weights (mutant "a sequential reader that counts updates instead of reading the ids" fails only it).
  Real data (12-01, CPU, not banked): a 40-update store of the pilot collect (bridged moves) vs the banked
  pilot v2 sidecar, by row key: 11,162 pairs (10,138 trained + 1,024 probe), 0 mismatches; 61× smaller than raw.
- **Unchanged**: the raw sidecar path and `--w-sibling 0` (the store is reached only inside `build_sibling_term`). No
  new `TrainerConfig` or `TrainSettings` field.

**Train-sha / match-sha split.** S trains at `TSHA` (the merge commit; the train worktree, extensions rebuilt there);
fits, bakes, arenas and instruments run at the pin `d08b03adb`, as G1's did. The match cannot see training-side code:
arenas load only the baked `.pt` files through the pin's `arena_standard.py`, model and encoder. The training side is
checked from a real **train-only import closure**: `share` (P3) records every repo file loaded after it has built the
phase with the training constructor and stepped it (`repo_modules`); `sc_check.py codecheck` adds the whole
`simple_rl/` package, `scripts/simple_rl_loop.py` and the GPU gate, and refuses (`HOLD_CODE`) unless pin→`TSHA` differs
only in `simple_rl/learn.py` (its diff sha256 must equal the reviewed `LEARN_DIFF_SHA`), `simple_rl/sibling_store{,_build}.py`,
`inference.py` and `utils/gpu_entry_points.py`, with no `.c`/`.h`/`.pyx`/`setup.py` change. **`inference.py` IS in the
closure** (`rep_fix.apply` → `mcts/__init__` → `mcts/gumbel.py`; an earlier draft said otherwise). Its pin→main change
is forward-size tracing gated on `CAE_BATCH_TRACE` (off unless set; training builds no evaluator); the launcher refuses
to start with `CAE_BATCH_TRACE` or `CAE_BUCKET_HIST` set. The same change also threads an optional `live_rows` count
through the `DirectGPUEvaluator` / `AOTEvaluator` / `SlotBroker` entries, read only by that trace and histogram; it is
equally inert for training, which constructs none of them (`run --collect-from` reuses `rt_G1` via `reference_collect`,
never `collect_generation`, the only `simple_rl/` path that builds an evaluator; `--no-eval` plays no arena). On the tiny fixture the closure is 93 files, and pin→head
differs in exactly `inference.py`, `learn.py`, `sibling_store.py`. Snapshot command (any phase, CPU):
`CUDA_VISIBLE_DEVICES= PYTHONPATH=. $PY scripts/sibling_store_probe.py share OUT.json 1 INIT RUN -- <run flags>
--w-sibling 1 ...` → `OUT.json → repo_modules`.

## Launch (`SC/README.md` has the operator's commands)

`launch_sc.sh cpu` (CUDA_VISIBLE_DEVICES set and empty; may run while the proof holds the GPU): P1 store
(`--plan-store`, run seed 2026113041 = G1's `SEED_C1`, batch 512, rows 128, pair seed 0, hold-out 0.05), P2 leakage
(`sc_check.py leak`: audit game ids vs `rt_G1`'s, and audit inputs vs its row `x_hash`; both 0 else `HOLD_LEAK`), P3 W,
codecheck, `presame` (S's train arguments resolved by the train worktree's own `train_settings`, diffed against G1's
train-manifest settings before any GPU work; only the term may differ, else `HOLD_TRAIN_CHECK`). `launch_sc.sh` (GPU,
under `gpu_guard_sc.sh` = `gpu_guard_fv.sh` [417ff6c1] with stage `sc`, this bank, and fv's launch lock locked
EXCLUSIVELY, so a fast-volume relaunch refuses while it runs: run it only after `FV_DONE` or with fast-volume parked;
idle rule unchanged: cap 6,144, band −512/+1,536, utilisation < 20 %): the CPU steps if not done,
P4 3-update smoke and P5 50 updates (`sibling_store_probe.py steps`: per-update peaks; `HOLD_MEM` if peak reserved >
0.85 × total, `HOLD_COST` if the P5 median step > 1.5 s; the consumer's own w and pairs every update), codecheck again
on the union of the CPU and GPU import closures, then `seal`, then `presame` again at the sealed W. It
trains only once `SC_GO_TRAIN` names `SEALED.json`'s sha256: `simple_rl_loop.py run --run-dir run/arm_S --collect-from
$FV/run/rt_G1 --generations 1` + G1's flags (launch_fv.sh's definitions, verbatim) + the term at the sealed W +
G1's snapshot updates, then the take-effect and same-recipe checks (`HOLD_TRAIN_CHECK`), then at the pin: lib23's fits
and bake, `recal_bounds_fv.py`, the match, `contrast_fv.py`, `sc_check.py rule` → `run/verdict.json`. It refuses unless
G1's verdict files exist, pins G1_baked / `rt_G1` / G1's train manifest by sha256 in `run/inputs.txt`, and has
GO / release / pid / exit / resume.log / HOLD_* / disk and RAM floors as launch_fv.sh. Harness `test/harness_sc.sh`
(fake HOME, `CUDA_VISIBLE_DEVICES=` empty): PASS=35 WRONG=0 (bank v2). The three mechanism readings follow `SC_DONE`.

## Confounds

1. **One strength, one seed, one generation.** The order form's share is a starting share. It decays as pairs become
   ordered, so "not resolved" cannot separate "no effect" from "too weak or inert". The counters show only whether
   the term was active.
2. **The teacher is the SL base's own 64-sim search** on fast-volume games, at about 7.6 eligible children per root
   (not full-width). A null says nothing about full-width roots, more visits or later generations.
3. **The control was trained separately**, in the proof run. S − G1 carries GPU run-to-run nondeterminism on top of
   the term. That is small against an SE of about 2.6 Elo, but not zero.
4. **Strength vs value-head quality.** An ordering gain on the deep-SF audit set without a 64-sim gain means the value
   head improved where search does not use it. The rule calls that "not resolved" (the statement up front).
5. **Audit-set leakage** against the fast-volume games is checked by P2, by game id and by exact input (`x_hash`, which
   matches only under the same encoding). A position reached with different history would not be caught.
6. **The recalibration absorbs part of S's value change.** The term moves the value head, so S's fitted T/b differs
   from G1's and the bake undoes part of the change. The procedure is G1's exactly: fit vs the SL base on `pool_G3`'s
   hold-out (fv's `COLLECT`; not `rt_G1`'s), bounds anchored on the L3 arm's fit (`anchor1` `9f862be4…`), as for G1.
7. **Pairs come only from the stored plies**: the 8 % of net turns searched at 64 sims, never the 8-sim fast plies.
8. **S's extensions are rebuilt in the train worktree**, G1's were the pin's (no native source differs; checked).

## Cost and recovery

- **CPU**: P1 scaled from the pilot check (pass 1 1,198 s per 762k rows; pass 2 about 0.25 s per update) about 65 +
  20 min for 2.49M rows and 4,860 updates; P3 (16 CPU updates, the window loaded as the trainer loads it) under 0.5 h.
- **GPU, about 4 h**: P4–P5 about 0.1, train about 1.2 (4,860 updates × about 0.85 s), fits and bake about 0.35,
  match about 2, instruments about 0.35.
- **Recovery**: S is a separate run directory and nothing deployed reads it. A crash resumes from S's snapshots; the
  store needs nothing on resume. An OOM is retried at `--sibling-chunk-pairs 32` (memory only, gradient-equivalent).
- **Disk**: about 740 B per pair at the pilot's ratio, so about 1 GB for about 1.23M pairs, on `/`.
