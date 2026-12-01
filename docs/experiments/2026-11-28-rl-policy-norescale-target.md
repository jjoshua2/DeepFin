# RL: no-rescale policy target, one generation from kC on banked pool_C (read 11-28: RO − O +3.93 [−1.81, +9.67], not resolved at 16,000 games per arm; RO vs kC +5.54 [+1.20, +9.87])

Bank: `~/chess-artifacts/operations/rl-policy-norescale/` (new). Read only: phase B's `pool_C`, the value follow-up
bank (`common23/`, `seat_state_v.py`, Step 2's arm O and its banked games), `kC_baked.pt`. Pin `d08b03adb`, the
commit every phase B and value follow-up run used.

## Why

Every trained policy so far shows a 64-sim gain none distinguishable from 0 (evidence log Table 1: each trained policy on the base's value,
P1 −3.9, F12 −15.7, Q50 +4.3 against the SL base). The offline audit (run-1 plan, "Target pricing depends on the ruler") prices the stored 64-sim target,
whose completed Q is min-max rescaled. Over 3,080 positions it shows:

| Target | Max top-1 gain over the prior, vs BT4 | vs C3 | Deep-SF regret (cp), leak-free n 2,433 |
|---|---|---|---|
| Stored 64-sim target (rescaled) | +0.7 pp | +1.4 | 22.8 |
| The same 64-sim search, rebuilt without the rescale | **+3.7** | **+4.4** | 23.2 |

Sources: evidence log 11-20 pre-screen and 11-21 deep-SF rows.

- On the independent raw-policy rulers, the no-rescale target carries five times the stored target's headroom.
- On deep SF the two are on par.
- The policy-target zeros readout (exploratory addendum A2) found the no-rescale target cuts cross-entropy against SF's
  best move by 0.136 [0.096, 0.182] at +1.0 [−0.6, +2.7] cp.
- The trained comparison was drafted as run-1 Stage 1 cell b512 and never run (evidence log "Candidates, not
  queued").

None of these is a strength measurement. This record is the first one.

**Hypothesis.** One generation from kC, trained on pool_C's rows with the no-rescale policy target and everything else
equal to the value follow-up's Step 2 arm O, plays better at 64 sims than O.

## Design: one variable, the policy target

**Control: Step 2's arm O.** File `step2/O_baked.pt` (`b17c290e…`):
- start `kC_baked.pt` (`c48a7b2c…`);
- pool_C, 2,648,696 trainable rows used once, 5,174 updates;
- phase B's `TRAIN` flags (lr 3e-6 flat, batch 512, Aurora, optimizer hparams from kC, fresh state, holdout 0.05,
  mirror 0.5);
- value target outcome only (`--value-outcome-weight 1 --value-search-weight 0`);
- seed 2026112703, so train seed `seed_for(2026112703, "train", 1)`;
- recalibrated with `fit_value_recal.py` on pool_C's collect, phase B's bounds, baked;
- 0 max-plies draws in its full-net seats.

Its recipe is read from its banked manifests. `O_INPUTS.sha256` pins them: train manifest, metrics, `presented.npz`,
collect reference, `O_baked.pt`, and its look-1 games at 64, 16 and 1 sims.

**Arm RO.** Identical to O in every field except the policy target:
- **The rebuild.** pool_C's stored target is rebuilt WITHOUT the rescale from each row's own root statistics
  (`root_log_prior`, `root_child_q`, `root_child_visits`, `root_net_value`), using `scripts/simple_rl_loop.py
  retarget --source-run-dir <pool_C> --generation 1 --out-run-dir run/rt_pool --no-target-q-rescale`
  (`chess_anti_engine/simple_rl/retarget.py` at the pin, sha256 pinned).
- **The trainer.** It gets the same flags as O, plus `--no-target-q-rescale`. The trainer requires that flag:
  `precheck_source` refuses an arm whose collect settings differ from the source's, and the retarget's sealed settings
  state `target_q_rescale: false`.
- **Recalibration.** RO's own value fit, on pool_C's collect exactly as O's.

**What retarget does to pool_C, checked here.** A CPU scan of all 141 shards (numpy + zarr, no torch) found:

| Rows | Count |
|---|---|
| All rows | 2,785,627 |
| Policy rows | 2,785,627 |
| With root statistics (target rebuilt) | 2,752,092 |
| Solved roots without statistics (one-hot, kept unchanged) | 33,535 |
| Tablebase overrides | 0 |
| Rows that would make the retarget refuse | **0** |

pool_C is a sealed pooled collect, not a reference collect. It has a sealed `gen_0000`, so `retarget` accepts it as a
source.

**Row identity carries over.**
- Every array except `policy_target` is copied, including `game_id`, `wdl_target`, `search_wdl` and `x`.
- The learner's holdout is `sha256("holdout:<game_id>")` (`is_holdout_game`) and its order seed is
  `seed_for(seed, "train", generation)`. Neither reads the policy target.
- So RO trains on exactly O's 2,648,696 rows in O's order. The launcher **verifies** this rather than assuming it (next
  section).

### Take-effect and identity checks (each a HOLD if it fails; all before or right after training)

1. **`rtcheck`** (`rt_check.py`, numpy + zarr, about 11 min: measured at 4.5 s per shard), source pool_C vs the
   retarget, shard by shard:
   - every source array is present, and every array but `policy_target` is equal in value (NaN = NaN);
   - every `.meta.npz`, `games.jsonl` and `starts.txt` is byte-identical;
   - the total rows equal pool_C's 2,785,627;
   - the retarget's manifest states `target_q_rescale` false;
   - rows without root statistics or without a policy target are unchanged;
   - no row is a tablebase policy override (`retarget` keeps those unchanged and this check's denominator does not
     model them; pool_C has none). `rtfid` refuses on such a row too;
   - **policy targets moved by more than 1e-3 (max abs) on ≥ 25 % of the 2,752,092 rebuildable rows.**

   The 25 % floor is a vacuity guard, not a prediction. The audit's flip rates (stored 24.0 %, no-rescale 15.4 %
   top-1 flips over the prior) imply the two targets differ on far more rows than they flip. A copy that changes
   nothing fails. That failure was run on two real pool_C shards against themselves: identity checks true,
   `changed_frac` 0.0, exit 1.
2. **`rtfid`** (`rt_fidelity.py`, CPU, imports torch with `CUDA_VISIBLE_DEVICES` empty). On 300 rebuildable rows of
   every 10th shard:
   - (a) the rebuild WITH the rescale reproduces pool_C's stored target within 1e-3 on ≥ 99.9 % of rows. The pilot
     collect's audit measured 99.989 % (evidence log I6 and the policy-target-zeros row). This proves that the rebuild
     and its config, which `retarget` derives from pool_C's own manifest, are the code that made pool_C's targets.
   - (b) the rebuild WITHOUT the rescale reproduces the retarget's stored target within 1e-6 on every sampled row.
3. **`same_RO`**, after training. RO's run:
   - read the retarget (its collect reference's source manifest sha256);
   - states `target_q_rescale` false where O's states true, and its collect settings differ from O's in that key only;
   - has trainer settings equal to O's in all 65 fields;
   - has the same base and train seeds;
   - has a **`presented.npz` (2,648,696 presented row ids, in order) equal to O's**;
   - has the trainer's own observation of the target: `metrics.json` `summary.heldout_before` is kC's reading before
     any update, on the same 136,931 holdout rows. RO's `value_nll` and `policy_entropy` must equal O's within 1e-4
     (O: 0.74598, 0.90124), and its `policy_ce` must differ from O's 0.86702 by more than 1e-3, since only the
     policy target changed (#1562 review F3).

   Then `opt_RO` repeats Step 2's optimizer take-effect check (`opt_check_v.py`, outcome fraction 0.0) against phase
   B's arm_C.

## Yardstick and rule

- **Arena.** Every seat is 64 sims, seat-balanced, on paired openings (`R/openings/eval.pgn`), with T 0.1, no Gumbel
  noise, `--search-shape training`, Syzygy and max plies 600. The max-plies policy is **draw** (Amendment 1 of the
  value follow-up: `common23/run_v3_match.sh`).
- **Deciding contrast: Δ = E_RO − E_O through the common opponent kC.** It is paired by opening key and uses Step 1's
  seat-balanced estimator unchanged (slope 1600 / ln 10, z 1.96). It is computed by `contrast_rn.py`, which reuses
  `contrast_v2.py`'s orientation, header, max-plies and estimator code.

| Look | Seed | RO (per seat) | O (per seat) |
|---|---|---|---|
| 1 | 2026112721 | 1,600, new | 1,600, **Step 2's banked `fO64_1` games, read not replayed** |
| 2 | 2026112821 | 3,200, new | 3,200, new (replayed in this run) |
| 3 (extension only) | 2026112822 | 3,200 | 3,200 |

**Why O's look 1 is read, not replayed.** Evidence log #1457 says contrasts must be within one commit. Look 1 here is
on the same pin, with the same arena script, seed and game count.
- At a fixed pin, seed and game count, play is deterministic. Step 2's replayed control seat reproduced all 2,417
  games of the aborted seat move for move (value follow-up record, Step 2 verdict).
- So a replay of O's look 1 would reproduce the banked games.
- O IS replayed at the new seeds, in this run.

**Size.** After look 2 there are 9,600 games per arm. Step 2 measured a full-net arm-control correlation of about
+0.02 and a paired half-width of ±6.25 at 12,800 games, so the expected half-width is about **±7.2 Elo**. The
extension takes it to 16,000 per arm, about ±5.6.

**Rule** (`contrast_rn.py`, pre-committed):

| Reading | After look 2 (9,600 per arm) | After look 3 (16,000 per arm) |
|---|---|---|
| Δ = E_RO − E_O | LB > 0: **RO better than O** (success). UB < 0: **RO worse than O** (damage). Otherwise \|Δ\| ≥ 2: **extend once**. Otherwise "not resolved at 9,600 games per arm; quote the interval". | LB > 0 better; UB < 0 worse; else "not resolved at 16,000 games per arm; quote the interval". |
| E_RO vs kC (reported with a label) | LB > 0: generation gain over kC; UB < 0: loss vs kC; else not resolved. | same |

- 16 and 1 sims: RO vs kC at seed 2026112721, 1,600 per seat. Reported only, beside Step 2's banked O at the same
  seed. The 1-sim reading is the value-veto regime.
- **HOLD:** any seat whose max-plies draws exceed 0.25 % of its games (Amendment 1's bound).
- **Error rate.** Each look is a nominal 95 % interval (z 1.96) and there is no alpha spending. With two looks at an
  information fraction of 0.6, the overall two-sided false-positive rate is about 7 %, not 5 % (the same structure as
  the value follow-up's Steps 1 and 2).

**Deciding command** (step `read64_2`; `B=~/chess-artifacts/operations/rl-policy-norescale/run`,
`F=~/chess-artifacts/operations/rl-value-followup/step2/arenas`, `K=~/chess-artifacts/operations/rl-run1-volume/kC_baked.pt`):
`python3 ~/chess-artifacts/operations/rl-policy-norescale/contrast_rn.py 64 --out $B/contrast64_looks2.json --base $K --look 2026112721 O=$F/fO64/fO64_1_A.games.jsonl,$F/fO64/fO64_1_B.games.jsonl RO=$B/arenas/fRO64/fRO64_1_A.games.jsonl,$B/arenas/fRO64/fRO64_1_B.games.jsonl --look 2026112821 O=$B/arenas/fO64/fO64_2_A.games.jsonl,$B/arenas/fO64/fO64_2_B.games.jsonl RO=$B/arenas/fRO64/fRO64_2_A.games.jsonl,$B/arenas/fRO64/fRO64_2_B.games.jsonl`.

**Optional follow-up, not registered and not launched.** If RO is better than O, RO becomes the parent candidate for a
fresh generation, collected by RO itself. That needs its own record.

## Confounds (named)

- **One training seed and one match seed per look.** A positive reading is "in this run".
- **Not off-policy:** pool_C is kC's own games (phase B's stock-64 collection from actor kC). However, both arms learn
  from targets made under the RESCALED search's play, because the collection sampled its played moves from the stored
  rescaled target at a positive temperature. RO's target describes the same games, not the games a no-rescale actor
  would have played. A fresh generation would remove that.
- **Recalibration is per arm.** Each arm's value is recalibrated on its own fit, by the same procedure. RO's value
  head differs from O's only through the shared trunk's training on a different policy target. The value target is
  identical.
- **The rescale changes target sharpness as well as ranking.** Without it, σ acts in absolute Q units. A result cannot
  say which of the two carried it.
- **The control's look 1 was banked by Step 2.** Same pin, script, seed and N, with determinism shown, so this is not
  a cross-commit contrast. Look 2 is played in this run for both arms.

## Recovery

- Nothing here changes a live config, the live tree, pool_C or the value follow-up bank. They are read through pins.
- The retarget output (`run/rt_pool`, about 7 GB) is new and disposable.
- Every artifact is under `run/`.
- A failed or held stage leaves the earlier stages' exits at 0. Relaunching after the owner clears a `HOLD_*` reruns
  only the failed stage. It never re-rolls a sealed seat (`run_v3_match.sh` refuses an existing log).
- A retarget dir left by a failed attempt is refused (85) until it is moved aside.

## Bank and launcher

`~/chess-artifacts/operations/rl-policy-norescale/`:

| File | sha256 | What |
|---|---|---|
| `launch_rn.sh` | `7b7fa4eac357f24780216c94e1577302f3ada7951b9afbf1e14f3bc7cf7f4a51` (as launched; amended launcher `4375dde3…`, see Amendment 1) | the launcher |
| `SHA256SUMS` | `6ffba68ac97d4d4fecf4e0a22c7fe7f37a5d96d70258de4c65cce6394ef9d4f8` | pinned by the launcher; lists the next six |
| `rt_check.py` | `0121fcc9…` | retarget identity + effect (numpy + zarr) |
| `rt_fidelity.py` | `366e8c86…` | rebuild fidelity (CPU torch) |
| `contrast_rn.py` | `4898b24a…` | the contrast and rule |
| `gpu_guard_rn.sh` | `e9b383e7…` (also pinned in the launcher) | the value follow-up's guard with stage `rn1`, this bank's release file and lock, and the value follow-up bank's lock taken read only |
| `gpu_scan.sh` | `d1aee351…` | copied, as the guard pins |
| `O_INPUTS.sha256` | `ef321361…` | Step 2's O: net, train record, `presented.npz`, collect reference, look-1 games at 64 / 16 / 1 |

**Reused read only and pinned:**
- the value follow-up's `~/chess-artifacts/operations/rl-value-followup/SHA256SUMS.step23` [`9f7cc7b2`]: `lib23.sh`'s smoke / train / opt / fits / bounds / bake /
  seat / match, `run_v3_match.sh`, `contrast_v2.py`, `seat_state_v.py`;
- phase B's `stage2_flags.sh`, `plan_C.json`, pool_C's manifest and arm_C metrics;
- at the pin: `fit_value_recal.py` and `retarget.py`.

**Launcher refusals.** Recorded in `run/inputs.txt` (84 on change). The launcher refuses, in this order:
- no `RN_GO` (90);
- any pin mismatch (92 / 93);
- `CUDA_VISIBLE_DEVICES` empty (94);
- `VF_PY` / `VF_TEST_MEMINFO` outside the harness (82);
- a `HOLD_*` / `STOP` file (81);
- the PIN worktree off-pin or dirty (97 / 96);
- the guard: an `rn1` release line in `GPU_RELEASED_BY_OPERATOR`, the GPU idle, the bank lock (8 / 9).

**Stages:** `retarget` (CPU; refuses with under 20 GiB free, 88), `rtcheck`, `rtfid`, `smoke_RO`, `train_RO`, `opt_RO`,
`same_RO`, `fits`, `bounds`, `bake_RO`, `msmoke_RO`, `f64_RO_1`, `f64_RO_2`, `f64_O_2`, `read64_2`, (`f64_RO_3`,
`f64_O_3`, `read64_3`), `f16_RO`, `f1_RO`, `readlow`, then `run/verdict.json` and `run/RN_DONE`.
- `smoke_RO` is the 3-update GPU memory smoke, with per-update peaks and the realised lr after update 1. It is the
  first GPU stage after up to about 0.7 h of CPU stages, so it re-guards the GPU first (`smoke_rn`; `lib23.sh`'s
  `step` also re-guards every `smoke_*` step).
- `opt_RO` is the optimizer take-effect check.
- Each stage writes `.started` / `.exit`. Exit 0 is skipped on relaunch, and DONE seats are never replayed.
- The launcher writes `run/rn.pid` and `run/exit`.

### Launch and stop

1. `sha256sum ~/chess-artifacts/operations/rl-policy-norescale/launch_rn.sh` must print `7b7fa4ea…` (as launched; amended launcher `4375dde3…`, see Amendment 1) (full value
   above).
2. When the GPU is free, measure idle and write the release line:
   `echo "rn1 idle_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) $(date -Is)" >> ~/chess-artifacts/operations/rl-policy-norescale/GPU_RELEASED_BY_OPERATOR`
3. Authorise: `date -Is > ~/chess-artifacts/operations/rl-policy-norescale/RN_GO`
4. Launch: `N=~/chess-artifacts/operations/rl-policy-norescale; mkdir -p $N/run; setsid nohup bash $N/launch_rn.sh >> $N/run/rn.log 2>&1 < /dev/null &`
5. Stop: `kill -TERM $(cat $N/run/rn.pid)`, then check `ps` for arena or trainer processes naming this bank.

### Time (measured basis: the value follow-up's Step 2, same pin, arm O's own stages)

| Stage | Basis | Estimate |
|---|---|---|
| retarget (CPU) | 2.75M per-row rebuilds plus rewriting about 7 GB of shards; **not measured** (needs torch) | about 0.5 h, an estimate |
| rtcheck + rtfid (CPU) | 4.5 s per shard measured × 141; about 4,500 rebuild pairs | 0.2 h |
| smoke + train + fits + bake (GPU) | O: 6.4 + 34.5 + about 16 (half of the two-arm 31) + 3.5 min | 1.0 h |
| full-net 64-sim seats (GPU) | fO64: 3,200 games in 39 min (about 4,900 / h); RO look 1 3,200 + RO look 2 6,400 + O look 2 6,400 | 3.2 h |
| 16 and 1 sims (GPU) | fO16 13 min, fO1 4 min | 0.3 h |
| **Total** | | **about 4.5 h GPU plus about 0.7 h CPU, about 5.2 h wall** |
| Extension (if called) | 12,800 more games | +2.6 h |

Codex's 2.7 h estimate omitted the O replay at the new seed and the full look sizes.

### Harness (fake HOME, no torch, no GPU)

**Files** (as registered; kept in `test/pre_amend1/`, Amendment 1 extends both): `~/chess-artifacts/operations/rl-policy-norescale/test/pre_amend1/harness_rn.sh` [`a6b40c9c`] with `.../fake_rn.py` [`90d329e4`]. **16 of 16 pass** on the default
pass (`.../harness_rn.out` [`ba52cf6a`]). A second run with a smaller fake edge took the extension path and also
passed 16 of 16 (`~/chess-artifacts/operations/rl-policy-norescale/test/harness_rn.extend.out` [`012dff25`]).

**Setup:**
- a tiny zarr pool_C;
- a fake Step 2 arm O, trained by the stand-in and with its look-1 games played through the real `run_v3_match.sh`;
- the real `common23/`, `seat_state_v.py`, `contrast_v2.py`, `rt_check.py` and `contrast_rn.py`;
- stand-ins for the torch calls (retarget, rt_fidelity, smoke, trainer, plan, fit, bake, arena).

**What it proves:**
- **Refusals:** no GO (90); `CUDA_VISIBLE_DEVICES` empty (94); a tampered `rt_check.py` (93); a changed Step 2 O (92);
  a HOLD file (81).
- **A retarget that moves no target:** `rtcheck` fails with `changed_frac` 0.0, writes `HOLD_RETARGET`, and nothing
  is smoked or trained.
- **The full pass:**
  - `rt_check` is ok and pool_C is untouched;
  - `same_RO` is ok: collect settings differ in `target_q_rescale` only, trainer settings are equal, seeds and
    presented rows match, and `heldout_before` has O's value NLL and entropy but a different policy CE;
  - RO's collect reference states false and points at the retarget;
  - O's look 1 is read, not replayed;
  - every new seat runs under `draw`;
  - the deciding read and the 16 / 1-sim reads are written.
- **Relaunch:** nothing is played, trained or retargeted.

**Stated differences from a real launch:** a stub guard, and the copy's `SUMS_SHA` / `GUARD_SHA` / `POOLM_SHA` /
`SHA256SUMS` / `O_INPUTS.sha256` re-stamped to the fake files. There was no mutant series, per the owner's rule.

### Not verified without torch (stated plainly)

- **`retarget` on pool_C itself.** Its refusal conditions were checked on the data (0 refusing rows); its runtime and
  output were not. `rtcheck` and `rtfid` are the gate.
- **That the trainer accepts the retarget run via `--collect-from` with `--no-target-q-rescale`.** The code path is
  `precheck_source` / `settings_diff`. If it does not, `smoke_RO` or `train_RO` fails before any arena.
- **The 25 % moved-row floor is not measured on pool_C.** If no-rescale moved fewer rows, the launcher HOLDs for the
  owner rather than training.

## Amendment 1: same_RO compared a path field (2026-11-28)

**What happened.** The run (launcher `7b7fa4ea…`) held at `same_RO` after training finished: `HOLD_TRAIN_CHECK` at
15:09:40 EST, launcher exit 1. Every earlier gate passed, as banked in `run/`:
- `rt_check`: `changed_frac` 0.758.
- `rt_fidelity`: (a) 4,497 of 4,500 rows, (b) 4,500 of 4,500.
- `train_RO`: check ok, 5,174 updates. `opt_RO`: ok.
- `same_RO`'s other checks were all true:
  - the run read the retarget;
  - `target_q_rescale` is false for RO and true for O, the only collect-setting difference;
  - seeds are equal;
  - `presented.npz` is equal to O's;
  - kC's `heldout_before` has `value_nll` and `policy_entropy` equal to O's, and `policy_ce` 0.85248 vs O's 0.86702.

**The failing check was `train_settings_equal_O`,** with `settings_diff` = [`optimizer_hparams_resolved`].
- Inside that field, `checkpoint_values`, `explicit` and `filled` are identical.
- Only `source` differs. It is each arm's own run-directory path: `…/rl-policy-norescale/run/arm_RO/gen_0000/model.pt`
  vs `…/rl-value-followup/step2/arm_O/gen_0000/model.pt`.
- The two files are byte-identical. Both are kC: sha256
  `c48a7b2c1cc734a75b9673e2bfbe20233bc5cfb9fe7c622a1290259a5b2b6cc5`, equal to `kC_baked.pt`.
- So the defect is in the check (a path inside a settings field), not in the recipe. The harness's fake trainer had
  copied one template's settings into both arms, so it never produced differing paths.

**The change** (`launch_rn.sh` only; `SHA256SUMS` and every file it lists are unchanged):
- `same_RO` compares the trainer settings with `optimizer_hparams_resolved.source` excluded.
- It adds `gen0_models_byte_identical`: the sha256 of RO's and O's `gen_0000/model.pt`.
- `same_RO.json` records the excluded key, both source paths and both hashes.
- **The new check passes on the real run's files.** I ran it to a scratch file with numpy only, leaving `run/`
  untouched. All nine checks are true, `settings_diff` is [], and both gen_0000 hashes are `c48a7b2c…`.
- Because `inputs.txt` records the launcher sha256, the new launcher accepts the pre-amendment line (`PRIOR_INPUTS_A1`,
  exactly) **once**: it moves that line to `inputs.pre_amend1.txt` and records the new one. Any other difference still
  refuses (84). This is the same pattern as the value follow-up's Amendment 1.

| File | sha256 |
|---|---|
| `launch_rn.sh` (amended) | `4375dde3b96f595719507817ccc71ae58497db87276fc052d4cbc913e081b526` |
| `test/pre_amend1/launch_rn.sh` (as launched) | `7b7fa4eac357f24780216c94e1577302f3ada7951b9afbf1e14f3bc7cf7f4a51` |
| `SHA256SUMS` (unchanged) | `6ffba68ac97d4d4fecf4e0a22c7fe7f37a5d96d70258de4c65cce6394ef9d4f8` |

**Harness.** `~/chess-artifacts/operations/rl-policy-norescale/test/harness_rn.sh` [`b07fbcdb`] with `.../fake_rn.py`
[`c55ef7b2`]: **18 of 18 pass** (`.../harness_rn.out` [`5d36e4a2`]).
- The fake trainer now writes each arm's own `gen_0000/model.pt` path into `optimizer_hparams_resolved.source`, as the
  real trainer does, with byte-identical gen_0000 files.
- Two checks were added:
  - a recorded `inputs.txt` that is not exactly `PRIOR_INPUTS_A1` is refused (84) and not migrated;
  - with the prior line, the inputs migrate once, and `same_RO` passes with differing source paths and identical
    gen_0000 hashes.
- The registered harness files are kept byte for byte in `test/pre_amend1/`.

**Resume.** Completed steps keep their outputs.
- `retarget`, `rtcheck`, `rtfid`, `smoke_RO`, `train_RO` and `opt_RO` have exits that read 0, so they are skipped.
  Step markers do not depend on the launcher sha256.
- `same_RO` (exit 1) reruns on the CPU, then the run continues at `fits`.
- The held files are moved, never deleted (the recovery plan):
```bash
N=~/chess-artifacts/operations/rl-policy-norescale
sha256sum $N/launch_rn.sh                     # 4375dde3b96f595719507817ccc71ae58497db87276fc052d4cbc913e081b526
U=$(date -u +%Y%m%dT%H%M%SZ); mkdir $N/run/held_$U && mv $N/run/HOLD_TRAIN_CHECK $N/run/same_RO.json $N/run/held_$U/
setsid nohup bash $N/launch_rn.sh >> $N/run/rn.log 2>&1 < /dev/null &
```
`RN_GO` and the `rn1` release line are already in place. The guard re-checks that the GPU is idle at launch and again
before `fits`.

## Verdict (read 2026-11-28)

The run finished with exit 0 at 21:44:54 EST on 2026-11-28 (`run/RN_DONE`). The extension was taken: look 3, seed
2026112822.

**Registered reading:** Δ = E_RO − E_O = **+3.93 [−1.81, +9.67] at 16,000 games per arm. "Not resolved at 16,000
games per arm; quote the interval."** This is final.

### Run history (EST, from `run/resume.log`, the exit files and the held dir)

- **First launch.** 14:09:45, pid 3698199, launcher `7b7fa4ea…`.
  - `retarget`: 14:09:45 to 14:23:53, 14 min of CPU. It rebuilt 2,752,092 rows, kept 33,535 solved roots, and found 0
    tablebase overrides.
  - `rtcheck`: to 14:32:01, `changed_frac` **0.758**, so 75.8 % of rebuildable rows moved by more than 1e-3.
  - `rtfid`: (a) the rescale-on rebuild reproduced pool_C's stored target on **4,497 of 4,500** sampled rows (worst
    difference 0.027); (b) the rescale-off rebuild reproduced the retarget on **4,500 of 4,500** (worst 0.0).
  - `smoke_RO`, then `train_RO` (14:37:27 to 15:09:39; 5,174 updates, check ok), then `opt_RO` ok.
  - `same_RO` held at 15:09:40 on the path field described in Amendment 1. The held `HOLD_TRAIN_CHECK` and
    `same_RO.json` are kept in `run/held_20261128T201813Z/`.
- **Relaunch.** 15:18:23, pid 3707805, launcher `4375dde3…`. Every exit-0 step was skipped and `same_RO` passed
  **9 of 9**:
  - `presented.npz` equals O's;
  - the gen_0000 models are byte-identical (`c48a7b2c…`);
  - kC's held-out reading before any update has `value_nll` and `policy_entropy` equal to O's;
  - its `policy_ce` is **0.85248** vs O's 0.86702, so the trainer saw the rebuilt target.

  Then came fits, bounds, bake (`RO_baked.pt`), the 64-sim looks 1 and 2, `read64_2` (extend), look 3, `read64_3`,
  and the 16- and 1-sim reads.
- **0 max-plies draws** in every seat of every read: 12 seats at 64 sims, 4 at 16, 4 at 1.

### The numbers

Every number was recomputed from the game logs with an independent stdlib implementation of the seat-balanced,
opening-paired estimator. Every value matches the banked JSON to the printed digit.

| Read | E_RO vs kC | E_O vs kC | Δ = RO − O | ρ | Rule |
|---|---|---|---|---|---|
| **64 sims, looks 1–3 (16,000 per arm, 2,848 keys)** | **+5.54 [+1.20, +9.87]** | +1.60 [−2.61, +5.82] | **+3.93 [−1.81, +9.67]** | +0.099 | **not resolved at 16,000 games per arm**; own RO: "generation gain over kC" |
| 64 sims, looks 1–2 (9,600 per arm, 2,080 keys) | +8.10 [+2.72, +13.48] | +1.63 [−3.53, +6.79] | +6.47 [−0.74, +13.69] | +0.063 | extend (taken) |
| 16 sims, look 1 (3,200 per arm), reported only | +12.92 [+3.28, +22.56] | +2.17 [−7.65, +11.99] | +10.75 [−1.62, +23.12] | +0.193 | reported only |
| 1 sim, look 1 (3,200 per arm), reported only | +26.17 [+13.52, +38.81] | +29.10 [+16.38, +41.82] | −2.93 [−18.33, +12.47] | +0.262 | reported only |

**Banked files** (sha256):

| File | sha256 |
|---|---|
| `run/contrast64_looks3.json` | `707e536bac6ef9eeb57d59faa8ed5a511876115c9669381863c653f3f895d794` |
| `run/contrast64_looks2.json` | `81ac7b5a3575aa4db266e5c54ef7752bb9c60200cd0f7ec9d6c8fc9e8383769d` |
| `run/contrast16.json` | `9fe15db9ea15fe0b4d338d2f36841e8e9b9891983ef6d84b703fa9eb978041c0` |
| `run/contrast1.json` | `5b9fc7489a4c0c91799f9ec622106f962182ae4aaed134e9d72ba39653a8e817` |
| `run/verdict.json` | `72fb7615606380ba18494786916627be82f6a766daad26e0d890d3271ec1b0f5` |
| `run/RO_baked.pt` | `40b5117dde17341795ff27d882cd4f16d07232a014b452a65c798e352eee6ad2` |

`~/chess-artifacts/operations/rl-policy-norescale/SHA256SUMS.outputs` [`4647272c`] (new, 64 lines) lists the run's
outputs: reads, net, gates, train record, arenas and held files.

The single looks, descriptive:

| Look (6,400 games per arm) | E_RO | E_O | Δ |
|---|---|---|---|
| 2 | +7.11 | +3.53 | +3.58 [−5.04, +12.21] |
| 3 | +3.04 | +0.38 | +2.66 [−5.74, +11.06] |

The point estimates fall from look 1–2 to look 3. The extension condition was |Δ| ≥ 2 with the interval including
0, so the extension was taken on a reading with a positive point estimate. Some regression toward a smaller value on
fresh games is what such a selection predicts. It is descriptive, not a test.

### What this licenses

- **The deciding contrast is not resolved.** No claim that the no-rescale target beats the rescaled one. The interval
  runs from −1.81 to +9.67: it excludes RO being worse than O by more than about 2 Elo, and does not show RO better.
- **RO vs kC.** The record registered RO's own E as "reported with a label" (the rule table), not as the deciding
  reading. Its label is "generation gain over kC": +5.54 [+1.20, +9.87].
  - It is a nominal 95 % interval after an extension. The record's multi-look caveat applies: about 7 % overall
    false-positive rate.
  - With that status, **RO is the first net trained one generation from kC whose 64-sim interval against kC lies
    entirely above 0 (LB > 0).** Compare, all at pin `d08b03adb`, 64 sims, seat-balanced against kC:
    - phase B's C: −5.81 [−10.07, −1.55], damage. 12,800 games, seed 2026112711, phase B's run and recipe (fresh stock
      rows, blend value target), max-plies abort;
    - phase B's D: −3.34 [−7.68, +1.00]. 12,800 games, seed 2026112711, phase B, abort;
    - Step 2's full O: −0.98 [−10.00, +8.04] at 3,200 games (seed 2026112721, Step 2, draw), and +1.60 [−2.61,
      +5.82] in this run at 16,000 (that look 1 plus seeds 2026112821 / 2026112822, draw);
    - Step 2's full S: −22.15 [−30.99, −13.31]. 3,200 games, seed 2026112721, Step 2, draw.
  - **Selection.** "First" follows a scan of five kC children (C, D, O, S, RO). Under a global null, the chance that at
    least one of five lies entirely above 0 by luck alone is roughly 12–16 %: 1 − 0.975⁵ ≈ 12 % at one look each,
    more with RO's two looks.
  - One training seed.
  - It does **not** say the target caused it: Δ against O, the same recipe with the rescaled target, is unresolved.
- **Reported only:**
  - At 16 sims RO reads +12.92 vs kC and Δ +10.75 [−1.62, +23.12]. Same direction, unresolved.
  - At 1 sim (the value-veto regime) the two arms are level, Δ −2.93.
- **Confounds** (as registered): one seed; both targets describe games played under the rescaled target; recalibration
  per arm; rescale changes sharpness as well as ranking.

### Follow-up

A fresh generation from RO (actor RO, no-rescale target, outcome-only value) is proposed, in its own record.
