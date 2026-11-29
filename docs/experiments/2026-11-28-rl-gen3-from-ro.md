# RL: third generation, fresh games from RO, no-rescale policy target, outcome-only value (registered 11-28; not launched)

Bank: `~/chess-artifacts/operations/rl-gen3-from-ro/` (new). Read only: the no-rescale bank
(`~/chess-artifacts/operations/rl-policy-norescale/`: `RO_baked.pt`, RO's train record, `rt_check.py`,
`rt_fidelity.py`), the value follow-up's `common23/`, deep/fast phase A's `collect_C` manifest and phase B's
`stage2_flags.sh` / arm_C metrics, `kC_baked.pt`, `sl_base.pt`. Pin `d08b03adb`, the commit every phase A / B, value
follow-up and no-rescale run used.

## Why

Lineage: SL base → kC (+8.52 vs the base) → RO. The no-rescale record (11-28) trained RO from kC on pool_C's banked
rows. Its policy target was rebuilt without the min-max Q rescale, and its value was outcome-only. At 64 sims over
16,000 games per arm:
- RO vs kC read **+5.54 [+1.20, +9.87]**;
- its control O vs kC read +1.60 [−2.61, +5.82];
- RO − O read +3.93 [−1.81, +9.67], not resolved.

Source: `~/chess-artifacts/operations/rl-policy-norescale/run/contrast64_looks3.json` [`707e536b`] (rule: RO − O
"not resolved at 16,000 games per arm", RO's own "generation gain over kC"). The verdict is recorded in
[the no-rescale record](2026-11-28-rl-policy-norescale-target.md) (#1564, merged as `f585b0bdb`).

RO is the first trained generation since kC whose own interval excludes 0 against its parent. The RL loop is the main
path to strength (owner, 11-20). Data volume showed that chains need fresh rows (≥ ~2.8M rows per generation, used
once; a second pass over the same rows lost). The next step is therefore a generation collected by RO itself.

**Hypothesis.** One generation from RO, on fresh games collected by RO with pool_C's recipe and trained with RO's
recipe (no-rescale policy target, outcome-only value), plays better than RO at 64 sims.

## Design: one arm, no control

**G3** has three stages: collect, rebuild the target, train.

**1. Collect.** Fresh games from `RO_baked.pt` (`40b5117d…`) using exactly pool_C's collect settings:
- the flags are deep/fast phase A's `collect_C` (stock 64: `--sims 64 --topk 16 --full-prob 1.0`, `--collect-procs 3
  --concurrency 128 --eval-chunk-rows 512 --c-scale 0.1 --c-visit 50 --max-plies 450`, production Syzygy pair);
- 27,955 games, as pool_C;
- the new seed is 2026112901, so the opening cycle starts afresh under it;
- target_q_rescale stays true, the stock stored target.

The launcher's `ckcollect` gate requires the sealed manifest's settings to equal `collect_C`'s in every field but the
seed. It compares values only; no run-directory path is a setting (the no-rescale Amendment-1 trap).
- **Actor: the baked net.** Phase A collected with `kC_baked.pt` as actor (`launch_phase_a.sh` `NET`), and phase B's
  arms started from the same file. RO's analogue is `RO_baked.pt`. Baking changes only the value head's last layer
  (`value_wdl.net.2`, T 0.6245, b −0.3559, `~/chess-artifacts/operations/rl-policy-norescale/run/RO_baked.pt.json`
  [`3d470c67`]). The policy is bit-identical (`~/chess-artifacts/operations/rl-policy-norescale/run/RO_baked.pt.verify.json`
  [`1b3d08dd`]).
  The collect therefore plays with RO's recalibrated value. That value is the one every RO arena seat used.
- **Expected volume.** pool_C had 2,785,627 rows (2,648,696 trainable) at 99.6 rows per game. G3's count depends on
  RO's game lengths. The trainer's own plan gives the update count (`plan` stage), so updates = trainable rows / 512 by
  the pin's code, not by hand.

**2. Policy target: rebuilt offline without the rescale.** The step is `scripts/simple_rl_loop.py retarget
--source-run-dir run/pool_G3 --generation 1 --out-run-dir run/rt_pool --no-target-q-rescale`, exactly as the no-rescale
launcher did. The collect-time option (`--no-target-q-rescale` on `collect`) was rejected for three reasons:
- **It is a second change.** The collect samples its played moves from the stored target at a positive temperature
  (temp 0.5 decaying to 0.1 over 10 plies). A collect-time switch would change which moves are played, so the actor's
  behaviour would differ from pool_C's recipe as well as the target. The offline rebuild changes the target only, and
  the games are the stock search's, as they were for RO.
- **It is the proven path.** On pool_C: `rt_check` moved 75.8 % of the rebuildable targets. `rt_fidelity` reproduced
  the stored target from the root statistics on 4,497 of 4,500 rows and the retarget on 4,500 of 4,500. The trainer
  accepted the retarget with `--no-target-q-rescale` and trained 5,174 updates. A collect-time switch has no such
  record on this pin.
- **It keeps the follow-up possible.** The same games with the stored target stay on disk, so the named follow-up
  below needs no new collect.

**3. Train G3 from RO with RO's exact recipe.**
- phase B's `TRAIN` flags (lr 3e-6 flat, floor 3e-6, batch 512, one presentation, mirror 0.5, Aurora, optimizer
  hparams from the init checkpoint, fresh state, holdout 0.05);
- outcome-only value (`--value-outcome-weight 1 --value-search-weight 0`) and `--no-target-q-rescale`;
- the init file `RO_baked.pt`; snapshots at (U+1)/2 and U.

The only settings that differ from RO's run, each checked against its expected value by `same_G3`:
- the seed;
- the snapshot plan;
- the matrix multiplier, which the trainer derives from the init checkpoint's saved group-0 and group-2 lr. That is
  RO's 5.999999999222626e-05 / 3e-06 = 19.999999997408754, against kC's 19.999999998663274 for RO.

The saved values were read from the checkpoint pickle with stub classes, never importing torch:
`G3/test/ro_saved_lr.txt` [`6940adb2`] (tool `G3/test/ckpt_peek.py` [`a62a2434`]).
- The trainer reads `lr`, not `initial_lr`: kC's saved `lr` 5.999999999598982e-05 is exactly RO's realised `base_lrs[0]`.
- Group 0 stays within 1.3e-10 (relative) of 6e-5. That is inside the smoke's and the optimizer check's 1e-6 band.

**Recalibration.** The same procedure every generation used: `fit_value_recal.py` on the arm's own collect, with the
parent as reference.
- The volume run used gen1, phase B used kC, and RO used kC. Here the reference is RO.
- After the fits come phase B's bounds (`recal_bounds.py`, the registered box), then the bake.

### Take-effect and identity checks (each a HOLD if it fails)

1. **`ckcollect`** checks the sealed collect:
   - 27,955 games;
   - the actor's sha256 is RO's;
   - settings equal `collect_C`'s but the seed;
   - target_q_rescale true;
   - no buffer-full flush.

   It records `game_resumes` and `active_seconds`.
2. **`rtcheck` and `rtfid`** are the no-rescale record's files, unchanged and pinned by sha256: `rt_check.py`
   `0121fcc9…` and `rt_fidelity.py` `366e8c86…`, read from that bank.
   - Every non-policy array, meta file, `games.jsonl` and `starts.txt` is identical.
   - The row count equals the collect's.
   - ≥ 25 % of the rebuildable targets moved.
   - The rescale-ON rebuild reproduces the stored target on ≥ 99.9 %; the rescale-OFF rebuild reproduces the
     retarget on every sampled row.
3. **`plan`** runs `planned_updates.py --precheck` on the retarget with G3's exact flags. This is the trainer's own
   `precheck_source` acceptance and its update count, both before any GPU time. If it fails it writes `HOLD_PLAN`.
4. **`smoke_G3`** is the 3-update GPU memory smoke with per-update peaks. It also checks the realised lr after update 1
   (group 0 at 6e-5, groups 1–3 at 3e-6).
5. **`opt_G3`** is `opt_check_v.py` against phase B's arm_C, using RO's saved lrs as the init constants.
6. **`same_G3`** checks the training run:
   - G3 read the retarget of **this** collect (each manifest's sha256);
   - its collect settings differ from the collect's only in `target_q_rescale` (false vs true);
   - its gen_0000 and init file are RO by sha256;
   - its trainer settings equal RO's, except the three by-design keys above, each checked against its value;
   - the value is outcome-only;
   - the presented rows equal the plan's trainable rows, each presented once.

## Yardstick and rule

**Arena.** Every seat uses:
- the value follow-up's `common23/run_v3_match.sh`;
- seat-balanced play on paired openings (`R/openings/eval.pgn`);
- T 0.1, no Gumbel noise, `--search-shape training`, Syzygy;
- max plies 600 with the **draw** max-plies policy.

| Look | Seed | G3 vs RO (per seat) | Games |
|---|---|---|---|
| 1 | 2026112931 | 1,600 | 3,200 |
| 2 | 2026112932 | 3,200 | 6,400 |
| 3 (extension only) | 2026112933 | 3,200 | 6,400 |

**Estimator.** E is G3's seat-balanced excess vs RO, paired by opening key over the looks given. It uses Step 1's
estimator, unchanged (slope 1600 / ln 10, z 1.96), through `contrast_g3.py`. That file reuses `contrast_v2.py`'s
orientation, header, max-plies and estimator code, as `contrast_rn.py` did.

**Size.** RO's own reading vs kC (16,000 games, the same arena) had a half-width of 4.33 Elo. So:
- after look 2 (9,600 games) the half-width is about **±5.6**;
- after the extension (16,000 games) it is about ±4.3.

A true gain the size of RO's over kC (+5.5) is read as better with probability about 0.5 at look 2, and about 0.7 at
16,000 games. This record is sized like the no-rescale run, as registered. It is not sized to resolve a +5 step with
high power.

**Rule** (`contrast_g3.py --role parent`, pre-committed):

| Reading | After look 2 (9,600 games) | After look 3 (16,000 games) |
|---|---|---|
| E = G3 vs RO | LB > 0: **G3 better than RO** (success). UB < 0: **G3 worse than RO** (damage). Otherwise \|E\| ≥ 2: **extend once**. Otherwise "not resolved at 9,600 games; quote the interval". | LB > 0 better; UB < 0 worse; else "not resolved at 16,000 games; quote the interval". |

The |E| ≥ 2 extend condition is the no-rescale rule's, kept unchanged.
- **Error rate.** Each look is a nominal 95 % interval with no alpha spending. Two looks at information fraction 0.6
  give an overall two-sided false-positive rate of about 7 %, not 5 %.
- **HOLD.** Any seat whose max-plies draws exceed 0.25 % of its games stops the run (`HOLD_MAXPLIES`).

**Reported only** (seed 2026112931, no rule):
- G3 vs kC at 64 sims, 2,400 per seat (4,800 games, about ±7.9);
- G3 vs the SL base at 64 sims, 2,400 per seat (4,800 games);
- G3 vs RO at 16 and 1 sims, 1,600 per seat.

The 1-sim reading is the value-veto regime: under the training search shape, S = 5.1.

**Deciding command** (step `read64_2`; `B=~/chess-artifacts/operations/rl-gen3-from-ro/run`,
`RO=~/chess-artifacts/operations/rl-policy-norescale/run/RO_baked.pt`):
`python3 ~/chess-artifacts/operations/rl-gen3-from-ro/contrast_g3.py 64 --out $B/contrast64_looks2.json --base $RO --role parent --look 2026112931 G3=$B/arenas/gRO64/gRO64_1_A.games.jsonl,$B/arenas/gRO64/gRO64_1_B.games.jsonl --look 2026112932 G3=$B/arenas/gRO64/gRO64_2_A.games.jsonl,$B/arenas/gRO64/gRO64_2_B.games.jsonl`.
The extension adds `--look 2026112933 G3=$B/arenas/gRO64/gRO64_3_A.games.jsonl,$B/arenas/gRO64/gRO64_3_B.games.jsonl`
and writes `contrast64_looks3.json`.

## Confounds (named)

- **No control arm.** A failure cannot separate the actor (RO's games vs kC's), the target (no-rescale vs stored),
  volume (G3's rows depend on RO's game lengths) and plain second-step drift. A success shows that the chain stacked
  one more generation under this recipe. It does not attribute the gain to the no-rescale target.
- **The no-rescale target is not shown to beat the stored one.** RO − O was +3.93 [−1.81, +9.67], not resolved. This
  record tests the chain from RO, not the target.
- **The target describes games played by the rescaled search.** The collect samples its played moves from the stored,
  rescaled target. The rebuilt target describes those same games, not the games a no-rescale actor would have played.
  This is the same as for RO.
- **Each generation is recalibrated against its parent.** G3's value calibration is relative to RO, by the same
  procedure as every earlier generation.
- **One collect seed, one training seed, one match seed per look.** A positive reading is "in this run".
- **Collect resumes.** If the collect is stopped and resumed, the pin replays the in-flight games with their journaled
  plies forced (#1444).
  - Evidence log I31: the pooled in-flight difference was +4.6 ± 3.5 plies, but the banked two-seed reading is
    +6.57 ± 3.36.
  - The readout quotes `collect_check.json`'s `game_resumes`. A non-empty value is named as a confound.

**Follow-up (proposed only, not registered and not launched).** Train from RO on the **same** G3 games with the
**stored** (rescaled) target, everything else equal. G3 − G3s then isolates the target at fixed actor and volume. The
rows are already on disk (`run/pool_G3`), so no new collect is needed.

## Recovery

- Nothing here changes a live config, the live tree or any existing bank. Every input is read through a sha256 pin.
- Every output is under `run/`. The collect (`run/pool_G3`, about 7.3 GB) is new data and is kept. The retarget
  (`run/rt_pool`, about 7.3 GB) is disposable.
- A failed or held stage leaves the earlier stages' exits at 0. After the owner clears a `HOLD_*`, the relaunch reruns
  only the failed stage. It never re-rolls a sealed seat (`run_v3_match.sh` refuses an existing log).
- A retarget dir left by a failed attempt is refused (85) until it is moved aside.
- **A stopped collect resumes; it is not cleared.**
  - `kill -TERM` on the launcher stops the collect's process group. The relaunch reruns the same `collect` command; the
    pinned plan (checkpoint, code, settings, seeds and openings) is unchanged, so the pin resumes it at game
    granularity (I31).
  - The gentler stop is `touch run/pool_G3/STOP`. The in-flight games finish, the collect exits unsealed and the
    launcher stops. The launcher then refuses (81) until that STOP is moved aside; the relaunch continues at the next
    dole index.

## Bank and launcher

`~/chess-artifacts/operations/rl-gen3-from-ro/`:

| File | sha256 | What |
|---|---|---|
| `launch_g3.sh` | `b992730f0282df530878a8b8cbf5e4a9b814202aa0f9da794d4d727b7e3898df` | the launcher |
| `SHA256SUMS` | `586e43995631abf64eb76400938be58ec2b61cd912f72a851979eeca1a9f984f` | pinned by the launcher; lists the next three |
| `contrast_g3.py` | `10046a10…` | the reading and rule |
| `gpu_guard_g3.sh` | `59f66d87…` (also pinned in the launcher) | the no-rescale guard with stage `g3`, this bank's release file and lock, and the no-rescale, pre-cooldown, value follow-up and deep/fast locks taken read only |
| `gpu_scan.sh` | `d1aee351…` | copied, as the guard pins |

Also stamped here (neither the launcher nor `SHA256SUMS` pins them):
- `test/ckpt_peek.py` [`a62a2434`] and `test/ro_saved_lr.txt` [`6940adb2`]: RO's saved lr;
- `test/harness_g3.sh` [`9b5f1eb7`] and `test/fake_g3.py` [`931eae3e`]: the harness.

**Reused read only and pinned:**
- the value follow-up's `VF/SHA256SUMS.step23` [`9f7cc7b2`]: `lib23.sh`'s run / smoke / opt / fits / bounds / bake /
  seat / match / step, `run_v3_match.sh`, `contrast_v2.py`, `planned_updates.py`, `seat_state_v.py`;
- the no-rescale bank's `rt_check.py` and `rt_fidelity.py`, `RO_baked.pt` and RO's train manifest;
- phase A's `collect_C` manifest (`6b602719…`), phase B's `stage2_flags.sh` and arm_C metrics;
- `kC_baked.pt`, `sl_base.pt`;
- at the pin: `fit_value_recal.py` and `retarget.py`.

`lib23.sh`'s `$KC` is "the parent": the init file, the optimizer's saved-lr source, the recal reference and the
full-net opponent. Here it is set to `RO_baked.pt`. The reported seats against kC and the SL base rebind it locally
for those seats (`vs`). `contrast_g3.py`'s orientation check then requires the named opponent's sha256 on the other
side of every seat.

**Launcher refusals.** Recorded in `run/inputs.txt` (84 on change). The launcher refuses, in this order:
- no `G3_GO` (90);
- any pin mismatch (92 / 93);
- `CUDA_VISIBLE_DEVICES` empty (94);
- `VF_PY` / `VF_TEST_MEMINFO` outside the harness (82);
- a `HOLD_*`, `run/STOP` or `run/pool_G3/STOP` file (81);
- the PIN worktree off-pin or dirty (97 / 96);
- the guard: a `g3` release line, the GPU idle, the bank lock and the four read-only locks (8 / 9).

**Stages:**
1. `collect` (GPU; refuses with under 40 GiB free, 88; re-guards first), then `ckcollect`.
2. `retarget` (CPU; refuses with under 20 GiB free), `rtcheck`, `rtfid`, `plan`.
3. `smoke_G3`, `train_G3`, `opt_G3`, `same_G3`, `fits`, `bounds`, `bake_G3`.
4. `msmoke_G3`, `g64_1`, `g64_2`, `read64_2`; then (`g64_3`, `read64_3`) only if look 2 says extend.
5. `gkC64`, `gSL64`, `g16`, `g1`, `readref`.
6. `run/verdict.json` and `run/G3_DONE`.

Each stage writes `.started` / `.exit`. A stage whose exit is 0 is skipped on relaunch. The launcher writes `run/g3.pid`
and `run/exit`.

### Launch and stop

1. `sha256sum ~/chess-artifacts/operations/rl-gen3-from-ro/launch_g3.sh` must print `b992730f…` (full value above).
2. When the GPU is free, measure idle and write the release line:
   `echo "g3 idle_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) $(date -Is)" >> ~/chess-artifacts/operations/rl-gen3-from-ro/GPU_RELEASED_BY_OPERATOR`
3. Authorise: `date -Is > ~/chess-artifacts/operations/rl-gen3-from-ro/G3_GO`
4. Launch: `G=~/chess-artifacts/operations/rl-gen3-from-ro; mkdir -p $G/run; setsid nohup bash $G/launch_g3.sh >> $G/run/g3.log 2>&1 < /dev/null &`
5. Stop: `kill -TERM $(cat $G/run/g3.pid)`, then check `ps` for collect, arena or trainer processes naming this bank.
   During the collect, `touch $G/run/pool_G3/STOP` drains instead (see Recovery).

### Time (measured basis: the no-rescale run's own stage markers, same pin)

| Stage | Basis | Estimate |
|---|---|---|
| collect (GPU) | phase A collect_C: 27,955 games in 18,375 s active (≈ 519k trainable rows per GPU-hour) | 5.2 h |
| ckcollect, retarget, rtcheck, rtfid, plan (CPU) | no-rescale: retarget 14.1 min, rtcheck 8.1 min, rtfid 2 s; plan not measured (two CPU calls of the pin's planner) | 0.45 h |
| smoke + train + fits + bake (GPU) | no-rescale RO: 5.2 + 32.2 + 16.5 + 2.9 min | 0.95 h |
| G3 vs RO, looks 1–2 (GPU) | RO's seats: 3,200 games in 39.6 min, 6,400 in 77.5 min | 1.95 h |
| G3 vs kC and vs the SL base (GPU) | 9,600 games at the same rate | 1.95 h |
| 16 and 1 sims (GPU) | 13.2 + 4.1 min | 0.3 h |
| **Total** | | **about 10.4 h GPU plus 0.45 h CPU, about 10.8 h wall** |
| Extension (if called) | 6,400 more games | +1.3 h |

**Disk.** 176 GB free on the artifacts volume at registration. The collect and the retarget are about 7.3 GB each, and
the training run about 1.8 GB (RO's `arm_RO`).

### Harness (fake HOME, no torch, no GPU)

**Files:** `G3/test/harness_g3.sh` [`9b5f1eb7`] with `G3/test/fake_g3.py` [`931eae3e`].
- The default pass: **21 of 21 pass** (`G3/test/harness_g3.out` [`6b2530b9`]).
- A second run with a smaller fake edge took the extension path: 21 of 21 (`G3/test/harness_g3.extend.out`
  [`7580528a`]).

**Setup:**
- a fake collect that writes a tiny zarr collect with phase A `collect_C`'s **real** settings and the call's seed;
- RO's **real** train manifest as the trainer template;
- the real `RO_baked.pt`, `kC_baked.pt` and `sl_base.pt` (symlinked, read only);
- the real `common23/`, `seat_state_v.py`, `contrast_v2.py`, `rt_check.py` and `contrast_g3.py`;
- stand-ins for the torch calls (collect, retarget, rt_fidelity, plan, smoke, trainer, fit, bake, arena).

**What it proves:**
- **Refusals:** no GO (90); `CUDA_VISIBLE_DEVICES` empty (94); a tampered `contrast_g3.py` (93); a changed
  `RO_baked.pt` (92); a HOLD file (81); a drained collect's `run/pool_G3/STOP` (81).
- **A collect that is not the registered one** (settings differ beyond the seed): `HOLD_COLLECT`, nothing retargeted.
- **An interrupted collect.** The launcher stops with `collect.exit` non-zero and nothing retargeted or trained. The
  relaunch reruns the identical collect command, the fake records that it found the partial run dir, and the full pass
  completes.
- **The full pass:**
  - `collect_check` ok: settings diff `['seed']`, seed 2026112901;
  - `rt_check` ok;
  - the plan's precheck is accepted;
  - `same_G3` ok against RO's real settings with differing `optimizer_hparams_resolved.source` paths: settings diff
    [], collect diff `['target_q_rescale']`;
  - the smoke's lr check and `opt_G3` pass with RO's saved lrs;
  - all three fits use RO as reference;
  - every seat runs under `draw`;
  - the deciding read is against RO, and the reported reads name kC and the SL base;
  - 16 / 1 are reported only.
- **Relaunch:** nothing is collected, played, trained or retargeted.

**Stated differences from a real launch:** a stub guard, and the copy's `SUMS_SHA` / `GUARD_SHA` / `SHA256SUMS`
re-stamped to it. There was no mutant series, per the owner's rule.

### Not verified without torch (stated plainly)

- **The collect, retarget, plan and trainer on G3's real rows.** These are the pin's code paths that produced pool_C,
  `run_C`, the no-rescale retarget and RO. Their acceptance on the new collect is gated by `ckcollect`, `rtcheck`,
  `rtfid` and `plan` before any training.
- **That a real collect resume at this shape replays the same games.** This rests on #1444's tests and its review (I31),
  not on this harness. The harness shows only that the launcher reruns the identical command.
- **The collect's settings are checked only after it finishes.** `ckcollect` runs after the collect of about 5.2 h, so
  a wrong setting would cost that GPU time before the HOLD. The flags are the ones phase B's precheck accepted for
  pool_C; the risk was accepted in #1565's review.
