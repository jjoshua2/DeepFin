# RL: third generation, fresh games from RO, no-rescale policy target, outcome-only value (read 11-29: G3 vs RO −1.00 [−6.15, +4.15], not resolved at 9,600 games; generation 3 did not stack)

Bank: `~/chess-artifacts/operations/rl-gen3-from-ro/` (new). Read only: the no-rescale bank
(`~/chess-artifacts/operations/rl-policy-norescale/`: `RO_baked.pt`, RO's train record, `rt_check.py`,
`rt_fidelity.py`), the value follow-up's `common23/`, deep/fast phase A's `collect_C` manifest and phase B's
`stage2_flags.sh` / arm_C metrics, `kC_baked.pt`, `sl_base.pt`. Pin `d08b03adb`, the commit every phase A / B, value
follow-up and no-rescale run used.

## Verdict (read 2026-11-29)

**By the pre-committed rule: not resolved at 9,600 games.** G3 vs RO at 64 sims, 9,600 games (looks 1 and 2, 2,083
opening keys): **E = −1.00 [−6.15, +4.15]**. Neither bound excludes 0 and |E| < 2, so the rule's label is "not resolved
at 9,600 games; quote the interval". It is final, and the extension was not called. Success is false, damage is false
(`G3/run/contrast64_looks2.json` [`893931b9`], `G3/run/verdict.json` [`8ce5c501`]).

**Generation 3 did not stack.** The read shows no gain over RO. At nominal 95 % it excludes a gain larger than +4.2
Elo (upper bound +4.15), and it does not show a loss.

**Reported reads** (no rule; seed 2026112931):

| Read | Games | E (Elo) [95 %] | File |
|---|---|---|---|
| G3 vs kC, 64 sims | 4,800 | −1.66 [−8.74, +5.41] | `G3/run/contrast_kC64.json` [`9f5fc1ee`] |
| G3 vs the SL base, 64 sims | 4,800 | **+8.69 [+1.27, +16.10]** | `G3/run/contrast_SL64.json` [`7c40231a`] |
| G3 vs RO, 16 sims | 3,200 | −5.97 [−15.62, +3.68] | `G3/run/contrast16.json` [`2bb279d0`] |
| G3 vs RO, 1 sim | 3,200 | **−97.72 [−109.57, −85.86]** | `G3/run/contrast1.json` [`385c773c`] |

Every seat had 0 max-plies draws.

**Where the chain stands.** SL base → kC → RO → G3 sits at about +8 over the SL base:
- kC vs the SL base read +8.52 [+4.00, +13.05] (evidence log, 11-26);
- G3 vs the SL base reads +8.69 [+1.27, +16.10].

The steps after kC did not add a measured gain over the base. The two reads against the base are separate matches
(kC vs the SL base: 12,800 games, seed 2026112612; G3 vs the SL base: 4,800 games, seed 2026112931), and G3's ±7.4
interval cannot separate +8 from +15.
- **G3 vs kC.** G3 vs kC reads −1.66 [−8.74, +5.41], next to RO vs kC +5.54 [+1.20, +9.87].
- **The selection reading.** That pattern is consistent with RO's gain over kC having been partly selection: RO was 1
  of 5 kC children scanned, the only one whose interval cleared 0.
- **This is not claimed.** The reads are separate matches on different seeds and opening draws. Elo is not transitive
  across them, and G3 is a different net from RO.

**The 1-sim read is an observation; its cause is unread.**
- G3 vs RO at 1 sim is −97.72 [−109.57, −85.86]. In the no-rescale run, RO vs kC at 1 sim read +26.17 [+13.52, +38.81]
  (`~/chess-artifacts/operations/rl-policy-norescale/run/contrast1.json` [`5b9fc748`]).
- The 1-sim arena is the value-veto instrument: under the training search shape the veto scale is S = 5.1. It measures
  how a single network evaluation steers the move, not search strength.
- A diagnosis is commissioned separately. This record makes no causal claim. Two facts belong beside it:
  - G3's value head was trained outcome-only from RO's baked head, then recalibrated with RO as the reference (T 0.6581);
  - RO's value saturation is the open observation in Amendment 1.

**The recipe took effect** (every check passed):
- **Collect** (`G3/run/collect_check.json` [`080b7b00`]): 27,955 games, 2,846,291 rows, actor RO, settings equal to
  `collect_C`'s but the seed. `game_resumes` is empty, so no collect was resumed and the resume confound does not apply.
- **Fidelity gate** (`G3/run/rt_fidelity.json` [`8dbac8b4`], the Amendment 1 gate):
  - 147 class rows (3.27 %);
  - outside the class, 4,353 of 4,353 reproduce;
  - (b) 4,500 of 4,500;
  - (c) worst 4.9e-5.
- **Training:**
  - 5,286 updates, equal to the plan (`G3/run/train_G3.check.json` [`32d959bc`]);
  - 2,706,342 trainable rows, each presented once;
  - `same_G3` has all 13 checks true (`G3/run/same_G3.json` [`e28fcdf3`]): the retarget of this collect, rescale false,
    gen0 and init are RO, RO's settings except seed / snapshots / multiplier, outcome-only value.
- **Smoke:** peak reserved 16.96 GiB over 3 updates (`G3/run/smoke_mem_G3.json` [`ff6531ac`]). Realised group-0 lr after
  update 1 is 5.9999999992e-05 (`G3/run/lr_G3.json` [`4d89e88f`]). The optimizer check is ok (`G3/run/opt_G3.json`
  [`a79cd120`]).
- **Recalibration** against RO (`G3/run/recal_bounds_G3.json` [`5aaadd14`]): the final fit is T 0.6581, b −0.2258,
  inside the box, and R2 is ok against the half-way snapshot (T 0.6429).
- **Bake** (`G3/run/G3_baked.pt.json` [`57dc0859`], `G3/run/G3_baked.pt.verify.json` [`92384d36`]): the policy is
  bit-identical. `G3_baked.pt` sha256 is `f2b8022f4d4359ef44a9f2a7ff12dc727f12abe095cd7aaf926f19e88e4096b0`.

**Watch items from Amendment 1, as read:**
- G3's own fitted T is 0.6581, a little less sharp than RO's 0.6245. It is applied on top of a head that RO's bake had
  already sharpened, so the compounding hypothesis is neither confirmed nor refuted by one value.
- No next collect exists, so the ±1 share was not measured again.

### Timeline (EST)

| Time | Event |
|---|---|
| 11-28 22:21:10 | Launch, launcher `b992730f…`; `collect` starts |
| 11-29 03:44:13 | Collect sealed (18,786 s active); `ckcollect` ok; `retarget` starts |
| 03:57:07 | `rtcheck` (ok, `changed_frac` 0.754) |
| 04:05:24 | **HOLD**: `rtfid` (a) 4,411 of 4,500; `HOLD_RETARGET`, launcher exit 1; nothing trained |
| — | Amendment 1 (#1566, merged as `ea68f6f14`): the fidelity gate on saturated roots, launcher `d32e55fc…` |
| 04:41:56 | `HOLD_RETARGET` and the failing `rt_fidelity.json` moved to `run/held_20261129T094156Z/` (`G3/run/held_20261129T094156Z/rt_fidelity.json` [`02d0ba40`]) |
| 04:42:02 | Inputs migrated once (`inputs.pre_amend1.txt`) |
| 04:42:08 | Relaunch; collect / ckcollect / retarget / rtcheck skipped; `rtfid` passes |
| 04:42:31–05:45:00 | plan, smoke, train (04:49:20–05:25:10), opt, same_G3, fits, bounds, bake |
| 05:45:52–07:45:38 | Deciding seats, looks 1 and 2 |
| 07:45:39 | `read64_2`: final, no extension |
| 07:45:39–09:59:52 | Reported seats: kC, SL base, 16 sims, 1 sim |
| 09:59:54 | `G3_DONE`, launcher exit 0 |

Source: `G3/run/resume.log` [`777b4222`]. Wall time was 11.6 h including the 37-minute hold.

**Output hashes.** `~/chess-artifacts/operations/rl-gen3-from-ro/SHA256SUMS.outputs` covers 125 files: every json,
exit, log and txt file in `run/`, the held files, the fits, the train manifest and metrics, the arena game logs,
results, PGNs and logs, and `G3_baked.pt`. It does not cover the pools. Its sha256 is
`df59c66ddf6ad549e980bf34a974c0bc96c5df7c0bc34be03354b94ba6bd1aee`.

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

`~/chess-artifacts/operations/rl-gen3-from-ro/` (as registered; **Amendment 1 supersedes the launcher and `SHA256SUMS` hashes below**):

| File | sha256 | What |
|---|---|---|
| `launch_g3.sh` | `b992730f0282df530878a8b8cbf5e4a9b814202aa0f9da794d4d727b7e3898df` | the launcher |
| `SHA256SUMS` | `586e43995631abf64eb76400938be58ec2b61cd912f72a851979eeca1a9f984f` | pinned by the launcher; lists the next three |
| `contrast_g3.py` | `10046a10…` | the reading and rule |
| `gpu_guard_g3.sh` | `59f66d87…` (also pinned in the launcher) | the no-rescale guard with stage `g3`, this bank's release file and lock, and the no-rescale, pre-cooldown, value follow-up and deep/fast locks taken read only |
| `gpu_scan.sh` | `d1aee351…` | copied, as the guard pins |

Also stamped here (neither the launcher nor `SHA256SUMS` pins them):
- `test/ckpt_peek.py` [`a62a2434`] and `test/ro_saved_lr.txt` [`6940adb2`]: RO's saved lr;
- `G3/test/pre_amend1/harness_g3.sh` [`9b5f1eb7`] and `G3/test/pre_amend1/fake_g3.py` [`931eae3e`]: the harness as registered (Amendment 1 extends both).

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

1. `sha256sum ~/chess-artifacts/operations/rl-gen3-from-ro/launch_g3.sh` must print `b992730f…` (full value above; after Amendment 1, `d32e55fc…`).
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

**Files:** `G3/test/pre_amend1/harness_g3.sh` [`9b5f1eb7`] with `G3/test/pre_amend1/fake_g3.py` [`931eae3e`].
- The default pass: **21 of 21 pass** (`G3/test/pre_amend1/harness_g3.out` [`6b2530b9`]).
- A second run with a smaller fake edge took the extension path: 21 of 21 (`G3/test/pre_amend1/harness_g3.extend.out`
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

## Amendment 1: the fidelity gate on saturated roots (2026-11-29)

### What happened

The launch (launcher `b992730f…`, 22:21 EST 11-28) held at `rtfid` with `run/HOLD_RETARGET` at 04:05:24 EST 11-29
(launcher exit 1). Nothing was trained. Every earlier stage passed:
- **collect:** sealed after 5.4 h wall; 27,955 games, 2,846,291 rows;
- **`ckcollect`:** ok;
- **`retarget`:** 12.9 min;
- **`rtcheck`:** ok, `changed_frac` 0.754.

`rt_fidelity.py` failed only check (a):
- (a) the rescale-ON rebuild reproduced the stored target on **4,411 of 4,500** sampled rows (98.02 %; worst miss
  0.811). The gate needs ≥ 99.9 %.
- (b) the rescale-OFF rebuild reproduced the retarget on 4,500 of 4,500.

### Evidence

These scans are mine, on the CPU and read only, confirming Codex's diagnosis. Banked in `G3/amend1/`.

**The gate's own sample** (`G3/amend1/sample_G3.json` [`78e5a207`], tool `G3/amend1/fid_scan.py` [`757d52f2`]):
- **All 89 misses are saturated roots.** Every entry of the replay's completed-Q vector lies on one side within 0.001
  of ±1, |root_node_q| ≥ 0.999, and the spread (max − min) is at most **3.2008e-5**.
- **With the class rule below** (cutoff 3.3e-5), the class holds 147 rows, and all 89 misses are among them. Outside the
  class, **4,353 of 4,353** rows reproduce.
- **On class rows the no-rescale target is the prior.** Its max distance to the normalised prior is 4.9e-5.
- **pool_C's same sample** (`G3/amend1/sample_poolC.json` [`e26006b3`]): 3 misses (4,497 of 4,500, as the no-rescale run
  read). All 3 are in a 31-row class, and 4,469 of 4,469 reproduce outside it.

**The whole pool**, every rebuildable row (`G3/amend1/pool_G3.json` [`ab4dc09d`], `G3/amend1/pool_poolC.json`
[`f12b737a`]):

| | G3 | pool_C |
|---|---|---|
| Rows / rebuildable | 2,846,291 / 2,813,414 | 2,785,627 / 2,752,092 |
| Class rows (rule below) | **86,177** (3.06 % of rebuildable) | **32,323** (1.17 %) |
| All saturated one-sided roots (no spread cutoff) | 121,097 (4.30 %) | 93,937 (3.41 %) |
| Check (a) misses, all rows | 49,718 (1.77 %) | 7,191 (0.26 %) |
| ... of them in the class | 48,299 | 6,064 |
| ... saturated one-sided, spread above the cutoff | 502 (spread ≤ 1.05e-4) | 925 (≤ 1.17e-4) |
| ... outside the one-sided set | 917 | 202 |
| Check (a) reproduction outside the class | 99.948 % | 99.959 % |
| Stored `root_net_value` exactly ±1 | **42,457** | **61** |

Notes on the table:
- **The 917 and 202 misses outside the one-sided set are the same signature** (`G3/amend1/nonsat_G3.json` [`2886273a`],
  `G3/amend1/nonsat_poolC.json` [`658cbf37`], tool `G3/amend1/nonsat_fail.py` [`851e4085`]). Every completed Q is within
  1e-4 of ±1, on one side, with spread ≤ 7.0e-5. They miss the set only through |root_node_q| < 0.999 (median 0.98).
- **So every check-(a) miss in either pool is a root whose completed Q all sit within 0.001 of ±1, with spread ≤
  1.2e-4.** I found no miss of any other kind.
- **Codex's counts are confirmed.** Class G3 86,177, pool_C 32,323; in-class misses 48,299 and 6,064; net value ±1
  42,457 vs 61.
- The decisive-game shares are similar: 49.50 % (G3) vs 49.86 % (`collect_C`), from the collect manifests.

### Mechanism (pin `d08b03adb`)

- **Q is stored at float32.** `finalize.py:1275–1280` stores each root's completed child Q (and log prior and visits)
  as float32. The root net value is stored as float32 too (`root_net_value`, read at `finalize.py:1284`). The search
  computed them in float64.
- **The float32 spacing near 1 is 5.96e-8.** A root whose completed Q all sit within ~1e-4 of +1 (or −1) therefore keeps
  only a few hundred to a few thousand representable values across its spread (3e-5 / 5.96e-8 ≈ 500).
- **The stored target divides that spread out.** It is the rescaled one: `gumbel.py:1163`,
  `completed = completed / max(max_q - min_q, 1e-8)`, then × the root σ scale (11.4 at 64 visits, 15.8 at 108). The
  collect computed it from the search's float64 Q; the statistics were rounded to float32 only afterwards, when the row
  was serialised. A spread of a few 1e-5 is stretched to [0, 1], so a float32 rounding of one Q moves a reconstructed
  logit by up to about σ × 5.96e-8 / spread.
- **So the failure is reconstruction sensitivity, a loss of information in the serialised root statistics.** The
  stored target was computed at collect time from float64 Q and cannot be reproduced from the float32 statistics,
  however correct the rebuild is. It is not shown to be wrong: on these rows the min-max rescale turns Q differences
  ≤ 3.3e-5 into a confident target. Those are genuine search values, but the differences are far below any meaningful
  value resolution.
- **What the stored target looks like there** (the 147 class rows of the gate sample, numpy; the reviewer of #1566
  measured the same and I re-ran it): on 73 % of them the stored rescaled target is more than 0.05 from the normalised
  prior (max |stored − prior| median 0.28, worst 0.92), while the retarget's no-rescale target is within 2.5e-4 of the
  prior on every one.
- **The no-rescale target has no division.** Its logit spread is σ × spread ≈ 1e-4 to 1e-3, so the target is the prior
  to within 1e-3: check (c) below, worst 4.9e-5 on the sample.
- **Retarget is fine.** The retarget output (check (b), 4,500 of 4,500) and `rt_check` are unaffected.

### The change

**New gate: `rt_fidelity_a1.py`.** It is in this bank (`5131a488…`, listed in `SHA256SUMS`) and is
`~/chess-artifacts/operations/rl-policy-norescale/rt_fidelity.py` [`366e8c86`] with check (a) restricted plus two new checks. The no-rescale bank's file is not modified.

**The saturated class.** A sampled row is in the class iff, over its support, all three hold:
- the replay's completed-Q vector (visited children their stored Q; unvisited the mixed value, as
  `_completed_q_transform`) has every entry ≥ 0.999 or every entry ≤ −0.999;
- |root_node_q| ≥ 0.999;
- the spread is ≤ **3.3e-5**.

**About the cutoff.** The 3.3e-5 cutoff was **chosen from the replay**: it is the smallest round value above the
largest failing spread in the sample, 3.2008e-5. It is narrower than the worst-case reach of float32 rounding: a 1e-3
target miss needs a logit error of about 4e-3, so spread ≲ σ × 5.96e-8 / 4e-3 ≈ 1.7e-4 at 64 visits and 2.4e-4 at 108.
The whole-pool misses reach 1.05e-4 (G3) and 1.17e-4 (pool_C), inside that bound.
- A narrower class exempts fewer rows, so the gate is stricter for it, never laxer. The whole-pool precision misses
  just above the cutoff (502 in G3) and those with |root_node_q| < 0.999 (917) still count against (a').
- I kept the root-Q clause from the coordinator's rule for the same reason, although the mechanism does not need it.

**Checks** (each a HOLD on failure):

| Check | Rule | G3 sample | pool_C sample |
|---|---|---|---|
| (a') | rescale-ON reproduces the stored target (1e-3) on ≥ 99.9 % of rows **outside** the class | 4,353 / 4,353 | 4,469 / 4,469 |
| (s) | the class is ≤ 4 % of the sample (else HOLD: the exemption is no longer small) | 147 (3.27 %) | 31 (0.69 %) |
| (b) | rescale-OFF reproduces the retarget (1e-6) on **every** row (unchanged) | 4,500 / 4,500 | 4,500 / 4,500 |
| (c) | on class rows the rescale-OFF rebuild is within 1e-3 of the normalised prior | 147 / 147 (worst 4.9e-5) | 31 / 31 (3.6e-5) |

Runs: `G3/amend1/rt_fidelity_a1.G3.json` [`8dbac8b4`] and `G3/amend1/rt_fidelity_a1.poolC.json` [`716a45f8`], both
written there, not to `run/`.

**`launch_g3.sh`:**
- `rtfid` runs `$GB/rt_fidelity_a1.py` instead of the no-rescale bank's `rt_fidelity.py`.
- The recorded `inputs.txt` of the registered launch (`PRIOR_INPUTS_A1`, exactly) is accepted **once**. It is moved to
  `inputs.pre_amend1.txt` and replaced; any other difference still refuses (84). This is the no-rescale Amendment 1
  pattern.
- Nothing else changed. The registered launcher, `SHA256SUMS` and harness files are kept byte for byte in
  `G3/test/pre_amend1/`.

| File | sha256 |
|---|---|
| `launch_g3.sh` (amended) | `d32e55fcdc1d3aa52cd9874019ca01c2c908852a3c9bd025b2801407490e1f6f` |
| `SHA256SUMS` (amended; adds `rt_fidelity_a1.py`) | `4a5daac92d90ae0cc3f2219a132bccb573ba787e5ceb509a8bed9ef9e63845cf` |
| `rt_fidelity_a1.py` | `5131a48818ce18ac15e699e3214ed971c85dc14e6b9b4285c89e5cf1a70dd38e` |
| `test/pre_amend1/launch_g3.sh` (as launched) | `b992730f0282df530878a8b8cbf5e4a9b814202aa0f9da794d4d727b7e3898df` |

### Harness

`G3/test/harness_g3.sh` [`49144f0a`] with `G3/test/fake_g3.py` [`1143d946`] and `test/stub_pin/`, a numpy stand-in for
`rebuild_improved_policy` / `gumbel_cfg_for`: **25 of 25 pass** (`G3/test/harness_g3.out` [`034f68c9`]).
- **The fake collect now carries root statistics.** It has one saturated root per shard: Q within 1e-6 of +1, the
  stored target built from the float64 Q, and Q stored at float32, as the real ones are.
- **Both gates run for real** with the stand-in. The real `rt_check.py` passes on the fake retarget.

**What it proves:**
- **The registered launch reproduced.** With the pre-amendment launcher:
  - an interrupted collect, then the relaunch resumes it;
  - `rt_fidelity.py`'s (a) misses on the saturated rows while (b) holds;
  - `HOLD_RETARGET`, nothing trained.
- **The Amendment 1 resume:**
  - after the `held_<UTC>` move, a recorded `inputs.txt` that is not exactly `PRIOR_INPUTS_A1` is refused (84);
  - with it, the inputs migrate once;
  - collect, ckcollect, retarget and rtcheck are skipped (no collect or retarget call);
  - `rtfid` reruns `rt_fidelity_a1.py` and passes: class rows are exempt and miss (a), and every row outside
    reproduces;
  - the full pass completes.
- **A miss outside the class holds.** Two ordinary rows per shard swap stored targets: (a') fails, (c) still passes,
  `HOLD_RETARGET`, nothing smoked or trained.

### Resume

- Completed steps keep their outputs.
  - `collect`, `ckcollect`, `retarget` and `rtcheck` have exits that read 0, so they are skipped.
  - `rtfid` (exit 1) reruns on the CPU, then the run continues at `plan`.
- The held files are moved, never deleted:
```bash
G=~/chess-artifacts/operations/rl-gen3-from-ro
sha256sum $G/launch_g3.sh                     # d32e55fcdc1d3aa52cd9874019ca01c2c908852a3c9bd025b2801407490e1f6f
U=$(date -u +%Y%m%dT%H%M%SZ); mkdir $G/run/held_$U && mv $G/run/HOLD_RETARGET $G/run/rt_fidelity.json $G/run/held_$U/
setsid nohup bash $G/launch_g3.sh >> $G/run/g3.log 2>&1 < /dev/null &
```
- `G3_GO` and the `g3` release line are already in place. The guard re-checks that the GPU is idle at launch and again
  before `smoke_G3`.

### What this adds (open, not resolved here)

- **RO's value output saturates far more often than kC's.** RO's net returns a stored root value of exactly ±1 on
  42,457 G3 rows. kC returned it on 61 pool_C rows, at similar decisive-game shares (49.50 % vs 49.86 %). The saturated
  class is 2.7 times as common (3.06 % vs 1.17 % of rebuildable rows).
  - A possible cause is RO's recalibration: its bake divides the value logits by T 0.6245 and shifts the draw logit by
    −0.356, which sharpens the WDL.
  - This amendment does not test that. It is an open observation about RO, and it may matter for G3's value training,
    for the arena and for the next generation's recalibration.
- **A new confound.** About 1.7–3 % of G3's training rows train the policy toward approximately the prior:
  - 86,177 class rows (3.06 %), where (c) shows the no-rescale target equals the prior to 1e-3 on the sample;
  - 48,299 of them (1.70 % of all rows) are rows whose stored rescaled target cannot be reconstructed from the
    float32 statistics.

  Under the stored target those rows would instead train toward a confident target built from Q differences ≤ 3.3e-5
  (far from the prior on 73 % of sampled class rows, above). This is part of the no-rescale target's effect on G3 and
  adds to the "no control arm" confound: a G3 result also carries RO's value saturation.
- **RO's move choice on those rows.** The collect's actor samples its played moves from the stored rescaled target
  (temperature 0.5 decaying to 0.1). So on about 1.7 % of G3's rows (the 49,718 irreproducible rows; 7,191,
  0.26 %, in kC's pool_C), RO's move choice was driven by Q differences ≤ 1.2e-4 (the whole-pool bound on those rows;
  ≤ 3.3e-5 on the 48,299 class rows among them). The collect statistics, verified
  from the manifests (the reviewer of #1566 listed the same), show no damage that can be attributed to it. None is
  claimed:

  | Collect | G3 (actor RO) | `collect_C` (actor kC) |
  |---|---|---|
  | Mates | 6,628 | 7,222 |
  | Tablebase-adjudicated share | 55.2 % | 53.3 % |
  | Decisive share | 49.50 % | 49.86 % |
  | Mean game plies | 118.2 | 116.1 |
- **Likely cause of RO's saturation (hypothesis): bake temperatures compound along the chain.** Each bake divides the
  value head's last-layer logits by its fitted T, and the next generation trains from the baked file.
  - kC's T is 0.701 (`VOL/kC_baked.pt.json` [`309d5c91`]).
  - phase B arm C (blend value) fitted 0.721 (`DF/stage2/phaseb/C_baked.pt.json` [`01034768`]).
  - Step 2 arm O (outcome-only) fitted 0.622 (`VF/step2/O_baked.pt.json` [`66fa4d4c`]).
  - RO (outcome-only) fitted 0.6245, applied on top of the already sharpened `kC_baked.pt`
    (`~/chess-artifacts/operations/rl-policy-norescale/run/RO_baked.pt.json` [`3d470c67`]).

  If the hypothesis holds, a chain sharpens every generation. The outcome-only arms fit about 0.62 against about 0.72
  for the blend arm.
  - **Watch items:** G3's own fitted T (`run/fits_G3/recal_final.json`), and the share of `root_net_value` = ±1 in the
    next collect.
  - **Gate margin:** gate (s) caps the saturated class at 4 % of the sample, and G3 is at 3.27 %. A later generation
    whose class grows past the cap HOLDs at `rtfid`, by design.
