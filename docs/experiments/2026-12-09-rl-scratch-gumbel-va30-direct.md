# 2026-12-09: RL — the direct VA30 − VA26 match: did the loop's self-play matches understate VA26 → VA30? (reported only; READ 2026-12-09: not resolved)

> **Read 2026-12-09 (reported only; no rule, changes no recipe).** The direct match reads VA30 − VA26
> +13.5 [−8.9, +36.0] at 100 sims and +34.4 [+11.3, +57.9] at 256. The registered reading names the
> gap between outside and direct **not resolved**: +21.8 [−8.6, +50.5] over both depths. The
> outside / direct ratio is 1.91 [0.71, 6.25], against 0.35 [0.16, 0.58] for VA21 → VA26. See
> [Readout](#readout-2026-12-09) at the end; the registration text is unchanged.

Bank: `rl-scratch-gumbel-20261206`. Writes only under `run_x_VA_VA/` (four new match directories and their summaries),
its own three log / pid files and lines in `arms.log` (Recovery). It is started by hand **after the [VA27 optimizer
comparison](2026-12-09-rl-scratch-gumbel-va27-optimizer.md) has finished**; the readiness check enforces only that the
two never overlap (Readiness). It also refuses while any other bank driver runs. Nothing is launched by this record; the
coordinator starts the driver by hand.

**Reported only.** There is no rule and no word, and the result changes no recipe.

Parents:

- [ladder 2](2026-12-08-rl-scratch-gumbel-ladder2-outside-transfer.md) (TRANSFERS; its Limits name this match);
- [the equal-compute / arm Q record](2026-12-08-rl-scratch-gumbel-equal-compute-and-arm-q.md) (VA27–VA30 were trained
  there as run 1's control);
- [the VA extension](2026-12-08-rl-scratch-gumbel-va-extension.md) (the direct VA26 − VA21 match the ladder 2 ratio
  uses).

## Why

Ladder 2 measured the loop's gain through Stockfish on two stretches of VA's trajectory:

| stretch | through Stockfish, 100 sims (e1600) | 256 sims (e1900) | direct self-play |
|---|---|---|---|
| VA21 → VA26 (all 800 pairs) | +31.0 [+8.5, +53.4] | +28.2 [+4.3, +52.2] | +92.0 [+68.3, +116.5] / +78.2 [+55.6, +101.4] (pooled 800 games) |
| VA26 → VA30 (pairs [0, 400)) | +52.8 [+18.9, +86.6] | +38.8 [+4.6, +73.0] | **none** |

For VA21 → VA26 the outside gain is about a third of the direct one (0.35 [0.15, 0.57]). For VA26 → VA30 there is no
direct match. The only self-play evidence is the loop's four step matches at 100 sims. They sum to −4.2, about
[−70, +61] if steps added, and they are all on the same 200 opening pairs (seed 2026120602). Against +52.8 outside,
that is about 1.5 standard errors: the point estimates say the loop's own matches understated this stretch, but that
is not resolved. Step sums have run low before (steps 22–26 sum to +61.8 against the direct +92.0), and there is no
256-sim self-play reading of the stretch at all.

The match below is that missing direct reading, played the way VA26 − VA21 was played. It settles whether the loop's
self-play matches understated or overstated VA26 → VA30. It also says whether "about a third" holds beyond one
contrast.

## Design

- **Nets.** VA30 (candidate) and VA26 (reference), both averages: `run_VA/loop/gen_0030/train/model_avg.pt` (sha256
  `fcd46342…`) and `run_VA/loop/gen_0026/train/model_avg.pt` (`b1442231…`). The readiness check requires each train
  manifest to name that sha and each file to hash to it.
- **One fixed final sample, as the VA extension's VA26 − VA21.** Two 400-game blocks per depth at 100 and 256 sims,
  seeds 2026120602 (block 1) and 2026120603 (block 2): 800 games per depth. Only the pooled 800-game reading per depth
  is read. Block 1 alone is descriptive.
- **The loop's match settings.** `launch_scratch_VA.sh xmatch` (unchanged, sha256 `3c798d1b…`) with `ARM` unset and
  `XCS=1.0`: the EVAL book at 16 plies, temperature 0.1, no root noise, cold tree, threefold, 600 plies, `c_scale` 1.0
  on both seats.
- **The same code as every registered block so far.** It is the path the VA extension's block 2, run 1 and run 2
  used. With `ARM` unset the launcher runs `arena_standard.py` from its default pin `7617972af`. VA's pin `5bc99931f`
  differs from `7617972af` only in training files (`simple_rl/learn.py`, `lineage.py`, `weight_average.py`,
  `scripts/simple_rl_loop.py`), so the match code is VA's.
- Match directories `run_x_VA_VA/arenas/g0030_VA_vs_VAg26_cs1.0`, `…_seed2026120603`, `…_s256` and
  `…_s256_seed2026120603` (new; none exists).

```bash
env -u ARM XA=VA XB=VA XGEN=30 XGEN_B=26 XCS=1.0 launch_scratch_VA.sh xmatch                              # 100, block 1
env -u ARM XA=VA XB=VA XGEN=30 XGEN_B=26 XSEED=2026120603 XCS=1.0 launch_scratch_VA.sh xmatch             # 100, block 2
env -u ARM XA=VA XB=VA XGEN=30 XGEN_B=26 XSIMS=256 XCS=1.0 launch_scratch_VA.sh xmatch                    # 256, block 1
env -u ARM XA=VA XB=VA XGEN=30 XGEN_B=26 XSIMS=256 XSEED=2026120603 XCS=1.0 launch_scratch_VA.sh xmatch   # 256, block 2
blocks_rule.py pool <block 1> <block 2> --cand <VA30 avg sha> --ref <VA26 avg sha> --sims {100,256}
va30_direct.py report <bank>
```

**Checked per block** (`va30_direct.py check`; a block that fails stops the driver INVALID, exit 12):

- DONE;
- candidate and reference sha = VA30's and VA26's sealed averages;
- the depth's sims on both seats, and the block's seed;
- 400 games in 200 complete pairs (both colours of each pair), every game scored, one `games.jsonl` header with the
  same seed;
- `c_scale` 1.0 on both seats.

## The one pre-stated reading (reported only)

`va30_direct.py report`, standard library only, from per-game rows:

- **direct** = VA30 − VA26 pooled over the two blocks per depth: Elo at the mean pair score, ± 1.96 SE;
- **outside** = ladder 2's VA30 − VA26 through Stockfish on pairs [0, 400), at e1600 for 100 sims and the frozen
  calibration rung (e1900) for 256, paired by opening pair (delta method). These are the banked cells; nothing is
  replayed;
- **ratio** = outside / direct per depth and over both depths (sum over sum), with a percentile bootstrap: 2,000
  resamples, seed 2026121001. The ladder's pairs are resampled jointly for both nets, and across depths for the
  both-depths row. Each direct block's pairs are resampled within the block. Resamples whose direct value is ≤ 0 have
  no ratio; they are counted and printed, and the ratio line says so;
- **gap** = outside − direct (per depth, and the mean over both depths) with its bootstrap interval. **It names the
  direction:** "self-play understated" if the both-depths gap's 95 % interval lies above 0, "self-play overstated" if
  it lies below 0, "not resolved" otherwise. The gap is used because it is defined when the direct reading is near or
  below zero, where a ratio is not.

**Printed beside it, by the same code:** the VA21 → VA26 ratio and gap, from ladder 2's 800 deciding pairs over the
VA extension's pooled direct match. On the banked rows it reads ratio 0.34 [0.10, 0.64] at 100 sims, 0.36 [0.06, 0.72]
at 256 and 0.35 [0.16, 0.58] over both depths. The mean gap is −55.5 [−78.6, −32.7]: "self-play overstated". These
agree with ladder 2's record to within bootstrap-seed noise (0.34 [0.09, 0.63], 0.36 [0.05, 0.74], 0.35 [0.15, 0.57]).

**What the reading can show:**

- **understated**: the loop's own matches missed part of VA26 → VA30 that an outside opponent sees. Together with
  VA21 → VA26's "overstated", the self-play/outside relation is not a stable factor on this trajectory.
- **overstated**: the same direction as VA21 → VA26. The two ratios are then read side by side (no test between them
  is registered).
- **not resolved**: the direct match cannot place VA26 → VA30 relative to the outside reading.

**Power, stated before the run.** The both-depths gap has a 95 % half-width of about 30 Elo, and the outside mean is
+45.8. "Understated" therefore needs a direct reading below about +16 (mean of the two depths), "overstated" one above
about +76; between them the label is "not resolved". A third (direct near +130) would be resolved; a direct reading
near the outside one would not be told from either side. (The half-width is the null fixture's, +28.4 [−1.5, +57.7]
in the dry runs below.)

None of these changes a recipe or a registered word. The loop's yardstick consequence (self-play screens, ladder cells
confirm) is ladder 2's and stands.

## Readiness, driver, recovery

**`check_va30_direct_ready.sh`** (before every block) refuses unless:

- `launch_scratch_VA.sh` is the registered file, and the xmatch path's worktree is at `7617972af` with no tracked
  edits;
- `va30_direct.py` and the unchanged `blocks_rule.py` are the registered files;
- VA26 and VA30 are sealed: each manifest names the registered `model_avg` sha256, and the file hashes to it;
- **the VA27 optimizer comparison is not running**: `run_VA27_optimizer/report.json` exists, or no live process runs
  `va27_optimizer_driver.py`. A VA27 driver that died before its report also satisfies this, so the match can run
  before a resumed VA27 comparison finishes. That is safe: the two cannot overlap (each refuses while the other's
  driver is live), and this match reads only sealed nets. The coordinator starts it only after the VA27 comparison's
  finished line. Its driver lives under the bank, so while it runs the next condition refuses as well;
- this PR is merged;
- no `STOP_ALL`;
- no other bank stage or driver runs: no live `launcher.pid` in a `run_*` directory except `run_x_VA_VA`, no live
  `arms_*.pid` except `arms_V30.pid`, and no live process running a bank `*.sh` or `*.py` that is not an ancestor of
  the check;
- no dry-run override (`V30_FAKE_MERGED`, `V30_PINW`) on the registered bank.

**`run_va30_direct.sh`:**

- At start it verifies the check's sha256, and it refuses its dry-run overrides (`V30_PY`, `V30_L`, `V30_READY`) on
  the registered bank. Both refusals exit 9 before anything is written.
- It plays the four blocks in order (100 / 1, 100 / 2, 256 / 1, 256 / 2), with readiness and `STOP_ALL` before each.
- It checks each block, logs block 1 and the pooled reading per depth, then the pre-stated reading line by line, then
  "VA30 direct: finished".
- A block is the unit of resume. The launcher skips a block with DONE, and a block without DONE is played whole on the
  rerun.
- Exit codes: 0 done or `STOP_ALL`; 1 a block failed (rerun resumes); 3 not ready; 9 refused; 12 INVALID.

**The command** (the coordinator runs it once the VA27 comparison has finished; never started automatically):

```bash
cd <bank> && setsid nohup ./run_va30_direct.sh >> launch_V30_driver.out 2>&1 < /dev/null &
```

**Launch notes.**

- **Start it from a clean shell.** The driver does not strip an inherited gate-pass marker or `CUDA_VISIBLE_DEVICES`
  from its environment, and both pass through to the launcher and the arena.
- **The VA27 condition matches any command line that names `va27_optimizer_driver.py`,** including a `grep` or
  `tail` naming that file. That only ever errs toward NOT READY; close such a process and rerun.

**Recovery.** It writes the four new match directories, four `xmatch_g0030_vs_g26*.txt` summaries and appended lines in
`timeline.txt` under `run_x_VA_VA/` (plus `launcher.pid` while a block runs, and a `.partial_<time>` aside for a block
that did not finish), `launch_V30.out`, `launch_xV30.out`, `arms_V30.pid` (removed on exit) and lines in `arms.log`.
Rollback = delete the four match directories, their `.partial_*` asides and the four summaries (owner). It touches no live
yaml, production run or shared input. **Banked** (rule 4): every block's `games.jsonl` (seed, pair, colour, result),
`results.jsonl` with its recorded search, and PGN.

## Cost (from banked block timings)

| block | banked timing | ≈ time |
|---|---|---|
| 100 sims × 2 | VA26 − VA21's 100-sim xmatch blocks took 2.92 and 2.90 min; run 1's D26 − VA30 took 2.73 and 2.67 | 5.8 min |
| 256 sims × 2 | VA26 − VA21's 256-sim block 2 took 7.25 min; run 1's took 6.73 and 6.70 | 14.0 min |
| readiness, launcher gate (≈ 40 s each) | | 2.8 min |
| **total** | | **≈ 0.4 GPU-h** |

## Dry runs (CPU only; stub banks, a stub launcher that writes the real files, the real driver, check and reading)

The stub banks hold copies of the real VA26 / VA30 manifests, with the model files linked read-only for hashing; the
real ladder 2 cells for VA21, VA26 and VA30 with `calibration.json`; and the real VA26 − VA21 direct blocks. The stub
launcher names directories exactly as the real one does and writes `results.jsonl` and `games.jsonl` from a fixture
pentanomial.

**Driver** (stub launcher, stub readiness):

| scenario | exit | result |
|---|---|---|
| null (+17.4 at both depths) | 0 | four blocks, block-1 and pooled lines, then the reading: ratio 3.04 / 2.23 / 2.63, gap +28.4 [−1.5, +57.7] → not resolved, with the resamples ≤ 0 counted; VA21 → VA26 beside it (0.35, overstated) |
| direct +122 / +112 | 0 | ratio 0.43 / 0.35 / 0.39, gap −71.4 → self-play overstated |
| direct −34.9 at both depths | 0 | "not a ratio (direct ≤ 0)" at every level, gap +80.7 [+50.7, +109.0] → self-play understated |
| block 2 at 256 recorded at `c_scale` 1.4286 (mutant) | 12 | INVALID from the block check |
| block 1 at 256 fails (a refused gate) | 1 | stops; the rerun skips the two DONE 100-sim blocks, plays the failed block and the last one, exit 0, finished line |
| not ready | 3 | stops before any block |
| `STOP_ALL` | 0 | stops before any block |

**Reading mutants** (`va30_direct.py`):

- the gap's direction reversed → the −34.9 and +122 scenarios swap "understated" and "overstated" (null stays "not
  resolved");
- VA30's ladder chunks taken as c0–c7 instead of c0–c3 → stops: "ladder cell e1600_VA30_s100_c4 missing".

**Override refusals** (a copy whose registered-bank constant points at a scratch bank):

- each of `V30_PY`, `V30_L` and `V30_READY` → exit 9, nothing written;
- a check file that is not the registered one → exit 9;
- **mutant**: with the refusal block removed, the same call proceeds and writes 14 lines to `arms.log` and four match
  directories into the "registered" bank.

**Readiness check** (the real check, `REC_PR` set to a merged PR for the test, on a stub bank):

- **as is: NOT READY, "the VA27 optimizer comparison is running"**. Its driver was live at the time, so this is the
  real condition caught;
- with a `run_VA27_optimizer/report.json` in the stub: READY;
- each of these is caught: `va30_direct.py` changed by one byte; VA30's manifest naming another sha; `STOP_ALL`; a
  live `arms_*.pid`; a live `run_*/launcher.pid`; another bank script running; a placeholder PR number; `V30_PINW`
  set on the registered bank.

Installed in the bank and pointed at a stub bank, the registered check reads NOT READY for exactly the expected
reasons: the VA27 comparison is running, and PR 1882 is unmerged. The installed driver, on a stub bank with the stub
launcher, finishes with exit 0. The installed check was not run against the live bank itself. The VA27 comparison is running, and its driver calls
`check_ladder2_ready.sh` at start, which refuses while any bank script runs.

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; none launched)

| file | sha256 | role |
|---|---|---|
| `run_va30_direct.sh` | `9b5a7ad7465de60402d0da26e15a0eec9638e5d023b5ff872f7d47319f9d2ba2` | driver (pins `check_va30_direct_ready.sh`) |
| `check_va30_direct_ready.sh` | `8f085e83cc135c1591c752635f332eb1a3b52029d04935b6e35acd7cbe9031d2` | readiness (`REC_PR=1882`) |
| `va30_direct.py` | `5c296daeccda646b45137eed6db6452c6fdab42ca807cc9c3c0a95f3a3376ce5` | the block check and the pre-stated reading |
| `launch_scratch_VA.sh`, `blocks_rule.py` | `3c798d1b…`, `52f2ba61…` | unchanged, called |

## Confounds and limits

- **One training trajectory.** VA26 → VA30 is four generations of one loop seed.
- **Different opening samples.** The direct blocks draw from the loop's EVAL book (seeds 2026120602 and 2026120603);
  the outside reading uses ladder 2's pairs [0, 400). The same is true of the VA21 → VA26 ratio it is set beside.
- **The outside reading is half of ladder 2's sample.** On those 400 pairs VA26 − VA21 read +30.9 / +13.2, against
  +31.0 / +28.2 on all 800.
- The limiter rungs are nominal (ladder 2). Only differences between nets against the same rung are read.
- The ratio is unstable when the direct reading is near zero. The direction is therefore named by the gap, and the
  ratio is printed with its count of non-positive resamples.
- No test between the two stretches' ratios is registered. They are read side by side.

## Readout (2026-12-09)

The driver started at 22:26:37 EST, 57 s after the VA27 optimizer comparison's finished line (22:25:40), and
finished at 22:49:17. Every number below was recomputed from the per-game rows by new standard-library code that
imports no bank file. That code, its output and log are in the bank's `analysis_va30direct_20261209/`, sealed by
`SHA256SUMS` (digest `bb1f4a1e49272497094bc5e670d983ca6a5deb302085801acaaa59e95dcdd319`). The driver's logged lines
agree to the printed precision, every bootstrap interval included. One exception: the VA21 → VA26 row is quoted from
the driver's log, not recomputed. It matches the value this record's dry run already reproduced from the banked rows.

### Validity

All four blocks are sealed and are the registered records:

- `DONE` present;
- candidate VA30 `fcd46342…` and reference VA26 `b1442231…`, the sealed averages;
- the depth's sims on both seats;
- seed 2026120602 or 2026120603, in both `results.jsonl` and the single `games.jsonl` header;
- 400 games in 200 complete pairs, every game scored;
- `c_scale` 1.0 on both seats.

Each block's Elo, recomputed from its game rows, equals the record's to 0.01. The readiness check passed at the start
and before each of the four blocks (5 READY lines, no refusal). Each block followed the launcher's ≈ 40 s idle gate
with no refusal or retry.

**GPU time.** 0.38 h wall (22.7 min) against the registered ≈ 0.4 h. The blocks took 3.08, 3.32, 6.50 and 6.93 min.

### Readings

| block | 100 sims | 256 sims |
|---|---|---|
| block 1 (seed 2026120602) | −6.9 [−36.7, +22.7] | +33.1 [+0.1, +66.8] |
| block 2 (seed 2026120603) | +34.0 [+0.5, +68.2] | +35.7 [+3.3, +68.8] |
| **pooled, 800 games** | **+13.5 [−8.9, +36.0]** | **+34.4 [+11.3, +57.9]** |

The two 100-sim blocks differ by 40.9 Elo, about 1.8 combined standard errors. This is descriptive; only the pooled
reading is read.

**The registered reading** (`va30_direct.py report`, recomputed):

| | 100 sims | 256 sims | both depths |
|---|---|---|---|
| outside (ladder 2, pairs [0, 400)) | +52.8 [+18.9, +86.6] | +38.8 [+4.6, +73.0] | |
| direct (pooled) | +13.5 [−8.9, +36.0] | +34.4 [+11.3, +57.9] | |
| ratio outside / direct | 3.92 [0.88, 33.36] (230 resamples with direct ≤ 0) | 1.13 [0.15, 3.95] (2) | **1.91 [0.71, 6.25]** (3) |
| gap outside − direct | +39.3 [−1.9, +76.3] | +4.4 [−36.5, +46.8] | **+21.8 [−8.6, +50.5] → not resolved** |
| beside it: VA21 → VA26, same estimator | ratio 0.34 [0.10, 0.64] | 0.36 [0.06, 0.72] | **0.35 [0.16, 0.58]**; gap −55.5 [−78.6, −32.7] → self-play overstated |

**Label: not resolved**, as the registered reading gives it. The power statement placed "not resolved" between direct
means of about +16 and +76. The direct mean of the two depths is +23.9.

### What it adds (no stronger than this)

- The direct reading of VA26 → VA30 is positive at both depths, but resolved above zero at 256 sims only.
- On this stretch the outside reading is not smaller than the direct one: the ratio's point estimate is 1.91 and its
  interval reaches 0.71. On VA21 → VA26, self-play overstated the outside gain about threefold (0.35).
- The two both-depth ratio intervals, [0.16, 0.58] and [0.71, 6.25], do not overlap. So the conversion between
  self-play Elo and outside Elo differs between the two stretches. No test between them was registered; they are
  read side by side. The two stretches share VA26's ladder cells on pairs [0, 400), with opposite signs, so the
  intervals are not independent. A joint resample of all three nets' ladder pairs still separates them. The
  difference of the both-depth gaps is +77.3; its interval is [+37.9, +117.0] or [+33.2, +115.7] on two 2,000-resample
  seeds, against the reviewer's [+38, +118]. This is a check, not a registered reading; it is banked in
  `analysis_va30direct_joint_20261209/` (`SHA256SUMS` digest `5214383a…`).
- This rests on one trajectory and 400 outside pairs for VA26 → VA30. It does not say which stretch is typical.
- It supports deciding the next extension through Stockfish (VA extension 2, registered in PR 1886) rather than by a
  self-play reading converted at a fixed ratio.

**A note on step sums.** The loop's four step matches for generations 27–30 sum to −4.35. The registration wrote −4.2,
from rounded steps: +9.56, −13.03, −15.65, +14.77. The direct match of the same four generations at 100 sims reads
+13.5 [−8.9, +36.0], and the outside reading +52.8. A sum of four 400-game step matches on one set of 200 opening
pairs carries at least four times one match's variance (about ±66 at 95 %, the half-width of the registration's [−70, +61]). It could not
reliably tell a +50 stretch from a flat one, and step sums should not be read as a stretch's gain.
