# RL: G1 depth ladder — G1 vs the SL base at 64 v 64 sims under the 256-sim check's exact settings (registered 2026-12-04; not launched)

Registration only. Nothing has run on the GPU; the coordinator holds GPU custody and launches after review.
Bank: `~/chess-artifacts/operations/rl-g1-depth-ladder-20261204/` (`DL/` below): `README.md`, `launch_ladder.sh`,
`readout_ladder.py`, `posthoc/`, `tests/`, `SHA256SUMS`. This adds no repo code. The launcher runs
`scripts/arena_standard.py` from the same detached worktree as the 256-sim check, at `PIN` = `6591d9780`.

## Why

The 256-sim check ([G1 depth verdict](2026-12-04-g1-depth-256.md)) read **NOT RESOLVED, +1.48 [−5.63, +8.58]** for
G1_baked − SL at 256 v 256 sims. Its interval lies wholly below the 64-sim read's +19.22 [+14.84, +23.59]. But two
other things changed along with sims: the draw rule (threefold vs claimable), and the opening set. EVAL rows 0–999
are a d4/c4 slice; this is a flaw in that read's registered design. So that comparison is not a depth contrast.

This record registers the clean one: the same match at 64 v 64 sims, with **everything else equal to the 256-sim
read**.

## Prior work checked (evidence log on main, grepped first)

- **No reading answers either question**: G1 vs SL at 64 sims on this slice under threefold, or G1's change with
  sims.
- **Related, not answering:**
  - The kC data-volume primary was **fragile to one opening family** (removing the 1.e4 c5 family took its LB95 below
    0; Table 1, 11-26). Opening-family sensitivity has happened here before.
  - The reviewer of #1751 posted post-hoc slice re-reads of banked 64-sim games (PR comment 7409778457). The
    analysis below was computed independently, then compared with those figures.

## Post-hoc analysis (CPU; NO rule; it cannot decide anything)

This re-reads frozen observations only: the banked game logs, sha-checked, with nothing replayed. Each opening unit
is mapped to its EVAL row by its 16-ply move list.

| Banked games, 64 sims | Subset | Units / pairs | Games | Elo G1 − SL [95 %] |
|---|---|---:|---:|---|
| Fast-volume self-play read (`r1SL`, claimable rule, pin `d08b03adb`) | all (check) | 3,200 | 12,800 | +19.22 [+14.84, +23.59] |
| | **EVAL rows 0–999** (this slice) | 804 | 3,216 | **+15.34 [+6.79, +23.89]** |
| | EVAL rows 1,000–3,999 | 2,396 | 9,584 | +20.52 [+15.43, +25.61] |
| | first move d4 or c4 | 1,404 | 5,616 | +18.99 [+12.61, +25.37] |
| | any other first move | 1,796 | 7,184 | +19.39 [+13.41, +25.38] |
| #1731 G1-vs-BT4 contrast (genuine threefold, pin `6289bfcc1`) | all (check) | 4,000 pairs | 8,000 per leg | +14.48 [+6.85, +22.11] |
| | **EVAL rows 0–999** | 1,000 pairs | 2,000 per leg | **+17.75 [+2.06, +33.44]** |
| | EVAL rows 1,000–3,999 | 3,000 pairs | 6,000 per leg | +13.39 [+4.67, +22.12] |
| | first move d4 or c4 | 1,756 pairs | 3,512 per leg | +15.64 [+4.05, +27.23] |
| | any other first move | 2,244 pairs | 4,488 per leg | +13.58 [+3.44, +23.71] |

**Estimators:**
- **Self-play rows:** the 64-sim read's own (`contrast_v.arm_excess` + `mean_ci`, the pinned file, imported unchanged).
  Per opening unit, d(o) is the seat-balanced per-game excess from G1's side; the linear slope is 694.87 Elo per unit.
- **BT4 rows:** #1731's registered contrast, Elo(G1 leg) − Elo(SL leg), with pairs matched by pair id. The interval
  is the delta method over pairs, the width check of #1731's verdict recompute.

**Both "all" rows reproduce the banked results** (+19.22 [+14.84, +23.59]; +14.48, against the registered bootstrap's
[+6.87, +22.10]).

**Files:**
- `DL/posthoc/slice_64.py` → `DL/posthoc/slice_64.json` [`db4ca30d`]
- `DL/posthoc/slice_bt4.py` → `DL/posthoc/slice_bt4.json` [`bcd8619c`]

**Against the reviewer's independent figures** (comment 7409778457):
- **Self-play read, slice:** mine +15.34 [+6.79, +23.89], the reviewer's +15.3 [+6.8, +23.9]. Identical to the
  rounding.
- **Self-play read, complement:** mine +20.52 [+15.43, +25.61], the reviewer's +20.5 [+15.4, +25.6]. Identical.
- **BT4 contrast, slice:** mine +17.75 [+2.06, +33.44], the reviewer's +17.8 [+2.4, +33.1]. The point is the same;
  each interval end differs by 0.3–0.4 Elo. The comment does not state its interval method, and mine is the delta
  method. That method difference is the likely cause; it is not checked.
- **BT4 contrast, complement:** mine +13.39 [+4.67, +22.12], the reviewer's +13.4 [+5.0, +21.9]. Same point; the
  interval differs the same way.

**What it suggests (post hoc, subgroup, no rule):**
- At 64 sims, this opening slice carried a G1 gain of roughly the full-book size in both banked data sets: +15.3 in
  self-play, under the claimable rule; +17.8 against BT4, under threefold.
- So the slice alone is unlikely to account for the drop to +1.5 at 256 sims.
- It does not isolate the draw rule in self-play, and only 804 of the 1,000 slice openings were in the 64-sim read.
- The registered measurement below is the clean test.

## Question and hypothesis

On the 256-sim check's exact openings, rule and pin, does G1's gain over the SL base change between 64 and 256 sims?

- **Shrinks with depth:** Elo(64) − Elo(256) > 0. The post-hoc reading above points this way; it does not count as
  evidence.
- **Grows with depth:** Elo(64) − Elo(256) < 0.

## Design

**Stage 1 only: G1_baked vs the SL base at 64 v 64 sims, with the 256-sim read's exact settings.**

- **Code:** `DL/launch_ladder.sh` is a parameterised copy of the depth launcher [`6b97784c`].
- **Unchanged from the 256-sim read:**
  - nets `G1_baked.pt` (`f14039d1…`) and `sl_base.pt` (`a39f900c…`), each pinned;
  - `arena_standard.py --mode matched_sims`, training search shape, temperature 0.1, `--no-gumbel-noise`,
    `--compile off`;
  - 128 concurrent games, `--eval-max-batch 4096` with CUDA graphs;
  - `--max-plies 600 --on-max-plies draw`, `--draw-rule threefold`, the production Syzygy pair;
  - seed 2026113051;
  - pin `6591d9780`, from the same PIN worktree.
- **Openings:** the **same files**. The launcher reads the depth bank's `openings/chunk_c00.txt` … `chunk_c04.txt`
  in place: EVAL rows 0–999, 200 per chunk, both colours.
- **Seats:** the same order (even chunks A then B, odd chunks B then A), 400 games per run, 4,000 games, 1,000 opening
  units.
- **The only registered difference is sims: 64 v 64 instead of 256 v 256.** The readout refuses (exit 2) if:
  - any header setting other than `sims_candidate` / `sims_reference` differs between the two reads, the search shape
    included;
  - the per-chunk, per-seat pair-id → opening maps differ;
  - G1 is off its registered side in any run.
- **The 256-sim read is used read-only, as banked.** The launcher refuses (92) unless the depth bank's
  `SHA256SUMS.v2` is [`2d9b8bbb`] and the 36 files it uses verify against it. Those are the 5 chunk files,
  `smoke.txt`, and every 256-sim run's game log, results row and exit file.

### Expected precision and cost

- **Half-width of the paired difference:**
  - The per-opening-unit SD is 0.165 at 256 sims (this slice, realized). At 64 sims on this slice it is about 0.178,
    from the post-hoc slice above (claimable rule).
  - With no correlation between the two reads by opening, the SD of the difference is about 0.242. The half-width is
    then 1.96 × 694.87 × 0.242 / √1000 ≈ **10.4 Elo**.
  - At a correlation of 0.2 (what the BT4 legs showed through shared openings), it is ≈ **9.3**.
- **Power (P(LB95 > 0)):**
  - If the 64-sim gain on this slice is the post-hoc +15.3, the difference is about +13.9, and the power is 0.74–0.83
    over that range of correlations.
  - At a difference of +17.7 (the full 64-sim +19.2 against +1.5), the power is 0.91–0.96.
- **Cost: about 1 GPU-h.**
  - Basis: the 64-sim read's two 6,400-game seats took 4,830 s and 6,262 s at the same concurrency and eval batch
    (pin `d08b03adb`). That is 3,680–4,770 games/h, so 4,000 games take 0.84–1.09 h.
  - The 256-sim read realized about 1,200 games/h. Four times fewer evaluations per move gives about 4,800 games/h,
    the top of that range.
- **Registered limits:**
  - GPU-time cap **7,200 s**;
  - a projection gate after chunk 0 (stops if chunk 0 > 1,440 s);
  - run timeout **1,800 s** (expected 5–7 min per 400-game run);
  - the same memory ceiling, 31,000 MiB on the first completed run (the 256-sim runs peaked at 8,065 MiB).

### Why no 128-sim rung

- A 128-sim point would only locate where between 64 and 256 a change happens.
- No pending decision depends on that location:
  - the G2 hold is the owner's A / B / C;
  - the registered bars and G2's marks are at 64 sims.
- It would cost about 2 GPU-h, twice this stage, for a paired difference against either end with a half-width of
  about 10. That is less decision value per GPU-hour than stage 1.
- If stage 1 reads "shrinks" and the owner wants the curve, a 128-sim rung is registered then, as its own record.

## The deciding yardstick (one command)

After the last run, the launcher runs it (CPU):

```bash
CUDA_VISIBLE_DEVICES= python DL/readout_ladder.py DL/run/arenas <depth bank>/run/arenas --base <sl_base.pt> \
  --arm-sha f14039d1f23cc9e716356d494e5214323b80341fc8de40dae635b6566fa19c4a --out DL/run/readout.json
```

**Per read:**
- The fast-volume estimator, imported unchanged and sha-checked:
  - `VF/contrast_v.py` [`2be3fee9`]: `read_log`, `arm_excess`, `mean_ci`;
  - `VF/common23/contrast_v2.py` [`ab514cae`]: `check_orientation`, `max_plies_account`, `header_settings`.
- d_s(o) = (e_A(o) + e_B(o)) / 2 is the seat-balanced per-game excess from G1's side, for opening unit o at s sims.

**Primary, paired by opening:**
- Δ(o) = d_64(o) − d_256(o); D = mean_o Δ(o), in Elo by the linear slope 1600 / ln 10.
- **95 % interval:** a percentile bootstrap over opening units. Resample the 1,000 units with replacement,
  B = 20,000, `random.Random(20261204)`; take the 2.5th and 97.5th percentiles of the resampled means, times the slope.
- The normal interval (SE = sd_o / √K) is reported beside it as a check. **The rule reads the bootstrap.**

**Secondary (labelled; decides nothing):** E_64 on this slice (`mean_ci`), against the banked 64-sim read's +19.22,
and against the post-hoc slice figure above.
- E_64 near +15 says the slice and the rule did not move the 64-sim number much.
- E_64 near +1.5 says they did.
- This is reading guidance, not a rule.

**Tested on synthetic data:** `DL/tests/test_readout_ladder.py`. The point equals the hand-computed paired
per-opening mean. The bootstrap is seeded and reproducible, it resamples by opening (its width matches the normal SE
on a known case), and its width agrees with the normal interval at K = 300.

## Pre-committed rule

Applied once, when all 10 runs of this read are done (the 256-sim read is complete and banked):

- **Bootstrap LB95 > 0 → "the gain shrinks with depth on this slice".**
- **Bootstrap UB95 < 0 → "the gain grows with depth on this slice".**
- **Otherwise → "NOT RESOLVED"**, reported with its half-width.

The readout writes **HOLD** instead of a verdict if any run of either read has max-plies draws above 0.25 % (the
256-sim read had 0); the owner then decides. It writes **INCOMPLETE** while any run is not done.

## Reported, not deciding

- E_64 and E_256 on this slice, with seat excesses.
- The by-opening correlation of the two reads.
- The normal interval.
- Wall time and GPU-memory peak per run.

## Not claimed

- **Anything about openings outside this slice.** There are no 1.e4 or 1.Nf3 lines in it, so a "shrinks" verdict
  is about d4/c4-type positions.
- Anything about sims other than 64 and 256, or time controls.
- A mechanism for any change. The banked mechanism readings are in the depth verdict, as context.
- Anything about G2.

## Confounds

- **None registered between the two reads apart from sims.** The pin, rule, openings, seeds, concurrency and eval
  batch are identical, and the readout refuses any other header difference.
- The two reads were played on different days, on the same card and code.
- One seed, one book slice.

## Recovery and yield

These are the depth launcher's gates, unchanged:

- **Before every run:**
  - card idle (≤ 3,894 MiB and ≤ 5 %, 30 s grace, else exit 8 with the measured value and the `/dev/dxg` holders);
  - host RAM ≥ 58 GiB (exit 89);
  - fast-volume custody (exit 83);
  - the GPU-time cap across launches (exit 78);
  - the projection gate (exit 75);
  - the first-run memory ceiling (exit 77).
- **STOP:** yields before the next run.
- **Timeout:** a run past 1,800 s is killed and set aside (exit 76). A failed run is set aside with its exit code.
  Neither is resumed.
- **TERM:** accounts the attempt and leaves the run PARTIAL. A relaunch refuses PARTIAL runs (87).
- **Inputs:** `run/inputs.txt` binds the inputs, including the depth bank's `SHA256SUMS.v2` hash.

**Tests (all CPU; outputs in `DL/tests/RESULTS.txt`):**
- **Readout:** 12 synthetic tests; 6 mutants each killed (difference sign, opening-map check, settings check,
  bootstrap resample size, sims check, completeness gate).
- **Launcher loop on stubs:** 37 checks, the depth bank's 33 plus the case the #1742 review found missing. In that
  case another job takes the card after run 1: the launcher exits 8 before run 2, prints the measured value, and a
  relaunch refuses while the card stays busy.
- **Launcher mutants:** 8 mutants (the depth bank's 6, plus "no idle check before each run" and "failed run left in
  place").
- **Refusal dry run:** 18 cases. The new one: the depth bank's `SHA256SUMS.v2` is not the pinned file.
- **CPU smoke:** through the real arena at the PIN.

## Launch

The coordinator launches after review. The card must be idle, and no fast-volume launcher may be alive.

```bash
B=~/chess-artifacts/operations/rl-g1-depth-ladder-20261204
echo "authorised by <who> $(date -Is)" > $B/LADDER_GO
env -u CUDA_VISIBLE_DEVICES setsid nohup $B/launch_ladder.sh > $B/launch.out 2>&1 < /dev/null &
```

Expected: about 1 GPU-h (cap 2 h), 4,000 games, paired half-width about 9–10 Elo. Read `DL/run/readout.json` and
record the verdict here in the same session.
