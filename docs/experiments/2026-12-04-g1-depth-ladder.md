# RL: G1 depth ladder — G1 vs the SL base at 64 v 64 sims (two replicates) under the 256-sim check's exact settings (registered 2026-12-04; READ 2026-12-04: the gain shrinks with depth on this slice, +16.63 [+7.38, +25.62])

Registered before launch; the coordinator launched it after review (12-04 08:59 EST). The VERDICT section below was
written after the readout; everything from "Why" on is the registration, unchanged.
Bank: `~/chess-artifacts/operations/rl-g1-depth-ladder-20261204/` (`DL/` below): `README.md`, `launch_ladder.sh`,
`readout_ladder.py`, `posthoc/`, `tests/`, `SHA256SUMS`. This adds no repo code. The launcher runs
`scripts/arena_standard.py` from the same detached worktree as the 256-sim check, at `PIN` = `6591d9780`.

## VERDICT (read 2026-12-04, same session as the readout)

**By the pre-committed rule: "the gain shrinks with depth on this slice".** D = Elo(64, mean of 2 replicates) −
Elo(256), paired by opening, is **+16.63 Elo [+7.38, +25.62]**. That is the percentile bootstrap over 1,000 opening
units (B = 20,000, seed 20261204), and its LB95 > 0. The normal interval, a check, is [+7.46, +25.81].

**Scope: this slice only.** That is EVAL rows 0–999: d2d4 519 and c2c4 348 lines, plus 133 lines opening 1.b4,
1.Nc3, 1.b3, 1.c3, 1.d3 or 1.a3. There is no 1.e4 and no 1.Nf3 line. The setting is G1_baked vs the SL base, genuine
threefold, pin `6591d9780`.

| Read (this slice) | Games | G1 W / D / L | Draw rate | Elo G1 − SL [95 %] |
|---|---:|---:|---:|---|
| 64 sims, replicate 1 (seed 2026113051) | 4,000 | 1,244 / 1,744 / 1,012 | 0.436 | +20.15 [+11.92, +28.38] |
| 64 sims, replicate 2 (seed 2026120402) | 4,000 | 1,248 / 1,689 / 1,063 | 0.422 | +16.07 [+8.11, +24.02] |
| 64 sims, pooled (report-only) | 8,000 | 2,492 / 3,433 / 2,075 | 0.429 | +18.11 [+12.01, +24.21] |
| 256 sims (banked, `D2/`) | 4,000 | 923 / 2,171 / 906 | 0.543 | +1.48 [−5.63, +8.58] |
| **Paired difference 64 − 256 (deciding)** | 1,000 opening units | | | **+16.63 [+7.38, +25.62]** |

- **Source:** `DL/run/readout.json` [`3a221181`]. This is the registered readout, run by the launcher after the last
  run.
- **Run facts:**
  - launched 08:59:52 EST, finished 10:55:17 EST, exit 0, `LADDER_DONE`;
  - GPU time 6,819 s of the 14,400 s cap;
  - 20 runs DONE, peaks 7,459–7,691 MiB (desktop baseline included);
  - 0 max-plies draws in all 30 runs read.
  - Sources: `DL/run/chunk_wall.tsv` [`e5f2b65c`], `DL/run/timeline.txt` [`beada93a`], `DL/run/inputs.txt`
    [`484084a8`].
- **Readout check:** `DL/verdict/readout_check.txt` [`68165626`]. My own code, which does not import the readout,
  re-derived these from the per-game logs, and every one is identical to the readout:
  - D and its normal interval;
  - E per read;
  - W/D/L per read;
  - the decisive-game score difference.

  It also shows every results row reads pin `6591d9780`, threefold, 400 games, not truncated, 128 concurrent, eval
  batch 4096, and the depth bank's opening file and sha for its chunk. The seeds are as registered. This is a check,
  not the independent recomputation, which the reviewer does.
- **Precision:** the realized half-width is 9.1, against 8.7 simulated. The by-opening correlation between the 64
  pool and the 256 read was 0.040.
- **Bank checksums:** `DL/SHA256SUMS.v2` [`ce8db793`] covers the bank, every `run/` output and both aborted
  directories, plus the readout check. The pre-launch `DL/SHA256SUMS` [`76cfcf08`] is unchanged, with a
  byte-identical copy as `SHA256SUMS.v1`.

### Deviations: two refused attempts, one cause, not result-affecting

Two attempts were refused by the arena's own GPU gate:

| Attempt | Refused at | Time to refusal | Games | Exit |
|---|---|---|---:|---:|
| `d64_c01_A` | 09:17:01 EST | 7 s | 0 | 8 |
| `d64_c02_A` | 09:24:06 EST | 6 s | 0 | 8 |

- **The gate's message:** "REFUSED: a process holds the GPU device: pid … `nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits`".
- **Cause, by the command line:** this is exactly the launcher's own memory sampler's query. The launcher starts the
  sampler (an `nvidia-smi` query every 3 s) on the line before the arena, so a query can be in flight when the arena's
  gate scans for device holders a few seconds later. In each aborted attempt the sampler's ticks are at +0, +3 and
  +6 s (`DL/run/gpu_mem/d64_c01_A.csv`, `DL/run/gpu_mem/d64_c02_A.csv`), and the refusals came at 6–7 s. The pid's
  parentage was not recorded, so the attribution rests on the command line and the timing.
- **What the launcher did:** it set each attempt aside, as registered (`DL/run/aborted_20261204T091708_d64_c01_A`,
  `DL/run/aborted_20261204T092412_d64_c02_A`), and exited 8.
- **What the coordinator did:** relaunched the unchanged sealed launcher (sha `b537fddc`):
  - at 09:18:11 by hand;
  - at 09:24:20 through a bounded watcher, limited to exactly this signature, at most 5 times (timeline `start`
    09:24:24).

  Each run was replayed from its first game, per the registered recovery.
- **Verified from the bank:**
  - each aborted directory holds only `.started`, the arena log and `.exit` (8): no game log and no results row;
  - the readout reads only `run/arenas/`, so **no game of an aborted attempt is in the readout**;
  - both relaunches' timeline `start` lines carry launcher `b537fddc`;
  - the launcher refuses (84) any input set other than `run/inputs.txt` and did not, so **the replayed runs ran with
    the recorded inputs**;
  - `chunk_wall.tsv` accounts both 6–7 s attempts in the GPU total.
- **It is a design race in the launcher template.** The same race is present, unhit, in the 256-sim launcher. It is
  not a result-affecting event.
- **Fix for future banks:** start the sampler only after the arena has passed its gate (for example, on the arena
  log's first post-gate line), or have the gate exempt the launcher's own sampler pid. Not applied here: the sealed
  launcher was not edited.

### Secondary (registered; decides nothing): the decisive-game score

- S_dec = ΣW / (ΣW + ΣL) from G1's side is 0.546 at 64 sims (both replicates pooled) and 0.505 at 256 sims. The
  difference is **+0.0410 [+0.0144, +0.0677]** (bootstrap over openings, B = 20,000, seed 20261205).
- **What it says:** G1's share of the *decisive* games is itself lower at 256 sims. Draw compression that turns
  G1's wins and losses into draws in proportion leaves S_dec unchanged. So **proportional** draw compression
  (0.429 → 0.543) does not account for all of D.
- **What it does not say:** compression that is not proportional, with more of G1's wins than its losses becoming
  draws, also lowers S_dec, and this reading cannot tell it apart from a smaller decisive-game edge. It also does
  not say how much of D is compression. S_dec is a ratio on a different scale from D and is not converted to Elo.
  It decides nothing.

### What the registered mapping says (verbatim from "What each outcome implies"; not extended)

> - **"the gain shrinks with depth on this slice":**
>   - G1's gain on this slice is, at least partly, a 64-sim effect (or draw compression; see secondary 3).
>   - A 64-sim pass is then not evidence of strength at the depth the engine plays. The 64-sim yardsticks (the
>     registered +15 bar, G2's marks) would overstate gains at playing depth.
>   - So before the recipe is scaled, the generation yardstick needs a deeper reading: ≥ 256 sims, or BT4 node odds at
>     depth.
>   - It does not by itself say whether more fast volume is worth it.

### What is NOT shown

- Anything about 1.e4 or 1.Nf3 openings, or any line outside EVAL rows 0–999.
- Anything between 64 and 256 sims, or above 256.
- Anything about generation 2.
- Anything about cause: why the gain shrinks (search recovering what G1 learned, the training regime of 8-sim fast
  plies, or something else) is not measured here.

### Mechanism context (banked G1 readings; context only)

| Reading | G1 − SL | Bank |
|---|---|---|
| Raw-policy deep-SF argmax regret (2,433 audit rows) | −1.7 cp [−4.8, +1.1] | `~/chess-artifacts/operations/rl-fast-volume-g1-mechanism-20261203/SHA256SUMS` [`36affcc2`] |
| 1-ply value regret, stored inputs (reading 2c) | −0.25 cp [−2.63, +2.23] | `~/chess-artifacts/operations/rl-lineage-mechanism-20261201/out/reading2c.json` [`b0847ae9`] |
| Sibling ordering vs deep SF (38,705 clear pairs) | +.0059 [+.0027, +.0095] | `~/chess-artifacts/operations/rl-fast-volume-g1-mechanism-20261203/SHA256SUMS` [`36affcc2`] |

- All three are small. The two regrets include zero.
- None of them predicted the 64-sim gain, and none explains its shrinking.
- **What would be measured next** (named here, not registered; the coordinator commissions it separately): whether
  the stock-game lineage's ≈ +8 over the SL base at 64 sims holds at 256 sims, and whether any banked net gains over
  the SL base at 256 sims.

### Consequences (stated; the owner decides)

- The +15 bar, generation 2's marks and the G1-vs-BT4 contrast (+14.48, our side at 64 sims) are all 64-sim
  readings.
- Per the registered mapping, a 64-sim pass is not evidence of strength at the depth the engine plays.
- Nothing here pre-empts the owner's G2 A / B / C.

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

**Stage 1 only: G1_baked vs the SL base at 64 v 64 sims, with the 256-sim read's exact settings, played as two
replicates.** (The second replicate was added after the review of #1752 found the one-replicate power at about
0.77.)

- **Code:** `DL/launch_ladder.sh` is a parameterised copy of the depth launcher [`6b97784c`].
- **Unchanged from the 256-sim read:**
  - nets `G1_baked.pt` (`f14039d1…`) and `sl_base.pt` (`a39f900c…`), each pinned;
  - `arena_standard.py --mode matched_sims`, training search shape, temperature 0.1, `--no-gumbel-noise`,
    `--compile off`;
  - 128 concurrent games, `--eval-max-batch 4096` with CUDA graphs;
  - `--max-plies 600 --on-max-plies draw`, `--draw-rule threefold`, the production Syzygy pair;
  - seed 2026113051 for replicate 1;
  - pin `6591d9780`, from the same PIN worktree.
- **Openings:** the **same files**. The launcher reads the depth bank's `openings/chunk_c00.txt` … `chunk_c04.txt`
  in place: EVAL rows 0–999, 200 per chunk, both colours.
- **Seats:** the same order (even chunks A then B, odd chunks B then A), 400 games per run, 4,000 games per
  replicate, 1,000 opening units.
- **Two replicates, both registered now and unconditional:**
  - replicate 1: labels `d64_cNN_{A,B}`, seed 2026113051 (the 256-sim read's);
  - replicate 2: labels `d64r2_cNN_{A,B}`, seed 2026120402. **Nothing else differs.**
  - 8,000 games in all.
  - Replicate 1 runs to completion first, then replicate 2. There is **no look after replicate 1**: the launcher
    never computes or prints a score between runs. The timeline carries only rc, wall time and memory per run. The
    single readout runs after both replicates.
  - A failed or timed-out run is set aside and replayed, as before.
- **The only registered differences are sims (64 v 64 instead of 256 v 256) and, for replicate 2 only, the seed.**
  For every 64-sim run against the 256-sim run of the same chunk and seat, the readout refuses (exit 2) unless:
  - **game-log header:** every setting is identical except `sims_candidate` / `sims_reference`. That covers the
    search shape, draw rule, max plies, temperature, Gumbel noise, Syzygy settings, openings path, games and seed.
    Replicate 1's seed must equal the 256-sim read's (2026113051), and replicate 2's must be 2026120402.
  - **results row:** these fields, which the header lacks, are identical and present: `git_sha` (the pin),
    `max_concurrent_games`, `eval_max_batch_realised`, `eval_cuda_graphs`, `compile`, `openings_sha256`, `device`,
    `config_hash`, and `on_max_plies` (the max-plies policy);
  - the per-chunk, per-seat pair-id → opening maps are identical;
  - G1 is on its registered side, and sims are as registered.
- **The 256-sim read is used read-only, as banked.** The launcher refuses (92) unless the depth bank's
  `SHA256SUMS.v2` is [`2d9b8bbb`] and the 36 files it uses verify against it. Those are the 5 chunk files,
  `smoke.txt`, and every 256-sim run's game log, results row and exit file.

### Expected precision and cost

- **Inputs to the power calculation (all measured on banked data):**
  - per-opening-unit SD 0.165 at 256 sims (this slice, realized);
  - about 0.178 per 64-sim replicate (the post-hoc slice above, claimable rule);
  - **corr(e_A(o), e_B(o)) = 0.078** on the 256-sim read. That is two seats' measurements of G1's edge on the same
    opening at the same sims. The #1752 reviewer measured it; I re-derived it from the banked games (0.0781).
  - So two independent replicates' d(o) correlate at most 2r / (1 + r) ≈ 0.145. Two reads at different sims cannot
    be expected to correlate more than that.
- **Simulated power** (`DL/design/power_sim.py` → `DL/design/power_sim.json` [`80d98a13`]): a unit-level Monte Carlo, 2,000 reads
  per cell, each scored exactly as the readout does (paired mean, percentile bootstrap over openings at B = 1,000).
  Cross-sims correlation ρ = 0.07 is the main case, with 0 and 0.145 as bounds:

  | True Δ | Replicates | P("shrinks") | P("grows") | Mean half-width |
  |---|---:|---:|---:|---:|
  | +13.9 | 1 | **0.77** (0.76–0.81 over ρ 0–0.145) | 0.00 | 10.0 |
  | +13.9 | **2 (registered)** | **0.87** (0.85–0.92) | 0.00 | 8.7 |
  | 0 | 1 | 0.025 | 0.019 | 10.0 |
  | 0 | 2 | 0.024 | 0.028 | 8.7 |

  - Monte Carlo SE is about ±0.008.
  - The reviewer's independent game-level simulation gave 0.773 for one replicate, with nominal coverage.
  - **Δ = +13.9 is a post-hoc subgroup point** (the 64-sim slice +15.3, itself ±8.5, minus the 256-sim +1.5). So
    the true power is uncertain, and lower than these figures if the true Δ is smaller.
  - More openings would be worse per GPU-hour. They need new 256-sim games, and they would break "the same files as
    the 256-sim read".
- **Cost: about 2 GPU-h** (two replicates of 4,000 games each).
  - Basis: the 64-sim read's two 6,400-game seats took 4,830 s and 6,262 s at the same concurrency and eval batch
    (pin `d08b03adb`). That is 3,680–4,770 games/h, so 8,000 games take 1.7–2.2 h.
  - The 256-sim read realized about 1,200 games/h. Four times fewer evaluations per move gives about 4,800 games/h,
    the top of that range.
- **Registered limits:**
  - GPU-time cap **14,400 s** (raised from 7,200 for the second replicate);
  - a projection gate after replicate 1's chunk 0 (stops if its two runs × 10 > the cap, i.e. chunk 0 > 1,440 s);
  - run timeout **1,800 s** (expected 5–7 min per 400-game run);
  - the same memory ceiling, 31,000 MiB on the first completed run (the 256-sim runs peaked at 8,065 MiB).

### Why no 128-sim rung

- A 128-sim point would only locate where between 64 and 256 a change happens.
- No pending decision depends on that location:
  - the G2 hold is the owner's A / B / C;
  - the registered bars and G2's marks are at 64 sims.
- It would cost about 2 GPU-h per replicate (twice a 64-sim replicate) for a paired difference against either end
  with a half-width of about 10. That is less decision value per GPU-hour than stage 1's second replicate.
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
  - `VF/common23/contrast_v2.py` [`ab514cae`]: `check_orientation`, `max_plies_account`, `header_settings`,
    `result_row`.
- d_r(o) = (e_A(o) + e_B(o)) / 2 is the seat-balanced per-game excess from G1's side, for opening unit o in read r.

**Primary, paired by opening:**
- d_64(o) = (d_rep1(o) + d_rep2(o)) / 2, the two replicates averaged by opening.
- Δ(o) = d_64(o) − d_256(o); D = mean_o Δ(o), in Elo by the linear slope 1600 / ln 10.
- **95 % interval:** a percentile bootstrap over opening units. Resample the 1,000 units with replacement,
  B = 20,000, `random.Random(20261204)`; take the 2.5th and 97.5th percentiles of the resampled means, times the slope.
- The normal interval (SE = sd_o / √K) is reported beside it as a check. **The rule reads the bootstrap.**

**Secondary (labelled; decides nothing; defined now):**
1. **E_64** on this slice (`mean_ci`), pooled and per replicate. It is compared with the banked 64-sim read's +19.22
   and with the post-hoc slice figure above.
   - E_64 near +15 says the slice and the rule did not move the 64-sim number much.
   - E_64 near +1.5 says they did.
   - This is reading guidance, not a rule.
2. **G1's W/D/L and draw rate per read:** replicate 1, replicate 2, the 64 pool, and 256.
3. **Decisive-game score difference:** S_dec(64) − S_dec(256), where S_dec = ΣW / (ΣW + ΣL) from G1's side. The 64
   side pools both replicates. The interval is a percentile bootstrap over openings (B = 20,000,
   `random.Random(20261205)`). This is the draw-compression reading:
   - **A "shrinks" verdict cannot by itself exclude draw-rate compression.** At 256 sims more games are drawn (0.543
     on this slice), and that shrinks a per-game edge even if G1's edge in decisive games is unchanged.
   - If D > 0 while the decisive-score difference includes 0, the verdict stands as registered and the record says
     the change is consistent with compression.
   - D itself is also reported in per-game excess units.

**Tested on synthetic data:** `DL/tests/test_readout_ladder.py`.
- The point equals the hand-computed mean over openings of (replicate average − 256), and replicate 2 measurably
  enters it.
- The bootstrap is seeded and reproducible. It resamples by opening (its width matches the normal SE on a known case),
  and its width agrees with the normal interval at K = 300.
- W/D/L and the decisive score are counted from G1's side.
- Each refusal fires: openings, header settings in either replicate, seeds, each results-row field, a missing field,
  sims, side, the max-plies policy, and completeness.

## Pre-committed rule

Applied once, when all 20 new runs (both replicates) are done; the 256-sim read is complete and banked:

- **Bootstrap LB95 > 0 → "the gain shrinks with depth on this slice".**
- **Bootstrap UB95 < 0 → "the gain grows with depth on this slice".**
- **Otherwise → "NOT RESOLVED"**, reported with its half-width.

The readout writes **HOLD** instead of a verdict if any run of any read has max-plies draws above 0.25 % (the
256-sim read had 0); the owner then decides. It writes **INCOMPLETE** while any run is not done.

## What each outcome implies for the fast-volume line (stated now; the owner decides)

None of these pre-empts the owner's G2 A / B / C, and none is a verdict about G2.

- **"the gain shrinks with depth on this slice":**
  - G1's gain on this slice is, at least partly, a 64-sim effect (or draw compression; see secondary 3).
  - A 64-sim pass is then not evidence of strength at the depth the engine plays. The 64-sim yardsticks (the
    registered +15 bar, G2's marks) would overstate gains at playing depth.
  - So before the recipe is scaled, the generation yardstick needs a deeper reading: ≥ 256 sims, or BT4 node odds at
    depth.
  - It does not by itself say whether more fast volume is worth it.
- **"the gain grows with depth on this slice":**
  - This needs E_64 on this slice, under threefold, to fall well below the 256-sim +1.5. Then the drop from +19.2 came
    from the slice and the rule, not from depth, and the +19.2 does not transfer to this slice and rule at 64 sims
    either.
  - What stays unknown: whether the rule or the slice did it. The next measurement is a rule-only swap at 64 sims
    (claimable vs threefold on this slice), or the full book under threefold at 64 sims.
- **NOT RESOLVED:**
  - Depth vs slice/rule stays open. The secondary E_64 says which way it leans, and decides nothing.
  - The line's evidence stays where it was before this read: +19.2 at 64 sims (full book, claimable rule), and +1.5
    [−5.6, +8.6] at 256 sims on this slice.
  - The next measurement is a deeper reading on the full book (256 sims, or BT4 node odds at depth), not more of this
    slice.

## Reported, not deciding

- E_64 (pooled and per replicate) and E_256 on this slice.
- W/D/L and draw rate per read, and the decisive-game score difference (secondary 3).
- The by-opening correlation of the two reads.
- The normal interval.
- Wall time and GPU-memory peak per run.

## Not claimed

- **Anything about openings outside this slice.** There are no 1.e4 or 1.Nf3 lines in it. About 13 % is 1.b4,
  1.Nc3, 1.b3, 1.c3, 1.d3 or 1.a3, so a "shrinks" verdict is about d4/c4-led, queen's-side openings.
- Anything about sims other than 64 and 256, or time controls.
- A mechanism for any change. The banked mechanism readings are in the depth verdict, as context.
- Anything about G2.

## Confounds

- **None registered between the reads apart from sims (and replicate 2's seed).**
  - The readout checks this on two records per run: the game-log header (every setting but sims and, for replicate
    2, seed) and the results-row fields listed under Design (pin sha, concurrency, realised eval batch, CUDA graphs,
    compile, openings sha256, device, config hash, max-plies policy).
  - Fields in neither record are bound only by the launcher's command line, which is the depth launcher's with sims
    and seed changed (Syzygy path is in the header).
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
- **Readout:** 29 synthetic tests; 21 mutants each killed. They cover the difference sign, replicate 2 left out of the
  average, the opening-map check, the header check, the registered-seed check, the results-row comparison as a whole
  and each of its nine fields, the missing-field check, the bootstrap resample size, the sims check, completeness,
  W/D/L side, and the decisive score pooling only replicate 1.
- **Readout on real data:** the banked 256-sim read, paired with a copy of itself as both replicates (replicate 2's
  header seed set to 2026120402), passes every check and gives exactly 0. Changing one results-row `git_sha` in that
  copy is refused.
- **Launcher loop on stubs:** 43 checks: the depth bank's, plus:
  - the case the #1742 review found missing (another job takes the card after run 1: exit 8 before run 2, the
    measured value printed, a relaunch refused while the card stays busy);
  - the run order of both replicates, each replicate's seed, and the openings path the arena is given (the depth
    bank's file; this kills the review's `$B`-for-`$DB` mutant);
  - no per-run score in the timeline.
- **Launcher mutants:** 13, each killed: the depth bank's 6, plus:
  - no idle check before each run;
  - a failed run left in place;
  - openings read from this bank instead of the depth bank;
  - replicate 2 played with replicate 1's seed;
  - scores printed in the timeline.
- **Refusal dry run:** 18 cases. The new one: the depth bank's `SHA256SUMS.v2` is not the pinned file.
- **CPU smoke:** through the real arena at the PIN, both replicates.

## Launch

The coordinator launches after review. The card must be idle, and no fast-volume launcher may be alive.

```bash
B=~/chess-artifacts/operations/rl-g1-depth-ladder-20261204
echo "authorised by <who> $(date -Is)" > $B/LADDER_GO
env -u CUDA_VISIBLE_DEVICES setsid nohup $B/launch_ladder.sh > $B/launch.out 2>&1 < /dev/null &
```

Expected: about 2 GPU-h (1.7–2.2; cap 4 h), 8,000 games in two replicates, paired half-width about 8.7 Elo. Read `DL/run/readout.json` and
record the verdict here in the same session.
