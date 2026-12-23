# RL: fast-game volume proof — generation 1 verdict (read 2026-12-03): step-1 bar MET, continue to G2

Registration: [fast-game volume proof](2026-11-29-rl-fast-volume-proof.md) (revisions 1–2, Amendments 1–2).
Bank: `~/chess-artifacts/operations/rl-fast-volume/` (`FV/` below). This record was written in the same session as
the readout. It covers generation 1 only. G2 is collecting, and nothing here concerns its result.

## Verdict

**By the pre-committed rule (`FV/rule_fv.py`, sub-command `g1`): step-1 bar MET, and the run continues to generation 2.**

| Read | Sims | Games | Seed | E (Elo) [95 %] | Source |
|---|---:|---:|---|---|---|
| **G1_baked vs the SL base** | 64 v 64 | 12,800 (6,400 per seat, 3,200 opening units) | 2026113051 | **+19.22 [+14.84, +23.59]** | `FV/run/contrast_G1_SL.json` [`d43f1b91`], `FV/run/decision_1.json` [`7299d70d`] |

`decision_1.json` reads `"step1_bar_met": true`, `"continue": true`, `"label": "continue to generation 2"`. `decide_1`
exited 0 at 00:26:39 EST on 12-03, and `collect_2` started in the same second.

**The rule, quoted from the registration ("Yardstick and rule"), and the clause each number satisfies:**

| Clause (registered) | Required | Read | Met? |
|---|---|---|---|
| Stop rule, after G1: "If the **UB of G1 vs SL is < +8.5**: **stop**… Otherwise continue to G2" | UB ≥ +8.5 to continue | UB **+23.59** | continue |
| Step-1 bar, first half: "E(G1 vs SL) ≥ **+15**" | E ≥ +15 | E **+19.22** | yes |
| Step-1 bar, second half: "LB(G1 vs SL) > **+8.5**" | LB > +8.5 | LB **+14.84** | yes |
| G2 mark: "LB(G2 vs G1) > **0**" | — | not yet played | open |
| G2 mark: "E(G2 vs SL) ≥ **+25**" | — | not yet played | open |

The +8.5 is the lineage's plateau over the SL base. W's one-pass read was +8.47, the figure `rule_fv.py` names. The
registration called the step-1 bar "effectively E ≥ +15", met by a true +18 about 90 % of the time. Amendment 2 changed
no threshold, seed or size.

**What the label means.** Generation 1 has met its half of SUCCESS. SUCCESS itself also needs both G2 marks. The A3
branch ("step 1 below the bar") can no longer apply, so the final label will be SUCCESS, FAIL (no stacking), A1 or A2.
That is decided only by G2's reads.

## The read in detail

Estimator: `FV/contrast_fv.py` [`fed4ba45`], opening-clustered (k = 3,200 units, each one opening played in both seats
and both colours). Per-game excess 0.02766 ± 0.00321 (SE). Linear map 694.87 Elo per unit, so the SE is 2.23 Elo; the
registration projected about 2.3. Max-plies draws: 0 in both seats (bound 0.25 %). The longest game was 386 plies,
against the 600-ply cap.

| Seat | Candidate (A) | Finished (EST) | Wall s | Score (candidate) | Elo (candidate) [95 %] | **G1's W / D / L** | White / draw / black wins |
|---|---|---|---:|---:|---|---|---|
| `r1SL_1_A` | G1_baked | 22:05:51 12-02 | 6,262.8 | 0.52625 | +18.26 [+12.18, +24.34] | **1,942 / 2,852 / 1,606** | 2,223 / 2,852 / 1,325 |
| `r1SL_1_B` | SL base | 00:26:34 12-03 | 4,830.5 | 0.47094 | −20.22 [−26.21, −14.23] | **1,999 / 2,774 / 1,627** | 2,313 / 2,774 / 1,313 |
| both | | | | G1 0.52766 | +19.22 [+14.84, +23.59] | **3,941 / 5,626 / 3,233** | |

- W/D/L are from G1's side, counted from each game's `score_candidate` in `r1SL_1_{A,B}.games.jsonl`; in seat B they
  are inverted from the candidate's (SL's) side. The last column counts colours, not nets: it is the `result` field
  (`1-0` / draw / `0-1`). The two are easy to confuse because both are banked per game.
- From G1's side the seats read +18.26 and +20.22. Each seat's SE is about 3.1 Elo, so the 1.96-Elo gap is within
  noise.
- Draw rate 0.440. Syzygy adjudicated 0.542 of games. Mean length 96.2 and 96.9 plies.
- Seat settings are identical except for the candidate/reference swap (the `results.jsonl` rows were compared field by
  field). Common settings:
  - matched sims 64 v 64, training search shape (`c_scale` 0.1, `topk` 16), temperature 0.1, no Gumbel noise, cold
    tree;
  - `RC/loop-smoke-gpu/openings/eval.pgn` [`067675c2`] with 16 opening plies;
  - max plies 600 with the draw rule;
  - production Syzygy pair (3–6-man WDL, 3–5 + 6-man DTZ), `rule50-aware-root-leaf-and-adjudication-v1`;
  - arena git `d08b03adb` (the pin worktree), `paused_seconds` 0, `resumed_pairs` 0, `truncated` false.

  Wall time does not enter a matched-sims game.
- Nets:
  - `FV/run/G1_baked.pt` [`f14039d1f23cc9e716356d494e5214323b80341fc8de40dae635b6566fa19c4a`]: the raw G1 train `model.pt`
    [`1139fc1d…`], baked with its own final fit T 0.5914, b +0.5100 (`FV/run/fits_G1/recal_final.json` [`3c97807a`]);
  - SL base `~/chess-artifacts/operations/rl-run1-pilot/sl_base.pt` [`a39f900c944477c4ecf7f56cf0e1a6dd9486b67e5c2abb00973254e4bb6749b0`].
- Re-derived for this record on CPU from the banked game logs. `contrast_fv.py` on the two `games.jsonl` files gives a
  JSON identical to the banked `contrast_G1_SL.json`. `rule_fv.py g1` on that gives a decision identical to the banked
  `decision_1.json` (apart from its own path field). Commands are under Reproduction.

## What this does and does not establish

12,800 games is far past screening size: the half-width is ±4.4 Elo. It is still **one seed, one opening book, one
generation and one collect.**

**Established, by the registered rule:**
- At matched 64 sims, in the training search shape, on `eval.pgn` with seed 2026113051, one fast-volume generation
  from the SL base plays stronger than the SL base: +19.22 [+14.84, +23.59].
- The generation is the registered recipe: 317,000 fast/full games at fast sims 8 and p = 0.08 (2,515,881 stored
  rows), the L3 schedule (cosine 9e-6 → 3e-6 over 4,670 updates), and a bake with G1's own fit (Amendment 2).
- The step-1 bar of the owner's "+15 twice" plan is met once.

**Not established:**
- **Not compared with the stock-recipe nets directly.** No G1-vs-W, G1-vs-L3 or G1-vs-RO match has been played.
  - On the continue path the launcher plays the reported `r1W` read (G1 vs `W_baked.pt`, seed 2026113053, 4,800
    games) in its `reported` stage, after G2's reads (`run_all_fv`: `generation 2`, `r2G1`, `r2SL`, `read_2`, then
    `stage_gate reported`, `r1W`, `read_w`, `verdict`). It is deferred, not skipped, and it is reported only.
  - No G1-vs-L3 or G1-vs-RO read is registered.
- **Indirect context only.** Each stock-recipe net's own banked read vs the SL base is a separate match, on a different
  seed and opening draw. Elo is not transitive across separate matches, so this table is not a test:

  | Net (recipe) | vs the SL base [95 %] | Games, seed | Source |
  |---|---|---|---|
  | kC (one stock generation, 3.47× data) | +8.52 [+4.00, +13.05] | 12,800, 2026112612 | [evidence log](2026-11-21-rl-loop-evidence-log.md) "Already answered" |
  | G3 (SL → kC → RO → G3) | +8.69 [+1.27, +16.10] | 4,800, 2026112931 | [gen-3 verdict](2026-11-28-rl-gen3-from-ro.md#verdict-read-2026-11-29) |
  | W (one pass over the four banked pools) | +8.47 [+1.22, +15.72] | 4,800, 2026112951 | [wide-window verdict](2026-11-29-rl-wide-window-from-sl-base.md#verdict-read-2026-11-29) |
  | L3 (W's pass, LR re-raised 3×) | +9.12 [+1.74, +16.50] | 4,800, 2026113001 | [LR re-raise verdict](2026-11-29-rl-lr-reraise-banked-union.md#verdict-read-2026-11-30) |
  | RO (no-rescale target from kC) | no banked read vs the SL base; RO vs kC +5.54 [+1.20, +9.87] | — | [gen-3 verdict](2026-11-28-rl-gen3-from-ro.md#verdict-read-2026-11-29) |
  | **G1 (this record)** | **+19.22 [+14.84, +23.59]** | 12,800, 2026113051 | above |

  The stock lineage sits at about +8 to +9 over the SL base on its own reads, and G1's own read is higher. Without a
  head-to-head match that is context, not a contrast.
- **Not compute-matched.** No stock-collect control arm was run at equal GPU-hours (registered Confound 5).
- **Not "fast games work" in general.** One setting was tested (fast sims 8, p = 0.08, 317,000 games, from the SL base
  at the L3 rate). Other p, F, sizes, starts and rates are untested.
- **Not stacking.** Whether a second fast generation adds to the first is G2's question, and it is unread.
- **Not other regimes.** No other sim count, no time control, no external engine (the BT4 node-odds yardstick) and no
  other opening book.
- **Not the mechanism.** See "Mechanism" below: the readings banked before the match did not anticipate this result.

## Confounds (each with its evidence)

1. **The recal gate missed, and the run proceeded by owner decision (Amendment 2, PR #1669).**
   - What `bounds_1` checked: G1's fit b +0.5100 (final) and +0.6097 (mid) fell outside the R1 box anchored on L3's fit
     (b ≤ +0.4193). T and R2 passed. `bounds_1` exited 1 at 11:05:52 EST on 12-02 and wrote `HOLD_RECAL_G1`.
   - Evidence of the miss:
     - the hold file, moved aside to `FV/run/aborted_20261203T010343Z/HOLD_RECAL_G1` [`7ba50dd1`];
     - the original exit, `FV/run/bounds_1.exit.r1miss` [`5b9f863b`], which reads `1 2026-12-02T11:05:52-05:00`;
     - `FV/run/recal_bounds_G1.json` [`a96c33af`], still `"ok": false`.
   - The owner's decision is recorded as `bounds_1.exit` = `0 2026-12-02T20:03:43-05:00 owner decision: Amendment 2,
     PR #1669`. G1 was baked with its own final fit, exactly as the launcher would have.
   - So G1 is played through a bake whose fit failed the registered sanity box. The registered rule did not change.
2. **G1's value labels come from 8-sim play** (registered Confound 6). The fast pool draws less often, and G1's raw
   head learned that base rate. Readings from the mechanism bank (`~/chess-artifacts/operations/rl-fast-volume-g1-mechanism-20261203/out/draw_rates.json` [`10704b20`]):
   - on stock rows (pool_G3 hold-out), G1 raw predicts P(draw) **0.419** against **0.499** realised;
   - on fast rows (pool_G1 hold-out), it predicts **0.351** against **0.354**;
   - with the decided recal (T 0.5914, b +0.51), G1's stock-row draw rate becomes 0.509, matching SL's 0.509.

   The baked net that played carries that correction. The raw net was not played.
3. **A GPU yield between the two seats.** The match is not the registered uninterrupted run, though the read itself is
   complete.
   - Seat A finished at 22:05:51 EST.
   - The launcher's re-guard before seat B then refused for 875 s of waits (904 s wall). It read 14,466–16,040 MiB in
     use against the band [2,938, 4,986] (`idle_mib` 3450). It exited 8 at 22:21:12 EST (`FV/run/exit.history`;
     `FV/guard.log` [`c6135ea8`], lines 3–140).
   - The refusal was on the memory band alone. Unlike the 01:22 refusal on 12-02, the guard named no WSL process
     holding the device. The operator attributed the memory to use on the Windows side, which the guard cannot see.
   - The launcher was relaunched unchanged at 23:05:21 EST (`fv.log`: "relaunch … by fv_relaunch_after_yield.sh after
     a GPU yield (gpu 3838 MiB 0 %)"). `resume.log` records `fv launch pid 2513630 launcher_sha256
     313a9bdf2a83491a783516769c47404c09ea3e571bf8780f1956dea2cf24e300` at 23:05:37, then `seat r1SL_1_A DONE: not
     replayed` at 23:05:40.
   - Seat B ran from 23:06 to 00:26:34 with `resumed_pairs` 0. No game of either seat was replayed or resumed.
   - The two seats agree (+18.26 / +20.22 from G1's side), so there is no sign that the gap mattered.
4. **The run was launched six times (the first launch and five relaunches), always with the same launcher**
   (`313a9bdf…`, every `fv launch` line in `resume.log`). Each refusal below happened at a step's own pre-step guard,
   so no step ran partially. Exit-0 steps were
   skipped on each resume. Every release line was `fv idle_mib=3450`.

   | Launch (EST) | Release line in force | What stopped the previous launch |
   |---|---|---|
   | 07:13:01 12-01 (first) | `fv idle_mib=3450 2026-12-01T07:12:47-05:00` (the first release line) | — |
   | 23:41:44 12-01 | `… 2026-12-01T23:41:15-05:00` | exit 89 at 23:33:03: `HOLD_HOST_RAM`, MemAvailable 77.4 GB < 86 GiB before `smoke_G1` (`aborted_20261202T044115Z/`) |
   | 00:07:52 12-02 | same | exit 8 at 00:02:18: the pin's `gpu_gate` refused `train_G1` at 3,901 MiB > 3,894 MiB before any update (`train_G1.log`) |
   | 10:43:44 12-02 | same | exit 8 at 01:22:47: an agent's pytest held `/dev/dxg` before `panel_1` (`guard.log` lines 1–2) |
   | 20:16:24 12-02 (Amendment 2) | `… 2026-12-02T20:16:08-05:00` | exit 1 at 11:05:52: `bounds_1`, `HOLD_RECAL_G1` (Confound 1) |
   | 23:05:37 12-02 | same (unchanged) | exit 8 at 22:21:12: the seat-B re-guard (Confound 3) |

   G1's collect ran uninterrupted, 07:32:53 → 21:58:12 on 12-01 (`collect_1.started`, `collect_1.exit`), so no
   collect-resume bias applies (evidence-log I31).
5. **Registered confounds that still apply.** For 2 and 3 the registration gave projections; the measured values are
   below.
   - 1, the LR arm was chosen on off-policy banked rows.
   - 2, **stored rows per GPU-hour: measured about 3.0× fewer than stock.** The registration's 4.9× was a projection
     from the 11-21 bench (p = 0.08, F = 16), not a measurement.
     - G1's collect: 2,515,881 rows in 49,782.9 active s (13.83 h) = 181,933 rows/h. That is `stats.rows_per_second`
       50.537 in `FV/run/pool_G1/gen_0001/collect/manifest.json` [`e3f9a3af`]. The same file gives 22,924 games/h and
       7.94 rows/game.
     - Stock pool_G3 (64 sims, `RO_baked.pt`): 2,846,291 rows in 18,786.2 s (5.22 h) = 545,436 rows/h. That is
       `rows_per_second` 151.510 in `~/chess-artifacts/operations/rl-gen3-from-ro/run/pool_G3/gen_0001/collect/manifest.json`
       [`d4b72b87`]. The same file gives 5,357 games/h and 101.8 rows/game.
     - Ratios: 545,436 / 181,933 = **3.00× fewer rows** and 22,924 / 5,357 = **4.28× more games per GPU-hour**. The
       registration projected 4.9× and 2.7×.
     - On #1464's effective-row model, rows / (1 + (m − 1) · 0.03): G1 has 150.6k effective rows/h against stock's
       135.5k, or 1.11×. The registration projected 0.68×. This is a model, not a measurement of information.
     - Wall clock differs from active time: G1's `collect_1` step ran 14.4 h (07:33 → 21:58).
   - 3, **replayed starts: measured 0.515, not the registered 33 %.** The 33 % was the start audit's projection at
     230,000 games, and the realised generation is 317,000. `FV/run/collect_check_G1.json` [`93e9f53a`] gives
     `start_repeat_share` 0.5147, so 163,158 games replay a start already played in G1. Counted on CPU for this record
     from `pool_G1/gen_0001/collect/games.jsonl` (`opening_id` and `uci` per game):
     - **153,842 distinct starting positions.** That is every TRAIN line of the two books; 5,114 starts were played
       once and none more than 3 times.
     - **316,883 distinct games** (the same start and the same full move list), so 117 games exactly repeat another.
     - The within-collect repeated-input share of stored rows is 0.39 % (`repeat_rate_within` 0.0039, bound 5 %).

     So the pool holds about 317k distinct trajectories from about 154k distinct starts. Its opening diversity is
     about half its game count.
   - 4, G1's recal anchor is a different run's fit.
   - 5, one seed and no compute-matched stock control.

## Mechanism (banked before the match; diagnostic, no rule)

Bank: `~/chess-artifacts/operations/rl-fast-volume-g1-mechanism-20261203/`.
- The write-up is `g1_mechanism.md` [`da423ad4`].
- The predictions are `PREDICTIONS.md` [`7b55f98e…`], sha in `PREDICTIONS.sha256`, written at 19:40 EST on 12-02
  before any G1 forward.
- Integrity: `SHA256SUMS` [`36affcc2`].

**Timing.** The readings' outputs (`out/*.json`) were written between 20:16 and 20:17 EST. The match's first game is
stamped 20:21:57. The final `g1_mechanism.md` (20:46 EST) predates the first seat result (22:05:51). G1 is the RAW
trained net; SL is the SL base; L3 is the same recipe on stock 64-sim games, at a different dose (below).

| Reading (quoted from `g1_mechanism.md`) | G1 − SL | L3 − SL | G1 − L3 (paired) | Pre-stated direction (`PREDICTIONS.md`) and outcome |
|---|---|---|---|---|
| Raw-policy argmax regret vs deep SF, 2,433 audit rows (cp) | **−1.68 [−4.83, +1.09]** | −5.90 [−10.37, −2.01] | — | (i) "volume helped policy": G1 − SL more negative than −5.9 → **not met** |
| Policy KL to the stored target, stock hold-out | −.0768 [−.0844, −.0688] | −.1315 [−.1434, −.1197] | **+.0548 [+.0466, +.0631]** | (i): G1 below L3 → **not met** (G1 moves about 58 % as far) |
| KL to the SL base's 64-sim search (R5), audit rows | −.0402 [−.0487, −.0324] | −.0364 [−.0497, −.0227] | not computed | (i): G1 closes more → **unresolved** |
| Refit value NLL, stock hold-out | −.0093 [−.0174, −.0011] | −.0158 [−.0244, −.0075] | **+.0064 [+.0009, +.0121]** | (ii) "fast labels hurt value": G1 above L3 → **met** |
| Refit value NLL, fast hold-out | −.0316 [−.0396, −.0237] | −.0239 [−.0314, −.0164] | **−.0076 [−.0138, −.0020]** | (ii): G1 better here → **met** |
| Sibling ordering vs deep SF, 38,705 pairs | **+.0059 [+.0027, +.0095]** | +.0021 [−.0008, +.0053] | — | (ii): G1 below L3 → **opposite** |
| Outcome concordance (Harrell's C), stock | −.0004 [−.0042, +.0034] | +.0013 [−.0020, +.0046] | −.0017 [−.0054, +.0019] | null |

The dose confound is stated in the bank. L3 trained once over the four-pool union: 8,714,744 presented rows and
17,023 updates. G1 ran 4,670 updates on about 2.5M rows. Every G1 − L3 difference mixes fast-game rows with about 3.6×
fewer updates.

**Did the pre-match readings anticipate this result? No.**
- `PREDICTIONS.md` states directions only. It makes no Elo prediction.
- Read as a forecast, the readings showed no policy gain for G1 beyond L3's:
  - hypothesis (i)'s readings were not met (deep-SF regret, KL to the stored target) or unresolved (R5);
  - the value readings showed a label base-rate shift;
  - L3's own banked read vs the SL base is +9.12.
- Nothing in them pointed to G1 clearing +15 at 64 sims, yet G1 read +19.22 [+14.84, +23.59].
- **These readings UNDER-predicted 64-sim strength. They are therefore not a go/no-go gate for later generations.**
  This matches the evidence log's standing finding that no offline policy column predicts 64-sim strength beyond a
  shared sign.
- **This record does not explain the gain.** The one reading that moved in G1's favour (sibling ordering, +.0059) is
  small and is not claimed as the cause. No reading here was an intervention.

**The fit probe, and why volume was the lever under test.**
- The fast-volume proof was registered 11-29 on the owner's direction ("gain like 15 elo twice … in a day or two" with
  fast games). It launched 12-01, before the fit probe was read.
- The [fit probe](2026-12-01-rl-fit-probe.md#verdict-2026-12-02-same-session-as-the-readout) (#1680, read 12-02:
  **(A) data-limited**) then pointed independently at the same lever. Its pre-registered implication is "more distinct
  stored positions per generation, not more repeats", and it names this run's G1 (2.5M rows from 317k games, against
  about 2.8M from about 28k for a stock generation) as the nearest test.
- Its own criteria are neither confirmed nor contradicted here:
  - its "would confirm" needs G1 to beat L3 at 64 sims *with* a larger policy move on the stock hold-out. The policy
    move went the contradicting direction (+.0548 G1 − L3), and G1 vs L3 has not been played;
  - its "would contradict" needs G1 no better than L3 on both the match and the hold-out, and the match half is
    likewise unread.

## What runs next (pre-committed; nothing launched or changed by this record)

- **G2 has been collecting since 00:26:39 EST on 12-03** (`resume.log`: `run collect_2`).
- Only the registered differences separate it from G1:
  - actor, init and recal reference are `G1_baked.pt`;
  - collect seed 2026113042;
  - G2's recal box is anchored on G1's own final fit.

  The launcher, flags, games (317,000), fast sims 8, p = 0.08, the L3 arm and every threshold are unchanged.
  `ckcollect_2` checks G2's settings by value against collect_C's when the collect ends.
- **G2's gates:**
  - the recal box T ∈ [0.3498, 1.6908], b ∈ [−0.5100, +1.0200], R2 ≤ 0.1363 (Amendment 2);
  - the panel, divergence and LR take-effect gates as registered;
  - the 86 GiB host-RAM floor before `smoke_G2` and `train_G2`.
- **G2's reads:**
  - `r2G1`: G2 vs G1_baked, seed 2026113052, 12,800 games;
  - `r2SL`: G2 vs the SL base, seed 2026113051 (the same openings as this read), 12,800 games;
  - then the reported `r1W` (G1 vs W, seed 2026113053, 4,800).
- **The final rule** (`rule_fv.py final`), quoted:
  - SUCCESS iff the step-1 bar (met) **and** LB(G2 vs G1) > 0 **and** E(G2 vs SL) ≥ +25;
  - FAIL (no stacking) iff UB(G2 vs G1) < 0;
  - otherwise A1 "one fast generation shown; stacking not shown", or A2 "two positive steps; the two-step total is
    below the bar".
- An ambiguous label triggers nothing. The owner decides.
- **Projected time** (Amendment 2's measured rates): about 24 h from 00:26 EST on 12-03 if nothing holds. That is the
  collect at 14.4 h, CPU stages at 1.6 h, train through bake at 1.9 h, reads at 5.3 h and `r1W` at 1.0 h. This is a
  projection, not a commitment.

## Reproduction (CPU only; read-only on the bank)

```bash
FV=$HOME/chess-artifacts/operations/rl-fast-volume
OUT=$(mktemp -d)
# 1. the contrast and the rule, from the banked game logs (stdlib; reproduces the banked files exactly)
python3 $FV/contrast_fv.py 64 --arm G1 --out $OUT/contrast_G1_SL.json \
  --base $HOME/chess-artifacts/operations/rl-run1-pilot/sl_base.pt --look 2026113051 \
  G1=$FV/run/arenas/r1SL/r1SL_1_A.games.jsonl,$FV/run/arenas/r1SL/r1SL_1_B.games.jsonl
cmp $OUT/contrast_G1_SL.json $FV/run/contrast_G1_SL.json && echo contrast-identical
python3 $FV/rule_fv.py g1 $OUT/decision_1.json $OUT/contrast_G1_SL.json   # {"label": "continue to generation 2", "continue": true}
# 2. G1's W/D/L per seat (score_candidate is the candidate's; seat B's candidate is the SL base)
python3 - "$FV/run/arenas/r1SL" <<'EOF'
import collections, json, sys
for seat, g1_is_cand in (("A", True), ("B", False)):
    rows = [json.loads(l) for l in open(f"{sys.argv[1]}/r1SL_1_{seat}.games.jsonl")][1:]
    c = collections.Counter(r["score_candidate"] if g1_is_cand else 1 - r["score_candidate"] for r in rows)
    print(seat, "G1 W/D/L", c[1.0], c[0.5], c[0.0])
EOF
# 3. distinct starts and distinct games in G1's collect (Confound 5)
python3 - "$FV/run/pool_G1/gen_0001/collect/games.jsonl" <<'EOF'
import hashlib, json, sys
starts, games, n = set(), set(), 0
for line in open(sys.argv[1]):
    r = json.loads(line); n += 1; starts.add(r["opening_id"])
    games.add(hashlib.sha1((r["opening_id"] + "|" + ",".join(r["uci"])).encode()).digest())
print(n, len(starts), len(games))   # 317000 153842 316883
EOF
# 4. hashes
sha256sum $FV/run/decision_1.json $FV/run/contrast_G1_SL.json $FV/run/G1_baked.pt $FV/launch_fv.sh
```

The seats themselves were played by `launch_fv.sh` (`vs $SL $D r1SL 1 2026113051 6400 64 f G1_baked.pt`). Each seat's
exact `scripts/arena_standard.py` argv, settings and digests are in its `results.jsonl` row. The mechanism readings
rerun from `COMMANDS.txt` and `scripts/run_g1.sh` in their bank.

**Files** (sha256; full where the record pins identity, else the first 8 hex):

| File | sha256 |
|---|---|
| `FV/run/decision_1.json` | `7299d70dba5fe4485be6d46f0881db2e60b5892c66a116745368d2bddc732b13` |
| `FV/run/contrast_G1_SL.json` | `d43f1b912b0d2d9c92c7864a728f303c1d8b6124e61201c890d0618a48093522` |
| `FV/run/arenas/r1SL/results.jsonl` | `17582adee1a1b544d54bcc3745c1f4a8c2b4f67f907e3bc2266d9f9c459c81d2` |
| `FV/run/arenas/r1SL/r1SL_1_A.games.jsonl` | `eff81dff9756990cbb617ca0cb6cb0308fd81a8ef08075f0d09fc3430e0bd3dd` |
| `FV/run/arenas/r1SL/r1SL_1_B.games.jsonl` | `605f76db472003227cc106e287686a0d7186df2e4111f982ab22d03e9ac41246` |
| `FV/run/arenas/r1SL/r1SL_1_A.pgn` / `r1SL_1_B.pgn` | `b7892318` / `34e83d5d` |
| `FV/run/G1_baked.pt` | `f14039d1f23cc9e716356d494e5214323b80341fc8de40dae635b6566fa19c4a` |
| `~/chess-artifacts/operations/rl-run1-pilot/sl_base.pt` | `a39f900c944477c4ecf7f56cf0e1a6dd9486b67e5c2abb00973254e4bb6749b0` |
| `FV/run/fits_G1/recal_final.json` | `3c97807a` |
| `FV/launch_fv.sh` | `313a9bdf2a83491a783516769c47404c09ea3e571bf8780f1956dea2cf24e300` |
| `FV/SHA256SUMS` | `01c0e8a8195aa9fb22bbd3f8c40994951a5fc7009d9840fc0e81324ac5eb17c5` |
| `FV/rule_fv.py` / `FV/contrast_fv.py` | `421a18be` / `fed4ba45` (both listed in `FV/SHA256SUMS`) |
| `~/chess-artifacts/operations/rl-run1-pilot/openings/eval.pgn` | `067675c264fb6b88251a2afdcdb298a720646a19b26aa1a90e7ca779eaf2a4de` |
| `FV/run/aborted_20261203T010343Z/HOLD_RECAL_G1` | `7ba50dd1` |
| `FV/run/bounds_1.exit.r1miss` | `5b9f863b` |
| `FV/run/recal_bounds_G1.json` | `a96c33af` |
| `FV/run/collect_check_G1.json` | `93e9f53a` |
| `FV/run/pool_G1/gen_0001/collect/manifest.json` / its `games.jsonl` | `e3f9a3af` / `7e176569` (the manifest's `outputs.games.sha256`) |
| `rl-gen3-from-ro/run/pool_G3/gen_0001/collect/manifest.json` | `d4b72b87` |
| `FV/guard.log` (snapshot at this readout) | `c6135ea8` |
| mechanism `g1_mechanism.md` / `PREDICTIONS.md` / `SHA256SUMS` | `da423ad4` / `7b55f98e8a4ed7520e460ab51a602b368a435377672f1935d75490e7be1028fa` / `36affcc2` |
| mechanism `out/draw_rates.json` / `out/reading4.json` / `out/readings_r13.json` | `10704b20` / `bd27a911` / `959eaecc` |

`FV/run/resume.log`, `fv.log` and `exit.history` are still being appended by the live launcher, so no hash is given.
The lines cited above are quoted verbatim.
