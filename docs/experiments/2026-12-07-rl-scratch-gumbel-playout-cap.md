# 2026-12-07: RL — from-scratch Gumbel loop with KataGo playout-cap randomisation (launched 2026-12-07 10:50; **READ 2026-12-07: SUCCESS** — K11 beat P11 and P10 at near-total scores; steps 7–11 sum +390.7)

Parent: [2026-12-06 plain Gumbel loop from random weights](2026-12-06-rl-scratch-gumbel-loop.md), arm P
(c_scale 1.0, 100 sims, `s256x8`, 1,536 games per generation). This is that record's follow-up 3, moved ahead of
the SL-start control because of what arm P showed. One change: the playout cap.

## What arm P showed (generations 1–10; generation 11 was still running when this was written)

Arm P's launch note and verdict go into the parent record when generation 11 is read; by the parent's rule it is
already NO-SUCCESS (steps 4 and 5 have LB95 ≤ 0).

- Step Elo (generation N vs N−1, 400 games, 100 sims): +90, +166, +6, +2, +72, 0, −20, +151, −100 for steps 2–10.
  Generation 6 vs generation 1: +348 [+300, +410]. Steps 7–10 sum to about +31: flat and oscillating.
- **The value head memorises games.** Mean training value loss per phase fell 0.87 → 0.67 → 0.45 → 0.28 → … → 0.17
  (generation 10), while value NLL on held-out games (5 % of each window's games, never trained on) was 0.69 at
  generation 2 and then 0.74–1.58, above the 1.10 of a uniform guess in four of generations 3–10 (3, 6, 8, 9), moving by up to
  0.7 between consecutive generations. Held-out policy cross-entropy has not improved since generation 2 (2.38;
  2.53–2.65 after).
- A generation is ≈ 118 k rows from 1,536 games: about 77 stored positions per game sharing one outcome label, each
  presented twice, and a two-generation window of about 3,000 games.

## Hypothesis and control

- **Hypothesis**: with full search (and a stored row) on a quarter of the plies and a cheap search on the rest, the
  same collection time yields about 2.5× the games with a quarter of the rows per game. The value head then
  generalises (held-out value NLL stays below 1.0 and close to the training loss), and the loop keeps gaining past
  the generation where arm P went flat.
- **Control**: arm P (generations 1–10 banked, 11 running; it is not extended further), same net, seed, search settings on full plies, optimizer.
  No new control compute.

## Design (arm K) — identical to arm P except

- `--full-prob 0.25 --fast-sims 16`: each ply is a full ply with probability 0.25 (100 sims, Gumbel noise, stores a
  policy + value row) and otherwise a fast ply (16 sims, no root noise, plays the search's move, stores **no row**;
  `--fast-value-rows` stays off — value-only rows from fast plies would put the per-game label correlation back).
  KataGo's ratio is 600 / 100 visits at p = 0.25; 100 / 16 keeps the same ratio.
- **`GAMES = 3840`** (five waves of the 768 slots; arm P 1,536). Expected mean cost per ply 0.25 × 100 + 0.75 × 16 =
  37 sims against 100, so ≈ 2.5× the games is about the same collection time; the realised wall time per generation
  is reported beside arm P's (≈ 1,350 s with the owner's CPU jobs running beside it). Expected rows per generation
  ≈ 3,840 × 77 × 0.25 ≈ 74 k (arm P ≈ 118 k), so about 275 updates per phase against 440 (two generations' rows
  less the 5 % held out, / 512): fewer updates is part of the treatment, not a separate change. Collection may run
  longer than arm P's: simulations per generation are 0.93× arm P's, but per-ply fixed costs are paid 2.5× as often.
- Everything else as arm P: random init with the same seed, `s256x8`, c_scale 1.0 with the min-max rescale, m 16,
  c_visit 50, fresh tree per move, corrected draw rules, Syzygy, book openings, value = outcome,
  `--presentations 2`, NAdamW 1e-3 (500-step warmup, continued optimizer state), step matches of 400 games at
  100 sims with noise off. Arena play is not capped (every arena move is a full search).

## Deciding yardstick

Arm K's generation-11 net (candidate) vs arm P's late nets (reference), the parent record's arena command at
100 sims, c_scale 1.0 on both seats, 400 games per match (200 EVAL openings, both colours, pair = unit). Arm P's
consecutive generations swing by +151 and −100, so one P net is a lucky or unlucky reference: K11 plays **both P11
and P10**. K vs P at the same generation is also played at generations 4 and 8 and reported.

## Pre-committed rule

- **SUCCESS**: K11 has LB95 > 0 against **both** P11 and P10, AND the sum of arm K's own step point estimates for
  steps 7–11 is ≥ +100 (arm P's flat stretch). The cross-arm matches are the yardstick; the step sum is the
  second clause of the rule, read from arm K's own step matches.
- **KILL**: K8 vs P8 has UB95 < 0 → stop at generation 8 (behind at equal generations with no sign of catching up).
  P8 is the registered reference for this clause whatever its own step result.
- Otherwise NO-SUCCESS at generation 11. A cross-arm interval containing 0 is reported as "not resolved".
- **Mechanism prediction, reported whatever the Elo**: arm K's held-out value NLL is below 1.0 at every generation
  from 3 on, and its gap to the phase's mean training value loss is under half of arm P's at the same generation.
  If the prediction holds and the Elo rule fails, memorisation was not what held arm P back; if it fails, the cap
  did not fix memorisation and the next lever is the window (more games per update), not this one again.
- Budget: ≈ 0.75 GPU-h per generation, ≈ 8.5 GPU-h to generation 11, plus four cross-arm matches (≈ 0.4 GPU-h).

## Mechanism readings (every generation)

As the parent record, plus: rows per game, games per generation-hour, mean training value loss beside held-out
value NLL, share of plies searched in full (realised), self-play draw rate and game length (fast plies play weaker
moves, so outcomes get noisier — the known cost of the cap).

## Recovery

As the parent record: every generation keeps its collect, trainer checkpoint and arenas; resume = rerun the
launcher; `STOP` drains a collect. Arm P's bank is read-only for this record.

## Confounds

- Fewer rows and updates per generation come with the cap (stated above); a win or loss is for the package.
- Fast plies add weaker moves to the games, so positions and outcomes differ in kind, not only in count.
- One seed per arm; the owner's CPU jobs share the machine, so wall times are compared with that noted.
- Arm P's generation-11 and generation-10 nets are the fixed references (generation 8's for the KILL clause);
  arm P is not extended.

## Launch note (2026-12-07 10:50) and diagnostic addition (owner, 2026-12-07)

- Launched from pin `7617972af` when arm P's generation 11 was sealed. Arm P's own steps 7–11 summed to +125
  (0, −20, +151, −100, +94), not the +31 of steps 7–10 known when this record was written: arm P was slow and
  oscillating rather than flat. The rule is unchanged.
- Generation 1: 3,840 games, 117,037 rows (30.5 per game: games from random weights are long), 218 updates,
  +849 [+716, +∞] over random weights (reported only). The coordinator observed a stall of about ten minutes
  in the WSL GPU bridge during its collection (three of six collect processes blocked in a driver call, then
  resumed; no process was restarted). The bank does not record it (no paused seconds, no log line).
- **Midpoint checkpoints (diagnostic only; owner's request).** From the launcher's next start (generation 5) each
  training phase also writes one weights-only snapshot at about half its updates (`--snapshot-updates`, which
  leaves the training bit-identical on CPU; the final checkpoint still feeds the next generation). Reported:
  midpoint vs final on the same held-out games every generation from 5, and midpoint-vs-final matches (the
  step-match command, 400 games, 100 sims) at generations 8 and 11. The midpoint of a two-generation window is
  half of a mix of first and second presentations, not "every row once". None of this enters the rule.
- If arm K still shows credible gains at generation 11, a separate bounded extension toward generation 20 is
  registered first, with fixed rules for continued improvement versus plateau.

## Verdict (2026-12-07): arm K — **SUCCESS** by the registered rule

Read from the bank `rl-scratch-gumbel-20261206`: `run_K/readout.json` (per generation), `arms.log` and
`run_x_K_P/xmatch_*.txt` (cross-arm matches), `run_K/loop/gen_NNNN/train/metrics.json` and its
`snapshots/step_*/metrics.json`, `run_K_mid/` (shadow retrains), `run_K/timeline.txt`, `run_K/loop/run_config.json`;
arm P from `run_P/readout.json` and `run_P/loop/gen_NNNN/train/metrics.json`. Times are local (UTC−5).

`run_K/readout.txt` ends with "VERDICT SUCCESS: steps 2-6 LB95>0 ... sum steps 2-11 = +1572.9": that is the loop's
built-in rule from arm P's record, not arm K's registered rule, and it plays no part in this verdict. The four
cross-arm match files `run_x_K_P/xmatch_*.txt` end with a "WINNER P" line: that label is reused from the arm-choice
head-to-head and means nothing here; the candidate is K in all four, and K won all four.

**Settings changes**: `run_K/loop/run_config.json` lists exactly one change, `snapshot_updates` null → 125 (adopted
at generation 5 with `--allow-config-change`). The extension's start at 16:15 added none (file read during
generation 12).

### Rule and verdict

Registered: "**SUCCESS**: K11 has LB95 > 0 against **both** P11 and P10, AND the sum of arm K's own step point
estimates for steps 7–11 is ≥ +100 (arm P's flat stretch). … **KILL**: K8 vs P8 has UB95 < 0 → stop at generation 8".

| Clause | Reading (candidate K minus reference P; 400 games, 100 sims, c_scale 1.0 on both seats) | Result |
|---|---|---|
| KILL: K8 − P8 UB95 < 0 | +821.7 [+699.5, +∞] | not triggered |
| K11 − P11 LB95 > 0 | +919.5 [+767.5, +∞] | pass |
| K11 − P10 LB95 > 0 | +759.1 [+648.6, +1112.3] | pass |
| K's steps 7–11 sum ≥ +100 | +138.0 + 80.4 + 97.1 − 2.6 + 77.7 = **+390.7** | pass |
| reported only: K4 − P4 | +361.0 [+310.8, +426.0] | — |

**Verdict: SUCCESS.**

The three late cross-arm matches are saturated: K won both games of 196 of 200 opening pairs against P8 (score
0.991), 198 against P11 (0.995) and 195 against P10 (0.988); the other pairs scored 1 or 1½ of 2, and K lost no
pair.
Near a total score the upper end of the score interval passes 1.0, so UB95 is +∞, and the point estimate is set by
the handful of pairs that were not won twice. It is not a calibrated Elo gap: K11 − P10 reads lower than K11 − P11
although P11 beat P10 by +94 in P's own step. What the matches show is that K's nets win almost every pair against P's
late nets; how large the gap is was not measured.

### Strength trajectory

| Gen | Step Elo [95 %] (N vs N−1, 400 games, 100 sims) | rows | rows / game | updates | plies after book | draw | collect s |
|---|---|---|---|---|---|---|---|
| 1 | +849 [+716, +∞] (vs random; reported only) | 117,037 | 30.5 | 218 | 122.4 | 0.160 | 1,230 |
| 2 | +336 [+289, +395] | 66,020 | 17.2 | 340 | 69.5 | 0.093 | 825 |
| 3 | +191 [+153, +233] | 68,613 | 17.9 | 250 | 72.1 | 0.059 | 808 |
| 4 | +298 [+254, +351] | 67,114 | 17.5 | 252 | 69.9 | 0.048 | 796 |
| 5 | +242 [+202, +288] | 68,216 | 17.8 | 252 | 71.6 | 0.056 | 820 |
| 6 | +115 [+81, +152] | 73,583 | 19.2 | 264 | 77.1 | 0.056 | 771 |
| 7 | +138 [+103, +176] | 76,987 | 20.0 | 281 | 80.2 | 0.047 | 912 |
| 8 | +80 [+47, +115] | 76,115 | 19.8 | 284 | 80.0 | 0.045 | 962 |
| 9 | +97 [+66, +130] | 81,060 | 21.1 | 291 | 85.1 | 0.070 | 1,034 |
| 10 | −3 [−37, +31] | 80,648 | 21.0 | 300 | 84.9 | 0.067 | 854 |
| 11 | +78 [+46, +111] | 83,397 | 21.7 | 304 | 87.6 | 0.076 | 970 |

Secondary (reported only): generation 6 vs 1 +1040 [+851, +∞] at 256 sims and also at 100 sims (score 0.9975 in
both); generation 11 vs 6 at 256 sims **+346 [+302, +401]** (arm P's same reading: +61 [+28, +94]); generation 11 vs 1
at 100 sims won all 400 games (+∞).

What is comparable:
- **Per generation** the arms differ in kind. K plays 3,840 games with a full search on a quarter of the plies
  (realised: rows are 0.247–0.250 of the plies after the book) and stores 17–22 rows per game from generation 2; P
  plays 1,536 games with every ply full and stores 75–104 rows per game. Over generations 2–11 K has 0.62× P's rows
  per generation (mean 74,175 against 119,301), 2.5× the games and fewer updates (250–340 against 433–525).
- **Collection time** per generation was 875 s for K against 1,357 s for P (means over generations 2–11), 0.64×,
  not the "about the same" the design expected. Per collection hour the two arms stored about the same rows
  (≈ 305 k against ≈ 316 k), K's from 3.9× as many games. This is not like for like. Per nominal simulation
  (K: rows × 100 + other plies after the book × 16; P: plies after the book × 100; divided by collect wall time) K
  collected 11.6–14.2 k sims/s in every generation, against 8.3–10.3 k for P in generations 2–11. That is about
  1.4× faster (means 12.8 k against 8.9 k). P's generation 1, mostly before the CPU jobs below, ran 12.6 k. The parent
  record attributes P's slowdown after generation 1 to the owner's CPU jobs sharing the host, and host load during K
  was not recorded, so part or all of K's wall-time advantage may be host load rather than the recipe.
- **Per GPU-hour**: K's loop reached generation 11 in 4.45 h (next section); P's took 2.44 h to generation 4,
  6.46 h to generation 10 and 7.57 h to generation 11 (its own wall time, not cleaned of its two gate refusals at its
  last arena). K11 beat P10 and P11 having used less GPU time than either. At P's generation-4 time K had finished
  generation 6 (2.24 h). No match at equal GPU time was played. The GPU-time comparison carries the same caveat as
  collection time: K collected about 1.4× more nominal simulations per second than P did in generations 2–11, P's
  slowdown is attributed to the owner's CPU jobs, and K's host load was not recorded. "Less GPU time" may therefore
  partly reflect host load, not the recipe.

### GPU time (launch to the end of the generation-11 cross-arm matches)

Method: every stage has start and end lines in `run_K/timeline.txt` (cross-arm matches: `run_x_K_P/timeline.txt`,
`arms.log`). Inside a stage the start of real work is read from the stage's own files: a collect's `starts.txt` mtime
(that mtime plus the collect's `wall_seconds` reproduces the `games.jsonl` mtime to within 1.5 s) and an arena's
`games.jsonl` header `created`. The launcher's own overhead is 40–41 s between stages (three idle samples 20 s apart)
and 7–10 s from a stage's start line to its work (the pinned gate). Any excess over that is a delay, attributed by
the refusal reason the gate logged (`run_K/loop.log`, each arena's `arena.log`) and by the timestamps in the side
job's own log or output files. One GPU job ran at a time.

| Component | seconds | hours |
|---|---|---|
| Wall: driver start 10:50:02 to the end of K11 vs P10 at 16:15:25 | 19,523 | 5.42 |
| Arm K's 30 stages, work only (11 collect+train, 15 own arenas, 4 cross-arm matches) | 15,306 | 4.25 |
| Launcher overhead at its usual length | 1,463 | 0.41 |
| Delays caused by side jobs (itemised below) | 2,545 | 0.71 |
| Unattributed delays (below) | 209 | 0.06 |

Arm K's loop to generation 11, without the cross-arm matches and without the side-job delays: **4.45 h** (4.39 h
without the unattributed 209 s as well). The registered budget was ≈ 9 GPU-h.

| Window | Stage delayed | Excess | Cause (evidence) |
|---|---|---|---|
| 12:16:48–12:29:41 | K4 vs P4 match | 765 s | the coordinator's CPU-only retrain of generation 3 (empty `CUDA_VISIBLE_DEVICES`) held the GPU device: the arena gate refused 16 times naming it; that CPU attempt was then stopped (header of `midpoint_shadow.sh`) |
| 12:32:49–12:38:25 | generation 5 collect | 296 s | shadow retrains of generations 1–4 on the GPU, 12:32:49–12:37:25 (`run_K_mid.log`) |
| 13:13:01–13:14:41 | generation 6 step arena | 60 s | benchmark cell `bench_collect_shapes/ceiling` (bank `engine-python-to-c-20261207`; output written 13:13:09–13:13:45) |
| 14:08:13–14:09:57 | generation 8 step arena | 64 s | benchmark cell `bench_collect_shapes/6x128s` (14:08:14–14:09:09) |
| 14:37:41–14:39:37 | generation 9 step arena | 76 s | benchmark cell `collect_slice2/6x128c` (14:37:45–14:39:18) |
| 14:43:53–14:46:23 | generation 10 collect | 110 s | benchmark cell `collect_slice2/12x128c` (14:43:57–14:45:30) |
| 15:02:23–15:04:54 | generation 10 step arena | 111 s | benchmark cell `collect_slice2/6x128` (15:02:30–15:03:54) |
| 15:09:58–15:16:19 | generation 11 collect | 373 s | generation-8 training screen, four retrains 15:09:18–15:15:32 (`run_K_vw.log`; both gate refusals name screen retrains) |
| 15:37:23–15:39:15 | generation 11 step arena | 104 s | same screen, retrain `p1` 15:36:43–15:38:17, exit 1 (`run_K_vw2.log`; the refusal names it) |
| 15:44:14–15:54:08 | generation 11 vs 6 (256 sims) | 586 s | same screen, three retrains 15:43:34–15:52:31 (`run_K_vw4.log`; six refusals name them, the seventh at 15:53:18 could not read the fds of an exiting process) |

Subtotals: coordinator's CPU job 765 s; shadow retrains 296 s; benchmark cells 421 s; generation-8 screen 1,063 s.
Each excess carries ±1–2 s from the choice of baseline.

Unattributed: 43 s at generation 2's collect (gate refused at 11:16:59 on utilisation 10 % at sample 4/5; no GPU job
named); 166 s in generation 11's sealing and training load (sealing 104 s against 15–21 s in generations 2–10;
training stage 147 s against 55–84 s, of which the training steps took 52 s). The second coincides with the screen's
shadow preparation (15:33:51–15:34:12), which is not shown to be the cause. Not in the files at all: the WSL GPU
bridge stall the coordinator saw during generation 1's collection (≈ 10 min, launch note). The bank has no trace of
it (paused seconds 0; per-process walls of 259–1,189 s, but spreads like that also occur without a stall, e.g.
161–774 s in generation 5), so it stays inside the 4.25 h of work, which may overstate K's own work by up to ≈ 0.17 h.

### Midpoint diagnostic (reported only)

Held-out games are the newest generation's only (5 % by game-id hash). The "held-out games" column counts held-out
games with at least one stored row, the ones that are scored. Generations 3 and 5 each have one more held-out game
(192 and 196) that ended before any full-search ply and stored no row. Shadow = generations 1–4 retrained afterwards
from the sealed stages with a snapshot added (`run_K_mid/`); their finals equal the real finals in every printed
digit (held-out value NLL, policy CE and the phase-mean losses).

| Gen | source | snapshot update / phase updates | held-out games (≥ 1 row) / rows | value NLL mid | final | final − mid | policy CE mid | final | final − mid |
|---|---|---|---|---|---|---|---|---|---|
| 1 | shadow | 109 / 218 | 175 / 5,789 | 0.948 | 0.945 | −0.003 | 2.713 | 2.671 | −0.043 |
| 2 | shadow | 170 / 340 | 199 / 3,439 | 0.688 | 0.698 | +0.009 | 2.332 | 2.284 | −0.048 |
| 3 | shadow | 125 / 250 | 191 / 3,476 | 0.618 | 0.608 | −0.010 | 2.166 | 2.126 | −0.039 |
| 4 | shadow | 126 / 252 | 195 / 3,380 | 0.585 | 0.560 | −0.025 | 2.341 | 2.298 | −0.043 |
| 5 | live | 125 / 252 | 195 / 3,344 | 0.636 | 0.645 | +0.009 | 2.290 | 2.251 | −0.039 |
| 6 | live | 125 / 264 | 179 / 3,586 | 0.602 | 0.590 | −0.012 | 2.086 | 2.047 | −0.039 |
| 7 | live | 125 / 281 | 179 / 3,574 | 0.603 | 0.610 | +0.007 | 2.132 | 2.119 | −0.012 |
| 8 | live | 125 / 284 | 210 / 4,159 | 0.647 | 0.665 | +0.018 | 2.014 | 1.985 | −0.029 |
| 9 | live | 125 / 291 | 188 / 4,035 | 0.572 | 0.563 | −0.008 | 2.047 | 2.022 | −0.026 |
| 10 | live | 125 / 300 | 195 / 4,101 | 0.634 | 0.647 | +0.013 | 1.991 | 1.986 | −0.005 |
| 11 | live | 125 / 304 | 199 / 4,411 | 0.669 | 0.673 | +0.004 | 2.054 | 2.035 | −0.019 |

- **Where the snapshot sits**: the shadows put it at exactly half the phase. The live run's `--snapshot-updates 125`
  is a fixed update count, so at generations 5–11 the snapshot is at 125 of 252–304 updates (41–50 %), not at
  "about half" as the launch note says.
- **Value**: the snapshot had the lower held-out value NLL in 6 of 11 generations (2, 5, 7, 8, 10, 11; 5 of the 7
  live ones), by 0.004–0.018; the final was lower in generations 1, 3, 4, 6 and 9, by 0.003–0.025.
- **Policy**: the final had the lower held-out policy CE in all 11 generations, by 0.005 (generation 10: 1.991 →
  1.986) to 0.048.
- **Limits** (owner's): halfway through a phase over a rolling two-generation window, with two presentations per
  row, is not "each row used once". The held-out set is 175–210 games per generation (≈ 5 % of 3,840), so
  differences of about 0.01 are within what one generation's held-out games can show. Mid and final are scored on the
  same games, but no paired interval was computed. This table does not show that the second half of a phase hurts the
  value head.
- **Midpoint-vs-final matches** (same paired openings, 100 sims, 400 games) for generations 8 and 11, plus 10, were
  queued when this was written; they are in the addendum below, with generation 15 from the extension.

### Addendum (2026-12-08): midpoint-vs-final matches (owner's 2026-12-07 request; reported only)

Each match is the phase's update-125 snapshot (candidate) against the same phase's final net (reference). They use 400
games, 100 sims and the step match's paired openings, seed and search, and were played in the extension's stage gaps.
Read from `run_K_mid/match_g00GG_mid_vs_final/results.jsonl` (log: `run_K_mid_matches.log`). The candidate sha256
equals the train manifest's update-125 snapshot and the reference sha256 equals its `model.pt`.

| Gen | snapshot / phase updates | snapshot − final, Elo [95 %] | pentanomial (WW, WD+DW, DD+WL, LD+DL, LL) |
|---|---|---|---|
| 8 | 125 / 284 | **+61.4 [+28.9, +95.1]** | 61, 11, 94, 5, 29 |
| 10 | 125 / 300 | **−75.0 [−110.0, −41.4]** | 26, 11, 84, 10, 69 |
| 11 | 125 / 304 | **−87.8 [−124.7, −52.8]** | 29, 5, 81, 8, 77 |
| 15 (extension) | 125 / 319 | **+256.2 [+215.5, +303.8]** | 130, 7, 53, 4, 6 |

- **The midpoint is not systematically better.** At generation 8 it beat its final; at generations 10 and 11 the final
  beat it by similar margins. Every interval excludes zero. A phase's second half sometimes helps and sometimes hurts
  by 60–90 Elo at 100 sims.
- **Generation 15's final is the collapse**, not a midpoint effect. The same final lost its step match −257.6 to K14.
  Its snapshot at update 125 was unaffected (+256.2 over the final). A retrain with an extra snapshot at update 220
  (`run_K_stab/ctl220`) read −22.6 [−56.4, +10.7] against the update-125 snapshot (that match directory has no `DONE`
  marker; 400 games were played). So the damage came between updates 220 and 319. Details are in
  `analysis_collapse_g15/REPORT.md` and the generation-15 screens record of 2026-12-08.
- **The held-out differences did not predict these results.** In the midpoint diagnostic table above the snapshot has
  the lower value NLL at generations 8, 10 and 11 (by 0.018, 0.013 and 0.004), yet it won at 8 and lost at 10 and 11.
  The final has the lower policy CE at all three (by 0.029, 0.005 and 0.019), yet it lost at 8. Neither column picks
  the winner of all three matches.
- **Limits (owner's)**: halfway through a phase over a rolling two-generation window, with two presentations per row,
  is not "every row used once". The snapshot sits at 39–44 % of these phases, at a fixed update count. These are four
  phases of one seed. No midpoint was used to generate games or for anything else.

### Mechanism reading

| Gen | K train value loss (phase mean) | held-out value NLL before → after | K gap (after − train) | P gap, same gen | held-out policy CE before → after | target H | prior H | KL(target ‖ prior) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.951 | 1.096 → 0.945 | −0.006 | −0.062 | 2.927 → 2.671 | 0.29 | 2.88 | 2.65 |
| 2 | 0.843 | 0.767 → 0.698 | −0.145 | +0.024 | 2.859 → 2.284 | 0.19 | 2.78 | 2.65 |
| 3 | 0.670 | 0.666 → 0.608 | −0.062 | +0.892 | 2.389 → 2.126 | 0.23 | 2.37 | 2.16 |
| 4 | 0.610 | 0.595 → 0.560 | −0.051 | +0.462 | 2.510 → 2.298 | 0.30 | 2.37 | 2.19 |
| 5 | 0.615 | 0.665 → 0.645 | +0.029 | +0.661 | 2.385 → 2.251 | 0.26 | 2.30 | 2.07 |
| 6 | 0.612 | 0.601 → 0.590 | −0.022 | +1.379 | 2.204 → 2.047 | 0.26 | 2.17 | 1.94 |
| 7 | 0.584 | 0.608 → 0.610 | +0.026 | +0.703 | 2.202 → 2.119 | 0.28 | 2.05 | 1.91 |
| 8 | 0.572 | 0.651 → 0.665 | +0.093 | +1.206 | 2.088 → 1.985 | 0.23 | 1.92 | 1.88 |
| 9 | 0.592 | 0.569 → 0.563 | −0.028 | +1.151 | 2.061 → 2.022 | 0.24 | 1.92 | 1.79 |
| 10 | 0.596 | 0.632 → 0.647 | +0.050 | +0.910 | 2.030 → 1.986 | 0.27 | 2.01 | 1.78 |
| 11 | 0.592 | 0.689 → 0.673 | +0.081 | +1.235 | 2.091 → 2.035 | 0.25 | 1.98 | 1.83 |

"Before" is the previous generation's net on this generation's held-out games, "after" the new net on the same games.

Measured:
- **The registered mechanism prediction holds**: held-out value NLL is 0.56–0.67 at every generation from 3 (below
  1.0), and K's gap to the phase-mean training value loss (−0.06 to +0.09) is under half of arm P's at every
  generation from 3 to 11 (P +0.46 to +1.38). At generation 8: K 0.572 training against 0.665 held out; P 0.182
  against 1.388. (The gap can be negative because the training loss is a mean over a phase in which the net improves.)
- **From generation 6, a phase no longer lowers held-out value NLL on its own generation's held-out games**, and
  phase-mean training value loss is flat at 0.57–0.62 from generation 4.
  Held-out value NLL for generations 6–11 is 0.590, 0.610, 0.665, 0.563, 0.647, 0.673: higher at the end, not
  monotonic. The held-out games are new each generation, so that series mixes the net with the games; on the same
  games, training a generation moved held-out value NLL by −0.016 to +0.015 in generations 6–11, i.e. no longer in a
  consistent direction.
- **Policy is still learning**: every phase lowered held-out policy CE on its own held-out games; across generations
  it went 2.28 (generation 2) → 1.99–2.04 (generations 8–11). Prior entropy fell 2.78 → 1.98 and KL(target ‖ prior)
  2.65 → 1.78–1.83. K's target entropy stayed 0.19–0.30 throughout, while P's rose from 0.25 to 0.53.
- **Games** got longer (plies after the book 69.5 at generation 2 → 87.6 at generation 11); the draw rate fell from
  0.093 to 0.045 (generation 8) and rose again to 0.076; 25–51 % of games were tablebase-adjudicated.

Interpretation (not established):
- The picture fits "with about 20 rows per game instead of about 77 under one outcome label, the value head
  generalises instead of memorising". But K differs from P in two coupled ways: a quarter of the rows per game AND
  2.5× the games per generation (about the same rows per collection hour). It also differs in fewer updates and in
  positions and outcomes shaped by fast plies. The design cannot separate these, so "the playout cap fixed
  memorisation" is not shown as the cause.
- A flat held-out value with policy still improving suggests the value head is now the slower learner. Longer games
  and a rising draw rate may also make outcomes harder to predict; nothing here separates the two.
- Held-out policy CE is not comparable across arms (K 1.99–2.04 late, P 2.55–2.65): CE includes the target's own
  entropy, and K's targets are sharper and come from different positions.

### What this does not show

- One seed per arm, and 400-game matches; the late cross-arm matches are saturated and give a direction, not a size.
- A from-scratch small net (`s256x8`, 16.0 M parameters) at 100 sims: nothing about strength at the SL base's level
  or with the production net.
- One better arm at generation 11 does not show that the loop keeps improving. The extension to generation 21 tests
  that under its own registered rule.
- Which of the coupled differences (rows per game, games per generation, updates, fast-ply positions) carries the
  gain.
- Nothing about c_scale beyond the P/M record's generation-4 claim; both arms ran 1.0.

### Next

- **Extension running**: its launch condition (this verdict SUCCESS) was met. `arms.log` 16:15:33: "K11 vs P11 LB95
  767.523; K11 vs P10 LB95 648.612; steps 7-11 sum 390.66…; rule SUCCESS=1", and arm K continued toward generation 21
  (generation 12's collect started 16:16:14). It is judged by
  [its own record](2026-12-07-rl-scratch-gumbel-k-extension.md).
- Proposals only, each needing its own record before launch:
  - a value-head learning-rate multiplier screen;
  - a 10 %-full-search arm, judged against K at equal GPU time;
  - an each-row-once arm (one presentation per row).
