# 2026-12-08: RL — after arm D: (1) the equal-compute control D26 − VA30, (2) arm Q: VA's recipe at 100 simulations with `c_scale` 1.4286 (**READ 2026-12-08: run 1 NOT RESOLVED; run 2 DEPTH NEEDED; recipe line VA**)

Arm D read STRONGER. This record registers the two follow-ups that result calls for. They are two separately gated
runs, run in this order, with one data-affecting change each:

> **Verdicts (2026-12-08, by the registered rules; [verdict sections](#verdict-run-1-equal-compute-control-not-resolved)
> at the end).** Run 1: **NOT RESOLVED**. D26 − VA30 pooled 800 games: +16.5 [−5.9, +39.1] at 100 sims, +18.3
> [−4.2, +40.8] at 256. Run 2: **DEPTH NEEDED**. Q26 − VA26 is −20.0 [−42.1, +1.9] at 256 and Q26 − D26 is −41.5
> [−64.3, −18.9] at 256; strength claim Q26 over VA26: no. Combined adoption cell (NOT RESOLVED × DEPTH NEEDED):
> **VA**, i.e. 100 sims with the collect at `c_scale` 1.0. Run 2's driver stopped once at a GPU gate before its rule
> and was rerun unchanged; see [run 2's provenance](#provenance-why-the-first-exit-had-no-rule-line).

> **Launch (2026-12-08).** Run 1 launched at **17:15:22** at merge commit `0f80a97b8` (this record's PR #1874). A waiter
> script kept outside the bank started its driver. The driver recomputed k from the timelines at start: **k = 4**
> (`arms.log` 17:15:23), as registered. Run 2 is queued behind it. It starts only when run 1's driver exits 0 with its
> rule line.

1. **Run 1, the equal-compute control.** Arm D won at equal games, but its collect + train cost more GPU time. Does D26
   still beat VA once VA has had at least the same collect + train time?
2. **Run 2, arm Q.** Arm D changed two things at the root at once: search depth, and the policy target's Q weight. Arm Q
   holds the depth at VA's and raises the collect's `c_scale` so the root scale matches D's. It asks which intervention
   reproduces D's gain (not which mechanism), and it is the cheap candidate recipe.

Parents: [arm D](2026-12-08-rl-scratch-gumbel-arm-d-deep-collect.md) (STRONGER; its verdict record follows when its
driver exits) and [the VA extension](2026-12-08-rl-scratch-gumbel-va-extension.md) (STILL IMPROVING).
Bank: `rl-scratch-gumbel-20261206`. Run 1 writes `run_VA` generations 27–30 and `run_x_D_VA` (new match directories);
run 2 writes `run_Q`, `run_x_Q_VA`, `run_x_Q_D`, `run_Q_reported` and `run_Q_anchor` (new).

## Motivation, and how much arm D's result supports

Arm D's deciding line (`arms.log` 15:45:49): **STRONGER**. D26 − VA26 (averages), pooled 800 games per depth:

| depth | block 1 (seed 2026120602) | block 2 (seed 2026120603) | pooled (deciding) |
|---|---|---|---|
| 100 sims | +21.7 [−14.1, +58.0] | +38.4 [+5.1, +72.4] | **+30.0 [+5.6, +54.8]** |
| 256 sims | +73.2 [+42.6, +104.9] | **+16.5 [−16.3, +49.6]** | **+44.5 [+22.1, +67.4]** |

Block 2 is computed from its own `games.jsonl` (the driver logs only block 1 and the pool).

- **It is one loop seed.** The words compare two single runs.
- **At 256 sims the two blocks disagree more than sampling usually allows.** Block 1 read +73.2, block 2 +16.5. The
  difference in mean pair score is +0.080 (SE 0.033, z 2.5). The two seeds draw different opening samples (12 of 200
  shared), so the gain at 256 may depend on the openings. The pooled +44.5 is the registered reading, and its interval
  does not include this between-block spread. At 100 sims the blocks agree (z −0.7).
- **STRONGER holds for the averaged nets; D26's raw net is behind VA26's.** Arm D's reported-only matches (`arms.log`
  16:25 and 16:32, one 400-game block each, seed 2026120602): D26 raw − VA26 raw **−57.0 [−91.6, −23.4] at 100 sims**
  and **−43.7 [−76.5, −11.6] at 256**. D's average − raw at 256 for generations 22–26 read +63.2, +57.0, +70.4, +47.2,
  **+137.0** (and +160.9 at 100 for 26, against VA26's +56.1). The averaged weights are what the loop collects with and
  what would be deployed from it, so STRONGER is the reading that matters for the recipe. But generation 26's
  average − raw is an outlier against 22–25 (+47 to +70): D26's raw net may sit at a low point of the raw-net
  oscillation already seen for VA17, VA19 and VA25. One raw-vs-raw generation is weak evidence either way.
- **Equal games is not equal compute.** Over generations 22–26 D's loop took 100.1 min of stage time against VA's
  76.8 min. Collect + train alone was 65.4 against 39.5 min (table under run 1).
- **D changed two things at the root.** At 256 simulations the root scale `c_scale × (c_visit + max_visit)` goes
  from 77 to 110, so at the same `c_scale` the stored target is more Q-weighted. Arm D's record said its words cannot
  separate deeper search from the sharper target. Arm Q raises `c_scale` everywhere it enters (below), so it tests an
  intervention, not the target alone.

## Order, readiness and the one-change rule

The runs go in order. Each needs:

- this record's PR merged;
- arm D's driver finished: rule line, reported-only matches and ladder. The check looks for its last line, "arm D
  finished: rule, reported-only matches and ladder";
- no other bank driver running.

Run 2 additionally needs run 1 finished (its last line, "equal-compute run finished").

**One data-affecting change each:**

- Run 1 changes nothing in VA's recipe; it only runs four more generations.
- Run 2 changes only the collect's `c_scale`.

Neither starts automatically. The coordinator starts each driver by hand.

---

## Run 1 — the equal-compute control

### Hypothesis and control

**Question.** Is D26 still ahead of VA once VA has had at least the same collect + train time?

- **Hypothesis (D's collect is worth its cost).** D26 beats VA(26 + k) at 256 sims, and at 100 sims too.
- **Alternative.** D's gain was bought with compute: VA's cheaper generations, given the same GPU time, reach D26.

**Control.** VA continued from VA26 to VA(26 + k), unchanged:

- the launcher `launch_scratch_VA.sh` (sha256 `3c798d1b…`) and pin `5bc99931f`;
- the run directory `run_VA` and its pinned `run_config.json` (no change);
- the VA extension's validity checks, copied exactly.

Only `MAX_GEN` rises.

### Pre-committing k from the timelines

**Definition: compute = COLLECT + TRAIN.** The loop matches are measurement overhead. They cost the same per generation
in both arms and would not exist in a production loop, so they are not the compute that differs. (A first draft of
this record counted them and got k = 2. The coordinator corrected the definition before review. That point is kept
as a reported-only reading, below.)

- Each `collect+train` stage is timed from its `start` line to its `end rc=0` line in `run_<arm>/timeline.txt`.
- VA's cost per added generation is the mean of its collect + train over 22–26.
- **Wall time is the proxy for GPU time.** Nothing here measures GPU utilisation. D collected with 4 processes and VA
  with 6. That changes CPU use, not the GPU work per game, but it may change how busy the GPU is per second.
- Both timelines have **no gate-refusal or retry lines**. The launcher's gate runs before each `start` line, so gate
  waits are outside the timed interval. VA collected at 37.1–38.6 k games/h and D at 19.6–21.4 k, each stable across
  the five generations. Other (non-bank) load on the box during the two windows was not controlled.
- **k is the smallest integer with VA's cumulative collect + train through 26 + k ≥ D's through 26.**

`eq_rule.py k` computes this. The loop-match columns are shown for the equal-loop-time point only:

| generation | VA: collect + train / loop matches / total (min) | D: collect + train / loop matches / total (min) |
|---|---|---|
| 22 | 7.82 / 5.95 / 13.77 | 13.60 / 5.60 / 19.20 |
| 23 | 7.88 / 5.84 / 13.72 | 13.07 / 5.60 / 18.67 |
| 24 | 7.93 / 5.99 / 13.92 | 12.87 / 5.67 / 18.53 |
| 25 | 8.03 / 5.60 / 13.63 | 13.37 / 5.10 / 18.47 |
| 26 (with the 256-sim and generation-1 matches) | 7.87 / 13.88 / 21.75 | 12.52 / 12.72 / 25.23 |
| **22–26** | **39.53** / 37.26 / 76.78 | **65.42** / 34.68 / 100.10 |

- VA's collect + train per generation: **7.91 min** (7.82–8.03).
- D − VA = 25.89 min = 3.27 VA generations.
- **k = 4:** VA's collect + train through 30 = 71.16 min, **8.8 % more** than D's 65.42.
- k = 3 falls 3.3 % short (63.25 min).

**A second basis, from the manifests** (collect `stats.active_seconds` + train `summary.wall_seconds`; this drops about
62 s of fixed stage overhead per generation in both arms): VA 34.32 min, D 60.33 min, 6.86 min per VA generation,
(D − VA) / per = 3.79, so **k = 4 on this basis too**. VA through 30 is **+2.4 %** vs D (k = 3: −9.0 %). `eq_rule.py k`
prints both; only the stage-line k is registered and checked.

| basis | VA 22–26 | D 22–26 | per VA generation | k | VA through 30 vs D | VA through 29 vs D |
|---|---|---|---|---|---|---|
| stage lines (registered) | 39.53 min | 65.42 min | 7.91 min | 4 | +8.8 % | −3.3 % |
| manifest active seconds | 34.32 min | 60.33 min | 6.86 min | 4 | +2.4 % | −9.0 % |

k = 4 errs against the more expensive arm: VA gets 2–9 % *more* collect + train time than D, by basis. For an adoption
decision that is the right side to err on, because D has to beat VA even when VA is slightly over-funded.

**The equal-loop-time point** (collect + train + every loop match) would be k = 2: VA 76.78 + 2 × 13.76 ≥ D's
100.10. It is kept as a reported-only reading (D26 − VA28 at 256 sims, one block), so both definitions are on record.

The driver recomputes k (collect + train) from the timelines at its start and refuses (exit 9) unless it is still 4.
D's and VA's 22–26 stage lines are final.

### The deciding yardstick (ONE fixed final sample)

**D26 (average) − VA30 (average), at 100 and 256 sims.** Two 400-game blocks per depth, seeds 2026120602 (block 1)
and 2026120603 (block 2). Only the **pooled 800-game reading per depth** is read; block 1 alone is descriptive.

```bash
for G in 27 28 29 30; do ARM=VA MAX_GEN=$G launch_scratch_VA.sh loop; done   # the VA extension's validity check after each
env -u ARM XA=D XB=VA XGEN=26 XGEN_B=30 XCS=1.0 launch_scratch_VA.sh xmatch                              # 100, block 1
env -u ARM XA=D XB=VA XGEN=26 XGEN_B=30 XSEED=2026120603 XCS=1.0 launch_scratch_VA.sh xmatch             # 100, block 2
env -u ARM XA=D XB=VA XGEN=26 XGEN_B=30 XSIMS=256 XCS=1.0 launch_scratch_VA.sh xmatch                    # 256, block 1
env -u ARM XA=D XB=VA XGEN=26 XGEN_B=30 XSIMS=256 XSEED=2026120603 XCS=1.0 launch_scratch_VA.sh xmatch   # 256, block 2
blocks_rule.py pool <block1> <block2> --cand <D26 avg sha> --ref <VA30 avg sha> --sims {100,256}
eq_rule.py e <pooled 100> <pooled 256>
env -u ARM XA=D XB=VA XGEN=26 XGEN_B=28 XSIMS=256 XCS=1.0 launch_scratch_VA.sh xmatch    # reported only: equal loop time
```

Generations 27–30 have no fifth-generation matches; the next is at 31. Every block record (and the reported-only one)
must show `search_candidate.gumbel.c_scale` = `search_reference.gumbel.c_scale` = 1.0. A deciding block that does not
stops the driver INVALID; the reported-only record is logged as refused and not read.

### The rule (`eq_rule.py e`), first clause that holds

1. **BEHIND**: UB95 < 0 at 256.
2. **AHEAD AT EQUAL COMPUTE**: LB95 > 0 at 256 **and** LB95 > 0 at 100.
3. **AHEAD AT DEPTH ONLY**: LB95 > 0 at 256 (not at 100; the 100-sim reading may be resolved below 0).
4. **NOT RESOLVED** otherwise.

| case | D26 − VA30 at 256 [LB95, UB95] | at 100 [LB95, UB95] | word |
|---|---|---|---|
| 1 | [+10, +60] | [+5, +50] | AHEAD AT EQUAL COMPUTE |
| 2 | [+10, +60] | [-20, +25] | AHEAD AT DEPTH ONLY |
| 3 | [+10, +60] | [-70, -20] | AHEAD AT DEPTH ONLY |
| 4 | [-60, -5] | [+10, +60] | BEHIND |
| 5 | [-20, +30] | [+10, +60] | NOT RESOLVED |
| 6 | [-20, +30] | [-20, +30] | NOT RESOLVED |
| 7 | [+0, +48] | [+5, +55] | NOT RESOLVED |
| 8 | [-48, +0] | [-60, -10] | NOT RESOLVED |

(`eq_rule.py etable`, which runs `e` on synthetic pooled lines.)

Case 3 is a 256-sim gain with a resolved 100-sim loss. It reads AHEAD AT DEPTH ONLY, not a strength claim. Case 5 is a
100-sim gain with no 256-sim gain. It reads NOT RESOLVED, because D's selling point was depth.

**What each word means for adopting D's collect as the baseline.** The owner's criterion is speed of improvement,
i.e. gain per GPU-hour.

- **AHEAD AT EQUAL COMPUTE**: D's collect improved faster per collect + train GPU-hour at both depths, even against a
  VA given 2–9 % more. Adopt 256-sim collects as the baseline, unless run 2 reads HIGHER c_scale REPRODUCES IT (then
  the cheaper recipe gets the same gain). The combined table under run 2 is the final word on the recipe.
- **AHEAD AT DEPTH ONLY**: per GPU-hour D is ahead only at 256. It is not a strength claim (the owner's both-depths
  rule). Adopt D's collect only if 256-sim play is the target; otherwise run 2 decides.
- **BEHIND**: at (slightly more than) equal collect + train time, VA's cheaper generations reach further at 256. D's equal-games gain was bought with
  compute. Keep VA's collect.
- **NOT RESOLVED**: equal compute does not separate them. D's equal-games STRONGER stands, but it is not shown to be
  faster per GPU-hour. The baseline stays a 100-sim recipe (VA, or Q if run 2 says Q gains); see the combined table.

### Reported only (pre-stated; none of these changes the word)

- **the equal-loop-time point**: D26 − VA28 at 256 sims, one 400-game block (seed 2026120602). It is one block, read
  against nothing. Caveat: seed 2026120602 at 256 sims draws the opening sample on which D26 − VA26 read +73.2 (block
  2 read +16.5), so this block shares arm D's more favourable openings;
- VA's steps 27–30 and average − raw at 100 sims (the loop's matches);
- the realised GPU time of both arms (VA 22–30, D 22–26, by the same stage arithmetic).

### Cost

- Four VA generations, with their loop matches: 4 × 13.8 min ≈ 0.92 h.
- Four deciding blocks: 2 × ≈ 3 min at 100 sims + 2 × ≈ 6.6 min at 256 ≈ 0.32 h.
- The reported-only 256-sim block: ≈ 0.11 h.
- About 40 s of gate per stage.
- **≈ 1.4 h** in total.

---

## Run 2 — arm Q: VA's recipe at 100 simulations with the root scale matched to D's

### Why this arm instead of the registered "256 sims at `c_scale` 0.70"

Arm D's record named the separating arm as 256 simulations at `c_scale` 0.70. That restores the root scale to
0.70 × 110 = 77 at 256 sims. This record registers **the mirror image** instead: **100 simulations with `c_scale`
raised so the root scale matches D's 110.**

- **Cost.** It runs at VA's speed: collect + train ≈ 7.9 min a generation instead of D's 12.5–13.6. The whole run
  is ≈ 2.7 GPU-h (cost table below), against arm D's registered ≈ 3.4–3.9.
- **It tests the candidate recipe directly.** If a higher `c_scale` reproduces D's gain, arm Q *is* the cheap recipe one
  would adopt. A 256-sim / 0.70 arm could only say "depth explains it" and would still leave the expensive collect.
- **The two arms answer the same question from opposite sides.** Q holds the root scale at D's value and the depth at
  VA's. The 0.70 arm holds the depth at D's and the scale at VA's.

### The variable: the collect's `c_scale` 1.0 → 1.4286

**Computed from the realised visits.** Each stored row carries the visits the C search put on each root child
(`root_child_visits`). For rows that used the full budget, the per-row maximum is:

| collect | rows (full budget) | max visit: median | mode (share) | mean | p10 / p90 |
|---|---|---|---|---|---|
| VA22 (100 sims) | 82,893 | 27 | 27 (82.7 %) | 28.47 | 27 / 35 |
| VA26 (100 sims) | 82,884 | 27 | 27 (82.4 %) | 28.46 | 27 / 35 |
| D22 (256 sims) | 79,688 | 60 | 60 (82.1 %) | 64.89 | 60 / 77 |
| D26 (256 sims) | 77,654 | 60 | 60 (82.8 %) | 64.94 | 60 / 86 |

These match the halving schedule's 27 and 60 for a root with at least 16 legal moves and no early stop.

**`c_scale` = (50 + 60) / (50 + 27) = 110 / 77 = 1.428571…, registered as 1.4286.** That gives a root scale of
1.4286 × 77 = 110.0 at the modal row. Matching the means instead would give (50 + 64.9) / (50 + 28.5) = 1.464.

**What is matched, and what is not.** The match is **at the root's final scale only**, at the modal row:

- **Rows with fewer than 16 legal moves.** They have larger max visits at both depths, so their scale ratio is not
  exactly 1.43.
- **Halving rounds.** The root scale is applied again at every halving round, with that round's max visit (VA/Q: 1, 4,
  11, 27; D: 4, 12, 28, 60). Q's per-round scales are 1.4286 × (50 + those), not D's.
- **Interior (non-root) nodes.** Every node uses `c_scale × (c_visit + that node's max child visits)`. Q multiplies
  every interior scale by 1.4286 at VA's visit counts. D keeps `c_scale` 1.0 at larger visit counts.
- **Fast plies.** These are 75 % of moves, 16 sims, and not stored. Fast and full plies are searched in one call with
  one GumbelConfig (`build_selfplay_gumbel_config`, `network_turn.py:310–314`) and per-game budgets
  (`network_turn.py:1401`). So Q's fast plies also search at 1.4286: root scale ≈ 1.4286 × 54 = 77, against 54 for VA
  and D.

**`c_scale` changes move selection during search, not only the stored target.** Every place it enters at pin
`5bc99931f`, traced from the flag:

- `scripts/simple_rl_loop.py` `--c-scale` → `CollectSettings.c_scale` → `simple_rl/collect.py:207`
  `SearchConfig(gumbel_c_scale=…)` → `selfplay/network_turn.py:314` `GumbelConfig(c_scale=…)` → `mcts/gumbel_c.py:1701`;
- it is positional argument 8 of the compiled `start_gumbel_sims` (`gumbel_c.py:2031`, and `2353` on the
  sequential path), parsed at `_mcts_tree.c:5276` and stored at `:5427`;
- `c_scale_root` is −1 on this path, so the root uses `c_scale` (`_mcts_tree.c:5443`).

The `.so` build record's source sha matches `_mcts_tree.c` at the pin.

1. **Root sequential-halving survivor score (C), every halving round.** `gss_score_candidates`
   (`_mcts_tree.c:1819–1855`): `gumbel + log prior + c_scale·(c_visit + max_visit)·q̂`, scale at line 1836. Called from
   `gss_score_and_halve` (`:2342`) after each round's simulations.
2. **The played move.** It is the halving survivor. In this loop the move temperature is 0 (`TEMP_START=0`,
   `TEMP_FLOOR=0` in the launcher), so the played move is the survivor of (1).
3. **The stored policy target (Python).** `gumbel_c.py:2553–2592`: `softmax(log prior + σ(completed Q))` with
   σ = `c_scale·(c_visit + max_visit)` from `gumbel.py:1137–1144`, using `max_visit` at the end of the search.
4. **Interior descent (C).** `tree_gumbel_select_child` (`_mcts_tree.c:3846–3857`, called at `:3971`):
   `log prior + c_scale·(c_visit + node max visits)·q̂`, then the paper's deterministic selection. It runs at every
   expanded node below the root that has a visited child.
5. **Not used:** the initial top-k shortlist (Gumbel + log prior only, `gumbel_c.py:1919–1936`) and the root
   full-width round (off in this loop).

So arm Q changes:

- the target the net trains on;
- which moves are searched and played in its games;
- the trees the targets are built on.

It is "VA's recipe at a higher `c_scale`", matched to D only in the root's final target scale. The words below must be
read with that.

### The arenas keep `c_scale` 1.0 for every net

The higher `c_scale` applies to the **collect only**.

- **The launcher line.** In `launch_scratch_Q.sh`, `ARM=Q` keeps `C_SCALE=1.0`. A new `COLLECT_C_SCALE=1.4286` enters
  only the collect string: `COLLECT="… --c-scale ${COLLECT_C_SCALE:-$C_SCALE} …"`. Every loop match (step,
  average-vs-raw, fifth generation) goes through `arena()`, which passes `--cand-gumbel "$(gumbel_arena)" --ref-gumbel
  "$(gumbel_arena)"`, and `gumbel_arena()` echoes `c_scale=$C_SCALE` = 1.0.
- **The xmatches** set `C_SCALE=${XCS:-1.0}`, and the driver passes `XCS=1.0`.
- **The check, from each arena's own record.** The driver checks that every loop match and every interim, deciding and
  reported-only block records `search_candidate.gumbel.c_scale` = `search_reference.gumbel.c_scale` = 1.0. "Every loop
  match" means the step and average-vs-raw matches of each generation and, at generation 26, the fifth-generation
  `vs_back5_s256` and `vs_g0001_s100` (required present, with their nets' identities), plus any other arena directory of
  that generation. A mutant match recorded at 1.4286 is refused (dry runs, including each fifth-generation match).

This is unlike `scripts/simple_rl_loop.py arena`, whose `--search-shape training` takes `c_scale` from the production
yaml. The launcher calls `arena_standard.py` directly with explicit `--cand-gumbel` / `--ref-gumbel`, as for every
arm.

`COLLECT_C_SCALE` is reset to empty before the arm case, so a value in the environment cannot reach another arm. Tested
with `COLLECT_C_SCALE=9.9` and `ARM=VA`: `--c-scale 1.0`.

### Background (cited, not re-derived)

- In this loop, `c_scale` 1.0 beat 0.1 by +521 / +759 at generation 4 (arms P/M,
  [the loop record](2026-12-06-rl-scratch-gumbel-loop.md)). A sharper target has helped here before.
- In the production loop, `c_scale` 0.1 was chosen for **target quality**, not play strength (CLAUDE.md, "Facts that
  are not apparent from the code"). That is a different loop with a Stockfish teacher.
- Neither says 1.4286 is better than 1.0 for this loop.

### Hypotheses

- **Higher `c_scale` reproduces it.** D's gain came from the larger root scale (the more Q-weighted target and the
  search changes that come with it). Then Q26 gains over VA26 at 256, and Q26 is shown within 40 Elo of D26.
- **Depth.** D's gain came from deeper search. Then Q26 does not gain 40 Elo over VA26 at 256, and D26 is ahead of Q26.
- **Both** contribute: Q gains over VA, and D gains over Q.

### Design

**Fork at VA21** (sealed; its average `d1733d10…` plays). `prepare_run_Q.sh` is `prepare_run_D.sh` with run_D →
run_Q. Every check is unchanged: 145 sealed outputs of 43 stages and 34 arenas. Its read-only source check passed on
2026-12-08.

**Generations 22–26**, one `launch_scratch_Q.sh` call each. Each generation uses arm VA's recipe exactly:

- 3,840 games, 6 × 128 collect processes;
- 100 full-search sims, 16 fast, full-prob 0.25;
- the average plays and the raw net trains;
- V's value settings;
- pin `5bc99931f`.

The one exception is the collect's `c_scale` 1.4286.

**Controls, both banked:**

- **VA26**: same sims, lower scale. The VA extension's generation 26.
- **D26**: same root scale, deeper search. Arm D's generation 26.

All three arms share VA21 and generations 0–21, the collect seed and the per-generation opening lists (checked).

### The launcher

`launch_scratch_Q.sh` is a copy of `launch_scratch_VA.sh` (sha256 `f3cc698b…`). Its diff against VA's launcher has
sha256 `5442acaa…`, and the readiness check refuses any other diff. The diff:

```diff
22a23,34
> # ARM Q COPY (record: docs/experiments/2026-12-08-rl-scratch-gumbel-equal-compute-and-arm-q.md). A copy of
> # launch_scratch_VA.sh above (sha256 3c798d1b000fbc6e5367ff61cdbf799e2c4e40053c7b05d4301a5ce2652f5fad) made 2026-12-08
> # because the VA extension's and arm D's drivers read that file. Further edits, all marked "arm Q":
> #   - ARM=Q: arm VA's settings, pin and averaging exactly, except the COLLECT's c_scale 1.0 -> 1.4286 (the variable:
> #     the root scale c_scale x (c_visit + max_visit) of a 100-sim full search, 1.4286 x (50 + 27) = 110, matches arm D's
> #     1.0 x (50 + 60) at the modal row). COLLECT_C_SCALE carries it into the COLLECT string only; C_SCALE stays 1.0, so
> #     every arena (gumbel_arena: the loop's step, average-vs-raw and fifth-generation matches) searches at 1.0, as for
> #     every other net; the loop refuses until prepare_run_Q.sh has built run_Q from run_VA (generations 0-21);
> #   - the value-settings / averaging refusal and the per-generation average-vs-raw match also apply to ARM=Q.
> #   SIMS 100, FAST_SIMS 16, FULL_PROB 0.25, COLLECT_PROCS 6, TOPK, C_VISIT, every arena (EVAL_SIMS 100, SEC_SIMS 256)
> #   and every training setting are VA's.
> #
65a78
> COLLECT_C_SCALE=       # arm Q: the collect's c_scale when it differs from C_SCALE (set by ARM=Q only; empty = C_SCALE)
157a171,179
>   # arm Q (record 2026-12-08-rl-scratch-gumbel-equal-compute-and-arm-q): arm VA forked at generation 21 (run_Q built by
>   # prepare_run_Q.sh). From generation 22 on: arm VA's exact settings, pin and averaging EXCEPT the collect's c_scale
>   # 1.0 -> 1.4286 (COLLECT_C_SCALE; the arenas keep C_SCALE 1.0). ALLOW_CHANGE adopts it into run_Q's copy of VA's
>   # run_config.json (one recorded change: c_scale).
>   Q)  C_SCALE=1.0; FULL_PROB=0.25; GAMES=3840; SNAPSHOT_UPDATES=125; ALLOW_CHANGE=1; VHEAD_MULT=0.25; W_WDL=0.25
>       WAVG_FLAGS="--weight-average tail --weight-average-tail-start 0"
>       COLLECT_C_SCALE=1.4286
>       PIN=5bc99931fbc702118717370b4ff37294cd7db05e   # = arm VA's pin
>       PINW=$HOME/projects/chess-worktrees/rl-scratch-gumbel-pin-7617972af-wavg2;;
159c181
<   *) echo "ARM must be P, M, K, S or VA"; exit 2;; esac
---
>   *) echo "ARM must be P, M, K, S, VA or Q"; exit 2;; esac
169c191
< COLLECT="--openings-dir $OPENINGS --device cuda --sims $SIMS --topk $TOPK --c-visit $C_VISIT --c-scale $C_SCALE \
---
> COLLECT="--openings-dir $OPENINGS --device cuda --sims $SIMS --topk $TOPK --c-visit $C_VISIT --c-scale ${COLLECT_C_SCALE:-$C_SCALE} \
271c293
< case "$STAGE" in pilot|loop|h2h|xmatch) ;; *) echo "usage: $0 pilot | ARM=P|M|K|S|VA loop | h2h | XA= XB= XGEN= [XGEN_B=] [XSIMS=] [XSEED=] xmatch"; exit 2;; esac
---
> case "$STAGE" in pilot|loop|h2h|xmatch) ;; *) echo "usage: $0 pilot | ARM=P|M|K|S|VA|Q loop | h2h | XA= XB= XGEN= [XGEN_B=] [XSIMS=] [XSEED=] xmatch"; exit 2;; esac
285c307,317
< if [ "$ARM" = VA ] && [ "$STAGE" = loop ] && { [ -z "$WAVG_FLAGS" ] || [ "$VHEAD_MULT" != 0.25 ] || [ "$W_WDL" != 0.25 ]; }; then
---
> # arm Q: the same refusal for a run_Q that prepare_run_Q.sh did not build (run_VA's generations 0-21)
> if [ "$ARM" = Q ] && [ "$STAGE" = loop ] && { [ ! -f "$RUN/prepared_from_VA.json" ] || [ ! -f "$LOOP/gen_0021/train/manifest.json" ]; }; then
>   echo "$(date -Is) REFUSED: $RUN was not built by prepare_run_Q.sh (prepared_from_VA.json, gen 21 train)"
>   exit 9
> fi
> if [ "$ARM" = Q ] && [ "$STAGE" = loop ] && { [ "$COLLECT_C_SCALE" != 1.4286 ] || [ "$C_SCALE" != 1.0 ] || [ "$SIMS" != 100 ] \
>      || [ "$FAST_SIMS" != 16 ] || [ "$FULL_PROB" != 0.25 ] || [ "$COLLECT_PROCS" != 6 ]; }; then
>   echo "$(date -Is) REFUSED: arm Q needs COLLECT_C_SCALE 1.4286, C_SCALE 1.0 (arenas), SIMS 100, FAST_SIMS 16, FULL_PROB 0.25, COLLECT_PROCS 6"
>   exit 9
> fi
> if { [ "$ARM" = VA ] || [ "$ARM" = Q ]; } && [ "$STAGE" = loop ] && { [ -z "$WAVG_FLAGS" ] || [ "$VHEAD_MULT" != 0.25 ] || [ "$W_WDL" != 0.25 ]; }; then
414,415c446,447
<   # arm VA: the same reading for ARM=VA
<   if { [ "$ARM" = S ] || [ "$ARM" = VA ]; } && [ "$(model_of "$g")" != "$(printf '%s/gen_%04d/train/model.pt' "$LOOP" "$g")" ]; then
---
>   # arm VA: the same reading for ARM=VA; arm Q: and for ARM=Q
>   if { [ "$ARM" = S ] || [ "$ARM" = VA ] || [ "$ARM" = Q ]; } && [ "$(model_of "$g")" != "$(printf '%s/gen_%04d/train/model.pt' "$LOOP" "$g")" ]; then
```

I sourced the settings section on CPU with `ARM=Q` and with `ARM=VA`:

- `ARM=Q`: `run_Q`, pin `5bc99931f`, 6 × 128, `--sims 100`, collect `--c-scale 1.4286`; `gumbel_arena()` =
  `c_scale=1.0,…`.
- The collect string differs from `ARM=VA`'s in that one token. The TRAIN string is byte-identical.
- `ARM=VA` through the Q launcher gives exactly the VA launcher's collect and train strings.

At the pin, on CPU, `check_run_config` on a scratch copy of run_VA's `run_config.json`:

- records exactly one new change, `{c_scale: 1.0 → 1.4286}`, under `--allow-config-change`;
- refuses it without the flag;
- `CollectSettings.c_scale` = 1.4286.

`build_configs` needs the pin's compiled extension, which the CPU interpreter lacks. The SearchConfig is therefore
checked at run time from each collect manifest's `dataclasses.search.gumbel_c_scale`.

### Proof that the value takes effect (validity, every generation, after its train)

**Producer side:**

- the collect manifest's `settings.c_scale` = 1.4286, and its settings differ from VA's same generation in `c_scale`
  only;
- `dataclasses.search.gumbel_c_scale` = 1.4286;
- `run_config.json` lists VA's three changes plus exactly `{c_scale: 1.0 → 1.4286}`.

**Consumer side (`q_rows.py`).** The stored targets are the c_scale-1.4286 targets of the trees that were searched.

Every stored row carries the inputs of its own target:

- the search's prior (`root_log_prior`);
- the completed Q (`root_child_q`);
- the root child visits;
- the root network value.

The pin builds the target from exactly these in Python. `q_rows.py` rebuilds each row's target at `c_scale` 1.4286 and
at 1.0 and asks which one the stored float16 target is. It reads every row of every shard (about 14 s a generation on
one core). The row-wise rebuild checks are the whole gate. It requires all of:

- (i) ≥ 98 % of rows within L1 0.01 of the 1.4286 rebuild;
- (ii) ≥ 10 % of rows informative, i.e. the two rebuilds differ by L1 > 0.02;
- (iii) ≥ 95 % of the informative rows closer to the 1.4286 rebuild.

The stored targets' mean entropy and top-1 mass are **reported, not gated**.

Calibration on banked collects, all at `c_scale` 1.0:

| collect | checked as | (i) match | (ii) informative | (iii) closer | entropy (reported) | result |
|---|---|---|---|---|---|---|
| VA22 | 1.0 vs 1.4286 | 0.9969 | 0.3201 | 0.9999 | 0.2118 | ok |
| VA22 | **1.4286 vs 1.0 (mutant)** | 0.6358 | 0.3201 | 0.0001 | 0.2118 | **REFUSED** (i), (iii) |
| D22 | **1.4286 vs 1.0 (mutant)** | 0.7519 | 0.2152 | 0.0002 | 0.1499 | **REFUSED** (i), (iii) |

On VA26 (3,000 rows) the 1.0 rebuild matched 99.93 % of rows, median L1 0.00006.

**Why there is no entropy gate.** A first draft gated generation 22 on mean entropy ≤ 0.19. The review showed it adds
no power:

- over all 83,141 VA22 rows the stored targets read **0.2118 nats, top-1 0.9179**; the same rows rebuilt at 1.4286
  read **0.1658, top-1 0.9352** (an earlier figure, 0.1620, was the first 20,000 rows only);
- a `c_scale` of 1.2 rebuilds to about 0.187 and would pass 0.19, while (i) and (iii) refuse it (0.515 match, 0.697
  closer, in the reviewer's mutant);
- a real Q22 searches different trees, so a threshold could only add a false INVALID.

The pre-stated direction is still sharper: Q22's collect is played by VA21's average exactly as VA22's was, so
generation 22's entropy against VA22's 0.2118 is reported as the one clean population comparison. Later generations'
entropies are reported too.

**A collect at `c_scale` 1.0 is refused.** In the dry runs:

- a generation collected at 1.0 fails the settings, settings-diff, SearchConfig and stored-target checks;
- a generation whose flags say 1.4286 but whose targets were built at 1.0 (the accepted-and-ignored case) fails the
  stored-target check alone.

**Also checked every generation** (unchanged from VA and D):

- the realised root visits: median = max = 100, ≥ 95 % of rows exactly 100, ≥ 90 % of rows carrying visits;
- every row's `search_budget` = 100;
- the same `starts.txt` as VA's same generation;
- VA's training, averaging and match-file checks;
- the loop matches at `c_scale` 1.0.

As in arm D, the check runs after each generation's train and loop matches, because the launcher runs collect and train
in one call. An invalid generation costs about one generation before exit 12, and nothing is decided on it.

**Generation 22 is checked before generation 23 starts.** The driver calls the launcher once per generation
(`MAX_GEN=22`, then `MAX_GEN=23`, …) and runs every validity check between the calls. The SearchConfig check is one of
them: `build_configs` cannot run on CPU (it imports the compiled `_lc0_ext`), so the driver reads the realised
`gumbel_c_scale` (and simulations, fast simulations, playout-cap fraction) from generation 22's collect manifest at run
time. A generation 22 collected at the wrong scale therefore stops the arm with exit 12 before any generation-23 stage.
The dry run shows this: with generation 22's manifest at 1.0, the launcher was called once (`MAX_GEN=22`) and
`run_Q/loop` holds no generation 23.

### The deciding yardstick (ONE fixed final sample per contrast)

**Q26 − VA26 and Q26 − D26 (all averages), each two 400-game blocks per depth at 100 and 256 sims** (seeds
2026120602 and 2026120603). Only the pooled 800-game readings are read.

```bash
for REF in VA D; do
  env -u ARM XA=Q XB=$REF XGEN=26 XGEN_B=26 XCS=1.0 launch_scratch_VA.sh xmatch                              # 100, block 1
  env -u ARM XA=Q XB=$REF XGEN=26 XGEN_B=26 XSEED=2026120603 XCS=1.0 launch_scratch_VA.sh xmatch             # 100, block 2
  env -u ARM XA=Q XB=$REF XGEN=26 XGEN_B=26 XSIMS=256 XCS=1.0 launch_scratch_VA.sh xmatch                    # 256, block 1
  env -u ARM XA=Q XB=$REF XGEN=26 XGEN_B=26 XSIMS=256 XSEED=2026120603 XCS=1.0 launch_scratch_VA.sh xmatch   # 256, block 2
done
blocks_rule.py pool <block1> <block2> --cand <Q26 avg sha> --ref <VA26 | D26 avg sha> --sims {100,256}
eq_rule.py q <Q-VA pooled 100> <Q-VA pooled 256> <Q-D pooled 100> <Q-D pooled 256>
```

### The rule (`eq_rule.py q`): a two-way reading at 256 sims, first clause that holds

**The words describe which INTERVENTION reproduces arm D's gain; they do not isolate the stored target from move
selection.** The collect's `c_scale` enters the root halving, the played move, interior descent, the stored target and
the fast plies (above).

1. **BOTH CONTRIBUTE**: Q − VA LB95 > 0 at 256 **and** Q − D UB95 < 0 at 256. Q gained over VA, and D gained over Q.
2. **HIGHER c_scale REPRODUCES IT**: Q − VA LB95 > 0 at 256 **and** Q − D LB95 > −40 at 256. Q is shown not to trail
   D by 40 or more (the same 40-Elo bound as the depth word).
3. **Q GAINS; Q vs D NOT RESOLVED**: Q − VA LB95 > 0 at 256, and Q − D is neither resolved below 0 nor bounded above
   −40.
4. **DEPTH NEEDED**: Q − VA shows NO GAIN at 256 by the +40 bound (UB95 < +40; this includes a resolved loss),
   **and** D is ahead of Q (Q − D UB95 < 0 at 256).
5. **NOT RESOLVED** otherwise.

Printed with the word, never changing it:

- **"strength claim Q26 over VA26: yes"** only if Q − VA LB95 > 0 at **both** depths (the owner's rule);
- a note when Q − VA UB95 < 0 at 256: the collect's `c_scale` 1.4286 cost strength at 256.

The 100-sim readings are reported; the words are read at 256, as in arm D.

| case | Q26 − VA26 at 256 [LB95, UB95] | Q26 − D26 at 256 [LB95, UB95] | word |
|---|---|---|---|
| 1 | [+10, +60] | [-60, -10] | BOTH CONTRIBUTE |
| 2 | [+10, +60] | [-25, +25] | HIGHER c_scale REPRODUCES IT |
| 3 | [+10, +60] | [+5, +55] | HIGHER c_scale REPRODUCES IT |
| 4 | [+5, +35] | [-60, -10] | BOTH CONTRIBUTE |
| 5 | [-25, +25] | [-60, -10] | DEPTH NEEDED |
| 6 | [-60, -10] | [-90, -40] | DEPTH NEEDED |
| 7 | [-25, +25] | [-25, +25] | NOT RESOLVED |
| 8 | [-10, +45] | [-60, -10] | NOT RESOLVED |
| 9 | [+0, +50] | [-60, -10] | NOT RESOLVED |
| 10 | [-60, -10] | [-25, +25] | NOT RESOLVED |
| 11 | [+10, +60] | [-45, +1] | Q GAINS; Q vs D NOT RESOLVED |
| 12 | [+10, +60] | [-30, +16] | HIGHER c_scale REPRODUCES IT |

(`eq_rule.py qtable`.)

- **Case 4**: a resolved Q − VA gain under +40 with D ahead of Q reads BOTH CONTRIBUTE, because BOTH is checked before
  DEPTH.
- **Cases 11–12** (the reviewer's): with Q − D = −22 [−45, +1], Q could still trail D by most of D's gain, so the word
  is Q GAINS, not REPRODUCES. With [−30, +16] the 40-Elo bound holds.
- **Cases 8–9**: Q − VA is neither resolved above 0 nor bounded below +40, so the depth word does not fire.
- **Case 10**: Q is worse than VA and not separated from D. It reads NOT RESOLVED with the "cost strength" note.
- **Case 3**: Q ahead of D at 256 reads HIGHER c_scale REPRODUCES IT: the higher scale did at least as well as depth.

**What each word means for the baseline recipe.** Cost beside each arm (collect + train per generation, 22–26): **VA
7.9 min** (6 processes), **Q at VA's cost** (same processes and budget; realised time reported), **D 13.1 min** (4
processes). Every word that favours 256 sims is **pending run 1**: depth contributing at equal generations is not
depth being worth its compute.

- **HIGHER c_scale REPRODUCES IT**: adopt `c_scale` ≈ 1.43 at 100 sims, the cheap recipe. It is a strength claim over
  VA only if the both-depths line says yes.
- **BOTH CONTRIBUTE**: 256 sims on top of the higher scale, **pending run 1**: only if run 1 read AHEAD AT EQUAL
  COMPUTE. Otherwise stay at 100 sims and raise `c_scale`.
- **Q GAINS; Q vs D NOT RESOLVED**: adopt Q over VA only if the both-depths line says yes. Whether 256-sim collects add
  anything stays open.
- **DEPTH NEEDED**: the gain needs 256-sim search. Adopt 256 sims **pending run 1**: only if run 1 read AHEAD AT EQUAL
  COMPUTE; if run 1 read BEHIND or NOT RESOLVED, depth is not shown worth its compute.
- **NOT RESOLVED**: no attribution. The baseline is decided by run 1 alone.

**Run 1 × run 2 → baseline recipe** (`eq_rule.py adopttable`; VA = 100 sims at 1.0, Q = 100 sims with the collect at
1.4286, D = 256 sims at 1.0). This table is the combined adoption line; no pair of words gives two recipes.

| run 1 ↓ / run 2 → | HIGHER c_scale REPRODUCES IT | BOTH CONTRIBUTE | Q GAINS; Q vs D NOT RESOLVED | DEPTH NEEDED | NOT RESOLVED |
|---|---|---|---|---|---|
| AHEAD AT EQUAL COMPUTE | Q | D; then a c_scale arm at 256 | D; Q vs D at equal compute open | D | D |
| AHEAD AT DEPTH ONLY | Q | Q (D only if 256-sim play is the target) | Q (both-depths line), else VA; D only if 256-sim play is the target | VA (D only if 256-sim play is the target) | VA (D only if 256-sim play is the target) |
| BEHIND | Q | Q: stay at 100 sims, raise c_scale | Q (both-depths line), else VA | VA | VA |
| NOT RESOLVED | Q | Q: stay at 100 sims, raise c_scale | Q (both-depths line), else VA | VA | VA |

- With REPRODUCES, Q is adopted under every run-1 word: Q is at VA's cost and is shown within 40 Elo of D26.
- "Q (both-depths line)" means Q only if Q26 − VA26 LB95 > 0 at both depths, else VA.
- **"Q" in the REPRODUCES and BOTH CONTRIBUTE columns is adopted on the 256-sim Q − VA reading alone.** A *strength
  claim* for Q also needs the both-depths line, so those cells are a strength claim only when that line says yes. If
  the 100-sim Q26 − VA26 reading is a resolved loss (UB95 < 0 at 100), those Q cells read the way the Q GAINS column
  reads on the same evidence: "Q only if the both-depths line holds, else VA". A resolved 100-sim loss means the line
  cannot hold, so those cells read VA, except in the AHEAD AT EQUAL COMPUTE row, where the cell reads D as the Q
  GAINS column does; in the AHEAD AT DEPTH ONLY row "D only if 256-sim play is the target" still applies. The D cells
  are unaffected. This is a reading note added after the merge. The generated table (`eq_rule.py adopttable`,
  sha-pinned in the bank) is unchanged.
- Run 1's own adoption lines above are superseded by this table once both words exist.

### Kill rule (arm D's, unchanged in form)

After generations 24 and 25 (`eq_rule.py kill`), the arm stops (exit 11) iff **two consecutive loop steps** (Q_g −
Q_{g−1}, averages, the loop's 400-game `vs_prev_s100`) have UB95 < 0 **and** the generation-24 interim Q24 − VA24
(averages, 256 sims, one 400-game block, seed 2026120602) has UB95 < 0. The interim is reported only and never
decides. A killed arm plays no deciding match and gets no word.

### Reported only (pre-stated; none of these changes the word)

- per generation 22–26:
  - the step and average − raw at 100 sims, with VA's and D's for comparison;
  - the updates;
  - the realised visits;
  - the `q_rows.py` line (stored-target entropy and top-1 mass);
  - the collect wall time;
- the 100-sim pooled readings of both contrasts;
- arm Q's loop GPU time;
- **Q26 raw − VA26 raw at 100 and at 256 sims**, one 400-game block each, and **Q26 average − raw at 256** (Q26 only),
  played after the rule as `run_D.sh` plays arm D's: the loop's arena at VA's pin, seed 2026120602, `run_Q_reported/`.
  Each record is checked for its nets' sealed sha256, its sims and `c_scale` 1.0 on both seats, and logged as refused
  otherwise. They sit beside D's raw readings in the motivation;
- **the outside ladder** (below).

Not included: average − raw at 256 for Q22–25, and other raw − raw matches.

### Outside ladder (reported only)

Every recipe since this morning is judged against the frozen Stockfish rung e1600 of
[the outside-anchor ladder](2026-12-08-rl-scratch-gumbel-outside-anchor-sf.md), so Q gets its cells too.
`anchor_Q.sh` plays **Q26 (average) vs SF e1600 at 100 and 256 sims, two 100-pair chunks each** (`e1600_Q26_s100_c0/c1`,
`e1600_Q26_s256_c0/c1`, 400 games per depth), exactly as `anchor_D.sh` plays D26 and VA26.

`anchor_D.sh` names its nets (D26, VA26) and arm D's readiness check in its body, so it cannot take Q26 without an
edit. `anchor_Q.sh` is a copy with only these changed: the net list, the readiness check (`check_Q_ready.sh`), the
output directory (`run_Q_anchor`), the PGN event name, the dry-run variable names (`Q_ANCHOR_*`) and the report call.
The match command and every frozen setting are `anchor_D.sh`'s:

- `scripts/bt4_node_odds_match.py` at the ladder's pin (`run_anchor/PIN`, `e1ee5c606`);
- our side the loop arenas' search (`c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold`).
  The ladder plays every net at 1.0, so Q26 plays the same search as D26 and VA26, not its collect scale;
- SF `run_anchor/bin/stockfish` (sha-checked) at e1600: go nodes 4096, `UCI_LimitStrength` + `UCI_Elo` 1600;
- openings `run_anchor/main200.jsonl` (sha-checked), seed 2026120811, threefold, 600 plies.

Every cell is validated by the unchanged `anchor_rule.py check` (sha `e0eb86a7…`), in the dry run too. Then
`eq_rule.py anchor` writes `run_Q_anchor/report.txt`:

- Q26's score and Elo vs SF at each depth;
- where arm D's cells exist (same pairs, chunks and seed), Q26 − VA26 and Q26 − D26 through the rung;
- Q26's depth gain (Elo at 256 minus at 100) and the depth-gain differences against VA26 and D26.

None of it is a word. It runs after the rule, behind its own readiness check, and resumes at the first cell without
`DONE`.

### Cost

| part | ≈ GPU time |
|---|---|
| loop, generations 22–26 (VA's realised pace, 76.8 min) | 1.3 h |
| interim (Q24 − VA24, 256 sims) | 0.11 h |
| deciding: 8 blocks (4 × ≈ 3 min at 100, 4 × ≈ 6.6 min at 256) | 0.64 h |
| reported only: Q26 raw − VA26 raw at 100 and 256, Q26 average − raw at 256 (arm D's took ≈ 3.5, 7.3 and 7 min) | ≈ 0.3 h |
| outside ladder: 4 cells (the ladder's V21 e1600 cells took 1.4–1.5 min at 100, 2.0–2.5 min at 256) | ≈ 0.15 h |
| gates | ≈ 0.15 h |
| **total** | **≈ 2.7 h** |

A higher `c_scale` may change game lengths and so the collect time a little. That is reported, not controlled.

---

## Readiness, recovery, what is banked (both runs)

**Readiness.**

- **`check_E_ready.sh`** (run 1) refuses unless:
  - `launch_scratch_VA.sh` is unchanged and the pin is clean;
  - `eq_rule.py` and `blocks_rule.py` are the registered files;
  - arm D has finished;
  - this PR is merged;
  - no `STOP_ALL`;
  - no other bank driver, launcher or bank script runs (run 1's own: `run_VA`, `run_x_D_VA`, `arms_E.pid`);
  - no dry-run override (`E_FAKE_MERGED`, `E_PINW`) is set on the registered bank.
- **`check_Q_ready.sh`** (run 2) checks the same, and also:
  - `launch_scratch_Q.sh` and its diff against VA's launcher are the registered ones;
  - `prepare_run_Q.sh`, `q_rows.py`, `anchor_Q.sh` and the unchanged `anchor_rule.py` are the registered files;
  - **run 1 has finished**.
- Each driver verifies its check's sha256 at start (exit 9 otherwise).
- Each driver **refuses its dry-run overrides on the registered bank** (exit 9, before writing anything):
  - run 1: `E_PY`, `E_L`, `E_READY`;
  - run 2: `Q_PY`, `Q_L`, `Q_LVA`, `Q_READY`, `Q_PREPARE`, `Q_ANCHOR`;
  - the ladder (`anchor_Q.sh`): `Q_ANCHOR_DRY`, `Q_ANCHOR_OUT`, `Q_ANCHOR_FAKE_MATCH`, `Q_ANCHOR_READY`, `Q_ANCHOR_PY`.
- The drivers are not verified at run time (a file cannot carry its own hash); their sha256 are in the table below.

**Recovery.**

- **Run 1** writes only `run_VA` generations 27–30 (new stages; 0–26 are sealed and only read) and new match
  directories `run_x_D_VA/arenas/g0026_D_vs_VAg30_*` and `g0026_D_vs_VAg28_cs1.0_s256`. Rollback = delete those (owner).
- **Run 2** writes only the new `run_Q`, `run_x_Q_VA`, `run_x_Q_D`, `run_Q_reported` and `run_Q_anchor`. It reads `run_anchor/` and
  `run_D_anchor/`.
- Neither touches a live yaml, production run or shared input.
- To stop:
  - `touch <bank>/STOP_ALL` stops either driver between stages;
  - `run_VA/loop/STOP` or `run_Q/loop/STOP` drains a running collect.
- To resume, rerun the driver: sealed stages and finished matches are skipped.
- Exit codes: 0 done or STOP_ALL; 1 a stage failed; 3 not ready; 8 the ladder's GPU gate stayed busy (run 2; rerun
  resumes); 9 refused; 11 killed (run 2); 12 INVALID.

**Banked** (rule 4: frozen observations):

- every sealed generation's manifests, shards (per-row targets, root visits, Q and priors), `games.jsonl` and
  `starts.txt`;
- every match's `results.jsonl` with its pentanomial and recorded search, plus `games.jsonl` / PGN keyed by seed and
  pair.

## Apparatus (bank `rl-scratch-gumbel-20261206`, created 2026-12-08; none launched)

| file | sha256 | role |
|---|---|---|
| `run_E.sh` | `f237af2d8650054a2e80b87157a137c959f4d5c0b0847f4803d1991bae81187b` | run 1 driver (K = 4; pins `check_E_ready.sh`) |
| `check_E_ready.sh` | `8de50be5ada386ca8be542bb1191eaec4c36e7bd7012ba60b263dcb0485bc8d6` | run 1 readiness (`REC_PR=1874`) |
| `launch_scratch_Q.sh` | `f3cc698b0a7831a09244a64e9dfb060609a03e94fd3f15abed8314b73ef04976` | arm Q's loop (copy of VA's, diff above) |
| `prepare_run_Q.sh` | `4d923944a19fdaf438e68207d852ed026bc490fd6819e1f8b46bbd032ac55019` | builds `run_Q` from run_VA 0–21, sha-checked |
| `run_Q.sh` | `5e52078fcd40501096b31172c7e3a2d75001980f589c7dc4112fd89cf407689f` | run 2 driver (pins `check_Q_ready.sh`) |
| `check_Q_ready.sh` | `60d1f920336128dd37ff5d49b1e037ebac0c690215143a7fcba15e22aa020d45` | run 2 readiness (`REC_PR=1874`) |
| `eq_rule.py` | `d771c817a93ed6e419fdba925c6ffde26f9b89685a492d7078c9a1abcbe532a1` | both rules, the kill rule, the tables (words, adoption), k on both bases, GPU time, the ladder summary |
| `q_rows.py` | `cd87bacb9a96d6111e4904fb0273b1daa4193fa55c6eb9f87277c1527133a84b` | the stored-target check (rows (i)–(iii) gate; entropy reported) |
| `anchor_Q.sh` | `4bf9074db153a0456aa92f7f30cfc72d0458c0c77d17f9dabd21ada046f6dc5e` | arm Q's outside ladder (copy of `anchor_D.sh` `92413da1…`) |
| `launch_scratch_VA.sh`, `blocks_rule.py`, `anchor_rule.py` | `3c798d1b…`, `52f2ba61…`, `e0eb86a7…` | unchanged, called / imported |

The diff sha (`diff launch_scratch_VA.sh launch_scratch_Q.sh | sha256sum`) is `5442acaa4da2fb0a10129491329b88eebfaf30dc912676d75d64759a9e46de78`.

### Dry runs (CPU only; stub banks, stub launchers, the real drivers, rules and row check)

**Run 1 driver** (`run_E.sh` against a stub bank holding the real timelines):

| scenario | exit | result |
|---|---|---|
| null blocks | 0 | k line (k = 4; k = 3 −3.3 %, k = 4 +8.8 %; equal loop time k = 2), generations 27–30 valid, four blocks, NOT RESOLVED, the reported-only D26 − VA28 at 256 logged, steps and GPU time logged |
| positive at both depths | 0 | AHEAD AT EQUAL COMPUTE |
| 256 positive, 100 null | 0 | AHEAD AT DEPTH ONLY |
| 256 positive, 100 negative | 0 | AHEAD AT DEPTH ONLY |
| 256 negative | 0 | BEHIND |
| a deciding block recorded at `c_scale` 1.4286 (mutant) | 12 | INVALID |
| the reported-only VA28 block recorded at `c_scale` 1.4286 (mutant) | 0 | the rule reads as before; the VA28 record is logged as refused, not read |
| a driver registering K = 2 (mutant: the old loop-time k) | 9 | refused: the timelines give 4 |
| not ready | 3 | refused before anything |

**Run 2 driver** (`run_Q.sh`; the stub loop writes shards whose rows carry root stats and targets built from them):

| scenario | exit | result |
|---|---|---|
| null blocks | 0 | five generations valid (`q_rows` ok, entropy reported), generation 26's four loop matches checked, interim and kill rule CONTINUE, eight blocks, NOT RESOLVED; the three reported-only matches logged; the ladder's four Q26 cells pass `anchor_rule.py check` and the report prints Q26, D26, VA26 and the via-SF contrasts |
| Q − VA positive at 256, Q − D null | 0 | HIGHER c_scale REPRODUCES IT |
| Q − VA positive at 256, Q − D −21.7 [−47.6, +3.9] | 0 | Q GAINS; Q vs D NOT RESOLVED |
| Q − D negative at 256 | 0 | DEPTH NEEDED |
| both | 0 | BOTH CONTRIBUTE |
| Q − VA positive at both depths | 0 | HIGHER c_scale REPRODUCES IT; strength claim yes |
| Q − VA negative at 256 | 0 | NOT RESOLVED, with the "cost strength" note |
| generation 23 collected at `c_scale` 1.0 (mutant) | 12 | INVALID: settings, settings-diff, SearchConfig, stored targets |
| generation 22 collected at `c_scale` 1.0 (mutant) | 12 | INVALID after the `MAX_GEN=22` call; the launcher is never called for 23 |
| a ladder cell played with the wrong search (mutant) | 12 | INVALID cell, from `anchor_rule.py check` |
| generation 25 flags 1.4286, targets built at 1.0 (mutant) | 12 | INVALID on the stored-target check alone |
| generation 22's loop matches at `c_scale` 1.4286 (mutant) | 12 | INVALID on the arena check |
| generation 26's `vs_back5_s256` at `c_scale` 1.4286 (mutant) | 12 | INVALID on the arena check; no deciding block played. The previous check (step and average-vs-raw only) accepts it (exit 0) |
| generation 26's `vs_g0001_s100` at `c_scale` 1.4286 (mutant) | 12 | INVALID on the arena check |
| the reported-only Q26 raw − VA26 raw at 256 recorded at 1.4286 (mutant) | 0 | logged as refused, not read; the rule is unchanged |
| a deciding Q − D block at 1.4286 (mutant) | 12 | INVALID |
| a second `run_config` change (mutant) | 12 | INVALID |
| steps 23–24 negative, interim negative | 11 | KILL after generation 24; one xmatch played (the interim) |
| steps 24–25 negative, interim negative | 11 | KILL after generation 25 |
| negative steps not consecutive / interim positive | 0 | CONTINUE |
| not ready | 3 | refused before anything |

**Rule mutants** (against the registered tables):

| mutant | rows changed |
|---|---|
| run 1: AHEAD AT EQUAL COMPUTE on 256 only | 2 (rows 2, 3) |
| run 1: BEHIND removed | 1 (row 4) |
| run 1: deciding on 100 instead of 256 | 6 |
| run 2: REPRODUCES without the −40 bound (the old SHARPNESS clause) | 1 (row 11 → REPRODUCES) |
| run 2: the Q GAINS clause removed | 1 (row 11 → NOT RESOLVED) |
| run 2: the margin at 20 instead of 40 | 2 (rows 2, 12 → Q GAINS) |
| run 2: BOTH CONTRIBUTE removed | 2 (rows 1, 4 → Q GAINS) |
| run 2: DEPTH without the +40 bound | 2 (rows 8, 9 → DEPTH NEEDED) |

**Override refusals.** These used copies whose registered-bank constant points at a scratch directory:

- each of run 1's three, run 2's six and the ladder's five overrides: exit 9, nothing written;
- a missing or unregistered check file: exit 9;
- **mutant**: `run_E.sh` with the refusal removed proceeds and writes `arms.log` and `launch_E.out` into the "registered
  bank".

**Readiness checks.**

On a stub bank (the PR faked merged), both checks read READY. Each of these was caught:

- PR unmerged;
- the arm D "finished" line missing;
- run 1's line missing (run 2's check only; run 1's check correctly ignores it);
- `eq_rule.py` changed by one byte;
- `q_rows.py` changed by one byte (run 2's check; run 1's check correctly ignores it);
- `anchor_Q.sh` changed by one byte (run 2's check; run 1's check correctly ignores it);
- `launch_scratch_Q.sh` changed by one character (run 2's check flags it twice: its sha, and the diff sha);
- another stage's live `launcher.pid`;
- a placeholder PR number;
- `STOP_ALL`.

Installed in the bank and run read-only against it on 2026-12-08, both checks are NOT READY for exactly the expected
reasons:

- PR 1874 is unmerged;
- another bank script is running (a coordinator analysis script; arm D's driver finished at 16:51 with its "arm D
  finished" line, so the arm-D condition now passes);
- for run 2, also: run 1 has not finished.

Every registered sha256 and the launcher diff passed. With `E_FAKE_MERGED=true` set on the real bank, the check
reports the override as NOT READY and still asks GitHub.

## Confounds

- **Run 1:**
  - **k = 4 over-funds VA.** VA30 has 2–9 % more collect + train time than D26 by basis (k = 3 would be 3–9 % short).
    This errs against D, the more expensive arm. The equal-loop-time point (VA28) is one reported-only block at 256,
    on arm D's more favourable opening sample.
  - Wall time stands in for GPU time; process counts differ (6 vs 4), and other load on the box was not controlled.
  - VA's per-generation cost is extrapolated from 22–26. Generations 27–30 are timed and reported, not re-fitted.
  - It is one VA continuation on one seed.
- **Run 2:**
  - **`c_scale` changes search, not only the target.** It enters the root halving every round, the played move,
    interior selection at every node, and the fast plies (above). Q matches D's root target scale at the modal row
    only.
  - **One seed per arm.** D's own 256-sim blocks differed by z 2.5, so a single Q26 − D26 reading carries that
    opening-sample spread too.
  - **Q26 − D26 compares nets trained on different collect depths at a different cost.** Run 1 prices that.
  - **The words name an intervention.** HIGHER c_scale REPRODUCES IT cannot say whether the stored target or the
    changed move selection did it.
- **Both runs:** the deciding matches are self-play family (same search code, the loop's EVAL book, `c_scale` 1.0
  arenas). Run 2's outside-ladder cells (reported only) are the one outside reference.
- **Raw vs averaged nets.** The words read the averaged nets. D26's raw net read behind VA26's raw net (motivation), and
  D26's average − raw is an outlier; Q26's raw − VA26 raw is reported beside it.

---

## Verdict, run 1 (equal-compute control): NOT RESOLVED

A waiter script kept outside the bank started `run_E.sh` at 17:15:22. The driver ran 17:15:23 → 18:47:40 and wrote
its last line, "equal-compute run finished". At start it recomputed **k = 4** from the timelines, as registered
(`arms.log` 17:15:23). The rule line is in `arms.log` at 18:40:09.

### The deciding reading

D26 − VA30, both averages (`model_avg.pt`), two 400-game blocks per depth:

| depth | block 1 (seed 2026120602) | block 2 (seed 2026120603) | **pooled 800 games (deciding)** | pentanomial (pooled) |
|---|---|---|---|---|
| 100 sims | −4.3 [−36.9, +28.1] | +37.5 [+6.5, +69.0] | **+16.5 [−5.9, +39.1]** | 85/37/184/19/75 |
| 256 sims | +42.8 [+10.9, +75.4] | −6.1 [−37.6, +25.4] | **+18.3 [−4.2, +40.8]** | 89/30/187/22/72 |

**The rule as registered** (`eq_rule.py e`, first clause that holds). BEHIND does not fire: UB95 at 256 is +40.8, not
below 0. AHEAD AT EQUAL COMPUTE and AHEAD AT DEPTH ONLY do not fire: LB95 at 256 is −4.2, not above 0. **NOT
RESOLVED.** That is the word the driver printed.

**Recomputed independently** (`analysis_verdicts_20261209/recompute.py`, stdlib only; it does not import the bank's
rule files). Each pair's score is rebuilt from the two games' `score_candidate` in `games.jsonl`. Elo is taken at the
mean pair score, and the interval at the mean ± 1.96 SE. All four blocks and both pools agree with the driver's lines
to 0.1 Elo, pentanomials included. Each record shows:

- 400 of 400 games in 200 full pairs, with seeds as registered;
- 100 or 256 sims on both seats, and `c_scale` 1.0 on both seats;
- candidate D26's average and reference VA30's average.

**The blocks disagree in opposite directions at the two depths.** In mean pair score, block 1 − block 2 is −0.060
(SE 0.033, z −1.8) at 100 sims and +0.070 (z +2.1) at 256. Seed 2026120602 at 256 sims is the opening sample on which
D26 − VA26 read +73.2 and block 2 read +16.5 (motivation). It favours D again here. The pooled reading is the
registered one; its interval does not include this between-block spread.

**Validity** (driver lines, `arms.log` 17:31–18:18): generations 27–30 all ok.

| generation | updates (= average points) | value-head step ratio | l2 raw-to-average |
|---|---|---|---|
| 27 | 321 | 0.25 | 31.65 |
| 28 | 329 | 0.25 | 32.11 |
| 29 | 327 | 0.25 | 32.03 |
| 30 | 320 | 0.25 | 31.79 |

### Reported only

- **The equal-loop-time point**, D26 − VA28 at 256 sims, one block (seed 2026120602): **−12.2 [−45.2, +20.6]**
  (pentanomial 39/18/76/24/43). It is one block, read against nothing, and it is on the opening sample that favoured
  D in both D26 − VA26 and D26 − VA30.
- **VA's steps 27–30 at 100 sims** (average(g) − average(g − 1), 400 games each): +9.6 [−24.5, +43.8], −13.0
  [−45.7, +19.4], −15.6 [−49.8, +18.2], +14.8 [−15.3, +45.0]. None is resolved, and their sum is −4.2. The steps are
  four separate matches between adjacent generations, all on the same 200 opening pairs (seed 2026120602); they do
  not add up to a four-generation reading, and their sum (about ±66 if they did) does not exclude a real gain. Ladder 2 (below)
  measured VA30 − VA26 through Stockfish at +52.8 [+18.9, +86.6] at 100 sims.
- **VA's average − raw at 100 sims, 27–30**: +167.3 [+133.6, +204.2], +39.3 [+7.2, +72.0], +109.5 [+74.9, +146.2],
  +20.9 [−11.1, +53.2]. Generation 27's raw net is weak against its average, as VA25's was.
- **Outside, through Stockfish** ([ladder 2](2026-12-08-rl-scratch-gumbel-ladder2-outside-transfer.md), first 400
  opening pairs, reported only): D26 − VA30 is **−6.8 [−40.3, +26.7] at 100 sims and −12.8 [−45.8, +20.2] at 256**.
  It is not resolved either; its point estimates have the opposite sign to the direct reading's.

### What the word supports

- **D's equal-games gain is not shown to be faster per collect + train GPU-hour.** Given 4 more generations (2–9 % more
  collect + train time than D, by basis; +9.4 % on the realised timelines below), VA30 is not separated from D26 at
  either depth. D26 is not shown behind either.
- Arm D's registered STRONGER (D26 − VA26 at equal games) is unchanged by this. It answers a different question.
- On the run-1 word alone the registered meaning is: "the baseline stays a 100-sim recipe (VA, or Q if run 2 says Q
  gains)". The combined table below is the adoption line.

### GPU time (actual)

The driver ran 17:15:23 → 18:47:40, **1.54 h of wall time** (registered estimate ≈ 1.4 h). Stage time, from each
stage's `start` to its `end rc=0` line:

| part | stage time |
|---|---|
| VA generations 27–30: collect + train | 32.1 min (8.0 min per generation) |
| VA generations 27–30: loop matches | 22.8 min |
| four deciding blocks and the reported-only block | 25.7 min |
| **total stage time** | **80.5 min = 1.34 h** |

The remaining 0.20 h is validity checks, readiness checks and the gate before each stage. VA's collect + train through
30 is 39.53 + 32.05 = **71.58 min, 9.4 % more than D's 65.42** (the registration predicted 71.16 min, +8.8 %).

---

## Verdict, run 2 (arm Q): DEPTH NEEDED

### Provenance: why the first exit had no rule line

Everything below comes from `arms.log`, `launch_Q_driver.out`, `launch_Q.out`, `launch_xQ.out`, the arena
directories and `codex-takeover.log`.

1. **First invocation.** The waiter started `run_Q.sh` at 18:48:10, after run 1's driver exited 0 with its rule line. The driver prepared
   `run_Q` from run_VA (generations 0–21). It ran generations 22–26, all valid. It played the interim and applied the
   kill rule after 24 and 25 (CONTINUE both times). It played deciding block 1 of Q26 vs VA26 at 100 sims (DONE
   20:27:35).
2. **The stop.** Block 2 (seed 2026120603, 100 sims) started at 20:28:16. The arena's own gate refused twice (utilisation at 10 %), and the launcher's idle wait then gave up: "not idle …
   within 600s; last smi '12407,41' (memory.used, util%)", arena rc 8, 20:44:28. The arena directory holds only an
   `arena.log` with the arena's two refusals (last written 20:34:25); **no game was played**. The driver logged "xmatch Q26 vs VA26 (100 sims, block
   2) failed rc=1". That line's code path is `exit 1` ("a stage failed"), so **the driver stopped before the rule**.
   The waiter logged "run 2: driver rc=0" at the same second, and **that line is wrong**. Its last line is
   `echo "$(date -Is) queue: run 2: driver rc=$?"`, and the `$(date -Is)` substitution runs first and resets `$?` to
   date's status. `false; echo "$(date -Is) rc=$?"` prints `rc=0`. (Run 1's line captured `rc=$?` into a variable
   first, so it is correct.) The waiter had nothing queued after run 2, so the wrong line triggered nothing. Whatever
   held the GPU (12.4 GB at 41 % utilisation) is not recorded in the bank. No file in the bank carries a modification
   time between 20:44:30 and 22:38:04 (`find -newermt`).
3. **The resume.** Codex's supervisor (a process outside the bank) logged "Arm Q resume starting" at 22:38:05 and
   reran **the registered driver**: the same `run_Q.sh` (sha256 `5e52078f…`, the registered file, unmodified since
   17:00 on 12-08), writing to the same logs. The bank does not record the exact command line. Readiness ran first and
   read READY (22:38:05), including the registered shas, the launcher diff, the pin, PR 1874 merged and no `STOP_ALL`.
4. **What the resume did** (the driver's own per-stage resume):
   - Generations 22–26: each launcher call returned "MAX_GEN reached" within 3–4 s. No collect or train ran again:
     the train manifests and `model_avg.pt` files keep their first-run mtimes (18:57–20:06).
   - **Every validity check ran again** on the sealed generations, with identical lines. That covers the settings,
     the SearchConfig, the `q_rows` stored-target gate, visits, starts, training, averaging and the loop matches at
     `c_scale` 1.0.
   - The interim cell was already DONE and was read, not replayed. The kill rule was evaluated again after 24 and 25:
     CONTINUE, with the same numbers.
   - Block 1 at 100 sims was DONE and was read, not replayed.
   - **Block 2 at 100 sims was the one replayed cell.** The driver moved the cell without DONE aside to
     `g0026_Q_vs_VAg26_cs1.0_seed2026120603.partial_20261209T034125Z` (22:41:25 local), and that directory holds zero
     games. It then played the cell whole, 22:41:25 → 22:46:30, rc 0.
   - The remaining six deciding blocks ran once each, 22:47 → 23:27. The rule line is at 23:27:02. Then came the
     three reported-only matches (23:27–23:50) and the four ladder cells (23:51–00:01; the first cell's gate refused
     once and its retry succeeded). The last line is "arm Q finished: rule, reported-only readings and ladder" at
     00:01:09.
5. **Outside the registered driver:** the supervisor that restarted it, and Codex's CPU replay of the 3,200 deciding
   games ("Independently replayed all 3,200 deciding Arm Q games", 23:36:43). Neither wrote a match or changed a
   reading. The bank's logs show no stage of the arm run by any other command.

**So every registered check ran, on the first pass and again on the resume, and no played game was replayed or
discarded.** The one cell played twice had zero games in its first attempt.

### The deciding reading

All averages; two 400-game blocks per contrast and depth; arenas at `c_scale` 1.0 on both seats:

| contrast | depth | block 1 (seed 2026120602) | block 2 (seed 2026120603) | **pooled 800 games (deciding)** | pentanomial (pooled) |
|---|---|---|---|---|---|
| Q26 − VA26 | 100 | −26.1 [−57.7, +5.0] | −39.3 [−71.3, −7.9] | **−32.7 [−55.0, −10.6]** | 58/32/184/29/97 |
| Q26 − VA26 | 256 | −1.7 [−33.1, +29.6] | −38.4 [−69.6, −7.8] | **−20.0 [−42.1, +1.9]** | 65/30/183/38/84 |
| Q26 − D26 | 100 | −49.8 [−81.6, −18.9] | −13.9 [−46.9, +18.8] | **−31.8 [−54.6, −9.3]** | 60/39/167/36/98 |
| Q26 − D26 | 256 | −45.4 [−78.0, −13.6] | −37.5 [−70.0, −5.6] | **−41.5 [−64.3, −18.9]** | 60/28/169/43/100 |

**The rule as registered** (`eq_rule.py q`, read at 256 sims, first clause that holds):

1. BOTH CONTRIBUTE, HIGHER c_scale REPRODUCES IT and Q GAINS all need Q − VA LB95 > 0 at 256. It is −42.1, so none of
   them fires.
2. **DEPTH NEEDED** needs Q − VA UB95 < +40 (it is +1.9) and Q − D UB95 < 0 (it is −18.9). It fires.

**DEPTH NEEDED**, with "strength claim Q26 over VA26: no" (Q − VA LB95 is below 0 at both depths). The "cost strength"
note needs Q − VA UB95 < 0 at 256. At +1.9 it does not fire. That is the line the driver printed.

**Recomputed independently** from the per-game rows, as for run 1. All eight blocks, four pools and the interim agree
with the driver's lines to 0.1 Elo, pentanomials included. Every record has 400 games in 200 full pairs, the
registered seed, sims and nets, and `c_scale` 1.0 on both seats.

**At 100 sims Q26 is behind both controls, resolved**: −32.7 against VA26, −31.8 against D26. At 256 it is behind D26,
resolved, and not separated from VA26 (−20.0, UB +1.9). Between blocks, Q26 − VA26 at 256 differs by z +1.6, with seed
2026120602 again the more favourable to the candidate; the other three contrasts are within z 1.6.

**Validity** (driver lines, `launch_Q_driver.out` 19:04–20:23, repeated identically on the resume): generations 22–26
all ok.

| generation | updates | realised root visits (rows with visits; share exactly 100) | `q_rows` (i) match 1.4286 / (ii) informative / (iii) closer | stored-target entropy, top-1 (reported) | collect wall |
|---|---|---|---|---|---|
| 22 | 316 | 82,434 of 84,357; 0.9968 | 0.9961 / 0.3142 / 0.9995 | 0.1644, 0.9357 | 338.5 s |
| 23 | 311 | 81,041 of 83,042; 0.9967 | 0.9975 / 0.3123 / 0.9999 | 0.1661, 0.9353 | 323.7 s |
| 24 | 311 | 81,824 of 83,954; 0.9967 | 0.9988 / 0.3137 / 1.0000 | 0.1703, 0.9330 | 330.7 s |
| 25 | 312 | 81,835 of 83,863; 0.9966 | 0.9994 / 0.3154 / 1.0000 | 0.1721, 0.9322 | 329.1 s |
| 26 | 313 | 83,371 of 85,359; 0.9969 | 0.9985 / 0.3167 / 0.9999 | 0.1723, 0.9330 | 334.1 s |

The collect manifests carry `c_scale` 1.4286 and `gumbel_c_scale` 1.4286. **The stored targets are the 1.4286
targets**: 99.6–99.9 % of rows match the 1.4286 rebuild, and ≥ 99.95 % of informative rows are closer to it than to
the 1.0 rebuild. The value reached the consumer. Generation 22's stored-target entropy is 0.1644 against VA22's 0.2118
on the same check: Q22's collect was played by VA21's average exactly as VA22's was, so this is the one clean
population comparison. The pre-stated direction (sharper) holds.

**Kill rule** (after 24 and after 25): no two consecutive steps had UB95 < 0, and the interim Q24 − VA24 at 256 read
−18.3 [−53.9, +17.0] (UB > 0). CONTINUE both times.

### Reported only (none changes the word)

**Q's steps and average − raw at 100 sims**, with VA's and D's for comparison (400 games each):

| generation | Q step | VA step | D step | Q average − raw | VA average − raw | D average − raw |
|---|---|---|---|---|---|---|
| 22 | +27.0 [−4.9, +59.3] | +13.9 | +57.9 | +49.8 [+18.8, +81.7] | +54.3 | +49.8 |
| 23 | +6.9 [−26.2, +40.2] | −6.1 | +27.9 | +127.0 [+94.3, +162.0] | +62.3 | +69.5 |
| 24 | −14.8 [−48.4, +18.6] | +10.4 | −3.5 | +75.9 [+43.6, +109.5] | +72.2 | +51.6 |
| 25 | +29.6 [−1.9, +61.6] | +12.2 | +40.1 | +76.8 [+43.8, +111.2] | +124.0 | +65.0 |
| 26 | +46.3 [+13.0, +80.5] | +31.4 | +22.6 | +80.4 [+46.8, +115.7] | +56.1 | +160.9 |

Q's own loop matches at generation 26: Q26 − Q21 at 256 sims (`vs_back5_s256`) **+72.2 [+41.0, +104.7]**, against
VA's +79.5 and D's +97.1. Q26 against generation 1: 200 of 200 pairs won (saturated). Q's loop improved over its five
generations about as VA's did, within its own family. Against VA26 directly it did not gain.

**Raw nets and averaging** (`run_Q_reported/`, one 400-game block each, seed 2026120602):

- Q26 raw − VA26 raw: **−35.7 [−70.5, −1.7] at 100 sims**, −9.6 [−41.3, +22.1] at 256. D26's raw net read −57.0 and
  −43.7 against the same VA26 raw net (motivation).
- Q26 average − raw at 256: **+35.7 [+2.0, +70.2]**. D's generations 22–26 read +47 to +70, then +137.0 at 26.

**Q's outside-ladder cells** (`run_Q_anchor/`, vs Stockfish e1600, main200 pairs [0, 200), paired with arm D's D26
and VA26 cells). All four cells were checked from their rows: net sha, Stockfish sha, pin `e1ee5c606`, sims, go nodes
4096, rung, openings and full pairs.

| net | 100 sims: score, Elo vs SF | 256 sims: score, Elo vs SF |
|---|---|---|
| Q26 | 0.507, +5.2 [−29.6, +40.1] | 0.801, +242.2 [+202.8, +287.8] |
| D26 | 0.578, +54.3 [+20.0, +89.7] | 0.826, +270.9 [+230.8, +318.1] |
| VA26 | 0.569, +48.1 [+14.3, +82.7] | 0.786, +226.3 [+188.4, +269.5] |

Through the rung, paired: Q26 − VA26 is −42.9 [−90.1, +4.4] at 100 sims and +15.9 [−40.5, +72.3] at 256. Q26 − D26 is
**−49.1 [−94.2, −4.0]** at 100 and −28.7 [−89.8, +32.4] at 256. Q26's depth gain is +237.0 [+185.0, +289.0]. Ladder 2's
second tier (other openings, 800 games per net per depth) reads Q26 − VA26 at +6.5 [−26.3, +39.4] / +13.4
[−20.8, +47.5] and Q26 − D26 at **−39.4 [−73.6, −5.3]** / −12.6 [−47.5, +22.3]. Both outside readings put Q26 behind
D26 at 100 sims and leave Q26 − VA26 unresolved. Direct play resolves Q26 behind VA26 at 100 sims (−32.7 [−55.0,
−10.6]). The two outside readings disagree with each other in sign at 100 sims (−42.9 on main200, +6.5 on ladder 2's
pairs) and neither is resolved. Direct against ladder 2 differs by 39 Elo at 100 sims (z ≈ 1.9) and 33 at 256
(z ≈ 1.6). The registered word reads the direct matches; no outside reading supports or contradicts it.

### Mechanism (reported only; it locates differences, it does not measure strength)

The forwards are CPU-only and live in bank `analysis_q_mech/`. They use copies of arm D's `mech_d.py` / `shards_d.py`
whose only change is that run Q is allowed. Contrasts are game-clustered paired differences (`contrast_q.py`, arm D's
estimator). Four row sets, never mixed: held15 (arm K's generation-15 held-out rows, foreign to every net here) and
the three arms' own generation-26 held-out rows (the loop's 5 % game split, which no net trained on).

- **Q's stored targets sit between VA's and D's.** Mean entropy of the stored targets, by generation 22–26:

  | arm | entropy (nats) |
  |---|---|
  | VA | 0.199–0.211 |
  | Q | 0.161–0.168 |
  | D | 0.145–0.155 |

  Q − VA is −0.033 to −0.049 (SE ≈ 0.0025) and Q − D is +0.013 to +0.019 (SE ≈ 0.0024), every generation. Top-1
  mass is ordered the same way. Matching D's root scale at the modal row did not make Q's targets as sharp as D's.
  D's trees are also deeper, and the other places `c_scale` enters (registration) do not cancel that.
- **Value head: no difference.** Value NLL, Q26avg − VA26avg and Q26avg − D26avg, is within noise on all four sets
  (|z| ≤ 1.8). Confident-wrong rates differ only on Q's own rows (+0.008 against VA26avg, z +3.7), where Q26avg is
  the net that fits those games' policy best.
- **Mean Q (optimism).** D26avg reads more optimistic than both other nets on every set (Q26avg − D26avg −0.009 to
  −0.015, z −3.0 to −6.1). Q26avg against VA26avg is mixed in sign (−0.008 to +0.010). On this measure Q26's average
  looks like VA26's, not D26's.
- **Policy cross-entropy measures target-distribution match, not strength.** Each average fits its own arm's held-out
  targets best: on Q's rows Q 1.61 < VA 1.71 < D 1.79; on VA's rows VA 1.60 < Q 1.68 < D 1.73; on D's rows D 1.72 <
  Q 1.90 ≈ VA 1.91. On D's targets Q26avg is no closer than VA26avg (−0.014, z −1.2). On held15's foreign targets the
  three differ by under 0.01 (|z| ≤ 0.7).
- **Q26's raw net** reads pessimistic against its average, by 0.031–0.041 in mean Q (z +13.5 and +15.9), the
  raw-to-average gap seen in VA and D before.

**What this does not show.** These are fits on banked rows. They do not say why Q26 lost to VA26 at 100 sims, and none
of them predicts the match results. The one mechanism-level fact the record can use is narrow. The intervention moved
Q's targets 65–75 % of the way from VA's entropy to D's (generation 26 and generation 22). The resulting net's policy is no closer to D's targets
than VA's net is, and its value head is not distinguishable from either.

### Run 1 × run 2: the recipe line

Run 1 read **NOT RESOLVED** and run 2 read **DEPTH NEEDED**. The registered adoption table (`eq_rule.py adopttable`,
reprinted from the bank file above) gives **VA** in that cell: **100 simulations with the collect at `c_scale` 1.0**.
The post-merge reading note changes only the REPRODUCES and BOTH CONTRIBUTE columns, so it does not touch this cell.
Codex's log line, "keep VA at 100 simulations and collect c_scale 1.0", is the same cell.

What the cell rests on:

- the higher `c_scale` at 100 sims did not reproduce D's gain, and it lost to VA at 100 sims;
- depth was not shown to be worth its compute (run 1).

It is not a claim that VA's recipe is optimal, only that neither registered alternative displaced it.

### GPU time (actual)

The registered estimate was ≈ 2.7 h. Stage time, from each stage's `start` to its `end rc=0` line:

| part | stage time |
|---|---|
| Q generations 22–26: collect + train | 36.5 min (7.3 min per generation; VA's was 7.9) |
| Q generations 22–26: loop matches | 34.4 min |
| interim and eight deciding blocks | 50.8 min |
| three reported-only matches | 21.8 min |
| four ladder cells (one gate retry) | 9.6 min |
| **total stage time** | **153 min = 2.55 h** |

Wall time was 1.94 h (18:48:10 → 20:44:28) plus 1.38 h (22:38:05 → 00:01:09). That total includes the 0.27 h gate
wait that played no game; the 1.9 h idle gap between the two invocations is not counted.

### What the two words mean together

- **Arm D's gain at equal games stands, and neither cheaper explanation is supported.** Raising the collect's
  `c_scale` at 100 sims did not reproduce it, and four more VA generations did not overtake D26 either. Nor is D26
  shown ahead of VA30.
- **The baseline recipe stays VA.** 256-sim collects are not adopted: run 1 did not show them faster per GPU-hour.
- **The words name an intervention.** DEPTH NEEDED says the higher root scale at 100 sims is not a substitute for D's
  collect. It does not say which part of D's collect (deeper trees, the target, the games) carries D's gain.

### Limits

- One loop seed per arm. Q26 − D26 compares nets trained at different collect costs.
- All deciding matches are self-play family: same search code, the loop's EVAL book, arenas at 1.0. The outside
  readings (Q's ladder cells and ladder 2) are reported only.
- Run 2's `c_scale` changes search as well as the target (registration). Q matched D's root scale at the modal row
  only.
- The deciding blocks disagree beyond sampling in two cells (run 1 at 256, z +2.1; run 1 at 100, z −1.8). Seed
  2026120602 at 256 has favoured the candidate against VA in three contrasts (D26 − VA26, D26 − VA30, Q26 − VA26).
  The pooled readings are the registered ones.
- Wall-clock stage time stands in for GPU time.
