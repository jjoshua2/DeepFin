# 2026-12-08: RL — after arm D: (1) the equal-compute control D26 − VA28, (2) arm Q: VA's recipe at 100 simulations with `c_scale` 1.4286 (registered; not launched)

Arm D read STRONGER. This record registers the two follow-ups that result calls for. They are two separately gated
runs, run in this order, with one data-affecting change each:

1. **Run 1, the equal-compute control.** Arm D won at equal games, but its loop cost more GPU time. Does D26 still beat
   VA once VA has had the same loop GPU time?
2. **Run 2, arm Q.** Arm D changed two things at the root at once: search depth, and the policy target's Q weight. Arm Q
   separates them, and it is the cheap candidate recipe.

Parents: [arm D](2026-12-08-rl-scratch-gumbel-arm-d-deep-collect.md) (STRONGER; its verdict record follows when its
driver exits) and [the VA extension](2026-12-08-rl-scratch-gumbel-va-extension.md) (STILL IMPROVING).
Bank: `rl-scratch-gumbel-20261206`. Run 1 writes `run_VA` generations 27–28 and `run_x_D_VA` (new match directories);
run 2 writes `run_Q`, `run_x_Q_VA` and `run_x_Q_D` (new).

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
- **Equal games is not equal compute.** Over generations 22–26 D's loop took 100.1 min of stage time against VA's
  76.8 min. Collect + train alone was 65.4 against 39.5 min (table under run 1).
- **D changed two things at the root.** At 256 simulations the root scale `c_scale × (c_visit + max_visit)` goes
  from 77 to 110, so at the same `c_scale` the stored target is more Q-weighted. Arm D's record said its words cannot
  separate deeper search from the sharper target.

## Order, readiness and the one-change rule

The runs go in order. Each needs:

- this record's PR merged;
- arm D's driver finished: rule line, reported-only matches and ladder. The check looks for its last line, "arm D
  finished: rule, reported-only matches and ladder";
- no other bank driver running.

Run 2 additionally needs run 1 finished (its last line, "equal-compute run finished").

**One data-affecting change each:**

- Run 1 changes nothing in VA's recipe; it only runs two more generations.
- Run 2 changes only the collect's `c_scale`.

Neither starts automatically. The coordinator starts each driver by hand.

---

## Run 1 — the equal-compute control

### Hypothesis and control

**Question.** Is D26 still ahead of VA once VA has had the same loop GPU time?

- **Hypothesis (D's collect is worth its cost).** D26 beats VA(26 + k) at 256 sims, and at 100 sims too.
- **Alternative.** D's gain was bought with compute: VA's cheaper generations, given the same GPU time, reach D26.

**Control.** VA continued from VA26 to VA(26 + k), unchanged:

- the launcher `launch_scratch_VA.sh` (sha256 `3c798d1b…`) and pin `5bc99931f`;
- the run directory `run_VA` and its pinned `run_config.json` (no change);
- the VA extension's validity checks, copied exactly.

Only `MAX_GEN` rises.

### Pre-committing k from the timelines

**Definition (the coordinator's):** loop GPU time = collect + train + every loop match, generations 22–26.

- Each stage is timed from its `start` line to its `end rc=0` line in `run_<arm>/timeline.txt`. The ~40 s launcher
  gates between stages are excluded, and both arms have the same number of them.
- VA's cost per added generation is its plain-generation mean over 22–25: collect + train, step match and
  average-vs-raw match. Generations 27 and 28 have no fifth-generation matches; the next is at 31.
- **k is the smallest integer with VA(22–26) + k × plain ≥ D(22–26).**

`eq_rule.py k` computes this:

| generation | VA: collect + train / loop matches / total (min) | D: collect + train / loop matches / total (min) |
|---|---|---|
| 22 | 7.82 / 5.95 / 13.77 | 13.60 / 5.60 / 19.20 |
| 23 | 7.88 / 5.84 / 13.72 | 13.07 / 5.60 / 18.67 |
| 24 | 7.93 / 5.99 / 13.92 | 12.87 / 5.67 / 18.53 |
| 25 | 8.03 / 5.60 / 13.63 | 13.37 / 5.10 / 18.47 |
| 26 (with the 256-sim and generation-1 matches) | 7.87 / 13.88 / 21.75 | 12.52 / 12.72 / 25.23 |
| **22–26** | 39.53 / 37.26 / **76.78** | 65.42 / 34.68 / **100.10** |

- VA's plain generation: **13.76 min** (13.63–13.92).
- D − VA = 23.32 min = 1.69 plain generations.
- **k = 2:** VA through 28 = 104.3 min ≥ D's 100.1. With k = 1, VA through 27 is 90.5 min.

**What k = 2 does not cover.** The definition includes the matches, which both arms play at the same cost. On collect
+ train alone (the training compute) D spent 65.4 min against VA's 39.5:

- that is 3.27 VA collect + trains (7.9 min each), so **k would be 4**;
- k = 3 falls 3 % short (63.3 min).

So k = 2 is the registered equal loop time. It is **not** equal training compute; VA(26 + 4) would be. This is stated,
not run.

The driver recomputes k from the timelines at its start and refuses (exit 9) unless it is still 2. D's and VA's 22–26
stage lines are final.

### The deciding yardstick (ONE fixed final sample)

**D26 (average) − VA28 (average), at 100 and 256 sims.** Two 400-game blocks per depth, seeds 2026120602 (block 1)
and 2026120603 (block 2). Only the **pooled 800-game reading per depth** is read; block 1 alone is descriptive.

```bash
ARM=VA MAX_GEN=27 launch_scratch_VA.sh loop; ARM=VA MAX_GEN=28 launch_scratch_VA.sh loop   # validity after each
env -u ARM XA=D XB=VA XGEN=26 XGEN_B=28 XCS=1.0 launch_scratch_VA.sh xmatch                              # 100, block 1
env -u ARM XA=D XB=VA XGEN=26 XGEN_B=28 XSEED=2026120603 XCS=1.0 launch_scratch_VA.sh xmatch             # 100, block 2
env -u ARM XA=D XB=VA XGEN=26 XGEN_B=28 XSIMS=256 XCS=1.0 launch_scratch_VA.sh xmatch                    # 256, block 1
env -u ARM XA=D XB=VA XGEN=26 XGEN_B=28 XSIMS=256 XSEED=2026120603 XCS=1.0 launch_scratch_VA.sh xmatch   # 256, block 2
blocks_rule.py pool <block1> <block2> --cand <D26 avg sha> --ref <VA28 avg sha> --sims {100,256}
eq_rule.py e <pooled 100> <pooled 256>
```

Every block record must show `search_candidate.gumbel.c_scale` = `search_reference.gumbel.c_scale` = 1.0, or the
driver stops INVALID.

### The rule (`eq_rule.py e`), first clause that holds

1. **BEHIND**: UB95 < 0 at 256.
2. **AHEAD AT EQUAL COMPUTE**: LB95 > 0 at 256 **and** LB95 > 0 at 100.
3. **AHEAD AT DEPTH ONLY**: LB95 > 0 at 256 (not at 100; the 100-sim reading may be resolved below 0).
4. **NOT RESOLVED** otherwise.

| case | D26 − VA28 at 256 [LB95, UB95] | at 100 [LB95, UB95] | word |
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

- **AHEAD AT EQUAL COMPUTE**: D's collect improved faster per loop GPU-hour at both depths. Adopt 256-sim collects as
  the baseline, unless run 2 reads SHARPNESS EXPLAINS IT (then the cheaper recipe gets the same gain).
- **AHEAD AT DEPTH ONLY**: per GPU-hour D is ahead only at 256. It is not a strength claim (the owner's both-depths
  rule). Adopt D's collect only if 256-sim play is the target; otherwise run 2 decides.
- **BEHIND**: at equal loop time VA's cheaper generations reach further at 256. D's equal-games gain was bought with
  compute. Keep VA's collect.
- **NOT RESOLVED**: equal compute does not separate them. D's equal-games STRONGER stands, but it is not shown to be
  faster per GPU-hour. The baseline stays the cheaper recipe unless run 2 says depth.

### Reported only (pre-stated; none of these changes the word)

- VA's steps 27 and 28 and average − raw at 100 sims (the loop's matches);
- the realised loop GPU time of both arms (VA 22–28, D 22–26, by the same stage arithmetic).

### Cost

- Two VA generations: 2 × 13.8 min ≈ 0.46 h.
- Four deciding blocks: 2 × ≈ 3 min at 100 sims + 2 × ≈ 6.6 min at 256 ≈ 0.32 h.
- About 40 s of gate per stage.
- **≈ 0.85 h** in total.

---

## Run 2 — arm Q: VA's recipe at 100 simulations with the root scale matched to D's

### Why this arm instead of the registered "256 sims at `c_scale` 0.70"

Arm D's record named the separating arm as 256 simulations at `c_scale` 0.70. That restores the root scale to
0.70 × 110 = 77 at 256 sims. This record registers **the mirror image** instead: **100 simulations with `c_scale`
raised so the root scale matches D's 110.**

- **Cost.** It runs at VA's speed: collect + train ≈ 7.9 min a generation instead of D's 12.5–13.6. The whole run
  is ≈ 2.2 GPU-h (cost table below), against arm D's registered ≈ 3.4–3.9.
- **It tests the candidate recipe directly.** If target sharpness explains D's gain, arm Q *is* the cheap recipe one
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
- **The check, from each arena's own record.** The driver checks that every loop match and every interim and deciding
  block records `search_candidate.gumbel.c_scale` = `search_reference.gumbel.c_scale` = 1.0. A mutant match recorded at
  1.4286 is refused (dry runs).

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

- **Sharpness.** D's gain came from the more Q-weighted target. Then Q26 gains over VA26 at 256, and D26 is not
  resolved above Q26.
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
one core). It requires all of:

- (i) ≥ 98 % of rows within L1 0.01 of the 1.4286 rebuild;
- (ii) ≥ 10 % of rows informative, i.e. the two rebuilds differ by L1 > 0.02;
- (iii) ≥ 95 % of the informative rows closer to the 1.4286 rebuild;
- (iv) generation 22 only: the stored targets' mean entropy ≤ 0.19 nats.

Calibration on banked collects, all at `c_scale` 1.0:

| collect | checked as | (i) match | (ii) informative | (iii) closer | entropy | result |
|---|---|---|---|---|---|---|
| VA22 | 1.0 vs 1.4286 | 0.9969 | 0.3201 | 0.9999 | 0.2118 | ok |
| VA22 | **1.4286 vs 1.0 (mutant)** | 0.6358 | 0.3201 | 0.0001 | 0.2118 (> 0.19) | **REFUSED** (i), (iii), (iv) |
| D22 | **1.4286 vs 1.0 (mutant)** | 0.7519 | 0.2152 | 0.0002 | 0.1499 | **REFUSED** (i), (iii) |

On VA26 (3,000 rows) the 1.0 rebuild matched 99.93 % of rows, median L1 0.00006.

**Pre-stated direction for (iv): sharper.**

- Q22's collect is played by VA21's average, exactly as VA22's was. Only `c_scale` differs, so generation 22 is the one
  clean population comparison.
- VA22's stored targets read 0.2118 nats. The same rows rebuilt at 1.4286 read 0.1620 (top-1 mass 0.919 → 0.937).
- The rebuild keeps VA's trees, so Q's real value will differ. The threshold 0.19 sits between the two.

Later generations are played by different nets, so their entropies are reported, not gated.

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

1. **BOTH CONTRIBUTE**: Q − VA LB95 > 0 at 256 **and** Q − D UB95 < 0 at 256. Q gained over VA, and D gained over Q.
2. **SHARPNESS EXPLAINS IT**: Q − VA LB95 > 0 at 256, and D − Q is not resolved or negative (Q − D UB95 ≥ 0).
3. **DEPTH EXPLAINS IT**: Q − VA shows NO GAIN at 256 by the +40 bound (UB95 < +40; this includes a resolved loss),
   **and** D is ahead of Q (Q − D UB95 < 0 at 256).
4. **NOT RESOLVED** otherwise.

Printed with the word, never changing it:

- **"strength claim Q26 over VA26: yes"** only if Q − VA LB95 > 0 at **both** depths (the owner's rule);
- a note when Q − VA UB95 < 0 at 256: the sharper target cost strength at 256.

The 100-sim readings are reported; the words are read at 256, as in arm D.

| case | Q26 − VA26 at 256 [LB95, UB95] | Q26 − D26 at 256 [LB95, UB95] | word |
|---|---|---|---|
| 1 | [+10, +60] | [-60, -10] | BOTH CONTRIBUTE |
| 2 | [+10, +60] | [-25, +25] | SHARPNESS EXPLAINS IT |
| 3 | [+10, +60] | [+5, +55] | SHARPNESS EXPLAINS IT |
| 4 | [+5, +35] | [-60, -10] | BOTH CONTRIBUTE |
| 5 | [-25, +25] | [-60, -10] | DEPTH EXPLAINS IT |
| 6 | [-60, -10] | [-90, -40] | DEPTH EXPLAINS IT |
| 7 | [-25, +25] | [-25, +25] | NOT RESOLVED |
| 8 | [-10, +45] | [-60, -10] | NOT RESOLVED |
| 9 | [+0, +50] | [-60, -10] | NOT RESOLVED |
| 10 | [-60, -10] | [-25, +25] | NOT RESOLVED |

(`eq_rule.py qtable`.)

- **Case 4**: a resolved Q − VA gain under +40 with D ahead of Q reads BOTH CONTRIBUTE, because BOTH is checked before
  DEPTH.
- **Cases 8–9**: Q − VA is neither resolved above 0 nor bounded below +40, so the depth word does not fire.
- **Case 10**: Q is worse than VA and not separated from D. It reads NOT RESOLVED with the "cost strength" note.
- **Case 3**: Q ahead of D at 256 still reads SHARPNESS: the sharper target alone did at least as well as depth.

**What each word means for the baseline recipe:**

- **SHARPNESS EXPLAINS IT**: adopt `c_scale` ≈ 1.43 at 100 sims, the cheap recipe. It is a strength claim over VA only
  if the both-depths line says yes.
- **DEPTH EXPLAINS IT**: the gain needs 256-sim search. Adopt 256 sims **pending run 1**: if run 1 read BEHIND, depth is
  not worth its compute.
- **BOTH CONTRIBUTE**: 256 sims, and consider a `c_scale` arm on top (256 sims at a higher scale).
- **NOT RESOLVED**: no attribution. The baseline is decided by run 1 alone.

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
- arm Q's loop GPU time.

Not included: per-generation average − raw at 256, raw − raw matches, and the outside ladder. They can be registered
separately if the word calls for them.

### Cost

| part | ≈ GPU time |
|---|---|
| loop, generations 22–26 (VA's realised pace, 76.8 min) | 1.3 h |
| interim (Q24 − VA24, 256 sims) | 0.11 h |
| deciding: 8 blocks (4 × ≈ 3 min at 100, 4 × ≈ 6.6 min at 256) | 0.64 h |
| gates | ≈ 0.15 h |
| **total** | **≈ 2.2 h** |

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
  - `prepare_run_Q.sh` and `q_rows.py` are the registered files;
  - **run 1 has finished**.
- Each driver verifies its check's sha256 at start (exit 9 otherwise).
- Each driver **refuses its dry-run overrides on the registered bank** (exit 9, before writing anything):
  - run 1: `E_PY`, `E_L`, `E_READY`;
  - run 2: `Q_PY`, `Q_L`, `Q_LVA`, `Q_READY`, `Q_PREPARE`.
- The drivers are not verified at run time (a file cannot carry its own hash); their sha256 are in the table below.

**Recovery.**

- **Run 1** writes only `run_VA` generations 27–28 (new stages; 0–26 are sealed and only read) and new match
  directories `run_x_D_VA/arenas/g0026_D_vs_VAg28_*`. Rollback = delete those (owner).
- **Run 2** writes only the new `run_Q`, `run_x_Q_VA` and `run_x_Q_D`.
- Neither touches a live yaml, production run or shared input.
- To stop:
  - `touch <bank>/STOP_ALL` stops either driver between stages;
  - `run_VA/loop/STOP` or `run_Q/loop/STOP` drains a running collect.
- To resume, rerun the driver: sealed stages and finished matches are skipped.
- Exit codes: 0 done or STOP_ALL; 1 a stage failed; 3 not ready; 9 refused; 11 killed (run 2); 12 INVALID.

**Banked** (rule 4: frozen observations):

- every sealed generation's manifests, shards (per-row targets, root visits, Q and priors), `games.jsonl` and
  `starts.txt`;
- every match's `results.jsonl` with its pentanomial and recorded search, plus `games.jsonl` / PGN keyed by seed and
  pair.

## Apparatus (bank `rl-scratch-gumbel-20261206`, created 2026-12-08; none launched)

| file | sha256 | role |
|---|---|---|
| `run_E.sh` | `c8bb26c97364726bccf091c1a486fd10b97ba0446aad8af4cd593639d00181cf` | run 1 driver (pins `check_E_ready.sh`) |
| `check_E_ready.sh` | `a87598733f0c3ad9344c43981cfbe0c9b34e319e580d4904fb209aeb5158fb02` | run 1 readiness (`REC_PR=1874`) |
| `launch_scratch_Q.sh` | `f3cc698b0a7831a09244a64e9dfb060609a03e94fd3f15abed8314b73ef04976` | arm Q's loop (copy of VA's, diff above) |
| `prepare_run_Q.sh` | `4d923944a19fdaf438e68207d852ed026bc490fd6819e1f8b46bbd032ac55019` | builds `run_Q` from run_VA 0–21, sha-checked |
| `run_Q.sh` | `c234aeb7ad436fed2acb1beb20f8c588b795367a4d71424101a6120248ace8cd` | run 2 driver (pins `check_Q_ready.sh`) |
| `check_Q_ready.sh` | `683b2100daacd706833597d50f95a617675278f9092a8483160a97f47ba7be29` | run 2 readiness (`REC_PR=1874`) |
| `eq_rule.py` | `b33f3077149c30e1e350d778194bc5df7eca2467e081a49cc2d8359ee2131a6e` | both rules, the kill rule, the tables, k and GPU time |
| `q_rows.py` | `5f6d8f6345e29622dd904cc044d73d8b73ae05a9dc271d3264aa0eeb64081874` | the stored-target check |
| `launch_scratch_VA.sh`, `blocks_rule.py` | `3c798d1b…`, `52f2ba61…` | unchanged, called / imported |

The diff sha (`diff launch_scratch_VA.sh launch_scratch_Q.sh | sha256sum`) is `5442acaa4da2fb0a10129491329b88eebfaf30dc912676d75d64759a9e46de78`.

### Dry runs (CPU only; stub banks, stub launchers, the real drivers, rules and row check)

**Run 1 driver** (`run_E.sh` against a stub bank holding the real timelines):

| scenario | exit | result |
|---|---|---|
| null blocks | 0 | k line (k = 2), generations 27–28 valid, four blocks, NOT RESOLVED, steps and GPU time logged |
| positive at both depths | 0 | AHEAD AT EQUAL COMPUTE |
| 256 positive, 100 null | 0 | AHEAD AT DEPTH ONLY |
| 256 positive, 100 negative | 0 | AHEAD AT DEPTH ONLY |
| 256 negative | 0 | BEHIND |
| a block recorded at `c_scale` 1.4286 (mutant) | 12 | INVALID |
| a driver registering K = 3 (mutant) | 9 | refused: the timelines give 2 |
| not ready | 3 | refused before anything |

**Run 2 driver** (`run_Q.sh`; the stub loop writes shards whose rows carry root stats and targets built from them):

| scenario | exit | result |
|---|---|---|
| null blocks | 0 | five generations valid (`q_rows` ok; generation-22 entropy 0.177 ≤ 0.19), interim and kill rule CONTINUE, eight blocks, NOT RESOLVED |
| Q − VA positive at 256 | 0 | SHARPNESS EXPLAINS IT |
| Q − D negative at 256 | 0 | DEPTH EXPLAINS IT |
| both | 0 | BOTH CONTRIBUTE |
| Q − VA positive at both depths | 0 | SHARPNESS EXPLAINS IT; strength claim yes |
| Q − VA negative at 256 | 0 | NOT RESOLVED, with the "cost strength" note |
| generation 23 collected at `c_scale` 1.0 (mutant) | 12 | INVALID: settings, settings-diff, SearchConfig, stored targets |
| generation 25 flags 1.4286, targets built at 1.0 (mutant) | 12 | INVALID on the stored-target check alone |
| generation 22's loop matches at `c_scale` 1.4286 (mutant) | 12 | INVALID on the arena check |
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
| run 2: BOTH CONTRIBUTE removed | 2 (rows 1, 4 → SHARPNESS) |
| run 2: DEPTH without the +40 bound | 2 (rows 8, 9 → DEPTH) |
| run 2: only the Q − VA reading (BOTH and DEPTH clauses removed) | 4 (rows 1, 4 → SHARPNESS; 5, 6 → NOT RESOLVED) |

**Override refusals.** These used copies whose registered-bank constant points at a scratch directory:

- each of run 1's three and run 2's five overrides: exit 9, nothing written;
- a missing or unregistered check file: exit 9;
- **mutant**: `run_E.sh` with the refusal removed proceeds and writes `arms.log` and `launch_E.out` into the "registered
  bank".

**Readiness checks.**

On a stub bank (the PR faked merged), both checks read READY. Each of these was caught:

- PR unmerged;
- the arm D "finished" line missing;
- run 1's line missing (run 2's check only; run 1's check correctly ignores it);
- `eq_rule.py` changed by one byte;
- `launch_scratch_Q.sh` changed by one character (run 2's check flags it twice: its sha, and the diff sha);
- another stage's live `launcher.pid`;
- a placeholder PR number;
- `STOP_ALL`.

Installed in the bank and run read-only against it on 2026-12-08, both checks are NOT READY for exactly the expected
reasons:

- arm D's driver is live (its pid file and its bank script);
- arm D has not finished;
- PR 1874 is unmerged;
- for run 2, also: run 1 has not finished.

Every registered sha256 and the launcher diff passed. With `E_FAKE_MERGED=true` set on the real bank, the check
reports the override as NOT READY and still asks GitHub.

## Confounds

- **Run 1:**
  - **Equal loop time is not equal training compute.** k = 2 counts the matches. On collect + train alone it would be
    4. VA28 has had 2 more generations of training, which is the point of the run, but not D's training compute.
  - It is one VA continuation on one seed.
- **Run 2:**
  - **`c_scale` changes search, not only the target.** It enters the root halving every round, the played move,
    interior selection at every node, and the fast plies (above). Q matches D's root target scale at the modal row
    only.
  - **One seed per arm.** D's own 256-sim blocks differed by z 2.5, so a single Q26 − D26 reading carries that
    opening-sample spread too.
  - **Q26 − D26 compares nets trained on different collect depths at a different cost.** Run 1 prices that.
- **Both runs:** all matches are self-play family (same search code, the loop's EVAL book, `c_scale` 1.0 arenas). No
  outside reference is played.
