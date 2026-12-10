# 2026-12-08: RL — arm D: arm VA forked at generation 21 with full-search moves at 256 simulations (registered; launched 2026-12-08 13:21:23, finished 16:51:36; **READ 2026-12-08: STRONGER** — D26 − VA26 (averages) pooled 800 games +30.0 [+5.6, +54.8] at 100 sims, +44.5 [+22.1, +67.4] at 256; the 256-sim blocks disagree, the gain is in the average, equal games not equal compute)

The scratch loop trains on 100-simulation full searches. Over V's recent generations the gain shows mostly at that
depth. Arm D asks whether training on **256-simulation full searches** moves the gain to 256 simulations. One thing
changes in the collect: the full-search simulation count, 100 → 256. Everything else is arm VA's recipe and pin, with
one forced exception, stated below.

Parents: [the VA extension](2026-12-08-rl-scratch-gumbel-va-extension.md) (the control; running when this is written)
and [the outside anchor](2026-12-08-rl-scratch-gumbel-outside-anchor-sf.md) (the depth evidence).
Bank: `rl-scratch-gumbel-20261206` (run directories `run_D`, `run_x_D_VA`, `run_D_reported`, `run_D_anchor`).

## What is known when this is written

**The depth composition of gains is not one-directional in this loop.** The ladder report's depth gap is
gain at 100 sims minus gain at 256, same pair, same Stockfish rung. Of its 14 depth-gap statistics, six exclude zero:
three each way.

| pair (rung) | gap (100-sim gain − 256-sim gain) | larger at |
|---|---|---|
| V21 − V16 (e1600) | +146.1 [+78.7, +213.5] (paired) | 100 |
| K19 − K14 (e1320) | +133.1 [+24.8, +241.5] (paired) | 100 |
| VA21 − V16 (e1600) | +189.8 [+101.8, +277.8] (independent) | 100 |
| S19 − S16 (e1600) | −122.7 [−213.8, −31.5] (paired) | 256 |
| K14 − K11 (e1320) | −114.8 [−213.1, −16.6] (paired) | 256 |
| V16 − K11 (e1600) | −217.8 [−313.1, −122.4] (independent) | 256 |

So "later generations gain at 100 sims but not at 256" is **not** a general property of this loop. It holds for
V16 → V21, directly and through the ladder:

- direct V21 − V16, pooled 800 games: +157.7 [+132.1, +184.9] at 100 sims, +29.2 [+7.0, +51.6] at 256;
- via e1600: +131.7 [+82.7, +180.7] at 100, −14.3 [−63.3, +34.6] at 256.

It also holds for the VA21 − V16 comparison.

Other readings this design rests on:

- **Arm V's value settings gave a 256-sim gain under the same 100-sim training.** V16 − K16 was +50.7 at 100 sims and
  +227.6 at 256 ([arm V](2026-12-07-rl-scratch-gumbel-value-head-arm-v.md)). The training depth was unchanged, so in
  that case something other than training depth set where the gain showed.
- **VA21 − V21**, pooled 800 games: +109.5 [+85.2, +134.8] at 100 sims and +112.8 [+89.4, +137.2] at 256.
- **VA21's average against its own raw net**: +140.0 at 100 sims, but only +4.3 [−28.3, +37.1] at 256 (one block).
  VA21 raw − V21 raw: −90.6 at 100, +80.4 at 256.
- **Against Stockfish e1600** (the ladder's frozen setting B), VA21 is the strongest banked net at both depths:
  +15.6 [−31.6, +63.5] at 100 sims and +205.0 [+155.0, +264.2] at 256 (200 games each).
  Each net's own depth gain vs e1600 (Elo at 256 minus Elo at 100):

  | net | depth gain |
  |---|---|
  | V16 | +379.2 |
  | V21 | +233.1 |
  | S16 | +122.2 |
  | S19 | +244.8 |
  | VA21 | +189.4 [+122.4, +256.4] |

## Hypothesis, and the alternative

**Hypothesis.** The loop's policy targets and games come from 100-simulation full searches. V's (and VA's) recent
generations show their gain mostly at that training depth. If the net is being optimised for the depth it is trained
at, then generations trained on 256-simulation full searches gain at 256 simulations, possibly at some cost at 100.

**Alternative, stated before any data.** The depth composition is driven by something else. The value settings'
256-sim gain came with the same 100-sim training, and three of the six resolved gaps go the other way. If so, D26
does not beat VA26 at 256 sims.

**What the arm changes besides depth: the target's Q weight.** At 256 simulations the root value scale
`c_scale × (c_visit + max_visit)` goes from 77 to 110, because the top candidate's visits go from 27 to 60 (table
below). So at the same `c_scale` the stored policy target is **1.43× more Q-weighted**. The target uses that scale:
`gumbel_target_q_rescale` is true and VA21's banked search dataclass has no visit cap.

Arm D is the Gumbel paper's formula at 256 simulations with `c_scale` unchanged. **Its words do not separate "deeper
search" from "a more Q-weighted target".** A STRONGER or DEEPER-ONLY reading supports "256-simulation full searches
under this recipe gain at 256". It does not say which of the two did it.

**Design decision (coordinator, 2026-12-08): keep `c_scale` 1.0.** Reasons:

- the paper's formula scales with visits by design;
- the owner's direction is the plain paper loop first, and bundled changes over attribution;
- in this loop more Q weight has helped before (`c_scale` 1.0 against 0.1).

The separating arm is 256 simulations at `c_scale` 0.70, which restores the scale to 0.70 × 110 = 77. It is named
here as the follow-up, to run **only if D reads STRONGER or DEEPER-ONLY**. It is **not registered** here.

D26 is arm D's generation-26 average and VA26 is the control's. Expected readings:

- the alternative predicts NO GAIN or NOT RESOLVED;
- the hypothesis predicts STRONGER or DEEPER-ONLY;
- a gain at 256 bought with a resolved 100-sim loss reads DEPTH TRADE;
- a resolved loss at either depth with no resolved gain at 256 reads WORSE.

## Design

**Fork at VA21** (sealed; its average `model_avg.pt` sha256 `d1733d10…` plays). `prepare_run_D.sh` copies run_VA's
sealed generations 0–21 into `run_D`. It checks every copied output against its sealed sha256 (a read-only check
against run_VA passed on 2026-12-08: 145 sealed outputs of 43 stages, 34 arenas OK).

**Generations 22–26**, one `launch_scratch_D.sh` call each. Every generation:

- 3,840 games;
- the raw net trains on (presentations 2, window = generations g−1 and g, exact-once schedule);
- the uniform tail average over every update of the phase plays (the next collect and every match);
- V's value settings (value-head rate × 0.25, w_wdl 0.25);
- arm VA's pin `5bc99931f`.

**The one variable**: the collect's `--sims` (the full-search simulation count under the playout cap) 100 → 256.
`--fast-sims 16` and `--full-prob 0.25` stay. Every arena keeps VA's settings (the loop's step and average-vs-raw
matches at 100 sims, the fifth-generation match at 256).

### The launcher

`launch_scratch_VA.sh` is sha-pinned, and the VA extension's driver reads it. `launch_scratch_D.sh` is a copy (sha256
`5478c5e1…`). Its diff against VA's launcher has sha256 `01b194f1…`; the readiness check refuses any other diff. The
only settings line is `SIMS=256; COLLECT_PROCS=4` in the new `D)` case. The rest is the case's copy of VA's settings,
the run_D preparation refusal, a settings refusal, and the existing VA-only branches extended to D:

```diff
22a23,33
> # ARM D COPY (record: docs/experiments/2026-12-08-rl-scratch-gumbel-arm-d-deep-collect.md). A copy of
> # launch_scratch_VA.sh above (sha256 3c798d1b000fbc6e5367ff61cdbf799e2c4e40053c7b05d4301a5ce2652f5fad) made 2026-12-08
> # because the VA extension's driver reads that file. Further edits, all marked "arm D":
> #   - ARM=D: arm VA's settings, pin and averaging exactly, except the collect's full-search simulations SIMS 100 -> 256
> #     (the variable) and COLLECT_PROCS 6 -> 4 (forced: the pin's collect refuses 6 processes x 128 games at 256 sims
> #     by its own GPU-memory charge, 38.2 GiB needed vs 26.4 usable; 4 x 128 = 25.5 GiB fits); the loop refuses until
> #     prepare_run_D.sh has built run_D from run_VA (generations 0-21);
> #   - the value-settings / averaging refusal and the per-generation average-vs-raw match also apply to ARM=D.
> #   The playout cap's fast moves (FAST_SIMS 16), FULL_PROB 0.25, TOPK, C_VISIT, C_SCALE, every arena (EVAL_SIMS 100,
> #   SEC_SIMS 256) and every training setting are VA's.
> #
157a169,178
>   # arm D (record 2026-12-08-rl-scratch-gumbel-arm-d-deep-collect): arm VA forked at generation 21 (run_D built by
>   # prepare_run_D.sh). From generation 22 on: arm VA's exact settings, pin and averaging EXCEPT the collect's
>   # full-search simulations 100 -> 256 (the variable; the playout cap's fast moves stay at FAST_SIMS 16, FULL_PROB stays
>   # 0.25) and collect processes 6 -> 4 (a consequence: the collect's own GPU-memory check refuses 6 x 128 at 256 sims).
>   # ALLOW_CHANGE adopts both into run_D's copy of VA's run_config.json (one recorded change: sims, collect_procs).
>   D)  C_SCALE=1.0; FULL_PROB=0.25; GAMES=3840; SNAPSHOT_UPDATES=125; ALLOW_CHANGE=1; VHEAD_MULT=0.25; W_WDL=0.25
>       WAVG_FLAGS="--weight-average tail --weight-average-tail-start 0"
>       SIMS=256; COLLECT_PROCS=4
>       PIN=5bc99931fbc702118717370b4ff37294cd7db05e   # = arm VA's pin
>       PINW=$HOME/projects/chess-worktrees/rl-scratch-gumbel-pin-7617972af-wavg2;;
159c180
<   *) echo "ARM must be P, M, K, S or VA"; exit 2;; esac
---
>   *) echo "ARM must be P, M, K, S, VA or D"; exit 2;; esac
271c292
< case "$STAGE" in pilot|loop|h2h|xmatch) ;; *) echo "usage: $0 pilot | ARM=P|M|K|S|VA loop | h2h | XA= XB= XGEN= [XGEN_B=] [XSIMS=] [XSEED=] xmatch"; exit 2;; esac
---
> case "$STAGE" in pilot|loop|h2h|xmatch) ;; *) echo "usage: $0 pilot | ARM=P|M|K|S|VA|D loop | h2h | XA= XB= XGEN= [XGEN_B=] [XSIMS=] [XSEED=] xmatch"; exit 2;; esac
285c306,315
< if [ "$ARM" = VA ] && [ "$STAGE" = loop ] && { [ -z "$WAVG_FLAGS" ] || [ "$VHEAD_MULT" != 0.25 ] || [ "$W_WDL" != 0.25 ]; }; then
---
> # arm D: the same refusal for a run_D that prepare_run_D.sh did not build (run_VA's generations 0-21)
> if [ "$ARM" = D ] && [ "$STAGE" = loop ] && { [ ! -f "$RUN/prepared_from_VA.json" ] || [ ! -f "$LOOP/gen_0021/train/manifest.json" ]; }; then
>   echo "$(date -Is) REFUSED: $RUN was not built by prepare_run_D.sh (prepared_from_VA.json, gen 21 train)"
>   exit 9
> fi
> if [ "$ARM" = D ] && [ "$STAGE" = loop ] && { [ "$SIMS" != 256 ] || [ "$FAST_SIMS" != 16 ] || [ "$FULL_PROB" != 0.25 ] || [ "$COLLECT_PROCS" != 4 ]; }; then
>   echo "$(date -Is) REFUSED: arm D needs SIMS 256, FAST_SIMS 16, FULL_PROB 0.25, COLLECT_PROCS 4"
>   exit 9
> fi
> if { [ "$ARM" = VA ] || [ "$ARM" = D ]; } && [ "$STAGE" = loop ] && { [ -z "$WAVG_FLAGS" ] || [ "$VHEAD_MULT" != 0.25 ] || [ "$W_WDL" != 0.25 ]; }; then
414,415c444,445
<   # arm VA: the same reading for ARM=VA
<   if { [ "$ARM" = S ] || [ "$ARM" = VA ]; } && [ "$(model_of "$g")" != "$(printf '%s/gen_%04d/train/model.pt' "$LOOP" "$g")" ]; then
---
>   # arm VA: the same reading for ARM=VA; arm D: and for ARM=D
>   if { [ "$ARM" = S ] || [ "$ARM" = VA ] || [ "$ARM" = D ]; } && [ "$(model_of "$g")" != "$(printf '%s/gen_%04d/train/model.pt' "$LOOP" "$g")" ]; then
```

I sourced the settings section with `ARM=D` and with `ARM=VA` on CPU:

- `ARM=D` resolves `run_D`, `--sims 256 --full-prob 0.25 --fast-sims 16`, 4 × 128, pin `5bc99931f`;
- `ARM=VA` resolves `--sims 100`, 6 × 128;
- the TRAIN string is byte-identical between the two.

### Forced second change: collect processes 6 → 4 (a consequence, not a second variable)

The pin's collect charges GPU memory per process before playing anything (`check_vram`, called first in
`collect_generation`). The charge scales with `--sims`.

I evaluated that charge on CPU at the pin, using the pin's own `vram_settings_detail`. Usable memory was taken as
VA21's realised value: min(free 27.96 GiB, 0.83 × 31.84 GiB) = 26.43 GiB.

| collect shape | charge (GiB, ×1.10 safety included) | outcome |
|---|---|---|
| VA as running: 100 sims, 6 × 128 | 21.22 | fits |
| 256 sims, 6 × 128 | 38.23 | refused (the error names `--collect-procs 4`) |
| 256 sims, 5 × 128 | 31.85 | refused |
| 256 sims, 4 × 128 | 25.48 | fits |

At 6 processes no `--concurrency` fits: 256 sims alone exceed the per-process budget. So the only shape that keeps 128
games per process is 4 × 128, and `launch_scratch_D.sh` sets `COLLECT_PROCS=4`.

The charge is the pin's model, not a measurement at 256 sims. Its sims term was fitted on unchunked 16–64-sim peaks,
and the leaf buffer and the 512-row forward do not depend on sims, so the real peak at 256 is probably well under the
charge. D's manifests will mark it `extrapolated`. The pin has no override, so the change is forced.

What the forced change touches:

- **Per-process RNG streams.** The process seed includes "of K", and so do the per-game streams (process seed, dole
  index).
- **Each process's opening slice** (`openings[p::K]`) and **the shard partition**.
- **Games per process**: 960 instead of 640, so 512 concurrent games instead of 768.

What it does not touch:

- **the generation's opening list.** It is drawn for the whole generation before it is split across processes, and
  the validity check requires D's `starts.txt` to equal VA's for every generation;
- the game count;
- the per-process shape (128 games, a 4,096-row leaf buffer, 512-row forwards);
- the hold-out split (by game id) and the stored-row mix.

No known mechanism makes K matter to the distribution of games, but this design cannot separate it from the variable.
It is a Confound, below.

**The margin.** Usable memory was capped at 0.83 × total = 26.43 GiB in every VA collect 17–25. Free memory at
those collects was 27.96–28.15 GiB (minimum 27.956 GiB, generations 20 and 21). The charge is 25.48 GiB, so a refusal
needs free memory below 25.48 GiB: about **2.5 GiB more held** than at any of those collects, not the 0.95 GiB the
two usable numbers suggest.

If that happens, the collect refuses before playing anything and the driver stops (rc ≠ 0). That is not a result.
Rerun when the GPU is free.

Lowering concurrency for margin was not chosen. 4 × 96 would charge 23.76 GiB, but it adds a third pinned setting
that changes each process's batch composition.

`check_run_config` on a scratch copy of run_VA's `run_config.json` (CPU, at the pin) records exactly one new change,
`{collect_procs: 6 → 4, sims: 100 → 256}`, under `--allow-config-change`, and refuses it without the flag.

## How `--sims` reaches the C search, and what proves it took effect

All references are to pin `5bc99931f`.

The pin was a local commit when this record was registered. It is now published as the branch
`exp/scratch-gumbel-pin-5bc99931f`, whose head is `5bc99931f` (main at the #1827 merge commit `7617972af` plus the
code of merged PRs #1842 and #1849), so the exact code can be checked out.

1. **Flag to settings.** `scripts/simple_rl_loop.py` `--sims` (default 64) becomes `CollectSettings.sims`.
2. **Settings to the search config.** `simple_rl/collect.py` `build_configs` builds
   `SearchConfig(simulations=int(settings.sims), fast_simulations=int(settings.fast_sims) if full_prob < 1 else
   int(settings.sims), playout_cap_fraction=float(settings.full_prob), ...)` and hands it to `play_batch`.
3. **Per-ply budget.** In `selfplay/network_turn.py`, each ply's budget is `full_sims if is_full else fast_sims`.
   These per-game budgets are passed to the C Gumbel runner, where `_mcts_tree.c` `budget_remaining[board]` drives
   the sequential halving.

**Producer-side records** are written from the Python value, so they cannot show that the C search spent it. They are
checked anyway:

- the collect manifest's `config.settings.sims`;
- `config.dataclasses.search.simulations`;
- `stats.rows_by_search_budget`. Each row's `search_budget` is the budget the ply was given (`_attach_root_stats`).

**Consumer-side observation (the proof).** Every stored row carries `root_child_visits`. That is the visit count of
each root child as read back from the C tree (`gumbel_c.py`, `_qtree.get_children_q(rid, …)` into
`RootSearchStats.visits`, then `finalize.py`). Summed per row it is the number of simulations the C search actually
put under the root.

Baseline, VA21's collect (all 12 shards):

- 83,284 of 85,233 rows carry visits;
- **99.67 % of them sum to exactly 100**, median 100, max 100, min 18 (a root that stopped early).

Arm D's validity check reads every shard of every generation. It requires all of:

- median = max = 256;
- at least 95 % of rows exactly 256;
- at least 90 % of rows carrying visits.

A generation whose flag says 256 but whose C search ran 100 is refused. This is a dry-run mutant, below.

**When the check runs.** The launcher runs collect and train in one call, so the check runs **after** that
generation's train and loop matches. It is not a pre-training gate. An invalid collect is trained on once and costs
about one generation before exit 12. Nothing is decided on it, and no later generation starts.

Moving the check before training would need the driver to call the collect stage itself, outside the registered
launcher, so it stays where it is.

**How a threshold miss is read, stated now.** Median = max = 256 with a share under 95 % (or under 90 % of rows
carrying visits) is a validity **refusal to inspect**, not a result. By itself it is not evidence that the setting
was ignored.

What would be inspected:

- the legal-move counts of the sub-budget rows. On VA21, VA24 and K11 every row below budget (0.27–0.33 %) is a root
  with 3–12 legal moves;
- the rows without visits. Those are the exact root shortcuts: solved, tablebase, single move (about 2.3 %).

Deeper search may solve more roots, so both shares can move.

### Every realised search value that differs from VA's

| quantity | VA (100) | D (256) | role |
|---|---|---|---|
| full-search budget (`--sims`, `SearchConfig.simulations`, per-row `search_budget`) | 100 | 256 | **the variable** |
| realised root visits per full-search row (shards) | 100 (99.67 % exact) | expected 256 | the variable's proof |
| mean simulations per searched ply (0.25 × full + 0.75 × 16) | 37 | 76 | consequence |
| sequential-halving visits per candidate per round, 16 candidates (C formula `vpa = remaining / (candidates × rounds_left)`, halving divisor 2) | 1 / 3 / 7 / 16 | 4 / 8 / 16 / 32 | consequence |
| final visits: top-2 / candidates 3–4 / 5–8 / 9–16 | 27 / 11 / 4 / 1 | 60 / 28 / 12 / 4 | consequence |
| halving rounds (16 → 8 → 4 → 2 → 1) | 4 | 4 | unchanged |
| root value-transform scale `c_scale × (c_visit + max_visit)` (linear default) | 1.0 × (50 + 27) = 77 | 1.0 × (50 + 60) = 110 | consequence: σ(completed Q) 1.43× larger |
| policy target `softmax(logits + σ(completed Q))` | — | — | consequence: more Q-weighted, and candidates 9–16 carry 4-visit Q instead of 1-visit leaf values |
| played move (temperature 0: the best-scored survivor) | — | — | consequence: different survivor scores |
| subtree depth under the top candidates | ~27 visits | ~60 visits | consequence |
| collect processes × games per process | 6 × 128 (640 each) | 4 × 128 (960 each) | **forced** (GPU-memory refusal) |
| collect GPU-memory charge | 21.2 GiB | 25.5 GiB | consequence |
| collect wall time per generation | 332–370 s (VA 17–25) | est. 720–1,080 s | consequence (Cost) |

The halving and visit numbers are for roots with at least 16 legal moves and no early stop.

Unchanged:

- the fast moves (16 sims) and `full_prob` 0.25;
- the search knobs: `topk` 16, `c_visit` 50, `c_scale` 1.0, `policy_temp` 1.0, root noise, move temperature 0;
- tree reuse off;
- `--eval-chunk-rows` 512, and the leaf buffer of 4,096 rows (`leaf_buffer_rows` takes no sims argument);
- every training setting (checked equal to VA's same generation);
- every arena setting.

Value targets are the game outcome (search weight 0), so they change only through the games played. Stored rows are
full-search plies only (no fast-ply rows), so the row count stays about 85k a generation.

## Control: the VA extension's generations 22–26

The VA extension continues arm VA unchanged from VA21 to VA26 at the same pin with the same launcher settings. It was
registered and merged in PR 1868 and is running when this is written.

**Shared** with arm D:

- the fork net VA21 and generations 0–21 (D's are byte-copies);
- the pin and every training setting;
- the games per generation;
- the collect seed `2026120601` and the per-generation opening list (`starts.txt`, checked equal every generation);
- the arena seed and openings (EVAL book, seed 2026120602 for the loop's matches and block 1, 2026120603 for block 2);
- generation 22's training window includes VA21's own 100-sim collect in both arms.

**Not shared**:

- the full-search simulations (the variable);
- collect processes, and with them every per-process RNG stream;
- the games themselves (they diverge at the first differing search);
- every generation's net from 22 on.

D23 onward train only on 256-sim collects; D22 trains on VA21's 100-sim collect plus D22's.

## The deciding yardstick (ONE fixed final sample)

**D26 (average) − VA26 (average), at 100 and 256 sims.** Two 400-game blocks per depth: seed 2026120602 (block 1)
and seed 2026120603 (block 2). Only the **pooled 800-game reading per depth** is read. Block 1 alone is descriptive.

The matches are `launch_scratch_VA.sh xmatch`, unchanged, with arm VA's arena code at the pin. Both sides play their
generation's `model_avg.pt`. The driver runs exactly:

```bash
env -u ARM XA=D XB=VA XGEN=26 XGEN_B=26 XCS=1.0 launch_scratch_VA.sh xmatch                                       # 100, block 1
env -u ARM XA=D XB=VA XGEN=26 XGEN_B=26 XSEED=2026120603 XCS=1.0 launch_scratch_VA.sh xmatch                      # 100, block 2
env -u ARM XA=D XB=VA XGEN=26 XGEN_B=26 XSIMS=256 XCS=1.0 launch_scratch_VA.sh xmatch                             # 256, block 1
env -u ARM XA=D XB=VA XGEN=26 XGEN_B=26 XSIMS=256 XSEED=2026120603 XCS=1.0 launch_scratch_VA.sh xmatch            # 256, block 2
blocks_rule.py pool <block1> <block2> --cand <D26 avg sha> --ref <VA26 avg sha> --sims {100,256}
d_rule.py rule <pooled 100> <pooled 256>
```

`blocks_rule.py` is unchanged (sha256 `52f2ba61…`). `pool` refuses two blocks that are not the same nets, sims,
openings and plies with seeds 2026120602 then 2026120603.

### The rule (`d_rule.py rule`), clause order, first that holds

1. **WORSE**: UB95 < 0 at 256, **or** UB95 < 0 at 100 **and** LB95 ≤ 0 at 256 (a resolved loss at either depth with
   no resolved gain at 256).
2. **STRONGER**: LB95 > 0 at 256 **and** LB95 > 0 at 100.
3. **DEPTH TRADE**: LB95 > 0 at 256 **and** UB95 < −30 at 100 (the 100-sim cost is resolved beyond the margin).
4. **DEEPER-ONLY**: LB95 > 0 at 256, and the 100-sim cost is **not shown to exceed 30 Elo** (UB95 ≥ −30 at 100). The
   margin applies to UB95, so the 100-sim reading **may be resolved below 0**: on 800 games this word includes
   100-sim estimates down to about −55 (e.g. 100 [−75, −29] with a 256 gain).
5. **NO GAIN**: UB95 < +40 at 256.
6. **NOT RESOLVED** otherwise.

**SUCCESS** for the hypothesis = STRONGER or DEEPER-ONLY. That means "256-simulation full searches under this recipe
gain at 256". It does not separate deeper search from the 1.43× more Q-weighted target those searches bring at fixed
`c_scale` (see the hypothesis section; the separating arm is named there and not registered). **Only STRONGER
supports a strength claim.** The owner's
standing rule is that a strength claim needs both depths outside their error bars. DEEPER-ONLY supports the depth
hypothesis and nothing more. DEPTH TRADE is a 256-sim gain bought with a resolved 100-sim loss: neither a strength
claim nor support for "deeper and no worse".

**Why the margin is −30 Elo at 100 sims.** The hypothesis predicts a 256-sim gain, possibly at some 100-sim cost.

- A pooled 800-game reading of these pairs has a 95 % half-width of about 24–25 Elo (VA21 − V21: ±24.8 at 100, ±23.9
  at 256).
- With the margin at −30, a true 100-sim cost of zero reads DEPTH TRADE only if the estimate lands near −55. That is
  about four standard errors out: negligible.
- A true cost of about −55 or worse reads DEPTH TRADE about half the time or more.
- The gains this loop trades in are 100–160 Elo per five generations (V21 − V16 +157.7 at 100; VA21 − V21 +109.5).
  A 30-Elo cost is a fifth of that or less, so a cost resolved beyond it is a real trade.

**Why +40 for NO GAIN.** It is the V extension's plateau bound, applied at 256 only. It bounds the gain, not the
estimate: UB95 < +40 says D26 is not 40 Elo better than VA26 at the depth the hypothesis is about.

**The coordinator's correction to the motivation does not change the words or the margin.** The alternative (depth
composition driven by something other than training depth) predicts NO GAIN or NOT RESOLVED at 256, and the rule
already separates those from the hypothesis's words.

The WORSE clause for a 100-sim loss was added after review (2026-12-08, before any data). Without it, a resolved
100-sim loss with no 256-sim gain read NO GAIN or NOT RESOLVED. Those are cases 11–13 below.

### The 13-case table

`d_rule.py table` computes this by running `rule` on synthetic pooled reading lines:

| case | 256 sims [LB95, UB95] | 100 sims [LB95, UB95] | word |
|---|---|---|---|
| 1 | [+10, +60] | [+5, +50] | STRONGER |
| 2 | [+10, +60] | [-20, +25] | DEEPER-ONLY |
| 3 | [+10, +60] | [-45, -5] | DEEPER-ONLY |
| 4 | [+10, +60] | [-80, -35] | DEPTH TRADE |
| 5 | [-60, -5] | [+10, +60] | WORSE |
| 6 | [-40, +30] | [+10, +60] | NO GAIN |
| 7 | [-20, +50] | [-20, +50] | NOT RESOLVED |
| 8 | [-30, +20] | [-30, +20] | NO GAIN |
| 9 | [-60, -5] | [-80, -35] | WORSE |
| 10 | [+0, +48] | [+5, +55] | NOT RESOLVED |
| 11 | [-20, +30] | [-90, -40] | WORSE |
| 12 | [-20, +50] | [-90, -40] | WORSE |
| 13 | [+0, +48] | [-60, -1] | WORSE |

Case 3 is a 100-sim reading resolved below 0 but not beyond −30: DEEPER-ONLY, not STRONGER and not a strength claim.
Case 10: LB95 must be strictly above 0. Case 13 is the boundary of the new clause: LB95 = 0 at 256 is not a resolved
gain, so a resolved 100-sim loss there reads WORSE.

A split such as case 6 (a 100-sim gain with no 256-sim gain) reads NO GAIN, because the hypothesis is about 256.
This is stated before data.

## Kill rule (the owner's: "if it gets worse again we can probably abort")

After generations 24 and 25 (`d_rule.py kill`), the arm stops (driver exit 11) iff **two consecutive loop steps**
have UB95 < 0 at 100 sims **AND** the **generation-24 interim** has UB95 < 0.

- A loop step is D_g − D_{g−1}, the averages, the loop's own 400-game `vs_prev_s100` match.
- The interim is D24 − VA24, averages, 256 sims, one 400-game block, seed 2026120602.
- The interim is pre-stated and reported only. It feeds the kill rule and nothing else; it never decides.

A killed arm plays no deciding match and gets no word. The verdict line says "KILLED at generation g", which is not a
strength reading. Separately, the launcher's own readout (`scratch_glue.py readout`) can stop a generation (its exit
11). The driver treats that as "stopped short" (exit 1), for the coordinator.

## Reported only (pre-stated; none of these changes the word)

1. **Per generation 22–26**, for D (and the control's from its own record):
   - the loop step (100 sims) and the number of updates;
   - the realised root visits;
   - the collect wall time.
2. **Average − raw, every generation 22–26, at 100 sims** (the loop's `avg_vs_raw_s100`) **and at 256 sims**
   (`run_D_reported`, 400 games each). The control's 256-sim average − raw comes from the VA extension's own
   reported-only matches.
3. **D26 raw − VA26 raw at 100 and 256 sims** (400 games each).
4. **The outside ladder** for D26 and VA26 (averages) at 100 and 256 sims against the frozen e1600 rung.
   - `run_anchor.sh` takes no extra nets without an edit. A sibling script, `anchor_D.sh`, runs the same
     `scripts/bt4_node_odds_match.py` command at the ladder's pin (`run_anchor/PIN`, `e1ee5c606…`).
   - It uses the ladder's frozen settings: the loop arenas' search string, temperature 0.1, no root noise; Stockfish
     from `run_anchor/bin/stockfish` (sha256 `2764e7ef…`) at e1600 (`go nodes 4096`, `UCI_LimitStrength`,
     `UCI_Elo 1600`, one thread, 16 MB hash, the production Syzygy pair); threefold, 600 plies, seed 2026120811.
   - Openings: `run_anchor/main200.jsonl` (sha256 `5b666289…`), pairs [0, 200), in **the ladder's two 100-pair
     chunks**: `e1600_<net>_s<sims>_c0` = pairs [0, 100) and `_c1` = [100, 200), 400 games per (net, sims). That is
     exactly how the ladder played V16 and V21. The match seeds its move sampling by (seed, pair offset), and a
     search call holds 2 × pairs boards, so the chunking matters. Chunked this way, the D26 and VA26 cells are
     comparable with the ladder's banked cells.
   - The arguments equal `run_anchor.sh`'s except the PGN event name.
   - Each cell is validated by the unchanged `anchor_rule.py check` (sha256 `e0eb86a7…`), in the dry run too.
   - `d_rule.py anchor` reports each (net, sims), D26 − VA26 via Stockfish at each depth (paired: all cells share the
     200 pairs), each net's depth gain (Elo at 256 minus Elo at 100), and the
     **depth-gain statistic** = (D26 depth gain) − (VA26 depth gain). That is the ladder's "depth gap" with the
     opposite sign: positive = D gained more at 256 relative to 100.
5. **The interim D24 − VA24** at 256 sims (one block).

## Cost (at equal games, not equal GPU time)

Realised VA timeline (generations 17–25):

- collect wall 332–370 s;
- collect + train 7.2–7.6 min;
- a 400-game arena 2.5–2.9 min at 100 sims and 6.8 min at 256;
- about 40 s of launcher gate between stages;
- a plain generation about 15 min, a fifth generation (with the 256-sim and anchor matches) about 23.5 min.

Arm D's collect searches 76 instead of 37 simulations per ply (2.05×) with 4 instead of 6 processes:

- GPU-bound, about 2.05 × 350 s ≈ 720 s;
- bound per process, about 1.5 × that ≈ 1,080 s.

So about **12–18 min per collect**, and about 13–19 min collect + train.

| GPU hours (estimate) | VA extension (control) | arm D |
|---|---|---|
| loop, generations 22–26 (collect + train + the loop's matches) | ≈ 1.4 h (from its realised pace) | ≈ 1.8–2.4 h |
| interim (D24 − VA24, 256 sims) | — | ≈ 0.12 h |
| deciding blocks | ≈ 0.25 h (its own) | ≈ 0.37 h (2 × 100 + 2 × 256 sims) |
| reported-only matches | ≈ 0.75 h | ≈ 0.8 h (five 256-sim avg − raw, two raw − raw) |
| outside ladder (8 chunks × 200 games) | — | ≈ 0.3 h |
| **total** | ≈ 2.4 h | **≈ 3.4–3.9 h** |

**Equal games is the comparison**: 3,840 games a generation, five generations each.

At equal collect + train compute the arms differ: D spends about 65–95 min over five generations, VA about 37.5. An
equal-compute reading would set D26 against VA at about generation 30–34 (VA26 + 4 to 8). That needs a further VA
extension. It is **not** registered here, and nothing in this record reads equal compute.

## Readiness, recovery, what is banked

**Readiness** (`check_D_ready.sh`, before every stage and every ladder cell). It refuses:

- until this record's PR is merged;
- until the VA extension has **finished**: VA26 sealed with its `model_avg` and its rule line ("VA extension rule
  (mechanical") in `arms.log`;
- while any other bank driver, launcher or bank script runs;
- unless `launch_scratch_VA.sh` is unchanged (`3c798d1b…`), `launch_scratch_D.sh` is the registered file
  (`5478c5e1…`) **and** its diff against VA's launcher is exactly the registered diff (`01b194f1…`);
- unless `prepare_run_D.sh`, `d_rule.py`, `anchor_D.sh` and the unchanged `blocks_rule.py` and `anchor_rule.py`
  are the registered files;
- while `STOP_ALL` exists;
- while a dry-run override (`D_FAKE_MERGED`, `D_PINW`) is set and the bank resolves to the registered bank.

`run_D.sh` itself verifies `check_D_ready.sh`'s sha256 at its start (exit 9 otherwise). `run_D.sh` is **not**
verified at run time: a file cannot carry its own hash, and pinning it in the check would make the two pins circular.
Its sha256 is in the table below, to be checked before launch.

**Dry-run overrides are refused on the registered bank.** `run_D.sh` refuses `D_PY`, `D_L`, `D_LVA`, `D_READY`,
`D_PREPARE` and `D_ANCHOR`; `anchor_D.sh` refuses every `D_ANCHOR_*` override. Both refuse with exit 9 before writing
anything, whenever the bank resolves to the registered bank.

The driver is never started automatically.

**Recovery.** Arm D writes only new directories: `run_D`, `run_x_D_VA`, `run_D_reported`, `run_D_anchor`. It reads
run_VA, and `prepare_run_D.sh` copies from it, so run_VA is never written. No live yaml, production run or shared
input is touched.

- Abort: `touch <bank>/STOP_ALL` between stages, or `run_D/loop/STOP`, which drains a running collect. There is
  nothing to roll back.
- A refused collect (GPU memory) or a busy gate: rerun the driver. It resumes at the first unsealed stage or
  unfinished match.
- INVALID (exit 12): no verdict; diagnose from the logged failing check.

**Banked** (rule 4: frozen observations):

- every sealed generation: manifests, shards with per-row policy targets, root child visits, Q and priors, games
  `games.jsonl`, `starts.txt`;
- every match: `results.jsonl` with its pentanomial, plus `games.jsonl` / PGN keyed by seed and pair;
- every ladder cell: per-game rows keyed by `pair_id`, plus the settings and summary files.

Re-analysis re-reads these. A rerun would re-roll the games.

## Apparatus (bank `rl-scratch-gumbel-20261206`, created 2026-12-08; none launched)

| file | sha256 | role |
|---|---|---|
| `launch_scratch_D.sh` | `5478c5e143fe9a33b61bd5e4f173f0a1930cde35fbce4ab85821d262430dd0b2` | arm D's loop (copy of VA's, diff above) |
| `prepare_run_D.sh` | `0f7d4e3c21642f5320174079360ed9ba42f37c2414c988a4d7f9d1145f1e4c80` | builds `run_D` from run_VA 0–21, sha-checked |
| `run_D.sh` | `9dcec0cc26f78a23376d0211b2d46332f0b19ed88bc41a732920469719071127` | the driver (pins `check_D_ready.sh`) |
| `check_D_ready.sh` | `20f51d41fe63d9c591d6fb2896fd24e65bb9767c0eff6ee4de4923be2c31e7ef` | readiness (`REC_PR=1871`) |
| `d_rule.py` | `e34c8f907a18881a43fb7896c4b9a44ed7cd76509bb2a5a7fd692d203b929b69` | rule, kill rule, table, ladder summary |
| `anchor_D.sh` | `92413da1ecf8695af309ae912bedebedb492dae3415a61a277bb0a85fa223603` | the outside-ladder sibling |
| `blocks_rule.py`, `anchor_rule.py`, `launch_scratch_VA.sh` | `52f2ba61…`, `e0eb86a7…`, `3c798d1b…` | unchanged, imported / called |

The diff sha (`diff launch_scratch_VA.sh launch_scratch_D.sh | sha256sum`) is
`01b194f1f87dacba465e05d096851961bd6607dea060f81a49f2a1b8bc22f0f9`.

### Dry runs (CPU only; stub bank, stub launchers, the real driver, rule, readiness check and ladder sibling)

All of these were re-run after the review fixes, against the files as installed.

**Driver scenarios** (`run_D.sh` against a stub bank):

| scenario | exit | result |
|---|---|---|
| null blocks | 0 | NO GAIN; all five generations valid; interim and kill rule logged (CONTINUE); four deciding blocks; seven reported-only matches; eight ladder chunks, each passing `anchor_rule.py check`; ladder report written |
| positive at both depths | 0 | STRONGER |
| 256 only | 0 | DEEPER-ONLY |
| 256 positive, 100 strongly negative | 0 | DEPTH TRADE |
| 256 negative | 0 | WORSE |
| 100 strongly negative, 256 unresolved | 0 | WORSE (the added clause) |
| one ladder chunk whose search differs from the loop arenas' (mutant) | 12 | INVALID cell from `anchor_rule.py check` |
| steps 23 and 24 negative, interim negative | 11 | KILL after generation 24; no deciding match played |
| steps 24 and 25 negative, interim negative | 11 | KILL after generation 25 |
| negative steps not consecutive | 0 | CONTINUE |
| negative steps, interim positive | 0 | CONTINUE |
| not ready | 3 | refused before anything |

**Mutants on the validity check.** Each was refused:

- **generation 23 collected at 100 sims**: exit 12, INVALID on the settings, SearchConfig, search-budget, realised
  visits and settings-diff checks;
- **generation 25 whose flags say 256 but whose C search put 100 visits per root** (the accepted-and-ignored case):
  exit 12, INVALID on the realised-visits check alone.

**Mutants on the rule** (`d_rule.py table` against the registered table):

| mutant | rows changed |
|---|---|
| deciding on 256 only (STRONGER iff LB95 > 0 at 256) | 3: rows 2, 3, 4 become STRONGER |
| deciding on 100 only | 2: rows 6, 10 |
| margin removed | 1: row 4 becomes DEEPER-ONLY |
| the added WORSE clause removed | 3: rows 11 → NO GAIN, 12 → NOT RESOLVED, 13 → NOT RESOLVED |
| that clause with LB95 < 0 instead of ≤ 0 at 256 | 1: row 13 → NOT RESOLVED |
| kill rule ignoring the interim | KILL where the registered rule says CONTINUE |

The kill rule also refuses a pooled line (it takes single blocks only).

**Readiness check mutants** (stub bank). Each was caught:

- the VA extension's rule line missing;
- the D launcher changed by one character (flagged twice: its sha, and the diff sha);
- the PR unmerged;
- another driver's live pid;
- the placeholder PR number.

**Override-refusal tests.** These used copies whose registered-bank constant points at a scratch directory, so the
real bank was never the target.

- `run_D.sh` with each of its six overrides: exit 9, nothing written.
- `run_D.sh` with a `check_D_ready.sh` that is not the registered file: exit 9.
- `anchor_D.sh` with each of its five overrides: exit 9, nothing written.
- **Mutant**: `run_D.sh` with the refusal loop removed proceeds with the overrides (it prepared and started a
  generation in the scratch "bank").
- The installed `check_D_ready.sh`, run read-only against the real bank with `D_FAKE_MERGED=true`, reports the
  override as NOT READY and still asks GitHub (PR 1871: not merged).

Run against the real bank on 2026-12-08, the installed check is NOT READY for exactly the expected reasons: the VA
extension is live (its launcher, driver and bank scripts), it has not finished, and PR 1871 is unmerged. Every
registered sha256 and the launcher diff passed.

## Confounds

- **Collect processes 6 → 4** are forced by the collect's own GPU-memory refusal at 256 sims. Per-process RNG streams,
  each process's opening slice, the shard partition and games per process change; the generation's opening list,
  the game count, the per-process shape and the hold-out split do not. This design cannot separate this from the
  variable.
- **D22's training window** includes VA21's 100-sim collect, the same rows VA22 trains on. D23–D26 are pure 256-sim
  collects.
- **The search change moves several realised quantities at once**: the halving visits, σ's scale, the target's
  Q-weight (1.43× at fixed `c_scale`), the played moves and subtree depth. They are one variable's consequences; this
  arm does not attribute the outcome among them. In particular it does not separate deeper search from a more
  Q-weighted target. The separating arm (256 sims at `c_scale` 0.70) is named in the hypothesis section and is not
  registered.
- **Equal games is not equal compute.** D spends about 1.7–2.5× VA's collect + train GPU time.

## Launch note

Launched 2026-12-08 13:21:23 (`run_D.sh`, after the VA extension's driver finished at 13:20:47 and #1871 merged);
finished 16:51:36, driver exit 0. Every registered sha256 in the Apparatus table, and the launcher diff, still match
the bank files after the run.

## Verdict (2026-12-08): arm D — **STRONGER** by the registered rule

All five generations passed the registered validity checks. The kill rule read CONTINUE after generations 24 and 25.
The rule line is in `arms.log` at 15:45:49.

### The deciding reading

D26 − VA26, both averages (`model_avg.pt`, the playing weights), two 400-game blocks per depth:

| depth | block 1 (seed 2026120602, descriptive) | block 2 (seed 2026120603) | **pooled 800 games (deciding)** | pentanomial (pooled) |
|---|---|---|---|---|
| 100 sims | +21.7 [−14.1, +58.0] | +38.4 [+5.1, +72.4] | **+30.0 [+5.6, +54.8]** | 116/21/159/24/80 |
| 256 sims | +73.2 [+42.6, +104.9] | +16.5 [−16.3, +49.6] | **+44.5 [+22.1, +67.4]** | 102/39/178/21/60 |

**Rule** (`d_rule.py rule`, clause order):
- WORSE does not fire: UB95 ≥ 0 at both depths.
- **STRONGER** fires: LB95 > 0 at 256 sims (+22.1) and at 100 sims (+5.6).
- DEPTH TRADE, DEEPER-ONLY, NO GAIN and NOT RESOLVED are not reached.

This is the word the driver printed. The rule was applied as registered: `d_rule.py`, `blocks_rule.py` and the
driver are the registered files (sha256 checked after the run), and my own reimplementation of the clause order on my
own pooled numbers gives the same word.

**Verified independently** (`analysis_d_mech/verify_d.py`, standard library only, from the per-game rows in each
match's `games.jsonl`). For each of the 40 match records of this verdict (four deciding blocks, the interim, D's and
VA's five steps and ten average − raw matches, the two raw − raw matches, D26 − D21 at 256 and D26 vs generation 1), I
rebuilt every pair's score from the two games' `score_candidate` and recomputed the pentanomial, Elo and normal
interval. Every one agrees with its `results.jsonl` to 0.01 Elo. Each record shows:

- 400 of 400 games, `DONE`, no game unresolved at the ply cap;
- the registered seed (2026120602, or 2026120603 for block 2) on the record and on every game row;
- 100 or 256 sims on both seats, as named;
- the EVAL book `067675c2…` at 16 plies;
- `c_scale` 1.0 and `c_visit` 50 on both seats, temperature 0.1, no root noise;
- candidate and reference sha256 equal to the sealed outputs in the generations' train manifests. D26's average is
  `af4a150e…`, D26's raw net `90f42be5…`, VA26's average `b1442231…`, VA26's raw net `71ef14b1…`; D21 is VA21 byte
  for byte.

Pooling the two blocks' 400 pair scores per depth gives +30.0 [+5.6, +54.8] and +44.5 [+22.1, +67.4], the driver's
pooled lines exactly. The two seeds draw different opening samples: 200 distinct openings each, 12 shared, at both
depths. Clustering the pooled pairs by opening (388 clusters) gives [+6.0, +54.4] and [+21.8, +67.7].

### Read these before the word (each stated with its interval)

**1. The two 256-sim blocks disagree.** Block 1 reads +73.2 [+42.6, +104.9]; block 2 reads +16.5 [−16.3, +49.6]. The
difference is +56.6 Elo, **z ≈ 2.45** against the two blocks' own errors (two-sided p ≈ 0.014 if both estimate the
same quantity). Only 12 of the 200 openings are shared. At 100 sims the blocks agree (+21.7 and +38.4, z −0.66). In the
VA extension's deciding reading the 256-sim blocks agreed (+79.5 and +76.8).

What it means for how firmly to hold the reading:
- The pooled 800-game reading is the registered one, and it is the one the word rests on. The record pre-stated
  that only the pooled reading is read and that block 1 alone is descriptive.
- A z of 2.45 between halves says the pooled interval, built from the spread of pair scores, probably **understates**
  the uncertainty of the 256-sim size. Clustering by opening widens it only slightly, because it accounts for the 12
  shared openings and not for the difference between two opening samples.
- So hold "D26's average is ahead of VA26's at 256 sims" as the registered reading, and its **size loosely**: the two
  halves are individually consistent with anything from about +16 to +73. Block 2 alone would not have resolved a
  256-sim gain.
- The outside ladder (item 5) does not settle it either: its 256-sim D26 − VA26 is +44.6 [−17.4, +106.7]. Its two
  100-pair chunks read +107.8 [+22.0, +193.6] and −10.6 [−99.1, +78.0] (z ≈ 1.9, chunks treated as independent; not
  resolved). The chunks are pairs 0–99 and 100–199 of the ladder's own openings file, and only 21 of those 200 openings
  appear among the deciding blocks' 388. So the chunk split is not a second observation of the block split: it is its
  own observation, unexplained and not resolved, of the spread between 100-pair halves.

**2. The gain is in the averaged net, not the raw net.** D26 raw − VA26 raw (single 400-game blocks) reads
**−57.0 [−91.6, −23.4] at 100 sims** and **−43.7 [−76.5, −11.6] at 256**. Each arm's average against its own raw final
(400 games each):

| generation | D, 100 sims | VA, 100 sims | D, 256 sims | VA, 256 sims |
|---|---|---|---|---|
| 22 | +49.8 [+17.9, +82.6] | +54.3 [+20.6, +89.1] | +63.2 [+32.0, +95.5] | +39.3 [+8.0, +71.1] |
| 23 | +69.5 [+36.6, +103.8] | +62.3 [+30.4, +95.4] | +57.0 [+24.9, +90.1] | +38.4 [+5.8, +71.6] |
| 24 | +51.6 [+20.5, +83.6] | +72.2 [+40.6, +105.2] | +70.4 [+36.5, +105.7] | +30.5 [−3.3, +64.8] |
| 25 | +65.0 [+31.4, +99.9] | +124.0 [+89.8, +160.7] | +47.2 [+14.6, +80.7] | +106.6 [+73.0, +142.2] |
| 26 | **+160.9 [+127.4, +197.4]** | +56.1 [+25.3, +87.7] | **+137.0 [+105.2, +171.1]** | +16.5 [−16.3, +49.6] |

Read plainly:
- At 256 sims D's raw net sits further below its average than VA's in **four of five** generations (22, 23, 24, 26);
  generation 25 is the exception (VA's own outlier). At 100 sims D's gap is the larger in only two of five (23 and
  26). "Consistently further below" holds at 256 sims, not at 100.
- **Generation 26 is D's outlier at both depths** (+160.9 and +137.0). Every cell is a single 400-game block with a
  half-width of about ±33.
- **D26 raw carries the optimistic Q swing** that the VA verdict documented for VA17, VA19 and VA25 (Mechanism,
  below): its Q bias on the fixed set is +0.056, a step of +0.110 (z 28.1) from D25 raw (−0.055), the largest positive
  raw step in D 22–26. VA25 raw read +0.068 with a +0.107 step (z 26.0) when VA's own average − raw peaked
  (+124.0 / +106.6). VA26 raw, the opponent in the raw − raw match, had just swung back (−0.018; step −0.086).
  So the raw − raw match sets a raw net at an optimistic swing against one that had reverted. That **coincides with**
  the large D26 average − raw gap; it is not shown to cause it, as the VA verdict found for VA25.
- **The loop collects with and deploys the average.** The word therefore applies to what the loop uses: D26's
  playing weights beat VA26's playing weights at both depths, by the registered reading. It says nothing about the
  raw nets, which read the other way on one block each.

**3. Equal games, not equal compute.** Collect + train for generations 22–26 took **65.4 min for D against 39.5 min
for VA** (1.66×); the loop's stage time, including its matches, was 100.1 min against 76.8. Collect wall per
generation was 647–706 s for D against 358–373 s for VA (about 1.85×). The equal-compute control, D26 − VA30, is
registered in [the equal-compute and arm Q record](2026-12-08-rl-scratch-gumbel-equal-compute-and-arm-q.md) (#1874, merged); it was launched at 17:15:22 and has not been read. Nothing here reads
equal compute.

**4. The registered confounds are all still in the word.**
- Collect processes 4 against VA's 6 (forced by the collect's GPU-memory refusal), with every per-process RNG
  stream. The per-generation opening lists were equal (`starts.txt`, checked every generation).
- The stored policy target is about **1.43× more Q-weighted** at 256 sims with `c_scale` unchanged, and `c_scale`
  also acts on **move selection** (the played move is the best-scored survivor under the same transform). The word
  does not separate "deeper search" from "a more Q-weighted target and different move choice". Arm Q (100 sims,
  collect `c_scale` 1.4286) is registered in #1874 to separate them; it runs after the equal-compute control.
- D22 trained on VA21's 100-sim collect as well as its own; D23–D26 trained on 256-sim collects only.

**5. Through the outside opponent, D26 − VA26 is not resolved at either depth.** `run_D_anchor/report.txt`, 400 games
per cell against Stockfish e1600 (the ladder's frozen setting B), the ladder's openings, chunks and settings. Every
cell passed the unchanged `anchor_rule.py check` and my own re-check from the per-game rows (`ladder_d.py`: pairing,
net sha, Stockfish sha, pin `e1ee5c606`, sims, `go nodes 4096`, limiter options, the tablebase line, the openings sha,
threefold and 600 plies, the loop arenas' search record; no game unresolved). This is a different quantity from
direct-match Elo (see the ladder record's Not claimed).

| | 100 sims | 256 sims |
|---|---|---|
| D26 vs e1600 | +54.3 [+20.0, +89.7] | +270.9 [+230.8, +318.1] |
| VA26 vs e1600 | +48.1 [+14.3, +82.7] | +226.3 [+188.4, +269.5] |
| **D26 − VA26 via Stockfish** (paired, 200 pairs) | **+6.2 [−42.5, +55.0]** | **+44.6 [−17.4, +106.7]** |
| D26 − VA26 direct (pooled, deciding) | +30.0 [+5.6, +54.8] | +44.5 [+22.1, +67.4] |

- At 256 sims the outside estimate equals the direct one but is not resolved; at 100 sims it is smaller.
- Each net's depth gain against e1600: D26 +216.6 [+160.2, +273.0], VA26 +178.2 [+126.6, +229.8]; the
  depth-gain statistic (D26's minus VA26's) is **+38.4 [−41.2, +117.9]**, not resolved.

**VA21 → VA26 and D26 against VA21, through the outside opponent.** The morning ladder banked VA21 against e1600 on
pairs 0–99 only (200 games: +15.6 [−31.6, +63.5] at 100, +205.0 [+155.0, +264.2] at 256). These differences use the
matching chunk `c0` of VA26 and D26, not the 200-pair cells above. They are **paired by opening and colour only**,
which is the ladder's registered method: the cells share the 100 pair ids, the opening lines and colours, the
Stockfish binary, the node limit, the limiter options, the openings sha, the pin, our search record and our seed
stream. The games are not replays: no game repeats its counterpart's move list (0 of 200 at either depth), and the
cell records do not pin the limiter's own randomisation.

| via Stockfish, pairs 0–99 (paired) | 100 sims | 256 sims | direct |
|---|---|---|---|
| **VA26 − VA21** | **+12.2 [−57.6, +82.0]** | **+9.8 [−69.3, +88.9]** | +92.0 [+68.3, +116.5] / +78.2 [+55.6, +101.4] (the VA extension's deciding blocks, pooled 800; the 256-sim block 1 is VA's own `vs_back5_s256`) |
| D26 − VA21 | +31.5 [−33.2, +96.3] | **+117.6 [+30.9, +204.3]** | 100: none banked; 256: +97.1 [+62.5, +133.7] (D26 − D21, the loop's `vs_back5_s256`, one block; D21 is VA21's sealed average) |
| D26 − VA26 (same chunk, for reference) | +19.3 [−48.0, +86.7] | +107.8 [+22.0, +193.6] | +30.0 / +44.5 (pooled) |

- **The outside-opponent gain for VA21 → VA26 is much smaller than the direct one, and not resolved at either
  depth.** Outside minus direct is **−79.8 (SE ≈ 38, z ≈ −2.1) at 100 sims** and **−68.4 (SE ≈ 42, z ≈ −1.6) at
  256**, treating the two readings as independent samples (their SEs combined in quadrature). The intervals still
  overlap, so by the ladder's registered non-overlap test the two rulers do not disagree; at 100 sims the gap is about
  two standard errors. The outside ruler **does not confirm** the five-generation gain that the self-play-family match
  resolved. With 100 pairs per cell, its intervals are about ±70–80 Elo wide.
- D26 − VA21 through the outside opponent is +31.5 [−33.2, +96.3] at 100 sims (not resolved) and +117.6
  [+30.9, +204.3] at 256. **At 256 the outside and the direct reading agree**: direct D26 − D21 (= VA21) is +97.1
  [+62.5, +133.7], one block; outside minus direct is +20.5 (SE ≈ 48, z ≈ +0.4). That is the one place where the
  outside ruler resolves a gain.
- On this chunk D26 − VA26 at 256 is +107.8; on the other chunk it is −10.6 [−99.1, +78.0], which is why the 200-pair
  reading is +44.6.

### What the word supports, and what it does not

- **STRONGER supports**: at equal games, generations 22–26 collected with 256-simulation full searches under this
  recipe produced a playing net (the average) that beats the control's playing net at both 100 and 256 sims in the
  self-play-family match, on one loop seed. That is the strength claim the record allows, and only for the averages.
- It does **not** say which consequence of the 256-sim collect did it (deeper search, a 1.43× more Q-weighted target,
  different move choice, or four collect processes instead of six).
- It is **not shown** at equal compute (not yet measured) or against the outside opponent (not resolved at either
  depth). For the raw nets it reads the other way (D26 raw is behind VA26 raw at both depths, one block each).
- The 256-sim size is soft (item 1). The 100-sim lower bound is +5.6.

### Validity, per generation (driver line, `arms.log` 15:23:58, re-checked from the shards and manifests)

| generation | updates (= average points) | value-head step ratio | rows | rows with root visits | exactly 256 | median / max | collect wall (s) |
|---|---|---|---|---|---|---|---|
| 22 | 313 | 0.25 | 82,724 | 80,121 (96.85 %) | **99.46 %** | 256 / 256 | 706.3 |
| 23 | 305 | 0.25 | 81,429 | 78,869 | 99.44 % | 256 / 256 | 678.6 |
| 24 | 303 | 0.25 | 81,486 | 78,986 | 99.38 % | 256 / 256 | 669.7 |
| 25 | 306 | 0.25 | 82,886 | 80,297 | 99.39 % | 256 / 256 | 691.6 |
| 26 | 305 | 0.25 | 80,756 | 78,116 | 99.41 % | 256 / 256 | 647.2 |

My own count from every shard (`analysis_d_mech/shards_d.py`, summing `root_child_visits` as the C tree reported them)
reproduces every row of this table exactly. The smallest realised sum is 52 in each generation. The registered
thresholds (median = max = 256, at least 95 % exactly 256, at least 90 % of rows carrying visits) all pass. Rows with
visits are 96.7–96.9 % for D against 97.6–97.7 % for VA's same generations (the rest are the exact root shortcuts:
solved, tablebase, single move). VA's same generations read 99.69–99.72 % exactly 100.

Every generation's collect manifest reads `sims` 256, `SearchConfig.simulations` 256, `fast_sims` 16, `full_prob`
0.25, 4 collect processes, and every stored row has search budget 256. VA's same generations read 100, 6 processes
and budget 100. D's `starts.txt` equals VA's in every generation. D's 3,840 games per generation all finished.

### The kill rule and the interim (reported only)

- The interim D24 − VA24 at 256 sims (one block, seed 2026120602) read **+19.1 [−11.6, +50.2]** (43/15/93/19/30).
- No loop step had UB95 < 0, so no two consecutive negative steps existed, and the interim's UB95 was +50.2. The kill
  rule read **CONTINUE** after generations 24 and 25.

### The steps, and why their sums are not a head-to-head (reported only)

| step (average g − average g−1, 100 sims, 400 games) | D | VA |
|---|---|---|
| 22 | **+57.9 [+24.6, +92.2]** | +13.9 [−18.8, +46.9] |
| 23 | +27.9 [−5.9, +62.2] | −6.1 [−39.8, +27.5] |
| 24 | −3.5 [−36.5, +29.5] | +10.4 [−19.9, +40.9] |
| 25 | **+40.1 [+6.9, +74.1]** | +12.2 [−19.2, +43.7] |
| 26 | +22.6 [−9.7, +55.4] | +31.4 [−2.3, +65.6] |
| **sum** | **+145.0** (≈ 95 % [+70, +220], steps treated as independent) | +61.8 (≈ [−11, +134]) |

- D's steps 22 and 25 are resolved; none of VA's is. D's step 22 is measured against VA21 itself (D21 = VA21).
- The difference of the sums, about +83, is **not** D26 − VA26. Each step is a different pair, each on its own opening
  sample, and each arm's steps are measured against its own predecessors; steps are not additive by construction.
  The only head-to-head is the deciding match: +30.0 at 100 and +44.5 at 256.
- Within the arm, D26 − D21 at 256 (the loop's `vs_back5_s256`, one block) read +97.1 [+62.5, +133.7]; VA26 − VA21 at
  256 on the same seed read +79.5 [+48.2, +112.2]. D26 beat generation 1 in all 200 pairs at 100 sims.

### What the 256-sim collect changed in the games and targets (reported only)

Every stored row of each generation (`shards_d.py`, game-clustered SEs; games from each collect's `games.jsonl`). The
entropy and top-1 figures are over **every stored row**; #1874's record quotes them over rows with root statistics
(for example VA22 0.2118 there, 0.207 here), which reads about 0.005 nats higher for both arms:

| generation | target entropy (nats), D / VA | top-1 target mass, D / VA | plies per game, D / VA | decisive games, D / VA |
|---|---|---|---|---|
| 22 | 0.145 / 0.207 | 0.944 / 0.920 | 86.8 / 89.7 | 91.7 % / 91.0 % |
| 23 | 0.146 / 0.211 | 0.943 / 0.918 | 85.8 / 90.7 | 91.2 % / 91.3 % |
| 24 | 0.149 / 0.199 | 0.942 / 0.923 | 85.7 / 90.1 | 92.1 % / 90.1 % |
| 25 | 0.155 / 0.207 | 0.940 / 0.920 | 87.0 / 91.3 | 90.5 % / 90.4 % |
| 26 | 0.150 / 0.203 | 0.941 / 0.922 | 85.3 / 89.9 | 90.8 % / 89.7 % |

- **The more Q-weighted target is visible.** D's stored targets are sharper in every generation: entropy −0.050 to
  −0.066 nats (z −20 to −27), about a quarter lower, and the top move carries 1.9–2.5 points more mass (z +20 to +27).
  This shows the targets differ in the direction the 1.43× scale predicts. It does not separate that scale from the
  deeper search's own Q, or from the different nets and positions behind each arm's rows.
- **Games are shorter**: 2.9–4.9 plies per game fewer (z −4.2 to −7.0). Since rows are stored on full-search plies
  only, D stores about 3–6 % fewer rows per generation (80.8–82.9 k against 85.0–86.6 k).
- **The decisive rate did not move** by a resolved amount except in generation 24 (+2.0 points, z +3.1); the other
  four are −0.1 to +1.1 points.

### Mechanism: D26 against VA26, average and raw (reported only)

Bank `analysis_d_mech/` (new; its `SHA256SUMS` has sha256 `9a3379b0…`). The method is the VA verdict's: a CPU-only
forward pass of each banked net on banked rows at the pin `5bc99931f`, then game-clustered means and paired contrasts
(`mech_d.py` and `contrast_d.py`, adapted from `analysis_vaext_mech/`). As a check, D26 raw, D26's average and D25 on
D's generation-26 held-out rows reproduce D26's train manifest exactly: policy CE 1.7825 / 1.7221 / 1.7880 and value
NLL 0.6185 / 0.6083 / 0.6282. Four row sets, never mixed:

- **D held-out**: D's generation-26 collect, the loop's held-out game split, 4,274 rows from 203 games;
- **VA held-out**: VA's generation-26 held-out rows, 3,793 rows from 181 games (the VA verdict's set; its VA arrays
  are reused, and arrays present in both banks agree);
- **fixed (older)**: arm K's generation-15 held-out rows, 4,309 rows from 193 games; neither arm produced these rows
  or their targets;
- **D train**: 4,009 rows from 185 whole games of D's generation-26 collect that D26 **did** train on.

Paired contrasts, mean (z). CW is the confident-wrong share; Q is side-to-move P(W) − P(L).

| contrast | rows | value NLL | policy CE | Q | CW |
|---|---|---|---|---|---|
| **D26 average − VA26 average** | D held-out | −0.002 (−0.3) | **−0.189 (−14.2)** | +0.006 (+2.3) | +0.05 pp (+0.2) |
| | VA held-out | −0.007 (−1.4) | **+0.125 (+11.0)** | +0.019 (+5.6) | +0.66 pp (+2.4) |
| | fixed | −0.006 (−0.9) | −0.005 (−0.4) | +0.011 (+4.3) | +0.07 pp (+0.2) |
| D26 raw − VA26 raw | D held-out | +0.002 (+0.3) | −0.143 (−8.6) | +0.081 (+18.1) | +0.89 pp (+2.8) |
| | VA held-out | −0.008 (−1.1) | +0.133 (+10.3) | +0.089 (+15.5) | +0.24 pp (+0.6) |
| | fixed | +0.002 (+0.2) | +0.050 (+4.0) | +0.074 (+18.5) | +1.09 pp (+3.7) |
| D26 average − D26 raw | D held-out | −0.010 (−2.7) | −0.060 (−8.8) | −0.044 (−18.4) | −0.77 pp (−3.6) |
| | VA held-out | −0.003 (−0.6) | −0.056 (−8.4) | −0.041 (−14.2) | −0.24 pp (−0.8) |
| | fixed | −0.012 (−2.6) | −0.061 (−9.6) | −0.043 (−18.6) | −0.97 pp (−4.1) |
| VA26 average − VA26 raw | D held-out | −0.006 (−1.8) | −0.014 (−1.8) | +0.031 (+11.4) | +0.07 pp (+0.4) |
| | VA held-out | −0.003 (−1.1) | −0.049 (−6.5) | +0.030 (+10.2) | −0.66 pp (−2.2) |
| | fixed | −0.004 (−1.0) | −0.006 (−0.7) | +0.020 (+8.4) | +0.05 pp (+0.2) |

**Q bias and the raw-net oscillation** (fixed set; mean Q − outcome, outcome mean +0.034; clustered SE about 0.011
for every net):

| | 21 | 22 | 23 | 24 | 25 | 26 |
|---|---|---|---|---|---|---|
| D raw | (= VA21) | +0.019 | +0.016 | −0.017 | −0.055 | **+0.056** |
| VA raw | −0.111 | −0.032 | −0.022 | −0.040 | **+0.068** | −0.018 |
| D average | (= VA21) | +0.010 | +0.011 | +0.012 | +0.012 | +0.013 |
| VA average | +0.001 | +0.001 | +0.002 | −0.001 | +0.000 | +0.002 |

Raw step to step (paired, z): D +0.129 (+26.4), −0.003 (−0.8), −0.032 (−7.9), −0.038 (−8.6), **+0.110 (+28.1)**;
VA +0.079 (+21.6), +0.010 (+2.7), −0.018 (−6.4), **+0.107 (+26.0)**, −0.086 (−22.2). The mean absolute step is
0.063 for D and 0.060 for VA: the same size of oscillation. The averages do not follow it (every step within ±0.008).
On the two generation-26 held-out sets, D26 raw − D25 raw reads +0.116 (z 31.2) and +0.111 (z 24.1).

Average − raw policy CE on the fixed set, per generation, D against VA: −0.058 / −0.036, −0.086 / −0.011,
−0.052 / −0.031, −0.036 / −0.039, −0.061 / −0.006. D's raw net fits the fixed set worse relative to its average in
four of five generations, all but 25. That is the same ordering as the 256-sim average − raw Elo cells (item 2). It is
a description of two series, not a link between them.

**Memorisation (generation 26).** For each net: (loss on D's training rows − loss on D's held-out rows), each taken
against the same-kind net from generation 25 (which trained on neither set). The sets are unpaired, so the SEs add.

| net | value NLL | policy CE |
|---|---|---|
| D26 raw (against D25 raw) | −0.034 (SE 0.013) | −0.329 (SE 0.018) |
| D26 average (against D25 average) | −0.016 (SE 0.004) | −0.222 (SE 0.013) |
| for comparison, VA26 raw / average (VA verdict) | −0.037 (0.012) / −0.019 (0.005) | −0.267 (0.017) / −0.200 (0.010) |

The value head's train/held-out gap is the same small size as VA's, and arms P/M's value memorisation is absent. The
raw policy head fits its training rows a little more closely than VA26's did (−0.33 against −0.27).

What the contrasts show, and what they do not:
- **The two averages' value heads cannot be told apart by value NLL** on any of the three sets (z −0.3, −1.4, −0.9).
  D's average reads slightly more optimistic Q (+0.006 to +0.019).
- **Each average fits its own arm's stored targets better** (−0.189 nats on D's rows, +0.125 on VA's), and the two fit
  the older fixed set equally (−0.005, z −0.4). D's targets are sharper (the target table above), so the opposite
  signs partly reflect two different target distributions. On rows whose targets neither arm produced there is no
  policy-fit difference. **These fit statistics do not locate the +30 / +44.5 Elo**; the only consistent
  average-to-average difference across the three sets is the small Q level.
- **D26 raw's optimistic Q swing** is the largest raw step in D 22–26 and the same size as VA25 raw's. Its raw net
  also fits the fixed set's policy worse than VA26 raw (+0.050, z 4.0). That coincides with D26's large average − raw
  gap and with the raw − raw result. It is one generation, and no cause is claimed.

### GPU time (actual)

The driver ran 13:21:23 → 16:51:36, **3.50 h** (registered estimate ≈ 3.4–3.9 h):

| part | wall time | registered estimate |
|---|---|---|
| preparing `run_D` from run_VA (file copies and sha checks) | 2.1 min | — |
| loop, generations 22–26 (collect + train + the loop's matches, gates, validity), excluding the interim | 112.2 min (1.87 h) | 1.8–2.4 h |
| the interim D24 − VA24 at 256 sims (inside the loop's window) | 8.3 min | 0.12 h |
| the four deciding blocks (xmatch) | 21.9 min | 0.37 h |
| reported-only matches (five average − raw at 256, two raw − raw) | 47.0 min | 0.8 h |
| outside ladder (8 chunks × 200 games) | 18.8 min | 0.3 h |

Inside the loop, collect + train took 12.5–13.6 min per generation (65.4 min in total) and the loop's matches 34.7
min; the rest was the launcher's gates and the validity check. The collect estimate was 720–1,080 s; the realised
walls were 647–706 s.

### Limits

- One loop seed per arm; the control is the VA extension's single run.
- The deciding reading is a self-play-family match (same search, same arena settings, the loop's EVAL book). Its
  256-sim blocks disagree (item 1).
- Every reported-only match is a single 400-game block (half-width about ±33); the ladder cells are 400 games per
  (net, sims), and the VA21 comparisons use 100 pairs.
- Equal games, not equal compute; and the registered confounds (item 4) are not separated.
- The mechanism readings are fits on banked rows. They locate differences between nets; they do not measure strength.

### Next steps

Exactly what [the equal-compute and arm Q record](2026-12-08-rl-scratch-gumbel-equal-compute-and-arm-q.md) registers (#1874, merged as `0f80a97b8`): first the
equal-compute control (D26 − VA30), then arm Q. Run 1, the equal-compute control, was launched at 17:15:22 on
2026-12-08; no result is stated here. Their rules are in that record and are not restated here.

A larger outside sample ("ladder 2": VA21, VA26 and D26 on a new, larger opening set, with a stronger Stockfish
setting for 256 sims) is being registered to settle whether the VA21 → VA26 gain transfers to the outside opponent.
