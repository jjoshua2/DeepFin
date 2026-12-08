# 2026-12-08: RL — arm D: arm VA forked at generation 21 with full-search moves at 256 simulations (registered; not launched)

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
