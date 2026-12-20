# 2026-12-19 · VN · Do a short-term value target or doubled collection searches clearly help the scratch main line, and does VK's gain repeat?

**[Verdict on 2026-12-20](#verdict-on-2026-12-20): neither arm reads CLEAR GAIN; nothing is adopted and the main line
stays M.** At 256 simulations against M at equal elapsed time, with the registered bound: H (collection at 32 / 200
searches) **NO CLEAR GAIN**, +15.89 Elo [−5.08, +36.87]; T (short-term value target) **NO CLEAR GAIN**, +3.39 [−17.94,
+24.73]. That is not evidence of no effect. The machine restarted during the run and one generation of H was replayed
([below](#the-restart-and-what-the-counters-leave-out)).

**Launched 2026-12-19 12:37 as run `VN-20261219`; finished 20:58, 61 generations; panel read 2026-12-20 05:21.** Pin:
main commit `842a63d732b4e17ccb409a8465e73eb12badb7fa`, the merge of #2056. Parent: run `VK-20261218`, end seal
`61003cbb502ce19d5591749d15c9ff8c3122d37bc1550936ee4f6fd83a7c34e6`, so B = 375: M and T run generations 376–399 and H
376–388. The registration below is unchanged apart from its "Not launched" status; where it says that nothing is
launched, it speaks of the time before the launch.

**Registration, before any GPU work.** Nothing is launched by this record; a coordinator who did not
write it reviews, merges and starts it. It follows [VK](2026-12-18-rl-scratch-vk-katago-arms.md) and implements,
in one interleaved run, wave 2 of step 1 and step 2 of the
[plan](2026-12-18-rl-scratch-katago-arms-then-depth-plan.md). It is also what VK's Recovery section says is
missing: a supervisor that accepts a sealed VK run as parent. Mechanics are VK's; where this run differs from VK or
from the plan it is listed under [Deviations from the plan](#deviations-from-the-plan).

**The pre-launch conditions are met; nothing is launched.** The pre-launch amendment below (2026-12-19) sets the
short-term value term's weight `T_WEIGHT` and the deeper-collection line's generation count `N_H` from a finished GPU
smoke, reads every deciding contrast at equal elapsed time, and adds a floor on the share of rows that carry T's
target. A [second smoke](#the-second-smoke-2026-12-19-at-main-f77d825ad) confirmed the floor and showed what the first
did not, so `SMOKE_CONFIRMED` in [`scripts/vn_checks.py`](../../scripts/vn_checks.py) is true. The claim refuses
without it (`vn_control.claim`, before the permit is used and before the run directory exists).

## Pre-launch amendment

**Dated 2026-12-19, before any GPU work of this run.** Its values are in three marked blocks ("PRE-LAUNCH AMENDMENT
BLOCK"): the table in `scripts/vn_checks.py`, its copy in `tests/test_vn.py`, and the table below.
`tests/test_vn_record.py` recomputes every row of this table and the figures in this section's prose that follow from
the constants, the tolerance and the smoke's times, and fails if any of them disagree. No sentence outside this
section states a value that depends on `T_WEIGHT` or `N_H`.

**Confirmed before launch.** `SMOKE_CONFIRMED` is set by the commit that records the [second
smoke](#the-second-smoke-2026-12-19-at-main-f77d825ad), which showed **all** of the items still open in [the list
below](#what-a-smoke-must-show-before-the-claim): the coverage floor on a real collect with #2052, T's generation B+2
with the target in both window generations, and VN's own checks run on that real output. `COVERAGE_FLOOR` was the only
value it could change, and it stays. `tests/test_vn_record.py` fails if the flag is taken back without the texts that
go with it.

**The roster.** [VK's verdict](2026-12-18-rl-scratch-vk-katago-arms.md#verdict-on-2026-12-19) adopts no arm
(`next_main_line` M, `clear_gains` empty, S UNREAD), so this run's lines are **M, T and H, and the control C is M**. W
and P do not run. The claim reads this from VK's decision file; the figures for the other rosters stay because the
code still covers them.

<!-- PRE-LAUNCH AMENDMENT BLOCK (3 of 3: the record) -->

| Quantity | Value |
|---|---|
| `T_WEIGHT` | 0.25 |
| `N_H` | 13 |
| `COVERAGE_FLOOR` | 0.99 |
| `SMOKE_CONFIRMED` | True |
| H's generations follow rounds | 2, 4, 6, 8, 10, 12, 13, 15, 17, 19, 21, 23, 24 |
| H's generations | B+1 … B+13 |
| H's own last four | B+10 … B+13 |
| Generation jobs (M, T, H / with W / with W and P) | 61 / 85 / 109 |
| GPU hours (same three rosters) | 6.7–8.4 / 8.9–11.2 / 11.2–14.0 |
| Claim disk at 5.5 GiB a lineage copy, GiB (same three rosters) | 66 / 86 / 107 |
| H's elapsed time over C's at r = 1.82 | 0.986 |
| C's generations H is read against at r = 1.82 / 1.74 | B+21 … B+24 / B+20 … B+23 |
| T's generations read at 4% / 8% more time a generation than C | B+20 … B+23 / B+19 … B+22 |
| Panel cells (M, T, H), to budget (worst case) / at r = 1.82 | 192 / 160 |
| Panel GPU hours (M, T, H), to budget / at r = 1.82 | 5.1 / 4.3 |
| Panel cells, worst case with W / with W and P | 320 / 416 |

<!-- END OF THE PRE-LAUNCH AMENDMENT BLOCK -->

### The smoke (2026-12-19, at main 679afe2f0)

A pre-launch observation, not a result of this run: single jobs on line M's generation 375 of the sealed run VK,
with the production net and settings. The sealed run was read and checked byte-identical before and after.

- **Collect at 100 / 16 with all four horizons stored, six processes**: 274.4 s active, against 246.1 s for
  generation 375's own sealed collect (ratio 1.115) and 258.6 s for line M's mean collect over its 24 generations
  (1.06). Shard bytes a row +0.9%. So T's jobs take about 4 to 8% longer than C's.
- **Collect at 200 / 32, four processes**: 521.5 s active, ratio 2.119 to the same 246.1 s. The memory check charged
  21.4 GiB of 26.4 usable (six processes would be charged 32.1 and refused); the whole card peaked at 8.6 GiB with
  3.3 in use before. 3,840 games, 71,613 rows, 287,534 plies after the book. **Inside the collect audit's bands**,
  which were set at 100 / 16: full-move share 0.249 (band 0.235–0.265), resigned share 0.630 (0.15–0.90), 259 games
  played through, 9.7% of the triggered ones (6–14%), 1 of them wrong. No band changes. Mean target entropy on full
  rows 0.133, against 0.180 at 100 searches: the sharper target the plan expects of deeper search.
- **Learn phases on the window (375, 376)**, only 376 carrying the target (on 73.6% of its rows, see
  [below](#the-coverage-floor-and-why-it-exists)), with the gradient probe. Shares of the trunk gradient after the
  phase, and the share of steps the adaptive clip cut:

  | Phase | Short value | Policy | Value | Short value / value norm | Clip rate |
  |---|---|---|---|---|---|
  | control | – | 0.609 | 0.391 | – | 0.04 |
  | weight 0.25, horizon 8 | 0.147 | 0.512 | 0.341 | 0.43 | 0.10 |
  | weight 0.25, horizon 32 | 0.261 | 0.430 | 0.309 | 0.85 | 0.19 |
  | weight 1.0, horizon 8 | 0.566 | 0.298 | 0.136 | 4.2 | **0.78** |

  Held-out policy CE was unchanged to 0.002 in all four; held-out value NLL was 0.740 in the control and 0.731 to
  0.738 in the three with the term (one phase each, no interval: not evidence of a gain). The reused head was at its
  initial values at the fork (L2 9.248, matching the initialiser) and learned: held-out cross-entropy 1.099 → 0.755
  against a target entropy of 0.673.

**`T_WEIGHT` = 0.25.** At 1.0 the new term carries more than half of the trunk gradient and four fifths of the steps
are clipped, so the phase is no longer the main line plus a term. At 0.25 the term has a clear but minority share.
One phase of a head that is still warming up under-reads the steady state; the share is recorded every generation
(the probe), and the verdict reports it. The probe reads one batch, and such shares scatter: line M's value term
averaged 0.167 after the phase over VK's 24 generations, with a standard deviation of 0.05 to 0.08, against 0.391 in
the smoke's control. The table compares its four phases with each other, not with VK's lines.

**`N_H` = 13.** r is the whole-job seconds of one 200 / 32 generation over one 100 / 16 generation (the `ns` of the
`health` line: start-up, gate, collect and learn), and the rule is `N_H = floor(24 / r)`, so that H ends at or just
under C's total; it must lie in 4 … 24 (`vn_checks.valid_n_h`). Line M's 24 generations in VK took 8,510.5 s of job
time, 354.6 s a generation: collect 258.6, train 36.0, the rest about 60. With only the collect longer,

    r = (354.6 + 1.119 × 258.6) / 354.6 = 1.82,   24 / 1.82 = 13.2,   floor = 13.

The floor gives 12 for r above 24/13 = 1.846 and 14 for r at or below 24/14 = 1.714; in the collect ratio (2.119
measured) that is above 2.160 and at or below 1.979. Taken against line M's mean collect instead of generation 375's,
the smoke's 521.5 s is a ratio of 2.017, r = 1.74, and the floor is 13 as well. The upper margin is 1.7% in r, and
nothing rests on it: the contrasts are time-matched, so a drift of r moves which generations are read and leaves none
unread.

### The coverage floor, and why it exists

**The smoke's T collect stored the target on only 73.6% of its rows** (50,713 of 68,930), and the loss was selective:
67% of the rows of games that ended on the board, 16% in resigned games. The cause, found and fixed in
[#2052](https://github.com/jjoshua2/DeepFin/pull/2052): a ply with exactly one legal move is never searched and has no
record, and the target's recursion stopped there, so every earlier row of that game lost its target (0.64% of plies,
in 1,157 of the 3,840 games). The fix gives such a ply the next ply's value seen from the other side; on the same
games every one of the 68,930 rows is then flagged. **VN's pin must contain #2052.**

So that a pin without it, or any later loss of the target, cannot pass silently, every collect of T must carry the
target on at least `COVERAGE_FLOOR` of its stored rows, and must record the coverage counts #2052 added
(`rows_without_target`, `single_reply_plies`, and `games_with_gap` by cause; a further cause is accepted, as the floor
judges the coverage). A game censored at the ply cap writes no rows and is in none of these counts. Both are read from
the collect's sealed `stats.json` (`short_value`, counted off the written rows) by `vn_checks.collect_live`, run by
the child before it trains and again by the supervisor. The smoke's collect would be rejected on both. Like every
rejected generation it is terminal for the whole run; T's first collect is the run's second generation job, so a
broken pin shows within about a quarter of an hour of GPU time. The share and the counts are in every `health` line of
T. The second smoke's two collects of T, with #2052, stored the target on every one of their rows, so the floor stays.

### Equal time for every arm

In VK one arm (S) became UNREAD because its elapsed job time drifted 7.6% above the control's, past the 5% rule, in
part because a bulk disk copy [ran during
it](2026-12-18-rl-scratch-vk-katago-arms.md#s-is-unread-what-the-extra-time-was). T is expected 4 to 8% slower than C,
so the same rule could have left T unread as well. Every deciding contrast is now read at equal elapsed time, with
either side cut back, by one rule (see the [yardstick](#deciding-yardstick)). It replaces both the 5% rule and the
one-sided match that was registered for H. On VK's S it would have read generations 370–373, whose last ends 1.15%
under M's total, against M's 372–375. The gap it leaves in normal running is at most half of one generation of the
slower line: 3.8% of the matched time when that is H, 2.2% when it is T and 2.1% when it is C, against the 10% at
which a contrast is unread.

**That is the gap between the last nets of the two fours.** H's four nets are further apart in time than C's, so on
average over the four H has had less of it: at r = 1.816 the last ones differ by 1.7% of t* and the averages by 6.8%,
1.6 of C's generations, about 0.9 Elo against H at the main line's +0.58 a generation. For T, at 4 to 8% more time a
generation than C, the averages differ by at most 2.6%, under 0.4 Elo, in either direction.

**Panel size for M, T, H: plan for 192 cells, 5.1 GPU hours.** Four sets of 32 cells are always played: the last four
of M, T and H, and M's nets at H's generation numbers. Each of the two contrasts adds at most one more set (the slower
side's cut). T is expected to be cut back by one or two generations (32 cells). H, at 13 × 1.816 = 23.6 of C's 24
generations of time, is read at both sides' last four and adds none, which would make 160; but it adds its set when r
is below 1.81 or above 1.92, and the two estimates of r, 1.82 and 1.74, lie on both sides of that edge. Hours are at
1.2 minutes a cell at 100 simulations and 2.0 at 256: VK's panel took 1.31 h and 2.15 h of match time for 64 cells
each, 1.23 and 2.02 minutes a cell (VM's: 1.29 and 2.10). By the clock VK's block, pilot included, took 10% longer
than its matches (4.28 h against 3.90).

### The second smoke (2026-12-19, at main f77d825ad)

A pre-launch observation, not a result of this run: VN's lines M, T and H forked from the sealed run VK (B = 375) with
VN's own code, as single jobs: T's generations B+1 and B+2, H's B+1 and M's B+1 (smoke script sha256
`da62efc7fd1b0445…`). All 61 of VN's checks that it runs passed (exit 0), the offline ones also under CPython 3.13
with a CPU-only torch, and the sealed run was unchanged before and after. M's and T's collects of B+1 played the same
games (`first_generation_games`).

| T | B+1 (376) | B+2 (377) |
|---|---|---|
| Rows with the target, of the collect's rows | 68,930 of 68,930 (100%) | 70,463 of 70,463 (100%) |
| Games with a gap: Stockfish ply, two records, no record | 0, 0, 0 | 0, 0, 0 |
| Plies with one legal move | 1,788 | 1,830 |
| Rows with the target in the phase, newest generation: trained + held out | 65,723 + 3,207 | 66,879 + 3,584 |
| The same, older generation: trained | 0 (the parent's rows) | 65,723 |
| Short value's share of the trunk gradient after the phase | 0.058 | 0.126 |
| Its gradient norm over the value term's | 0.17 | 1.73 |

**An observation, and the reading to watch in the run:** the short value's share of the trunk gradient after the phase
rises from the first, mixed window to the second, and its ratio to the value term from 0.17 to 1.73; in the second the
value term's own share was low (0.073). The probe reads one batch a phase, so this is no trend. The first smoke's
phase at the same weight read 0.147 and 0.43.

**`N_H` stays 13.** Whole-job seconds, the gate check included: M 332.55, T 349.16 and 345.16, H 595.81. Over this
smoke's own M, r is 1.792 and the floor 13; over line M's mean job in VK (354.6 s) it is 1.68, which would give 14.
The ratio within one session is the one used: M's job here took 6.2% less than VK's mean, and T's two took 1.5% and
2.7% less, so this session simply ran faster. Little rests on the choice: the time match uses whole generations of
sealed job time either way, and 13 against 14 moves H's deciding generation by at most one and C's by at most two, to
the same elapsed time. T's jobs took 5.0% and 3.8% longer than M's. At r = 1.792 C is read at B+20 … B+23, so the
panel needs the budgeted 192 cells.

### What a smoke must show before the claim

The three cases no test runs end to end, as registered, and what the first smoke left to a second. All are shown:

1. **T's generation B+1 on a real parent generation B** (the mixed first window). Shown by the first smoke at the
   learn step, and by the second on a collect with #2052, above the coverage floor.
2. **T's generation B+2**, both window generations with the target. Shown by the second smoke: the older generation's
   training rows with the target are those of its own phase.
3. **One H generation at 200 / 32 with four processes**, its game numbers inside the audit's bands. Shown above.
   `buffer_full_flushes` is 0 in the sealed statistics of both smoke collects, and a collect refuses to seal above 0.
4. **VN's own checks on real output.** Shown by the second smoke, on its sealed files: `collect_live` on T's
   `stats.json` and collect manifests, `lever_live` on T's train summaries of B+1 and B+2, and the row counts
   `short_value_rows_trained` compares; H's and M's B+1 passed theirs.

**Launch dependency.** The parent is run `VK-20261218` once it has ended (exit 0), been verified, and been read on its
own panel: VN needs VK's end seal and VK's written decision file. The pin must contain this amendment with
`SMOKE_CONFIRMED` true, #2048 (the short-term value lever) and #2052 (its coverage).

## Hypotheses

The gap to close is hundreds of Elo, so the run is sized to show a clear gain, not to rank small ones.

- **T (short-term value target).** Training a value head on an exponentially weighted average of the game's own search
  values over the next plies (horizon 8) gives the trunk a lower-variance value signal than the game result alone and
  yields a clearly stronger net in the same elapsed time (about 24 generations). KataGo's own claim for short-term
  value targets is modest: nets "train slightly faster", without a number, on Go, under PUCT. A slightly faster
  training is below what this run can show (see [Confounds and limits](#confounds-and-limits)); the hypothesis is that
  the effect here is clearly larger, and NO CLEAR GAIN is the expected reading if it is what KataGo reports.
- **H (doubled collection searches).** Collecting at 32 searches on fast moves and 200 on full moves, instead of
  16 and 100, yields a clearly stronger net **in the same elapsed time**, although it buys about half the
  generations. Doubling both budgets has never been run. Every earlier depth arm raised full moves to 256 and left
  fast moves at 16, and read NOT RESOLVED: +47.6 [+23.3, +71.8] at 256 searches and +16.4 [−8.0, +40.8] at 100 at
  equal generations ([fork VA/VD](2026-12-10-rl-scratch-gumbel-after-va-extension-3.md)), and +9.0 [−5.1, +23.1] at
  256 at equal cost ([depth at equal cost](2026-12-10-rl-scratch-gumbel-depth-equal-cost.md)). None has run since
  generation 67, nor under resign, the playing average, the current learning rate or heads-only collection.
- **W (the repeat).** If VK named an arm as the next main line, that arm's gain over M is established only when
  it reads CLEAR GAIN against M again here, on new nets and new games (VK's record, "What a reading means").
- **P (the pair).** Only if VK read CLEAR GAIN on both auxiliary policy targets: training both together is
  clearly stronger than the adopted one alone.

## Lines

The roster is read from VK's decision file, not written here. **W** is the line VK's rule named as the next main
line (`next_main_line`; M when no arm gained). **C** is the line new levers fork from and are read against: VK's W
line, which is VK's M when no arm gained.

| Line | Runs when | Forks VK's line | Change against that line | Generations | Read against (at equal elapsed time) |
|---|---|---|---|---|---|
| **M** | always | M | none (control; the main line continuing) | 24 | – |
| **W** | W is not M | W | none: VK's W line continuing with its lever | 24 | M (the repeat) |
| **T** | always | C | collect: `short_value_horizons` `4,8,16,32`; train: `w_short_value` = `T_WEIGHT` at `short_value_horizon` 8 | 24 | C |
| **P** | `wave_2_adds_pair` and W is A or U | W | the other auxiliary policy target, so both are on (`w_soft` 1.0 at `soft_policy_temp` 4.0, and `w_future` 0.15) | 24 | W |
| **H** | always | C | collect: `sims` 200, `fast_sims` 32, `collect_procs` 4 | `N_H` | C |

Each line forks the named VK line's final boundary B (VK's base + 24; 375 for `VK-20261218`) with its full state
(raw net and optimizer, EMA, playing average, replay window, presentation history, opening cursor, dup sketch,
openings-seen set) into its own lineage copy under a new private directory `VN-<YYYYMMDD>` outside every bank.
Copies are new inodes; `verify` refuses a hard link to the parent or to another line. Nothing is written in the
parent. Everything a line does not change is its source line's, read from that line's sealed generation-B
manifests: lr 2.5e-4 flat, value-head multiplier 0.5, sqrt game weighting, `w_wdl`, EMA 0.996, two-generation
replay, 3,840 games a generation, Gumbel search with 16 candidates, `c_visit` 50, `c_scale` 1.0, resign on,
tablebase adjudication, heads-only forward, and the gradient probe VK switched on in every line.

**Interleave, fixed by the table alone.** After the identity collect, rounds r = 1 … 24 run generation B+r of M,
then W, T, P (those that run), in that order. H's k-th generation (k = 1 … N_H, generation B+k of H) is placed
directly after round **r = ceil(24·k / N_H)**: the round in which C has just completed that many generations.
The rounds for the registered N_H are in the amendment block; a round never holds two
generations of H, and H's last generation follows the last round. So host load, pauses and time of day fall on H
and on C about equally throughout. (`vn_checks.schedule`; tested for N_H 12, 13, 14, 24 and 4, with and without
W and P.)

The table lives once in the code: `roster`, `added_train`, `added_collect` and the constants in
[`scripts/vn_checks.py`](../../scripts/vn_checks.py), with VK's levers taken from `scripts/vk_checks.py` and every
name of #2048 taken from the learn step and the collect. `tests/test_vn.py` binds those names to their own tables.

### Choices fixed before launch

- **T: one horizon, 8 plies.** The collect stores all four registered horizons (4, 8, 16, 32) on every stored
  row, so a later run can train another horizon without recollecting; this run trains horizon 8 only.
- **T: the reused `sf_eval` head.** The term trains the net's existing three-logit `sf_eval` head
  (`value_sf_eval`), which the scratch recipe has never trained. No parameter is added, so T is a plain fork: the
  same architecture, checkpoint and averaged-tensor count as every other line.
- **T: full learning rate on that head, per-row value weight applied.** The value-head step multiplier (0.5)
  covers the `wdl` head only and is not applied to the reused head; the square-root game weight that multiplies
  the value term multiplies this term too. Both are read back every generation.
- **T: what the target is made of.** Per-ply search root values at the budget the ply was searched with (the fast
  budget on fast plies, three quarters of them), exponentially averaged from the row's ply on, with the final game
  result past the last ply. Its draw share is the net's own win/draw/loss output through search, not a rule.
- **T: its first window is mixed.** The parent stored no such target, so T's generation B+1 trains on the parent's
  generation B (rows without the target, skipped by the term and counted) beside its own B+1 (rows with it). The
  learn step accepts that and refuses only a newest generation without the target. From B+2 on both window
  generations carry it.
- **H: four collect processes, forced by memory.** At 200 searches the collector's own memory check refuses six
  processes of 128 games (about 32 GiB charged against about 26 usable); four fit (about 21 GiB). The process
  count sets the random streams: process k of K plays every K-th opening with a seed derived from K. So H's
  generation B+k draws the same 3,840 openings as C's generation B+k but splits them over four workers with other
  seeds. H is therefore not paired with C on seeds, in any generation, and differs from C in process count as well
  as in searches.
- **H: `c_scale` unchanged; the sharper target is part of the treatment.** `c_scale` stays 1.0. The target
  sharpens with visit count at fixed `c_scale`; that is not corrected. With 16 candidates a 16-search fast move
  considers 8 candidates and a 32-search one all 16, so fast moves, three quarters of the moves played, change the
  games and not only the targets.
- **H: train settings are C's.** Same games and rows a generation, same updates; only collection differs.
- **Revision boundary.** VK's generations were sealed at VK's pin, before #2048. Its train summaries carry three
  realised auxiliary weights (`w_soft`, `w_future`, `w_moves_left`) and no short-term value record; this revision
  writes four (adding `w_short_value`) and a `short_value` entry. VN reads the **parent's** boundary summary in
  the three-key form, and requires it (a parent boundary in the four-key form is not VK's), and requires **its
  own** generations to carry the four-key form with the `short_value` entry (null except on T). Collect settings
  and recorded dataclasses need no such split: the new collect field is left out of every record at its off value.
- **Pin and settings at the fork.** Generation B carries VK's pin and VK's registered settings for that line (the
  probe everywhere, the lever on W). VN accepts exactly that, for the fork boundary only, and **refuses a parent
  line whose recorded settings are not VK's registered ones** or whose lever was not live at the boundary. Every
  generation VN writes must carry VN's revision and the line's registered settings.

## Code and commands

[Supervisor](../../scripts/vn_control.py), [generation child](../../scripts/rl_vn_phase.py),
[lines, parent, fork and generation checks](../../scripts/vn_checks.py), [panel](../../scripts/vn_panel.py). They
reuse the reviewed pieces: VK's lever check (`vk_checks.levers_live`), stored-field and checkpoint readers and
panel audit; VM's boundary recipe, lineage inventory and decision comparison; the generation audit
(`tied_phase_checks.Phase` through `VlcPhase` and `VmPhase`); the admission check, the safety stop, the identity
collect, the group stop of #2040, the match arguments and the estimator.

Two shared files changed, with unchanged behaviour for every earlier run:

- `scripts/tied_phase_checks.py`: the collect audit's process count (6), searches (100 / 16) and the name of
  VTP's tied line ("T") were literals; they are now class attributes (`PROCS`, `SEARCHES`, `TIED_LINE`) with those
  values as defaults. VN's phase sets four processes and 200 / 32 for H, and sets `TIED_LINE` to none: without
  that, the audit would have expected VTP's extra tied-gate parameter in every generation of VN's line T.
- `scripts/vk_checks.py`: `lever_live(line, …)` now calls `levers_live(line, LEVERS[line], …)`, the same body
  taking the lever settings (a VN line carries more than one) and the realised-weight keys to expect.

ROOT, CPU_PY and the permit are as VK's, with these fields:

| Field | Content |
|---|---|
| run | absolute path of the new `VN-<YYYYMMDD>` directory, outside every bank, ROOT and the parent |
| bank | the scratch bank root |
| revision, native | the merge commit (with the amendment) and `native_inventory(ROOT)` |
| gpu_python | the CPython 3.10 interpreter VSC used |
| vsc | the `VSC-20261216` directory |
| parent | `{"run": "<sealed VK run>", "end_sha256": "<its end seal>", "decision": {"file": "<VK's decision.json, absolute, beside its cells>", "sha256": "<its digest>"}}` |

```sh
"$CPU_PY" -IB "$ROOT/scripts/vn_control.py" run    --permit "$PERMIT" --sha256 "$PERMIT_SHA"
"$CPU_PY" -IB "$ROOT/scripts/vn_control.py" resume --permit "$PERMIT" --sha256 "$PERMIT_SHA" --start-sha256 "$START_SHA"
"$CPU_PY" -IB "$ROOT/scripts/vn_control.py" verify --permit "$PERMIT" --sha256 "$PERMIT_SHA" --end-sha256 "$END_SHA"
```

**Parent authentication** (every `run`, `resume` and `verify`): the run is named `VK-<date>`, its end seal is the
permitted one, it is not stopped, and its start record carries VK's registered lines, levers and 24 generations.
The decision file has the permitted digest and **recounts**: VK's own `decide` is run again over the cells beside
the file, with the pilot's chosen rungs and the parent's end seal, and must equal the stored decision (floats
within 1e-9 relative). The recount re-audits every sealed VK panel and pilot cell (it hashes the cell's files and
the source net), about a minute of CPU at every `run`, `resume` and `verify`; the generation children do not do
it. So VK's panel directory, and the bank's opponent, book and reference files, must stay in place. The line `next_main_line` names must read CLEAR
GAIN (or be M). Then, for each VK line this run forks: its last generation's seal, producer pin, recipe and
outputs as VM authenticates a parent; its recorded train settings equal VK's registered settings for that line; its
collect ran 100 / 16 searches with six processes and stored no short-term value target; and its lever was live at
the boundary, read in VK's three-key form. A decision with UNREAD arms is accepted and the unread arms are copied
into the start record: an unread arm is not a gain, and whether to wait for its amendment is the coordinator's
call before the permit is written.

**At the claim**, before the permit is used and before the run directory exists:

1. `SMOKE_CONFIRMED` is true (the amendment's values are in the table).
2. Every line's train settings and collect settings (its source line's plus its own change) build, validate and are
   recorded unchanged by this revision's settings classes; the settings object holds exactly the registered lever
   values; and the dataclasses the collect would record are the parent's recorded ones with the line's own edit (T:
   the stored horizons in the game configuration; H: 200 and 32 searches). A name this revision does not know, or a
   table the learn step or the collect would refuse, refuses the claim. So does a collector that counts the causes of
   missing short-term value targets under other names than T's collect check asks for: the permit is then unused,
   where the check itself would end the run at T's first collect.
3. **The parent can feed every line's levers** (`vn_checks.parent_feeds_levers`). W, P and any line inheriting an
   auxiliary or surprise lever need what VK's claim demanded of that source line: the stored fields with a row
   flagged, and the head's parameters in the checkpoint. **T needs nothing stored in the parent** (see its first
   window above); it needs the `value_sf_eval` head's parameters in the source boundary's checkpoint, read from
   the pickle stream without torch. The supervisor prints what it found.

After exit 75 clear the cause and run `resume`: it continues at the first unsealed job in schedule order, so with
the job that was interrupted, whichever line it belongs to. `verify` recounts the run offline and prints, per line
that did not stop, its `continue_from` boundary (source VK line, the train settings it carries beyond the base
recipe, its collect change), elapsed job seconds, generations sealed and seconds lost; the roster with VK's winner;
and `first_generation_games`: a digest of generation B+1's games per line, grouped by VK source line. Lines
of one source start from the same playing average, cursor and seeds, and T's setting changes what a row stores and
not a game, so digests within a group are expected equal (T's collect adds a coverage entry to each game's record
since #2052; the digest leaves it out); H is in no group. A difference is reported, decides
nothing, and is explained in the verdict before any arm is read.

## Pre-entry identity check

VK's, unchanged: VSC's first heads-only collect repeated at the new pin after a fresh GPU gate and compared with
`VSC-20261216/0_2_T`. **Any difference stops entry.** It covers the default collect path (six processes, 100 / 16,
no stored short-term target). It does not cover T's collect setting, H's collect shape or the learn step; the
per-generation checks below are for those.

## Every lever is proven live, every generation

A line's lever is not taken from its settings. The child, before it seals a generation, and the supervisor, again
from the sealed files, read the generation's sealed collect manifest, collect statistics and train summary and
reject the generation unless they show the line's levers acting and no other line's. A rejected generation is
terminal for the run (`stopped.json`), as in VK.

| Line | Must show | Must not show |
|---|---|---|
| **T** | realised `w_short_value` = `T_WEIGHT` among four realised weights; `short_value.horizon` 8; rows with the target in the newest window generation (and in the older one, except at B+1 where the parent's rows must have none); `aux_targets.rows` agreeing with it; the per-row value weight applied and the head multiplier not applied to the head; a positive `sf_eval_loss`; a positive loss on the first batch before and after the phase; the `value_sf_eval` head's parameter norm moved; a positive trunk-gradient norm of the `short_value` term at weight `T_WEIGHT` in the probe; a held-out reading with `short_value_rows` > 0 before the phase, after it and of the averaged weights; **every stored target used**: training plus held-out rows with it equal to the collect's `short_value.rows`, and the older generation's training rows with it equal to their count in that generation's own phase. Collect: `short_value` in the collect statistics with horizons 4, 8, 16, 32 and the target stored on at least `COVERAGE_FLOOR` of the rows, with #2052's coverage counts; the stored horizons in the recorded settings and game configuration | H's searches or process count; any lever its source line does not carry |
| **H** | sealed collect manifest: `sims` 200, `fast_sims` 32, `collect_procs` 4 in the recorded settings, 200 and 32 in the recorded search configuration, four worker records with the four-process seeds and opening split, stored rows counted under the 200-search budget, simulation totals at 200 / 32. Recorded beside them: `gumbel_topk` 16 (the collect records no per-move count of candidates considered, so "16 candidates on fast moves" is the configuration, not an observation) | any short-term value record, loss column, probe term, held-out key, or stored field |
| **W** | VK's check for its lever (A, U or S), in this revision's four-key form | another auxiliary term, a surprise record it should not have, any short-term value trace, H's collect shape |
| **P** | both auxiliary terms: realised `w_soft` 1.0 and `w_future` 0.15, the soft target at temperature 4 and future rows on both window generations, both losses positive, both heads moved, both probe terms | a surprise record, any short-term value trace, H's collect shape |
| **M** | the recorded settings of VK's M (the parent recipe plus the probe) | **absence** of everything: no `aux_targets` record, no surprise record, no auxiliary loss column, only the policy and value terms in the probe, no short-term value held-out key, no stored target, 100 / 16 searches with six processes |

Every line other than H must show 100 / 16 searches with six processes; every line other than T must show no
`short_value` entry in its collect statistics. The child additionally refuses, before any collect, a train or
collect settings object that does not hold exactly the line's registered values. What was observed is stored in
the generation's row of the end seal and printed in its `health` line (`lever`, with the collect's part under
`collect`).

## Stops

VK's, plus the coverage floor on T's collects. Terminal for the whole run (exit 13): a generation the child's or the
supervisor's checks reject, **M's** false-resignation stop, the identity check, the failure caps, the budget. **Another line's
false-resignation stop ends that line only**: its later generations are skipped, the other lines continue, and it
reads UNREAD, as does every contrast read against it (if W stops, T, H and P are unread against C). **The
collect audit's bands were set at 16 / 100** (full-move share of plies, resigned share, play-through share; the
numbers are in the amendment section) and apply to H's 32 / 200 collects unchanged: an H generation outside them
is rejected, and a rejected generation is terminal for the whole run, the main line included. The smoke's 32 / 200
collect lies inside them. A T collect below the coverage floor is rejected in the same way. Resumable
(exit 75): markers (`VN-…/STOP|PAUSE`, any `<line>/loop/STOP|PAUSE`, the bank's `STOP_ALL` and
`run_VLRQ/loop/PAUSE`), signals, 30 minutes of GPU-gate refusals, the disk and memory floors. Children are stopped
only through the shared group helper of #2040. **No strength match runs during the run.** Each validated
generation prints one `health` line.

**No bulk disk work on the run's disk while VN runs**: no archiving, no copying or hashing of large trees, by any
session. Elapsed job time decides which generations are read, and VK showed that such work distorts it line by line.
The time match absorbs a drift; it cannot tell a slower lever from a disturbed disk.

## Budget, disk, openings

- **GPU**: a 16 / 100 generation takes about 5.6 to 7 minutes (VK's line M: 354.6 s); an H generation about 1.82
  times that, with the same games and rows. Jobs: 24 for each of M, T and (when they run) W and P, plus N_H for H. The job counts and
  GPU hours per roster are in the amendment block; add 5 minutes of identity collect and the CPU copies. **Wall
  budget 96 h** from the claim; expiry is terminal.
- **Disk**: keep everything. The claim requires `ΣL + 1 GiB + J × 640 MiB + 300 MiB + 10 GiB`, where ΣL is the sum
  over the run's lines of one copy of its source line's retained lineage (measured from the parent at the claim;
  VK's copies were 5.04 GiB at generation 351) and J the number of generation jobs. The figures per roster at
  5.5 GiB a copy are in the amendment block. The supervisor prints the exact figure and refuses the claim below
  it. Afterwards each dispatch needs the next job plus the 10 GiB floor.
- **Openings**: each line carries its source line's opening cursor forward on its own. M, W, T and P play the
  same openings with the same seeds in the same generation; H plays the openings of its own generation number
  with its own four-process seeds (see the choices above).

## Deciding yardstick

After the end seal, VK's Stockfish panel for this run's lines and contrasts
([`scripts/vn_panel.py`](../../scripts/vn_panel.py), tested in `tests/test_vn_panel.py`).

**Why equal time.** The control gains strength just by running, so an arm that costs more per generation must be compared
at equal GPU time; the reading at equal generations is reported beside it.

- **A reading** is four consecutive generations of one line against four of its control: block j (0–3) holds the
  j-th of the four on the opening chunks VM's block j uses, both colours, at 100 and 256 simulations: 32 cells and
  1,600 opening pairs per depth a side, **400 pairs a block**.
- **Time match, the same rule for every contrast** (`vn_panel.match_time`). Over each line's sealed generations take
  the elapsed time of the job that produced each one (`ns`; failed and interrupted attempts and gate refusals are not
  in it). **t\*** is the smaller of the arm's total and its control's total. On each side **g** is the generation,
  among B+4 … that line's last, whose cumulative elapsed time is nearest t* (a tie goes to the later one). The line
  whose total is t* is therefore read at its last four; the slower line is cut back to the same elapsed time. The
  arm's generations g−3 … g are read against the control's g−3 … g, each side with its own g, block for block.
- **The sealed end record alone makes the choice**, before any game is played: the panel derives it from the end seal
  at every action, `check` recomputes it, and the decision file records both totals, t*, both g, both cumulative
  times and the remaining gap for every contrast.
- **The remaining gap** is at most half a generation of the slower line when jobs run evenly, a few percent of t\* and
  under 1 Elo at the main line's rate. **UNREAD on time** only when it exceeds **10% of t\*** (`MATCH_TOLERANCE`), or
  when the time of a sealed job is unknown (a job recovered without a start time). To exceed 10%, the one generation
  that spans t\* must have taken a fifth of t\* by itself, or the faster line must have ended well before the slower
  line's fourth generation.
- **A contrast unread on time is known from the end seal. Read it there, before the pilot** (`vn_panel.py times`, the
  first step of the block below; it stops the block when a contrast is unread on time). Any amendment for it is
  written and registered **before the pilot is played**: the arm's equal-generation cells are still played, so after
  the panel its scores would be known to whoever chooses the generations. Such an amendment needs its own panel
  script: the registered one plans no time-matched cells for that contrast and refuses cells outside its plan. With no
  amendment by then the contrast stays UNREAD.
- **Cells played** are the union of what every reading needs, each (line, generation, depth, chunk) once: both sides
  of every time-matched contrast, and both sides of every equal-generation reading (below). The counts are in the
  amendment section. Each cell is played by `scripts/bt4_node_odds_match.py` with the arguments of a VK panel cell.
- **Pilot (held out)**: the last generation of every line (H's own last) on chunks **22 and 23** (openings
  2200–2399), by VK's rule over every line's score, starting from VM's start rungs. The book has chunks 0–23: the
  panel uses 0–15, VM's pilot 16–17, 18–19 are registered for VM2 and unused, VK's pilot 20–21. **With 22–23 the
  book's held-out pilot chunks are exhausted: the next registration must say where its pilot comes from** (the
  unused 18–19 once VM2 is formally withdrawn, a new book, or a stated reuse).
- **Estimator and bound**: VK's. Arm minus control at each depth, pooled over the four block pairs: a point and a
  standard error SE in Elo; the rule's bound is `1.96 · sqrt(SE² + 50)`, about ±21.

**Deciding contrasts, each at 256 simulations:**

| Contrast | Decides |
|---|---|
| **T − C** | T |
| **H − C** | H |
| **W − M**, when W runs | whether VK's gain is **established** (CLEAR GAIN again) |
| **P − W**, when P runs | P |

Each is time-matched: which four generations of each side it reads is fixed by the rule above.

Words, as VK's: **CLEAR GAIN** (point − bound > 0), **HARM** (point + bound < 0), **NO CLEAR GAIN** otherwise.
**UNREAD**: a cell of the arm's or of its control's four is missing; a validity band is violated (a line's mean score
at 256 outside 0.25–0.75, a block outside 0.10–0.90); the arm or its control ended on its false-resignation stop; or
on time, as above. A slower arm, or one that ends early, is not unread: equal time is a property of the reading and
not a hope about job times.

**Reported, deciding nothing:** the 100-simulation word and the plain ±1.96·SE intervals of every contrast; **every
arm against its control at equal generations** (`reported.equal_generations`: the arm's last four against the
control's nets at the same generation numbers, so last four against last four for T, W and P, and C's B+N_H−3 …
B+N_H for H; no time rule applies); and, when W runs, T, H and P against M, time-matched.

**The next main line** (`next_main_line` in the decision file), defined for every case:

1. W's gain is **established** if W − M reads CLEAR GAIN here. With no W line (no VK arm gained) there is
   nothing to establish and C is M.
2. A **candidate** is T, H or P reading CLEAR GAIN against its control. If W ran and is **not** established, a
   candidate must **also** read CLEAR GAIN against M (the reported contrast above then decides): a lever that
   only beats an unconfirmed base is not adopted on it.
3. With candidates: the one with the largest 256-simulation point against its control (all three are read
   against C; a tie goes to T, then H, then P).
4. With none: C if W is established or did not run (so W, or M), and **M if W failed to repeat**.

An adopted line goes on from its own last generation (`continue_from` in `verify`), also when the time match read it a
generation or two earlier.

If more than one candidate qualifies, the decision file lists them under `combine`. **A line that carries two
gaining levers together is a later registration**; this run adopts one line and does not assume the gains add.

**Operator reading after rounds 2, 4, 12 and 18, deciding nothing.** From the `health` lines, sum each line's `ns`
over the same rounds (H: over its generations so far, against C's at the round they follow) and write down each arm's
elapsed time over C's, with the target share of T's collects. No drift of T or H calls for an amendment. VK's one arm
past 5% read +1.6% after round 1 and +2.3% after round 4, its two registered check points, and drifted later, so the
reading goes on through the run. A single generation that took several times its line's usual job time is written down
with its cause while it can still be found.

**A `health` line with a null `ns`** is a generation whose job finished but whose start was lost with the supervisor;
it is sealed and never replayed, so the line's total stays unknown. One null on T or H leaves that arm unread on time;
**one on M leaves both unread**. Do not stop the run for it. Write down at once, from the run's own files, what bounds
the job: it began after the previous job's `done` in `jobs/`, and it ended at its own record's `done`. Register before
the pilot, and before the end seal if it can be, the amendment that says which time is used for that job.

**What a reading means.** With the widened bound a contrast reads CLEAR GAIN with no true effect about 2.5% of the
time, so the chance that at least one does is at most 2.5% times the number of deciding contrasts: **5% with M, T,
H** (two), 7.5% with W and 10% with W and P. The time match does not change this. It picks the generations from job
times, never from a score, so each contrast keeps its 2.5%; and the sum is an upper bound however the contrasts are
correlated, also now that T and H can be read against different generations of C. The equal-generation readings decide
nothing and are not in the count. With no W, nothing here repeats an earlier gain: a gain of T or H (or P) is a first
reading and counts as established only when it repeats in the next run. When W runs, W − M is a second reading of the
same two lineages on new nets and games, not an independent fork.

`W` is a clean worktree at the VN run's revision, `PY` the producer interpreter, `RUN` the sealed VN run, `END` its
end seal, `BANK` the scratch bank, `O` a directory outside the run and the bank. The block is VK's with this run's
panel script.

```bash
set -euo pipefail
: "${W:?}" "${PY:?}" "${RUN:?}" "${END:?}" "${BANK:?}" "${O:?}"
cd "$W"; [[ -z "$(git status --porcelain)" ]]; mkdir -p "$O"
P() { PYTHONPATH="$W" "$PY" scripts/vn_panel.py "$@" --run "$RUN" --bank "$BANK" --out "$O" --end-sha256 "$END"; }
cell() {  # cell <label> [rungs-json]: skip if sealed; retry a clean gate refusal; stop on any other failure
  local label=$1 rungs=${2:-} d args n k log rc
  if [[ $label == pilot_* ]]; then d="$O/pilot/$label"; else d="$O/cells/$label"; fi
  [[ -e "$d/DONE" ]] && return 0
  args=$(P argv --label "$label" ${rungs:+--rungs "$rungs"})  # a plain assignment: set -e stops on failure
  mapfile -t A <<< "$args"
  for n in $(seq 1 30); do
    k=0; while [[ -e "$O/$label.$k.log" ]]; do k=$((k + 1)); done  # never overwrite an earlier run's log
    log="$O/$label.$k.log"; rc=0
    PYTHONPATH="$W" "$PY" -Bsu scripts/bt4_node_odds_match.py "${A[@]}" > "$log" 2>&1 || rc=$?
    if (( rc == 0 )); then P seal --label "$label" ${rungs:+--rungs "$rungs"}; return 0; fi
    if (( rc == 8 )) && ! compgen -G "$d/games_*" > /dev/null && ! compgen -G "$d/settings_*" > /dev/null; then
      sleep 20; continue  # refused at the gate before any work: not an attempt
    fi
    echo "cell $label: exit $rc (log $log); left unsealed, stopping" >&2; exit 1
  done
  echo "cell $label: GPU gate refused 30 times; rerun the block later" >&2; exit 1
}
next() { P pilot | "$PY" -c "import json,sys;print(json.load(sys.stdin)['$1'].get('next',''))"; }
plan() {  # plan pilot <depth> <rung> | plan panel <rungs-json>: the registered labels, in order
  PYTHONPATH="$W" "$PY" -c "import json,sys;from pathlib import Path;from scripts import vn_panel as v
s=v._start(Path(sys.argv[1]), dict(v.START_RUNG), sys.argv[2])
rows=v.pilot_rows(s, sys.argv[4], sys.argv[5]) if sys.argv[3]=='pilot' else v.plan(s, json.loads(sys.argv[4]))
print(' '.join(r['label'] for r in rows))" "$RUN" "$END" "$@"
}
# Before any game: the time match from the end seal. A contrast unread on time stops the block here (exit 1); rerun
# with TIMES_READ=1 once its amendment, or the decision to leave it unread, is registered.
[[ -n "${TIMES_READ:-}" ]] || P times
# Pilot: play the cells of each rung `P pilot` names as "next", until both depths say "chosen".
for s in 100 256; do
  rung=$(next "$s")
  while [[ -n "$rung" ]]; do
    labels=$(plan pilot "$s" "$rung")
    for label in $labels; do cell "$label"; done
    rung=$(next "$s")
  done
done
RUNGS=$(P pilot | "$PY" -c "import json,sys;d=json.load(sys.stdin);print(json.dumps({s:d[s]['chosen'] for s in d}))")
# Panel: every registered cell (the time-matched and the equal-generation readings'), then the decision.
labels=$(plan panel "$RUNGS")
for label in $labels; do cell "$label" "$RUNGS"; done
P decide --rungs "$RUNGS" --decision-out "$O/decision.json"  # exit 1 = an arm is UNREAD, still written
```

`decide` writes `decision.json` whole or not at all; `P check --rungs "$RUNGS" --decision-out "$O/decision.json"`
recounts it. A missing cell leaves unread exactly the contrasts that read it (a cell only an equal-generation reading
needs: only that reported reading). The pilot takes about 0.2 GPU h a depth (VK's: 0.44 h for both, with four lines);
the panel's hours are in the amendment section.

## Mechanism readings (reported in the verdict, deciding nothing)

From the sealed generations, with no new measurement code:

- **T**: per generation the `sf_eval_loss`, the term's loss on the phase's first batch before and after, its
  trunk-gradient share beside the policy and value terms, the head's parameter norm at the fork and at the end,
  rows with and without the target per window generation, the mean target entropy, and on held-out rows the
  cross-entropy and target entropy (their difference is the mean KL of target to head) before, after and for the
  averaged weights. Beside them, as in every line, the held-out value NLL of the `wdl` head: whether the main
  value head improves faster on T than on C is the mechanism the hypothesis names.
- **H**: collect seconds, rows, plies and simulation totals per generation; the resignation counts; held-out
  policy CE and value NLL per generation against C at the same generation number and at the same elapsed time.
  **Target entropy is not recorded** by any sealed generation, so the sharpening the plan asks to report is not
  available from the run without new code (see deviations); the smoke's one reading is in the amendment section.
- **W, P**: VK's readings for their levers.
- All lines: the trunk-gradient share of every term, learn and collect seconds, elapsed job seconds per line.

## Recovery

**The parent VK run and its panel directory must stay in place, unchanged, until VN has ended and been
verified.** Every `run`, `resume` and `verify` re-authenticates the parent, recounts its decision and re-measures
its lineage; archiving either blocks resume and verify (not terminal: restoring the files fixes it).

A paused run resumes with the `resume` command. A terminal stop leaves every VK boundary untouched; a corrected
VN run forks the same boundaries into a new `VN-<date>` directory.

**No existing supervisor can continue a VN line.** `verify` prints a `continue_from` boundary for every line,
but VN's supervisor accepts only a VK-kind parent with VK's registered settings. The run after VN needs
acceptance of a VN parent: the run name, a line with its source and levers, its collect shape (H's four
processes and 200 / 32), and the four-key summary form at the boundary. It is built while VN runs.

## Confounds and limits

- **What the bound can show at 24 generations.** The main line gained about **+0.58 Elo a generation at 256
  simulations** over its last 104 generations
  ([VM's verdict](2026-12-17-rl-scratch-vm-main-line.md#verdict-on-2026-12-18)), so about +14 Elo over this run's
  24. The bound is about ±21: an arm must finish about 21 Elo above its control to sit at the threshold, where it
  reads CLEAR GAIN half the time, and about 30 Elo above to read it four times in five. That is an arm that
  improves about 2.5 to 3 times as fast as the main line for 24 generations. An arm with a true +10 reads CLEAR
  GAIN about one time in seven. A technique that trains "slightly faster" will read NO CLEAR GAIN here; that is
  the plan's stated choice (differences of about 8 Elo do not matter), not a finding that it does nothing.
- **Equal time and equal generations have disagreed before** (the depth arms above: +47.6 at equal generations
  against +9.0 at equal cost, at 256). Equal time decides every arm; the equal-generation reading is reported so the
  owner can weigh generations over hours. H at equal time has N_H generations of updates against C's 24, so a HARM or
  NO CLEAR GAIN at equal time with a gain at equal generations says the deeper data is better per generation and
  not per hour. For T the two readings differ by one or two generations.
- **Elapsed time is this machine's.** A lever's cost in job time includes whatever else the machine did during that
  line's jobs; interleaving spreads that over the lines, and the ban on bulk disk work (see Stops) removes the one
  disturbance VK is known to have had.
- **Equal time holds at the last of the four nets, not on average over the four**: H's nets are further apart in time
  than C's, so on average they had less of it, which costs H just under 1 Elo at the main line's rate, and T less than
  half of that in either direction (figures in the amendment section).
- **H differs from C in process count as well as in searches** (four against six, forced by memory): other
  random streams, and a different batching of positions on the GPU. No line isolates the process count.
- **T's first window** trains the new term on half a window (its own first generation) with the head starting
  from weights that had no gradient for about 375 generations; its first generations' readings describe a
  warm-up. The verdict reads four generations at or near the end only.
- **Clip statistics are inherited.** Gradient clipping (zclip) is active and its running statistics are carried
  from each source line. T adds a loss term, so its first updates are clipped against statistics formed without
  it; P likewise for its added term. The probe's shares are taken before the clip. In the smoke's one phase T's term
  raised the share of clipped steps (figures in the amendment section), so part of T's treatment is a shorter step.
- **T's target is made of this net's own search values**, three quarters of them from fast-budget searches. If
  the search value is biased the target carries the bias. The term trains an auxiliary head; the `wdl` head that
  search uses is still trained on the game result alone.
- **Shared controls.** T, H and P are all read against C, mostly on the same or neighbouring generations of it. A C
  that is unlucky on the panel moves all of them the same way; the reported contrasts against M show it when W runs.
- **W − M is not independent of VK's reading**: the same two lineages, 24 generations on.
- The snapshot term in the bound is VLR's estimate, not re-measured. The panel's Stockfish rungs and direct
  matches between scratch nets have disagreed before; the rule reads the panel only.
- **The pilot covers lines of different strength** (H after N_H generations, a possible gaining arm, M): one
  rung must hold all of them in 0.30–0.70, else the nearest-to-0.5 fallback applies and the panel's own validity
  bands decide readability per contrast.

## Deviations from the plan

- **Wave 2 and step 2 as one interleaved run sharing the control** (decided by the coordinator, to save about a
  day of GPU). The plan registers step 2 as its own two-line run (VH2: M and H) after wave 2. Here H runs beside
  T and the repeat lines and is read against the same C. The cost: more contrasts on one control (the family
  statement above), and H's elapsed time is interleaved with four other lines' instead of one.
- **N_H is fixed in advance** from the smoke's timing, with the placement rule above, instead of "the number that
  fits" discovered while running, and **every deciding contrast is time-matched** after the end seal instead of
  resting on equal job times. The plan's "equal time" within VHD's 5% (VK's rule) is not used: past 5% it left a
  contrast unread, where this rule reads both lines at the elapsed time both reached.
- **T reuses an existing head**, so there is no parameter-adding fork. The plan's arm T ("needs new row fields,
  heads and a loss") became one new row field and a loss on the never-trained `sf_eval` head (#2048). One horizon
  is trained, not several.
- **The pair line runs only on A or U.** If both auxiliary targets gained but VK named S as the next main line,
  `wave_2_adds_pair` is set and no P line runs here: the pair would have no single adopted base. That case needs
  its own registration.
- **A VK decision with UNREAD arms is accepted** (see Parent authentication). VM's supervisor demanded a written
  reason in the permit for an unread parent decision; here the unread arms are recorded and the call is the
  coordinator's.
- **Target entropy for H is not reported**: no sealed generation records it and this registration adds no
  measurement code to the collect.
- **The pilot uses the last free chunks (22–23)**; see the yardstick. As VK noted, arm VG's panel played all 24
  chunks with far older nets.
- **Every rejected generation is terminal for the run**, as in VK; only a false-resignation stop of a line other
  than M is per-line.

## Verdict on 2026-12-20

**No arm reads CLEAR GAIN; nothing is adopted; the main line stays M** (`next_main_line` M, `clear_gains`, `combine`
and `unread_arms` empty). No W line ran, so there was no gain of VK to repeat. Each arm minus M over 1,600 opening
pairs a side, with the registered bound `1.96 · sqrt(SE² + 50)`:

| Arm | Verdict | 256 simulations (deciding, vs 768 nodes) | 100 simulations (reported, vs `UCI_Elo` 2350) | Word at 100 | Generations read: arm / M | Time gap, arm minus M |
|---|---|---:|---:|---|---|---:|
| **H** (32 / 200 collection searches) | **NO CLEAR GAIN** | +15.89 [−5.08, +36.87] | −3.29 [−24.92, +18.34] | NO CLEAR GAIN | 385–388 / 394–397 | +0.28% |
| **T** (short-term value target) | **NO CLEAR GAIN** | +3.39 [−17.94, +24.73] | +13.12 [−8.03, +34.26] | NO CLEAR GAIN | 395–398 / 396–399 | −0.78% |

At equal generations (reported, deciding nothing), the arm's last four against M's nets of the same numbers:

| Arm | 256 simulations | 100 simulations | Words | Generations |
|---|---:|---:|---|---|
| H | +12.59 [−8.27, +33.45] | +4.06 [−17.77, +25.89] | NO CLEAR GAIN, both | 385–388 |
| T | +3.97 [−17.17, +25.11] | +14.85 [−6.42, +36.13] | NO CLEAR GAIN, both | 396–399 |

**The plain interval of H at 256, ±1.96·SE only, is [+0.15, +31.64] and just excludes zero. That is not the registered
rule**: it leaves out the difference between two snapshots of one line, which the bound adds on purpose. The word is NO
CLEAR GAIN.

| Line, last generation | Scores of the four at 256 | Score at 256 | W/D/L at 256 | Scores of the four at 100 | Score at 100 | W/D/L at 100 |
|---|---|---:|---|---|---:|---|
| H, 388 | 0.5631 / 0.5487 / 0.5481 / 0.5713 | 0.5578 | 1641/288/1271 | 0.6081 / 0.5863 / 0.5675 / 0.5925 | 0.5886 | 1758/251/1191 |
| M, 397 (H's control) | 0.5331 / 0.5238 / 0.5450 / 0.5387 | 0.5352 | 1561/303/1336 | 0.5631 / 0.5956 / 0.6338 / 0.5794 | 0.5930 | 1780/235/1185 |
| T, 398 | 0.5581 / 0.5619 / 0.5531 / 0.5425 | 0.5539 | 1624/297/1279 | 0.6081 / 0.5931 / 0.6062 / 0.5913 | 0.5997 | 1803/232/1165 |
| M, 399 (T's control) | 0.5312 / 0.5606 / 0.5525 / 0.5519 | 0.5491 | 1603/308/1289 | 0.6088 / 0.5906 / 0.5875 / 0.5381 | 0.5813 | 1744/232/1224 |
| M, 388 (equal generations with H) | 0.5200 / 0.5625 / 0.5244 / 0.5525 | 0.5398 | 1580/295/1325 | 0.5831 / 0.5781 / 0.5975 / 0.5731 | 0.5830 | 1738/255/1207 |
| T, 399 (equal generations with M) | 0.5719 / 0.5656 / 0.5387 / 0.5425 | 0.5547 | 1632/286/1282 | 0.6169 / 0.6119 / 0.5825 / 0.5969 | 0.6020 | 1813/227/1160 |

| Arm − M, time-matched | Block differences at 256 | SE | SD of blocks | Plain ±1.96·SE at 256 | Block differences at 100 | SE | SD of blocks | Plain ±1.96·SE at 100 |
|---|---|---:|---:|---|---|---:|---:|---|
| H | +21.0 / +17.5 / +2.2 / +22.9 | 8.03 | 9.41 | [+0.15, +31.64] | +32.2 / −6.7 / −48.1 / +9.4 | 8.47 | 33.86 | [−19.89, +13.31] |
| T | +18.8 / +0.9 / +0.4 / −6.6 | 8.27 | 10.84 | [−12.82, +19.61] | −0.5 / +1.8 / +13.5 / +37.6 | 8.15 | 17.43 | [−2.85, +29.08] |

**Pilot.** Both start rungs were in band at the first step. On openings 2200–2399 (400 games a net, last generation of
each line), M / T / H scored 0.5638 / 0.6188 / 0.5725 at 256 against n768 and 0.5763 / 0.5663 / 0.5650 at 100 against
e2350. No pilot game is in the panel.

### Elapsed time and the time match

| Line | Generations | Elapsed job time | Over M's total | Mean a generation |
|---|---:|---:|---:|---:|
| M | 24 | 9,237.3 s | – | 384.9 s |
| T | 24 | 9,538.1 s | +3.3% | 397.4 s |
| H | 13 | 8,507.7 s | −7.9% | 654.4 s |

One H generation cost 1.70 of M's, not the 1.82 that `N_H` was set from, so H ended earlier than planned (0.921 of M's
time, planned 0.986) and is read against B+19 … B+22. At 1.70 the registered rule would have given 14 generations. The
time match is what this case was written for. H's last net had 0.28% more time than M's; averaged over the four, H had
3.9% of t\* less, 0.9 of an M generation.

**Elapsed time a generation before and after the restart.** Other work, not part of this run, kept about 6 to 7 CPU
cores busy beside it after the restart (the operator's log). The generations did not get slower; every line got faster:

| Mean seconds a generation | M | T | H |
|---|---:|---:|---:|
| Before (M and T 376–390, H 376–382) | 401.4 (359–488) | 415.6 (366–587) | 698.2 (638–766) |
| After (M and T 391–399, H 383–388) | 357.4 (337–389) | 367.1 (351–391) | 603.4 (581–628) |
| Change | −10.9% | −11.7% | −13.6% |

M had slowed from 363 s (376) to 453 and 488 s (389 and 390) before the restart. The files do not say why, nor what the
CPU jobs cost; without them the later generations might have been faster still. The change fell on all three lines by
similar amounts, as the interleave intends: T over M was +3.6% before and +2.7% after, and H's mean over M's 1.74 and
1.69.

### The restart, and what the counters leave out

**The machine restarted at 17:43 on 2026-12-19, during H's generation 383.** That job had started at 17:32:12 and
written 2,969 of its 3,840 games; its last file write was at 17:40:38. The run was resumed with the registered `resume`
command at 18:01 (second attempt record 18:02:12). The resume moved the open request, the launch log and the partial
generation to `aside/01`, and generation 383 was replayed whole (606.9 s). **The replay is the same job**: all 2,969
games of the interrupted collect are in the sealed generation, record for record identical, so it was not a second
draw.

**`verify` prints two attempts, but no replay and no lost time**: `replays` 0, `replayed_jobs` [], `interrupted_ns` 0
and `lost_s` 0 for H. Two causes, read from `scripts/vn_control.py`:

- `replays` and `replayed_jobs` count only children that failed after admission. A job stopped by anything else is
  outside them by design.
- `interrupted_ns` and `lost_ns` are meant to hold the time of interrupted attempts, and here they do not. **This is a
  reporting defect.** They are summed over the end seal's job records, and a job's record is written only after its
  child has ended (`Run.job`). When the host goes down the supervisor dies with the child, no record exists, and
  `move_aside` takes the log away. An interruption by a marker or signal does leave a record and is counted. After a
  host loss the only traces are the second attempt, its `aside` list and the files there. VM's and VK's supervisors sum
  the same way. No code is changed here.

**It does not touch the verdict.** The registered time match uses the job that produced each generation; "failed and
interrupted attempts and gate refusals are not in it". So H's 8,507.7 s is the registered figure and correctly leaves
the lost work out. That work took at least 506 s (to the last file write) and at most 689 s (to the restart). Had it
been charged to H:

| Charged to H | H's total over M's | M's generations read | Time gap |
|---|---:|---|---:|
| nothing (registered) | 0.921 | 394–397 | +0.28% |
| 506 s | 0.976 | 395–398 | +1.57% |
| 689 s | 0.996 | 396–399 | −0.44% |

The match stays far inside the 10% tolerance in each case, but it would have read later nets of M (the choice changes
at 547 s). Against M's 396–399, which were played for T, H is +6.15 [−15.03, +27.33] at 256 and +5.16 [−16.13, +26.46]
at 100: the same words, with a smaller point at 256. Not all cells for 395–398 were played, so that reading does not
exist. Neither is registered and neither decides anything.

### Validity

- **Run.** `VN-20261219`, claimed 12:37:24, end seal written 20:58:11, supervisor exit 0. 61 generations of 3,840
  games; two attempts; one gate refusal (before M-397, 6.3 s and a 20 s wait); no failed or recovered job and no
  stopped line. Job time 7.66 h inside 8.35 h. Start seal sha256
  `840c0315458885e75944b373664bdc25d339ee77aba538d34966cee8bb2b8a52`, end seal
  `ae8011e86f9dd185801fb8125c9fb34b922babc7969721f7e2af7fdf2c129031`, permit `bd39de9f…87ea`.
- **`verify`** exited 0 (output sha256 `76c01c2d…35ef`).
- **Identity and forks.** The identity collect has no differences. **T's and M's first-generation games are equal**
  (`first_generation_games`, both `3c92e78f…86f0`), so T changed what a row stores and not a game. H is in no group.
- **T's coverage.** The target is on every stored row in all 24 generations (share 1.0; 68,592 to 71,789 rows), with no
  gap of any cause; the floor was 0.99.
- **Levers.** Every generation passed its check in the child and in the supervisor.
- **Wrong resignations** among the games played through (stop: Wilson lower bound above 2.5%), with each line's largest
  bound: M 89 of 6,612 (1.11%), T 85 of 6,545 (1.24%), H 28 of 3,564 (0.57%).
- **Panel.** The operator's block is byte-identical to the registered one (sha256 `4b2073ee…6f8e`). It ran once,
  21:07–05:21, exit 0; decision sha256 `35f7a3fdf839a3616ee1a2920196d8da5bdec0b5aa3add7662b720864a284988`. All 192
  panel cells and 12 pilot cells are sealed. One pilot cell was refused twice at the GPU gate before any work; no cell
  was replayed. 38,400 panel games, all finished (22,570 by the rules, 15,830 by tablebase). Match time 2.70 h (100)
  and 4.43 h (256), 40% over the 5.1 h budgeted for the two, and 0.37 h for the pilot. Both players search a fixed
  number of nodes, so a slower clock does not change their budgets.
- **Recount.** A separate recount for this verdict, from the game files only with the estimator re-implemented, gives
  every point, SE, bound, interval, block difference and block SD of the four contrasts in the decision file exactly.

### Deviations during the run

- **The restart and the replay**, above. The resume was started from outside the coordinating session, with the
  registered command.
- **Unrelated CPU work ran beside the run** after the restart, above. The operator's log records no bulk copy on the
  run's disk during the run.
- **Operator readings**: those after rounds 2, 4 and 12 are in the operator's log, for T as elapsed time over M's
  (+0.2%, +2.0%, +2.6%) and for H only as the cost of one generation over M's (+75.5% at round 2, +84.2% at round 12,
  when five were done). None is there for round 18; from the end seal T is at +3.3%. H's elapsed time over M's, from
  the end seal after its 1st, 2nd, 6th and 9th generations, which follow rounds 2, 4, 12 and 17 (none follows round
  18), is 0.866 / 0.949 / 0.905 / 0.904. No reading would have called for anything.
- **The registration is wrong on one point: target entropy is recorded.** It says that no sealed generation holds it.
  Every collect's `stats.json` has `target_entropy`, so the sharpening of H's target is reported below.

### Mechanism readings (deciding nothing)

**T. The term was trained every generation; a better main value head is not seen.**

| Held-out rows of T's newest generation | 376 | 377 | 381 | 387 | 393 | 399 | Mean of 377–399 | Last 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Short-value CE before the phase | 1.099 | 0.756 | 0.771 | 0.793 | 0.771 | 0.772 | 0.773 | 0.771 |
| CE after the phase | 0.752 | 0.753 | 0.774 | 0.801 | 0.759 | 0.767 | 0.772 | 0.770 |
| CE of the averaged weights | 0.854 | 0.765 | 0.768 | 0.787 | 0.758 | 0.763 | 0.767 | 0.764 |
| Target entropy (the floor of the CE) | 0.676 | 0.682 | 0.700 | 0.717 | 0.699 | 0.704 | 0.703 | 0.702 |
| KL of target to head, averaged weights | 0.179 | 0.083 | 0.068 | 0.070 | 0.058 | 0.059 | 0.065 | 0.061 |

- Most of the head's learning is in its first phase. After that the KL falls slowly. The head's parameter norm rose
  from 9.25 to 21.89 and was still rising. The training loss of the term was 0.777 / 0.753 / 0.754 at 376 / 387 / 399;
  on the phase's first batch it went from 1.061 to 0.733 in generation 376 and from 0.754 to 0.744 in 399.
- The term's mean share of the trunk gradient was 0.127 before the phase and 0.113 after it (SD 0.07; policy 0.710 and
  0.738, value 0.163 and 0.148). Its gradient norm over the value term's after the phase had median 0.64 and ran from
  0.17 to 2.60, so the second smoke's 1.73 was inside the scatter and not a trend. The value term's share was lower
  than on M, paired by generation: −0.022 ± 0.018 before and −0.040 ± 0.018 after (one standard error). A third term
  lowers the other two shares by arithmetic alone; counted over policy and value only, T minus M is +0.005 ± 0.022 and
  −0.019 ± 0.021, so no shift between those two is resolved.
- The adaptive clip cut 6.8% of T's steps, 5.5% of M's and 5.9% of H's.
- **Held-out value NLL of the `wdl` head, T minus M: −0.005 ± 0.011.** The mechanism the hypothesis names, a main value
  head that improves faster, is not resolved. Policy CE: −0.012 ± 0.007.

**H. The target is sharper, as expected.**

| Mean over the line's collects | M | T | H |
|---|---:|---:|---:|
| Entropy of the policy target (full rows) | 0.186 | 0.188 | 0.136 |
| KL of target to prior | 1.107 | 1.100 | 1.350 |
| Entropy of the prior | 1.239 | 1.235 | 1.391 |
| Target's top move is the prior's | 0.564 | 0.566 | 0.500 |
| Simulations a generation, millions | 10.37 | 10.44 | 20.80 |
| Rows / plies a game | 69,875 / 88.7 | 70,288 / 89.2 | 70,099 / 88.8 |

H's prior became less sharp as it trained: entropy 1.238 in its first collect, 1.411 in its last.

| Mean a generation | Held-out EMA policy CE, all / last 8 | Held-out EMA value NLL, all / last 8 | Probe KL | Updates | Collect s | Timed updates s | Whole job s |
|---|---|---|---:|---:|---:|---:|---:|
| M | 1.293 / 1.287 | 0.769 / 0.767 | 0.035 | 259.9 | 282.1 | 34.6 | 384.9 |
| T | 1.281 / 1.298 | 0.764 / 0.768 | 0.033 | 261.5 | 291.0 | 35.8 | 397.4 |
| H | 1.473 / 1.460 | 0.753 / 0.759 | 0.035 | 260.9 | 545.1 | 37.8 | 654.4 |

H's policy CE is 0.177 ± 0.011 above M's at the same generation number, in 13 of 13, and its value NLL −0.018 ± 0.017.
At the time-matched fours: CE 1.454 against 1.289, NLL 0.743 against 0.782. These losses are measured on each line's
own new games, and H's policy loss against its own 200-search target, so none of this is a comparison on common
positions or a sign that H's policy is worse.

### What this shows, and what it does not

- **The absence of a clear gain is not evidence of no effect.** The bound is about ±21 Elo, and the registration said
  that a technique that trains slightly faster would read this way.
- **H** is open. At 256 the interval allows anything from −5 to +37. If H's true gain were exactly its point, this
  design would read CLEAR GAIN about one time in three. The point also depends on which of M's nets it is read against:
  against M's 396–399, two generations later, it is +6.15 [−15.03, +27.33] (not registered; see [the
  restart](#the-restart-and-what-the-counters-leave-out)). At 100 the point is −3.3 and its four blocks spread over 80
  Elo (SD 34, against about 17 expected from the openings alone), so the two depths do not support each other. The
  earlier depth arms also read positive at 256, on full moves only and without a verdict at equal cost (+9.0). That is
  context and not a second reading of this arm.
- **T** is unresolved around zero at 256. A gain above about +25 is outside the interval at 256, and above about +34 at
  100.
- **Deeper data is not shown better per generation either**: at equal generations H reads NO CLEAR GAIN as well.
- **Pace of line M, observation only.** VK's panel played M's 372–375 on the same openings at the same rungs. M's
  396–399 minus those is +10.2 [−10.9, +31.2] at 256 and +10.8 [−10.3, +31.8] at 100 with the registered bound, about
  +0.4 Elo a generation; both include zero. Not registered, and it decides nothing.

**Limits.** One run, one seed and one fork a line. T was tried at one weight and one horizon, on a reused head, for 24
generations. H differs from M in the number of collect processes as well as in searches, and had 13 generations of
updates. Both arms are read against line M, with different nets of it in each block. Stockfish at these two settings is
the only opponent, no direct match between the lines was played, and the two depths use different opponents, so their
Elo figures are not on one scale. The snapshot term in the bound is an earlier run's estimate.

**What follows.** The main line is M's generation-399 boundary, with the recipe unchanged: 16 / 100 collection searches
and no short-term value term. In the [plan](2026-12-18-rl-scratch-katago-arms-then-depth-plan.md), step 2 is read and
did not adopt the deeper collection, which is the first of the two conditions for building a PUCT collector (step 3b).
The run after this one needs its own registration, a supervisor that accepts a VN parent, and a stated source for its
pilot openings (see [Recovery](#recovery) and the [yardstick](#deciding-yardstick)). The counter defect above should be
fixed in the supervisor that run uses.

Evidence: `operations/VN-20261219/` (`start.json`, `end.json`, `attempts/`, `aside/01/`, `jobs/`, each generation's
manifests and statistics), `operations/VN-20261219-panel/` (`decision.json`, `cells/`, `pilot/`, the cell logs) and
`operations/VN-job/` (`driver.log`, `resume1.log`, `verify1.log`, `chain2.log`, `panel_block.sh`, `panel.log`). The
coordinating session's operator log, which is kept outside these directories and is not published, is the only source
for the CPU work beside the run, the absence of a bulk copy, the operator readings and who started the resume.
