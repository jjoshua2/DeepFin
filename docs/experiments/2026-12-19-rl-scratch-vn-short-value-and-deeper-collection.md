# 2026-12-19 · VN · Do a short-term value target or doubled collection searches clearly help the scratch main line, and does VK's gain repeat?

**Registration, before any GPU work. Not launched.** Nothing is launched by this record; a coordinator who did not
write it reviews, merges and starts it. It follows [VK](2026-12-18-rl-scratch-vk-katago-arms.md) and implements,
in one interleaved run, wave 2 of step 1 and step 2 of the
[plan](2026-12-18-rl-scratch-katago-arms-then-depth-plan.md). It is also what VK's Recovery section says is
missing: a supervisor that accepts a sealed VK run as parent. Mechanics are VK's; where this run differs from VK or
from the plan it is listed under [Deviations from the plan](#deviations-from-the-plan).

**Two constants are provisional and the run cannot start on them.** `T_WEIGHT` (the short-term value term's
weight) and `N_H` (the generations of the deeper-collection line) are named constants in
[`scripts/vn_checks.py`](../../scripts/vn_checks.py). The coordinator's pre-launch GPU smoke fixes both. Their
provisional values, and every figure in this record that follows from them, are in one place: the
[Pre-launch amendment](#pre-launch-amendment) block below. Until a dated amendment sets `SMOKE_CONFIRMED` the claim
refuses (`vn_control.claim`, before the permit is used and before the run directory exists).

## Pre-launch amendment

**Not yet made.** The amendment is one commit, dated in this section, that edits exactly three marked blocks
("PRE-LAUNCH AMENDMENT BLOCK"): the table in `scripts/vn_checks.py`, its copy in `tests/test_vn.py`, and the table
below, and adds the smoke's observations under it. `tests/test_vn_record.py` recomputes every row of this table from the
code's table and fails if any of the three disagree. No other sentence of this record states a value that depends
on `T_WEIGHT` or `N_H`: the lines table, the interleave rule, the budget and the panel cells refer here.

<!-- PRE-LAUNCH AMENDMENT BLOCK (3 of 3: the record) -->

| Quantity | Value |
|---|---|
| `T_WEIGHT` | 0.25 |
| `N_H` | 13 |
| `SMOKE_CONFIRMED` | False |
| H's generations follow rounds | 2, 4, 6, 8, 10, 12, 13, 15, 17, 19, 21, 23, 24 |
| H's generations | B+1 … B+13 |
| H's own last four (panel) | B+10 … B+13 |
| Generation jobs (M, T, H / with W / with W and P) | 61 / 85 / 109 |
| GPU hours (same three rosters) | 6.8–8.5 / 9.0–11.3 / 11.3–14.1 |
| Claim disk at 5.5 GiB a lineage copy, GiB (same three rosters) | 66 / 86 / 107 |
| H's elapsed time over C's at r = 1.9 | 1.029 |

<!-- END OF THE PRE-LAUNCH AMENDMENT BLOCK -->

**How `N_H` is chosen.** r is the whole-job seconds of one 32 / 200 generation over one 16 / 100 generation
(the `ns` of the `health` line: the child's start-up, gate, collect and learn, not collect seconds alone), measured
in the smoke. `N_H = floor(24 / r)`, so that H normally ends at or just under C's total elapsed time; it must lie
in 4 … 24 (`vn_checks.valid_n_h`: the schedule, and so the claim, refuses any other value, and the panel plans
exactly that set). At the plan's estimate of r = 1.9 the rule gives 12. H's deciding contrast is time-matched (see the yardstick), so a drift of r does not make H unread:
it moves which generations of C it is read against.

**What the smoke must show before the amendment** (the three cases no test in this PR runs end to end):

1. T's generation B+1 on a real parent generation B: the mixed first window (rows without the target from the
   parent beside rows with it), with a positive `short_value` probe term, first-batch loss, held-out rows and the
   head's norm moved. No end-to-end test covers this window; the synthetic tests cover its records and #2048's
   test covers the loader.
2. T's generation B+2: both window generations with the target.
3. One H generation at 32 / 200 with four processes: the collector's memory check passes, `buffer_full_flushes`
   0, and **its game numbers lie inside the collect audit's bands**, which were set at 16 / 100: stored rows over
   plies after the book 0.235–0.265 (the full-move share), resigned games 15–90% of all games, played-through
   games 6–14% of the triggered ones. A generation outside them is terminal for the whole run (see Stops), so the
   smoke's collect is read against them before the claim; if deeper search moves a share out of its band, the
   band is a registered change in the amendment, not a surprise in round 2.

**Launch dependency.** The parent is run `VK-20261218` once it has ended (exit 0), been verified, and been read on
its own panel: VN needs VK's end seal and VK's written decision file. VN needs a pin that contains this record's PR
(and so #2048, the short-term value lever).

## Hypotheses

The gap to close is hundreds of Elo, so the run is sized to show a clear gain, not to rank small ones.

- **T (short-term value target).** Training a value head on an exponentially weighted average of the game's own
  search values over the next plies (horizon 8) gives the trunk a lower-variance value signal than the game result
  alone and yields a clearly stronger net after 24 generations. KataGo's own claim for short-term value targets is
  modest: nets "train slightly faster", without a number, on Go, under PUCT. A slightly faster training is below
  what this run can show (see [Confounds and limits](#confounds-and-limits)); the hypothesis is that the effect
  here is clearly larger, and NO CLEAR GAIN is the expected reading if it is what KataGo reports.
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

| Line | Runs when | Forks VK's line | Change against that line | Generations | Read against |
|---|---|---|---|---|---|
| **M** | always | M | none (control; the main line continuing) | 24 | – |
| **W** | W is not M | W | none: VK's W line continuing with its lever | 24 | M (the repeat) |
| **T** | always | C | collect: `short_value_horizons` `4,8,16,32`; train: `w_short_value` = `T_WEIGHT` at `short_value_horizon` 8 | 24 | C |
| **P** | `wave_2_adds_pair` and W is A or U | W | the other auxiliary policy target, so both are on (`w_soft` 1.0 at `soft_policy_temp` 4.0, and `w_future` 0.15) | 24 | W |
| **H** | always | C | collect: `sims` 200, `fast_sims` 32, `collect_procs` 4 | `N_H` | C, time-matched |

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
2. Every line's train settings and collect settings (its source line's plus its own change) build, validate and
   are recorded unchanged by this revision's settings classes; the settings object holds exactly the registered
   lever values; and the dataclasses the collect would record are the parent's recorded ones with the line's own
   edit (T: the stored horizons in the game configuration; H: 200 and 32 searches). A name this revision does not
   know, or a table the learn step or the collect would refuse, refuses the claim.
3. **The parent can feed every line's levers** (`vn_checks.parent_feeds_levers`). W, P and any line inheriting an
   auxiliary or surprise lever need what VK's claim demanded of that source line: the stored fields with a row
   flagged, and the head's parameters in the checkpoint. **T needs nothing stored in the parent** (see its first
   window above); it needs the `value_sf_eval` head's parameters in the source boundary's checkpoint, read from
   the pickle stream without torch. The supervisor prints what it found.

After exit 75 clear the cause and run `resume`: it continues at the first unsealed job in schedule order, so with
the job that was interrupted, whichever line it belongs to. `verify` recounts the run offline and prints, per line
that did not stop, its `continue_from` boundary (source VK line, the train settings it carries beyond the base
recipe, its collect change), elapsed job seconds, generations sealed and seconds lost; the roster with VK's winner;
and `first_generation_games`: the digest of generation B+1's games file per line, grouped by VK source line. Lines
of one source start from the same playing average, cursor and seeds, and T's setting changes what a row stores and
not a game, so digests within a group are expected equal; H is in no group. A difference is reported, decides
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
| **T** | realised `w_short_value` = `T_WEIGHT` among four realised weights; `short_value.horizon` 8; rows with the target in the newest window generation (and in the older one, except at B+1 where the parent's rows must have none); `aux_targets.rows` agreeing with it; the per-row value weight applied and the head multiplier not applied to the head; a positive `sf_eval_loss`; a positive loss on the first batch before and after the phase; the `value_sf_eval` head's parameter norm moved; a positive trunk-gradient norm of the `short_value` term at weight `T_WEIGHT` in the probe; a held-out reading with `short_value_rows` > 0 before the phase, after it and of the averaged weights. Collect: `short_value` in the collect statistics with horizons 4, 8, 16, 32 and the target stored on rows; the stored horizons in the recorded settings and game configuration | H's searches or process count; any lever its source line does not carry |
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

VK's, nothing new. Terminal for the whole run (exit 13): a generation the child's or the supervisor's checks
reject, **M's** false-resignation stop, the identity check, the failure caps, the budget. **Another line's
false-resignation stop ends that line only**: its later generations are skipped, the other lines continue, and it
reads UNREAD, as does every contrast read against it (if W stops, T, H and P are unread against C). **The
collect audit's bands were set at 16 / 100** (full-move share of plies, resigned share, play-through share; the
numbers are in the amendment section) and apply to H's 32 / 200 collects unchanged: an H generation outside them
is rejected, and a rejected generation is terminal for the whole run, the main line included. Resumable
(exit 75): markers (`VN-…/STOP|PAUSE`, any `<line>/loop/STOP|PAUSE`, the bank's `STOP_ALL` and
`run_VLRQ/loop/PAUSE`), signals, 30 minutes of GPU-gate refusals, the disk and memory floors. Children are stopped
only through the shared group helper of #2040. **No strength match runs during the run.** Each validated
generation prints one `health` line.

## Budget, disk, openings

- **GPU**: a 16 / 100 generation takes about 5.6 to 7 minutes; an H generation about 1.9 times that, with the
  same games and rows. Jobs: 24 for each of M, T and (when they run) W and P, plus N_H for H. The job counts and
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

- **Cells**: for each line its **own** last four playing averages: B+21 … B+24 for M, W, T, P and
  B+N_H−3 … B+N_H for H. Block j (0–3) holds the line's generation `last − 3 + j` on the opening chunks VM's block
  j uses, both colours, at 100 and 256 simulations: 32 cells and 1,600 opening pairs per depth for each line,
  **400 pairs a block**. Beside them, cells of C for H's two readings, block for block on the same chunks: its
  **time-matched** generations g*−3 … g* (below) and its generations at H's own numbers B+N_H−3 … B+N_H (the
  equal-generation reading); when W runs, also M's time-matched generations (H against M). Each cell is listed
  once: time-matched cells that are C's own last four (g* = B+24) or its equal-generation cells (g* = B+N_H) add
  nothing. So 32 cells a line plus 32 to 64 of C, plus up to 32 of M when W runs: 128 to 160 cells for M, T, H;
  160 to 224 with W; 192 to 256 with W and P. Each cell is played by `scripts/bt4_node_odds_match.py` with the
  arguments of a VK panel cell.
- **Time match for H** (`vn_panel.match_time`, deterministic from the sealed run and recomputed by `check`):
  take H's total elapsed job time (the sum of `ns` over the jobs that produced its sealed generations) and the
  control's cumulative elapsed job time after each of its generations B+4 … B+24. **g\*** is the generation whose
  cumulative time is nearest H's total (a tie goes to the later generation). H's last four generations are read
  against the control's generations g*−3 … g*. The decision records g*, both totals and the remaining gap.
- **Pilot (held out)**: the last generation of every line (H's own last) on chunks **22 and 23** (openings
  2200–2399), by VK's rule over every line's score, starting from VM's start rungs. The book has chunks 0–23: the
  panel uses 0–15, VM's pilot 16–17, 18–19 are registered for VM2 and unused, VK's pilot 20–21. **With 22–23 the
  book's held-out pilot chunks are exhausted: the next registration must say where its pilot comes from** (the
  unused 18–19 once VM2 is formally withdrawn, a new book, or a stated reuse).
- **Estimator and bound**: VK's. Arm minus control at each depth, pooled over the four block pairs: a point and a
  standard error SE in Elo; the rule's bound is `1.96 · sqrt(SE² + 50)`, about ±21.

**Deciding contrasts, each at 256 simulations:**

| Contrast | Arm's cells | Control's cells | Decides |
|---|---|---|---|
| **W − M** | W's last four | M's last four | whether VK's gain is **established** (CLEAR GAIN again) |
| **T − C** | T's last four | C's last four | T |
| **H − C, time-matched** | H's last four (B+N_H−3 … B+N_H) | C's generations g*−3 … g* | H |
| **P − W** | P's last four | W's last four | P |

Words, as VK's: **CLEAR GAIN** (point − bound > 0), **HARM** (point + bound < 0), **NO CLEAR GAIN** otherwise.
**UNREAD**: a cell of the arm or of its control is missing; a validity band is violated (a line's mean score at
256 outside 0.25–0.75, a block outside 0.10–0.90); the arm or its control ended on its false-resignation stop; or
for W, T and P, the arm's cumulative elapsed job time differs from its control's by more than 5% or is unknown.
**H is UNREAD on time only when its total exceeds C's whole 24-generation total by more than 5%** (no generation
of C matches it; that needs its own registered amendment) or a job time is unknown. An H that ends under C's
total, by one generation's step or by half the run, is matched to an earlier generation of C and read. That is
what makes "equal time" a property of the reading and not a hope about N_H: H's elapsed time moves in steps of
1/N_H (about 8% at the expected counts), which a 5% rule against C's last four could not hold.

**Reported, deciding nothing:** the 100-simulation word and the plain ±1.96·SE intervals of every contrast;
**H against C at equal generations** (H's last four against C's nets at the same generation numbers; no time rule
applies); and, when W runs, T, H and P against M (H time-matched against M).

**The next main line** (`next_main_line` in the decision file), defined for every case:

1. W's gain is **established** if W − M reads CLEAR GAIN here. With no W line (no VK arm gained) there is
   nothing to establish and C is M.
2. A **candidate** is T, H or P reading CLEAR GAIN against its control. If W ran and is **not** established, a
   candidate must **also** read CLEAR GAIN against M (the reported contrast above then decides): a lever that
   only beats an unconfirmed base is not adopted on it.
3. With candidates: the one with the largest 256-simulation point against its control (all three are read
   against C; a tie goes to T, then H, then P).
4. With none: C if W is established or did not run (so W, or M), and **M if W failed to repeat**.

If more than one candidate qualifies, the decision file lists them under `combine`. **A line that carries two
gaining levers together is a later registration**; this run adopts one line and does not assume the gains add.

**Operator step after round 2 and round 4.** When H's first and second generations have validated, read `ns`
from the `health` lines and project `N_H × mean(ns of H)` against `24 × mean(ns of C)`. With the time match this
is a report, not an emergency: H under C's total is matched to an earlier generation. Only a projection more than
5% over C's total needs an amendment, written and registered on main while the run continues and before the end
seal. The same projection is made for T against C, where the 5% rule on the last four applies as in VK.

**What a reading means.** Up to four deciding contrasts share controls. With the widened bound a contrast reads
CLEAR GAIN with no true effect about 2.5% of the time, so the chance that at least one does is at most about 5%
with M, T, H, 7.5% with W and 10% with W and P (upper bounds: the contrasts sharing C are positively correlated).
W − M is a second reading of the same two lineages on new nets and games, not an independent fork. A gain of T, H
or P is a first reading and counts as established only when it repeats in the next run.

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
# Panel: every registered cell (the lines' own and C's equal-generation cells), then the decision.
labels=$(plan panel "$RUNGS")
for label in $labels; do cell "$label" "$RUNGS"; done
P decide --rungs "$RUNGS" --decision-out "$O/decision.json"  # exit 1 = an arm is UNREAD, still written
```

`decide` writes `decision.json` whole or not at all; `P check --rungs "$RUNGS" --decision-out "$O/decision.json"`
recounts it. A missing cell leaves unread exactly the contrasts that read it (a missing equal-generation cell
only the reported reading). Matches use VM's rates: about 0.2 GPU h per depth for the pilot and about 0.02 GPU h a
cell, so 2.5 to 5 h for 128 to 256 cells.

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
  available without new code (see deviations).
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
  against +9.0 at equal cost, at 256). Equal time decides H; the equal-generation reading is reported so the owner
  can weigh generations over hours. H at equal time has N_H generations of updates against C's 24, so a HARM or
  NO CLEAR GAIN at equal time with a gain at equal generations says the deeper data is better per generation and
  not per hour.
- **H differs from C in process count as well as in searches** (four against six, forced by memory): other
  random streams, and a different batching of positions on the GPU. No line isolates the process count.
- **T's first window** trains the new term on half a window (its own first generation) with the head starting
  from weights that had no gradient for about 375 generations; its first generations' readings describe a
  warm-up. The verdict reads the last four generations only.
- **Clip statistics are inherited.** Gradient clipping (zclip) is active and its running statistics are carried
  from each source line. T adds a loss term, so its first updates are clipped against statistics formed without
  it; P likewise for its added term. The probe's shares are taken before the clip. The clip rate is not recorded.
- **T's target is made of this net's own search values**, three quarters of them from fast-budget searches. If
  the search value is biased the target carries the bias. The term trains an auxiliary head; the `wdl` head that
  search uses is still trained on the game result alone.
- **Shared controls.** T, H and P are all read against C. A C that is unlucky on the panel moves all three the
  same way; the reported contrasts against M show it when W runs.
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
  fits" discovered while running, and **H's deciding contrast is time-matched** after the end seal instead of
  resting on N_H being right: H's last four against the four generations of C ending at the one whose cumulative
  elapsed time is nearest H's total. The plan's "equal time" within VHD's 5% is kept only as the upper limit
  (H more than 5% over C's whole total is UNREAD).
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
