# 2026-12-17 · VLC · Does a lower learning rate, or a lower value-loss weight, help the scratch main line after Q247?

**Stopped on 2026-12-17 by the owner's decision, before any match. No verdict; replaced by
[VLW](2026-12-17-rl-scratch-vlw-value-loss-weight.md).** The owner postponed the learning-rate cut while the current
settings still gain, and kept only the value-loss-weight question. The run launched at 16:12 (pin `676ae9942`),
passed its identity check, and was stopped about 15 minutes in. L was never evaluated. The registration follows.

**Registration, before any GPU work.** One private continuation of Q247 in three lines. Nothing is launched by this
record. A coordinator who did not write it reviews, merges and starts it.

## Hypotheses

- **L (learning rate).** [VLR](2026-12-14-rl-scratch-gumbel-vlr-learning-rate-lines.md) found that halving the rate
  (5e-4 to 2.5e-4) helped at both depths. A further cut to 1e-4 may help again over 24 generations.
- **W (value-loss weight, owner's arm).** Lowering `w_wdl` from 0.25 to 0.1 may help. Under NAdamW a loss weight
  mostly changes the mix of value and policy gradient reaching the shared trunk, not the value head's own step: the
  head's parameters are reached only by the value loss, and Adam normalises each parameter's step by its own gradient
  scale (`simple_rl/learn.py`, the `value_head_lr_mult` comment; the head's step is set by the multiplier instead).
  So W tests the trunk's value/policy balance, not a slower head.

The value head runs at half the trunk rate in all lines (owner decision), and all lines take the weighting chosen by
today's [VGM match](2026-12-17-rl-scratch-sqrt-weighting-match.md).

**Earlier evidence on `w_wdl` 0.1 against 0.25 (checked at source).**

- *For 0.1, held-out loss only.* Generation-8 shadow retrains of arm K (bank `run_K_vw*.log`, 2026-12-07; table in
  the [arm V record](2026-12-07-rl-scratch-gumbel-value-head-arm-v.md)): held-out value NLL 0.656 at 0.1 against
  0.663 at 0.25, policy CE 1.983 against 1.984 (manifests `g0008_wdl010` / `g0008_wdl025`, read from the archived
  `run_K_vw` tar, digests matching its member list: 0.6558 / 0.6633 and 1.9826 / 1.9839 over 4,159 held-out rows;
  `realised_w_wdl` 0.1 / 0.25). One phase, no games played; held-out loss does not judge strength.
- *Against 0.1, in games.* Generation-15 shadows in the same record, each against K15's update-125 snapshot (400
  games at 100 sims; the figures match `run_K_stab.log`): `w_wdl` 0.1 alone +20.9 [−12.2, +54.3] against 0.25
  alone +65.9 [+32.2, +100.9], the record's paired z 1.85 for 0.25. With the head multiplier also moved, both at 0.1 +46.3 against both at 0.25 +63.2. One phase of
  a line that then collapsed, before averaging was adopted.
- The [VA27 optimizer sweep 2](2026-12-10-rl-scratch-gumbel-va27-optimizer-sweep2.md) states that 0.1 was never
  tested on VA. No run has played 0.1 against 0.25 over generations.

## Lines

All three lines fork Q247 (`run_VLRQ/loop/gen_0247`, playing average
`591c7a755dad64011c6d8cefb66dd172dde899a9fe78d67a6400cec932c9f4a5`) into a new private directory
`VLC-<date>` outside the bank. Each gets N = 24 generations, in the fixed order M248, L248, W248, M249, … W271.

| | M | L | W |
|---|---|---|---|
| lr (both optimizer groups, scheduler bases, floor) | 2.5e-4 | 1e-4 | 2.5e-4 |
| value head effective lr (multiplier 0.5) | 1.25e-4 | 5e-5 | 1.25e-4 |
| value-loss weight `w_wdl` | 0.25 | 0.25 | **0.1** |
| optimizer at the fork | continued, nothing re-applied | continued, rate re-applied once (`--reapply-optimizer-hparams`) | as M |

M is the matched control of both L and W. Common to all: Q247's sealed recipe (NAdamW flat, EMA 0.996, 3,840 games per generation, 100/16
simulations, stored share 0.25, two-generation replay, resign on, six processes, threefold, same opening cursor and
seeds), plus three owner-decided changes against Q247: value-head multiplier **0.5** (was 0.25), value game weighting
**`sqrt`** (VGM read ADOPT and the owner adopted it, #2029) and the heads-only collect forward (`search_heads_only`,
[VSC](2026-12-16-rl-scratch-collect-heads.md)). The weighting is a permit field: only `sqrt` is accepted, bound to
VGM's evidence file by digest.

The fork carries the optimizer as VLR's did: the restore brings back NAdam's moments and the flat scheduler at 2.5e-4,
then L's re-application rescales both groups, the scheduler's `base_lrs` and `_last_lr`, and sets the floor
(`eta_min`) to 1e-4. The multiplier is a step hook installed after every restore, so 0.5 applies to the restored
optimizer with no state change. A CPU rehearsal on Q247's real trainer checkpoint confirmed all of this (see the PR):
L's groups, bases and floor read 1e-4 and the head 5e-5; one identical synthetic step moved L's trunk and head 0.400
times as far as M's; M's head moved 2.000 times as far as at Q's 0.25, trunk unchanged. W's weight is checked per
generation from the trainer's own loss arguments (`summary.realised_w_wdl` must equal 0.1; a mutant that checks a
constant 0.25 instead is caught by `tests/test_vlc.py`).

## Code and commands

[Supervisor](../../scripts/vlc_control.py), [generation child](../../scripts/rl_vlc_phase.py),
[generation checks and forks](../../scripts/vlc_checks.py), [cells](https://github.com/jjoshua2/DeepFin/blob/676ae9942/scripts/vlc_matches.py) (removed later),
[calibration](../../scripts/vlc_calibration.py). They reuse VTP's
generation audit (`tied_phase_checks.Phase`), admission check, safety stop, fork inventory, match arguments and
estimator; VTP's behaviour is unchanged.

ROOT is a clean detached worktree at this PR's merge commit with all six native modules built for both CPython 3.10
(producer) and 3.13 (CPU), verified as VTP's were (`scripts.tied_control.native_inventory(ROOT)`). CPU_PY is CPython
3.13 with CPU-only PyTorch. PERMIT is a private JSON file with exactly these fields:

| Field | Content |
|---|---|
| run | absolute path of the new `VLC-<YYYYMMDD>` directory, outside the bank and ROOT |
| bank | the bank root |
| revision, native | the merge commit and `native_inventory(ROOT)` |
| gpu_python | the CPython 3.10 interpreter VSC used (torch 2.10.0+cu128; the identity check compares the stack) |
| weighting | `sqrt` (the only accepted value) |
| weighting_evidence | `{"file": <VGM verdict evidence>, "sha256": <its digest>}` |
| vsc | the `VSC-20261216` directory (its `end.json` must hash to VSC's end seal) |

```sh
"$CPU_PY" -IB "$ROOT/scripts/vlc_control.py" run --permit "$PERMIT" --sha256 "$PERMIT_SHA"
```

Keep START_SHA, the SHA-256 of `<run>/start.json`, outside the run. After exit 75 (a resumable stop), clear its cause
and resume at the first unsealed job:

```sh
"$CPU_PY" -IB "$ROOT/scripts/vlc_control.py" resume --permit "$PERMIT" --sha256 "$PERMIT_SHA" --start-sha256 "$START_SHA"
```

After exit 0 keep END_SHA, printed by the supervisor. The only deciding command is

```sh
"$CPU_PY" -IB "$ROOT/scripts/vlc_control.py" verify --permit "$PERMIT" --sha256 "$PERMIT_SHA" --end-sha256 "$END_SHA"
```

## Pre-entry identity check

Since VSC's pin `99310635f`, main changed the native tablebase labels, opening-book reading, the Stockfish move checks,
and removed the Python search route. The first job (I) therefore repeats VSC's first heads-only collect (seed
2026121601, `head_timing_collect.argv(bank, <run>/identity/0_2_T, 2, True)`) at the new pin after a fresh GPU gate.
The supervisor then runs `head_timing_collect.check` on the new output and on `VSC-20261216/0_2_T` (read-only) and
compares the seed, actor, openings file and draw seed, worker seeds, games, rows, plies, shards, ordered starts, game
bytes, decoded training arrays with sidecars, and VSC's identity digest. **Any difference, or any failed check, stops
entry** (terminal, `stopped.json`); no generation starts.

What it can and cannot show: VSC proved the collect bit-reproducible across jobs at one pin (all 16 jobs matched in
pairs). The check therefore isolates producer changes on this path: the label and adjudication tables, move checks
and the starts-file reader. It covers a fresh opening cursor at generation one, one seed and 3,840 games. It does not
cover the cursor import at generation 248, training or matches, and it requires the same torch and CUDA build.

## Deciding yardsticks

VTP's cells and estimator. Rungs e2350 at 100 simulations and n768 at 256, same Stockfish binary, book, Syzygy pair,
threefold, training-shape Gumbel search and seed. For each line the last four averages (268–271) in increasing
order; block j uses Ladder 3 chunks 2j, 2j+1, 2j+8, 2j+9 at 100 then 256 simulations, M, L, W, Q within each chunk:
128 cells, 1,600 opening pairs per depth per line.

**L minus M**, both depths co-primary:

- **HELPS** (both lower bounds > 0): 1e-4 becomes the main-line rate.
- **HARM** (either upper bound < 0) or **NOT RESOLVED**: the rate stays 2.5e-4.
- **UNREAD** on invalid evidence.

**W minus M**, the owner's rule: 256 simulations decides, 100 is reported.

- **HELPS** (256-sim lower bound > 0): 0.1 becomes the main-line weight.
- **HARM** (256-sim upper bound < 0) or **NOT RESOLVED**: the weight stays 0.25.
- **UNREAD** if the 256-sim depth is unreadable.

Pool: **M minus Q** on the same cells, with Q244–Q247 played fresh. M changes two settings at once (multiplier,
weighting) and the heads-only forward, with no control, so this cannot attribute a change to any one of them.
**PROGRESS** if both lower bounds > 0; **REGRESSION** if either upper bound < 0; **UNREAD** if a depth is unreadable;
otherwise **UNCLEAR**.

**Next step** (`verify` prints it as `consequence`):

1. Pool **REGRESSION** overrides everything: the next run starts from Q247 with Q247's settings, whatever L and W
   read. The output lists the L and W words it overrode.
2. Otherwise, if L and W both read HELPS, the next main line starts from the one with the larger 256-sim estimate
   (L271 or W271). The combination of 1e-4 and 0.1 is not assumed; it would need its own test.
3. Otherwise the single HELPS line, else M271.

An UNREAD pool is reported as UNREAD and overrides nothing.

## Validity

Every generation, checked after it seals and again in the recount: VTP's generation checks (producer pin, settings,
games, seeds and openings, replay window, EMA, optimizer continuity, stored share in [0.235, 0.265], resignations in
[15%, 90%] of games, playthrough in [6%, 14%] of triggers) with VLC's values. Rates as in the table, to 1e-9
relative; L's restore reports `reapplied` with exactly `peak_lr` and `lr_floor` 2.5e-4 → 1e-4 at 248 and nothing
after; M and W never re-apply. `realised_w_wdl` 0.25 for M and L, 0.1 for W. Head multiplier 0.5 with a realised step ratio within 1e-4. Every worker records the
heads-only forward. The train summary records the `sqrt` scheme, exponent 0.5, mean weight 1 and a non-constant
weight range over the window [g−1, g]; a missing or malformed field is a rejection. A cumulative Wilson lower bound above 2.5%
for wrong resignations stops that line (M: the run; see below). Cells: VTP's bands (each block score in [0.10, 0.90] with
varying openings, each line's depth mean in [0.25, 0.75]); an unreadable depth makes that word UNREAD.

**Per-line stop.** If W's or L's cumulative wrong-resignation bound passes 2.5%, that line stops at that generation:
its later generations and cells are skipped, its word is STOPPED, and the other lines continue. The stop is recorded
once in `lines_stopped/`; a resume re-derives it and reuses the record only if it names the same generation
(otherwise terminal). M's stop ends the
run (it is every contrast's control).

## Value calibration (reported, deciding nothing)

Calibration does not judge playing strength (rule 6); this section reports, it decides nothing. After the cells the
run's last job, C, passes its own GPU gate and evaluates the four final averages of every line still running, plus
Q247, on one common held-out set: the held-out whole games (the trainer's own 5% split) of all evaluated lines' last
four generations, pooled. Each generation has 3,840 games split by the same game-id hash, so the lines contribute
about equally; the per-line row counts are reported, not reweighted. The child banks only the WDL logits beside the
rows (`calibration/logits.npz`, `done.json` with every model digest); the supervisor checks the model digests
against each train manifest and Q247's actor digest, then computes the report on the CPU, and `verify` recomputes
it. Metrics, from `simple_rl/game_weighting.py`, against the game outcome on network-turn rows: WDL NLL, Brier,
expected-score bias and ten-bin expected-score ECE, each per position and per game, per model and per line (the
line's row metrics averaged over its four nets), with whole-game bootstrap intervals (2,000 draws, seed 0) for
W − M and L − M.

## Budget, entry and recovery

GPU job time, from VTP and VSC actuals: 72 generations × about 400 s (8.0 h), 128 cells × about 122 s (4.3 h), one
300 s identity collect and the calibration job (13 nets over about 2,300 held-out games, budgeted 15 min), **about
12.6 h**. The wall-time budget is **21 h from the claim**, host stops included. Each dispatch needs 1,200 s
(generation), 600 s (cell) or 900 s (identity, calibration) of budget left; past the budget the run stops
terminally (UNREAD).

Disk, from VTP's real sizes (590 MiB per generation, 34 MiB per 64 cells, 3.8 GiB lineage copy; L and W hard-link (prepare and `verify` check that every L and W file shares M's inode and that M's is not the bank's)
M's inherited files): **49.6 GiB projected**. The claim needs projected use plus a 10 GiB floor, **59.6 GiB free**;
each dispatch needs the remaining projection plus 10 GiB; a child stops below 8 GiB. Also 20 GiB available RAM at
dispatch.

Entry: a reviewed merge, no other GPU job, driver or waiter, no stop marker, and the disk above.
Each GPU job passes its own fresh full gate. A gate refusal (a clean pre-execution exit 8) does no GPU work and is
retried 20 s apart three times, then every 60 s; after 30 minutes of refusals the attempt stops resumably (exit 75).
Any number of clean refusals replays, and `verify` reports their count, their time and the waiting time between
them separately. Other GPU work may therefore share the card between dispatches. A refusal that arrives in the same poll as a stop marker stays a refusal, and the
next dispatch halts on the marker. An invalid generation, cell or calibration (finished but failing its checks), a
generation whose child's own settings, collect or train check raises any exception (the child writes
`invalid.json` and exits 12), M's
false-resignation stop, the identity check or the budget ends the run (`stopped.json`, exit 13, no verdict). A STOP
or PAUSE marker (the run root, any line's loop, the bank's `STOP_ALL` or `run_VLRQ/loop`), a signal, a clock jump
or a disk or memory floor ends the attempt with exit 75; the running child is terminated.

**A child that fails after admission** (it passed its own gate, then exited non-zero) also ends the attempt with
exit 75. Its record keeps the job, exit code, log digest and whether it left output. Only an explicit `resume`
replays that job, from its start, after its partial output is moved aside. The replay is result-blind: a failed
generation or cell yields no accepted score. If the failed child left a complete output (`phase.json` for a
generation, the summary for a cell, the collect manifest for the identity job), the run stops terminally instead,
since a replay would be a second draw. At most two such failures per job and four in the run: the second for one
job or the fourth overall is terminal. `verify` rechecks every failure record (admission, incomplete output, caps,
the output moved aside by the next attempt) and reports the number of replays, their jobs and their GPU time
separately from successful job time. A resume needs the start seal, the supervisor lock, no
process naming the run and no `stopped.json`; it records the attempt, moves the unfinished job's partial output,
stray logs and the open request under `aside/<attempt>/`, and restarts that job from scratch. Nothing is deleted.
After a host loss, check for surviving children before resuming.

**A child that finished but whose record was never written** (the supervisor or host died between the child's
completion file and the record) is not moved aside or replayed. The resume leaves its output and its single
unrecorded launch log in place and seals it from that evidence: the record says `recovered`, with the timing taken
from the open request's file time to the log's file time (or the log alone, then no duration), and the job then gets
the same full checks as any other; a failure, more or fewer than one unrecorded log, or a request that does not
match, stops the run terminally. Likewise a child stopped by a marker after it had written its completion file is
sealed after its checks, not replayed. `verify` rejects any aside copy that holds a completion or rejection file,
whatever its recorded cause, and reports recovered jobs and their time separately.

## Confounds

- M changes the multiplier, the weighting and the collect forward together; only L − M and W − M are controlled.
- L and W run in one schedule against one M; a defect in M's line touches both contrasts.
- The producer moved from Q247's pin to this merge (labels, move checks, reader). The identity check bounds this on
  one collect only.
- Decoupled weight decay scales with the rate, so it is part of L's treatment.
- The intervals condition on these checkpoints and this repeated panel; training-seed variance is outside them.
