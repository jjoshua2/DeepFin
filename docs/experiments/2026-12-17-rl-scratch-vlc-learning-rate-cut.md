# 2026-12-17 · VLC · Does a lower learning rate help the scratch main line after Q247?

**Registration, before any GPU work.** One private continuation of Q247 in two lines. Nothing is launched by this
record. A coordinator who did not write it reviews, merges and starts it.

## Hypothesis

[VLR](2026-12-14-rl-scratch-gumbel-vlr-learning-rate-lines.md) found that halving the rate (5e-4 to 2.5e-4) helped at
both depths. A further cut to 1e-4 may help again over 24 generations. The value head runs at half the trunk rate in
both lines (owner decision), and both lines take the weighting chosen by today's
[VGM match](2026-12-17-rl-scratch-sqrt-weighting-match.md).

## Lines

Both lines fork Q247 (`run_VLRQ/loop/gen_0247`, playing average
`591c7a755dad64011c6d8cefb66dd172dde899a9fe78d67a6400cec932c9f4a5`) into a new private directory
`VLC-<date>` outside the bank. Each gets N = 24 generations, strictly alternating M248, L248, M249, L249, … L271.

| | M | L |
|---|---|---|
| lr (both optimizer groups, scheduler bases, floor) | 2.5e-4 | 1e-4 |
| value head effective lr (multiplier 0.5) | 1.25e-4 | 5e-5 |
| optimizer at the fork | continued, nothing re-applied | continued, rate re-applied once (`--reapply-optimizer-hparams`) |

Common to both: Q247's sealed recipe (NAdamW flat, w_wdl 0.25, EMA 0.996, 3,840 games per generation, 100/16
simulations, stored share 0.25, two-generation replay, resign on, six processes, threefold, same opening cursor and
seeds), plus three owner-decided changes against Q247: value-head multiplier **0.5** (was 0.25), value game weighting
**W** and the heads-only collect forward (`search_heads_only`, [VSC](2026-12-16-rl-scratch-collect-heads.md)). W is
`sqrt` if VGM reads ADOPT, otherwise `position`. It is a permit field fixed at the claim.

The fork carries the optimizer as VLR's did: the restore brings back NAdam's moments and the flat scheduler at 2.5e-4,
then L's re-application rescales both groups, the scheduler's `base_lrs` and `_last_lr`, and sets the floor
(`eta_min`) to 1e-4. The multiplier is a step hook installed after every restore, so 0.5 applies to the restored
optimizer with no state change. A CPU rehearsal on Q247's real trainer checkpoint confirmed all of this (see the PR):
L's groups, bases and floor read 1e-4 and the head 5e-5; one identical synthetic step moved L's trunk and head 0.400
times as far as M's; M's head moved 2.000 times as far as at Q's 0.25, trunk unchanged.

## Code and commands

[Supervisor](../../scripts/vlc_control.py), [generation child](../../scripts/rl_vlc_phase.py),
[generation checks and forks](../../scripts/vlc_checks.py), [cells](../../scripts/vlc_matches.py). They reuse VTP's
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
| weighting | `sqrt` or `position` from VGM's verdict |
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

## Deciding yardstick

VTP's cells and estimator. Rungs e2350 at 100 simulations and n768 at 256, same Stockfish binary, book, Syzygy pair,
threefold, training-shape Gumbel search and seed. For each line the last four averages (268–271) in increasing
order; block j uses Ladder 3 chunks 2j, 2j+1, 2j+8, 2j+9 at 100 then 256 simulations, M, L, Q within each chunk.
1,600 opening pairs per depth per line. Paired contrast **L minus M**, both depths co-primary:

- **HELPS** (both lower bounds > 0): 1e-4 becomes the main-line rate and L271 the main line.
- **HARM** (either upper bound < 0) or **NOT RESOLVED**: M continues at 2.5e-4.
- **UNREAD** on invalid evidence.

Reported pool, deciding nothing about L: **M minus Q** on the same cells, with Q244–Q247 played fresh. M changes two
settings at once (multiplier, weighting) and the heads-only forward, with no control, so this cannot attribute a
change to any one of them. **PROGRESS** if both lower bounds > 0; **REGRESSION** if either upper bound < 0 (then the
next run starts from Q247 with the old settings, an owner-visible result); otherwise **UNCLEAR**.

## Validity

Every generation, checked after it seals and again in the recount: VTP's generation checks (producer pin, settings,
games, seeds and openings, replay window, EMA, optimizer continuity, stored share in [0.235, 0.265], resignations in
[15%, 90%] of games, playthrough in [6%, 14%] of triggers) with VLC's values. Rates as in the table, to 1e-9
relative; L's restore reports `reapplied` with exactly `peak_lr` and `lr_floor` 2.5e-4 → 1e-4 at 248 and nothing
after; M never re-applies. Head multiplier 0.5 with a realised step ratio within 1e-4. Every worker records the
heads-only forward. Under `sqrt` the train summary records the scheme, exponent 0.5, mean weight 1 and a non-constant
weight range over the window [g−1, g]; under `position` it records none. A cumulative Wilson lower bound above 2.5%
for wrong resignations in either line stops the run. Cells: VTP's bands (each block score in [0.10, 0.90] with
varying openings, each line's depth mean in [0.25, 0.75]); an unreadable depth makes that word UNREAD.

## Budget, entry and recovery

GPU job time, from VTP and VSC actuals: 48 generations × about 400 s (5.3 h), 96 cells × about 122 s (3.3 h) and one
300 s identity collect, **about 8.7 h**. The wall-time budget is **15 h from the claim**, host stops included. Each
dispatch needs 1,200 s (generation), 600 s (cell) or 900 s (identity) of budget left; past the budget the run stops
terminally (UNREAD).

Disk, from VTP's real sizes (590 MiB per generation, 34 MiB per 64 cells, 3.8 GiB lineage copy; L hard-links M's
inherited files): **34.5 GiB projected**. The claim needs projected use plus a 10 GiB floor, **44.5 GiB free**; each
dispatch needs the remaining projection plus 10 GiB; a child stops below 8 GiB. Also 20 GiB available RAM at dispatch.

Entry: a reviewed merge, VGM's verdict, no other GPU job, driver or waiter, no stop marker, and the disk above.
Each GPU job passes its own fresh full gate; only a clean pre-execution exit 8 is retried, at most three times 20 s
apart, within the same attempt. An invalid generation or cell (finished but failing its checks), the
false-resignation stop, the identity check or the budget ends the run (`stopped.json`, exit 13, no verdict). A STOP
or PAUSE marker (the run root, either line's loop, the bank's `STOP_ALL` or `run_VLRQ/loop`), a signal, a clock jump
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

## Confounds

- M changes the multiplier, the weighting and the collect forward together; only L − M is controlled.
- The producer moved from Q247's pin to this merge (labels, move checks, reader). The identity check bounds this on
  one collect only.
- Decoupled weight decay scales with the rate, so it is part of L's treatment.
- The intervals condition on these checkpoints and this repeated panel; training-seed variance is outside them.
