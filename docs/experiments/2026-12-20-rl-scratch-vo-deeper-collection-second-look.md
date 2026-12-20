# 2026-12-20 · VO · Does doubled collection search clearly help the scratch main line over three times VN's length?

**Registration, before any GPU work. Not launched.** Nothing is launched by this record; a coordinator who did not
write it reviews, merges and starts it. It follows [VN](2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md)
and continues two of VN's lines from where they ended: the main line M, and H, which collects with twice the searches.
It is also what VN's Recovery section says is missing, a supervisor that accepts a sealed VN run as parent. Mechanics
are VN's; what differs is written here.

**No pre-launch smoke was run: it is [waived](#the-smoke-is-waived), not passed** (`SMOKE_WAIVED` in
[`scripts/vo_checks.py`](../../scripts/vo_checks.py)). **Open before launch:** the claim's CPU checks on the sealed VN
run, at the merged revision and with torch, [before the permit is written](#before-the-permit-is-written).

**L is pending the owner.** A third line L, the main line at half its learning rate, is in the table and **off**. The
owner postponed the next learning-rate cut on 2026-12-17 and has not approved L. See [line L](#line-l-off-pending-the-owner).

## This is H's second look, and the last

- **Why it is taken: because the first was positive.** [VN](2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md#verdict-on-2026-12-20)
  read H − M at +15.89 Elo [−5.08, +36.87] at 256 searches and −3.29 [−24.92, +18.34] at 100: NO CLEAR GAIN. A
  negative first reading would not have been followed up. A first look followed up because it was
  positive is on average too high, so +15.89 is not a fair estimate of H's effect.
- **VN's games stay out of the verdict.** Only nets this run makes are read, on games this run's panel plays. VN's
  scores are neither pooled with it nor read by `vo_panel.py`. A time match that would need one of VN's nets is UNREAD.
- **There is no third look.** Whatever this run reads, doubled collection search is not tried again at this strength
  with this recipe.
- **False positives.** With no true effect this reading says CLEAR GAIN about 2.5% of the time. Over the two looks
  together H's chance was at most 5%.

## Hypothesis

Collecting at 32 searches on fast moves and 200 on full moves, instead of 16 and 100, yields a clearly stronger net
**in the same elapsed time**, counted from generation 375 where the two lines split, although it buys about half the
generations. M is the control and the main line; its progress is the larger part of what the GPU time buys.

## Lines

<!-- REGISTERED VALUES (checked against the code by tests/test_vo_record.py) -->

| Quantity | Value |
|---|---|
| Lines that run | M, H |
| M | VN's M, generations 400–447 (48), learning rate 0.00025 |
| H | VN's H, generations 389–417 (29), learning rate 0.00025 |
| L (off) | VN's M, generations 400–447 (48), learning rate 0.000125 |
| `L_ON` | False |
| `SMOKE_WAIVED` (no smoke was run) | True |
| Elapsed time counted from generation | 375 |
| H's generations follow rounds | 2, 4, 5, 7, 9, 10, 12, 14, 15, 17, 19, 20, 22, 24, 25, 27, 29, 30, 32, 34, 35, 37, 39, 40, 42, 44, 45, 47, 48 |
| Generation jobs (M, H / with L) | 77 / 125 |
| Claim disk, GiB (M, H / with L) | 70.5 / 106.2 |
| GPU hours of generations (M, H / with L) | 9.6–10.4 / 14.4–15.5 |
| Panel cells (M, H / with L) | 64 / 96–128 |
| Panel GPU hours (M, H / with L) | 2.4 / 3.6–4.8 |
| Pilot chunks | 18, 19 |

<!-- END OF THE REGISTERED VALUES -->

- **M**: unchanged. 3,840 games a generation at 16 / 100 searches, two-generation replay, learning rate 2.5e-4, value-head
  rate ×0.5, playing average 0.996, resign on, the gradient probe of VK.
- **H**: unchanged. M's recipe with 32 / 200 searches and, forced by memory, four collect processes instead of six.
- **The lines fork at different generations**: M from VN's M-399, H from VN's H-388, each with its full state (raw net
  and optimizer, averages, replay window, presentation history, opening cursor, dup sketch, openings-seen set) into its
  own private copy under a new directory `VO-<YYYYMMDD>`. Copies are new inodes. Nothing is written in the parent.
- **H has 29 generations** because, with VN's 13, its total elapsed time then ends near M's 72 at VN's paces (385 s a
  generation of M, 654 s of H; after VN's restart 357 and 603).
- **Interleave.** Rounds 1 to 48 run one generation of M each (then L's, when it runs). H's k-th generation follows
  round ⌈48·k / 29⌉. Both lines end with the last round (`vo_checks.schedule`).

The table lives once in the code: `TABLE` in [`scripts/vo_checks.py`](../../scripts/vo_checks.py). A row may change
collect settings (with the recorded fields that show them) and lower the learning rate. Any other train setting is
refused, because it would need code that proves it acted.

### Openings and seeds across unequal forks

A line must never draw an opening position, or play a seed, that its lineage already used. Both follow the line's own
generation number and its own cursor, never M's:

- **Openings.** Each line continues the opening cursor in its own last VN collect manifest. Each book is walked pass
  after pass in a new order, so an opening comes back in a later pass, as it always has; a place in a pass is drawn once.
- **Seeds** are functions of the generation number (and, for collection, of the process and the process count).
- **At the claim**, before the permit is used, `vo_checks.unused_draws` reads every retained manifest of each line's
  whole lineage and refuses unless the fork is the lineage's last generation, the line starts at the furthest place the
  lineage reached in every book, and none of the seeds of the generations to come was ever recorded in it. On the
  sealed VN run this holds for M, H and L (read-only check, 2026-12-20: 3,591 recorded seeds in M's lineage and 3,466
  in H's; none of the 384 and 174 to come is among them).
- **Across lines** the openings repeat by design: H's generation g draws the openings M drew at g. So H 389–399 plays
  openings that M played in VN, in another line, with other seeds. That is VN's own arrangement.
- **In every generation** the child and the supervisor check that the collect began at its line's previous cursor and used
  that generation's seeds, as in VN.

### Line L (off, pending the owner)

L is M with the learning rate halved to 1.25e-4 at the fork; the value head keeps ×0.5 of it, so 6.25e-5. It answers
the owner's open question, not this record's, and **does not run unless the owner approves it**. Turning it on is a
commit before the claim that sets `L_ON`, updates the table above and names the approval. Then:

- **Applied once.** The restored optimizer carries M's rate. Generation 400 replaces it, and its record must say exactly
  that (`reapplied`, with the old and the new rate and nothing else differing). Every later generation must carry the
  rate in the optimizer state and re-apply nothing.
- **Proven live.** Every generation's check reads the rate from the optimizer itself: the trunk's parameter groups, the
  schedule's floor, and the value head's effective rate. They are stored in the generation's row (`lever.rates`) for
  every line. A generation at another rate is rejected.
- **Read** against M like H, with the same bound and words. L's first collect must be M's, game for game
  (`first_generation_games`): they start from the same average, cursor and seeds.

### Not built here

The design's third line R (a policy target stored without the min-max rescale) is not in this run. It needs its offline
audit first and a live check that rebuilds targets from a shard. The table would admit it as a row with a collect
change and its recorded fields (tested with a made-up row).

## The parent

The permit has VN's fields; `run` is named `VO-<YYYYMMDD>` and `parent` is
`{"run": "<the sealed VN run>", "end_sha256": "ae8011e8…9031", "decision": {"file": "<VN's decision.json, beside its
cells>", "sha256": "35f7a3fd…4988"}}` with the full digests of VN's
[verdict](2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md#verdict-on-2026-12-20).

**Checked at every `run`, `resume` and `verify`, from VN's own files:** the end seal, the start and prepared seals, the
registered table of VN; its decision, recounted by VN's panel code from the sealed cells, which must keep M as the main
line; for each line used, every generation's seal, manifests, producer pin and cursor chain; VN's registered settings,
collect shape, levers absent or live and outputs at the last generation; and a known job time for every generation.

**No longer re-checked, because VK and VM are to be archived.** These rest on what VN's supervisor checked and sealed:

- that VN's copies of generation 375 and earlier equal VK's files. VN's start record names the digests of VK's generation-375
  manifests, and VN's copies are checked against those, not against VK;
- VK's end seal, its decision and its recount. VN's start record names their digests and they are copied into this
  run's start record as `grandparent`; nothing recomputes them;
- that VK's generation 375 carried VK's registered settings with its levers live, and that no VN file was a hard link to one
  of VK's;
- anything of VM or earlier.

**Must stay on disk at their paths, unchanged and with their file times, until this run has ended, been verified and
been read.** Each is read again at every `resume` and `verify`; a missing one blocks both, and at a resume a missing
input of the identity check ends the run for good (`stopped.json`).

| What | Read by |
|---|---|
| The VN run directory, whole (line T's nets too) | parent check, decision recount, recheck of the lineage copies |
| VN's panel directory, whole | decision recount |
| In the scratch bank: the `openings_ladder3` book, `run_anchor`'s Stockfish binary, the stored results in `run_x_V_V` | decision recount, and this run's panel |
| In the scratch bank: **`run_VLRQ` generation 247**, both manifests and `train/model_avg.pt` | identity check |
| `VSC-20261216`: `end.json` and the whole `0_2_T` collect | identity check |
| The RL run 1 pilot's `openings/` directory | `train.jsonl` at every generation check; its summary and manifest at the identity collect |
| The permit and its `.used` marker; the pinned worktree with the native modules of both interpreters; both interpreters; the Syzygy tables | every command and every child |

**VK, VM, VM2's job folder and their panels are not read by VO.** Both statements were observed with an audit hook on file
opens during a parent check, an identity check and the checks of H-388 and M-399 on the sealed VN run (2026-12-20); the
last two rows also rest on the code. Two notes for archiving:

- **Loss bounds are file times.** An archived copy of VN or VO must keep them to the nanosecond, or `verify` rejects it.
- VN's own `verify` still needs VK at its original path, and VK's needs VM.

## Elapsed time

**Counted from generation 375.** Every match uses a line's job time from 376 on: VN's sealed times, copied into this
run's start record at the claim (M 9,237.3 s for 24 generations, H 8,507.7 s for 13), then this run's own.

**Interrupted attempts stay out of the match, as registered in VN**, and the loss is now visible. A job that a host or
supervisor loss ends leaves no record, so VN's counters read 0 for the restart during H's generation 383.
This supervisor reports such jobs (`host_losses` in the end seal and in `verify`, and one line at the resume): the job,
the attempt, and bounds read from the files that are left. The lower bound runs from the open request to the last file
the child wrote; the upper one to the host's next boot, or to the next attempt if the host stayed up. A request that
is missing or damaged leaves the start unknown: the bounds widen back to the last recorded job, and a loss that no file
names counts towards every line's upper bound. Files that cannot be read never stop a run. On the sealed VN run the report
gives **506 to 689 s for H-383**, the figures of VN's verdict, and they are in this run's start record.

Beside every match the panel prints, deciding nothing, which generations the same rule would have named with every lost
attempt charged (`if_losses_charged`, at both bounds). The upper one is null when a loss names no job, because it cannot
be placed. At VN's paces VN's loss moves either side's four by at most two generations.

**What a host crash can leave.** A receipt must not survive a crash without what it vouches for. So these go to the disk
first: the open request before the child starts, the launch log before the job record that holds its digest, **a
generation's nets and averaging state before its `phase.json`**, and the lineage copies before `prepared.json`. Every
supervisor record is synced with its directory. In VN a crash within about 25 seconds of a generation's end could have
kept the receipt and lost the nets, which ends a run. File contents and names are as in VN.

A job that had finished when the host went down is sealed at the resume only on one admitted launch log and, when the
open request parses, only if it is exactly that job's. A missing or damaged request leaves its time unknown, and then the
contrast is unread on time. An error in reading the request ends that resume, not the run.

VN's and VK's sealed runs keep their own counters, and verify at their own pins as before.

## Code and commands

[Supervisor](../../scripts/vo_control.py), [generation child](../../scripts/rl_vo_phase.py),
[table, parent, draws, losses and generation checks](../../scripts/vo_checks.py), [panel](../../scripts/vo_panel.py).
They run VN's walk, recovery, child, audit and panel code. VN's four scripts now take the run's names, table and checks as
parameters, with VN's as defaults, and its supervisor syncs its records and treats a damaged open request as a missing
one; VN's own tests pass unchanged except for one helper's arguments. The operator's two read-only commands are in
[`scripts/vo_operator.py`](../../scripts/vo_operator.py).

ROOT is a clean worktree at the pinned revision, CPU_PY a CPython 3.13 with CPU-only PyTorch.

```sh
"$CPU_PY" -IB "$ROOT/scripts/vo_control.py" run    --permit "$PERMIT" --sha256 "$PERMIT_SHA"
"$CPU_PY" -IB "$ROOT/scripts/vo_control.py" resume --permit "$PERMIT" --sha256 "$PERMIT_SHA" --start-sha256 "$START_SHA"
"$CPU_PY" -IB "$ROOT/scripts/vo_control.py" verify --permit "$PERMIT" --sha256 "$PERMIT_SHA" --end-sha256 "$END_SHA"
```

The identity collect before the first generation, the gate, the stops (exit 13 and 75), the false-resignation rule (M's
is terminal, another line's ends that line only), the 96 h wall budget and the ban on bulk disk work on the run's disk
are VN's. **A rejected generation is terminal for the whole run**, the main line included.

**Disk.** The claim needs the sum of the lineage copies (5.63 GiB for M and for L, 5.49 for H, measured on VN),
1 GiB, 640 MiB for every generation job, 300 MiB and the 10 GiB floor: the figures in the table. The supervisor measures
again and refuses below it.

## The smoke is waived

**No pre-launch smoke was run and none passed.** The coordinator waived it on 2026-12-20, on the advice of the independent
review of #2058. Its GPU jobs would have been M-400, M-401 and H-389 on the real VN boundaries, and those are this
run's first three generation jobs. A fault they can show is found after the same 25 minutes of GPU time either way.

**What skipping risks:** a spent permit, about 11 GiB of lineage copies, and a new run name for the next try. It does not
touch VN's results, and no later work is lost.

**Not shown by any test:** a real collect and learn step from VN's boundaries at this revision. The tests use synthetic
parents.

### Before the permit is written

The claim's own CPU checks are run on the sealed VN run from the merged, pinned worktree. `run` makes the same checks
again before it uses the permit; this finds a refusal before a permit exists.

```sh
"$CPU_PY" -IB "$ROOT/scripts/vo_operator.py" before-permit --run "$NEW_RUN" --bank "$BANK" --gpu-python "$PY" --vsc "$VSC" \
  --parent "$VN" --end-sha256 "$VN_END" --decision "$VN_PANEL/decision.json" --decision-sha256 "$VN_DECISION" > "$CHECKED"
```

`CPU_PY` is the supervisor's interpreter, `NEW_RUN` the `VO-<YYYYMMDD>` directory to come, `CHECKED` a new file outside the run
and the bank. It starts no job, makes no directory and takes no permit. It checks, in this order: the identity
check's reference files; the source pin and native modules; VN and its recounted decision; every line's settings through
this revision's classes; the draws; the free disk against the claim's need. Exit 0 means that all passed. With too little
disk it still prints its output, with `passed` false, and exits 1. `permit` in the output is the content of the permit it
checked: the permit is written from that and nothing else.

It takes about a minute: 52 s on 2026-12-20 without the part that needs torch, which comes near the end and only builds
the settings objects. In that run, on the sealed VN run, the reference files, the parent, the draws and the disk figure
passed. Left to this command: the source pin and native modules of the pinned worktree, and **the settings round trip,
which has not been run on the real parent before.**

### First generations, read as the smoke

Read **M-400, M-401 and H-389** as soon as each is sealed (with L also L-400 and L-401):

```sh
"$CPU_PY" -IB "$ROOT/scripts/vo_operator.py" first --run "$RUN"
```

It reads sealed files only, without torch, and prints one line for each line's first two generations, with what is
registered beside what the generation recorded. Exit 0 means that at least one is there and all are as registered.

| | M-400 | M-401 | H-389 |
|---|---|---|---|
| `after`, and `opens_at` equal to that generation's end | VN's M-399 | M-400 | VN's H-388 |
| `processes` | 6 | 6 | 4 |
| `searches_set`, full / fast | 100 / 16 | 100 / 16 | 200 / 32 |
| `stored_rows_by_searches` | all at 100 | all at 100 | all at 200 |
| `rates`, trunk / value head | 2.5e-4 / 1.25e-4 | the same | the same |
| `reapplied` | false | false | false |
| `previous_revision` | VN's | this run's | VN's |
| `network_chunks_a_ply` | about 0.078 | about 0.078 | about 0.169 |

With L: L-400 shows 1.25e-4 / 6.25e-5 with `reapplied` true, L-401 the same rates with `reapplied` false.

The child and the supervisor reject a generation that differs in any of these except the last row, and a rejection ends the
run, so the reading confirms and does not gate. The last row is what the checks cannot see (see
[Confounds](#confounds-and-limits)). A value there that has moved by more than 5% from the one before the fork is written
down with its cause before the run is read.

## Deciding yardstick

After the end seal, VN's Stockfish panel ([`scripts/vo_panel.py`](../../scripts/vo_panel.py)): four consecutive nets of
the arm against four of M, 1,600 opening pairs a side a depth, the same estimator, opponents, chunks 0–15 and bound.

- **Deciding contrast: H − M at 256 searches.** (And L − M, if L runs.) No other contrast decides.
- **Time match: VN's rule** (`vn_panel.match_time`) on the totals from generation 375. t\* is the smaller total; on each side
  g is the generation whose cumulative time is nearest t\* (a tie goes to the later), and g−3 … g are read. UNREAD when
  the remaining gap exceeds 10% of t\*, when a job's time is unknown, or when the four are not all this run's own nets.
- **Bound** `1.96 · sqrt(SE² + 50)`, about ±21 Elo. Words: **CLEAR GAIN** (point − bound > 0), **HARM** (point + bound <
  0), **NO CLEAR GAIN** otherwise, **UNREAD** as in VN (a missing cell, a validity band, a false-resignation stop, time).
- **Reported, deciding nothing:** 100 searches and the plain ±1.96·SE intervals. There is **no equal-generation reading**: M's
  nets at H's generation numbers are VN's. M's pace against VN's M-396–399 can be taken from the two sealed panels when
  the rungs agree.
- **Read `times` before the pilot.** It needs the end seal only. An amendment for a contrast unread on time is registered
  before any game is played, or the contrast stays UNREAD.

**Pilot: chunks 18 and 19, a stated reuse.** The opponent level per depth is chosen by VK's rule from each line's last
generation on openings 1800–1999. VN said the next registration must name its source. **No chunk of the 2,400-opening
book is strictly unused.** 18–19 were pilot chunks of VL2, VFE2, VGR, VLR and VHD, and arm VG's panel of 2026-12-11
played all 24 chunks with far older nets. They were played by no line of VM, VK or VN, whose pilots took 16–17, 20–21
and 22–23, and they are not in this panel. VM2, which had registered them, was never launched and is now
[withdrawn](2026-12-18-rl-scratch-vm2-main-line-continuation.md). A pilot only picks the opponent's level, so the reuse
cannot move the verdict beyond that choice.

`W` is a clean worktree at the run's revision, `PY` the producer interpreter, `RUN` the sealed run, `END` its end seal,
`BANK` the scratch bank, `O` a directory outside both.

```bash
set -euo pipefail
: "${W:?}" "${PY:?}" "${RUN:?}" "${END:?}" "${BANK:?}" "${O:?}"
cd "$W"; [[ -z "$(git status --porcelain)" ]]; mkdir -p "$O"
P() { PYTHONPATH="$W" "$PY" scripts/vo_panel.py "$@" --run "$RUN" --bank "$BANK" --out "$O" --end-sha256 "$END"; }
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
  PYTHONPATH="$W" "$PY" -c "import json,sys;from pathlib import Path;from scripts import vo_panel as v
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
# Panel: every registered cell, then the decision.
labels=$(plan panel "$RUNGS")
for label in $labels; do cell "$label" "$RUNGS"; done
P decide --rungs "$RUNGS" --decision-out "$O/decision.json"  # exit 1 = an arm is UNREAD, still written
```

`P check --rungs "$RUNGS" --decision-out "$O/decision.json"` recounts the decision.

## Power, honestly

The chance that the deciding reading says CLEAR GAIN, with VN's standard error of 8 Elo (bound ±20.9):

| True lead of H over M at the end | Chance of CLEAR GAIN |
|---|---:|
| 0 | 2.5% |
| +10 | 15% |
| +15 | 29% |
| +20 | 47% |
| +30 | 80% |

- **If H is ahead by a fixed step of about +15, this run will most likely miss it** (29%). More generations do not help a
  fixed step, and 80% power needs a true lead of about +30.
- **The run is worth doing only for the case that H improves faster**, so that the lead has grown over three times the time.
  If VN's point were exact and the lead were a rate, it would end at about +39 (gains falling with the logarithm of the
  generation count) to +49 (linear), read as CLEAR GAIN in at least 95% of cases. That assumes the point of a look chosen for
  being positive. A straight line through M's panel readings puts H about +10 ahead in VN instead (exploratory, from the
  design note); then the end is about +25 to +31 and the chance 65 to 83%.
- **So NO CLEAR GAIN is likely even if H is somewhat better.** It closes the question by rule, not by evidence of no effect.

## Consequences

Fixed now, from the 256-search word of H − M:

- **CLEAR GAIN**: H becomes the next main line (`next_main_line`), continued from its own last generation. A 64 / 400 step
  against 32 / 200 may then be registered, and the PUCT collector (step 3b of the
  [plan](2026-12-18-rl-scratch-katago-arms-then-depth-plan.md)) is put to the owner. The word at 100 is printed beside it:
  a gain at 256 alone is a reason to change how games are collected and not a claim of strength at every depth.
- **NO CLEAR GAIN or HARM**: doubled collection search is closed at this strength, with no third look. M is the main line, and
  step 3b stays closed under the plan.
- **UNREAD**: no reading was taken. M stays the main line and anything further needs its own registration.
- If L ran: CLEAR GAIN makes 1.25e-4 the main line's rate. If both arms gain, the one with the larger point at 256 is the
  next main line, and the two together are a later registration (`combine`).

**Kill rule while it runs:** VN's stops only. No strength match is played during the run. After rounds 2, 12, 24 and 36 the
operator writes down each line's elapsed time from the `health` lines; no drift calls for a change.

## Recovery

A paused or interrupted run continues with `resume`, at the first unsealed job, whichever line it belongs to. A terminal
stop leaves VN's boundaries untouched, and a corrected run forks them again into a new `VO-<date>` directory under a
new permit. `verify` prints a `continue_from` boundary for every line. No existing supervisor accepts a VO run as parent.

## Confounds and limits

- **The panel openings are VN's** (chunks 0–15). New nets and new games, but whatever these openings favour in H against M
  is partly the same in both looks, so this is not a fully independent repeat. M and H are also the same two lineages.
- **H differs from M in process count as well as in searches** (four against six). No line isolates it.
- **Equal time holds at the last of the four nets.** H's nets are further apart in time than M's, so averaged over the four
  H has had about one generation of M's less of it: under 1 Elo at the main line's rate, as in VN.
- **Elapsed time is this machine's**, and VN's part of it spans a restart after which every line ran 11 to 14% faster.
  Interleaving spreads such changes over both lines.
- **The revision changes at the fork.** Since VN's pin nothing changed in the collect or the learn step
  (`chess_anti_engine/simple_rl/`); the PUCT search, its UCI options and the C extension that the collect also uses did
  (#2054). The identity collect covers the default collect path. Nothing compares H's four-process path with VN's beyond
  the per-generation checks.
- **The 32 searches on fast moves are set, not observed.** The audit computes its simulation total from the settings. Only
  the 200 is observed, from the stored rows' budget. The nearest observation is the number of network chunks evaluated
  a ply: 0.169 to 0.171 in VN's 13 generations of H against 0.077 to 0.078 in its 24 of M. By the configured totals a
  fall to 16 would take about 16% off H's.
- One run, one seed, one fork a line; Stockfish at two settings is the only opponent; the snapshot term in the bound is an
  earlier run's estimate.

## Departures from the design note

The design (an operator's note of 2026-12-20, not in the repository) was checked against the sealed files. Where this
registration differs:

- **Its pilot source is not unused.** "Never a deciding cell" does not hold for 18–19 (VG's panel), and no chunk is
  strictly unused. They are registered as a stated reuse.
- **Claim disk** is 70.5 and 106.2 GiB, measured, against its 75 and 110.
- **Its direct-match screen of H (drop H below +10) is not registered.** It would read VN's nets, and so be a further look
  at the data that motivated this one. A coordinator who wants it registers it before playing it.
- **R and its audit are not built**; L is in the table and off.
- **A matched four that reaches into VN's nets is UNREAD**; the design does not say.
