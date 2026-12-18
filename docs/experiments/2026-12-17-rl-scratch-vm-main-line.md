# 2026-12-17 · VM · Does the scratch main line keep improving over 96 more generations?

**Registration, before any GPU work.** Not launched by this record; a coordinator who did not write it reviews,
merges and starts it. Mechanics (supervisor, child, identity check, recovery) are
[VLC](2026-12-17-rl-scratch-vlc-learning-rate-cut.md)'s, as amended below.

**Launched 2026-12-18 00:41; relaunched 03:19 from the same boundary as run folder `VM-20261219`; running, unread.**
Two launch deviations are recorded at the end ([first](#launch-deviation-2026-12-18),
[second](#second-launch-deviation-2026-12-18)); the registration is unchanged. The end-of-run matches and the
verdict read `VM-20261219`.

## Hypothesis and line

[VLW](2026-12-17-rl-scratch-vlw-value-loss-weight.md)'s winning line keeps gaining over 96 more generations with
its settings unchanged. VM trains only that line, as one line `V`, generations 256–351 (N = 96, the constant `N` in
`scripts/vm_checks.py`), in a new private directory `VM-<YYYYMMDD>` outside every bank.

- **Fork**: the winner's generation-255 boundary in the VLW run's own root — raw net and optimizer, EMA, playing
  average, replay window, presentation history, opening cursor, dup sketch and openings-seen set — exactly the
  `continue_from` entry that VLW's `verify` prints. The retained lineage is **copied** into `VM-…/V/loop` (new
  inodes; `verify` refuses a hard link to the parent). Nothing is written in the parent.
- **Settings carried unchanged**: the winner's `w_wdl` (M 0.25, W 0.1), lr 2.5e-4 flat with nothing re-applied,
  value-head multiplier 0.5, sqrt game weighting, heads-only collection, EMA 0.996, two-generation replay, 3,840
  games. They are read from the parent's sealed generation-255 manifests and checked against these values.
- **Pin**: generation 256's window holds generation 255, built at VLW's revision. That pin is accepted for the
  fork boundary only; every later generation must carry VM's own revision. The claim refuses if this revision's
  settings classes do not record the parent's settings unchanged (a field added since VLW's pin).

## Permit

Fields: `run`, `bank`, `revision`, `native`, `gpu_python`, `vsc` (as VLC), and `parent`:

```json
{"run": "<VLW run dir>", "end_sha256": "<VLW end seal>", "line": "M|W",
 "decision": {"file": "<O>/decision.json", "sha256": "<digest>"}, "unread_continue_m": null}
```

The claim refuses unless the decision's winner, recounted with `scripts/vlw_h2h.py` from the decision's own
cells against the parent run, equals `line`. An UNREAD decision (winner null) is refused, except that the VLW rule
lets M continue after an UNREAD that followed its one real rerun: then `line` must be `M` and `unread_continue_m`
the operator's reason (recorded in `start.json`). **A later continuation** from VM's own final boundary needs only a
new short record and a permit with `parent = {"run": "<VM run>", "end_sha256": "<VM end seal>", "line": "V",
"decision": null, "unread_continue_m": null}`; it continues N = 96 more generations.

## Commands

```sh
"$CPU_PY" -IB "$ROOT/scripts/vm_control.py" run    --permit "$PERMIT" --sha256 "$PERMIT_SHA"
"$CPU_PY" -IB "$ROOT/scripts/vm_control.py" resume --permit "$PERMIT" --sha256 "$PERMIT_SHA" --start-sha256 "$START_SHA"
"$CPU_PY" -IB "$ROOT/scripts/vm_control.py" verify --permit "$PERMIT" --sha256 "$PERMIT_SHA" --end-sha256 "$END_SHA"
```

Schedule: identity collect (VSC's pair 2, heads-only, at the new pin; any difference is terminal), then V256 …
V351, then the end seal. `verify` prints `continue_from` (V351's boundary) and the per-generation health table.

## Stops

Only the existing ones. Terminal: the false-resignation stop (Wilson lower bound of the run's pooled wrong
resignations above 2.5%), a generation the child's or the supervisor's checks reject, the identity check, the
failure caps, the budget. Resumable (exit 75): markers (`VM-…/STOP|PAUSE`, `V/loop/STOP|PAUSE`, the bank's
`STOP_ALL` and `run_VLRQ/loop/PAUSE`), signals, 30 minutes of GPU-gate refusals, the disk and memory floors. **No
strength match runs during the run.** Each validated generation prints one `health` line: games, rows, resigned,
played-out and wrong resignations, the Wilson bound, probe KL, held-out EMA value NLL and policy CE, value step
ratio, updates, collect and train seconds, free disk.

## Budget, disk, openings

- **GPU**: 96 × about 7 min = 11.2 h, plus 5 min identity and the CPU copy. **Wall budget 96 h** from the claim
  (about 84 h of margin for pauses: owner games, gate refusals, host stops); expiry is terminal.
- **Disk**: keep everything, nothing pruned while live. 96 × 640 MiB + identity 300 MiB + lineage copy 5 GiB =
  65.3 GiB projected; **the claim needs 75.3 GiB free** (10 GiB floor). Each dispatch needs only the next job plus
  the 10 GiB floor, and a running child 8 GiB: if other work takes the space, VM **pauses (exit 75)** and resumes
  later instead of dying. At registration the disk had 97 GiB free; VLW will use about 14 GiB first.
- **Openings**: the cursor carries from generation 255's collect manifest. Q247's cursor was book 1 (143,274
  lines) pass 7, book 2 (10,568) pass 5, and every opening had already been played before (share 1.0). 96
  generations draw about 350k from book 1 (≈ 2.4 more passes) and 18k from book 2 (≈ 1.7). Repeats are therefore
  the existing state: each pass is a new seeded permutation, no check requires unseen openings, and the repeat share
  is logged per generation. An opening can repeat inside one generation only across a pass boundary.

## Strength rule (registered in the training PR, before any match)

After the end seal: VLC's Stockfish panel and estimator (`scripts/tied_matches.py`; template `vlc_matches.py` at
676ae9942) on **64 cells**: V348–V351 against Q244–Q247, 16 chunks of 100 book openings per depth, **100 and 256
simulations**. **Rungs** come from a small held-out pilot (V351 and Q247 on 200 book openings outside the panel's
1,600, starting at e2350 @100 and n768 @256, stepping one rung at a time) so both scores lie in 0.25–0.75; pilot
games never enter the panel. **Verdict at 256 simulations** (V − Q, pooled over the four block pairs, 95%):
**PROGRESS** if the lower bound is above 0, **REGRESSION** if the upper bound is below 0, **UNCLEAR** otherwise;
UNREAD if a cell is missing or a score leaves 0.25–0.75. The 100-sim reading is reported beside it.

Implementation: `scripts/vm_panel.py` (tested in `tests/test_vm_panel.py`). Pilot rule: chunks 16–17 (openings
1600–1799), V351 and Q247. A rung is chosen when both scores lie in 0.30–0.70. Otherwise step one rung: stronger
Stockfish if a score is above 0.70, weaker if one is below 0.30. When neither move helps (both at once, the ladder
ends, a repeat, or 4 rungs tried), the tried rung with mean nearest 0.5 is chosen. `decide` refuses rungs that are
not the pilot's own choice.

**Ordering.** The panel code (`scripts/vm_panel.py`) is merged before VM is claimed, so the VM run's revision
contains it: the match settings must carry VM's revision (`git_head`), and the block runs the panel reader and the
matches from one worktree at that revision.

`W` is a clean worktree at the VM run's revision, `PY` the producer interpreter, `RUN` the sealed VM run, `END` its
end seal (the digest given to `vm_control.py verify`), `BANK` the scratch bank, `O` a directory outside the run and
the bank. The block is restartable: a sealed cell is skipped, a clean gate refusal (exit 8, no files written) is
retried every 20 s up to 30 times with each refused log kept, and any other failure stops the block with the cell
left unsealed. A cell is write-once: one that died after writing files is never resumed or overwritten, so the
panel then has no verdict (`decide` refuses) unless the owner decides otherwise. An interrupted pilot step is
continued: `P pilot` names a partly sealed rung as "next" again.

```bash
set -euo pipefail
: "${W:?}" "${PY:?}" "${RUN:?}" "${END:?}" "${BANK:?}" "${O:?}"
cd "$W"; [[ -z "$(git status --porcelain)" ]]; mkdir -p "$O"
P() { PYTHONPATH="$W" "$PY" scripts/vm_panel.py "$@" --run "$RUN" --bank "$BANK" --out "$O" --end-sha256 "$END"; }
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
# Pilot: play the four cells of each rung `P pilot` names as "next", until both depths say "chosen".
for s in 100 256; do
  rung=$(next "$s")
  while [[ -n "$rung" ]]; do
    for c in 16 17; do for l in V351 Q247; do cell "pilot_${rung}_${l}_s${s}_c${c}"; done; done
    rung=$(next "$s")
  done
done
RUNGS=$(P pilot | "$PY" -c "import json,sys;d=json.load(sys.stdin);print(json.dumps({s:d[s]['chosen'] for s in d}))")
# Panel: the 64 registered cells, then the verdict.
labels=$(PYTHONPATH="$W" "$PY" -c "import json,sys;from scripts import vm_panel as v
s=json.load(open(sys.argv[1]));print(' '.join(r['label'] for r in v.plan(s, json.loads(sys.argv[2]))))" \
  "$RUN/start.json" "$RUNGS")
for label in $labels; do cell "$label" "$RUNGS"; done
P decide --rungs "$RUNGS" --decision-out "$O/decision.json"  # exit 1 = UNREAD, still written
```

`decide` writes `decision.json` whole or not at all. A planned cell without a seal (never played, refused 30
times, or dead: an invalid cell is never sealed) gives an **UNREAD** decision, written, with exit 1; if the block
stopped on a dead cell, run `P decide --rungs "$RUNGS" --decision-out "$O/decision.json"` alone to record it. A
wrong end seal, rungs that are not the pilot's, a seal outside the plan or a sealed cell whose evidence changed
raise and write nothing. Each cell attempt's log takes the next free number, so a rerun never overwrites a dead
cell's log.

`cell` and `next` are never called on the left of `||` or inside a condition, where bash turns `set -e` off for
the whole function body; every command substitution is a plain assignment, so a failure inside it stops the block.
The pilot's first step plays the start rung (`e2350` at 100, `n768` at 256): before any pilot cell `P pilot` names
it as "next". Matches use VLC's rates: about 0.1 GPU h per depth for the pilot and 1–1.5 h for the panel.

## Recovery

**The parent run (`VLW-…`) and its match directory (the decision's `O`) must stay in place, unchanged, until VM
has ended and been verified.** Every `run`, `resume` and `verify` re-authenticates the parent and recounts the
decision from its cells; archiving either blocks resume and verify (not terminal: restoring the files fixes it).

The boundary's dup sketch and openings-seen set are copied but not in the rehashed inventory: the collect two
generations later prunes them by design. They are bound by the digests in the boundary's collect manifest, checked
at the copy and again by V256's child before its collect.

A paused run resumes with the `resume` command. A terminal stop leaves VLW's generation-255 boundary untouched as
the main line; nothing in the parent changes, so a corrected VM run forks from the same boundary.

## Launch deviation, 2026-12-18

Run folder `operations/VM-20261218`, pin `dd7f6b3a9`.

- **First start, 00:39: refused before the claim** with "decision does not recount" (exit 1; nothing was written,
  the run folder did not exist yet). The permit named `decision.json` (sha256
  `c2d2668565f0732b251da637b1a3f43d78ce61a8fb2f0d88e02435e03858a2e8`), which VLW's match block wrote under the GPU
  interpreter (Python 3.10). The supervisor recounts under the CPU interpreter (Python 3.13) and compares for exact
  equality. Float summation differs between the two in the last digit: the estimator's
  `sum((v - m) ** 2 for v in x)` in `scripts/vlw_h2h.py` is added sequentially under 3.10, while Python 3.13's
  built-in `sum` uses compensated summation. The independent review of this note verified the cause from the
  files: sequential addition reproduces `decision.json`'s standard errors in 8 of 8 cells, and 3.13's `sum`
  reproduces `decision.py313.json`'s in 8 of 8.
- **The difference, measured on the two files:** 17 fields, all standard errors or interval ends (`score_se` and
  `elo_se` in six cells, the pooled 256-sim `se` and `ci95`, the decision's `ci95`); largest relative difference
  1.2e-15. Winner (`M`), status (`chosen, not resolved`), the Elo estimate, every count and every score are
  identical.
- **Started at 00:41** with a second permit that differs from the first only in the decision it names:
  `decision.py313.json` (sha256 `2c6f195aced05f0360742423a80c04c77bba616649bd327ddb98415f8ec2eefa`), a recount of the
  same cells written into the same folder at 00:41 with the supervisor's interpreter; the claim's exact-equality
  recount under Python 3.13 accepted it. The original `decision.json` is kept beside it, unchanged.
- **Every `resume` and `verify` of this run must use the second permit** (sha256
  `2996b03006d222ae336d53bed0bc447687c4717ce4cc61c5b3da0293741ab520`) under the same CPU interpreter (Python 3.13).
  The first permit (sha256 `26d18f755471e429239c788636e178e7f783a7b336a11926fa6497790c1d05a7`) is dead: it names
  the file that does not recount.
- **Limit.** The exact-equality recount check depends on the interpreter that wrote the decision. A later
  continuation from VM's own boundary takes no decision file (`"decision": null`), so this does not recur there.
  A fix is in a follow-up PR (#2038): the recount is compared structurally, with floats equal within 1e-9
  relative, so it no longer depends on the interpreter. This run keeps its pin and is not affected by it.
  The registered rule, line, settings and strength rule are unchanged.

## Second launch deviation, 2026-12-18

The first run folder (`operations/VM-20261218`) could not be resumed after a pause. The run was started again from
the same boundary in a new folder, `operations/VM-20261219`. Times are local, on 2026-12-18.

- **Pause, 01:05:48.** The run's own `PAUSE` marker was set to free the GPU for the two head-swap cells recorded in
  [SLP](2026-12-17-rl-slp-sl-base-scratch-recipe.md#exploratory-head-swap-2026-12-18-slh). By then the identity
  collect and three generations had been validated (V256, V257, V258). Generation 259 was 134 s into its job; the
  supervisor stopped its child (`"interrupted": "marker"`, child code −15) and exited 75 ("paused: marker; resume
  with the registered resume command").
- **Resume, 03:15:20: exit 1 at 03:16:00** with `ValueError: VTP fork: log changed`. The marker had been removed at
  03:15:00 and the registered `resume` command was run with the second permit. The supervisor recorded the attempt
  (`attempts/01.json`), moved the interrupted generation's folder aside (`aside/01/V/loop/gen_0259`), accepted the
  records of the identity collect and V256–V258 again, and refused V259's record.
- **Cause, verified from the files.** `jobs/V259_a00_0.json` (written 01:05:48.915) records the sha256 of the job's
  log as `86af2070…`. The log, `jobs/V259_a00_0.log`, was last written at 01:05:49.327 and is 9,021 bytes with
  sha256 `f844e985…`. Its first 8,800 bytes hash to the recorded value. The last 221 bytes are one Python warning
  from the stopped child's `multiprocessing` resource tracker (6 leaked semaphore objects at shutdown), written
  0.4 s after the supervisor had hashed the log. The supervisor hashes a job's log as soon as its child is stopped
  and on resume requires the log to equal that hash (`accept` in `scripts/vm_control.py`).
- **The first folder is left as it stopped.** After the pause, the only changes in it are the removal of the
  marker and what the failed resume did itself: one new file, `attempts/01.json`, and the move into `aside/01/`
  (by file times, no other file in the folder was written after 01:05:49). Nothing in it was edited by hand, and
  the log was not cut back to make it resume. **No strength reading was taken from it**: the driver logs hold only
  the supervisor's `validated` and `health` lines (counts and fit measures, which do not establish strength), and
  the only folders created under `operations/` between the first launch and the relaunch are this run's and the
  head-swap cells', which use none of its nets. The relaunch was therefore decided without any strength result
  from the run.
- **Relaunch, 03:19:32.** The coordinating session (not the author of this record) decided the relaunch and
  started it, without a strength result in hand. A fresh claim (`run`, not `resume`) with a third permit,
  `permit3.json`, sha256
  `f22d395c6a479327d1745a6d755acc712eae9ca9ac454f57413f22fe8639da79`. It differs from the second permit in one
  line, the run path (`VM-20261219` for `VM-20261218`): same parent boundary (VLW's M255), same decision file
  (`decision.py313.json`), same pin `dd7f6b3a9`, same settings. The two folders' `start.json` files differ only in
  the run path, the permit's path and digest, the process id, and the claim time (wall and monotonic) with the
  deadline derived from it. The new start seal is sha256 `be49fb75…` (the first folder's was `e1c7ed81…`).
- **The folder name is a label.** The supervisor accepts only a run folder named `VM-<8 digits>` (`private_run`
  in `scripts/vm_control.py`), and `VM-20261218` is the stopped folder. `VM-20261219` started on 2026-12-18.
- **Cost.** The identity collect and V256–V258 are played again: 272 + 335 + 331 + 337 s = 1,275 s, about 21
  minutes, plus the 134 s of the interrupted V259. The 96 h wall budget counts from the new claim (03:19:32). By
  03:46 the relaunched run had validated its identity collect and V256–V258 again. Each of the three `health`
  lines equals the first folder's in every field except the wall times and the free disk: 3,840 games each;
  67,877 / 67,768 / 68,977 rows; 2,467 / 2,451 / 2,423 resigned; 256 / 252 / 253 updates; held-out EMA value NLL
  and probe KL equal to the last digit.
- **Every `resume` and `verify` of the relaunched run must use the third permit** under the same CPU interpreter
  (Python 3.13). The second permit names the stopped folder and is dead for the run that continues.
- **Do not pause the relaunched run while a generation is running.** The registration lists markers and signals as
  resumable stops. At this pin every marker, signal or disk-floor stop interrupts the running child at once (there
  is no stop at a generation boundary; the memory floor is checked only before a launch), and a late line in that
  child's log can make the resume fail as it did here; the cost would be another start from M255, losing every
  generation trained. Treat any pause of this run as possibly terminal for its folder. The supervisor fix is
  #2040; this run keeps its pin and is not affected by it.
- **What the verdict reads.** The end seal, `verify`, the strength panel (`RUN` and `END` in the block above) and
  the verdict use `operations/VM-20261219` only. `operations/VM-20261218` stays in place as evidence of this
  deviation and is read by nothing. The registered rule, line, settings and strength rule are unchanged.

Evidence: `operations/VM-20261218/` (`jobs/`, `attempts/`, `aside/`, `start.json`), `operations/VM-20261219/`
(`start.json`, `attempts/00.json`), `operations/VM-job/` (`driver.paused1.log`, `driver.paused1.rc`,
`driver.resumefail1.log`, `driver.resumefail1.rc`, `RELAUNCH-NOTE.txt`, `permit2.json`, `permit3.json`,
`permit3.sha256`, `start3.sh`) and `operations/SLH-20261218/run.log` (the marker and resume times).
