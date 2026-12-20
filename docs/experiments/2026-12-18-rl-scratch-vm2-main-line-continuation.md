# 2026-12-18 · VM2 · Does the scratch main line keep improving over a second 96 generations?

**WITHDRAWN 2026-12-20, never launched; not a verdict.** VK and VN continued the main line as their line M from VM's
generation-351 boundary to generation 399, so this run would replay generations that exist. The main line goes on from 399 in
[VO](2026-12-20-rl-scratch-vo-deeper-collection-second-look.md). No VM2 run directory was made and no game was played, so
the pilot openings registered below (chunks 18–19) were not used by it; VO takes them. The text below is as registered,
and no claim may be made under this record.

**Status 2026-12-18: registered, NOT launched; superseded for now by [VK](2026-12-18-rl-scratch-vk-katago-arms.md)'s
line M.** VM's verdict read [PROGRESS](2026-12-17-rl-scratch-vm-main-line.md#verdict-on-2026-12-18), so the launch
condition below was met, but VM2 was not claimed: the coordinating session started VK from VM's generation-351
boundary on 2026-12-18 at 15:23 (its report), because VK's code was ready when VM's panel ended and VK's control
line M is the main line continuing unchanged for 24 generations. This is not a verdict. If the main line is
extended later, it gets a new claim under this record or a new record.

**Registration, before any GPU work.** The short continuation record that
[VM](2026-12-17-rl-scratch-vm-main-line.md#permit) provides for. Mechanics (supervisor, child, identity check,
stops, recovery) are VM's, unchanged; only what differs is written here.

**Why now.** The [plan of 2026-12-18](2026-12-18-rl-scratch-katago-arms-then-depth-plan.md) forks its arms from
the newest sealed main-line generation. Their code is being written and reviewed; meanwhile the main line
continues, so the GPU is not idle and the arms fork from a stronger net.

## Launch condition

VM2 is claimed only after VM's end seal is verified **and VM's registered verdict reads PROGRESS**. On UNCLEAR,
REGRESSION or UNREAD it is not launched; that outcome is recorded here and the main line stays at VM's final
boundary for the plan's arms.

## Line

One line `V`, generations 352–447 (N = 96), in a new private directory `VM-<YYYYMMDD>` outside every bank. The
directory name is a label the supervisor's pattern requires, not a date: `VM-20261218` and `VM-20261219` are
taken by VM's two launches, so VM2 uses the next free one.

- **Fork**: VM's generation-351 boundary in VM's own run directory, with the full state VM's `verify` prints as
  `continue_from`. The retained lineage is copied; nothing is written in the parent.
- **Settings carried unchanged** from the parent's sealed generation-351 manifests: `w_wdl` 0.25, lr 2.5e-4
  flat, value-head multiplier 0.5, sqrt game weighting, heads-only collection, EMA 0.996, two-generation replay,
  3,840 games.
- **Pin**: a commit of main that contains the supervisor fix of #2040 and VM2's panel code (below), and adds no
  field to the collect or train settings classes since VM's pin (`dd7f6b3a9`). The check, run before the claim:
  `git diff --quiet dd7f6b3a9 <pin> -- chess_anti_engine/simple_rl` exits 0. The claim itself would not catch
  every added field (one that is omitted from the recorded settings at its default passes the claim and is then
  rejected by generation 352's child, a terminal stop). Generation 352's window holds generation 351, built at
  VM's pin; that is accepted for the fork boundary only, as in VM.

## Permit and commands

As VM, with

```json
{"run": "<VM run dir>", "end_sha256": "<VM end seal>", "line": "V", "decision": null, "unread_continue_m": null}
```

as `parent`, and VM's three commands (`vm_control.py run | resume | verify`) at the new pin. A VM parent is
authenticated from its own end seal and boundary; VM's parent (the VLW run) is not read.

## Stops, budget, disk

VM's, unchanged: 96 × about 6 min of GPU (VM's generations took about 5.6 min), wall budget 96 h, the claim
needs 75.3 GiB free and each dispatch the next job plus the 10 GiB floor. At registration the volume had 58 GiB
free with VM still writing, so the claim would be refused (cleanly, before the permit is used); two cold
finished folders that are inputs to nothing here (`VTP-20261216` and the bank's `run_VA`) are archived to the
external drive, verified twice and removed first. A resumable pause (exit 75) is resumed with the registered
`resume` command; at this pin a pause should no longer invalidate the interrupted generation's log (#2040; no
real pause has exercised it yet).

## Strength rule (registered before any match)

VM's rule with the reference moved up one run: **V444–V447 against V348–V351**, 64 cells, 16 chunks of 100 book
openings per depth, 100 and 256 simulations, VM's estimator and validity bands.

- **Pilot**: V447 and V351 on chunks 18–19 (openings 1800–1999: never a deciding cell; they were pilot chunks
  of earlier runs and have not been played by these nets; VM's pilot used 16–17), starting at the rungs VM's
  own pilot chose, stepping by VM's rule. The start rungs are read from VM's panel decision file (its
  `pilot[depth].chosen`), whose sha256 is named on the command line.
- **Verdict at 256 simulations** (V444–447 minus V348–351, pooled over the four block pairs, 95%): **PROGRESS** if
  the lower bound is above 0, **REGRESSION** if the upper bound is below 0, **UNCLEAR** otherwise; UNREAD if a
  cell is missing or a score leaves 0.25–0.75. The 100-simulation reading is reported beside it.
- **Ordering, as VM**: the panel code is merged before VM2 is claimed, so VM2's pin contains it and the match
  settings carry the run's revision. `scripts/vm_panel.py` read its reference nets from the bank's Q line (a
  constant); this PR extends it to take the reference from the parent run's last four generations when the
  parent is a VM run: block j is V(444+j) against V(348+j), reference nets read from the parent run's directory,
  sign new minus reference. No V348–V351 game from VM's own panel is reused.

Implementation: `scripts/vm_panel.py` (tested in `tests/test_vm_panel.py`). The reader takes the parent path
when the run's `start.json` names a VM run as its parent. In cell labels, file names and the decision's scores
the parent's nets are written `P348`–`P351` (the run's own are `V444`–`V447`), so a parent cell cannot be read
as a cell of this run. Each reference net is read at the path its own train manifest records, inside the parent
run's directory, and is bound to the parent's end seal (end record → that generation's seal → train manifest →
playing-average digest); a missing or changed file refuses the cell. The decision file records the parent's end
seal and the sha256 of the parent decision under `parent`.

`W` is a clean worktree at VM2's revision, `PY` the producer interpreter, `RUN` the sealed VM2 run, `END` its end
seal (the digest given to `vm_control.py verify`), `BANK` the scratch bank, `O` a new directory outside the run,
the bank and VM's panel output directory, `PDEC` VM's panel decision file (the `decision.json` VM's block wrote)
and `PDEC_SHA` its sha256, written into this record at the claim. Every action of the reader checks `PDEC`
against `PDEC_SHA` and refuses a decision that is UNREAD or names no chosen rung at either depth. The block's
properties are VM's: restartable (a sealed cell is skipped), a clean gate refusal (exit 8, no files written) is
retried every 20 s up to 30 times with each refused log kept, any other failure stops the block with the cell
left unsealed, a cell is write-once, and an interrupted pilot step is continued.

```bash
set -euo pipefail
: "${W:?}" "${PY:?}" "${RUN:?}" "${END:?}" "${BANK:?}" "${O:?}" "${PDEC:?}" "${PDEC_SHA:?}"
if [[ "$(realpath -m "$(dirname "$PDEC")")" == "$(realpath -m "$O")" ]]; then
  echo "O is the directory of PDEC (VM's panel output): choose a new directory" >&2; exit 1
fi
cd "$W"; [[ -z "$(git status --porcelain)" ]]; mkdir -p "$O"
P() {
  PYTHONPATH="$W" "$PY" scripts/vm_panel.py "$@" --run "$RUN" --bank "$BANK" --out "$O" --end-sha256 "$END" \
    --parent-decision "$PDEC" --parent-decision-sha256 "$PDEC_SHA"
}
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
# The first rung at each depth is the one VM's own panel chose (read from PDEC), not a constant.
for s in 100 256; do
  rung=$(next "$s")
  while [[ -n "$rung" ]]; do
    for c in 18 19; do for l in V447 P351; do cell "pilot_${rung}_${l}_s${s}_c${c}"; done; done
    rung=$(next "$s")
  done
done
RUNGS=$(P pilot | "$PY" -c "import json,sys;d=json.load(sys.stdin);print(json.dumps({s:d[s]['chosen'] for s in d}))")
# Panel: the 64 registered cells (V444-V447 and P348-P351, chunks 0-15, both depths), then the verdict.
labels=$(PYTHONPATH="$W" "$PY" -c "import json,sys;from scripts import vm_panel as v
s=json.load(open(sys.argv[1]));print(' '.join(r['label'] for r in v.plan(s, json.loads(sys.argv[2]))))" \
  "$RUN/start.json" "$RUNGS")
for label in $labels; do cell "$label" "$RUNGS"; done
P decide --rungs "$RUNGS" --decision-out "$O/decision.json"  # exit 1 = UNREAD, still written
```

`decide` writes `decision.json` whole or not at all. A planned cell without a seal gives an **UNREAD** decision,
written, with exit 1; if the block stopped on a dead cell, run
`P decide --rungs "$RUNGS" --decision-out "$O/decision.json"` alone to record it. A wrong end seal, a wrong
`PDEC_SHA`, a changed parent end record, rungs that are not the pilot's, a seal outside the plan or a sealed cell
whose evidence changed raise and write nothing. `cell` and `next` are never called on the left of `||` or inside
a condition, and every command substitution is a plain assignment, as in VM's block.

## Recovery

The parent run (VM's run directory), the VSC folder named in the permit, the bank (apart from `run_VA`, which
nothing here reads) and VM's panel output directory must stay in place, unchanged, until VM2's strength
decision is written; the parent beyond that for
as long as a run of the plan forks from it. (V348–V350's nets exist only in the parent: the child's copy holds
model files for generation 351 only.) A terminal stop leaves VM's generation-351 boundary untouched as the main
line.

## What the verdict is for

The plan's arms fork from VM2's final boundary (generation 447) as soon as their code is merged, without waiting
for VM2's matches; those are played when the GPU is next free. VM2's verdict does not move the fork point. It
answers whether the main line still improves at a flat learning rate: UNCLEAR or REGRESSION reopens the
postponed learning-rate cut.

## Confounds

None new: one line, settings unchanged. The comparison is between two stretches of one lineage, so it reads
"still improving", not the effect of any setting.
