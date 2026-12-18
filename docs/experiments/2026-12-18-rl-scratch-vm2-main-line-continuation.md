# 2026-12-18 · VM2 · Does the scratch main line keep improving over a second 96 generations?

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
- **Pin**: a commit of main that contains the supervisor fix of #2040 and adds no field to the collect or train
  settings classes since VM's pin (`dd7f6b3a9`). Generation 352's window holds generation 351, built at VM's pin;
  that is accepted for the fork boundary only, as in VM.

## Permit and commands

As VM, with

```json
{"run": "<VM run dir>", "end_sha256": "<VM end seal>", "line": "V", "decision": null, "unread_continue_m": null}
```

as `parent`, and VM's three commands (`vm_control.py run | resume | verify`) at the new pin. A VM parent is
authenticated from its own end seal and boundary; VM's parent (the VLW run) is not read.

## Stops, budget, disk

VM's, unchanged: 96 × about 6 min of GPU (VM's generations took about 5.6 min), wall budget 96 h, the claim
needs 75.3 GiB free and each dispatch the next job plus the 10 GiB floor. A resumable pause (exit 75) is resumed
with the registered `resume` command; at this pin a pause no longer invalidates the interrupted generation's
log (#2040).

## Strength rule (registered before any match)

VM's rule with the reference moved up one run: **V444–V447 against V348–V351**, 64 cells, 16 chunks of 100 book
openings per depth, 100 and 256 simulations, VM's estimator and validity bands.

- **Pilot**: V447 and V351 on chunks 18–19 (openings 1800–1999; VM's pilot used 16–17, and pilot openings are
  never reused), starting at the rungs VM's own pilot chose, stepping by VM's rule.
- **Verdict at 256 simulations** (V444–447 minus V348–351, pooled over the four block pairs, 95%): **PROGRESS** if
  the lower bound is above 0, **REGRESSION** if the upper bound is below 0, **UNCLEAR** otherwise; UNREAD if a
  cell is missing or a score leaves 0.25–0.75. The 100-simulation reading is reported beside it.
- **Implementation**: `scripts/vm_panel.py` reads its reference nets from the bank's Q line (a constant). The
  reader is extended to take the reference from the parent run's last four generations when the parent is a VM
  run, in a reviewed PR merged **before any VM2 match**. That PR may touch only the panel reader and its tests;
  the matches then run from one clean worktree at the merge commit of that PR, and the record of the verdict
  names both revisions (the run's pin and the panel's). No V348–V351 game from VM's own panel is reused.

## Recovery

The parent run (VM's run directory) must stay in place, unchanged, until VM2 has ended and been verified, and
beyond that for as long as a run of the plan forks from it. A terminal stop leaves VM's generation-351 boundary
untouched as the main line.

## Confounds

None new: one line, settings unchanged. The comparison is between two stretches of one lineage, so it reads
"still improving", not the effect of any setting.
