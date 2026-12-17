# 2026-12-17 · VM · Does the scratch main line keep improving over 96 more generations?

**Registration, before any GPU work.** Not launched by this record; a coordinator who did not write it reviews,
merges and starts it. Mechanics (supervisor, child, identity check, recovery) are
[VLC](2026-12-17-rl-scratch-vlc-learning-rate-cut.md)'s, as amended below.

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

## Strength rule (registered now, before any match; implemented in a second PR)

After the end seal: VLC's Stockfish panel and estimator (`scripts/tied_matches.py`; template `vlc_matches.py` at
676ae9942) on **64 cells**: V348–V351 against Q244–Q247, 16 chunks of 100 book openings per depth, **100 and 256
simulations**. **Rungs** come from a small held-out pilot (V351 and Q247 on 200 book openings outside the panel's
1,600, starting at e2350 @100 and n768 @256, stepping one rung at a time) so both scores lie in 0.25–0.75; pilot
games never enter the panel. **Verdict at 256 simulations** (V − Q, pooled over the four block pairs, 95%):
**PROGRESS** if the lower bound is above 0, **REGRESSION** if the upper bound is below 0, **UNCLEAR** otherwise;
UNREAD if a cell is missing or a score leaves 0.25–0.75. The 100-sim reading is reported beside it.

## Recovery

**The parent run (`VLW-…`) and its match directory (the decision's `O`) must stay in place, unchanged, until VM
has ended and been verified.** Every `run`, `resume` and `verify` re-authenticates the parent and recounts the
decision from its cells; archiving either blocks resume and verify (not terminal: restoring the files fixes it).

The boundary's dup sketch and openings-seen set are copied but not in the rehashed inventory: the collect two
generations later prunes them by design. They are bound by the digests in the boundary's collect manifest, checked
at the copy and again by V256's child before its collect.

A paused run resumes with the `resume` command. A terminal stop leaves VLW's generation-255 boundary untouched as
the main line; nothing in the parent changes, so a corrected VM run forks from the same boundary.
