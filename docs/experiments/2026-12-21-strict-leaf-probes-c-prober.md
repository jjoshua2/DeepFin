# Strict selfplay tablebase probes on the C prober (2026-12-21)

**Verdict: IDENTICAL, and the leaf probes' CPU falls from 0.273 to 0.011 ms per
board-ply (min of 4 runs).** Strict selfplay's in-search leaf probe and its
adjudication, witness and policy probes now read WDL and DTZ through the vendored
Fathom prober wherever its answers are exactly python-chess's. They also read the
leaf's natural outcome from the native board where that is exact. Across 104,342
leaf probes and 46,018 adjudication/policy comparisons on the production tables,
under both draw rules, nothing differs. A CPU collect produces the same games,
rows and carried games. No change to games, rows or targets; nothing to launch.
This is follow-up 1 (for the strict probe) and follow-up 3 of
`docs/tablebase_prober.md`.

## What changed

- `SyzygyProbe(rule50_aware=True, c_prober=True)`: strict selfplay sets
  `c_prober`; the arena and the BT4 scripts do not and are unchanged. For a
  castling-free leaf it reads WDL and DTZ from the CBoard in place
  (`LabelTablebase.probe_wdl_dtz_cboard`), with no FEN and no python-chess board.
  The leaf's natural outcome is read natively (mate, stalemate or none) when it
  has a pawn, rook or queen and a clock below 99. That is exact: a FEN-only board
  has no repetition history, and that material is never insufficient. Every other
  leaf's natural outcome is python-chess's, as before. A leaf the C prober does not
  answer goes to python-chess whole.
- `StrictSelfplayTablebase.prober`: the path's label handle (`tb/label_tables`,
  python-chess's probe contract on the C prober, proven equal in
  [2026-12-16](2026-12-16-tb-labels-native-fathom.md)) while it is on the C
  prober, else the owned python-chess handle. The scan's status, the witnesses and
  the DTZ policy move read it.
- The verifier (`VerifiedOutcomeVerifier`) is NOT moved: it builds its owner
  with `StrictSelfplayTablebase(path, c_prober=False)` and keeps its own
  python-chess handle, so a defect of either reader cannot pass both the
  producer and its independent check.
- The C prober is used only where `tb/label_tables` already judges it exact: a
  complete, closed table set that no other loader holds in the process. Any other
  path keeps python-chess for every probe, and the constructors log which they use.

## Evidence (production pair: 3-6-man WDL, 3-6-man DTZ)

- **Leaf probes:** the probe with `c_prober` against the probe without it, same
  strict handle, both draw rules: **0 differences in 104,342 comparisons**. The
  rows written, solved statuses, and errors are all compared. The leaves are 26,400
  generated ones (every 3-6-man material; random placements, a king on the edge,
  real en-passant squares; clocks 0-100) plus 1,470 positions of up to 7 men from
  real VO games and their 24,301 legal children, with the native game history.
  They include 898 with a legal en-passant capture, 93 cursed wins or blessed
  losses, and 30,453 at a positive clock. python-chess took 142 s for its half,
  C 7.7 s.
- **Adjudication, witnesses, policy:** `StrictSelfplayTablebase` on the C label
  handle against the same owner on python-chess. `resolve`, `resolve_if_decided`
  and `policy_move` ran on every position of up to 7 men in 7,680 real VO games,
  with full history, both rules: **0 differences in 46,018 comparisons**. These
  include 2,928 tablebase adjudications, 275 natural ends and 354 policy moves.
- **Tests:** `tests/test_strict_leaf_c_prober.py` runs the same comparisons on the
  committed 3-man fixture in CI, and on the production pair where the pair is
  found. It also checks that the C probe never reaches python-chess's tables on
  those leaves, that a refused path keeps python-chess, and that a C set replaced
  under the probe drops to python-chess. These mutants each fail it: no native
  stalemate, no native mate, no clock bound, no pawn/rook/queen check, a
  history-reading game-over test, the status at clock 0, the ep square dropped,
  `c_prober` ignored, both generation checks removed, the strict owner probing python-chess
  despite a C handle, the owner never loading one (production-pair test only),
  and strict selfplay not passing `c_prober` (in `tests/test_selfplay_strict_tb.py`). Two mutants survive
  as expected. Dropping the man-count check is equivalent, because C has no answer
  above its tables and python-chess then answers. Dropping one of the two
  generation checks is covered by the other, and the race the pair guards against
  has no deterministic test.
- **CPU collect:** the CPU-profile harness ran one 128-board process with the
  stub evaluator, VN M-399's settings, strict tables on the production pair and 96
  games. It ran alternated with `main` (4 runs of the change, 8 of `main`). Games,
  every decoded shard array (612 rows) and the carried games are identical in every
  run.

| ms of CPU per board-ply, min (median) | `main` | change |
|---|---:|---:|
| leaf probes (`_tb_override`) | 0.273 (0.299) | 0.011 (0.014) |
| strict scan | 0.221 (0.253) | 0.211 (0.222) |
| finishing games | 0.229 (0.279) | 0.220 (0.247) |

The machine was shared: whole-process CPU and wall time varied by up to 1.8×
between identical runs, so only the per-phase minima are read. Loading the C table
set costs 0.36-0.72 s once per process, in place of python-chess's per-table
set-up during play. A first version that left the adjudication probes on
python-chess moved that set-up into the scan (0.303 ms per board-ply there). With
the owner on the C prober too, python-chess's tables are not touched in steady
state. Observations are banked under the bulk-artifact root in
`operations/CPU-CUTS-20261221/` (`leaf/`, `harness/`, `mutants/`).
