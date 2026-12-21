# Strict per-step scan: native shortcuts with identical decisions (2026-12-21)

**Verdict: IDENTICAL, and the scan costs a third of what it did.** The strict
adjudication scan (`manager._tb_adjudicate_active_games`, every live game, every
step) now recognises most undecided positions on the native board and compares the
replay with the native board field by field. Old and new agree on all 559,697
positions of 7,680 real collect games under both draw rules, and a CPU collect
produces the same games, rows and carried games. No change to games, rows or
targets; nothing to launch.

## What changed

Per live game and step the scan used to (a) re-check the start board by building
its FEN, (b) extend the python-chess replay, (c) compare the replay's FEN with the
native board's FEN parsed and re-printed by python-chess, then (d) ask python-chess
for the natural outcome under the draw rule (legal-move generation, repetition
walks) and the tablebase status. A cProfile of the scan inside the CPU-profile
harness put 72% of it in (a)-(c), almost all FEN building and parsing, and 27% in (d).

- (a) The start is checked by a tuple of the fields its FEN is printed from.
- (c) The native board is compared field by field (piece bitboards, side to move,
  castling corners against python-chess's clean rights, raw ep square, clocks); when
  that is not conclusive, the canonical FEN is compared with the native string
  (Codex's measured fast path of 2026-12-07), and only then parsed, as before.
- (d) A position is undecided without asking python-chess when it has more than six
  men, a pawn, rook or queen, a clock below 99, a legal move, and no position
  repeated since the last zeroing move (`CBoard.repetition_free_since_zeroing`).
  Every other position goes to python-chess exactly as before.

Each shortcut can only say "same as before" where the old code would; anything it
cannot settle takes the old path. The argument is in the docstrings of
`strict_tb._native_agrees` and `strict_tb._native_certainly_undecided`. It needs a
standard-chess replay whose root holds only usable castling rights: `is_valid`
already refuses any other opening, and Chess960 replays skip the shortcuts.

## Evidence

- **Real games:** every position of the 3,840 + 3,840 games of VO generations 393
  and 4 (line M), replayed from their openings with the production action ids, on
  the production Syzygy pair, under `threefold` and `claimable`. Old (full replay
  check, FEN comparison, `resolve_if_decided`) against new (`scan_decided_witness`
  with the incremental cache): **0 differences in 559,697 positions × 2 rules**.
  96.7% of positions took the native shortcut; 5,729 were decided.
- **Tests:** `tests/test_strict_scan_native.py` walks seeded games biased toward
  repetitions, plus edge cases: a 32-man mate, a 7-man stalemate, 7-man
  insufficient material, clocks crossing 99 and 100 (including a 101-ply walk with
  no repeat), legal and pinned en passant, rights lost to king and rook moves, an
  opening stack, a Chess960 replay, and native boards with one field corrupted. Its
  mutants: dropping the repetition check, the clock bound, the man count, the
  legal-move check, the Chess960 guard, or any compared field (clock, ep, castling,
  fullmove, the start's placement) each fail it. Dropping the pawn/rook/queen check
  does not: the native game-over test already applies python-chess's
  insufficient-material rule, so that mutant is equivalent. The check stays as an
  independent guard.
- **CPU collect:** the CPU-profile harness (one 128-board process, stub evaluator,
  VN M-399 settings, strict tables on the production pair, 96 games), four runs
  each on `main` and on the change, alternated. Games, every decoded shard array
  (612 rows) and the carried games are identical in every run. Compressed chunk
  bytes differ between any two runs, including two runs of `main`.

| ms of CPU per board-ply | `main` (min / median of 4) | change (min / median of 4) |
|---|---:|---:|
| strict scan | 0.221 / 0.288 | 0.074 / 0.090 |
| Stockfish label calls (share the replay) | 0.272 / 0.344 | 0.264 / 0.303 |

The machine was shared, so the minimum is the reading: the scan saves about 0.15 ms
per board-ply (0.20 at the median), roughly 10% of a production process's
1.5 ms. The observations (harness reports, the real-game comparison script and
log, the mutant specs) are banked under the bulk-artifact root in
`operations/CPU-CUTS-20261221/`.
