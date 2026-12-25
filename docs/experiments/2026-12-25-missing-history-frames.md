# 2026-12-25 · What should the net see before the oldest known position?

**The oldest known position, repeated: the engine does so from now on (UCI `HistoryFill`, default on).** Until now it left the missing history frames empty. With all seven
empty, as for a bare FEN, the net called 87 % of the positions lost (a value below -0.9; with their history 6 %). A measurement on the CPU: no net was trained, no game was
played, and nothing is said about playing strength.

## Question

Our nets read the position and the seven before it. A position set up from a FEN has none before it, and one a few moves after a FEN has some. The encoder left the missing frames
empty; lc0 repeats the oldest known position there (its option `HistoryFill`; under `fen_only` not in front of the start position). A study of inputs had seen the net's value move by 0.80 on 24
bare positions. Is that right, does it hold with one to six known moves, and what about the start of a game, where our nets might have learned from empty frames?

## What the training rows hold

Eight sampled generations of the long line, from the first to 735: every game starts from the start position plus 16 plies of a book line (95 %) or 4 (5 %), with its real history.

| Generation | Rows | none empty | 1 empty (ply 6) | 2 empty (ply 5) | 3 empty (ply 4) | 4 to 7 empty |
|---:|---:|---:|---:|---:|---:|---:|
| 734 | 72,408 | 72,270 | 42 | 48 | 48 | 0 |
| 735 | 73,022 | 72,878 | 48 | 49 | 47 | 0 |

So these generations never teach the net with more than three empty frames, and never at the start position itself.

## The same position with less history

Net 733, 861 positions from as many games of generation 735, which it had not trained on. Each was read with its whole history, and with its last k earlier moves only. Value
is win minus loss. "Error" is the mean distance to the reading with the whole history.

| Known earlier moves | Value error: empty | oldest repeated | live one repeated | Policy KL: empty | oldest | live | Same first move: empty | oldest | live |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | **0.920** | **0.050** | the same | 1.009 | 0.031 | the same | 0.47 | 0.91 | the same |
| 1 | 0.063 | 0.021 | 0.033 | 0.059 | 0.014 | 0.020 | 0.85 | 0.94 | 0.92 |
| 2 | 0.060 | 0.014 | 0.021 | 0.024 | 0.005 | 0.011 | 0.92 | 0.96 | 0.95 |
| 3 | 0.038 | 0.012 | 0.021 | 0.012 | 0.003 | 0.009 | 0.94 | 0.97 | 0.96 |
| 4 | 0.019 | 0.008 | 0.016 | 0.007 | 0.002 | 0.005 | 0.96 | 0.99 | 0.96 |
| 5 | 0.037 | 0.006 | 0.016 | 0.005 | 0.002 | 0.004 | 0.97 | 0.99 | 0.98 |
| 6 | 0.018 | 0.003 | 0.011 | 0.002 | 0.000 | 0.001 | 0.98 | 1.00 | 0.99 |

- **The finding holds, and it is one of the bare position.** Against the results of the games, the squared error of the value is 1.64 with seven empty frames, 0.54 with filled
  ones and 0.53 with the whole history. One known move already takes away most of the damage.
- **The oldest known position is the better one to repeat.** It beats the live one at each of the six numbers of known moves, in value and in policy; the 95 % intervals of all
  twelve differences exclude 0. `fill_lc0_history_repeat`, which the repository has for foreign nets, repeats the live one. lc0's encoder takes the oldest.

## The start of a game

There is no longer history to compare with, so two other rulers.

**The line's own rows at plies 4 to 6,** 2,223 of them from generations 721 to 735, read by net 720, which had not trained on them. Filled minus empty: policy loss +0.0004
[-0.0018, +0.0026], value loss -0.0006 [-0.0011, -0.0001]. The policy target leans towards the empty frames, because the search that made it saw them. Filling costs nothing here.

**Stockfish** (300,000 nodes) on 216 positions 0 to 6 plies after the start, from held-out book lines. Its value is win minus loss, for the side to move, from its own
win-draw-loss numbers (`UCI_ShowWDL`), not centipawns; the start position's +0.095 goes with +42 centipawns. Those numbers speak of Stockfish's games, not of ours, so the
distance serves to compare the two inputs and is not the net's error.

| Ply | Positions | Stockfish's value | Net, empty | Net, filled | Distance to Stockfish, empty | filled |
|---:|---:|---:|---:|---:|---:|---:|
| 0, the start position | 1 | +0.095 | **-1.000** | **+0.153** | 1.095 | 0.058 |
| 1 to 3 | 95 | +0.043 | +0.051 | +0.068 | 0.080 | 0.081 |
| 4 to 6 | 120 | +0.060 | +0.093 | +0.091 | 0.078 | 0.077 |

So the start position gets no exception, unlike under lc0's setting `fen_only`.

## After a search

The real engine process, over UCI, on 12 other positions with net 733. The reference is the same position sent with all the moves of its game.

| Sent as | Search | Value error: empty (`HistoryFill false`) | filled (`true`) | Same move: empty | filled |
|---|---:|---:|---:|---:|---:|
| bare FEN | `go nodes 1` | 0.207 | 0.058 | 5 of 12 | 10 of 12 |
| bare FEN | 256 | 0.032 | 0.010 | 8 of 12 | 10 of 12 |
| FEN and the last two moves | 256 | 0.023 | 0.008 | 9 of 12 | 11 of 12 |

With all moves sent, the option changed neither value nor move in any of the 12. After `go nodes 1` the engine reports the value of the first reply it
looked at, which already knows one earlier position. The root's own value was read inside the search, for the same 12 bare FENs and the start position: with the option off it
was -1.000 in 8 of the 13, with the option on +0.153 for the start position, and in all 13, both ways, exactly the net's answer to the row filled or left empty by hand. A user
hardly saw it, because every position below the root knows at least one earlier one and the search repairs most of the damage. What remains is about three times smaller with
the frames filled.

A fourth reading of five more positions, with 256 nodes only, agrees:

| Sent as | Value error: empty | filled | Same move: empty | filled |
|---|---:|---:|---:|---:|
| bare FEN | 0.036 | 0.016 | 4 of 5 | 5 of 5 |
| FEN and the last two moves | 0.028 | 0.011 | 5 of 5 | 5 of 5 |

Seventeen positions show that the option takes effect, not how much it is worth.

## Another net

The supervised base (a larger net, taught from another source), 60 positions: the same picture, so the default is not a matter of one net.

| Known earlier moves | Value error: empty | filled | Policy KL: empty | filled | Same first move: empty | filled |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.858 | 0.028 | 0.964 | 0.020 | 0.50 | 0.90 |
| 1 | 0.061 | 0.015 | 0.089 | 0.007 | 0.78 | 0.92 |
| 3 | 0.027 | 0.007 | 0.042 | 0.002 | 0.87 | 1.00 |

It gives the start position +0.025 with empty and +0.070 with filled frames, so it has no trouble with the start either way.

## Decision

1. **Fill the frames that do not exist with the oldest known position, always.** One rule for all cases: it is the closer input wherever that can be measured, and harmless at plies
   4 to 6, the only place where the net knows empty frames.
2. **An option, on by default,** because it changes what the engine plays in the first moves after a FEN, a short book line or the start position. `--no-history-fill` repeats an
   older match of that kind. With seven known positions nothing changes, so games from a 16-ply book line are not touched where the moves are sent. The wall-clock mode
   (`matched_time`) sends only the last position of an opening, so there every game changes, whatever the book ([protocol](../eval_protocol.md)). Match PF
   ([record](2026-12-21-puct-vs-fb-equal-nodes.md), on hold) sends the moves, but some lines of its book have only 4 plies: at a pin with this change both seats need
   `HistoryFill` false, by an amendment there.
3. **Only in the UCI engine.** Self-play, training and games in process keep their inputs byte for byte: 33 digests of encoders, searches and a small self-play batch are the
   same before and after, and so is every figure of the check against the sealed generation 735 (719 roots, 1,956 leaves).
4. **Left alone, and named:** the tools that read bare FENs with empty frames, whose banked numbers were made that way: `eval/puzzles.py` on an EPD file, `scripts/blindspot_panel.py`,
   and `scripts/value_regret.py`, `scripts/audit_targets.py` and `scripts/score_audit_v2.py` in their FEN-only modes.

## Limits

- Positions come from self-play. Nets of the long line and the supervised base were read, no others.
- When a FEN names an en-passant square, lc0 puts the pawn back in the filled frames. Ours does not; the net has a plane for that square.
- Nothing here is Elo. The search repairs much of the damage, as the table after a search shows.
- [Outputs of the readings](results/2026-12-25-missing-history-frames/). The scripts and the raw answers lie in the operations folder `BARE-FEN-20261225`.
