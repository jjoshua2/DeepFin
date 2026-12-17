# 2026-12-17 · Do the Stockfish driver's move checks give the same answers without python-chess?

**Identity check, no training compute. Result: IDENTICAL on every valid position and every FEN spelling tested; three kinds of difference remain on inputs no game produces (a promoted-king marker, a side without exactly one king, and moves python-chess allowed on positions it itself calls invalid), pinned by tests.**

## Question

`chess_anti_engine/stockfish/uci.py` checks two things before it sends a position to Stockfish:

- `_validated_searchmoves`: every `go searchmoves` token is well formed and legal in the FEN.
- `_validated_position_history`: a `(root_fen, root_moves)` history is legal and reproduces the requested FEN; the
  root is sent in canonical form.

Both ran on python-chess (`chess.Board(fen)`, `is_legal`, `push`, `fen()`). The history check is on the live selfplay
label path (`StockfishPool.submit` and `StockfishUCI.search` validate every label's history). The change reads both
with the native `Position` instead, so `stockfish/uci.py` no longer imports python-chess. The question is whether
every accepted value, every refusal message and every canonical root FEN stays the same.

## Method

`tests/test_stockfish_uci_native_check.py` keeps the python-chess definitions (as of `2a86205`) as the oracle and
compares the outcome of each call, value or refusal text, on a fixed seeded set:

- 10 random games of up to 100 plies from five roots (start, castling-rich, an en-passant root, a promotion root, a
  Black-to-move root with partial rights). At every ply: the history so far (cold and through the prefix cache), the
  history plus a king-takes-own-rook token, `a1a1`, `zz`, a final FEN the history does not reach (wrong position, wrong
  clocks); searchmoves of a legal subset, the four king-takes-own-rook spellings, and 2 × 6 random from-to tokens with
  and without a promotion. Castles are played half the time in their `e1h1` spelling.
- Castling-field spellings python-chess took: every one- and two-letter field of one side from `KQAHB` against eight
  of the other side's, both ways round, plus refused shapes (`kqKQ`, `KQkq-`, …), on eight placements (kings and rooks
  home, king moved, rooks off the corners, no rooks, one rook a side, inner and corner rooks, king left of e1), both
  sides to move: 7,024 FENs, each checked for the castle tokens and for one-move histories through every legal castle.
- Counter spellings (`+0`, `1_0`, Arabic-Indic digits, `0 0`, negatives, letters, one or no counter, seven fields) on
  the five roots, and 28 odd FENs (missing fields, phantom and bad en-passant squares, extra whitespace, `~` markers,
  the KELVIN SIGN king, bad placements, the empty string, a side not to move in check, en-passant squares with no pawn
  behind them). Every fifth ply of the random games also checks histories and captures for every en-passant square
  on the rank a double push skips.
- En passant onto an empty square with something else behind it: the seven positions the reviews found (a rook,
  bishop, knight or king where the captured pawn should be; histories whose requested FEN names such a square) and
  600 seeded random placements around such a square, each with every capture python-chess generated and a history
  check of the requested FEN.

Mutation check: dropping the inner-file castling rule, the counter rewrite or either half of the en-passant handling fails the tests.

## Result

Every comparison in the test set is identical (`2a86205` plus this change, 92 test cases). Two independent reviews
fuzzed both versions: about 20k random FENs (castling setups, en-passant fields, back-rank pawns, file letters, random
counters) with every pseudo-legal token, 12k requested-FEN variants of real game histories, 400k character mutations
of FENs, and 8 threads sharing the prefix cache. Both found en-passant cases: python-chess generated a capture onto an
empty en-passant square whatever stood behind it, and judged it with its own king-safety rules, under which a piece
standing where the captured pawn should be still counts (a rook there gives check along the rank, can pin and can
skewer). The native board has no such capture to test. Every en-passant capture is now decided by a repetition of
python-chess's rules (`_pychess_ep_captures`, read from the native board's pieces), and the requested FEN's
en-passant square is printed by them (`_pychess_printed_fen`).

The reviews' fuzz, re-run on the final version (seeds other than the tests'): 18,000 targeted en-passant placements
(22,012 captures, 12,221 requested-FEN histories), 4,000 random FENs with every pseudo-legal token, 18,000 history
variants of random games, and 60,000 character mutations of FENs comparing the parsed position's validity and printed
FEN. Every difference found is in the list below: 150 searchmoves tokens, all a back-rank pawn's double push (86) or a
king capture (64), and the lowercase `k~` spelling of the first item.

A third independent review of the final version found no difference outside the list either: about 820k searchmoves
comparisons on random positions (en-passant squares on any square, anything behind them, 0 to 2 kings a side, odd
castling fields), about 4.4M history comparisons on valid en-passant positions and en-passant-heavy games (cold and
through the prefix cache), 78k castle tokens over the full castling grammar, 120k Unicode character mutations, and 8
threads sharing the prefix cache. On 48k valid en-passant positions python-chess's legal en-passant captures always
equalled the native generator's, so the native `push` that plays an accepted capture never meets one it refuses.

What still differs, all pinned by tests in the same file:

- A king marked promoted (`K~`, crazyhouse notation; python-chess then stopped treating that piece as the king): the
  history check now refuses it as an unreadable FEN, and the searchmoves legality check is skipped as for any
  unreadable FEN.
- A FEN where a side does not have exactly one king: the searchmoves legality check is skipped (the native move
  generator needs one king a side; python-chess checked such moves without the king-safety rule). Stockfish cannot
  search such a FEN either. The history check refuses it as an invalid root, as before.
- Positions python-chess calls invalid because a pawn stands on its own back rank or the side not to move is in
  check: python-chess's generator still allowed that pawn's double push and capturing the king, and the searchmoves
  check accepted them; now they are refused as illegal. The history check already refused such roots.
- Minor: a non-string FEN raises `AttributeError` (the signature takes `str`; every caller passes one); with the
  interpreter's integer-digit limit raised above 4,300, a longer counter is refused here and was read there; a
  same-square token raises a plain `ValueError` with python-chess's text instead of its `InvalidMoveError` subclass.

Timing on 30 random 160-ply games, each history validated twice per ply as the label path does: about 123 → 58 µs per
history call, 67 → 56 µs per searchmoves call (two CPU runs in the cloud workspace, not the training host).

## Not covered

Live label callers pass positions reached by legal moves, which none of the remaining differences can be.
Deployment is the owner's separate step; a process that already loaded the old module keeps python-chess until it
restarts.
