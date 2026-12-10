#!/usr/bin/env python3
"""C Syzygy prober (``chess_anti_engine.tb._tb_ext``, vendored Fathom) vs python-chess.

Generates a deterministic sample of legal positions for every material class
the tables cover, probes each with python-chess (the oracle) and with the C
prober (through both the FEN entry and the CBoard entry), and banks every
observation plus a manifest under ``--out``. Optionally times both probers on
the same sample (single thread, CPU only).

Categories per material class (see docs/tablebase_prober.md for the mapping
and every expected difference):

* ``random``     uniformly placed legal positions, either side to move, halfmove
                 clock 0, 1, 50, 99, 100 or 1..98 (``_clock``);
* ``rule50_edge``  a ``random`` TB win/loss whose clock is set to straddle its
                 DTZ (``100 - |dtz| + {-1, 0, +1}``): the 50-move boundary;
* ``ep_decisive``  an ``ep`` position whose WDL differs with and without the
                 en-passant right (the tables do not store ep; the prober must
                 resolve the capture by search);
* ``ep``         a double pawn push just happened, en-passant square set;
* ``castling``   castling rights present -- neither prober may answer;
* ``bogus_ep``   a legal board given an arbitrary, often impossible, ep square
                 (see ``ep_must_be_refused`` for the one case the C prober
                 refuses where python-chess applies a nonsense capture);
* ``terminal``   checkmates and stalemates reached by one move from ``random``.
* ``ep_a1``      a FEN whose ep field is ``a1`` -- "no ep" for both readers;
* ``ep_origin_occupied``  a capturable ep square with an enemy pawn on ep-/+8
                 but ep+/-8 occupied: python-chess's status() calls it invalid,
                 both probers still capture the real pawn and must agree;
* ``castling_letters``  random ``KQkq`` letter sets on boards with and without
                 back-rank rooks/kings: the FEN reader must map them exactly as
                 python-chess's parser does (clean, stale and absent rights).

Root moves: for the first ``--root-per-class`` ``random`` positions of each
class (plus every ``rule50_edge`` and ``ep_decisive`` board), every legal
move's DTZ (from the mover's view) and Fathom's ``root_probe_dtz`` rank are
compared against the repo's python-chess root logic
(``tablebase._dtz_of_played_move``). The UCI root's actual pick
(``uci.tb_root.RootTablebase.root_move``, C tables) is then judged against an
independent python-chess oracle (``oracle_move_classes``): with
``Syzygy50MoveRule`` on, a move that certainly keeps the win within the clock
must be chosen when one exists, a drawing move must never lose, and the
reported WDL must match the chosen move's class; with the rule off, the pick
must hold the theoretical value.

``--edge-checks`` additionally probes, with the C prober only: positions with
more men than the tables hold, a directory missing the tables a capture
resolves into, and a WDL-only directory (no DTZ files) -- each must give "no
answer" (None) or the full-table answer, never a different value.

Usage (read-only tables; at most two worker processes)::

    PYTHONPATH=. nice -n 10 python3 -u scripts/tb_prober_equivalence.py \\
        --tables data/syzygy_3-4-5:data/syzygy_6 --out <dir> --workers 2 \\
        --per-men 3000 --edge-checks
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import chess
import chess.syzygy

SEPARATOR = ":"
_PROBE_ERRORS = (KeyError, IndexError, chess.syzygy.MissingTableError)


def material_classes(syzygy_path: str) -> list[str]:
    """Every WDL table stem (e.g. ``KQRvKN``) across all components."""
    stems: set[str] = set()
    for part in syzygy_path.split(SEPARATOR):
        for name in os.listdir(part):
            stem, ext = os.path.splitext(name)
            if ext == ".rtbw":
                stems.add(stem)
    return sorted(stems, key=lambda s: (len(s), s))


def open_python_tablebase(syzygy_path: str) -> chess.syzygy.Tablebase:
    tb = chess.syzygy.Tablebase(max_fds=None)
    for part in syzygy_path.split(SEPARATOR):
        tb.add_directory(part)
    return tb


# ---------------------------------------------------------------- sampling

_PIECE = {"K": chess.KING, "Q": chess.QUEEN, "R": chess.ROOK, "B": chess.BISHOP,
          "N": chess.KNIGHT, "P": chess.PAWN}
_PAWN_SQUARES = list(range(8, 56))


def _put(board: chess.Board, rng: random.Random, letters: str, color: chess.Color,
         free: list[int]) -> bool:
    for letter in letters:
        piece = _PIECE[letter]
        options = [sq for sq in free if piece != chess.PAWN or 8 <= sq < 56]
        if not options:
            return False
        sq = rng.choice(options)
        free.remove(sq)
        board.set_piece_at(sq, chess.Piece(piece, color))
    return True


def _clock(rng: random.Random) -> int:
    """Halfmove clock: the rule-50 edges (0, 1, 50, 99, 100) and the range between."""
    u = rng.random()
    if u < 0.4:
        return 0
    if u < 0.45:
        return 1
    if u < 0.5:
        return 50
    if u < 0.65:
        return 99
    if u < 0.7:
        return 100
    return rng.randint(1, 98)


def _orient(rng: random.Random, cls: str) -> tuple[str, str]:
    """(white letters, black letters) for one random colour assignment."""
    strong, weak = cls.split("v")
    return (strong, weak) if rng.random() < 0.5 else (weak, strong)


def gen_random(rng: random.Random, cls: str) -> chess.Board | None:
    white, black = _orient(rng, cls)
    board = chess.Board(None)
    free = list(range(64))
    if not (_put(board, rng, white, chess.WHITE, free) and _put(board, rng, black, chess.BLACK, free)):
        return None
    board.turn = rng.random() < 0.5
    board.halfmove_clock = _clock(rng)
    return board if board.is_valid() else None


def gen_ep(rng: random.Random, cls: str) -> chess.Board | None:
    white, black = _orient(rng, cls)
    stm = rng.random() < 0.5
    us, them = (white, black) if stm else (black, white)
    if "P" not in us or "P" not in them:
        return None
    f = rng.randrange(8)
    df = rng.choice([d for d in (-1, 1) if 0 <= f + d < 8])
    if stm:  # black just played f7-f5
        pawn_sq, ep_sq, origin = 32 + f, 40 + f, 48 + f
        capturer = 32 + f + df
    else:    # white just played f2-f4
        pawn_sq, ep_sq, origin = 24 + f, 16 + f, 8 + f
        capturer = 24 + f + df
    board = chess.Board(None)
    board.set_piece_at(pawn_sq, chess.Piece(chess.PAWN, not stm))
    board.set_piece_at(capturer, chess.Piece(chess.PAWN, stm))
    free = [sq for sq in range(64) if sq not in (pawn_sq, ep_sq, origin, capturer)]
    us_rest, them_rest = us.replace("P", "", 1), them.replace("P", "", 1)
    if not (_put(board, rng, us_rest, stm, free) and _put(board, rng, them_rest, not stm, free)):
        return None
    board.turn = stm
    board.ep_square = ep_sq
    board.halfmove_clock = 0  # a double push resets the clock
    return board if board.is_valid() else None


def gen_castling(rng: random.Random, cls: str) -> chess.Board | None:
    white, black = _orient(rng, cls)
    color = rng.random() < 0.5
    letters = white if color else black
    if "R" not in letters:
        return None
    king_sq = chess.E1 if color else chess.E8
    rook_sq = rng.choice([chess.H1, chess.A1] if color else [chess.H8, chess.A8])
    board = chess.Board(None)
    board.set_piece_at(king_sq, chess.Piece(chess.KING, color))
    board.set_piece_at(rook_sq, chess.Piece(chess.ROOK, color))
    free = [sq for sq in range(64) if sq not in (king_sq, rook_sq)]
    own_rest = letters.replace("K", "", 1).replace("R", "", 1)
    other = black if color else white
    if not (_put(board, rng, own_rest, color, free) and _put(board, rng, other, not color, free)):
        return None
    board.turn = rng.random() < 0.5
    board.castling_rights = chess.BB_SQUARES[rook_sq]
    board.halfmove_clock = _clock(rng)
    return board if board.is_valid() and board.castling_rights else None


def gen_edge_king(rng: random.Random, cls: str) -> chess.Board | None:
    """Like gen_random, but one king (random colour) on the board edge.

    Feeds the checkmate/stalemate search: mates in one are rare among
    uniformly placed positions and common with a king on the edge.
    """
    white, black = _orient(rng, cls)
    edge = [sq for sq in range(64) if chess.square_rank(sq) in (0, 7) or chess.square_file(sq) in (0, 7)]
    color = rng.random() < 0.5
    board = chess.Board(None)
    king_sq = rng.choice(edge)
    board.set_piece_at(king_sq, chess.Piece(chess.KING, color))
    free = [sq for sq in range(64) if sq != king_sq]
    own = (white if color else black).replace("K", "", 1)
    other = black if color else white
    if not (_put(board, rng, own, color, free) and _put(board, rng, other, not color, free)):
        return None
    board.turn = not color  # the edge king's opponent moves (and may mate)
    board.halfmove_clock = _clock(rng)
    return board if board.is_valid() else None


def gen_bogus_ep(rng: random.Random, cls: str) -> chess.Board | None:
    """A legal board given an en-passant square that may be IMPOSSIBLE.

    Half the time any square; otherwise a "victim" square: a side-to-move pawn
    beside an opponent piece on the capture rank (often the king), with the ep
    square behind that piece. Fathom's ep capture deletes whatever stands on
    ep-8/ep+8, so this is the case that used to crash it.
    """
    board = gen_random(rng, cls)
    if board is None:
        return None
    stm = board.turn
    if rng.random() < 0.5:
        board.ep_square = rng.randrange(0, 64) or None  # python-chess: 0 is no ep
        return board
    capture_rank = 4 if stm else 3
    victims = [sq for sq in chess.SquareSet(board.occupied_co[not stm])
               if chess.square_rank(sq) == capture_rank]
    if not victims:
        board.ep_square = rng.randrange(0, 64) or None  # python-chess: 0 is no ep
        return board
    victim = rng.choice(victims)
    side = [f for f in (chess.square_file(victim) - 1, chess.square_file(victim) + 1) if 0 <= f < 8]
    capturer = chess.square(rng.choice(side), capture_rank)
    if board.piece_at(capturer) is None and board.pawns & board.occupied_co[stm] and rng.random() < 0.8:
        # Move one of the side-to-move's pawns next to the victim.
        mover = rng.choice(list(chess.SquareSet(board.pawns & board.occupied_co[stm])))
        board.remove_piece_at(mover)
        board.set_piece_at(capturer, chess.Piece(chess.PAWN, stm))
    board.ep_square = victim + (8 if stm else -8)
    plain = board.copy(stack=False)
    plain.ep_square = None
    return board if plain.is_valid() else None  # only the ep square may be wrong


def ep_must_be_refused(board: chess.Board) -> bool:
    """The C prober refuses (ValueError) exactly these ep positions.

    A side-to-move pawn can capture onto the ep square, but the square behind
    it (ep-8 / ep+8, which the capture removes) is not an enemy pawn.
    python-chess would apply that nonsense capture (removing a knight, or the
    king); the C prober treats the board as illegal instead, as python-chess's
    own ``status()`` does (STATUS_INVALID_EP_SQUARE). Every other ep square --
    including a real enemy pawn with something standing on ep+8/ep-8, which
    python-chess's status() also calls invalid -- gives python-chess's values.
    """
    if not board.ep_square or not any(board.generate_pseudo_legal_ep()):
        return False
    behind = board.ep_square - 8 if board.turn else board.ep_square + 8
    return not board.pawns & board.occupied_co[not board.turn] & chess.BB_SQUARES[behind]


def expected_answers(tb: chess.syzygy.Tablebase, board: chess.Board):
    """(answer for the FEN path, answer for the CBoard path), each (wdl, dtz).

    Both are python-chess's answer, except: an ep square ``ep_must_be_refused``
    flags is REFUSED on both paths; and CBoard keeps corner castling bits only,
    so a right on a non-corner rook (python-chess KeyError) is invisible to it
    -- its expected answer is the board with the corner rights alone.
    """
    if ep_must_be_refused(board):
        return (REFUSED, REFUSED), (REFUSED, REFUSED)
    want = py_probe(tb, board)
    cb_want = want
    if board.castling_rights & ~chess.BB_CORNERS:
        corner_only = board.copy(stack=False)
        corner_only.castling_rights = board.castling_rights & chess.BB_CORNERS
        cb_want = py_probe(tb, corner_only)
    return want, cb_want


def _with_field(fen: str, index: int, value: str) -> str:
    parts = fen.split(" ")
    parts[index] = value
    return " ".join(parts)


def gen_ep_a1(rng: random.Random, cls: str) -> str | None:
    """A FEN whose ep field is ``a1`` (square 0): "no ep" for python-chess."""
    board = gen_random(rng, cls)
    return None if board is None else _with_field(board.fen(), 3, "a1")


def gen_ep_origin_occupied(rng: random.Random, cls: str) -> chess.Board | None:
    """A real double push, then some piece placed on the square it came from.

    python-chess's status() calls this ep square invalid, but the capture only
    removes the enemy pawn, so both probers must give the same value.
    """
    board = gen_ep(rng, cls)
    if board is None or board.ep_square is None:
        return None
    origin = board.ep_square + (8 if board.turn else -8)
    movers = [sq for sq in chess.SquareSet(board.occupied)
              if board.piece_type_at(sq) not in (chess.KING, chess.PAWN)]
    if not movers or board.piece_at(origin) is not None:
        return None
    sq = rng.choice(movers)
    piece = board.remove_piece_at(sq)
    assert piece is not None
    board.set_piece_at(origin, piece)
    plain = board.copy(stack=False)
    plain.ep_square = None
    return board if plain.is_valid() else None


_CASTLING_LETTERS = ["K", "Q", "k", "q", "KQ", "kq", "Kk", "Qq", "KQkq", "Kq", "Qk"]


def gen_castling_letters(rng: random.Random, cls: str) -> str | None:
    """A FEN with castling letters the placement may not back (python-chess's
    parser keeps, drops or re-targets each letter by its own rules)."""
    board = gen_random(rng, cls)
    if board is None:
        return None
    if rng.random() < 0.5:  # sometimes put a king on its home square
        color = rng.random() < 0.5
        king = board.king(color)
        home = chess.E1 if color else chess.E8
        if king is not None and board.piece_at(home) is None:
            board.remove_piece_at(king)
            board.set_piece_at(home, chess.Piece(chess.KING, color))
            if not board.is_valid():
                return None
    return _with_field(board.fen(), 2, rng.choice(_CASTLING_LETTERS))


def terminal_children(board: chess.Board) -> list[chess.Board]:
    out = []
    for move in list(board.legal_moves):
        board.push(move)
        try:
            if board.is_checkmate() or board.is_stalemate():
                out.append(board.copy(stack=False))
        finally:
            board.pop()
    return out


# ---------------------------------------------------------------- probing

REFUSED = "ValueError"


def _c_call(fn, arg) -> int | str | None:
    try:
        return fn(arg)
    except ValueError:
        return REFUSED


def py_probe(tb: chess.syzygy.Tablebase, board: chess.Board) -> tuple[int | None, int | None]:
    try:
        wdl: int | None = int(tb.probe_wdl(board))
    except _PROBE_ERRORS:
        wdl = None
    try:
        dtz: int | None = int(tb.probe_dtz(board))
    except _PROBE_ERRORS:
        dtz = None
    return wdl, dtz


def fathom_rank(dtz: int, clock: int) -> int:
    """Fathom root_probe_dtz's rank for a move, hasRepeated=False (tbprobe.c)."""
    if dtz > 0:
        return 1000 if dtz + clock <= 99 else 1000 - (dtz + clock)
    if dtz < 0:
        return -1000 if -dtz * 2 + clock < 100 else -1000 + (-dtz + clock)
    return 0


def _dtz_ignoring_fifty(child: chess.Board, tb: chess.syzygy.Tablebase) -> int:
    """``_dtz_of_played_move`` without its fifty-move short-circuit."""
    if child.is_checkmate():
        return 1
    if child.is_stalemate() or child.is_insufficient_material() or child.is_repetition(3):
        return 0
    if child.halfmove_clock == 0:
        return {2: 1, 1: 101, 0: 0, -1: -101, -2: -1}[-int(tb.probe_wdl(child))]
    child_dtz = int(tb.probe_dtz(child))
    if child_dtz > 0:
        return -child_dtz - 1
    if child_dtz < 0:
        return -child_dtz + 1
    return 0


def py_root(board: chess.Board, tb: chess.syzygy.Tablebase) -> list[tuple[str, int, int, bool]] | None:
    from chess_anti_engine.tablebase import _dtz_of_played_move

    rows = []
    for move in list(board.legal_moves):
        board.push(move)
        try:
            dtz = _dtz_of_played_move(board, tb)
            raw = _dtz_ignoring_fifty(board, tb)
            fifty = board.is_fifty_moves() and not board.is_checkmate()
        except _PROBE_ERRORS:
            return None
        finally:
            board.pop()
        rows.append((move.uci(), dtz, raw, fifty))
    return rows


def compare_root(board: chess.Board, py_rows, c_rows) -> dict[str, Any]:
    from chess_anti_engine.tablebase import _rule50_dtz_key

    out: dict[str, Any] = {"ok": True, "fifty_moves": 0, "n_moves": 0, "why": ""}
    if py_rows is None or c_rows is None:
        out["ok"] = (py_rows is None) == (c_rows is None)
        out["why"] = "" if out["ok"] else f"availability py={py_rows is None} c={c_rows is None}"
        return out
    py = {u: (d, raw, fifty) for u, d, raw, fifty in py_rows}
    c = {u: (d, r) for u, d, r, _ in c_rows}
    out["n_moves"] = len(c)
    if set(py) != set(c):
        out.update(ok=False, why="move sets differ")
        return out
    clock = board.halfmove_clock
    for u, (d, raw, fifty) in py.items():
        cd, cr = c[u]
        expect = raw if fifty else d
        out["fifty_moves"] += int(fifty and raw != d)
        if cd != expect or cr != fathom_rank(expect, clock):
            out.update(ok=False, why=f"{u}: py dtz={d} raw={raw} fifty={fifty} c dtz={cd} rank={cr}")
            return out
    if py and out["fifty_moves"] == 0:
        # Outside the fifty-claim divergence the repo's root pick must be one
        # of Fathom's top-ranked moves (Fathom ties wins inside a bucket; the
        # repo breaks those ties by distance).
        best = max(py, key=lambda u: _rule50_dtz_key(py[u][0], clock))
        top = max(r for _, r in c.values())
        out["py_best_in_fathom_top"] = c[best][1] == top
        if c[best][1] != top:
            out.update(ok=False, why=f"repo root pick {best} not in Fathom's top rank")
    return out


# ------------------------------------------------- root move-choice oracle
#
# Move classes from the MOVER's point of view, computed from python-chess
# probes only (no repo helper). Conventions:
#
# * DTZ is python-chess's ``probe_dtz`` (= Fathom's ``probe_dtz``): plies to
#   the next zeroing move, which "can be off by one" (a stored n may mean
#   n + 1) except for positions exactly on the 50-move edge.
# * Engine convention for the 50-move rule (Stockfish, Fathom, cutechess
#   adjudication): a position with the clock at 100 or more is drawn unless it
#   is checkmate. From a child with clock k whose side to move loses with a
#   stored distance n (real n or n + 1), the winner's zeroing move lands in
#   time iff ``k + real <= 100``: certain when ``k + n <= 99``, ON THE EDGE
#   (possibly off by one) when ``k + n == 100``, a 50-move draw otherwise.
WIN_CERTAIN, WIN_EDGE, WIN_RULE_DRAW, DRAW = 4, 3, 1, 0
LOSS_RULE_DRAW, LOSS_EDGE, LOSS_CERTAIN = -1, -3, -4
_CLASS_NAME = {4: "win", 3: "win_edge", 1: "cursed_draw", 0: "draw", -1: "blessed_draw",
               -3: "loss_edge", -4: "loss"}


def oracle_move_classes(board: chess.Board, tb: chess.syzygy.Tablebase, *,
                        rule50: bool = True) -> dict[str, int] | None:
    """uci -> class (constants above) for every legal move; None if a probe fails.

    ``rule50=False`` (``Syzygy50MoveRule`` off) collapses to the theoretical
    value: WIN_CERTAIN / DRAW / LOSS_CERTAIN.
    """
    out: dict[str, int] = {}
    for move in list(board.legal_moves):
        board.push(move)
        try:
            if board.is_checkmate():
                cls = WIN_CERTAIN
            elif (board.is_stalemate() or board.is_insufficient_material()
                  or (rule50 and board.halfmove_clock >= 100)):
                cls = DRAW
            elif board.halfmove_clock == 0:
                w = -int(tb.probe_wdl(board))
                if not rule50:
                    cls = WIN_CERTAIN if w > 0 else LOSS_CERTAIN if w < 0 else DRAW
                else:
                    cls = {2: WIN_CERTAIN, 1: WIN_RULE_DRAW, 0: DRAW,
                           -1: LOSS_RULE_DRAW, -2: LOSS_CERTAIN}[w]
            else:
                d = int(tb.probe_dtz(board))  # child's view
                k = board.halfmove_clock
                if d == 0:
                    cls = DRAW
                elif not rule50:
                    cls = WIN_CERTAIN if d < 0 else LOSS_CERTAIN
                elif d < 0:
                    cls = (WIN_CERTAIN if k - d <= 99 else WIN_EDGE if k - d == 100
                           else WIN_RULE_DRAW)
                else:
                    cls = (LOSS_CERTAIN if k + d <= 99 else LOSS_EDGE if k + d == 100
                           else LOSS_RULE_DRAW)
        except _PROBE_ERRORS:
            return None
        finally:
            board.pop()
        out[move.uci()] = cls
    return out


def _expected_reported_wdl(cls: int) -> set[int]:
    """WDL ``root_move`` may report for a pick of this class (rule50 on)."""
    return {WIN_CERTAIN: {2}, WIN_EDGE: {2, 1}, WIN_RULE_DRAW: {1}, DRAW: {0},
            LOSS_RULE_DRAW: {-1}, LOSS_EDGE: {-2, -1}, LOSS_CERTAIN: {-2}}[cls]


def judge_root_pick(classes: dict[str, int], pick: str, reported_wdl: int, *,
                    rule50: bool) -> str:
    """'' when ``pick`` is acceptable under the oracle, else why not.

    Hard rules: the best available class tier must be chosen -- a certain win
    if one exists, else an edge win (Stockfish ranks it above every draw),
    else any drawing move (never a loss) when one exists, else an edge loss
    over a certain loss. The reported WDL must match the pick's class.
    """
    best = max(classes.values())
    got = classes[pick]
    if rule50:
        tiers = [(WIN_CERTAIN, {WIN_CERTAIN}), (WIN_EDGE, {WIN_EDGE}),
                 (WIN_RULE_DRAW, {WIN_RULE_DRAW, DRAW, LOSS_RULE_DRAW}),
                 (DRAW, {DRAW, LOSS_RULE_DRAW}), (LOSS_RULE_DRAW, {LOSS_RULE_DRAW}),
                 (LOSS_EDGE, {LOSS_EDGE}), (LOSS_CERTAIN, {LOSS_CERTAIN})]
        allowed = next(ok for tier, ok in tiers if best >= tier)
        if got not in allowed:
            return (f"pick {pick} is {_CLASS_NAME[got]} but best available is "
                    f"{_CLASS_NAME[best]}")
        if reported_wdl not in _expected_reported_wdl(got):
            return f"pick {pick} ({_CLASS_NAME[got]}) reported wdl {reported_wdl}"
        return ""
    if got != best:
        return f"pick {pick} is {_CLASS_NAME[got]} but best available is {_CLASS_NAME[best]}"
    want = 2 if got > 0 else -2 if got < 0 else 0
    if reported_wdl != want:
        return f"pick {pick} ({_CLASS_NAME[got]}) reported wdl {reported_wdl}, want {want}"
    return ""


def loaded_tables_for_harness(syzygy_path: str):
    """A ``tb_root.LoadedTables`` for the CURRENT ``_tb_ext`` set, without
    ``tb_root.load``'s eager validation of every table (the harness only needs
    the handle; ``deepfin --selfcheck`` validates)."""
    from chess_anti_engine.tb import _tb_ext
    from chess_anti_engine.uci import tb_root

    n_wdl, n_dtz, largest_dtz = _tb_ext.table_counts()
    return tb_root.LoadedTables(
        configured=tb_root.normalise_path(syzygy_path), resolved=str(_tb_ext.path()),
        largest=int(_tb_ext.largest()), n_wdl=int(n_wdl), n_dtz=int(n_dtz),
        largest_dtz=int(largest_dtz), generation=tb_root._current_generation(),
        c_generation=int(_tb_ext.generation()),
        largest_wdl=max((len(n) - 1 for n, _ in _tb_ext.table_names()), default=0),
    )


def check_root_pick(board: chess.Board, tb: chess.syzygy.Tablebase, tables) -> dict[str, Any]:
    """The UCI root pick (C) vs the oracle, with the 50-move rule on and off."""
    from chess_anti_engine.position import from_fen
    from chess_anti_engine.uci.tb_root import RootTablebase

    out: dict[str, Any] = {"pick_ok": True, "pick_why": "", "picks": {}}
    for rule50 in (True, False):
        classes = oracle_move_classes(board, tb, rule50=rule50)
        # The root alone (no history), as the engine's `Position` (#1831 slice 8).
        got = RootTablebase(tables, rule50=rule50).root_move(from_fen(board.fen(en_passant="fen")))
        key = "rule50" if rule50 else "no_rule50"
        if classes is None or not classes:
            # Oracle could not resolve every child: the C root may still answer
            # only if python-chess's own root logic also answers (compare_root).
            out["picks"][key] = None if got is None else [got[0], got[1]]
            continue
        if got is None:
            out["picks"][key] = None
            if not board.is_game_over(claim_draw=False):
                out.update(pick_ok=False, pick_why=f"{key}: no C root answer, oracle {classes}")
            continue
        move, wdl = got
        out["picks"][key] = [move, wdl, classes[move]]
        why = judge_root_pick(classes, move, wdl, rule50=rule50)
        if why:
            out.update(pick_ok=False, pick_why=f"{key}: {why}; classes {classes}")
            return out
    return out


def gen_rule50_edge(rng: random.Random, cls: str, tb: chess.syzygy.Tablebase) -> chess.Board | None:
    """A decisive ``random`` board with its clock moved onto the 50-move edge."""
    board = gen_random(rng, cls)
    if board is None:
        return None
    board.halfmove_clock = 0
    try:
        dtz = int(tb.probe_dtz(board))
    except _PROBE_ERRORS:
        return None
    if dtz == 0 or abs(dtz) > 100:
        return None
    board.halfmove_clock = max(0, min(100, 100 - abs(dtz) + rng.choice((-1, 0, 1))))
    return board


def gen_ep_decisive(rng: random.Random, cls: str, tb: chess.syzygy.Tablebase) -> chess.Board | None:
    """An ``ep`` board whose WDL changes when the en-passant right is removed."""
    board = gen_ep(rng, cls)
    if board is None or not board.has_legal_en_passant():
        return None
    plain = board.copy(stack=False)
    plain.ep_square = None
    try:
        if int(tb.probe_wdl(board)) == int(tb.probe_wdl(plain)):
            return None
    except _PROBE_ERRORS:
        return None
    return board


def _table_file(syzygy_path: str, name: str) -> str | None:
    for part in syzygy_path.split(SEPARATOR):
        full = os.path.join(part, name)
        if os.path.exists(full):
            return full
    return None


def _link_dir(syzygy_path: str, dest: Path, names: list[str]) -> list[str]:
    """``dest`` holding symlinks to exactly ``names`` (those that exist)."""
    dest.mkdir(parents=True, exist_ok=True)
    for old in dest.iterdir():
        old.unlink()
    linked = []
    for name in names:
        src = _table_file(syzygy_path, name)
        if src is not None:
            os.symlink(os.path.realpath(src), dest / name)  # absolute: a relative target dangles
            linked.append(name)
    return linked


def edge_checks(syzygy_path: str, tmp: Path, *, seed: int = 20261201, n: int = 200) -> dict[str, Any]:
    """C-only availability checks; every answer must be None or the full answer.

    * ``above_tables``: positions with one man more than the loaded tables'
      largest (7-man on the production pair): WDL, DTZ and root all None;
    * ``missing_subtables``: a directory holding ONE material's WDL+DTZ but not
      the smaller tables its captures resolve into;
    * ``wdl_only``: every 3- and 4-man WDL file but no DTZ file. A DTZ (and a
      root) may still be answered when zeroing moves decide it -- both probers
      shortcut those without the DTZ file -- but must then equal the full set's.

    python-chess on the full path is the oracle for WDL/DTZ, the full set's C
    root rows (checked against python-chess by the main loop) for the root.
    The C table set is left re-initialised on ``syzygy_path``.
    """
    from chess_anti_engine.tb import _tb_ext

    rng = random.Random(seed)
    full_tb = open_python_tablebase(syzygy_path)
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    tally: Counter[str] = Counter()

    def c_answers(fen: str) -> tuple[Any, Any, Any]:
        return (_c_call(_tb_ext.probe_wdl_fen, fen), _c_call(_tb_ext.probe_dtz_fen, fen),
                _c_call(_tb_ext.probe_root_fen, fen))

    def record(check: str, board: chess.Board, got, want_wdl, want_dtz, *,
               want_root: Any = None) -> None:
        """``want_root``: the full set's C root rows (checked against python-chess
        by the main loop); a partial set's root must be None or equal them."""
        c_wdl, c_dtz, c_root = got
        bad = []
        if c_wdl is not None and c_wdl != want_wdl:
            bad.append(f"wdl {c_wdl} != full {want_wdl}")
        # A DTZ can be answered without the DTZ file when a zeroing move decides
        # it (Fathom's and python-chess's probe_dtz shortcut): fine if equal.
        if c_dtz is not None and c_dtz != want_dtz:
            bad.append(f"dtz {c_dtz} != full {want_dtz}")
        if c_root is not None and c_root != want_root:
            bad.append(f"root {c_root} != full {want_root}")
        tally[f"{check}_n"] += 1
        tally[f"{check}_wdl_none"] += c_wdl is None
        tally[f"{check}_dtz_none"] += c_dtz is None
        row = {"check": check, "fen": board.fen(), "c": [c_wdl, c_dtz, c_root is not None],
               "full": [want_wdl, want_dtz], "bad": "; ".join(bad)}
        rows.append(row)
        if bad:
            failures.append(row)

    try:
        _tb_ext.init(syzygy_path)
        largest = int(_tb_ext.largest())
        # Above the tables: one more man than the largest table.
        above = {7: ["KQRPvKRP", "KRBPvKRN", "KQPPvKQP"], 6: ["KQRvKRP", "KRPPvKR"],
                 5: ["KQRvKR", "KRPvKP"], 4: ["KQvKR", "KPvKP"]}.get(largest + 1, [])
        for cls in above:
            got_n = tries = 0
            while got_n < n // max(1, len(above)) and tries < n * 50:
                tries += 1
                b = gen_random(rng, cls)
                if b is None:
                    continue
                got_n += 1
                record("above_tables", b, c_answers(b.fen()), None, None)
        # One material without its capture targets.
        samples: dict[str, list[tuple[chess.Board, Any]]] = {}
        for cls in ("KQvKR", "KRvKN", "KQRvKR", "KRPvKR", "KPvKP", "KRvKP", "KBNvK"):
            if _table_file(syzygy_path, f"{cls}.rtbw") is None:
                continue
            got_n = 0
            while got_n < n // 4:
                b = gen_random(rng, cls)
                if b is not None:
                    got_n += 1
                    samples.setdefault(cls, []).append((b, _c_call(_tb_ext.probe_root_fen, b.fen())))
        for cls in ("KQvKR", "KRvKN", "KQRvKR", "KRPvKR"):
            if _table_file(syzygy_path, f"{cls}.rtbw") is None:
                continue
            _link_dir(syzygy_path, tmp / "missing", [f"{cls}.rtbw", f"{cls}.rtbz"])
            _tb_ext.init(str(tmp / "missing"))
            for b, full_root in samples[cls]:
                record("missing_subtables", b, c_answers(b.fen()), *py_probe(full_tb, b),
                       want_root=full_root)
        # WDL files only.
        wdl_names = [f"{c}.rtbw" for c in material_classes(syzygy_path) if len(c) - 1 <= 4]
        _link_dir(syzygy_path, tmp / "wdl_only", wdl_names)
        _tb_ext.init(str(tmp / "wdl_only"))
        for cls in ("KQvKR", "KPvKP", "KRvKP", "KBNvK"):
            for b, full_root in samples.get(cls, []):
                record("wdl_only", b, c_answers(b.fen()), *py_probe(full_tb, b),
                       want_root=full_root)
    finally:
        _tb_ext.init(syzygy_path)
        full_tb.close()
    return {"failures": len(failures), "tally": dict(tally), "failed_rows": failures[:200],
            "rows": rows}


def _flags(board: chess.Board) -> dict[str, Any]:
    def safe(fn, default):
        try:
            return fn()
        except Exception:  # an impossible ep square can confuse python-chess
            return default

    legal = safe(lambda: list(board.legal_moves), [])
    return {
        "stm": "w" if board.turn else "b",
        "clock": board.halfmove_clock,
        "ep_legal": safe(board.has_legal_en_passant, False),
        "has_capture": any(board.is_capture(m) for m in legal),
        "has_pawn_move": any(board.piece_type_at(m.from_square) == chess.PAWN for m in legal),
        "mate": safe(board.is_checkmate, False),
        "stalemate": safe(board.is_stalemate, False),
        "in_check": safe(board.is_check, False),
        # Side-to-move pawns on their 7th rank (promotion next) / 2nd rank
        # (double push available).
        "pawn_7th": bool(board.pawns & board.occupied_co[board.turn]
                         & (chess.BB_RANK_7 if board.turn else chess.BB_RANK_2)),
        "pawn_2nd": bool(board.pawns & board.occupied_co[board.turn]
                         & (chess.BB_RANK_2 if board.turn else chess.BB_RANK_7)),
        "men": chess.popcount(board.occupied),
    }


def run_class(job: tuple[str, str, int, int, int, int]) -> dict[str, Any]:
    cls, syzygy_path, seed, per_class, root_per_class, terminal_cap = job
    from chess_anti_engine.encoding._lc0_ext import CBoard
    from chess_anti_engine.tb import _tb_ext

    # path() reports symlink-resolved absolute components; compare like with like
    # or every class job would re-init the tables.
    resolved = os.pathsep.join(os.path.realpath(c) for c in syzygy_path.split(os.pathsep))
    if _tb_ext.path() != resolved:
        _tb_ext.init(syzygy_path)
    tb = _PY_TB.get(syzygy_path)
    if tb is None:
        tb = _PY_TB[syzygy_path] = open_python_tablebase(syzygy_path)

    rng = random.Random(f"{seed}:{cls}")
    boards: list[tuple[str, chess.Board, str]] = []
    seen: set[str] = set()

    def add(cat: str, b: chess.Board | str | None) -> bool:
        """``b`` is a board, or a FEN string (classes whose FEN text matters)."""
        if b is None:
            return False
        if isinstance(b, str):
            fen, board = b, chess.Board(b)
        else:
            fen, board = b.fen(en_passant="fen"), b
        if fen in seen:
            return False
        seen.add(fen)
        boards.append((cat, board, fen))
        return True

    randoms: list[chess.Board] = []
    attempts = 0
    while len(randoms) < per_class and attempts < per_class * 200:
        attempts += 1
        b = gen_random(rng, cls)
        if add("random", b):
            assert b is not None
            randoms.append(b)
    for gen, cat, want in ((gen_ep, "ep", per_class // 8), (gen_castling, "castling", 8),
                           (gen_bogus_ep, "bogus_ep", per_class // 8),
                           (gen_ep_a1, "ep_a1", per_class // 40),
                           (gen_ep_origin_occupied, "ep_origin_occupied", per_class // 16),
                           (gen_castling_letters, "castling_letters", per_class // 16)):
        got = tries = 0
        while got < want and tries < want * 200:
            tries += 1
            got += add(cat, gen(rng, cls))
    extra_roots: list[chess.Board] = []
    for tb_gen, cat, want in ((gen_rule50_edge, "rule50_edge", max(2, per_class // 8)),
                              (gen_ep_decisive, "ep_decisive", max(1, per_class // 16))):
        got = tries = 0
        while got < want and tries < want * 200:
            tries += 1
            b = tb_gen(rng, cls, tb)
            if add(cat, b):
                assert b is not None
                extra_roots.append(b)
                got += 1
    term = tries = 0
    while term < terminal_cap and tries < terminal_cap * 100:
        tries += 1
        parent = gen_edge_king(rng, cls)
        if parent is None:
            continue
        for child in terminal_children(parent):
            if term >= terminal_cap:
                break
            term += add("terminal", child)

    rows = []
    mismatches = []
    for cat, b, fen in boards:
        (py_wdl, py_dtz), cb_want = expected_answers(tb, b)
        noncorner = bool(b.castling_rights & ~chess.BB_CORNERS)
        cb = CBoard.from_board(b)
        c_wdl = _c_call(_tb_ext.probe_wdl_fen, fen)
        c_dtz = _c_call(_tb_ext.probe_dtz_fen, fen)
        cb_wdl = _c_call(_tb_ext.probe_wdl, cb)
        cb_dtz = _c_call(_tb_ext.probe_dtz, cb)
        row = {"key": fen, "cls": cls, "cat": cat, **_flags(b),
               "py_wdl": py_wdl, "py_dtz": py_dtz, "c_wdl": c_wdl, "c_dtz": c_dtz,
               "cb_wdl": cb_wdl, "cb_dtz": cb_dtz, "cb_noncorner_castling": noncorner}
        rows.append(row)
        if not ((py_wdl, py_dtz) == (c_wdl, c_dtz) and cb_want == (cb_wdl, cb_dtz)):
            mismatches.append(row)

    root_rows = []
    tables = loaded_tables_for_harness(syzygy_path)
    for b in randoms[:root_per_class] + extra_roots:
        if b.is_checkmate() or b.is_stalemate():
            continue
        py_rows = py_root(b, tb)
        c_rows = _tb_ext.probe_root(CBoard.from_board(b))
        cmp = compare_root(b, py_rows, c_rows)
        pick = check_root_pick(b, tb, tables)
        if not pick["pick_ok"]:
            cmp["ok"] = False
            cmp["why"] = (cmp["why"] + "; " if cmp["why"] else "") + pick["pick_why"]
        root_rows.append({"key": b.fen(en_passant="fen"), "cls": cls, "clock": b.halfmove_clock,
                          "py": py_rows, "c": c_rows, **cmp, "picks": pick["picks"]})
    return {"cls": cls, "rows": rows, "mismatches": mismatches, "root": root_rows}


_PY_TB: dict[str, chess.syzygy.Tablebase] = {}


def _worker_init() -> None:
    try:
        os.nice(10)
    except OSError:
        pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def throughput(rows: list[dict[str, Any]], syzygy_path: str) -> dict[str, Any]:
    """Single-thread probes/second on the probeable part of the sample."""
    from chess_anti_engine.encoding._lc0_ext import CBoard
    from chess_anti_engine.tb import _tb_ext

    _tb_ext.init(syzygy_path)
    tb = open_python_tablebase(syzygy_path)
    probeable = [r["key"] for r in rows if isinstance(r["py_wdl"], int) and isinstance(r["py_dtz"], int)]
    boards = [chess.Board(fen) for fen in probeable]
    cbs = [CBoard.from_board(b) for b in boards]

    def timed(fn, items) -> float:
        t0 = time.perf_counter()
        for item in items:
            fn(item)
        return time.perf_counter() - t0

    plan = [
        ("python-chess probe_wdl", tb.probe_wdl, boards),
        ("C probe_wdl(CBoard)", _tb_ext.probe_wdl, cbs),
        ("C probe_wdl_fen", _tb_ext.probe_wdl_fen, probeable),
        ("python-chess probe_dtz", tb.probe_dtz, boards),
        ("C probe_dtz(CBoard)", _tb_ext.probe_dtz, cbs),
        ("C probe_dtz_fen", _tb_ext.probe_dtz_fen, probeable),
    ]
    out: dict[str, Any] = {"n_positions": len(probeable), "passes": []}
    for pass_idx in range(2):  # pass 0 also warms the page cache for both
        res = {}
        for name, fn, items in plan:
            secs = timed(fn, items)
            res[name] = {"seconds": round(secs, 3), "probes_per_s": round(len(items) / secs, 1)}
        out["passes"].append(res)
        print(f"throughput pass {pass_idx}: {json.dumps(res)}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", "--syzygy-path", dest="syzygy_path", required=True,
                    help="':'-separated Syzygy directories (read-only)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=20261114)
    ap.add_argument("--per-class", type=int, default=360)
    ap.add_argument("--per-men", type=int, default=0,
                    help="instead of --per-class: about this many random positions per man "
                         "count, split evenly over that count's material classes")
    ap.add_argument("--root-per-class", type=int, default=10)
    ap.add_argument("--terminal-cap", type=int, default=30)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--classes", default="", help="comma list to restrict (pilot runs)")
    ap.add_argument("--throughput", action="store_true")
    ap.add_argument("--edge-checks", action="store_true",
                    help="also run the C-only availability checks (edge_checks)")
    args = ap.parse_args()
    if args.workers > 2:
        ap.error("at most 2 workers beside a live run")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    args.out.mkdir(parents=True, exist_ok=True)
    classes = material_classes(args.syzygy_path)
    if args.classes:
        wanted = set(args.classes.split(","))
        classes = [c for c in classes if c in wanted]
    per_class: dict[str, int] = dict.fromkeys(classes, int(args.per_class))
    if args.per_men:
        men = Counter(len(c) - 1 for c in classes)
        per_class = {c: max(8, -(-args.per_men // men[len(c) - 1])) for c in classes}
    jobs = [(c, args.syzygy_path, args.seed, per_class[c], args.root_per_class, args.terminal_cap)
            for c in classes]
    edge = edge_checks(args.syzygy_path, args.out / "edge_tmp") if args.edge_checks else None
    if edge is not None:
        print(f"edge checks: {json.dumps({k: v for k, v in edge.items() if k != 'rows'})}", flush=True)
    t0 = time.time()
    positions_path = args.out / "positions.jsonl.gz"
    root_path = args.out / "root_moves.jsonl.gz"
    all_rows: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    root_bad: list[dict[str, Any]] = []
    tally: Counter[str] = Counter()
    root_tally: Counter[str] = Counter()
    by_class: dict[str, Counter[str]] = {}
    with gzip.open(positions_path, "wt") as pf, gzip.open(root_path, "wt") as rf, \
            mp.get_context("spawn").Pool(args.workers, initializer=_worker_init) as pool:
        for i, res in enumerate(pool.imap(run_class, jobs)):
            cnt = by_class.setdefault(res["cls"], Counter())
            for row in res["rows"]:
                pf.write(json.dumps(row) + "\n")
                all_rows.append(row)
                cats = [row["cat"], f"stm_{row['stm']}",
                        "clock0" if row["clock"] == 0 else ("clock99+" if row["clock"] >= 99 else "clock1-98")]
                cats += [f"men{row['men']}"]
                if row["clock"] in (1, 50, 99, 100):
                    cats.append(f"clock{row['clock']}")
                for flag in ("in_check", "pawn_7th", "pawn_2nd"):
                    if row[flag]:
                        cats.append(flag)
                if row["ep_legal"]:
                    cats.append("ep_legal")
                if row["has_capture"]:
                    cats.append("has_capture")
                if row["has_pawn_move"]:
                    cats.append("has_pawn_move")
                if row["mate"]:
                    cats.append("checkmate")
                if row["stalemate"]:
                    cats.append("stalemate")
                if row["py_wdl"] in (1, -1):
                    cats.append("cursed_win" if row["py_wdl"] == 1 else "blessed_loss")
                if row["cb_noncorner_castling"]:
                    cats.append("cboard_noncorner_castling")
                if row["py_wdl"] == REFUSED:
                    cats.append("refused_impossible_ep")
                if row["py_wdl"] is None:
                    cats.append("not_probeable")
                for cat in cats:
                    tally[cat] += 1
                    cnt[cat] += 1
                tally["total"] += 1
                cnt["total"] += 1
            for row in res["mismatches"]:
                mismatches.append(row)
                cnt["mismatch"] += 1
            for row in res["root"]:
                rf.write(json.dumps(row) + "\n")
                root_tally["positions"] += 1
                root_tally["moves"] += row["n_moves"]
                root_tally["fifty_claim_moves"] += row["fifty_moves"]
                root_tally["clock99+"] += int(row["clock"] >= 99)
                for key, pick in (row.get("picks") or {}).items():
                    if pick is not None and len(pick) == 3:
                        root_tally[f"pick_{key}_{_CLASS_NAME[pick[2]]}"] += 1
                        if pick[2] == WIN_EDGE:
                            root_tally[f"pick_{key}_win_edge_reported_{pick[1]}"] += 1
                if row.get("py_best_in_fathom_top") is False:
                    root_tally["py_best_not_in_fathom_top"] += 1
                if not row["ok"]:
                    root_tally["mismatch"] += 1
                    root_bad.append(row)
            if i % 25 == 0:
                print(f"[{time.time() - t0:7.0f}s] {i + 1}/{len(jobs)} {res['cls']} total={tally['total']} "
                      f"mismatch={len(mismatches)} root_mismatch={len(root_bad)}", flush=True)
    (args.out / "mismatches.json").write_text(json.dumps(mismatches[:5000], indent=1))
    (args.out / "root_mismatches.json").write_text(json.dumps(root_bad[:5000], indent=1))
    tp = throughput(all_rows, args.syzygy_path) if args.throughput else None
    from chess_anti_engine.tb import _tb_ext

    try:
        git_sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                 cwd=Path(__file__).resolve().parents[1], check=False).stdout.strip()
    except OSError:
        git_sha = ""
    manifest = {
        "what": "C Syzygy prober (_tb_ext / Fathom) vs python-chess equivalence",
        "command": sys.argv,
        "git_sha": git_sha,
        "fathom_commit": _tb_ext.FATHOM_COMMIT,
        "python_chess": chess.__version__,
        "python": platform.python_version(),
        "syzygy_path": args.syzygy_path,
        "seed": args.seed,
        "per_class": args.per_class,
        "root_per_class": args.root_per_class,
        "n_classes": len(classes),
        "elapsed_s": round(time.time() - t0, 1),
        "totals": dict(tally),
        "root_totals": dict(root_tally),
        "position_mismatches": len(mismatches),
        "root_mismatches": len(root_bad),
        "by_class": {k: dict(v) for k, v in by_class.items()},
        "throughput": tp,
        "edge_checks": edge,
        "files": {p.name: _sha256(p) for p in (positions_path, root_path)},
        "row_schema": "positions: key=FEN(raw ep), py_*=python-chess, c_*=C via FEN, cb_*=C via "
                      "CBoard; None = not probeable. root_moves: py=[uci, dtz, dtz_ignoring_fifty, "
                      "fifty_claim], c=[uci, dtz, rank, score].",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: manifest[k] for k in ("totals", "root_totals", "position_mismatches",
                                                  "root_mismatches", "elapsed_s")}, indent=1))
    return 1 if mismatches or root_bad or (edge is not None and edge["failures"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
