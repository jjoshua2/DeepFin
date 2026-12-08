"""The fallback tier chain decides on `Position` (#1831 slice 6).

`_is_playable_fallback`, `_legal_fallback_move` and `unsearched_mate_in_one`
read a `Position`, not a python-chess board. The board-era answers are the
oracle: every check below compares against python-chess (or the board-era
mate-in-one itself) on the same positions, so the only change allowed is the
documented one -- the last-resort move is `Position`'s first legal move (its
action order), not python-chess's square order.
"""
from __future__ import annotations

import random
import threading

import chess
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.encoding.cboard_encode import CBoard
from chess_anti_engine.moves import index_to_move
from chess_anti_engine.position import Position, from_fen, startpos
from chess_anti_engine.uci.engine import Engine, EngineOptions
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.search import (
    SearchResult,
    _allowed_root_indices,
    immediate_terminal_cboard_policy_or_draws,
    unsearched_mate_in_one,
)
from chess_anti_engine.uci.search import _as_position
from tests.test_uci_time_forfeits import _mock_worker

# Mate in one by castling: O-O puts the rook on f1, checking along an f-file
# no black piece can block (the rooks are walled in by their own pawns).
_CASTLE_MATE = "4rkr1/4p1p1/8/8/8/8/8/4K2R w K - 0 1"
_SCHOLARS_MATE = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4"  # Qxf7#
# Positions with no mate in one: castling legal both ways, promotions.
_NO_MATE = (
    chess.STARTING_FEN,
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w Kq - 0 1",
    "8/P7/8/8/8/8/1k5p/4K3 w - - 0 1",  # promotions both sides
)
_FIXED = (*_NO_MATE, _CASTLE_MATE, _SCHOLARS_MATE)
_KING_TAKES_ROOK = ("e1h1", "e1a1", "e8h8", "e8a8")
_MALFORMED = ("", "e2", "0000", "P@e4", "E2E4", "e2e4 ", "e2e9", "e2e2", "e7e8k", "e7e8x", "a1a9q")


def _corpus(seed: int = 1831, games: int = 60, plies: int = 70) -> list[str]:
    """FENs from seeded random games, plus the fixed set."""
    rng = random.Random(seed)
    fens: list[str] = list(_FIXED)
    for _ in range(games):
        board = chess.Board()
        for _ in range(plies):
            legal = list(board.legal_moves)
            if not legal:
                break
            board.push(rng.choice(legal))
            fens.append(board.fen())
    return fens


def _candidates(board: chess.Board, rng: random.Random) -> list[str]:
    legal = [m.uci() for m in board.legal_moves]
    squares = [chess.square_name(s) for s in chess.SQUARES]
    noise = [rng.choice(squares) + rng.choice(squares) for _ in range(6)]
    return legal + list(_KING_TAKES_ROOK) + list(_MALFORMED) + noise


def _board_era_playable(board: chess.Board, uci: str, searchmoves: tuple[str, ...]) -> bool:
    """The board-era `_is_playable_fallback`, verbatim."""
    try:
        move = chess.Move.from_uci(uci)
    except ValueError:
        return False
    if move not in board.legal_moves:
        return False
    return not searchmoves or uci in searchmoves


def _board_era_mate(board: chess.Board, searchmoves: tuple[str, ...]) -> str | None:
    """The board-era `unsearched_mate_in_one`, verbatim."""
    allowed = _allowed_root_indices(_as_position(board), searchmoves)
    root_cb = CBoard.from_board(board)
    legal = sorted(
        int(a) for a in root_cb.legal_move_indices().tolist()
        if allowed is None or int(a) in allowed
    )
    if not legal:
        return None
    mate, _ = immediate_terminal_cboard_policy_or_draws(root_cb, legal, detect_draws=False)
    return None if mate is None else index_to_move(int(mate[1]), board).uci()


def test_playable_reads_every_string_as_python_chess_did() -> None:
    """Legal moves, king-takes-rook castles, malformed strings and noise, with
    and without a ``searchmoves`` filter: the same verdict as the board era."""
    rng = random.Random(6)
    checked = 0
    for fen in _corpus():
        board, position = chess.Board(fen), from_fen(fen)
        legal = [m.uci() for m in board.legal_moves]
        filters: list[tuple[str, ...]] = [()]
        if legal:
            filters.append((rng.choice(legal),))
        filters.append(_KING_TAKES_ROOK)
        for uci in _candidates(board, rng):
            for searchmoves in filters:
                want = _board_era_playable(board, uci, searchmoves)
                got = engine_module._is_playable_fallback(position, uci, searchmoves)
                assert got == want, (fen, uci, searchmoves)
                checked += 1
    assert checked > 50_000


def test_mate_in_one_matches_the_board_era_answer() -> None:
    """Same mate, or none, as the board-era reader -- with no filter, a filter
    naming up to three legal moves, and a raw king-takes-rook filter (which
    names no castle in either reader; `dispatch` spells it as the castle
    before any route sees the go, #1862)."""
    rng = random.Random(7)
    mates = 0
    for fen in _corpus():
        board, position = chess.Board(fen), from_fen(fen)
        legal = [m.uci() for m in board.legal_moves]
        filters: list[tuple[str, ...]] = [(), _KING_TAKES_ROOK]
        if legal:
            filters.append(tuple(rng.sample(legal, min(3, len(legal)))))
        for searchmoves in filters:
            got = unsearched_mate_in_one(position, searchmoves)
            assert got == _board_era_mate(board, searchmoves), (fen, searchmoves)
            mates += got is not None
    assert mates > 0


def test_a_castle_that_mates_is_found() -> None:
    """The castle mates with no filter and under ``e1g1`` (the spelling every
    tier sees: `dispatch` spells a GUI's ``e1h1`` first, #1862)."""
    position = from_fen(_CASTLE_MATE)
    assert engine_module._legal_fallback_move(position, ()) == "e1g1"
    assert engine_module._legal_fallback_move(position, ("h1h2", "e1g1")) == "e1g1"
    assert _board_era_mate(chess.Board(_CASTLE_MATE), ("h1h2", "e1g1")) == "e1g1"


def test_the_searchmoves_tier_returns_the_move_as_the_gui_sent_it() -> None:
    """No mate and nothing preferred: the first playable searchmove, spelled as
    sent (``e1h1`` stays ``e1h1``, as `Move.from_uci(...).uci()` kept it)."""
    fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
    position = from_fen(fen)
    assert engine_module._legal_fallback_move(position, ("e1h1", "a1a2")) == "e1h1"
    assert engine_module._legal_fallback_move(position, ("zz", "e2e4", "a1a2")) == "a1a2"
    assert engine_module._legal_fallback_move(position, ("e2e4",)) == "0000"
    assert engine_module._legal_fallback_move(position, (), prefer=["e2e4", "h1h5"]) == "h1h5"


@pytest.mark.parametrize("fen", _NO_MATE)
def test_the_last_resort_is_positions_first_legal_move(fen: str) -> None:
    position = from_fen(fen)
    assert engine_module._legal_fallback_move(position, ()) == position.legal_moves()[0]


def test_the_start_positions_last_resort_moved_from_g1h3_to_b1c3() -> None:
    """The one stated behaviour change: action order, not square order."""
    assert next(iter(chess.Board().legal_moves)).uci() == "g1h3"
    assert engine_module._legal_fallback_move(startpos(), ()) == "b1c3"


def test_no_legal_move_answers_the_null_move() -> None:
    mated = from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert engine_module._legal_fallback_move(mated, ()) == "0000"


def test_the_chain_decides_on_the_position_it_is_handed() -> None:
    """`_unsearched_move` checks and picks on ``root``, not on ``board``: handed
    a root that differs from the board on purpose, the last resort is the
    root's first legal move and a tier's answer legal only on the board is
    refused."""
    worker = _mock_worker()
    engine = Engine(worker, options=EngineOptions())
    board = chess.Board()
    root = from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    try:
        worker.root_policy_bestmove.return_value = "e2e4"  # legal on the board only
        got = engine._unsearched_move(root, (), tb_timeout_s=0.0, live_tree=True, fresh_eval=None)
    finally:
        engine.close()
    assert got == (root.legal_moves()[0], "first_legal")
    assert got[0] not in {m.uci() for m in board.legal_moves}


def test_each_thread_is_handed_its_own_position() -> None:
    """The live go, the watchdog entry and the search thread each hold a copy:
    a `Position` fills its tables lazily, so no two threads share one."""
    release = threading.Event()
    seen: dict[str, Position] = {}
    worker = _mock_worker()
    engine = Engine(worker, options=EngineOptions())
    real_phase = engine._run_one_phase

    def phase(*args, **kwargs):
        seen["search"] = kwargs["root"]
        assert release.wait(10)
        return real_phase(*args, **kwargs)

    engine._run_one_phase = phase  # type: ignore[method-assign]
    worker.run.side_effect = lambda board, **_kw: SearchResult(
        "e7e5", None, 1, ("e7e5",), 0)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        engine.dispatch(parse_command("go wtime 60000 btime 60000"))
        live, entry = engine._live_go, engine._watchdog.armed
        assert live is not None
        assert entry is not None
        holders = {"live": live.root, "watchdog": entry.root, "engine": engine._position}
        for _ in range(100):
            if "search" in seen:
                break
            threading.Event().wait(0.01)
        holders["search"] = seen["search"]
        assert len({id(p) for p in holders.values()}) == len(holders)
        assert {p.fen() for p in holders.values()} == {engine._position.fen()}
    finally:
        release.set()
        engine.close()


def test_the_screens_keeping_moves_are_in_the_roots_order() -> None:
    """`_tb_screen_unrefuted` lists the unrefuted moves in ``root``'s action
    order, so the last resort's preferred move is the first of them there --
    b1c3 from the start position with g1h3 refuted (python-chess's order would
    give g1f3)."""
    worker = _mock_worker()
    worker.tb_screen_refuted.return_value = frozenset({"g1h3"})
    worker.tb_screen_refutes.return_value = False
    engine = Engine(worker, options=EngineOptions())
    root = startpos()
    try:
        kept = engine._tb_screen_unrefuted(root, ())
        got = engine._unsearched_move(root, (), tb_timeout_s=0.0, live_tree=True, fresh_eval=None)
    finally:
        engine.close()
    assert kept == [m for m in root.legal_moves() if m != "g1h3"]
    assert got == ("b1c3", "first_legal")


def test_a_ponder_miss_falls_back_on_the_position_after_the_reply() -> None:
    """With no ponder PV and no tree answer, the ponder-miss fallback decides
    on the ponder root plus the played reply -- Black's first legal move after
    e2e4, not White's from the ponder root."""
    worker = _mock_worker()
    worker.child_bestmove.return_value = None
    engine = Engine(worker, options=EngineOptions())
    try:
        result = engine._ponder_miss_result(
            SearchResult("e2e4", None, 0, (), 0), startpos(),
            chess.Move.from_uci("e2e4"),
        )
    finally:
        engine.close()
    after = startpos()
    after.push("e2e4")
    assert result.bestmove_uci == after.legal_moves()[0] == "b8c6"
