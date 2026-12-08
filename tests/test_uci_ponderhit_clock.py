"""Regression: ponderhit must derive real-phase clock from OUR side,
not the opponent's (which is the side-to-move on the pre-predicted-move
board that ponder is searching).

Codex adversarial review flagged that with asymmetric clocks
(e.g. 5000ms vs 300000ms) the pre-fix code would cause the engine to
undersearch or flag when ponder transitioned to the real deadline.
"""
from __future__ import annotations

import threading
from unittest.mock import MagicMock

import chess

from chess_anti_engine.position import startpos
from chess_anti_engine.uci.engine import Engine
from chess_anti_engine.uci.protocol import CmdGo, GoArgs

import pytest

# #1794: close the engine objects each test builds (tests/_thread_owners.py).
pytestmark = pytest.mark.usefixtures("close_thread_owners")


def _make_engine() -> Engine:
    worker = MagicMock()
    worker.advance_root.return_value = True
    engine = Engine(worker=worker)
    # Swap the search-thread factory so _handle_go doesn't actually launch
    # a search — we only want to inspect what limits it computes.
    engine._search_thread = None
    engine._state_lock = threading.Lock()
    return engine


def _set_line(engine: Engine, moves: list[str]) -> None:
    """The state `position startpos moves ...` leaves: the parsed moves, the
    python-chess projection and the engine's root `Position` -- which
    `_handle_go` reads the ponder and real boards from (#1831 slice 4)."""
    engine._pending_fen = None
    engine._pending_moves = [chess.Move.from_uci(m) for m in moves]
    engine._board = chess.Board()
    position = startpos()
    for m in moves:
        engine._board.push_uci(m)
        position.push(m)
    engine._position = position


def test_ponderhit_real_limits_use_our_clock_not_opponent() -> None:
    """We're white, we expect opponent (black) to reply ...e5, and we
    ponder the position AFTER that predicted reply so it's us to move.

    Ponder search_board therefore has side-to-move = WHITE (us), with
    the popped move (...e5) = black's reply. When ponderhit fires and
    we push ...e5, the real board flips to black... wait, that's wrong.

    Correct setup: we search for opponent's reply, so:
      - search_board has BLACK to move (opponent),
      - popped = black's predicted reply,
      - real board after push has WHITE to move (us).
    Real-phase limits must use our (white) clock.
    """
    engine = _make_engine()

    # Mimic `position startpos moves e2e4` then `go ponder ...`
    # where our engine is pondering black's reply.
    # After 1.e4, it's black to move. We're pondering their reply,
    # which means we project one opponent move ahead.
    # For the ponder protocol in the engine, _pending_moves is the
    # sequence ending with the predicted ponder move (their ...e5).
    _set_line(engine, ["e2e4", "e7e5"])  # e7e5: the predicted opponent reply

    # Asymmetric clocks: we (white) have only 300ms, opponent (black)
    # has 5000ms. Pre-fix code used opponent's clock → would budget
    # ~5000/30 = 166ms. Post-fix should budget ~300/30 = 10ms floor
    # (or at least much less than 166ms).
    args = GoArgs(
        ponder=True,
        wtime_ms=300,
        btime_ms=5000,
        winc_ms=0,
        binc_ms=0,
    )
    engine._handle_go(CmdGo(args=args))

    real_lim = engine._pending_real_limits
    assert real_lim is not None, "ponderhit should have pre-computed real limits"
    # Our side (white) after the ponder move is pushed.
    # Deadline should come from wtime (300), not btime (5000).
    assert real_lim.deadline_ms is not None
    # wtime=300 → ~300/30 + 0 = 10; btime=5000 → ~5000/30 + 0 = 166.
    # The fix should give us <100; the bug would give us >100.
    assert real_lim.deadline_ms < 100, (
        f"real-phase deadline {real_lim.deadline_ms}ms suggests the engine "
        f"picked black's 5000ms clock instead of white's 300ms (fix regression)"
    )


def test_ponderhit_real_limits_use_our_clock_as_black() -> None:
    """Mirror: we're black pondering white's reply after e4."""
    engine = _make_engine()

    # Ponder is from black's perspective pondering white's reply.
    # Sequence: [white's e4, black's c5, white's predicted Nf3].
    _set_line(engine, ["e2e4", "c7c5", "g1f3"])  # g1f3: the predicted white reply

    # Asymmetric the other way: our (black) clock is huge, white's is tiny.
    # Pre-fix would use white's 200ms; post-fix uses our 10000ms.
    args = GoArgs(
        ponder=True,
        wtime_ms=200,
        btime_ms=10000,
        winc_ms=0,
        binc_ms=0,
    )
    engine._handle_go(CmdGo(args=args))

    real_lim = engine._pending_real_limits
    assert real_lim is not None
    assert real_lim.deadline_ms is not None
    # btime=10000 → ~10000/30 + 0 = 333; wtime=200 → ~200/30 + 0 = 20 (floored).
    assert real_lim.deadline_ms > 100, (
        f"real-phase deadline {real_lim.deadline_ms}ms suggests the engine "
        f"picked white's 200ms clock instead of black's 10000ms (fix regression)"
    )


def _spy_limits(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    import chess_anti_engine.uci.engine as engine_module

    calls: list[dict] = []
    real = engine_module.limits_from_go

    def spy(args, **kwargs):
        calls.append(kwargs)
        return real(args, **kwargs)

    monkeypatch.setattr(engine_module, "limits_from_go", spy)
    return calls


def test_go_limits_read_the_searched_positions_side_and_men(monkeypatch) -> None:
    """#1831 slice 4: `_effective_go_limits` reads the side to move and the
    piece count off the searched position's native board."""
    from chess_anti_engine.position import from_fen

    engine = _make_engine()
    calls = _spy_limits(monkeypatch)
    _set_line(engine, ["e2e4"])
    args = GoArgs(wtime_ms=200, btime_ms=10000)
    engine._effective_go_limits(args, engine._position.cboard())
    engine._effective_go_limits(args, from_fen("4k3/8/8/8/8/8/8/4K2R w - - 0 1").cboard())
    assert [(c["side_to_move_is_white"], c["pieces"]) for c in calls] == [(False, 32), (True, 3)]


def test_ponderhit_real_limits_count_the_real_positions_men(monkeypatch) -> None:
    """The predicted reply captures: the real phase's limits count the men
    after it (31), the ponder phase's before it (32)."""
    engine = _make_engine()
    calls = _spy_limits(monkeypatch)
    _set_line(engine, ["e2e4", "d7d5", "e4d5"])  # e4d5: the predicted reply, a capture
    engine._handle_go(CmdGo(args=GoArgs(ponder=True, wtime_ms=5000, btime_ms=5000)))
    # The last two: the ponder phase's limits, then the real phase's (the
    # wait before them sizes itself on the GUI's position, the real one).
    assert [(c["side_to_move_is_white"], c["pieces"]) for c in calls if "pieces" in c][-2:] == [
        (True, 32), (False, 31)]
