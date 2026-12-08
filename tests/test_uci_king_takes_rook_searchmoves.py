"""A king-takes-own-rook searchmove (``e1h1``) is the castle on every route.

python-chess accepts ``Move.from_uci("e1h1") in board.legal_moves`` when the
king may castle short, but `move_to_index` of that e1 -> h1 `Move` is a
three-square king move, not the castle. Raw, ``go searchmoves e1h1`` gave the
search's filter no legal move (``bestmove 0000``), and the fallback tiers'
string compares rejected a tier's own ``e1g1`` and answered the raw ``e1h1``
(the at-once, short-clock, short-movetime and ponder->stop routes). `dispatch`
now spells such searchmoves as the standard castle once, against the GUI's
position (`Engine._with_castles_spelled`), before any route sees them.

Every route, on each of the four search paths, both colours, both sides:
the answer is the two-square castle -- never the raw string, never ``0000``
-- alone and beside a quiet move listed FIRST (so a tier's preference, the
policy's castle, must survive rather than the list's first entry).
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import chess
import numpy as np
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.encoding import input_plane_count
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.moves import POLICY_SIZE, move_to_index
from chess_anti_engine.uci.engine import Engine
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.search import SearchWorker
from tests.test_uci_compliance_p2 import _go, _Out

pytestmark = pytest.mark.usefixtures("close_thread_owners")

# Castle-ready, the castling side without its h-pawn: the opponent's h-pawn
# push (the ponder route's predicted reply, which the policy prefers) has no
# twin for the castling side, whose best move stays the castle.
_WHITE_CASTLES = "r3k2r/pppppppp/8/8/8/8/PPPPPPP1/R3K2R {} KQkq - 0 1"
_BLACK_CASTLES = "r3k2r/ppppppp1/8/8/8/8/PPPPPPPP/R3K2R {} KQkq - 0 1"
# (position, side to move, king-takes-rook, the castle, a quiet legal move,
# the opponent's predicted reply before it): both colours, both sides.
_CASES = [
    (_WHITE_CASTLES, "w", "e1h1", "e1g1", "a2a3", "h7h6"),
    (_WHITE_CASTLES, "w", "e1a1", "e1c1", "a2a3", "h7h6"),
    (_BLACK_CASTLES, "b", "e8h8", "e8g8", "a7a6", "h2h3"),
    (_BLACK_CASTLES, "b", "e8a8", "e8c8", "a7a6", "h2h3"),
]
_IDS = ["white-short", "white-long", "black-short", "black-long"]
_PATHS = ["gumbel", "pucv", "pucv_pool", "rpg"]
_ROUTES = {
    "searched": "go nodes 32",
    "at_once": "go wtime 3 btime 3",
    "short_clock": "go wtime 60 btime 60",
    "short_movetime": "go movetime 30",
}


class _PrefersCastling:
    """A fixed policy (action ids are side-to-move relative) putting the
    h-pawn's single push first, then the short castle, then the long one, far
    above every other move, and a level WDL, for the classic path
    (`evaluate_encoded`) and the PUCT pools (the async buffer calls)."""

    n_slots = 2

    def __init__(self) -> None:
        self._logits = np.zeros(POLICY_SIZE, dtype=np.float32)
        board = chess.Board("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1")
        for uci, logit in (("h2h3", 13.0), ("e1g1", 12.0), ("e1c1", 11.0)):
            self._logits[int(move_to_index(chess.Move.from_uci(uci), board))] = logit
        planes = input_plane_count(GumbelConfig().input_extra_features)
        self._buffers = [np.zeros((512, planes, 8, 8), np.float32) for _ in range(self.n_slots)]

    def evaluate_encoded(self, x: np.ndarray, relations: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        del relations
        n = int(np.asarray(x).shape[0])
        return np.repeat(self._logits[None, :], n, axis=0), np.zeros((n, 3), dtype=np.float32)

    def get_input_buffer(self, bsz: int, slot: int = 0) -> np.ndarray:
        return self._buffers[slot][:bsz]

    def evaluate_inplace_async(
        self, bsz: int, *, slot: int = 0, relations: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, None]:
        pol, wdl = self.evaluate_encoded(self._buffers[slot][:bsz], relations)
        return pol, wdl, None


def _engine(path: str) -> Engine:
    evaluator = _PrefersCastling()
    worker = SearchWorker(
        evaluator, device="cpu", chunk_sims=8,
        gumbel_cfg=GumbelConfig(simulations=8, topk=4, temperature=0.0, add_noise=False),
    )
    if path == "pucv":
        worker.set_use_pucv(True)
        assert worker._pucv is not None
    elif path == "pucv_pool":
        worker.install_multi_gpu_pucv([evaluator], gather=1)
        assert worker._pucv_pool is not None
    elif path == "rpg":
        worker.install_root_parallel_gumbel([evaluator], gather=1)
        assert worker._rpg_pool is not None
    return Engine(worker)


@pytest.fixture
def out(monkeypatch: pytest.MonkeyPatch) -> _Out:
    capture = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=capture, stderr=capture))
    return capture


def _answer(engine: Engine, out: _Out, line: str) -> list[str]:
    before = len(out.lines)
    _go(engine, line)
    engine.dispatch(parse_command("isready"))
    return [ln.split()[1] for ln in out.lines[before:] if ln.startswith("bestmove ")]


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("route", list(_ROUTES))
@pytest.mark.parametrize(("template", "side", "ktr", "castle", "quiet", "_before"), _CASES, ids=_IDS)
def test_a_king_takes_rook_searchmove_answers_the_castle(
    out: _Out, path: str, route: str, template: str, side: str, ktr: str, castle: str, quiet: str,
    _before: str,
) -> None:
    """A searched go first fills the tree and the root eval on the root, as a
    game does; the route's go then answers from its own tiers on the same
    root (or searches, for ``go nodes``)."""
    fen = template.format(side)
    engine = _engine(path)
    try:
        engine.dispatch(parse_command(f"position fen {fen}"))
        _answer(engine, out, "go nodes 32")
        for moves in ((ktr,), (quiet, ktr)):
            engine.dispatch(parse_command(f"position fen {fen}"))
            before = len(out.lines)
            got = _answer(engine, out, f"{_ROUTES[route]} searchmoves {' '.join(moves)}")
            assert not [ln for ln in out.lines[before:] if "not legal here" in ln]
            # Every path, rpg included: the re-sent identical position keeps
            # rpg's root eval (#1869), so the unsearched routes answer from
            # the informed prior tier -- a second pin for that fix.
            assert got == [castle], (moves, out.lines[before:])
    finally:
        engine.close()


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize(("template", "side", "ktr", "castle", "quiet", "_before"), _CASES, ids=_IDS)
def test_a_first_entry_fallback_answers_a_king_takes_rook_string_as_the_castle(
    out: _Out, path: str, template: str, side: str, ktr: str, castle: str, quiet: str, _before: str,
) -> None:
    """The designed last resort -- the list's first entry -- reached with a
    king-takes-rook string first: a COLD engine (no tree, book or prior) with
    no time for an eval (``wtime 3``) answers ``first_legal``, and that entry
    is the castle in standard spelling, never the raw string."""
    engine = _engine(path)
    try:
        engine.dispatch(parse_command(f"position fen {template.format(side)}"))
        before = len(out.lines)
        clock = "wtime 3 btime 60000" if side == "w" else "wtime 60000 btime 3"
        got = _answer(engine, out, f"go {clock} searchmoves {ktr} {quiet}")
        lines = out.lines[before:]
    finally:
        engine.close()
    assert got == [castle], lines
    assert any("source=first_legal" in ln for ln in lines), lines


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize(("template", "side", "ktr", "castle", "quiet", "before"), _CASES, ids=_IDS)
def test_a_ponder_stopped_with_a_king_takes_rook_searchmove_answers_the_castle(
    out: _Out, path: str, template: str, side: str, ktr: str, castle: str, quiet: str, before: str,
) -> None:
    """``go ponder searchmoves ...`` (moves of the GUI's position, after the
    predicted reply), then ``stop``: the ponder-miss answer. The ponder phase
    searches the position before the reply unrestricted (those searchmoves
    name none of its moves), so the ponder tiers read the reply's subtree
    under the searchmoves: the castle, which the policy prefers over the
    quiet move, in either order -- standard spelling, never the raw string.
    (Before the ponder phase searched, it returned at once with nothing
    searched and the answer was the list's first entry.)"""
    other = "b" if side == "w" else "w"
    engine = _engine(path)
    try:
        for moves in ((ktr,), (quiet, ktr)):
            engine.dispatch(parse_command(f"position fen {template.format(other)} moves {before}"))
            n0 = len(out.lines)
            engine.dispatch(parse_command(f"go ponder wtime 60000 btime 60000 searchmoves {' '.join(moves)}"))
            time.sleep(0.2)
            engine.dispatch(parse_command("stop"))
            engine.dispatch(parse_command("isready"))
            got = [ln.split()[1] for ln in out.lines[n0:] if ln.startswith("bestmove ")]
            assert got == [castle], (moves, out.lines[n0:])
            assert any("source=ponder_" in ln for ln in out.lines[n0:]), (moves, out.lines[n0:])
    finally:
        engine.close()


def test_an_illegal_castle_keeps_the_guis_spelling_in_the_note(out: _Out) -> None:
    """No rights: ``e1h1`` is not spelled, so the note names what was sent."""
    engine = _engine("gumbel")
    try:
        engine.dispatch(parse_command("position fen r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w - - 0 1"))
        _answer(engine, out, "go nodes 16 searchmoves e1h1 a2a3")
        assert "searchmoves e1h1 not legal here" in out.text()
    finally:
        engine.close()
