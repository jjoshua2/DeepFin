"""The strict core-finite verifier range/type-checks each played action id
before decoding it. Its game_id is hashed from the same trace, so a wrapped
(negative) id used to pass every check in ``VerifiedOutcomeVerifier.verify``."""
from __future__ import annotations

from typing import Any

import chess
import pytest

from chess_anti_engine import verified_outcome
from chess_anti_engine.encoding import rep_fix
from chess_anti_engine.moves.encode import POLICY_SIZE, move_to_index
from chess_anti_engine.utils import syzygy_config

_PATH = "/nonexistent/syzygy"
_E2E4 = move_to_index(chess.Move.from_uci("e2e4"), chess.Board())


def _verify(monkeypatch: pytest.MonkeyPatch, played: list[Any]) -> None:
    """Drive ``verify`` up to and through its played-action loop; the
    tablebase owner and the syzygy/repetition checks are stubbed out."""
    monkeypatch.setattr(syzygy_config, "validate_selfplay_syzygy", lambda _cfg: None)
    monkeypatch.setattr(rep_fix, "current", lambda: True)
    verifier = object.__new__(verified_outcome.VerifiedOutcomeVerifier)
    verifier.closed = False
    verifier.path = _PATH
    verifier.collection_uuid = "u"
    verifier.concurrent_slots = 1
    cfg = {"syzygy_outcome_mode": "rule50_match_v1", "syzygy_rescore_policy": True, "syzygy_path": _PATH,
           "stockfish_syzygy_path": _PATH, "history_rep_fix": True, "max_plies": 10}
    start = {"start_ordinal": 0, "slot": 0, "is_selfplay": True, "root_fen": chess.STARTING_FEN,
             "opening_moves": [], "start_fen": chess.STARTING_FEN, "start_ply": 0}
    planned = {"start_ordinal": 0, "physical_game_id": "u:0", "root_fen": chess.STARTING_FEN, "opening_moves": []}
    audit = {"start": start, "played_move_indices": played, "final_fen": chess.STARTING_FEN, "total_plies": 0}
    verifier.verify(audit, planned, cfg)


def test_a_valid_action_passes_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    # gets past the action loop and fails at the next check (final state)
    with pytest.raises(ValueError, match="final state"):
        _verify(monkeypatch, [_E2E4])


def test_a_wrapped_action_id_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="outside"):
        _verify(monkeypatch, [_E2E4 - POLICY_SIZE])


@pytest.mark.parametrize("bad", [float(_E2E4), str(_E2E4), True])
def test_a_non_integer_action_id_is_refused(monkeypatch: pytest.MonkeyPatch, bad: Any) -> None:
    with pytest.raises(TypeError):
        _verify(monkeypatch, [bad])
