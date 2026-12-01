"""The collector's games.jsonl writer refuses an action id that is not the
canonical legacy (full4672) id of a legal move on the replayed board.

Unit tests drive ``_uci_moves`` directly; the last test runs the real
``collect_generation`` (tiny CPU net, quiet Stockfish) and tampers one finished
game's recorded action ids on their way from ``play_batch`` to the writer.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.moves.encode import (
    PLANE_COUNT,
    POLICY_SIZE,
    UNDERPROMO_DFS,
    ActionDecodeError,
    move_to_index,
)
from chess_anti_engine.simple_rl import collect as collect_mod
from chess_anti_engine.simple_rl.collect import CollectSettings, _uci_moves
from tests.simple_rl_helpers import quiet_stockfish, save_tiny_checkpoint


def test_collection_replay_rejects_invalid_actions_even_if_final_fen_matches() -> None:
    board = chess.Board()
    move = next(iter(board.legal_moves))
    final = board.copy()
    final.push(move)
    valid = move_to_index(move, board)
    assert _uci_moves(board.fen(), [valid], final.fen()) == [move.uci()]
    for index in (-1, valid - POLICY_SIZE, POLICY_SIZE):
        with pytest.raises(ValueError, match="outside"):
            _uci_moves(board.fen(), [index], final.fen())
    in_range_illegal = move_to_index(chess.Move.from_uci("a1a3"), board)
    with pytest.raises(ValueError, match="does not decode") as excinfo:
        _uci_moves(board.fen(), [in_range_illegal], final.fen())
    assert isinstance(excinfo.value.__cause__, ActionDecodeError)
    with pytest.raises(ValueError, match="not the final"):
        _uci_moves(board.fen(), [valid], board.fen())


def test_collection_replay_rejects_noncanonical_underpromotion_alias() -> None:
    board = chess.Board("k7/8/8/8/4R3/8/8/4K3 w - - 0 1")
    move = board.parse_uci("e4e5")
    final = board.copy()
    final.push(move)
    assert _uci_moves(board.fen(), [move_to_index(move, board)], final.fen()) == ["e4e5"]
    alias = chess.E4 * PLANE_COUNT + 64 + UNDERPROMO_DFS.index(0)
    with pytest.raises(ValueError, match="noncanonical"):
        _uci_moves(board.fen(), [alias], final.fen())


@pytest.mark.parametrize(
    ("turn", "move_uci", "alias_uci"),
    [
        ("w", "e1g1", "e1h1"),
        ("w", "e1c1", "e1a1"),
        ("b", "e8g8", "e8h8"),
        ("b", "e8c8", "e8a8"),
    ],
)
def test_collection_replay_rejects_king_to_rook_castling_alias(
        turn: str, move_uci: str, alias_uci: str) -> None:
    """python-chess accepts the king-to-rook spelling as castling, and its id
    decodes and re-encodes to itself, so only the canonical-UCI check refuses it.
    The C move generator emits king-two-squares castling only."""
    board = chess.Board(f"r3k2r/8/8/8/8/8/8/R3K2R {turn} KQkq - 0 1")
    move = chess.Move.from_uci(move_uci)
    final = board.copy()
    final.push(move)
    canonical = move_to_index(move, board)
    alias = move_to_index(chess.Move.from_uci(alias_uci), board)
    assert alias != canonical
    assert _uci_moves(board.fen(), [canonical], final.fen()) == [move_uci]
    with pytest.raises(ValueError, match="noncanonical"):
        _uci_moves(board.fen(), [alias], final.fen())


@pytest.mark.parametrize("bad", [877.7, 877.0, "877", True, np.bool_(True), np.float32(877)])
def test_collection_replay_refuses_a_non_integer_action_id(bad: object) -> None:
    """``int()`` truncated 877.7 to e2e4's id, parsed '877' and read True as 1."""
    board = chess.Board()
    e2e4 = chess.Move.from_uci("e2e4")
    assert move_to_index(e2e4, board) == 877
    final = board.copy()
    final.push(e2e4)
    with pytest.raises(ValueError, match=r"move 0 \(ply 0\)") as excinfo:
        _uci_moves(board.fen(), [bad], final.fen())
    assert isinstance(excinfo.value.__cause__, TypeError)


@pytest.mark.parametrize("scalar", [int, np.int64, np.int32, np.uint16])
def test_collection_replay_accepts_integer_scalars(scalar: type) -> None:
    board = chess.Board()
    e2e4 = chess.Move.from_uci("e2e4")
    final = board.copy()
    final.push(e2e4)
    assert _uci_moves(board.fen(), [scalar(877)], final.fen()) == ["e2e4"]


def test_collection_replay_error_names_the_move_and_ply() -> None:
    """A refusal deep in a game says which move and absolute ply it was."""
    board = chess.Board()
    actions = []
    for uci in ("e2e4", "e7e5", "g1f3"):
        move = chess.Move.from_uci(uci)
        actions.append(move_to_index(move, board))
        board.push(move)
    actions[2] -= POLICY_SIZE
    with pytest.raises(ValueError, match=r"at move 2 \(ply 2\).*outside"):
        _uci_moves(chess.STARTING_FEN, actions, board.fen())


_LINES = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | e2e4 e7e5",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | d2d4 d7d5",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | c2c4 e7e5",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | g1f3 d7d5",
]


def test_collector_refuses_to_publish_a_game_with_a_wrapped_action_id(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Through the real collector: the first finished game round-trips, the
    second has one action id shifted by -POLICY_SIZE. The old resilient decoder
    read that through NumPy's negative-index wraparound as the SAME move, so the
    final position matched and the bad id was published; now the collect fails
    and that game is never appended to games.jsonl."""
    import chess_anti_engine.selfplay as selfplay_pkg
    from chess_anti_engine.selfplay.opening import seed_board_from_line

    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    real_play_batch = selfplay_pkg.play_batch
    tampered: dict[str, int] = {}

    def play_batch(*args: Any, on_game_provenance: Any, **kwargs: Any) -> Any:
        seen = [0]

        def on_game(audit: Any) -> Any:
            seen[0] += 1
            if seen[0] != 2:
                return on_game_provenance(audit)
            played = list(audit.played_move_indices)
            played[-1] -= POLICY_SIZE
            tampered["game_id"] = int(audit.game_id)
            tampered["move"] = len(played) - 1
            tampered["ply"] = int(audit.start.start_ply) + len(played) - 1
            return on_game_provenance(dataclasses.replace(audit, played_move_indices=tuple(played)))

        return real_play_batch(*args, on_game_provenance=on_game, **kwargs)

    monkeypatch.setattr(selfplay_pkg, "play_batch", play_batch)
    ckpt = save_tiny_checkpoint(tmp_path / "gen0.pt")
    train = tmp_path / "train.jsonl"
    train.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": ln}) + "\n"
                             for i, ln in enumerate(_LINES)))
    gen = tmp_path / "run" / "gen_0001" / "collect"
    settings = CollectSettings(games=len(_LINES), concurrency=2, sims=8, max_plies=12,
                               rows_per_shard=1000, book_mix=(1.0,), collect_procs=1, seed=91)
    with pytest.raises(ValueError, match="outside") as excinfo:
        collect_mod.collect_generation(gen_dir=gen, generation=1, checkpoint=ckpt,
                                       train_jsonl=train, settings=settings)
    assert tampered, "the second game never reached the writer"
    # the message alone identifies the process, game, dole index, opening, move and ply
    message = str(excinfo.value)
    assert message.startswith(f"collect process 0: game {tampered['game_id']} (dole index ")
    assert "opening o" in message
    assert "refused: played action " in message
    assert f"at move {tampered['move']} (ply {tampered['ply']})" in message
    games = [json.loads(r) for r in (gen / "procs" / "00" / "games.jsonl").read_text().splitlines() if r.strip()]
    assert len(games) == 1  # the first game was published, the tampered one was not
    assert games[0]["game_id"] != tampered["game_id"]
    starts = (gen / "starts.txt").read_text().splitlines()
    for g in games:  # the untampered game's ids round-trip to its UCI list
        start = seed_board_from_line(starts[int(g["dole_index"])]).fen()
        assert all(0 <= int(m) < POLICY_SIZE for m in g["moves"])
        assert _uci_moves(start, g["moves"], g["final_fen"]) == g["uci"]
