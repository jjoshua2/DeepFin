"""The selfplay tree keeps its memory at a reset (``selfplay/manager.py``, ``_reset_search_tree``).

What has to hold: a kept tree is as empty as a new one, so searches, games and rows stay the same; and a tree that one
large step has grown past ``_TREE_KEEP_BYTES`` still gives its memory back.
"""
from __future__ import annotations

import zlib
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.mcts._mcts_tree import MCTSTree
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.mcts.gumbel_c import run_gumbel_root_many_c
from chess_anti_engine.moves import POLICY_SIZE
from chess_anti_engine.replay.shard import samples_to_arrays
from chess_anti_engine.selfplay import manager, play_batch
from chess_anti_engine.simple_rl.collect import CollectSettings, build_configs
from tests.simple_rl_helpers import QuietStockfish

_TABLE = 1021
_CAPACITIES = ("node_cap", "child_cap", "cb_slot_cap", "cb_pool_cap", "ht_cap")
_COUNTS = ("node_count", "child_count", "cb_pool_count")


class _RowNet:
    """A net whose answer for a position depends on that position alone. Its value follows the piece count."""

    def __init__(self) -> None:
        rng = np.random.default_rng(20261230)
        self._policy = (2.0 * rng.standard_normal((_TABLE, POLICY_SIZE))).astype(np.float32)
        self._wdl = (0.3 * rng.standard_normal((_TABLE, 3))).astype(np.float32)

    def evaluate_encoded(self, x: np.ndarray, relations: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        del relations
        rows = np.ascontiguousarray(x, dtype=np.float32)
        index = np.array([zlib.crc32(row.tobytes()) % _TABLE for row in rows])
        wdl = self._wdl[index].copy()
        wdl[:, 0] += rows[:, :6].sum(axis=(1, 2, 3)) - rows[:, 6:12].sum(axis=(1, 2, 3))
        return self._policy[index], wdl


# Endings whose search meets proven nodes: a stalemate, a bare king after the queen is taken, a mate on the last rank.
_ENDINGS = ("7k/8/8/5K2/8/8/6Q1/8 w - - 0 1", "6k1/5ppp/8/8/8/8/8/K2R4 b - - 0 1")


def _boards(seed: int, n: int = 14) -> list[chess.Board]:
    rng = np.random.default_rng(seed)
    boards: list[chess.Board] = []
    while len(boards) < n:
        board = chess.Board()
        for _ in range(int(rng.integers(4, 90))):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(moves[int(rng.integers(len(moves)))])
        if not board.is_game_over():
            boards.append(board)
    return [*boards, *map(chess.Board, _ENDINGS)]


def _search(tree: MCTSTree, seed: int) -> list[bytes]:
    """One search call for 16 boards with the line's search settings: its answers, and every node it left."""
    boards = _boards(seed)
    probs, actions, values, _masks, _tree, roots = run_gumbel_root_many_c(
        None, boards, device="cpu", rng=np.random.default_rng(0), evaluator=_RowNet(), tree=tree, root_node_ids=None,
        cfg=GumbelConfig(simulations=100, topk=16, temperature=0.0, c_scale=1.0, c_visit=50.0, q_spread_floor=2.0,
                         add_noise=True, gumbel_scale=1.0, repetition_draw="in_tree_twofold"),
        per_game_simulations=[100 if i % 4 == 0 or i >= 14 else 16 for i in range(len(boards))],
        per_game_rng=[np.random.default_rng((seed, i)) for i in range(len(boards))], target_batch=64, vloss_weight=1,
    )
    assert {tree.get_solved_status(node) for node in range(tree.node_count())} == {-1, 0, 1, 2}
    out = [np.stack(probs).tobytes(), np.asarray(actions).tobytes(), np.asarray(values).tobytes(), repr(roots).encode()]
    for node in range(tree.node_count()):
        out += [a.tobytes() for a in tree.get_children_q(node, 0.0)]
        out.append(repr((tree.node_q(node), tree.get_solved_status(node), tree.is_expanded(node),
                         tree.get_virtual_loss(node))).encode())
    stats = tree.memory_stats()
    return [*out, repr(([stats[k] for k in _COUNTS], tree.tt_entry_stats())).encode()]


def test_a_reset_empties_the_tree_and_keeps_its_memory() -> None:
    tree, new = MCTSTree(), MCTSTree().memory_stats()
    _search(tree, 1)
    grown = tree.memory_stats()
    assert grown["node_cap"] > new["node_cap"]
    assert grown["cb_pool_cap"] > new["cb_pool_cap"]
    manager._reset_search_tree(tree)
    kept = tree.memory_stats()
    assert [kept[k] for k in _COUNTS] == [0, 0, 0]
    assert tree.tt_entry_stats() == MCTSTree().tt_entry_stats() == (0, -1)
    assert [kept[k] for k in _CAPACITIES] == [grown[k] for k in _CAPACITIES]


def test_searches_in_a_kept_tree_equal_those_in_a_new_one() -> None:
    tree = MCTSTree()
    for seed in range(1, 5):
        # The first search again after others: every slot it takes holds another search's node.
        for again in (seed, 1):
            manager._reset_search_tree(tree)
            assert _search(tree, again) == _search(MCTSTree(), again)


def test_a_tree_past_the_limit_gives_its_memory_back(monkeypatch: pytest.MonkeyPatch) -> None:
    tree, new = MCTSTree(), MCTSTree().memory_stats()
    expected = _search(tree, 1)
    used = tree.footprint_bytes()
    grown = tree.memory_stats()
    monkeypatch.setattr(manager, "_TREE_KEEP_BYTES", used)
    manager._reset_search_tree(tree)
    assert tree.memory_stats()["node_cap"] == grown["node_cap"]
    assert _search(tree, 1) == expected
    monkeypatch.setattr(manager, "_TREE_KEEP_BYTES", used - 1)
    manager._reset_search_tree(tree)
    assert tree.memory_stats() == new
    assert _search(tree, 1) == expected


# The play settings of the long scratch line, with fewer boards and shorter games.
_LINE: dict[str, Any] = {
    "sims": 100, "fast_sims": 16, "full_prob": 0.25, "topk": 16, "c_scale": 1.0, "c_visit": 50.0, "q_spread_floor": 2.0,
    "target_q_rescale": True, "vloss_weight": 1, "gumbel_target_batch": 64, "repetition_draw": "in_tree_twofold",
    "tree_reuse": False, "draw_rule": "threefold", "temp_start": 0.0, "temp_floor": 0.0, "temp_decay_plies": 10,
    "root_noise_decay_moves": 3, "root_noise_decay_start_move": 12, "resign_threshold": -0.93, "resign_consecutive": 1,
    "resign_playthrough": 0.1, "sf_labels": False,
}
# Carried roots and the older repetition rule, under which one search can read another one's nodes.
_CARRIED: dict[str, Any] = {**_LINE, "tree_reuse": True, "repetition_draw": "any_twofold"}


def _play(tmp_path: Path, settings: dict[str, Any]) -> list[Any]:
    lines = []
    for first in chess.Board().legal_moves:
        board = chess.Board()
        board.push(first)
        lines.append(f"{chess.STARTING_FEN} | {first.uci()} {next(iter(board.legal_moves)).uci()}")
    starts = tmp_path / "starts.txt"
    starts.write_text("\n".join(lines) + "\n")
    games = 10
    rows: dict[str, dict[str, Any]] = {}
    audits: list[Any] = []

    def on_rows(batch: Any) -> None:
        if batch.samples:
            rows[batch.samples[0].game_id] = samples_to_arrays(list(batch.samples))

    play_batch(
        None, device="cpu", rng=np.random.default_rng(3), stockfish=QuietStockfish([0.0, 1.0, 0.0]), evaluator=_RowNet(),
        games=6, target_games=games, fen_dole_queue=lines[:games], game_rng_base=77, doled_game_indices=list(range(games)),
        on_game_complete=on_rows, on_game_provenance=audits.append, retain_samples=False,
        **build_configs(CollectSettings(games=games, concurrency=6, max_plies=40, **settings),
                        {"input_history_encoding": "lc0_root_legacy_meta", "input_extra_features": "v2_threats"}, starts),
    )
    assert len(audits) == games
    assert rows
    return [(a.start.start_ordinal, a.game_id, a.played_move_indices, a.result, a.resolution, a.records, a.final_fen,
             {k: (np.asarray(v).dtype.str, np.asarray(v).shape, np.asarray(v).tobytes())
              for k, v in rows.get(a.game_id, {}).items()}) for a in audits]


@pytest.mark.parametrize("settings", [_LINE, _CARRIED], ids=["line", "carried"])
def test_games_and_rows_equal_those_of_a_tree_that_gives_its_memory_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any],
) -> None:
    monkeypatch.setattr(manager, "_TREE_RESET_NODES", 12_000)
    reset = manager._reset_search_tree
    capacities: list[int] = []

    def noted(tree: Any) -> None:
        reset(tree)
        assert tree.node_count() == 0
        capacities.append(tree.memory_stats()["node_cap"])

    monkeypatch.setattr(manager, "_reset_search_tree", noted)
    kept = _play(tmp_path, settings)
    kept_capacities = capacities[:]
    capacities.clear()
    monkeypatch.setattr(manager, "_TREE_KEEP_BYTES", 0)
    given_back = _play(tmp_path, settings)
    assert kept == given_back
    # Both ways were really taken, at the same number of resets, and the kept memory does not go on growing.
    assert len(kept_capacities) == len(capacities) > 5
    assert set(capacities) == {MCTSTree().memory_stats()["node_cap"]}
    assert min(kept_capacities) > max(capacities)
    assert max(kept_capacities) <= 8 * manager._TREE_RESET_NODES
