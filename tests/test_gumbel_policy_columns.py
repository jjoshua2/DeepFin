"""The Gumbel search reads a compact net's 1858 logits where the evaluator wrote them.

Until 2026-12-24 every leaf batch was widened to 4672 columns in Python before C read some thirty of them a leaf.
``gumbel_c._continue_sims`` now hands C the rows as they are, with the column of every action. These tests hold the
search to the one that the widened rows give, on each leaf path, with evaluators that reuse their output buffers.
"""
from __future__ import annotations

from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.mcts import gumbel_c
from chess_anti_engine.mcts._mcts_tree import MCTSTree
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.moves import (
    COMPACT_POLICY_SIZE,
    COMPACT_TO_FULL_POLICY,
    FULL_TO_COMPACT_POLICY,
    POLICY_SIZE,
    policy_batch_to_full,
)
from tests.test_gumbel_leaf_cache import _FENS, _plies, _Probe, _Rows, _RowNet


class _CompactNet(_RowNet):
    """``_RowNet`` with a 1858-wide head whose outputs live in buffers that the next forward writes over: one a slot
    in place, one for all otherwise, as in ``DirectGPUEvaluator``. ``wide`` widens each batch as the search used to."""

    def __init__(self, transport: str, *, wide: bool = False, inplace: bool | None = None) -> None:
        super().__init__(transport)
        self.wide = wide
        if inplace is not None:
            self.supports_inplace_api = inplace
        self.out = [(np.zeros((4096, COMPACT_POLICY_SIZE), np.float32), np.zeros((4096, 3), np.float32)) for _ in range(2)]

    def _kept(self, x: np.ndarray, slot: int) -> tuple[np.ndarray, np.ndarray]:
        full, wdl = super()._eval(x)
        pol_out, wdl_out = self.out[slot]
        pol_out[:], wdl_out[:] = np.nan, np.nan  # whoever still reads the previous batch here reads no number
        n = len(x)
        pol_out[:n], wdl_out[:n] = full[:, COMPACT_TO_FULL_POLICY], wdl
        return (policy_batch_to_full(pol_out[:n], fill_value=-1e9) if self.wide else pol_out[:n]), wdl_out[:n]

    def _eval(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._kept(x, 0)

    def evaluate_inplace_async(self, bsz: int, *, slot: int = 0, **_kw: Any) -> tuple[_Rows, _Rows, None]:
        pol, wdl = self._kept(self._bufs[slot][:bsz], slot)
        return _Rows(pol), _Rows(wdl), None


def _search(temp: float = 1.0) -> GumbelConfig:
    return GumbelConfig(simulations=32, topk=8, temperature=0.0, add_noise=False, full_tree=True, policy_temp=temp)


PATHS = [("copy", None), ("inplace", None), ("pipeline", True), ("pipeline", False)]


@pytest.mark.parametrize(("transport", "inplace"), PATHS, ids=["copy", "in place", "two groups in place", "two groups"])
@pytest.mark.parametrize(("temp", "target_batch", "entries"), [(1.0, 64, 0), (1.5, 1, 0), (1.0, 64, 16_384)])
def test_the_search_is_the_one_that_the_widened_rows_give(
    transport: str, inplace: bool | None, temp: float, target_batch: int, entries: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    widths: list[int] = []
    real = gumbel_c._continue_sims

    def seen(tree: Any, pol: np.ndarray, wdl: np.ndarray, *, cfg: GumbelConfig) -> int | None:
        widths.append(int(pol.shape[1]))
        return real(tree, pol, wdl, cfg=cfg)

    monkeypatch.setattr(gumbel_c, "_continue_sims", seen)
    if entries:
        monkeypatch.setattr(_CompactNet, "leaf_cache_identity", 1, raising=False)
    runs = []
    for wide in (True, False):
        widths.clear()
        ev = _CompactNet(transport, wide=wide, inplace=inplace)
        runs.append(list(_plies(ev, entries=entries, target_batch=target_batch, vloss=1, plies=2, cfg=_search(temp),
                                probe=_Probe())))
        assert set(widths) == {POLICY_SIZE if wide else COMPACT_POLICY_SIZE}  # every leaf batch, as the net gave it
    assert runs[0] == runs[1]


def test_only_the_roots_are_widened(monkeypatch: pytest.MonkeyPatch) -> None:
    rows: list[int] = []
    real = gumbel_c._policy_logits_to_full

    def seen(pol: np.ndarray, *, cfg: GumbelConfig) -> np.ndarray:
        rows.append(len(pol))
        return real(pol, cfg=cfg)

    monkeypatch.setattr(gumbel_c, "_policy_logits_to_full", seen)
    list(_plies(_CompactNet("inplace"), entries=0, target_batch=64, vloss=1, plies=2, cfg=_search()))
    assert rows == [len(_FENS)] * 2


def _started() -> tuple[MCTSTree, int, np.ndarray]:
    """A search of one board that waits for its first leaves, and the legal moves of the first leaf."""
    tree, cb = MCTSTree(), CBoard.from_board(chess.Board())
    legal = cb.legal_move_indices()
    priors = np.full(legal.size, 1.0 / legal.size)
    rid = tree.add_root(1, 0.0)
    tree.expand(rid, legal.astype(np.int32), priors)
    pri = np.zeros(POLICY_SIZE)
    pri[legal] = priors
    n = tree.start_gumbel_sims([cb], np.array([rid], np.int32), [[int(legal[0]), int(legal[1])]], [np.zeros(POLICY_SIZE)],
                               [pri], np.array([8], np.int32), np.zeros(1), 0.1, 50.0, 2.5, 1.2, True,
                               np.empty((64, 146, 8, 8), np.float32), 0, 0, 0)
    assert n
    flat, counts = tree.get_pending_legal_indices()
    return tree, int(n), np.asarray(flat[:int(counts[0])])


def test_an_action_without_a_column_reads_the_fill_value() -> None:
    """The widened rows held -1e9 there: no share beside any other move, and equal shares when no move has a column."""
    results = []
    for none in (False, True):
        for widen in (True, False):
            tree, n, legal = _started()
            cols = FULL_TO_COMPACT_POLICY.copy()
            cols[legal if none else legal[:3]] = -1
            pol = np.random.default_rng(3).standard_normal((n, COMPACT_POLICY_SIZE)).astype(np.float32)
            wdl = np.zeros((n, 3), np.float32)
            if widen:
                full = np.where(cols >= 0, pol[:, cols], np.float32(-1e9))
                left = tree.continue_gumbel_sims(full, wdl)
            else:
                left = tree.continue_gumbel_sims(pol, wdl, cols)
            assert left is None or left > 0
            leaves = [tree.find_child(0, int(a)) for a in tree.get_children_visits(0)[0]]
            priors = [tuple(np.asarray(x).tolist() for x in tree.get_children_priors(c)) for c in leaves if c >= 0]
            assert any(moves for moves, _ in priors)
            results.append(priors)
    assert results[0] == results[1]
    assert results[2] == results[3]
    assert results[0] != results[2]


@pytest.mark.parametrize(("cols", "width", "says"), [
    (FULL_TO_COMPACT_POLICY[:-1], COMPACT_POLICY_SIZE, "policy columns must be"),
    (np.where(FULL_TO_COMPACT_POLICY == 5, COMPACT_POLICY_SIZE, FULL_TO_COMPACT_POLICY), COMPACT_POLICY_SIZE, "policy columns must be"),
    (np.where(FULL_TO_COMPACT_POLICY == 5, -2, FULL_TO_COMPACT_POLICY), COMPACT_POLICY_SIZE, "policy columns must be"),
    (FULL_TO_COMPACT_POLICY, COMPACT_POLICY_SIZE - 1, "policy columns must be"),
    (None, COMPACT_POLICY_SIZE, "pol must have shape"),
], ids=["short table", "column past the row", "column below -1", "narrower rows", "no table for compact rows"])
def test_a_table_that_does_not_fit_the_rows_is_refused_and_the_search_goes_on(cols: Any, width: int, says: str) -> None:
    tree, n, _legal = _started()
    wdl = np.zeros((n, 3), np.float32)
    with pytest.raises(ValueError, match=says):
        tree.continue_gumbel_sims(np.zeros((n, width), np.float32), wdl, None if cols is None else cols.astype(np.int32))
    good = tree.continue_gumbel_sims(np.zeros((n, COMPACT_POLICY_SIZE), np.float32), wdl, FULL_TO_COMPACT_POLICY)
    assert good is None or good > 0
