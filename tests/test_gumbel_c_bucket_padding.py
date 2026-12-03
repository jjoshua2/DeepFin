"""Bucket padding reaches the evaluator as zero rows on every arm that sends it.

The C walk writes only a batch's live leaf rows, and `_pad_for_bucket` rounds
the forward up to a compiled bucket. The rows in between used to be whatever
the leaf buffer last held: an earlier batch's leaves, or never-written memory,
which reached evaluators as rows with NaN in them. With ``compute_relations``
on, the relation rows beside them held an earlier batch's relations. The search
slices every output back to the live rows, so search results did not depend on
them; this pins what the forward is given.

Every buffer starts dirty here (NaN-filled in-place slots, a NaN-filled
``np.empty``), so a padding row the search does not zero fails the test
whatever the allocator happened to return.
"""
from __future__ import annotations

from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine import inference
from chess_anti_engine.encoding import input_plane_count
from chess_anti_engine.mcts import gumbel_c as gumbel_c_mod
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.mcts.gumbel_c import run_gumbel_root_many_c

from tests.test_gumbel_c_leaf_duplication import _FENS, POLICY_SIZE


class _DirtyEmptyNumpy:
    """``numpy`` as `gumbel_c` sees it, except that a 4-D ``empty`` (a leaf
    encode buffer) comes back filled with NaN, or with every bit set for an
    integer dtype, instead of whatever memory the allocator hands out."""

    def __getattr__(self, name: str) -> Any:
        return getattr(np, name)

    @staticmethod
    def empty(shape: Any, dtype: Any = float, *args: Any, **kwargs: Any) -> np.ndarray:
        a = np.empty(shape, dtype, *args, **kwargs)
        if a.ndim == 4:
            if np.issubdtype(a.dtype, np.floating):
                a.fill(np.nan)
            else:
                a.view(np.uint8).fill(0xFF)
        return a


class _Rows:
    """An output array the async arms can slice and call ``.numpy()`` on."""

    def __init__(self, a: np.ndarray) -> None:
        self.a = a

    def __getitem__(self, k: slice) -> _Rows:
        return _Rows(self.a[k])

    def numpy(self) -> np.ndarray:
        return self.a


def _dirty_rows(rows: np.ndarray) -> int:
    """Rows that are not all zero (a NaN row counts)."""
    return int((rows.reshape(rows.shape[0], -1) != 0).any(axis=1).sum())


class _PadSpy:
    """Counts the padding rows it is sent that are not all zero.

    The live count arrives as ``live_rows=``, which the search passes on every
    padded forward while a forward-size trace is on. Outputs depend only on the
    row, so a padding row could change a result only if the search read it.
    """

    def __init__(self) -> None:
        self.padded_calls = 0
        self.pad_rows = 0
        self.dirty_pad_rows = 0
        self.relation_pad_calls = 0
        self.dirty_relation_pad_rows = 0

    @property
    def accepts_live_rows(self) -> bool:
        return True

    def _score(
        self, x: np.ndarray, relations: np.ndarray | None, live_rows: int | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float32)
        n = int(x.shape[0])
        if live_rows is not None and n > live_rows:
            self.padded_calls += 1
            self.pad_rows += n - live_rows
            self.dirty_pad_rows += _dirty_rows(x[live_rows:])
            if relations is not None:
                assert len(relations) == n
                self.relation_pad_calls += 1
                self.dirty_relation_pad_rows += _dirty_rows(np.asarray(relations)[live_rows:])
        with np.errstate(all="ignore"):
            s = np.nan_to_num(x.reshape(n, -1)[:, :768].sum(axis=1))
        pol = np.zeros((n, POLICY_SIZE), dtype=np.float32)
        pol[:, :64] = (s % 7.0)[:, None]
        wdl = np.stack([np.tanh(s / 50.0), np.zeros(n), -np.tanh(s / 50.0)], axis=1)
        return pol, wdl.astype(np.float32)

    def evaluate_encoded(
        self, x: np.ndarray, relations: np.ndarray | None = None, *,
        live_rows: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._score(x, relations, live_rows)


class _AsyncPadSpy(_PadSpy):
    """The same spy behind the async entry (the single-loop async arm, and the
    two-group pipeline at 64 boards)."""

    def evaluate_encoded_async(
        self, x: np.ndarray, relations: np.ndarray | None = None, *,
        live_rows: int | None = None,
    ) -> tuple[_Rows, _Rows, None]:
        pol, wdl = self._score(x, relations, live_rows)
        return _Rows(pol), _Rows(wdl), None


class _UnpaddedAsyncPadSpy(_AsyncPadSpy):
    """Asks for unpadded leaf rows but has an async entry, which always sends
    padded rows, so its padding must be zeroed like any other."""

    wants_unpadded_leaf_rows = True


class _InplacePadSpy(_AsyncPadSpy):
    """The pinned-slot API without torch: the C walk encodes straight into
    two slots that start full of NaN (the zero-copy single arm, and the
    in-place pipeline at 64 boards)."""

    supports_inplace_api = True
    n_slots = 2
    _max_batch = 1024

    def __init__(self) -> None:
        super().__init__()
        planes = input_plane_count(GumbelConfig().input_extra_features)
        self._slots = [
            np.full((self._max_batch, planes, 8, 8), np.nan, dtype=np.float32)
            for _ in range(self.n_slots)
        ]

    def get_input_buffer(self, bsz: int, slot: int = 0) -> np.ndarray:
        return self._slots[slot][:bsz]

    def evaluate_inplace_async(
        self, bsz: int, slot: int = 0, relations: np.ndarray | None = None, *,
        live_rows: int | None = None,
    ) -> tuple[_Rows, _Rows, None]:
        pol, wdl = self._score(self._slots[slot][:bsz], relations, live_rows)
        return _Rows(pol), _Rows(wdl), None


def _boards(n: int) -> list[chess.Board]:
    if n <= len(_FENS):
        return [chess.Board(f) for f in _FENS[:n]]
    rng = np.random.default_rng(5)
    out = []
    for _ in range(n):
        b = chess.Board()
        for _ply in range(int(rng.integers(0, 12))):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(moves[int(rng.integers(0, len(moves)))])
        out.append(b)
    return out


_LONG, _SHORT = [128] * 32, [32] * 32


@pytest.mark.parametrize("rule", ["any_twofold", "in_tree_twofold"])
@pytest.mark.parametrize(
    ("spy_cls", "n_boards", "per_game_simulations", "relations"),
    [
        (_PadSpy, 8, None, False),
        (_AsyncPadSpy, 8, None, False),
        (_UnpaddedAsyncPadSpy, 8, None, False),
        (_AsyncPadSpy, 64, None, False),
        # One group of the pipeline runs out first and the other drains alone.
        (_AsyncPadSpy, 64, _LONG + _SHORT, False),
        (_AsyncPadSpy, 64, _SHORT + _LONG, False),
        (_InplacePadSpy, 8, None, False),
        (_InplacePadSpy, 64, None, False),
        (_InplacePadSpy, 64, _LONG + _SHORT, False),
        # Relations keep the search on the single loop (no pipeline).
        (_PadSpy, 8, None, True),
        (_InplacePadSpy, 8, None, True),
    ],
    ids=[
        "dense", "async", "async-wants-unpadded", "pipelined", "drain-group-0",
        "drain-group-1",
        "inplace", "inplace-pipelined", "inplace-drain",
        "dense-relations", "inplace-relations",
    ],
)
def test_bucket_padding_rows_reach_the_evaluator_as_zeros(
    monkeypatch: pytest.MonkeyPatch, spy_cls: type[_PadSpy], n_boards: int,
    per_game_simulations: list[int] | None, relations: bool, rule: str,
) -> None:
    monkeypatch.setattr(inference, "_FORWARD_SIZE_TRACE", True)
    monkeypatch.setattr(gumbel_c_mod, "np", _DirtyEmptyNumpy())
    ev = spy_cls()
    cfg = GumbelConfig(
        simulations=128, topk=8, temperature=0.0, add_noise=False,
        repetition_draw=rule, compute_relations=relations,
    )
    run_gumbel_root_many_c(
        None, _boards(n_boards), device="cpu", rng=np.random.default_rng(0),
        cfg=cfg, evaluator=ev, vloss_weight=1,
        per_game_simulations=per_game_simulations,
    )
    assert ev.padded_calls > 0, "no padded forward; the test checks nothing"
    assert ev.dirty_pad_rows == 0, (
        f"{ev.dirty_pad_rows} of {ev.pad_rows} padding rows were not zero"
    )
    assert ev.relation_pad_calls == (ev.padded_calls if relations else 0)
    assert ev.dirty_relation_pad_rows == 0, (
        f"{ev.dirty_relation_pad_rows} of {ev.pad_rows} relation padding rows were not zero"
    )
