"""Bucket padding reaches the evaluator as zero rows on every arm that sends it.

The C walk writes only a batch's live leaf rows, and `_pad_for_bucket` rounds
the forward up to a compiled bucket. The rows in between used to be whatever
the leaf buffer last held: an earlier batch's leaves, or never-written
``np.empty`` memory, which reached evaluators as rows with NaN in them. The
search slices every output back to the live rows, so search results did not
depend on them; this pins what the forward is given.
"""
from __future__ import annotations

import chess
import numpy as np
import pytest

from chess_anti_engine import inference
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.mcts.gumbel_c import run_gumbel_root_many_c

from tests.test_gumbel_c_leaf_duplication import _FENS, POLICY_SIZE


class _Rows:
    """An output array the async arms can slice and call ``.numpy()`` on."""

    def __init__(self, a: np.ndarray) -> None:
        self.a = a

    def __getitem__(self, k: slice) -> _Rows:
        return _Rows(self.a[k])

    def numpy(self) -> np.ndarray:
        return self.a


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

    @property
    def accepts_live_rows(self) -> bool:
        return True

    def evaluate_encoded(
        self, x: np.ndarray, relations: np.ndarray | None = None, *,
        live_rows: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        del relations  # BatchEvaluator conformance
        x = np.asarray(x, dtype=np.float32)
        n = int(x.shape[0])
        if live_rows is not None and n > live_rows:
            pad = x[live_rows:].reshape(n - live_rows, -1)
            self.padded_calls += 1
            self.pad_rows += n - live_rows
            self.dirty_pad_rows += int((pad != 0).any(axis=1).sum())  # NaN counts
        with np.errstate(all="ignore"):
            s = np.nan_to_num(x.reshape(n, -1)[:, :768].sum(axis=1))
        pol = np.zeros((n, POLICY_SIZE), dtype=np.float32)
        pol[:, :64] = (s % 7.0)[:, None]
        wdl = np.stack([np.tanh(s / 50.0), np.zeros(n), -np.tanh(s / 50.0)], axis=1)
        return pol, wdl.astype(np.float32)


class _AsyncPadSpy(_PadSpy):
    """The same spy behind the async entry (the single-loop async arm, and the
    two-group pipeline at 64 boards)."""

    def evaluate_encoded_async(
        self, x: np.ndarray, relations: np.ndarray | None = None, *,
        live_rows: int | None = None,
    ) -> tuple[_Rows, _Rows, None]:
        pol, wdl = self.evaluate_encoded(x, relations, live_rows=live_rows)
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
    ("spy_cls", "n_boards", "per_game_simulations"),
    [
        (_PadSpy, 8, None),
        (_AsyncPadSpy, 8, None),
        (_AsyncPadSpy, 64, None),
        # One group of the pipeline runs out first and the other drains alone.
        (_AsyncPadSpy, 64, _LONG + _SHORT),
        (_AsyncPadSpy, 64, _SHORT + _LONG),
    ],
    ids=["dense", "async", "pipelined", "drain-group-0", "drain-group-1"],
)
def test_bucket_padding_rows_reach_the_evaluator_as_zeros(
    monkeypatch: pytest.MonkeyPatch, spy_cls: type[_PadSpy], n_boards: int,
    per_game_simulations: list[int] | None, rule: str,
) -> None:
    monkeypatch.setattr(inference, "_FORWARD_SIZE_TRACE", True)
    ev = spy_cls()
    cfg = GumbelConfig(
        simulations=128, topk=8, temperature=0.0, add_noise=False,
        repetition_draw=rule,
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
