"""The packed input row: the 175 planes of lc0_root_legacy_meta + v2_threats as 166 64-bit words, 1,328 bytes in place of 44,800.

The C encoder is ``_packed_row_impl.h``, which names each word; ``model/packed_forward.py`` makes the planes from them, on the
net's device. Which form a search encodes is the net's to say: it reads ``takes_packed_rows`` off the evaluator, which reads it
off its net."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from chess_anti_engine.encoding.features import EXTRA_FEATURES_V2_THREATS, normalize_extra_features_encoding
from chess_anti_engine.encoding.lc0 import LC0_HISTORY_ROOT_LEGACY_META, normalize_lc0_history_encoding

#: int64 words of a row (``_mcts_tree.PACKED_ROW_WORDS``), and the planes that they hold.
ROW_WORDS, PLANES = 166, 175
#: The only input that the words hold.
HISTORY, FEATURES = LC0_HISTORY_ROOT_LEGACY_META, EXTRA_FEATURES_V2_THREATS


def takes_packed_rows(evaluator: Any) -> bool:
    return getattr(evaluator, "takes_packed_rows", False) is True


def check_packed_input(input_history_encoding: str | None, input_extra_features: str | None, *, where: str) -> None:
    """Refuse packed rows for an input that they do not hold."""
    if (normalize_lc0_history_encoding(input_history_encoding), normalize_extra_features_encoding(input_extra_features)) != (HISTORY, FEATURES):
        raise ValueError(f"{where}: packed rows hold the input {HISTORY} + {FEATURES}, not {input_history_encoding} + {input_extra_features}")


def encode_rows(boards: Sequence[Any], out: np.ndarray | None = None) -> np.ndarray:
    """The packed rows of ``CBoard`` objects, int64 [boards, ROW_WORDS], written to the first rows of ``out`` if given."""
    from chess_anti_engine.mcts import _mcts_tree

    if out is None:
        out = np.empty((len(boards), ROW_WORDS), dtype=np.int64)
    _mcts_tree.batch_encode_packed(list(boards), out)
    return out
