"""Record the reference outputs `deepfin --selfcheck` compares the C code with.

The self-check runs without python-chess (#1831): it compares the engine's C
encoders and move generator with outputs recorded HERE, once, from the Python
reference implementations, which need python-chess. For each self-check
position (`selfcheck.ENCODER_FENS`, and the start position after each of
`selfcheck.ENCODER_HISTORIES` and `selfcheck.REPETITION_HISTORIES`):

- the Python reference planes (`encoding.lc0.encode_lc0_full` +
  `encoding.features.extra_feature_planes_fast`) for each of the position's
  history encodings (`selfcheck.encodings_for`) and
  `selfcheck.FEATURE_VERSIONS`;
- python-chess's legal moves, as sorted UCI strings.

Written to ``chess_anti_engine/uci/selfcheck_golden.npz`` (shipped as package
data). tests/test_uci_selfcheck_golden.py recomputes all of it and fails when
the file no longer matches -- run this script then, and review the diff:

  PYTHONPATH=. python scripts/make_selfcheck_golden.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast

import chess
import numpy as np

from chess_anti_engine.encoding.features import extra_feature_planes_fast
from chess_anti_engine.encoding.lc0 import encode_lc0_full
from chess_anti_engine.uci import selfcheck as sc


def reference_boards() -> list[chess.Board]:
    """The self-check positions as python-chess boards (with move history
    for the last ones: the history and repetition planes are part of the
    check)."""
    boards = [chess.Board(fen) for fen in sc.ENCODER_FENS]
    for moves in (*sc.ENCODER_HISTORIES, *sc.REPETITION_HISTORIES):
        with_history = chess.Board()
        for uci in moves:
            with_history.push_uci(uci)
        boards.append(with_history)
    return boards


def reference_planes(board: chess.Board, encoding: str, version: str) -> np.ndarray:
    return np.concatenate([
        encode_lc0_full(board, input_history_encoding=encoding),
        extra_feature_planes_fast(board, version=version),
    ]).astype(np.float32)


def golden_arrays() -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    boards = reference_boards()
    arrays["fens"] = np.array([b.fen() for b in boards])
    for i, board in enumerate(boards):
        arrays[f"legal_{i}"] = np.array(sorted(m.uci() for m in board.legal_moves))
        for encoding in sc.encodings_for(i):
            for version in sc.FEATURE_VERSIONS:
                arrays[f"planes_{i}_{encoding}_{version}"] = reference_planes(
                    board, encoding, version)
    return arrays


def main() -> int:
    out = Path(sc.GOLDEN_FILE)
    # Typed as Any: numpy's stub reads the keyword arrays as its own
    # `allow_pickle` parameter.
    np.savez_compressed(out, **cast("dict[str, Any]", golden_arrays()))
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
