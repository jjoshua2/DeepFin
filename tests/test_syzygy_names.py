"""`utils.syzygy_names` is python-chess's table-name rules, name by name."""
from __future__ import annotations

import itertools

import chess.syzygy

from chess_anti_engine.utils import syzygy_names


def _names() -> list[str]:
    """Every normalized table name up to 7 men, every side ordering and mirror
    of the small ones, and the malformed shapes a directory can hold."""
    names = set(chess.syzygy.tablenames(piece_count=7))
    small = list(chess.syzygy.tablenames(piece_count=4))
    for name in small:
        white, black = name.split("v")
        for w in {"".join(p) for p in itertools.permutations(white)}:
            for b in {"".join(p) for p in itertools.permutations(black)}:
                names |= {f"{w}v{b}", f"{b}v{w}"}
    names |= {"KvK", "KQQQQQQQvK", "KQQQQQQvK", "QKvK", "KQvQ", "KQKvK", "KQvKK", "kqvk", "KqvK",
              "KQvk", "KQ", "vK", "Kv", "v", "", "junk", "KXvK", "KQvKvR", "KQ vK", "notes", "readme"}
    return sorted(names)


def _outcome(fn, name: str) -> object:
    try:
        return fn(name)
    except ValueError:
        return ValueError


def test_both_helpers_match_python_chess_on_every_name() -> None:
    names = _names()
    assert "KRBPvKQN" in names  # the 7-man names are in
    wrong = [(name, helper) for name in names for helper in ("is_tablename", "normalize_tablename")
             if _outcome(getattr(syzygy_names, helper), name)
             != _outcome(getattr(chess.syzygy, helper), name)]
    assert wrong == [], wrong[:10]
