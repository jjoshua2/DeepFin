"""Syzygy table names, without python-chess.

python-chess's ``chess.syzygy.is_tablename`` / ``normalize_tablename`` with
their defaults, TRANSCRIBED FROM PYTHON-CHESS (GPL-3.0) -- on the list for
any non-GPL licensing decision, beside `encoding/_cboard_impl.h`'s
pseudo-legal move generation -- so that naming a table file never depends on
whether python-chess is installed (the engine's SyzygyPath load report,
`uci/tb_root._why_dropped`). Pinned name by name against python-chess by
tests/test_syzygy_names.py.

A table name is ``<white men>v<black men>`` over ``KQRBNP``. It is
normalized when each side lists its men in ``KQRBNP`` order and the stronger
side (more men; on a tie, the earlier pieces) comes first: ``KRPvKR``, never
``KRvKRP`` or ``KPRvKR``.
"""
from __future__ import annotations

import re

_PIECES = "KQRBNP"
_NAME = re.compile(r"^[KQRBNP]+v[KQRBNP]+\Z")
#: The most men a table holds (Syzygy publishes up to 7).
MAX_MEN = 7


def normalize_tablename(name: str) -> str:
    """The normalized form of ``name`` (``KvKP`` -> ``KPvK``). Raises
    ValueError for a name without a ``v`` or with a letter outside ``KQRBNP``."""
    white, black = name.split("v", 1)
    white = "".join(sorted(white, key=_PIECES.index))
    black = "".join(sorted(black, key=_PIECES.index))
    if (len(white), [_PIECES.index(c) for c in black]) < (len(black), [_PIECES.index(c) for c in white]):
        return black + "v" + white
    return white + "v" + black


def is_tablename(name: str) -> bool:
    """Whether ``name`` is a normalized Syzygy table name with one king per
    side and at most `MAX_MEN` men (``KvK`` is not a table)."""
    return (
        len(name) <= MAX_MEN + 1
        and bool(_NAME.match(name))
        and normalize_tablename(name) == name
        and name != "KvK" and name.startswith("K") and "vK" in name
    )
