"""``_value_scalar_from_wdl_logits``: WDL logits to a side-to-move scalar.

Read by the UCI engine (``uci/search.py``, ``uci/root_parallel_gumbel.py``) and
by ``mcts/gumbel_c.py``. The module name is historical. The pure-Python PUCT
search that used to live here (``run_mcts_many``/``run_mcts``/``MCTSConfig``)
was retired on 2026-11-14; the Python tree primitives (``Node``,
``_expand_sparse``, ``_backprop``, ``_terminal_value``) that the pure-Python
Gumbel search was built on left the package with that search on 2026-12-16 and
live on only in the test-only parity oracle ``tests/_python_gumbel_reference.py``
(restore commit ``1eb529ca``, ``docs/archive/python_reference_route.md``).
"""
from __future__ import annotations

import math

import numpy as np


def _value_scalar_from_wdl_logits(wdl_logits: np.ndarray) -> float:
  # Convert (3,) logits into a scalar v in [-1,1] from side-to-move perspective.
  # Pure Python math is faster than numpy for 3-element arrays.
    w, d, l = float(wdl_logits[0]), float(wdl_logits[1]), float(wdl_logits[2])
    mx = max(w, d, l)
    ew = math.exp(w - mx)
    ed = math.exp(d - mx)
    el = math.exp(l - mx)
    s = ew + ed + el
    return (ew - el) / s if s > 0 else 0.0
