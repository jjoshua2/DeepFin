"""Which kinds of batch each test of a pool file meets. A pytest plugin; review branch only."""
from __future__ import annotations

import collections

import numpy as np

import chess_anti_engine.uci.multi_gpu_pucv_pool as pool_module

COUNTS: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
NOW = ["-"]
REAL = pool_module._distinct_leaf_rows


def wrapped(leaf_ids, is_term, n):
    eval_rows, dup_rows, dup_first = REAL(leaf_ids, is_term, n)
    c = COUNTS[NOW[0]]
    c["batches"] += 1
    term = np.flatnonzero(np.asarray(is_term[:n]) != 0)
    if term.size and eval_rows.size and term[0] < eval_rows[-1]:
        c["terminal_before_eval"] += 1
    if dup_rows.size:
        c["dups"] += 1
        c["dup_before_eval"] += int(dup_rows[0] < eval_rows[-1])
        c["two_or_more_dups"] += int(dup_rows.size > 1)
        c["dups_of_two_leaves"] += int(np.unique(dup_first).size > 1)
        c["leaf_three_times"] += int(np.unique(dup_first).size < dup_rows.size)
        c["dup_not_of_the_row_above"] += int((dup_first != dup_rows - 1).any())
        c["dup_not_of_row_0"] += int((dup_first != eval_rows[0]).any())
        if term.size:
            c["dups_and_terminals"] += 1
            c["terminal_before_dups_first"] += int(term[0] < dup_first.max())
            c["terminal_before_dup"] += int(term[0] < dup_rows.max())
    return eval_rows, dup_rows, dup_first


pool_module._distinct_leaf_rows = wrapped


def pytest_runtest_call(item):
    NOW[0] = item.name


def pytest_sessionfinish(session):
    del session
    print()
    for name, c in COUNTS.items():
        print("COVER |", name, "|", dict(c), flush=True)
