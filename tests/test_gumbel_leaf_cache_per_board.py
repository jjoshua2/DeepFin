"""The cross-ply leaf cache (mcts/leaf_cache.py) together with per-board halving rounds
(``run_gumbel_root_many_c(per_board_rounds=True)``), through the real C search on CPU.

The two meet in the C step loop. Per-board rounds return after every rep (leaf target batch 1), so batches are
small and a batch the cache answers whole is common; such a batch is backed up inside ``gss_advance`` and the
per-board step goes on (also from a flush cursor) without a Python round trip. What has to hold:

* the cache changes no search with per-board rounds on, under either repetition rule;
* ``gumbel_eval_batches()`` counts only the batches handed to the evaluator: it equals the evaluator calls after
  the root batch, and with the cache's all-hit batches (``cached_batches``) it adds up to the cache-off count;
* a buffer-full flush fires at the same leaves with the cache on or off, and an all-hit flushed batch resumes in C;
* per-board rounds still cut the evaluator calls with the cache on, and still equal shared rounds under the in-tree
  twofold rule (the only rule under which per-board rounds claim that);
* abandoning a search with a partly answered batch pending removes the virtual loss of every pending leaf, hits
  included.

The evaluator is a function of the encoded row alone, so a cached answer is exactly what the evaluator would
have given.
"""
from __future__ import annotations

import dataclasses
import random
import zlib
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.mcts import gumbel_c as gumbel_c_mod
from chess_anti_engine.mcts._mcts_tree import MCTSTree, leaf_cache_counters
from chess_anti_engine.mcts.gumbel import REPETITION_DRAW_ANY_TWOFOLD, REPETITION_DRAW_IN_TREE_TWOFOLD, GumbelConfig
from chess_anti_engine.mcts.gumbel_c import buffer_full_flushes, run_gumbel_root_many_c
from chess_anti_engine.moves import POLICY_SIZE, index_to_move

_TABLE = 4093
_ENTRIES = 16_384


class _RowEvaluator:
    """Policy and WDL logits that are a function of the encoded row alone, behind a declared network identity
    (the table never changes). ``cap`` is the copying path's leaf-buffer cap (``search_leaf_row_cap``). Each call
    records its row count and the leaf-cache counters at that moment."""

    supports_legal_bf16 = False
    leaf_cache_identity = 1

    def __init__(self, cap: int | None = None) -> None:
        self.search_leaf_row_cap = cap
        rng = np.random.default_rng(20261221)
        self._pol = (rng.standard_normal((_TABLE, POLICY_SIZE)) * 2.0).astype(np.float32)
        self._wdl = (rng.standard_normal((_TABLE, 3)) * 1.5).astype(np.float32)
        self.calls: list[int] = []
        self.counters_at_call: list[dict[str, int]] = []

    def evaluate_encoded(self, x, relations=None):
        del relations
        n = int(x.shape[0])
        self.calls.append(n)
        self.counters_at_call.append(_counters())
        flat = np.ascontiguousarray(x, dtype=np.float32).reshape(n, -1)
        idx = np.array([zlib.crc32(flat[i].tobytes()) % _TABLE for i in range(n)])
        return self._pol[idx], self._wdl[idx]


def _counters() -> dict[str, int]:
    return {k: int(v) for k, v in leaf_cache_counters().items()}


def _positions(n: int) -> list[chess.Board]:
    """Seeded random-game positions with at least two legal moves."""
    rnd = random.Random(11)
    out: list[chess.Board] = []
    while len(out) < n:
        board = chess.Board()
        for _ in range(rnd.randrange(4, 60)):
            moves = list(board.legal_moves)
            if not moves or board.is_game_over(claim_draw=True):
                break
            board.push(rnd.choice(moves))
        if not board.is_game_over(claim_draw=True) and board.legal_moves.count() >= 2:
            out.append(board.copy())
    return out


_BOARDS = _positions(12)
# Production's 16/100 pair and others, so the boards' round schedules differ.
_SIMS = [(16, 100, 64, 37, 25, 16)[i % 6] for i in range(len(_BOARDS))]


def _cfg(rule: str) -> GumbelConfig:
    return dataclasses.replace(
        GumbelConfig(simulations=100, topk=16, temperature=0.0, add_noise=True, gumbel_scale=1.0),
        full_tree=True, repetition_draw=rule,
    )


def _game(*, per_board: bool, rule: str = REPETITION_DRAW_IN_TREE_TWOFOLD, entries: int, cap: int | None = None,
          plies: int = 2, repeat: bool = False, abandon: Any = None) -> tuple[list[dict[str, Any]], _RowEvaluator]:
    """Search ``_BOARDS`` for ``plies`` plies, each with a fresh tree (tree reuse off) and one evaluator, so the
    cache (when on) carries from ply to ply. ``repeat``: every ply searches the same positions with the same noise
    (so every leaf after the first ply is a hit); otherwise each board plays its chosen move. ``abandon`` is
    called as ``abandon(ply, evaluator)`` and returns the ``abandon_fn`` for that ply (or None)."""
    ev = _RowEvaluator(cap)
    boards = [b.copy() for b in _BOARDS]
    out = []
    for ply in range(plies):
        seed_ply = 0 if repeat else ply
        before = _counters()
        flushes = buffer_full_flushes()
        first_call = len(ev.calls)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gumbel_c_mod, "_COMPILED_BATCH_BUCKETS", ())
            probs, acts, vals, _masks, tree, root_ids = run_gumbel_root_many_c(
                None, [b.copy() for b in boards], device="cpu", rng=np.random.default_rng(seed_ply),
                cfg=_cfg(rule), evaluator=ev, target_batch=1, vloss_weight=1, tree=MCTSTree(),
                root_node_ids=None, per_game_simulations=list(_SIMS),
                per_game_rng=[np.random.default_rng(1000 * seed_ply + j) for j in range(len(boards))],
                per_board_rounds=per_board, leaf_cache_entries=entries,
                abandon_fn=None if abandon is None else abandon(ply, ev),
            )
        after = _counters()
        results = []
        for j in range(len(boards)):
            rid = int(root_ids[j])
            actions, visits, q = tree.get_children_q(rid, 0.0)
            order = np.argsort(np.asarray(actions))
            results.append({"actions": np.asarray(actions)[order], "visits": np.asarray(visits)[order],
                            "q": np.asarray(q)[order], "probs": np.asarray(probs[j]), "action": int(acts[j]),
                            "value": float(vals[j])})
        out.append({"results": results, "eval_batches": int(tree.gumbel_eval_batches()),
                    "calls": len(ev.calls) - first_call, "rows": sum(ev.calls[first_call:]),
                    "flushes": buffer_full_flushes() - flushes,
                    "lc": {k: after[k] - before[k] for k in after}, "tree": tree, "root_ids": list(root_ids)})
        if not repeat:
            nxt = []
            for b, r in zip(boards, results, strict=True):
                b2 = b.copy()
                b2.push(index_to_move(r["action"], b))
                if b2.is_game_over(claim_draw=True) or b2.legal_moves.count() < 2:
                    b2 = b.copy()  # keep the position: the next ply then searches it again
                nxt.append(b2)
            boards = nxt
    return out, ev


def _assert_same_plies(got: list[dict[str, Any]], want: list[dict[str, Any]], where: str) -> None:
    assert len(got) == len(want)
    for ply, (g, w) in enumerate(zip(got, want, strict=True)):
        for j, (a, b) in enumerate(zip(g["results"], w["results"], strict=True)):
            at = f"{where}, ply {ply}, board {j}"
            np.testing.assert_array_equal(a["actions"], b["actions"], err_msg=at)
            np.testing.assert_array_equal(a["visits"], b["visits"], err_msg=at)
            np.testing.assert_array_equal(a["q"], b["q"], err_msg=at)
            np.testing.assert_array_equal(a["probs"], b["probs"], err_msg=at)
            assert a["action"] == b["action"], at
            assert a["value"] == b["value"], at


def _assert_batch_accounting(on: list[dict[str, Any]], off: list[dict[str, Any]]) -> None:
    """``gumbel_eval_batches()`` counts the batches handed to the evaluator (every call after the root batch);
    the cache's all-hit batches are counted apart, and the two add up to the cache-off count."""
    for ply, (a, b) in enumerate(zip(on, off, strict=True)):
        assert a["eval_batches"] == a["calls"] - 1, (ply, a["eval_batches"], a["calls"])
        assert b["eval_batches"] == b["calls"] - 1, (ply, b["eval_batches"], b["calls"])
        assert a["eval_batches"] + a["lc"]["cached_batches"] == b["eval_batches"], (ply, a["lc"])
        assert a["rows"] + a["lc"]["hits"] == b["rows"], (ply, a["rows"], a["lc"]["hits"], b["rows"])


@pytest.mark.parametrize("rule", [REPETITION_DRAW_IN_TREE_TWOFOLD, REPETITION_DRAW_ANY_TWOFOLD])
def test_the_cache_changes_no_per_board_search(rule: str) -> None:
    """Per-board rounds, two plies with the cache carried between them: cache on equals cache off, bit for bit,
    under either repetition rule, with hits and with the batch accounting above."""
    off, _ = _game(per_board=True, rule=rule, entries=0)
    on, _ = _game(per_board=True, rule=rule, entries=_ENTRIES)
    _assert_same_plies(on, off, f"cache on vs off, {rule}")
    _assert_batch_accounting(on, off)
    assert on[1]["lc"]["hits"] > 0, on[1]["lc"]
    assert on[1]["rows"] < off[1]["rows"]


def test_an_all_hit_flushed_batch_resumes_in_c() -> None:
    """An 8-leaf buffer (buffer-full flushes mid-rep) and virtual loss 1. The second ply searches the same
    positions with the same noise, so every one of its batches, flushed ones included, is answered whole by the
    cache: it is backed up inside ``gss_advance``, and the per-board step resumes from the flush cursor without a
    Python round trip. The flushes fire at the same leaves as with the cache off, and both plies equal the
    cache-off search."""
    off, _ = _game(per_board=True, entries=0, cap=8, repeat=True)
    on, ev_on = _game(per_board=True, entries=_ENTRIES, cap=8, repeat=True)
    _assert_same_plies(on, off, "cap 8, repeat")
    _assert_same_plies(on[1:], on[:1], "the repeated ply equals the first")
    _assert_batch_accounting(on, off)
    assert max(ev_on.calls[1:on[0]["calls"]]) <= 8  # the first ply's leaf batches (the root batch is not capped)
    for ply in (0, 1):
        assert on[ply]["flushes"] == off[ply]["flushes"] > 0, (ply, on[ply]["flushes"], off[ply]["flushes"])
    assert on[1]["calls"] == 1, "the repeated ply should need the root batch only"
    assert on[1]["eval_batches"] == 0
    assert on[1]["lc"]["cached_batches"] == off[1]["eval_batches"] > 0
    assert on[1]["lc"]["hits"] == on[1]["lc"]["lookups"] > 0


def test_a_partly_answered_game_with_flushes_changes_nothing() -> None:
    """The same 8-leaf buffer on two plies of a played game (batches partly answered): cache on equals off."""
    off, _ = _game(per_board=True, entries=0, cap=8)
    on, _ = _game(per_board=True, entries=_ENTRIES, cap=8)
    _assert_same_plies(on, off, "cap 8, game")
    _assert_batch_accounting(on, off)
    assert on[1]["flushes"] > 0
    assert 0 < on[1]["lc"]["hits"] < on[1]["lc"]["lookups"]


def test_per_board_rounds_still_cut_the_calls_with_the_cache_on() -> None:
    """With the cache on, per-board rounds take fewer evaluator calls than shared rounds (so a cache-off value
    in the per-board slot could not silently turn them off), and under the in-tree twofold rule the two round
    modes give the same search."""
    shared, _ = _game(per_board=False, entries=_ENTRIES, plies=1)
    per_board, _ = _game(per_board=True, entries=_ENTRIES, plies=1)
    _assert_same_plies(per_board, shared, "per-board vs shared, cache on, in_tree_twofold")
    for r in (shared[0], per_board[0]):
        assert r["eval_batches"] == r["calls"] - 1
    assert per_board[0]["eval_batches"] < shared[0]["eval_batches"], (per_board[0]["eval_batches"],
                                                                      shared[0]["eval_batches"])


def _virtual_loss_left(tree: MCTSTree, root_ids: list[int]) -> tuple[list[int], int]:
    """Nodes reachable from the roots that still carry virtual loss, and how many nodes were visited."""
    seen: set[int] = set()
    left: list[int] = []
    stack = [int(r) for r in root_ids]
    while stack:
        node = stack.pop()
        if node < 0 or node in seen:
            continue
        seen.add(node)
        if tree.get_virtual_loss(node) != 0:
            left.append(node)
        actions, _visits = tree.get_children_visits(node)
        stack.extend(int(tree.find_child(node, int(a))) for a in np.asarray(actions))
    return left, len(seen)


def test_abandoning_with_a_partly_answered_batch_pending_drops_its_virtual_loss() -> None:
    """Abandon the second ply's search at the first pending batch that holds both cache hits and rows. Every
    pending leaf, the hits included, had virtual loss applied along its path; after the abandon no node may
    keep any."""
    seen: dict[str, Any] = {}

    def abandon(ply: int, ev: _RowEvaluator):
        if ply != 1:
            return None

        def fn() -> bool:
            if seen or not ev.counters_at_call:
                return False
            now, last = _counters(), ev.counters_at_call[-1]
            # Hits since the last evaluator call, none of them in a batch the cache answered whole: all of them
            # sit in the pending batch, which also has rows (the caller only asks with a batch to evaluate).
            if now["hits"] > last["hits"] and now["cached_batches"] == last["cached_batches"]:
                seen["pending_hits"] = now["hits"] - last["hits"]
                return True
            return False

        return fn

    on, _ = _game(per_board=True, entries=_ENTRIES, abandon=abandon)
    assert seen.get("pending_hits", 0) > 0, "no partly answered batch was pending: the test proves nothing"
    left, n_nodes = _virtual_loss_left(on[1]["tree"], on[1]["root_ids"])
    assert n_nodes > len(_BOARDS)
    assert left == [], f"{len(left)} of {n_nodes} nodes keep virtual loss"
