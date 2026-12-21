"""The collect banks the in-tree twofold rule's carried-tree counters (#1581).

``repetition_draw = in_tree_twofold`` with tree reuse reverts a carried subtree's
twofold draw marks whose earlier occurrence fell before the new root
(``MCTSTree.invalidate_repetition_draws``). Unit tests cover that call; these
check that a real collect's ``stats.json`` records it, per process and summed,
so a production collect carries its own evidence that the rule ran on carried
trees: nonzero under the in-tree rule, zero under ``any_twofold`` (which never
calls the revert). The C search's transposition counters are banked beside it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from chess_anti_engine.mcts import gumbel_c
from chess_anti_engine.simple_rl import collect as collect_mod
from chess_anti_engine.simple_rl.collect import CollectSettings
from tests.simple_rl_helpers import quiet_stockfish, save_tiny_checkpoint

_LINES = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | g1f3 g8f6",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | b1c3 b8c6",
]
_KEYS = {"carried_roots", "walks", "reverted", "tree_rule_in_tree"}
ZERO = dict.fromkeys(_KEYS, 0)


def _collect(tmp_path: Path, rule: str, procs: int, **kw: Any) -> dict[str, Any]:
    ckpt = tmp_path / "gen0.pt"
    if not ckpt.exists():
        save_tiny_checkpoint(ckpt)
    book = tmp_path / "train.jsonl"
    book.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": ln}) + "\n" for i, ln in enumerate(_LINES)))
    settings = CollectSettings(games=2, concurrency=1, sims=16, max_plies=40, rows_per_shard=50, book_mix=(1.0,),
                               collect_procs=procs, seed=5, repetition_draw=rule, **kw)
    gen = tmp_path / f"{rule}_{procs}_{len(kw)}" / "gen_0001" / "collect"
    collect_mod.collect_generation(gen_dir=gen, generation=1, checkpoint=ckpt, train_jsonl=book, settings=settings)
    return json.loads((gen / collect_mod.STATS).read_text())


@pytest.mark.parametrize("procs", [1, 2])
def test_stats_bank_the_carried_tree_reverts_only_under_the_in_tree_rule(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, procs: int) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    seen = {}
    for rule in ("any_twofold", "in_tree_twofold"):
        stats = _collect(tmp_path, rule, procs)
        per_proc = [p["repetition_reuse"] for p in stats["procs"]]
        assert len(per_proc) == procs
        assert all(set(p) == _KEYS for p in per_proc)
        assert stats["repetition_reuse"] == {k: sum(p[k] for p in per_proc) for k in _KEYS}
        assert set(stats["tt_stats"]) >= {"probe_hits", "reuse", "reject", "context_reject"}
        seen[rule] = stats["repetition_reuse"]
    assert seen["any_twofold"] == ZERO
    # Every move after the first reuses its root, so the in-tree rule asks for
    # the revert on carried roots and walks each new one.
    assert seen["in_tree_twofold"]["carried_roots"] > 0
    assert 0 < seen["in_tree_twofold"]["walks"] <= seen["in_tree_twofold"]["carried_roots"]
    # The rule read back from the trees the search ran, not the code requested.
    assert seen["in_tree_twofold"]["tree_rule_in_tree"] == seen["in_tree_twofold"]["carried_roots"]


def test_no_tree_reuse_means_no_carried_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    stats = _collect(tmp_path, "in_tree_twofold", 1, tree_reuse=False)
    assert stats["repetition_reuse"] == ZERO


def test_counters_are_deltas_and_refuse_a_schema_change() -> None:
    assert collect_mod._counter_delta({"a": 3, "b": 1}, {"a": 5, "b": 1}) == {"a": 2, "b": 0}
    assert collect_mod._counter_delta(None, {"a": 1}) is None
    with pytest.raises(RuntimeError, match="counter keys changed"):
        collect_mod._counter_delta({"a": 1}, {"b": 1})
    recs = [{"x": {"a": 1, "b": 2}}, {"x": {"a": 3, "b": 4}}]
    assert collect_mod._sum_counter_records(recs, "x") == {"a": 4, "b": 6}
    assert collect_mod._sum_counter_records([*recs, {}], "x") is None
    assert collect_mod._sum_counter_records([*recs, {"x": {"a": 1}}], "x") is None


def test_the_process_counter_counts_each_revert_call() -> None:
    class Tree:
        walks = 0

        def repetition_walks(self) -> int:
            return self.walks

        def get_repetition_rule(self) -> int:
            return gumbel_c.REPETITION_DRAW_RULES["any_twofold"]

        def invalidate_repetition_draws(self, rid: int, cboard: object) -> int:
            del rid, cboard
            self.walks += 1
            return 3

    before = gumbel_c.repetition_reuse_counts()
    assert gumbel_c._invalidate_carried_repetition_draws(Tree(), 0, object()) == 3  # pyright: ignore[reportArgumentType]
    after = gumbel_c.repetition_reuse_counts()
    assert {k: after[k] - before[k] for k in after} == {"carried_roots": 1, "walks": 1, "reverted": 3,
                                                          "tree_rule_in_tree": 0}   # this tree reads back any_twofold


@pytest.mark.parametrize("procs", [1, 2])
def test_stats_bank_the_c_searches_leaf_batches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, procs: int) -> None:
    """The C search's own leaf-batch count (gumbel_c.leaf_batch_counts) and the search calls that made it, per
    process and summed."""
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    stats = _collect(tmp_path, "in_tree_twofold", procs)
    calls = [int(p["gumbel_search_calls"]) for p in stats["procs"]]
    batches = [int(p["gumbel_leaf_batches"]) for p in stats["procs"]]
    assert len(calls) == procs
    assert stats["gumbel_search_calls"] == sum(calls)
    assert stats["gumbel_leaf_batches"] == sum(batches)
    assert min(calls) > 0
    assert min(batches) > 0


def test_a_process_record_without_the_leaf_batches_makes_the_sum_null() -> None:
    recs = [{"gumbel_leaf_batches": 3}, {"gumbel_leaf_batches": 4}]
    assert collect_mod._sum_int_records(recs, "gumbel_leaf_batches") == 7
    assert collect_mod._sum_int_records([*recs, {}], "gumbel_leaf_batches") is None
    assert collect_mod._sum_int_records([], "gumbel_leaf_batches") is None
