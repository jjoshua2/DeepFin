"""Whole collects, a kept tree against one that gives its memory back: also with tablebases, the leaf cache and drop_unread."""
from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from chess_anti_engine.mcts._mcts_tree import MCTSTree
from chess_anti_engine.selfplay import manager
from chess_anti_engine.simple_rl import collect
from chess_anti_engine.uci import tb_root
from scripts.simple_rl_collect_gates import content_digest
from tests import test_drop_unread as other
from tests.simple_rl_helpers import quiet_stockfish, save_tiny_checkpoint

NEW_CAP = MCTSTree().memory_stats()["node_cap"]


@pytest.fixture(autouse=True)
def _no_tables_left_behind() -> Iterator[None]:
    tb_root.unload()
    yield
    tb_root.unload()


def _one(at: Path, settings: Any, lines: list[str], keep: int, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, list[tuple[int, int]], Counter[int]]:
    seen: list[tuple[int, int]] = []
    solved: Counter[int] = Counter()
    real = manager._reset_search_tree

    def noted(tree: Any) -> None:
        nodes = tree.node_count()
        solved.update(tree.get_solved_status(n) for n in range(nodes))
        real(tree)
        assert tree.node_count() == 0
        seen.append((nodes, tree.memory_stats()["node_cap"]))

    with monkeypatch.context() as m:
        m.setattr(manager, "_reset_search_tree", noted)
        m.setattr(manager, "_TREE_KEEP_BYTES", keep)
        openings, net, gen = at / "train.jsonl", at / "net.pt", at / f"run_{keep}/gen_0001/collect"
        openings.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": x}) + "\n" for i, x in enumerate(lines)))
        stats = collect.collect_generation(gen_dir=gen, generation=1, checkpoint=net if net.exists() else save_tiny_checkpoint(net, 1),
                                           train_jsonl=openings, settings=settings)
    digest = {k: x for k, x in content_digest(gen).items() if k != "collect_dir"}
    return (digest, (gen / "games.jsonl").read_bytes(), other._steady(stats)), seen, solved


@pytest.mark.parametrize("cache", [0, 4096], ids=["no cache", "cache"])
@pytest.mark.parametrize("drop", [False, True], ids=["all", "drop"])
@pytest.mark.parametrize("case", other.CASES)
def test_equal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, drop: bool, cache: int) -> None:
    monkeypatch.setattr(collect, "_open_stockfish", quiet_stockfish)
    tables = "syzygy" in other.CASES[case]
    if tables:
        other._three_men(monkeypatch)
    monkeypatch.setattr(manager, "_TREE_RESET_NODES", 700 if tables else 9000)
    settings = other._settings(**{"sims": 100, "fast_sims": 16, "topk": 16, **other.CASES[case], "drop_unread": drop, "gumbel_leaf_cache_entries": cache})
    lines = other.ENDINGS if tables else other.BOOK
    monkeypatch.setenv("REVIEW_POISON", "1")  # only a build with the reviewer's patch reads it
    kept, resets, solved = _one(tmp_path, settings, lines, 1 << 28, monkeypatch)
    monkeypatch.delenv("REVIEW_POISON")
    given, resets2, solved2 = _one(tmp_path, settings, lines, 0, monkeypatch)
    print(f"\n{case} drop {drop} cache {cache}: rows {kept[0]['rows']} resets {len(resets)} caps kept {sorted({c for _, c in resets})} "
          f"given back {sorted({c for _, c in resets2})} solved {dict(solved)} poison build {os.environ.get('REVIEW_BUILD', 'no')}")
    assert kept[0] == given[0]
    assert kept[1] == given[1]
    assert kept[2] == given[2]
    assert [n for n, _ in resets] == [n for n, _ in resets2]
    assert solved == solved2
    assert len(resets) > 5
    assert {c for _, c in resets2} == {NEW_CAP}
    if not tables:
        assert max(c for _, c in resets) > NEW_CAP
