"""Per-seat transposition-table counters: attribution, read-only banking, wiring.

Torch- and chess-free: the counter source and the search are fakes, and the
arena wiring is checked on the source of ``scripts/arena_standard.py``. The
loop-level and real-search checks are in ``tests/test_arena_seat_tt_stats.py``.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from chess_anti_engine.utils.seat_tt_stats import SEATS, SeatTTStats, counter_delta

ARENA = Path(__file__).resolve().parents[1] / "scripts" / "arena_standard.py"
KEYS: tuple[str, ...] = ("probe_hits", "reuse", "reject", "context_reject")


class FakeCounters:
    """A process-wide counter source shaped like ``_mcts_tree.tt_stats()``."""

    def __init__(self) -> None:
        self.state: dict[str, int] = dict.fromkeys(KEYS, 0)
        self.read_args: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def read(self, *args: Any, **kwargs: Any) -> dict[str, int]:
        self.read_args.append((args, kwargs))
        return dict(self.state)

    def bump(self, **delta: int) -> None:
        for key, value in delta.items():
            self.state[key] += value


def test_counter_delta_refuses_a_reset_or_a_schema_change() -> None:
    before = {"probe_hits": 7, "reuse": 2}
    assert counter_delta(before, {"probe_hits": 10, "reuse": 3}) == {"probe_hits": 3, "reuse": 1}
    with pytest.raises(RuntimeError, match="decreased"):
        counter_delta(before, {"probe_hits": 1, "reuse": 1})
    with pytest.raises(RuntimeError, match="schema"):
        counter_delta(before, {"probe_hits": 10})


def test_each_call_banks_its_own_delta_to_its_own_seat() -> None:
    counters = FakeCounters()
    tally = SeatTTStats(counters.read)
    # Moves outside any banked call (another reader, a warm-up search) are not a seat's.
    counters.bump(probe_hits=50, reuse=50)

    def search(model: str, boards: list[str], **_kw: Any) -> list[int]:
        if model == "cand":
            counters.bump(probe_hits=3, reuse=2, context_reject=1)
        else:
            counters.bump(probe_hits=7, context_reject=7)
        return [0] * len(boards)

    tally.call("candidate", search, "cand", ["b1", "b2"])
    tally.call("reference", search, "ref", ["b3"])
    counters.bump(reuse=1000)
    tally.call("candidate", search, "cand", ["b4", "b5", "b6"])

    rec = tally.as_record()
    assert rec["scope"] == "this process"
    assert rec["candidate"] == {
        "search_calls": 2, "searched_moves": 5,
        "counters": {"context_reject": 2, "probe_hits": 6, "reject": 0, "reuse": 4},
    }
    assert rec["reference"] == {
        "search_calls": 1, "searched_moves": 1,
        "counters": {"context_reject": 7, "probe_hits": 7, "reject": 0, "reuse": 0},
    }


def test_banking_only_reads_and_passes_the_call_through_untouched() -> None:
    counters = FakeCounters()
    tally = SeatTTStats(counters.read)
    model, boards, rng = object(), ["x", "y"], object()
    kwargs = {"device": "cpu", "rng": rng, "mcts_simulations": 64, "gumbel_overrides": {"a": 1}}
    seen: dict[str, Any] = {}
    sentinel = [11, 22]

    def search(m: object, b: list[str], **kw: Any) -> list[int]:
        seen.update(model=m, boards=b, kwargs=kw)
        return sentinel

    assert tally.call("reference", search, model, boards, **kwargs) is sentinel
    assert seen["model"] is model
    assert seen["boards"] is boards
    assert seen["kwargs"] == kwargs
    assert seen["kwargs"]["rng"] is rng
    # tt_stats() is only ever called bare: never reset=True, never any argument.
    assert counters.read_args == [((), {}), ((), {})]


def test_without_a_counter_source_the_counters_are_null_not_zero() -> None:
    tally = SeatTTStats(None)
    tally.call("candidate", lambda _m, b, **_k: [0] * len(b), None, ["a", "b"])
    rec = tally.as_record()
    assert rec["candidate"] == {"search_calls": 1, "searched_moves": 2, "counters": None}
    assert rec["reference"] == {"search_calls": 0, "searched_moves": 0, "counters": None}


def test_a_failed_search_banks_nothing_and_an_unknown_seat_is_refused() -> None:
    counters = FakeCounters()
    tally = SeatTTStats(counters.read)

    def boom(_m: object, _b: list[str], **_k: Any) -> list[int]:
        counters.bump(reuse=5)
        raise RuntimeError("search failed")

    with pytest.raises(RuntimeError, match="search failed"):
        tally.call("candidate", boom, None, ["a"])
    # Nothing of the failed call is banked: not the call, not its board, not the
    # counter movement it caused before raising.
    assert tally.as_record()["candidate"] == {"search_calls": 0, "searched_moves": 0, "counters": {}}
    with pytest.raises(ValueError, match="seat must be one of"):
        tally.call("arm", boom, None, ["a"])
    with pytest.raises(ValueError, match="seat must be one of"):
        tally.without_counters("arm")
    assert SEATS == ("candidate", "reference")


def test_a_seat_without_a_counter_source_banks_null_and_is_not_read() -> None:
    """A seat on the Python search (no TT) gets null counters, not zeros that read as "zero reuse"."""
    counters = FakeCounters()
    tally = SeatTTStats(counters.read)

    def search(_model: str, boards: list[str], **_kw: Any) -> list[int]:
        counters.bump(probe_hits=4, reuse=1, context_reject=3)
        return [0] * len(boards)

    tally.without_counters("candidate")
    tally.call("candidate", search, "cand", ["b1", "b2"])
    assert counters.read_args == []      # its calls are not read around at all
    tally.call("reference", search, "ref", ["b3"])
    rec = tally.as_record()
    assert rec["candidate"] == {"search_calls": 1, "searched_moves": 2, "counters": None}
    assert rec["reference"] == {
        "search_calls": 1, "searched_moves": 1,
        "counters": {"context_reject": 3, "probe_hits": 4, "reject": 0, "reuse": 1},
    }


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(found) == 1, name
    return found[0]


def test_the_arena_routes_every_seat_search_through_the_tally() -> None:
    tree = ast.parse(ARENA.read_text())
    for loop in ("play_paired_games_matched_sims", "play_paired_games_matched_sims_rolling"):
        fn = _function(tree, loop)
        assert "tt_tally" in [a.arg for a in fn.args.kwonlyargs], loop
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
        bare = [c for c in calls if isinstance(c.func, ast.Name) and c.func.id == "pick_moves_for_boards"]
        assert not bare, f"{loop} calls pick_moves_for_boards without banking its seat's counters"
        routed = [c.func for c in calls if isinstance(c.func, ast.Call)
                  and isinstance(c.func.func, ast.Name) and c.func.func.id == "_seat_search"]
        assert len(routed) == 1, loop
        seat, pick = routed[0].args[1], routed[0].args[2]
        assert isinstance(seat, ast.Name)
        assert seat.id == "seat"
        assert isinstance(pick, ast.Name)
        assert pick.id == "pick_moves_for_boards"

    run = _function(tree, "run_arena")
    passed = [c for c in ast.walk(run) if isinstance(c, ast.Call)
              and isinstance(c.func, ast.Name)
              and c.func.id in ("play_paired_games_matched_sims", "play_paired_games_matched_sims_rolling")]
    assert len(passed) == 2
    for call in passed:
        tally = {k.arg: k.value for k in call.keywords}.get("tt_tally")
        assert isinstance(tally, ast.Name), ast.dump(call.func)
        assert tally.id == "tt_tally", ast.dump(call.func)
    banked = [n for n in ast.walk(run) if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant)
                      and t.slice.value == "tt_stats_per_seat" for t in n.targets)]
    assert len(banked) == 1
