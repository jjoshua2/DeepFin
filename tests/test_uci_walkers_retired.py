"""The walker pool is deleted (#1786); its options and flags stay accepted.

The PUCT walker pool `SearchWalkers > 1` used to select was 16-24x slower than
one walker on a GPU, and re-tuned it would still be a slower twin of `UseVL`.
PR 1 mapped every request to one walker; PR 2 deleted the pool and its call
coalescer. GUIs and command lines that set `SearchWalkers` / `--walkers`,
`LeafGather` / `--walker-gather` or `--no-coalesce` must not break, and none of
them may be silently dropped: each is accepted and said once. The programmatic
routes (`EngineOptions(search_walkers=N)`, `SearchWorker(n_walkers=...)`) refuse.
"""
from __future__ import annotations

import sys
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import chess
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.uci import __main__ as uci_main
from chess_anti_engine.uci.engine import Engine, EngineOptions, emit_handshake
from chess_anti_engine.uci.protocol import CmdSetOption, parse_command
from chess_anti_engine.uci.search import SearchWorker
from tests.test_uci_multi_gpu_degrade import _evaluator, _Out

_NOTE = "accepted; running 1 walker"
_TAIL = ("the multi-walker pool is retired on one GPU (16-24x slower than 1 walker, #1786); "
         "UseVL is the batched-PUCT path")


@pytest.fixture
def out(monkeypatch) -> _Out:
    capture = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=capture, stderr=sys.stderr))
    return capture


def _real_engine() -> tuple[Engine, SearchWorker]:
    worker = SearchWorker(
        _evaluator(), device="cpu",
        gumbel_cfg=GumbelConfig(input_extra_features="v1", simulations=64, add_noise=False),
        chunk_sims=64, )
    return Engine(worker, options=EngineOptions()), worker


@pytest.mark.parametrize("value", ["2", "4", "64"])
def test_setoption_above_one_is_accepted_said_once_and_searches_single_walker(out, value: str) -> None:
    engine, worker = _real_engine()
    try:
        before = set(threading.enumerate())
        engine.dispatch(parse_command(f"setoption name SearchWalkers value {value}"))
        lines = [ln for ln in out.text().splitlines() if ln.startswith("info string")]
        assert lines == [f"info string SearchWalkers {value} {_NOTE} (path=gumbel): {_TAIL}"], lines
        assert engine._options.search_walkers == 1
        assert worker.realized_search_path() == "gumbel"
        engine.dispatch(parse_command("position startpos"))
        engine.dispatch(parse_command("go nodes 64"))
        assert len(out.wait_bestmoves(1, timeout=60)) == 1
        assert worker.realized_search_path() == "gumbel"
        started = sorted(t.name for t in set(threading.enumerate()) - before)
        assert not any(n.startswith(("walker-", "coalesce-submitter")) for n in started), started
    finally:
        engine.close()
        worker.close()


def test_setoption_one_is_unchanged_and_the_option_stays_declared(capsys) -> None:
    worker = MagicMock()
    engine = Engine(worker=worker, options=EngineOptions())
    engine._handle_setoption(CmdSetOption(name="SearchWalkers", value="1"))
    assert "SearchWalkers already 1" in capsys.readouterr().out
    emit_handshake(EngineOptions())
    assert "option name SearchWalkers type spin default 1 min 1 max 64" in capsys.readouterr().out


def test_setoption_above_one_never_rebuilds_or_touches_the_worker(capsys) -> None:
    worker = MagicMock()
    rebuilds: list[Any] = []

    def rebuild(max_batch: int, eval_cache_entries: int = 0, /) -> Any:
        rebuilds.append((max_batch, eval_cache_entries))
        return MagicMock()

    engine = Engine(worker=worker, rebuild_evaluator=rebuild, options=EngineOptions())
    engine._handle_setoption(CmdSetOption(name="SearchWalkers", value="8"))
    text = capsys.readouterr().out
    assert text.count("info string") == 1, text
    assert _NOTE in text, text
    assert rebuilds == []
    worker.set_evaluator.assert_not_called()


def test_cli_walkers_above_one_runs_as_one_said_on_stderr(capsys) -> None:
    assert uci_main._startup_walkers(1) == 1
    assert capsys.readouterr().err == ""
    assert uci_main._startup_walkers(4) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"deepfin: --walkers 4 {_NOTE} (no walker pool): {_TAIL}"), err
    assert "UseVL" in err


def test_the_startup_options_carry_one_walker() -> None:
    """`--walkers 4` reaches the engine's startup options as 1."""
    args = uci_main._build_parser().parse_args(["--checkpoint", "x", "--walkers", "4"])
    assert args.walkers == 4  # still parses: existing command lines keep working
    options = uci_main._startup_engine_options(args, search_parallel="pucv", restore_multi_gpu_pucv=False)
    assert options.search_walkers == 1


def test_with_use_vl_on_the_note_names_the_pucv_path(out) -> None:
    """Review A F2: with UseVL on, pucv runs; the note says so, not "classic"."""
    engine, worker = _real_engine()
    try:
        engine.dispatch(parse_command("setoption name UseVL value true"))
        assert worker.realized_search_path() == "pucv"
        engine.dispatch(parse_command("setoption name SearchWalkers value 4"))
        notes = [ln for ln in out.text().splitlines() if "SearchWalkers 4" in ln]
        assert notes == [f"info string SearchWalkers 4 {_NOTE} (path=pucv): {_TAIL}"], notes
        assert worker.realized_search_path() == "pucv"
        engine.dispatch(parse_command("setoption name UseVL value false"))
        engine.dispatch(parse_command("setoption name SearchWalkers value 2"))
        assert f"info string SearchWalkers 2 {_NOTE} (path=gumbel): {_TAIL}" in out.text()
    finally:
        engine.close()
        worker.close()


def test_no_walker_thread_from_a_go_after_the_option(out) -> None:
    """The same, with threads counted directly over a whole go."""
    engine, worker = _real_engine()
    try:
        engine.dispatch(parse_command("setoption name SearchWalkers value 4"))
        names: set[str] = set()
        stop = threading.Event()

        def watch() -> None:
            while not stop.is_set():
                names.update(t.name for t in threading.enumerate())
                stop.wait(0.005)

        w = threading.Thread(target=watch, daemon=True)
        w.start()
        engine.dispatch(parse_command("position startpos moves e2e4"))
        engine.dispatch(parse_command("go nodes 128"))
        move = out.wait_bestmoves(1, timeout=60)[0]
        stop.set()
        w.join(5)
        board = chess.Board()
        board.push_uci("e2e4")
        assert chess.Move.from_uci(move) in board.legal_moves
        assert not any(n.startswith("walker-") or n == "coalesce-submitter" for n in names), names
    finally:
        engine.close()
        worker.close()


@pytest.mark.parametrize("argv", [["--walker-sweep"], ["--walkers", "4"]])
def test_the_bench_refuses_walker_rows(argv: list[str]) -> None:
    """Review A F1: a walker row would now measure classic Gumbel under a
    walker label, so the bench refuses it before launching anything."""
    import os
    import subprocess
    from pathlib import Path

    from tests._child_env import gpu_free_env

    repo = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, str(repo / "scripts" / "bench_uci_engine.py"), "--checkpoint", "x.pt", *argv],
        capture_output=True, text=True, timeout=120, check=False, cwd=str(repo),
        env=gpu_free_env({**os.environ, "PYTHONPATH": str(repo)}),
    )
    assert done.returncode == 2, done.stdout + done.stderr
    assert "walker runs are retired" in done.stderr
    assert "--single-pucv-sweep" in done.stderr


def test_retired_startup_flags_are_accepted_and_said_once(capsys) -> None:
    """`--walker-gather` (non-default) and `--no-coalesce` parse, and say on
    stderr that they have no effect; the defaults say nothing."""
    quiet = uci_main._build_parser().parse_args(["--checkpoint", "x"])
    uci_main._startup_engine_options(quiet, search_parallel="pucv", restore_multi_gpu_pucv=False)
    assert capsys.readouterr().err == ""
    args = uci_main._build_parser().parse_args(
        ["--checkpoint", "x", "--walker-gather", "32", "--no-coalesce"])
    options = uci_main._startup_engine_options(args, search_parallel="pucv", restore_multi_gpu_pucv=False)
    err = capsys.readouterr().err
    assert err.count("deepfin: --walker-gather 32 accepted; no effect") == 1, err
    assert err.count("deepfin: --no-coalesce accepted; no effect") == 1, err
    assert options.leaf_gather == 32  # echoed in the handshake, as before


def test_setoption_leaf_gather_is_echoed_and_says_no_effect(capsys) -> None:
    worker = MagicMock()
    engine = Engine(worker=worker, options=EngineOptions())
    worker.reset_mock()  # construction's own calls
    engine._handle_setoption(CmdSetOption(name="LeafGather", value="8"))
    text = capsys.readouterr().out
    assert "info string LeafGather set to 8 — NO EFFECT on any search path" in text, text
    assert engine._options.leaf_gather == 8
    assert engine._warmup_dirty is False  # nothing reshaped
    assert worker.method_calls == [], worker.method_calls


def test_the_programmatic_walker_routes_refuse() -> None:
    with pytest.raises(ValueError, match="walker pool is deleted"):
        EngineOptions(search_walkers=2)
    for kw in ({"n_walkers": 2}, {"n_walkers": 1}, {"walker_gather": 8}):
        with pytest.raises(TypeError):
            SearchWorker(_evaluator(), device="cpu", **kw)  # pyright: ignore[reportCallIssue]


def test_no_walker_path_or_class_is_left() -> None:
    import importlib

    from chess_anti_engine import inference_dispatcher
    from chess_anti_engine.mcts.search_options import PATH_DESCRIPTIONS, SEARCH_PATHS

    assert "walker" not in SEARCH_PATHS
    assert "walker" not in PATH_DESCRIPTIONS
    assert not hasattr(inference_dispatcher, "BatchCoalescingDispatcher")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("chess_anti_engine.uci.walker_pool")
    assert "walker" not in Engine._paths_named_by(MagicMock(), EngineOptions())


def test_the_varying_budget_collector_refuses() -> None:
    """It hard-coded the two-walker pool; substituting another path would change
    the intervention its bank measured, so it refuses instead."""
    from scripts import collect_varying_budget_trajectories as collector

    with pytest.raises(SystemExit, match="two-walker PUCT path"):
        collector.main()
