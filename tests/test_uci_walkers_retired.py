"""`SearchWalkers` / `--walkers` above 1 run as 1 walker (#1786).

The PUCT walker pool the option used to select was 16-24x slower than one
walker on a GPU, and re-tuned it would still be a slower twin of `UseVL`. So the
option stays declared and accepted -- GUIs and configs that set it must not
break -- but any value above 1 runs one walker, said once, naming the path
that really runs (classic Gumbel, or pucv with UseVL on).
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
        chunk_sims=64, n_walkers=1,
    )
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
        assert worker._walker_pool is None
        engine.dispatch(parse_command("position startpos"))
        engine.dispatch(parse_command("go nodes 64"))
        assert len(out.wait_bestmoves(1, timeout=60)) == 1
        assert worker.realized_search_path() == "gumbel"
        assert worker._walker_pool is None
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
    worker.set_num_threads.assert_not_called()
    emit_handshake(EngineOptions())
    assert "option name SearchWalkers type spin default 1 min 1 max 64" in capsys.readouterr().out


def test_setoption_above_one_never_rebuilds_or_touches_the_worker(capsys) -> None:
    worker = MagicMock()
    rebuilds: list[Any] = []

    def rebuild(max_batch: int, eval_cache_entries: int = 0, /, *, n_walkers: int | None = None) -> Any:
        rebuilds.append((max_batch, eval_cache_entries, n_walkers))
        return MagicMock()

    engine = Engine(worker=worker, rebuild_evaluator=rebuild, options=EngineOptions())
    engine._handle_setoption(CmdSetOption(name="SearchWalkers", value="8"))
    text = capsys.readouterr().out
    assert text.count("info string") == 1, text
    assert _NOTE in text, text
    assert rebuilds == []
    worker.set_num_threads.assert_not_called()
    worker.set_evaluator.assert_not_called()


def test_cli_walkers_above_one_runs_as_one_said_on_stderr(capsys) -> None:
    assert uci_main._startup_walkers(1) == 1
    assert capsys.readouterr().err == ""
    assert uci_main._startup_walkers(4) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"deepfin: --walkers 4 {_NOTE} (no walker pool): {_TAIL}"), err
    assert "UseVL" in err


def test_the_startup_options_carry_one_walker() -> None:
    """`--walkers 4` reaches the engine's startup options as 1: the factory
    that builds the evaluator stack then never wraps it in a coalescer."""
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
