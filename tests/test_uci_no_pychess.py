"""The UCI engine without python-chess (#1831 slice 9).

The engine's modules bind ``chess`` to `chess_anti_engine.utils.lazy_chess`
(python-chess on first use) and build their import-time tables from
`chess_anti_engine.utils.chess_ints`. The twins below run the REAL engine
(``uci/cli.py``, a tiny transformer checkpoint with the production
``v2_threats`` input) in a subprocess whose every ``chess`` import is refused
and recorded -- the engine's catch-alls cannot hide one, because the record
is written by the import hook before the ImportError is raised -- across
start-up (including the extension gate), ``uci``, ``isready``, ``SyzygyPath``
(the 3-man fixture; ``CAE_SYZYGY_PATH`` points it at another set, e.g. the
production pair, by hand), ``ucinewgame``, ``position``, ``go nodes``,
``searchmoves``, ``movetime``, ``ponder`` / ``ponderhit``, ``infinite`` /
``stop`` and ``searchconfig``, on each of the four search paths.

What still imports python-chess, by design: engine start, once, for an
unreachable (tolerated) root's cross-check (refused when python-chess is
missing, tested below). ``--selfcheck`` compares with recorded outputs
(tests/test_uci_match_install.py, tests/test_uci_selfcheck_golden.py) and a
refused table file is named without it (``utils.syzygy_names``;
tests/test_uci_tb_dropped_names.py).

python-chess is not a core dependency (#1831): CI's ``match-no-chess`` job runs
this file where it is not installed at all. The twins need nothing from it;
the tests that compare with python-chess itself are marked `needs_chess`.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch

from chess_anti_engine.position import from_fen
from chess_anti_engine.uci.subprocess_client import LineReader, send_line
from chess_anti_engine.utils import chess_ints
from tests._child_env import gpu_free_env

REPO = Path(__file__).resolve().parents[1]
FIXTURE_TABLES = REPO / "tests" / "fixtures" / "syzygy_3man"
STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
HAVE_CHESS = importlib.util.find_spec("chess") is not None
needs_chess = pytest.mark.skipif(not HAVE_CHESS, reason="compares with python-chess itself")

# Records every python-chess import attempt in the child to $NOCHESS_LOG (one
# record per attempt: the module, the thread, the stack), then refuses it --
# or, with NOCHESS_ALLOW=1, lets it go ahead (python-chess installed).
_REFUSE = textwrap.dedent('''
    import importlib.abc, os, sys, threading, traceback
    _LOG = os.environ["NOCHESS_LOG"]
    _ALLOW = os.environ.get("NOCHESS_ALLOW") == "1"
    class _RefuseChess(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name == "chess" or name.startswith("chess."):
                with open(_LOG, "a") as fh:
                    fh.write("== import " + name + " thread=" + threading.current_thread().name
                             + "\\n" + "".join(traceback.format_stack()[:-1]))
                if not _ALLOW:
                    raise ImportError("no-chess twin: " + name + " imported on the engine path")
            return None
    sys.meta_path.insert(0, _RefuseChess())
''')

_ENGINE_DRIVER = _REFUSE + textwrap.dedent('''
    from chess_anti_engine.uci.cli import main
    sys.argv = ["deepfin", *sys.argv[1:]]
    raise SystemExit(main())
''')

# The four search paths: (command-line flags, setoption lines).
_PATHS: dict[str, tuple[list[str], list[str]]] = {
    "gumbel": ([], []),
    "pucv": ([], ["setoption name UseVL value true"]),
    "pucv_pool": (["--devices", "cpu,cpu"], []),
    "rpg": (["--devices", "cpu,cpu", "--search-parallel", "gumbel"], []),
}

# Unreachable (eight white queens, no pawns missing): admitted only after the
# python-chess cross-check (`engine._movegen_disagreement`).
_TOLERATED_FEN = "4k3/8/8/8/8/P7/PPPPPPPP/QQQQKQQQ w - - 0 1"


def _child_env(log: Path, *, allow: bool = False) -> dict[str, str]:
    """The child's variables; every launch site wraps them in `gpu_free_env`
    itself, where tests/test_child_env_guard.py can see it. ``allow``: the
    hook records python-chess imports but lets them go ahead."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1", NOCHESS_LOG=str(log),
               NOCHESS_ALLOW="1" if allow else "0")
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    return env


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny TRANSFORMER (the production model kind: its policy gather tables
    are built at load) with the production ``v2_threats`` input."""
    from chess_anti_engine.model import ModelConfig, build_model

    root = tmp_path_factory.mktemp("nochess_ckpt")
    ck = root / "checkpoint_000001"
    ck.mkdir()
    arch = {"embed_dim": 16, "num_layers": 1, "num_heads": 2, "ffn_mult": 2.0,
            "input_extra_features": "v2_threats"}
    torch.manual_seed(0)
    model = build_model(ModelConfig(kind="transformer", embed_dim=16, num_layers=1, num_heads=2,
                                    ffn_mult=2.0, input_extra_features="v2_threats"))
    torch.save({"model": model.state_dict(), "step": 0}, ck / "trainer.pt")
    (root / "params.json").write_text(json.dumps({"model": "transformer", **arch}))
    return ck


class _Twin:
    """The engine in a subprocess that refuses every python-chess import."""

    def __init__(self, ckpt: Path, tmp_path: Path, flags: list[str], *, allow: bool = False) -> None:
        self.log = tmp_path / "refused_imports.log"
        driver = tmp_path / "driver.py"
        driver.write_text(_ENGINE_DRIVER)
        self.proc = subprocess.Popen(
            [sys.executable, "-u", str(driver), "--checkpoint", str(ckpt), "--no-compile",
             "--chunk-sims", "64", *flags],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, cwd=str(tmp_path), env=gpu_free_env(_child_env(self.log, allow=allow)), bufsize=1,
        )
        self.reader = LineReader(self.proc)
        self.transcript: list[str] = []

    def send(self, line: str) -> None:
        self.transcript.append(f"> {line}")
        send_line(self.proc, line)

    def until(self, needle: str, timeout_s: float = 120.0) -> list[str]:
        lines = self.reader.read_until(needle, timeout_s=timeout_s)
        self.transcript.extend(lines)
        return lines

    def bestmove(self) -> str:
        return self.until("bestmove")[-1].split()[1]

    def refused(self) -> str:
        return self.log.read_text() if self.log.exists() else ""

    def close(self) -> int | None:
        if self.proc.poll() is None:
            try:
                self.send("quit")
                self.proc.wait(timeout=60)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait(timeout=10)
        return self.proc.returncode


def _import_records(log: str) -> list[tuple[str, str, str]]:
    """(module, thread, stack) per recorded python-chess import attempt."""
    out = []
    for block in log.split("== import ")[1:]:
        head, _, stack = block.partition("\n")
        module, _, thread = head.partition(" thread=")
        out.append((module, thread, stack))
    return out


def _assert_only_the_off_clock_resolution(log: str) -> None:
    """The engine's one python-chess import attempt is `pychess_oracle.resolve`
    from `Engine.__init__`, on the build thread: before `ready_at`, so before
    any `go`'s clock can start (`__main__._clock_origin`). Nothing else -- no
    command handler, no search -- attempts it, refused or not."""
    records = _import_records(log)
    assert [r[0] for r in records] == ["chess"], log
    _, thread, stack = records[0]
    assert thread == "deepfin-build", log
    assert "pychess_oracle.py" in stack, log
    assert "in resolve" in stack, log
    assert "uci/engine.py" in stack, log
    assert "in __init__" in stack, log
    # (The build thread runs no command; these name the handlers anyway.)
    for on_a_command in ("in dispatch", "in _handle_", "_validate_position", "_movegen_disagreement"):
        assert on_a_command not in stack, (on_a_command, log)


def _legal(fen: str, moves: list[str], answer: str) -> bool:
    position = from_fen(fen)
    for mv in moves:
        position.push(mv)
    return answer in position.legal_moves()


@pytest.mark.parametrize("path", sorted(_PATHS))
def test_an_engine_session_imports_no_python_chess(ckpt: Path, tmp_path: Path, path: str) -> None:
    flags, setup = _PATHS[path]
    tables = os.environ.get("CAE_SYZYGY_PATH") or str(FIXTURE_TABLES)
    twin = _Twin(ckpt, tmp_path, flags)
    try:
        twin.send("uci")
        twin.until("uciok")
        twin.send("isready")
        twin.until("readyok")
        for line in [*setup, f"setoption name SyzygyPath value {tables}"]:
            twin.send(line)
        twin.send("isready")
        loaded = twin.until("readyok")
        assert any("SyzygyPath loaded" in ln for ln in loaded), "\n".join(twin.transcript)
        twin.send("searchconfig")
        config = twin.until("info")  # the first line names the realized path
        assert f"searchconfig path={path} " in config[-1], "\n".join(twin.transcript)
        twin.send("ucinewgame")
        start = STARTING_FEN
        krk = "6k1/1R6/8/8/8/8/8/K7 w - - 0 1"
        for fen, moves, go in [
            (start, ["e2e4", "e7e5"], "go nodes 64"),
            (start, ["e2e4"], "go nodes 64 searchmoves c7c5 e7e5"),
            (krk, ["b7b1", "g8h8"], "go nodes 32"),  # a 3-man root: the tables answer
            ("8/8/8/4k3/8/8/3K4/3R4 b - - 77 1", [], "go movetime 300"),
        ]:
            spec = "startpos" if fen == start else f"fen {fen}"
            twin.send(f"position {spec}" + (f" moves {' '.join(moves)}" if moves else ""))
            twin.send(go)
            answer = twin.bestmove()
            assert _legal(fen, moves, answer), (go, answer, "\n".join(twin.transcript))
            if "searchmoves" in go:
                assert answer in {"c7c5", "e7e5"}, answer
        twin.send("position startpos moves e2e4 e7e5 g1f3")
        twin.send("go ponder movetime 300")
        twin.send("ponderhit")
        assert _legal(start, ["e2e4", "e7e5", "g1f3"], twin.bestmove())
        twin.send("position startpos")
        twin.send("go infinite")
        twin.send("isready")
        twin.until("readyok")
        twin.send("stop")
        assert _legal(start, [], twin.bestmove())
        twin.send("isready")
        twin.until("readyok")
    finally:
        rc = twin.close()
    _assert_only_the_off_clock_resolution(twin.refused())
    assert rc == 0, "\n".join(twin.transcript)


def test_the_rarer_commands_import_no_python_chess(ckpt: Path, tmp_path: Path) -> None:
    """``debug on``, ``Hash``, ``UCI_ShowWDL``, ``MultiPV``, ``go depth``,
    ``go mate``, a clocked ``go``, a tablebase-shortcut root (KQvK: the tables
    answer before any search) and a 75-move-rule draw root, on the default
    path."""
    tables = os.environ.get("CAE_SYZYGY_PATH") or str(FIXTURE_TABLES)
    twin = _Twin(ckpt, tmp_path, [])
    try:
        for line in ["uci", "debug on", "setoption name Hash value 32",
                     "setoption name UCI_ShowWDL value true",
                     f"setoption name SyzygyPath value {tables}", "isready"]:
            twin.send(line)
        twin.until("readyok")
        start = STARTING_FEN
        mate_in_2 = "r5k1/5ppp/8/8/8/8/4RPPP/4R1K1 w - - 0 1"
        kqk = "8/8/8/4k3/8/8/8/3QK3 w - - 0 1"
        drawn = "8/8/8/4k3/8/8/3K4/3R4 w - - 150 120"
        for fen, setup, go in [
            (start, ["setoption name MultiPV value 3"], "go nodes 96"),
            (start, ["setoption name MultiPV value 1"], "go depth 2"),
            (mate_in_2, [], "go mate 2"),
            (start, [], "go wtime 2000 btime 2000 winc 10 binc 10"),
            (kqk, [], "go nodes 64"),
            (drawn, [], "go nodes 32"),
        ]:
            for line in setup:
                twin.send(line)
            twin.send("position startpos" if fen == start else f"position fen {fen}")
            twin.send(go)
            answer = twin.bestmove()
            assert _legal(fen, [], answer), (go, answer, "\n".join(twin.transcript))
        twin.send("isready")
        twin.until("readyok")
    finally:
        rc = twin.close()
    _assert_only_the_off_clock_resolution(twin.refused())
    assert rc == 0, "\n".join(twin.transcript)


def test_a_tolerated_root_without_python_chess_is_refused_visibly(
    ckpt: Path, tmp_path: Path,
) -> None:
    """The one python-chess use left on a command: the cross-check of an
    unreachable root. Without python-chess the root is refused, with that
    reason -- never admitted unchecked -- and the engine carries on. The
    refusal came from the start-up resolution: the `position` itself made no
    further attempt (#1889 review: a failed import is not cached by Python and
    re-scans sys.path, on the next go's clock). Also the twin's positive
    control: the hook does fire, and records where."""
    twin = _Twin(ckpt, tmp_path, [])
    try:
        twin.send("uci")
        twin.until("uciok")
        twin.send("isready")
        twin.until("readyok")
        twin.send(f"position fen {_TOLERATED_FEN}")
        twin.send("go nodes 16")
        lines = twin.until("bestmove")
        assert lines[-1].split()[1] == "0000", "\n".join(twin.transcript)
        rejected = [ln for ln in lines if ln.startswith("info string position: rejected")]
        assert rejected, "\n".join(twin.transcript)
        assert "cannot be cross-checked: python-chess is not available" in rejected[0], rejected
        twin.send("position startpos moves e2e4")
        twin.send("go nodes 32")
        assert _legal(STARTING_FEN, ["e2e4"], twin.bestmove())
    finally:
        rc = twin.close()
    _assert_only_the_off_clock_resolution(twin.refused())
    assert rc == 0, "\n".join(twin.transcript)


@needs_chess
def test_python_chess_is_imported_at_engine_start_never_on_a_go(ckpt: Path, tmp_path: Path) -> None:
    """#1889 review MAJOR: with python-chess installed, the first unreachable
    root of a process imported it while `position` was handled, so the `go`
    sent straight after waited ~30 ms behind it and was charged for it ("go
    waited 31 ms behind earlier commands", the fresh root-eval fallback timed
    out, the next gos were rejected). The import must happen once, at engine
    construction -- on the build thread, before `readyok` -- and the root is
    then admitted with no further import."""
    twin = _Twin(ckpt, tmp_path, [], allow=True)
    try:
        twin.send("uci")
        twin.until("uciok")
        twin.send("isready")
        twin.until("readyok")
        resolved = twin.refused()  # before any position: the import is already done
        twin.send(f"position fen {_TOLERATED_FEN}")
        twin.send("go nodes 16")
        lines = twin.until("bestmove")
        assert _legal(_TOLERATED_FEN, [], lines[-1].split()[1]), "\n".join(twin.transcript)
        assert not [ln for ln in lines if "rejected" in ln], "\n".join(twin.transcript)
        twin.send(f"position fen {_TOLERATED_FEN} moves b2b3")
        twin.send("go nodes 16")
        assert _legal(_TOLERATED_FEN, ["b2b3"], twin.bestmove()), "\n".join(twin.transcript)
    finally:
        rc = twin.close()
    assert [r[0] for r in _import_records(resolved)] == ["chess"], resolved
    after = twin.refused()
    assert after.startswith(resolved), after
    # python-chess pulls in its own submodules on first import; none of them
    # came after `readyok` (`chess` itself is in sys.modules by then).
    assert after == resolved, after[len(resolved):]
    _, thread, stack = _import_records(resolved)[0]
    assert thread == "deepfin-build", resolved
    assert "pychess_oracle.py" in stack, resolved
    assert "uci/engine.py" in stack, resolved
    assert rc == 0, "\n".join(twin.transcript)


def test_the_engine_modules_import_without_python_chess(tmp_path: Path) -> None:
    """Import alone (the cheapest twin): the engine's entry module and every
    module it pulls in load with python-chess refused, and none is loaded."""
    log = tmp_path / "refused.log"
    code = _REFUSE + textwrap.dedent('''
        import chess_anti_engine.uci.__main__
        import chess_anti_engine.uci.cli
        print(sorted(m for m in sys.modules if m == "chess" or m.startswith("chess.")))
    ''')
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=gpu_free_env(_child_env(log)), cwd=str(tmp_path), timeout=300, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.strip().splitlines()[-1] == "[]", done.stdout
    assert not log.exists(), log.read_text()


def test_lazy_chess_without_python_chess_answers_attribute_probes_with_attribute_error(
    tmp_path: Path,
) -> None:
    """#1901 review BLOCKER: Inductor pickles every FX graph for its cache
    key, and `pickle.whichmodule` probes ``getattr(module, name)`` on every
    module in sys.modules -- `lazy_chess` included. It raised
    ModuleNotFoundError there (whichmodule absorbs only AttributeError), so
    every torch.compile of the engine failed in a match install. Without
    python-chess, every name is now absent as an AttributeError, the cause
    chained."""
    log = tmp_path / "refused.log"
    code = _REFUSE + textwrap.dedent('''
        import pickle
        from chess_anti_engine.utils import lazy_chess
        def f():
            return 1
        f.__module__ = None
        print(pickle.whichmodule(f, "f"))
        print(hasattr(lazy_chess, "torch"))
        print(getattr(lazy_chess, "Board", "absent"))
        try:
            lazy_chess.Board
        except AttributeError as exc:
            print("python-chess is not installed" in str(exc))
    ''')
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=gpu_free_env(_child_env(log)), cwd=str(tmp_path), timeout=120, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.strip().splitlines() == ["__main__", "False", "absent", "True"], done.stdout
    # One import attempt answers every later probe (a failed import is not
    # cached by Python and re-scans sys.path each time).
    assert [r[0] for r in _import_records(log.read_text())] == ["chess"], log.read_text()


@needs_chess
def test_lazy_chess_imports_python_chess_on_first_use_only(tmp_path: Path) -> None:
    code = textwrap.dedent('''
        import sys
        from chess_anti_engine.utils import lazy_chess
        assert "chess" not in sys.modules
        assert not hasattr(lazy_chess, "__wrapped__")  # inspect / pytest probe this
        assert "chess" not in sys.modules, "a dunder probe imported python-chess"
        import importlib
        real = importlib.import_module("chess")
        assert lazy_chess.WHITE is real.WHITE and lazy_chess.Board is real.Board
        assert lazy_chess.syzygy is importlib.import_module("chess.syzygy")
        assert lazy_chess.__dict__["Board"] is real.Board  # cached: later reads are plain
        try:
            lazy_chess.NoSuchName
        except AttributeError:
            print("ok")
    ''')
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=gpu_free_env(_child_env(tmp_path / "unused.log")), cwd=str(tmp_path),
                          timeout=120, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.strip() == "ok", done.stdout + done.stderr


@needs_chess
def test_chess_ints_are_python_chess_values() -> None:
    import chess

    names = ("WHITE", "BLACK", "PAWN", "KNIGHT", "BISHOP", "ROOK", "QUEEN", "KING",
             "A1", "H1", "A8", "H8")
    for name in names:
        assert getattr(chess_ints, name) == getattr(chess, name), name
        assert type(getattr(chess_ints, name)) is type(getattr(chess, name)), name
    for name in ("PIECE_TYPES", "SQUARES", "BB_SQUARES", "BB_FILES"):
        assert tuple(getattr(chess, name)) == getattr(chess_ints, name), name
    for sq in chess.SQUARES:
        assert chess_ints.square_file(sq) == chess.square_file(sq)
        assert chess_ints.square_rank(sq) == chess.square_rank(sq)
        assert chess_ints.square(chess.square_file(sq), chess.square_rank(sq)) == sq


@needs_chess
def test_the_startup_gate_encodes_the_start_board_python_chess_built() -> None:
    """`selfcheck.feature_planes_nonzero_problem` now builds the start position
    from `Position`; the planes are the ones ``CBoard.from_board(chess.Board())``
    gave."""
    import chess

    from chess_anti_engine.encoding._lc0_ext import CBoard
    from chess_anti_engine.encoding.cboard_encode import encode_cboard
    from chess_anti_engine.position import startpos

    now = encode_cboard(startpos().cboard(), input_extra_features="v2_threats")
    then = encode_cboard(CBoard.from_board(chess.Board()), input_extra_features="v2_threats")
    assert now.shape == then.shape
    assert np.array_equal(now, then)
    assert now[112:].any()


@needs_chess
@pytest.mark.parametrize(("right", "bit"), [("K", 1), ("Q", 2), ("k", 4), ("q", 8)])
def test_the_oracle_reads_each_castling_right_into_the_c_board_bit(right: str, bit: int) -> None:
    """`engine._py_board_state` (the unreachable-root cross-check's reading of
    python-chess) maps each castling right to the C board's bit (K Q k q =
    1 2 4 8). A swapped corner in `_CASTLING_BITS` would make the cross-check
    refuse every tolerated root holding that right -- or, if the C side were
    swapped the same way, admit a wrong one."""
    import chess

    from chess_anti_engine.encoding._lc0_ext import CBoard
    from chess_anti_engine.uci.engine import _c_board_state, _movegen_disagreement, _py_board_state

    board = chess.Board(f"r3k2r/8/8/8/8/8/8/R3K2R w {right} - 0 1")
    assert board.castling_xfen() == right
    assert _py_board_state(board)[9] == bit
    assert _c_board_state(CBoard.from_board(board))[9] == bit
    assert _movegen_disagreement(board) is None


def test_a_dropped_table_file_without_python_chess_makes_no_second_import(
    ckpt: Path, tmp_path: Path,
) -> None:
    """The SyzygyPath load names each table file the C prober dropped
    (`tb_root._why_dropped`, by `utils.syzygy_names`): without python-chess
    the file is still named and the tables stay off, and no import is tried
    after start-up's one (Python does not cache a failed import; each try
    re-scans sys.path). The name cases: tests/test_uci_tb_dropped_names.py."""
    tables = tmp_path / "tables"
    tables.mkdir()
    for f in FIXTURE_TABLES.iterdir():
        (tables / f.name).symlink_to(f)
    (tables / "junk.rtbw").write_bytes(b"")
    (tables / "junk.rtbz").write_bytes(b"")  # an orphan DTZ: left the tables on (#1889 delta review)
    twin = _Twin(ckpt, tmp_path, [])
    try:
        for line in ["uci", "isready"]:
            twin.send(line)
        twin.until("readyok")
        twin.send(f"setoption name SyzygyPath value {tables}")
        twin.send("isready")
        lines = twin.until("readyok")
        for stray in ("junk.rtbw (not a Syzygy table name)", "junk.rtbz (not a Syzygy table name)"):
            assert any(stray in ln for ln in lines), "\n".join(twin.transcript)
        twin.send("position startpos")
        twin.send("go nodes 16")
        assert _legal(STARTING_FEN, [], twin.bestmove())
    finally:
        rc = twin.close()
    _assert_only_the_off_clock_resolution(twin.refused())
    assert rc == 0, "\n".join(twin.transcript)
