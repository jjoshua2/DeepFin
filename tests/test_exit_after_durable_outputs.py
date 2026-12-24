"""``common.exit_after_durable_outputs``: the generation job and each collect child leave through it once everything
their parent reads is synced. It must still do every part of an exit that writes -- flush both standard streams
(stdout redirected to a file is block-buffered: ``os._exit`` alone drops its tail), run the ``atexit`` handlers
(``logging.shutdown`` flushes buffered log records), the ``weakref.finalize`` callbacks kept for exit, and join the
non-daemon threads; in a multiprocessing child, multiprocessing's finalizers first, as ``Process._bootstrap`` does
-- and exit with the code it is given (120 when a stream cannot be flushed, as CPython). Only finalization (object
destructors) is skipped. A spawned collect process leaves through it once ``_play_proc`` has returned."""
from __future__ import annotations

import multiprocessing
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests._child_env import gpu_free_env

REPO = Path(__file__).resolve().parents[1]

CHILD = textwrap.dedent('''
    import atexit, logging, logging.handlers, sys, threading, time, weakref
    from pathlib import Path

    from chess_anti_engine.simple_rl.common import exit_after_durable_outputs

    out = Path(sys.argv[1])
    code = int(sys.argv[2])
    # a log handler that holds its records until logging.shutdown flushes it (an atexit handler)
    target = logging.FileHandler(out / "job.log")
    logging.getLogger().addHandler(logging.handlers.MemoryHandler(capacity=10_000, flushLevel=logging.CRITICAL,
                                                                  target=target))
    logging.getLogger().setLevel(logging.INFO)
    for i in range(3):
        logging.info("log line %d", i)
    atexit.register(lambda: (out / "atexit").write_text("ran"))
    atexit.register(print, "printed by an exit handler")  # after the first flush: the second one writes it

    class Owner:
        def __del__(self):  # a destructor: finalization would run it; this exit skips it
            (out / "destructor").write_text("ran")

    owner = Owner()
    weakref.finalize(owner, (out / "finalize").write_text, "ran")

    def late():
        time.sleep(0.3)
        (out / "thread").write_text("ran")

    threading.Thread(target=late).start()  # not a daemon: an exit waits for it
    for i in range(200):
        print(f"stdout line {i}")  # block-buffered: no flush
    print("last stdout line")
    exit_after_durable_outputs(code)
    print("never printed", flush=True)
''')


def _run(tmp_path: Path, code: int, child: str = CHILD) -> subprocess.CompletedProcess[bytes]:
    script = tmp_path / "child.py"
    script.write_text(child)
    with (tmp_path / "stdout.txt").open("wb") as out, (tmp_path / "stderr.txt").open("wb") as err:
        return subprocess.run([sys.executable, "-B", str(script), str(tmp_path), str(code)], stdout=out, stderr=err,
                              cwd=REPO, env=gpu_free_env({"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}),
                              timeout=120, check=False)


@pytest.mark.parametrize("code", [0, 3])
def test_the_exit_flushes_streams_and_logs_runs_exit_handlers_and_keeps_the_code(tmp_path: Path, code: int) -> None:
    done = _run(tmp_path, code)
    assert done.returncode == code, (tmp_path / "stderr.txt").read_text()
    stdout = (tmp_path / "stdout.txt").read_text().splitlines()
    assert stdout[-2:] == ["last stdout line", "printed by an exit handler"]
    assert len(stdout) == 202
    assert "never printed" not in stdout
    assert (tmp_path / "job.log").read_text().splitlines()[-1] == "log line 2"
    for ran in ("atexit", "finalize", "thread"):
        assert (tmp_path / ran).read_text() == "ran", ran
    assert not (tmp_path / "destructor").exists()  # what it skips: finalization's destructors


UNFLUSHABLE = textwrap.dedent('''
    import sys
    from pathlib import Path

    from chess_anti_engine.simple_rl.common import exit_after_durable_outputs

    class Full:  # a stdout whose flush fails (a full disk, a closed pipe)
        def write(self, s):
            return len(s)

        def flush(self):
            raise OSError(28, "No space left on device")

    sys.stdout = Full()
    print("lost")
    exit_after_durable_outputs(int(sys.argv[2]))
''')


@pytest.mark.parametrize("code", [0, 3])
def test_a_stream_that_cannot_be_flushed_exits_120_as_cpython_does(tmp_path: Path, code: int) -> None:
    done = _run(tmp_path, code, UNFLUSHABLE)
    assert done.returncode == 120
    assert "could not be flushed" in (tmp_path / "stderr.txt").read_text()


def _child_with_a_thread_a_finalizer_releases(out: str) -> None:
    """A spawned child whose non-daemon thread waits until a ``multiprocessing.util.Finalize`` releases it:
    ``Process._bootstrap`` runs those finalizers before it joins the threads, and so must the hard exit."""
    import threading
    from multiprocessing import util

    from chess_anti_engine.simple_rl.common import exit_after_durable_outputs

    release = threading.Event()

    def wait() -> None:
        release.wait()
        Path(out, "thread").write_text("ran")

    def finalize() -> None:
        Path(out, "finalizer").write_text("ran")
        release.set()

    threading.Thread(target=wait).start()
    util.Finalize(None, finalize, exitpriority=10)
    exit_after_durable_outputs(0)


def test_a_spawned_child_runs_multiprocessing_finalizers_before_joining_its_threads(tmp_path: Path) -> None:
    child = multiprocessing.get_context("spawn").Process(target=_child_with_a_thread_a_finalizer_releases,
                                                         args=(str(tmp_path),))
    t0 = time.monotonic()
    child.start()
    child.join(60)
    hung = child.is_alive()
    if hung:
        child.kill()  # our own child, by its handle
        child.join()
    assert not hung, "the hard exit joined a thread that only a multiprocessing finalizer releases"
    assert child.exitcode == 0
    assert time.monotonic() - t0 < 60
    for ran in ("finalizer", "thread"):
        assert (tmp_path / ran).read_text() == "ran", ran


def test_a_spawned_collect_process_leaves_through_the_hard_exit_after_it_played(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """``_proc_main``: the guard, the play, then ``exit_after_durable_outputs(0)`` -- never a bare ``os._exit``,
    which would skip the flushes, the exit handlers and the joins. Run in this process with every step recorded."""
    import torch

    import chess_anti_engine.simple_rl.common as common
    import chess_anti_engine.stockfish.uci as uci
    from chess_anti_engine.simple_rl import collect as collect_mod

    seen: list[tuple[Any, ...]] = []

    def leave(name: str) -> Any:
        def call(code: int) -> None:
            seen.append((name, code))
            raise SystemExit(code)
        return call

    spec = SimpleNamespace(parent_pid=os.getpid(), proc=0, torch_threads=torch.get_num_threads(),
                           settings=SimpleNamespace(device="cpu", forward_form="module"))
    monkeypatch.setenv("SIMPLE_RL_COLLECT_PROC", "unset")  # _proc_main sets it; restored after the test
    monkeypatch.setattr(uci, "_child_reap_guard", lambda parent: seen.append(("guard", parent)))
    monkeypatch.setattr(collect_mod, "_play_proc", lambda s: seen.append(("play", s is spec)) or {"proc": 0})
    monkeypatch.setattr(common, "exit_after_durable_outputs", leave("exit_after_durable_outputs"))
    monkeypatch.setattr(os, "_exit", leave("os._exit"))
    with pytest.raises(SystemExit) as exc:
        collect_mod._proc_main(spec)  # pyright: ignore[reportArgumentType]
    assert exc.value.code == 0
    assert seen == [("guard", os.getpid()), ("play", True), ("exit_after_durable_outputs", 0)]
