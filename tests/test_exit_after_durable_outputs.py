"""``common.exit_after_durable_outputs``: the generation job and each collect child leave through it once everything
their parent reads is synced. It must still do every part of an exit that writes -- flush both standard streams
(stdout redirected to a file is block-buffered: ``os._exit`` alone drops its tail), run the ``atexit`` handlers
(``logging.shutdown`` flushes buffered log records), the ``weakref.finalize`` callbacks kept for exit, and join the
non-daemon threads -- and exit with the code it is given. Only finalization (object destructors) is skipped."""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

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


def _run(tmp_path: Path, code: int) -> subprocess.CompletedProcess[bytes]:
    script = tmp_path / "child.py"
    script.write_text(CHILD)
    with (tmp_path / "stdout.txt").open("wb") as out, (tmp_path / "stderr.txt").open("wb") as err:
        return subprocess.run([sys.executable, "-B", str(script), str(tmp_path), str(code)], stdout=out, stderr=err,
                              cwd=REPO, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}, timeout=120,
                              check=False)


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
