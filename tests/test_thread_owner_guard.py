"""The conftest's per-file guard on engine-owned threads (#1794).

Each probe runs in a child pytest that loads this repo's conftest, so the
guard's verdict on the probe file is the child's exit status and report.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

from tests._child_env import gpu_free_env

_REPO = Path(__file__).resolve().parents[1]


def _run_probe(tmp_path: Path, source: str) -> tuple[int, str]:
    probe = tmp_path / "test_probe_threads.py"
    probe.write_text(textwrap.dedent(source))
    inherited = os.environ.get("PYTHONPATH", "")
    drop = ("PYTEST_CURRENT_TEST", "PYTEST_ADDOPTS", "PYTEST_XDIST_WORKER")
    base = {k: v for k, v in os.environ.items() if k not in drop}
    env = gpu_free_env(dict(base, PYTHONPATH=os.pathsep.join(p for p in [str(_REPO), inherited] if p)))
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests.conftest", "-p", "no:cacheprovider",
         "-o", "addopts=", "-rA", "--rootdir", str(tmp_path), str(probe)],
        capture_output=True, text=True, env=env, cwd=str(tmp_path), timeout=300, check=False,
    )
    return done.returncode, done.stdout + done.stderr


_LEAK = '''
    import threading

    _never = threading.Event()

    def test_leaves_a_pool_worker_running():
        threading.Thread(target=_never.wait, name="rpg-group-0", daemon=True).start()

    def test_a_later_test():
        assert True
'''


def test_an_engine_thread_left_alive_fails_its_file(tmp_path: Path) -> None:
    rc, text = _run_probe(tmp_path, _LEAK)
    assert rc != 0, text
    assert "engine-owned threads started in this file are still alive" in text, text
    assert "rpg-group-0" in text, text
    assert "test_leaves_a_pool_worker_running" in text, text  # the test that started it is named
    assert "2 passed" in text, text  # the tests themselves pass: the error is the file's


def test_a_thread_the_engine_does_not_own_is_ignored(tmp_path: Path) -> None:
    rc, text = _run_probe(tmp_path, _LEAK.replace('"rpg-group-0"', '"probe-helper"'))
    assert rc == 0, text


def test_an_engine_thread_exiting_within_the_grace_passes(tmp_path: Path) -> None:
    rc, text = _run_probe(tmp_path, '''
        import threading
        import time

        def test_starts_a_pool_worker_that_ends_soon():
            threading.Thread(target=time.sleep, args=(0.5,), name="rpg-group-0", daemon=True).start()
    ''')
    assert rc == 0, text


_WATCHDOG = '''
    import pytest

    from chess_anti_engine.broker_hang import BrokerHangWatchdog

    {mark}

    def test_starts_a_hang_watchdog():
        BrokerHangWatchdog(threshold_s=600.0, boot_threshold_s=600.0).start()
'''


def test_close_thread_owners_ends_what_the_test_built(tmp_path: Path) -> None:
    """A file that opts into `close_thread_owners` passes the guard; the same
    file without it fails (the watchdog sleeps 10 s between its stop checks)."""
    mark = 'pytestmark = pytest.mark.usefixtures("close_thread_owners")'
    rc, text = _run_probe(tmp_path, _WATCHDOG.format(mark=mark))
    assert rc == 0, text
    rc, text = _run_probe(tmp_path, _WATCHDOG.format(mark=""))
    assert rc != 0, text
    assert "hang-watchdog" in text, text
