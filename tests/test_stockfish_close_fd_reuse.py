from __future__ import annotations

import os
import subprocess
import threading
from contextlib import suppress
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest

from chess_anti_engine.stockfish.uci import StockfishUCI


def _reuse_the_number_atomically(monkeypatch: pytest.MonkeyPatch, number: int, fresh: Path) -> None:
    """Make the owner's ``os.close(number)`` hand ``number`` straight to a new file.

    A real close followed by our own ``os.open`` relies on the kernel giving the
    freed number back to us, and any other thread in this worker that opens a
    descriptor in between takes it instead ("fixture must exercise descriptor
    reuse", CI run 46775396013). ``dup2(src, number)`` closes the old file and
    makes ``number`` name the new one in a single syscall, so there is no gap.
    Only that one call is replaced; every other ``os.close`` is the real one."""
    real_close = os.close
    src = os.open(fresh, os.O_RDWR | os.O_CREAT, 0o600)

    def close(fd: int) -> None:
        if fd != number:
            real_close(fd)
            return
        monkeypatch.setattr(os, "close", real_close)  # later closes are real
        os.dup2(src, number)
        real_close(src)

    monkeypatch.setattr(os, "close", close)


@pytest.mark.parametrize("repeat_closes", [1, 2])
def test_repeated_close_preserves_reused_owned_descriptor(
    tmp_path: Path, repeat_closes: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An old owner must not write to or close a newly acquired descriptor."""
    old_fd = os.open(tmp_path / "old", os.O_RDWR | os.O_CREAT, 0o600)
    owner = StockfishUCI.__new__(StockfishUCI)
    owner._lock = threading.Lock()
    owner._tty_fd = old_fd
    owner._pgid = -1
    process = Mock()
    process.poll.return_value = 0
    process.wait.return_value = 0
    owner.proc = cast(subprocess.Popen[bytes], process)
    _reuse_the_number_atomically(monkeypatch, old_fd, tmp_path / "fresh")
    owner.close()
    monkeypatch.undo()

    fresh_fd = old_fd
    try:
        assert os.fstat(fresh_fd).st_ino == os.stat(tmp_path / "fresh").st_ino, "fixture must exercise descriptor reuse"
        assert (tmp_path / "old").read_bytes() == b"quit\n"  # the first close went to the old file
        os.write(fresh_fd, b"fresh")
        for _ in range(repeat_closes):
            owner.close()
        os.fstat(fresh_fd)
        os.lseek(fresh_fd, 0, os.SEEK_SET)
        assert os.read(fresh_fd, 100) == b"fresh"
        process.kill.assert_not_called()
    finally:
        with suppress(OSError):
            os.close(fresh_fd)
