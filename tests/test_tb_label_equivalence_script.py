"""The label-equivalence harness on large and seven-man table sets."""
from __future__ import annotations

import hashlib
import random
import threading
from pathlib import Path

import pytest

from scripts import tb_label_equivalence as harness


def test_no_above_table_classes_once_seven_man_tables_are_loaded():
    # Nothing larger than seven men can be sampled; the loop used to spin forever,
    # so run it on a thread and fail rather than hang if that comes back.
    got: list[list[str]] = []
    worker = threading.Thread(
        target=lambda: got.append(harness.above_classes(["KQRBvKRN", "KRvK"], random.Random(1), 5)),
        daemon=True,
    )
    worker.start()
    worker.join(timeout=10)
    assert not worker.is_alive(), "above_classes did not return with a 7-man table loaded"
    assert got == [[]]


def test_above_table_classes_still_come_for_a_six_man_set():
    out = harness.above_classes(["KQRvKRN", "KRvK"], random.Random(1), 4)
    assert len(out) == 4
    assert all(len(c) - 1 == 7 for c in out)


def test_the_manifest_hashes_in_chunks_without_reading_a_file_whole(tmp_path, monkeypatch):
    data = bytes(range(256)) * 9000  # larger than one 1 MiB chunk
    (tmp_path / "KRvK.rtbw").write_bytes(data)
    (tmp_path / "KRvK.rtbz").write_bytes(b"z")
    (tmp_path / "notes.txt").write_bytes(b"ignored")

    def whole_file_read(*_args):
        raise AssertionError("a table file was read whole")

    monkeypatch.setattr(Path, "read_bytes", whole_file_read)
    rows = harness._tables_manifest(str(tmp_path))
    assert [r["name"] for r in rows] == ["KRvK.rtbw", "KRvK.rtbz"]
    assert rows[0]["bytes"] == len(data)
    assert rows[0]["md5"] == hashlib.md5(data).hexdigest()
    assert rows[1]["md5"] == hashlib.md5(b"z").hexdigest()


@pytest.mark.parametrize("n", [0, 3])
def test_a_six_man_set_returns_exactly_the_count_asked(n):
    assert len(harness.above_classes(["KQRvKRN"], random.Random(n), n)) == n
